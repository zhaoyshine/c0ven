"""The engine process: the protocol on stdin and stdout, the scheduler between (DESIGN.md, sections 1 and 2).

The front end starts it as its child. One thread reads commands, one writes events, so the loop never blocks on
I/O (vLLM's engine core does the same). The loop admits, plans and polls through the scheduler. On `SLEEP` it
drains the scheduler and gives the cards back; on `WAKE` it loads them again with a new scheduler (ADR-0032). `STATS`
is answered from the counters the core and the scheduler keep, awake or asleep. With `ENGINE_CACHE_DIR` set, the
scheduler's cost model is written there at each sleep and at exit, and the next start and wake begin from it.

    python -m engine --model /models/<file>-00001-of-00002.gguf --slots 4 --context 262144
    python -m engine --backend mock --arch <arch> --slots 4 --context 32768
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib
import json
import logging
import math
import os
import queue
import resource
import sys
import threading
import time
from collections.abc import Callable
from enum import Enum
from pathlib import Path
from typing import TextIO, cast

import protocol
from engine import fit, host
from engine.api import abi
from engine.api.interface import CORE_RESERVE, IMAGE_PATCH_BYTES, Engine, EngineError, EngineFacts, Image, OpenConfig
from engine.gguf_files import shard_paths
from engine.memory_plan import (
    GIB,
    MemoryPlan,
    PlanError,
    PlanOptions,
    ngram_auto,
    read_working,
    working_file,
    write_working,
)
from engine.models import ModelSetup
from engine.models.select import file_family
from engine.scheduler import CheckpointRule, Scheduler, SchedulerOptions
from engine.seqstate.disk import DiskTier
from engine.timing import CostModel

log = logging.getLogger("engine")

BACKENDS = ("native", "mock", "reference")

GATHER_S = 0.002
"""After a GEN reaches an idle engine, the loop waits this long for the next command before it plans, so requests
sent together read their prompts in one plan."""

FAILED_WRITE_S = 5.0
"""How long a failed engine waits for its last lines to reach the pipe before it exits anyway."""

VMSTAT_KEYS = ("pswpout", "compact_stall")
"""What a load is checked by: pages the host swapped out, and the times an allocation stalled to compact memory
(ADR-0032)."""


def vmstat(path: Path = Path("/proc/vmstat")) -> dict[str, int]:
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return {}
    out: dict[str, int] = {}
    for line in lines:
        key, _, value = line.partition(" ")
        if key in VMSTAT_KEYS:
            out[key] = int(value)
    return out


class Load:
    """One open or wake, timed, with the host's swapping and compaction across it."""

    def __init__(self) -> None:
        self.t0 = time.monotonic()
        self.before = vmstat()

    def facts(self) -> dict[str, str]:
        after = vmstat()
        out = {"load_s": f"{time.monotonic() - self.t0:.2f}"}
        for key in VMSTAT_KEYS:
            if key in self.before and key in after:
                out[key] = str(after[key] - self.before[key])
        return out


class SwapWatch:
    """The pages the host has swapped out since the first load ended. Its own thread reads `pswpout`, so the engine's
    loop only takes an int. If the first read finds no `pswpout` the thread ends and `pages` stays None. A later read
    that finds none keeps `pages` at its last value, and the next read goes on.

    path: the file in `/proc/vmstat`'s format. interval_s: seconds between reads. pages: the count, None before a read
    has found one. `stop` ends the thread."""

    def __init__(self, path: Path = Path("/proc/vmstat"), interval_s: float = 1.0) -> None:
        self.path = path
        self.interval_s = interval_s
        self.pages: int | None = None
        self._first: int | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="swap-watch", daemon=True)

    def poll(self) -> bool:
        """One read; False if neither this read nor any before it found `pswpout`, so this host has none."""
        now = vmstat(self.path).get("pswpout")
        if now is None:
            return self._first is not None
        if self._first is None:
            self._first = now
        self.pages = now - self._first
        return True

    def _run(self) -> None:
        while self.poll() and not self._stop.wait(self.interval_s):
            pass

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()


class State(Enum):
    AWAKE = "awake"
    DRAINING = "draining"
    """SLEEP came: no request is admitted, and the running ones end, or are cancelled at the deadline."""
    ASLEEP = "asleep"


def architecture(model: Path) -> str:
    """The model implementation selected by the first shard's architecture and embedding width. `model` is any shard."""
    return file_family(model)


def model_module(arch: str) -> ModelSetup:
    """The architecture's setup module, `engine.models.<arch>.setup`. Exits when there is none."""
    try:
        return cast("ModelSetup", importlib.import_module(f"engine.models.{arch}.setup"))
    except ModuleNotFoundError:
        raise SystemExit(f"architecture {arch!r} is not supported") from None


def make_engine(backend: str, realtime: bool = False, arch: str | None = None) -> Engine:
    """The backend's engine. arch: the model's architecture, which the reference must have records of. Exits on an
    unknown backend or an architecture the reference has no records of."""
    match backend:
        case "native":
            from engine.api.native import NativeEngine  # noqa: PLC0415

            return NativeEngine()
        case "mock":
            from engine.api.mock import MockEngine  # noqa: PLC0415

            return MockEngine(realtime=realtime)
        case "reference":
            from engine.api.reference import ReferenceEngine  # noqa: PLC0415

            try:
                return ReferenceEngine(arch=arch)
            except ValueError as exc:
                raise SystemExit(str(exc)) from None
        case _:
            raise SystemExit(f"unknown backend {backend!r}")


def hugetlb_pool(wanted: bool, the_host: host.Host | None) -> int | None:
    """The reserved huge pages `--hugepages` gives the arena, bytes; None without the flag. A host with none free
    gives 0, and the arena is then in ordinary memory."""
    if not wanted:
        return None
    free = the_host.huge_pages_free if the_host is not None else None
    if not free:
        log.warning(
            "--hugepages: the host has no free reserved huge pages (vm.nr_hugepages); the arena is in ordinary memory"
        )
    return free or 0


def ngram_placement(mode: str, plan: MemoryPlan, mem_total: int | None) -> tuple[bool, int]:
    """`--ngram-ram`'s choice: whether the n-gram table goes in RAM, and the reserved huge pages it takes, bytes.
    `on` and `off` force the first and take none; `auto` is memory_plan.ngram_auto."""
    match mode:
        case "on":
            return True, 0
        case "auto":
            return ngram_auto(plan, mem_total)
        case _:
            return False, 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m engine", description=(__doc__ or "").splitlines()[0])
    p.add_argument("--backend", choices=BACKENDS, default="native")
    p.add_argument("--model", type=Path, help="the GGUF file (any shard); needed by the native backend")
    p.add_argument("--arch", help="the architecture, when there is no model file (mock, reference)")
    p.add_argument("--slots", type=int, default=1)
    p.add_argument("--context", type=int, default=0, help="tokens per slot; default: the model file's context length")
    p.add_argument(
        "--checkpoints",
        type=int,
        default=8,
        help="slot checkpoints in pinned host memory, each a slot's running state; 0: none, every prompt is read whole",
    )
    p.add_argument(
        "--kv-disk",
        type=Path,
        help="a folder on a fast drive for the disk tier: a checkpoint the KV pool or the checkpoint pool has no room"
        " for is written there instead of dropped, and a prompt that starts with one reads it back; it is kept"
        " across restarts. Default: none",
    )
    p.add_argument(
        "--kv-disk-gib",
        type=float,
        default=64.0,
        help="GiB the disk tier's folder holds at most; the checkpoints used longest ago go first",
    )
    p.add_argument(
        "--kv-tokens",
        type=protocol.tokens,
        default=0,
        help="the KV pool the slots share, in tokens (512k = 524,288), at least --context; default: slots x context",
    )
    p.add_argument(
        "--ram-max",
        type=float,
        help="GiB of host memory the engine may plan for at most; a plan over it is refused with options that fit",
    )
    p.add_argument(
        "--ngram-ram",
        choices=("auto", "on", "off"),
        default="auto",
        help="the n-gram table in RAM; auto: when the host has room for it beside the plan, with"
        " half of its memory, at least 8 GiB, left free; with --hugepages, the reserved huge pages the arena leaves"
        " count as room and need no margin, and when the table does not fit, its row cache fills them",
    )
    p.add_argument(
        "--hugepages",
        action="store_true",
        help="the expert arena in the host's reserved huge pages (vm.nr_hugepages), which the kernel never moves, so"
        " no page move stops a card; what they cannot hold goes in ordinary memory. With --ngram-ram auto, the"
        " n-gram table or its row cache takes the pages the arena leaves at its largest",
    )
    p.add_argument(
        "--card-memory",
        type=float,
        help="GiB of each card the engine may use at most, for a card that also drives a display or that another"
        " program uses; the core leaves the rest free. Default: all of the smallest used card",
    )
    p.add_argument("--table-cache", type=Path, help="a directory that keeps the model's tensor table between starts")
    p.add_argument(
        "--swapout-limit-mib",
        type=float,
        help="fail a load or wake that makes the host swap out more than this (ERR -); default: report it only",
    )
    p.add_argument("--deterministic", action="store_true", help="ADR-0016's switches, for level-6 tests")
    p.add_argument(
        "--draft-dir",
        type=Path,
        help="the drafter, a directory or a file; default: the one the model finds beside the model file",
    )
    p.add_argument("--no-draft", action="store_true", help="decode without the draft layer")
    p.add_argument(
        "--vision",
        type=Path,
        help="the image encoder's file; default: the one the model finds beside the model file, when there is one",
    )
    p.add_argument("--no-vision", action="store_true", help="read no images")
    p.add_argument("--prompt-budget-ms", type=float, default=SchedulerOptions().prompt_budget_ms)
    p.add_argument("--decode-share", type=float, default=SchedulerOptions().decode_share)
    p.add_argument("--chunk-rows", type=int, default=SchedulerOptions().chunk_rows)
    p.add_argument("--realtime", action="store_true", help="the mock sleeps for the step times it reports")
    p.add_argument("--log-level", default="WARNING")
    args = p.parse_args(argv)
    if args.backend == "native" and args.model is None:
        p.error("the native backend needs --model")
    if args.model is None and args.arch is None:
        p.error("give --model or --arch")
    if not (math.isfinite(args.kv_disk_gib) and args.kv_disk_gib > 0):
        p.error("--kv-disk-gib must be a positive number")
    return args


def _reader(stream: TextIO, commands: queue.Queue[protocol.Command]) -> None:
    """A line that does not parse is the front end's bug, not a request's: it is logged and skipped."""
    for line in stream:
        if not line.strip():
            continue
        try:
            commands.put(protocol.parse_command(line))
        except protocol.ProtocolError as exc:
            log.error("bad command: %s", exc)
    commands.put(protocol.Quit())


def read_image(img: protocol.Img) -> Image:
    """An IMG line's image or frame pair, its pixels read from the front end's file now."""
    if img.frames not in (1, 2):
        raise ValueError(f"an image has 1 frame or 2, not {img.frames}")
    size = img.grid_h * img.grid_w * img.frames * IMAGE_PATCH_BYTES
    with Path(img.path).open("rb") as f:
        pixels = f.read(size + 1)
    if len(pixels) != size:
        raise ValueError(f"{img.path} holds {len(pixels)} bytes, not {size}")
    image = Image(img.first, img.grid_h, img.grid_w, pixels, img.frames)
    image.check()
    return image


def _writer(stream: TextIO, events: queue.Queue[protocol.Event | None]) -> None:
    while (event := events.get()) is not None:
        stream.write(event.encode() + "\n")
        if events.empty():
            stream.flush()
    stream.flush()


def read_cost(file: Path | None) -> CostModel | None:
    """The cost model kept in `file`, or None if there is none to use."""
    if file is None:
        return None
    try:
        cost = CostModel.from_dict(json.loads(file.read_text()))
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError) as exc:
        log.info("the cost model in %s is not used: %s", file, exc)
        return None
    log.info("cost model from %s: %.2f ms a row, %.1f ms a chunk", file, cost.row_ms, cost.chunk_ms)
    return cost


def write_cost(file: Path | None, cost: CostModel) -> None:
    """The cost model to `file`, replaced whole. A failure is logged only."""
    if file is None:
        return
    try:
        file.parent.mkdir(parents=True, exist_ok=True)
        tmp = file.with_name(f"{file.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(cost.to_dict()) + "\n")
        tmp.replace(file)
    except OSError as exc:
        log.warning("the cost model was not written to %s: %s", file, exc)


def serve(
    engine: Engine,
    config: OpenConfig,
    *,
    rule: CheckpointRule,
    options: SchedulerOptions,
    stdin: TextIO,
    stdout: TextIO,
    info: Callable[[], dict[str, str]] = dict,
    swapout_limit_mib: float | None = None,
    fit_report: Callable[[EngineFacts], tuple[list[fit.Row], list[str]]] | None = None,
    cost_file: Path | None = None,
    swap_watch: SwapWatch | None = None,
    disk: Callable[[EngineFacts], DiskTier] | None = None,
) -> int:
    """`disk` makes the disk tier for the loaded engine; it outlives each sleep's scheduler."""
    swap_watch = swap_watch or SwapWatch()
    events: queue.Queue[protocol.Event | None] = queue.Queue()
    commands: queue.Queue[protocol.Command] = queue.Queue()
    writer = threading.Thread(target=_writer, args=(stdout, events), name="protocol-writer", daemon=True)
    writer.start()

    def loaded(facts: EngineFacts, load: Load) -> str | None:
        """INFO and READY for a load; or, past the swap-out limit, the reason to fail."""
        measured = load.facts()
        pages = int(measured.get("pswpout", "0"))
        if swapout_limit_mib is not None and pages * 4096 > swapout_limit_mib * 2**20:
            return f"the host swapped out {pages * 4096 / 2**20:.0f} MiB while loading, over {swapout_limit_mib:g}"
        rows, notes = fit_report(facts) if fit_report is not None else ([], [])
        if rows:
            fit.write(rows, notes)
        facts_info = {
            "version": facts.version,
            "cards": str(facts.cards),
            "slots": str(facts.slots),
            "max_context": str(facts.max_context),
            "pages": str(facts.pages),
            "checkpoints": str(facts.checkpoints),
            "experts_cached": str(facts.experts_cached),
            "pid": str(os.getpid()),
            "timing_fd": str(facts.timing_fd),
            "image_tokens_max": str(facts.image_tokens_max),
            **measured,
            **info(),
            **fit.info(rows),
        }
        events.put(protocol.Info(facts_info))
        events.put(protocol.Ready(facts.max_context, facts.slots))
        return None

    load = Load()
    try:
        facts = engine.open(config)
    except EngineError as exc:
        events.put(protocol.Error(None, f"open failed: {exc}"))
        events.put(None)
        writer.join()
        return 1
    if (failure := loaded(facts, load)) is not None:
        engine.close()
        events.put(protocol.Error(None, failure))
        events.put(None)
        writer.join()
        return 1
    reader = threading.Thread(target=_reader, args=(stdin, commands), name="protocol-reader", daemon=True)
    reader.start()
    tier = disk(facts) if disk is not None else None
    scheduler = Scheduler(engine, facts, options, rule, cost=read_cost(cost_file), disk=tier)
    images: dict[int, list[Image]] = {}
    """Each request's images from its IMG lines, until its GEN."""
    bad_images: dict[int, str] = {}
    state = State.AWAKE
    sleep_t0 = 0.0
    deadline = 0.0
    cancelled = False
    wake_after = False
    status = 0
    swap_watch.start()
    try:
        while True:
            idle_wait = scheduler.idle and not (state is State.AWAKE and scheduler.can_write_ahead)
            try:
                command = commands.get(timeout=0.5) if idle_wait else commands.get_nowait()
            except queue.Empty:
                command = None
            quit_now = False
            wake_now = False
            gather = scheduler.idle
            while command is not None:
                match command:
                    case protocol.Img(rid=rid):
                        try:
                            images.setdefault(rid, []).append(read_image(command))
                        except (OSError, ValueError) as exc:
                            bad_images.setdefault(rid, f"image {len(images.get(rid, []))}: {exc}")
                    case protocol.Gen(rid=rid) if state is not State.AWAKE:
                        images.pop(rid, None)
                        bad_images.pop(rid, None)
                        why = "asleep" if state is State.ASLEEP else "going to sleep"
                        events.put(protocol.Error(rid, f"the engine is {why}"))
                    case protocol.Gen(rid=rid):
                        ims = tuple(images.pop(rid, ()))
                        if (problem := bad_images.pop(rid, None)) is not None:
                            events.put(protocol.Error(rid, problem))
                        else:
                            for e in scheduler.add(command, images=ims):
                                events.put(e)
                    case protocol.Stop(rid=rid):
                        for e in scheduler.cancel(rid):
                            events.put(e)
                    case protocol.Stats():
                        report = scheduler.report()
                        # Major faults: pages read back from swap or from a file, an unlocked arena's among them.
                        report["major_faults"] = str(resource.getrusage(resource.RUSAGE_SELF).ru_majflt)
                        if swap_watch.pages is not None:
                            report["swapped_out_pages"] = str(swap_watch.pages)
                        events.put(protocol.StatsReport(report))
                    case protocol.Sleep(drain_ms=drain_ms) if state is State.AWAKE:
                        state, sleep_t0, cancelled, wake_after = State.DRAINING, time.monotonic(), False, False
                        deadline = sleep_t0 + drain_ms / 1e3
                        for e in scheduler.refuse_waiting("the engine is going to sleep"):
                            events.put(e)
                    case protocol.Sleep():
                        if state is State.ASLEEP:
                            events.put(protocol.Asleep(0.0))
                    case protocol.Wake():
                        match state:
                            case State.ASLEEP:
                                wake_now = True
                            case State.DRAINING:
                                wake_after = True
                            case State.AWAKE:
                                events.put(protocol.Ready(facts.max_context, facts.slots))
                    case protocol.Quit():
                        quit_now = True
                wait = gather and isinstance(command, protocol.Gen)
                try:
                    command = commands.get(timeout=GATHER_S) if wait else commands.get_nowait()
                except queue.Empty:
                    command = None
            if quit_now:
                if state is not State.ASLEEP:  # draining for a sleep, the cards are still up
                    write_all(scheduler)
                break
            if state is State.DRAINING:
                if not scheduler.idle and not cancelled and time.monotonic() >= deadline:
                    cancelled = True
                    for rid in list(scheduler.by_rid):
                        for e in scheduler.cancel(rid):
                            events.put(e)
                if scheduler.idle:
                    write_all(scheduler)
                    engine.sleep()
                    write_cost(cost_file, scheduler.cost)
                    state = State.ASLEEP
                    events.put(protocol.Asleep((time.monotonic() - sleep_t0) * 1e3))
                    wake_now = wake_after
            if wake_now:
                load = Load()
                facts = engine.wake()
                if (failure := loaded(facts, load)) is not None:
                    raise RuntimeError(failure)
                scheduler = Scheduler(engine, facts, options, rule, cost=read_cost(cost_file), disk=tier)
                state = State.AWAKE
            if not scheduler.idle:
                for e in scheduler.tick(0.002):
                    events.put(e)
            elif state is State.AWAKE and commands.empty():
                scheduler.write_ahead()  # one checkpoint at a time, so a request that comes waits for one at most
    except Exception as exc:  # every failure ends the process with ERR -, so the front end restarts it
        log.exception("engine failed")
        events.put(protocol.Error(None, str(exc)))
        status = 1
    finally:
        swap_watch.stop()
        if state is not State.ASLEEP:  # asleep, it was written at the sleep
            write_cost(cost_file, scheduler.cost)
        # A stuck queue never finishes, and closing would wait on it. The process is ending, so the kernel frees the
        # cards.
        if not engine.queue_stuck():
            try:
                engine.close()
            except EngineError:
                log.exception("close failed")
        events.put(None)
        writer.join(FAILED_WRITE_S if status else None)
    return status


def card_memory(reported: list[int], limit_gib: float | None) -> int | None:
    """The memory the plan gives each card: the smallest card's, or `--card-memory` when that is less (the core keeps
    to it through card_reserve). None: no cards were read and no limit is set."""
    limit = round(limit_gib * GIB) if limit_gib is not None else None
    sizes = [*reported, *([limit] if limit is not None else [])]
    return min(sizes) if sizes else None


def card_reserve(reported: list[int], limit_gib: float | None) -> int:
    """The device memory the core leaves free on each card so that it takes at most `--card-memory`: its own reserve
    and what the largest card has beyond the limit. 0: the core's default."""
    if limit_gib is None or not reported:
        return 0
    over = max(reported) - round(limit_gib * GIB)
    return CORE_RESERVE + over if over > 0 else 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=args.log_level, stream=sys.stderr, format="%(asctime)s %(name)s %(message)s")
    native = args.backend == "native"
    # Only the native backend reads the host and the cards; the mock and the reference plan for the test machine with
    # no host limit.
    the_host = host.read() if native else None
    cards: list[host.Card] = []
    if native:
        from engine.api.native import cards as read_cards  # noqa: PLC0415

        try:
            cards = [host.slot_link(c) for c in read_cards()]
        except EngineError as exc:
            print(protocol.Error(None, f"cards: {exc}").encode(), flush=True)
            return 1
    if len(cards) > abi.MAX_CARDS:
        print(protocol.Error(None, abi.too_many_cards_error(len(cards))).encode(), flush=True)
        return 1
    arch = args.arch if args.model is None else file_family(args.model, args.arch, args.table_cache)
    model = model_module(arch)
    used = cards
    card_size = card_memory([c.memory for c in used], args.card_memory)
    if card_size is None and not native:
        from engine.api.mock import CARD_MEMORY  # noqa: PLC0415

        card_size = CARD_MEMORY
    limit_bytes = round(args.card_memory * GIB) if args.card_memory is not None else None
    per_card_vram = tuple(min(c.memory, limit_bytes) if limit_bytes is not None else c.memory for c in used)
    options = PlanOptions(
        cards=len(used) if used else 2,
        usable_vram=card_size,
        card_vram=per_card_vram,
        slots=args.slots,
        context=args.context,
        checkpoints=args.checkpoints,
        kv_tokens=args.kv_tokens,
        host_memory=the_host.memory_limit if the_host is not None else None,
        ram_max=round(args.ram_max * GIB) if args.ram_max is not None else None,
        hugetlb_pool=hugetlb_pool(args.hugepages and native, the_host),
    )
    if the_host is not None and the_host.huge_page_size:
        options = dataclasses.replace(options, huge_page=the_host.huge_page_size)
    draft: Path | None = None
    if native and not args.no_draft and args.model is not None:
        draft = args.draft_dir or model.draft_dir(args.model, args.table_cache)
    workers: dict[str, int] = {}
    if the_host is not None:
        n, source = the_host.cpu_workers()
        workers["cpu_workers"] = n
        log.info("CPU workers: %d, bounded by %s (ENGINE_CPU_WORKERS overrides)", n, source)
    vision = (
        None if args.no_vision or not native or args.model is None else args.vision or model.vision_file(args.model)
    )
    # The core's working memory from an earlier load with the same options, in place of the estimate. It is kept
    # beside the draft layer's cache.
    working: Path | None = None
    cost: Path | None = None
    if native and (cache := cache_dir()) and args.model is not None:
        working = working_file(
            Path(cache), args.model, options, f"draft={draft} vision={vision} deterministic={args.deterministic}"
        )
        # The scheduler's cost model, under the same key: its times follow the model file, the engine and the options.
        cost = working.with_name(f"cost-{working.name.removeprefix('working-')}")
        if (kept := read_working(working)) is not None:
            options = dataclasses.replace(options, working_per_card=kept)
    try:
        config, plan = model.open_config(
            args.model if native else None, options, args.deterministic, draft, args.table_cache, **workers
        )
        mem_total = the_host.mem_total if the_host is not None else None
        in_ram, ngram_huge = ngram_placement(args.ngram_ram, plan, mem_total) if native else (False, 0)
        if in_ram or ngram_huge:
            options = dataclasses.replace(options, ngram_in_ram=in_ram, ngram_hugetlb=ngram_huge)
            config, plan = model.open_config(
                args.model, options, args.deterministic, draft, args.table_cache, **workers
            )
    except PlanError as exc:
        print(protocol.Error(None, f"memory plan: {exc}").encode(), flush=True)
        return 1
    if options.hugetlb_pool is not None:
        config = dataclasses.replace(config, hugetlb_arena=True)
        if (short := plan.arena_bytes - plan.arena_reserved_bytes) > 0:
            log.warning(
                "--hugepages: the reserved huge pages hold %.1f of the arena's %.1f GiB; the other %.1f GiB is in"
                " ordinary memory. Raise vm.nr_hugepages to hold it all",
                plan.arena_reserved_bytes / GIB,
                plan.arena_bytes / GIB,
                short / GIB,
            )
        if options.ngram_hugetlb:
            log.info(
                "--hugepages: %.1f GiB of reserved huge pages for the n-gram %s, after %.1f GiB kept for the arena",
                options.ngram_hugetlb / GIB,
                "table" if options.ngram_in_ram else f"cache, {plan.ngram_cache_rows:,} rows",
                plan.arena_hugetlb_claim / GIB,
            )
    if reserve := card_reserve([c.memory for c in used], args.card_memory):
        config = dataclasses.replace(config, reserve_bytes=reserve)
    if vision is not None:
        config = dataclasses.replace(config, vision_path=str(vision))
    sched = SchedulerOptions(
        prompt_budget_ms=args.prompt_budget_ms, decode_share=args.decode_share, chunk_rows=args.chunk_rows
    )
    rule: CheckpointRule = model.checkpoint_rule(args.model if native else None, args.table_cache)
    engine = make_engine(args.backend, args.realtime, arch)
    status = serve(
        engine,
        config,
        rule=rule,
        options=sched,
        stdin=sys.stdin,
        stdout=sys.stdout,
        info=lambda: {"backend": args.backend, "arch": arch, "experts_planned": str(plan.experts_per_layer)},
        swapout_limit_mib=args.swapout_limit_mib,
        fit_report=(lambda facts: report(the_host, cards, plan, config.cpu_workers, facts, working=working))
        if the_host is not None
        else None,
        cost_file=cost,
        disk=(
            (
                lambda facts: DiskTier(
                    args.kv_disk,
                    disk_identity(args.model if native else None, facts),
                    round(args.kv_disk_gib * GIB),
                )
            )
            if args.kv_disk is not None
            else None
        ),
    )
    # A stuck queue makes the driver's teardown at a normal exit wait forever, so the process skips it. serve has
    # flushed the protocol's lines by now. Otherwise the process exits normally: the teardown stops the driver's loop on
    # each card's copy engine, and a process that ends with one running can leave that copy engine unable to run new
    # work, so the next start hangs on its first copy
    # (docs/measurements/MEASUREMENTS.md#2026-11-06-copy-engine-stuck-after-exit).
    if engine.queue_stuck():
        os._exit(status)
    return status


def write_all(scheduler: Scheduler) -> None:
    """Before a sleep or an exit, which drop the checkpoints: every one not on disk yet goes there."""
    t0 = time.monotonic()
    if n := scheduler.write_all():
        log.info("disk tier: %d checkpoints written in %.1f s", n, time.monotonic() - t0)


def disk_identity(model: Path | None, facts: EngineFacts) -> str:
    """The disk tier's subfolder for any shard of a model, engine version, card layout and context length.
    With no model file, only those engine facts name it. Raise OSError if a model shard cannot be read."""
    layout = f"{facts.version}-{facts.cards}-{facts.max_context}-{facts.checkpoint_layout:x}"
    if model is None:
        return layout
    first, *rest = shard_paths(model)
    stamps: list[str] = []
    for p in (first, *rest):
        st = p.stat()
        stamp = f"{p.resolve()}|{st.st_size}|{st.st_mtime_ns}"
        if rest:
            # A replacement PLE shard can have the old table's size and modification time.
            stamp += f"|{st.st_ino}|{st.st_ctime_ns}"
        stamps.append(stamp)
    key = "|".join([*stamps, layout])
    return f"{first.stem}-{hashlib.blake2b(key.encode(), digest_size=8).hexdigest()}"


def cache_dir() -> str | None:
    """`ENGINE_CACHE_DIR`, or `ENGINE_MTP_CACHE_DIR` (its old name) while that is unset, as the core reads them."""
    if d := os.environ.get("ENGINE_CACHE_DIR"):
        return d
    if d := os.environ.get("ENGINE_MTP_CACHE_DIR"):
        log.warning("ENGINE_MTP_CACHE_DIR is the old name of ENGINE_CACHE_DIR")
        return d
    return None


def report(
    the_host: host.Host,
    cards: list[host.Card],
    plan: MemoryPlan,
    workers: int,
    facts: EngineFacts,
    *,
    working: Path | None = None,
) -> tuple[list[fit.Row], list[str]]:
    """The fit report after a load: the cards, the host and the CPU, with the core's figures. The core's working
    memory per card is kept in `working` for the next start's plan."""
    working_core = plan.working_from(min(facts.expert_budget)) if facts.expert_budget else None
    if working is not None and working_core is not None and working_core > 0:
        write_working(working, working_core)
    rows = (
        fit.card_rows(cards, plan, facts.experts_cached, working_core, experts_floor=facts.experts_floor)
        + fit.host_rows(the_host, plan, facts.host_pinned, fit.rss())
        + fit.cpu_rows(the_host, workers, facts.host_read_bytes_per_s)
        + fit.storage_rows(plan, facts)
        + fit.tier_rows(plan, facts.experts_cached, fit.anon_huge_pages() if plan.tiers is not None else None)
    )
    comparable = facts.experts_floor if facts.experts_floor is not None else facts.experts_cached
    notes = (
        fit.card_notes(plan, comparable, working_core)
        + fit.notes(the_host, bool(os.environ.get("ENGINE_UNLOCKED_ARENA")))
        + fit.storage_notes(facts)
    )
    return rows, notes
