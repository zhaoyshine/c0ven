"""The engine's interface, as the control plane sees it (DESIGN.md, section 3).

Three implementations stand behind it (ADR-0022, item 6): the native core through `engine_api.h`
(`native.py`), a mock in Python (`mock.py`) and a reference that replays llama.cpp's recorded output
(`reference.py`). The types here are plain Python; `abi.py` turns them into the header's structs.

The order rule: `submit`, `checkpoint`, `restore` and `drop` take effect in the order they are called. A
checkpoint called after a plan is taken after that plan's work and before the next plan's. So the scheduler can
end a prompt span at a checkpoint position, call `checkpoint`, and submit the next span without waiting.

Between plans the core keeps running: slots in decode go on decoding, step after step, with no plan submitted.
A plan carries only changes.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Protocol

import numpy as np
import numpy.typing as npt

PAGE_CELLS = 4
"""Cells per KV page: one indexer block (DESIGN.md, section 4). Also in the layout header the core and kernels share."""

MAX_SLOTS = 16
MAX_PROMPT_SPANS = 8
WINDOW_ROWS = 64
"""The default of StepPlan.window_rows (the core's kWindowPrompt): a prompt piece of at most that many rows is read as
decode windows, without the prompt path's staging of the layers' uncached experts."""
PROMPT_RUNS = 4
"""The longer pieces of each four prompt spans of a plan, in order, are read as one chunk, the experts staged once for
all their rows (the core's PROMPT_MAX_RUNS and pieces a plan)."""
MAX_PAGE_CHANGES = 2048
"""Page changes a plan carries at most: a whole 4,352-row chunk's 1,088 pages with room for the writing slots'
batches (SchedulerOptions.decode_batch). The core copies any count; each plan's changes cost it one write of the
page tables (ADR-0033)."""


class EngineError(RuntimeError):
    """A call returned an error code."""

    def __init__(self, code: ErrorCode, message: str) -> None:
        super().__init__(f"{code.name}: {message}")
        self.code = code


class ErrorCode(IntEnum):
    OK = 0
    INVALID_ARGUMENT = 1
    WRONG_STATE = 2
    OUT_OF_MEMORY = 3
    DEVICE_LOST = 4
    IO = 5
    ABI_MISMATCH = 6
    INTERNAL = 7


class EventKind(IntEnum):
    TOKEN = 1
    """`a` the token, `b` its position. A slot's first token follows the last row of its prompt."""
    PROMPT_DONE = 2
    """A prompt span finished: `a` the positions now in the slot's state, `b` the span's row count."""
    FINISHED = 3
    """The slot stopped and left decode: `a` a FinishReason. The slot stays admitted until `release`."""
    STEP_DONE = 4
    """`a` decoding slots, `b` prompt rows, `c` the passes of the prompt path (a prompt piece longer than the plan's
    window_rows is one; pieces read as windows are none), `t_ns` the step's time on the cards."""
    CHECKPOINT_DONE = 5
    """`a` the checkpoint id."""
    STALLED = 6
    """The slot reached a position whose page was not assigned yet; it waits, and resumes when one is."""
    ERROR = 7
    """`a` an ErrorCode. `slot` is the slot, or NO_SLOT for the engine as a whole."""


NO_SLOT = 0xFFFFFFFF


class FinishReason(IntEnum):
    EOS = 1
    LENGTH = 2
    CANCELLED = 3


class SplitKind(IntEnum):
    """How a tensor is laid over the two cards (ADR-0023). The model's rules are in models/<arch>/split.py."""

    WHOLE = 0
    """Both cards hold all of it."""
    ROWS = 1
    """Each card holds half the output rows."""
    COLUMNS = 2
    """Each card holds half the input columns, giving partial sums that an exchange adds."""
    EXPERT_ROWS = 3
    """Routed experts: each cached expert's output rows are halved; misses stay whole in the host arena."""
    EXPERT_COLUMNS = 4
    """Routed experts' down projection: each card takes the input columns matching its half of gate and up."""
    FILE = 5
    """Read from the file on demand, never loaded: the n-gram table (ADR-0015)."""


class PageOp(IntEnum):
    ASSIGN = 0
    """Logical page `logical` of `slot` is physical page `physical`."""
    COPY = 1
    """Copy the first `cells` cells of physical page `source` into `physical`, then assign it as ASSIGN does.
    For the partial last page of a reused prefix."""
    UNASSIGN = 2
    """Logical page `logical` of `slot` and every page after it are no longer mapped."""


@dataclass(frozen=True, slots=True)
class Tensor:
    name: str
    ggml_type: int
    shard: int
    offset: int
    nbytes: int
    shape: tuple[int, ...]
    split: SplitKind
    layer: int
    """-1 for tensors outside the layers."""


@dataclass(frozen=True, slots=True)
class OpenConfig:
    """What `open` is given: the files, the tensor table and the memory plan, all decided in Python."""

    shard_paths: tuple[str, ...]
    tensors: tuple[Tensor, ...]
    slots: int
    max_context: int
    pages: int
    checkpoints: int
    kv_resident_cells: int
    experts_cached: int
    cpu_workers: int
    eos_ids: tuple[int, ...]
    vocab_size: int
    deterministic: bool = False
    """ADR-0016's switches: no PCIe share of the misses, no adaptive swaps, no prefetching."""
    draft_dir: str = ""
    """The drafter, a directory or a file as the model's setup finds it (models/<arch>/setup.py); empty: no
    drafting."""
    vision_path: str = ""
    """The image encoder's file (the mmproj GGUF, spec/MODEL_VISION.md); empty: no images."""
    ngram_in_ram: bool = False
    """Read the whole n-gram table into RAM at open, and serve every row from it."""
    reserve_bytes: int = 0
    """Device memory each card leaves free beyond what the engine counts; 0: the core's default, CORE_RESERVE."""
    hugetlb_arena: bool = False
    """The expert arena in the host's reserved huge pages (`vm.nr_hugepages`) while they last, the rest in the
    process's own memory."""
    ngram_hugetlb: int = 0
    """Bytes of the host's reserved huge pages for the n-gram table, a multiple of their size: with ngram_in_ram its
    first part, otherwise its row cache, as many rows as they hold. If the core cannot map them, the table is read from
    the file with the default cache. 0: none."""
    max_cards: int = 0
    """Cards to use (1 to ENGINE_MAX_CARDS); 0 lets the core use up to ENGINE_MAX_CARDS."""


@dataclass(frozen=True, slots=True)
class EngineFacts:
    """What `open` reports."""

    cards: int
    slots: int
    max_context: int
    pages: int
    checkpoints: int
    experts_cached: int
    vram_used: tuple[int, ...]
    vram_free: tuple[int, ...]
    host_pinned: int
    timing_fd: int
    """The memfd of the timing region, for the attach tool (DESIGN.md, section 7); -1 if none."""
    version: str
    image_tokens_max: int = 0
    """The most tokens an image may have; 0: no images."""
    host_read_bytes_per_s: float = 0.0
    """The CPU workers' read of the host's expert arena at the load, bytes a second; 0: not measured."""
    loader_threads: int = 0
    loader_bytes_per_s: float = 0.0
    ngram_in_ram: bool = False
    ngram_read_us: float = 0.0
    """One 4 KiB row read from the file, microseconds; 0 with the table in RAM."""
    ngram_cache_rows: int = 0
    """The rows the n-gram table's cache holds; 0: not reported."""
    ngram_huge_bytes: int = 0
    """The n-gram table's or its cache's bytes in reserved huge pages."""
    copy_bytes_per_s: tuple[float, ...] = ()
    """Each card's copy engine reading pinned host memory, bytes a second."""
    expert_budget: tuple[int, ...] = ()
    """Per card, the device memory the core had left for the expert cache at load; empty without cards."""
    fetch_rows: int = 0
    """The most rows a prompt chunk may have and still fetch only the uncached experts its router picks; a longer one
    copies every uncached expert. 0: every chunk is staged one way."""
    decode_weight: int = 0
    """What a decode token is worth in prompt rows when the scheduler sizes a prompt piece beside writers. 0: decode
    does not count."""
    page_classes: int = 0
    """KV page pool classes (p % page_classes == logical % page_classes); 0 falls back to max(1, cards)."""
    checkpoint_layout: int = 0
    """Opaque card-layout identifier for saved KV pages and slot state; zero for a fixed layout."""
    experts_floor: int | None = None
    """Experts per layer the core keeps room for with the whole KV pool backed; None: not reported."""


IMAGE_PATCH_BYTES = 768

CORE_RESERVE = 2**30
"""The device memory per card the core does not count on, by default (engine_config.reserve_bytes)."""
"""One frame of a patch: 16 x 16 pixels, 8-bit RGB, channel, row, column (spec/MODEL_VISION.md, section 2.2)."""


@dataclass(frozen=True, slots=True)
class Image:
    """An image, or a pair of a video's frames, in a prompt: its block of tokens starts at prompt index `first`;
    `pixels` holds its grid_h x grid_w patches in the encoder's order (merge windows row-major, each window's four
    patches row-major), each `frames` x 768 bytes, frame by frame. `frames` is 1 for a still image, whose block holds
    `<|image_pad|>`, and 2 for a frame pair, whose block holds `<|video_pad|>` (spec/MODEL_VISION.md, section 6)."""

    first: int
    grid_h: int
    grid_w: int
    pixels: bytes = field(repr=False)
    frames: int = 1

    @property
    def tokens(self) -> int:
        return (self.grid_h // 2) * (self.grid_w // 2)

    def check(self) -> None:
        if self.grid_h <= 0 or self.grid_w <= 0 or self.grid_h % 2 or self.grid_w % 2:
            raise ValueError(f"an image's grid must be even and not empty, not {self.grid_h} x {self.grid_w}")
        if self.frames not in (1, 2):
            raise ValueError(f"an image has 1 frame or 2, not {self.frames}")
        if len(self.pixels) != self.grid_h * self.grid_w * self.frames * IMAGE_PATCH_BYTES:
            raise ValueError(
                f"{len(self.pixels)} bytes of pixels for {self.grid_h} x {self.grid_w} patches of "
                f"{self.frames} frame(s)"
            )

    def digest(self) -> int:
        """A 62-bit digest of the grid, the frames and the pixels, for prefix keys."""
        h = hashlib.blake2b(digest_size=8)
        h.update(f"{self.grid_h}x{self.grid_w}x{self.frames}:".encode())
        h.update(self.pixels)
        return int.from_bytes(h.digest(), "little") >> 2


def prefix_key(prompt: tuple[int, ...], images: tuple[Image, ...]) -> tuple[int, ...]:
    """The prompt as prefix caches compare it: each image's tokens become one negative number from its digest, so two
    prompts share a prefix only where their images are the same."""
    if not images:
        return prompt
    key = list(prompt)
    for im in images:
        mark = -1 - im.digest()
        key[im.first : im.first + im.tokens] = [mark] * im.tokens
    return tuple(key)


@dataclass(frozen=True, slots=True)
class SlotSettings:
    temperature: float
    top_p: float
    top_k: int
    min_p: float
    penalty_last_n: int
    penalty_repeat: float
    penalty_freq: float
    penalty_present: float
    seed: int
    max_new: int


@dataclass(frozen=True, slots=True)
class PromptSpan:
    slot: int
    first: int
    """The first prompt position in this span."""
    count: int
    last: bool
    """The span ends the prompt: the cards sample the slot's first token and it joins decode."""


@dataclass(frozen=True, slots=True)
class PageChange:
    op: PageOp
    slot: int
    logical: int
    physical: int = 0
    source: int = 0
    cells: int = 0


@dataclass(slots=True)
class StepPlan:
    """The only thing that crosses from the control plane to the data plane (DESIGN.md, section 1)."""

    serial: int
    prompt: list[PromptSpan] = field(default_factory=lambda: [])
    pages: list[PageChange] = field(default_factory=lambda: [])
    stop: list[int] = field(default_factory=lambda: [])
    """Slots to stop now; each answers with FINISHED, CANCELLED."""
    kv_free: int = 0
    """The pages at the top of the pool nothing holds, after `pages`: the engine may lend their memory to the expert
    cache until a plan maps them again (`include/engine_api.h`)."""
    window_rows: int = 0
    """Prompt spans of at most this many rows, with no image, are read as decode windows; 0: WINDOW_ROWS."""

    def check(self) -> None:
        if len(self.prompt) > MAX_PROMPT_SPANS:
            raise EngineError(ErrorCode.INVALID_ARGUMENT, f"{len(self.prompt)} prompt spans > {MAX_PROMPT_SPANS}")
        if len(self.pages) > MAX_PAGE_CHANGES:
            raise EngineError(ErrorCode.INVALID_ARGUMENT, f"{len(self.pages)} page changes > {MAX_PAGE_CHANGES}")
        if len(self.stop) > MAX_SLOTS:
            raise EngineError(ErrorCode.INVALID_ARGUMENT, f"{len(self.stop)} stops > {MAX_SLOTS}")

    @property
    def empty(self) -> bool:
        return not (self.prompt or self.pages or self.stop)


@dataclass(frozen=True, slots=True)
class Event:
    kind: EventKind
    slot: int
    step: int
    a: int = 0
    b: int = 0
    t_ns: int = 0
    c: int = 0


TIMING_DTYPE = np.dtype(
    [
        ("t", "<u8"),
        ("duration", "<u8"),
        ("step", "<u4"),
        ("stage", "<u2"),
        ("thread", "<u2"),
        ("aux", "<u4"),
        ("pad", "<u4"),
    ]
)
"""One timing record, 32 bytes (DESIGN.md, section 7). `t` and `duration` are in nanoseconds once the core has lined
the clocks up."""

type TimingRecords = npt.NDArray[np.void]


@dataclass(frozen=True, slots=True)
class EngineStats:
    """The engine's counters since open, `engine_stats` field for field (DESIGN.md, section 7): sums over everything
    the engine ran, times in nanoseconds. A reader differences two snapshots. The mock fills what it has."""

    up_ns: int = 0
    plans: int = 0
    busy_ns: int = 0
    prompt_chunks: int = 0
    prompt_rows: int = 0
    prompt_ns: int = 0
    window_pieces: int = 0
    window_rows: int = 0
    window_ns: int = 0
    steps: int = 0
    """Decode steps that verified no drafts."""
    step_rows: int = 0
    step_ns: int = 0
    step_misses: int = 0
    """Experts the CPU computed in them."""
    step_layers_missed: int = 0
    undrafted_steps: int = 0
    """Of the steps, with drafting on, those whose rows were all writing: no slot had a draft to verify."""
    rounds: int = 0
    """Draft rounds: windows verifying drafts, of one slot or several."""
    round_rows: int = 0
    round_ns: int = 0
    round_misses: int = 0
    round_layers_missed: int = 0
    layer_runs: int = 0
    """A slot's run in a round with the draft layer's drafts; `layer_drafts` verified, `layer_accepted` accepted."""
    layer_drafts: int = 0
    layer_accepted: int = 0
    layer_ns: int = 0
    """The rounds' time by the source of a lone slot's drafts; a round of several slots counts to the layer."""
    lookup_runs: int = 0
    """The same for drafts from the slot's own tokens (ADR-0041)."""
    lookup_drafts: int = 0
    lookup_accepted: int = 0
    lookup_ns: int = 0
    swap_rounds: int = 0
    swaps: int = 0
    swap_ns: int = 0
    stalls: int = 0
    checkpoints_taken: int = 0
    restores: int = 0
    ngram_rows: int = 0
    """The n-gram table's rows asked for, those its cache served, and those read from the SSD (ADR-0015)."""
    ngram_hits: int = 0
    ngram_reads: int = 0
    experts_cached: int = 0
    """Per layer at the last plan's end, the mean over the layers; `experts_floor` the fewest the load keeps room
    for, whatever the KV pool holds (ADR-0045)."""
    experts_floor: int = 0
    idle_rounds: int = 0
    """Of the swap rounds, those run while no plan came."""
    reading_steps: int = 0
    """Of the undrafted steps, those run while another slot read its prompt."""
    reading_rounds: int = 0
    """Of the rounds, those run while another slot read its prompt (ADR-0071)."""
    draft_passes: int = 0
    """What a plan's decode did after its step or round, the draft layer's pass and the sampling: how many and their
    time, `draft_ns`."""
    draft_ns: int = 0
    layer_drafts_1: int = 0
    """Of `layer_drafts`, those verified at position n of the slot's run, n from 1 to 7; `layer_accepted_n` of
    `layer_accepted` the same. `layer_accepted_n / layer_drafts_n` is the share of runs that verified n drafts whose
    first n were all accepted."""
    layer_drafts_2: int = 0
    layer_drafts_3: int = 0
    layer_drafts_4: int = 0
    layer_drafts_5: int = 0
    layer_drafts_6: int = 0
    layer_drafts_7: int = 0
    layer_accepted_1: int = 0
    layer_accepted_2: int = 0
    layer_accepted_3: int = 0
    layer_accepted_4: int = 0
    layer_accepted_5: int = 0
    layer_accepted_6: int = 0
    layer_accepted_7: int = 0
    layer_stop_max: int = 0
    """Of `layer_runs`, those whose drafting reached `draft_max`; `layer_stop_share` those that reached the fewer
    drafts the round's share gave the slot, or whose window held fewer rows than its drafts; `layer_stop_p` those that
    stopped at a draft below `draft_min_p`; `layer_stop_choice` those that reached the fewer drafts the core chose for
    a round of several writing slots, below the slot's share of the rows. The rest stopped at the context's end or the
    slot's pages."""
    layer_stop_share: int = 0
    layer_stop_p: int = 0
    layer_stop_choice: int = 0


@dataclass(frozen=True, slots=True)
class SlotStats:
    """One slot's decode counters since admit, `engine_slot_stats` field for field: its own tokens, not its prompt."""

    steps: int = 0
    """Decode steps and rounds that fed it one of its own tokens."""
    rounds: int = 0
    """Of them, draft rounds; `drafts` verified for it, `accepted` accepted."""
    drafts: int = 0
    accepted: int = 0
    lookup_rounds: int = 0
    """Of the rounds, those with drafts from its own tokens."""
    lookup_drafts: int = 0
    lookup_accepted: int = 0


class TimingStage(IntEnum):
    """What a timing record measures: its `stage` field."""

    STEP = 0
    """A whole step on the cards; `aux` its prompt rows."""
    CARD_WORK = 1
    EXCHANGE = 2
    CPU_MISS = 3
    FLAG_WAIT = 4
    NGRAM = 5
    """The host's n-gram rows for the next step (DESIGN.md, section 2)."""
    SUBMIT = 6
    POLL = 7


class Engine(Protocol):
    def open(self, config: OpenConfig) -> EngineFacts: ...
    def admit(
        self,
        slot: int,
        settings: SlotSettings,
        prompt: tuple[int, ...],
        images: tuple[Image, ...] = (),
        *,
        trace_id: int = 0,
        received_ns: int = 0,
    ) -> None: ...
    def release(self, slot: int) -> None: ...
    def submit(self, plan: StepPlan) -> None: ...
    def poll(self, max_events: int = 256) -> list[Event]: ...
    def wait(self, timeout_s: float, max_events: int = 256) -> list[Event]: ...
    def checkpoint(self, slot: int, checkpoint_id: int) -> None: ...
    def restore(self, slot: int, checkpoint_id: int) -> None: ...
    def drop(self, checkpoint_id: int) -> None: ...
    def save_pages(self, pages: Sequence[int], path: Path) -> None:
        """Writes the KV of `pages`, in order, to the file `path`, as the plans submitted before it leave them. Waits
        for them. Raises EngineError when the file cannot be written; a file it could not finish is removed."""
        ...

    def load_pages(self, pages: Sequence[int], path: Path) -> None:
        """Reads a file `save_pages` wrote into `pages`, as many as it holds. Each page must have the same class (page %
        page_classes) as its saved page. The caller holds them and no submitted plan writes them. Raises EngineError
        for a file of another layout or count, or one that cannot be read."""
        ...

    def save_checkpoint(self, checkpoint_id: int, path: Path) -> None:
        """Writes a checkpoint the core has answered, of no image, to the file `path`: its state and tokens."""
        ...

    def load_checkpoint(self, checkpoint_id: int, path: Path, tokens: int) -> None:
        """Reads a file `save_checkpoint` wrote, of `tokens` tokens, into the checkpoint, which may then be restored
        as one the core has answered. Raises EngineError as `load_pages`."""
        ...

    def read_timing(self, max_records: int = 4096) -> TimingRecords: ...
    def stats(self) -> EngineStats:
        """The counters since open, awake or asleep."""
        ...

    def slot_stats(self, slot: int) -> SlotStats:
        """An admitted slot's counters; zeros for one that is not."""
        ...

    def sleep(self) -> None:
        """Gives the cards back: frees every allocation on them and the checkpoints, and keeps the arena
        (ADR-0032). No slot may be admitted. Until `wake`, only `close` may follow."""
        ...

    def wake(self) -> EngineFacts:
        """Loads the cards again after `sleep`. The slots are empty and the checkpoints too."""
        ...

    def close(self) -> None:
        """Frees the cards. Not to be called once `queue_stuck`: it would wait on the stuck queue."""
        ...

    def queue_stuck(self) -> bool:
        """True once a command list on the cards has timed out in this process. The driver's calls wait on the stuck
        queue then, its teardown at a normal exit too, so the process ends with os._exit."""
        ...
