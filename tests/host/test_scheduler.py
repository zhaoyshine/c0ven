"""The scheduler against the mock engine, which checks every plan's pages and checkpoints as it runs them."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import pytest

import protocol
from engine.api.interface import (
    NO_SLOT,
    PROMPT_RUNS,
    ErrorCode,
    Event,
    EventKind,
    Image,
    OpenConfig,
    SlotSettings,
    StepPlan,
)
from engine.api.mock import MockEngine, Script
from engine.scheduler import CheckpointRule, EngineFailed, Phase, Scheduler, SchedulerOptions, every_16k
from engine.seqstate.manager import pages_for
from tests.helpers import facts_of, open_config


class SpyEngine(MockEngine):
    def __init__(
        self,
        script: Script | None = None,
        *,
        prompt_chunk_ms: float = 0.0,
        prompt_row_ms: float = 0.46,
        fetch_rows: int = 0,
        long_chunk_ms: float | None = None,
    ) -> None:
        super().__init__(
            script,
            prompt_chunk_ms=prompt_chunk_ms,
            prompt_row_ms=prompt_row_ms,
            fetch_rows=fetch_rows,
            long_chunk_ms=long_chunk_ms,
        )
        self.plans: list[StepPlan] = []
        self.calls: list[tuple[str, int, int]] = []
        self.submitted_at: list[int] = []
        """The mock's step count when each plan was submitted."""

    def submit(self, plan: StepPlan) -> None:
        self.plans.append(plan)
        self.submitted_at.append(self._step)  # pyright: ignore[reportPrivateUsage]
        super().submit(plan)

    def checkpoint(self, slot: int, checkpoint_id: int) -> None:
        self.calls.append(("checkpoint", slot, checkpoint_id))
        super().checkpoint(slot, checkpoint_id)

    def restore(self, slot: int, checkpoint_id: int) -> None:
        self.calls.append(("restore", slot, checkpoint_id))
        super().restore(slot, checkpoint_id)


@dataclass
class Run:
    engine: SpyEngine
    scheduler: Scheduler
    events: list[protocol.Event] = field(default_factory=lambda: [])

    def add(self, rid: int, prompt: tuple[int, ...], max_new: int, **settings: float) -> None:
        self.events += self.scheduler.add(protocol.Gen(rid, max_new, prompt, protocol.Settings(**settings)))  # pyright: ignore[reportArgumentType]

    def tick(self, n: int = 1) -> None:
        for _ in range(n):
            self.events += self.scheduler.tick(0)

    def until_idle(self, limit: int = 100_000) -> None:
        for _ in range(limit):
            if self.scheduler.idle:
                return
            self.tick()
        raise AssertionError("the scheduler did not finish")

    def tokens(self, rid: int) -> list[int]:
        return [t for e in self.events if isinstance(e, protocol.Tokens) and e.rid == rid for t in e.ids]

    def done(self, rid: int) -> protocol.Done:
        (d,) = [e for e in self.events if isinstance(e, protocol.Done) and e.rid == rid]
        return d

    def errors(self) -> list[protocol.Error]:
        return [e for e in self.events if isinstance(e, protocol.Error)]


def make(
    config: OpenConfig | None = None,
    rule: CheckpointRule = every_16k,
    options: SchedulerOptions | None = None,
    script: Script | None = None,
    prompt_chunk_ms: float = 0.0,
    *,
    fetch_rows: int = 0,
    decode_weight: int = 0,
    prompt_row_ms: float = 0.46,
    long_chunk_ms: float | None = None,
) -> Run:
    config = config or open_config()
    engine = SpyEngine(
        script,
        prompt_chunk_ms=prompt_chunk_ms,
        prompt_row_ms=prompt_row_ms,
        fetch_rows=fetch_rows,
        long_chunk_ms=long_chunk_ms,
    )
    facts = replace(engine.open(config), fetch_rows=fetch_rows, decode_weight=decode_weight)
    assert facts_of(config).slots == facts.slots
    return Run(engine, Scheduler(engine, facts, options, rule))


def prompt(n: int, start: int = 3) -> tuple[int, ...]:
    return tuple(start + i % 900 for i in range(n))


def test_one_request():
    run = make()
    run.add(1, prompt(9), 5)
    run.until_idle()
    assert run.errors() == []
    assert len(run.tokens(1)) == 5
    d = run.done(1)
    assert (d.generated, d.prompt, d.finish) == (5, 9, protocol.Finish.LENGTH)
    assert run.scheduler.state.pool.free == run.scheduler.state.pool.size


def test_done_counts_the_wait_for_a_slot_and_the_steps():
    run = make(open_config(slots=1))
    run.add(1, prompt(9), 4)
    run.add(2, prompt(9), 3)
    run.until_idle()
    first, second = run.done(1), run.done(2)
    assert (first.steps, second.steps) == (3, 2), "each token after the first comes from a decode step"
    assert first.queue_ms >= 0
    assert second.queue_ms > first.queue_ms, "the second waited for the slot"
    report = run.scheduler.report()
    assert int(report["plans"]) > 0
    assert int(report["steps"]) >= 5
    assert (report["waiting"], report["reading"], report["writing"]) == ("0", "0", "0")
    assert float(report["decode_ms"]) > 0


def test_the_report_counts_cold_admissions_and_the_pages_checkpoints_hold():
    run = make(rule=lambda p: [(32, False)] if len(p) > 32 else [], options=SchedulerOptions(chunk_rows=16))
    run.add(1, prompt(40), 2)
    run.until_idle()
    run.add(2, prompt(48), 2)  # restores the checkpoint at 32
    run.add(3, prompt(10, start=500), 2)  # within one chunk
    run.until_idle()
    report = run.scheduler.report()
    assert report["cold_admits"] == "1", "only the first long prompt had no checkpoint"
    assert report["kv_pages_slots"] == "0"
    assert int(report["kv_pages_checkpoints"]) == int(report["kv_pages_used"]) == pages_for(32)
    assert (report["checkpoints_evicted_pages"], report["checkpoints_evicted_room"]) == ("0", "0")


def test_eos_finishes_with_stop():
    run = make(script=lambda tokens: 2 if len(tokens) >= 12 else 7)
    run.add(1, prompt(10), 50)
    run.until_idle()
    assert run.tokens(1) == [7, 7, 2]
    assert run.done(1).finish is protocol.Finish.STOP


def test_more_requests_than_slots_all_finish():
    run = make(open_config(slots=2))
    for rid in range(6):
        run.add(rid, prompt(5 + rid, start=rid * 10 + 3), 4)
    run.tick()
    assert sum(r.phase is not Phase.WAITING for r in run.scheduler.by_rid.values()) == 2
    run.until_idle()
    assert run.errors() == []
    assert all(len(run.tokens(rid)) == 4 for rid in range(6))
    assert run.scheduler.state.pool.free == run.scheduler.state.pool.size


def test_tokens_do_not_depend_on_company():
    """A request's tokens are the same alone and beside others (TESTING.md, level 6, as far as the mock goes)."""
    alone = make()
    alone.add(1, prompt(30), 8, temperature=0.0)
    alone.until_idle()
    crowd = make(open_config(slots=4))
    crowd.add(5, prompt(12, start=500), 8)
    crowd.add(1, prompt(30), 8, temperature=0.0)
    crowd.add(6, prompt(7, start=700), 8)
    crowd.until_idle()
    assert crowd.tokens(1) == alone.tokens(1)


def test_refuses_what_exceeds_the_context():
    run = make(open_config(context=64))
    run.add(1, prompt(60), 5)
    assert [type(e) for e in run.events] == [protocol.Error]
    assert run.scheduler.idle


def test_cancel_waiting_and_running():
    run = make(open_config(slots=1))
    run.add(1, prompt(8), 1000)
    run.add(2, prompt(8, start=50), 1000)
    run.tick(3)
    run.events += run.scheduler.cancel(2)
    assert run.done(2).finish is protocol.Finish.CANCEL
    run.events += run.scheduler.cancel(1)
    run.until_idle()
    assert run.done(1).finish is protocol.Finish.CANCEL
    assert 0 < len(run.tokens(1)) < 1000
    assert run.errors() == []


def test_short_prompts_are_packed():
    run = make(open_config(slots=4))
    for rid, n in enumerate((7, 5, 6)):
        run.add(rid, prompt(n, start=rid * 100 + 3), 2)
    run.tick()
    first = run.engine.plans[0]
    assert sorted(span.count for span in first.prompt) == [5, 6, 7]
    assert all(span.last for span in first.prompt)
    run.until_idle()
    assert run.errors() == []


def test_prompt_steps_are_sized_by_time_while_others_write():
    options = SchedulerOptions(prompt_budget_ms=100.0, decode_share=0.5)
    run = make(open_config(slots=2, context=8192), options=options)
    run.add(1, prompt(4), 400)
    run.tick(3)
    assert run.scheduler.by_rid[1].phase is Phase.DECODE
    run.add(2, prompt(3000, start=7), 2)
    run.until_idle()
    assert run.errors() == []
    steps = [(at, p) for at, p in zip(run.engine.submitted_at, run.engine.plans, strict=True) if p.prompt][1:]
    spans = [s.count for _, p in steps for s in p.prompt]
    assert sum(spans) == 3000
    assert max(spans) <= 1.6 * 100.0 / 0.46 + 1, "1.6 x the budget, and the mock reports 0.46 ms per row"
    gaps = [b - a for (a, _), (b, _) in itertools.pairwise(steps)]
    assert min(gaps) >= 4, f"decode is owed half of each ~100 ms prompt step, ~5 steps of 11 ms: {gaps}"


class LateStepDone(SpyEngine):
    """Each STEP_DONE comes one wait later than the events of its step, as the core's step event can come after its
    prompt events."""

    def __init__(self) -> None:
        super().__init__()
        self.held: list[Event] = []

    def wait(self, timeout_s: float, max_events: int = 256) -> list[Event]:
        events, self.held = self.held, []
        for e in super().wait(timeout_s, max_events):
            (self.held if e.kind is EventKind.STEP_DONE else events).append(e)
        return events


class ResetFails(SpyEngine):
    """The core resets an admitted slot on its engine thread before the next plan (ADR-0077). Here that reset fails,
    so the plan after the admission ends with the core's error, which the native engine reports with no slot."""

    def __init__(self) -> None:
        super().__init__()
        self.failing = False

    def admit(
        self,
        slot: int,
        settings: SlotSettings,
        prompt: tuple[int, ...],
        images: tuple[Image, ...] = (),
        *,
        trace_id: int = 0,
        received_ns: int = 0,
    ) -> None:
        super().admit(slot, settings, prompt, images, trace_id=trace_id, received_ns=received_ns)
        self.failing = True

    def wait(self, timeout_s: float, max_events: int = 256) -> list[Event]:
        if self.failing:
            return [Event(EventKind.ERROR, NO_SLOT, 0, ErrorCode.INTERNAL)]
        return super().wait(timeout_s, max_events)


def test_a_reset_that_fails_after_the_admit_fails_the_engine():
    engine = ResetFails()
    engine.open(open_config())
    run = Run(engine, Scheduler(engine, facts_of(open_config()), None, every_16k))
    run.add(1, prompt(4), 4)
    with pytest.raises(EngineFailed, match="error 7"):
        run.tick()


def test_a_prompt_step_waits_for_the_decode_the_step_before_owes():
    options = SchedulerOptions(prompt_budget_ms=100.0, decode_share=0.5)
    engine = LateStepDone()
    engine.open(open_config(slots=2, context=8192))
    run = Run(engine, Scheduler(engine, facts_of(open_config(slots=2, context=8192)), options, every_16k))
    run.add(1, prompt(4), 400)
    run.tick(3)
    run.add(2, prompt(3000, start=7), 2)
    run.until_idle()
    assert run.errors() == []
    steps = [at for at, p in zip(engine.submitted_at, engine.plans, strict=True) if p.prompt][1:]
    gaps = [b - a for a, b in itertools.pairwise(steps)]
    assert min(gaps) >= 4, f"no prompt step before the one before it is done and its decode paid: {gaps}"


def step_done(decode_rows: int, prompt_rows: int, ms: float) -> Event:
    return Event(EventKind.STEP_DONE, NO_SLOT, 0, decode_rows, prompt_rows, int(ms * 1e6))


def a_reader_beside_a_writer() -> Run:
    run = make(open_config(slots=2, context=8192), options=SchedulerOptions(prompt_budget_ms=100.0, decode_share=0.5))
    run.add(1, prompt(4), 400)
    run.tick(3)
    run.add(2, prompt(3000, start=7), 2)
    run.scheduler._admit(run.events)  # pyright: ignore[reportPrivateUsage]
    assert run.scheduler.by_rid[2].phase is Phase.PREFILL
    assert run.scheduler.by_rid[1].phase is Phase.DECODE
    return run


def test_decode_past_what_a_reader_is_owed_is_carried_to_its_next_step():
    run = a_reader_beside_a_writer()
    s = run.scheduler
    s.owed_ms = 50.0
    for _ in range(3):
        s._handle(step_done(2, 0, 30.0), run.events)  # pyright: ignore[reportPrivateUsage]
    assert s.owed_ms == pytest.approx(-40.0), "three 30 ms plans against 50 ms owed: 40 ms past it"
    s.prompt_step_open = True
    s._handle(step_done(0, 200, 100.0), run.events)  # pyright: ignore[reportPrivateUsage]
    assert s.owed_ms == pytest.approx(10.0), "the next prompt step's 50 ms owed, less the 40 ms already given"


def test_decode_past_what_a_late_step_done_owes_is_carried_too():
    run = a_reader_beside_a_writer()
    s = run.scheduler
    s.owed_ms = -10.0
    s.prompt_step_open = True  # a prompt plan is queued behind these plans
    s._handle(step_done(2, 0, 30.0), run.events)  # pyright: ignore[reportPrivateUsage]
    assert s.owed_ms == pytest.approx(-40.0)


def test_decode_with_nobody_reading_carries_nothing():
    run = make(open_config(slots=2, context=8192), options=SchedulerOptions(prompt_budget_ms=100.0, decode_share=0.5))
    run.add(1, prompt(4), 400)
    run.tick(3)
    s = run.scheduler
    s.owed_ms = 50.0
    for _ in range(3):
        s._handle(step_done(1, 0, 30.0), run.events)  # pyright: ignore[reportPrivateUsage]
    assert s.owed_ms == 0.0, "no credit builds up while no prompt waits"
    run.add(2, prompt(3000, start=7), 2)
    s._admit(run.events)  # pyright: ignore[reportPrivateUsage]
    s._handle(step_done(1, 0, 30.0), run.events)  # pyright: ignore[reportPrivateUsage]
    assert s.owed_ms == -30.0, "a prompt waits now"


def test_a_short_prompt_beside_a_writer_is_one_piece():
    options = SchedulerOptions(prompt_budget_ms=500.0)
    run = make(open_config(slots=3, context=8192), options=options, prompt_chunk_ms=600.0, fetch_rows=1024)
    run.add(1, prompt(300), 400)
    run.tick(3)
    assert run.scheduler.by_rid[1].phase is Phase.DECODE
    assert run.scheduler.cost.chunk_ms == pytest.approx(600.0), "the writer's prompt taught the model the fixed part"
    run.add(2, prompt(568, start=7), 2)
    run.add(3, prompt(5000, start=11), 2)
    run.until_idle()
    assert run.errors() == []
    pieces: dict[int, list[int]] = {}
    for p in run.engine.plans[1:]:
        for span in p.prompt:
            pieces.setdefault(span.slot, []).append(span.count)
    short, long = sorted(pieces.values(), key=len)
    assert short == [568], "its chunk is over the budget, but cutting it would pay the fixed part twice"
    assert sum(long) == 5000
    assert max(long) <= 1021, "a long prompt holds the writers for one piece at a time, kept to the fetch path"
    assert min(long[:-1]) >= 1021 // 2, "no piece so short that it is almost all fixed part"


def test_short_prompts_beside_a_writer_share_a_chunk():
    options = SchedulerOptions(prompt_budget_ms=500.0)
    run = make(open_config(slots=4, context=8192), options=options, prompt_chunk_ms=600.0)
    run.add(1, prompt(300), 400)
    run.tick(3)
    assert run.scheduler.by_rid[1].phase is Phase.DECODE
    run.add(2, prompt(100, start=7), 2)
    run.add(3, prompt(120, start=11), 2)
    run.until_idle()
    assert run.errors() == []
    steps = [sorted(span.count for span in p.prompt) for p in run.engine.plans[1:] if p.prompt]
    assert steps == [[100, 120]], "the second adds no fixed part to the step"


@pytest.mark.parametrize(("rows", "joined"), [(500, True), (700, False)])
def test_a_prompt_joins_only_while_the_chunk_keeps_to_the_fetch_path(rows: int, joined: bool):
    options = SchedulerOptions(prompt_budget_ms=500.0)
    run = make(open_config(slots=4, context=8192), options=options, prompt_chunk_ms=100.0, fetch_rows=1024)
    run.add(1, prompt(300), 400)
    run.tick(3)
    assert run.scheduler.by_rid[1].phase is Phase.DECODE
    run.add(2, prompt(400, start=7), 2)
    run.add(3, prompt(rows, start=11), 2)
    run.until_idle()
    assert run.errors() == []
    steps = [sorted(span.count for span in p.prompt) for p in run.engine.plans[1:] if p.prompt]
    assert steps == ([[400, rows]] if joined else [[400], [rows]])


def test_a_long_prompt_beside_a_writer_is_cut_by_what_decode_is_worth():
    options = SchedulerOptions(prompt_budget_ms=100.0)
    pieces: dict[int, int] = {}
    for weight in (0, 60):
        run = make(open_config(slots=2, context=8192), options=options, prompt_chunk_ms=30.0, decode_weight=weight)
        run.add(1, prompt(4), 400)
        run.tick(3)
        assert run.scheduler.by_rid[1].phase is Phase.DECODE
        run.add(2, prompt(3000, start=7), 2)
        run.until_idle()
        assert run.errors() == []
        pieces[weight] = max(s.count for p in run.engine.plans[1:] for s in p.prompt)
    assert pieces[60] < pieces[0], "worth more, decode gets its turn sooner"


def pieces_beside_a_writer(run: Run, *lengths: int) -> list[list[tuple[int, int]]]:
    """The (slot, rows) of each prompt plan after a writer's own, with prompts of `lengths` rows sent together."""
    run.add(1, prompt(300), 3000)
    run.tick(3)
    assert run.scheduler.by_rid[1].phase is Phase.DECODE
    for i, n in enumerate(lengths):
        run.add(2 + i, prompt(n, start=7 + 2 * i), 2)
    run.until_idle()
    assert run.errors() == []
    return [[(s.slot, s.count) for s in p.prompt] for p in run.engine.plans[1:] if p.prompt]


@pytest.mark.parametrize(
    ("chunk_ms", "weight", "expected"),
    [
        (233.0, 30, [[(3, 200)], [(2, 1021)], [(2, 279)], *[[(1, 1021)]] * 4, [(1, 916)]]),
        (600.0, 0, [[(3, 200)], [(2, 510)], [(2, 790)], *[[(1, 510)]] * 8, [(1, 920)]]),
        (60.0, 30, [[(3, 200)], [(2, 956)], [(2, 344)], *[[(1, 956)]] * 5, [(1, 220)]]),
    ],
)
def test_the_default_budget_gives_the_pieces_it_gave_before_whole_chunks(
    chunk_ms: float, weight: int, expected: list[list[tuple[int, int]]]
):
    # `expected` is what the scheduler gave before ADR-0069, on the same load.
    run = make(
        open_config(slots=4, context=16384),
        options=SchedulerOptions(),
        prompt_chunk_ms=chunk_ms,
        fetch_rows=1024,
        decode_weight=weight,
        long_chunk_ms=chunk_ms + 70.0,
    )
    assert pieces_beside_a_writer(run, 5000, 1300, 200) == expected


def test_a_budget_that_fits_a_whole_chunk_gives_whole_chunks_beside_a_writer():
    options = SchedulerOptions(prompt_budget_ms=2000.0)
    run = make(
        open_config(slots=2, context=16384),
        options=options,
        prompt_chunk_ms=247.0,
        fetch_rows=1024,
        decode_weight=30,
        long_chunk_ms=316.0,
    )
    assert pieces_beside_a_writer(run, 10000) == [[(1, 4349)], [(1, 4349)], [(1, 1302)]], "room for 3 writers' rows"
    cost = run.scheduler.cost
    assert (cost.chunk_ms, cost.long_chunk_ms) == (pytest.approx(247.0), pytest.approx(316.0)), "a line for each path"
    steps = [at for at, p in zip(run.engine.submitted_at, run.engine.plans, strict=True) if p.prompt][1:]
    gaps = [b - a for a, b in itertools.pairwise(steps)]
    owed = 0.5 * (316.0 + 0.46 * 4349) / 11.0
    assert min(gaps) >= int(owed), f"decode is still owed half of each whole chunk's time: {gaps}"


def test_a_whole_chunk_piece_leaves_the_writers_room_in_its_chunk():
    # The core adds a writer's row to a chunk only while it is short of the chunk's rows and runs (ADR-0053). The mock
    # decodes every writer in every plan whatever the chunk holds, so this checks the plans leave the room.
    options = SchedulerOptions(prompt_budget_ms=2000.0)
    run = make(
        open_config(slots=4, context=16384),
        options=options,
        prompt_chunk_ms=247.0,
        fetch_rows=1024,
        decode_weight=30,
        long_chunk_ms=316.0,
    )
    for rid in (1, 2, 3):
        run.add(rid, prompt(300, start=rid), 3000)
    run.tick(6)
    assert all(run.scheduler.by_rid[rid].phase is Phase.DECODE for rid in (1, 2, 3))
    run.add(4, prompt(10000, start=17), 2)
    run.until_idle()
    assert run.errors() == []
    after = [p for p in run.engine.plans if p.prompt and all(s.count > 300 for s in p.prompt)]
    assert [s.count for p in after for s in p.prompt] == [4349, 4349, 1302]
    for p in after:
        assert sum(s.count for s in p.prompt) + 3 <= SchedulerOptions().chunk_rows, "three writers' rows fit"
        assert len(p.prompt) + 3 <= PROMPT_RUNS, "and three runs for them"


def test_a_budget_short_of_a_whole_chunk_keeps_pieces_to_the_fetch_path():
    options = SchedulerOptions(prompt_budget_ms=1000.0)
    run = make(
        open_config(slots=2, context=16384), options=options, prompt_chunk_ms=247.0, fetch_rows=1024, decode_weight=30
    )
    pieces = [rows for plan in pieces_beside_a_writer(run, 10000) for _, rows in plan]
    assert sum(pieces) == 10000
    assert max(pieces) == 1021, "1.6 x 1,000 ms is short of a whole chunk's 2,249 ms"


def test_prompts_beside_a_writer_share_a_chunk_past_the_fetch_path_when_the_budget_fits_one():
    options = SchedulerOptions(prompt_budget_ms=2000.0)
    run = make(
        open_config(slots=4, context=16384),
        options=options,
        prompt_chunk_ms=247.0,
        fetch_rows=1024,
        decode_weight=30,
        long_chunk_ms=316.0,
    )
    assert pieces_beside_a_writer(run, 200, 1300, 700) == [[(1, 200), (3, 700), (2, 1300)]]
    assert run.engine.stats().prompt_chunks == 2, "the writer's chunk, then one chunk for the three prompts"


def test_a_long_prompt_alone_takes_whole_chunks():
    run = make(open_config(slots=1, context=8192))
    run.add(1, prompt(5000), 2)
    run.until_idle()
    spans = [s.count for p in run.engine.plans for s in p.prompt]
    assert spans == [4352, 648]


def marks_at(*positions: int) -> CheckpointRule:
    return lambda p: [(x, False) for x in positions if x < len(p)]


def test_resume_from_a_checkpoint_gives_the_same_tokens():
    shared = prompt(10)
    tail = (777, 778, 779)
    fresh = make()
    fresh.add(2, shared + tail, 6, temperature=0.0)
    fresh.until_idle()

    run = make(rule=marks_at(10))
    run.add(1, (*shared, 5, 6), 3)
    run.until_idle()
    run.add(2, shared + tail, 6, temperature=0.0)
    run.until_idle()
    assert run.errors() == []
    assert protocol.Resume(2, 10) in run.events
    assert run.done(2).reused == 10
    assert run.tokens(2) == fresh.tokens(2)
    assert [c[0] for c in run.engine.calls] == ["checkpoint", "restore"]


def test_one_producer_per_shared_prefix():
    shared = prompt(40)
    run = make(open_config(slots=2), rule=marks_at(40))
    run.add(1, (*shared, 1, 2), 3)
    run.add(2, (*shared, 8, 9), 3)
    run.tick()
    assert run.scheduler.by_rid[2].phase is Phase.WAITING
    assert run.scheduler.by_rid[2].waiting_for == 1
    run.until_idle()
    assert run.errors() == []
    assert run.done(2).reused == 40
    assert run.done(1).reused == 0


def test_prompt_spans_end_at_checkpoints():
    run = make(open_config(context=8192), rule=marks_at(100, 3000))
    run.add(1, prompt(5000), 1)
    run.until_idle()
    spans = [(s.first, s.count) for p in run.engine.plans for s in p.prompt]
    assert spans == [(0, 100), (100, 2900), (3000, 2000)]
    assert [c[0] for c in run.engine.calls] == ["checkpoint", "checkpoint"]


def test_checkpoints_are_evicted_without_breaking_requests():
    run = make(open_config(slots=2, checkpoints=2), rule=marks_at(8, 16))
    for rid in range(8):
        run.add(rid, prompt(24, start=rid * 50 + 3), 2)
    run.until_idle()
    assert run.errors() == []
    assert len(run.scheduler.state.checkpoints) <= 2


def test_a_mark_with_every_checkpoint_unanswered_is_skipped():
    run = make(open_config(slots=3, checkpoints=2), rule=marks_at(8))
    for rid in range(3):
        run.add(rid, prompt(24, start=rid * 50 + 3), 2)
    run.add(3, (*prompt(8, start=103), 9, 9), 2)  # waits on the prefix whose checkpoint is the one skipped
    run.tick()
    assert [c[0] for c in run.engine.calls] == ["checkpoint", "checkpoint"]
    run.until_idle()
    assert run.errors() == []
    assert [len(run.tokens(rid)) for rid in range(4)] == [2, 2, 2, 2]
    assert run.done(3).reused == 0
    run.add(4, prompt(24, start=53), 2)
    run.until_idle()
    assert run.done(4).reused == 8, "the checkpoints that were taken still serve"


def test_a_pool_of_none_takes_no_checkpoints_and_reads_each_prompt_whole():
    run = make(open_config(slots=2, checkpoints=0), rule=marks_at(8))
    run.add(1, prompt(24), 2)
    run.add(2, (*prompt(8), 9, 9), 2)
    run.tick()
    assert run.scheduler.by_rid[2].phase is not Phase.WAITING, "no checkpoint to wait for"
    run.until_idle()
    assert run.errors() == []
    assert run.engine.calls == []
    assert (0, 24) in [(s.first, s.count) for p in run.engine.plans for s in p.prompt], "no span ends at a mark"
    run.add(3, prompt(24), 2)
    run.until_idle()
    assert run.done(3).reused == 0


def test_admission_waits_for_pages():
    run = make(open_config(slots=2, context=64, pages=12))
    run.add(1, prompt(20), 20)
    run.add(2, prompt(20, start=100), 20)
    run.tick()
    assert run.scheduler.by_rid[2].phase is Phase.WAITING, "10 pages each, 12 in all"
    run.until_idle()
    assert run.errors() == []
    assert len(run.tokens(2)) == 20


@pytest.mark.parametrize("lookahead", [1, 4, 16])
def test_decode_never_runs_out_of_pages(lookahead: int):
    run = make(options=SchedulerOptions(decode_lookahead=lookahead), script=lambda _: 7)
    run.add(1, prompt(3), 200)
    run.until_idle()
    assert run.errors() == []
    assert len(run.tokens(1)) == 200


def history(tokens: Sequence[int]) -> int:
    """A token from the position and the tokens before it, never EOS: a resumed request that lost or doubled a token
    writes different tokens."""
    return 3 + (len(tokens) * 31 + tokens[-1] * 7 + tokens[-2]) % 900


def test_admission_reserves_the_prompt_and_a_block():
    o = SchedulerOptions()
    run = make(open_config(slots=1, context=65536))
    run.add(1, prompt(1000), 60_000)
    run.tick()
    seq = run.scheduler.state.sequences[0]
    assert len(seq.pages) + sum(seq.reserved) == pages_for(1000 + o.decode_lookahead + o.decode_batch)


def test_a_writing_slot_reserves_a_block_at_a_time():
    o = SchedulerOptions()
    run = make(open_config(slots=1, context=8192), script=history)
    run.add(1, prompt(100), 3000)
    held: list[int] = []
    while not run.scheduler.idle:
        run.tick()
        if (seq := run.scheduler.state.sequences.get(0)) is not None:
            r = run.scheduler.by_slot[0]
            held.append(len(seq.pages) + sum(seq.reserved))
            assert held[-1] <= pages_for(len(r.prompt) + r.generated + 2 * (o.decode_lookahead + o.decode_batch))
    assert run.errors() == []
    assert len(run.tokens(1)) == 3000
    assert held[-1] == pages_for(3100)


def test_a_full_pool_evicts_checkpoints_before_it_stops_a_slot():
    run = make(open_config(slots=2, context=2048, pages=512, checkpoints=4), rule=marks_at(1200), script=history)
    run.add(1, prompt(1300, start=50), 1)
    run.until_idle()
    assert len(run.scheduler.state.checkpoints) == 1, "the first conversation's checkpoint holds 300 pages"
    run.add(2, prompt(200), 1500)
    run.until_idle()
    assert run.errors() == []
    assert len(run.tokens(2)) == 1500
    assert len(run.scheduler.state.checkpoints) == 0, "evicted for the writer's pages"
    assert all(not p.stop for p in run.engine.plans), "no slot was preempted"


def test_writers_that_outgrow_the_pool_all_finish_with_their_own_tokens():
    small = SchedulerOptions(decode_lookahead=8, decode_batch=32)  # three admissions of 80 cells fit
    alone = make(open_config(slots=1, context=512), options=small, script=history)
    for rid in range(3):
        alone.add(rid, prompt(40, start=100 * rid + 3), 400)
        alone.until_idle()
    run = make(open_config(slots=3, context=512, pages=128), options=small, script=history)
    for rid in range(3):
        run.add(rid, prompt(40, start=100 * rid + 3), 400)
    run.until_idle()
    assert run.errors() == []
    assert any(p.stop for p in run.engine.plans), "three writers of 440 cells do not fit 512 cells"
    for rid in range(3):
        assert run.tokens(rid) == alone.tokens(rid), "a preempted request's tokens are neither lost nor sent twice"
        d = run.done(rid)
        assert (d.generated, d.prompt, d.finish) == (400, 40, protocol.Finish.LENGTH)
    assert run.scheduler.state.pool.free == run.scheduler.state.pool.size


def test_a_preempted_request_cancelled_while_it_waits_ends_with_its_tokens():
    small = SchedulerOptions(decode_lookahead=8, decode_batch=32)
    run = make(open_config(slots=2, context=512, pages=128), options=small, script=history)
    run.add(1, prompt(40), 400)
    run.add(2, prompt(40, start=300), 400)
    for _ in range(10_000):
        if any(r.phase is Phase.WAITING and r.written for r in run.scheduler.by_rid.values()):
            break
        run.tick()
    (r,) = [r for r in run.scheduler.by_rid.values() if r.phase is Phase.WAITING]
    assert run.scheduler.refuse_waiting("asleep") == [], "it is admitted, waiting again"
    run.events += run.scheduler.cancel(r.rid)
    run.until_idle()
    d = run.done(r.rid)
    assert (d.generated, d.prompt, d.finish) == (len(run.tokens(r.rid)), 40, protocol.Finish.CANCEL)


def test_the_deployed_pool_admits_three_long_conversations_with_large_max_new():
    """Three slots of 262,144 tokens and a 589,824-cell pool: admission counts the prompts, not max_new."""
    context = 262_144
    run = make(open_config(slots=3, context=context, pages=589_824 // 4, checkpoints=32))
    for rid, n in enumerate((68_000, 103_000, 138_000, 154_000)):
        run.add(rid, prompt(n, start=rid + 3), min(131_072, context - n))
    run.tick()
    phases = [run.scheduler.by_rid[rid].phase for rid in range(4)]
    assert phases == [Phase.PREFILL, Phase.PREFILL, Phase.PREFILL, Phase.WAITING]


@pytest.mark.parametrize("writers", [1, 2])
def test_a_reading_slot_stopped_for_a_stalled_writer_does_not_take_its_pages_back(writers: int):
    """The stalled writer has first claim on the pages the stopped reader frees. Admitting the reader into them again
    would stop it again on every tick."""
    small = SchedulerOptions(decode_lookahead=8, decode_batch=32, chunk_rows=4)
    reqs = {rid: (prompt(40, start=300 * rid + 3), 400) for rid in range(writers)}
    reqs[9] = (prompt(150, start=603), 100)
    alone = make(open_config(slots=1, context=512), options=small, script=history)
    for rid, (p, n) in reqs.items():
        alone.add(rid, p, n)
        alone.until_idle()
    # A row costs as much as a decode step, so the reader's steps are long enough for the writer to grow past its pages.
    run = make(open_config(slots=3, context=512, pages=128), options=small, script=history, prompt_row_ms=11.0)
    for rid in range(writers):
        run.add(rid, *reqs[rid])
    while run.scheduler.state.pool.available * 4 >= 230:  # the reader's 190 cells fit, and little more
        run.tick()
    run.add(9, *reqs[9])
    run.tick()
    assert run.scheduler.by_rid[9].phase is Phase.PREFILL, "admitted into the last spare pages"
    read_stopped = False
    for _ in range(3000):
        if run.scheduler.idle:
            break
        r = run.scheduler.by_rid.get(9)
        read_stopped |= r is not None and r.preempting and r.phase is Phase.PREFILL
        run.tick()
    assert run.scheduler.idle, "the scheduler did not finish"
    assert read_stopped, "the reading slot was the one stopped"
    assert run.errors() == []
    for rid in reqs:
        assert run.tokens(rid) == alone.tokens(rid)
