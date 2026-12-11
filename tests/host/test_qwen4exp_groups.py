"""Grouped multi-card planning for qwen4exp (1..8 cards, mixed VRAM, ENGINE_GROUPS)."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import pytest

from engine import fit, host
from engine.api.interface import EngineFacts
from engine.api.mock import MockEngine
from engine.memory_plan import GIB, plan, working_file
from engine.models import qwen_family
from engine.models.qwen4exp.groups import default_group_widths, page_classes_of, parse_group_widths, plan_groups
from engine.models.qwen4exp.memory import WORKING_BY_CARDS, model_memory, ple_history_bytes
from engine.models.qwen4exp.split import split_of
from engine.models.qwen4exp.tensors import from_tsv
from engine.scheduler import Scheduler
from tests.helpers import plan_options

TABLE = from_tsv()


def test_default_widths_and_apportionment_for_one_to_eight_cards() -> None:
    for n in range(1, 9):
        widths = default_group_widths(n)
        assert sum(widths) == n
        assert all(w in (1, 2) for w in widths)
        assert widths.count(1) <= 1
        groups = plan_groups(n, [24 * GIB] * n, 48, head_draft_bytes=0)
        assert len(groups) == len(widths)
        assert page_classes_of(groups) == (1 if n == 1 else 2)
        assert groups[0].l0 == 0
        assert groups[-1].l1 == 48
        for a, b in pairwise(groups):
            assert a.l1 == b.l0
            assert a.l1 > a.l0
        devs = [d for grp in groups for d in grp.devs]
        assert sorted(devs) == list(range(n))


def test_mixed_vram_pairs_matching_cards_and_weights_layers() -> None:
    groups = plan_groups(3, [24 * GIB, 16 * GIB, 24 * GIB], 48, head_draft_bytes=0)
    assert len(groups) == 2
    assert groups[0].devs == (0, 2)
    assert groups[1].devs == (1,)
    assert (groups[0].l1 - groups[0].l0, groups[1].l1 - groups[1].l0) == (36, 12)

    weighted = plan_groups(3, [24 * GIB, 16 * GIB, 24 * GIB], 48, head_draft_bytes=2 * GIB)
    assert (weighted[0].l1 - weighted[0].l0, weighted[1].l1 - weighted[1].l0) == (37, 11)


def test_parse_group_widths_validation() -> None:
    assert parse_group_widths("", 3) == ()
    assert parse_group_widths("1,1", 2) == (1, 1)
    assert parse_group_widths(" 1 , 2 ", 3) == (1, 2)
    for bad, n in (("3", 3), ("0,2", 2), ("2,2", 3), ("2,,1", 3), ("2,x", 3)):
        with pytest.raises(ValueError, match="ENGINE_GROUPS"):
            parse_group_widths(bad, n)


def test_memory_plan_scales_from_one_to_eight_cards() -> None:
    cached: list[int] = []
    for n in range(1, 9):
        m = model_memory(TABLE, cards=n)
        p = plan(m, plan_options(cards=n, slots=1, context=32_768))
        assert p.cards == n
        assert 0 < p.experts_cached <= p.experts_total
        assert p.arena_bytes == (p.experts_total - p.experts_cached) * m.expert_bytes
        cached.append(p.experts_cached)
    assert cached[0] < cached[1] < cached[2] <= cached[3] <= cached[-1]
    assert cached[-1] == TABLE.layers * TABLE.experts_per_layer


def test_engine_groups_env_override_splits_two_cards_into_singles(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENGINE_GROUPS", "1,1")
    m = model_memory(TABLE, cards=2)
    assert m.groups == ((0,), (1,))
    assert m.page_classes == 1
    p = plan(m, plan_options(cards=2, slots=1, context=32_768))
    assert p.cards == 2
    assert p.experts_cached > 0


def test_heterogeneous_vram_plan_and_fit_rows() -> None:
    vrams = (24 * GIB, 24 * GIB, 16 * GIB)
    m = model_memory(TABLE, cards=3, card_vram=vrams)
    opts = plan_options(cards=3, usable_vram=16 * GIB, card_vram=vrams, slots=1, context=32_768)
    p = plan(m, opts)
    assert len(p.card_free) == 3
    two_card = plan(model_memory(TABLE, cards=2), plan_options(cards=2, slots=1, context=32_768))
    assert p.experts_cached > two_card.experts_cached

    cards = [
        host.Card("Arc B60", f"0000:0{i}:00.0", mem, 0xE211, 0, 20, 4, 8, 16 * 10**9) for i, mem in enumerate(vrams)
    ]
    rows = fit.card_rows(cards, p)
    by_key = {r.key: r for r in rows}
    assert by_key["card0"].plan == "24.00GiB"
    assert by_key["card1"].plan == "24.00GiB"
    assert by_key["card2"].plan == "16.00GiB"


def test_working_file_separates_card_vram_and_groups(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x")
    base = working_file(tmp_path, model, plan_options(cards=3, card_vram=(24 * GIB, 24 * GIB, 24 * GIB)), "draft=None")
    mixed = working_file(tmp_path, model, plan_options(cards=3, card_vram=(24 * GIB, 24 * GIB, 16 * GIB)), "draft=None")
    assert mixed != base
    monkeypatch.setenv("ENGINE_GROUPS", "1,1,1")
    singles = working_file(
        tmp_path, model, plan_options(cards=3, card_vram=(24 * GIB, 24 * GIB, 24 * GIB)), "draft=None"
    )
    assert singles != base


def test_scheduler_uses_facts_page_classes_for_three_cards() -> None:
    facts = EngineFacts(
        cards=3,
        slots=2,
        max_context=1024,
        pages=512,
        checkpoints=4,
        experts_cached=256,
        vram_used=(1, 1, 1),
        vram_free=(),
        host_pinned=0,
        timing_fd=-1,
        version="test",
        page_classes=2,
    )
    sched = Scheduler(MockEngine(), facts)
    assert sched.state.pool.classes == 2


def test_grouped_model_memory_replicates_ple_history_across_groups() -> None:
    single_ple = qwen_family.model_memory(TABLE, 2, {}, split_of, WORKING_BY_CARDS, widths=(1, 1))
    replicated_ple = qwen_family.model_memory(
        TABLE, 2, {}, split_of, WORKING_BY_CARDS, widths=(1, 1), replicate_ple_history=True
    )
    ple = ple_history_bytes(TABLE)
    assert replicated_ple.checkpoint_bytes - single_ple.checkpoint_bytes == ple
    opts = plan_options(cards=2, context=4096)
    assert single_ple.card_reserve_of is not None
    assert replicated_ple.card_reserve_of is not None
    r_single = single_ple.card_reserve_of(opts)
    r_rep = replicated_ple.card_reserve_of(opts)
    assert r_rep[0] == r_single[0]
    assert r_rep[1] - r_single[1] == ple
