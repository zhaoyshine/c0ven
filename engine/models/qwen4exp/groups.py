"""Asymmetric layer groups of width 1 or 2 for qwen4exp: mirrors core/models/qwen4exp/groups.cpp."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from engine.api.abi import MAX_CARDS


@dataclass(frozen=True, slots=True)
class Group:
    """One tensor-parallel group of 1 or 2 cards holding contiguous layers [l0, l1)."""

    g: int
    w: int
    devs: tuple[int, ...]
    l0: int
    l1: int


def default_group_widths(cards: int) -> tuple[int, ...]:
    """Pairs of 2 plus at most one single of 1."""
    out: list[int] = []
    n = cards
    while n > 0:
        w = 2 if n >= 2 else 1
        out.append(w)
        n -= w
    return tuple(out)


def parse_group_widths(spec: str, cards: int) -> tuple[int, ...]:
    """Parse ENGINE_GROUPS (e.g. '2,1' or '1,1') into widths of 1 or 2 summing to cards."""
    if not spec:
        return ()
    out: list[int] = []
    for raw in spec.split(","):
        part = raw.strip()
        if not part or not part.isdigit():
            raise ValueError(f'ENGINE_GROUPS: bad width in "{spec}"')
        w = int(part)
        if w not in (1, 2):
            raise ValueError(f"ENGINE_GROUPS: width {w} is not 1 or 2")
        out.append(w)
    if sum(out) != cards:
        raise ValueError(f'ENGINE_GROUPS="{spec}" sums to {sum(out)}, not {cards} cards')
    return tuple(out)


def _best_pairs(cards: int, need: int, mem: Sequence[int]) -> list[tuple[int, int]]:
    """Exact search for `need` disjoint pairs minimizing total within-pair VRAM difference."""
    best_imb: int | None = None
    best: list[tuple[int, int]] = []
    cur: list[tuple[int, int]] = []

    def search(mask: int, start: int, cur_imb: int) -> None:
        nonlocal best_imb, best
        if len(cur) == need:
            if best_imb is None or cur_imb < best_imb:
                best_imb = cur_imb
                best = list(cur)
            return
        rem = need - len(cur)
        free_cards = sum(1 for i in range(start, cards) if not (mask & (1 << i)))
        if free_cards < 2 * rem:
            return
        if best_imb is not None and cur_imb >= best_imb:
            return
        for a in range(start, cards):
            if mask & (1 << a):
                continue
            for b in range(a + 1, cards):
                if mask & (1 << b):
                    continue
                cur.append((a, b))
                search(mask | (1 << a) | (1 << b), a + 1, cur_imb + abs(mem[a] - mem[b]))
                cur.pop()

    search(0, 0, 0)
    best.sort()
    return best


def plan_groups(
    cards: int,
    vram: Sequence[int],
    nlayers: int,
    head_draft_bytes: int = 0,
    widths: Sequence[int] = (),
) -> tuple[Group, ...]:
    """Plan groups and weighted layer ranges [l0, l1) for 1..MAX_CARDS cards."""
    if not 1 <= cards <= MAX_CARDS:
        raise ValueError(f"plan_groups: card count {cards} out of range 1..{MAX_CARDS}")
    ws = tuple(widths) if widths else default_group_widths(cards)
    if any(w not in (1, 2) for w in ws):
        raise ValueError("plan_groups: group width must be 1 or 2")
    if sum(ws) != cards:
        raise ValueError("plan_groups: widths do not sum to cards")
    if nlayers < len(ws):
        raise ValueError("plan_groups: fewer layers than groups")

    have_mem = len(vram) >= cards and all(vram[i] > 0 for i in range(cards))
    mem = [vram[i] for i in range(cards)] if have_mem else [1] * cards

    npairs = sum(1 for w in ws if w == 2)
    pairs = _best_pairs(cards, npairs, mem)
    used = {d for pair in pairs for d in pair}
    singles = [i for i in range(cards) if i not in used]

    devs_by_g: list[tuple[int, ...]] = []
    pi = si = 0
    for w in ws:
        if w == 2:
            devs_by_g.append(pairs[pi])
            pi += 1
        else:
            devs_by_g.append((singles[si],))
            si += 1

    ng = len(ws)
    weights = [ws[g] * min(mem[d] for d in devs_by_g[g]) for g in range(ng)]
    if have_mem and head_draft_bytes > 0 and ng > 1:
        last = weights[-1]
        weights[-1] = last - head_draft_bytes if last > head_draft_bytes else max(1, last // 4)
    total_w = sum(weights)

    counts = [0] * ng
    rems = [0] * ng
    for g in range(ng):
        num = nlayers * weights[g]
        c, r = divmod(num, total_w)
        if c == 0:
            c, r = 1, 0
        counts[g] = c
        rems[g] = r
    assigned = sum(counts)
    while assigned < nlayers:
        pick = max(range(ng), key=lambda g: rems[g])
        counts[pick] += 1
        rems[pick] = 0
        assigned += 1
    while assigned > nlayers:
        candidates = [g for g in range(ng) if counts[g] > 1]
        pick = min(candidates, key=lambda g: rems[g])
        counts[pick] -= 1
        rems[pick] = total_w
        assigned -= 1

    groups: list[Group] = []
    cur_l = 0
    for g in range(ng):
        groups.append(Group(g=g, w=ws[g], devs=devs_by_g[g], l0=cur_l, l1=cur_l + counts[g]))
        cur_l += counts[g]
    return tuple(groups)


def page_classes_of(groups: Sequence[Group]) -> int:
    """Maximum group width (1 or 2): the KV page pool's class count."""
    return max((grp.w for grp in groups), default=1)
