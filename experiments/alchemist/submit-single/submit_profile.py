import argparse
import bisect
import json
import re
from collections import Counter, defaultdict

SPAN = b'"event":"span"'
META = b'"event":"meta"'
RE_ID = re.compile(rb'"id":\s*(\d+)')
CONTAINERS = {
    "decode.split", "decode.gpu", "decode.step", "decode.round", "decode.rounds", "decode.setup",
    "decode.commit", "plan", "request", "draft.pflash", "df.submit", "df.context.submit",
    "df.blocks.submit", "swap.round", "layer", "decode.token",
}


def percentile(xs, q):
    if not xs:
        return 0
    s = sorted(xs)
    i = min(len(s) - 1, max(0, round(q * (len(s) - 1))))
    return s[i]


def merge(intervals):
    intervals = sorted(intervals)
    out = []
    for a, b in intervals:
        if b <= a:
            continue
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def overlap_ns(merged, starts, a, b):
    i = bisect.bisect_right(starts, a) - 1
    if i < 0:
        i = 0
    total = 0
    while i < len(merged) and merged[i][0] < b:
        s, e = merged[i]
        if e > a:
            total += min(e, b) - max(s, a)
        i += 1
    return total


def ms(ns):
    return ns / 1e6


def card_of(event, ncards):
    c = event.get("card")
    if isinstance(c, int) and c >= 0:
        return c
    a = (event.get("args") or {}).get("a0")
    if isinstance(a, int) and 0 <= a < max(ncards, 1):
        return a
    return -1


def resolve_parents(paths, needed):
    names = {0: "(root)"}
    if not needed:
        return names
    unresolved = set(needed)
    for path in paths:
        if not unresolved:
            break
        with open(path, "rb") as f:
            for line in f:
                if not unresolved:
                    break
                if SPAN not in line:
                    continue
                m = RE_ID.search(line)
                if not m:
                    continue
                i = int(m.group(1))
                if i in unresolved:
                    e = json.loads(line)
                    names[i] = e.get("name", "?")
                    unresolved.discard(i)
    for i in unresolved:
        names[i] = f"(unresolved {i})"
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("profiles", nargs="+")
    ap.add_argument("--bucket-ms", type=float, default=500.0)
    ap.add_argument("--big-ms", type=float, default=1.0)
    args = ap.parse_args()

    big_ns = int(args.big_ms * 1e6)
    bucket_ns = max(1, int(args.bucket_ms * 1e6))
    meta = {}
    base_ns = None
    spans = 0
    ncards = 0

    submits = []
    submit_by_card = defaultdict(lambda: [0, 0])
    big_submit_records = []
    big_bucket_count = Counter()
    big_bucket_sum = Counter()

    gap_count = 0
    gap_sum = 0
    gap_by_card = defaultdict(lambda: [0, 0])
    big_gap_records = []

    intervals = {"card.submit": [], "cpu.expert": [], "cpu.pool": []}
    container_names = {}

    for path in args.profiles:
        with open(path, "rb") as f:
            for line in f:
                if META in line:
                    if not meta:
                        meta = json.loads(line)
                        ncards = int(meta.get("cards", 0))
                        base_ns = meta.get("created_ns")
                    continue
                if SPAN not in line:
                    continue
                e = json.loads(line)
                spans += 1
                name = e.get("name", "")
                start = int(e["start_ns"])
                dur = int(e["dur_ns"])
                end = start + dur
                if base_ns is None:
                    base_ns = start
                if name in CONTAINERS:
                    container_names[e["id"]] = name
                if name in intervals:
                    intervals[name].append((start, end))
                if name == "card.submit":
                    card = (e.get("args") or {}).get("a0", -1)
                    if not isinstance(card, int):
                        card = -1
                    submits.append(dur)
                    submit_by_card[card][0] += 1
                    submit_by_card[card][1] += dur
                    if dur >= big_ns:
                        parent = int(e.get("parent", 0))
                        big_submit_records.append((parent, start, dur))
                        bucket = max(0, (start - base_ns) // bucket_ns)
                        big_bucket_count[bucket] += 1
                        big_bucket_sum[bucket] += dur
                elif name == "gpu.gap":
                    card = card_of(e, ncards)
                    gap_count += 1
                    gap_sum += dur
                    gap_by_card[card][0] += 1
                    gap_by_card[card][1] += dur
                    if dur >= big_ns:
                        big_gap_records.append((start, end, dur, card))

    needed = {p for p, _, _ in big_submit_records if p}
    names = {0: "(root)"}
    names.update({i: n for i, n in container_names.items() if i in needed})
    missing = needed.difference(names)
    if missing:
        names.update(resolve_parents(args.profiles, missing))

    merged = {"card.submit": merge(intervals["card.submit"]),
              "cpu.expert": merge(intervals["cpu.expert"]),
              "cpu.pool": merge(intervals["cpu.pool"])}
    union = merge(intervals["card.submit"] + intervals["cpu.expert"] + intervals["cpu.pool"])
    union_starts = [s for s, _ in union]
    starts = {k: [s for s, _ in v] for k, v in merged.items()}

    big_gap_count = len(big_gap_records)
    big_gap_sum = sum(d for _, _, d, _ in big_gap_records)
    big_gap_union = 0
    big_gap_each = Counter()
    big_gap_by_card = defaultdict(lambda: [0, 0, 0])
    for start, end, dur, card in big_gap_records:
        u = overlap_ns(union, union_starts, start, end)
        big_gap_union += u
        for k in merged:
            big_gap_each[k] += overlap_ns(merged[k], starts[k], start, end)
        big_gap_by_card[card][0] += 1
        big_gap_by_card[card][1] += dur
        big_gap_by_card[card][2] += u

    parent_count = Counter()
    parent_sum = Counter()
    for parent, _, dur in big_submit_records:
        name = names.get(parent, f"(unresolved {parent})")
        parent_count[name] += 1
        parent_sum[name] += dur

    print(f"profile: {', '.join(args.profiles)}")
    print(f"spans: {spans}  cards: {ncards}  base_ns: {base_ns}")
    total_submit = sum(submits)
    print(f"card.submit: count {len(submits)}  sum {ms(total_submit):.3f} ms  "
          f"mean {ms(total_submit) * 1000 / max(1, len(submits)):.2f} us  "
          f"p50 {ms(percentile(submits, 0.50)) * 1000:.2f} us  "
          f"p99 {ms(percentile(submits, 0.99)) * 1000:.2f} us  max {ms(max(submits) if submits else 0):.3f} ms")
    for card in sorted(submit_by_card):
        n, s = submit_by_card[card]
        label = f"card {card}" if card >= 0 else "card ?"
        print(f"  {label}: count {n}  sum {ms(s):.3f} ms")
    print(f"card.submit >= {args.big_ms:g} ms: count {len(big_submit_records)}  "
          f"sum {ms(sum(d for _, _, d in big_submit_records)):.3f} ms  "
          f"share {100.0 * sum(d for _, _, d in big_submit_records) / max(1, total_submit):.1f}%")
    print(f"  time buckets ({args.bucket_ms:g} ms):")
    for bucket in sorted(big_bucket_count):
        t = bucket * args.bucket_ms / 1000.0
        print(f"    t+{t:9.3f} s  count {big_bucket_count[bucket]}  sum {ms(big_bucket_sum[bucket]):.3f} ms")
    print("  parent:")
    for name, n in sorted(parent_count.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"    {name}  count {n}  sum {ms(parent_sum[name]):.3f} ms")

    print(f"gpu.gap: count {gap_count}  sum {ms(gap_sum):.3f} ms")
    for card in sorted(gap_by_card):
        n, s = gap_by_card[card]
        label = f"card {card}" if card >= 0 else "card ?"
        print(f"  {label}: count {n}  sum {ms(s):.3f} ms")
    print(f"gpu.gap >= {args.big_ms:g} ms: count {big_gap_count}  sum {ms(big_gap_sum):.3f} ms")
    print(f"  overlap union(card.submit, cpu.expert, cpu.pool): {ms(big_gap_union):.3f} ms "
          f"({100.0 * big_gap_union / max(1, big_gap_sum):.1f}% of big-gap time)")
    for k in ("card.submit", "cpu.expert", "cpu.pool"):
        print(f"  overlap {k}: {ms(big_gap_each[k]):.3f} ms")
    for card in sorted(big_gap_by_card):
        n, s, u = big_gap_by_card[card]
        label = f"card {card}" if card >= 0 else "card ?"
        print(f"  {label}: count {n}  gap {ms(s):.3f} ms  overlap {ms(u):.3f} ms")


if __name__ == "__main__":
    main()
