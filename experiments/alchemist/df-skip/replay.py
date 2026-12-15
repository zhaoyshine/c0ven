#!/usr/bin/env python3
"""df-skip's replay: what a draft round's stop was worth, and what a backoff would have saved.

Reads the CSV `stop_trace` writes (one line a plan: the counters the plan added) and answers three questions:

  1. How often did a plan's draft pass make no draft at all, and how often did the round it fed accept none?
  2. Does a wasted round follow a wasted round? A backoff needs that: it acts on the next request from the last one.
  3. For a trigger and a skip count, what would the skips have cost? A skipped request turns its round into a plain
     step: one token, no block pass. The two are compared per token, since a round and a step make different numbers of
     tokens.

The trace is a replay, not a rerun: the rounds after a skip would draft from other history, which this cannot know. The
cost of a skip is therefore measured against what that round actually made, the best case for the policy.
"""
import statistics
import sys
from collections import Counter

PLAN, TOKENS, STEPS, ROUNDS, RUNS, STOP_P, STOP_MAX = 0, 1, 2, 3, 4, 5, 6
STOP_SHARE, STOP_CHOICE, DRAFTS, ACCEPTED, ROUND_US, STEP_US, DRAFT_US, PASSES = 7, 8, 9, 10, 11, 12, 13, 14

# A skipped request keeps the context pass, which writes the confirmed token into the ring: the drafter's keys and
# values product and its prep, no block layers and no head. The recorded products put it near 0.1 ms
# (experiments/alchemist/hc-down-scalar/README.md: df_qkv 14.57 us a pass at one row).
CONTEXT_US = 100.0


def load(path):
    rows = []
    for line in open(path):
        if line.startswith("#") or line.startswith("plan,") or line.startswith("SUMMARY"):
            continue
        rows.append([float(x) for x in line.strip().split(",")])
    return rows


def signals(rows):
    """Each plan's signal: whether its draft pass was worth nothing, by six readings."""
    out = {}
    for name, test in (
        ("no draft (the policy's own)", lambda r: r[ROUNDS] == 1 and r[DRAFTS] == 0),
        ("stopped at p", lambda r: r[ROUNDS] == 1 and r[STOP_P] == 1),
        ("one draft at most", lambda r: r[ROUNDS] == 1 and r[DRAFTS] <= 1),
        ("two drafts at most", lambda r: r[ROUNDS] == 1 and r[DRAFTS] <= 2),
        ("accepted none", lambda r: r[ROUNDS] == 1 and r[ACCEPTED] == 0),
        ("accepted one at most", lambda r: r[ROUNDS] == 1 and r[ACCEPTED] <= 1),
    ):
        out[name] = [1 if test(r) else 0 for r in rows]
    return out


def policy(rows, sig, trigger, skip, step_us):
    """The replay: after `trigger` signals running, the next `skip` requests run no block pass.

    Returns the ms the policy added (positive: it lost time), the skips it fired and the drafts it gave up.
    """
    streak = skipped = fired = 0
    delta_ms = 0.0
    lost = 0.0
    for i, r in enumerate(rows):
        if r[ROUNDS] != 1:
            continue  # a plan that made no request; nothing to skip
        if skipped > 0:
            skipped -= 1
            with_us = step_us + CONTEXT_US
            without_us = (r[ROUND_US] + r[DRAFT_US]) / (1.0 + r[ACCEPTED])
            delta_ms += (with_us - without_us) / 1e3
            lost += r[ACCEPTED]
            continue
        if sig[i]:
            streak += 1
            if streak >= trigger:
                fired += 1
                skipped, streak = skip, 0
        else:
            streak = 0
    return delta_ms, fired, lost


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    rows = load(sys.argv[1])
    rounds = [r for r in rows if r[ROUNDS] == 1]
    steps = [r for r in rows if r[ROUNDS] == 0]
    step_us = statistics.median([r[STEP_US] for r in steps]) if steps else 0.0
    round_us = statistics.median([r[ROUND_US] for r in rounds])
    pass_us = statistics.median([r[DRAFT_US] for r in rounds])
    acc = sum(r[ACCEPTED] for r in rounds) / len(rounds)
    decode_s = sum(r[ROUND_US] + r[DRAFT_US] for r in rounds) + sum(r[STEP_US] for r in steps)
    print(f"{sys.argv[1]}: {len(rows)} plans, {len(rounds)} rounds, {len(steps)} plain steps, decode {decode_s / 1e6:.1f} s")
    print(f"  drafts a round {sorted(Counter(int(r[DRAFTS]) for r in rounds).items())}")
    print(f"  accepted a round {sorted(Counter(int(r[ACCEPTED]) for r in rounds).items())}")
    print(f"  stops: p {sum(r[STOP_P] for r in rounds):.0f}, max {sum(r[STOP_MAX] for r in rounds):.0f}")
    print(f"  median round {round_us:.0f} us, plain step {step_us:.0f} us, draft pass {pass_us:.0f} us")
    print(f"  a round makes {1 + acc:.2f} tokens at {(round_us + pass_us) / 1e3 / (1 + acc):.1f} ms a token; "
          f"a plain step 1 at {(step_us + CONTEXT_US) / 1e3:.1f}")
    if not rounds:
        return

    sig = signals(rows)
    print("\n  signal                     fired   next|this   base    streaks")
    for name, s in sig.items():
        pairs = list(zip(s, s[1:]))
        both = sum(1 for a, b in pairs if a and b)
        first = sum(1 for a, b in pairs if a)
        streak, hist = 0, Counter()
        for v in s:
            if v:
                streak += 1
            elif streak:
                hist[streak] += 1
                streak = 0
        if streak:
            hist[streak] += 1
        print(f"  {name:<26} {sum(s):5d}   {both / first if first else 0:8.3f}   {sum(s) / len(s):6.3f}   "
              f"{sorted(hist.items())}")
    print("  (next|this: the chance the plan after a signal's plan raises it again; base: how often it fires at all)")

    print("\n  the policy over the trace; ms added is the skipped rounds' per-token rate against a plain step's")
    print("  signal                     trigger skip  fired   ms added   of the run   drafts given up")
    for name, s in sig.items():
        for trigger, skip in ((1, 1), (2, 1), (2, 2), (3, 2)):
            delta_ms, fired, lost = policy(rows, s, trigger, skip, step_us)
            print(f"  {name:<26} {trigger:7d} {skip:4d} {fired:6d} {delta_ms:10.1f} {delta_ms / (decode_s / 1e3):11.1%} "
                  f"{lost:16.0f}")


if __name__ == "__main__":
    main()
