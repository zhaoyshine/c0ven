"""Read a c0ven runtime profile (docs/PROFILING.md): a JSONL span stream, one object a line.

    python -m tools.profile summary run.jsonl
    python -m tools.profile chrome run.jsonl -o trace.json
    python -m tools.profile folded run.jsonl -o folded.txt
    python -m tools.profile artifacts run.jsonl
    python -m tools.profile check run.jsonl

The summary, folded stacks and Chrome/Perfetto trace are all derived from the same raw spans; self time is a span's
duration less the union of its children's.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA = "c0ven.profile/1"
REQUIRED = ("event",)


@dataclass(slots=True)
class Span:
    id: int
    parent: int
    trace: int
    name: str
    cat: str
    tid: int
    plan: int
    slot: int
    start_ns: int
    dur_ns: int
    a0: int
    a1: int
    flags: tuple[str, ...] = ()
    card: int = -1

    @property
    def end_ns(self) -> int:
        return self.start_ns + self.dur_ns


def read_lines(paths: Iterable[Path]) -> Iterator[dict[str, Any]]:
    for path in paths:
        with path.open() as f:
            for n, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise SystemExit(f"{path}:{n}: not JSON: {exc}") from exc


def load(paths: Iterable[Path]) -> tuple[list[Span], list[str], dict[str, Any]]:
    spans: list[Span] = []
    lost: list[str] = []
    meta: dict[str, Any] = {}
    for ev in read_lines(paths):
        kind = ev.get("event")
        if kind == "meta":
            meta = ev
        elif kind == "lost":
            lost.append(f"tid {ev.get('tid')}: {ev.get('count')} spans, ids {ev.get('first')}-{ev.get('last')}")
        elif kind == "span":
            args: dict[str, Any] = ev.get("args") or {}
            spans.append(
                Span(
                    id=int(ev["id"]),
                    parent=int(ev.get("parent", 0)),
                    trace=int(ev.get("trace", 0)),
                    name=str(ev.get("name", "")),
                    cat=str(ev.get("cat", "")),
                    tid=int(ev.get("tid", 0)),
                    plan=int(ev.get("plan", 0)),
                    slot=int(ev.get("slot", -1)),
                    start_ns=int(ev["start_ns"]),
                    dur_ns=int(ev["dur_ns"]),
                    a0=int(args.get("a0", 0)),
                    a1=int(args.get("a1", 0)),
                    flags=tuple(ev.get("flags") or ()),
                    card=int(ev.get("card", -1)),
                )
            )
    return spans, lost, meta


def self_times(spans: list[Span]) -> dict[int, int]:
    """Each span's duration less the union of its children's, keyed by id."""
    children: dict[int, list[Span]] = defaultdict(list)
    for s in spans:
        children[s.parent].append(s)
    out: dict[int, int] = {}
    for s in spans:
        busy = 0
        cursor = s.start_ns
        for child in sorted(children.get(s.id, ()), key=lambda c: c.start_ns):
            a = max(child.start_ns, cursor, s.start_ns)
            b = min(child.end_ns, s.end_ns)
            if b > a:
                busy += b - a
                cursor = b
        out[s.id] = max(0, s.dur_ns - busy)
    return out


def path_of(span: Span, by_id: dict[int, Span]) -> tuple[str, ...]:
    names: list[str] = [span.name]
    seen = {span.id}
    parent = span.parent
    while parent and parent in by_id and parent not in seen:
        seen.add(parent)
        p = by_id[parent]
        names.append(p.name)
        parent = p.parent
    names.reverse()
    return tuple(names)


def percentile(values: list[int], q: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    i = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return ordered[i]


def summary(spans: list[Span], lost: list[str], meta: dict[str, Any]) -> dict[str, Any]:
    selfs = self_times(spans)
    by_cat: dict[str, dict[str, int]] = {}
    for s in spans:
        c = by_cat.setdefault(s.cat, {"count": 0, "total_ns": 0, "self_ns": 0})
        c["count"] += 1
        c["total_ns"] += s.dur_ns
        c["self_ns"] += selfs[s.id]
    by_name: dict[str, list[int]] = defaultdict(list)
    for s in spans:
        by_name[s.name].append(selfs[s.id])
    names: list[dict[str, Any]] = [
        {
            "name": name,
            "count": len(vals),
            "self_ns": sum(vals),
            "p50_ns": percentile(vals, 0.50),
            "p99_ns": percentile(vals, 0.99),
        }
        for name, vals in by_name.items()
    ]
    names.sort(key=lambda r: (-r["self_ns"], r["name"]))
    return {
        "schema": meta.get("schema"),
        "version": meta.get("version"),
        "spans": len(spans),
        "threads": len({s.tid for s in spans}),
        "requests": len({s.trace for s in spans if s.trace}),
        "lost": lost,
        "cats": by_cat,
        "names": names,
    }


def chrome(spans: list[Span], out: Path) -> None:
    events = [
        {
            "name": s.name,
            "cat": s.cat,
            "ph": "X",
            "ts": s.start_ns / 1e3,
            "dur": s.dur_ns / 1e3,
            "pid": 0,
            "tid": s.tid,
            "args": {"id": s.id, "trace": s.trace, "plan": s.plan, "slot": s.slot, "a0": s.a0, "a1": s.a1},
        }
        for s in spans
    ]
    out.write_text(json.dumps({"traceEvents": events, "displayTimeUnit": "ns"}))
    print(f"{len(events)} events to {out}")


def folded(spans: list[Span], out: Path) -> None:
    by_id = {s.id: s for s in spans}
    selfs = self_times(spans)
    stacks: dict[str, int] = defaultdict(int)
    for s in spans:
        stacks[";".join(path_of(s, by_id))] += selfs[s.id]
    with out.open("w") as f:
        for stack, ns in sorted(stacks.items(), key=lambda kv: (-kv[1], kv[0])):
            f.write(f"{stack} {ns}\n")
    print(f"{len(stacks)} stacks to {out}")


def check(spans: list[Span], lost: list[str], meta: dict[str, Any], paths: list[Path]) -> list[str]:
    problems: list[str] = []
    if meta.get("schema") != SCHEMA:
        problems.append(f"missing or wrong meta schema, wanted {SCHEMA}")
    ids: set[int] = set()
    known = {s.id for s in spans}
    lost_ids: list[tuple[int, int]] = []
    for line in lost:
        match = re.search(r"ids (\d+)-(\d+)", line)
        if match:
            lost_ids.append((int(match.group(1)), int(match.group(2))))
    for s in spans:
        if s.id in ids:
            problems.append(f"duplicate span id {s.id}")
        ids.add(s.id)
        if s.dur_ns < 0:
            problems.append(f"span {s.id} has negative duration")
        if s.parent and s.parent not in known and not any(a <= s.parent <= b for a, b in lost_ids):
            problems.append(f"span {s.id} has parent {s.parent}, not in the file and not known lost")
        if s.end_ns < s.start_ns:
            problems.append(f"span {s.id} ends before it starts")
    return problems


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m tools.profile", description=(__doc__ or "").splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("summary", "chrome", "folded", "artifacts", "check"):
        q = sub.add_parser(name)
        q.add_argument("files", nargs="+", type=Path)
        q.add_argument("-o", "--out", type=Path)
        q.add_argument("--top", type=int, default=30)
    args = p.parse_args(argv)
    spans, lost, meta = load(args.files)
    if args.command == "check":
        problems = check(spans, lost, meta, args.files)
        for line in problems:
            print(line, file=sys.stderr)
        print(f"{len(spans)} spans; {'ok' if not problems else f'{len(problems)} problems'}")
        return 1 if problems else 0
    result = summary(spans, lost, meta)
    if args.command == "summary":
        print(
            f"{result['spans']} spans, {result['threads']} threads, {result['requests']} requests, "
            f"version {result['version']}, lost {len(lost)}"
        )
        print(f"{'cat':<12} {'count':>10} {'total ms':>12} {'self ms':>12}")
        for cat, row in sorted(result["cats"].items(), key=lambda kv: -kv[1]["self_ns"]):
            print(f"{cat:<12} {row['count']:>10} {row['total_ns'] / 1e6:>12.3f} {row['self_ns'] / 1e6:>12.3f}")
        print(f"\n{'name':<40} {'count':>8} {'self ms':>10} {'p50 us':>10} {'p99 us':>10}")
        for row in result["names"][: args.top]:
            print(
                f"{row['name'][:40]:<40} {row['count']:>8} {row['self_ns'] / 1e6:>10.3f} "
                f"{row['p50_ns'] / 1e3:>10.1f} {row['p99_ns'] / 1e3:>10.1f}"
            )
        return 0
    if args.command == "chrome":
        chrome(spans, args.out or Path("trace.json"))
        return 0
    if args.command == "folded":
        folded(spans, args.out or Path("folded.txt"))
        return 0
    # artifacts
    base = args.files[0]
    out_dir = args.out or base.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(result, indent=2))
    chrome(spans, out_dir / "trace.json")
    folded(spans, out_dir / "folded.txt")
    print(f"artifacts in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
