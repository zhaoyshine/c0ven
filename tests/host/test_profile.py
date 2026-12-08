"""The runtime profile's derived artifacts and validator (docs/PROFILING.md, tools/profile.py)."""

from __future__ import annotations

import json
from pathlib import Path

from tools import profile


def write(path: Path, events: list[dict[str, object]]) -> Path:
    path.write_text("\n".join(json.dumps(e) for e in events) + "\n")
    return path


def span(id: int, parent: int, name: str, start: int, dur: int, *, cat: str = "test") -> dict[str, object]:
    return {
        "event": "span",
        "id": id,
        "parent": parent,
        "trace": 0,
        "name": name,
        "cat": cat,
        "tid": 1,
        "plan": 0,
        "slot": -1,
        "start_ns": start,
        "dur_ns": dur,
        "args": {"a0": 0, "a1": 0},
    }


META = {"event": "meta", "schema": "c0ven.profile/1", "version": "test"}


def test_self_time_takes_the_children_out(tmp_path: Path) -> None:
    path = write(tmp_path / "run.jsonl", [META, span(1, 0, "plan", 100, 100), span(2, 1, "step", 110, 30)])
    spans, _, _ = profile.load([path])
    selfs = profile.self_times(spans)
    assert selfs[1] == 70
    assert selfs[2] == 30


def test_summary_counts_requests_and_cats(tmp_path: Path) -> None:
    rows = [dict(span(1, 0, "plan", 0, 5), trace=7), dict(span(2, 0, "kernel", 0, 3), trace=7, cat="kernel")]
    spans, lost, meta = profile.load([write(tmp_path / "run.jsonl", [META, *rows])])
    result = profile.summary(spans, lost, meta)
    assert result["spans"] == 2
    assert result["requests"] == 1
    assert result["cats"]["kernel"]["count"] == 1


def test_chrome_and_folded(tmp_path: Path) -> None:
    path = write(tmp_path / "run.jsonl", [META, span(1, 0, "plan", 0, 10), span(2, 1, "kernel", 2, 4)])
    spans, _, _ = profile.load([path])
    trace = tmp_path / "trace.json"
    folded = tmp_path / "folded.txt"
    profile.chrome(spans, trace)
    profile.folded(spans, folded)
    assert json.loads(trace.read_text())["traceEvents"][1]["name"] == "kernel"
    assert "plan;kernel" in folded.read_text()


def test_check_accepts_a_sound_file(tmp_path: Path) -> None:
    path = write(tmp_path / "run.jsonl", [META, span(1, 0, "plan", 0, 10), span(2, 1, "kernel", 1, 2)])
    spans, lost, meta = profile.load([path])
    assert profile.check(spans, lost, meta, [path]) == []


def test_check_rejects_a_missing_parent(tmp_path: Path) -> None:
    path = write(tmp_path / "run.jsonl", [META, span(2, 99, "kernel", 1, 2)])
    spans, lost, meta = profile.load([path])
    assert any("parent 99" in p for p in profile.check(spans, lost, meta, [path]))


def test_check_allows_a_parent_known_lost(tmp_path: Path) -> None:
    lost = {"event": "lost", "tid": 1, "first": 99, "last": 99, "count": 1}
    path = write(tmp_path / "run.jsonl", [META, lost, span(2, 99, "kernel", 1, 2)])
    spans, lost_rows, meta = profile.load([path])
    assert profile.check(spans, lost_rows, meta, [path]) == []


def test_check_rejects_duplicate_ids(tmp_path: Path) -> None:
    path = write(tmp_path / "run.jsonl", [META, span(1, 0, "a", 0, 1), span(1, 0, "b", 0, 1)])
    spans, lost, meta = profile.load([path])
    assert any("duplicate" in p for p in profile.check(spans, lost, meta, [path]))


def test_artifacts_writes_summary_trace_and_folded(tmp_path: Path) -> None:
    path = write(tmp_path / "run.jsonl", [META, span(1, 0, "plan", 0, 10), span(2, 1, "matvec", 2, 4)])
    out = tmp_path / "out"
    assert profile.main(["artifacts", str(path), "-o", str(out)]) == 0
    assert {p.name for p in out.iterdir()} == {"summary.json", "trace.json", "folded.txt"}
