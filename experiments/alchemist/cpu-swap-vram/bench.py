#!/usr/bin/env python3
"""一次 A/B 臂：起服务、跑 decode、收引擎计数与 profiler 窗口，写一行 JSON。"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
START = HERE / "start.sh"
REQUEST_TIMEOUT = 3600
HEALTH_TIMEOUT = 900
TERM_GRACE = 60
PROFILE_NAMES = {
    "cpu.pool": "cpu.pool",
    "swap.round": "swap.round",
    "swap.bg": "swap.bg",
    "swap.fill": "swap.fill",
    "swap.choose": "swap.choose",
    "swap.apply": "swap.apply",
    "cpu.expert": "cpu.expert",
}


def healthy(url: str) -> bool:
    try:
        with urllib.request.urlopen(url + "/health", timeout=2) as resp:
            return resp.status == 200
    except (urllib.error.URLError, OSError):
        return False


def metrics(url: str) -> dict:
    with urllib.request.urlopen(url + "/metrics", timeout=60) as resp:
        return json.loads(resp.read())


def stream_chat(url: str, messages: list[dict], max_tokens: int) -> dict:
    payload = {
        "model": "default",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    sent = time.perf_counter()
    arrivals: list[float] = []
    usage: dict = {}
    finish = None
    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
        for raw in resp:
            if not raw.startswith(b"data:"):
                continue
            data = raw.removeprefix(b"data:").strip()
            if data == b"[DONE]":
                break
            chunk = json.loads(data)
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                piece = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
                finish = choice.get("finish_reason") or finish
                if piece:
                    arrivals.append(time.perf_counter() - sent)
    completion = int(usage.get("completion_tokens") or 0)
    span = arrivals[-1] - arrivals[0] if len(arrivals) > 1 else 0.0
    return {
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": completion,
        "decode_tok_s": (completion - 1) / span if span and completion > 1 else float("nan"),
        "ttft_s": arrivals[0] if arrivals else float("nan"),
        "finish": finish,
    }


WARMUP = "csv-warm\nWrite a detailed story about a fox, at least 10,000 words in length."
PROMPTS = [
    "csv-ab-0\nWrite a detailed story about a fox, at least 10,000 words in length.",
    "csv-ab-1\nWrite a detailed story about a fox, at least 10,000 words in length.",
    "csv-ab-2\nWrite a detailed story about a fox, at least 10,000 words in length.",
]


def prompt(i: int) -> str:
    return PROMPTS[i % len(PROMPTS)]


def core_snapshot(url: str) -> dict:
    m = metrics(url)
    core = {k: v for k, v in (m.get("core") or {}).items() if isinstance(v, (int, float))}
    core["experts_cached"] = m.get("engine", {}).get("experts_cached")
    return core


def delta(after: dict, before: dict) -> dict:
    return {k: after.get(k, 0) - before.get(k, 0) for k in after if isinstance(after.get(k), (int, float))}


def parse_profiles(profile_dir: Path, windows: list[tuple[int, int]]) -> dict:
    sums = {name: {"count": 0, "dur_ns": 0} for name in PROFILE_NAMES}
    pool_by_tid: dict[int, dict] = {}
    threads: dict[int, str] = {}
    yield_samples = 0
    files = sorted(profile_dir.glob("c0ven-profile-*.jsonl"))
    if not files:
        return {"files": 0, "spans": sums, "sched_yield_samples": 0, "cpu_pool_by_tid": [], "threads": {}}
    for path in files:
        with path.open("r", errors="replace") as f:
            for line in f:
                if '"event":"sample"' in line:
                    if "sched_yield" in line:
                        yield_samples += 1
                    continue
                if '"event":"thread"' in line:
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue
                    threads[rec.get("tid")] = rec.get("name")
                    continue
                if "cpu.pool" not in line and "swap." not in line and "cpu.expert" not in line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if rec.get("event") != "span":
                    continue
                name = PROFILE_NAMES.get(rec.get("name"))
                if name is None:
                    continue
                start, dur, tid = rec.get("start_ns"), rec.get("dur_ns"), rec.get("tid")
                if not isinstance(start, int) or not isinstance(dur, int):
                    continue
                if not any(lo <= start < hi for lo, hi in windows):
                    continue
                sums[name]["count"] += 1
                sums[name]["dur_ns"] += dur
                if name == "cpu.pool":
                    e = pool_by_tid.setdefault(tid, {"count": 0, "dur_ns": 0})
                    e["count"] += 1
                    e["dur_ns"] += dur
    by_tid = [
        {"tid": tid, "name": threads.get(tid), "count": v["count"], "ms": round(v["dur_ns"] / 1e6, 1)}
        for tid, v in sorted(pool_by_tid.items(), key=lambda kv: -kv[1]["count"])
    ]
    return {
        "files": len(files),
        "spans": sums,
        "sched_yield_samples": yield_samples,
        "cpu_pool_by_tid": by_tid,
        "threads": threads,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--label", required=True)
    p.add_argument("--pref", default="1")
    p.add_argument("--port", type=int, default=18080)
    p.add_argument("--runs", type=int, default=2)
    p.add_argument("--tokens", type=int, default=512)
    p.add_argument("--warmup-tokens", type=int, default=512)
    p.add_argument("--engine-cache", default="/tmp/csv-engine-cache")
    p.add_argument("--out", default=str(HERE / "results.jsonl"))
    p.add_argument("--keep-profiles", action="store_true")
    args = p.parse_args()

    url = f"http://127.0.0.1:{args.port}"
    if healthy(url):
        sys.exit(f"{url} 已有服务在跑")

    cache = Path(args.engine_cache)
    if cache.exists():
        shutil.rmtree(cache)
    cache.mkdir(parents=True)

    env = {
        **os.environ,
        "ENGINE_CACHE_DIR": str(cache),
        "ENGINE_NO_P2P": "1",
        "ALCHEMIST_PREF_ON": args.pref,
    }
    log = cache / "server.log"
    logf = log.open("w")
    proc = subprocess.Popen(["bash", str(START), str(args.port)], env=env, stdout=logf, stderr=logf)
    record: dict = {"label": args.label, "tokens": args.tokens, "pref": args.pref}
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < HEALTH_TIMEOUT:
            if healthy(url):
                break
            if proc.poll() is not None:
                sys.exit(f"服务退出，见 {log}")
            time.sleep(1)
        else:
            sys.exit(f"服务 {HEALTH_TIMEOUT}s 未就绪")
        record["load_s"] = round(time.monotonic() - t0, 1)
        record["experts_cached"] = metrics(url).get("engine", {}).get("experts_cached")

        before = core_snapshot(url)
        w = stream_chat(url, [{"role": "user", "content": WARMUP}], args.warmup_tokens)
        record["warmup_tok_s"] = w["decode_tok_s"]

        runs = []
        windows = []
        for i in range(args.runs):
            lo = time.monotonic_ns()
            r = stream_chat(url, [{"role": "user", "content": prompt(i)}], args.tokens)
            hi = time.monotonic_ns()
            windows.append((lo, hi))
            after = core_snapshot(url)
            runs.append({**r, "core": delta(after, before)})
            before = after
        proc.terminate()
        proc.wait(timeout=TERM_GRACE)
        logf.close()
        record["runs"] = runs
        record["decode_tok_s"] = statistics.median(r["decode_tok_s"] for r in runs)
        record["decode_tok_s_all"] = [round(r["decode_tok_s"], 2) for r in runs]

        prof = parse_profiles(cache / "profiles", windows)
        record["profile_files"] = prof["files"]
        record["sched_yield_samples"] = prof["sched_yield_samples"]
        steps = sum(r["core"].get("steps", 0) + r["core"].get("rounds", 0) for r in runs)
        span_ms = {k: round(v["dur_ns"] / 1e6, 1) for k, v in prof["spans"].items()}
        record["profile_ms"] = span_ms
        record["profile_ms_per_step"] = {k: round(v / steps, 3) for k, v in span_ms.items()} if steps else {}
        record["cpu_pool_by_tid"] = prof["cpu_pool_by_tid"]
        engine_pool = prof["cpu_pool_by_tid"][0] if prof["cpu_pool_by_tid"] else None
        record["engine_cpu_pool_ms_per_step"] = (
            round(engine_pool["ms"] / steps, 3) if engine_pool and steps else None
        )
        record["steps"] = steps
        record["swap_rounds"] = sum(r["core"].get("swap_rounds", 0) for r in runs)
        record["swaps"] = sum(r["core"].get("swaps", 0) for r in runs)
        record["swap_ns_per_step_ms"] = (
            round(sum(r["core"].get("swap_ns", 0) for r in runs) / steps / 1e6, 3) if steps else None
        )
        record["step_misses_per_row"] = (
            round(
                sum(r["core"].get("step_misses", 0) + r["core"].get("round_misses", 0) for r in runs)
                / max(1, sum(r["core"].get("step_rows", 0) + r["core"].get("round_rows", 0) for r in runs)),
                3,
            )
            if steps
            else None
        )
        record["layer_accepted_per_run"] = (
            round(
                sum(r["core"].get("layer_accepted", 0) for r in runs)
                / max(1, sum(r["core"].get("layer_runs", 0) for r in runs)),
                3,
            )
            if steps
            else None
        )
        if not args.keep_profiles:
            shutil.rmtree(cache / "profiles", ignore_errors=True)
    finally:
        if proc.poll() is None:
            proc.kill()
        logf.close()
        if record.get("runs") is None and log.exists():
            record["server_log_tail"] = log.read_text(errors="replace")[-2000:]

    with open(args.out, "a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps(record, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
