#!/usr/bin/env python3
"""一次一次地要长上下文，直到某次的回包塌成同一个词；塌了就停下，日志里带着那次的第一步 NaN。

服务用 start.sh 起（和 cpu-swap-vram 同一套参数），ALCHEMIST_DEBUG=1。每轮记下前端那行的
`longest run`，它 ≥ 6 就是塌了；`engine debug: ---- the step's partials ----` 与
`---- bad CPU misses ----` 则是那一步的现场。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
START = HERE / "start.sh"
HEALTH_TIMEOUT = 900
REQUEST_TIMEOUT = 3600

# 一段够长、够多样的话：长上下文才塌，而且路由要散开，不能全是同一个 token。
PARAGRAPH = (
    "第{n}段：这一节先说清楚问题本身。一个请求的上下文涨到几万 token 之后，回包会从某一刻起变成同一个词反复出现，"
    "并且一直持续到 max_tokens 用完；短上下文完全不出现。我们先把能排除的都排除掉：专家权重没有坏，miss 记录"
    "不是上一层的旧记录，split 的事件顺序正常，swap 与 refill 的搬运没有读写依赖，后台 KV 重映射关掉以后仍然复现，"
    "前缀 checkpoint 关掉以后也仍然复现。剩下的是流式 KV 池这一侧：页在池子与专家缓存之间来回搬，地址不变，"
    "背后的物理块在变。The remaining question is which kernel first writes a value that is not finite, and where the "
    "residual stream picks it up. The answer has to come from a measurement, not from a guess: {n} is the index of "
    "this paragraph, and the numbers around it are here only to keep the routing from repeating.\n"
)


def long_text(chars: int, salt: str = "") -> str:
    out: list[str] = [salt]
    n = 0
    size = 0
    while size < chars:
        n += 1
        s = PARAGRAPH.format(n=n)
        out.append(s)
        size += len(s)
    out.append("上面这些段落请继续往下写，写详细一点，不要总结。")
    return "".join(out)


def engine_lines(log: Path, pattern: str) -> list[str]:
    try:
        text = log.read_text(errors="replace")
    except OSError:
        return []
    return [ln for ln in text.splitlines() if pattern in ln]


def longest_run(log: Path) -> tuple[int, int]:
    """最后一次请求的 longest run 与它的 token；没有就 (0, -1)。"""
    rows = engine_lines(log, "frontend debug:")
    if not rows:
        return 0, -1
    m = re.search(r"longest run (\d+) of id (-?\d+)", rows[-1])
    return (int(m.group(1)), int(m.group(2))) if m else (0, -1)


def healthy(url: str) -> bool:
    try:
        with urllib.request.urlopen(url + "/health", timeout=2) as resp:
            return resp.status == 200
    except (urllib.error.URLError, OSError):
        return False


def ask(url: str, text: str, max_tokens: int) -> tuple[int, int]:
    payload = {
        "model": "default",
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        url + "/v1/chat/completions", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    out: list[str] = []
    usage: dict = {}
    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
        for raw in resp:
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            try:
                ev = json.loads(body)
            except json.JSONDecodeError:
                continue
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                piece = (ch.get("delta") or {}).get("content")
                if piece:
                    out.append(piece)
    return int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--attempts", type=int, default=6)
    ap.add_argument("--chars", type=int, default=110000, help="长文的字符数，约 3.5 字符一个 token")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--port", type=int, default=18081)
    ap.add_argument("--cache", type=Path, default=Path("/tmp/nan-loop-cache"))
    ap.add_argument("--fresh", action="store_true", help="每轮重启服务，保持刚起服务的那套内存状态")
    args = ap.parse_args()

    url = f"http://127.0.0.1:{args.port}"
    log = args.cache / "server.log"
    if args.cache.exists():
        shutil.rmtree(args.cache)
    args.cache.mkdir(parents=True)
    env = {**os.environ, "ENGINE_CACHE_DIR": str(args.cache), "ENGINE_NO_P2P": "1", "ALCHEMIST_DEBUG": "1"}
    with log.open("w") as logf:
        proc = subprocess.Popen(["bash", str(START), str(args.port)], env=env, stdout=logf, stderr=logf)
        try:
            t0 = time.monotonic()
            while time.monotonic() - t0 < HEALTH_TIMEOUT:
                if healthy(url):
                    break
                if proc.poll() is not None:
                    return print(f"服务退出，见 {log}") or 1
                time.sleep(1)
            else:
                return print(f"服务 {HEALTH_TIMEOUT}s 未就绪") or 1
            print(f"服务就绪 {time.monotonic() - t0:.0f}s，日志 {log}", flush=True)
            text = long_text(args.chars)
            for i in range(args.attempts):
                if args.fresh and i:
                    proc.terminate()
                    try:
                        proc.wait(timeout=180)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    logf.close()
                    # 每轮的日志留一份：塌了要看现场，空回包也要看原因。
                    try:
                        shutil.copyfile(log, args.cache / f"server-{i}.log")
                    except OSError:
                        pass
                    log.open("w").close()
                    logf = log.open("w")
                    t = time.monotonic()
                    proc = subprocess.Popen(["bash", str(START), str(args.port)], env=env, stdout=logf, stderr=logf)
                    while time.monotonic() - t < HEALTH_TIMEOUT:
                        if healthy(url):
                            break
                        if proc.poll() is not None:
                            return print(f"服务退出，见 {log}") or 1
                        time.sleep(1)
                    else:
                        return print(f"服务 {HEALTH_TIMEOUT}s 未就绪") or 1
                before = len(engine_lines(log, "---- the step's partials ----"))
                t1 = time.monotonic()
                # 每轮换开头，前缀 checkpoint 对不上，prompt 才会整段重读；否则第 2 次起直接复用。
                prompt, completion = ask(url, f"第 {i + 1} 轮，编号 {i * 7919 + 13}。{text}", args.max_tokens)
                run, tok = longest_run(log)
                bad = len(engine_lines(log, "---- the step's partials ----"))
                print(
                    f"第 {i + 1} 次：prompt {prompt} token，completion {completion}，{time.monotonic() - t1:.0f}s，"
                    f"longest run {run} of id {tok}，新现场 {bad - before}",
                    flush=True,
                )
                if completion == 0:
                    print("这次回包是空的，日志已留在 server-%d.log" % i, flush=True)
                if run >= 6 or bad > before:
                    print("塌了。日志里的第一步 NaN 与现场：", flush=True)
                    for ln in engine_lines(log, "engine debug: ---- the step's partials ----") or []:
                        print("  " + ln, flush=True)
                    for ln in engine_lines(log, "engine debug: step ") or []:
                        print("  " + ln, flush=True)
                    for ln in engine_lines(log, "---- bad CPU misses ----") or []:
                        print("  " + ln, flush=True)
                    return 0
            print("这几次都没塌；把 --attempts 调大再试。", flush=True)
            return 2
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    sys.exit(main())
