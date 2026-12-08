"""The runtime profile's decode stages, asserted on a run of the real model (docs/PROFILING.md)."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

pytestmark = pytest.mark.model

ROOT = Path(__file__).resolve().parents[3]
STAGES = {
    "request",
    "request.queue",
    "request.admit",
    "request.submit",
    "request.release",
    "request.tag",
    "plan",
    "prompt.chunk",
    "prompt.windows",
    "decode.step",
    "decode.round",
    "decode.token",
    "decode.choose",
    "decode.sample",
    "decode.embed",
    "decode.setup",
    "decode.kv_need",
    "decode.kv_ahead",
    "decode.kvs",
    "decode.readback",
    "decode.commit",
    "decode.commit.wait",
    "decode.split",
    "ngram",
    "cpu.expert",
    "cpu.pool",
    "io.pages",
    "io.experts.fetch",
    "io.copies",
    "io.page.table",
    "df.plan",
    "df.upload",
    "df.submit",
    "df.context.submit",
    "df.blocks.submit",
    "df.wait",
    "df.readback",
    "draft.dflash",
    "draft.begin",
    "draft.confirm",
    "draft.request",
    "draft.advance",
    "draft.finish",
    "swap.plan",
    "swap.round",
    "swap.apply",
    "swap.start",
    "swap.bg",
    "swap.fill",
    "swap.release",
    "swap.settle",
}


def model_file() -> Path | None:
    if name := os.environ.get("FLASH_MODEL"):
        path = Path(name)
        return path if path.is_file() else None
    folder = Path(os.environ.get("FLASH_MODEL_DIR", "/models"))
    shards = sorted(folder.glob("*-00001-of-*.gguf")) or sorted(folder.glob("*.gguf"))
    return shards[0] if shards else None


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_ready(base: str, proc: subprocess.Popen[bytes]) -> None:
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise AssertionError("the engine exited before it was ready")
        try:
            with urllib.request.urlopen(f"{base}/health", timeout=5):
                return
        except OSError:
            time.sleep(1)
    raise AssertionError("the engine was not ready in 600 s")


def ask(base: str) -> None:
    body = json.dumps(
        {
            "model": "default",
            "messages": [
                {
                    "role": "user",
                    "content": "\n".join(f"Line {i}: the quick brown fox jumps over the lazy dog." for i in range(400))
                    + "\nCount from one to sixteen.",
                }
            ],
            "max_tokens": 16,
        }
    ).encode()
    req = urllib.request.Request(
        f"{base}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        assert resp.status == 200


def spans(folder: Path) -> set[str]:
    files = sorted(folder.glob("*.jsonl"), key=lambda p: p.stat().st_mtime)
    assert files, "the run wrote no profile file"
    names: set[str] = set()
    with files[-1].open() as f:
        for line in f:
            row = json.loads(line)
            if row.get("event") == "span":
                names.add(row["name"])
    return names


@pytest.mark.skipif(not os.environ.get("FLASH_PROFILE_RUN"), reason="set FLASH_PROFILE_RUN=1 to run the engine")
def test_every_decode_stage_is_a_span(tmp_path: Path) -> None:
    model = model_file()
    assert model is not None, "no GGUF file (set FLASH_MODEL or FLASH_MODEL_DIR)"
    if not (model.parent / "dflash").is_dir():
        pytest.skip("no DFlash drafter beside the model")
    library = Path(os.environ.get("ENGINE_LIBRARY", ROOT / "build/core/libengine.so"))
    assert library.is_file(), f"no engine library at {library}"
    cache = Path(os.environ.get("FLASH_PROFILE_CACHE", tmp_path / "cache"))
    context = os.environ.get("FLASH_PROFILE_CONTEXT", "262144")
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    env = {
        **os.environ,
        "ENGINE_LIBRARY": str(library),
        "ENGINE_CACHE_DIR": str(cache),
        "ENGINE_NO_P2P": "1",
        "ALCHEMIST_PREF_ON": "1",
        "PYTHONPATH": str(ROOT),
        "ZE_ENABLE_PCI_ID_DEVICE_ORDER": "1",
        "ZES_ENABLE_SYSMAN": "1",
        "EnableDeferBacking": "0",
    }
    cmd = [
        os.environ.get("ENGINE_PYTHON", sys.executable),
        "-m",
        "frontend",
        "--model",
        str(model),
        "--slots",
        "1",
        "--context",
        context,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--engine-arg=--table-cache",
        "--engine-arg",
        str(cache / "tables"),
    ]
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_ready(base, proc)
        ask(base)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    missing = STAGES - spans(cache / "profiles")
    assert not missing, f"no span for {sorted(missing)}"
