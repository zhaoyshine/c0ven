"""Build a loose BF16 MTP folder from a pinned manifest (docs/MODEL_FILES.md)."""

import argparse
import fcntl
import http.client
import json
import os
import re
import urllib.request
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import TypedDict, cast

from tools.model_fetch import CHUNK, HUB, TIMEOUT, Source, sha256_of

_MANIFESTS = Path(__file__).resolve().parents[1] / "docs" / "model"
MODELS = {
    "qwen4": (Source("Qwen/Qwen4-35B-A3B", "849378c8db0d4537b7c6731738147378729d8920"), "mtp-Qwen4-35B-A3B.json"),
    "flash-next": (Source("Qwen/Qwen3.8-Flash-Next", "de4b8e4d43b917e7706784d8bb445c9af86a3540"), "mtp-manifest.json"),
}


class _Tensor(TypedDict):
    shard: str
    file_range: list[int]
    bytes: int
    sha256: str


def _fetch(base: str, tensor: _Tensor, part: Path) -> None:
    start, end = tensor["file_range"]
    span = f"{start}-{end - 1}"
    # A Hub redirect can be signed for just one range. Keep each range's redirect distinct.
    request = urllib.request.Request(f"{base}/{tensor['shard']}?range={span}", headers={"Range": f"bytes={span}"})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            content_range = response.headers.get("Content-Range", "")
            if response.status != 206 or not re.fullmatch(rf"bytes {span}/\d+", content_range):
                raise ValueError(f"{tensor['shard']}: expected HTTP 206 for bytes {span}")
            with part.open("wb") as f:
                remaining = tensor["bytes"]
                while remaining > 0:
                    block = response.read(min(CHUNK, remaining))
                    if not block:
                        return
                    f.write(block)
                    remaining -= len(block)
                if response.read(1):
                    raise ValueError(f"{tensor['shard']}: response exceeds the pinned size for bytes {span}")
    except http.client.IncompleteRead as exc:
        raise OSError(f"{tensor['shard']}: incomplete read for bytes {span}") from exc


def _verify(path: Path, name: str, tensor: _Tensor) -> None:
    if path.stat().st_size != tensor["bytes"] or sha256_of(path) != tensor["sha256"]:
        raise ValueError(f"{name}: size or sha256 differs from the pinned checkpoint; no manifest written")


@contextmanager
def _staging_file(dest: Path) -> Generator[Path]:
    # Lock the directory itself so removing the part cannot split the lock between two writers.
    directory = os.open(dest, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        part = dest / ".mtp-fetch.part"
        part.unlink(missing_ok=True)
        try:
            yield part
        finally:
            part.unlink(missing_ok=True)
    finally:
        os.close(directory)


def install(base: str, manifest: Path, dest: Path) -> None:
    """Build dest from the pinned manifest and its shard base URL. Raise ValueError on a bad range or digest,
    OSError on a failed read or write. Existing weight files must already match."""
    data = manifest.read_bytes()
    tensors = cast(dict[str, _Tensor], json.loads(data))
    dest.mkdir(parents=True, exist_ok=True)
    with _staging_file(dest) as part:
        for name, tensor in tensors.items():
            path = dest / name
            if path.exists():
                _verify(path, name, tensor)
                continue
            print(f"Fetching {name}", flush=True)
            _fetch(base, tensor, part)
            _verify(part, name, tensor)
            try:
                path.hardlink_to(part)
            except FileExistsError:
                _verify(path, name, tensor)
            part.unlink()
        # The engine discovers the head by this file and keys its quantised expert cache by the file's bytes.
        part.write_bytes(data)
        part.replace(dest / "mtp-manifest.json")


def main(argv: list[str] | None = None) -> None:
    """Fetch or verify the selected head; argv defaults to the command line. Exit on bad weights or a failed read."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--dir", type=Path, required=True, help="the mtp/ directory beside the GGUF")
    args = parser.parse_args(argv)
    source, manifest = MODELS[args.model]
    try:
        install(f"{HUB}/{source.repo}/resolve/{source.revision}", _MANIFESTS / manifest, args.dir)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
