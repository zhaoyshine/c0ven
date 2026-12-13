"""The fetcher installs the flat manifest only after checking all the BF16 files."""

import hashlib
import http.client
import io
import json
import math
import multiprocessing
import os
import urllib.request
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import pytest

from engine.models.qwen4exp.draft import read_shapes
from tools import mtp_fetch

NAME = "mtp.fc_embedding.weight"
DATA = b"\x01\x02\x03\x04"


class Reply(io.BytesIO):
    def __init__(self, status: int, content_range: str, data: bytes) -> None:
        super().__init__(data)
        self.status = status
        self.headers = {"Content-Range": content_range}


@pytest.fixture
def manifest(tmp_path: Path) -> Path:
    entry = {
        "shard": "s.safetensors",
        "file_range": [12, 16],
        "shape": [2],
        "dtype": "BF16",
        "bytes": 4,
        "sha256": hashlib.sha256(DATA).hexdigest(),
    }
    path = tmp_path / "pinned.json"
    path.write_text(json.dumps({NAME: entry}))
    return path


def test_download_and_offline_repair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, manifest: Path):
    directory = tmp_path / "mtp"
    marker = directory / "mtp-manifest.json"

    def get(request: urllib.request.Request, **_: int) -> Reply:
        assert request.full_url == "https://test/s.safetensors?range=12-15"
        assert request.get_header("Range") == "bytes=12-15"
        return Reply(206, "bytes 12-15/80", DATA)

    monkeypatch.setattr(urllib.request, "urlopen", get)
    mtp_fetch.install("https://test", manifest, directory)
    assert (directory / NAME).read_bytes() == DATA
    marker.write_text(json.dumps({"repo": "Qwen", "tensors": {NAME: {"shape": [2]}}}))
    monkeypatch.delattr(urllib.request, "urlopen")
    mtp_fetch.install("unused", manifest, directory)
    assert marker.read_bytes() == manifest.read_bytes()
    assert read_shapes(directory) == {NAME: (2,)}


@pytest.mark.parametrize(
    ("reply", "error"),
    [
        ((200, "", DATA), "HTTP 206"),
        ((206, "bytes 0-3/80", DATA), "HTTP 206"),
        ((206, "bytes 12-15/80", DATA[:2]), "size or sha256"),
        ((206, "bytes 12-15/80", bytes(4)), "size or sha256"),
    ],
)
def test_refuses_wrong_response(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, manifest: Path, reply: tuple[int, str, bytes], error: str
):
    def get(_: urllib.request.Request, *, timeout: int) -> Reply:
        return Reply(*reply)

    monkeypatch.setattr(urllib.request, "urlopen", get)
    dest = tmp_path / "mtp"
    with pytest.raises(ValueError, match=error):
        mtp_fetch.install("https://test", manifest, dest)
    assert list(dest.iterdir()) == []


def test_leaves_mismatched_files_alone(tmp_path: Path, manifest: Path):
    (tmp_path / NAME).write_bytes(bytes(4))
    marker = tmp_path / "mtp-manifest.json"
    marker.write_text("old")
    with pytest.raises(ValueError, match="size or sha256"):
        mtp_fetch.install("unused", manifest, tmp_path)
    assert (tmp_path / NAME).read_bytes() == bytes(4)
    assert marker.read_text() == "old"


def test_bounds_an_overlong_response(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, manifest: Path):
    dest = tmp_path / "mtp"

    @contextmanager
    def get(_: urllib.request.Request, *, timeout: int) -> Generator[Reply]:
        with Reply(206, "bytes 12-15/80", DATA + b"extra") as reply:
            try:
                yield reply
            finally:
                assert (dest / ".mtp-fetch.part").read_bytes() == DATA
                assert reply.tell() == len(DATA) + 1

    monkeypatch.setattr(urllib.request, "urlopen", get)
    with pytest.raises(ValueError, match="pinned"):
        mtp_fetch.install("https://test", manifest, dest)
    assert list(dest.iterdir()) == []


def test_cli_reports_incomplete_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, manifest: Path, capsys: pytest.CaptureFixture[str]
):
    class BrokenReply(Reply):
        def read(self, size: int | None = -1) -> bytes:
            raise http.client.IncompleteRead(DATA[:1], len(DATA) - 1)

    def get(_: urllib.request.Request, *, timeout: int) -> Reply:
        return BrokenReply(206, "bytes 12-15/80", b"")

    monkeypatch.setattr(urllib.request, "urlopen", get)
    source, _ = mtp_fetch.MODELS["qwen4"]
    monkeypatch.setitem(mtp_fetch.MODELS, "qwen4", (source, str(manifest)))
    dest = tmp_path / "mtp"
    with pytest.raises(SystemExit) as exc:
        mtp_fetch.main(["qwen4", "--dir", str(dest)])
    assert exc.value.code == 1
    assert capsys.readouterr().err.splitlines() == ["s.safetensors: incomplete read for bytes 12-15"]
    assert list(dest.iterdir()) == []


def test_keeps_tensor_published_during_fetch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, manifest: Path):
    dest = tmp_path / "mtp"
    other = bytes(4)
    other_pin = json.loads(manifest.read_bytes())
    other_pin[NAME]["sha256"] = hashlib.sha256(other).hexdigest()
    other_manifest = json.dumps(other_pin).encode()

    def get(_: urllib.request.Request, *, timeout: int) -> Reply:
        (dest / NAME).write_bytes(other)
        (dest / "mtp-manifest.json").write_bytes(other_manifest)
        return Reply(206, "bytes 12-15/80", DATA)

    monkeypatch.setattr(urllib.request, "urlopen", get)
    with pytest.raises(ValueError, match="size or sha256 differs"):
        mtp_fetch.install("https://test", manifest, dest)
    assert (dest / NAME).read_bytes() == other
    assert (dest / "mtp-manifest.json").read_bytes() == other_manifest


def _stop_mid_fetch(manifest: Path, dest: Path) -> None:
    def stop(_base: str, _tensor: object, part: Path) -> None:
        part.write_bytes(DATA[:2])
        os._exit(17)

    pytest.MonkeyPatch().setattr(mtp_fetch, "_fetch", stop)
    mtp_fetch.install("unused", manifest, dest)


def test_reclaims_interrupted_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, manifest: Path):
    dest = tmp_path / "mtp"
    child = multiprocessing.get_context("spawn").Process(target=_stop_mid_fetch, args=(manifest, dest))
    child.start()
    child.join()
    assert child.exitcode == 17
    assert any(path.is_file() and path.read_bytes() == DATA[:2] for path in dest.rglob("*"))

    def get(_: urllib.request.Request, *, timeout: int) -> Reply:
        return Reply(206, "bytes 12-15/80", DATA)

    monkeypatch.setattr(urllib.request, "urlopen", get)
    mtp_fetch.install("https://test", manifest, dest)
    assert (dest / NAME).read_bytes() == DATA
    assert {path.name for path in dest.iterdir()} == {NAME, "mtp-manifest.json"}


@pytest.mark.parametrize(("model", "router"), [("qwen4", [256, 2048]), ("flash-next", [512, 2560])])
def test_pinned_manifest_matches_loose_weights(model: str, router: list[int]):
    _, manifest = mtp_fetch.MODELS[model]
    tensors = json.loads((Path("docs/model") / manifest).read_bytes())
    assert len(tensors) == 31
    assert tensors["mtp.layers.0.mlp.gate.weight"]["shape"] == router
    for name, entry in tensors.items():
        assert name.startswith("mtp.")
        assert entry["dtype"] == "BF16"
        start, end = entry["file_range"]
        assert end - start == entry["bytes"] == 2 * math.prod(entry["shape"])
