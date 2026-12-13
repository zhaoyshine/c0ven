"""The calibration tool writes the loader's map format and preserves structural IDs."""

import struct
import sys
from pathlib import Path

import pytest
from tokenizers import Regex, Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Split

from tools import dflash_vocab


@pytest.fixture
def target_tokenizer(tmp_path: Path) -> Path:
    tokens = ["aa", "bb", "cc", "dd", " ", "\r\n", "\n\n", "\n", "\t", "x\r", "\u200d", "[STOP]", "[UNK]"]
    tokenizer = Tokenizer(WordLevel({token: i for i, token in enumerate(tokens)}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Split(Regex(r"\r\n|\n\n|\n| "), behavior="isolated")
    tokenizer.add_special_tokens(["[STOP]", "[UNK]"])  # pyright: ignore[reportUnknownMemberType]: untyped list in stub
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    return path


def test_coverage_per_corpus_and_reserved_ids(
    tmp_path: Path, target_tokenizer: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    code = tmp_path / "code"
    code.mkdir()
    (code / "document.txt").write_bytes(b"aa aa aa aa aa aa\r\ndd")
    prose = tmp_path / "prose.txt"
    prose.write_text("bb bb bb bb bb bb\n\ncc", encoding="utf-8")
    output = tmp_path / "draft-vocab.u32"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "dflash_vocab",
            "--tokenizer",
            str(target_tokenizer),
            "--coverage",
            "0.9",
            "--no-fill",
            "--output",
            str(output),
            str(code),
            str(prose),
        ],
    )

    dflash_vocab.main()
    assert output.read_bytes() == struct.pack("<11I", 0, 1, *range(4, 13))
    assert capsys.readouterr().out.count("12/13 tokens") == 2


def test_coverage_tie_goes_to_lower_id(tmp_path: Path, target_tokenizer: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    corpus = tmp_path / "document.txt"
    corpus.write_text("cc\n\nbb", encoding="utf-8")
    output = tmp_path / "draft-vocab.u32"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "dflash_vocab",
            "--tokenizer",
            str(target_tokenizer),
            "--coverage",
            "2/3",
            "--no-fill",
            "--output",
            str(output),
            str(corpus),
        ],
    )

    dflash_vocab.main()
    assert output.read_bytes() == struct.pack("<10I", 1, *range(4, 13))


def test_default_fill_balances_corpora_up_to_max_ids(
    tmp_path: Path, target_tokenizer: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    large = tmp_path / "large.txt"
    # Large corpus: 100 'aa' (id 0), 2 'bb' (id 1; rel 2/102).
    large.write_text(" ".join(["aa"] * 100 + ["bb"] * 2), encoding="utf-8")
    small = tmp_path / "small.txt"
    # Small corpus: 6 'aa' (id 0), 3 'cc' (id 2; rel 3/9), 1 'dd' (id 3; rel 1/9).
    small.write_text(" ".join(["aa"] * 6 + ["cc"] * 3 + ["dd"]), encoding="utf-8")
    output = tmp_path / "draft-vocab.u32"
    # 9 reserved + id 0 (from coverage) + 1 fill slot (cc beats bb on max relative frequency).
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "dflash_vocab",
            "--tokenizer",
            str(target_tokenizer),
            "--coverage",
            "0.5",
            "--max-ids",
            "11",
            "--output",
            str(output),
            str(large),
            str(small),
        ],
    )

    dflash_vocab.main()
    assert output.read_bytes() == struct.pack("<11I", 0, 2, *range(4, 13))


@pytest.mark.parametrize("bad_max_ids", ["0", "65537"])
def test_invalid_max_ids_rejected(
    tmp_path: Path, target_tokenizer: Path, monkeypatch: pytest.MonkeyPatch, bad_max_ids: str
) -> None:
    corpus = tmp_path / "document.txt"
    corpus.write_text("aa", encoding="utf-8")
    output = tmp_path / "draft-vocab.u32"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "dflash_vocab",
            "--tokenizer",
            str(target_tokenizer),
            "--max-ids",
            bad_max_ids,
            "--output",
            str(output),
            str(corpus),
        ],
    )

    with pytest.raises(SystemExit, match="2"):
        dflash_vocab.main()


def test_map_limit_keeps_existing_file(
    tmp_path: Path, target_tokenizer: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus = tmp_path / "document.txt"
    corpus.write_text("aa", encoding="utf-8")
    output = tmp_path / "draft-vocab.u32"
    output.write_bytes(b"old map")
    monkeypatch.setattr(dflash_vocab, "_MAX_IDS", 9)
    monkeypatch.setattr(
        sys,
        "argv",
        ["dflash_vocab", "--tokenizer", str(target_tokenizer), "--output", str(output), str(corpus)],
    )

    with pytest.raises(SystemExit, match="2"):
        dflash_vocab.main()
    assert "map limit is 9" in capsys.readouterr().err
    assert output.read_bytes() == b"old map"
