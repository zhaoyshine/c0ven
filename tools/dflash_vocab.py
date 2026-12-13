"""Build a DFlash vocabulary map from whole UTF-8 calibration documents."""

from __future__ import annotations

import argparse
import struct
from collections import Counter
from fractions import Fraction
from pathlib import Path
from tempfile import NamedTemporaryFile
from unicodedata import category

from tokenizers import Tokenizer

_MAX_IDS = 65_536
_DEFAULT_COVERAGE = Fraction("0.999")


def _coverage_fraction(value: str) -> Fraction:
    try:
        coverage = Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise argparse.ArgumentTypeError("expected a fraction in (0, 1]") from exc
    if not 0 < coverage <= 1:
        raise argparse.ArgumentTypeError("expected a fraction in (0, 1]")
    return coverage


def _reserved_ids(tokenizer: Tokenizer) -> set[int]:
    ids = {token_id for token_id, token in tokenizer.get_added_tokens_decoder().items() if token.special}
    for token_id in tokenizer.get_vocab().values():
        text = tokenizer.decode([token_id], skip_special_tokens=False)
        if text.isspace() or any(category(char) in {"Cc", "Cf"} for char in text):
            ids.add(token_id)
    return ids


def _count_tokens(tokenizer: Tokenizer, corpus: Path) -> Counter[int]:
    documents = sorted(corpus.rglob("*.txt")) if corpus.is_dir() else [corpus]
    counts: Counter[int] = Counter()
    for path in documents:
        text = path.read_text(encoding="utf-8", newline="")
        counts.update(tokenizer.encode(text, add_special_tokens=False).ids)
    if not counts:
        raise ValueError(f"{corpus}: no calibration tokens")
    return counts


def _select_ids(counts: Counter[int], reserved: set[int], coverage: Fraction) -> set[int]:
    target = coverage * counts.total()
    covered = sum(counts[token_id] for token_id in reserved)
    selected: set[int] = set()
    ranked = sorted(counts.keys() - reserved, key=lambda token_id: (-counts[token_id], token_id))
    for token_id in ranked:
        if covered >= target:
            break
        selected.add(token_id)
        covered += counts[token_id]
    return selected


def _fill_ids(corpora: dict[Path, Counter[int]], selected: set[int], max_ids: int) -> list[int]:
    if len(selected) >= max_ids:
        return []
    remaining: set[int] = {token_id for counts in corpora.values() for token_id in counts if token_id not in selected}
    if not remaining:
        return []
    totals: dict[Path, int] = {path: counts.total() for path, counts in corpora.items()}
    ranked = sorted(
        remaining,
        key=lambda token_id: (
            -max(counts[token_id] / totals[path] for path, counts in corpora.items()),
            -sum(counts[token_id] for counts in corpora.values()),
            token_id,
        ),
    )
    return ranked[: max_ids - len(selected)]


def main() -> None:
    """Read a target tokenizer and corpora from the CLI; write the map or report an input or I/O error."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True, help="the target model's tokenizer.json")
    parser.add_argument(
        "--coverage",
        type=_coverage_fraction,
        default=_DEFAULT_COVERAGE,
        help="minimum fraction of token occurrences to cover per corpus (default: 0.999)",
    )
    parser.add_argument(
        "--max-ids",
        type=int,
        default=None,
        help=f"maximum token IDs in the output map, in [1, {_MAX_IDS:,}] (default: {_MAX_IDS:,})",
    )
    parser.add_argument(
        "--no-fill",
        action="store_true",
        help="stop at the coverage target instead of filling remaining map slots up to --max-ids",
    )
    parser.add_argument("--output", type=Path, required=True, help="path for draft-vocab.u32")
    parser.add_argument("corpus", type=Path, nargs="+", help="UTF-8 document or directory of .txt files, per workload")
    args = parser.parse_args()
    max_ids = _MAX_IDS if args.max_ids is None else args.max_ids
    if not 1 <= max_ids <= _MAX_IDS:
        parser.error(f"--max-ids must be between 1 and {_MAX_IDS:,}")
    try:
        tokenizer = Tokenizer.from_file(str(args.tokenizer))
    except Exception as exc:
        parser.error(f"{args.tokenizer}: {exc}")
    tokenizer.no_padding()
    tokenizer.no_truncation()
    reserved = _reserved_ids(tokenizer)
    try:
        corpora = {path: _count_tokens(tokenizer, path) for path in args.corpus}
        selected = reserved.copy()
        for counts in corpora.values():
            selected.update(_select_ids(counts, reserved, args.coverage))
        if len(selected) > max_ids:
            parser.error(f"coverage requires {len(selected):,} IDs; the map limit is {max_ids:,}")
        if not args.no_fill:
            selected.update(_fill_ids(corpora, selected, max_ids))
        payload = struct.pack(f"<{len(selected)}I", *sorted(selected))
        with NamedTemporaryFile(dir=args.output.parent, delete_on_close=False) as temp:
            temp.write(payload)
            temp.close()
            Path(temp.name).replace(args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    for path, counts in corpora.items():
        covered = sum(counts[token_id] for token_id in selected)
        print(f"{path}: {covered:,}/{counts.total():,} tokens ({covered / counts.total():.4%})")
    print(f"{args.output}: {len(selected):,} IDs ({len(reserved):,} reserved)")


if __name__ == "__main__":
    main()
