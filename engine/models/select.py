"""Select the engine implementation when two model families share a GGUF architecture."""

from pathlib import Path

import gguf

from engine.gguf_files import first_shard
from engine.models.qwen_family import file_table


def family(architecture: str, embedding_length: object) -> str:
    """Return the implementation name; reject a non-integer width for the shared GGUF identifier."""
    if architecture == "qwen4exp" and embedding_length is not None:
        if type(embedding_length) is not int:
            raise ValueError("qwen4exp.embedding_length is not an integer")
        if embedding_length == 2048:
            return "qwen4"
    return architecture


def file_family(model: Path, hint: str | None = None, cache: Path | None = None) -> str:
    """Read the first shard of `model` and return its implementation. Reject a conflicting architecture hint.
    A Qwen hint lets selection and planning share one read of the tensor table, optionally cached under `cache`."""
    if hint in ("qwen4exp", "qwen4"):
        table = file_table(model, cache)
        arch = table.architecture
        width = table.fields.get(f"{arch}.embedding_length")
    else:
        first = first_shard(model)
        reader = gguf.GGUFReader(first)
        field = reader.get_field("general.architecture")
        if field is None:
            raise SystemExit(f"{first} has no general.architecture")
        arch = str(field.contents())
        embd = reader.get_field(f"{arch}.embedding_length")
        width = embd.contents() if embd else None
    result = family(arch, width)
    if hint is not None and hint not in (arch, result):
        raise SystemExit(f"{model}: --arch {hint!r} disagrees with the file (expected {result})")
    return result
