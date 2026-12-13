"""The Qwen4 backbone table and its packed tensor layout."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from engine.api.interface import SplitKind
from engine.models.qwen4exp.tensors import TABLES, TensorTable, from_tsv
from engine.models.qwen_family import backbone_split, decoder_table, file_table
from engine.models.select import family

TSV = TABLES / "tensors-Qwen4-35B-A3B-UD-Q4_K_XL.tsv"


def split_of(name: str) -> SplitKind:
    """How a named backbone tensor is placed across cards. Raise KeyError for an unknown tensor."""
    parts = name.split(".", 2)
    if len(parts) == 3 and parts[0] == "blk" and parts[1].isdecimal():
        if parts[2] in ("attn_qkv_gate.weight", "ssm_beta_alpha.weight"):
            return SplitKind.ROWS
        if parts[2] in ("hc_attn_down_inject.weight", "hc_ffn_down_inject.weight"):
            return SplitKind.WHOLE
    return backbone_split(name)


@lru_cache(maxsize=4)
def table_of(model: Path | None, table_cache: Path | None) -> TensorTable:
    """Read the first shard or its cached table, or the committed TSV if model is None.
    Exclude trailing NextN blocks; raise ValueError for unexpected metadata or missing decoder layers."""
    table = file_table(model, table_cache) if model is not None else from_tsv(TSV)
    arch = table.architecture
    if arch != "qwen4exp" or family(arch, table.field(f"{arch}.embedding_length")) != "qwen4":
        raise ValueError("Qwen4-35B-A3B needs qwen4exp with embedding_length 2048")
    return decoder_table(table)
