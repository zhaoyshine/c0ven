"""Packed tensor layouts and embedded prediction layers of Qwen4-35B-A3B."""

from pathlib import Path

import gguf
import numpy as np
import pytest

from engine.api.interface import SplitKind
from engine.models.qwen4.tensors import split_of, table_of
from engine.models.qwen4exp.split import split_of as flash_next_split
from engine.models.qwen_family import file_table


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("attn_qkv_gate.weight", SplitKind.ROWS),
        ("ssm_beta_alpha.weight", SplitKind.ROWS),
        ("hc_attn_down_inject.weight", SplitKind.WHOLE),
        ("hc_ffn_down_inject.weight", SplitKind.WHOLE),
    ],
)
def test_only_qwen4_accepts_fused_tensor_splits(name: str, kind: SplitKind):
    tensor = f"blk.0.{name}"
    assert split_of(tensor) is kind
    with pytest.raises(KeyError, match="no split rule"):
        flash_next_split(tensor)


@pytest.mark.parametrize("name", ["attn_qkv.weight", "attn_gate.weight", "ssm_beta.weight", "hc_attn_inject.weight"])
def test_both_loaders_accept_unpacked_projections(name: str):
    tensor = f"blk.0.{name}"
    assert split_of(tensor) is flash_next_split(tensor) is SplitKind.ROWS


def write_nextn_file(path: Path, total: int, nextn: int) -> None:
    writer = gguf.GGUFWriter(path, "qwen4exp")
    writer.add_embedding_length(2048)
    writer.add_block_count(total)
    writer.add_nextn_predict_layers(nextn)
    for name in ("output.weight", "blk.0.ssm_a", "blk.1.attn_k.weight", "blk.2.nextn.eh_proj.weight"):
        writer.add_tensor(name, np.ones(4, dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def test_gguf_table_excludes_embedded_nextn(tmp_path: Path):
    path = tmp_path / "model.gguf"
    write_nextn_file(path, total=3, nextn=1)
    for cache in (None, tmp_path / "cache", tmp_path / "cache"):
        table_of.cache_clear()
        file_table.cache_clear()
        table = table_of(path, cache)
        assert table.layers == 2
        assert set(table.by_name()) == {"output.weight", "blk.0.ssm_a", "blk.1.attn_k.weight"}
        assert "blk.2.nextn.eh_proj.weight" in file_table(path, cache).by_name()


@pytest.mark.parametrize(("total", "nextn"), [(3, 3), (2, 1), (5, 1)])
def test_invalid_nextn_block_counts_are_rejected(tmp_path: Path, total: int, nextn: int):
    path = tmp_path / "model.gguf"
    write_nextn_file(path, total, nextn)
    with pytest.raises(ValueError, match="block_count"):
        table_of(path, None)
