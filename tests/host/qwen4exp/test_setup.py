from __future__ import annotations

from pathlib import Path

import gguf
import numpy as np
import pytest

from engine.models import ModelSetup
from engine.models.qwen4exp import setup
from engine.models.qwen4exp.setup import draft_dir, table_of, vision_file
from engine.models.qwen_family import file_table
from engine.process import model_module


def test_the_setup_module_is_a_model_setup():
    found: ModelSetup = setup  # basedpyright checks the module against the Protocol
    assert model_module("qwen4exp") is found


def test_draft_dir_prefers_dflash(tmp_path: Path):
    model = tmp_path / "model.gguf"
    assert draft_dir(model) is None
    (tmp_path / "mtp").mkdir()
    (tmp_path / "mtp" / "mtp-manifest.json").write_text("{}")
    assert draft_dir(model) == tmp_path / "mtp"
    (tmp_path / "dflash").mkdir()
    (tmp_path / "dflash" / "model.safetensors").write_bytes(b"")
    assert draft_dir(model) == tmp_path / "mtp"  # no config.json yet
    (tmp_path / "dflash" / "config.json").write_text("{}")
    assert draft_dir(model) == tmp_path / "dflash"


def test_draft_dir_refuses_a_dflash_that_holds_only_the_split_layout(tmp_path: Path):
    model = tmp_path / "model.gguf"
    (tmp_path / "mtp").mkdir()
    (tmp_path / "mtp" / "mtp-manifest.json").write_text("{}")
    (tmp_path / "dflash").mkdir()
    (tmp_path / "dflash" / "dflash-manifest.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match=r"no longer read.*model\.safetensors and config\.json"):
        draft_dir(model)
    (tmp_path / "dflash" / "model.safetensors").write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="no longer read"):
        draft_dir(model)  # one published file is not both
    (tmp_path / "dflash" / "config.json").write_text("{}")
    assert draft_dir(model) == tmp_path / "dflash"  # the published files win


def test_vision_file_is_the_one_mmproj_beside_the_model(tmp_path: Path):
    model = tmp_path / "model-00001-of-00002.gguf"
    assert vision_file(model) is None
    (tmp_path / "mmproj-BF16.gguf").write_bytes(b"")
    assert vision_file(model) == tmp_path / "mmproj-BF16.gguf"
    (tmp_path / "mmproj-F16.gguf").write_bytes(b"")
    assert vision_file(model) is None


def test_qwen4exp_table_and_draft_dir_handle_embedded_nextn(tmp_path: Path):
    model = tmp_path / "model.gguf"
    writer = gguf.GGUFWriter(model, "qwen4exp")
    writer.add_embedding_length(2560)
    writer.add_block_count(3)
    writer.add_nextn_predict_layers(1)
    for name in ("output.weight", "blk.0.ssm_a", "blk.1.attn_k.weight", "blk.2.nextn.eh_proj.weight"):
        writer.add_tensor(name, np.ones(4, dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    file_table.cache_clear()
    table_of.cache_clear()
    table = table_of(model, None)
    assert table.layers == 2
    assert "blk.2.nextn.eh_proj.weight" not in table.by_name()

    (tmp_path / "mtp").mkdir()
    (tmp_path / "mtp" / "mtp-manifest.json").write_text("{}")
    assert draft_dir(model) == model
    (tmp_path / "dflash").mkdir()
    (tmp_path / "dflash" / "model.safetensors").write_bytes(b"")
    (tmp_path / "dflash" / "config.json").write_text("{}")
    assert draft_dir(model) == tmp_path / "dflash"
