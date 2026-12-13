"""Qwen4 has a separate planner despite sharing the Flash-Next GGUF architecture."""

import json
import os
import struct
from pathlib import Path

import gguf
import numpy as np
import pytest

from engine.memory_plan import PlanError
from engine.models import ModelSetup
from engine.models.qwen4 import setup
from engine.models.qwen4.tensors import table_of
from engine.models.qwen4exp.draft import COMMITTED, draft_per_card, read_gguf_mtp
from engine.models.qwen4exp.tensors import FileTensor, TensorTable
from engine.models.qwen_family import file_table
from engine.models.select import file_family
from engine.process import architecture, model_module
from tests.helpers import plan_options


def write_width(path: Path, width: int | float):
    writer = gguf.GGUFWriter(path, "qwen4exp")
    if isinstance(width, int):
        writer.add_embedding_length(width)
    else:
        writer.add_float32("qwen4exp.embedding_length", width)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


@pytest.mark.parametrize(
    ("width", "expected"), [(2048, "qwen4"), (2048.0, None), (2560, "qwen4exp"), (1536, "qwen4exp")]
)
def test_shared_architecture_dispatches_by_width(tmp_path: Path, width: int | float, expected: str | None):
    path = tmp_path / "model.gguf"
    write_width(path, width)
    if expected is None:
        with pytest.raises(ValueError, match="not an integer"):
            architecture(path)
        with pytest.raises(ValueError, match="not an integer"):
            file_family(path, "qwen4exp", tmp_path / "cache")
        return
    assert architecture(path) == file_family(path, "qwen4exp", tmp_path / "cache") == expected
    with pytest.raises(SystemExit, match="disagrees with the file"):
        file_family(path, "wrong")
    if expected != "qwen4":
        with pytest.raises(SystemExit, match="disagrees with the file"):
            file_family(path, "qwen4")


@pytest.mark.parametrize("replace_file", [True, False])
def test_hinted_restart_rechecks_a_changed_shard_with_the_same_size_and_mtime(tmp_path: Path, replace_file: bool):
    model, other, cache = (tmp_path / name for name in ("model.gguf", "other.gguf", "cache"))
    write_width(model, 2560)
    assert file_family(model, "qwen4exp", cache) == "qwen4exp"
    before = model.stat()
    write_width(other, 2048)
    if replace_file:
        other.replace(model)
    else:
        model.write_bytes(other.read_bytes())
    os.utime(model, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = model.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    assert (after.st_ino != before.st_ino) is replace_file

    file_table.cache_clear()  # A restarted engine retains only the on-disk table.
    assert file_family(model, "qwen4exp", cache) == "qwen4"


@pytest.mark.parametrize("cards", [1, 2])
def test_qwen4_plan_counts_only_the_backbone(cards: int):
    found: ModelSetup = setup
    assert model_module("qwen4") is found
    cfg, plan = setup.open_config(None, plan_options(cards=cards, context=4096, slots=1))
    table = table_of(None, None)
    assert table.field("qwen4exp.block_count") == 41
    assert table.field("qwen4exp.nextn_predict_layers") == 1
    assert (plan.cards, plan.layers, plan.experts_total) == (cards, 40, 40 * 256)
    assert not cfg.draft_dir
    assert not cfg.tensors
    assert plan.draft_per_card == 0


@pytest.mark.parametrize("cards", [1, 2])
def test_checkpoint_copies_ple_history_from_each_card(cards: int):
    _, plan = setup.open_config(None, plan_options(cards=cards, context=4096, checkpoints=2))
    assert plan.checkpoint_bytes == 2 * (65_863_680 + cards * 294_912)


def test_resident_qwen4_pool_without_a_drafter_fits_the_host():
    options = plan_options(cards=2, context=4096, checkpoints=0, ram_max=int(3.05 * 2**30))
    _, plan = setup.open_config(None, options)
    assert plan.streamed_kv_bytes == 0


def test_qwen4_streamed_pool_backs_every_card_aligned_page(tmp_path: Path):
    (tmp_path / "mtp-manifest.json").symlink_to(COMMITTED / "mtp-Qwen4-35B-A3B.json")
    options = plan_options(cards=2, context=32_768, kv_tokens=32_769)
    _, plan = setup.open_config(None, options, draft=tmp_path)
    assert plan.streamed_kv_bytes == 8194 * 4 * 10_880


@pytest.mark.parametrize(
    ("cards", "plain", "mtp", "weight_delta"),
    [(1, 3.56, 4.62, -3_457_024), (2, 2.88, 3.41, 250_093_568)],
)
def test_first_load_matches_the_core_fit(tmp_path: Path, cards: int, plain: float, mtp: float, weight_delta: int):
    (tmp_path / "mtp-manifest.json").symlink_to(COMMITTED / "mtp-Qwen4-35B-A3B.json")
    options = plan_options(cards=cards, slots=4, context=262144, kv_tokens=524288, host_memory=2**38)
    for draft, gib in ((None, plain), (tmp_path, mtp)):
        _, plan = setup.open_config(None, options, draft=draft)
        assert (plan.working_per_card + weight_delta) / 2**30 == pytest.approx(gib, abs=0.03)


def test_qwen4_plan_refuses_the_flash_next_mtp_router():
    with pytest.raises(ValueError, match="Qwen4 MTP needs a 256 by 2048 router"):
        setup.open_config(None, plan_options(context=4096, slots=1), draft=COMMITTED)


def test_qwen4_plan_refuses_the_flash_next_dflash_width(tmp_path: Path):
    header = json.dumps({"layers.0.self_attn.k_proj.weight": {"shape": [512, 2560]}}).encode()
    (tmp_path / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header)
    (tmp_path / "config.json").write_text(json.dumps({"hidden_size": 2560}))
    with pytest.raises(PlanError, match=r"hidden_size 2560 .* Qwen4.*2048"):
        setup.open_config(None, plan_options(context=4096, slots=1), draft=tmp_path)


@pytest.mark.parametrize("cards", [1, 2])
def test_qwen4_plan_sizes_the_raw_mtp_head(tmp_path: Path, cards: int):
    # The planning manifest needs no weight payloads. Check router rows, packed expert slots and split projections.
    mlp, attn = "mtp.layers.0.mlp.", "mtp.layers.0.self_attn."
    shapes = {
        mlp + "gate.weight": [256, 2048],
        mlp + "experts.gate_up_proj": [256, 1024, 2048],
        mlp + "experts.down_proj": [256, 2048, 512],
        mlp + "shared_expert.gate_proj.weight": [512, 2048],
        attn + "k_proj.weight": [512, 2048],
        attn + "v_proj.weight": [512, 2048],
    }
    mtp = tmp_path / "mtp"
    mtp.mkdir()
    (mtp / "mtp-manifest.json").write_text(json.dumps({k: {"dtype": "BF16", "shape": v} for k, v in shapes.items()}))
    directory = setup.draft_dir(tmp_path / "model.gguf")
    assert directory == mtp
    cfg, plan = setup.open_config(None, plan_options(cards=cards, context=4096, slots=1), draft=directory)
    assert cfg.draft_dir == str(mtp)
    packed_matrix = 2048 * (512 // cards) // 32 * 18
    assert plan.draft_per_card == 256 * (2048 * 2 + 3 * packed_matrix + 4) + 3 * 512 * 2048 * 2 // cards


@pytest.mark.parametrize("cards", [1, 2])
def test_dflash_layers_add_split_fp16_rings(tmp_path: Path, cards: int):
    (tmp_path / "config.json").write_text(json.dumps({"hidden_size": 2048}))
    options = plan_options(cards=cards, context=4096, slots=2)

    def working(layers: int) -> int:
        shapes = {f"layers.{i}.self_attn.k_proj.weight": {"shape": [256, 2048]} for i in range(layers)}
        header = json.dumps(shapes).encode()
        (tmp_path / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header)
        _, mp = setup.open_config(None, options, draft=tmp_path)
        return mp.working_per_card

    assert working(5) - working(4) == 2 * 2112 * 2 * (256 // cards) * 2


def _write_embedded_mtp_gguf(path: Path, *, with_tensors: bool = True) -> None:
    writer = gguf.GGUFWriter(path, "qwen4exp")
    writer.add_embedding_length(2048)
    writer.add_block_count(3)
    writer.add_nextn_predict_layers(1)
    writer.add_tensor("output.weight", np.zeros((4, 4), dtype=np.float32))
    writer.add_tensor("blk.0.ssm_a", np.zeros(4, dtype=np.float32))
    writer.add_tensor("blk.1.attn_k.weight", np.zeros((4, 4), dtype=np.float32))
    if with_tensors:
        writer.add_tensor("blk.2.nextn.eh_proj.weight", np.zeros((4, 8), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def test_draft_dir_prefers_dflash_then_embedded_gguf_mtp_then_mtp_dir(tmp_path: Path):
    model = tmp_path / "model.gguf"
    _write_embedded_mtp_gguf(model, with_tensors=True)
    file_table.cache_clear()
    assert setup.draft_dir(model) == model

    mtp = tmp_path / "mtp"
    mtp.mkdir()
    (mtp / "mtp-manifest.json").write_text("{}")
    assert setup.draft_dir(model) == model

    dflash = tmp_path / "dflash"
    dflash.mkdir()
    (dflash / "model.safetensors").write_bytes(b"")
    (dflash / "config.json").write_text("{}")
    assert setup.draft_dir(model) == dflash


def test_draft_dir_falls_back_to_mtp_when_nextn_tensors_are_absent(tmp_path: Path):
    model = tmp_path / "model.gguf"
    _write_embedded_mtp_gguf(model, with_tensors=False)
    mtp = tmp_path / "mtp"
    mtp.mkdir()
    (mtp / "mtp-manifest.json").write_text("{}")
    file_table.cache_clear()
    assert setup.draft_dir(model) == mtp


@pytest.mark.parametrize("cards", [1, 2])
def test_read_gguf_mtp_sizes_quantised_embedded_experts(cards: int):
    e, hc, lr, heads, kv, d, experts, ff = 2048, 4, 256, 16, 2, 256, 256, 512
    h = hc * e
    gate_bytes = experts * e * ff // 256 * 144  # Q4_K (type 12)
    down_bytes = experts * e * ff // 32 * 24  # Q5_1 (type 7)

    def ft(name: str, shape: tuple[int, ...], ggml_type: int = 0, nbytes: int = 0) -> FileTensor:
        return FileTensor(f"blk.40.{name}", "F32", ggml_type, shape, nbytes, 1, 0)

    table = TensorTable(
        (
            ft("nextn.enorm.weight", (e,)),
            ft("nextn.hnorm.weight", (h,)),
            ft("nextn.eh_proj.weight", (2 * e, e), 8),
            ft("nextn.hc_head_norm.weight", (h,)),
            ft("nextn.hc_head_down.weight", (h, lr), 8),
            ft("nextn.hc_head_up.weight", (lr, h), 8),
            ft("hc_attn_norm.weight", (h,)),
            ft("hc_attn_down_inject.weight", (h, lr + hc), 8),
            ft("hc_attn_up.weight", (lr, h), 8),
            ft("hc_ffn_norm.weight", (h,)),
            ft("hc_ffn_down_inject.weight", (h, lr + hc), 8),
            ft("hc_ffn_up.weight", (lr, h), 8),
            ft("attn_q.weight", (e, 2 * heads * d), 14),
            ft("attn_k.weight", (e, kv * d), 14),
            ft("attn_v.weight", (e, kv * d), 14),
            ft("attn_output.weight", (heads * d, e), 14),
            ft("attn_q_norm.weight", (d,)),
            ft("attn_k_norm.weight", (d,)),
            ft("ffn_gate_inp.weight", (e, experts), 0),
            ft("ffn_gate_inp_shexp.weight", (e,), 0),
            ft("ffn_gate_shexp.weight", (e, ff), 8),
            ft("ffn_up_shexp.weight", (e, ff), 8),
            ft("ffn_down_shexp.weight", (ff, e), 8),
            ft("ffn_gate_exps.weight", (e, ff, experts), 12, gate_bytes),
            ft("ffn_up_exps.weight", (e, ff, experts), 12, gate_bytes),
            ft("ffn_down_exps.weight", (ff, e, experts), 7, down_bytes),
        ),
        fields={
            "general.architecture": "qwen4exp",
            "qwen4exp.block_count": 41,
            "qwen4exp.nextn_predict_layers": 1,
        },
    )
    shapes, expert_bytes = read_gguf_mtp(table)
    assert shapes["mtp.layers.0.mlp.gate.weight"] == (experts, e)
    assert expert_bytes == (gate_bytes // experts, down_bytes // experts)
    g_card = (gate_bytes // experts // cards + 255) // 256 * 256
    d_card = (down_bytes // experts // cards + 255) // 256 * 256
    total = draft_per_card(shapes, cards, mtp_expert_bytes=expert_bytes)
    raw_total = draft_per_card(shapes, cards)
    iq4_card = (e * (ff // cards) // 32 * 18 + 255) // 256 * 256
    assert total - raw_total == experts * ((2 * g_card + d_card) - 3 * iq4_card)


def test_open_config_refuses_other_file_as_draft(tmp_path: Path):
    other = tmp_path / "other.gguf"
    other.write_bytes(b"")
    with pytest.raises(ValueError, match="not a drafter directory"):
        setup.open_config(None, plan_options(context=4096, slots=1), draft=other)
