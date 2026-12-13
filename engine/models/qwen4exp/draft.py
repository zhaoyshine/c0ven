"""The drafter's size on each card, from its tensor shapes and the rules the core loads them by.

The MTP layer (mtp_weights.cpp, `load_mtp`) keeps its tensors as BF16 files, each listed in the
directory's manifest with its shape; DFlash 2 (dflash.cpp, `load_dflash`) is the published `model.safetensors`, whose
header lists them (MODEL_FILES.md). The core splits the
attention and MLP projections over the cards as a main layer's, widens the norms to F32, quantises the MTP layer's
routed experts to IQ4_NL, and keeps the rest whole. A served start reads only the drafter's directory and the model
file; the committed docs/model/mtp-manifest.json is the mock's and the reference's drafter.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from engine.models.qwen4exp.tensors import FileTensor, TensorTable

COMMITTED = Path(__file__).resolve().parents[3] / "docs" / "model"
"""Holds mtp-manifest.json, a copy of the MTP layer's manifest: the drafter of the mock and the reference, which
have no model file. A served start never reads it."""

_SPLIT = (
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "gate_proj.weight",
    "up_proj.weight",
    "down_proj.weight",
)
"""Split over the cards by rows (q, k, v, gate, up) or by columns (o, down): the MLP's and the MTP layer's shared
expert's."""
_UNUSED = ".indexer."
"""The MTP layer's indexer: the draft layer attends to its last cells without it."""
DFLASH_FILES = ("model.safetensors", "config.json")
"""DFlash 2's files in its directory, as incoai/Qwen3.8-Flash-Next-DFlash2 publishes them (core/models/qwen4exp/model.h,
kDfWeights and kDfConfig)."""
DFLASH_UNUSED = "candidate_selector."
"""The checkpoint's candidate selector, which the core does not load (ADR-0050 item 5)."""
DFLASH_RING = 2112
"""K and V cells a slot keeps per DFlash 2 layer (core/models/qwen4exp/layout.h, DF_RING)."""
Q8_BLOCK = (32, 34)
"""The 8-bit K and V and indexer keys on the cards, the MTP layer's too: 34 bytes per 32 values (layout.h, Q8_BLOCK)."""
IQ4_NL_BLOCK = (32, 18)
"""The MTP layer's experts on the cards: 18 bytes per 32 values."""


def split_layout_error(directory: Path) -> FileNotFoundError:
    return FileNotFoundError(
        f"{directory} holds DFlash 2 split one file a tensor, which is no longer read: put the drafter's "
        "model.safetensors and config.json there (MODEL_FILES.md)"
    )


def read_shapes(directory: Path) -> dict[str, tuple[int, ...]]:
    """Each tensor's shape the core loads: from DFlash 2's `model.safetensors` header, leaving out the candidate
    selector's, or from the MTP layer's `mtp-manifest.json`, a map of names."""
    weights = directory / DFLASH_FILES[0]
    if weights.is_file():
        with weights.open("rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            header = cast("dict[str, dict[str, Any]]", json.loads(f.read(n)))
        return {
            name: tuple(t["shape"])
            for name, t in header.items()
            if name != "__metadata__" and not name.startswith(DFLASH_UNUSED)
        }
    f = directory / "mtp-manifest.json"
    if f.is_file():
        return {n: tuple(t["shape"]) for n, t in json.loads(f.read_text()).items()}
    if (directory / "dflash-manifest.json").is_file():
        raise split_layout_error(directory)
    raise FileNotFoundError(f"no drafter in {directory}")


def draft_kv_cell(shapes: dict[str, tuple[int, ...]], attention_kv: int) -> int:
    """The values of K and V the MTP layer keeps per cell: its k and v projections' rows. Without the MTP layer's
    shapes (DFlash 2, whose ring is its own, or no drafter) it is attention_kv, a main attention layer's K and V values
    per token from the model file, which the MTP layer's equal; the plan counts that ring for every drafter."""
    if not any(n.startswith("mtp.") for n in shapes):
        return attention_kv
    return sum(shapes[f"mtp.layers.0.self_attn.{p}_proj.weight"][0] for p in ("k", "v"))


def _align(n: int) -> int:
    return -(-n // 256) * 256


_MTP_MLP = "mtp.layers.0.mlp."
_RAW_GGML_TYPES = frozenset((0, 1, 30))  # F32, F16, BF16
_GGUF_MTP_MAP = (
    ("nextn.enorm.weight", "mtp.pre_fc_norm_embedding.weight"),
    ("nextn.hnorm.weight", "mtp.pre_fc_norm_hidden.weight"),
    ("nextn.hc_head_norm.weight", "mtp.hyper_connection_mixer.hc_norm.weight"),
    ("nextn.hc_head_down.weight", "mtp.hyper_connection_mixer.input_mix_weight_down.weight"),
    ("nextn.hc_head_up.weight", "mtp.hyper_connection_mixer.input_mix_weight_up.weight"),
    ("attn_q.weight", "mtp.layers.0.self_attn.q_proj.weight"),
    ("attn_k.weight", "mtp.layers.0.self_attn.k_proj.weight"),
    ("attn_v.weight", "mtp.layers.0.self_attn.v_proj.weight"),
    ("attn_output.weight", "mtp.layers.0.self_attn.o_proj.weight"),
    ("attn_q_norm.weight", "mtp.layers.0.self_attn.q_norm.weight"),
    ("attn_k_norm.weight", "mtp.layers.0.self_attn.k_norm.weight"),
    ("ffn_gate_inp.weight", _MTP_MLP + "gate.weight"),
    ("ffn_gate_inp_shexp.weight", _MTP_MLP + "shared_expert_gate.weight"),
    ("ffn_gate_shexp.weight", _MTP_MLP + "shared_expert.gate_proj.weight"),
    ("ffn_up_shexp.weight", _MTP_MLP + "shared_expert.up_proj.weight"),
    ("ffn_down_shexp.weight", _MTP_MLP + "shared_expert.down_proj.weight"),
)


def embedded_mtp_layer(table: TensorTable) -> int | None:
    """Block index of an embedded NextN/MTP layer in `table`, or None if the GGUF has none."""
    arch = table.architecture
    total = table.fields.get(f"{arch}.block_count")
    nextn = table.fields.get(f"{arch}.nextn_predict_layers", 0)
    if type(total) is not int or type(nextn) is not int or not 1 <= nextn < total:
        return None
    layer = total - nextn
    return layer if f"blk.{layer}.nextn.eh_proj.weight" in table.by_name() else None


def read_gguf_mtp(table: TensorTable) -> tuple[dict[str, tuple[int, ...]], tuple[int, int]]:
    """Canonical `mtp.*` shapes and per-expert (gate, down) payload bytes for an embedded GGUF MTP block."""
    layer = embedded_mtp_layer(table)
    if layer is None:
        raise FileNotFoundError("no embedded MTP layer in GGUF")
    names, p = table.by_name(), f"blk.{layer}."

    def req(suffix: str) -> FileTensor:
        if (t := names.get(p + suffix)) is None:
            raise FileNotFoundError(f"missing embedded MTP tensor {p}{suffix}")
        return t

    eh = req("nextn.eh_proj.weight")
    if len(eh.shape) != 2 or eh.shape[0] != 2 * eh.shape[1]:
        raise ValueError(f"{eh.name} has unexpected shape {eh.shape}")
    embd = eh.shape[1]
    shapes: dict[str, tuple[int, ...]] = {
        "mtp.fc_embedding.weight": (embd, embd),
        "mtp.fc_hidden.weight": (embd, embd),
        **{mtp: tuple(reversed(req(suffix).shape)) for suffix, mtp in _GGUF_MTP_MAP},
    }
    for kind, hc in (("attn", "attn_hyper_connection"), ("ffn", "mlp_hyper_connection")):
        prefix = f"mtp.layers.0.{hc}."
        shapes[prefix + "hc_norm.weight"] = tuple(reversed(req(f"hc_{kind}_norm.weight").shape))
        shapes[prefix + "input_mix_weight_up.weight"] = tuple(reversed(req(f"hc_{kind}_up.weight").shape))
        if (packed := names.get(f"{p}hc_{kind}_down_inject.weight")) is not None:
            shapes[prefix + "input_mix_weight_down.weight"] = tuple(reversed(packed.shape))
        else:
            shapes[prefix + "input_mix_weight_down.weight"] = tuple(reversed(req(f"hc_{kind}_down.weight").shape))
            shapes[prefix + "block_inject_weight.weight"] = tuple(reversed(req(f"hc_{kind}_inject.weight").shape))

    experts, _ = shapes[_MTP_MLP + "gate.weight"]
    ff, _ = shapes[_MTP_MLP + "shared_expert.gate_proj.weight"]
    raw_iq4 = embd * ff // IQ4_NL_BLOCK[0] * IQ4_NL_BLOCK[1]
    if (gu := names.get(p + "ffn_gate_up_exps.weight")) is not None:
        shapes[_MTP_MLP + "experts.gate_up_proj"] = tuple(reversed(gu.shape))
        gate_per_expert = raw_iq4 if gu.ggml_type in _RAW_GGML_TYPES else gu.nbytes // experts // 2
    else:
        gate = req("ffn_gate_exps.weight")
        req("ffn_up_exps.weight")
        shapes[_MTP_MLP + "experts.gate_up_proj"] = (experts, 2 * ff, embd)
        gate_per_expert = raw_iq4 if gate.ggml_type in _RAW_GGML_TYPES else gate.nbytes // experts
    down = req("ffn_down_exps.weight")
    shapes[_MTP_MLP + "experts.down_proj"] = tuple(reversed(down.shape))
    down_per_expert = raw_iq4 if down.ggml_type in _RAW_GGML_TYPES else down.nbytes // experts
    return shapes, (gate_per_expert, down_per_expert)


def _mtp_slots(
    shapes: dict[str, tuple[int, ...]],
    cards: int,
    mtp_expert_bytes: tuple[int, int] | None = None,
) -> int:
    """Packed expert slots and their i32 map on a card (MtpShape::split)."""
    experts, embd = shapes[_MTP_MLP + "gate.weight"]
    ff, width = shapes[_MTP_MLP + "shared_expert.gate_proj.weight"]
    if (
        width != embd
        or shapes[_MTP_MLP + "experts.gate_up_proj"] != (experts, 2 * ff, embd)
        or shapes[_MTP_MLP + "experts.down_proj"] != (experts, embd, ff)
    ):
        raise ValueError("the MTP expert matrices disagree with the router or shared expert")
    values, nbytes = IQ4_NL_BLOCK
    if cards not in (1, 2) or ff % (64 * cards) or embd % values:
        raise ValueError(f"the MTP expert matrices do not split over {cards} cards")
    if mtp_expert_bytes is not None:
        gate_full, down_full = mtp_expert_bytes
        if gate_full % cards or down_full % cards:
            raise ValueError(f"the MTP expert matrices do not split over {cards} cards")
        return experts * (2 * _align(gate_full // cards) + _align(down_full // cards) + 4)
    matrix = _align(embd * (ff // cards) // values * nbytes)
    return experts * (3 * matrix + 4)


def kv_per_slot(shapes: dict[str, tuple[int, ...]], context: int, cards: int, dflash_value_bytes: int = 4) -> int:
    """One slot's K and V on each card, bytes. The MTP layer holds them as Q8_0 for the whole context (`load_mtp`), and
    each DFlash 2 layer in a ring of its own, with `dflash_value_bytes` per value (`load_dflash`)."""
    keys = [(name, shape[0]) for name, shape in shapes.items() if name.endswith("self_attn.k_proj.weight")]
    if any(name.startswith("mtp.") for name, _ in keys):
        values, nbytes = Q8_BLOCK
        return sum(2 * context * (rows // cards) // values * nbytes for _, rows in keys)
    return sum(2 * DFLASH_RING * (rows // cards) * dflash_value_bytes for _, rows in keys)


def draft_per_card(
    shapes: dict[str, tuple[int, ...]],
    cards: int,
    *,
    mtp_expert_bytes: tuple[int, int] | None = None,
) -> int:
    """The drafter's weights on each card."""
    total = _mtp_slots(shapes, cards, mtp_expert_bytes) if any(n.startswith("mtp.") for n in shapes) else 0
    for name, shape in shapes.items():
        if _UNUSED in name or name.startswith(_MTP_MLP + "experts."):
            continue
        values = math.prod(shape)
        if "norm" in name or name.endswith("base_kernel"):  # widened from BF16 to F32 at the load
            total += values * 4
        elif name.endswith(_SPLIT):
            total += values * 2 // cards
        else:
            total += values * 2
    return total
