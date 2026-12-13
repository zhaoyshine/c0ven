"""Qwen-family backbone weights use the native upload, and keep the reference expert budget."""

from dataclasses import replace

import pytest

from engine.models.qwen4 import setup as qwen4
from engine.models.qwen4.tensors import split_of, table_of
from engine.models.qwen4exp import setup as flash_next
from engine.models.qwen_family import bytes_per_card
from tests.helpers import plan_options


@pytest.mark.parametrize(
    ("family", "cards", "weights", "expert_budget"),
    [
        ("qwen4", 1, 2_719_805_952, 14_561_070_592),
        ("qwen4", 2, 1_758_860_032, 18_151_247_104),
        ("flash_next", 1, 4_176_540_160, 11_866_385_920),
        ("flash_next", 2, 2_845_525_248, 16_285_692_918),
    ],
)
def test_reference_weights_and_expert_budget(family: str, cards: int, weights: int, expert_budget: int):
    options = plan_options(cards=cards, slots=4, context=262_144, kv_tokens=524_288)
    if family == "qwen4":
        _, plan = qwen4.open_config(None, options)
    else:
        plan = flash_next.memory_plan(flash_next.table_of(None, None), options, None, served=True)
    assert plan.card_weights == (weights,) * cards
    assert plan.card_free == (expert_budget,) * cards


@pytest.mark.parametrize(
    ("name", "byte_counts"),
    [
        ("blk.0.hc_attn_down_inject.weight", (4_259_840, 4_259_840)),
        ("blk.0.hc_attn_up.weight", (4_194_304, 4_194_304)),
        ("blk.0.ssm_beta_alpha.weight", (262_144, 131_072)),
        ("blk.0.ffn_gate_inp.weight", (1_048_576, 1_048_576)),
        ("blk.1.ple_conv1d.weight", (131_072, 131_072)),
        ("token_embd.weight", (0, 0)),
    ],
)
def test_qwen4_tensor_uploads(name: str, byte_counts: tuple[int, int]):
    tensor = table_of(None, None).by_name()[name]
    assert (bytes_per_card(tensor, 1, split_of), bytes_per_card(tensor, 2, split_of)) == byte_counts


def test_indexer_upload_uses_bf16_even_for_another_file_type():
    reference = next(t for t in table_of(None, None).tensors if t.name.endswith(".indexer.k_proj.weight"))
    f32 = replace(reference, type_name="F32", ggml_type=0, nbytes=reference.nbytes * 2)
    assert bytes_per_card(f32, 2, split_of) == reference.nbytes
