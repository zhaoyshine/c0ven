"""The committed tensor tables, against MODEL_FILES.md and MEMORY_BUDGET.md."""

from __future__ import annotations

from pathlib import Path

import pytest

from engine.api.interface import SplitKind
from engine.gguf_files import shard_paths
from engine.models.qwen4exp import tensors
from engine.models.qwen4exp.split import split_of
from engine.models.qwen4exp.tensors import (
    TSV_UD_IQ4_XS,
    Category,
    LayerKind,
    from_gguf_cached,
    from_tsv,
)

TABLE = from_tsv()


def test_counts_and_sums():
    assert len(TABLE.tensors) == 1224
    assert TABLE.bytes_of(Category.EXPERTS) == 50_292_326_400
    assert TABLE.bytes_of(Category.DENSE) == 3_576_097_280
    assert TABLE.bytes_of(Category.NGRAM) == 28_800_138_240
    assert sum(t.nbytes for t in TABLE.tensors) == 83_606_638_080


def test_layer_kinds():
    kinds = TABLE.layer_kinds()
    assert [i for i, k in enumerate(kinds) if k is LayerKind.ATTENTION] == list(range(3, 48, 4))
    assert kinds.count(LayerKind.DELTANET) == 36


def test_sizes_from_the_shapes():
    assert (TABLE.layers, TABLE.vocab, TABLE.experts_per_layer) == (48, 248_320, 512)


def test_a_table_of_fewer_layers():
    """Half the layers: its own count, its own attention layers."""
    half = tensors.TensorTable(tuple(t for t in TABLE.tensors if t.layer < 24))
    assert half.layers == 24
    kinds = half.layer_kinds()
    assert [i for i, k in enumerate(kinds) if k is LayerKind.ATTENTION] == list(range(3, 24, 4))


def test_the_context_length_is_the_files():
    """Both committed tables carry their file's fields, `qwen4exp.context_length` among them."""
    assert TABLE.architecture == "qwen4exp"
    assert TABLE.context_length == from_tsv(TSV_UD_IQ4_XS).context_length == 262_144


def test_generation_stops_at_the_files_end_tokens():
    """`tokenizer.ggml.eos_token_id` is <|im_end|>; <|endoftext|> follows it."""
    assert TABLE.eos_ids == from_tsv(TSV_UD_IQ4_XS).eos_ids == (248_046, 248_044)


def test_a_token_the_file_lacks_says_which():
    table = tensors.TensorTable(TABLE.tensors, fields={**TABLE.fields, tensors.TOKEN_IDS: {"system": None}})
    with pytest.raises(ValueError, match="system"):
        table.token_id("system")


def test_a_field_the_file_lacks_says_which():
    with pytest.raises(ValueError, match=r"general\.architecture"):
        _ = tensors.TensorTable(TABLE.tensors).context_length


def test_a_size_with_no_tensor_says_which():
    table = tensors.TensorTable(tuple(t for t in TABLE.tensors if t.name != "output.weight"))
    with pytest.raises(ValueError, match=r"output\.weight"):
        _ = table.vocab


def test_expert_sizes():
    assert TABLE.expert_bytes(3) == 1_971_200
    assert TABLE.expert_bytes(1) == 1_510_400
    assert TABLE.expert_bytes(47) == 2_662_400


def test_the_ud_iq4_xs_table():
    """Unsloth's UD-IQ4_XS file: the IQ3_S file's tensors and shapes in other types, Q8_0 down experts in five
    layers."""
    ud = from_tsv(TSV_UD_IQ4_XS)
    assert {(t.name, t.shape) for t in ud.tensors} == {(t.name, t.shape) for t in TABLE.tensors}
    assert ud.bytes_of(Category.EXPERTS) == 59_519_795_200
    assert ud.bytes_of(Category.DENSE) == 4_112_616_960
    assert ud.bytes_of(Category.NGRAM) == 28_800_138_240
    assert sum(t.nbytes for t in ud.tensors) == 93_671_559_680
    downs = {t.layer for t in ud.tensors if t.name.endswith(".ffn_down_exps.weight") and t.type_name == "Q8_0"}
    assert downs == {2, 4, 30, 46, 47}
    assert ud.expert_bytes(1) == 2_329_600
    assert ud.expert_bytes(2) == 3_481_600


def test_every_tensor_has_a_split_rule():
    kinds = {t.name: split_of(t.name) for t in TABLE.tensors}
    assert kinds["blk.3.ffn_gate_inp.weight"] is SplitKind.WHOLE
    assert kinds["blk.3.attn_output.weight"] is SplitKind.COLUMNS
    assert kinds["blk.1.ffn_down_exps.weight"] is SplitKind.EXPERT_COLUMNS
    assert kinds["per_layer_token_embd.weight"] is SplitKind.FILE
    assert kinds["output.weight"] is SplitKind.ROWS


def test_the_table_is_read_from_the_gguf_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The committed table stands in for the GGUF reader; the cache uses the shard files' identities."""
    first = tmp_path / "m-00001-of-00002.gguf"
    for p in shard_paths(first):
        p.write_bytes(b"")
    reads: list[Path] = []

    def from_gguf(path: Path) -> tensors.TensorTable:
        reads.append(path)
        return tensors.TensorTable(from_tsv().tensors, shard_paths(path), from_tsv().fields)

    monkeypatch.setattr(tensors, "from_gguf", from_gguf)
    cache = tmp_path / "cache"
    a = from_gguf_cached(first, cache)
    b = from_gguf_cached(first, cache)
    assert reads == [first]
    assert b == a
    assert b.shard_paths == shard_paths(first)
    assert b.fields == a.fields == from_tsv().fields
    first.write_bytes(b"changed")
    from_gguf_cached(first, cache)
    assert reads == [first, first]
