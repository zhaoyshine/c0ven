# ADR-0092: Qwen4 sparse attention selects complete blocks and the unfinished tail

**Status:** draft. Qualifies the per-layer reference in [ADR-0012](0012-correctness-reference.md) for the
[Qwen4-35B-A3B decoder](0086-isolate-the-qwen4-model.md).
**Revisit when:** the checkpoint changes its sparse attention mask.

## Decision

For a query with `n` visible positions, the Qwen4 indexer ranks the `floor(n / 4)` complete blocks. Prompt and
decode attend to all four cells of the best 512 blocks, or all blocks if there are fewer. The final `n % 4` cells
are always visible. Equal scores go to the lower block ID on one or two cards.

The Qwen4 reference is Transformers' [`select_compression_indices`](https://github.com/huggingface/transformers/blob/08641c5b43aff7e606734299c606e3a62171bc5f/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1182-L1245):
the token budget counts complete groups; the unfinished group is outside it. Flash-Next retains its
[fixed-width selection](../spec/MODEL_LAYER.md#7-where-the-sources-differ).
