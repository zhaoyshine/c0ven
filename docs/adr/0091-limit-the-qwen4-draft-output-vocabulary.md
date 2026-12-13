# ADR-0091: let the Qwen4 DFlash head score a chosen vocabulary

**Status:** draft. Extends [ADR-0050](0050-dflash-2-drafts.md).
**Revisit when:** the drafter supplies a trained, smaller output head.

## Decision

1. A Qwen4 DFlash directory may hold a [draft vocabulary](../MODEL_FILES.md#a-smaller-dflash-output-vocabulary).
   Without it the head scores every token. A supplied but invalid map fails the load.
2. The map indexes rows of the target head already on each card. It adds no copy of the weights. Each card
   selects candidates from its shard. The drafter returns target token IDs to the sampler.
3. Only proposals are restricted. The target's logits and verification do not depend on the map.
   The cost of omitting a likely token is a rejected proposal if the target picks it.
4. Without `draft-vocab.u32`, proposals and acceptance match the full vocabulary bit for bit and
   [ADR-0016](0016-how-a-change-is-judged.md) item 5 applies unchanged. With an opt-in map, out-of-map tokens cannot
   be drafted by construction, so mapped mode keeps the default `0.5` draft probability floor (overridable via
   `draft_min_p`) and is judged by exact target token parity, confirmed whole-window decode throughput gain on
   held-out workloads, and accepted tokens per layer run within 3% of the full head on held-out checks.
