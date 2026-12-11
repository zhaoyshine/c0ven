# ADR-0084: shared OpenCL kernel headers live in `kernels/shared/`

**Status:** accepted, 2026-12-11. Supersedes item 1 of [ADR-0024](0024-repository-layout.md) in part:
`kernels/` gains `kernels/shared/`.
**Revisit when:** a shared header grows past a single concern or forces a model to pay register or runtime cost over a
model-private copy.

## Context

- [ADR-0024](0024-repository-layout.md) item 4 deferred shared model abstractions until a second architecture existed.
  `kernels/include/` holds low-level builtin wrappers and quant primitives (`builtins.h`, `a8.h`, `topk.h`,
  `swiglu.h`), while `kernels/models/<arch>/` holds each architecture's kernel files.
- Bringing up additional architectures (`inkling2_loop`, `deepseek41`) duplicated the same OpenCL building blocks across
  model folders: sub-group top-k routing (`route.h`), work-group reductions and scalar activations, `MoeGroup` packing,
  prompt MoE count/scan/fill/scatter/combine, split-KV partial merges, causal history-ring commits, host-SVM
  acquire/release fences, KV page/ring indexing, and bidirectional XMX ViT attention.

## Decision

1. `kernels/shared/` holds small, single-purpose OpenCL C headers shared across model architectures:
   - `math.h` — `silu`, `sigmoid`, `softplus`, `wg_sum`, `wg_max`, `posted_sum`
   - `plan.h` — `kv_page`, `short_row`, `RUN_OF_ROW`, `RUN_OF_GROUP`
   - `sync.h` — host-SVM acquire/release fences, `svm_store_release_u32`, `svm_wait_flag` ([ADR-0011](0011-cpu-gpu-signalling.md))
   - `route.h` — sub-group top-k router parameterized on `RT_EXPERTS`, `RT_USED`, `RT_SG`
   - `moe_group.h` — deterministic `MoeGroup` packing (`group_slots`, `group_row`)
   - `moe_prompt.h` — prompt MoE count, tile scan, fill, block scatter, and weighted pair combine
   - `attn_merge.h` — split-KV `(out, max, sum)` merge with optional sink logit and empty-split guard
   - `ring_commit.h` — `CommitPlan` ring commit and `PromptPlan` tail save
   - `vit.h` — 2 x 2 merge-window coordinates, single-sub-group LayerNorm, and 256-GRF XMX bidirectional attention
2. `cmake/kernels.cmake` adds `-I${CMAKE_SOURCE_DIR}/kernels/shared` beside `kernels/include/` and `shared/`.
   `shared/step.h` holds `KV_NO_PAGE`, `kv_cell`, and `kv_ring_cell` beside `KV_PAGE_CELLS` so C++ and OpenCL share
   one definition.
3. Each header exposes inline helpers rather than standalone `__kernel` entrypoints, so models keep their own kernel
   names, module layouts, and fused epilogues. `qwen4exp` is the base implementation for every extracted helper and
   migrates onto `kernels/shared/` alongside `qwen4`, which includes the shared headers with one contract across
   callers (`math.h`, `sync.h`, `route.h`, `moe_group.h`, `moe_prompt.h`, `ring_commit.h`, and `vit.h`;
   [ADR-0086](0086-isolate-the-qwen4-model.md) item 2).

## Options not chosen

- Placing model-level helpers in `kernels/include/`: mixes architecture-level building blocks (routing, MoE tiling, ViT
  attention) with Intel OpenCL builtin wrappers and `a8`/`topk` primitives.
- One monolithic header: increases compile dependencies and couples unrelated subsystems.
- Standalone `__kernel` modules in `kernels/shared/`: would require changing recorded command lists and model module
  lookups and prevent fusing per-model epilogues (such as gated attention outputs or shared-expert sums).

## Consequences

- `kernels/models/qwen4exp/route.h` is removed, and both `qwen4exp` and `qwen4` `.cl` files include `kernels/shared/`
  directly instead of keeping private copies of grouping, routing, prompt, ring-commit, and vision helpers.
- Migrating a model onto a shared header with bitwise kernel parity and no served regression requires no standalone
  served speedup claim.
- New model architectures include `kernels/shared/` headers instead of copying `qwen4exp`'s helpers.
