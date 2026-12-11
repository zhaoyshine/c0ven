# ADR-0086: Qwen4 and Flash-Next have separate implementations

**Status:** draft, 2026-12-05. Supersedes [ADR-0024](0024-repository-layout.md), items 1 and 3, in part (Qwen family
code and model directories), and [ADR-0064](0064-the-kernels-sizes-have-one-header-the-core-reads-the-file.md), item 5, for Qwen4.
Extends model selection in [ADR-0060](0060-the-control-plane-takes-a-models-rules-through-modelsetup.md)
and [ADR-0061](0061-the-core-picks-its-model-by-the-files-architecture.md).
**Revisit when:** a third decoder uses the same file identifier.

## Context

The [Qwen4-35B-A3B GGUF](../model/tensors-Qwen4-35B-A3B-UD-Q4_K_XL.json) identifies itself as `qwen4exp`.
The 256-expert Flash-Next Coder file uses that identifier and expert count too. Its embeddings have 2,560 values;
Qwen4's have 2,048. The routers, attention tiles and DFlash heads also differ.

## Decision

1. The control plane and native core choose the implementation once, from the first shard. A `qwen4exp` file
   with an embedding width of 2,048 goes to `models/qwen4/`; other `qwen4exp` files go to the Flash-Next loader.
   Each loader validates the dimensions its own kernels expect.
2. Qwen4 owns its OpenCL entry points, constants, build rules and host launches. Neither model includes or compiles
   the other's kernel sources. As in [ADR-0084](0084-shared-kernel-headers.md),
   `kernels/shared/` holds inline operations with one contract across callers. The model keeps its kernel signatures,
   launch geometry and fused output calculations. Device builtins stay in `kernels/include/`.
   Architecture-independent products keep using the existing common modules.
3. The Qwen4 loader views packed projections as rows of their original matrices. Only decoder blocks count towards
   the layer schedule and expert budget. A file with trailing prediction blocks declares them in
   `nextn_predict_layers`. The target binds a drafter through [ADR-0085](0085-the-target-binds-its-drafter.md)
   when it loads compatible [separate weights](../MODEL_FILES.md#the-mtp-layer). The Qwen models share the
   proposal and raw MTP validation code. Each model records its own device passes and names the layer values
   it supplies to DFlash.
4. The bundled routing profile is for Flash-Next. Qwen4 starts with experts in ID order unless the caller supplies
   a profile.
5. `core/models/shared/qwen-family/` holds host code that depends on Qwen semantics, including the PLE row hash,
   the order of fixed state and KV pages in checkpoints, and image positions. Both models use the same [PLE row selection](../spec/MODEL_IO.md#12-the-n-gram-embedding-ple);
   each file supplies its own table. The raw row cache has no token or model semantics and stays in `core/models/shared/`.
6. As an exception to [ADR-0061](0061-the-core-picks-its-model-by-the-files-architecture.md) item 4, the
   `kv_share.cpp`, `mtp_weights.cpp`, `state.cpp` and `swap.cpp` sources in `qwen-family/` include `model_impl.h` by
   its bare name. `core/CMakeLists.txt` compiles them once per model, as `<model>_cache`, with only that model's
   folder on the include path, so each copy binds to that model's class layout at build time.

## Consequences

A change to Qwen4's dimensions or private kernels does not change the Flash-Next program. Both models use the
Flash-Next working-memory allowance until there is a card measurement for Qwen4.
