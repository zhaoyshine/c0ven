# Developing

This page covers building the C++ core and its kernels and running its tests. From
[the Python half](#the-python-half) on, it covers the front end, the control plane and the tools.
[Releases](#releases) says how a version is made.
[ADR-0024](adr/0024-repository-layout.md) says where code goes, and [TESTING.md](TESTING.md) says how a change is
checked.

## Build

The core builds in the image that the [`Dockerfile`](../Dockerfile) defines
([ADR-0025](adr/0025-the-engine-image.md)). It needs the Level Zero headers, `ocloc` and the llama.cpp tree at
`/opt/llama.cpp`, and the image provides all three. Build the image with
`docker build --target engine -t c0ven/engine:<tag> .`; CI does not publish it
([ADR-0043](adr/0043-publish-only-the-serving-image.md)). Then start a container with the cards, the model and the checkout. The
render group's id is the group of `/dev/dri/renderD128` on the host (`stat -c %g /dev/dri/renderD128`):

```bash
docker run -d --name engine-dev --label project=c0ven --device /dev/dri --group-add <render gid> --ulimit memlock=-1:-1 \
  -v <model dir>:/models:ro -v c0ven-cache:/home/ubuntu/.cache -v <checkout>:/src -w /src \
  c0ven/engine:<tag> sleep infinity
docker exec engine-dev bash -c 'cmake -S /src -B /src/build -G Ninja -DENGINE_WERROR=ON && ninja -C /src/build'
```

The build makes:

| Output | What it is |
| --- | --- |
| `build/kernels/<ip>/*.bin`, `*.spv`, `build/kernels/*.options` | the kernel modules, compiled ahead of time by `ocloc` for each chip in `ENGINE_AOT_DEVICES` (`bmg-g21`, `bmg-g31`, `acm-g10`, `acm-g11` and `acm-g12` by default): one `.spv` per chip family (`ENGINE_KERNEL_SPIRV_DIR` at `20.1.0` and `ENGINE_KERNEL_HPG_SPIRV_DIR` at `12.55.8`), lowered via `-spirv_input` into a `<ip>` binary directory per chip (`20.1.0`, `20.2.0`, `12.55.8`, `12.56.5`, `12.57.0`), with the build options a card without its own binaries compiles it with at load ([ADR-0003](adr/0003-kernel-language.md), [ADR-0057](adr/0057-the-engine-reads-the-host-it-runs-on.md), [ADR-0081](adr/0081-cache-ggml-and-kernels-across-builds.md), [ADR-0082](adr/0082-intel-arc-alchemist-support.md)); `-DENGINE_PREBUILT_KERNELS=ON` reuses binaries already in `build/kernels`; one per `engine_add_kernel_module` in [`kernels/CMakeLists.txt`](../kernels/CMakeLists.txt) and the model's [`kernels/models/qwen4exp/CMakeLists.txt`](../kernels/models/qwen4exp/CMakeLists.txt): the decode step's `matvec_<type>_l<lanes>` (and the six `_maxt1` builds of it for one row's steps) and `moe_<type>_g<group>`, the prompt path's `gemm_*`, `qgemm_<type>[_file]` and `qwen4exp_prompt`/`_attn`/`_gdn`, the image encoder's `qwen4exp_vision*`, the model's own `qwen4exp`, `common` and `smoke`, and the `*_limit10` variants `swiglu_limit_test` uses |
| `build/core/libengine-<level>.so`, `build/core/libengine.so`, `build/core/cpu_levels.tsv` | the C ABI of [`include/engine_api.h`](../include/engine_api.h), one library for each CPU level, each with ggml built for that level. They export only the `engine_` symbols. `libengine.so` links to the first level's; given it, the control plane loads the first level in `cpu_levels.tsv` whose features the CPU has ([ADR-0059](adr/0059-a-library-for-each-cpu-level.md)). `ENGINE_LIBRARY` set to a `libengine-<level>.so` loads that level |
| `build/core/libengine_core.a` | the core itself, which the tests link |
| `build/core/tests/*` | the core's tests |
| `build/tools/route_profile` | builds the routing profile the expert cache starts from, by running the reference prompts through the prompt path |

ggml's CPU backend uses nine x86-64 builds for `ENGINE_CPU_LEVELS`: `zen4` (the reference build's CPU flags),
`icelake`, `cascadelake`, `skylakex`, `alderlake`, `haswell`, `sandybridge`, `sse42` and `x64` by default, with
ggml's own flags for each ([cmake/ggml.cmake](../cmake/ggml.cmake)). The `engine` image prebuilds `/opt/ggml` for the
pinned `/opt/llama.cpp` commit; `-DENGINE_GGML_DIR=` (pointing at another tree at the same commit) or
`-DENGINE_GGML_PREBUILT_DIR=` builds those levels from source in a serialized Ninja `ggml` pool. The tests and tools
link the first level's. `-DENGINE_CPU_LEVELS=zen4` builds one level, for a faster build. `-DENGINE_CHECK_LISTS=ON`
makes a release build throw when two threads call one command list at once, as a build without `NDEBUG` always does
([ADR-0077](adr/0077-one-thread-uses-the-cards.md)).

## Tests

```bash
docker exec engine-dev bash -c 'cd /src/build && ctest -LE gpu'                       # no card needed
docker exec engine-dev bash -c 'cd /src/build && ENGINE_EXPECT_GPUS=2 ctest -L gpu'   # on the cards
```

| Test | Level ([TESTING.md](TESTING.md)) | What it checks |
| --- | --- | --- |
| `gguf_test` | 1 | the GGUF reader against the census of the IQ3_S file |
| `direct_test` | 1 | the loader's thread probe reads the largest shard, and gives 8 threads without reading a file under 1 GiB; no card, no model |
| `mrope_test` | 1 | the M-RoPE positions an image gives a prompt's cells, against transformers' rule; no card |
| `yarn_test` | 1 | YaRN's angles and magnitude, against [MODEL_LAYER.md, section 3.3](spec/MODEL_LAYER.md#33-rope-821-832); no card |
| `yarn_kernel_test` | 3 | the rotation at position 1,000,000 in `idx_prep` and `p_idx_prep`, with and without YaRN, against a scalar reference |
| `experts_test` | 1 | the CPU's expert products with and without the SwiGLU limit, on both of `compute_many`'s paths, against the formula on ggml's dot products, 1e-5; no card |
| `quant_test` | 1 | every quantised type's block size and fields against ggml's, the runs layout on random blocks, those blocks' values within the size of the files' weights, and ggml's CPU dot product against its dequantisation; no card |
| `cpu_experts_test` | 1 | the CPU's expert path keeps its one pool job for every down type of the deepseek41 and Flash-Next files, and its results for several tokens at once equal one token's bit for bit, on random blocks. On ggml's own blocks of the types in its second list, against ggml's dots row by row, bit for bit: the one-job path, seen in the pool jobs a run starts, the three-job path at a K that is no whole number of h's tasks, down read through unequal parts against the whole row, equal parts against one dot per part, a run repeated; no card, no model |
| `row_cache_test` | 1 | the n-gram table's row cache: a row put is found byte for byte, a row in the same slot replaces it, ids past 2^32, and the rows 17 GiB holds at 90 B a row and an 8-byte tag; no card, no model |
| `split_decode_test` | 1 | the upstream split-decode runner's host cleanup: a mid-step failure signals the pending events and drains or marks queues stuck; no card |
| `split_decode_gate_off_test` | 1 | `split_decode_test` with `ALCHEMIST_PREF_ON=0`, the gate-off path; no card |
| `split_single_test` | 1 | the single-submission runner's host cleanup: part counts other than misses + 1, 0 and 1 misses, a reset or execute failure, and failed signals or drains; no card |
| `ze_smoke_test` | 2 | a kernel runs on every card, and one card waits on another's event |
| `list_shared_test` | 2 | one list with a signal event at each part against a split list: the same bytes over repeated part waits and a whole-list wait |
| `matvec_test` | 3 | the weight products of every quantised type on random blocks, and of every type the file holds on its rows, against ggml's dequantisation, 1e-5 |
| `moe_test` | 3 | the decode step's grouped expert products of `moe.cl` equal `matvec.cl`'s bit for bit, for every type `moe.cl` takes on random blocks and every one the file holds on its experts, and every group size |
| `step_rows_test` | 3 | the decode kernels that take more than 8 of a step's rows, and their builds for steps of up to 8 (`_r8`): `moe_group`'s groups at 1 and 8 rows in both builds and 9, 12 and 16 in the wide one against the host's, an expert more than 8 rows route to split in order; `mv_xmx_bf16` at 8 rows in both builds and 12 and 16 in the wide one within 2e-3 of the reference, rows 0 to 7 the same bits in every run; no model |
| `topk_test` | 2 | `topk_rows` against the host: the k largest of rows of up to 248,320 values, ties to the lower indices, both of its paths |
| `gemm_test` | 2, 3 | the prompt path's fp16 and bf16 products on the XMX units, including the bf16 4-token, 1- and 2-row-tile and 9- and 11-sub-group variants, and the DPAS register layout, 2e-3 |
| `swiglu_limit_test` | 3 | the experts' gate and up kernels built with and without `-DSWIGLU_LIMIT`, against double precision on random IQ4_XS weights: 1e-5 for the decode kernels, which also agree bit for bit, 2e-3 for the prompt path's; no model needed |
| `qgemm_test` | 3 | the prompt path's quantised products, on random blocks of every type and on the file's weights: dense weights dequantised to fp16, the experts decoded on the fly in both layouts, 2e-3 |
| `kl_test` | 5 | the engine's distribution against the BF16 checkpoint's on the KL set, teacher-forced one token a step: mean KL at most 0.170, top-1 agreement at least 83.5%. Needs `$FLASH_REF_DIR/kl-base-bf16.bin` |
| `qwen4_features_test` | 3 | BF16 features from the Qwen4 attention input, including prompt tails split across cards; no model file |
| `dflash_attn_test` | 3 | DFlash 2 attention on both model shapes against a direct softmax; no model file |
| `ngram_single_test` | 1 | 128-value BF16 n-gram rows from a single GGUF, including a row across a page boundary; no model download |
| `attn_test` | 3 | the prompt path's attention kernel, on both Xe2 and Xe-HPG, against double precision: dense and sparse rows, rows past 12,288 positions, keys that grow along the positions, both cards' head layouts, and cells past each row's count that must go unread; 2e-3 |
| `vision_test` | 3 | the `qwen4exp` and `qwen4` image encoder kernels (Xe2 and Xe-HPG attention) against double precision: 1e-5 for f32 outputs, 2e-3 for fp16, 1e-2 for bf16 |
| `bf16_row_tile_test` | 3 | the head's `matvec_bf16` product with one sub-group a work-group against `matvec_bf16`: the same y bytes at every step width and at 2, 4 and 16 lanes a row, and faster on Xe-HPG |
| `hc_split_test` | 3 | `hc_combine_norm` against its split into `hc_combine_pair` and `hc_norm_next`: the same R, out and outb at 1, 2 and 8 rows on one and two cards, faster at each width, and an Xe-HPG record of out's hash |
| `vm_remap_test` | 1 | `hc_combine_pair` reading a 2 MiB block mapped after its list was recorded gives 1.0, and the same kernel reading two blocks keeps its values while a third block of the same VA range is unmapped and mapped again beside it over 20 runs |
| `vm_unmap_read_test` | 1 | what a list reads from a 2 MiB block the host unmaps under it (silently wrong values, not NaN, on this driver), from the same block taken after the list finished (exact), and from a block mapped for the first time (zeros) |
| `nf_scan_test` | 1 | `nf_scan` over every fp16 bit pattern: no word from a finite value, subnormals and zero included, and a word from inf, -inf and the NaNs |
| `moe_grf_test` | 3 | the 256-GRF decode expert modules against the upstream modules: the same h, s and y bit for bit, the module names, and faster on Xe-HPG |
| `mv_maxt1_test` | 3 | `matvec` and `matvec_ks` with `-DMAXT=1` against the upstream `-DMAXT=8` modules at the dense shapes of the IQ3_S file: the module names the switch gives, the same y bits, the CPU's values within 1e-5, and faster on Xe-HPG |
| `big_tile_test` | 3 | the Alchemist big tile against `gemm_f16`/`gemm_bf16`: `pack_b` and `pack_a` fill every group and no word past the buffer, `gemm_big_p` keeps the plain product's bits in every output form and banded order, `dequant_f16_p` gives `dequant_f16`'s values, and the tile is faster |
| `list_shared_perf_test` | 7 | the decode step's parts in one submission against one submission a part: 2 submits a step against 98, every output equal, and faster in ABBA order |
| `encoder_test` | 4 | the image encoder against llama.cpp's rows for the same images and video frame pairs ([images](measurements/MEASUREMENTS.md#2026-10-17-encoder-reference), [pairs](measurements/MEASUREMENTS.md#2026-10-17-video-pair-reference)): mean cosine at least 0.999, least at least 0.95. Needs `$FLASH_REF_DIR/vision` and the `mmproj` file |
| `batch_test` | 6 | a decode step of several rows (several sequences, a window of one, or windows of several in one step, each committed alone) gives each row exactly its single-row result |
| `pack_test` | 6 | a prompt chunk of several sequences' runs, one of them from the middle of its prompt, gives each sequence exactly the candidates and the greedy tokens of its prompt read alone, with the CPU's part in a short chunk off; so do runs after a chunk's first that hold an image's block or start past the indexer's 2,051 cells and past 12,288 positions |
| `api_test` | 5 | the C ABI from C: 32 greedy tokens, the first 19 equal to llama.cpp's (token 19 is a near tie), release and admit again, a stop token, short prompt pieces read as decode windows, a 108-token prompt by the prompt path, two requests in one step, a checkpoint restored into another slot that shares the first slot's pages and copies the page the checkpoint ends inside, one token read after a restore, the timing records; with the draft layer's tensors (`FLASH_MTP_DIR`, by default `/models/mtp`), drafting gives the same tokens alone and with two slots drafting in one window; with adaptive swaps, three requests keep their first 16 tokens |

A test whose model is missing skips (exit code 77), except `matvec_test`, `qgemm_test` and `moe_test`, which then
check random blocks only. Tests find the model at `FLASH_MODEL_DIR`, by default `/models`; ctest gives `api_test` the
path `/models/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`. `FLASH_MODEL` names another file's first shard
instead: `matvec_test`, `qgemm_test` and `moe_test` then also check the kernels of every quantised type that file has
on its weights (`gguf_test` and `kl_test` hold the IQ3_S file's own numbers). A type the IQ3_S file lacks needs a file
that has it, such as UD-IQ4_XS for the Q8_0 down experts ([MODEL_FILES.md](MODEL_FILES.md#unsloths-other-files) lists
the expert types of Unsloth's files).
A GPU test also skips when Level Zero lists no GPU, unless `ENGINE_EXPECT_GPUS` is set; then it fails. `api_test`
checks only for the model, since the C ABI does not say why `engine_open` failed.

For Qwen4, set `QWEN4_35B_GGUF` to a GGUF or its first shard and run
`python -m pytest tests/end_to_end/qwen4/test_model.py` to check the tokenizer, template and memory plan
without a card. With [the matching projector](MODEL_FILES.md#qwen4-35b-a3b) beside the first shard, run
`ctest --test-dir build -R '^qwen4_encoder_test$' --output-on-failure` to compare the image encoder on two cards
with [the reference rows](../reference/qwen4/vision/img8.emb).
`qwen4_encoder_test <reference-dir> <cards> <projector.gguf>` overrides these defaults.
The reference image is 128 by 64 pixels. Its RGB bytes at column `x`, row `y` are `2*x`, `4*y` and
`(x + 3*y) % 256`. The pinned [llama.cpp CPU encoder](adr/0012-correctness-reference.md) takes those pixels
normalised as `(v / 255 - 0.5) / 0.5`, without resizing or flash attention, on four threads.
For the DFlash 2 CPU comparison, also set `QWEN4_DFLASH_DIR` and run `ctest -R ^qwen4_dflash_test$`.
With the same model and draft directory, `qwen4_dflash_provider_gpu_test` compares the bound provider with the
model's recorded passes. For the raw MTP equivalent, set `QWEN4_MTP_DIR` and run `qwen4_mtp_provider_gpu_test`.
With those directories set, `ctest --test-dir build -R '^qwen4_api_test$' --output-on-failure` checks greedy
tokens, concurrent slots, checkpoints, sleep and wake, and drafting on the UD-Q4_K_XL shards.
For quality against the original weights, use [the Qwen4 BF16 reference](measurements/REFERENCE_OUTPUTS.md#the-qwen4-base).

`kl_test <set> <base dump> [cards] [prompt tokens] [dump to write]` also runs by hand. Given a number of prompt
tokens, it reads each segment's first ones through the prompt path, in chunks of up to 512, and scores the positions
after them. Given a path, it writes the engine's dump there. `kl_test --compare <base dump> <dump> [set]` compares two
dumps without a card and without the gate. `kl_test --ab <base dump> <before> <after> [set]` compares a change's two
dumps with the base and gives the change in mean KL with its 95% interval, the figure a change is judged by
([ADR-0054](adr/0054-the-bf16-checkpoint-is-the-end-to-end-reference.md)). A dump named without a directory is read
from `FLASH_REF_DIR`.

`ENGINE_CACHE_DIR` keeps the draft layer's quantised experts between loads. When it is set, a load reads them
from that directory instead of quantising the BF16 tensors again (about 43 s for both cards,
[record](measurements/MEASUREMENTS.md#2026-10-16-load-phases)). If the file is missing or does not match, the load quantises and
writes it there. There is one file per card, named by a key built from the MTP directory's manifest, the expert type
and the card split. Point the variable at a volume, such as the dev container's cache volume
(`/home/ubuntu/.cache/c0ven/mtp`), since the models are mounted read-only. When it is unset, every load
quantises. `ENGINE_MTP_CACHE_DIR`, its old name, is read while it is unset. The same directory keeps the loader's
thread count and each card's working memory from the last load with the same options, which the next start plans
with.

A load locks the arena in memory and stops if it cannot, so the container needs `--ulimit memlock=-1:-1`. A Docker
daemon that cannot raise the limit, such as one inside another container, refuses that flag. There, set
`ENGINE_UNLOCKED_ARENA=1` to load with the arena unlocked. The kernel may then swap out or move arena pages the copy
engines read, and under the host's reclaim a copy can reset a card's copy engine
([ADR-0035](adr/0035-the-arena-in-the-engines-own-memory.md)). Do not time runs that way. Arena pieces in reserved
huge pages (`--hugepages`, [server options](OPTIONS.md#reserved-huge-pages)) are not locked.

`ZE_AFFINITY_MASK=0` limits a run to card 0. The model then runs whole on one card, with fewer experts cached.

`ENGINE_NO_P2P=1` disables card-to-card peer access on a two-card host and routes every cross-card exchange through
pinned host memory ([ADR-0080](adr/0080-peer-exchanges-fall-back-to-host-memory.md)).

`ENGINE_NO_HOST_POLL`, `ENGINE_STAGE_FLUSH` and `ENGINE_1D_STAGE_COPY` (`1` or `0`) override the per-card Alchemist
runtime flags for host-event decode splits, cache-line staging flushes and CPU-mapped prompt staging without 2D arena
copies ([ADR-0082](adr/0082-intel-arc-alchemist-support.md)).


## How a step runs

[DESIGN.md](DESIGN.md) is the architecture. In the code:

- [`core/api/engine_api.cpp`](../core/api/engine_api.cpp), the C ABI, drives the model through `engine::Model`
  ([`core/api/model.h`](../core/api/model.h)). `engine::open_model` builds the class the file's
  `general.architecture` names, `qwen4exp::Model` for Flash-Next
  ([ADR-0061](adr/0061-the-core-picks-its-model-by-the-files-architecture.md)).
- `core/models/qwen4exp/model.cpp` loads each card's half of every layer and records the decode step as one regular
  command list per card for each width (1, 2, 3, 4, 6, 8, 12 and 16 rows), once. The step's first command copies the step plan
  ([`shared/step.h`](../shared/step.h)) from host memory to the card, and the kernels read that copy, so the same list
  runs every step. The host computes the rows' embeddings and resets the step's events before it submits.
- The cards exchange partial sums twice per layer. A one-row step goes through host memory; a window of two rows or
  more writes into the other card's memory ([ADR-0030](adr/0030-exchanges-into-the-other-card.md)). Each card
  signals an event when its partial sum is written and waits on the other's. Regular lists are used because an
  immediate list blocks the host when it waits on an event whose signal is not yet appended.
- Card 0 publishes each layer's routed experts and misses in host memory (`MissJob`). On Battlemage the host thread
  spins on them, computes the layer's misses with ggml ([`core/cpu/experts.cpp`](../core/cpu/experts.cpp)), writes the
  sum and raises a flag in host memory while card 0's `cpu_wait` kernel spins on it ([ADR-0011](adr/0011-cpu-gpu-signalling.md)).
  On Alchemist each list signals a Level Zero host event at each miss layer and is submitted once a step; the host
  waits each part's event and computes the misses as it arrives. `ALCHEMIST_PREF_ON=0` splits the list at those
  layers instead ([ADR-0082](adr/0082-intel-arc-alchemist-support.md)).
- Each card returns its share of the vocabulary's 64 largest logits; the host merges them and samples.

## How a prompt chunk runs

`core/models/qwen4exp/prompt.cpp` reads up to `prompt_chunk` (4,352 by default) tokens in one pass, as runs of
consecutive tokens of up to four sequences (`Model::prompt_runs`):

- Each card records a list per chunk size (powers of two from 64, and `prompt_chunk`) for a single run at load, and
  one for several runs from 256 rows; a smaller list for several runs is recorded when first used. The kernels read
  the chunk's plan and its runs' (`PromptPlan` in [`shared/step.h`](../shared/step.h)) from host memory, so a list
  serves any chunk up to its size. The row-wise kernels take all the chunk's rows at once. The kernels that follow a
  sequence (the convolutions, the DeltaNet recurrence, attention and its indexer, the PLE history, the rows the head
  reads) also run once for all the runs: each work-group finds its run from its row, or takes the run of its group
  index. The fp16 copy of a sequence's K and V (`p_kv16`) and the attention that reads it run once per run, as the
  copy's buffer holds one sequence.
- A run of up to 8 rows (`PROMPT_SHORT_RUN`) attends as the decode step does, from the 8-bit cache over the cells the
  indexer chose (`p_attn_rows`), with no fp16 copy. The core adds writing slots' next tokens to a chunk with runs to
  spare, as runs of one row ([ADR-0053](adr/0053-writers-rows-ride-in-a-prompt-chunk.md)): they get a token from the
  chunk instead of waiting for it, and their experts come with the chunk's.
- Products run on the XMX units: BF16 weights directly, quantised dense weights dequantised to fp16 just before
  their product ([`kernels/gemm.cl`](../kernels/gemm.cl), [`kernels/quant/qgemm.cl`](../kernels/quant/qgemm.cl)).
  The experts' assignments are grouped by expert on the card, and each expert's tile of up to 64 rows is computed
  with its weights decoded on the fly.
- Each card stages the experts it does not cache into a staging buffer on the card, two layers' worth in turn. For a
  chunk of more than 1,024 rows a list recorded at load on the card's
  copy engine copies every uncached expert from the arena. For a chunk of 1,024 rows or fewer a thread per card
  writes them through the CPU's mapping of the buffer (`fetch_experts`): each layer's uncached experts, hottest first
  by the swap counts, until the layer's router has run, then the rest the router picked. The chunk's list waits for
  them after the cached experts' and the shared expert's products
  ([ADR-0046](adr/0046-a-short-chunk-fetches-the-experts-its-router-picks.md),
  [ADR-0065](adr/0065-a-short-chunk-writes-through-a-mapping.md)). A load where the system will not export or map
  the buffer fails. The log gives each card's touch of the buffer at load and, after a chunk, any page faults its
  writes took.
- On one card, in those chunks, an uncached expert that three rows or fewer picked is not staged (`kCpuRows`):
  `p_moe_scan` gives it no tiles and `rare_experts`, on the engine thread and the workers, computes it. The chunk's list
  copies each layer's `xg` to host memory, and waits before the staged products until the CPU has written its rows of
  `yg` through its mapping of the region
  ([ADR-0072](adr/0072-on-one-card-the-cpu-computes-a-short-chunks-rarest-experts.md)).
- The cards exchange fp16 partial sums. The kernel that makes a card's partial sum also writes it into the other
  card's memory while it computes, 64 bytes per store. Stores of 32 bytes or less cross at a tenth of the rate
  ([the record](measurements/MEASUREMENTS.md#2026-10-15-prompt-exchange-stores)).
- `Options::trace` times every kernel of the chunk's lists; `Model::prompt_trace` sums them per kernel.

The C ABI reads a prompt piece of up to the plan's `window_rows` tokens (64 when it says 0) with no image in it as
decode windows instead: up to 8
forced rows a window, each committed whole, with the draft layer reading every row (`prompt_windows` in
[`core/api/engine_api.cpp`](../core/api/engine_api.cpp)). Such a piece is faster as windows than as a chunk that
stages every uncached expert ([the record](measurements/MEASUREMENTS.md#2026-10-17-prompt-windows)); against a chunk that fetches
its experts, as above, it is not measured. The other pieces of a plan, of different slots, go as one chunk, up to
four of them and `prompt_chunk` rows (`prompt_pieces`).

## The Python half

The front end, the engine's control plane, the tools and their tests. How the parts fit is
[DESIGN.md](DESIGN.md).

### Tools

[uv](https://docs.astral.sh/uv/) installs Python and the packages. The project pins uv itself
(`required-version` in [`pyproject.toml`](../pyproject.toml)), Python in [`.python-version`](../.python-version),
and every package in [`uv.lock`](../uv.lock). The library versions are [ADR-0004](adr/0004-write-or-reuse.md)'s.

```bash
uv sync
```

`uv sync` makes `.venv/` with the runtime and development packages. A uv older than the pin refuses to run, but any
installed uv can run the pinned one:

```bash
uv tool run --from uv==0.12.22 uv sync
```

`gguf` comes from llama.cpp's repository at the reference commit, not from PyPI ([ADR-0026](adr/0026-python-tooling.md)).

### Checks

Every change passes all four:

```bash
uv run ruff format
```

```bash
uv run ruff check
```

```bash
uv run basedpyright
```

```bash
uv run pytest
```

[ruff](https://docs.astral.sh/ruff/) formats and lints. Its rules are in `pyproject.toml`; `ruff check --fix`
applies the safe fixes.

[basedpyright](https://docs.basedpyright.com/) checks types in strict mode, over the code and the tests
([ADR-0026](adr/0026-python-tooling.md) has the choice and its reasons). Strict mode refuses values of unknown type,
so annotate every function's parameters and returns. A line that must break a rule carries
`# pyright: ignore[rule]`, naming the rule.

<a id="tests-1"></a>

### Tests

`uv run pytest` runs every level that the computer at hand can run ([TESTING.md](TESTING.md)). A test whose data is
missing skips, with a message that names what is missing: the core library (`build/core/libengine.so`, or
`ENGINE_LIBRARY`) or the model (`FLASH_MODEL_DIR`, default `/models`; `DEEPSEEK41_MODEL_DIR` for DeepSeek-V4.1-Flash's
tokenizer check). `-m "not model"` leaves out the tests that need the model.

The host tests need nothing but the repository. They run:

- the scheduler against the mock engine, which checks every plan's page tables and checkpoints as it runs them;
- the native backend's adapter against a fake of the core ([ADR-0027](adr/0027-the-c-abi-as-the-core-was-optimised.md));
- the front end's APIs against a fake engine;
- the engine process and its client over the line protocol.

The check of the ABI against the core loads `build/core/libengine.so`, so it runs where the core was built: in the
engine image.

### Running without the cards

The engine runs with three backends ([DESIGN.md, section 3](DESIGN.md#3-the-c-abi-between-python-and-c)): `native` (the
core, on the cards), `mock` (made-up tokens, real plans) and `reference` (replays the greedy tokens of the reference
prompts, [measurements/REFERENCE_OUTPUTS.md](measurements/REFERENCE_OUTPUTS.md)). The last two need no core and no model file, so the front end
runs against them anywhere, given the model's `tokenizer.json` and `chat_template.jinja`:

```bash
uv run python -m frontend --engine-backend mock --tokenizer tokenizer.json --chat-template chat_template.jinja --context 8192 --slots 2
```

It serves the OpenAI and Anthropic APIs on `127.0.0.1:8080`. `--engine-arg` passes a flag to the engine as is,
for example `--engine-arg=--realtime`, with which the mock takes as long per step as it reports.

The engine runs alone too, speaking the line protocol ([`protocol.py`](../protocol.py)) on stdin and stdout:

```bash
uv run python -m engine --backend mock --arch qwen4exp --context 4096
```

`GEN 1 8 1,2,3` asks for 8 tokens after the prompt 1, 2, 3, and the engine answers with `T` lines and a `DONE`.
`QUIT` ends it at once, with any request unfinished.

### The memory plan

`tools/plan.py` prints the plan for a context and a number of sequences, from the committed tensor table, with no
model at hand. With `--model`, any shard of a GGUF, it plans that file for the architecture its header names:

```bash
uv run python -m tools.plan --context 262144 --slots 1
```

### The timeline

`tools/attach.py` reads a running engine's timing rings into a Perfetto timeline. It runs in the engine's
container. The engine's `INFO` line gives its pid and the timing region's fd, and the tool's docstring has the
command. The tool expects a shared timing region that no backend provides: both report `timing_fd=-1`, and the core
hands out timing records through `engine_read_timing` instead
([DESIGN.md, section 7](DESIGN.md#7-timing-and-debugging)).

## Releases

The version is in [`VERSION`](../VERSION), and nowhere else ([ADR-0042](adr/0042-version-numbers.md)). Each pull
request raises it, and its author picks which number: the minor number for a change to the server's options, its
API or the model files it accepts, the patch number for anything else. The `version` workflow fails a pull request
whose `VERSION` is not above its base's.

Each merge to `main` is a release: CI pushes the serving image tagged with the version beside `main` and
`sha-<commit>`. It fails instead if that version is already published from another commit, as when two pull requests
raised `VERSION` to the same number.
