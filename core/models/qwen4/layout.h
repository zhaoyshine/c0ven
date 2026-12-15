// The layout of Qwen4's per-sequence state and KV cache, and the records the core and the kernels share (C++20 and
// OpenCL C). The model is docs/spec/MODEL_LAYER.md and MODEL_IO.md; how a layer is split
// between the cards is docs/DESIGN.md, section 5.
#ifndef QWEN4_LAYOUT_H
#define QWEN4_LAYOUT_H

#include "qwen-family/mtp_rows.h"
#include "step.h"
#include "types.h"
#include "qwen-family/rope_scaling.h"

// The kernels see the sizes in kernel_sizes.h. Model code in the core does not, and reads them from Shape (ADR-0064).
#ifdef __OPENCL_C_VERSION__
#include "kernel_sizes.h"
#endif

#define Q_HC_DIM (Q_HC * Q_EMBD)    // 8,192
#define Q_HC_MEAN (1.0f / Q_HC)     // the streams' mean, and the scale of the hyper-connections' down and inject products
#define Q_ATT_SCALE (1.0f / 16.0f)  // attention's 1 / sqrt(Q_ATT_D); shape.cpp asserts it

#define Q_ATT_SLOTS 8  // eight query heads per KV head; one XMX tile
#define Q_ATT_XMX_SG 16  // p_attn_xmx's sub-groups a work-group; its queries' local memory is sized for them

#define Q_IDX_CELLS (Q_IDX_TOPK + Q_IDX_BLOCK - 1)  // row stride: whole blocks and an unfinished tail
#define Q_IDX_BLOCKS (Q_IDX_TOPK / Q_IDX_BLOCK)
#define Q_IDX_CAND (2 + 2 * Q_IDX_BLOCKS)  // count, padding, (block, score) pairs

// Q_EXPERTS is a build option of the modules that route experts (kernels/models/qwen4/CMakeLists.txt, ADR-0063).

#define GDN_TILES 4  // work-groups per value head in decode and commit
#define GDN_PARTS 4  // lanes per value column
#define Q_GDN_HIST (Q_GDN_CONV - 1)               // the conv's rows of history: 3
#define Q_PLE_HIST (Q_PLE_DIL * Q_GDN_HIST)       // 9 positions of history

// The DFlash 2 drafter (docs/MODEL_FILES.md, "The DFlash 2 drafter"): Qwen3-shaped layers that read the main
// model's hidden states at five layers. Its norms take no +1.
#define DF_EMBD 2048                  // its hidden size; the main file's embedding must equal it
#define DF_LAYERS 5
#define DF_FEAT (DF_LAYERS * DF_EMBD)  // five target features concatenated on each row
#define DF_FEAT_TILE 512               // BF16 channels copied per work-group of 64
#define DF_H 16                       // query heads
#define DF_KV 2                       // KV heads; query head h reads KV head h / 8
#define DF_D 128
#define DF_FF 6144
#define DF_GROUP 16                   // channels sharing a convolution's dynamic weight
#define DF_KP 512                     // a convolution's dynamic weights: 2 sets x 2 taps x 128 groups
#define DF_WINDOW 2048                // a row attends to positions less than this far before it
#define DF_ATTN_HEADS 4               // query heads sharing a local attention tile
#define DF_SPLIT 64                   // ring cells scored per work-group
#define DF_SPLITS ((DF_WINDOW + STEP_MAX_RUN + DF_SPLIT - 1) / DF_SPLIT)
#define DF_PART (DF_D + 2)            // partial weighted value, maximum score, sum of weights
#define DF_RING 2112                  // K and V cells per slot: the window and a pass's rows past it
#define DF_ROPE_BASE 10000000.0f
#define DF_EPS 1e-6f
#ifdef __OPENCL_C_VERSION__
#if Q_EMBD != DF_EMBD
#error "dflash.cl mixes the main model's embedding with the drafter's hidden size"
#endif
#endif

// The decode step's doorbell with the CPU (ADR-0011): the reader does a system-scope acquire fence, then a volatile
// load. Card 0 writes one record per layer in host memory, its step last; the CPU computes the misses and answers by
// its own flag. A layer with no miss is skipped by both.
#define MISS_USED 8    // the experts a record holds: its layout does not follow the file
#define MISS_EMBD 2048  // the values of the block's input it holds, the same way
#ifdef __OPENCL_C_VERSION__
#if Q_USED > MISS_USED
#error "a MissJob holds fewer experts than the kernels route"
#endif
#if Q_EMBD > MISS_EMBD
#error "a MissJob holds fewer values than the kernels' embedding"
#endif
#endif
#ifdef __cplusplus
namespace engine::qwen4 {
#endif

typedef struct {
  u32 seq;                 // the step, written last, behind a release fence
  u32 nmiss;               // experts not on the cards
  i32 ids[MISS_USED];      // the misses' ids, then their weights
  float w[MISS_USED];
  i32 all[MISS_USED];      // every routed expert's id, for the swaps' counts
  u32 pad[6];              // keep x and the next row's doorbell on cache-line boundaries
  float x[MISS_EMBD];      // the MoE block's input
} MissJob;
SHARED_ASSERT(sizeof(MissJob) == 128 + 4 * MISS_EMBD, "MissJob layout");

// A slot's rotation in a decode step (docs/spec/MODEL_VISION.md, section 4.2). With images in the prompt a position is
// three numbers (time, height, width) and no longer the cell: a decode row at cell c turns by c - delta on all three.
// The indexer's block that starts at cell blk turns by (t, h, w), the positions of that cell, which may lie in an
// image; a later block turns by its first cell less delta. Without images delta is 0 and (t, h, w) = (blk, blk, blk).
typedef struct {
  u32 delta;
  u32 blk;
  u32 t, h, w;
  u32 pad[3];
} SlotRope;
SHARED_ASSERT(sizeof(SlotRope) == 32, "SlotRope layout");

// A prompt chunk's positions are (t, h, w, 0) per cell in host memory, from the first cell of the chunk's first block
// (pos0 rounded down to a multiple of 4) to its last row.

// The 8-bit KV cache: Q8_0 blocks of 32 values, 34 bytes (docs/spec/QUANT_FORMATS.md, Q8_0). One head of 256 values
// is 8 blocks, 272 bytes; one indexer key of 128 values is 4 blocks, 136 bytes.
#define Q8_BLOCK 34
#define KV_HEAD_BYTES ((Q_ATT_D / 32) * Q8_BLOCK)
#define IDX_KEY_BYTES ((Q_IDX_D / 32) * Q8_BLOCK)

// The KV cache in pages (docs/DESIGN.md, section 4). A page is 4 cells, one indexer block. Each attention layer of a
// card has one pool of pages; cell 4p + j of the pool is cell j of page p, with K and V for the card's KV heads. A
// slot's row of the page table maps its logical page i (cells 4i .. 4i + 3) to a page of the pool, the same id on
// both cards; Python keeps the table and decides it. The indexer's keys are split by position: with C cards, page p's
// raw and pooled keys live on card p % C at local page p / C, so logical page i maps only to a page with
// p % C == i % C. The draft layer's KV is not paged: its kernels get no table, and slot s's logical page i is page
// s npp + i of its own pool.
#ifdef __OPENCL_C_VERSION__
SHARED_ASSERT(KV_PAGE_CELLS == Q_IDX_BLOCK, "a page is one indexer block");  // shape.cpp's static_assert checks this
#include "plan.h"
#endif

#ifdef __cplusplus
}  // namespace engine::qwen4
#endif

#endif
