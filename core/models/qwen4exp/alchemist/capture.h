// ALCHEMIST_DEBUG's capture of the first chunk row whose mixer or cells break: what the attention and the indexer
// read, before the layer's buffers are reused. The layout is in capture_host.h; the kernels are kernels/models/qwen4exp/alchemist/capture.cl.
#ifndef QWEN4EXP_ALCHEMIST_CAPTURE_H
#define QWEN4EXP_ALCHEMIST_CAPTURE_H

#ifdef __OPENCL_C_VERSION__
#include "kernel_sizes.h"
#include "layout.h"
#else
#include "models/qwen4exp/kernel_sizes.h"
#include "models/qwen4exp/layout.h"
#endif
#include "types.h"

#define CAP_MAGIC 0x43415031u

enum {
  CAP_PARTIAL = 1u << 0,
  CAP_HOST = 1u << 1,
  CAP_CELLS = 1u << 2,
  CAP_CELLS_ZERO = 1u << 3,
  CAP_DONE = 1u << 31,
};

#define CAP_CAND (2 * (Q_IDX_BLOCKS + 1) + 2)

typedef struct {
  u32 magic;
  u32 trigger;
  u32 layer;
  u32 mixer;
  u32 row;
  u32 dim;
  u32 bits;
  u32 ncells;
  u32 pos0;
  u32 rows;
  u32 slot;
  u32 nkv;
  u32 max_ctx;
  u32 npp;
  u32 kv_cells;
  u32 st_n0;
  u32 st_n1;
  u32 st_flags;
  u32 st_inv;
  u32 cell_bad;
  u32 cell_zero;
  u32 kv_bad;
  u32 host_bad;
  u32 attn;
  u32 lay_nq;
  u32 lay_hp;
  u32 lay_nkv;
  u32 lay_embd;
  u32 lay_hc;
  u32 lay_s;
  u32 lay_rows;
  u32 pad[1];
} CaptureMeta;

typedef struct {
  u32 layer;
  u32 mixer;
  u32 rows;
  u32 max_ctx;
  u32 max_end;
  u32 npp;
  u32 kv_cells;
  u32 nq;
  u32 hp;
  u32 nkv;
  u32 embd;
  u32 hc_dim;
  u32 s_stride;
  u32 cand_stride;
  u32 has_khost;
  u32 attn;
  u32 o16_stride;
} CaptureArgs;

#endif
