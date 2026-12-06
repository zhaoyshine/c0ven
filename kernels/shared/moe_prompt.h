// Prompt-path MoE assignment counting, tile scanning, fill, block scatter, and weighted combine helpers.
#ifndef KERNELS_SHARED_MOE_PROMPT_H
#define KERNELS_SHARED_MOE_PROMPT_H

#include "builtins.h"
#include "moe_tile.h"
#include "step.h"

// Increments cnt[ids[a]] for each assignment a < n_assign.
static inline void moe_prompt_count(__global const int *ids, uint n_assign, __global uint *cnt) {
  const uint a = get_global_id(0);
  if (a < n_assign) atomic_inc(&cnt[ids[a]]);
}

// Scans cnt[0..n_experts) into expert row bases and cached/staged MoeTile lists, resets cnt and cursor.
// prof is optional (added to when non-null); uncached experts with <= cpu_rows assignments get no tiles (0 disables).
// Called by one work-group of n_experts items; sc, tc and ts each hold n_experts entries in local memory.
static inline void moe_prompt_scan(__global uint *cnt, __global const int *slot_map, __global const int *stage_map,
                                   __global uint *base, __global uint *cursor, __global MoeTile *tiles_c,
                                   __global uint *ntiles_c, __global MoeTile *tiles_s, __global uint *ntiles_s,
                                   __global uint *prof, uint cpu_rows, uint n_experts, __local uint *sc,
                                   __local uint *tc, __local uint *ts) {
  const uint e = get_local_id(0);
  const uint n = cnt[e];
  const bool cached = slot_map[e] >= 0;
  const uint nt = !cached && n <= cpu_rows ? 0u : (n + MOE_TILE - 1u) / MOE_TILE;
  sc[e] = n;
  tc[e] = cached ? nt : 0u;
  ts[e] = cached ? 0u : nt;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint off = 1u; off < n_experts; off <<= 1u) {
    const uint a = e >= off ? sc[e - off] : 0u;
    const uint b = e >= off ? tc[e - off] : 0u;
    const uint c = e >= off ? ts[e - off] : 0u;
    barrier(CLK_LOCAL_MEM_FENCE);
    sc[e] += a;
    tc[e] += b;
    ts[e] += c;
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const uint first = sc[e] - n;
  if (prof) prof[e] += n;
  base[e] = first;
  cursor[e] = 0u;
  cnt[e] = 0u;
  const uint tile0 = cached ? tc[e] - nt : ts[e] - nt;
  __global MoeTile *list = cached ? tiles_c : tiles_s;
  const uint slot = (uint)(cached ? slot_map[e] : stage_map[e]);
  for (uint i = 0; i < nt; i++)
    list[tile0 + i] = (MoeTile){e, slot, first + i * MOE_TILE, min((uint)MOE_TILE, n - i * MOE_TILE)};
  if (e == n_experts - 1u) {
    *ntiles_c = tc[e];
    *ntiles_s = ts[e];
  }
}

// Places assignment a < n_assign into its expert's run: inv[a] = base[e] + cursor[e]++.
static inline void moe_prompt_fill(__global const int *ids, uint n_assign, __global const uint *base,
                                   __global uint *cursor, __global uint *inv) {
  const uint a = get_global_id(0);
  if (a >= n_assign) return;
  const uint e = (uint)ids[a];
  inv[a] = base[e] + atomic_inc(&cursor[e]);
}

// Scatters row t of x16 (embd fp16, a multiple of 128) into xg at inv[t * n_used + k] using 256-byte block moves.
// Preloads up to SG_SIZE destination indices per sub-group in one coalesced read before issuing the block-store burst.
// With sigma nonzero, swaps the middle two of every 4 lanes to match quant_pairs_sigma.
static inline void moe_prompt_scatter_row(__global const half *x16, __global const uint *inv, uint t, uint embd,
                                          uint n_used, uint sigma, __global half *xg) {
  const uint lane = sg_lane(), at = 128u * sg_id();
  ushort8 v = sg_read_us8((__global const ushort *)(x16 + (ulong)t * embd) + at);
  if (sigma) v = sg_shuffle_us8(v, (lane & ~3u) | ((lane & 1u) << 1) | ((lane >> 1) & 1u));
  for (uint k0 = 0; k0 < n_used; k0 += SG_SIZE) {
    const uint k_end = min(n_used - k0, (uint)SG_SIZE);
    const uint r_lane = lane < k_end ? inv[t * n_used + k0 + lane] : 0u;
    for (uint k = 0; k < k_end; k++) {
      const uint row = sub_group_broadcast(r_lane, k);
      sg_write_us8((__global ushort *)(xg + (ulong)row * embd) + at, v);
    }
  }
}

// Sums two consecutive fp16 elements (i, i + 1, i even) of row t's routed expert outputs in rank order.
static inline float2 moe_prompt_combine_pair(__global const half *y, __global const uint *inv, __global const float *w,
                                             uint t, uint i, uint embd, uint n_used) {
  float2 a = (float2)0.0f;
  for (uint k = 0; k < n_used; k++) {
    const float wk = w[t * n_used + k];
    const ulong at = (ulong)inv[t * n_used + k] * embd + i;
    a += wk * vload_half2(0, y + at);
  }
  return a;
}

#endif
