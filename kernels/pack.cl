// Inputs of the Alchemist big-tile products (kernels/gemm_big.cl) in the DPAS operands' layout: word 8 c + lane of a
// [group][K / 16 step][64] block holds component c of lane l. pack_b: a matrix's rows (the products' B); pack_a: the
// tokens (A). Rows outside the matrix read as 0, so the group's tail is padded.
// 2D launch: groups (ceil(ksteps / 8), ceil(rows / 8), 1), 64 work-items (8 sub-groups of 8).
#include "builtins.h"

#include "dg2.h"

#define PK_SG 8

// words of 16 values: [row][k] pairs at k0 + 2 j of row r.
static inline uint pk_pair(__global const ushort *m, size_t at) { return *(__global const uint *)&m[at]; }

// One sub-group a block: 8 rows and one 16-value step. Rows are the lanes (B) or the components (A).
__attribute__((intel_reqd_sub_group_size(SG8))) __kernel void pack_b(
    __global const ushort *restrict M, uint rows, uint K, uint ksteps, __global uint *restrict out) {
  const uint kb = get_group_id(0) * PK_SG + get_sub_group_id();
  if (kb >= ksteps) return;
  const uint rg = get_group_id(1), lane = get_sub_group_local_id(), r = rg * SG8 + lane;
  uint w[8];
#pragma unroll
  for (uint c = 0; c < 8; c++) w[c] = r < rows ? pk_pair(M, (size_t)r * K + kb * 16 + 2 * c) : 0u;
  intel_sub_group_block_write8(out + ((size_t)rg * ksteps + kb) * 64,
                               as_uint8((int8)(w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7])));
}

__attribute__((intel_reqd_sub_group_size(SG8))) __kernel void pack_a(
    __global const ushort *restrict M, uint rows, uint K, uint ldx, uint ksteps, __global const uint *restrict ntok,
    __global uint *restrict out) {
  const uint kb = get_group_id(0) * PK_SG + get_sub_group_id();
  const uint tg = get_group_id(1);
  const uint T = min(*ntok, rows);
  if (kb >= ksteps || tg * SG8 >= T) return;
  const uint lane = get_sub_group_local_id();
  uint w[8];
#pragma unroll
  for (uint c = 0; c < 8; c++) {
    const uint r = tg * SG8 + c;
    w[c] = r < T ? pk_pair(M, (size_t)r * ldx + kb * 16 + 2 * lane) : 0u;
  }
  intel_sub_group_block_write8(out + ((size_t)tg * ksteps + kb) * 64,
                               as_uint8((int8)(w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7])));
}
