// Xe2 sparse attention over two 16-cell tiles per online softmax step.
#ifndef KERNELS_QWEN_FAMILY_ATTN_XMX_H
#define KERNELS_QWEN_FAMILY_ATTN_XMX_H

#include "builtins.h"

#if Q_IDX_BLOCK != 4 || Q_ATT_D != 256
#error "The attention tile takes four-cell blocks and 256 dimensions"
#endif

// Keep P below exp(8) in fp16 without rescaling O at every step.
#define ATT_MAX_SLACK 8.0f

// One SIMD16 sub-group, eight query heads. q points at their first slot, hp slots per dimension.
// qs is the sub-group's private 2048-word slice of local memory. cells lists n > 0 positions for KV head c.
// Each lane returns its partial softmax sums and holds dimension 16*j + lane of the numerators in o[j].
static inline float8 qwen_attn_xmx(__global const ushort *q, uint hp, __local ushort *qs, __global const half *kh,
                                   __global const half *vh, uint nkv, uint c, uint height, __global const uint *cells,
                                   uint n, uint lane, float8 o[16]) {
  // V as a 2D surface for the block reads: one row a position, this KV head's 256 values.
  const uint pitch = nkv * Q_ATT_D * 2;
  __global const ushort *vb = (__global const ushort *)(vh + c * Q_ATT_D);
  for (uint k = 0; k < 16; k++)
    sg_write_local_us8(qs + 128 * k, as_ushort8(vload8(0, q + (ulong)(16 * k + lane) * hp)));
  sub_group_barrier(CLK_LOCAL_MEM_FENCE);
  for (uint j = 0; j < 16; j++) o[j] = (float8)0.0f;
  float8 mrow = (float8)(-INFINITY), lrow = (float8)0.0f;  // lrow: each lane's own part of the sums
  // Prefetch both tiles. Masked lanes must still read a cell from this row.
  uint next[2];
  for (uint u = 0; u < 2; u++) next[u] = cells[16 * u + lane < n ? 16 * u + lane : 0];
  for (uint i0 = 0; i0 < n; i0 += 32) {
    // Two tiles of 16 cells: lane = cell, component = head. A tile is "runs" when its cells are 4 runs of 4
    // consecutive positions and every lane has one; g0 holds each run's first position. It is "whole" when its 16
    // cells are 16 consecutive positions, as a dense row's are.
    uint cell[2], g0[2][4];
    bool valid[2], runs[2], whole[2];
    float8 s[2];
    for (uint u = 0; u < 2; u++) {
      cell[u] = next[u];
      next[u] = cells[i0 + 32 + 16 * u + lane < n ? i0 + 32 + 16 * u + lane : 0];
    }
    // A lane past the row's end takes the step's first cell. Every lane takes part in the broadcast, as the
    // sub-group functions require.
    const uint first = sub_group_broadcast(cell[0], 0);
    for (uint u = 0; u < 2; u++) {
      valid[u] = i0 + 16 * u + lane < n;
      cell[u] = valid[u] ? cell[u] : first;
      runs[u] = sub_group_all(valid[u]);
      for (uint g = 0; g < 4; g++) {
        g0[u][g] = sub_group_broadcast(cell[u], 4 * g);
        runs[u] = runs[u] && sub_group_broadcast(cell[u], 4 * g + 3) == g0[u][g] + 3;
      }
      whole[u] = runs[u] && sub_group_all(cell[u] == g0[u][0] + lane);
      __global const uint *krow = (__global const uint *)(kh + ((ulong)cell[u] * nkv + c) * Q_ATT_D);
      float8 s0 = (float8)0.0f, s1 = (float8)0.0f;
      // The K loads of 64 dimensions go out before their first dpas call, so they wait together.
      __attribute__((opencl_unroll_hint)) for (uint k = 0; k < Q_ATT_D / 16; k += 4) {
        int8 b[4];
        __attribute__((opencl_unroll_hint)) for (uint i = 0; i < 4; i++) b[i] = as_int8(vload8(0, krow + 8 * (k + i)));
        __attribute__((opencl_unroll_hint)) for (uint i = 0; i < 4; i += 2) {
          s0 = dpas_f16(as_short8(sg_read_local_us8(qs + 128 * (k + i))), b[i], s0);
          s1 = dpas_f16(as_short8(sg_read_local_us8(qs + 128 * (k + i + 1))), b[i + 1], s1);
        }
      }
      s[u] = valid[u] ? s0 + s1 : (float8)(-INFINITY);
    }
    // The online softmax, per head (component). Each lane checks its own scores against the maximum in use; only
    // when one passes it by more than ATT_MAX_SLACK is the maximum over the lanes taken and O rescaled.
    float8 bm = fmax(s[0], s[1]);
    if (sub_group_any(any(bm > mrow + ATT_MAX_SLACK))) {
      float b8[8];
      vstore8(bm, 0, b8);
      __attribute__((opencl_unroll_hint)) for (uint m = 0; m < 8; m++) b8[m] = sub_group_reduce_max(b8[m]);
      const float8 mn = fmax(mrow, vload8(0, b8)), al = exp(mrow - mn);
      __attribute__((opencl_unroll_hint)) for (uint j = 0; j < 16; j++) o[j] *= al;
      lrow *= al;
      mrow = mn;
    }
    const float8 ea = exp(s[0] - mrow), eb = exp(s[1] - mrow);
    lrow += ea + eb;
    short8 P[2] = {as_short8(convert_half8(ea)), as_short8(convert_half8(eb))};
    // O += P V, B[k][n] = V[cell k][d + n], cells paired in each 32-bit word. Tile 0 then tile 1, so each o[j] adds
    // the tiles in the same order on every path.
    __attribute__((opencl_unroll_hint)) for (uint u = 0; u < 2; u++) {
      if (whole[u]) {
        // 16 positions by 32 dimensions in one 2D block read that pairs the rows: the two B operands as they are.
        // Two reads go out before their dpas calls.
        __attribute__((opencl_unroll_hint)) for (uint m = 0; m < 8; m += 2) {
          uint w[2][16];
          __attribute__((opencl_unroll_hint)) for (uint i = 0; i < 2; i++)
            sg_load_16b_vnni_x2(vb, Q_ATT_D * 2, height, pitch, 32 * (m + i), g0[u][0], w[i]);
          __attribute__((opencl_unroll_hint)) for (uint i = 0; i < 2; i++) {
            o[2 * (m + i)] = dpas_f16(P[u], as_int8(vload8(0, w[i])), o[2 * (m + i)]);
            o[2 * (m + i) + 1] = dpas_f16(P[u], as_int8(vload8(0, w[i] + 8)), o[2 * (m + i) + 1]);
          }
        }
        continue;
      }
      if (runs[u]) {
        // 32 dimensions at a time: each run's 4 positions by 32 dimensions in one 2D block read, lane n getting
        // dimension n, then n + 16, of the run's 4 positions in turn. One branch for the whole tile, so the reads of
        // the next 32 dimensions can go out while the last ones are paired.
        __attribute__((opencl_unroll_hint)) for (uint x = 0; x < 8; x++) {
          ushort r8[4][8];
          __attribute__((opencl_unroll_hint)) for (uint g = 0; g < 4; g++)
            sg_load_16b_4x32(vb, Q_ATT_D * 2, height, pitch, 32 * x, g0[u][g], r8[g]);
          uint ba[8], bb[8];
          __attribute__((opencl_unroll_hint)) for (uint g = 0; g < 4; g++) {
            ba[2 * g] = (uint)r8[g][0] | ((uint)r8[g][1] << 16);
            ba[2 * g + 1] = (uint)r8[g][2] | ((uint)r8[g][3] << 16);
            bb[2 * g] = (uint)r8[g][4] | ((uint)r8[g][5] << 16);
            bb[2 * g + 1] = (uint)r8[g][6] | ((uint)r8[g][7] << 16);
          }
          o[2 * x] = dpas_f16(P[u], as_int8(vload8(0, ba)), o[2 * x]);
          o[2 * x + 1] = dpas_f16(P[u], as_int8(vload8(0, bb)), o[2 * x + 1]);
        }
        continue;
      }
      // A partial block or tail, a quarter of the dimensions at a time.
      __attribute__((opencl_unroll_hint)) for (uint qd = 0; qd < 4; qd++) {
        // Each cell's row by block reads (lane n gets dimensions n, n + 16, n + 32, n + 48 of the quarter), paired
        // afterwards.
        ushort r[16][4];
        __attribute__((opencl_unroll_hint)) for (uint k = 0; k < 16; k++) {
          uint ck = sub_group_broadcast(cell[u], k);
          ushort4 v = sg_read_us4((__global const ushort *)(vh + ((ulong)ck * nkv + c) * Q_ATT_D) +
                                                     64 * qd);
          r[k][0] = v.s0;
          r[k][1] = v.s1;
          r[k][2] = v.s2;
          r[k][3] = v.s3;
        }
        __attribute__((opencl_unroll_hint)) for (uint j = 0; j < 4; j++) {
          uint pr[8];
          __attribute__((opencl_unroll_hint)) for (uint q2 = 0; q2 < 8; q2++)
            pr[q2] = (uint)r[2 * q2][j] | ((uint)r[2 * q2 + 1][j] << 16);
          o[4 * qd + j] = dpas_f16(P[u], as_int8(vload8(0, pr)), o[4 * qd + j]);
        }
      }
    }
  }
  return lrow;
}

#undef ATT_MAX_SLACK
#endif
