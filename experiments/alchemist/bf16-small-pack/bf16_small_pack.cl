// mv_xmx_bf16 reading W packed [ceil(N/8)][K/16][8][16], so the 8 lanes' 32 B are one 256 B run.
#include "builtins.h"
#include "math.h"
#include "step.h"
#include "xmx.h"

// Reads 8 columns of packed B: rows n0..n0+7 at columns k0..k0+15.
static inline int8 pack_load_b(__global const ushort *W, uint K, uint N, uint k0, uint n0) {
  if (n0 + sg_lane() >= N) return (int8)0;
  const ulong tile = n0 / XMX_LANES;
  return as_int8(vload8(0, (__global const int *)(W + (tile * (K / 16) + k0 / 16) * (XMX_LANES * 16) +
                                                  (ulong)sg_lane() * 16)));
}

#define MV_TILES (STEP_ROWS / 8)
#define MV_HALVES (16 / XMX_LANES)
REQD_XMX_SG __kernel void mv_xmx_bf16_pack(__global const ushort *W, uint N, uint K, uint ldw,
                                           __global const ushort *xb, __global const uint *ntok_p, __global float *y,
                                           uint y_stride, uint mode, float scale, uint post_rows, uint ksplit,
                                           __global ushort *yb) {
  __local float red[64][8][16];
  const uint lane = sg_lane(), s = sg_id(), kq = s / MV_HALVES, ch = s % MV_HALVES;
  const uint n0 = get_group_id(0) * 16 + ch * XMX_LANES, ntok = *ntok_p, tiles = (ntok + 7) / 8;
  const uint kc = K / ksplit, k0 = kq * kc;
  float8 acc[MV_TILES];
  __attribute__((opencl_unroll_hint)) for (uint t = 0; t < MV_TILES; t++) acc[t] = (float8)0.0f;
  for (uint k = k0; k < k0 + kc; k += 16) {
    const int8 b = pack_load_b(W, K, N, k, n0);
    __attribute__((opencl_unroll_hint)) for (uint t = 0; t < MV_TILES; t++) {
      if (t < tiles) {
        const xmx_a_t a = xmx_load_a8(xb, K, ntok, k, 8 * t);
        acc[t] = xmx_dpas_bf16(a, b, acc[t]);
      }
    }
  }
  const uint n = n0 + lane, col = ch * XMX_LANES + lane;
  __attribute__((opencl_unroll_hint)) for (uint t = 0; t < MV_TILES; t++) {
    if (t >= tiles) break;
    float r[8];
    vstore8(acc[t], 0, r);
    for (uint m = 0; m < 8; m++) red[kq][m][col] = r[m];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (kq != 0 && t + 1 == tiles) return;
    if (kq == 0)
      for (uint m = 0; m < 8 && 8 * t + m < ntok; m++) {
        const uint row = 8 * t + m;
        float v = 0.0f;
        for (uint q = 0; q < ksplit; q++) v += red[q][m][col];
        if (n < post_rows) {
          v *= scale;
          if (mode == 1) v = silu(v);
          if (mode == 2) v = sigmoid(v);
        }
        if (n < N) y[(ulong)row * y_stride + n] = v;
        if (yb && n < post_rows) yb[(ulong)row * post_rows + n] = f32_to_bf16(v);
      }
    if (t + 1 < tiles) barrier(CLK_LOCAL_MEM_FENCE);
  }
}
