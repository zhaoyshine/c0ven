// Experiment: hc_down's 324x10240 bf16 product, variants of common.cl's mv_xmx_bf16; see README.md.
#include "builtins.h"
#include "math.h"
#include "step.h"
#include "xmx.h"

#ifndef HC_PIPE
#define HC_PIPE 0
#endif
#ifndef HC_RED_MODE
#define HC_RED_MODE 1
#endif

#define HC_TILES (STEP_ROWS / 8)
#define MV_HALVES (16 / XMX_LANES)

#define HC_DPAS_ALL(kv, bv)                                         \
  __attribute__((opencl_unroll_hint)) for (uint t = 0; t < HC_TILES; t++) { \
    if (t < tiles) {                                                \
      const xmx_a_t a = xmx_load_a8(xb, K, ntok, (kv), 8 * t);      \
      acc[t] = xmx_dpas_bf16(a, (bv), acc[t]);                      \
    }                                                               \
  }

static inline void hc_finish(__local float red[64][8][16], float8 acc[HC_TILES], uint ksplit, uint tiles, uint kq,
                             uint ch, uint n0, uint ntok, uint N, uint post_rows, uint mode, float scale,
                             uint y_stride, __global float *y, __global ushort *yb) {
  const uint lane = sg_lane();
  const uint n = n0 + lane, col = ch * XMX_LANES + lane;
  __attribute__((opencl_unroll_hint)) for (uint t = 0; t < HC_TILES; t++) {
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

// The production body, for ksplit other than 8 and for a prefetch depth of 0.
REQD_XMX_SG __kernel void hc_down_dpas(__global const ushort *W, uint N, uint K, uint ldw, __global const ushort *xb,
                                       __global const uint *ntok_p, __global float *y, uint y_stride, uint mode,
                                       float scale, uint post_rows, uint ksplit, __global ushort *yb) {
  __local float red[64][8][16];
  const uint s = sg_id(), kq = s / MV_HALVES, ch = s % MV_HALVES;
  const ulong n0 = get_group_id(0) * 16 + ch * XMX_LANES;
  const uint ntok = *ntok_p, tiles = (ntok + 7) / 8, kc = K / ksplit, k0 = kq * kc;
  float8 acc[HC_TILES];
  __attribute__((opencl_unroll_hint)) for (uint t = 0; t < HC_TILES; t++) acc[t] = (float8)0.0f;
  for (uint k = k0; k < k0 + kc; k += 16) {
    const int8 b = xmx_load_b(W, K, N, ldw, k, n0);
    HC_DPAS_ALL(k, b);
  }
  hc_finish(red, acc, ksplit, tiles, kq, ch, n0, ntok, N, post_rows, mode, scale, y_stride, y, yb);
}

// The same with xmx_load_b issued HC_PIPE k-steps ahead; the DPAS order is unchanged.
REQD_XMX_SG __kernel void hc_down_v1(__global const ushort *W, uint N, uint K, uint ldw, __global const ushort *xb,
                                     __global const uint *ntok_p, __global float *y, uint y_stride, uint mode,
                                     float scale, uint post_rows, uint ksplit, __global ushort *yb) {
  __local float red[64][8][16];
  const uint s = sg_id(), kq = s / MV_HALVES, ch = s % MV_HALVES;
  const ulong n0 = get_group_id(0) * 16 + ch * XMX_LANES;
  const uint ntok = *ntok_p, tiles = (ntok + 7) / 8, kc = K / ksplit, k0 = kq * kc;
  const uint nsteps = kc / 16;
  float8 acc[HC_TILES];
  __attribute__((opencl_unroll_hint)) for (uint t = 0; t < HC_TILES; t++) acc[t] = (float8)0.0f;
#if HC_PIPE > 0
  if (nsteps % HC_PIPE == 0) {
    int8 bbuf[HC_PIPE];
    __attribute__((opencl_unroll_hint)) for (uint d = 0; d < HC_PIPE; d++)
      bbuf[d] = xmx_load_b(W, K, N, ldw, k0 + 16 * d, n0);
    for (uint i = 0; i < nsteps; i += HC_PIPE) {
      __attribute__((opencl_unroll_hint)) for (uint d = 0; d < HC_PIPE; d++) {
        const int8 b = bbuf[d];
        if (i + HC_PIPE + d < nsteps) bbuf[d] = xmx_load_b(W, K, N, ldw, k0 + 16 * (i + HC_PIPE + d), n0);
        HC_DPAS_ALL(k0 + 16 * (i + d), b);
      }
    }
    hc_finish(red, acc, ksplit, tiles, kq, ch, n0, ntok, N, post_rows, mode, scale, y_stride, y, yb);
    return;
  }
#endif
  for (uint k = k0; k < k0 + kc; k += 16) {
    const int8 b = xmx_load_b(W, K, N, ldw, k, n0);
    HC_DPAS_ALL(k, b);
  }
  hc_finish(red, acc, ksplit, tiles, kq, ch, n0, ntok, N, post_rows, mode, scale, y_stride, y, yb);
}

// One thread per (row, slice): sequential fma over the slice's values in k order.
__kernel void hc_down_v3(__global const ushort *W, uint N, uint K, __global const ushort *xb,
                         __global const uint *ntok_p, __global float *part, uint ksplit) {
  const uint task = get_global_id(0), total = N * ksplit;
  if (task >= total) return;
  const uint n = task / ksplit, q = task % ksplit;
  const uint ntok = *ntok_p, kc = K / ksplit, k0 = q * kc;
  __global const ushort *w = W + (ulong)n * K + k0;
  float acc[STEP_ROWS];
  for (uint t = 0; t < ntok; t++) acc[t] = 0.0f;
  for (uint k = 0; k < kc; k++) {
    const float wv = bf16_to_f32(w[k]);
    for (uint t = 0; t < ntok; t++) acc[t] = fma(wv, bf16_to_f32(xb[(ulong)t * K + k0 + k]), acc[t]);
  }
  for (uint t = 0; t < ntok; t++) part[(ulong)(q * ntok + t) * N + n] = acc[t];
}

// One 16-lane sub-group per (row, slice): each 16-value chunk is a product a lane, reduced in HC_RED_MODE's order.
static inline float hc_reduce16(float p) {
#if HC_RED_MODE == 1
  float s = 0.0f;
  __attribute__((opencl_unroll_hint)) for (uint j = 0; j < 16; j++) s += intel_sub_group_shuffle(p, j);
  return s;
#elif HC_RED_MODE == 2
  float s = p;
  s += sg_xor(s, 1);
  s += sg_xor(s, 2);
  s += sg_xor(s, 4);
  s += sg_xor(s, 8);
  return s;
#elif HC_RED_MODE == 3
  float s = p;
  s += sg_xor(p, 4);
  s += sg_xor(p, 8);
  s += sg_xor(p, 12);
  s += sg_xor(s, 1);
  s += sg_xor(s, 2);
  return s;
#else
  float a = 0.0f, b = 0.0f;
  __attribute__((opencl_unroll_hint)) for (uint j = 0; j < 8; j++) a += intel_sub_group_shuffle(p, j);
  __attribute__((opencl_unroll_hint)) for (uint j = 8; j < 16; j++) b += intel_sub_group_shuffle(p, j);
  return a + b;
#endif
}

REQD_SG __kernel void hc_down_v4(__global const ushort *W, uint N, uint K, __global const ushort *xb,
                                 __global const uint *ntok_p, __global float *part, uint ksplit) {
  const uint task = get_group_id(0) * get_num_sub_groups() + sg_id(), total = N * ksplit;
  if (task >= total) return;
  const uint n = task / ksplit, q = task % ksplit, lane = sg_lane();
  const uint ntok = *ntok_p, kc = K / ksplit, k0 = q * kc;
  __global const ushort *w = W + (ulong)n * K + k0;
  float acc[STEP_ROWS];
  for (uint t = 0; t < ntok; t++) acc[t] = 0.0f;
  for (uint k = 0; k < kc; k += 16) {
    const float wv = bf16_to_f32(w[k + lane]);
    for (uint t = 0; t < ntok; t++) {
      const float p = wv * bf16_to_f32(xb[(ulong)t * K + k0 + k + lane]);
      acc[t] += hc_reduce16(p);
    }
  }
  if (lane == 0)
    for (uint t = 0; t < ntok; t++) part[(ulong)(q * ntok + t) * N + n] = acc[t];
}

// The production body with the B tile read as one block from a pre-packed SoA copy of W.
REQD_XMX_SG __kernel void hc_down_v5(__global const uint *Wp, uint N, uint K, uint ldw, __global const ushort *xb,
                                     __global const uint *ntok_p, __global float *y, uint y_stride, uint mode,
                                     float scale, uint post_rows, uint ksplit, __global ushort *yb) {
  (void)ldw;
  __local float red[64][8][16];
  const uint s = sg_id(), kq = s / MV_HALVES, ch = s % MV_HALVES;
  const ulong n0 = get_group_id(0) * 16 + ch * XMX_LANES;
  const uint ntok = *ntok_p, tiles = (ntok + 7) / 8, kc = K / ksplit, k0 = kq * kc;
  float8 acc[HC_TILES];
  __attribute__((opencl_unroll_hint)) for (uint t = 0; t < HC_TILES; t++) acc[t] = (float8)0.0f;
  const uint ksteps = K / 16;
  for (uint k = k0; k < k0 + kc; k += 16) {
    const ulong block = (ulong)(n0 / XMX_LANES) * ksteps + k / 16;
    const int8 b = as_int8(intel_sub_group_block_read8(Wp + block * (XMX_LANES * 8)));
    HC_DPAS_ALL(k, b);
  }
  hc_finish(red, acc, ksplit, tiles, kq, ch, n0, ntok, N, post_rows, mode, scale, y_stride, y, yb);
}

// Sums the ksplit slice partials in q order, then scale, post and yb as mv_xmx_bf16 does.
__kernel void hc_down_part_reduce(__global const float *part, uint N, __global const uint *ntok_p, uint y_stride,
                                  uint mode, float scale, uint post_rows, uint ksplit, __global float *y,
                                  __global ushort *yb) {
  const uint n = get_global_id(0);
  if (n >= N) return;
  const uint ntok = *ntok_p;
  for (uint t = 0; t < ntok; t++) {
    float v = 0.0f;
    for (uint q = 0; q < ksplit; q++) v += part[(ulong)(q * ntok + t) * N + n];
    if (n < post_rows) {
      v *= scale;
      if (mode == 1) v = silu(v);
      if (mode == 2) v = sigmoid(v);
    }
    y[(ulong)t * y_stride + n] = v;
    if (yb && n < post_rows) yb[(ulong)t * post_rows + n] = f32_to_bf16(v);
  }
}
