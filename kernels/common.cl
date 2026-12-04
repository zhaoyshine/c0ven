// Small kernels every model uses.
#include "a8.h"
#include "builtins.h"
#include "step.h"
#include "swiglu.h"
#include "xmx.h"

// a8 activations (a8.h): x[t * x_stride + i] for i < K, t < ntok, into rows at out + t * (K + K / 8). One sub-group
// per 32 values, two per lane: groups ceil(K / 32 ntok / 4), 64.
REQD_SG __kernel void quantize_a8(__global const float *x, uint K, uint x_stride, uint ntok, __global uchar *out) {
  uint units = K / 32;
  uint g = get_group_id(0) * 4 + sg_id();
  if (g >= units * ntok) return;
  uint t = g / units, u = g % units;
  a8_store(vload2(sg_lane(), x + (ulong)t * x_stride + 32 * u), out + (ulong)t * (K + K / 8), K, u);
}

// quantize_a8 of the last *nhead of *nrows rows of x (x_stride apart), into rows 0 .. *nhead - 1 of out: the rows a
// head reads. Groups ceil(K / 32 width / 4), 64.
REQD_SG __kernel void quantize_a8_last(__global const float *x, uint K, uint x_stride, __global const uint *nrows,
                                       __global const uint *nhead, __global uchar *out) {
  uint units = K / 32;
  uint g = get_group_id(0) * 4 + sg_id();
  const uint nh = *nhead;
  if (g >= units * nh) return;
  uint t = g / units, u = g % units;
  a8_store(vload2(sg_lane(), x + (ulong)(*nrows - nh + t) * x_stride + 32 * u), out + (ulong)t * (K + K / 8), K, u);
}

#include "topk.h"

static inline float silu(float x) { return x / (1.0f + exp(-x)); }
static inline float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

// y[t * y_stride + r] = post(scale * W[r] . x_t) for a BF16 matrix of rows x K (K a multiple of 8 lpr) and f32
// activations, t < ntok <= BF_MAXT. post is the identity (mode 0), SiLU (1) or the sigmoid (2). lpr lanes share a row
// (16, 8, 4 or 2), so a sub-group takes 16 / lpr rows; 4 sub-groups per work-group: groups ceil(rows / (64 / lpr)), 64.
// Each lane reads 8 weights (16 bytes) at a time, and every token reuses them.
#define BF_MAXT STEP_ROWS
REQD_SG __kernel void matvec_bf16(__global const ushort *W, uint rows, uint K, __global const float *x, uint x_stride,
                                  uint ntok, __global float *y, uint y_stride, uint mode, float scale, uint lpr) {
  const uint lane = sg_lane(), sub = lane % lpr;
  uint r = (get_group_id(0) * 4 + sg_id()) * (SG_SIZE / lpr) + lane / lpr;
  const bool valid = r < rows;
  if (!valid) r = rows - 1;
  __global const ushort *w = W + (ulong)r * K;
  float acc[BF_MAXT];
  for (uint t = 0; t < BF_MAXT; t++) acc[t] = 0.0f;
  for (uint k = 8 * sub; k < K; k += 8 * lpr) {
    ushort8 wv = vload8(0, w + k);
    float8 wf = (float8)(bf16_to_f32(wv.s0), bf16_to_f32(wv.s1), bf16_to_f32(wv.s2), bf16_to_f32(wv.s3),
                         bf16_to_f32(wv.s4), bf16_to_f32(wv.s5), bf16_to_f32(wv.s6), bf16_to_f32(wv.s7));
    for (uint t = 0; t < BF_MAXT; t++) {
      if (t >= ntok) break;
      float8 xv = vload8(0, x + (ulong)t * x_stride + k);
      acc[t] += dot(wf.lo, xv.lo) + dot(wf.hi, xv.hi);
    }
  }
  for (uint t = 0; t < BF_MAXT; t++) {
    if (t >= ntok) break;
    float a = acc[t];
    for (uint m = 1; m < lpr; m <<= 1) a += sub_group_shuffle_xor(a, m);
    a *= scale;
    if (mode == 1) a = silu(a);
    if (mode == 2) a = sigmoid(a);
    if (valid && sub == 0) y[(ulong)t * y_stride + r] = a;
  }
}

// The same for few, long rows: one work-group of 256 per row splits K (a multiple of 8) and sums through local
// memory; ntok <= BF_MAXT tokens share each weight read (x and y rows x_stride and y_stride apart). post and scale
// apply to rows below post_rows only (the hyper-connections' down product carries their 4 inject rows after its
// 320). Groups rows, 256.
REQD_SG __kernel void matvec_bf16_ks(__global const ushort *W, uint rows, uint K, __global const float *x, uint x_stride,
                                     __global const uint *ntok_p, __global float *y, uint y_stride, uint mode, float scale,
                                     uint post_rows) {
  __local float red[BF_MAXT][16];
  const uint r = get_group_id(0), lid = get_local_id(0), ntok = *ntok_p;
  __global const ushort *w = W + (ulong)r * K;
  float acc[BF_MAXT];
  for (uint t = 0; t < BF_MAXT; t++) acc[t] = 0.0f;
  for (uint k = 8 * lid; k < K; k += 8 * 256) {
    ushort8 wv = vload8(0, w + k);
    float8 wf = (float8)(bf16_to_f32(wv.s0), bf16_to_f32(wv.s1), bf16_to_f32(wv.s2), bf16_to_f32(wv.s3),
                         bf16_to_f32(wv.s4), bf16_to_f32(wv.s5), bf16_to_f32(wv.s6), bf16_to_f32(wv.s7));
    for (uint t = 0; t < BF_MAXT; t++) {
      if (t >= ntok) break;
      float8 xv = vload8(0, x + (ulong)t * x_stride + k);
      acc[t] += dot(wf.lo, xv.lo) + dot(wf.hi, xv.hi);
    }
  }
  for (uint t = 0; t < BF_MAXT; t++) {
    if (t >= ntok) break;
    float a = sg_sum(acc[t]);
    if (sg_lane() == 0) red[t][sg_id()] = a;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lid < ntok) {
    float a = 0.0f;
    for (uint i = 0; i < get_num_sub_groups(); i++) a += red[lid][i];
    if (r < post_rows) {
      a *= scale;
      if (mode == 1) a = silu(a);
      if (mode == 2) a = sigmoid(a);
    }
    y[(ulong)lid * y_stride + r] = a;
  }
}

// x's rows as bf16, for mv_xmx_bf16: xb[t][i] = bf16(x[t * x_stride + i]), i < K, t < *ntok (rows K apart).
// Groups (K / 64, width), 64.
__kernel void to_bf16_rows(__global const float *x, uint x_stride, uint K, __global const uint *ntok,
                           __global ushort *xb) {
  uint i = get_global_id(0), t = get_group_id(1);
  if (t >= *ntok || i >= K) return;
  xb[(ulong)t * K + i] = f32_to_bf16(x[(ulong)t * x_stride + i]);
}

// y[t * y_stride + n] = post(scale * W[n] . xb[t]) on the XMX units, t < *ntok <= STEP_ROWS; post (mode as
// matvec_bf16_ks) applies to n < post_rows, whose values also go to yb as bf16 (rows post_rows apart) when yb is set.
// xb: bf16 rows of K (to_bf16_rows), read in tiles of 8 rows up to the tile that holds row *ntok - 1; the block reads'
// height is *ntok, so the last tile's rows past it come as zeros without a read of memory
// (docs/measurements/MEASUREMENTS.md#2026-11-11-products-read-the-steps-rows). W: N rows ldw apart. W, xb 64-byte
// aligned; K, ldw multiples of 32. Groups ceil(N / 16), 16 ksplit (ksplit <= 64, K / ksplit a multiple of 16);
// ksplit sub-groups (or pairs on 8-lane XMX) reduce in order. A tile's sums do not depend on the tiles after it.
#ifdef ENGINE_HPG
static inline float bf16_post(float v, uint r, uint post_rows, float scale, uint mode) {
  if (r < post_rows) {
    v *= scale;
    if (mode == 1) v = silu(v);
    if (mode == 2) v = sigmoid(v);
  }
  return v;
}

static inline void bf16_row_accum(__global const ushort *wrow, __global const ushort *xb, uint K, uint t0, uint tm,
                                  uint k0, uint kend, float acc[8]) {
  __attribute__((opencl_unroll_hint)) for (uint m = 0; m < 8; m++) acc[m] = 0.0f;
  uint k = k0;
  for (; k + 128 <= kend; k += 128) {
    const uint4 wv = intel_sub_group_block_read4((__global const uint *)(wrow + k));
    const float w0 = as_float(wv.s0 << 16), w1 = as_float(wv.s0 & 0xffff0000u);
    const float w2 = as_float(wv.s1 << 16), w3 = as_float(wv.s1 & 0xffff0000u);
    const float w4 = as_float(wv.s2 << 16), w5 = as_float(wv.s2 & 0xffff0000u);
    const float w6 = as_float(wv.s3 << 16), w7 = as_float(wv.s3 & 0xffff0000u);
    __attribute__((opencl_unroll_hint)) for (uint m = 0; m < 8; m++) {
      if (m >= tm) break;
      const uint4 xv = intel_sub_group_block_read4((__global const uint *)(xb + (ulong)(t0 + m) * K + k));
      float a0 = acc[m], a1 = 0.0f;
      a0 = fma(w0, as_float(xv.s0 << 16), a0);
      a1 = fma(w1, as_float(xv.s0 & 0xffff0000u), a1);
      a0 = fma(w2, as_float(xv.s1 << 16), a0);
      a1 = fma(w3, as_float(xv.s1 & 0xffff0000u), a1);
      a0 = fma(w4, as_float(xv.s2 << 16), a0);
      a1 = fma(w5, as_float(xv.s2 & 0xffff0000u), a1);
      a0 = fma(w6, as_float(xv.s3 << 16), a0);
      a1 = fma(w7, as_float(xv.s3 & 0xffff0000u), a1);
      acc[m] = a0 + a1;
    }
  }
  if (k + 64 <= kend) {
    const uint2 wv = intel_sub_group_block_read2((__global const uint *)(wrow + k));
    const float w0 = as_float(wv.s0 << 16), w1 = as_float(wv.s0 & 0xffff0000u);
    const float w2 = as_float(wv.s1 << 16), w3 = as_float(wv.s1 & 0xffff0000u);
    __attribute__((opencl_unroll_hint)) for (uint m = 0; m < 8; m++) {
      if (m >= tm) break;
      const uint2 xv = intel_sub_group_block_read2((__global const uint *)(xb + (ulong)(t0 + m) * K + k));
      float a = acc[m];
      a = fma(w0, as_float(xv.s0 << 16), a);
      a = fma(w1, as_float(xv.s0 & 0xffff0000u), a);
      a = fma(w2, as_float(xv.s1 << 16), a);
      a = fma(w3, as_float(xv.s1 & 0xffff0000u), a);
      acc[m] = a;
    }
    k += 64;
  }
  if (k + 32 <= kend) {
    const uint wv = intel_sub_group_block_read((__global const uint *)(wrow + k));
    const float w0 = as_float(wv << 16), w1 = as_float(wv & 0xffff0000u);
    __attribute__((opencl_unroll_hint)) for (uint m = 0; m < 8; m++) {
      if (m >= tm) break;
      const uint xv = intel_sub_group_block_read((__global const uint *)(xb + (ulong)(t0 + m) * K + k));
      float a = acc[m];
      a = fma(w0, as_float(xv << 16), a);
      a = fma(w1, as_float(xv & 0xffff0000u), a);
      acc[m] = a;
    }
    k += 32;
  }
  if (k + 16 <= kend) {
    const float w0 = bf16_to_f32(intel_sub_group_block_read_us(wrow + k));
    __attribute__((opencl_unroll_hint)) for (uint m = 0; m < 8; m++) {
      if (m >= tm) break;
      const float x0 = bf16_to_f32(intel_sub_group_block_read_us(xb + (ulong)(t0 + m) * K + k));
      acc[m] = fma(w0, x0, acc[m]);
    }
  }
}

REQD_SG __kernel void mv_xmx_bf16(__global const ushort *W, uint N, uint K, uint ldw, __global const ushort *xb,
                                  __global const uint *ntok_p, __global float *y, uint y_stride, uint mode,
                                  float scale, uint post_rows, uint ksplit, __global ushort *yb) {
  __local float red[8][64];
  const uint lane = sg_lane(), s = sg_id(), n_base = get_group_id(0) * 16, ntok = *ntok_p;
  const uint kc = K / ksplit, k0 = s * kc, kend = k0 + kc;
  for (uint ri = 0; ri < 16; ri++) {
    const uint r = n_base + ri;
    if (r >= N) break;
    __global const ushort *wrow = W + (ulong)r * ldw;
    for (uint t0 = 0; t0 < ntok; t0 += 8) {
      const uint tm = min(8u, ntok - t0);
      float acc[8];
      bf16_row_accum(wrow, xb, K, t0, tm, k0, kend, acc);
      __attribute__((opencl_unroll_hint)) for (uint m = 0; m < 8; m++) {
        if (m >= tm) break;
        const float v = sg_sum(acc[m]);
        if (lane == 0) red[m][s] = v;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      if (s == 0 && lane < tm) {
        float v = 0.0f;
        for (uint q = 0; q < ksplit; q++) v += red[lane][q];
        v = bf16_post(v, r, post_rows, scale, mode);
        const uint row = t0 + lane;
        y[(ulong)row * y_stride + r] = v;
        if (yb && r < post_rows) yb[(ulong)row * post_rows + r] = f32_to_bf16(v);
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
}

REQD_SG __kernel void mv_bf16_ks_hpg(__global const ushort *W, uint N, uint K, uint ldw, __global const ushort *xb,
                                     __global const uint *ntok_p, __global float *y, uint y_stride, uint mode,
                                     float scale, uint post_rows, uint ksplit, __global ushort *yb) {
  __local float red[8][16];
  const uint r = get_group_id(0);
  if (r >= N) return;
  const uint lane = sg_lane(), s = sg_id(), ntok = *ntok_p;
  const uint kc = K / ksplit, k0 = s * kc, kend = k0 + kc;
  __global const ushort *wrow = W + (ulong)r * ldw;
  for (uint t0 = 0; t0 < ntok; t0 += 8) {
    const uint tm = min(8u, ntok - t0);
    float acc[8];
    bf16_row_accum(wrow, xb, K, t0, tm, k0, kend, acc);
    __attribute__((opencl_unroll_hint)) for (uint m = 0; m < 8; m++) {
      if (m >= tm) break;
      const float v = sg_sum(acc[m]);
      if (lane == 0) red[m][s] = v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (s == 0 && lane < tm) {
      float v = 0.0f;
      for (uint q = 0; q < ksplit; q++) v += red[lane][q];
      v = bf16_post(v, r, post_rows, scale, mode);
      const uint row = t0 + lane;
      y[(ulong)row * y_stride + r] = v;
      if (yb && r < post_rows) yb[(ulong)row * post_rows + r] = f32_to_bf16(v);
    }
    if (t0 + 8 < ntok) barrier(CLK_LOCAL_MEM_FENCE);
  }
}

REQD_SG __kernel void mv_bf16_hpg(__global const ushort *W, uint N, uint K, uint ldw, __global const ushort *xb,
                                  __global const uint *ntok_p, __global float *y, uint y_stride, uint mode,
                                  float scale, uint post_rows, __global ushort *yb) {
  const uint r0 = (get_group_id(0) * 4 + sg_id()) * 2;
  if (r0 >= N) return;
  const uint r1 = r0 + 1;
  const bool has1 = r1 < N;
  const uint lane = sg_lane(), ntok = *ntok_p;
  __global const ushort *wrow0 = W + (ulong)r0 * ldw;
  __global const ushort *wrow1 = has1 ? W + (ulong)r1 * ldw : wrow0;
  for (uint t0 = 0; t0 < ntok; t0 += 8) {
    const uint tm = min(8u, ntok - t0);
    float acc0[8], acc1[8];
    __attribute__((opencl_unroll_hint)) for (uint m = 0; m < 8; m++) acc0[m] = acc1[m] = 0.0f;
    uint k = 0;
    for (; k + 128 <= K; k += 128) {
      const uint4 wv0 = intel_sub_group_block_read4((__global const uint *)(wrow0 + k));
      const uint4 wv1 = intel_sub_group_block_read4((__global const uint *)(wrow1 + k));
      const float f0 = as_float(wv0.s0 << 16), f1 = as_float(wv0.s0 & 0xffff0000u);
      const float f2 = as_float(wv0.s1 << 16), f3 = as_float(wv0.s1 & 0xffff0000u);
      const float f4 = as_float(wv0.s2 << 16), f5 = as_float(wv0.s2 & 0xffff0000u);
      const float f6 = as_float(wv0.s3 << 16), f7 = as_float(wv0.s3 & 0xffff0000u);
      const float g0 = as_float(wv1.s0 << 16), g1 = as_float(wv1.s0 & 0xffff0000u);
      const float g2 = as_float(wv1.s1 << 16), g3 = as_float(wv1.s1 & 0xffff0000u);
      const float g4 = as_float(wv1.s2 << 16), g5 = as_float(wv1.s2 & 0xffff0000u);
      const float g6 = as_float(wv1.s3 << 16), g7 = as_float(wv1.s3 & 0xffff0000u);
      __attribute__((opencl_unroll_hint)) for (uint m = 0; m < 8; m++) {
        if (m >= tm) break;
        const uint4 xv = intel_sub_group_block_read4((__global const uint *)(xb + (ulong)(t0 + m) * K + k));
        float a0 = acc0[m], a1 = acc1[m];
        float x0 = as_float(xv.s0 << 16), x1 = as_float(xv.s0 & 0xffff0000u);
        a0 = fma(f0, x0, a0); a1 = fma(g0, x0, a1);
        a0 = fma(f1, x1, a0); a1 = fma(g1, x1, a1);
        x0 = as_float(xv.s1 << 16); x1 = as_float(xv.s1 & 0xffff0000u);
        a0 = fma(f2, x0, a0); a1 = fma(g2, x0, a1);
        a0 = fma(f3, x1, a0); a1 = fma(g3, x1, a1);
        x0 = as_float(xv.s2 << 16); x1 = as_float(xv.s2 & 0xffff0000u);
        a0 = fma(f4, x0, a0); a1 = fma(g4, x0, a1);
        a0 = fma(f5, x1, a0); a1 = fma(g5, x1, a1);
        x0 = as_float(xv.s3 << 16); x1 = as_float(xv.s3 & 0xffff0000u);
        a0 = fma(f6, x0, a0); a1 = fma(g6, x0, a1);
        a0 = fma(f7, x1, a0); a1 = fma(g7, x1, a1);
        acc0[m] = a0; acc1[m] = a1;
      }
    }
    if (k + 64 <= K) {
      const uint2 wv0 = intel_sub_group_block_read2((__global const uint *)(wrow0 + k));
      const uint2 wv1 = intel_sub_group_block_read2((__global const uint *)(wrow1 + k));
      const float f0 = as_float(wv0.s0 << 16), f1 = as_float(wv0.s0 & 0xffff0000u);
      const float f2 = as_float(wv0.s1 << 16), f3 = as_float(wv0.s1 & 0xffff0000u);
      const float g0 = as_float(wv1.s0 << 16), g1 = as_float(wv1.s0 & 0xffff0000u);
      const float g2 = as_float(wv1.s1 << 16), g3 = as_float(wv1.s1 & 0xffff0000u);
      __attribute__((opencl_unroll_hint)) for (uint m = 0; m < 8; m++) {
        if (m >= tm) break;
        const uint2 xv = intel_sub_group_block_read2((__global const uint *)(xb + (ulong)(t0 + m) * K + k));
        float a0 = acc0[m], a1 = acc1[m];
        float x0 = as_float(xv.s0 << 16), x1 = as_float(xv.s0 & 0xffff0000u);
        a0 = fma(f0, x0, a0); a1 = fma(g0, x0, a1);
        a0 = fma(f1, x1, a0); a1 = fma(g1, x1, a1);
        x0 = as_float(xv.s1 << 16); x1 = as_float(xv.s1 & 0xffff0000u);
        a0 = fma(f2, x0, a0); a1 = fma(g2, x0, a1);
        a0 = fma(f3, x1, a0); a1 = fma(g3, x1, a1);
        acc0[m] = a0; acc1[m] = a1;
      }
      k += 64;
    }
    if (k + 32 <= K) {
      const uint wv0 = intel_sub_group_block_read((__global const uint *)(wrow0 + k));
      const uint wv1 = intel_sub_group_block_read((__global const uint *)(wrow1 + k));
      const float f0 = as_float(wv0 << 16), f1 = as_float(wv0 & 0xffff0000u);
      const float g0 = as_float(wv1 << 16), g1 = as_float(wv1 & 0xffff0000u);
      __attribute__((opencl_unroll_hint)) for (uint m = 0; m < 8; m++) {
        if (m >= tm) break;
        const uint xv = intel_sub_group_block_read((__global const uint *)(xb + (ulong)(t0 + m) * K + k));
        const float x0 = as_float(xv << 16), x1 = as_float(xv & 0xffff0000u);
        acc0[m] = fma(f1, x1, fma(f0, x0, acc0[m]));
        acc1[m] = fma(g1, x1, fma(g0, x0, acc1[m]));
      }
      k += 32;
    }
    if (k + 16 <= K) {
      const float f0 = bf16_to_f32(intel_sub_group_block_read_us(wrow0 + k));
      const float g0 = bf16_to_f32(intel_sub_group_block_read_us(wrow1 + k));
      __attribute__((opencl_unroll_hint)) for (uint m = 0; m < 8; m++) {
        if (m >= tm) break;
        const float x0 = bf16_to_f32(intel_sub_group_block_read_us(xb + (ulong)(t0 + m) * K + k));
        acc0[m] = fma(f0, x0, acc0[m]);
        acc1[m] = fma(g0, x0, acc1[m]);
      }
    }
    __attribute__((opencl_unroll_hint)) for (uint m = 0; m < 8; m++) {
      if (m >= tm) break;
      const float v0 = sg_sum(acc0[m]);
      const float v1 = sg_sum(acc1[m]);
      if (lane == 0) {
        const uint row = t0 + m;
        const float o0 = bf16_post(v0, r0, post_rows, scale, mode);
        y[(ulong)row * y_stride + r0] = o0;
        if (yb && r0 < post_rows) yb[(ulong)row * post_rows + r0] = f32_to_bf16(o0);
        if (has1) {
          const float o1 = bf16_post(v1, r1, post_rows, scale, mode);
          y[(ulong)row * y_stride + r1] = o1;
          if (yb && r1 < post_rows) yb[(ulong)row * post_rows + r1] = f32_to_bf16(o1);
        }
      }
    }
  }
}
#else
#define MV_TILES (STEP_ROWS / 8)
#define MV_HALVES (16 / XMX_LANES)
REQD_XMX_SG __kernel void mv_xmx_bf16(__global const ushort *W, uint N, uint K, uint ldw, __global const ushort *xb,
                                      __global const uint *ntok_p, __global float *y, uint y_stride, uint mode,
                                      float scale, uint post_rows, uint ksplit, __global ushort *yb) {
  __local float red[64][8][16];
  const uint lane = sg_lane(), s = sg_id(), kq = s / MV_HALVES, ch = s % MV_HALVES;
  const uint n0 = get_group_id(0) * 16 + ch * XMX_LANES, ntok = *ntok_p, tiles = (ntok + 7) / 8;
  const uint kc = K / ksplit, k0 = kq * kc;
  float8 acc[MV_TILES];
  __attribute__((opencl_unroll_hint)) for (uint t = 0; t < MV_TILES; t++) acc[t] = (float8)0.0f;
  for (uint k = k0; k < k0 + kc; k += 16) {
    const int8 b = xmx_load_b(W, K, N, ldw, k, n0);
    __attribute__((opencl_unroll_hint)) for (uint t = 0; t < MV_TILES; t++) {
      if (t < tiles) {
        const xmx_a_t a = xmx_load_a8(xb, K, ntok, k, 8 * t);
        acc[t] = xmx_dpas_bf16(a, b, acc[t]);
      }
    }
  }
  const uint n = n0 + lane, col = ch * XMX_LANES + lane;
  // After the last tile's sums are in red, only kq == 0 has work left: the others leave so their threads can run
  // other work-groups. Between tiles, red is read in full before the next tile's sums overwrite it.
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
#endif

// The k largest of each row: row r of v (v_stride apart) into idx and val at r * k (indices increasing, offset added
// to each), its count at count[r], for r < *nrows. Groups (rows), TOPK_WG.
REQD_SG __kernel void topk_rows(__global const float *v, uint v_stride, uint n, uint k, uint offset,
                                __global const uint *nrows, __global uint *idx, __global float *val,
                                __global uint *count) {
  __local uint hist[TOPK_HIST];
  __local uint scan[TOPK_WG];
  __local ulong cand[TOPK_CAND];
  uint r = get_group_id(0);
  if (r >= *nrows) return;
  uint got = topk_select_few(v + (ulong)r * v_stride, n, k, offset, idx + (ulong)r * k, val + (ulong)r * k, hist, scan,
                             cand);
  if (get_local_id(0) == 0) count[r] = got;
}

// out[i] = silu(g[i]) * u[i], with the SwiGLU limit when built with one (swiglu.h).
__kernel void swiglu(__global const float *g, __global const float *u, __global float *out, uint n) {
  uint i = get_global_id(0);
  if (i < n) out[i] = SWIGLU(g[i], u[i]);
}
