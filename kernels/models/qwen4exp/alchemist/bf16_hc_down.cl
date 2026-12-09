// hc_down's BF16 product with one work-group a row (ALCHEMIST_PREF_ON): 16-lane sub-groups, K split in 8, coalesced
// block reads. The interface is common.cl's mv_xmx_bf16; the sums are not that kernel's DPAS order
// (experiments/alchemist/hc-down-scalar/README.md).
#include "builtins.h"
#include "math.h"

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
