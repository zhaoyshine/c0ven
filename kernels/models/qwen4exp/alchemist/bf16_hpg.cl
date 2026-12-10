// The BF16 products with sub-group block reads (ALCHEMIST_PREF_ON): one 16-lane sub-group a row or two, K split across
// sub-groups, coalesced reads. The interface is common.cl's mv_xmx_bf16; the sums are not that kernel's DPAS order
// (experiments/alchemist/hc-down-scalar/README.md).
#include "builtins.h"
#include "math.h"
#include "step.h"

// A step's rows are held in a lane's accumulators, one per row: STEP_ROWS of them, the rows the module is built for
// (step.h), which must be at least the rows a launch's plan holds.
#if STEP_ROWS > 16
#error "bf16_hpg holds a step's rows in registers: more than 16 do not fit"
#endif

static inline float bf16_post(float v, uint r, uint post_rows, float scale, uint mode) {
  if (r < post_rows) {
    v *= scale;
    if (mode == 1) v = silu(v);
    if (mode == 2) v = sigmoid(v);
  }
  return v;
}

// acc[m] += wrow[k0, kend) . xb[m] for m < ntok: a step's rows share each weight read, so K is swept once for all
// of them, as common.cl's mv_xmx_bf16 does (a pass a tile of 8 rows would read the weights once a tile).
static inline void bf16_row_accum(__global const ushort *wrow, __global const ushort *xb, uint K, uint ntok, uint k0,
                                  uint kend, float acc[STEP_ROWS]) {
  __attribute__((opencl_unroll_hint)) for (uint m = 0; m < STEP_ROWS; m++) acc[m] = 0.0f;
  uint k = k0;
  for (; k + 128 <= kend; k += 128) {
    const uint4 wv = intel_sub_group_block_read4((__global const uint *)(wrow + k));
    const float w0 = as_float(wv.s0 << 16), w1 = as_float(wv.s0 & 0xffff0000u);
    const float w2 = as_float(wv.s1 << 16), w3 = as_float(wv.s1 & 0xffff0000u);
    const float w4 = as_float(wv.s2 << 16), w5 = as_float(wv.s2 & 0xffff0000u);
    const float w6 = as_float(wv.s3 << 16), w7 = as_float(wv.s3 & 0xffff0000u);
    __attribute__((opencl_unroll_hint)) for (uint m = 0; m < STEP_ROWS; m++) {
      if (m >= ntok) break;
      const uint4 xv = intel_sub_group_block_read4((__global const uint *)(xb + (ulong)m * K + k));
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
    __attribute__((opencl_unroll_hint)) for (uint m = 0; m < STEP_ROWS; m++) {
      if (m >= ntok) break;
      const uint2 xv = intel_sub_group_block_read2((__global const uint *)(xb + (ulong)m * K + k));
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
    __attribute__((opencl_unroll_hint)) for (uint m = 0; m < STEP_ROWS; m++) {
      if (m >= ntok) break;
      const uint xv = intel_sub_group_block_read((__global const uint *)(xb + (ulong)m * K + k));
      float a = acc[m];
      a = fma(w0, as_float(xv << 16), a);
      a = fma(w1, as_float(xv & 0xffff0000u), a);
      acc[m] = a;
    }
    k += 32;
  }
  if (k + 16 <= kend) {
    const float w0 = bf16_to_f32(intel_sub_group_block_read_us(wrow + k));
    __attribute__((opencl_unroll_hint)) for (uint m = 0; m < STEP_ROWS; m++) {
      if (m >= ntok) break;
      const float x0 = bf16_to_f32(intel_sub_group_block_read_us(xb + (ulong)m * K + k));
      acc[m] = fma(w0, x0, acc[m]);
    }
  }
}

// A row a work-group: the sums of the ksplit K slices add in slice order through local memory. Groups N, 16 ksplit.
// A step's rows fit one pass: ntok <= STEP_ROWS (16).
REQD_SG __kernel void mv_bf16_ks_hpg(__global const ushort *W, uint N, uint K, uint ldw, __global const ushort *xb,
                                     __global const uint *ntok_p, __global float *y, uint y_stride, uint mode,
                                     float scale, uint post_rows, uint ksplit, __global ushort *yb) {
  __local float red[STEP_ROWS][16];  // a row a line, a K slice a column (ksplit <= 16)
  const uint r = get_group_id(0);
  if (r >= N) return;
  const uint lane = sg_lane(), s = sg_id(), ntok = *ntok_p;
  const uint kc = K / ksplit, k0 = s * kc, kend = k0 + kc;
  __global const ushort *wrow = W + (ulong)r * ldw;
  float acc[STEP_ROWS];
  bf16_row_accum(wrow, xb, K, ntok, k0, kend, acc);
  __attribute__((opencl_unroll_hint)) for (uint m = 0; m < STEP_ROWS; m++) {
    if (m >= ntok) break;
    const float v = sg_sum(acc[m]);
    if (lane == 0) red[m][s] = v;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (s == 0 && lane < ntok) {
    float v = 0.0f;
    for (uint q = 0; q < ksplit; q++) v += red[lane][q];
    v = bf16_post(v, r, post_rows, scale, mode);
    y[(ulong)lane * y_stride + r] = v;
    if (yb && r < post_rows) yb[(ulong)lane * post_rows + r] = f32_to_bf16(v);
  }
}

// Two rows a sub-group, a whole K a lane: for the many rows that make a work-group a row's slice count too low. Groups
// ceil(N / (2 * sub-groups)), 16, four sub-groups a work-group.
REQD_SG __kernel void mv_bf16_hpg(__global const ushort *W, uint N, uint K, uint ldw, __global const ushort *xb,
                                  __global const uint *ntok_p, __global float *y, uint y_stride, uint mode,
                                  float scale, uint post_rows, __global ushort *yb) {
  const uint r0 = (get_group_id(0) * get_num_sub_groups() + sg_id()) * 2;
  if (r0 >= N) return;
  const uint r1 = r0 + 1;
  const bool has1 = r1 < N;
  const uint lane = sg_lane(), ntok = *ntok_p;
  __global const ushort *wrow0 = W + (ulong)r0 * ldw;
  __global const ushort *wrow1 = has1 ? W + (ulong)r1 * ldw : wrow0;
  float acc0[STEP_ROWS], acc1[STEP_ROWS];
  __attribute__((opencl_unroll_hint)) for (uint m = 0; m < STEP_ROWS; m++) acc0[m] = acc1[m] = 0.0f;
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
    __attribute__((opencl_unroll_hint)) for (uint m = 0; m < STEP_ROWS; m++) {
      if (m >= ntok) break;
      const uint4 xv = intel_sub_group_block_read4((__global const uint *)(xb + (ulong)m * K + k));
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
    __attribute__((opencl_unroll_hint)) for (uint m = 0; m < STEP_ROWS; m++) {
      if (m >= ntok) break;
      const uint2 xv = intel_sub_group_block_read2((__global const uint *)(xb + (ulong)m * K + k));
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
    __attribute__((opencl_unroll_hint)) for (uint m = 0; m < STEP_ROWS; m++) {
      if (m >= ntok) break;
      const uint xv = intel_sub_group_block_read((__global const uint *)(xb + (ulong)m * K + k));
      const float x0 = as_float(xv << 16), x1 = as_float(xv & 0xffff0000u);
      acc0[m] = fma(f1, x1, fma(f0, x0, acc0[m]));
      acc1[m] = fma(g1, x1, fma(g0, x0, acc1[m]));
    }
    k += 32;
  }
  if (k + 16 <= K) {
    const float f0 = bf16_to_f32(intel_sub_group_block_read_us(wrow0 + k));
    const float g0 = bf16_to_f32(intel_sub_group_block_read_us(wrow1 + k));
    __attribute__((opencl_unroll_hint)) for (uint m = 0; m < STEP_ROWS; m++) {
      if (m >= ntok) break;
      const float x0 = bf16_to_f32(intel_sub_group_block_read_us(xb + (ulong)m * K + k));
      acc0[m] = fma(f0, x0, acc0[m]);
      acc1[m] = fma(g0, x0, acc1[m]);
    }
  }
  __attribute__((opencl_unroll_hint)) for (uint m = 0; m < STEP_ROWS; m++) {
    if (m >= ntok) break;
    const float v0 = sg_sum(acc0[m]);
    const float v1 = sg_sum(acc1[m]);
    if (lane == 0) {
      const float o0 = bf16_post(v0, r0, post_rows, scale, mode);
      y[(ulong)m * y_stride + r0] = o0;
      if (yb && r0 < post_rows) yb[(ulong)m * post_rows + r0] = f32_to_bf16(o0);
      if (has1) {
        const float o1 = bf16_post(v1, r1, post_rows, scale, mode);
        y[(ulong)m * y_stride + r1] = o1;
        if (yb && r1 < post_rows) yb[(ulong)m * post_rows + r1] = f32_to_bf16(o1);
      }
    }
  }
}
