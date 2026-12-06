// Shared ViT vision-encoder building blocks: 2 x 2 merge-window coordinates, LayerNorm, and XMX attention.
// Define VIT_D, VIT_H, VIT_HD and VIT_HDP before including to instantiate vit_attn_xmx.
#ifndef KERNELS_SHARED_VIT_H
#define KERNELS_SHARED_VIT_H

#include "builtins.h"

// Patch (row, col) from its index in 2 x 2 merge-window order, for an image gw patches wide.
static inline uint2 vit_patch_rc(uint n, uint gw) {
  const uint win = n / 4u, r = win / (gw / 2u), c = win % (gw / 2u);
  return (uint2)(2u * r + (n % 4u) / 2u, 2u * c + (n % 2u));
}

// Single-sub-group LayerNorm of one row of D floats: writes bf16 to out_bf16 and/or f32 to out_f32 when non-null.
// When VIT_D is defined and matches D, holds the row in registers to avoid two redundant global load passes.
static inline void vit_norm_row(__global const float *xr, uint D, float eps, __global const float *g,
                                __global const float *b, __global ushort *out_bf16, __global float *out_f32) {
  const uint lane = sg_lane();
#if defined(VIT_D) && (VIT_D % SG_SIZE == 0)
  if (D == VIT_D) {
    float xv[VIT_D / SG_SIZE];
    float s = 0.0f;
    for (uint k = 0; k < VIT_D / SG_SIZE; k++) {
      const float x = xr[k * SG_SIZE + lane];
      xv[k] = x;
      s += x;
    }
    const float mean = sg_sum(s) / (float)VIT_D;
    float v = 0.0f;
    for (uint k = 0; k < VIT_D / SG_SIZE; k++) {
      const float d = xv[k] - mean;
      v += d * d;
    }
    const float inv = 1.0f / sqrt(sg_sum(v) / (float)VIT_D + eps);
    for (uint k = 0; k < VIT_D / SG_SIZE; k++) {
      const uint i = k * SG_SIZE + lane;
      const float y = (xv[k] - mean) * inv * g[i] + b[i];
      if (out_bf16) out_bf16[i] = f32_to_bf16(y);
      if (out_f32) out_f32[i] = y;
    }
    return;
  }
#endif
  float s = 0.0f;
  for (uint i = lane; i < D; i += SG_SIZE) s += xr[i];
  const float mean = sg_sum(s) / (float)D;
  float v = 0.0f;
  for (uint i = lane; i < D; i += SG_SIZE) {
    const float d = xr[i] - mean;
    v += d * d;
  }
  const float inv = 1.0f / sqrt(sg_sum(v) / (float)D + eps);
  for (uint i = lane; i < D; i += SG_SIZE) {
    const float y = (xr[i] - mean) * inv * g[i] + b[i];
    if (out_bf16) out_bf16[i] = f32_to_bf16(y);
    if (out_f32) out_f32[i] = y;
  }
}

#if defined(VIT_ATTN) && defined(VIT_D) && defined(VIT_H) && defined(VIT_HD) && defined(VIT_HDP)
#if VIT_HDP % 16 != 0
#error "VIT_HDP must be a multiple of 16"
#endif

// Unmasked bidirectional multi-head attention on XMX units (build with -cl-intel-256-GRF-per-thread).
// q, k, v: rows of VIT_H * VIT_HDP fp16 (64-byte aligned); o: nq rows of VIT_D bf16, head-major.
// A sub-group takes 16 query rows of one head, computing S^T = K Q^T and O^T += V^T P^T with no softmax shuffles.
// Groups (VIT_H, ceil(nq / 16)), local 16.
static inline void vit_attn_xmx(__global const half *q, uint nq, __global const half *k, __global const half *v,
                                uint npos, float scale, __global ushort *o) {
  const uint h = get_group_id(0), t0 = 16u * get_group_id(1), lane = sg_lane();
  if (t0 >= nq) return;
  const uint pitch = (VIT_H * VIT_HDP) * 2u, x0 = h * VIT_HDP;
  int8 qb[VIT_HDP / 16];
  for (uint d = 0; d < VIT_HDP / 16; d++) {
    uint t[8];
    intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void *)q, pitch, nq, pitch,
                                                        (int2)(x0 / 2u + 8u * d, t0), t);
    qb[d] = as_int8(vload8(0, t));
  }
  float8 ae[VIT_HDP / 16], ao[VIT_HDP / 16];
  for (uint j = 0; j < VIT_HDP / 16; j++) ae[j] = ao[j] = (float8)0.0f;
  float mrow = -INFINITY, lrow = 0.0f;
  for (uint key0 = 0; key0 < npos; key0 += 16u) {
    float8 s0 = (float8)0.0f, s1 = (float8)0.0f;
    __attribute__((opencl_unroll_hint)) for (uint d = 0; d < VIT_HDP / 16; d++) {
      ushort a0[8], a1[8];
      intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)k, pitch, npos, pitch, (int2)(x0 + 16u * d, key0), a0);
      intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)k, pitch, npos, pitch,
                                                (int2)(x0 + 16u * d, key0 + 8u), a1);
      s0 = dpas_f16(as_short8(vload8(0, a0)), qb[d], s0);
      s1 = dpas_f16(as_short8(vload8(0, a1)), qb[d], s1);
    }
    s0 *= scale;
    s1 *= scale;
    if (key0 + 16u > npos) {
      float sm[16];
      vstore8(s0, 0, sm);
      vstore8(s1, 1, sm);
      for (uint m = 0; m < 16u; m++)
        if (key0 + m >= npos) sm[m] = -INFINITY;
      s0 = vload8(0, sm);
      s1 = vload8(1, sm);
    }
    const float8 mx8 = fmax(s0, s1);
    const float4 mx4 = fmax(mx8.lo, mx8.hi);
    const float mn = fmax(mrow, fmax(fmax(mx4.x, mx4.y), fmax(mx4.z, mx4.w)));
    const float alpha = exp(mrow - mn);
    const float8 p0 = exp(s0 - mn), p1 = exp(s1 - mn);
    const float8 ps = p0 + p1;
    const float4 ps4 = ps.lo + ps.hi;
    lrow = lrow * alpha + (ps4.x + ps4.y + ps4.z + ps4.w);
    mrow = mn;
    const half8 h0 = convert_half8(p0), h1 = convert_half8(p1);
    const int8 pb = as_int8((half16)(h0, h1));
    __attribute__((opencl_unroll_hint)) for (uint j = 0; j < VIT_HDP / 16; j++) {
      uint vt[8];
      intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void *)v, pitch, npos, pitch,
                                                          (int2)(x0 / 2u + 8u * j, key0), vt);
      const uint8 w = vload8(0, vt);
      ae[j] = dpas_f16(as_short8(convert_ushort8(w & 0xffffu)), pb, ae[j] * alpha);
      ao[j] = dpas_f16(as_short8(convert_ushort8(w >> 16)), pb, ao[j] * alpha);
    }
  }
  const uint t = t0 + lane;
  if (t >= nq) return;
  const float inv = 1.0f / lrow;
  __global uint *row = (__global uint *)(o + (ulong)t * VIT_D + h * VIT_HD);
  for (uint j = 0; j < VIT_HDP / 16; j++) {
    float e[8], d[8];
    vstore8(ae[j] * inv, 0, e);
    vstore8(ao[j] * inv, 0, d);
    for (uint m = 0; m < 8u; m++)
      if (16u * j + 2u * m < VIT_HD) row[8u * j + m] = (uint)f32_to_bf16(e[m]) | ((uint)f32_to_bf16(d[m]) << 16);
  }
}
#endif

#endif
