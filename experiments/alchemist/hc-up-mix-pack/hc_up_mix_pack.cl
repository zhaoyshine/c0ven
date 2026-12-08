// hc_up_mix_xmx reading W packed [N/8][K/16][8][16], so the 8 lanes' 32 B are one 256 B run.
#include "builtins.h"
#include "layout.h"
#include "math.h"
#include "xmx.h"

// Reads 8 columns of packed B: rows n0..n0+7 at columns k0..k0+15.
static inline int8 up_mix_load_b(__global const ushort *W, uint K, uint N, uint k0, uint n0) {
  if (n0 + sg_lane() >= N) return (int8)0;
  const ulong tile = n0 / XMX_LANES;
  return as_int8(vload8(0, (__global const int *)(W + (tile * (K / 16) + k0 / 16) * (XMX_LANES * 16) +
                                                  (ulong)sg_lane() * 16)));
}

#define UPM_SGS (128 / XMX_LANES)
REQD_XMX_SG __kernel void hc_up_mix_xmx_pack(__global const ushort *W, __global const ushort *lrb,
                                             __global const float *n, __global const StepPlan *plan,
                                             __global float *x, __global uchar *xa, __global ushort *xb) {
  __local float xs[STEP_ROWS][32];
  const uint lane = sg_lane(), n0 = (get_group_id(0) * UPM_SGS + sg_id()) * XMX_LANES, ntok = plan->nrows;
  const uint tiles = (ntok + 7) / 8;
  float8 acc[STEP_ROWS / 8];
  __attribute__((opencl_unroll_hint)) for (uint t = 0; t < STEP_ROWS / 8; t++) acc[t] = (float8)0.0f;
  for (uint k = 0; k < Q_HC_LR; k += 16) {
    const int8 b = up_mix_load_b(W, Q_HC_LR, Q_HC_DIM, k, n0);
    __attribute__((opencl_unroll_hint)) for (uint t = 0; t < STEP_ROWS / 8; t++) {
      if (t < tiles) {
        const xmx_a_t a = xmx_load_a8(lrb, Q_HC_LR, ntok, k, 8 * t);
        acc[t] = xmx_dpas_bf16(a, b, acc[t]);
      }
    }
  }
  // Lane l holds a_s[i] for s = l % 4, i = n0 / 4 + l / 4.
  const uint s = lane % Q_HC, i = n0 / Q_HC + lane / Q_HC;
  __attribute__((opencl_unroll_hint)) for (uint t = 0; t < STEP_ROWS / 8; t++) {
    if (t >= tiles) break;
    float r[8];
    vstore8(acc[t], 0, r);
    for (uint j = 0; j < 8; j++) {
      const uint m = 8 * t + j;
      if (m >= ntok) break;
      float term = n[(ulong)m * Q_HC_DIM + s * Q_EMBD + i] * sigmoid(r[j]);
      float mix = 0.0f;
      for (uint q = 0; q < Q_HC; q++) mix += sub_group_shuffle(term, (lane & ~3u) + q);
      if (s == 0) {
        x[(ulong)m * Q_EMBD + i] = mix * Q_HC_MEAN;
        xb[(ulong)m * Q_EMBD + i] = f32_to_bf16(mix * Q_HC_MEAN);
        xs[m][i % 32] = mix * Q_HC_MEAN;
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint m = sg_id(); m < ntok; m += UPM_SGS)
    xmx_a8_store(xs[m], xa + (ulong)m * (Q_EMBD + Q_EMBD / 8), Q_EMBD, get_group_id(0));
}
