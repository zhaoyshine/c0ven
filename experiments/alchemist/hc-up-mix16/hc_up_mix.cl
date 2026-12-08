// hc_up_mix_xmx at 16 values a work-group: half the threads a group, twice the groups, the same per-value DPAS and
// stream sums. The a8 form of x comes from quantize_a8, there being no fused xa store at half a 32-value unit.
#include "builtins.h"
#include "layout.h"
#include "math.h"
#include "xmx.h"

REQD_XMX_SG __kernel void hc_up_mix_xmx16(__global const ushort *W, __global const ushort *lrb,
                                          __global const float *n, __global const StepPlan *plan, __global float *x,
                                          __global ushort *xb) {
  const uint lane = sg_lane(), n0 = (get_group_id(0) * get_num_sub_groups() + sg_id()) * XMX_LANES,
             ntok = plan->nrows;
  const uint tiles = (ntok + 7) / 8;
  float8 acc[STEP_ROWS / 8];
  __attribute__((opencl_unroll_hint)) for (uint t = 0; t < STEP_ROWS / 8; t++) acc[t] = (float8)0.0f;
  for (uint k = 0; k < Q_HC_LR; k += 16) {
    const int8 b = xmx_load_b(W, Q_HC_LR, Q_HC_DIM, Q_HC_LR, k, n0);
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
      }
    }
  }
}
