// The hyper-connection combine and the following block's norm as two launches, bit-exact with hc_combine_norm: the
// combine over more work-groups, then the norm in its 256-thread order.
#include "builtins.h"
#include "layout.h"
#include "math.h"

#define ROW_OR_RETURN(r) \
  if ((r) >= plan->nrows) return;

// y = the cards' partial sums added in card order, R_s += 2 sigma(inject_s / 4) y. Groups (Q_EMBD / 64, width), 64.
__kernel void hc_combine_pair(__global const float *P, uint ncards, uint width, __global const float *inject,
                              uint inj_stride, __global const StepPlan *plan, __global float *R) {
  uint i = get_global_id(0), r = get_group_id(1);
  ROW_OR_RETURN(r)
  float y = P[(ulong)r * Q_EMBD + i];
  if (ncards > 1) y = y + P[((ulong)width + r) * Q_EMBD + i];
  for (uint s = 0; s < Q_HC; s++)
    R[(ulong)r * Q_HC_DIM + s * Q_EMBD + i] += 2.0f * sigmoid(inject[r * inj_stride + s] * Q_HC_MEAN) * y;
}

// The block's RMS norm over R into out and outb, each thread's sum in hc_combine_norm's order. Groups (Q_HC, width),
// 256.
__kernel void hc_norm_next(__global const float *R, __global const float *gamma, __global const StepPlan *plan,
                           __global float *out, __global ushort *outb) {
  __local float red[64];
  const uint s = get_group_id(0), r = get_group_id(1), lid = get_local_id(0);
  ROW_OR_RETURN(r)
  const ulong base = (ulong)r * Q_HC_DIM + (ulong)s * Q_EMBD;
  float v[Q_EMBD / 256];
  float ss = 0.0f;
  for (uint k = 0; k < Q_EMBD / 256; k++) {
    v[k] = R[base + lid + 256 * k];
    ss += v[k] * v[k];
  }
  ss = wg_sum(ss, red);
  const float rs = rsqrt(ss / (float)Q_EMBD + Q_EPS);
  for (uint k = 0; k < Q_EMBD / 256; k++) {
    const uint i = lid + 256 * k;
    const float o = v[k] * rs * gamma[s * Q_EMBD + i];
    out[base + i] = o;
    outb[base + i] = f32_to_bf16(o);
  }
}
