// matvec_bf16 with one 16-lane sub-group a work-group: the same per-row dot and lane sum as common.cl's kernel, and
// four times the groups for the rows it covers. Groups ceil(rows / (SG_SIZE / lpr)), 16.
#include "builtins.h"
#include "math.h"
#include "step.h"
#include "swiglu.h"

#define BF_MAXT STEP_ROWS

REQD_SG __kernel void matvec_bf16_rows(__global const ushort *W, uint rows, uint K, __global const float *x,
                                       uint x_stride, uint ntok, __global float *y, uint y_stride, uint mode,
                                       float scale, uint lpr) {
  const uint lane = sg_lane(), sub = lane % lpr;
  uint r = get_group_id(0) * (SG_SIZE / lpr) + lane / lpr;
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
