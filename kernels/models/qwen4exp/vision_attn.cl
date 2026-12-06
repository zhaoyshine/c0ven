// Vision attention kernel (docs/spec/MODEL_VISION.md, section 3.2) for Xe2 16-lane XMX units.
#include "builtins.h"
#include "vision_sizes.h"

#define VIT_ATTN
#define VIT_D V_D
#define VIT_H V_H
#define VIT_HD V_HD
#define VIT_HDP V_HDP
#include "vit.h"

// o = softmax(scale q k^T) v per head: nq query rows, all npos keys, no mask (kernels/shared/vit.h). Groups
// (V_H, ceil(nq / 16)), 16; 256 registers.
REQD_SG __kernel void v_attn(__global const half *q, uint nq, __global const half *k, __global const half *v,
                             uint npos, float scale, __global ushort *o) {
  vit_attn_xmx(q, nq, k, v, npos, scale, o);
}
