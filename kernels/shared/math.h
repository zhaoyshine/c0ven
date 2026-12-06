// Scalar activations and work-group reductions shared across model kernels.
#ifndef KERNELS_SHARED_MATH_H
#define KERNELS_SHARED_MATH_H

#include "builtins.h"

static inline float silu(float x) { return x / (1.0f + exp(-x)); }
static inline float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
static inline float softplus(float x) { return x > 20.0f ? x : log(1.0f + exp(x)); }

// Sum over the work-group (at most 1024 work-items, sub-groups of 16). red holds 64 floats.
// Sub-group posts are summed in index order so every work-item gets the same bits.
static inline float wg_sum(float v, __local float *red) {
  v = sg_sum(v);
  const uint nsg = get_num_sub_groups();
  if (sg_lane() == 0) red[sg_id()] = v;
  barrier(CLK_LOCAL_MEM_FENCE);
  float t = 0.0f;
  for (uint i = 0; i < nsg; i++) t += red[i];
  barrier(CLK_LOCAL_MEM_FENCE);
  return t;
}

// Maximum over the work-group. red holds 64 floats.
static inline float wg_max(float v, __local float *red) {
  v = sg_max(v);
  const uint nsg = get_num_sub_groups();
  if (sg_lane() == 0) red[sg_id()] = v;
  barrier(CLK_LOCAL_MEM_FENCE);
  float t = -INFINITY;
  for (uint i = 0; i < nsg; i++) t = fmax(t, red[i]);
  barrier(CLK_LOCAL_MEM_FENCE);
  return t;
}

// Total of nsg sub-group posts already written into red before a barrier, summed across lanes in fixed order.
static inline float posted_sum(__local const float *red, uint nsg) {
  const uint sgs = get_sub_group_size();
  float t = 0.0f;
  for (uint i = sg_lane(); i < nsg; i += sgs) t += red[i];
  return sg_sum(t);
}

#endif
