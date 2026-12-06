// Split-KV attention partial reduction over (out[head_d], max, sum) records.
#ifndef KERNELS_SHARED_ATTN_MERGE_H
#define KERNELS_SHARED_ATTN_MERGE_H

#include "builtins.h"

// Combines ns splits laid out part_stride floats apart in pt: [0..head_d) weighted V, [head_d] max, [head_d+1] sum.
// Set has_sink to fold a per-head sink logit into the softmax denominator; set guard_empty when a split can hold -INF.
static inline float attn_merge_splits(__global const float *pt, uint ns, uint part_stride, uint head_d, uint d,
                                      float sink, bool has_sink, bool guard_empty) {
  float mx = has_sink ? sink : -INFINITY;
  for (uint s = 0; s < ns; s++) mx = fmax(mx, pt[s * part_stride + head_d]);
  float acc = 0.0f;
  float sum = has_sink ? exp(sink - mx) : 0.0f;
  for (uint s = 0; s < ns; s++) {
    const float ms = pt[s * part_stride + head_d];
    const float f = (guard_empty && ms == -INFINITY) ? 0.0f : exp(ms - mx);
    acc += f * pt[s * part_stride + d];
    sum += f * pt[s * part_stride + head_d + 1u];
  }
  return acc / sum;
}

#endif
