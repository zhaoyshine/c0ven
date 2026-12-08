// Experiment: kernels/quant/matvec.cl's matvec and matvec_ks with an 8-lane sub-group (SG_SIZE 8, WG_SG 8).
#include "decode.h"

#ifndef LANES
#define LANES 16
#endif
#define WG_SG 8
#define RPS (SG_SIZE / LANES)          // rows per sub-group
#ifndef MAXT
#define MAXT 8
#endif

static inline float lanes_sum(float x) {
#if LANES == 16
  return sg_sum(x);
#else
  for (uint m = 1; m < LANES; m <<= 1) x += sg_xor(x, m);
  return x;
#endif
}

// Accumulates row r's dot products with ntok activations (a8, K values, act_stride bytes apart) into acc: the
// lane's units u0, u0 + du, ..., then the sum over the row's lanes.
static inline void row_dot(__global const uchar *W, ulong n, uint r, uint bpr, __global const uchar *act, uint K,
                           uint act_stride, uint ntok, uint u0, uint du, float acc[MAXT] GRID_PARAM) {
  uint units = K / 32;
  for (uint t = 0; t < MAXT; t++) acc[t] = 0.0f;
  for (uint u = u0; u < units; u += du) {
    uint w[8];
    float lo, hi, mn, mh;
    ulong k = (ulong)r * bpr + u / UNITS_PER_BLOCK;
    decode_unit(W, n, k, u % UNITS_PER_BLOCK, w, &lo, &hi, &mn, &mh GRID_ARG);
    for (uint t = 0; t < MAXT; t++) {
      if (t < ntok) {
        uint q[8];
        float da = load_act(act + t * act_stride, K, u, q);
        acc[t] += da * unit_dot(w, q, lo, hi, mn, mh);
      }
    }
  }
  for (uint t = 0; t < MAXT; t++) acc[t] = lanes_sum(acc[t]);
}

// y[t * y_stride + r] = W[r] . x_t for r < rows, t < *ntok_p <= MAXT: the step plan's rows, read at run time, so a
// list recorded for a width computes only the rows of the step it runs
// (docs/measurements/MEASUREMENTS.md#2026-11-11-products-read-the-steps-rows). The slice holds rows * bpr blocks.
REQD_SG __kernel void matvec(__global const uchar *W, uint rows, uint bpr, __global const uchar *act, uint K,
                             uint act_stride, __global const uint *ntok_p, __global float *y, uint y_stride,
                             __global const uchar *grids) {
  LOAD_GRID(grids)
  const uint ntok = *ntok_p;
  uint r = (get_group_id(0) * WG_SG + sg_id()) * RPS + sg_lane() / LANES;
  bool valid = r < rows;
  if (!valid) r = rows - 1;  // lanes stay in the sub-group's reductions
  float acc[MAXT];
  row_dot(W, (ulong)rows * bpr, r, bpr, act, K, act_stride, ntok, sg_lane() % LANES, LANES, acc GRID_ARG);
  if (valid && sg_lane() % LANES == 0)
    for (uint t = 0; t < ntok; t++) y[t * y_stride + r] = acc[t];
}

// matvec with K split over the work-group's ks sub-groups (ks <= 8): a slice of few rows has too few sub-groups
// otherwise to keep the card busy. A work-group takes RPS rows; its sub-group s takes units lane + LANES (s + ks i) of
// each. The sub-groups' sums meet in local memory and sub-group 0 adds them in order of s. Groups ceil(rows / RPS),
// 8 ks.
REQD_SG __kernel void matvec_ks(__global const uchar *W, uint rows, uint bpr, __global const uchar *act, uint K,
                                uint act_stride, __global const uint *ntok_p, __global float *y, uint y_stride,
                                __global const uchar *grids, uint ks) {
  __local float part[MAXT][8][SG_SIZE];
  LOAD_GRID(grids)
  const uint s = sg_id(), ntok = *ntok_p;
  uint r = get_group_id(0) * RPS + sg_lane() / LANES;
  bool valid = r < rows;
  if (!valid) r = rows - 1;
  float acc[MAXT];
  row_dot(W, (ulong)rows * bpr, r, bpr, act, K, act_stride, ntok, sg_lane() % LANES + LANES * s, LANES * ks,
          acc GRID_ARG);
  for (uint t = 0; t < ntok; t++) part[t][s][sg_lane()] = acc[t];
  barrier(CLK_LOCAL_MEM_FENCE);
  if (s != 0) return;
  for (uint t = 0; t < ntok; t++) {
    float v = 0.0f;
    for (uint j = 0; j < ks; j++) v += part[t][j][sg_lane()];
    if (valid && sg_lane() % LANES == 0) y[t * y_stride + r] = v;
  }
}

