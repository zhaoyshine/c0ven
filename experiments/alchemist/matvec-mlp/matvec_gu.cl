// The shared expert's gate and up products in one launch, their weights in the runs layout and a8 activations
// (decode.h). Each product keeps kernels/quant/matvec.cl matvec_ks's lanes, per-lane unit order and sub-group
// reduction, so yg and yu match the two launches bit for bit.
#include "decode.h"

#ifndef LANES
#define LANES 8
#endif
#ifndef MAXT
#define MAXT 8
#endif
#define RPS (SG_SIZE / LANES)

static inline float lanes_sum(float x) {
#if LANES == 16
  return sg_sum(x);
#else
  for (uint m = 1; m < LANES; m <<= 1) x += sg_xor(x, m);
  return x;
#endif
}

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

REQD_SG __kernel void matvec_gu_ks(__global const uchar *Wg, __global const uchar *Wu, uint rows, uint bpr,
                                   __global const uchar *act, uint K, uint act_stride,
                                   __global const uint *ntok_p, __global float *yg, __global float *yu,
                                   uint y_stride, __global const uchar *grids, uint ks) {
  __local float partg[MAXT][8][SG_SIZE];
  __local float partu[MAXT][8][SG_SIZE];
  LOAD_GRID(grids)
  const uint s = sg_id(), ntok = *ntok_p;
  uint r = get_group_id(0) * RPS + sg_lane() / LANES;
  bool valid = r < rows;
  if (!valid) r = rows - 1;
  const uint lane = sg_lane() % LANES + LANES * s;
  float ag[MAXT], au[MAXT];
  row_dot(Wg, (ulong)rows * bpr, r, bpr, act, K, act_stride, ntok, lane, LANES * ks, ag GRID_ARG);
  row_dot(Wu, (ulong)rows * bpr, r, bpr, act, K, act_stride, ntok, lane, LANES * ks, au GRID_ARG);
  for (uint t = 0; t < ntok; t++) {
    partg[t][s][sg_lane()] = ag[t];
    partu[t][s][sg_lane()] = au[t];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (s != 0) return;
  for (uint t = 0; t < ntok; t++) {
    float vg = 0.0f, vu = 0.0f;
    for (uint j = 0; j < ks; j++) {
      vg += partg[t][j][sg_lane()];
      vu += partu[t][j][sg_lane()];
    }
    if (valid && sg_lane() % LANES == 0) {
      yg[t * y_stride + r] = vg;
      yu[t * y_stride + r] = vu;
    }
  }
}
