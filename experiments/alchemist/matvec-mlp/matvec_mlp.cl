// Experimental dense quantised GEMV (matvec / matvec_ks): the production row_dot with prefetch, unroll, launch-shape,
// reordered-weight and fused gate+up variants. Every variant keeps the lane set, the per-lane unit order and the
// sub-group reduction of kernels/quant/matvec.cl, so its y must match the production kernel bit for bit.
#include "decode.h"

#ifndef LANES
#define LANES 16
#endif
#ifndef WG_SG
#define WG_SG 4
#endif
#ifndef MAXT
#define MAXT 8
#endif
#ifndef VARIANT
#define VARIANT 0
#endif
#ifndef ROW_WAVES
#define ROW_WAVES 1
#endif
#ifndef SG_ACTIVE
#define SG_ACTIVE WG_SG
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

static inline void unit_at(__global const uchar *W, ulong n, uint r, uint bpr, uint units, uint u, uint w[8],
                           float *lo, float *hi, float *mn, float *mh GRID_PARAM) {
  ulong k = (ulong)r * bpr + u / UNITS_PER_BLOCK;
  decode_unit(W, n, k, u % UNITS_PER_BLOCK, w, lo, hi, mn, mh GRID_ARG);
}

static inline void row_dot_plain(__global const uchar *W, ulong n, uint r, uint bpr, __global const uchar *act,
                                 uint K, uint act_stride, uint ntok, uint u0, uint du, float acc[MAXT]
                                 GRID_PARAM) {
  uint units = K / 32;
  for (uint t = 0; t < MAXT; t++) acc[t] = 0.0f;
  for (uint u = u0; u < units; u += du) {
    uint w[8];
    float lo, hi, mn, mh;
    unit_at(W, n, r, bpr, units, u, w, &lo, &hi, &mn, &mh GRID_ARG);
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

static inline void row_dot_pf1(__global const uchar *W, ulong n, uint r, uint bpr, __global const uchar *act,
                               uint K, uint act_stride, uint ntok, uint u0, uint du, float acc[MAXT]
                               GRID_PARAM) {
  uint units = K / 32;
  for (uint t = 0; t < MAXT; t++) acc[t] = 0.0f;
  uint wa[8], wb[8];
  float la, ha, ma, nha, lb, hb, mb, nhb;
  if (u0 < units) unit_at(W, n, r, bpr, units, u0, wa, &la, &ha, &ma, &nha GRID_ARG);
  for (uint u = u0; u < units; u += 2 * du) {
    uint u1 = u + du;
    if (u1 < units) unit_at(W, n, r, bpr, units, u1, wb, &lb, &hb, &mb, &nhb GRID_ARG);
    for (uint t = 0; t < MAXT; t++) {
      if (t < ntok) {
        uint q[8];
        float da = load_act(act + t * act_stride, K, u, q);
        acc[t] += da * unit_dot(wa, q, la, ha, ma, nha);
      }
    }
    if (u1 >= units) break;
    uint u2 = u + 2 * du;
    if (u2 < units) unit_at(W, n, r, bpr, units, u2, wa, &la, &ha, &ma, &nha GRID_ARG);
    for (uint t = 0; t < MAXT; t++) {
      if (t < ntok) {
        uint q[8];
        float da = load_act(act + t * act_stride, K, u1, q);
        acc[t] += da * unit_dot(wb, q, lb, hb, mb, nhb);
      }
    }
  }
  for (uint t = 0; t < MAXT; t++) acc[t] = lanes_sum(acc[t]);
}

static inline void row_dot_pf2(__global const uchar *W, ulong n, uint r, uint bpr, __global const uchar *act,
                               uint K, uint act_stride, uint ntok, uint u0, uint du, float acc[MAXT]
                               GRID_PARAM) {
  uint units = K / 32;
  for (uint t = 0; t < MAXT; t++) acc[t] = 0.0f;
  uint wa[8], wb[8], wc[8];
  float la, ha, ma, nha, lb, hb, mb, nhb, lc, hc, mc, nhc;
  if (u0 < units) unit_at(W, n, r, bpr, units, u0, wa, &la, &ha, &ma, &nha GRID_ARG);
  if (u0 + du < units) unit_at(W, n, r, bpr, units, u0 + du, wb, &lb, &hb, &mb, &nhb GRID_ARG);
  for (uint u = u0; u < units; u += 3 * du) {
    uint u2 = u + 2 * du;
    if (u2 < units) unit_at(W, n, r, bpr, units, u2, wc, &lc, &hc, &mc, &nhc GRID_ARG);
    for (uint t = 0; t < MAXT; t++) {
      if (t < ntok) {
        uint q[8];
        float da = load_act(act + t * act_stride, K, u, q);
        acc[t] += da * unit_dot(wa, q, la, ha, ma, nha);
      }
    }
    uint u1 = u + du;
    if (u1 >= units) break;
    uint u3 = u + 3 * du;
    if (u3 < units) unit_at(W, n, r, bpr, units, u3, wa, &la, &ha, &ma, &nha GRID_ARG);
    for (uint t = 0; t < MAXT; t++) {
      if (t < ntok) {
        uint q[8];
        float da = load_act(act + t * act_stride, K, u1, q);
        acc[t] += da * unit_dot(wb, q, lb, hb, mb, nhb);
      }
    }
    if (u2 >= units) break;
    uint u4 = u + 4 * du;
    if (u4 < units) unit_at(W, n, r, bpr, units, u4, wb, &lb, &hb, &mb, &nhb GRID_ARG);
    for (uint t = 0; t < MAXT; t++) {
      if (t < ntok) {
        uint q[8];
        float da = load_act(act + t * act_stride, K, u2, q);
        acc[t] += da * unit_dot(wc, q, lc, hc, mc, nhc);
      }
    }
  }
  for (uint t = 0; t < MAXT; t++) acc[t] = lanes_sum(acc[t]);
}

static inline void row_dot_unroll2(__global const uchar *W, ulong n, uint r, uint bpr, __global const uchar *act,
                                   uint K, uint act_stride, uint ntok, uint u0, uint du, float acc[MAXT]
                                   GRID_PARAM) {
  uint units = K / 32;
  for (uint t = 0; t < MAXT; t++) acc[t] = 0.0f;
  for (uint u = u0; u < units; u += 2 * du) {
    uint u1 = u + du;
    uint wa[8], wb[8];
    float la, ha, ma, nha, lb, hb, mb, nhb;
    unit_at(W, n, r, bpr, units, u, wa, &la, &ha, &ma, &nha GRID_ARG);
    if (u1 < units) unit_at(W, n, r, bpr, units, u1, wb, &lb, &hb, &mb, &nhb GRID_ARG);
    for (uint t = 0; t < MAXT; t++) {
      if (t < ntok) {
        uint q[8];
        float da = load_act(act + t * act_stride, K, u, q);
        acc[t] += da * unit_dot(wa, q, la, ha, ma, nha);
      }
    }
    if (u1 >= units) break;
    for (uint t = 0; t < MAXT; t++) {
      if (t < ntok) {
        uint q[8];
        float da = load_act(act + t * act_stride, K, u1, q);
        acc[t] += da * unit_dot(wb, q, lb, hb, mb, nhb);
      }
    }
  }
  for (uint t = 0; t < MAXT; t++) acc[t] = lanes_sum(acc[t]);
}

// The reordered buffer: for each row, one record per unit, then the rows' block metadata (d, and dmin for Q4_K/Q5_K).
// A record holds the unit's bytes, its scale and, for Q4_K/Q5_K, its min, so a lane reads them contiguously.
#if QTYPE == QT_Q4_K
#define SOA_RB 20
#define SOA_META 4
#elif QTYPE == QT_Q5_K
#define SOA_RB 24
#define SOA_META 4
#elif QTYPE == QT_Q6_K
#define SOA_RB 36
#define SOA_META 2
#elif QTYPE == QT_IQ4_XS
#define SOA_RB 20
#define SOA_META 2
#elif QTYPE == QT_IQ4_NL
#define SOA_RB 16
#define SOA_META 2
#elif QTYPE == QT_Q8_0
#define SOA_RB 32
#define SOA_META 2
#endif
#define SOA_UPB (QK / 32)

static inline void decode_soa(__global const uchar *W, ulong meta_off, uint r, uint bpr, uint units, uint u,
                              uint w[8], float *lo, float *hi, float *mn, float *mh GRID_PARAM) {
  __global const uchar *rec = W + ((ulong)r * units + u) * SOA_RB;
  __global const uchar *meta = W + meta_off + ((ulong)r * bpr + u / SOA_UPB) * SOA_META;
  *mn = 0.0f;
#if QTYPE == QT_Q4_K || QTYPE == QT_Q5_K
  for (uint i = 0; i < 8; i++) {
    uint p0 = rec[2 * i], p1 = rec[2 * i + 1];
    w[i] = (p0 & 0x0fu) | ((p0 >> 4) << 8) | ((p1 & 0x0fu) << 16) | ((p1 >> 4) << 24);
  }
#if QTYPE == QT_Q5_K
  uint mask = *(__global const uint *)(rec + 16);
  for (uint i = 0; i < 8; i++) {
    uint bits = (mask >> (4 * i)) & 0x0fu;
    w[i] |= ((bits & 1u) << 4) | ((bits & 2u) << 11) | ((bits & 4u) << 18) | ((bits & 8u) << 25);
  }
  uint scale = rec[20], minv = rec[21];
#else
  uint scale = rec[16], minv = rec[17];
#endif
  float d = ld_half(meta), dmin = ld_half(meta + 2);
  *lo = *hi = d * (float)scale;
  *mn = dmin * (float)minv;
#elif QTYPE == QT_Q6_K
  for (uint i = 0; i < 8; i++) w[i] = sub_bytes(*(__global const uint *)(rec + 4 * i), 0x20202020u);
  float d = ld_half(meta);
  *lo = d * (float)(char)rec[32];
  *hi = d * (float)(char)rec[33];
#elif QTYPE == QT_IQ4_XS
  iq4_unpack(rec, w, grid);
  float d = ld_half(meta);
  *lo = *hi = d * (float)((int)rec[16] - 32);
#elif QTYPE == QT_IQ4_NL
  iq4_unpack(rec, w, grid);
  *lo = *hi = ld_half(meta);
#elif QTYPE == QT_Q8_0
  for (uint i = 0; i < 8; i++) w[i] = *(__global const uint *)(rec + 4 * i);
  *lo = *hi = ld_half(meta);
#endif
  *mh = *mn;
}

static inline void row_dot_soa(__global const uchar *W, ulong meta_off, uint r, uint bpr, __global const uchar *act,
                               uint K, uint act_stride, uint ntok, uint u0, uint du, float acc[MAXT]
                               GRID_PARAM) {
  uint units = K / 32;
  for (uint t = 0; t < MAXT; t++) acc[t] = 0.0f;
  for (uint u = u0; u < units; u += du) {
    uint w[8];
    float lo, hi, mn, mh;
    decode_soa(W, meta_off, r, bpr, units, u, w, &lo, &hi, &mn, &mh GRID_ARG);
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

static inline void row_dot_variant(__global const uchar *W, ulong n, uint r, uint bpr, __global const uchar *act,
                                   uint K, uint act_stride, uint ntok, uint u0, uint du, float acc[MAXT]
                                   GRID_PARAM) {
#if VARIANT == 1
  row_dot_pf1(W, n, r, bpr, act, K, act_stride, ntok, u0, du, acc GRID_ARG);
#elif VARIANT == 2
  row_dot_pf2(W, n, r, bpr, act, K, act_stride, ntok, u0, du, acc GRID_ARG);
#elif VARIANT == 3
  row_dot_unroll2(W, n, r, bpr, act, K, act_stride, ntok, u0, du, acc GRID_ARG);
#else
  row_dot_plain(W, n, r, bpr, act, K, act_stride, ntok, u0, du, acc GRID_ARG);
#endif
}

#if VARIANT <= 4
REQD_SG __kernel void matvec(__global const uchar *W, uint rows, uint bpr, __global const uchar *act, uint K,
                             uint act_stride, __global const uint *ntok_p, __global float *y, uint y_stride,
                             __global const uchar *grids) {
  LOAD_GRID(grids)
  const uint ntok = *ntok_p;
#if VARIANT == 4
  if (sg_id() >= SG_ACTIVE) return;
  for (uint wave = 0; wave < ROW_WAVES; wave++) {
    uint r = (get_group_id(0) * (SG_ACTIVE * ROW_WAVES) + wave * SG_ACTIVE + sg_id()) * RPS + sg_lane() / LANES;
    bool valid = r < rows;
    if (!valid) r = rows - 1;
    float acc[MAXT];
    row_dot_variant(W, (ulong)rows * bpr, r, bpr, act, K, act_stride, ntok, sg_lane() % LANES, LANES, acc GRID_ARG);
    if (valid && sg_lane() % LANES == 0)
      for (uint t = 0; t < ntok; t++) y[t * y_stride + r] = acc[t];
  }
#else
  uint r = (get_group_id(0) * WG_SG + sg_id()) * RPS + sg_lane() / LANES;
  bool valid = r < rows;
  if (!valid) r = rows - 1;
  float acc[MAXT];
  row_dot_variant(W, (ulong)rows * bpr, r, bpr, act, K, act_stride, ntok, sg_lane() % LANES, LANES, acc GRID_ARG);
  if (valid && sg_lane() % LANES == 0)
    for (uint t = 0; t < ntok; t++) y[t * y_stride + r] = acc[t];
#endif
}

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
  row_dot_variant(W, (ulong)rows * bpr, r, bpr, act, K, act_stride, ntok, sg_lane() % LANES + LANES * s, LANES * ks,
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
#endif

#if VARIANT == 5
REQD_SG __kernel void matvec_soa(__global const uchar *W, uint rows, uint bpr, __global const uchar *act, uint K,
                                 uint act_stride, __global const uint *ntok_p, __global float *y, uint y_stride,
                                 __global const uchar *grids) {
  LOAD_GRID(grids)
  const uint ntok = *ntok_p;
  uint r = (get_group_id(0) * WG_SG + sg_id()) * RPS + sg_lane() / LANES;
  bool valid = r < rows;
  if (!valid) r = rows - 1;
  ulong meta_off = (ulong)rows * (K / 32) * SOA_RB;
  float acc[MAXT];
  row_dot_soa(W, meta_off, r, bpr, act, K, act_stride, ntok, sg_lane() % LANES, LANES, acc GRID_ARG);
  if (valid && sg_lane() % LANES == 0)
    for (uint t = 0; t < ntok; t++) y[t * y_stride + r] = acc[t];
}

REQD_SG __kernel void matvec_ks_soa(__global const uchar *W, uint rows, uint bpr, __global const uchar *act, uint K,
                                    uint act_stride, __global const uint *ntok_p, __global float *y, uint y_stride,
                                    __global const uchar *grids, uint ks) {
  __local float part[MAXT][8][SG_SIZE];
  LOAD_GRID(grids)
  const uint s = sg_id(), ntok = *ntok_p;
  uint r = get_group_id(0) * RPS + sg_lane() / LANES;
  bool valid = r < rows;
  if (!valid) r = rows - 1;
  ulong meta_off = (ulong)rows * (K / 32) * SOA_RB;
  float acc[MAXT];
  row_dot_soa(W, meta_off, r, bpr, act, K, act_stride, ntok, sg_lane() % LANES + LANES * s, LANES * ks, acc GRID_ARG);
  for (uint t = 0; t < ntok; t++) part[t][s][sg_lane()] = acc[t];
  barrier(CLK_LOCAL_MEM_FENCE);
  if (s != 0) return;
  for (uint t = 0; t < ntok; t++) {
    float v = 0.0f;
    for (uint j = 0; j < ks; j++) v += part[t][j][sg_lane()];
    if (valid && sg_lane() % LANES == 0) y[t * y_stride + r] = v;
  }
}
#endif

#if VARIANT == 6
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
  row_dot_plain(Wg, (ulong)rows * bpr, r, bpr, act, K, act_stride, ntok, lane, LANES * ks, ag GRID_ARG);
  row_dot_plain(Wu, (ulong)rows * bpr, r, bpr, act, K, act_stride, ntok, lane, LANES * ks, au GRID_ARG);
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
#endif
