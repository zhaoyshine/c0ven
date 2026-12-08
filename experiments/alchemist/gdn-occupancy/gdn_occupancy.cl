// Experiment: hc_norm_next and gdn_recur split across work-groups without changing their reduction order.
#include "builtins.h"
#include "layout.h"
#include "math.h"
#include "a8.h"

#define OCC_PART 64
#define HC_SEG 2
#define GDN_PARTS 4
#define GDN_PER (Q_GDN_D / GDN_PARTS)

static inline float gdn_sum4(float x) {
  x += sub_group_shuffle_xor(x, 1);
  return x + sub_group_shuffle_xor(x, 2);
}

static inline void gdn_load(__global const float *col, uint p, float s[GDN_PER]) {
  for (uint m = 0; m < GDN_PER / 4; m++) {
    float4 v = vload4(m, col + GDN_PER * p);
    s[4 * m] = v.x, s[4 * m + 1] = v.y, s[4 * m + 2] = v.z, s[4 * m + 3] = v.w;
  }
}

static inline void gdn_store(__global float *col, uint p, const float s[GDN_PER]) {
  for (uint m = 0; m < GDN_PER / 4; m++)
    vstore4((float4)(s[4 * m], s[4 * m + 1], s[4 * m + 2], s[4 * m + 3]), m, col + GDN_PER * p);
}

static inline float gdn_step(float s[GDN_PER], uint p, __local const float *k, __local const float *q, float v,
                             float decay, float beta) {
  float sk = 0.0f;
  for (uint i = 0; i < GDN_PER; i++) sk += s[i] * decay * k[GDN_PER * p + i];
  sk = gdn_sum4(sk);
  float dj = beta * (v - sk);
  float out = 0.0f;
  for (uint i = 0; i < GDN_PER; i++) {
    s[i] = s[i] * decay + k[GDN_PER * p + i] * dj;
    out += s[i] * q[GDN_PER * p + i];
  }
  return gdn_sum4(out);
}

__kernel void hc_norm_next_seg(__global const float *R, __global const StepPlan *plan, __global float *ssp) {
  const uint s = get_group_id(0) / HC_SEG, part = get_group_id(0) % HC_SEG;
  const uint r = get_group_id(1), lid = get_local_id(0);
  if (r >= plan->nrows) return;
  const ulong base = (ulong)r * Q_HC_DIM + (ulong)s * Q_EMBD;
  const uint lane = part * (256 / HC_SEG) + lid;
  float ss = 0.0f;
  for (uint k = 0; k < Q_EMBD / 256; k++) {
    const float v = R[base + lane + 256 * k];
    ss += v * v;
  }
  ss = sg_sum(ss);
  if (sg_lane() == 0)
    ssp[((ulong)r * Q_HC + s) * OCC_PART + part * get_num_sub_groups() + sg_id()] = ss;
}

__kernel void hc_norm_next_merge(__global const float *R, __global const float *gamma,
                                 __global const StepPlan *plan, __global const float *ssp, __global float *out,
                                 __global ushort *outb) {
  __local float red[64];
  const uint s = get_group_id(0), r = get_group_id(1), lid = get_local_id(0);
  if (r >= plan->nrows) return;
  const uint nsg = get_num_sub_groups();
  if (lid < nsg) red[lid] = ssp[((ulong)r * Q_HC + s) * OCC_PART + lid];
  barrier(CLK_LOCAL_MEM_FENCE);
  float ss = 0.0f;
  for (uint i = 0; i < nsg; i++) ss += red[i];
  const ulong base = (ulong)r * Q_HC_DIM + (ulong)s * Q_EMBD;
  const float rs = rsqrt(ss / (float)Q_EMBD + Q_EPS);
  for (uint k = 0; k < Q_EMBD / 256; k++) {
    const uint i = lid + 256 * k;
    const float o = R[base + i] * rs * gamma[s * Q_EMBD + i];
    out[base + i] = o;
    outb[base + i] = f32_to_bf16(o);
  }
}

REQD_SG __kernel void gdn_recur_split(__global const float *u, uint nch, __global const float *ab,
                                      __global const float *A, __global const float *dt, __global float *gb,
                                      __global const float *z, __global float *S, ulong slot_stride,
                                      __global const float *norm, uint nkh, uint nvh,
                                      __global const StepPlan *plan, __global float *o, __global float *Sw,
                                      __global float *ssp) {
  __local float q[Q_GDN_D], k[Q_GDN_D];
  const uint lv = get_group_id(0) / 2, side = get_group_id(0) % 2;
  const uint lid = get_local_id(0), jl = lid / GDN_PARTS, p = lid % GDN_PARTS;
  const uint j = side * (Q_GDN_D / 2) + jl;
  const uint kh = lv % nkh;
  const bool window = plan->window != 0;
  const ulong col = ((ulong)lv * Q_GDN_D + j) * Q_GDN_D;
  const uint nr = plan->nrows, g = get_group_id(1);
  uint r0 = 0, r1 = nr;
  if (!window) {
    bool apart = true;
    for (uint a = 0; a < nr && apart; a++)
      for (uint b = a + 1; b < nr; b++) apart = apart && plan->rows[a].slot != plan->rows[b].slot;
    if (apart) r0 = g, r1 = min(g + 1, nr);
    else if (g > 0) return;
  } else if (plan->rows[nr - 1].slot != plan->rows[0].slot) {
    uint k = 0;
    for (r0 = 0; r0 < nr && k < g; r0++) k += r0 + 1 < nr && plan->rows[r0 + 1].slot != plan->rows[r0].slot;
    if (r0 >= nr) return;
    for (r1 = r0 + 1; r1 < nr && plan->rows[r1].slot == plan->rows[r0].slot;) r1++;
  } else if (g > 0) {
    return;
  }
  float st[GDN_PER];
  for (uint r = r0; r < r1; r++) {
    __global float *sr = S + plan->rows[r].slot * slot_stride + col;
    if (r == r0 || !window || plan->rows[r].slot != plan->rows[r - 1].slot) gdn_load(sr, p, st);
    __global const float *ur = u + (ulong)r * nch;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < Q_GDN_D) {
      q[lid] = ur[kh * Q_GDN_D + lid];
      k[lid] = ur[(nkh + kh) * Q_GDN_D + lid];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float v = ur[(2 * nkh + lv) * Q_GDN_D + j];
    __global const float *a = ab + (ulong)r * 2 * nvh;
    const float gg = A[lv] * softplus(a[lv] + dt[lv]), beta = sigmoid(a[nvh + lv]);
    if (side == 0 && lid == 0) {
      gb[(ulong)r * 2 * nvh + lv] = gg;
      gb[(ulong)r * 2 * nvh + nvh + lv] = beta;
    }
    float out = gdn_step(st, p, k, q, v, exp(gg), beta);
    if (!window) gdn_store(sr, p, st);
    out *= rsqrt((float)Q_GDN_D);
    const float ss = sg_sum(p == 0 ? out * out : 0.0f);
    if (sg_lane() == 0)
      ssp[((ulong)r * nvh + lv) * OCC_PART + side * get_num_sub_groups() + sg_id()] = ss;
    if (p == 0) o[((ulong)r * nvh + lv) * Q_GDN_D + j] = out;
  }
  if (window && g == 0) gdn_store(Sw + col, p, st);
}

REQD_SG __kernel void gdn_recur_finish(__global float *o, __global const float *ssp, __global const float *norm,
                                       __global const float *z, uint nvh, __global const StepPlan *plan,
                                       __global uchar *oa) {
  __local float red[64], os[Q_GDN_D];
  const uint lv = get_group_id(0), lid = get_local_id(0), j = lid / GDN_PARTS, p = lid % GDN_PARTS;
  const bool window = plan->window != 0;
  const uint nr = plan->nrows, g = get_group_id(1);
  uint r0 = 0, r1 = nr;
  if (!window) {
    bool apart = true;
    for (uint a = 0; a < nr && apart; a++)
      for (uint b = a + 1; b < nr; b++) apart = apart && plan->rows[a].slot != plan->rows[b].slot;
    if (apart) r0 = g, r1 = min(g + 1, nr);
    else if (g > 0) return;
  } else if (plan->rows[nr - 1].slot != plan->rows[0].slot) {
    uint k = 0;
    for (r0 = 0; r0 < nr && k < g; r0++) k += r0 + 1 < nr && plan->rows[r0 + 1].slot != plan->rows[r0].slot;
    if (r0 >= nr) return;
    for (r1 = r0 + 1; r1 < nr && plan->rows[r1].slot == plan->rows[r0].slot;) r1++;
  } else if (g > 0) {
    return;
  }
  const uint npart = get_num_sub_groups(), K = nvh * Q_GDN_D;
  for (uint r = r0; r < r1; r++) {
    if (lid < npart) red[lid] = ssp[((ulong)r * nvh + lv) * OCC_PART + lid];
    barrier(CLK_LOCAL_MEM_FENCE);
    float ss = 0.0f;
    for (uint i = 0; i < npart; i++) ss += red[i];
    barrier(CLK_LOCAL_MEM_FENCE);
    const ulong idx = ((ulong)r * nvh + lv) * Q_GDN_D + j;
    const float out = o[idx] * rsqrt(ss / (float)Q_GDN_D + Q_EPS) * norm[j] * sigmoid(z[idx]);
    if (p == 0) {
      o[idx] = out;
      os[j] = out;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint i = sg_id();
    if (i < Q_GDN_D / 32) a8_store(vload2(sg_lane(), os + 32 * i), oa + (ulong)r * (K + K / 8), K, lv * 4 + i);
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}
