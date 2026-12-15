// Chunked FP16 XMX WY-transform Gated DeltaNet prompt kernels for qwen4exp on Xe2.
// Passes per layer on Xe2:
//   0. p_gdn_conv_norm_f16: causal conv1d + SiLU + per-head Q/K L2 norm -> fp16 u16.
//   1. p_gdn_wy_prep:       chunk decays (gam_in, gam_ex), transposed K^T, T_inv (in FP32), fp16 W, U.
//   2. p_gdn_state_recur:   sequential chunk recurrence S = dec * S + K^T @ (gam_ex * Delta) and O_inter = gam_in * (Q @ S).
//   3. p_gdn_intra_out:     parallel intra-chunk M_qk = tril(dec * Q @ K^T), final raw = (O_inter + M_qk @ Delta) / sqrt(128),
//                           and fused RMSNorm * ssm_norm * sigmoid(z16) -> fp16 o16.
#include "builtins.h"
#include "layout.h"
#include "math.h"
#include "plan.h"

#define GDN_CHUNK 64

#ifndef ENGINE_HPG

#include "qwen-family/gdn_wy.h"

static inline float fast_silu(float x) { return x * native_recip(1.0f + exp(-x)); }

static inline float f8_get(float8 v, uint m) {
  switch (m) {
    case 0: return v.s0;
    case 1: return v.s1;
    case 2: return v.s2;
    case 3: return v.s3;
    case 4: return v.s4;
    case 5: return v.s5;
    case 6: return v.s6;
    default: return v.s7;
  }
}

// Grid: (2 * nkh + nvh, ceil(T / 64), runs), local: 64 (2 channels/lane = Q_GDN_D channels per head).
// Sliding-window causal conv1d + SiLU + per-head Q/K L2 norm -> fp16 u16.
REQD_SG __kernel void p_gdn_conv_norm_f16(__global const float *m, __global const float *w,
                                          __global const float *state, ulong slot_stride, uint nkh, uint nvh,
                                          __global const PromptPlan *runs, __global half *u16) {
  __global const PromptPlan *run = runs + get_group_id(2);
  const uint chunk0 = get_group_id(1) * GDN_CHUNK;
  if (chunk0 >= run->n) return;
  const uint len = min((uint)GDN_CHUNK, run->n - chunk0);
  const uint nch = (2 * nkh + nvh) * Q_GDN_D;
  const uint h = get_group_id(0), ch0 = h * Q_GDN_D + get_local_id(0) * 2;
  __global const float *mr = m + (ulong)run->row0 * nch + ch0;
  __global half *ur = u16 + (ulong)(run->row0 + chunk0) * nch + ch0;
  __global const float *st = state + run->slot * slot_stride + ch0;
  const float4 w0 = vload4(0, w + ch0 * Q_GDN_CONV);
  const float4 w1 = vload4(0, w + (ch0 + 1) * Q_GDN_CONV);

  #define LOAD_CONV_ROW(t_row)                                                                           \
    (((int)(t_row) >= 0)                                                                                 \
         ? vload2(0, mr + (ulong)(t_row) * nch)                                                          \
         : vload2(0, st + (ulong)((run->pos0 + (uint)((int)Q_GDN_HIST + (int)(t_row))) % Q_GDN_HIST) * nch))

  float2 m0 = LOAD_CONV_ROW((int)chunk0 - 3);
  float2 m1 = LOAD_CONV_ROW((int)chunk0 - 2);
  float2 m2 = LOAD_CONV_ROW((int)chunk0 - 1);
  #undef LOAD_CONV_ROW

  __local float4 red[2][4];
  const uint sg = sg_id(), lane = sg_lane();
  #define CONV_ACC(a, b, c, d)                                                              \
    ((float2)(w0.x * (a).x + w0.y * (b).x + w0.z * (c).x + w0.w * (d).x,                    \
              w1.x * (a).y + w1.y * (b).y + w1.z * (c).y + w1.w * (d).y))

  for (uint lt = 0; lt < len; lt += 4) {
    const float2 r0 = vload2(0, mr + (ulong)(chunk0 + lt) * nch);
    const float2 r1 = (lt + 1 < len) ? vload2(0, mr + (ulong)(chunk0 + lt + 1) * nch) : (float2)(0.0f);
    const float2 r2 = (lt + 2 < len) ? vload2(0, mr + (ulong)(chunk0 + lt + 2) * nch) : (float2)(0.0f);
    const float2 r3 = (lt + 3 < len) ? vload2(0, mr + (ulong)(chunk0 + lt + 3) * nch) : (float2)(0.0f);
    const float2 acc0 = CONV_ACC(m0, m1, m2, r0);
    const float2 acc1 = CONV_ACC(m1, m2, r0, r1);
    const float2 acc2 = CONV_ACC(m2, r0, r1, r2);
    const float2 acc3 = CONV_ACC(r0, r1, r2, r3);
    float2 v0 = (float2)(fast_silu(acc0.x), fast_silu(acc0.y));
    float2 v1 = (float2)(fast_silu(acc1.x), fast_silu(acc1.y));
    float2 v2 = (float2)(fast_silu(acc2.x), fast_silu(acc2.y));
    float2 v3 = (float2)(fast_silu(acc3.x), fast_silu(acc3.y));
    if (h < 2 * nkh) {
      const float4 s_sg = (float4)(
          sg_sum(v0.x * v0.x + v0.y * v0.y), sg_sum(v1.x * v1.x + v1.y * v1.y),
          sg_sum(v2.x * v2.x + v2.y * v2.y), sg_sum(v3.x * v3.x + v3.y * v3.y));
      const uint buf = (lt >> 2) & 1;
      if (lane == 0) red[buf][sg] = s_sg;
      barrier(CLK_LOCAL_MEM_FENCE);
      const float4 tot = (red[buf][0] + red[buf][1]) + (red[buf][2] + red[buf][3]);
      v0 *= rsqrt(tot.x + Q_EPS);
      v1 *= rsqrt(tot.y + Q_EPS);
      v2 *= rsqrt(tot.z + Q_EPS);
      v3 *= rsqrt(tot.w + Q_EPS);
    }
    vstore_half2(v0, 0, ur + (ulong)(lt + 0) * nch);
    if (lt + 1 < len) vstore_half2(v1, 0, ur + (ulong)(lt + 1) * nch);
    if (lt + 2 < len) vstore_half2(v2, 0, ur + (ulong)(lt + 2) * nch);
    if (lt + 3 < len) vstore_half2(v3, 0, ur + (ulong)(lt + 3) * nch);
    m0 = r1;
    m1 = r2;
    m2 = r3;
  }
  #undef CONV_ACC
}

// Grid: (nvh, ceil(T / 64), runs), local: 128 (8 sub-groups x 16 lanes).
REQD_SG __kernel void p_gdn_wy_prep(__global const half *u16, uint nch, __global const float *gb, uint nkh, uint nvh,
                                    __global const PromptPlan *runs, __global half *wu16, ulong wu_stride,
                                    __global half *kt16, __global float *gam, uint max_chunks) {
  __global const PromptPlan *run = runs + get_group_id(2);
  const uint chunk0 = get_group_id(1) * GDN_CHUNK;
  if (chunk0 >= run->n) return;
  const uint len = min((uint)GDN_CHUNK, run->n - chunk0);
  const uint first = run->row0 + chunk0;
  const uint h = get_group_id(0), kh = h % nkh;
  const uint lid = get_local_id(0), sg = sg_id(), lane = sg_lane();

  __local float lL[GDN_CHUNK][GDN_CHUNK + 1];  // decays -> L -> T_inv (FP32)
  __local float lTmp[32][33];                  // off-diagonal inversion scratch
  __local float exp_g[GDN_CHUNK], gam_in[GDN_CHUNK], bval[GDN_CHUNK];
  __local ushort lKt[8][16][17];               // per-subgroup 16x16 K^T transpose scratch

  if (lid < GDN_CHUNK) {
    if (lid < len) {
      exp_g[lid] = exp(gb[(ulong)(first + lid) * 2 * nvh + h]);
      bval[lid] = gb[(ulong)(first + lid) * 2 * nvh + nvh + h];
    } else {
      exp_g[lid] = 1.0f;
      bval[lid] = 0.0f;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (lid < GDN_CHUNK) {
    const uint i = lid;
    float p = 1.0f;
    for (int j = (int)i - 1; j >= 0; j--) {
      p *= exp_g[j + 1];
      lL[i][j] = (i < len) ? p : 0.0f;
    }
    lL[i][i] = 1.0f;
    for (uint j = i + 1; j < GDN_CHUNK; j++) lL[i][j] = 0.0f;
    gam_in[i] = (i < len) ? (p * exp_g[0]) : 0.0f;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  uint chunk_off = 0;
  for (uint r = 0; r < get_group_id(2); r++) chunk_off += (runs[r].n + GDN_CHUNK - 1) / GDN_CHUNK;
  const uint chunk_idx = chunk_off + get_group_id(1);
  // Row len - 1 of lL holds prod_{k=lid+1}^{len-1} exp_g[k] before step 1 overwrites lL.
  if (lid < GDN_CHUNK) {
    __global float *g_dst = gam + ((ulong)h * max_chunks + chunk_idx) * (2 * GDN_CHUNK);
    g_dst[lid] = gam_in[lid];
    g_dst[GDN_CHUNK + lid] = (lid < len) ? lL[len - 1][lid] : 0.0f;
  }

  const uint t0 = sg * 8;
  const uint pitch_u = nch * 2, w_d = Q_GDN_D * 2, kt_p = GDN_CHUNK * 2;
  __global const half *k_base = u16 + (ulong)first * nch + (nkh + kh) * Q_GDN_D;

  // Emit chunk-local fp16 K^T[Q_GDN_D][64] once per key head via per-subgroup 16x16 transpose.
  if (h < nkh) {
    __global half *kt_base = kt16 + ((ulong)kh * max_chunks + chunk_idx) * Q_GDN_D * GDN_CHUNK;
    const uint dd = sg * 16;
    for (uint tb = 0; tb < GDN_CHUNK; tb += 16) {
      const ushort8 kr0 = as_ushort8(sg_load_16b_8x16(k_base, w_d, len, pitch_u, (int)dd, (int)tb));
      const ushort8 kr1 = as_ushort8(sg_load_16b_8x16(k_base, w_d, len, pitch_u, (int)dd, (int)(tb + 8)));
      lKt[sg][lane][0] = kr0.s0; lKt[sg][lane][1] = kr0.s1; lKt[sg][lane][2] = kr0.s2; lKt[sg][lane][3] = kr0.s3;
      lKt[sg][lane][4] = kr0.s4; lKt[sg][lane][5] = kr0.s5; lKt[sg][lane][6] = kr0.s6; lKt[sg][lane][7] = kr0.s7;
      lKt[sg][lane][8] = kr1.s0; lKt[sg][lane][9] = kr1.s1; lKt[sg][lane][10] = kr1.s2; lKt[sg][lane][11] = kr1.s3;
      lKt[sg][lane][12] = kr1.s4; lKt[sg][lane][13] = kr1.s5; lKt[sg][lane][14] = kr1.s6; lKt[sg][lane][15] = kr1.s7;
      sub_group_barrier(CLK_LOCAL_MEM_FENCE);
      ushort out0[8] = {lKt[sg][0][lane], lKt[sg][1][lane], lKt[sg][2][lane], lKt[sg][3][lane],
                        lKt[sg][4][lane], lKt[sg][5][lane], lKt[sg][6][lane], lKt[sg][7][lane]};
      ushort out1[8] = {lKt[sg][8][lane], lKt[sg][9][lane], lKt[sg][10][lane], lKt[sg][11][lane],
                        lKt[sg][12][lane], lKt[sg][13][lane], lKt[sg][14][lane], lKt[sg][15][lane]};
      // Finish transposed reads before the next tile reuses lKt.
      sub_group_barrier(CLK_LOCAL_MEM_FENCE);
      sg_store_rows8((__global ushort *)kt_base, kt_p, Q_GDN_D, kt_p, tb, dd + 0, out0);
      sg_store_rows8((__global ushort *)kt_base, kt_p, Q_GDN_D, kt_p, tb, dd + 8, out1);
    }
  }

  // 1. M_kk = tril_strict(K @ K^T) scaled by beta * dec via dpas_f16 (k=16).
  float8 kk0 = (float8)(0.0f), kk1 = (float8)(0.0f), kk2 = (float8)(0.0f), kk3 = (float8)(0.0f);
  if (t0 < len) {
    for (uint dd = 0; dd < Q_GDN_D; dd += 16) {
      const short8 aK = sg_load_16b_8x16(k_base, w_d, len, pitch_u, (int)dd, (int)t0);
      kk0 = dpas_f16(aK, sg_load_16b_t16x16(k_base, w_d, len, pitch_u, dd, 0), kk0);
      if (16 <= t0 + 7) kk1 = dpas_f16(aK, sg_load_16b_t16x16(k_base, w_d, len, pitch_u, dd, 16), kk1);
      if (32 <= t0 + 7) kk2 = dpas_f16(aK, sg_load_16b_t16x16(k_base, w_d, len, pitch_u, dd, 32), kk2);
      if (48 <= t0 + 7) kk3 = dpas_f16(aK, sg_load_16b_t16x16(k_base, w_d, len, pitch_u, dd, 48), kk3);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  #define WRITE_L(cp, acc)                                        \
    if (t0 < len && (cp) * 16 <= t0 + 7) {                        \
      const uint j = (cp) * 16 + lane;                            \
      for (uint m = 0; m < 8; m++) {                              \
        const uint ti = t0 + m;                                   \
        if (ti < len && j < ti && fmax(bval[ti], 0.0f) >= 0.0f) { \
          lL[ti][j] *= bval[ti] * f8_get((acc), m);               \
        } else if (j < ti) {                                      \
          lL[ti][j] = 0.0f;                                       \
        }                                                         \
      }                                                           \
    }
  WRITE_L(0, kk0);
  WRITE_L(1, kk1);
  WRITE_L(2, kk2);
  WRITE_L(3, kk3);
  #undef WRITE_L
  barrier(CLK_LOCAL_MEM_FENCE);

  gdn_wy_invert64(lL, lTmp);

  // 3. W = T_inv @ (beta * gam_in * K) and U = T_inv @ (beta * V) via dpas_f16 (k=16) -> fp16 wu16.
  if (t0 < len) {
    __global const half *v_base = u16 + (ulong)first * nch + (2 * nkh + h) * Q_GDN_D;
    __global half *w_dst = wu16 + ((ulong)h * wu_stride + first) * Q_GDN_D;
    __global half *u_dst = wu16 + ((ulong)(nvh + h) * wu_stride + first) * Q_GDN_D;
    for (uint d_half = 0; d_half < Q_GDN_D; d_half += 64) {
      float8 w0 = (float8)(0.0f), w1 = (float8)(0.0f), w2 = (float8)(0.0f), w3 = (float8)(0.0f);
      float8 u0 = (float8)(0.0f), u1 = (float8)(0.0f), u2 = (float8)(0.0f), u3 = (float8)(0.0f);
      for (uint kk = 0; kk <= t0; kk += 16) {
        const uint c_t = kk + lane;
        const short8 aT = as_short8(convert_half8((float8)(
            lL[t0 + 0][c_t], lL[t0 + 1][c_t], lL[t0 + 2][c_t], lL[t0 + 3][c_t],
            lL[t0 + 4][c_t], lL[t0 + 5][c_t], lL[t0 + 6][c_t], lL[t0 + 7][c_t])));
        const float8 bgw0 = (float8)(bval[kk + 0] * gam_in[kk + 0], bval[kk + 1] * gam_in[kk + 1],
                                     bval[kk + 2] * gam_in[kk + 2], bval[kk + 3] * gam_in[kk + 3],
                                     bval[kk + 4] * gam_in[kk + 4], bval[kk + 5] * gam_in[kk + 5],
                                     bval[kk + 6] * gam_in[kk + 6], bval[kk + 7] * gam_in[kk + 7]);
        const float8 bgw1 = (float8)(bval[kk + 8] * gam_in[kk + 8], bval[kk + 9] * gam_in[kk + 9],
                                     bval[kk + 10] * gam_in[kk + 10], bval[kk + 11] * gam_in[kk + 11],
                                     bval[kk + 12] * gam_in[kk + 12], bval[kk + 13] * gam_in[kk + 13],
                                     bval[kk + 14] * gam_in[kk + 14], bval[kk + 15] * gam_in[kk + 15]);
        const float8 bgu0 = (float8)(bval[kk + 0], bval[kk + 1], bval[kk + 2], bval[kk + 3],
                                     bval[kk + 4], bval[kk + 5], bval[kk + 6], bval[kk + 7]);
        const float8 bgu1 = (float8)(bval[kk + 8], bval[kk + 9], bval[kk + 10], bval[kk + 11],
                                     bval[kk + 12], bval[kk + 13], bval[kk + 14], bval[kk + 15]);
        #define DO_WU_COL(cb, wacc, uacc)                                                                          \
          do {                                                                                                     \
            const int x_pos = (int)(d_half + (cb) * 16);                                                           \
            const float8 k0 = convert_float8(as_half8(sg_load_16b_8x16(k_base, w_d, len, pitch_u, x_pos, (int)kk))) * bgw0; \
            const float8 k1 = convert_float8(as_half8(sg_load_16b_8x16(k_base, w_d, len, pitch_u, x_pos, (int)(kk + 8)))) * bgw1; \
            const float8 v0 = convert_float8(as_half8(sg_load_16b_8x16(v_base, w_d, len, pitch_u, x_pos, (int)kk))) * bgu0; \
            const float8 v1 = convert_float8(as_half8(sg_load_16b_8x16(v_base, w_d, len, pitch_u, x_pos, (int)(kk + 8)))) * bgu1; \
            (wacc) = dpas_f16(aT, xmx_pack_f16_b(k0, k1), (wacc));                                              \
            (uacc) = dpas_f16(aT, xmx_pack_f16_b(v0, v1), (uacc));                                              \
          } while (0)
        DO_WU_COL(0, w0, u0);
        DO_WU_COL(1, w1, u1);
        DO_WU_COL(2, w2, u2);
        DO_WU_COL(3, w3, u3);
        #undef DO_WU_COL
      }
      sg_store_f16_8x16(w_dst, w_d, len, w_d, (int)(d_half + 0),  (int)t0, w0);
      sg_store_f16_8x16(w_dst, w_d, len, w_d, (int)(d_half + 16), (int)t0, w1);
      sg_store_f16_8x16(w_dst, w_d, len, w_d, (int)(d_half + 32), (int)t0, w2);
      sg_store_f16_8x16(w_dst, w_d, len, w_d, (int)(d_half + 48), (int)t0, w3);
      sg_store_f16_8x16(u_dst, w_d, len, w_d, (int)(d_half + 0),  (int)t0, u0);
      sg_store_f16_8x16(u_dst, w_d, len, w_d, (int)(d_half + 16), (int)t0, u1);
      sg_store_f16_8x16(u_dst, w_d, len, w_d, (int)(d_half + 32), (int)t0, u2);
      sg_store_f16_8x16(u_dst, w_d, len, w_d, (int)(d_half + 48), (int)t0, u3);
    }
  }
}

#define MAT_SLM_STEP16(src, src_p, k16, SBA, SBB, r0, a0, a1, a2, a3, b0, b1, b2, b3) \
  do {                                                                                 \
    ushort abuf[32];                                                                   \
    sg_load_rows32((__global const ushort *)(src), w_d, n, (src_p), d0 + (k16), (r0), abuf); \
    const short8 ma0 = as_short8(vload8(0, abuf));                                     \
    const short8 ma1 = as_short8(vload8(1, abuf));                                     \
    (a0) = dpas_f16(ma0, (SBA), (a0));                                                 \
    (a1) = dpas_f16(ma1, (SBA), (a1));                                                 \
    (b0) = dpas_f16(ma0, (SBB), (b0));                                                 \
    (b1) = dpas_f16(ma1, (SBB), (b1));                                                 \
    if ((r0) + 16 < n) {                                                               \
      const short8 ma2 = as_short8(vload8(2, abuf));                                   \
      const short8 ma3 = as_short8(vload8(3, abuf));                                   \
      (a2) = dpas_f16(ma2, (SBA), (a2));                                               \
      (a3) = dpas_f16(ma3, (SBA), (a3));                                               \
      (b2) = dpas_f16(ma2, (SBB), (b2));                                               \
      (b3) = dpas_f16(ma3, (SBB), (b3));                                               \
    }                                                                                  \
  } while (0)

#define SLM_REDUCE_ROW(slot, r_i, c_i) \
  ((lRed[(slot)][0][(r_i)][(c_i)] + lRed[(slot)][1][(r_i)][(c_i)]) + \
   (lRed[(slot)][2][(r_i)][(c_i)] + lRed[(slot)][3][(r_i)][(c_i)]))

#define STORE_REDUCED_TILE16(slot, is_w, dst_base, dst_p, r0, c_x) \
  do {                                                             \
    const float8 rsum = (float8)(                                  \
        SLM_REDUCE_ROW((slot), rb + 0, lane), SLM_REDUCE_ROW((slot), rb + 1, lane), \
        SLM_REDUCE_ROW((slot), rb + 2, lane), SLM_REDUCE_ROW((slot), rb + 3, lane), \
        SLM_REDUCE_ROW((slot), rb + 4, lane), SLM_REDUCE_ROW((slot), rb + 5, lane), \
        SLM_REDUCE_ROW((slot), rb + 6, lane), SLM_REDUCE_ROW((slot), rb + 7, lane)); \
    const float8 out_v = (is_w)                                    \
        ? (convert_float8(as_half8(sg_load_16b_8x16((dst_base), w_d, n, (dst_p), (c_x), (int)((r0) + rb)))) - rsum) \
        : (vload8(((r0) + rb) >> 3, g_in) * rsum);                 \
    sg_store_f16_8x16((dst_base), w_d, n, (dst_p), (c_x), (int)((r0) + rb), out_v); \
  } while (0)

#define REDUCE_CHUNK_HALF16(src, src_p, r0, is_w, dst_base, dst_p, end_bar) \
  do {                                                                      \
    if ((r0) < n) {                                                         \
      float8 a0 = (float8)(0.0f), a1 = (float8)(0.0f), a2 = (float8)(0.0f), a3 = (float8)(0.0f); \
      float8 b0 = (float8)(0.0f), b1 = (float8)(0.0f), b2 = (float8)(0.0f), b3 = (float8)(0.0f); \
      MAT_SLM_STEP16((src), (src_p), 0,  sb01a, sb01b, (r0), a0, a1, a2, a3, b0, b1, b2, b3); \
      MAT_SLM_STEP16((src), (src_p), 16, sb23a, sb23b, (r0), a0, a1, a2, a3, b0, b1, b2, b3); \
      GDN_STORE_F8_SLM_COL(lRed[0][sg_d], 0,  lane, a0);                    \
      GDN_STORE_F8_SLM_COL(lRed[0][sg_d], 8,  lane, a1);                    \
      GDN_STORE_F8_SLM_COL(lRed[0][sg_d], 16, lane, a2);                    \
      GDN_STORE_F8_SLM_COL(lRed[0][sg_d], 24, lane, a3);                    \
      GDN_STORE_F8_SLM_COL(lRed[1][sg_d], 0,  lane, b0);                    \
      GDN_STORE_F8_SLM_COL(lRed[1][sg_d], 8,  lane, b1);                    \
      GDN_STORE_F8_SLM_COL(lRed[1][sg_d], 16, lane, b2);                    \
      GDN_STORE_F8_SLM_COL(lRed[1][sg_d], 24, lane, b3);                    \
    }                                                                       \
    barrier(CLK_LOCAL_MEM_FENCE);                                           \
    if ((r0) + rb < n) {                                                    \
      STORE_REDUCED_TILE16(0, (is_w), (dst_base), (dst_p), (r0), c_xa);     \
      STORE_REDUCED_TILE16(1, (is_w), (dst_base), (dst_p), (r0), c_xb);     \
    }                                                                       \
    if (end_bar) barrier(CLK_LOCAL_MEM_FENCE);                              \
  } while (0)

// Grid: (nvh, Q_GDN_D / 32, runs), local: 64 (4 sub-groups x 16 lanes).
// 96 work-groups on 20 Xe-cores (4.8 WGs/core, 16 KiB SLM = 8 WGs/core max) fit in 1 wave with 1.04x load balance.
REQD_SG __kernel void p_gdn_state_recur(__global const half *u16, uint nch, __global half *wu16, ulong wu_stride,
                                        __global float *S, ulong slot_stride, uint nkh, uint nvh,
                                        __global const PromptPlan *runs, __global half *raw16,
                                        __global const half *kt16, __global const float *gam, uint max_chunks) {
  __global const PromptPlan *run = runs + get_group_id(2);
  if (!run->n) return;
  uint chunk_off = 0;
  for (uint r = 0; r < get_group_id(2); r++) chunk_off += (runs[r].n + GDN_CHUNK - 1) / GDN_CHUNK;

  const uint h = get_group_id(0), kh = h % nkh, cb = get_group_id(1);
  const uint sg_d = sg_id(), lane = sg_lane();
  const uint d0 = sg_d * 32, c_a = cb * 32 + lane;
  const int c_xa = (int)(cb * 32), c_xb = (int)(cb * 32 + 16);

  __global float *sc_a = S + run->slot * slot_stride + ((ulong)h * Q_GDN_D + c_a) * Q_GDN_D + d0;
  __global float *sc_b = sc_a + 16 * Q_GDN_D;
  float8 s0a = vload8(0, sc_a), s1a = vload8(1, sc_a), s2a = vload8(2, sc_a), s3a = vload8(3, sc_a);
  float8 s0b = vload8(0, sc_b), s1b = vload8(1, sc_b), s2b = vload8(2, sc_b), s3b = vload8(3, sc_b);

  // Two 16-column reduction buffers = 16 KiB SLM.
  __local float lRed[2][4][32][16];
  const uint pitch_u = nch * 2, pitch_raw = nvh * Q_GDN_D * 2, w_d = Q_GDN_D * 2, kt_p = GDN_CHUNK * 2;
  const uint rb = sg_d * 8;

  for (uint t = 0; t < run->n; t += GDN_CHUNK) {
    const uint n = min((uint)GDN_CHUNK, run->n - t), first = run->row0 + t;
    const uint chunk_idx = chunk_off + t / GDN_CHUNK;
    __global const half *q_base = u16 + (ulong)first * nch + kh * Q_GDN_D;
    __global const half *w_base = wu16 + ((ulong)h * wu_stride + first) * Q_GDN_D;
    __global half *u_base = wu16 + ((ulong)(nvh + h) * wu_stride + first) * Q_GDN_D;
    __global half *r_base = raw16 + ((ulong)first * nvh + h) * Q_GDN_D;
    __global const half *kt_base = kt16 + ((ulong)kh * max_chunks + chunk_idx) * Q_GDN_D * GDN_CHUNK;
    __global const float *g_in = gam + ((ulong)h * max_chunks + chunk_idx) * (2 * GDN_CHUNK);
    __global const float *g_ex = g_in + GDN_CHUNK;

    const int8 sb01a = xmx_pack_f16_b(s0a, s1a), sb23a = xmx_pack_f16_b(s2a, s3a);
    const int8 sb01b = xmx_pack_f16_b(s0b, s1b), sb23b = xmx_pack_f16_b(s2b, s3b);

    REDUCE_CHUNK_HALF16(w_base, w_d, 0,  1, u_base, w_d, 1);
    REDUCE_CHUNK_HALF16(w_base, w_d, 32, 1, u_base, w_d, 1);
    REDUCE_CHUNK_HALF16(q_base, pitch_u, 0,  0, r_base, pitch_raw, 1);
    REDUCE_CHUNK_HALF16(q_base, pitch_u, 32, 0, r_base, pitch_raw, 0);

    // Publish Delta and finish reading lRed before the next chunk reuses it.
    barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);
    const float bdec = g_in[n - 1];
    s0a *= bdec;
    s1a *= bdec;
    s2a *= bdec;
    s3a *= bdec;
    s0b *= bdec;
    s1b *= bdec;
    s2b *= bdec;
    s3b *= bdec;
    for (uint t0 = 0; t0 < n; t0 += 16) {
      ushort kt_buf[32];
      sg_load_rows32((__global const ushort *)kt_base, kt_p, Q_GDN_D, kt_p, t0, d0, kt_buf);
      const short8 ak0 = as_short8(vload8(0, kt_buf));
      const short8 ak1 = as_short8(vload8(1, kt_buf));
      const short8 ak2 = as_short8(vload8(2, kt_buf));
      const short8 ak3 = as_short8(vload8(3, kt_buf));
      const float8 ge0 = vload8(t0 >> 3, g_ex);
      const float8 da0 = convert_float8(as_half8(sg_load_16b_8x16(u_base, w_d, n, w_d, c_xa, (int)t0))) * ge0;
      const float8 db0 = convert_float8(as_half8(sg_load_16b_8x16(u_base, w_d, n, w_d, c_xb, (int)t0))) * ge0;
      const float8 ge1 = (t0 + 8 < n) ? vload8((t0 + 8) >> 3, g_ex) : (float8)(0.0f);
      const float8 da1 = (t0 + 8 < n)
          ? convert_float8(as_half8(sg_load_16b_8x16(u_base, w_d, n, w_d, c_xa, (int)(t0 + 8)))) * ge1
          : (float8)(0.0f);
      const float8 db1 = (t0 + 8 < n)
          ? convert_float8(as_half8(sg_load_16b_8x16(u_base, w_d, n, w_d, c_xb, (int)(t0 + 8)))) * ge1
          : (float8)(0.0f);
      const int8 bDa = xmx_pack_f16_b(da0, da1);
      const int8 bDb = xmx_pack_f16_b(db0, db1);
      s0a = dpas_f16(ak0, bDa, s0a);
      s1a = dpas_f16(ak1, bDa, s1a);
      s2a = dpas_f16(ak2, bDa, s2a);
      s3a = dpas_f16(ak3, bDa, s3a);
      s0b = dpas_f16(ak0, bDb, s0b);
      s1b = dpas_f16(ak1, bDb, s1b);
      s2b = dpas_f16(ak2, bDb, s2b);
      s3b = dpas_f16(ak3, bDb, s3b);
    }
  }

  vstore8(s0a, 0, sc_a);
  vstore8(s1a, 1, sc_a);
  vstore8(s2a, 2, sc_a);
  vstore8(s3a, 3, sc_a);
  vstore8(s0b, 0, sc_b);
  vstore8(s1b, 1, sc_b);
  vstore8(s2b, 2, sc_b);
  vstore8(s3b, 3, sc_b);
}

#undef MAT_SLM_STEP16
#undef SLM_REDUCE_ROW
#undef STORE_REDUCED_TILE16
#undef REDUCE_CHUNK_HALF16

// Grid: (nvh, ceil(T / 64), runs), local: 64 (4 sub-groups x 16 lanes; each sg handles symmetric row-pair {sg, 7 - sg}).
// Fuses p_gdn_out (RMSNorm * ssm_norm * sigmoid(z16) -> fp16 o16) into intra-chunk output via dpas_f16 (k=16).
REQD_SG __kernel void p_gdn_intra_out(__global const half *u16, uint nch, __global const float *gb,
                                      __global const half *wu16, ulong wu_stride, uint nkh, uint nvh,
                                      __global const PromptPlan *runs, __global const half *raw16,
                                      __global const half *z16, __global const float *norm, __global half *o16) {
  __global const PromptPlan *run = runs + get_group_id(2);
  const uint chunk0 = get_group_id(1) * GDN_CHUNK;
  if (chunk0 >= run->n) return;
  const uint len = min((uint)GDN_CHUNK, run->n - chunk0);
  const uint first = run->row0 + chunk0;
  const uint h = get_group_id(0), kh = h % nkh;
  const uint lid = get_local_id(0), sg = sg_id(), lane = sg_lane();

  __local float exp_g[GDN_CHUNK];
  exp_g[lid] = (lid < len) ? exp(gb[(ulong)(first + lid) * 2 * nvh + h]) : 1.0f;
  barrier(CLK_LOCAL_MEM_FENCE);

  const uint pitch_u = nch * 2, pitch_raw = nvh * Q_GDN_D * 2, w_d = Q_GDN_D * 2;
  __global const half *q_base = u16 + (ulong)first * nch + kh * Q_GDN_D;
  __global const half *k_base = q_base + nkh * Q_GDN_D;
  __global const half *d_base = wu16 + ((ulong)(nvh + h) * wu_stride + first) * Q_GDN_D;
  __global const half *r_base = raw16 + ((ulong)first * nvh + h) * Q_GDN_D;
  __global const half *z_base = z16 + ((ulong)first * nvh + h) * Q_GDN_D;
  __global ushort *o16_base = (__global ushort *)(o16 + ((ulong)first * nvh + h) * Q_GDN_D);

  for (uint pass = 0; pass < 2; pass++) {
    const uint rb_idx = pass ? (7 - sg) : sg;
    const uint r_sg = rb_idx * 8;
    if (r_sg >= len) continue;
    const uint c_lim = rb_idx >> 1;

    // 1. M_qk = tril(Q @ K^T) in registers via dpas_f16 (k=16).
    float8 mq0 = (float8)(0.0f), mq1 = (float8)(0.0f), mq2 = (float8)(0.0f), mq3 = (float8)(0.0f);
    for (uint dd = 0; dd < Q_GDN_D; dd += 16) {
      const short8 aQ = sg_load_16b_8x16(q_base, w_d, len, pitch_u, (int)dd, (int)r_sg);
      mq0 = dpas_f16(aQ, sg_load_16b_t16x16(k_base, w_d, len, pitch_u, dd, 0), mq0);
      if (1 <= c_lim) mq1 = dpas_f16(aQ, sg_load_16b_t16x16(k_base, w_d, len, pitch_u, dd, 16), mq1);
      if (2 <= c_lim) mq2 = dpas_f16(aQ, sg_load_16b_t16x16(k_base, w_d, len, pitch_u, dd, 32), mq2);
      if (3 <= c_lim) mq3 = dpas_f16(aQ, sg_load_16b_t16x16(k_base, w_d, len, pitch_u, dd, 48), mq3);
    }

    // 2. Scale M_qk by intra-chunk decays and zero the upper triangle.
    #define M_DEC(m) \
      ((r_sg + (m) < len && j <= r_sg + (m)) ? ((j == r_sg + (m)) ? (p = 1.0f) : (p *= ((m) > 0 ? exp_g[r_sg + (m)] : 1.0f))) : 0.0f)
    #define SCALE_MQ(cp, acc)                                                             \
      do {                                                                                \
        if ((cp) <= c_lim) {                                                              \
          const uint j = (cp) * 16 + lane;                                                \
          float p = 1.0f;                                                                 \
          if (j < r_sg) {                                                                 \
            for (uint k = j + 1; k <= r_sg; k++) p *= exp_g[k];                           \
          }                                                                               \
          const float d0 = M_DEC(0), d1 = M_DEC(1), d2 = M_DEC(2), d3 = M_DEC(3),         \
                      d4 = M_DEC(4), d5 = M_DEC(5), d6 = M_DEC(6), d7 = M_DEC(7);         \
          (acc) *= (float8)(d0, d1, d2, d3, d4, d5, d6, d7);                              \
        }                                                                                 \
      } while (0)
    SCALE_MQ(0, mq0);
    SCALE_MQ(1, mq1);
    SCALE_MQ(2, mq2);
    SCALE_MQ(3, mq3);
    #undef SCALE_MQ
    #undef M_DEC

    // 3. Accumulate all 128 output columns using direct fp16 DPAS without subgroup shuffles.
    float8 o0 = convert_float8(as_half8(sg_load_16b_8x16(r_base, w_d, len, pitch_raw, 0,   (int)r_sg)));
    float8 o1 = convert_float8(as_half8(sg_load_16b_8x16(r_base, w_d, len, pitch_raw, 16,  (int)r_sg)));
    float8 o2 = convert_float8(as_half8(sg_load_16b_8x16(r_base, w_d, len, pitch_raw, 32,  (int)r_sg)));
    float8 o3 = convert_float8(as_half8(sg_load_16b_8x16(r_base, w_d, len, pitch_raw, 48,  (int)r_sg)));
    float8 o4 = convert_float8(as_half8(sg_load_16b_8x16(r_base, w_d, len, pitch_raw, 64,  (int)r_sg)));
    float8 o5 = convert_float8(as_half8(sg_load_16b_8x16(r_base, w_d, len, pitch_raw, 80,  (int)r_sg)));
    float8 o6 = convert_float8(as_half8(sg_load_16b_8x16(r_base, w_d, len, pitch_raw, 96,  (int)r_sg)));
    float8 o7 = convert_float8(as_half8(sg_load_16b_8x16(r_base, w_d, len, pitch_raw, 112, (int)r_sg)));

    #define DO_MQ_DELTA(cp, mqv)                                                                 \
      if ((cp) <= c_lim) {                                                                       \
        const short8 aM = as_short8(convert_half8((mqv)));                                       \
        const int k0 = (int)((cp) * 16);                                                         \
        o0 = dpas_f16(aM, sg_load_16b_vnni(d_base, w_d, len, w_d, 0,   k0), o0);               \
        o1 = dpas_f16(aM, sg_load_16b_vnni(d_base, w_d, len, w_d, 16,  k0), o1);               \
        o2 = dpas_f16(aM, sg_load_16b_vnni(d_base, w_d, len, w_d, 32,  k0), o2);               \
        o3 = dpas_f16(aM, sg_load_16b_vnni(d_base, w_d, len, w_d, 48,  k0), o3);               \
        o4 = dpas_f16(aM, sg_load_16b_vnni(d_base, w_d, len, w_d, 64,  k0), o4);               \
        o5 = dpas_f16(aM, sg_load_16b_vnni(d_base, w_d, len, w_d, 80,  k0), o5);               \
        o6 = dpas_f16(aM, sg_load_16b_vnni(d_base, w_d, len, w_d, 96,  k0), o6);               \
        o7 = dpas_f16(aM, sg_load_16b_vnni(d_base, w_d, len, w_d, 112, k0), o7);               \
      }
    DO_MQ_DELTA(0, mq0);
    DO_MQ_DELTA(1, mq1);
    DO_MQ_DELTA(2, mq2);
    DO_MQ_DELTA(3, mq3);
    #undef DO_MQ_DELTA

    const float scale = rsqrt((float)Q_GDN_D);
    o0 *= scale;
    o1 *= scale;
    o2 *= scale;
    o3 *= scale;
    o4 *= scale;
    o5 *= scale;
    o6 *= scale;
    o7 *= scale;

    const float8 sq = o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3 + o4 * o4 + o5 * o5 + o6 * o6 + o7 * o7;
    const float8 inv_rms = (float8)(
        rsqrt(sg_sum(sq.s0) / (float)Q_GDN_D + Q_EPS), rsqrt(sg_sum(sq.s1) / (float)Q_GDN_D + Q_EPS),
        rsqrt(sg_sum(sq.s2) / (float)Q_GDN_D + Q_EPS), rsqrt(sg_sum(sq.s3) / (float)Q_GDN_D + Q_EPS),
        rsqrt(sg_sum(sq.s4) / (float)Q_GDN_D + Q_EPS), rsqrt(sg_sum(sq.s5) / (float)Q_GDN_D + Q_EPS),
        rsqrt(sg_sum(sq.s6) / (float)Q_GDN_D + Q_EPS), rsqrt(sg_sum(sq.s7) / (float)Q_GDN_D + Q_EPS));

    #define STORE_OUT16(cb, ov)                                                                                        \
      do {                                                                                                             \
        const float8 zv = convert_float8(as_half8(sg_load_16b_8x16(z_base, w_d, len, pitch_raw, (int)((cb) * 16), (int)r_sg))); \
        const float8 out_v = (ov) * inv_rms * norm[(cb) * 16 + lane] * native_recip(1.0f + exp(-zv));                     \
        ushort dst16[8];                                                                                               \
        vstore8(as_ushort8(convert_half8(out_v)), 0, dst16);                                                           \
        sg_store_rows8(o16_base, w_d, len, pitch_raw, (cb) * 16, r_sg, dst16);                                         \
      } while (0)
    STORE_OUT16(0, o0);
    STORE_OUT16(1, o1);
    STORE_OUT16(2, o2);
    STORE_OUT16(3, o3);
    STORE_OUT16(4, o4);
    STORE_OUT16(5, o5);
    STORE_OUT16(6, o6);
    STORE_OUT16(7, o7);
    #undef STORE_OUT16
  }
}

#else

// Xe-HPG uses qwen4exp_gdn (p_gdn_recur).
__kernel void p_gdn_conv_norm_f16(__global const float *m, __global const float *w,
                                  __global const float *state, ulong slot_stride, uint nkh, uint nvh,
                                  __global const PromptPlan *runs, __global half *u16) {}

__kernel void p_gdn_wy_prep(__global const half *u16, uint nch, __global const float *gb, uint nkh, uint nvh,
                            __global const PromptPlan *runs, __global half *wu16, ulong wu_stride,
                            __global half *kt16, __global float *gam, uint max_chunks) {}

__kernel void p_gdn_state_recur(__global const half *u16, uint nch, __global half *wu16, ulong wu_stride,
                                __global float *S, ulong slot_stride, uint nkh, uint nvh,
                                __global const PromptPlan *runs, __global half *raw16,
                                __global const half *kt16, __global const float *gam, uint max_chunks) {}

__kernel void p_gdn_intra_out(__global const half *u16, uint nch, __global const float *gb,
                              __global const half *wu16, ulong wu_stride, uint nkh, uint nvh,
                              __global const PromptPlan *runs, __global const half *raw16,
                              __global const half *z16, __global const float *norm, __global half *o16) {}

#endif
