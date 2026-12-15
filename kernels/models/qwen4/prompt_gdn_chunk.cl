// Chunked TF32 XMX WY-transform Gated DeltaNet prompt kernels for Qwen4-35B-A3B on Xe2.
// Splits each sequence run into chunks of 64 tokens across three passes per layer:
//   1. p_gdn_wy_prep:     chunk decays (gam_in, gam_ex), transposed K^T, T_inv = (I + tril(beta * dec * K @ K^T))^{-1}, W, U.
//   2. p_gdn_state_recur: sequential chunk recurrence S = dec * S + K^T @ (gam_ex * (U - W @ S)) and O_inter = gam_in * (Q @ S).
//   3. p_gdn_intra_out:   parallel intra-chunk M_qk = tril(dec * Q @ K^T), final raw = (O_inter + M_qk @ Delta) / sqrt(128),
//                         and fused RMSNorm * ssm_norm * sigmoid(z) stored directly to fp16 o16.
#include "builtins.h"
#include "layout.h"
#include "math.h"

#define GDN_CHUNK 64

#ifndef ENGINE_HPG

#include "qwen-family/gdn_wy.h"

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

// Grid: (nvh, ceil(T / 64), runs), local: 128 (8 sub-groups x 16 lanes).
REQD_SG __kernel void p_gdn_wy_prep(__global const float *u, uint nch, __global const float *gb, uint nkh, uint nvh,
                                    __global const PromptPlan *runs, __global float *wu, ulong wu_stride,
                                    __global float *kt, __global float *gam, uint max_chunks) {
  __global const PromptPlan *run = runs + get_group_id(2);
  const uint chunk0 = get_group_id(1) * GDN_CHUNK;
  if (chunk0 >= run->n) return;
  const uint len = min((uint)GDN_CHUNK, run->n - chunk0);
  const uint first = run->row0 + chunk0;
  const uint h = get_group_id(0), kh = h % nkh;
  const uint lid = get_local_id(0), sg = sg_id(), lane = sg_lane();

  __local float lL[GDN_CHUNK][GDN_CHUNK + 1];  // decays -> L -> T_inv
  __local float lTmp[32][33];                  // off-diagonal inversion scratch
  __local float exp_g[GDN_CHUNK], gam_in[GDN_CHUNK], bval[GDN_CHUNK];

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
  const uint pitch_u = nch * 4, w_d = Q_GDN_D * 4, kt_p = GDN_CHUNK * 4;
  __global const float *k_base = u + (ulong)first * nch + (nkh + kh) * Q_GDN_D;

  // Emit chunk-local K^T once per key head via hardware 2D transpose read + block write.
  if (h < nkh) {
    __global float *kt_base = kt + ((ulong)kh * max_chunks + chunk_idx) * Q_GDN_D * GDN_CHUNK;
    const uint dd = sg * 16;
    for (uint tb = 0; tb < len; tb += 16) {
      const float8 kt0 = sg_load_f32_t16x8(k_base, w_d, len, pitch_u, (int)(dd + 0), (int)tb);
      const float8 kt1 = sg_load_f32_t16x8(k_base, w_d, len, pitch_u, (int)(dd + 8), (int)tb);
      sg_store_f32_8x16(kt_base, kt_p, Q_GDN_D, kt_p, (int)tb, (int)(dd + 0), kt0);
      sg_store_f32_8x16(kt_base, kt_p, Q_GDN_D, kt_p, (int)tb, (int)(dd + 8), kt1);
    }
  }

  // M_kk = tril_strict(K @ K^T) scaled by beta * dec.
  float8 kk0 = (float8)(0.0f), kk1 = (float8)(0.0f), kk2 = (float8)(0.0f), kk3 = (float8)(0.0f);
  if (t0 < len) {
    for (uint dd = 0; dd < Q_GDN_D; dd += 8) {
      const float4 aK = sg_load_f32_8x8(k_base, w_d, len, pitch_u, (int)dd, (int)t0);
      kk0 = xmx_dpas_tf32(aK, sg_load_f32_t16x8(k_base, w_d, len, pitch_u, (int)dd, 0), kk0);
      if (16 <= t0 + 7) kk1 = xmx_dpas_tf32(aK, sg_load_f32_t16x8(k_base, w_d, len, pitch_u, (int)dd, 16), kk1);
      if (32 <= t0 + 7) kk2 = xmx_dpas_tf32(aK, sg_load_f32_t16x8(k_base, w_d, len, pitch_u, (int)dd, 32), kk2);
      if (48 <= t0 + 7) kk3 = xmx_dpas_tf32(aK, sg_load_f32_t16x8(k_base, w_d, len, pitch_u, (int)dd, 48), kk3);
    }
  }
  // Every subgroup must finish reading the last decay row before its owner overwrites it.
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

  // W = T_inv @ (beta * gam_in * K) and U = T_inv @ (beta * V).
  if (t0 < len) {
    __global const float *v_base = u + (ulong)first * nch + (2 * nkh + h) * Q_GDN_D;
    __global float *w_dst = wu + ((ulong)h * wu_stride + first) * Q_GDN_D;
    __global float *u_dst = wu + ((ulong)(nvh + h) * wu_stride + first) * Q_GDN_D;
    for (uint d_half = 0; d_half < Q_GDN_D; d_half += 64) {
      float8 w0 = (float8)(0.0f), w1 = (float8)(0.0f), w2 = (float8)(0.0f), w3 = (float8)(0.0f);
      float8 u0 = (float8)(0.0f), u1 = (float8)(0.0f), u2 = (float8)(0.0f), u3 = (float8)(0.0f);
      for (uint kk = 0; kk <= t0; kk += 8) {
        const uint r_t = t0 + (lane >> 3), c_t = kk + (lane & 7);
        const float4 aT = (float4)(lL[r_t][c_t], lL[r_t + 2][c_t], lL[r_t + 4][c_t], lL[r_t + 6][c_t]);
        const float8 bgw = (float8)(bval[kk + 0] * gam_in[kk + 0], bval[kk + 1] * gam_in[kk + 1],
                                    bval[kk + 2] * gam_in[kk + 2], bval[kk + 3] * gam_in[kk + 3],
                                    bval[kk + 4] * gam_in[kk + 4], bval[kk + 5] * gam_in[kk + 5],
                                    bval[kk + 6] * gam_in[kk + 6], bval[kk + 7] * gam_in[kk + 7]);
        const float8 bgu = (float8)(bval[kk + 0], bval[kk + 1], bval[kk + 2], bval[kk + 3],
                                    bval[kk + 4], bval[kk + 5], bval[kk + 6], bval[kk + 7]);
        #define DO_WU_COL(cb, wacc, uacc)                                                             \
          do {                                                                                        \
            const int x_pos = (int)(d_half + (cb) * 16);                                              \
            const float8 bk = sg_load_f32_8x16(k_base, w_d, len, pitch_u, x_pos, (int)kk) * bgw;      \
            const float8 bv = sg_load_f32_8x16(v_base, w_d, len, pitch_u, x_pos, (int)kk) * bgu;      \
            (wacc) = xmx_dpas_tf32(aT, bk, (wacc));                                                   \
            (uacc) = xmx_dpas_tf32(aT, bv, (uacc));                                                   \
          } while (0)
        DO_WU_COL(0, w0, u0);
        DO_WU_COL(1, w1, u1);
        DO_WU_COL(2, w2, u2);
        DO_WU_COL(3, w3, u3);
        #undef DO_WU_COL
      }
      sg_store_f32_8x16(w_dst, w_d, len, w_d, (int)(d_half + 0), (int)t0, w0);
      sg_store_f32_8x16(w_dst, w_d, len, w_d, (int)(d_half + 16), (int)t0, w1);
      sg_store_f32_8x16(w_dst, w_d, len, w_d, (int)(d_half + 32), (int)t0, w2);
      sg_store_f32_8x16(w_dst, w_d, len, w_d, (int)(d_half + 48), (int)t0, w3);
      sg_store_f32_8x16(u_dst, w_d, len, w_d, (int)(d_half + 0), (int)t0, u0);
      sg_store_f32_8x16(u_dst, w_d, len, w_d, (int)(d_half + 16), (int)t0, u1);
      sg_store_f32_8x16(u_dst, w_d, len, w_d, (int)(d_half + 32), (int)t0, u2);
      sg_store_f32_8x16(u_dst, w_d, len, w_d, (int)(d_half + 48), (int)t0, u3);
    }
  }
}

#define MAT_SLM_STEP(src, src_p, kk, S_REG, r0, a0, a1, a2, a3)                                    \
  do {                                                                                             \
    const float8 m0 = sg_load_f32_16x8((src), w_d, n, (src_p), (int)(d0 + (kk)), (int)(r0));       \
    (a0) = xmx_dpas_tf32(m0.s0123, (S_REG), (a0));                                                 \
    (a1) = xmx_dpas_tf32(m0.s4567, (S_REG), (a1));                                                 \
    if ((r0) + 16 < n) {                                                                           \
      const float8 m1 = sg_load_f32_16x8((src), w_d, n, (src_p), (int)(d0 + (kk)), (int)((r0) + 16)); \
      (a2) = xmx_dpas_tf32(m1.s0123, (S_REG), (a2));                                               \
      (a3) = xmx_dpas_tf32(m1.s4567, (S_REG), (a3));                                               \
    }                                                                                              \
  } while (0)

#define SLM_REDUCE_ROW(slot, r_i, c_i) \
  ((lRed[(slot)][0][(r_i)][(c_i)] + lRed[(slot)][1][(r_i)][(c_i)]) + \
   (lRed[(slot)][2][(r_i)][(c_i)] + lRed[(slot)][3][(r_i)][(c_i)]))

#define REDUCE_CHUNK_HALF(src, src_p, r0, slot, is_w, dst_base, dst_p) \
  do {                                                                 \
    if ((r0) < n) {                                                    \
      float8 a0 = (float8)(0.0f), a1 = (float8)(0.0f), a2 = (float8)(0.0f), a3 = (float8)(0.0f); \
      MAT_SLM_STEP((src), (src_p), 0,  s0, (r0), a0, a1, a2, a3);      \
      MAT_SLM_STEP((src), (src_p), 8,  s1, (r0), a0, a1, a2, a3);      \
      MAT_SLM_STEP((src), (src_p), 16, s2, (r0), a0, a1, a2, a3);      \
      MAT_SLM_STEP((src), (src_p), 24, s3, (r0), a0, a1, a2, a3);      \
      GDN_STORE_F8_SLM_COL(lRed[(slot)][sg_d], 0,  my_c, a0);              \
      GDN_STORE_F8_SLM_COL(lRed[(slot)][sg_d], 8,  my_c, a1);              \
      GDN_STORE_F8_SLM_COL(lRed[(slot)][sg_d], 16, my_c, a2);              \
      GDN_STORE_F8_SLM_COL(lRed[(slot)][sg_d], 24, my_c, a3);              \
    }                                                                  \
    barrier(CLK_LOCAL_MEM_FENCE);                                      \
    if ((r0) + rb < n) {                                               \
      const float8 rsum = (float8)(                                    \
          SLM_REDUCE_ROW((slot), rb + 0, my_c), SLM_REDUCE_ROW((slot), rb + 1, my_c), \
          SLM_REDUCE_ROW((slot), rb + 2, my_c), SLM_REDUCE_ROW((slot), rb + 3, my_c), \
          SLM_REDUCE_ROW((slot), rb + 4, my_c), SLM_REDUCE_ROW((slot), rb + 5, my_c), \
          SLM_REDUCE_ROW((slot), rb + 6, my_c), SLM_REDUCE_ROW((slot), rb + 7, my_c)); \
      const float8 out_v = (is_w)                                      \
          ? (sg_load_f32_8x16((dst_base), w_d, n, (dst_p), c_x, (int)((r0) + rb)) - rsum) \
          : (vload8(((r0) + rb) >> 3, g_in) * rsum);                   \
      sg_store_f32_8x16((dst_base), w_d, n, (dst_p), c_x, (int)((r0) + rb), out_v); \
    }                                                                  \
  } while (0)

// Grid: (nvh, Q_GDN_D / 32, runs), local: 128 (4 sg_d x 2 sg_c).
REQD_SG __kernel void p_gdn_state_recur(__global const float *u, uint nch, __global float *wu, ulong wu_stride,
                                        __global float *S, ulong slot_stride, uint nkh, uint nvh,
                                        __global const PromptPlan *runs, __global float *raw,
                                        __global const float *kt, __global const float *gam, uint max_chunks) {
  __global const PromptPlan *run = runs + get_group_id(2);
  if (!run->n) return;
  uint chunk_off = 0;
  for (uint r = 0; r < get_group_id(2); r++) chunk_off += (runs[r].n + GDN_CHUNK - 1) / GDN_CHUNK;

  const uint h = get_group_id(0), kh = h % nkh, cb = get_group_id(1);
  const uint sg = sg_id(), lane = sg_lane();
  const uint sg_d = sg >> 1, sg_c = sg & 1, d0 = sg_d * 32, my_c = sg_c * 16 + lane;
  const uint c = cb * 32 + my_c;
  const int c_x = (int)(cb * 32 + sg_c * 16);

  __global float *sc = S + run->slot * slot_stride + ((ulong)h * Q_GDN_D + c) * Q_GDN_D + d0;
  float8 s0 = vload8(0, sc), s1 = vload8(1, sc), s2 = vload8(2, sc), s3 = vload8(3, sc);

  // Ping-pong reduction buffers avoid extra barriers between the two 32-row halves and W@S / Q@S.
  __local float lRed[2][4][32][32];
  const uint pitch_u = nch * 4, pitch_raw = nvh * Q_GDN_D * 4, w_d = Q_GDN_D * 4, kt_p = GDN_CHUNK * 4;
  const uint rb = sg_d * 8;

  for (uint t = 0; t < run->n; t += GDN_CHUNK) {
    const uint n = min((uint)GDN_CHUNK, run->n - t), first = run->row0 + t;
    const uint chunk_idx = chunk_off + t / GDN_CHUNK;
    __global const float *q_base = u + (ulong)first * nch + kh * Q_GDN_D;
    __global const float *w_base = wu + ((ulong)h * wu_stride + first) * Q_GDN_D;
    __global float *u_base = wu + ((ulong)(nvh + h) * wu_stride + first) * Q_GDN_D;
    __global float *r_base = raw + ((ulong)first * nvh + h) * Q_GDN_D;
    __global const float *kt_base = kt + ((ulong)kh * max_chunks + chunk_idx) * Q_GDN_D * GDN_CHUNK;
    __global const float *g_in = gam + ((ulong)h * max_chunks + chunk_idx) * (2 * GDN_CHUNK);
    __global const float *g_ex = g_in + GDN_CHUNK;

    REDUCE_CHUNK_HALF(w_base, w_d, 0,  0, 1, u_base, w_d);
    REDUCE_CHUNK_HALF(w_base, w_d, 32, 1, 1, u_base, w_d);
    REDUCE_CHUNK_HALF(q_base, pitch_u, 0,  0, 0, r_base, pitch_raw);
    REDUCE_CHUNK_HALF(q_base, pitch_u, 32, 1, 0, r_base, pitch_raw);

    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    const float bdec = g_in[n - 1];
    s0 *= bdec;
    s1 *= bdec;
    s2 *= bdec;
    s3 *= bdec;
    for (uint t0 = 0; t0 < n; t0 += 16) {
      const float8 ge0 = vload8(t0 >> 3, g_ex);
      const float8 bD0 = sg_load_f32_8x16(u_base, w_d, n, w_d, c_x, (int)t0) * ge0;
      const float8 ak0 = sg_load_f32_16x8(kt_base, kt_p, Q_GDN_D, kt_p, (int)t0, (int)d0);
      const float8 ak1 = sg_load_f32_16x8(kt_base, kt_p, Q_GDN_D, kt_p, (int)t0, (int)(d0 + 16));
      if (t0 + 8 < n) {
        const float8 ge1 = vload8((t0 + 8) >> 3, g_ex);
        const float8 bD1 = sg_load_f32_8x16(u_base, w_d, n, w_d, c_x, (int)(t0 + 8)) * ge1;
        const float8 ak2 = sg_load_f32_16x8(kt_base, kt_p, Q_GDN_D, kt_p, (int)(t0 + 8), (int)d0);
        const float8 ak3 = sg_load_f32_16x8(kt_base, kt_p, Q_GDN_D, kt_p, (int)(t0 + 8), (int)(d0 + 16));
        s0 = xmx_dpas_tf32(ak0.s0123, bD0, s0);
        s1 = xmx_dpas_tf32(ak0.s4567, bD0, s1);
        s2 = xmx_dpas_tf32(ak1.s0123, bD0, s2);
        s3 = xmx_dpas_tf32(ak1.s4567, bD0, s3);
        s0 = xmx_dpas_tf32(ak2.s0123, bD1, s0);
        s1 = xmx_dpas_tf32(ak2.s4567, bD1, s1);
        s2 = xmx_dpas_tf32(ak3.s0123, bD1, s2);
        s3 = xmx_dpas_tf32(ak3.s4567, bD1, s3);
      } else {
        s0 = xmx_dpas_tf32(ak0.s0123, bD0, s0);
        s1 = xmx_dpas_tf32(ak0.s4567, bD0, s1);
        s2 = xmx_dpas_tf32(ak1.s0123, bD0, s2);
        s3 = xmx_dpas_tf32(ak1.s4567, bD0, s3);
      }
    }
  }

  vstore8(s0, 0, sc);
  vstore8(s1, 1, sc);
  vstore8(s2, 2, sc);
  vstore8(s3, 3, sc);
}

#undef MAT_SLM_STEP
#undef SLM_REDUCE_ROW
#undef REDUCE_CHUNK_HALF

// Grid: (nvh, ceil(T / 64), runs), local: 128 (8 sub-groups x 16 lanes).
// Fuses p_gdn_out (RMSNorm * ssm_norm * sigmoid(z) -> fp16 o16) into intra-chunk output to skip the raw round-trip.
REQD_SG __kernel void p_gdn_intra_out(__global const float *u, uint nch, __global const float *gb,
                                      __global const float *wu, ulong wu_stride, uint nkh, uint nvh,
                                      __global const PromptPlan *runs, __global const float *raw,
                                      __global const float *z, __global const float *norm, __global half *o16) {
  __global const PromptPlan *run = runs + get_group_id(2);
  const uint chunk0 = get_group_id(1) * GDN_CHUNK;
  if (chunk0 >= run->n) return;
  const uint len = min((uint)GDN_CHUNK, run->n - chunk0);
  const uint first = run->row0 + chunk0;
  const uint h = get_group_id(0), kh = h % nkh;
  const uint lid = get_local_id(0), sg = sg_id(), lane = sg_lane();
  const uint r_sg = sg * 8;

  __local float exp_g[GDN_CHUNK];
  if (lid < GDN_CHUNK) exp_g[lid] = (lid < len) ? exp(gb[(ulong)(first + lid) * 2 * nvh + h]) : 1.0f;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (r_sg >= len) return;

  const uint pitch_u = nch * 4, pitch_raw = nvh * Q_GDN_D * 4, w_d = Q_GDN_D * 4;
  __global const float *q_base = u + (ulong)first * nch + kh * Q_GDN_D;
  __global const float *k_base = q_base + nkh * Q_GDN_D;
  __global const float *d_base = wu + ((ulong)(nvh + h) * wu_stride + first) * Q_GDN_D;
  __global const float *r_base = raw + ((ulong)first * nvh + h) * Q_GDN_D;
  __global const float *z_base = z + ((ulong)first * nvh + h) * Q_GDN_D;
  __global ushort *o16_base = (__global ushort *)(o16 + ((ulong)first * nvh + h) * Q_GDN_D);
  const uint o16_w = Q_GDN_D * 2, o16_p = nvh * Q_GDN_D * 2;

  // 1. M_qk = tril(Q @ K^T) in registers.
  float8 mq0 = (float8)(0.0f), mq1 = (float8)(0.0f), mq2 = (float8)(0.0f), mq3 = (float8)(0.0f);
  for (uint dd = 0; dd < Q_GDN_D; dd += 8) {
    const float4 aQ = sg_load_f32_8x8(q_base, w_d, len, pitch_u, (int)dd, (int)r_sg);
    if (0 <= (sg >> 1)) mq0 = xmx_dpas_tf32(aQ, sg_load_f32_t16x8(k_base, w_d, len, pitch_u, (int)dd, 0), mq0);
    if (1 <= (sg >> 1)) mq1 = xmx_dpas_tf32(aQ, sg_load_f32_t16x8(k_base, w_d, len, pitch_u, (int)dd, 16), mq1);
    if (2 <= (sg >> 1)) mq2 = xmx_dpas_tf32(aQ, sg_load_f32_t16x8(k_base, w_d, len, pitch_u, (int)dd, 32), mq2);
    if (3 <= (sg >> 1)) mq3 = xmx_dpas_tf32(aQ, sg_load_f32_t16x8(k_base, w_d, len, pitch_u, (int)dd, 48), mq3);
  }

  // 2. Scale M_qk by intra-chunk decays and zero the upper triangle.
  #define M_DEC(m) \
    ((r_sg + (m) < len && j <= r_sg + (m)) ? ((j == r_sg + (m)) ? (p = 1.0f) : (p *= ((m) > 0 ? exp_g[r_sg + (m)] : 1.0f))) : 0.0f)
  #define SCALE_MQ(cp, acc)                                                             \
    do {                                                                                \
      if ((cp) <= (sg >> 1)) {                                                          \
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

  // 3. Accumulate all 128 output columns so each fragment shuffle and RMS reduction runs once per row.
  float8 o0 = sg_load_f32_8x16(r_base, w_d, len, pitch_raw, 0,   (int)r_sg);
  float8 o1 = sg_load_f32_8x16(r_base, w_d, len, pitch_raw, 16,  (int)r_sg);
  float8 o2 = sg_load_f32_8x16(r_base, w_d, len, pitch_raw, 32,  (int)r_sg);
  float8 o3 = sg_load_f32_8x16(r_base, w_d, len, pitch_raw, 48,  (int)r_sg);
  float8 o4 = sg_load_f32_8x16(r_base, w_d, len, pitch_raw, 64,  (int)r_sg);
  float8 o5 = sg_load_f32_8x16(r_base, w_d, len, pitch_raw, 80,  (int)r_sg);
  float8 o6 = sg_load_f32_8x16(r_base, w_d, len, pitch_raw, 96,  (int)r_sg);
  float8 o7 = sg_load_f32_8x16(r_base, w_d, len, pitch_raw, 112, (int)r_sg);

  #define DO_MQ_DELTA(cp, mqv)                                                                 \
    if ((cp) <= (sg >> 1)) {                                                                   \
      const float4 a0 = xmx_tf32_a_from_c((mqv), 0);                                           \
      const uint k0 = (cp) * 16;                                                               \
      o0 = xmx_dpas_tf32(a0, sg_load_f32_8x16(d_base, w_d, len, w_d, 0,   (int)k0), o0);       \
      o1 = xmx_dpas_tf32(a0, sg_load_f32_8x16(d_base, w_d, len, w_d, 16,  (int)k0), o1);       \
      o2 = xmx_dpas_tf32(a0, sg_load_f32_8x16(d_base, w_d, len, w_d, 32,  (int)k0), o2);       \
      o3 = xmx_dpas_tf32(a0, sg_load_f32_8x16(d_base, w_d, len, w_d, 48,  (int)k0), o3);       \
      o4 = xmx_dpas_tf32(a0, sg_load_f32_8x16(d_base, w_d, len, w_d, 64,  (int)k0), o4);       \
      o5 = xmx_dpas_tf32(a0, sg_load_f32_8x16(d_base, w_d, len, w_d, 80,  (int)k0), o5);       \
      o6 = xmx_dpas_tf32(a0, sg_load_f32_8x16(d_base, w_d, len, w_d, 96,  (int)k0), o6);       \
      o7 = xmx_dpas_tf32(a0, sg_load_f32_8x16(d_base, w_d, len, w_d, 112, (int)k0), o7);       \
      if (k0 + 8 <= r_sg) {                                                                    \
        const float4 a1 = xmx_tf32_a_from_c((mqv), 8);                                         \
        const uint k1 = k0 + 8;                                                                \
        o0 = xmx_dpas_tf32(a1, sg_load_f32_8x16(d_base, w_d, len, w_d, 0,   (int)k1), o0);     \
        o1 = xmx_dpas_tf32(a1, sg_load_f32_8x16(d_base, w_d, len, w_d, 16,  (int)k1), o1);     \
        o2 = xmx_dpas_tf32(a1, sg_load_f32_8x16(d_base, w_d, len, w_d, 32,  (int)k1), o2);     \
        o3 = xmx_dpas_tf32(a1, sg_load_f32_8x16(d_base, w_d, len, w_d, 48,  (int)k1), o3);     \
        o4 = xmx_dpas_tf32(a1, sg_load_f32_8x16(d_base, w_d, len, w_d, 64,  (int)k1), o4);     \
        o5 = xmx_dpas_tf32(a1, sg_load_f32_8x16(d_base, w_d, len, w_d, 80,  (int)k1), o5);     \
        o6 = xmx_dpas_tf32(a1, sg_load_f32_8x16(d_base, w_d, len, w_d, 96,  (int)k1), o6);     \
        o7 = xmx_dpas_tf32(a1, sg_load_f32_8x16(d_base, w_d, len, w_d, 112, (int)k1), o7);     \
      }                                                                                        \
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

  #define STORE_OUT16(cb, ov)                                                                         \
    do {                                                                                              \
      const float8 zv = sg_load_f32_8x16(z_base, w_d, len, pitch_raw, (int)((cb) * 16), (int)r_sg);   \
      const float8 out_v = (ov) * inv_rms * norm[(cb) * 16 + lane] * (1.0f / (1.0f + exp(-zv)));      \
      ushort dst16[8] = {as_ushort(convert_half(out_v.s0)), as_ushort(convert_half(out_v.s1)),        \
                         as_ushort(convert_half(out_v.s2)), as_ushort(convert_half(out_v.s3)),        \
                         as_ushort(convert_half(out_v.s4)), as_ushort(convert_half(out_v.s5)),        \
                         as_ushort(convert_half(out_v.s6)), as_ushort(convert_half(out_v.s7))};       \
      sg_store_rows8(o16_base, o16_w, len, o16_p, (cb) * 16, r_sg, dst16);                            \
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

#else

// Xe-HPG uses qwen4_35b_gdn (p_gdn_recur).
__kernel void p_gdn_wy_prep(__global const float *u, uint nch, __global const float *gb, uint nkh, uint nvh,
                            __global const PromptPlan *runs, __global float *wu, ulong wu_stride,
                            __global float *kt, __global float *gam, uint max_chunks) {}

__kernel void p_gdn_state_recur(__global const float *u, uint nch, __global float *wu, ulong wu_stride,
                                __global float *S, ulong slot_stride, uint nkh, uint nvh,
                                __global const PromptPlan *runs, __global float *raw,
                                __global const float *kt, __global const float *gam, uint max_chunks) {}

__kernel void p_gdn_intra_out(__global const float *u, uint nch, __global const float *gb,
                              __global const float *wu, ulong wu_stride, uint nkh, uint nvh,
                              __global const PromptPlan *runs, __global const float *raw,
                              __global const float *z, __global const float *norm, __global half *o16) {}

#endif
