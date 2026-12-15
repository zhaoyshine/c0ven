// In-place triangular inverse for the Qwen family's 64-token Gated DeltaNet WY transform on Xe2.
#ifndef KERNELS_QWEN_FAMILY_GDN_WY_H
#define KERNELS_QWEN_FAMILY_GDN_WY_H

#include "builtins.h"

// Keep the array pitch in the caller's type for both padded tiles and recurrence scratch.
#define GDN_STORE_F8_SLM_COL(dst, r0, col, v) \
  do {                                        \
    (dst)[(r0) + 0][(col)] = (v).s0;          \
    (dst)[(r0) + 1][(col)] = (v).s1;          \
    (dst)[(r0) + 2][(col)] = (v).s2;          \
    (dst)[(r0) + 3][(col)] = (v).s3;          \
    (dst)[(r0) + 4][(col)] = (v).s4;          \
    (dst)[(r0) + 5][(col)] = (v).s5;          \
    (dst)[(r0) + 6][(col)] = (v).s6;          \
    (dst)[(r0) + 7][(col)] = (v).s7;          \
  } while (0)

// All eight SIMD16 subgroups call after publishing the unit lower triangle, padded with identity
// rows for a short chunk. The inverse is visible to the whole group on return.
static inline void gdn_wy_invert64(__local float lL[64][65], __local float lTmp[32][33]) {
  const uint sg = sg_id(), lane = sg_lane();
  // Double the block size from 8 to 64. For [A 0; C D], the lower block becomes -D^-1 C A^-1.
  {
    const uint b0 = sg * 8;
    float c0 = lane == 0 ? 1.0f : 0.0f, c1 = lane == 1 ? 1.0f : 0.0f,
          c2 = lane == 2 ? 1.0f : 0.0f, c3 = lane == 3 ? 1.0f : 0.0f,
          c4 = lane == 4 ? 1.0f : 0.0f, c5 = lane == 5 ? 1.0f : 0.0f,
          c6 = lane == 6 ? 1.0f : 0.0f, c7 = lane == 7 ? 1.0f : 0.0f;
    if (1 > lane) c1 = -(lL[b0 + 1][b0 + 0] * c0);
    if (2 > lane) c2 = -(lL[b0 + 2][b0 + 0] * c0 + lL[b0 + 2][b0 + 1] * c1);
    if (3 > lane) c3 = -(lL[b0 + 3][b0 + 0] * c0 + lL[b0 + 3][b0 + 1] * c1 + lL[b0 + 3][b0 + 2] * c2);
    if (4 > lane)
      c4 = -(lL[b0 + 4][b0 + 0] * c0 + lL[b0 + 4][b0 + 1] * c1 + lL[b0 + 4][b0 + 2] * c2 + lL[b0 + 4][b0 + 3] * c3);
    if (5 > lane)
      c5 = -(lL[b0 + 5][b0 + 0] * c0 + lL[b0 + 5][b0 + 1] * c1 + lL[b0 + 5][b0 + 2] * c2 + lL[b0 + 5][b0 + 3] * c3 +
             lL[b0 + 5][b0 + 4] * c4);
    if (6 > lane)
      c6 = -(lL[b0 + 6][b0 + 0] * c0 + lL[b0 + 6][b0 + 1] * c1 + lL[b0 + 6][b0 + 2] * c2 + lL[b0 + 6][b0 + 3] * c3 +
             lL[b0 + 6][b0 + 4] * c4 + lL[b0 + 6][b0 + 5] * c5);
    if (7 > lane)
      c7 = -(lL[b0 + 7][b0 + 0] * c0 + lL[b0 + 7][b0 + 1] * c1 + lL[b0 + 7][b0 + 2] * c2 + lL[b0 + 7][b0 + 3] * c3 +
             lL[b0 + 7][b0 + 4] * c4 + lL[b0 + 7][b0 + 5] * c5 + lL[b0 + 7][b0 + 6] * c6);
    // Each lane still needs coefficients in columns that other lanes replace.
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 1) lL[b0 + 1][b0 + lane] = c1;
    if (lane < 2) lL[b0 + 2][b0 + lane] = c2;
    if (lane < 3) lL[b0 + 3][b0 + lane] = c3;
    if (lane < 4) lL[b0 + 4][b0 + lane] = c4;
    if (lane < 5) lL[b0 + 5][b0 + lane] = c5;
    if (lane < 6) lL[b0 + 6][b0 + lane] = c6;
    if (lane < 7) lL[b0 + 7][b0 + lane] = c7;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (sg < 4) {
    const uint b = sg * 16, l8 = lane & 7, r_l = b + 8 + (lane >> 3);
    const float4 aL = (float4)(lL[r_l][b + l8], lL[r_l + 2][b + l8], lL[r_l + 4][b + l8], lL[r_l + 6][b + l8]);
    const float8 bT0 = (lane < 8)
                           ? (float8)(lL[b + 0][b + lane], lL[b + 1][b + lane], lL[b + 2][b + lane], lL[b + 3][b + lane],
                                      lL[b + 4][b + lane], lL[b + 5][b + lane], lL[b + 6][b + lane], lL[b + 7][b + lane])
                           : (float8)(0.0f);
    const float8 zv = xmx_dpas_tf32(aL, bT0, (float8)(0.0f));
    if (lane < 8) GDN_STORE_F8_SLM_COL(lTmp, sg * 8, lane, zv);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg < 4) {
    const uint b = sg * 16, l8 = lane & 7, r_t = b + 8 + (lane >> 3), z0 = sg * 8;
    const float4 aT1 = (float4)(lL[r_t][b + 8 + l8], lL[r_t + 2][b + 8 + l8], lL[r_t + 4][b + 8 + l8],
                                lL[r_t + 6][b + 8 + l8]);
    const float8 bZ = (lane < 8)
                          ? (float8)(lTmp[z0 + 0][lane], lTmp[z0 + 1][lane], lTmp[z0 + 2][lane], lTmp[z0 + 3][lane],
                                     lTmp[z0 + 4][lane], lTmp[z0 + 5][lane], lTmp[z0 + 6][lane], lTmp[z0 + 7][lane])
                          : (float8)(0.0f);
    const float8 tv = -xmx_dpas_tf32(aT1, bZ, (float8)(0.0f));
    if (lane < 8) GDN_STORE_F8_SLM_COL(lL, b + 8, b + lane, tv);
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (sg < 4) {
    const uint blk = (sg >> 1) * 32, rp = (sg & 1) * 8, z_off = (sg >> 1) * 16;
    float8 zv = (float8)(0.0f);
    for (uint kk = 0; kk < 16; kk += 8) {
      const uint r_l = blk + 16 + rp + (lane >> 3), c_l = blk + kk + (lane & 7);
      const float4 aL = (float4)(lL[r_l][c_l], lL[r_l + 2][c_l], lL[r_l + 4][c_l], lL[r_l + 6][c_l]);
      const float8 bT0 = (float8)(lL[blk + kk + 0][blk + lane], lL[blk + kk + 1][blk + lane],
                                  lL[blk + kk + 2][blk + lane], lL[blk + kk + 3][blk + lane],
                                  lL[blk + kk + 4][blk + lane], lL[blk + kk + 5][blk + lane],
                                  lL[blk + kk + 6][blk + lane], lL[blk + kk + 7][blk + lane]);
      zv = xmx_dpas_tf32(aL, bT0, zv);
    }
    GDN_STORE_F8_SLM_COL(lTmp, z_off + rp, lane, zv);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg < 4) {
    const uint blk = (sg >> 1) * 32, rp = (sg & 1) * 8, z_off = (sg >> 1) * 16;
    float8 tv = (float8)(0.0f);
    for (uint kk = 0; kk < 16; kk += 8) {
      const uint r_t = blk + 16 + rp + (lane >> 3), c_t = blk + 16 + kk + (lane & 7);
      const float4 aT1 = (float4)(lL[r_t][c_t], lL[r_t + 2][c_t], lL[r_t + 4][c_t], lL[r_t + 6][c_t]);
      const float8 bZ = (float8)(lTmp[z_off + kk + 0][lane], lTmp[z_off + kk + 1][lane],
                                 lTmp[z_off + kk + 2][lane], lTmp[z_off + kk + 3][lane],
                                 lTmp[z_off + kk + 4][lane], lTmp[z_off + kk + 5][lane],
                                 lTmp[z_off + kk + 6][lane], lTmp[z_off + kk + 7][lane]);
      tv = xmx_dpas_tf32(aT1, bZ, tv);
    }
    GDN_STORE_F8_SLM_COL(lL, blk + 16 + rp, blk + lane, -tv);
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  {
    const uint rp = (sg >> 1) * 8, cp = (sg & 1) * 16;
    float8 zv = (float8)(0.0f);
    for (uint kk = 0; kk < 32; kk += 8) {
      const uint r_l = 32 + rp + (lane >> 3), c_l = kk + (lane & 7);
      const float4 aL = (float4)(lL[r_l][c_l], lL[r_l + 2][c_l], lL[r_l + 4][c_l], lL[r_l + 6][c_l]);
      const float8 bT0 = (float8)(lL[kk + 0][cp + lane], lL[kk + 1][cp + lane],
                                  lL[kk + 2][cp + lane], lL[kk + 3][cp + lane],
                                  lL[kk + 4][cp + lane], lL[kk + 5][cp + lane],
                                  lL[kk + 6][cp + lane], lL[kk + 7][cp + lane]);
      zv = xmx_dpas_tf32(aL, bT0, zv);
    }
    GDN_STORE_F8_SLM_COL(lTmp, rp, cp + lane, zv);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  {
    const uint rp = (sg >> 1) * 8, cp = (sg & 1) * 16;
    float8 tv = (float8)(0.0f);
    for (uint kk = 0; kk < 32; kk += 8) {
      const uint r_t = 32 + rp + (lane >> 3), c_t = 32 + kk + (lane & 7);
      const float4 aT1 = (float4)(lL[r_t][c_t], lL[r_t + 2][c_t], lL[r_t + 4][c_t], lL[r_t + 6][c_t]);
      const float8 bZ = (float8)(lTmp[kk + 0][cp + lane], lTmp[kk + 1][cp + lane],
                                 lTmp[kk + 2][cp + lane], lTmp[kk + 3][cp + lane],
                                 lTmp[kk + 4][cp + lane], lTmp[kk + 5][cp + lane],
                                 lTmp[kk + 6][cp + lane], lTmp[kk + 7][cp + lane]);
      tv = xmx_dpas_tf32(aT1, bZ, tv);
    }
    GDN_STORE_F8_SLM_COL(lL, 32 + rp, cp + lane, -tv);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

#endif
