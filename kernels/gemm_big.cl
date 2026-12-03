// The prompt path's products on the Alchemist XMX units at a work-group's tile of 128 tokens by 128 rows: a
// sub-group of 8 computes 32 tokens by 32 rows (2 column groups of 16), and 4 column sub-groups by 4 token
// sub-groups make the work-group. Operands arrive in the DPAS layout (kernels/pack.cl, dequant_f16_p) and are
// double-buffered in local memory so each byte is read from L2 once per work-group.
// M = *ntok tokens (at most mrows), N rows of W, K columns (a multiple of 32). Y: f32, or fp16 when yhalf.
#include "builtins.h"

#include "dg2.h"
#ifdef BIG_BF16
#define BIG_DPAS dpas8_bf16
#else
#define BIG_DPAS dpas8_f16
#endif

#define BTM 32                       // tokens a sub-group
#define BNC 2                        // 16-row groups a sub-group (32 rows)
#define BTG (BTM / 8)                // 8-token DPAS groups a sub-group
#define BNH (2 * BNC)                // 8-row DPAS blocks a sub-group
#define BKC 32                       // K values a stage of local memory
#define BAX 128                      // tokens a work-group
#define BBX 128                      // rows a work-group
#define BKA (BKC / 16)               // 16-value K steps a stage
#define BAG (BAX / 8)                // 8-token groups a work-group
#define BCG (BBX / 8)                // 8-row groups a work-group
#define BAW (BAG * BKA * 64)         // words of A a stage
#define BBW (BCG * BKA * 64)         // words of B a stage

static inline float post(float x, uint mode) {
  if (mode == 1) return x / (1.0f + exp(-x));
  if (mode == 2) return 1.0f / (1.0f + exp(-x));
  return x;
}

// Operands in the DPAS layout (word 8 c + lane: component c of lane l): A [token group][K / 16 step][64],
// B [row group][step][64]. band > 0 walks bands of `band` column blocks across all token blocks for L2 reuse of Wp.
__attribute__((intel_reqd_sub_group_size(SG8))) __kernel void gemm_big_p(
    __global const uint *restrict Wp, __global const uint *restrict Xp, uint N, uint K, __global const uint *restrict ntok,
    __global ushort *restrict Y, uint ldy, uint yhalf, uint mode, float scale, uint nblk,
    __global ushort *restrict Y2, uint mrows, uint band) {
  const uint lane = get_sub_group_local_id();
  const uint sx = get_local_id(0) / SG8;
  const uint sy = get_local_id(1);
  const uint sid = sy * (get_local_size(0) / SG8) + sx;
  const uint nsg = (get_local_size(0) / SG8) * get_local_size(1);
  const uint g = get_group_id(0);
  uint cb, row;
  if (band) {
    const uint tb = (mrows + BAX - 1) / BAX;
    const uint b = g / (band * tb), rem = g % (band * tb), w = min(band, nblk - b * band);
    cb = b * band + rem % w;
    row = rem / w;
  } else {
    cb = g % nblk;
    row = g / nblk;
  }
  const uint T = min(*ntok, mrows);
  const uint m0 = row * BAX, n0 = cb * BBX;
  if (m0 >= T || n0 >= N) return;
  const uint ksteps = (K + 15) / 16;
  const uint mag_a = (T + 7) / 8, mag_b = (N + 7) / 8;  // active packed groups
  __local uint la[2][BAW];
  __local uint lb[2][BBW];
  float8 acc[BTG][BNH];
#pragma unroll
  for (uint t = 0; t < BTG; t++)
#pragma unroll
    for (uint h = 0; h < BNH; h++) acc[t][h] = (float8)0.0f;
#define BIGP_STAGE(buf, k0)                                                                       \
  {                                                                                               \
    for (uint u = sid; u < BAW / 64; u += nsg) {                                                  \
      const uint tg = u / BKA, kb = u % BKA, ga = m0 / 8 + tg;                                    \
      const uint8 v = ga < mag_a                                                                    \
                          ? intel_sub_group_block_read8(Xp + ((size_t)min(ga, mag_a - 1) * ksteps + (k0) / 16 + kb) * 64) \
                          : (uint8)(0);                                                           \
      intel_sub_group_block_write8(la[buf] + u * 64, v);                                \
    }                                                                                             \
    for (uint u = sid; u < BBW / 64; u += nsg) {                                                  \
      const uint cg = u / BKA, kb = u % BKA, gb = n0 / 8 + cg;                                    \
      const uint8 v = gb < mag_b                                                                    \
                          ? intel_sub_group_block_read8(Wp + ((size_t)min(gb, mag_b - 1) * ksteps + (k0) / 16 + kb) * 64) \
                          : (uint8)(0);                                                           \
      intel_sub_group_block_write8(lb[buf] + u * 64, v);                                \
    }                                                                                             \
  }
  const uint stages = (K + BKC - 1) / BKC;
  BIGP_STAGE(0, 0)
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint s = 0; s < stages; s++) {
    const uint cur = s & 1;
    if (s + 1 < stages) BIGP_STAGE(cur ^ 1, (s + 1) * BKC)
#pragma unroll
    for (uint kb = 0; kb < BKA; kb++) {
      int8 b[BNH];
#pragma unroll
      for (uint h = 0; h < BNH; h++)
        b[h] = as_int8(intel_sub_group_block_read8(lb[cur] + ((sx * BNH + h) * BKA + kb) * 64));
#pragma unroll
      for (uint t = 0; t < BTG; t++) {
        const int8 a = as_int8(intel_sub_group_block_read8(la[cur] + ((sy * BTG + t) * BKA + kb) * 64));
#pragma unroll
        for (uint h = 0; h < BNH; h++) acc[t][h] = BIG_DPAS(a, b[h], acc[t][h]);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
#pragma unroll
  for (uint t = 0; t < BTG; t++) {
#pragma unroll
    for (uint h = 0; h < BNH; h++) {
      const uint nb = n0 + sx * (16 * BNC) + h * SG8;  // the block's first row
      const uint n = nb + lane;
      float r[8];
      vstore8(acc[t][h], 0, r);
      for (uint m = 0; m < 8; m++) r[m] = post(r[m] * scale, mode);
      ushort hv[8];
      if (yhalf)
        for (uint m = 0; m < 8; m++) hv[m] = as_ushort(convert_half(r[m]));
      const bool y_blk16 = yhalf && (ldy % SG8 == 0) && (((ulong)Y % 16) == 0) && (nb + SG8 <= N);
      const bool y_blk32 = !yhalf && (ldy % SG8 == 0) && (((ulong)Y % 16) == 0) && (nb + SG8 <= N);
      for (uint m = 0; m < 8; m++) {
        const uint tt = m0 + sy * BTM + t * 8 + m;
        if (tt >= T) break;
        if (y_blk16) {
          intel_sub_group_block_write_us(Y + (ulong)tt * ldy + nb, hv[m]);
        } else if (y_blk32) {
          intel_sub_group_block_write((__global uint *)Y + (ulong)tt * ldy + nb, as_uint(r[m]));
        } else if (n < N) {
          if (yhalf)
            Y[(ulong)tt * ldy + n] = hv[m];
          else
            ((__global float *)Y)[(ulong)tt * ldy + n] = r[m];
        }
      }
      // The other card's copy: 8 lanes of 2 bytes a block write when the rows and the buffer allow it (gemm's rule),
      // a value a lane otherwise.
      if (Y2 && yhalf) {
        if (ldy % SG8 == 0 && ((ulong)Y2 % 16) == 0 && nb + SG8 <= N) {
          for (uint m = 0; m < 8; m++) {
            const uint tt = m0 + sy * BTM + t * 8 + m;
            if (tt >= T) break;
            intel_sub_group_block_write_us(Y2 + (ulong)tt * ldy + nb, hv[m]);
          }
        } else if (n < N) {
          for (uint m = 0; m < 8; m++) {
            const uint tt = m0 + sy * BTM + t * 8 + m;
            if (tt >= T) break;
            Y2[(ulong)tt * ldy + n] = hv[m];
          }
        }
      }
    }
  }
}
