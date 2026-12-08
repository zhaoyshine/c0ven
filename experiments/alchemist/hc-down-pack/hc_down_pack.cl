// Experiment: hc_down's 324x10240 bf16 product reads DPAS-packed B tiles, K split eight ways; see README.md.
#include "builtins.h"
#include "math.h"
#include "step.h"
#include "xmx.h"

#define HC_DOWN_SPLIT 8
#define HC_DOWN_TILES (STEP_ROWS / 8)

static inline int8 hc_down_load_b(__global const ushort *Wp, ulong off) {
  return as_int8(vload8(0, (__global const int *)(Wp + off)));
}

REQD_XMX_SG __kernel void hc_down_pack_partial(__global const ushort *Wp, uint N, uint K, __global const ushort *xb,
                                               __global const uint *ntok_p, __global float *part) {
  const uint lane = sg_lane();
  const uint ntiles = (N + XMX_LANES - 1) / XMX_LANES;
  const uint task = get_group_id(0), nt = task % ntiles, q = task / ntiles;
  const uint Ks = K / 16, kc = K / HC_DOWN_SPLIT, k0 = q * kc, n0 = nt * XMX_LANES, ntok = *ntok_p;
  const uint tiles = (ntok + 7) / 8;
  float8 acc[HC_DOWN_TILES];
  __attribute__((opencl_unroll_hint)) for (uint t = 0; t < HC_DOWN_TILES; t++) acc[t] = (float8)0.0f;
  for (uint k = k0; k < k0 + kc; k += 16) {
    const int8 b = hc_down_load_b(Wp, (ulong)(nt * Ks + (k >> 4)) * XMX_LANES * 16 + lane * 16);
    __attribute__((opencl_unroll_hint)) for (uint t = 0; t < HC_DOWN_TILES; t++) {
      if (t < tiles) {
        const xmx_a_t a = xmx_load_a8(xb, K, ntok, k, 8 * t);
        acc[t] = xmx_dpas_bf16(a, b, acc[t]);
      }
    }
  }
  const uint n = n0 + lane;
  if (n >= N) return;
  __attribute__((opencl_unroll_hint)) for (uint t = 0; t < HC_DOWN_TILES; t++) {
    if (t >= tiles) break;
    float r[8];
    vstore8(acc[t], 0, r);
    for (uint m = 0; m < 8 && 8 * t + m < ntok; m++) part[(ulong)(q * ntok + 8 * t + m) * N + n] = r[m];
  }
}

REQD_XMX_SG __kernel void hc_down_pack_partial_soa(__global const uint *Wp, uint N, uint K,
                                                   __global const ushort *xb, __global const uint *ntok_p,
                                                   __global float *part) {
  const uint lane = sg_lane();
  const uint ntiles = (N + XMX_LANES - 1) / XMX_LANES;
  const uint task = get_group_id(0), nt = task % ntiles, q = task / ntiles;
  const uint Ks = K / 16, kc = K / HC_DOWN_SPLIT, k0 = q * kc, n0 = nt * XMX_LANES, ntok = *ntok_p;
  const uint tiles = (ntok + 7) / 8;
  float8 acc[HC_DOWN_TILES];
  __attribute__((opencl_unroll_hint)) for (uint t = 0; t < HC_DOWN_TILES; t++) acc[t] = (float8)0.0f;
  for (uint k = k0; k < k0 + kc; k += 16) {
    const int8 b = as_int8(intel_sub_group_block_read8(Wp + (ulong)(nt * Ks + (k >> 4)) * (XMX_LANES * 8)));
    __attribute__((opencl_unroll_hint)) for (uint t = 0; t < HC_DOWN_TILES; t++) {
      if (t < tiles) {
        const xmx_a_t a = xmx_load_a8(xb, K, ntok, k, 8 * t);
        acc[t] = xmx_dpas_bf16(a, b, acc[t]);
      }
    }
  }
  const uint n = n0 + lane;
  if (n >= N) return;
  __attribute__((opencl_unroll_hint)) for (uint t = 0; t < HC_DOWN_TILES; t++) {
    if (t >= tiles) break;
    float r[8];
    vstore8(acc[t], 0, r);
    for (uint m = 0; m < 8 && 8 * t + m < ntok; m++) part[(ulong)(q * ntok + 8 * t + m) * N + n] = r[m];
  }
}

__kernel void hc_down_pack_reduce(__global const float *part, uint N, __global const uint *ntok_p, uint y_stride,
                                  uint mode, float scale, uint post_rows, __global float *y) {
  const uint n = get_global_id(0);
  if (n >= N) return;
  const uint ntok = *ntok_p;
  for (uint row = 0; row < ntok; row++) {
    float v = 0.0f;
    for (uint q = 0; q < HC_DOWN_SPLIT; q++) v += part[(ulong)(q * ntok + row) * N + n];
    if (n < post_rows) {
      v *= scale;
      if (mode == 1) v = silu(v);
      if (mode == 2) v = sigmoid(v);
    }
    y[(ulong)row * y_stride + n] = v;
  }
}
