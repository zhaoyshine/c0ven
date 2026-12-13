// The up projection and hc_mix in one, on the ALUs (ALCHEMIST_PREF_ON): the scalar twin of layer.cl's hc_up_mix_xmx,
// 16-lane sub-groups reading W with block reads and the 320 bf16 values of a row from local memory.
#include "a8.h"
#include "builtins.h"
#include "layout.h"
#include "math.h"

#if Q_HC_LR != 320
#error "hc_up_mix_hpg reads a row's 320 values at 0, 128 and 256"
#endif
#if Q_HC != 4
#error "hc_up_mix_hpg sums four streams a value (Q_HC_MEAN is 1 / 4)"
#endif
#if Q_EMBD % 32 != 0
#error "hc_up_mix_hpg's work-group covers 32 of the Q_EMBD values"
#endif

// A tile of 8 rows: their 320 values, n and xs take 10 KB of local memory, which leaves the card room for several
// work-groups. One pass over a step's 16 rows would take 20 KB and cost 5% at one row, for the 1% a second read of the
// weights costs at 16 (experiments/alchemist/hc-down-scalar/README.md).
#define UP_TILE 8

// W is read with block reads, where lane i of a 16-lane sub-group holds p[16 j + i] (builtins.h); the row's bf16 values
// are read the same way out of local memory, so the 16-value groups pair up.
// A work-group's sub-groups write 32 values of x, 32 / sub-groups each: a value's 4 streams in stream order, then
// hc_mix's sum. Also bf16 into xb (rows Q_EMBD apart) and as a8 into xa (rows Q_EMBD + Q_EMBD / 8 bytes apart).
// Groups (Q_EMBD / 32), 256.
REQD_SG __kernel void hc_up_mix_hpg(__global const ushort *W, __global const ushort *lrb, __global const float *n,
                                    __global const StepPlan *plan, __global float *x, __global uchar *xa,
                                    __global ushort *xb) {
  __local uint lru[UP_TILE][Q_HC_LR / 2];
  __local float ns[UP_TILE][Q_HC][32];
  __local float xs[UP_TILE][32];
  const uint g = get_group_id(0), sg = sg_id(), nsg = get_num_sub_groups(), lane = sg_lane();
  const uint lid = get_local_id(0), lsz = get_local_size(0), ntok = plan->nrows, per_sg = 32u / nsg;
  for (uint t0 = 0; t0 < ntok; t0 += UP_TILE) {
    const uint tm = min((uint)UP_TILE, ntok - t0);
    const uint total = tm * (Q_HC_LR / 2);
    __global const uint *src = (__global const uint *)(lrb + (ulong)t0 * Q_HC_LR);
    for (uint idx = lid; idx < total; idx += lsz) lru[idx / (Q_HC_LR / 2)][idx % (Q_HC_LR / 2)] = src[idx];
    const uint ntotal = tm * Q_HC * 32u;
    for (uint idx = lid; idx < ntotal; idx += lsz) {
      const uint ms = idx >> 5, j = idx & 31u, m = ms / Q_HC, s = ms % Q_HC;
      ns[m][s][j] = n[(ulong)(t0 + m) * Q_HC_DIM + (ulong)s * Q_EMBD + g * 32u + j];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint vi = 0; vi < per_sg; vi++) {
      const uint local_i = sg * per_sg + vi;
      const uint i = g * 32u + local_i;
      for (uint s = 0; s < Q_HC; s++) {
        __global const ushort *wrow = W + ((ulong)i * Q_HC + s) * Q_HC_LR;
        float a[UP_TILE];
        {
          const uint4 w0 = intel_sub_group_block_read4((__global const uint *)wrow);
          const float f0 = as_float(w0.s0 << 16), f1 = as_float(w0.s0 & 0xffff0000u);
          const float f2 = as_float(w0.s1 << 16), f3 = as_float(w0.s1 & 0xffff0000u);
          const float f4 = as_float(w0.s2 << 16), f5 = as_float(w0.s2 & 0xffff0000u);
          const float f6 = as_float(w0.s3 << 16), f7 = as_float(w0.s3 & 0xffff0000u);
          __attribute__((opencl_unroll_hint)) for (uint m = 0; m < UP_TILE; m++) {
            if (m >= tm) break;
            __local const uint *lm = lru[m];
            const uint u0 = lm[lane], u1 = lm[16 + lane], u2 = lm[32 + lane], u3 = lm[48 + lane];
            const float p0 = fma(f0, as_float(u0 << 16), f1 * as_float(u0 & 0xffff0000u));
            const float p1 = fma(f2, as_float(u1 << 16), f3 * as_float(u1 & 0xffff0000u));
            const float p2 = fma(f4, as_float(u2 << 16), f5 * as_float(u2 & 0xffff0000u));
            const float p3 = fma(f6, as_float(u3 << 16), f7 * as_float(u3 & 0xffff0000u));
            a[m] = (p0 + p1) + (p2 + p3);
          }
        }
        {
          const uint4 w1 = intel_sub_group_block_read4((__global const uint *)(wrow + 128));
          const float f0 = as_float(w1.s0 << 16), f1 = as_float(w1.s0 & 0xffff0000u);
          const float f2 = as_float(w1.s1 << 16), f3 = as_float(w1.s1 & 0xffff0000u);
          const float f4 = as_float(w1.s2 << 16), f5 = as_float(w1.s2 & 0xffff0000u);
          const float f6 = as_float(w1.s3 << 16), f7 = as_float(w1.s3 & 0xffff0000u);
          __attribute__((opencl_unroll_hint)) for (uint m = 0; m < UP_TILE; m++) {
            if (m >= tm) break;
            __local const uint *lm = lru[m];
            const uint u0 = lm[64 + lane], u1 = lm[80 + lane], u2 = lm[96 + lane], u3 = lm[112 + lane];
            const float p0 = fma(f0, as_float(u0 << 16), f1 * as_float(u0 & 0xffff0000u));
            const float p1 = fma(f2, as_float(u1 << 16), f3 * as_float(u1 & 0xffff0000u));
            const float p2 = fma(f4, as_float(u2 << 16), f5 * as_float(u2 & 0xffff0000u));
            const float p3 = fma(f6, as_float(u3 << 16), f7 * as_float(u3 & 0xffff0000u));
            a[m] += (p0 + p1) + (p2 + p3);
          }
        }
        {
          const uint2 w2 = intel_sub_group_block_read2((__global const uint *)(wrow + 256));
          const float f0 = as_float(w2.s0 << 16), f1 = as_float(w2.s0 & 0xffff0000u);
          const float f2 = as_float(w2.s1 << 16), f3 = as_float(w2.s1 & 0xffff0000u);
          __attribute__((opencl_unroll_hint)) for (uint m = 0; m < UP_TILE; m++) {
            if (m >= tm) break;
            __local const uint *lm = lru[m];
            const uint u0 = lm[128 + lane], u1 = lm[144 + lane];
            const float p0 = fma(f0, as_float(u0 << 16), f1 * as_float(u0 & 0xffff0000u));
            const float p1 = fma(f2, as_float(u1 << 16), f3 * as_float(u1 & 0xffff0000u));
            const float av = sg_sum(a[m] + (p0 + p1));
            if (lane == 0) {
              const float term = ns[m][s][local_i] * sigmoid(av);
              xs[m][local_i] = s == 0 ? term : xs[m][local_i] + term;
            }
          }
        }
      }
      if (lane == 0) {
        __attribute__((opencl_unroll_hint)) for (uint m = 0; m < UP_TILE; m++) {
          if (m >= tm) break;
          const float out_v = xs[m][local_i] * Q_HC_MEAN;
          const uint row = t0 + m;
          x[(ulong)row * Q_EMBD + i] = out_v;
          xb[(ulong)row * Q_EMBD + i] = f32_to_bf16(out_v);
          xs[m][local_i] = out_v;
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint m = sg; m < tm; m += nsg)
      a8_store(vload2(lane, xs[m]), xa + (ulong)(t0 + m) * (Q_EMBD + Q_EMBD / 8), Q_EMBD, g);
    if (t0 + UP_TILE < ntok) barrier(CLK_LOCAL_MEM_FENCE);
  }
}
