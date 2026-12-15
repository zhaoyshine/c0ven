// ALCHEMIST_PREF_ON's df_attn (kernels/models/qwen4exp/dflash.cl): a sub-group scores one cell of a block's split,
// its 128 values read in one sub-group block read, each lane's eight multiplied into every pair the block's rows
// make. The interface, the grid and the split's later stages are the upstream kernel's.
//
// A reduction for every pair costs more than the reads it saves, so four pairs' sums reduce together: 2.05x the
// upstream kernel's time at a block of one row, 1.10x at the six a fork's five drafts make, and 0.96x at the eight a
// client asking for seven drafts makes (experiments/alchemist/df-attn-sg/README.md).
#include "builtins.h"
#include "layout.h"
#include "math.h"
#include "step.h"

#define DF_SPLIT 64
#define DF_SPLITS ((DF_WINDOW + STEP_MAX_RUN + DF_SPLIT - 1) / DF_SPLIT)  // a block's: its rows are at most a run's
#define DF_PART (DF_D + 2)
#define DF_GQA (DF_H / DF_KV)
#define DF_PAIRS (STEP_MAX_RUN * DF_GQA)

// Four pairs' sums reduce together: lane l holds the cell's values DF_D / SG_SIZE apart, one sub-group block read,
// and a butterfly over the 16 lanes' partial sums. A reduction for each pair costs more than the reads it saves
// (experiments/alchemist/df-attn-sg/README.md).
REQD_SG __kernel void df_attn_hpg(__global const float *Q, __global const float *rk, __global const float *rv, uint nq,
                                  uint nkv, __global const DraftPlan *plan, __global float *part) {
  __local float q[DF_PAIRS][DF_D], p[DF_PAIRS][DF_SPLIT];
  const uint c = get_group_id(0), b0 = get_group_id(1), s = get_group_id(2), d = get_local_id(0);
  if (b0 >= plan->nrows || plan->rows[b0].row0 != b0) return;
  const uint nb = plan->rows[b0].n, lo = plan->rows[b0].lo, np = nb * DF_GQA;
  const uint n = plan->rows[b0].pos + nb - lo, i0 = s * DF_SPLIT;
  if (i0 >= n) return;
  const uint m = min((uint)DF_SPLIT, n - i0);
  // Pairs past the block's are zero, so every loop below runs a fixed count and its arrays stay in registers.
  for (uint j = 0; j < DF_PAIRS; j++)
    q[j][d] = j < np ? Q[((ulong)(b0 + j / DF_GQA) * nq + c * DF_GQA + j % DF_GQA) * DF_D + d] : 0.0f;
  barrier(CLK_LOCAL_MEM_FENCE);
  const ulong base = (ulong)plan->rows[b0].slot * DF_RING;
  const uint lane = sg_lane(), sg = sg_id(), nsg = get_num_sub_groups();
  const float scale = 0.08838834764831845f;  // 1 / sqrt(DF_D)
  {
    for (uint i = sg; i < m; i += nsg) {
      const uint at = lo + i0 + i;
      const float8 kv = sg_read_f32_8(rk + ((base + at % DF_RING) * nkv + c) * DF_D);
      for (uint j0 = 0; j0 < np; j0 += 4) {
        float4 sc = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint k = 0; k < 4 && j0 + k < np; k++) {
          float a0 = kv.s0 * q[j0 + k][lane], a1 = kv.s1 * q[j0 + k][SG_SIZE + lane];
          float a2 = kv.s2 * q[j0 + k][2 * SG_SIZE + lane], a3 = kv.s3 * q[j0 + k][3 * SG_SIZE + lane];
          a0 = fma(kv.s4, q[j0 + k][4 * SG_SIZE + lane], a0);
          a1 = fma(kv.s5, q[j0 + k][5 * SG_SIZE + lane], a1);
          a2 = fma(kv.s6, q[j0 + k][6 * SG_SIZE + lane], a2);
          a3 = fma(kv.s7, q[j0 + k][7 * SG_SIZE + lane], a3);
          sc[k] = (a0 + a1) + (a2 + a3);
        }
        for (uint st = SG_SIZE / 2; st > 0; st /= 2) sc += intel_sub_group_shuffle_xor(sc, st);
        if (lane == 0)
          for (uint k = 0; k < 4 && j0 + k < np; k++)
            p[j0 + k][i] = at >= plan->rows[b0 + (j0 + k) / DF_GQA].lo ? sc[k] * scale : -INFINITY;
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint j = sg; j < np; j += nsg) {
    float mx = -INFINITY;
    for (uint i = lane; i < m; i += SG_SIZE) mx = fmax(mx, p[j][i]);
    mx = sub_group_reduce_max(mx);
    float sum = 0.0f;
    for (uint i = lane; i < m; i += SG_SIZE) {
      float e = mx == -INFINITY ? 0.0f : exp(p[j][i] - mx);  // a split wholly before the row's window weighs 0
      p[j][i] = e;
      sum += e;
    }
    sum = sub_group_reduce_add(sum);
    if (lane == 0) {
      __global float *po = part + (((ulong)(b0 + j / DF_GQA) * nq + c * DF_GQA + j % DF_GQA) * DF_SPLITS + s) * DF_PART;
      po[DF_D] = mx;
      po[DF_D + 1] = sum;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  // p of pairs past the block's is never written: zero it here, as their sums are never read.
  for (uint j = np + sg; j < DF_PAIRS; j += nsg)
    for (uint i = lane; i < DF_SPLIT; i += SG_SIZE) p[j][i] = 0.0f;
  barrier(CLK_LOCAL_MEM_FENCE);
  float acc[DF_PAIRS];
  __attribute__((opencl_unroll_hint)) for (uint j = 0; j < DF_PAIRS; j++) acc[j] = 0.0f;
  // Four cells at a time: one local read of each pair's weights for four values of V.
  uint i = 0;
  for (; i + 4 <= m; i += 4) {
    float4 v;
    v.x = rv[((base + (lo + i0 + i) % DF_RING) * nkv + c) * DF_D + d];
    v.y = rv[((base + (lo + i0 + i + 1) % DF_RING) * nkv + c) * DF_D + d];
    v.z = rv[((base + (lo + i0 + i + 2) % DF_RING) * nkv + c) * DF_D + d];
    v.w = rv[((base + (lo + i0 + i + 3) % DF_RING) * nkv + c) * DF_D + d];
    __attribute__((opencl_unroll_hint)) for (uint j = 0; j < DF_PAIRS; j++) acc[j] += dot(vload4(0, &p[j][i]), v);
  }
  for (; i < m; i++) {
    const float v = rv[((base + (lo + i0 + i) % DF_RING) * nkv + c) * DF_D + d];
    __attribute__((opencl_unroll_hint)) for (uint j = 0; j < DF_PAIRS; j++) acc[j] += p[j][i] * v;
  }
  __attribute__((opencl_unroll_hint)) for (uint j = 0; j < DF_PAIRS; j++)
    if (j < np) part[(((ulong)(b0 + j / DF_GQA) * nq + c * DF_GQA + j % DF_GQA) * DF_SPLITS + s) * DF_PART + d] = acc[j];
}
