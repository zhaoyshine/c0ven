// Experiment: df_attn with one sub-group a cell and the cell read in one block read, beside the upstream kernel
// (kernels/models/qwen4exp/dflash.cl:162-238) for the times and the error. See README.md.
#include "builtins.h"
#include "layout.h"
#include "math.h"
#include "step.h"

#define DF_SPLIT 64
#define DF_SPLITS ((DF_WINDOW + STEP_MAX_RUN + DF_SPLIT - 1) / DF_SPLIT)
#define DF_PART (DF_D + 2)
#define DF_GQA (DF_H / DF_KV)
#define DF_PAIRS (STEP_MAX_RUN * DF_GQA)
#if DF_D != 2 * DF_SPLIT
#error "df_attn's work-items score a split's cells in two halves of the pairs"
#endif

// The upstream kernel, as dflash.cl has it.
REQD_SG __kernel void df_attn(__global const float *Q, __global const float *rk, __global const float *rv, uint nq,
                              uint nkv, __global const DraftPlan *plan, __global float *part) {
  __local float q[DF_PAIRS][DF_D], p[DF_PAIRS][DF_SPLIT];
  const uint c = get_group_id(0), b0 = get_group_id(1), s = get_group_id(2), d = get_local_id(0);
  if (b0 >= plan->nrows || plan->rows[b0].row0 != b0) return;
  const uint nb = plan->rows[b0].n, lo = plan->rows[b0].lo, np = nb * DF_GQA;
  const uint n = plan->rows[b0].pos + nb - lo, i0 = s * DF_SPLIT;
  if (i0 >= n) return;
  const uint m = min((uint)DF_SPLIT, n - i0);
  for (uint j = 0; j < DF_PAIRS; j++)
    q[j][d] = j < np ? Q[((ulong)(b0 + j / DF_GQA) * nq + c * DF_GQA + j % DF_GQA) * DF_D + d] : 0.0f;
  barrier(CLK_LOCAL_MEM_FENCE);
  const ulong base = (ulong)plan->rows[b0].slot * DF_RING;
  const uint lane = sg_lane(), sg = sg_id(), nsg = get_num_sub_groups();
  const float scale = 0.08838834764831845f;
  {
    const uint i = d % DF_SPLIT, j0 = d / DF_SPLIT * (DF_PAIRS / 2), at = lo + i0 + i;
    float sc[DF_PAIRS / 2];
    __attribute__((opencl_unroll_hint)) for (uint k = 0; k < DF_PAIRS / 2; k++) sc[k] = 0.0f;
    if (i < m) {
      __global const float *kr = rk + ((base + at % DF_RING) * nkv + c) * DF_D;
      for (uint e = 0; e < DF_D; e += 16) {
        const float16 kv = vload16(0, kr + e);
        __attribute__((opencl_unroll_hint)) for (uint k = 0; k < DF_PAIRS / 2; k++) {
          const float16 qv = vload16(0, &q[j0 + k][e]);
          sc[k] += dot(kv.s0123, qv.s0123) + dot(kv.s4567, qv.s4567) + dot(kv.s89ab, qv.s89ab) +
                   dot(kv.scdef, qv.scdef);
        }
      }
      __attribute__((opencl_unroll_hint)) for (uint k = 0; k < DF_PAIRS / 2; k++)
        if (j0 + k < np) p[j0 + k][i] = at >= plan->rows[b0 + (j0 + k) / DF_GQA].lo ? sc[k] * scale : -INFINITY;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint j = sg; j < np; j += nsg) {
    float mx = -INFINITY;
    for (uint i = lane; i < m; i += SG_SIZE) mx = fmax(mx, p[j][i]);
    mx = sub_group_reduce_max(mx);
    float sum = 0.0f;
    for (uint i = lane; i < m; i += SG_SIZE) {
      float e = mx == -INFINITY ? 0.0f : exp(p[j][i] - mx);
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
  for (uint j = np + sg; j < DF_PAIRS; j += nsg)
    for (uint i = lane; i < DF_SPLIT; i += SG_SIZE) p[j][i] = 0.0f;
  barrier(CLK_LOCAL_MEM_FENCE);
  float acc[DF_PAIRS];
  __attribute__((opencl_unroll_hint)) for (uint j = 0; j < DF_PAIRS; j++) acc[j] = 0.0f;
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

// The fork's with the next cell's read issued before this one's scores, so the read's latency is the previous
// cell's work.
REQD_SG __kernel void df_attn_sg2(__global const float *Q, __global const float *rk, __global const float *rv, uint nq,
                                  uint nkv, __global const DraftPlan *plan, __global float *part) {
  __local float q[DF_PAIRS][DF_D], p[DF_PAIRS][DF_SPLIT];
  const uint c = get_group_id(0), b0 = get_group_id(1), s = get_group_id(2), d = get_local_id(0);
  if (b0 >= plan->nrows || plan->rows[b0].row0 != b0) return;
  const uint nb = plan->rows[b0].n, lo = plan->rows[b0].lo, np = nb * DF_GQA;
  const uint n = plan->rows[b0].pos + nb - lo, i0 = s * DF_SPLIT;
  if (i0 >= n) return;
  const uint m = min((uint)DF_SPLIT, n - i0);
  for (uint j = 0; j < DF_PAIRS; j++)
    q[j][d] = j < np ? Q[((ulong)(b0 + j / DF_GQA) * nq + c * DF_GQA + j % DF_GQA) * DF_D + d] : 0.0f;
  barrier(CLK_LOCAL_MEM_FENCE);
  const ulong base = (ulong)plan->rows[b0].slot * DF_RING;
  const uint lane = sg_lane(), sg = sg_id(), nsg = get_num_sub_groups();
  const float scale = 0.08838834764831845f;
  {
    float8 kv = sg_read_f32_8(rk + ((base + (lo + i0 + sg) % DF_RING) * nkv + c) * DF_D);
    for (uint i = sg; i < m; i += nsg) {
      const uint at = lo + i0 + i;
      const float8 next = i + nsg < m ? sg_read_f32_8(rk + ((base + (at + nsg) % DF_RING) * nkv + c) * DF_D) : kv;
      __attribute__((opencl_unroll_hint)) for (uint j = 0; j < DF_PAIRS; j++) {
        if (j >= np) break;
        float a0 = kv.s0 * q[j][lane], a1 = kv.s1 * q[j][SG_SIZE + lane];
        float a2 = kv.s2 * q[j][2 * SG_SIZE + lane], a3 = kv.s3 * q[j][3 * SG_SIZE + lane];
        a0 = fma(kv.s4, q[j][4 * SG_SIZE + lane], a0);
        a1 = fma(kv.s5, q[j][5 * SG_SIZE + lane], a1);
        a2 = fma(kv.s6, q[j][6 * SG_SIZE + lane], a2);
        a3 = fma(kv.s7, q[j][7 * SG_SIZE + lane], a3);
        const float sc = sub_group_reduce_add((a0 + a1) + (a2 + a3));
        if (lane == 0) p[j][i] = at >= plan->rows[b0 + j / DF_GQA].lo ? sc * scale : -INFINITY;
      }
      kv = next;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint j = sg; j < np; j += nsg) {
    float mx = -INFINITY;
    for (uint i = lane; i < m; i += SG_SIZE) mx = fmax(mx, p[j][i]);
    mx = sub_group_reduce_max(mx);
    float sum = 0.0f;
    for (uint i = lane; i < m; i += SG_SIZE) {
      float e = mx == -INFINITY ? 0.0f : exp(p[j][i] - mx);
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
  for (uint j = np + sg; j < DF_PAIRS; j += nsg)
    for (uint i = lane; i < DF_SPLIT; i += SG_SIZE) p[j][i] = 0.0f;
  barrier(CLK_LOCAL_MEM_FENCE);
  float acc[DF_PAIRS];
  __attribute__((opencl_unroll_hint)) for (uint j = 0; j < DF_PAIRS; j++) acc[j] = 0.0f;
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

// The fork's: a sub-group scores one cell, its 128 values read in one block read (8 a lane), each lane's eight
// multiplied into every pair of the block, the lanes' sums reduced. The split's later stages are the upstream's.
REQD_SG __kernel void df_attn_sg(__global const float *Q, __global const float *rk, __global const float *rv, uint nq,
                                 uint nkv, __global const DraftPlan *plan, __global float *part) {
  __local float q[DF_PAIRS][DF_D], p[DF_PAIRS][DF_SPLIT];
  const uint c = get_group_id(0), b0 = get_group_id(1), s = get_group_id(2), d = get_local_id(0);
  if (b0 >= plan->nrows || plan->rows[b0].row0 != b0) return;
  const uint nb = plan->rows[b0].n, lo = plan->rows[b0].lo, np = nb * DF_GQA;
  const uint n = plan->rows[b0].pos + nb - lo, i0 = s * DF_SPLIT;
  if (i0 >= n) return;
  const uint m = min((uint)DF_SPLIT, n - i0);
  for (uint j = 0; j < DF_PAIRS; j++)
    q[j][d] = j < np ? Q[((ulong)(b0 + j / DF_GQA) * nq + c * DF_GQA + j % DF_GQA) * DF_D + d] : 0.0f;
  barrier(CLK_LOCAL_MEM_FENCE);
  const ulong base = (ulong)plan->rows[b0].slot * DF_RING;
  const uint lane = sg_lane(), sg = sg_id(), nsg = get_num_sub_groups();
  const float scale = 0.08838834764831845f;
  {
    // Lane l holds the cell's values 16 e + l, e of 8: the same elements the pair's row of q holds at those places.
    for (uint i = sg; i < m; i += nsg) {
      const uint at = lo + i0 + i;
      const float8 kv = sg_read_f32_8(rk + ((base + at % DF_RING) * nkv + c) * DF_D);
      __attribute__((opencl_unroll_hint)) for (uint j = 0; j < DF_PAIRS; j++) {
        if (j >= np) break;
        float a0 = kv.s0 * q[j][lane], a1 = kv.s1 * q[j][SG_SIZE + lane];
        float a2 = kv.s2 * q[j][2 * SG_SIZE + lane], a3 = kv.s3 * q[j][3 * SG_SIZE + lane];
        a0 = fma(kv.s4, q[j][4 * SG_SIZE + lane], a0);
        a1 = fma(kv.s5, q[j][5 * SG_SIZE + lane], a1);
        a2 = fma(kv.s6, q[j][6 * SG_SIZE + lane], a2);
        a3 = fma(kv.s7, q[j][7 * SG_SIZE + lane], a3);
        const float sc = sub_group_reduce_add((a0 + a1) + (a2 + a3));
        if (lane == 0) p[j][i] = at >= plan->rows[b0 + j / DF_GQA].lo ? sc * scale : -INFINITY;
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
      float e = mx == -INFINITY ? 0.0f : exp(p[j][i] - mx);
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
  for (uint j = np + sg; j < DF_PAIRS; j += nsg)
    for (uint i = lane; i < DF_SPLIT; i += SG_SIZE) p[j][i] = 0.0f;
  barrier(CLK_LOCAL_MEM_FENCE);
  float acc[DF_PAIRS];
  __attribute__((opencl_unroll_hint)) for (uint j = 0; j < DF_PAIRS; j++) acc[j] = 0.0f;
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

// The fork's with four pairs' sums reduced in one butterfly: a reduce's latency chain, not its instructions, is what
// the per-pair reduction costs.
REQD_SG __kernel void df_attn_sg3(__global const float *Q, __global const float *rk, __global const float *rv, uint nq,
                                  uint nkv, __global const DraftPlan *plan, __global float *part) {
  __local float q[DF_PAIRS][DF_D], p[DF_PAIRS][DF_SPLIT];
  const uint c = get_group_id(0), b0 = get_group_id(1), s = get_group_id(2), d = get_local_id(0);
  if (b0 >= plan->nrows || plan->rows[b0].row0 != b0) return;
  const uint nb = plan->rows[b0].n, lo = plan->rows[b0].lo, np = nb * DF_GQA;
  const uint n = plan->rows[b0].pos + nb - lo, i0 = s * DF_SPLIT;
  if (i0 >= n) return;
  const uint m = min((uint)DF_SPLIT, n - i0);
  for (uint j = 0; j < DF_PAIRS; j++)
    q[j][d] = j < np ? Q[((ulong)(b0 + j / DF_GQA) * nq + c * DF_GQA + j % DF_GQA) * DF_D + d] : 0.0f;
  barrier(CLK_LOCAL_MEM_FENCE);
  const ulong base = (ulong)plan->rows[b0].slot * DF_RING;
  const uint lane = sg_lane(), sg = sg_id(), nsg = get_num_sub_groups();
  const float scale = 0.08838834764831845f;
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
      float e = mx == -INFINITY ? 0.0f : exp(p[j][i] - mx);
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
  for (uint j = np + sg; j < DF_PAIRS; j += nsg)
    for (uint i = lane; i < DF_SPLIT; i += SG_SIZE) p[j][i] = 0.0f;
  barrier(CLK_LOCAL_MEM_FENCE);
  float acc[DF_PAIRS];
  __attribute__((opencl_unroll_hint)) for (uint j = 0; j < DF_PAIRS; j++) acc[j] = 0.0f;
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

// The fork's with eight pairs' sums reduced in one butterfly: the widest the reduction goes without spilling.
REQD_SG __kernel void df_attn_sg4(__global const float *Q, __global const float *rk, __global const float *rv, uint nq,
                                  uint nkv, __global const DraftPlan *plan, __global float *part) {
  __local float q[DF_PAIRS][DF_D], p[DF_PAIRS][DF_SPLIT];
  const uint c = get_group_id(0), b0 = get_group_id(1), s = get_group_id(2), d = get_local_id(0);
  if (b0 >= plan->nrows || plan->rows[b0].row0 != b0) return;
  const uint nb = plan->rows[b0].n, lo = plan->rows[b0].lo, np = nb * DF_GQA;
  const uint n = plan->rows[b0].pos + nb - lo, i0 = s * DF_SPLIT;
  if (i0 >= n) return;
  const uint m = min((uint)DF_SPLIT, n - i0);
  for (uint j = 0; j < DF_PAIRS; j++)
    q[j][d] = j < np ? Q[((ulong)(b0 + j / DF_GQA) * nq + c * DF_GQA + j % DF_GQA) * DF_D + d] : 0.0f;
  barrier(CLK_LOCAL_MEM_FENCE);
  const ulong base = (ulong)plan->rows[b0].slot * DF_RING;
  const uint lane = sg_lane(), sg = sg_id(), nsg = get_num_sub_groups();
  const float scale = 0.08838834764831845f;
  {
    for (uint i = sg; i < m; i += nsg) {
      const uint at = lo + i0 + i;
      const float8 kv = sg_read_f32_8(rk + ((base + at % DF_RING) * nkv + c) * DF_D);
      for (uint j0 = 0; j0 < np; j0 += 8) {
        float8 sc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint k = 0; k < 8 && j0 + k < np; k++) {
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
          for (uint k = 0; k < 8 && j0 + k < np; k++)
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
      float e = mx == -INFINITY ? 0.0f : exp(p[j][i] - mx);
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
  for (uint j = np + sg; j < DF_PAIRS; j += nsg)
    for (uint i = lane; i < DF_SPLIT; i += SG_SIZE) p[j][i] = 0.0f;
  barrier(CLK_LOCAL_MEM_FENCE);
  float acc[DF_PAIRS];
  __attribute__((opencl_unroll_hint)) for (uint j = 0; j < DF_PAIRS; j++) acc[j] = 0.0f;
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
