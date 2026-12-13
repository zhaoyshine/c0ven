// DFlash 2 block drafting for Qwen4-35B-A3B.
#include "builtins.h"
#include "layout.h"
#include "step.h"

#include "math.h"

// Copy eight BF16 channels per lane as one aligned sub-group block. A feature is the mixed attention
// input of the layer following target k, already in BF16 for the projections.
#if Q_EMBD % DF_FEAT_TILE || DF_FEAT_TILE != 64 * 8
#error "feature copies take whole work-groups of 64 lanes, eight channels each"
#endif
static inline void df_copy_feat(__global const ushort *x, __global ushort *out) {
  const uint i = get_group_id(0) * DF_FEAT_TILE + sg_id() * SG_SIZE * 8;
  sg_write_us8(out + i, sg_read_us8(x + i));
}

REQD_SG __kernel void df_feat(__global const ushort *x, uint k, __global const StepPlan *plan, __global ushort *out) {
  const uint r = get_group_id(1);
  if (r < plan->nrows)
    df_copy_feat(x + (ulong)r * Q_EMBD, out + (ulong)r * DF_FEAT + k * Q_EMBD);
}

// Each run keeps its last STEP_MAX_RUN rows. Only the card that owns prompt row t writes it.
REQD_SG __kernel void p_df_feat(__global const ushort *x, __global const PromptPlan *runs, uint k, uint r0, uint r1,
                                __global ushort *out) {
  const uint z = get_group_id(2), j = get_group_id(1);
  const uint n = runs[z].n, m = min(n, (uint)STEP_MAX_RUN);
  if (j >= m) return;
  const uint t = runs[z].row0 + n - m + j;
  if (t < r0 || t >= r1) return;
  df_copy_feat(x + (ulong)t * Q_EMBD, out + ((ulong)z * STEP_MAX_RUN + j) * DF_FEAT + k * Q_EMBD);
}

// Norms, convolution and rotary preparation for a block drafter.
// RMS norm of row r with weight w (no +1): into out and as bf16 into outb, each when not null. Groups (width), 256.
__kernel void df_norm(__global const float *x, __global const float *w, __global const DraftPlan *plan,
                      __global float *out, __global ushort *outb) {
  __local float red[64];
  uint r = get_group_id(0);
  if (r >= plan->nrows) return;
  __global const float *xr = x + (ulong)r * Q_EMBD;
  float ss = 0.0f;
  for (uint i = get_local_id(0); i < Q_EMBD; i += get_local_size(0)) ss += xr[i] * xr[i];
  ss = wg_sum(ss, red);
  float rs = rsqrt(ss / (float)Q_EMBD + DF_EPS);
  for (uint i = get_local_id(0); i < Q_EMBD; i += get_local_size(0)) {
    float v = xr[i] * rs * w[i];
    if (out) out[(ulong)r * Q_EMBD + i] = v;
    if (outb) outb[(ulong)r * Q_EMBD + i] = f32_to_bf16(v);
  }
}

// The final norm of the rows the head reads, each into its place there (DraftRow.head). Groups (width), 256.
__kernel void df_norm_head(__global const float *x, __global const float *w, __global const DraftPlan *plan,
                           __global float *out) {
  __local float red[64];
  uint r = get_group_id(0);
  if (r >= plan->nrows || plan->rows[r].head == DRAFT_NO_HEAD) return;
  __global const float *xr = x + (ulong)r * Q_EMBD;
  float ss = 0.0f;
  for (uint i = get_local_id(0); i < Q_EMBD; i += get_local_size(0)) ss += xr[i] * xr[i];
  ss = wg_sum(ss, red);
  float rs = rsqrt(ss / (float)Q_EMBD + DF_EPS);
  __global float *o = out + (ulong)plan->rows[r].head * Q_EMBD;
  for (uint i = get_local_id(0); i < Q_EMBD; i += get_local_size(0)) o[i] = xr[i] * rs * w[i];
}

// One set of a convolution's taps over the block's rows: y_t = sum_o (base[set][o] + dyn_t[set][o][group]) x_{t-o},
// where x_{t-1} is zero at a block's first row. dyn rows hold DF_KP weights, set-major, then tap, then group; base is
// [set][tap][Q_EMBD]. A tap's rows of x are read whole, so out may not be x. Groups (Q_EMBD / 64, width), 64.
static inline float df_tap(__global const float *x, __global const float *dyn, uint set, __global const float *base,
                           __global const DraftPlan *plan, uint t, uint ch) {
  __global const float *d = dyn + (ulong)t * DF_KP + set * (DF_KP / 2);
  const uint g = ch / DF_GROUP;
  float y = (base[(2 * set) * Q_EMBD + ch] + d[g]) * x[(ulong)t * Q_EMBD + ch];
  if (t > plan->rows[t].row0)
    y += (base[(2 * set + 1) * Q_EMBD + ch] + d[DF_KP / 4 + g]) * x[(ulong)(t - 1) * Q_EMBD + ch];
  return y;
}

// The convolution before a sublayer (set 0): into out and as bf16 into outb. Groups (Q_EMBD / 64, width), 64.
__kernel void df_conv(__global const float *x, __global const float *dyn, __global const float *base,
                      __global const DraftPlan *plan, __global float *out, __global ushort *outb) {
  uint ch = get_global_id(0), t = get_group_id(1);
  if (t >= plan->nrows) return;
  float y = df_tap(x, dyn, 0, base, plan, t, ch);
  out[(ulong)t * Q_EMBD + ch] = y;
  outb[(ulong)t * Q_EMBD + ch] = f32_to_bf16(y);
}

// After an exchange: the sublayer's output is the cards' partial sums added in card order (P: ncards blocks of
// STEP_MAX_ROWS rows); the convolution after it (set 1), then the residual h += it. Groups (Q_EMBD / 64, width), 64.
__kernel void df_finish(__global const float *P, uint ncards, __global const float *dyn, __global const float *base,
                        __global const DraftPlan *plan, __global float *h) {
  uint ch = get_global_id(0), t = get_group_id(1);
  if (t >= plan->nrows) return;
  __global const float *d = dyn + (ulong)t * DF_KP + DF_KP / 2;
  const uint g = ch / DF_GROUP;
  float a = 0.0f;
  for (uint c = 0; c < ncards; c++) a += P[((ulong)c * STEP_MAX_ROWS + t) * Q_EMBD + ch];
  float y = (base[2 * Q_EMBD + ch] + d[g]) * a;
  if (t > plan->rows[t].row0) {
    float b = 0.0f;
    for (uint c = 0; c < ncards; c++) b += P[((ulong)c * STEP_MAX_ROWS + t - 1) * Q_EMBD + ch];
    y += (base[3 * Q_EMBD + ch] + d[DF_KP / 4 + g]) * b;
  }
  h[(ulong)t * Q_EMBD + ch] += y;
}

// Rotary embedding over a whole head, pairs (i, i + 64), angle pos * base^(-2i / 128), as Qwen3's rotate_half.
static inline float df_rope(__local const float *x, uint d, uint pos) {
  uint i = d % (DF_D / 2);
  float theta = (float)pos * pow(DF_ROPE_BASE, -2.0f * (float)i / (float)DF_D);
  float c = cos(theta), s = sin(theta);
  return d < DF_D / 2 ? x[i] * c - x[i + DF_D / 2] * s : x[i] * s + x[i + DF_D / 2] * c;
}

// Q rows hold nq heads, K and V rows nkv heads, of DF_D, each row ld floats after the one before. Work-groups
// [0, nq) norm and rotate the queries into Qout (rows of nq heads); [nq, nq + nkv) norm and rotate the keys and store
// keys and values in the slot's ring at the row's position. Groups (nq + nkv, width), DF_D.
__kernel void df_prep(__global const float *Q, __global const float *K, __global const float *V, uint ld,
                      __global float *Qout, __global const float *qn, __global const float *kn, uint nq, uint nkv,
                      __global half *rk, __global half *rv, __global const DraftPlan *plan) {
  __local float x[DF_D], red[64];
  uint g = get_group_id(0), r = get_group_id(1), d = get_local_id(0);
  if (r >= plan->nrows || plan->rows[r].slot == DRAFT_NO_SLOT) return;
  const uint pos = plan->rows[r].pos;
  const bool is_q = g < nq;
  float v = is_q ? Q[(ulong)r * ld + g * DF_D + d] : K[(ulong)r * ld + (g - nq) * DF_D + d];
  float ss = wg_sum(v * v, red);
  x[d] = v * rsqrt(ss / (float)DF_D + DF_EPS) * (is_q ? qn[d] : kn[d]);
  barrier(CLK_LOCAL_MEM_FENCE);
  float y = df_rope(x, d, pos);
  if (is_q) {
    Qout[((ulong)r * nq + g) * DF_D + d] = y;
    return;
  }
  const uint c = g - nq;
  const ulong cell = ((ulong)plan->rows[r].slot * DF_RING + pos % DF_RING) * nkv + c;
  vstore_half_rte(y, cell * DF_D + d, rk);
  vstore_half_rte(V[(ulong)r * ld + c * DF_D + d], cell * DF_D + d, rv);
}

// One work-group scores a DF_SPLIT slice of the ring for four query heads and all the rows of a block.
// The tile covers half a KV head's eight query heads. Each row sees positions from its own lo
// through its own pos when plan->causal is set, or through the block's last otherwise.
// Groups (nq / DF_ATTN_HEADS, width, DF_SPLITS), DF_D.
#define DF_GQA (DF_H / DF_KV)
#if DF_GQA % DF_ATTN_HEADS
#error "a KV head must cover whole query-head tiles"
#endif
#define DF_PAIRS (STEP_MAX_RUN * DF_ATTN_HEADS)
#if DF_D != 2 * DF_SPLIT
#error "df_attn's work-items score a split's cells in two halves of the pairs"
#endif
REQD_SG __kernel void df_attn(__global const float *Q, __global const half *rk, __global const half *rv, uint nq,
                              uint nkv, __global const DraftPlan *plan, __global float *part) {
  __local float q[DF_PAIRS][DF_D], p[DF_PAIRS][DF_SPLIT];
  const uint tile = get_group_id(0), c = tile / (DF_GQA / DF_ATTN_HEADS), h0 = tile * DF_ATTN_HEADS;
  const uint b0 = get_group_id(1), s = get_group_id(2), d = get_local_id(0);
  if (b0 >= plan->nrows || plan->rows[b0].row0 != b0) return;
  const uint nb = plan->rows[b0].n, lo = plan->rows[b0].lo, np = nb * DF_ATTN_HEADS;
  const uint n = plan->rows[b0].pos + nb - lo, i0 = s * DF_SPLIT;
  if (i0 >= n) return;
  const uint m = min((uint)DF_SPLIT, n - i0);
  // Pairs past the block's are zero, so every loop below runs a fixed count and its arrays stay in registers.
  for (uint j = 0; j < DF_PAIRS; j++)
    q[j][d] = j < np ? Q[((ulong)(b0 + j / DF_ATTN_HEADS) * nq + h0 + j % DF_ATTN_HEADS) * DF_D + d] : 0.0f;
  barrier(CLK_LOCAL_MEM_FENCE);
  const ulong base = (ulong)plan->rows[b0].slot * DF_RING;
  const uint lane = sg_lane(), sg = sg_id(), nsg = get_num_sub_groups();
  const float scale = 0.08838834764831845f;  // 1 / sqrt(DF_D)
  {
    // Work-item d scores cell d % DF_SPLIT against half the pairs on its own: no reduction across work-items.
    const uint i = d % DF_SPLIT, j0 = d / DF_SPLIT * (DF_PAIRS / 2), at = lo + i0 + i;
    float sc[DF_PAIRS / 2];
    __attribute__((opencl_unroll_hint)) for (uint k = 0; k < DF_PAIRS / 2; k++) sc[k] = 0.0f;
    if (i < m) {
      __global const half *kr = rk + ((base + at % DF_RING) * nkv + c) * DF_D;
      for (uint e = 0; e < DF_D; e += 16) {
        const float16 kv = vload_half16(0, kr + e);
        __attribute__((opencl_unroll_hint)) for (uint k = 0; k < DF_PAIRS / 2; k++) {
          const float16 qv = vload16(0, &q[j0 + k][e]);
          sc[k] += dot(kv.s0123, qv.s0123) + dot(kv.s4567, qv.s4567) + dot(kv.s89ab, qv.s89ab) +
                   dot(kv.scdef, qv.scdef);
        }
      }
      __attribute__((opencl_unroll_hint)) for (uint k = 0; k < DF_PAIRS / 2; k++)
        if (j0 + k < np) {
          const DraftRow row = plan->rows[b0 + (j0 + k) / DF_ATTN_HEADS];
          const bool ok = at >= row.lo && (!plan->causal || at <= row.pos);
          p[j0 + k][i] = ok ? sc[k] * scale : -INFINITY;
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
      __global float *po = part + (((ulong)(b0 + j / DF_ATTN_HEADS) * nq + h0 + j % DF_ATTN_HEADS) * DF_SPLITS + s) * DF_PART;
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
    v.x = vload_half(((base + (lo + i0 + i) % DF_RING) * nkv + c) * DF_D + d, rv);
    v.y = vload_half(((base + (lo + i0 + i + 1) % DF_RING) * nkv + c) * DF_D + d, rv);
    v.z = vload_half(((base + (lo + i0 + i + 2) % DF_RING) * nkv + c) * DF_D + d, rv);
    v.w = vload_half(((base + (lo + i0 + i + 3) % DF_RING) * nkv + c) * DF_D + d, rv);
    __attribute__((opencl_unroll_hint)) for (uint j = 0; j < DF_PAIRS; j++) acc[j] += dot(vload4(0, &p[j][i]), v);
  }
  for (; i < m; i++) {
    const float v = vload_half(((base + (lo + i0 + i) % DF_RING) * nkv + c) * DF_D + d, rv);
    __attribute__((opencl_unroll_hint)) for (uint j = 0; j < DF_PAIRS; j++) acc[j] += p[j][i] * v;
  }
  __attribute__((opencl_unroll_hint)) for (uint j = 0; j < DF_PAIRS; j++)
    if (j < np) part[(((ulong)(b0 + j / DF_ATTN_HEADS) * nq + h0 + j % DF_ATTN_HEADS) * DF_SPLITS + s) * DF_PART + d] = acc[j];
}

// df_attn's splits combined in order: into out and as bf16 into outb (rows nq DF_D apart). The splits are the
// block's, from its first row's lo. Groups (nq, width), DF_D.
__kernel void df_merge(uint nq, __global const DraftPlan *plan, __global const float *part, __global float *out,
                       __global ushort *outb) {
  const uint lh = get_group_id(0), r = get_group_id(1), d = get_local_id(0);
  if (r >= plan->nrows) return;
  const uint b0 = plan->rows[r].row0;
  const uint n = plan->rows[b0].pos + plan->rows[b0].n - plan->rows[b0].lo, ns = (n + DF_SPLIT - 1) / DF_SPLIT;
  __global const float *pt = part + ((ulong)r * nq + lh) * DF_SPLITS * DF_PART;
  float mx = -INFINITY;
  for (uint s = 0; s < ns; s++) mx = fmax(mx, pt[s * DF_PART + DF_D]);
  float acc = 0.0f, sum = 0.0f;
  for (uint s = 0; s < ns; s++) {
    const float ms = pt[s * DF_PART + DF_D];
    const float f = ms == -INFINITY ? 0.0f : exp(ms - mx);
    acc += f * pt[s * DF_PART + d];
    sum += f * pt[s * DF_PART + DF_D + 1];
  }
  const float y = acc / sum;
  out[((ulong)r * nq + lh) * DF_D + d] = y;
  outb[((ulong)r * nq + lh) * DF_D + d] = f32_to_bf16(y);
}

// silu(g) u as bf16, rows of n; gu's rows hold g, then u. Groups (ceil(n / 64), width), 64.
__kernel void df_swiglu(__global const float *gu, uint n, __global const DraftPlan *plan, __global ushort *outb) {
  uint i = get_global_id(0), t = get_group_id(1);
  if (t >= plan->nrows || i >= n) return;
  outb[(ulong)t * n + i] = f32_to_bf16(silu(gu[(ulong)t * 2 * n + i]) * gu[(ulong)t * 2 * n + n + i]);
}
