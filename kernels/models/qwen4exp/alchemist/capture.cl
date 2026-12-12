// ALCHEMIST_DEBUG's first-hit capture: scan a mixer's partial and the indexer's cells, then copy the hit row's
// attention and indexer inputs before the layer reuses them. The layout is core/models/qwen4exp/alchemist/capture.h.
#include "builtins.h"
#include "alchemist/capture.h"
#include "layout.h"
#include "plan.h"
#include "sync.h"
#include "topk.h"

#define CAP_WG 256

static inline void cap_min(__global uint *p, uint v) {
  uint old = *p;
  while (v < old) {
    uint prev = atomic_cmpxchg(p, old, v);
    if (prev == old) return;
    old = prev;
  }
}

static inline void cap_or(__global uint *p, uint v) {
  uint old = *p;
  while ((old & v) != v) {
    uint prev = atomic_cmpxchg(p, old, old | v);
    if (prev == old) return;
    old = prev;
  }
}

static inline int cap_bad(ushort h) { return (h & 0x7c00u) == 0x7c00u; }

__kernel void capture_scan(__global const ushort *part, uint embd, uint r0, uint r1, __global uint *hit,
                           __global const ushort *pex, uint pex_dim) {
  if (hit[4]) return;
  uint row = r0 + get_group_id(0), lid = get_local_id(0);
  if (row >= r1) return;
  uint best = 0xffffffffu;
  for (uint d = lid; d < embd; d += CAP_WG) {
    ushort h = part[(ulong)row * embd + d];
    if (cap_bad(h)) best = min(best, (row << 16) | d);
  }
  if (best != 0xffffffffu) {
    cap_or(&hit[0], CAP_PARTIAL);
    cap_min(&hit[1], best);
  }
  if (pex) {
    svm_acquire_fence();
    uint hbest = 0xffffffffu, lim = min(embd, pex_dim);
    for (uint d = lid; d < lim; d += CAP_WG) {
      ushort h = pex[(ulong)row * embd + d];
      if (cap_bad(h)) hbest = min(hbest, (row << 16) | d);
    }
    if (hbest != 0xffffffffu) {
      cap_or(&hit[0], CAP_HOST);
      cap_min(&hit[2], hbest);
    }
  }
}

__kernel void capture_cells(__global const uint *cells, __global const uint *ncells, uint r0, uint r1,
                            __global const PromptPlan *runs, uint max_ctx, __global uint *hit) {
  if (hit[4]) return;
  uint row = r0 + get_group_id(0), lid = get_local_id(0);
  if (row >= r1) return;
  uint ri = 0;
  while (ri + 1 < PROMPT_MAX_RUNS && row >= runs[ri].row0 + runs[ri].n) ri++;
  if (row < runs[ri].row0 || row - runs[ri].row0 >= runs[ri].n) return;
  uint nkv = runs[ri].pos0 + (row - runs[ri].row0) + 1;
  uint n = ncells[row];
  if (n == 0) {
    cap_or(&hit[0], CAP_CELLS_ZERO);
    cap_min(&hit[3], row << 16);
  }
  uint bad = 0xffffffffu, lim = min(n, (uint)Q_IDX_CELLS);
  for (uint i = lid; i < lim; i += CAP_WG) {
    uint c = cells[(ulong)row * Q_IDX_CELLS + i];
    if (c >= nkv || c >= max_ctx) bad = min(bad, (row << 16) | (i & 0xffffu));
  }
  if (bad != 0xffffffffu) {
    cap_or(&hit[0], CAP_CELLS);
    cap_min(&hit[3], bad);
  }
}

#ifdef ENGINE_HPG
#define CAP_IDX_SG REQD_SG
#else
#define CAP_IDX_SG
#endif

CAP_IDX_SG __kernel void p_idx_merge_dbg(__global const uint *c0, __global const uint *c1, __global const PromptPlan *runs,
                                         __global float *merged_all, __global uint *blocks_all,
                                         __global float *bscores_all, __global uint *cells_all, __global uint *ncells,
                                         __global uint *status) {
  __local uint hist[TOPK_HIST];
  __local uint scan[TOPK_WG];
  __local uint mb[2 * (Q_IDX_BLOCKS + 1)];
  __local uint sb[2][Q_IDX_BLOCKS + 1];
  uint t = get_group_id(0), lid = get_local_id(0);
  RUN_OF_ROW(t)
  t += pp->row0;
  uint nkv = pp->pos0 + t - pp->row0 + 1;
  __global uint *cells = cells_all + (ulong)t * Q_IDX_CELLS;
  if (nkv <= Q_IDX_CELLS) {
    for (uint i = lid; i < nkv; i += TOPK_WG) cells[i] = i;
    if (lid == 0) ncells[t] = nkv;
    return;
  }
  __global const uint *lists[2] = {c0 + (ulong)t * CAP_CAND, c1 ? c1 + (ulong)t * CAP_CAND : 0};
  const uint C = c1 ? 2 : 1;
  __global float *merged = merged_all + (ulong)t * 2 * (Q_IDX_BLOCKS + 1);
  uint total = 0;
  for (uint k = 0; k < C; k++) total += lists[k][0];
  for (uint k = 0; k < C; k++) {
    __global const uint *ck = lists[k];
    uint nk = ck[0];
    for (uint i = lid; i < nk; i += TOPK_WG) {
      uint b = ck[2 + 2 * i], at = i;
      sb[k][i] = b;
      if (C > 1) {
        __global const uint *co = lists[1 - k];
        uint lo = 0, hi = co[0];
        while (lo < hi) {
          uint mid = (lo + hi) / 2;
          if (co[2 + 2 * mid] < b) lo = mid + 1;
          else hi = mid;
        }
        at += lo;
      }
      mb[at] = b;
      merged[at] = as_float(ck[3 + 2 * i]);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
  if (lid == 0) {
    uint n0 = lists[0][0], n1 = C > 1 ? lists[1][0] : 0;
    uint s0 = 1, s1 = 1, i0 = 0xffffu, i1 = 0xffffu;
    for (uint i = 1; i < n0; i++)
      if (sb[0][i] <= sb[0][i - 1]) {
        s0 = 0;
        if (i0 == 0xffffu) i0 = i;
      }
    for (uint i = 1; i < n1; i++)
      if (sb[1][i] <= sb[1][i - 1]) {
        s1 = 0;
        if (i1 == 0xffffu) i1 = i;
      }
    status[(ulong)t * 4 + 0] = n0;
    status[(ulong)t * 4 + 1] = n1;
    status[(ulong)t * 4 + 2] = s0 | (s1 << 1);
    status[(ulong)t * 4 + 3] = i0 | (i1 << 16);
  }
  __global uint *blocks = blocks_all + (ulong)t * (Q_IDX_BLOCKS + 1);
  __global float *bscores = bscores_all + (ulong)t * (Q_IDX_BLOCKS + 1);
  uint nb = nkv / Q_IDX_BLOCK, tail = nkv - nb * Q_IDX_BLOCK;
  uint extra = Q_IDX_CELLS - Q_IDX_TOPK - tail;
  uint want = Q_IDX_BLOCKS + (extra > 0 ? 1 : 0);
  topk_select(merged, total, want, blocks, bscores, hist, scan);
  barrier(CLK_GLOBAL_MEM_FENCE);
  for (uint i = lid; i < want; i += TOPK_WG) blocks[i] = mb[blocks[i]];
  barrier(CLK_GLOBAL_MEM_FENCE);
  uint worst = want;
  if (extra > 0) {
    const float s = lid < want ? bscores[lid] : INFINITY;
    const float least = work_group_reduce_min(s);
    worst = work_group_reduce_max(lid < want && s == least ? lid : 0u);
  }
  for (uint i = lid; i < want; i += TOPK_WG) {
    uint b = blocks[i];
    if (i == worst) {
      for (uint k = 0; k < extra; k++) cells[Q_IDX_TOPK + k] = 4 * b + k;
    } else {
      uint at = i < worst ? 4 * i : 4 * (i - 1);
      for (uint k = 0; k < Q_IDX_BLOCK; k++) cells[at + k] = 4 * b + k;
    }
  }
  if (lid < tail) cells[Q_IDX_TOPK + extra + lid] = nb * Q_IDX_BLOCK + lid;
  if (lid == 0) ncells[t] = Q_IDX_CELLS;
}

static inline void cap_copy_u32(__global const uint *src, __global uint *dst, uint n, uint lid, uint wg) {
  for (uint i = lid; i < n; i += wg) dst[i] = src[i];
}

static inline void cap_copy_f32(__global const float *src, __global float *dst, uint n, uint lid, uint wg) {
  for (uint i = lid; i < n; i += wg) dst[i] = src[i];
}

static inline void cap_copy_u16(__global const ushort *src, __global ushort *dst, uint n, uint lid, uint wg) {
  for (uint i = lid; i < n; i += wg) dst[i] = src[i];
}

__kernel void capture_dump(
    __global uint *hit, __global CaptureMeta *meta, __global const uint *status, __global const uint *cells,
    __global const uint *ncells, __global const uint *cand0, __global const uint *cand1, __global const ushort *qt,
    __global const float *Q, __global const ushort *o16, __global const ushort *live16,
    __global const ushort *part, __global const ushort *pex,
    __global const ushort *kh, __global const ushort *vh, __global const uchar *khost, __global const uchar *vhost,
    __global const uint *ptab, __global const float *merged, __global const uint *blocks,
    __global const float *bscores, __global const float *R, __global const float *S, __global const PromptPlan *runs,
    __global uint *d_cells, __global uint *d_status, __global uint *d_cand0, __global uint *d_cand1,
    __global ushort *d_qt, __global float *d_Q, __global ushort *d_o16, __global ushort *d_o16_live,
    __global ushort *d_part, __global ushort *d_pex,
    __global ushort *d_kh, __global ushort *d_vh, __global uchar *d_khost, __global uchar *d_vhost,
    __global uint *d_ptab, __global uint *d_cellmap, __global float *d_merged, __global uint *d_blocks,
    __global float *d_bscores, __global float *d_R, __global float *d_S, CaptureArgs a) {
  __local uint lrow, ldim, ltrig;
  uint lid = get_local_id(0), wg = get_global_size(0);
  if (lid == 0) {
    ltrig = 0;
    uint t = hit[0];
    if (t & (CAP_PARTIAL | CAP_HOST | CAP_CELLS | CAP_CELLS_ZERO)) {
      uint old = atomic_xchg(&hit[4], 1u);
      if (old == 0) {
        uint packed = 0xffffffffu;
        if (t & CAP_PARTIAL) packed = min(packed, hit[1]);
        if (t & CAP_HOST) packed = min(packed, hit[2]);
        if (t & (CAP_CELLS | CAP_CELLS_ZERO)) packed = min(packed, hit[3]);
        if (packed != 0xffffffffu) {
          ltrig = t;
          lrow = packed >> 16;
          ldim = packed & 0xffffu;
        }
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (ltrig == 0 || (ltrig & CAP_DONE)) return;
  uint row = lrow, dim = ldim, trig = ltrig;
  uint ri = 0;
  while (ri + 1 < PROMPT_MAX_RUNS && row >= runs[ri].row0 + runs[ri].n) ri++;
  if (row < runs[ri].row0 || row - runs[ri].row0 >= runs[ri].n) return;
  uint pos0 = runs[ri].pos0, rn = runs[ri].n, slot = runs[ri].slot;
  uint nkv = pos0 + (row - runs[ri].row0) + 1;
  uint n = min(ncells[row], (uint)Q_IDX_CELLS);
  if (lid == 0) {
    meta->magic = 0;
    meta->trigger = trig;
    meta->layer = a.layer;
    meta->mixer = a.mixer;
    meta->row = row;
    meta->dim = dim;
    meta->bits = (row < a.rows) ? (uint)part[(ulong)row * a.embd + min(dim, a.embd - 1)] : 0;
    meta->ncells = ncells[row];
    meta->pos0 = pos0;
    meta->rows = a.rows;
    meta->slot = slot;
    meta->nkv = nkv;
    meta->max_ctx = a.max_ctx;
    meta->npp = a.npp;
    meta->kv_cells = a.kv_cells;
    if (nkv > Q_IDX_CELLS) {
      meta->st_n0 = status[(ulong)row * 4 + 0];
      meta->st_n1 = status[(ulong)row * 4 + 1];
      meta->st_flags = status[(ulong)row * 4 + 2];
      meta->st_inv = status[(ulong)row * 4 + 3];
    } else {
      meta->st_n0 = meta->st_n1 = meta->st_flags = meta->st_inv = 0xffffffffu;
    }
    meta->cell_bad = 0;
    meta->cell_zero = ncells[row] == 0;
    meta->kv_bad = 0;
    meta->host_bad = 0xffffffffu;
    meta->attn = a.attn;
    meta->lay_nq = a.nq;
    meta->lay_hp = a.hp;
    meta->lay_nkv = a.nkv;
    meta->lay_embd = a.embd;
    meta->lay_hc = a.hc_dim;
    meta->lay_s = a.s_stride;
    meta->lay_rows = a.rows;
  }
  cap_copy_u32(cells + (ulong)row * Q_IDX_CELLS, d_cells, Q_IDX_CELLS, lid, wg);
  if (nkv > Q_IDX_CELLS) {
    cap_copy_u32(status + (ulong)row * 4, d_status, 4, lid, wg);
  } else {
    for (uint i = lid; i < 4; i += wg) d_status[i] = 0;
  }
  cap_copy_u32(cand0 + (ulong)row * CAP_CAND, d_cand0, CAP_CAND, lid, wg);
  if (cand1) cap_copy_u32(cand1 + (ulong)row * CAP_CAND, d_cand1, CAP_CAND, lid, wg);
  cap_copy_u16(qt + (ulong)row * a.hp * Q_ATT_D, d_qt, a.hp * Q_ATT_D, lid, wg);
  cap_copy_f32(Q + (ulong)row * a.nq * 2 * Q_ATT_D, d_Q, a.nq * 2 * Q_ATT_D, lid, wg);
  cap_copy_u16(o16 + (ulong)row * a.o16_stride, d_o16, min(a.o16_stride, a.nq * Q_ATT_D), lid, wg);
  cap_copy_u16(live16 + (ulong)row * a.o16_stride, d_o16_live, min(a.o16_stride, a.nq * Q_ATT_D), lid, wg);
  cap_copy_u16(part + (ulong)row * a.embd, d_part, a.embd, lid, wg);
  svm_acquire_fence();
  cap_copy_u16(pex + (ulong)row * a.embd, d_pex, a.embd, lid, wg);
  cap_copy_f32(merged + (ulong)row * 2 * (Q_IDX_BLOCKS + 1), d_merged, 2 * (Q_IDX_BLOCKS + 1), lid, wg);
  cap_copy_u32(blocks + (ulong)row * (Q_IDX_BLOCKS + 1), d_blocks, Q_IDX_BLOCKS + 1, lid, wg);
  cap_copy_f32(bscores + (ulong)row * (Q_IDX_BLOCKS + 1), d_bscores, Q_IDX_BLOCKS + 1, lid, wg);
  cap_copy_f32(R + (ulong)row * a.hc_dim, d_R, a.hc_dim, lid, wg);
  if (S) cap_copy_f32(S + (ulong)slot * a.s_stride, d_S, a.s_stride, lid, wg);
  uint pbase = pos0 / KV_PAGE_CELLS, pend = (pos0 + rn) / KV_PAGE_CELLS;
  uint plen = min(pend - pbase + 1, a.npp > pbase ? a.npp - pbase : 0u);
  for (uint i = lid; i < plen; i += wg) d_ptab[i] = ptab[(ulong)slot * a.npp + pbase + i];
  uint kv_bad = 0;
  for (uint i = lid; i < n; i += wg) {
    uint cell = cells[(ulong)row * Q_IDX_CELLS + i];
    uint flags = 0, first = 0xffffffffu;
    uint page = 0xffffffffu, phys = 0xffffffffu;
    if (cell < a.max_ctx) {
      if (cell / KV_PAGE_CELLS < a.npp) {
        page = ptab[(ulong)slot * a.npp + cell / KV_PAGE_CELLS];
        phys = kv_cell(page, cell);
      }
      uint nv = a.nkv * Q_ATT_D;
      for (uint j = 0; j < nv; j++) {
        ushort hk = kh[(ulong)cell * nv + j];
        ushort hv = vh[(ulong)cell * nv + j];
        d_kh[(ulong)i * nv + j] = hk;
        d_vh[(ulong)i * nv + j] = hv;
        if (cap_bad(hk)) flags |= 1u;
        if (cap_bad(hv)) flags |= 2u;
        if ((flags & 3u) && first == 0xffffffffu) first = j;
      }
      if (khost && phys != 0xffffffffu && phys < a.kv_cells) {
        uint bytes = a.nkv * KV_HEAD_BYTES;
        for (uint j = 0; j < bytes; j++) {
          uchar bk = khost[(ulong)phys * bytes + j];
          uchar bv = vhost[(ulong)phys * bytes + j];
          d_khost[(ulong)i * bytes + j] = bk;
          d_vhost[(ulong)i * bytes + j] = bv;
          if ((j % Q8_BLOCK) < 2) {
            ushort sk = (j % Q8_BLOCK) ? ((ushort)bk << 8) | khost[(ulong)phys * bytes + j - 1]
                                       : (ushort)bk | ((ushort)khost[(ulong)phys * bytes + j + 1] << 8);
            ushort sv = (j % Q8_BLOCK) ? ((ushort)bv << 8) | vhost[(ulong)phys * bytes + j - 1]
                                       : (ushort)bv | ((ushort)vhost[(ulong)phys * bytes + j + 1] << 8);
            if (cap_bad(sk)) flags |= 4u;
            if (cap_bad(sv)) flags |= 8u;
          }
        }
      }
    } else {
      flags |= 16u;
    }
    d_cellmap[(ulong)i * 4 + 0] = cell;
    d_cellmap[(ulong)i * 4 + 1] = page;
    d_cellmap[(ulong)i * 4 + 2] = phys;
    d_cellmap[(ulong)i * 4 + 3] = flags | (first << 8);
    if (flags) kv_bad++;
  }
  barrier(CLK_GLOBAL_MEM_FENCE);
  if (lid == 0) {
    uint cb = 0, kb = 0;
    for (uint i = 0; i < n; i++) {
      uint f = d_cellmap[(ulong)i * 4 + 3];
      cb += (f & 16u) != 0;
      kb += (f & 15u) != 0;
    }
    meta->cell_bad = cb;
    meta->kv_bad = kb;
    meta->host_bad = (trig & CAP_HOST) ? hit[2] : 0xffffffffu;
    meta->magic = CAP_MAGIC;
  }
}
