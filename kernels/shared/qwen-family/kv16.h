// Convert paged Q8_0 keys and values into the fp16 head rows used by Qwen prompt attention.
#ifndef KERNELS_QWEN_FAMILY_KV16_H
#define KERNELS_QWEN_FAMILY_KV16_H

#include "builtins.h"
#include "plan.h"

#if Q_ATT_D != 256 || Q8_BLOCK != 34 || SG_SIZE != 16
#error "A sub-group unpacks eight Q8_0 blocks into a 256-value head"
#endif

// One sub-group per K or V head. Lane i converts elements 16*j + i for two block writes.
// Groups (1, any). buf holds a page of K then V for all nkv heads when hk and hv are present.
static inline void qwen_kv16(__global const uchar *kc, __global const uchar *vc, __global const uint *pt, uint npp,
                             uint nkv, __global const PromptPlan *pp, __global half *kh, __global half *vh,
                             __global const uchar *hk, __global const uchar *hv, __local uint4 *buf) {
  const uint end = pp->pos0 + pp->n;
  if (pp->n <= PROMPT_SHORT_RUN) return;
  if (hk) {
    // Read a full page in aligned words so each byte of a Q8_0 block does not need a separate host read.
    const uint lid = get_local_id(0), W = get_local_size(0), words = KV_PAGE_CELLS * nkv * KV_HEAD_BYTES / 16;
    const uint gid = get_group_id(0) * get_num_groups(1) + get_group_id(1), ng = get_num_groups(0) * get_num_groups(1);
    const uint lane = sg_lane(), rows = KV_PAGE_CELLS * nkv;
    for (uint pi = gid; pi * KV_PAGE_CELLS < end; pi += ng) {
      const uint pos = pi * KV_PAGE_CELLS, page = kv_page(pt, npp, pp->slot, pos);
      __global const uint4 *sk = (__global const uint4 *)hk + (ulong)page * words;
      __global const uint4 *sv = (__global const uint4 *)hv + (ulong)page * words;
      for (uint i = lid; i < words; i += W) buf[i] = sk[i], buf[words + i] = sv[i];
      barrier(CLK_LOCAL_MEM_FENCE);
      for (uint r = get_sub_group_id(); r < 2 * rows; r += get_num_sub_groups()) {
        const bool is_v = r >= rows;
        const uint c = (is_v ? r - rows : r) / nkv, h = (is_v ? r - rows : r) % nkv;
        if (pos + c >= end) continue;
        __local const uchar *row = (__local const uchar *)(buf + (is_v ? words : 0)) + (c * nkv + h) * KV_HEAD_BYTES;
        ushort o[16];
        __attribute__((opencl_unroll_hint)) for (uint j = 0; j < 16; j++) {
          __local const uchar *blk = row + (j / 2) * Q8_BLOCK;
          const float d = vload_half(0, (__local const half *)blk);
          o[j] = as_ushort(convert_half(d * (float)((__local const char *)blk)[2 + 16 * (j % 2) + lane]));
        }
        __global ushort *out = (__global ushort *)(is_v ? vh : kh) + ((ulong)(pos + c) * nkv + h) * Q_ATT_D;
        sg_write_us8(out, vload8(0, o));
        sg_write_us8(out + 128, vload8(1, o));
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    return;
  }
  const uint lane = sg_lane(), S = get_num_sub_groups(), rows = 2 * nkv;
  for (uint i = get_group_id(1) * S + get_sub_group_id(); i < end * rows; i += get_num_groups(1) * S) {
    const uint pos = i / rows, r = i % rows;
    const bool is_v = r >= nkv;
    const uint h = is_v ? r - nkv : r;
    __global const uchar *row =
        (is_v ? vc : kc) + (kv_cell(kv_page(pt, npp, pp->slot, pos), pos) * nkv + h) * KV_HEAD_BYTES;
    ushort o[16];
    __attribute__((opencl_unroll_hint)) for (uint j = 0; j < 16; j++) {
      __global const uchar *blk = row + (j / 2) * Q8_BLOCK;
      const float d = vload_half(0, (__global const half *)blk);
      o[j] = as_ushort(convert_half(d * (float)((__global const char *)blk)[2 + 16 * (j % 2) + lane]));
    }
    __global ushort *out = (__global ushort *)(is_v ? vh : kh) + ((ulong)pos * nkv + h) * Q_ATT_D;
    sg_write_us8(out, vload8(0, o));
    sg_write_us8(out + 128, vload8(1, o));
  }
}

#endif
