// Flash-Next prompt attention on Xe2 (docs/spec/MODEL_LAYER.md, 3.5 and 3.6). A sub-group takes eight heads
// of one row. It reads Q from local memory for each tile so the 8 x 256 output stays in registers and K and V
// loads can overlap. Each online softmax step covers two tiles of 16 cells.
#include "prompt_attn_common.h"
#include "qwen-family/attn_xmx.h"

#if Q_ATT_SLOTS % 8 || Q_ATT_SLOTS < Q_ATT_H / Q_ATT_KV
#error "Q_ATT_SLOTS holds a KV head's query heads in whole sub-groups of 8"
#endif

// qt[t][d][slot] holds queries scaled by 1/16. Each KV head has Q_ATT_SLOTS slots, zero past its real heads.
// kh and vh are [position][nkv][256]. p_idx_merge lists whole four-cell blocks before any partial block and tail.
// Groups (1, ceil(T / rows)). Each sub-group stages eight slots in its own slice of local memory.
REQD_SG __attribute__((reqd_work_group_size(16 * Q_ATT_XMX_SG, 1, 1))) __kernel void p_attn_xmx(
    __global const half *qt, __global const float *Q, __global const half *kh, __global const half *vh, uint nq,
    uint hp, uint nkv, __global const uint *cells_all, __global const uint *ncells, __global const PromptPlan *pp,
    __global half *o16) {
  const uint hg = hp / 8, sg = get_sub_group_id(), rows = get_num_sub_groups() / hg;
  const uint t = rows * get_group_id(1) + sg / hg, h0 = 8 * (sg % hg), lane = sg_lane();
  if (t >= pp->n || pp->n <= PROMPT_SHORT_RUN) return;
  const ulong r0 = pp->row0;
  qt += r0 * Q_ATT_D * hp;
  Q += r0 * nq * 2 * Q_ATT_D;
  cells_all += r0 * Q_IDX_CELLS;
  ncells += r0;
  o16 += r0 * nq * Q_ATT_D;
  // KV head c; the sub-group's slots are its heads hk0 .. hk0 + 7, those under 12 real.
  const uint c = h0 / Q_ATT_SLOTS, hk0 = h0 % Q_ATT_SLOTS;
  const uint n = ncells[t];
  __global const uint *cells = cells_all + (ulong)t * Q_IDX_CELLS;
  __global const ushort *q = (__global const ushort *)qt + (ulong)t * Q_ATT_D * hp + h0;
  __local ushort qs_all[Q_ATT_XMX_SG][16 * 128];
  float8 o[16];
  float8 lrow = qwen_attn_xmx(q, hp, qs_all[sg], kh, vh, nkv, c, pp->pos0 + pp->n, cells, n, lane, o);

  // Each half of a head uses one block read and write. Only real heads have gates and output rows.
  for (uint x = 1; x < 16; x *= 2) lrow += sg_xor_f8(lrow, x);
  float lr[8];
  vstore8(lrow, 0, lr);
  __attribute__((opencl_unroll_hint)) for (uint m = 0; m < 8; m++) {
    if (hk0 + m >= Q_ATT_H / Q_ATT_KV) break;
    const uint h = c * (Q_ATT_H / Q_ATT_KV) + hk0 + m;
    __global const float *gates = Q + ((ulong)t * nq + h) * 2 * Q_ATT_D + Q_ATT_D;
    __global ushort *out = (__global ushort *)o16 + ((ulong)t * nq + h) * Q_ATT_D;
    __attribute__((opencl_unroll_hint)) for (uint hb = 0; hb < 2; hb++) {
      float gv[8];
      vstore8(sg_read_f32_8(gates + 128 * hb), 0, gv);
      ushort ob[8];
      __attribute__((opencl_unroll_hint)) for (uint j = 0; j < 8; j++) {
        float ov[8];
        vstore8(o[8 * hb + j], 0, ov);
        ob[j] = as_ushort(convert_half(ov[m] / lr[m] * sigmoid(gv[j])));
      }
      sg_write_us8(out + 128 * hb, vload8(0, ob));
    }
  }
}
