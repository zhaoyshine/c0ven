// Sub-group top-k expert selection for a row of RT_EXPERTS keys, lane holding experts lane + RT_SG * j.
// The includer defines RT_EXPERTS, RT_USED and RT_SG before including this header.
#ifndef KERNELS_SHARED_ROUTE_H
#define KERNELS_SHARED_ROUTE_H

#include "builtins.h"
#include "topk.h"

#if !defined(RT_EXPERTS) || !defined(RT_USED) || !defined(RT_SG)
#error "define RT_EXPERTS, RT_USED and RT_SG before including kernels/shared/route.h"
#endif
#if RT_EXPERTS % RT_SG
#error "a row of logits must fill the sub-group's lanes"
#endif

#define RT_PER (RT_EXPERTS / RT_SG)
#if RT_PER > 32
#error "RT_PER must fit in the 32-bit candidate mask"
#endif
#if RT_USED > RT_SG
#error "RT_USED must not exceed the sub-group size"
#endif
#define RT_CAND (2 * RT_SG)  // candidates rt_top ranks in registers
#define RT_SLM RT_CAND       // rt_top's local memory per routing sub-group

static inline float rt_value(uint key) { return topk_value(key); }

// Fills a lane's queue of its 3 largest keys (q, largest first, their j in qj) when on: keys after (lk, lj) in
// descending-key, ascending-j order, or all keys when all is true.
static inline void rt_fill(const uint key[RT_PER], bool on, bool all, uint lk, uint lj, uint q[3], uint qj[3]) {
  for (uint j = 0; j < RT_PER; j++) {
    const uint kj = key[j];
    if (!on || !(all || kj < lk || (kj == lk && j > lj)) || kj <= q[2]) continue;
    if (kj > q[1]) {
      q[2] = q[1], qj[2] = qj[1];
      if (kj > q[0])
        q[1] = q[0], qj[1] = qj[0], q[0] = kj, qj[0] = j;
      else
        q[1] = kj, qj[1] = j;
    } else {
      q[2] = kj, qj[2] = j;
    }
  }
}

// Selects the RT_USED largest keys of a row (topk_key order, ties to lower expert): lane k < RT_USED receives winner
// k's (key, expert). cand holds RT_SLM entries of local memory per routing sub-group.
static inline uint2 rt_top(const uint key[RT_PER], __local uint2 *cand) {
  const uint lane = sg_lane();
#if RT_PER % 4 == 0
  uint m0 = 0, m1 = 0, m2 = 0, m3 = 0;
  for (uint j = 0; j < RT_PER; j += 4) {
    m0 = max(m0, key[j]);
    m1 = max(m1, key[j + 1]);
    m2 = max(m2, key[j + 2]);
    m3 = max(m3, key[j + 3]);
  }
  const uint m = max(max(m0, m1), max(m2, m3));
#else
  uint m = 0;
  for (uint j = 0; j < RT_PER; j++) m = max(m, key[j]);
#endif
  uint above = 0;
  for (uint l = 0; l < RT_SG; l++) above += sub_group_broadcast(m, l) > m;
  const uint t = sub_group_reduce_min(above < RT_USED ? m : 0xffffffffu);
  uint mask = 0;
  for (uint j = 0; j < RT_PER; j++) mask |= (uint)(key[j] >= t) << j;
  const uint nc = popcount(mask), n = sub_group_reduce_add(nc);
  if (n <= RT_CAND) {
    // Predicated SLM writes let hardware skip the send whenever no lane has a candidate at j.
    uint pos = sub_group_scan_exclusive_add(nc);
#pragma unroll
    for (uint j = 0; j < RT_PER; j++) {
      if ((mask >> j) & 1u) cand[pos++] = (uint2)(key[j], lane + RT_SG * j);
    }
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    const uint2 c0 = lane < n ? cand[lane] : (uint2)(0, RT_EXPERTS);
    const uint2 c1 = lane + RT_SG < n ? cand[lane + RT_SG] : (uint2)(0, RT_EXPERTS);
    uint r0 = 0, r1 = 0;
    for (uint i = 0; i < RT_SG; i++) {
      const uint ok = sub_group_broadcast(c0.x, i), oe = sub_group_broadcast(c0.y, i);
      r0 += ok > c0.x || (ok == c0.x && oe < c0.y);
      r1 += ok > c1.x || (ok == c1.x && oe < c1.y);
    }
    if (n > RT_SG)
      for (uint i = 0; i < RT_SG; i++) {
        const uint ok = sub_group_broadcast(c1.x, i), oe = sub_group_broadcast(c1.y, i);
        r0 += ok > c0.x || (ok == c0.x && oe < c0.y);
        r1 += ok > c1.x || (ok == c1.x && oe < c1.y);
      }
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < n && r0 < RT_USED) cand[r0] = c0;
    if (lane + RT_SG < n && r1 < RT_USED) cand[r1] = c1;
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    return cand[lane < RT_USED ? lane : 0];
  }
  uint q[3] = {0, 0, 0}, qj[3] = {0, 0, 0}, lk = 0, lj = 0;
  rt_fill(key, true, true, lk, lj, q, qj);
  uint2 win = (uint2)(0, 0);
  for (uint k = 0; k < RT_USED; k++) {
    const uint best = sub_group_reduce_max(q[0]);
    const uint e = q[0] == best ? lane + RT_SG * qj[0] : RT_EXPERTS;
    const uint we = sub_group_reduce_min(e);
    if (lane == k || (k == 0 && lane >= RT_USED)) win = (uint2)(best, we);
    if (we == e) {
      lk = q[0], lj = qj[0];
      q[0] = q[1], qj[0] = qj[1], q[1] = q[2], qj[1] = qj[2], q[2] = 0;
    }
    if (k + 1 < RT_USED && sub_group_reduce_max((uint)(q[0] == 0))) rt_fill(key, q[0] == 0, false, lk, lj, q, qj);
  }
  return win;
}

#endif
