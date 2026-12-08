// Experiment: 48 recorded parts against one list polling a host seq. See README.md.
#include "sync.h"

static inline void spin_work(__global uint *buf, uint words, uint v) {
  const uint lane = get_local_id(0), lx = get_local_size(0);
  uint acc = v * 2654435761u + lane;
  for (uint i = 0; i < SPIN; i++) {
    const uint at = (lane + i * lx) & (words - 1);
    acc = acc * 1664525u + 1013904223u + buf[at];
    buf[at] = acc;
  }
}

__kernel void part_kernel(__global uint *buf, __global uint *counter, uint words, uint v) {
  spin_work(buf, words, v);
  barrier(CLK_GLOBAL_MEM_FENCE);
  if (get_local_id(0) == 0) counter[0] = v;
}

__kernel void seq_kernel(__global uint *buf, __global uint *counter, __global uint *seq, uint words, uint v) {
  spin_work(buf, words, v);
  barrier(CLK_GLOBAL_MEM_FENCE);
  if (get_local_id(0) == 0) {
    counter[0] = v;
    svm_release_fence();
    svm_store_release_u32(seq, v);
  }
}
