// Experiment: a work-item publishes a seq into host memory, then another waits for the host's answer with a bounded
// spin. See README.md.
#include "sync.h"

__kernel void publish(__global uint *buf, uint words, uint v, __global uint *seq) {
  const uint lane = get_local_id(0), lx = get_local_size(0);
  uint acc = v * 2654435761u + lane;
  for (uint i = 0; i < SPIN; i++) {
    const uint at = (lane + i * lx) & (words - 1);
    acc = acc * 1664525u + 1013904223u + buf[at];
    buf[at] = acc;
  }
  barrier(CLK_GLOBAL_MEM_FENCE);
  if (get_local_id(0) == 0) {
    svm_release_fence();
    svm_store_release_u32(seq, v);
  }
}

__kernel void wait_flag(__global const uint *ans, uint want, uint max_polls, __global uint *seen,
                        __global uint *polls) {
  uint i = 0;
  for (; i < max_polls; i++) {
    svm_acquire_fence();
    if (*(volatile __global const uint *)ans == want) {
      svm_acquire_fence();
      break;
    }
  }
  if (get_global_id(0) == 0) {
    seen[0] = i < max_polls;
    polls[0] = i;
  }
}

__kernel void delay(__global uint *buf, uint words, uint iters) {
  const uint lane = get_local_id(0), lx = get_local_size(0);
  uint acc = lane + 1;
  for (uint i = 0; i < iters; i++) {
    const uint at = (lane + i * lx) & (words - 1);
    acc = acc * 1664525u + 1013904223u + buf[at];
    buf[at] = acc;
  }
}

__kernel void mark(__global uint *out) {
  if (get_global_id(0) == 0) out[0] = 1;
}
