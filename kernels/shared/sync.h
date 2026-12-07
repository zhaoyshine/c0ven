// System-scope host-SVM fences and bounded flag waits (ADR-0011).
#ifndef KERNELS_SHARED_SYNC_H
#define KERNELS_SHARED_SYNC_H

#include "builtins.h"

// Invalidates cached host-memory lines before reading data written by the CPU or another card.
static inline void svm_acquire_fence(void) {
  atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_all_svm_devices);
}

// Orders prior global stores before publishing a flag word visible to the CPU or another card.
static inline void svm_release_fence(void) {
  atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_all_svm_devices);
}

// Stores v to a flag word with system-scope release ordering.
static inline void svm_store_release_u32(__global uint *p, uint v) {
  atomic_store_explicit((volatile __global atomic_uint *)p, v, memory_order_release, memory_scope_all_svm_devices);
}

// Polls *flag until it equals want or max_polls iterations elapse; returns true if seen, with a trailing acquire fence
// so subsequent payload reads in the same kernel observe stores published before the flag. Intended for single-item or
// single-sub-group doorbell waits; many spinning work-groups issuing system-scope invalidations flood LSC/PCIe.
static inline bool svm_wait_flag(__global const uint *flag, uint want, uint max_polls) {
  for (uint i = 0; i < max_polls; i++) {
    svm_acquire_fence();
    if (*(volatile __global const uint *)flag == want) {
      svm_acquire_fence();
      return true;
    }
  }
  return false;
}

#endif
