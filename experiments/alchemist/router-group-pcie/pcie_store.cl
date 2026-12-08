// Experiment: router_group's 10 KB jobs->x store across PCIe, against a device store and a store spread over groups. See README.md.
#include "layout.h"
#include "sync.h"

__kernel void pcie_store_host(__global const float *x, __global MissJob *jobs) {
  for (uint i = get_local_id(0) - 3 * SG_SIZE; i < Q_EMBD / 4; i += GROUP_WG - 3 * SG_SIZE)
    vstore4(vload4(i, x), i, jobs->x);
  svm_release_fence();
}

__kernel void pcie_store_dev(__global const float *x, __global float *dst) {
  for (uint i = get_local_id(0) - 3 * SG_SIZE; i < Q_EMBD / 4; i += GROUP_WG - 3 * SG_SIZE)
    vstore4(vload4(i, x), i, dst);
}

__kernel void pcie_store_spread(__global const float *x, __global float *dst) {
  const uint lane = get_local_id(0), per = Q_EMBD / 4 / (uint)get_num_groups(0);
  const uint i = get_group_id(0) * per + lane;
  if (lane < per) vstore4(vload4(i, x), i, dst);
}
