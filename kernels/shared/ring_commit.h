// History-ring commit and prompt tail-save helpers for causal short convolutions.
#ifndef KERNELS_SHARED_RING_COMMIT_H
#define KERNELS_SHARED_RING_COMMIT_H

#include "step.h"

// Commits accepted window rows from src (rows src_stride apart) into each slot's ring state[slot][pos % hist_len].
// Only the last min(run->n, hist_len) rows of each run survive in the ring.
static inline void ring_commit_channel(__global const float *src, ulong src_stride, __global float *state,
                                       ulong slot_stride, uint total_ch, uint ch_off, uint ch, uint hist_len,
                                       __global const CommitPlan *cp) {
  for (uint k = 0; k < cp->nruns; k++) {
    __global const CommitRun *run = cp->runs + k;
    __global float *st = state + (ulong)run->slot * slot_stride + ch_off;
    for (uint r = run->n > hist_len ? run->n - hist_len : 0u; r < run->n; r++)
      st[((run->pos0 + r) % hist_len) * total_ch + ch] = src[(ulong)(run->row0 + r) * src_stride + ch];
  }
}

// Saves the last min(pp->n, hist_len) inputs of prompt run pp into its slot's ring state[slot][pos % hist_len].
static inline void ring_save_prompt_channel(__global const float *src, ulong src_stride, __global float *state,
                                            ulong slot_stride, uint total_ch, uint ch_off, uint ch, uint hist_len,
                                            __global const PromptPlan *pp) {
  if (pp->n == 0) return;
  __global float *st = state + (ulong)pp->slot * slot_stride + ch_off;
  for (uint t = pp->n > hist_len ? pp->n - hist_len : 0u; t < pp->n; t++)
    st[((pp->pos0 + t) % hist_len) * total_ch + ch] = src[(ulong)(pp->row0 + t) * src_stride + ch];
}

#endif
