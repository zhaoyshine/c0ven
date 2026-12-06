// KV page-table lookup and prompt-run indexing helpers shared across model kernels.
#ifndef KERNELS_SHARED_PLAN_H
#define KERNELS_SHARED_PLAN_H

#include "step.h"

// The page holding a slot's position: from the slot's row of pt (npp entries), or with no table the slot's own run.
static inline uint kv_page(__global const uint *pt, uint npp, uint slot, uint pos) {
  const uint i = slot * npp + pos / KV_PAGE_CELLS;
  return pt ? pt[i] : i;
}

// Row y of the short-run attention grid: its run's plan, or null when the run is empty, long, or holds no row y.
static inline __global const PromptPlan *short_row(__global const PromptPlan *runs, uint y) {
  __global const PromptPlan *pp = runs + y / PROMPT_SHORT_RUN;
  return (pp->n == 0 || pp->n > PROMPT_SHORT_RUN || y % PROMPT_SHORT_RUN >= pp->n) ? 0 : pp;
}

// Maps chunk row t to its run's plan pp, run index ri, and run-local row t; returns if past the last run.
#define RUN_OF_ROW(t)                                                   \
  uint ri = 0;                                                          \
  while (ri + 1 < PROMPT_MAX_RUNS && (t) >= runs[ri].row0 + runs[ri].n) \
    ri++;                                                               \
  __global const PromptPlan *pp = runs + ri;                            \
  if ((t) < pp->row0 || (t) - pp->row0 >= pp->n) return;                \
  (t) -= pp->row0;

// Selects run index ri and plan pp from group id 2.
#define RUN_OF_GROUP()             \
  const uint ri = get_group_id(2); \
  __global const PromptPlan *pp = runs + ri;

#endif
