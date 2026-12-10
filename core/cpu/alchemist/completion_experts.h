// compute_many's one pool job, with the down of an expert starting the moment that expert's gate and up are done,
// instead of after the last of every expert's. The tasks, their indices and their math are compute_many's
// (core/cpu/experts.cpp): the gate and up tasks come first and are handed out in order, the caller and workers each
// take one as they finish, so a down task of the k-th expert to finish never waits long for its gate and up.
#pragma once

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <functional>
#include <vector>

#include "cpu/experts.h"
#include "cpu/multirow.h"
#include "ggml-cpu.h"
#include "util/parallel.h"

namespace engine::alchemist {

// Runs compute_many's tasks for a down whose rows of h fit in a task (h_rows above 0): gate and up first, then one
// task per expert and row tile of down, the k-th expert to finish releasing its own down tasks. y is written here,
// for a tile at a time and in job order, exactly as compute_many's single down task writes it.
//
// kRowsDown, ft and et are compute_many's: the rows of down a task takes, and the tasks of an expert's gate and up
// and of a row tile. down_row and down_rows are its own functions, so each row of down is the call it makes there.
template <class GateUp, class DownRow, class DownRows>
inline void completion_run(Pool &pool, const ExpertShape &s, const std::vector<CpuExperts::Job> &jobs, uint32_t ntok,
                           const std::vector<std::vector<uint32_t>> &of, const std::vector<uint8_t> &hq,
                           size_t hq_bytes, DotRows dr, const ggml_type_traits_cpu *dt, uint32_t kRowsDown,
                           uint32_t ft, uint32_t et, std::vector<float> &out, float *y, uint64_t y_stride,
                           GateUp &&gate_up, DownRow &&down_row, DownRows &&down_rows) {
  const uint32_t nd = (uint32_t)of.size(), n = (uint32_t)jobs.size(), E = s.n_embd, F = s.n_ff;
  const uint64_t ngu = (uint64_t)nd * ft;
  out.resize((size_t)n * E);

  // An expert's gate and up tasks left, the experts' finishing order (the k-th to finish in slot k), and a row tile's
  // down tasks left. A line each: a slot's counter is what every thread of that expert's tasks writes.
  struct alignas(64) Counter {
    std::atomic<uint32_t> left{0};
  };
  struct alignas(64) Finished {
    std::atomic<int32_t> d{-1};
  };
  std::vector<Counter> gu_left(nd);
  std::vector<Finished> ready(nd);
  std::vector<Counter> tile_left(et);
  for (uint32_t d = 0; d < nd; d++) gu_left[d].left.store(ft, std::memory_order_relaxed);
  for (uint32_t t = 0; t < et; t++) tile_left[t].left.store(nd, std::memory_order_relaxed);
  std::atomic<uint32_t> ready_write{0};

  pool.run(ngu + (uint64_t)nd * et, [&](uint64_t task) {
    if (task < ngu) {
      gate_up(task);
      const uint32_t d = (uint32_t)(task / ft);
      // acq_rel: the writes of h this expert's other tasks made, and its own, are visible to whoever reads the slot.
      if (gu_left[d].left.fetch_sub(1, std::memory_order_acq_rel) != 1) return;
      const uint32_t k = ready_write.fetch_add(1, std::memory_order_relaxed);
      ready[k].d.store((int32_t)d, std::memory_order_release);
      return;
    }
    const uint64_t idx = task - ngu;
    const uint32_t k = (uint32_t)(idx / et), t = (uint32_t)(idx % et);
    int32_t d = ready[k].d.load(std::memory_order_acquire);
    while (d < 0) {
      _mm_pause();
      d = ready[k].d.load(std::memory_order_acquire);
    }
    const uint32_t r0 = t * kRowsDown, r1 = std::min(E, r0 + kRowsDown);
    const ExpertWeights &ew = jobs[of[d][0]].expert;
    if (dr && of[d].size() > 1) {
      for (uint32_t r = r0; r < r1; r++)
        down_rows(dr, dt, ew, r, E, F, s.down_type, hq.data(), hq_bytes, of[d], out.data() + r, E);
    } else {
      for (uint32_t r = r0; r < r1; r++)
        for (uint32_t j : of[d])
          down_row(dt, ew, r, E, F, s.down_type, hq.data() + (size_t)j * hq_bytes, out.data() + (size_t)j * E + r);
    }
    // The last down task of a row tile sums every job's rows of it into y, in job order: compute_many's own adds.
    if (tile_left[t].left.fetch_sub(1, std::memory_order_acq_rel) != 1) return;
    for (uint32_t tk = 0; tk < ntok; tk++)
      for (uint32_t r = r0; r < r1; r++) y[tk * y_stride + r] = 0.0f;
    for (uint32_t j = 0; j < n; j++) {
      float *yt = y + jobs[j].tok * y_stride;
      const float *oj = out.data() + (size_t)j * E;
      for (uint32_t r = r0; r < r1; r++) yt[r] += jobs[j].w * oj[r];
    }
  });
}

}  // namespace engine::alchemist
