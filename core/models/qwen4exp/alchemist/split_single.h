// Submits a split step's whole card list once, then waits the part events the list signals. Same cleanup as
// split_decode.h if a call throws after the submission.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "ze/ze.h"

namespace engine::alchemist {

// Waits one part's event, marking the queues stuck if the card misses the list's deadline.
inline void wait_part_event(ze_event_handle_t event, uint32_t card) {
  constexpr uint64_t kPartWaitNs = 60'000'000'000ull;
  const ze_result_t r = zeEventHostSynchronize(event, kPartWaitNs);
  if (r == ZE_RESULT_NOT_READY) {
    ze::mark_stuck();
    throw std::runtime_error("card " + std::to_string(card) + " did not finish a list in " +
                             std::to_string(kPartWaitNs / 1'000'000'000ull) +
                             " s; its engine may have been reset (the kernel log, /sys/class/devcoredump)");
  }
  ze::check(r, "zeEventHostSynchronize");
}

// Runs a single-submission decode step: resets and submits each card's list once, gathers the n-gram rows and signals
// the n-gram event, then waits part mi's event, computes miss layer mi on the host and signals miss event mi. The last
// part waits the list's fence. If an exception unwinds after partial submission, signals pending host events and
// drains or marks queues stuck.
template <class ResetParts, class Execute, class SyncPart, class RunNgram, class CleanupNgram, class RunMiss,
          class SignalMiss, class CleanupMiss, class IsStuck, class MarkStuck>
void run_split_single(uint32_t ncards, size_t nmiss, size_t nparts, ResetParts &&reset_parts, Execute &&execute,
                      SyncPart &&sync_part, RunNgram &&run_ngram, CleanupNgram &&signal_ngram_cleanup,
                      RunMiss &&run_miss, SignalMiss &&signal_miss, CleanupMiss &&signal_miss_cleanup,
                      IsStuck &&is_stuck, MarkStuck &&mark_stuck) {
  if (nparts != nmiss + 1)
    throw std::logic_error("a single-submission step has one part before each miss and one past the last");
  std::vector<int32_t> submitted(ncards, -1);
  bool ngram_signaled = false;
  size_t next_miss_signal = 0;
  bool finished = false;

  struct Guard {
    uint32_t ncards;
    size_t nmiss, nparts;
    std::vector<int32_t> &submitted;
    bool &ngram_signaled;
    size_t &next_miss_signal;
    bool &finished;
    SyncPart &sync_part;
    CleanupNgram &signal_ngram_cleanup;
    CleanupMiss &signal_miss_cleanup;
    IsStuck &is_stuck;
    MarkStuck &mark_stuck;

    ~Guard() {
      if (finished || is_stuck() || submitted.empty()) return;
      const auto [lo_it, hi_it] = std::minmax_element(submitted.begin(), submitted.end());
      const int32_t lo = *lo_it, hi = *hi_it;
      if (hi < 0) return;
      if (lo != hi) {
        mark_stuck();
        return;
      }
      bool ok = true;
      if (!ngram_signaled) ok = signal_ngram_cleanup();
      for (size_t mi = next_miss_signal; ok && mi < static_cast<size_t>(hi) && mi < nmiss; mi++)
        ok = signal_miss_cleanup(mi);
      if (!ok) {
        mark_stuck();
        return;
      }
      try {
        for (uint32_t c = 0; c < ncards; c++) sync_part(c, static_cast<uint32_t>(nparts - 1));
      } catch (...) {
        mark_stuck();
      }
    }
  } guard{ncards,  nmiss,   nparts,   submitted,           ngram_signaled,      next_miss_signal,
          finished, sync_part, signal_ngram_cleanup, signal_miss_cleanup, is_stuck, mark_stuck};

  for (uint32_t c = 0; c < ncards; c++) reset_parts(c);
  for (uint32_t c = ncards; c-- > 0;) {
    execute(c);
    submitted[c] = static_cast<int32_t>(nparts - 1);
  }
  run_ngram();
  ngram_signaled = true;

  for (size_t mi = 0; mi < nmiss; mi++) {
    sync_part(0, static_cast<uint32_t>(mi));
    run_miss(mi);
    signal_miss(mi);
    next_miss_signal = mi + 1;
  }
  for (uint32_t c = 0; c < ncards; c++) sync_part(c, static_cast<uint32_t>(nparts - 1));
  finished = true;
}

}  // namespace engine::alchemist
