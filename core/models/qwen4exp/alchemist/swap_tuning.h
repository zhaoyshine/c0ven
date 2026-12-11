// The swap cadence's bounds under ALCHEMIST_PREF_ON (experiments/alchemist/cpu-swap-vram/README.md).
#pragma once

#include <cstdint>

namespace engine::alchemist {

inline constexpr uint32_t kSwapMinPlans = 16;
inline constexpr uint32_t kSwapMaxPlans = 32;
inline constexpr uint32_t kSwapPoolWorkers = 1;

inline bool swap_cadence_due(uint32_t writers, uint32_t plans, double round_ms, double missed_ms, bool fitted) {
  const uint32_t least = writers > 1 ? kSwapMaxPlans : kSwapMinPlans;
  if (round_ms <= 0 || !fitted) return plans >= least;
  return plans >= kSwapMaxPlans || (plans >= least && missed_ms >= round_ms);
}

}  // namespace engine::alchemist
