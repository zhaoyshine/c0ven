// One card's cache across all layers and its two prompt staging slots.
#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "quant.h"

namespace engine::qwen4 {

struct ExpertBudget {
  uint32_t experts;
  uint64_t per_set, stage_per_expert;  // staging in the largest layer, zero without prompt chunks

  uint64_t required(uint64_t cached) const {
    const uint64_t slot = (experts - cached) * stage_per_expert;
    return cached * per_set + (slot ? 2 * slot + QUANT_FILE_PAD : 0);
  }

  uint32_t fit(uint64_t budget, int limit) const {
    uint64_t n = std::min<uint64_t>(experts, budget / per_set);
    while (n && required(n) > budget) n--;
    if (limit >= 0) n = std::min<uint64_t>(n, limit);
    if (required(n) > budget)
      throw std::runtime_error("expert budget is " + std::to_string(budget) + " bytes; cache and prompt staging require " +
                               std::to_string(required(n)) + " bytes");
    return (uint32_t)n;
  }
};

}  // namespace engine::qwen4
