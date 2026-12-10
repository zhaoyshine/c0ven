#pragma once

#include <cstdint>

#include "step.h"

namespace engine::alchemist {

inline constexpr uint32_t kDflashDrafts = 5;

static_assert(kDflashDrafts <= STEP_MAX_RUN - 1, "DFlash drafts exceed a run");

}  // namespace engine::alchemist
