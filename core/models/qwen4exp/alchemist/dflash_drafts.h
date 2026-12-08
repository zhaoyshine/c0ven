// The fork's DFlash 2 drafts five a round: five beats seven on the A770 pair (experiments/alchemist/dflash-drafts/).
#pragma once

#include <cstdint>

#include "step.h"

namespace engine::alchemist {

inline constexpr uint32_t kDflashDrafts = 5;

static_assert(kDflashDrafts <= STEP_MAX_RUN - 1, "DFlash drafts exceed a run");

}  // namespace engine::alchemist
