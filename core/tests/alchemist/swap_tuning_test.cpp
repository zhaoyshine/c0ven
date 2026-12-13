#include <cstdint>
#include <cstdio>

#include "api/swap_cadence.h"
#include "models/qwen4exp/alchemist/pref.h"
#include "models/qwen4exp/alchemist/swap_tuning.h"
#include "tests/test_util.h"

using engine::SwapCadence;

namespace {

void steps(SwapCadence &c, uint32_t n) {
  for (uint32_t i = 0; i < n; i++) c.step(1, i % 40, 10.0 + 0.1 * (i % 40));
}

uint32_t plans_until_due(SwapCadence &c, uint32_t writers, uint32_t layers_missed) {
  for (uint32_t p = 1; p <= 64; p++) {
    c.plan();
    c.step(1, layers_missed, 10.0 + 0.1 * layers_missed);
    if (c.due(writers)) return p;
  }
  return 0;
}

}  // namespace

int main() {
  using engine::alchemist::swap_cadence_due;
  EXPECT(!swap_cadence_due(1, 15, 0.0, 0.0, false), "one writer, 15 plans");
  EXPECT(swap_cadence_due(1, 16, 0.0, 0.0, false), "one writer, 16 plans");
  EXPECT(!swap_cadence_due(2, 31, 0.0, 0.0, false), "several writers, 31 plans");
  EXPECT(swap_cadence_due(2, 32, 0.0, 0.0, false), "several writers, 32 plans");
  EXPECT(!swap_cadence_due(1, 20, 1.0, 0.0, true), "cheap misses wait for the cap");
  EXPECT(swap_cadence_due(1, 32, 1.0, 0.0, true), "the cap");
  EXPECT(swap_cadence_due(1, 16, 1.0, 1e9, true), "costly misses at the least gap");
  EXPECT(!swap_cadence_due(1, 15, 1.0, 1e9, true), "before the least gap");

  EXPECT(engine::alchemist::kSwapMinPlans == 16, "one writer waits 16 plans");
  EXPECT(engine::alchemist::kSwapMaxPlans == 32, "a round comes every 32 plans at the most");
  EXPECT(engine::alchemist::kSwapPoolWorkers == 1, "the swap pool fills a round on one worker");

  if (engine::alchemist_pref_on()) {
    SwapCadence c;
    EXPECT(plans_until_due(c, 1, 10) == 16, "the fork's least gap");
    SwapCadence d;
    EXPECT(plans_until_due(d, 2, 10) == 32, "the fork's cap with several writers");
    SwapCadence s;
    steps(s, 200);
    s.round(29.0);
    EXPECT(plans_until_due(s, 1, 20) == 16, "costly misses at the least gap");
  } else {
    SwapCadence c;
    EXPECT(plans_until_due(c, 1, 10) == 4, "upstream's least gap");
    SwapCadence d;
    EXPECT(plans_until_due(d, 2, 10) == 16, "upstream's cap with several writers");
    SwapCadence s;
    steps(s, 200);
    s.round(29.0);
    EXPECT(plans_until_due(s, 1, 20) == 15, "upstream's costly misses");
  }
  std::printf("swap_tuning_test: ok\n");
  return 0;
}
