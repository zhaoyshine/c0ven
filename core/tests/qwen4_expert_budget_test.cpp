// The cache and both prompt staging slots must fit even when no expert is cached.
#include "models/qwen4/expert_budget.h"
#include "test_util.h"

int main() {
  const engine::qwen4::ExpertBudget sizing{256, 128ull << 20, 2301952};
  const uint64_t staging = 2 * 256 * sizing.stage_per_expert + QUANT_FILE_PAD;
  for (uint64_t budget : {uint64_t(512) << 20, staging - 1}) {
    try {
      const auto n = sizing.fit(budget, -1);
      EXPECT(false, "accepted %llu bytes with %u cached experts", (unsigned long long)budget, n);
    } catch (const std::runtime_error &error) {
      const std::string message = error.what();
      EXPECT(message.find(std::to_string(budget)) != std::string::npos &&
                 message.find(std::to_string(staging)) != std::string::npos,
             "missing budget or requirement: %s", error.what());
    }
  }
  EXPECT(sizing.fit(staging, -1) == 0, "exact staging budget must fit");
  EXPECT(sizing.fit(sizing.experts * sizing.per_set, -1) == sizing.experts, "full cache needs no staging pad");
  const engine::qwen4::ExpertBudget decode{sizing.experts, sizing.per_set, 0};
  EXPECT(decode.fit(0, -1) == 0, "decode without a cache needs no staging");
  const engine::qwen4::ExpertBudget capped{2, 64, 64};
  try {
    capped.fit(128, 0);
    EXPECT(false, "the explicit cache limit left more staging than the budget");
  } catch (const std::runtime_error &) {
  }
  return 0;
}
