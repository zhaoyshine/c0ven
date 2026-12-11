#include <cstdint>
#include <cstdlib>

#include "models/qwen4exp/alchemist/dflash_drafts.h"
#include "models/qwen4exp/alchemist/pref.h"
#include "models/shared/qwen-family/dflash_drafter.h"
#include "tests/test_util.h"

namespace {

struct Passes final : engine::qwen_family::DflashPasses {
  void df_start(uint32_t, uint32_t) override {}
  engine::qwen_family::DfCandidates df_pass_rows(engine::TargetRows, std::span<const engine::ConfirmedRun>,
                                              std::span<const engine::qwen_family::DfBlock>) override {
    return {};
  }
};

}  // namespace

int main() {
  Passes passes;
  const uint32_t layers[] = {5, 15, 25, 35, 45};
  engine::qwen_family::DflashDrafter drafter(passes, 1, 64, 1024, layers);
  const uint32_t want = engine::alchemist_pref_on() ? engine::alchemist::kDflashDrafts : STEP_MAX_RUN - 1;
  EXPECT(drafter.default_tokens() == want, "default tokens %u, expected %u", drafter.default_tokens(), want);
  EXPECT(drafter.max_tokens() == STEP_MAX_RUN - 1, "max tokens %u", drafter.max_tokens());
  EXPECT(engine::alchemist::kDflashDrafts == 5, "the fork drafts %u a round", engine::alchemist::kDflashDrafts);
  EXPECT(engine::alchemist_pref_on() == engine::alchemist_pref_parse(std::getenv("ALCHEMIST_PREF_ON")),
         "pref switch");
  return 0;
}
