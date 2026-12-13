// The Qwen4 drafter retains the next attention input as BF16, including each prompt run's split tail.
#include <algorithm>

#include "models/qwen4/layout.h"
#include "test_util.h"
#include "ze/library.h"

using namespace engine;

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  ze::List list(rt, 0, ze::List::immediate);
  constexpr uint32_t rows = 14, k = 3;
  constexpr uint16_t empty = 0xffff;
  auto *input = static_cast<uint16_t *>(rt.alloc_host(rows * DF_EMBD * sizeof(uint16_t)));
  auto *out = static_cast<uint16_t *>(rt.alloc_host(2 * STEP_MAX_RUN * DF_FEAT * sizeof(uint16_t)));
  auto *step = static_cast<StepPlan *>(rt.alloc_host(sizeof(StepPlan)));
  auto *runs = static_cast<PromptPlan *>(rt.alloc_host(2 * sizeof(PromptPlan)));
  for (uint32_t i = 0; i < rows * DF_EMBD; i++) input[i] = static_cast<uint16_t>(i);
  auto check = [&](uint32_t dst, int src) {
    for (uint32_t slot = 0; slot < DF_LAYERS; slot++)
      for (uint32_t i = 0; i < DF_EMBD; i++) {
        const auto want = slot == k && src >= 0 ? input[src * DF_EMBD + i] : empty;
        EXPECT(out[dst * DF_FEAT + slot * DF_EMBD + i] == want, "destination row %u, slot %u, column %u", dst, slot, i);
      }
  };
  step->nrows = 3;
  std::fill_n(out, 2 * STEP_MAX_RUN * DF_FEAT, empty);
  list.launch(lib.get(0, "qwen4_35b_dflash", "df_feat"), {input, k, step, out}, DF_EMBD / DF_FEAT_TILE, 4, 1, 64);
  list.synchronize();
  for (int r = 0; r < 4; r++) check(r, r < 3 ? r : -1);

  // Only this card's rows [4,13) are valid. The first run drops three rows; the second is shorter than a window.
  runs[0] = {11, 0, 0, 0};
  runs[1] = {3, 0, 1, 11};
  std::fill_n(out, 2 * STEP_MAX_RUN * DF_FEAT, empty);
  list.launch(lib.get(0, "qwen4_35b_dflash", "p_df_feat"), {input, runs, k, 4u, 13u, out},
              DF_EMBD / DF_FEAT_TILE, STEP_MAX_RUN, 2, 64);
  list.synchronize();
  for (uint32_t j = 0; j < STEP_MAX_RUN; j++) {
    check(j, j > 0 ? static_cast<int>(3 + j) : -1);
    check(STEP_MAX_RUN + j, j < 2 ? static_cast<int>(11 + j) : -1);
  }
  rt.free(runs);
  rt.free(step);
  rt.free(out);
  rt.free(input);
}
