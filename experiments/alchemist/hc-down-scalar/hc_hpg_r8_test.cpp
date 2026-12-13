// Experiment: the BF16 products' build for 8 rows against the one for 16, at the rows both take. ABBA, 200 launches
// a list, the median of 6 rounds. See README.md.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

#include "models/qwen4exp/alchemist/bf16_hpg.h"
#include "models/qwen4exp/kernel_sizes.h"
#include "models/qwen4exp/layout.h"
#include "step.h"
#include "tests/test_util.h"
#include "ze/library.h"

using namespace engine;
using Clock = std::chrono::steady_clock;

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  ze::Library *lp = &lib;
  const uint32_t card = 0;
  std::mt19937 rng(7);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  auto *plan = static_cast<StepPlan *>(rt.alloc_host(sizeof(StepPlan)));
  std::memset(plan, 0, sizeof(StepPlan));
  auto *dPlan = static_cast<StepPlan *>(rt.alloc_device(card, sizeof(StepPlan)));
  const uint32_t *nrows = &dPlan->nrows;
  const struct { const char *name; uint32_t rows, K; } shapes[] = {
      {"hc_down", Q_HC_LR + Q_HC, Q_HC * Q_EMBD}, {"router", 513, Q_EMBD},      {"df_kv", 1024, Q_EMBD},
      {"ple_k", Q_HC_DIM, Q_EMBD},                {"ple_v", Q_EMBD, Q_EMBD},    {"df_qkv", 3072, Q_EMBD},
      {"df_o", Q_EMBD, 2048},                     {"df_gu", 7680, Q_EMBD},      {"df_down", Q_EMBD, 3840}};
  for (const auto &s : shapes) {
    std::vector<uint16_t> W((size_t)s.rows * s.K), xb((size_t)STEP_MAX_ROWS * s.K);
    for (auto &v : W) v = (uint16_t)normal(rng);
    for (auto &v : xb) v = (uint16_t)normal(rng);
    auto *dW = static_cast<uint16_t *>(rt.alloc_device(card, W.size() * 2));
    auto *dXb = static_cast<uint16_t *>(rt.alloc_device(card, xb.size() * 2));
    auto *dY = static_cast<float *>(rt.alloc_device(card, (size_t)STEP_MAX_ROWS * s.rows * 4));
    ze::List init(rt, card, ze::List::immediate);
    init.copy(dW, W.data(), W.size() * 2);
    init.copy(dXb, xb.data(), xb.size() * 2);
    for (uint32_t ntok : {1u, 2u, 4u, 8u}) {
      plan->nrows = ntok;
      init.copy(dPlan, plan, sizeof(StepPlan));
      init.synchronize();
      auto run = [&](const char *mod) {
        return [=](ze::List &l) {
          alchemist::launch_bf16_hpg(l, [&](const char *name) { return lp->get(card, mod, name); }, dW, s.rows, s.K,
                                     dXb, nrows, dY, s.rows, 0u, 1.0f, s.rows, nullptr);
        };
      };
      std::vector<double> t16, t8;
      for (uint32_t round = 0; round < 6; round++) {
        const bool a_first = round % 2 == 0;
        auto time_one = [&](const std::function<void(ze::List &)> &fn) {
          ze::List l(rt, card, ze::List::regular, false, false);
          for (uint32_t i = 0; i < 200; i++) fn(l);
          l.close();
          const auto t0 = Clock::now();
          l.execute();
          l.synchronize();
          return std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / 200;
        };
        const double a = time_one(run(a_first ? "qwen4exp_bf16_hpg" : "qwen4exp_bf16_hpg_r8"));
        const double b = time_one(run(a_first ? "qwen4exp_bf16_hpg_r8" : "qwen4exp_bf16_hpg"));
        (a_first ? t16 : t8).push_back(a);
        (a_first ? t8 : t16).push_back(b);
      }
      std::sort(t16.begin(), t16.end());
      std::sort(t8.begin(), t8.end());
      std::printf("%-8s T=%u  r16 %8.2f us  r8 %8.2f us  r16/r8 %.3fx\n", s.name, ntok, t16[3], t8[3], t16[3] / t8[3]);
    }
    rt.free(dW);
    rt.free(dXb);
    rt.free(dY);
  }
  rt.free(plan);
  rt.free(dPlan);
  return 0;
}
