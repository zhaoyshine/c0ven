// Archived experiment: hc_up_mix_xmx at 256 GRF per thread against the upstream compilation. The outputs must match
// bit for bit; 1, 2, 8 and 16 rows are measured.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "models/qwen4exp/kernel_sizes.h"
#include "models/qwen4exp/layout.h"
#include "step.h"
#include "tests/test_util.h"
#include "ze/library.h"

using namespace engine;

uint16_t to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 64);
  return (uint16_t)((u + (0x7fffu + ((u >> 16) & 1))) >> 16);
}

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  const uint32_t card = 0;
  ze::List L(rt, card, ze::List::immediate);
  int failures = 0;

  const uint32_t rows = STEP_MAX_ROWS;
  const size_t wsize = (size_t)Q_HC_DIM * Q_HC_LR;
  const size_t a8 = (size_t)Q_EMBD + Q_EMBD / 8;
  auto *plan = static_cast<StepPlan *>(rt.alloc_host(sizeof(StepPlan)));
  auto *dW = static_cast<uint16_t *>(rt.alloc_device(card, wsize * 2));
  auto *dL = static_cast<uint16_t *>(rt.alloc_device(card, (size_t)rows * Q_HC_LR * 2));
  auto *dN = static_cast<float *>(rt.alloc_device(card, (size_t)rows * Q_HC_DIM * 4));
  auto *x1 = static_cast<float *>(rt.alloc_host((size_t)rows * Q_EMBD * 4));
  auto *x2 = static_cast<float *>(rt.alloc_host((size_t)rows * Q_EMBD * 4));
  auto *b1 = static_cast<uint16_t *>(rt.alloc_host((size_t)rows * Q_EMBD * 2));
  auto *b2 = static_cast<uint16_t *>(rt.alloc_host((size_t)rows * Q_EMBD * 2));
  auto *a1 = static_cast<uint8_t *>(rt.alloc_host((size_t)rows * a8));
  auto *a2 = static_cast<uint8_t *>(rt.alloc_host((size_t)rows * a8));
  std::mt19937 rng(23);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<uint16_t> W(wsize), LR((size_t)rows * Q_HC_LR);
  std::vector<float> NR((size_t)rows * Q_HC_DIM);
  for (auto &v : W) v = to_bf16(normal(rng) * 0.05f);
  for (auto &v : LR) v = to_bf16(normal(rng));
  for (auto &v : NR) v = normal(rng);
  L.copy(dW, W.data(), W.size() * 2);
  L.copy(dL, LR.data(), LR.size() * 2);
  L.copy(dN, NR.data(), NR.size() * 4);
  L.synchronize();

  for (uint32_t nrows : {1u, 2u, 8u, 16u}) {
    std::memset(plan, 0, sizeof(StepPlan));
    plan->nrows = nrows;
    std::fill(x1, x1 + (size_t)nrows * Q_EMBD, NAN);
    std::fill(x2, x2 + (size_t)nrows * Q_EMBD, NAN);
    std::memset(b1, 0, (size_t)nrows * Q_EMBD * 2);
    std::memset(b2, 0, (size_t)nrows * Q_EMBD * 2);
    std::memset(a1, 0, (size_t)nrows * a8);
    std::memset(a2, 0, (size_t)nrows * a8);
    L.launch(lib.get(card, "qwen4exp", "hc_up_mix_xmx"), {dW, dL, dN, plan, x1, a1, b1}, Q_HC_DIM / 128, 1, 1, 128);
    L.launch(lib.get(card, "qwen4exp_grf", "hc_up_mix_xmx"), {dW, dL, dN, plan, x2, a2, b2}, Q_HC_DIM / 128, 1, 1,
             128);
    L.synchronize();
    const bool ok = std::memcmp(x1, x2, (size_t)nrows * Q_EMBD * 4) == 0 &&
                    std::memcmp(b1, b2, (size_t)nrows * Q_EMBD * 2) == 0 &&
                    std::memcmp(a1, a2, (size_t)nrows * a8) == 0;
    std::printf("hc_up_grf %u rows: %s\n", nrows, ok ? "same" : "DIFFER");
    if (!ok) failures++;

    {
      const uint32_t iters = 200, reps = 7;
      auto bench = [&](const char *mod) {
        ze::List l(rt, card, ze::List::regular, false, false);
        for (uint32_t i = 0; i < iters; i++)
          l.launch(lib.get(card, mod, "hc_up_mix_xmx"), {dW, dL, dN, plan, x1, a1, b1}, Q_HC_DIM / 128, 1, 1, 128);
        l.close();
        auto t0 = std::chrono::steady_clock::now();
        l.execute();
        l.synchronize();
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
      };
      double bu = 1e30, bg = 1e30;
      for (uint32_t r = 0; r < reps; r++) {
        bu = std::min(bu, bench("qwen4exp"));
        bg = std::min(bg, bench("qwen4exp_grf"));
      }
      std::printf("hc_up_grf perf %u rows: upstream %.3f us, 256 GRF %.3f us, %.2fx\n", nrows, bu, bg, bu / bg);
    }
  }

  if (failures) return 1;
  std::printf("hc_up_grf_test: ok\n");
  return 0;
}
