#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "models/qwen4exp/alchemist/pref.h"
#include "models/qwen4exp/kernel_sizes.h"
#include "models/qwen4exp/layout.h"
#include "step.h"
#include "tests/test_util.h"
#include "ze/library.h"

using namespace engine;

namespace {

uint32_t bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

uint64_t fnv1a(const void *p, size_t n) {
  uint64_t h = 1469598103934665603ull;
  const auto *b = static_cast<const unsigned char *>(p);
  for (size_t i = 0; i < n; i++) {
    h ^= b[i];
    h *= 1099511628211ull;
  }
  return h;
}

}

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  const uint32_t card = 0;
  ze::List L(rt, card, ze::List::immediate);
  int failures = 0;

  {
    bool ok = !alchemist_pref_parse(nullptr) && !alchemist_pref_parse("") && !alchemist_pref_parse("0") &&
              alchemist_pref_parse("1") && alchemist_pref_parse("yes");
    ok = ok && alchemist_pref_on() == alchemist_pref_parse(std::getenv("ALCHEMIST_PREF_ON"));
    if (!ok) {
      std::printf("FAIL alchemist_pref_on\n");
      failures++;
    }
  }

  const uint32_t width = STEP_MAX_ROWS, lw = Q_HC_LR + Q_HC;
  auto *plan = static_cast<StepPlan *>(rt.alloc_host(sizeof(StepPlan)));
  auto *P = static_cast<float *>(rt.alloc_host((size_t)2 * width * Q_EMBD * 4));
  auto *inject = static_cast<float *>(rt.alloc_host((size_t)width * lw * 4));
  auto *gamma = static_cast<float *>(rt.alloc_host((size_t)Q_HC * Q_EMBD * 4));
  auto *Rf = static_cast<float *>(rt.alloc_host((size_t)width * Q_HC_DIM * 4));
  auto *Rn = static_cast<float *>(rt.alloc_host((size_t)width * Q_HC_DIM * 4));
  auto *Of = static_cast<float *>(rt.alloc_host((size_t)width * Q_HC_DIM * 4));
  auto *On = static_cast<float *>(rt.alloc_host((size_t)width * Q_HC_DIM * 4));
  auto *Bf = static_cast<uint16_t *>(rt.alloc_host((size_t)width * Q_HC_DIM * 2));
  auto *Bn = static_cast<uint16_t *>(rt.alloc_host((size_t)width * Q_HC_DIM * 2));
  std::mt19937 rng(7);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  for (size_t i = 0; i < (size_t)2 * width * Q_EMBD; i++) P[i] = normal(rng);
  P[0] = -0.0f;
  P[1] = 0.0f;
  P[(size_t)width * Q_EMBD] = -0.0f;
  P[(size_t)width * Q_EMBD + 1] = -0.0f;
  for (size_t i = 0; i < (size_t)width * lw; i++) inject[i] = normal(rng);
  for (size_t i = 0; i < (size_t)Q_HC * Q_EMBD; i++) gamma[i] = 0.5f * normal(rng) + 1.0f;

  for (uint32_t ncards : {1u, 2u})
    for (uint32_t nrows : {1u, 2u, 8u, 16u}) {
      std::memset(plan, 0, sizeof(StepPlan));
      plan->nrows = nrows;
      const size_t n = (size_t)nrows * Q_HC_DIM;
      std::fill(Rf, Rf + n, 0.25f);
      std::fill(Rn, Rn + n, 0.25f);
      std::memset(Of, 0, n * 4);
      std::memset(On, 0, n * 4);
      std::memset(Bf, 0, n * 2);
      std::memset(Bn, 0, n * 2);
      L.launch(lib.get(card, "qwen4exp", "hc_combine_norm"), {P, ncards, width, inject, lw, gamma, plan, Rf, Of, Bf},
               Q_HC, nrows, 1, 256);
      L.launch(lib.get(card, "qwen4exp_hc_split", "hc_combine_pair"), {P, ncards, width, inject, lw, plan, Rn},
               Q_EMBD / 64, nrows, 1, 64);
      L.launch(lib.get(card, "qwen4exp_hc_split", "hc_norm_next"), {Rn, gamma, plan, On, Bn}, Q_HC, nrows, 1, 256);
      L.synchronize();
      if (std::memcmp(Rf, Rn, n * 4) != 0) {
        std::printf("FAIL hc_combine_split R, %u cards, %u rows\n", ncards, nrows);
        failures++;
      }
      if (std::memcmp(Of, On, n * 4) != 0) {
        std::printf("FAIL hc_combine_split out, %u cards, %u rows\n", ncards, nrows);
        failures++;
      }
      if (std::memcmp(Bf, Bn, n * 2) != 0) {
        std::printf("FAIL hc_combine_split outb, %u cards, %u rows\n", ncards, nrows);
        failures++;
      }
      if (ncards == 2 && nrows == 8) {
        const uint64_t hash = fnv1a(Of, n * 4);
        const uint32_t first = bits(Of[0]), last = bits(Of[n - 1]);
        std::printf("hc_split out hash %016llx first %08x last %08x\n", (unsigned long long)hash, first, last);
        if (rt.cards()[card].is_hpg()) {
          if (hash != 0x87cfe8c947b6ac79ull) {
            std::printf("FAIL hc_split out hash %016llx, want 87cfe8c947b6ac79\n", (unsigned long long)hash);
            failures++;
          }
          if (first != 0x3e34d6eau || last != 0x40024a6fu) {
            std::printf("FAIL hc_split out first/last %08x %08x, want 3e34d6ea 40024a6f\n", first, last);
            failures++;
          }
        }
      }
    }

  auto *dInj = static_cast<float *>(rt.alloc_device(card, (size_t)width * lw * 4));
  auto *dGamma = static_cast<float *>(rt.alloc_device(card, (size_t)Q_HC * Q_EMBD * 4));
  auto *dR = static_cast<float *>(rt.alloc_device(card, (size_t)width * Q_HC_DIM * 4));
  auto *dN = static_cast<float *>(rt.alloc_device(card, (size_t)width * Q_HC_DIM * 4));
  auto *dB = static_cast<uint16_t *>(rt.alloc_device(card, (size_t)width * Q_HC_DIM * 2));
  std::vector<float> rinit((size_t)width * Q_HC_DIM, 0.25f);
  L.copy(dInj, inject, (size_t)width * lw * 4);
  L.copy(dGamma, gamma, (size_t)Q_HC * Q_EMBD * 4);
  L.copy(dR, rinit.data(), (size_t)width * Q_HC_DIM * 4);
  L.synchronize();

  double fused_us[3] = {}, split_us[3] = {};
  const uint32_t perf_rows[] = {1, 2, 8};
  for (uint32_t ci = 0; ci < 3; ci++) {
    const uint32_t nrows = perf_rows[ci];
    const uint32_t iters = 400, reps = 5;
    std::memset(plan, 0, sizeof(StepPlan));
    plan->nrows = nrows;
    double best_f = 1e30, best_s = 1e30;
    for (uint32_t rep = 0; rep < reps; rep++) {
      ze::List fused(rt, card, ze::List::regular, false, false);
      for (uint32_t i = 0; i < iters; i++)
        fused.launch(lib.get(card, "qwen4exp", "hc_combine_norm"),
                     {P, 2u, width, dInj, lw, dGamma, plan, dR, dN, dB}, Q_HC, nrows, 1, 256);
      fused.close();
      auto f0 = std::chrono::steady_clock::now();
      fused.execute();
      fused.synchronize();
      auto f1 = std::chrono::steady_clock::now();
      best_f = std::min(best_f, std::chrono::duration<double, std::micro>(f1 - f0).count() / iters);

      ze::List split(rt, card, ze::List::regular, false, false);
      for (uint32_t i = 0; i < iters; i++) {
        split.launch(lib.get(card, "qwen4exp_hc_split", "hc_combine_pair"), {P, 2u, width, dInj, lw, plan, dR},
                     Q_EMBD / 64, nrows, 1, 64);
        split.launch(lib.get(card, "qwen4exp_hc_split", "hc_norm_next"), {dR, dGamma, plan, dN, dB}, Q_HC, nrows, 1,
                     256);
      }
      split.close();
      auto s0 = std::chrono::steady_clock::now();
      split.execute();
      split.synchronize();
      auto s1 = std::chrono::steady_clock::now();
      best_s = std::min(best_s, std::chrono::duration<double, std::micro>(s1 - s0).count() / iters);
    }
    fused_us[ci] = best_f;
    split_us[ci] = best_s;
    std::printf("hc_split perf W=%u: fused %.3f us, split %.3f us, %.2fx\n", nrows, best_f, best_s, best_f / best_s);
  }
  for (uint32_t ci = 0; ci < 3; ci++)
    if (!(split_us[ci] < fused_us[ci])) {
      std::printf("FAIL hc_split perf W=%u: split %.3f us not faster than fused %.3f us\n", perf_rows[ci],
                  split_us[ci], fused_us[ci]);
      failures++;
    }

  if (failures) return 1;
  std::printf("hc_split_test: ok\n");
  return 0;
}
