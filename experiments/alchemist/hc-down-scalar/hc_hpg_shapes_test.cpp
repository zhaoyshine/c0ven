// Experiment: the BF16 products and hc_up_mix on sub-group block reads against the XMX kernels, at the 14 shapes the
// decode step, the draft layer and the MTP pass launch, for 1, 2, 6 and 8 tokens. Warm and cold times, and the RMS and
// largest error each path makes against an FP64 sum. See README.md.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "models/qwen4exp/alchemist/bf16_hpg.h"
#include "models/qwen4exp/alchemist/pref.h"
#include "models/qwen4exp/kernel_sizes.h"
#include "models/qwen4exp/layout.h"
#include "step.h"
#include "tests/test_util.h"
#include "ze/library.h"

using namespace engine;

namespace {

using Clock = std::chrono::steady_clock;

double us_between(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::micro>(b - a).count();
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

uint16_t to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return (uint16_t)((u + (0x7fffu + ((u >> 16) & 1))) >> 16);
}

float from_bf16(uint16_t x) {
  const uint32_t u = (uint32_t)x << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

struct Shape {
  const char *name;
  uint32_t rows, K;
};

// The model's products (core/models/qwen4exp/model.cpp, dflash.cpp, mtp.cpp).
const Shape kShapes[] = {
    {"hc_down", Q_HC_LR + Q_HC, Q_HC * Q_EMBD}, {"router", 513, Q_EMBD},
    {"ab", 48, Q_EMBD},                         {"idx_w", 640, Q_EMBD},
    {"df_akp", 640, Q_EMBD},                    {"df_mkp", 640, Q_EMBD},
    {"df_kv", 1024, Q_EMBD},                    {"ple_k", Q_HC * Q_EMBD, Q_EMBD},
    {"ple_v", Q_EMBD, Q_EMBD},                  {"df_fc", Q_EMBD, DF_FEAT},
    {"df_qkv", 3072, Q_EMBD},                   {"df_o", Q_EMBD, 2048},
    {"df_gu", 7680, Q_EMBD},                    {"df_down", Q_EMBD, 3840},
};

struct Err {
  double sq = 0.0, max = 0.0;
  size_t n = 0;
};

void add(Err &e, double want, float got) {
  const double d = (double)got - want;
  e.sq += d * d;
  if (std::fabs(d) > e.max) e.max = std::fabs(d);
  e.n++;
}

}  // namespace

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  ze::Library *lp = &lib;
  const uint32_t card = 0;
  const bool hpg = rt.cards()[card].is_hpg();
  std::printf("hc_hpg_shapes: card %s, ALCHEMIST_PREF_ON %d\n", hpg ? "HPG" : "not HPG",
              (int)alchemist_pref_on());

  std::mt19937 rng(20261210);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  auto *plan = static_cast<StepPlan *>(rt.alloc_host(sizeof(StepPlan)));
  std::memset(plan, 0, sizeof(StepPlan));
  auto *dPlan = static_cast<StepPlan *>(rt.alloc_device(card, sizeof(StepPlan)));
  const uint32_t *nrows = &dPlan->nrows;
  const size_t evict_bytes = 64u << 20;
  auto *dEvict0 = static_cast<uint8_t *>(rt.alloc_device(card, evict_bytes));
  auto *dEvict1 = static_cast<uint8_t *>(rt.alloc_device(card, evict_bytes));

  std::printf("\n%-9s %5s %6s %3s | %9s %9s %7s | %9s %9s %7s | %9s %9s\n", "shape", "rows", "K", "T", "prod us",
              "hpg us", "warm", "cold us", "cold us", "cold", "fp64 rms", "fp64 max");
  for (const Shape &s : kShapes) {
    const uint32_t rows = s.rows, K = s.K;
    const bool hc_down = rows == Q_HC_LR + Q_HC;
    const uint32_t post = hc_down ? Q_HC_LR : rows, mode = hc_down ? 1u : 0u;
    const float scale = hc_down ? 0.25f : 1.0f;
    std::vector<uint16_t> W((size_t)rows * K), xb((size_t)STEP_MAX_ROWS * K);
    for (auto &v : W) v = to_bf16(normal(rng) * 0.05f);
    for (auto &v : xb) v = to_bf16(normal(rng));
    auto *dW = static_cast<uint16_t *>(rt.alloc_device(card, W.size() * 2));
    auto *dXb = static_cast<uint16_t *>(rt.alloc_device(card, xb.size() * 2));
    auto *dY0 = static_cast<float *>(rt.alloc_device(card, (size_t)STEP_MAX_ROWS * rows * 4));
    auto *dY1 = static_cast<float *>(rt.alloc_device(card, (size_t)STEP_MAX_ROWS * rows * 4));
    auto *dYb0 = static_cast<uint16_t *>(rt.alloc_device(card, (size_t)STEP_MAX_ROWS * post * 2));
    auto *dYb1 = static_cast<uint16_t *>(rt.alloc_device(card, (size_t)STEP_MAX_ROWS * post * 2));
    ze::List init(rt, card, ze::List::immediate);
    init.copy(dW, W.data(), W.size() * 2);
    init.copy(dXb, xb.data(), xb.size() * 2);
    init.synchronize();

    const uint32_t ks = rows < 128 ? 16 : 4;
    auto prod = [&](ze::List &l, float *y, uint16_t *yb) {
      l.launch(lp->get(card, "common", "mv_xmx_bf16"),
               {dW, rows, K, K, dXb, nrows, y, rows, mode, scale, post, ks, yb}, (rows + 15) / 16, 1, 1, 16 * ks);
    };
    std::string mod;  // the build for the step's rows, as the model's rows_module picks common's
    auto hpg_k = [&](ze::List &l, float *y, uint16_t *yb) {
      alchemist::launch_bf16_hpg(l, [&](const char *name) { return lp->get(card, mod, name); }, dW, rows, K,
                                 dXb, nrows, y, rows, mode, scale, post, yb);
    };

    for (uint32_t ntok : {1u, 2u, 6u, 8u, 12u, 16u}) {
      mod = alchemist::bf16_hpg_module(ntok);
      plan->nrows = ntok;
      ze::List plan_copy(rt, card, ze::List::immediate);
      plan_copy.copy(dPlan, plan, sizeof(StepPlan));
      plan_copy.synchronize();

      // Warm: 20 launches a list, the best of 5 rounds, alternating which kernel goes first.
      const uint32_t iters = 20;
      std::vector<double> p_us, h_us;
      for (uint32_t round = 0; round < 5; round++) {
        for (uint32_t which = 0; which < 2; which++) {
          auto time_one = [&](const std::function<void(ze::List &, float *, uint16_t *)> &fn, float *y,
                              uint16_t *yb) {
            ze::List l(rt, card, ze::List::regular, false, false);
            for (uint32_t i = 0; i < iters; i++) fn(l, y, yb);
            l.close();
            const auto t0 = Clock::now();
            l.execute();
            l.synchronize();
            return us_between(t0, Clock::now()) / iters;
          };
          const bool prod_first = (round + which) % 2 == 0;
          const double a = prod_first ? time_one(prod, dY0, dYb0) : time_one(hpg_k, dY1, dYb1);
          const double b = prod_first ? time_one(hpg_k, dY1, dYb1) : time_one(prod, dY0, dYb0);
          (prod_first ? p_us : h_us).push_back(a);
          (prod_first ? h_us : p_us).push_back(b);
        }
      }
      const double p_warm = median(p_us), h_warm = median(h_us);

      // Cold: an eviction copy before each single launch, the best of 5.
      std::vector<double> p_cold, h_cold;
      ze::List ev(rt, card, ze::List::immediate);
      for (uint32_t i = 0; i < 5; i++) {
        for (uint32_t which = 0; which < 2; which++) {
          auto cold = [&](const std::function<void(ze::List &, float *, uint16_t *)> &fn, float *y, uint16_t *yb) {
            ev.copy(dEvict1, dEvict0, evict_bytes);
            ev.synchronize();
            ze::List l(rt, card, ze::List::immediate);
            const auto t0 = Clock::now();
            fn(l, y, yb);
            l.synchronize();
            return us_between(t0, Clock::now());
          };
          if (which == 0) {
            p_cold.push_back(cold(prod, dY0, dYb0));
            h_cold.push_back(cold(hpg_k, dY1, dYb1));
          } else {
            h_cold.push_back(cold(hpg_k, dY1, dYb1));
            p_cold.push_back(cold(prod, dY0, dYb0));
          }
        }
      }
      const double p_c = *std::min_element(p_cold.begin(), p_cold.end());
      const double h_c = *std::min_element(h_cold.begin(), h_cold.end());

      // Accuracy: both paths with no post, against the FP64 sum of 16 rows.
      Err ep, eh;
      {
        std::vector<float> a((size_t)ntok * rows), b((size_t)ntok * rows);
        ze::List raw(rt, card, ze::List::immediate);
        raw.launch(lp->get(card, "common", "mv_xmx_bf16"),
                   {dW, rows, K, K, dXb, nrows, dY0, rows, 0u, 1.0f, 0u, ks, (uint16_t *)nullptr}, (rows + 15) / 16, 1,
                   1, 16 * ks);
        alchemist::launch_bf16_hpg(raw, [&](const char *name) { return lp->get(card, mod, name); }, dW, rows,
                                   K, dXb, nrows, dY1, rows, 0u, 1.0f, 0u, nullptr);
        raw.copy(a.data(), dY0, a.size() * 4);
        raw.copy(b.data(), dY1, b.size() * 4);
        raw.synchronize();
        const uint32_t sampled = std::min(16u, rows);
        for (uint32_t i = 0; i < sampled; i++) {
          const uint32_t r = sampled == rows ? i : (uint32_t)((uint64_t)i * rows / sampled);
          for (uint32_t t = 0; t < ntok; t++) {
            long double sum = 0.0L;
            for (uint32_t k = 0; k < K; k++)
              sum += (long double)from_bf16(W[(size_t)r * K + k]) * (long double)from_bf16(xb[(size_t)t * K + k]);
            add(ep, (double)sum, a[(size_t)t * rows + r]);
            add(eh, (double)sum, b[(size_t)t * rows + r]);
          }
        }
      }
      std::printf("%-9s %5u %6u %3u | %9.2f %9.2f %6.2fx | %9.2f %9.2f %6.2fx | %9.3e %9.3e\n", s.name, rows, K,
                  ntok, p_warm, h_warm, p_warm / h_warm, p_c, h_c, p_c / h_c, std::sqrt(ep.sq / ep.n),
                  std::sqrt(eh.sq / eh.n));
      std::printf("%-9s %5s %6s %3s | %9s %9s %7s | %9s %9s %7s | prod max %.3e hpg max %.3e\n", "", "", "", "", "",
                  "", "", "", "", "", ep.max, eh.max);
    }
    for (void *p : {(void *)dW, (void *)dXb, (void *)dY0, (void *)dY1, (void *)dYb0, (void *)dYb1}) rt.free(p);
  }

  // hc_up_mix: the up projection of the 4 streams' 320 rows and the mix, at the same token counts.
  {
    const size_t up_n = (size_t)Q_EMBD * Q_HC * Q_HC_LR;
    std::vector<uint16_t> upW(up_n), lrb((size_t)STEP_MAX_ROWS * Q_HC_LR);
    std::vector<float> nf((size_t)STEP_MAX_ROWS * Q_HC_DIM);
    for (auto &v : upW) v = to_bf16(normal(rng) * 0.05f);
    for (auto &v : lrb) v = to_bf16(normal(rng));
    for (auto &v : nf) v = normal(rng);
    auto *dUp = static_cast<uint16_t *>(rt.alloc_device(card, up_n * 2));
    auto *dLrb = static_cast<uint16_t *>(rt.alloc_device(card, lrb.size() * 2));
    auto *dN = static_cast<float *>(rt.alloc_device(card, nf.size() * 4));
    auto *dX = static_cast<float *>(rt.alloc_device(card, (size_t)STEP_MAX_ROWS * Q_EMBD * 4));
    auto *dXb16 = static_cast<uint16_t *>(rt.alloc_device(card, (size_t)STEP_MAX_ROWS * Q_EMBD * 2));
    auto *dA8 = static_cast<uint8_t *>(rt.alloc_device(card, (size_t)STEP_MAX_ROWS * (Q_EMBD + Q_EMBD / 8)));
    ze::List init(rt, card, ze::List::immediate);
    init.copy(dUp, upW.data(), up_n * 2);
    init.copy(dLrb, lrb.data(), lrb.size() * 2);
    init.copy(dN, nf.data(), nf.size() * 4);
    init.synchronize();
    std::printf("\n%-9s %5s %6s %3s | %9s %9s %7s | %9s %9s %7s\n", "hc_up_mix", "", "", "", "prod us", "hpg us",
                "warm", "cold us", "cold us", "cold");
    for (uint32_t ntok : {1u, 2u, 6u, 8u, 12u, 16u}) {
      plan->nrows = ntok;
      ze::List plan_copy(rt, card, ze::List::immediate);
      plan_copy.copy(dPlan, plan, sizeof(StepPlan));
      plan_copy.synchronize();
      const char *mod = ntok <= STEP_NARROW_ROWS ? "qwen4exp_r8" : "qwen4exp";
      auto prod = [&](ze::List &l) {
        l.launch(lp->get(card, mod, "hc_up_mix_xmx"), {dUp, dLrb, dN, dPlan, dX, dA8, dXb16}, Q_EMBD / 32, 1, 1, 128);
      };
      auto hpg_k = [&](ze::List &l) {
        alchemist::launch_hc_up_mix_hpg(l, [&](const char *name) { return lp->get(card, "hc_up_hpg_probe", name); },
                                        dUp, dLrb, dN, dPlan, dX, dA8, dXb16, Q_HC * Q_EMBD);
      };
      const uint32_t iters = 20;
      std::vector<double> p_us, h_us;
      for (uint32_t round = 0; round < 5; round++) {
        for (uint32_t which = 0; which < 2; which++) {
          auto time_one = [&](const std::function<void(ze::List &)> &fn) {
            ze::List l(rt, card, ze::List::regular, false, false);
            for (uint32_t i = 0; i < iters; i++) fn(l);
            l.close();
            const auto t0 = Clock::now();
            l.execute();
            l.synchronize();
            return us_between(t0, Clock::now()) / iters;
          };
          const bool prod_first = (round + which) % 2 == 0;
          const double a = prod_first ? time_one(prod) : time_one(hpg_k);
          const double b = prod_first ? time_one(hpg_k) : time_one(prod);
          (prod_first ? p_us : h_us).push_back(a);
          (prod_first ? h_us : p_us).push_back(b);
        }
      }
      std::vector<double> p_cold, h_cold;
      ze::List ev(rt, card, ze::List::immediate);
      for (uint32_t i = 0; i < 5; i++) {
        auto cold = [&](const std::function<void(ze::List &)> &fn) {
          ev.copy(dEvict1, dEvict0, evict_bytes);
          ev.synchronize();
          ze::List l(rt, card, ze::List::immediate);
          const auto t0 = Clock::now();
          fn(l);
          l.synchronize();
          return us_between(t0, Clock::now());
        };
        p_cold.push_back(cold(prod));
        h_cold.push_back(cold(hpg_k));
        h_cold.push_back(cold(hpg_k));
        p_cold.push_back(cold(prod));
      }
      const double p_warm = median(p_us), h_warm = median(h_us);
      const double p_c = *std::min_element(p_cold.begin(), p_cold.end());
      const double h_c = *std::min_element(h_cold.begin(), h_cold.end());
      std::printf("%-9s %5u %6u %3u | %9.2f %9.2f %6.2fx | %9.2f %9.2f %6.2fx\n", "hc_up_mix", Q_EMBD,
                  Q_HC * Q_HC_LR, ntok, p_warm, h_warm, p_warm / h_warm, p_c, h_c, p_c / h_c);
    }
    for (void *p : {(void *)dUp, (void *)dLrb, (void *)dN, (void *)dX, (void *)dXb16, (void *)dA8}) rt.free(p);
  }

  for (void *p : {(void *)plan, (void *)dPlan, (void *)dEvict0, (void *)dEvict1}) rt.free(p);
  std::printf("hc_hpg_shapes_test: done\n");
  return 0;
}
