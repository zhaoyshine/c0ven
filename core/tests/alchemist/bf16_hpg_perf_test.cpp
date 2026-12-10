// The BF16 products and hc_up_mix on sub-group block reads against the XMX kernels: warm times (ABBA, median of 5
// rounds) and cold ones (an L2 eviction before each launch), at the shapes the change is for, one and sixteen rows.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

// The warm times this change recorded on two A770s (ENGINE_NO_P2P=1, kernels 12.55.8, one card) and the speedup each
// shape must keep (experiments/alchemist/hc-down-scalar/README.md). The shapes whose weights fit an L2 are
// latency-bound and gain the most; ple_k and df_gu are bandwidth-bound and gain little warm. hc_up_mix is slower warm
// past eight rows, where its scalar cost grows with the token count, and faster cold.
//
// The ratio is what the assertion holds: a launch's own overhead dilutes it rather than breaking it. The cold times
// are printed for reference and not asserted, because an eviction copy through the copy engine does not always leave
// the L2; the experiment's table is the cold record.
struct Want {
  const char *name;
  uint32_t ntok;
  double warm;
  double ref_us, alt_us;
};

const Want kWant[] = {
    {"hc_down", 1, 2.5, 50.2, 12.2},
    {"router", 1, 1.8, 25.7, 3.8},
    {"df_gu", 1, 0.95, 117.3, 110.3},
    {"df_gu", 16, 1.2, 359.1, 237.8},
    {"hc_up_mix", 1, 1.0, 14.1, 9.3},
    {"hc_up_mix", 8, 0.75, 28.3, 33.4},
};

}  // namespace

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  ze::Library *lp = &lib;  // the lambdas below capture by value: a pointer keeps the modules' cache writable
  const uint32_t card = 0;
  const bool hpg = rt.cards()[card].is_hpg();
  int failures = 0;

  std::mt19937 rng(20261210);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  auto *plan = static_cast<StepPlan *>(rt.alloc_host(sizeof(StepPlan)));
  std::memset(plan, 0, sizeof(StepPlan));
  auto *dPlan = static_cast<StepPlan *>(rt.alloc_device(card, sizeof(StepPlan)));
  ze::List copy_list(rt, card, ze::List::immediate);

  // The eviction: two buffers of the size an L2 is not, copied into each other before a cold launch.
  const size_t evict_bytes = 64u << 20;
  auto *dEvict0 = static_cast<uint8_t *>(rt.alloc_device(card, evict_bytes));
  auto *dEvict1 = static_cast<uint8_t *>(rt.alloc_device(card, evict_bytes));

  struct Shape {
    const char *name;
    uint32_t ntok, rows, K;
    std::function<void(ze::List &)> ref, alt;
  };
  std::vector<Shape> shapes;

  for (const Want &w : kWant) {
    if (std::strcmp(w.name, "hc_up_mix") == 0) continue;
    const bool down = std::strcmp(w.name, "hc_down") == 0;
    const uint32_t rows = down ? Q_HC_LR + Q_HC : std::strcmp(w.name, "router") == 0 ? 513 : 7680;
    const uint32_t K = down ? Q_HC * Q_EMBD : Q_EMBD;
    const uint32_t post = down ? Q_HC_LR : rows, mode = down ? 1u : 0u, ks = down ? 8u : 4u;
    const float scale = down ? 0.25f : 1.0f;

    std::vector<uint16_t> W((size_t)rows * K);
    std::vector<uint16_t> xb((size_t)STEP_MAX_ROWS * K);
    for (auto &v : W) v = to_bf16(normal(rng) * 0.05f);
    for (auto &v : xb) v = to_bf16(normal(rng));
    auto *dW = static_cast<uint16_t *>(rt.alloc_device(card, W.size() * 2));
    auto *dXb = static_cast<uint16_t *>(rt.alloc_device(card, xb.size() * 2));
    auto *dY = static_cast<float *>(rt.alloc_device(card, (size_t)STEP_MAX_ROWS * rows * 4));
    auto *dYb = static_cast<uint16_t *>(rt.alloc_device(card, (size_t)STEP_MAX_ROWS * post * 2));
    copy_list.copy(dW, W.data(), W.size() * 2);
    copy_list.copy(dXb, xb.data(), xb.size() * 2);
    copy_list.synchronize();
    uint16_t *yb_p = down ? dYb : nullptr;
    const uint32_t *nrows = &dPlan->nrows;
    shapes.push_back({w.name, w.ntok, rows, K,
                      [=](ze::List &l) {
                        l.launch(lp->get(card, "common", "mv_xmx_bf16"),
                                 {dW, rows, K, K, dXb, nrows, dY, rows, mode, scale, post, ks, yb_p}, (rows + 15) / 16, 1,
                                 1, 16 * ks);
                      },
                      [=](ze::List &l) {
                        alchemist::launch_bf16_hpg(
                            l, [&](const char *name) { return lp->get(card, "qwen4exp_bf16_hpg", name); }, dW, rows, K,
                            dXb, nrows, dY, rows, mode, scale, post, yb_p);
                      }});
  }

  // hc_up_mix: Q_EMBD values of x from the 4 streams' rows.
  std::vector<uint16_t> upW((size_t)Q_EMBD * Q_HC * Q_HC_LR), lrb((size_t)STEP_MAX_ROWS * Q_HC_LR);
  std::vector<float> nf((size_t)STEP_MAX_ROWS * Q_HC_DIM);
  for (auto &v : upW) v = to_bf16(normal(rng) * 0.05f);
  for (auto &v : lrb) v = to_bf16(normal(rng));
  for (auto &v : nf) v = normal(rng);
  auto *dUp = static_cast<uint16_t *>(rt.alloc_device(card, upW.size() * 2));
  auto *dLrb = static_cast<uint16_t *>(rt.alloc_device(card, lrb.size() * 2));
  auto *dN = static_cast<float *>(rt.alloc_device(card, nf.size() * 4));
  auto *dX = static_cast<float *>(rt.alloc_device(card, (size_t)STEP_MAX_ROWS * Q_EMBD * 4));
  auto *dXb16 = static_cast<uint16_t *>(rt.alloc_device(card, (size_t)STEP_MAX_ROWS * Q_EMBD * 2));
  auto *dA8 = static_cast<uint8_t *>(rt.alloc_device(card, (size_t)STEP_MAX_ROWS * (Q_EMBD + Q_EMBD / 8)));
  copy_list.copy(dUp, upW.data(), upW.size() * 2);
  copy_list.copy(dLrb, lrb.data(), lrb.size() * 2);
  copy_list.copy(dN, nf.data(), nf.size() * 4);
  copy_list.synchronize();
  for (const Want &w : kWant) {
    if (std::strcmp(w.name, "hc_up_mix") != 0) continue;
    const char *mod = w.ntok <= STEP_NARROW_ROWS ? "qwen4exp_r8" : "qwen4exp";
    shapes.push_back({w.name, w.ntok, Q_EMBD, Q_HC * Q_HC_LR,
                      [=](ze::List &l) {
                        l.launch(lp->get(card, mod, "hc_up_mix_xmx"), {dUp, dLrb, dN, dPlan, dX, dA8, dXb16},
                                 Q_EMBD / 32, 1, 1, 128);
                      },
                      [=](ze::List &l) {
                        alchemist::launch_hc_up_mix_hpg(
                            l, [&](const char *name) { return lp->get(card, "qwen4exp_hc_up_hpg", name); }, dUp, dLrb, dN,
                            dPlan, dX, dA8, dXb16, Q_HC * Q_EMBD);
                      }});
  }

  for (const Shape &s : shapes) {
    const Want *want = nullptr;
    for (const Want &w : kWant)
      if (std::strcmp(w.name, s.name) == 0 && w.ntok == s.ntok) want = &w;
    plan->nrows = s.ntok;
    ze::List plan_copy(rt, card, ze::List::immediate);
    plan_copy.copy(dPlan, plan, sizeof(StepPlan));
    plan_copy.synchronize();

    // A warm-up of at least 50 ms, then five rounds, each with the upstream kernel first in one round and second in the
    // next, so a clock that drifts moves both.
    const uint32_t iters = 200;  // a launch's own overhead would otherwise be most of a small kernel's time
    {
      ze::List warm(rt, card, ze::List::regular, false, false);
      for (uint32_t i = 0; i < 50; i++) s.ref(warm);
      warm.close();
      warm.execute();
      warm.synchronize();
    }
    auto time_one = [&](const std::function<void(ze::List &)> &fn) {
      ze::List l(rt, card, ze::List::regular, false, false);
      for (uint32_t i = 0; i < iters; i++) fn(l);
      l.close();
      const auto t0 = Clock::now();
      l.execute();
      l.synchronize();
      return us_between(t0, Clock::now()) / iters;
    };
    std::vector<double> ref_us, alt_us;
    for (uint32_t round = 0; round < 5; round++) {
      const bool ref_first = round % 2 == 0;
      ref_us.push_back(time_one(ref_first ? s.ref : s.alt));
      alt_us.push_back(time_one(ref_first ? s.alt : s.ref));
    }
    const double ref = median(ref_us), alt = median(alt_us);

    // Cold: an eviction copy, then one launch, the smallest of five.
    ze::List ev(rt, card, ze::List::immediate);
    std::vector<double> ref_cold, alt_cold;
    for (uint32_t i = 0; i < 5; i++) {
      auto cold_one = [&](const std::function<void(ze::List &)> &fn) {
        ev.copy(dEvict1, dEvict0, evict_bytes);
        ev.synchronize();
        ze::List l(rt, card, ze::List::immediate);
        const auto t0 = Clock::now();
        fn(l);
        l.synchronize();
        return us_between(t0, Clock::now());
      };
      const bool ref_first = i % 2 == 0;
      ref_cold.push_back(cold_one(ref_first ? s.ref : s.alt));
      alt_cold.push_back(cold_one(ref_first ? s.alt : s.ref));
    }
    const double ref_c = *std::min_element(ref_cold.begin(), ref_cold.end());
    const double alt_c = *std::min_element(alt_cold.begin(), alt_cold.end());

    std::printf("%-10s T=%-2u %5ux%-6u warm %8.2f -> %8.2f us (%.2fx), cold %8.2f -> %8.2f us (%.2fx)", s.name, s.ntok,
                s.rows, s.K, ref, alt, ref / alt, ref_c, alt_c, ref_c / alt_c);
    if (want) std::printf(" | recorded %.1f -> %.1f us", want->ref_us, want->alt_us);
    std::printf("\n");
    if (hpg && want && !(ref / alt >= want->warm)) {
      std::printf("FAIL %s T=%u: warm %.2fx, want %.2fx\n", s.name, s.ntok, ref / alt, want->warm);
      failures++;
    }
  }

  for (void *p : {(void *)plan, (void *)dPlan, (void *)dEvict0, (void *)dEvict1})
    rt.free(p);
  if (failures) return 1;
  std::printf("bf16_hpg_perf_test: ok\n");
  return 0;
}
