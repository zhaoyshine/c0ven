#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "models/qwen4exp/kernel_sizes.h"
#include "step.h"
#include "tests/test_util.h"
#include "ze/library.h"

using namespace engine;

namespace {

uint16_t to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return (uint16_t)((u + (0x7fffu + ((u >> 16) & 1))) >> 16);
}

uint32_t fbits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

uint32_t ordered(uint32_t u) { return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }

struct Diff {
  size_t count = 0;
  uint32_t max_ulp = 0;
};

Diff compare_f32(const std::vector<float> &a, const std::vector<float> &b) {
  Diff d;
  for (size_t i = 0; i < a.size(); i++) {
    if (std::memcmp(&a[i], &b[i], 4) == 0) continue;
    d.count++;
    const uint32_t x = ordered(fbits(a[i])), y = ordered(fbits(b[i]));
    const uint32_t u = x > y ? x - y : y - x;
    if (u > d.max_ulp) d.max_ulp = u;
  }
  return d;
}

}

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  const uint32_t card = 0;
  ze::List L(rt, card, ze::List::immediate);
  int failures = 0;

  const uint32_t N = Q_HC_LR + Q_HC, K = Q_HC * Q_EMBD, post = Q_HC_LR, max_rows = STEP_MAX_ROWS;
  const uint32_t mode = 1, gx = (N + 15) / 16;
  const float scale = 0.25f;

  std::mt19937 rng(20261209);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<uint16_t> W((size_t)N * K), xb((size_t)max_rows * K);
  std::vector<float> xf((size_t)max_rows * K);
  for (auto &v : W) v = to_bf16(normal(rng) * 0.05f);
  for (auto &v : xf) v = normal(rng);
  for (size_t i = 0; i < xf.size(); i++) xb[i] = to_bf16(xf[i]);

  auto *plan = static_cast<StepPlan *>(rt.alloc_host(sizeof(StepPlan)));
  std::memset(plan, 0, sizeof(StepPlan));
  auto *dPlan = static_cast<StepPlan *>(rt.alloc_device(card, sizeof(StepPlan)));
  auto *dW = static_cast<uint16_t *>(rt.alloc_device(card, W.size() * 2));
  auto *dXb = static_cast<uint16_t *>(rt.alloc_device(card, xb.size() * 2));
  auto *dY = static_cast<float *>(rt.alloc_device(card, (size_t)max_rows * N * 4));
  auto *dYb = static_cast<uint16_t *>(rt.alloc_device(card, (size_t)max_rows * post * 2));
  L.copy(dW, W.data(), W.size() * 2);
  L.copy(dXb, xb.data(), xb.size() * 2);
  L.synchronize();

  auto run = [&](ze::List &l, uint32_t ks, float *y, uint16_t *yb) {
    l.launch(lib.get(card, "common", "mv_xmx_bf16"),
             {dW, N, K, K, dXb, &dPlan->nrows, y, N, mode, scale, post, ks, yb}, gx, 1, 1, 16 * ks);
  };

  const uint32_t iters = 64, reps = 5, ks[2] = {8, 16};
  for (uint32_t ntok : {1u, 8u}) {
    plan->nrows = ntok;
    L.copy(dPlan, plan, sizeof(StepPlan));
    L.synchronize();
    const size_t ny = (size_t)ntok * N, nyb = (size_t)ntok * post;
    std::vector<float> y[2];
    std::vector<uint16_t> yb[2];
    auto capture = [&](uint32_t vi) {
      y[vi].assign(ny, NAN);
      yb[vi].assign(nyb, 0xffff);
      L.copy(dY, y[vi].data(), ny * 4);
      L.copy(dYb, yb[vi].data(), nyb * 2);
      run(L, ks[vi], dY, dYb);
      L.copy(y[vi].data(), dY, ny * 4);
      L.copy(yb[vi].data(), dYb, nyb * 2);
      L.synchronize();
    };
    capture(0);
    capture(1);
    const Diff d = compare_f32(y[0], y[1]);
    const bool same_yb = std::memcmp(yb[0].data(), yb[1].data(), nyb * 2) == 0;
    if (!same_yb) {
      std::printf("FAIL hc_ks16 ntok=%u: yb differs between ksplit 8 and 16\n", ntok);
      failures++;
    }

    double us[2] = {};
    for (uint32_t vi = 0; vi < 2; vi++) {
      run(L, ks[vi], dY, dYb);
      L.synchronize();
      std::vector<double> times;
      for (uint32_t r = 0; r < reps; r++) {
        ze::List l(rt, card, ze::List::immediate);
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t i = 0; i < iters; i++) run(l, ks[vi], dY, dYb);
        l.synchronize();
        const auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / iters);
      }
      std::sort(times.begin(), times.end());
      us[vi] = times[reps / 2];
    }
    std::printf("hc_ks16 ntok=%u: y diff %zu max ulp %u, yb %s; ksplit 8 %.2f us, ksplit 16 %.2f us, %.2fx\n", ntok,
                d.count, d.max_ulp, same_yb ? "identical" : "DIFFERS", us[0], us[1], us[0] / us[1]);
    if (!(us[1] < us[0])) {
      std::printf("FAIL hc_ks16 ntok=%u: ksplit 16 %.2f us not faster than 8 %.2f us\n", ntok, us[1], us[0]);
      failures++;
    }
  }

  for (void *p : {(void *)plan, (void *)dPlan, (void *)dW, (void *)dXb, (void *)dY, (void *)dYb}) rt.free(p);
  if (failures) return 1;
  std::printf("hc_ks16_test: ok\n");
  return 0;
}
