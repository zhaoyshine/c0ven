// mv_xmx_bf16 against [ceil(N/8)][K/16][8][16] packed weights: same products, warm and cold times.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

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

constexpr uint32_t PACK_ROWS = 8;

struct Shape {
  const char *name;
  uint32_t N;
  uint32_t K;
  uint32_t per_step;
};

}

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  const uint32_t card = 0;
  ze::List L(rt, card, ze::List::immediate);
  int failures = 0;

  const Shape shapes[] = {{"router", 513, 2560, 48}, {"ab", 48, 2560, 36}, {"idx_w", 640, 2560, 12},
                          {"ple_k", 10240, 2560, 1}, {"ple_v", 2560, 2560, 1}};
  const uint32_t ntok_values[] = {1, 2, 8};
  const uint32_t max_ntok = 8;
  const uint32_t zero = 0;
  const float one = 1.0f;
  uint16_t *no_yb = nullptr;

  std::mt19937 rng(20261208);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  auto *plan = static_cast<StepPlan *>(rt.alloc_host(sizeof(StepPlan)));
  auto *dPlan = static_cast<StepPlan *>(rt.alloc_device(card, sizeof(StepPlan)));

  double step_old = 0.0, step_new = 0.0, step_cold_old = 0.0, step_cold_new = 0.0;
  const size_t l2 = (size_t)16 << 20;
  for (const Shape &s : shapes) {
    const uint32_t N = s.N, K = s.K, ks = N < 128 ? 16 : 4;
    const uint32_t padded = (N + PACK_ROWS - 1) / PACK_ROWS * PACK_ROWS;
    const size_t wn = (size_t)N * K;
    std::vector<uint16_t> W(wn), WP((size_t)padded * K, 0);
    for (auto &v : W) v = to_bf16(normal(rng) * 0.05f);
    for (uint32_t n = 0; n < N; n++)
      for (uint32_t k = 0; k < K; k++)
        WP[((size_t)(n / PACK_ROWS) * (K / 16) + k / 16) * (PACK_ROWS * 16) + (n % PACK_ROWS) * 16 + (k % 16)] =
            W[(size_t)n * K + k];
    std::vector<uint16_t> XB((size_t)max_ntok * K);
    for (auto &v : XB) v = to_bf16(normal(rng));

    auto *dW = static_cast<uint16_t *>(rt.alloc_device(card, wn * 2));
    auto *dWP = static_cast<uint16_t *>(rt.alloc_device(card, WP.size() * 2));
    auto *dXB = static_cast<uint16_t *>(rt.alloc_device(card, XB.size() * 2));
    float *dY[2] = {static_cast<float *>(rt.alloc_device(card, (size_t)N * max_ntok * 4)),
                    static_cast<float *>(rt.alloc_device(card, (size_t)N * max_ntok * 4))};
    const size_t wbytes = wn * 2, pbytes = WP.size() * 2;
    const uint32_t copies = wbytes >= l2 ? 1 : (uint32_t)std::max<size_t>(8, (l2 + wbytes - 1) / wbytes);
    const size_t wstride = (wbytes + 255) & ~(size_t)255, pstride = (pbytes + 255) & ~(size_t)255;
    auto *dWcold = static_cast<uint8_t *>(rt.alloc_device(card, copies * wstride));
    auto *dWPcold = static_cast<uint8_t *>(rt.alloc_device(card, copies * pstride));
    L.copy(dW, W.data(), wbytes);
    L.copy(dWP, WP.data(), pbytes);
    L.copy(dXB, XB.data(), XB.size() * 2);
    L.copy(dWcold, W.data(), wbytes);
    L.copy(dWPcold, WP.data(), pbytes);
    for (uint32_t c = 1; c < copies; c++) {
      L.copy(dWcold + (size_t)c * wstride, dWcold, wbytes);
      L.copy(dWPcold + (size_t)c * pstride, dWPcold, pbytes);
    }
    L.synchronize();

    auto launch = [&](ze::List &l, const char *module, const char *kernel, const uint16_t *Wb, float *y) {
      l.launch(lib.get(card, module, kernel), {Wb, N, K, K, dXB, dPlan, y, N, zero, one, N, ks, no_yb}, (N + 15) / 16,
               1, 1, 16 * ks);
    };
    auto warm_old = [&](ze::List &l, float *y, uint32_t) { launch(l, "common", "mv_xmx_bf16", dW, y); };
    auto warm_pack = [&](ze::List &l, float *y, uint32_t) { launch(l, "mv_bf16_pack", "mv_xmx_bf16_pack", dWP, y); };
    auto cold_old = [&](ze::List &l, float *y, uint32_t i) {
      launch(l, "common", "mv_xmx_bf16",
             reinterpret_cast<const uint16_t *>(dWcold + (size_t)(i % copies) * wstride), y);
    };
    auto cold_pack = [&](ze::List &l, float *y, uint32_t i) {
      launch(l, "mv_bf16_pack", "mv_xmx_bf16_pack",
             reinterpret_cast<const uint16_t *>(dWPcold + (size_t)(i % copies) * pstride), y);
    };

    for (uint32_t ntok : ntok_values) {
      std::memset(plan, 0, sizeof(StepPlan));
      plan->nrows = ntok;
      L.copy(dPlan, plan, sizeof(StepPlan));
      const size_t yn = (size_t)N * ntok;
      const float nan = std::nanf("");
      L.fill(dY[0], &nan, sizeof nan, yn * 4);
      L.fill(dY[1], &nan, sizeof nan, yn * 4);
      warm_old(L, dY[0], 0);
      warm_pack(L, dY[1], 0);
      std::vector<float> y[2] = {std::vector<float>(yn), std::vector<float>(yn)};
      L.copy(y[0].data(), dY[0], yn * 4);
      L.copy(y[1].data(), dY[1], yn * 4);
      L.synchronize();
      const bool same = std::memcmp(y[0].data(), y[1].data(), yn * 4) == 0;
      std::printf("bf16_small_pack %s N=%u K=%u ntok=%u: %s\n", s.name, N, K, ntok, same ? "same" : "DIFFER");
      failures += !same;
    }

    std::memset(plan, 0, sizeof(StepPlan));
    plan->nrows = 1;
    L.copy(dPlan, plan, sizeof(StepPlan));
    L.synchronize();
    const uint32_t iters = 200, reps = 5;
    auto bench = [&](auto &&fn) {
      double best = 1e30;
      for (uint32_t r = 0; r < reps; r++) {
        ze::List list(rt, card, ze::List::regular, false, false);
        for (uint32_t i = 0; i < iters; i++) fn(list, dY[0], i);
        list.close();
        auto t0 = std::chrono::steady_clock::now();
        list.execute();
        list.synchronize();
        auto t1 = std::chrono::steady_clock::now();
        best = std::min(best, std::chrono::duration<double, std::micro>(t1 - t0).count() / iters);
      }
      return best;
    };
    const double t_old = bench(warm_old);
    const double t_pack = bench(warm_pack);
    const double c_old = bench(cold_old);
    const double c_pack = bench(cold_pack);
    step_old += t_old * s.per_step;
    step_new += t_pack * s.per_step;
    step_cold_old += c_old * s.per_step;
    step_cold_new += c_pack * s.per_step;
    const double bytes = (double)wn * 2;
    std::printf("bf16_small_pack perf %s N=%u K=%u: old %.3f us %.1f GB/s, packed %.3f us %.1f GB/s, %.2fx\n", s.name,
                N, K, t_old, bytes / t_old / 1000.0, t_pack, bytes / t_pack / 1000.0, t_old / t_pack);
    std::printf("bf16_small_pack cold %s N=%u K=%u copies=%u: old %.3f us %.1f GB/s, packed %.3f us %.1f GB/s, %.2fx\n",
                s.name, N, K, copies, c_old, bytes / c_old / 1000.0, c_pack, bytes / c_pack / 1000.0, c_old / c_pack);

    rt.free(dW);
    rt.free(dWP);
    rt.free(dXB);
    rt.free(dY[0]);
    rt.free(dY[1]);
    rt.free(dWcold);
    rt.free(dWPcold);
  }

  std::printf("bf16_small_pack per step (router x48, ab x36, idx_w x12, ple_k x1, ple_v x1): old %.3f us, packed %.3f "
              "us, %.2fx\n",
              step_old, step_new, step_old / step_new);
  std::printf("bf16_small_pack per step cold: old %.3f us, packed %.3f us, %.2fx\n", step_cold_old, step_cold_new,
              step_cold_old / step_cold_new);
  rt.free(plan);
  rt.free(dPlan);
  if (failures) return 1;
  std::printf("bf16_small_pack_test: ok\n");
  return 0;
}
