// hc_down_pack_partial+reduce against common's mv_xmx_bf16 on hc_down's shape: bit-for-bit outputs and both paths' times.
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

}

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  const uint32_t card = 0;
  ze::List L(rt, card, ze::List::immediate);
  int failures = 0;

  const uint32_t N = 324, K = 10240, post = 320, mode = 1, ksplit = 8, max_rows = 8;
  const float scale = 0.25f;
  const uint32_t ntiles = (N + 7) / 8, ksteps = K / 16;

  std::mt19937 rng(20261208);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<uint16_t> W((size_t)N * K), xb((size_t)max_rows * K);
  std::vector<float> xf((size_t)max_rows * K);
  for (auto &v : W) v = to_bf16(normal(rng) * 0.05f);
  for (auto &v : xf) v = normal(rng);
  for (size_t i = 0; i < xf.size(); i++) xb[i] = to_bf16(xf[i]);

  std::vector<uint16_t> packed((size_t)ntiles * ksteps * 8 * 16, 0);
  for (uint32_t t = 0; t < ntiles; t++)
    for (uint32_t ks = 0; ks < ksteps; ks++)
      for (uint32_t lane = 0; lane < 8; lane++) {
        const uint32_t n = t * 8 + lane;
        if (n >= N) continue;
        for (uint32_t j = 0; j < 16; j++)
          packed[((size_t)(t * ksteps + ks) * 8 + lane) * 16 + j] = W[(size_t)n * K + ks * 16 + j];
      }

  std::vector<uint32_t> packed_soa((size_t)ntiles * ksteps * 64, 0);
  for (uint32_t t = 0; t < ntiles; t++)
    for (uint32_t ks = 0; ks < ksteps; ks++)
      for (uint32_t w = 0; w < 8; w++)
        for (uint32_t lane = 0; lane < 8; lane++) {
          const uint32_t n = t * 8 + lane;
          if (n >= N) continue;
          const uint16_t lo = W[(size_t)n * K + ks * 16 + 2 * w];
          const uint16_t hi = W[(size_t)n * K + ks * 16 + 2 * w + 1];
          packed_soa[((size_t)(t * ksteps + ks) * 8 + w) * 8 + lane] = (uint32_t)lo | ((uint32_t)hi << 16);
        }

  auto *plan = static_cast<StepPlan *>(rt.alloc_host(sizeof(StepPlan)));
  std::memset(plan, 0, sizeof(StepPlan));
  auto *dPlan = static_cast<StepPlan *>(rt.alloc_device(card, sizeof(StepPlan)));
  auto *dW = static_cast<uint16_t *>(rt.alloc_device(card, W.size() * 2));
  auto *dWp = static_cast<uint16_t *>(rt.alloc_device(card, packed.size() * 2));
  auto *dWpSoa = static_cast<uint32_t *>(rt.alloc_device(card, packed_soa.size() * 4));
  auto *dXb = static_cast<uint16_t *>(rt.alloc_device(card, xb.size() * 2));
  auto *dX = static_cast<float *>(rt.alloc_device(card, xf.size() * 4));
  auto *dPart = static_cast<float *>(rt.alloc_device(card, (size_t)ksplit * max_rows * N * 4));
  auto *dYOld = static_cast<float *>(rt.alloc_device(card, (size_t)max_rows * N * 4));
  auto *dYNew = static_cast<float *>(rt.alloc_device(card, (size_t)max_rows * N * 4));
  L.copy(dW, W.data(), W.size() * 2);
  L.copy(dWp, packed.data(), packed.size() * 2);
  L.copy(dWpSoa, packed_soa.data(), packed_soa.size() * 4);
  L.copy(dXb, xb.data(), xb.size() * 2);
  L.copy(dX, xf.data(), xf.size() * 4);
  L.synchronize();

  const uint32_t gx_old = (N + 15) / 16, lx_old = 128;
  const uint32_t gx_new = ntiles * ksplit, lx_new = 8;
  const uint32_t gx_red = (N + 63) / 64;
  uint16_t *no_yb = nullptr;
  auto launch_old = [&](ze::List &l, float *y) {
    l.launch(lib.get(card, "common", "mv_xmx_bf16"),
             {dW, N, K, K, dXb, &dPlan->nrows, y, N, mode, scale, post, ksplit, no_yb}, gx_old, 1, 1, lx_old);
  };
  auto launch_new = [&](ze::List &l, float *y) {
    l.launch(lib.get(card, "hc_down_pack", "hc_down_pack_partial"), {dWp, N, K, dXb, &dPlan->nrows, dPart}, gx_new, 1,
             1, lx_new);
    l.launch(lib.get(card, "hc_down_pack", "hc_down_pack_reduce"), {dPart, N, &dPlan->nrows, N, mode, scale, post, y},
             gx_red, 1, 1, 64);
  };
  auto launch_new_soa = [&](ze::List &l, float *y) {
    l.launch(lib.get(card, "hc_down_pack", "hc_down_pack_partial_soa"), {dWpSoa, N, K, dXb, &dPlan->nrows, dPart},
             gx_new, 1, 1, lx_new);
    l.launch(lib.get(card, "hc_down_pack", "hc_down_pack_reduce"), {dPart, N, &dPlan->nrows, N, mode, scale, post, y},
             gx_red, 1, 1, 64);
  };
  auto launch_ref = [&](ze::List &l, float *y) {
    l.launch(lib.get(card, "common", "matvec_bf16_ks"),
             {dW, N, K, dX, K, &dPlan->nrows, y, N, mode, scale, post}, N, 1, 1, 256);
  };

  for (uint32_t ntok : {1u, 2u, 8u}) {
    plan->nrows = ntok;
    L.copy(dPlan, plan, sizeof(StepPlan));
    const size_t n = (size_t)ntok * N;
    std::vector<float> nanv(n, NAN), old_v(n), new_v(n), soa_v(n);
    L.copy(dYOld, nanv.data(), n * 4);
    L.copy(dYNew, nanv.data(), n * 4);
    launch_old(L, dYOld);
    launch_new(L, dYNew);
    L.copy(old_v.data(), dYOld, n * 4);
    L.copy(new_v.data(), dYNew, n * 4);
    L.copy(dYNew, nanv.data(), n * 4);
    launch_new_soa(L, dYNew);
    L.copy(soa_v.data(), dYNew, n * 4);
    L.synchronize();
    const bool same = std::memcmp(old_v.data(), new_v.data(), n * 4) == 0;
    const bool same_soa = std::memcmp(old_v.data(), soa_v.data(), n * 4) == 0;
    std::printf("hc_down_pack ntok=%u: aos %s, soa %s\n", ntok, same ? "same" : "DIFFER",
                same_soa ? "same" : "DIFFER");
    failures += !same || !same_soa;
  }

  auto bench = [&](int which) {
    const uint32_t iters = 64, reps = 7;
    double best = 1e30;
    for (uint32_t r = 0; r < reps; r++) {
      ze::List l(rt, card, ze::List::regular, false, false);
      for (uint32_t i = 0; i < iters; i++) {
        if (which == 1) {
          launch_new(l, dYNew);
        } else if (which == 2) {
          launch_ref(l, dYNew);
        } else if (which == 3) {
          launch_new_soa(l, dYNew);
        } else {
          launch_old(l, dYOld);
        }
      }
      l.close();
      auto t0 = std::chrono::steady_clock::now();
      l.execute();
      l.synchronize();
      auto t1 = std::chrono::steady_clock::now();
      best = std::min(best, std::chrono::duration<double, std::micro>(t1 - t0).count() / iters);
    }
    return best;
  };

  const double bytes = (double)N * K * 2;
  for (uint32_t ntok : {1u, 2u, 8u}) {
    plan->nrows = ntok;
    L.copy(dPlan, plan, sizeof(StepPlan));
    L.synchronize();
    const double old_us = bench(0), new_us = bench(1), soa_us = bench(3);
    std::printf("hc_down_pack perf ntok=%u: old %.3f us (%.1f GB/s), aos %.3f us (%.1f GB/s), soa %.3f us (%.1f GB/s), "
                "soa/aos %.2fx, old/soa %.2fx\n",
                ntok, old_us, bytes / old_us / 1e3, new_us, bytes / new_us / 1e3, soa_us, bytes / soa_us / 1e3,
                new_us / soa_us, old_us / soa_us);
    if (ntok == 1) {
      const double ref_us = bench(2);
      std::printf("hc_down_pack ref ntok=1: matvec_bf16_ks %.3f us (%.1f GB/s), old/ref %.2fx, packed/ref %.2fx\n",
                  ref_us, bytes / ref_us / 1e3, old_us / ref_us, new_us / ref_us);
    }
  }

  for (void *p : {(void *)plan, (void *)dPlan, (void *)dW, (void *)dWp, (void *)dWpSoa, (void *)dXb, (void *)dX,
                  (void *)dPart, (void *)dYOld, (void *)dYNew})
    rt.free(p);
  if (failures) return 1;
  std::printf("hc_down_pack_test: ok\n");
  return 0;
}
