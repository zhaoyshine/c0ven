// Experiment test: hc_norm_next and gdn_recur split across work-groups, bit-exact against the upstream kernels.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "models/qwen4exp/kernel_sizes.h"
#include "models/qwen4exp/layout.h"
#include "step.h"
#include "tests/test_util.h"
#include "ze/library.h"

using namespace engine;

namespace {

constexpr uint32_t OCC_PART = 64;
constexpr uint32_t NVH = 24, NKH = 8, NCH = (2 * NKH + NVH) * Q_GDN_D;
constexpr uint64_t SLOT_STRIDE = (uint64_t)NVH * Q_GDN_D * Q_GDN_D;
constexpr uint32_t GDN_K = NVH * Q_GDN_D, GDN_OA = GDN_K + GDN_K / 8;

int compare_f32(const char *what, const float *ref, const float *got, size_t n) {
  if (std::memcmp(ref, got, n * 4) == 0) {
    std::printf("%s: same (%zu values)\n", what, n);
    return 0;
  }
  double maxd = 0.0, maxr = 0.0;
  size_t ndiff = 0;
  for (size_t i = 0; i < n; i++) {
    const double a = ref[i], b = got[i];
    if (std::memcmp(ref + i, got + i, 4) != 0) ndiff++;
    if (std::fabs(a - b) > maxd) maxd = std::fabs(a - b);
    if (std::fabs(a) > maxr) maxr = std::fabs(a);
  }
  std::printf("%s: DIFFER %zu/%zu values, max abs %.6g, max |ref| %.6g, rel %.3g\n", what, ndiff, n, maxd, maxr,
              maxr > 0.0 ? maxd / maxr : 0.0);
  return 1;
}

int compare_bytes(const char *what, const unsigned char *ref, const unsigned char *got, size_t n) {
  if (std::memcmp(ref, got, n) == 0) {
    std::printf("%s: same (%zu bytes)\n", what, n);
    return 0;
  }
  size_t ndiff = 0;
  for (size_t i = 0; i < n; i++) ndiff += ref[i] != got[i];
  std::printf("%s: DIFFER %zu/%zu bytes\n", what, ndiff, n);
  return 1;
}

}

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  const uint32_t card = 0;
  ze::List L(rt, card, ze::List::immediate);
  int failures = 0;

  auto *plan = static_cast<StepPlan *>(rt.alloc_host(sizeof(StepPlan)));
  auto *dPlan = static_cast<StepPlan *>(rt.alloc_device(card, sizeof(StepPlan)));
  std::mt19937 rng(20261208);
  std::normal_distribution<float> normal(0.0f, 1.0f);

  const uint32_t width = STEP_MAX_ROWS;
  auto *R = static_cast<float *>(rt.alloc_host((size_t)width * Q_HC_DIM * 4));
  auto *gamma = static_cast<float *>(rt.alloc_host((size_t)Q_HC * Q_EMBD * 4));
  auto *sspH = static_cast<float *>(rt.alloc_host((size_t)width * Q_HC * OCC_PART * 4));
  auto *Of = static_cast<float *>(rt.alloc_host((size_t)width * Q_HC_DIM * 4));
  auto *On = static_cast<float *>(rt.alloc_host((size_t)width * Q_HC_DIM * 4));
  auto *Bf = static_cast<uint16_t *>(rt.alloc_host((size_t)width * Q_HC_DIM * 2));
  auto *Bn = static_cast<uint16_t *>(rt.alloc_host((size_t)width * Q_HC_DIM * 2));
  for (size_t i = 0; i < (size_t)width * Q_HC_DIM; i++) R[i] = normal(rng);
  for (size_t i = 0; i < (size_t)Q_HC * Q_EMBD; i++) gamma[i] = 0.5f * normal(rng) + 1.0f;

  for (uint32_t nrows : {1u, 2u, 8u, 16u}) {
    std::memset(plan, 0, sizeof(StepPlan));
    plan->nrows = nrows;
    const size_t n = (size_t)nrows * Q_HC_DIM;
    std::memset(Of, 0, n * 4);
    std::memset(On, 0, n * 4);
    std::memset(Bf, 0, n * 2);
    std::memset(Bn, 0, n * 2);
    L.launch(lib.get(card, "qwen4exp_hc_split", "hc_norm_next"), {R, gamma, plan, Of, Bf}, Q_HC, nrows, 1, 256);
    L.launch(lib.get(card, "qwen4exp_gdn_occ", "hc_norm_next_seg"), {R, plan, sspH}, 2 * Q_HC, nrows, 1, 128);
    L.launch(lib.get(card, "qwen4exp_gdn_occ", "hc_norm_next_merge"), {R, gamma, plan, sspH, On, Bn}, Q_HC, nrows, 1,
             256);
    L.synchronize();
    failures += compare_f32("hc_norm_next out", Of, On, n);
    failures += compare_bytes("hc_norm_next outb", (const unsigned char *)Bf, (const unsigned char *)Bn, n * 2);
  }

  auto *du = static_cast<float *>(rt.alloc_host((size_t)width * NCH * 4));
  auto *dab = static_cast<float *>(rt.alloc_host((size_t)width * 2 * NVH * 4));
  auto *dA = static_cast<float *>(rt.alloc_host((size_t)NVH * 4));
  auto *ddt = static_cast<float *>(rt.alloc_host((size_t)NVH * 4));
  auto *dgb = static_cast<float *>(rt.alloc_host((size_t)width * 2 * NVH * 4));
  auto *dz = static_cast<float *>(rt.alloc_host((size_t)width * GDN_K * 4));
  auto *dnorm = static_cast<float *>(rt.alloc_host((size_t)Q_GDN_D * 4));
  auto *dS0 = static_cast<float *>(rt.alloc_host((size_t)SLOT_STRIDE * 4));
  auto *dSo = static_cast<float *>(rt.alloc_host((size_t)SLOT_STRIDE * 4));
  auto *dSn = static_cast<float *>(rt.alloc_host((size_t)SLOT_STRIDE * 4));
  auto *dSw = static_cast<float *>(rt.alloc_host((size_t)SLOT_STRIDE * 4));
  auto *doOld = static_cast<float *>(rt.alloc_host((size_t)width * GDN_K * 4));
  auto *doNew = static_cast<float *>(rt.alloc_host((size_t)width * GDN_K * 4));
  auto *oaOld = static_cast<unsigned char *>(rt.alloc_host((size_t)width * GDN_OA));
  auto *oaNew = static_cast<unsigned char *>(rt.alloc_host((size_t)width * GDN_OA));
  auto *sspG = static_cast<float *>(rt.alloc_host((size_t)width * NVH * OCC_PART * 4));
  for (size_t i = 0; i < (size_t)width * NCH; i++) du[i] = normal(rng);
  for (size_t i = 0; i < (size_t)width * 2 * NVH; i++) dab[i] = normal(rng);
  for (size_t i = 0; i < NVH; i++) {
    dA[i] = -std::fabs(normal(rng));
    ddt[i] = 0.1f * normal(rng);
  }
  for (size_t i = 0; i < (size_t)width * GDN_K; i++) dz[i] = normal(rng);
  for (size_t i = 0; i < Q_GDN_D; i++) dnorm[i] = 0.5f * normal(rng) + 1.0f;
  for (size_t i = 0; i < SLOT_STRIDE; i++) dS0[i] = 0.5f * normal(rng);
  std::memcpy(dSo, dS0, (size_t)SLOT_STRIDE * 4);
  std::memcpy(dSn, dS0, (size_t)SLOT_STRIDE * 4);
  std::memset(oaOld, 0, (size_t)width * GDN_OA);
  std::memset(oaNew, 0, (size_t)width * GDN_OA);
  std::memset(plan, 0, sizeof(StepPlan));
  plan->nrows = 1;
  plan->rows[0].slot = 0;
  plan->window = 0;
  L.launch(lib.get(card, "qwen4exp", "gdn_recur"),
           {du, NCH, dab, dA, ddt, dgb, dz, dSo, SLOT_STRIDE, dnorm, NKH, NVH, plan, doOld, dSw, oaOld}, NVH,
           width, 1, 4 * Q_GDN_D);
  L.launch(lib.get(card, "qwen4exp_gdn_occ", "gdn_recur_split"),
           {du, NCH, dab, dA, ddt, dgb, dz, dSn, SLOT_STRIDE, dnorm, NKH, NVH, plan, doNew, dSw, sspG}, 2 * NVH,
           width, 1, 256);
  L.launch(lib.get(card, "qwen4exp_gdn_occ", "gdn_recur_finish"), {doNew, sspG, dnorm, dz, NVH, plan, oaNew}, NVH,
           width, 1, 512);
  L.synchronize();
  failures += compare_f32("gdn_recur o", doOld, doNew, GDN_K);
  failures += compare_f32("gdn_recur state", dSo, dSn, (size_t)SLOT_STRIDE);
  failures += compare_bytes("gdn_recur oa8", oaOld, oaNew, GDN_OA);

  auto *ghR = static_cast<float *>(rt.alloc_device(card, (size_t)width * Q_HC_DIM * 4));
  auto *ghG = static_cast<float *>(rt.alloc_device(card, (size_t)Q_HC * Q_EMBD * 4));
  auto *ghSsp = static_cast<float *>(rt.alloc_device(card, (size_t)width * Q_HC * OCC_PART * 4));
  auto *ghO = static_cast<float *>(rt.alloc_device(card, (size_t)width * Q_HC_DIM * 4));
  auto *ghB = static_cast<uint16_t *>(rt.alloc_device(card, (size_t)width * Q_HC_DIM * 2));
  L.copy(ghR, R, (size_t)width * Q_HC_DIM * 4);
  L.copy(ghG, gamma, (size_t)Q_HC * Q_EMBD * 4);
  L.synchronize();
  for (uint32_t nrows : {1u, 2u, 8u, 16u}) {
    std::memset(plan, 0, sizeof(StepPlan));
    plan->nrows = nrows;
    L.copy(dPlan, plan, sizeof(StepPlan));
    L.synchronize();
    const uint32_t iters = 400, reps = 5;
    double old_us = 1e30, new_us = 1e30;
    for (uint32_t rep = 0; rep < reps; rep++) {
      ze::List l(rt, card, ze::List::regular, false, false);
      for (uint32_t i = 0; i < iters; i++)
        l.launch(lib.get(card, "qwen4exp_hc_split", "hc_norm_next"), {ghR, ghG, dPlan, ghO, ghB}, Q_HC, nrows, 1,
                 256);
      l.close();
      auto t0 = std::chrono::steady_clock::now();
      l.execute();
      l.synchronize();
      auto t1 = std::chrono::steady_clock::now();
      old_us = std::min(old_us, std::chrono::duration<double, std::micro>(t1 - t0).count() / iters);

      ze::List n(rt, card, ze::List::regular, false, false);
      for (uint32_t i = 0; i < iters; i++) {
        n.launch(lib.get(card, "qwen4exp_gdn_occ", "hc_norm_next_seg"), {ghR, dPlan, ghSsp}, 2 * Q_HC, nrows, 1,
                 128);
        n.launch(lib.get(card, "qwen4exp_gdn_occ", "hc_norm_next_merge"), {ghR, ghG, dPlan, ghSsp, ghO, ghB}, Q_HC,
                 nrows, 1, 256);
      }
      n.close();
      auto n0 = std::chrono::steady_clock::now();
      n.execute();
      n.synchronize();
      auto n1 = std::chrono::steady_clock::now();
      new_us = std::min(new_us, std::chrono::duration<double, std::micro>(n1 - n0).count() / iters);
    }
    std::printf("hc_norm_next perf W=%u: old %.3f us, new %.3f us, %.2fx\n", nrows, old_us, new_us,
                old_us / new_us);
  }

  auto *gu = static_cast<float *>(rt.alloc_device(card, (size_t)width * NCH * 4));
  auto *gab = static_cast<float *>(rt.alloc_device(card, (size_t)width * 2 * NVH * 4));
  auto *gA = static_cast<float *>(rt.alloc_device(card, (size_t)NVH * 4));
  auto *gdt = static_cast<float *>(rt.alloc_device(card, (size_t)NVH * 4));
  auto *ggb = static_cast<float *>(rt.alloc_device(card, (size_t)width * 2 * NVH * 4));
  auto *gz = static_cast<float *>(rt.alloc_device(card, (size_t)width * GDN_K * 4));
  auto *gnorm = static_cast<float *>(rt.alloc_device(card, (size_t)Q_GDN_D * 4));
  auto *gS = static_cast<float *>(rt.alloc_device(card, (size_t)SLOT_STRIDE * 4));
  auto *gSw = static_cast<float *>(rt.alloc_device(card, (size_t)SLOT_STRIDE * 4));
  auto *go = static_cast<float *>(rt.alloc_device(card, (size_t)width * GDN_K * 4));
  auto *goa = static_cast<unsigned char *>(rt.alloc_device(card, (size_t)width * GDN_OA));
  auto *gssp = static_cast<float *>(rt.alloc_device(card, (size_t)width * NVH * OCC_PART * 4));
  L.copy(gu, du, (size_t)width * NCH * 4);
  L.copy(gab, dab, (size_t)width * 2 * NVH * 4);
  L.copy(gA, dA, (size_t)NVH * 4);
  L.copy(gdt, ddt, (size_t)NVH * 4);
  L.copy(gz, dz, (size_t)width * GDN_K * 4);
  L.copy(gnorm, dnorm, (size_t)Q_GDN_D * 4);
  L.copy(gS, dS0, (size_t)SLOT_STRIDE * 4);
  L.synchronize();
  {
    const uint32_t iters = 64, reps = 7;
    const struct {
      uint32_t nrows, gy;
    } cfgs[] = {{1, width}, {1, 1}, {2, 2}, {8, 8}, {16, 16}};
    for (const auto &cfg : cfgs) {
      std::memset(plan, 0, sizeof(StepPlan));
      plan->nrows = cfg.nrows;
      plan->rows[0].slot = 0;
      L.copy(dPlan, plan, sizeof(StepPlan));
      L.synchronize();
      double old_us = 1e30, new_us = 1e30;
      for (uint32_t rep = 0; rep < reps; rep++) {
        ze::List l(rt, card, ze::List::regular, false, false);
        for (uint32_t i = 0; i < iters; i++)
          l.launch(lib.get(card, "qwen4exp", "gdn_recur"),
                   {gu, NCH, gab, gA, gdt, ggb, gz, gS, SLOT_STRIDE, gnorm, NKH, NVH, dPlan, go, gSw, goa}, NVH,
                   cfg.gy, 1, 4 * Q_GDN_D);
        l.close();
        auto t0 = std::chrono::steady_clock::now();
        l.execute();
        l.synchronize();
        auto t1 = std::chrono::steady_clock::now();
        old_us = std::min(old_us, std::chrono::duration<double, std::micro>(t1 - t0).count() / iters);

        ze::List n(rt, card, ze::List::regular, false, false);
        for (uint32_t i = 0; i < iters; i++) {
          n.launch(lib.get(card, "qwen4exp_gdn_occ", "gdn_recur_split"),
                   {gu, NCH, gab, gA, gdt, ggb, gz, gS, SLOT_STRIDE, gnorm, NKH, NVH, dPlan, go, gSw, gssp}, 2 * NVH,
                   cfg.gy, 1, 256);
          n.launch(lib.get(card, "qwen4exp_gdn_occ", "gdn_recur_finish"), {go, gssp, gnorm, gz, NVH, dPlan, goa}, NVH,
                   cfg.gy, 1, 512);
        }
        n.close();
        auto n0 = std::chrono::steady_clock::now();
        n.execute();
        n.synchronize();
        auto n1 = std::chrono::steady_clock::now();
        new_us = std::min(new_us, std::chrono::duration<double, std::micro>(n1 - n0).count() / iters);
      }
      const double bytes = (double)cfg.nrows * 2.0 * (double)SLOT_STRIDE * 4.0 +
                           (double)cfg.nrows * (NCH + 2 * NVH + GDN_K) * 4.0 +
                           (double)(2 * NVH + Q_GDN_D) * 4.0 +
                           (double)cfg.nrows * (GDN_K * 4 + GDN_OA) + (double)cfg.nrows * 2 * NVH * 4.0;
      std::printf("gdn_recur perf rows=%u gy=%u: old %.3f us (%.1f GB/s), new %.3f us (%.1f GB/s), %.2fx\n",
                  cfg.nrows, cfg.gy, old_us, bytes / old_us / 1e3, new_us, bytes / new_us / 1e3, old_us / new_us);
    }
  }

  if (failures) return 1;
  std::printf("gdn_occupancy_test: ok\n");
  return 0;
}
