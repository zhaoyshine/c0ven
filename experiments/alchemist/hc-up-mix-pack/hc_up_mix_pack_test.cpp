// hc_up_mix_xmx's packed weights against its row-major ones: the same x, xb and a8 bytes, and warm and cold times.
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

  static_assert(Q_HC_LR % 16 == 0, "a K tile is 16 values");
  static_assert(Q_HC_DIM % 8 == 0, "a packed tile is 8 rows");

  const uint32_t width = STEP_MAX_ROWS;
  const size_t wn = (size_t)Q_HC_DIM * Q_HC_LR;
  const size_t a8 = (size_t)Q_EMBD + Q_EMBD / 8;
  auto *plan = static_cast<StepPlan *>(rt.alloc_host(sizeof(StepPlan)));
  auto *dPlan = static_cast<StepPlan *>(rt.alloc_device(card, sizeof(StepPlan)));
  auto *dW = static_cast<uint16_t *>(rt.alloc_device(card, wn * 2));
  auto *dWp = static_cast<uint16_t *>(rt.alloc_device(card, wn * 2));
  auto *dL = static_cast<uint16_t *>(rt.alloc_device(card, (size_t)width * Q_HC_LR * 2));
  auto *dN = static_cast<float *>(rt.alloc_device(card, (size_t)width * Q_HC_DIM * 4));
  float *dX[2] = {static_cast<float *>(rt.alloc_device(card, (size_t)width * Q_EMBD * 4)),
                  static_cast<float *>(rt.alloc_device(card, (size_t)width * Q_EMBD * 4))};
  uint16_t *dB[2] = {static_cast<uint16_t *>(rt.alloc_device(card, (size_t)width * Q_EMBD * 2)),
                     static_cast<uint16_t *>(rt.alloc_device(card, (size_t)width * Q_EMBD * 2))};
  uint8_t *dA[2] = {static_cast<uint8_t *>(rt.alloc_device(card, (size_t)width * a8)),
                    static_cast<uint8_t *>(rt.alloc_device(card, (size_t)width * a8))};

  std::mt19937 rng(20261208);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<uint16_t> W(wn), WP(wn), LR((size_t)width * Q_HC_LR);
  std::vector<float> NR((size_t)width * Q_HC_DIM);
  for (auto &v : W) v = to_bf16(normal(rng) * 0.05f);
  for (auto &v : LR) v = to_bf16(normal(rng));
  for (auto &v : NR) v = normal(rng);
  for (uint32_t n = 0; n < Q_HC_DIM; n++)
    for (uint32_t k = 0; k < Q_HC_LR; k++)
      WP[((size_t)(n / 8) * (Q_HC_LR / 16) + k / 16) * 128 + (n % 8) * 16 + (k % 16)] =
          W[(size_t)n * Q_HC_LR + k];
  L.copy(dW, W.data(), W.size() * 2);
  L.copy(dWp, WP.data(), WP.size() * 2);
  L.copy(dL, LR.data(), LR.size() * 2);
  L.copy(dN, NR.data(), NR.size() * 4);
  L.synchronize();

  const uint32_t check_rows[] = {1, 2, 8, STEP_MAX_ROWS};
  for (uint32_t nrows : check_rows) {
    std::memset(plan, 0, sizeof(StepPlan));
    plan->nrows = nrows;
    L.copy(dPlan, plan, sizeof(StepPlan));
    const size_t xn = (size_t)nrows * Q_EMBD, an = (size_t)nrows * a8;
    const float nan = std::nanf("");
    const uint16_t f16 = 0xffff;
    const uint8_t f8 = 0xff;
    for (int which = 0; which < 2; which++) {
      L.fill(dX[which], &nan, sizeof nan, xn * 4);
      L.fill(dB[which], &f16, sizeof f16, xn * 2);
      L.fill(dA[which], &f8, sizeof f8, an);
    }
    L.launch(lib.get(card, "qwen4exp", "hc_up_mix_xmx"), {dW, dL, dN, dPlan, dX[0], dA[0], dB[0]}, Q_HC_DIM / 128, 1,
             1, 128);
    L.launch(lib.get(card, "qwen4exp_up_mix_pack", "hc_up_mix_xmx_pack"), {dWp, dL, dN, dPlan, dX[1], dA[1], dB[1]},
             Q_HC_DIM / 128, 1, 1, 128);
    std::vector<float> hx[2];
    std::vector<uint16_t> hb[2];
    std::vector<uint8_t> ha[2];
    for (int which = 0; which < 2; which++) {
      hx[which].resize(xn);
      hb[which].resize(xn);
      ha[which].resize(an);
      L.copy(hx[which].data(), dX[which], xn * 4);
      L.copy(hb[which].data(), dB[which], xn * 2);
      L.copy(ha[which].data(), dA[which], an);
    }
    L.synchronize();
    const bool xok = std::memcmp(hx[0].data(), hx[1].data(), xn * 4) == 0;
    const bool bok = std::memcmp(hb[0].data(), hb[1].data(), xn * 2) == 0;
    const bool aok = std::memcmp(ha[0].data(), ha[1].data(), an) == 0;
    std::printf("hc_up_mix_pack x %u rows %s\n", nrows, xok ? "same" : "DIFFER");
    std::printf("hc_up_mix_pack xb %u rows %s\n", nrows, bok ? "same" : "DIFFER");
    std::printf("hc_up_mix_pack xa %u rows %s\n", nrows, aok ? "same" : "DIFFER");
    failures += !xok + !bok + !aok;
  }
  if (failures) return 1;

  const uint32_t copies = 8;
  std::vector<uint16_t *> ring_w(copies), ring_p(copies);
  for (uint32_t c = 0; c < copies; c++) {
    ring_w[c] = static_cast<uint16_t *>(rt.alloc_device(card, wn * 2));
    ring_p[c] = static_cast<uint16_t *>(rt.alloc_device(card, wn * 2));
    L.copy(ring_w[c], W.data(), wn * 2);
    L.copy(ring_p[c], WP.data(), wn * 2);
  }
  L.synchronize();

  const uint32_t perf_rows[] = {1, 2, 8, STEP_MAX_ROWS};
  const double bytes = (double)wn * 2;
  for (uint32_t nrows : perf_rows) {
    std::memset(plan, 0, sizeof(StepPlan));
    plan->nrows = nrows;
    L.copy(dPlan, plan, sizeof(StepPlan));
    L.synchronize();
    const uint32_t iters = 400, reps = 5;
    double best_old = 1e30, best_pack = 1e30, cold_old = 1e30, cold_pack = 1e30;
    for (uint32_t rep = 0; rep < reps; rep++) {
      ze::List old_list(rt, card, ze::List::regular, false, false);
      for (uint32_t i = 0; i < iters; i++)
        old_list.launch(lib.get(card, "qwen4exp", "hc_up_mix_xmx"), {dW, dL, dN, dPlan, dX[0], dA[0], dB[0]},
                        Q_HC_DIM / 128, 1, 1, 128);
      old_list.close();
      auto o0 = std::chrono::steady_clock::now();
      old_list.execute();
      old_list.synchronize();
      auto o1 = std::chrono::steady_clock::now();
      best_old = std::min(best_old, std::chrono::duration<double, std::micro>(o1 - o0).count() / iters);

      ze::List pack_list(rt, card, ze::List::regular, false, false);
      for (uint32_t i = 0; i < iters; i++)
        pack_list.launch(lib.get(card, "qwen4exp_up_mix_pack", "hc_up_mix_xmx_pack"),
                         {dWp, dL, dN, dPlan, dX[1], dA[1], dB[1]}, Q_HC_DIM / 128, 1, 1, 128);
      pack_list.close();
      auto p0 = std::chrono::steady_clock::now();
      pack_list.execute();
      pack_list.synchronize();
      auto p1 = std::chrono::steady_clock::now();
      best_pack = std::min(best_pack, std::chrono::duration<double, std::micro>(p1 - p0).count() / iters);

      ze::List old_cold(rt, card, ze::List::regular, false, false);
      for (uint32_t i = 0; i < iters; i++)
        old_cold.launch(lib.get(card, "qwen4exp", "hc_up_mix_xmx"),
                        {ring_w[i % copies], dL, dN, dPlan, dX[0], dA[0], dB[0]}, Q_HC_DIM / 128, 1, 1, 128);
      old_cold.close();
      auto c0 = std::chrono::steady_clock::now();
      old_cold.execute();
      old_cold.synchronize();
      auto c1 = std::chrono::steady_clock::now();
      cold_old = std::min(cold_old, std::chrono::duration<double, std::micro>(c1 - c0).count() / iters);

      ze::List pack_cold(rt, card, ze::List::regular, false, false);
      for (uint32_t i = 0; i < iters; i++)
        pack_cold.launch(lib.get(card, "qwen4exp_up_mix_pack", "hc_up_mix_xmx_pack"),
                         {ring_p[i % copies], dL, dN, dPlan, dX[1], dA[1], dB[1]}, Q_HC_DIM / 128, 1, 1, 128);
      pack_cold.close();
      auto c2 = std::chrono::steady_clock::now();
      pack_cold.execute();
      pack_cold.synchronize();
      auto c3 = std::chrono::steady_clock::now();
      cold_pack = std::min(cold_pack, std::chrono::duration<double, std::micro>(c3 - c2).count() / iters);
    }
    std::printf("hc_up_mix_pack perf W=%u: warm old %.3f us %.1f GB/s, warm packed %.3f us %.1f GB/s %.2fx, "
                "cold old %.3f us %.1f GB/s, cold packed %.3f us %.1f GB/s %.2fx\n",
                nrows, best_old, bytes / best_old / 1000.0, best_pack, bytes / best_pack / 1000.0,
                best_old / best_pack, cold_old, bytes / cold_old / 1000.0, cold_pack, bytes / cold_pack / 1000.0,
                cold_old / cold_pack);
  }

  std::printf("hc_up_mix_pack_test: ok\n");
  return 0;
}
