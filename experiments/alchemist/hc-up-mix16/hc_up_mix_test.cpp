// hc_up_mix_xmx16 against hc_up_mix_xmx: the same x, xb and a8 bytes, and the times of both paths.
#include <algorithm>
#include <chrono>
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

  const uint32_t width = STEP_MAX_ROWS;
  const size_t wsize = (size_t)Q_HC_DIM * Q_HC_LR;
  const size_t a8 = (size_t)Q_EMBD + Q_EMBD / 8;
  auto *plan = static_cast<StepPlan *>(rt.alloc_host(sizeof(StepPlan)));
  auto *dPlan = static_cast<StepPlan *>(rt.alloc_device(card, sizeof(StepPlan)));
  auto *dW = static_cast<uint16_t *>(rt.alloc_device(card, wsize * 2));
  auto *dL = static_cast<uint16_t *>(rt.alloc_device(card, (size_t)width * Q_HC_LR * 2));
  auto *dN = static_cast<float *>(rt.alloc_device(card, (size_t)width * Q_HC_DIM * 4));
  float *dX[2] = {static_cast<float *>(rt.alloc_device(card, (size_t)width * Q_EMBD * 4)),
                  static_cast<float *>(rt.alloc_device(card, (size_t)width * Q_EMBD * 4))};
  uint16_t *dB[2] = {static_cast<uint16_t *>(rt.alloc_device(card, (size_t)width * Q_EMBD * 2)),
                     static_cast<uint16_t *>(rt.alloc_device(card, (size_t)width * Q_EMBD * 2))};
  uint8_t *dA[2] = {static_cast<uint8_t *>(rt.alloc_device(card, (size_t)width * a8)),
                    static_cast<uint8_t *>(rt.alloc_device(card, (size_t)width * a8))};
  std::vector<float> hx[2];
  std::vector<uint16_t> hb[2];

  std::mt19937 rng(23);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<uint16_t> W(wsize), LR((size_t)width * Q_HC_LR);
  std::vector<float> NR((size_t)width * Q_HC_DIM);
  for (auto &v : W) v = to_bf16(normal(rng) * 0.05f);
  for (auto &v : LR) v = to_bf16(normal(rng));
  for (auto &v : NR) v = normal(rng);
  L.copy(dW, W.data(), W.size() * 2);
  L.copy(dL, LR.data(), LR.size() * 2);
  L.copy(dN, NR.data(), NR.size() * 4);
  L.synchronize();

  const uint32_t check_rows[] = {1, 2, 8, 16};
  for (uint32_t nrows : check_rows) {
    std::memset(plan, 0, sizeof(StepPlan));
    plan->nrows = nrows;
    L.copy(dPlan, plan, sizeof(StepPlan));
    const char *mod = nrows <= STEP_NARROW_ROWS ? "qwen4exp_r8" : "qwen4exp";
    L.launch(lib.get(card, mod, "hc_up_mix_xmx"), {dW, dL, dN, dPlan, dX[0], dA[0], dB[0]}, Q_HC_DIM / 128, 1, 1, 128);
    L.launch(lib.get(card, "qwen4exp_up_mix16", "hc_up_mix_xmx16"), {dW, dL, dN, dPlan, dX[1], dB[1]}, Q_EMBD / 16, 1,
             1, 64);
    L.launch(lib.get(card, "common", "quantize_a8"), {dX[1], Q_EMBD, Q_EMBD, nrows, dA[1]},
             (Q_EMBD / 32 * nrows + 3) / 4, 1, 1, 64);
    const size_t xn = (size_t)nrows * Q_EMBD;
    hx[0].resize(xn);
    hx[1].resize(xn);
    hb[0].resize(xn);
    hb[1].resize(xn);
    std::vector<uint8_t> a0((size_t)nrows * a8), a1((size_t)nrows * a8);
    L.copy(hx[0].data(), dX[0], xn * 4);
    L.copy(hx[1].data(), dX[1], xn * 4);
    L.copy(hb[0].data(), dB[0], xn * 2);
    L.copy(hb[1].data(), dB[1], xn * 2);
    L.copy(a0.data(), dA[0], a0.size());
    L.copy(a1.data(), dA[1], a1.size());
    L.synchronize();
    if (std::memcmp(hx[0].data(), hx[1].data(), xn * 4) != 0) {
      std::printf("FAIL hc_up_mix16 x, %u rows\n", nrows);
      failures++;
    }
    if (std::memcmp(hb[0].data(), hb[1].data(), xn * 2) != 0) {
      std::printf("FAIL hc_up_mix16 xb, %u rows\n", nrows);
      failures++;
    }
    if (std::memcmp(a0.data(), a1.data(), a0.size()) != 0) {
      std::printf("FAIL hc_up_mix16 xa, %u rows\n", nrows);
      failures++;
    }
    if (nrows == 16) {
      std::printf("hc_up_mix16 x hash %016llx xb hash %016llx xa hash %016llx\n", (unsigned long long)fnv1a(hx[0].data(), xn * 4),
                  (unsigned long long)fnv1a(hb[0].data(), xn * 2), (unsigned long long)fnv1a(a0.data(), a0.size()));
    }
  }
  if (failures) return 1;

  const uint32_t perf_rows[] = {1, 2, 8, 16};
  for (uint32_t nrows : perf_rows) {
    std::memset(plan, 0, sizeof(StepPlan));
    plan->nrows = nrows;
    L.copy(dPlan, plan, sizeof(StepPlan));
    L.synchronize();
    const char *mod = nrows <= STEP_NARROW_ROWS ? "qwen4exp_r8" : "qwen4exp";
    const uint32_t iters = 400, reps = 5;
    double best_old = 1e30, best_new = 1e30, best_kernel = 1e30, best_new8 = 1e30, best_kernel8 = 1e30;
    for (uint32_t rep = 0; rep < reps; rep++) {
      ze::List old_list(rt, card, ze::List::regular, false, false);
      for (uint32_t i = 0; i < iters; i++)
        old_list.launch(lib.get(card, mod, "hc_up_mix_xmx"), {dW, dL, dN, dPlan, dX[0], dA[0], dB[0]}, Q_HC_DIM / 128, 1,
                        1, 128);
      old_list.close();
      auto o0 = std::chrono::steady_clock::now();
      old_list.execute();
      old_list.synchronize();
      auto o1 = std::chrono::steady_clock::now();
      best_old = std::min(best_old, std::chrono::duration<double, std::micro>(o1 - o0).count() / iters);

      ze::List new_list(rt, card, ze::List::regular, false, false);
      for (uint32_t i = 0; i < iters; i++) {
        new_list.launch(lib.get(card, "qwen4exp_up_mix16", "hc_up_mix_xmx16"), {dW, dL, dN, dPlan, dX[1], dB[1]},
                        Q_EMBD / 16, 1, 1, 64);
        new_list.launch(lib.get(card, "common", "quantize_a8"), {dX[1], Q_EMBD, Q_EMBD, nrows, dA[1]},
                        (Q_EMBD / 32 * nrows + 3) / 4, 1, 1, 64);
      }
      new_list.close();
      auto n0 = std::chrono::steady_clock::now();
      new_list.execute();
      new_list.synchronize();
      auto n1 = std::chrono::steady_clock::now();
      best_new = std::min(best_new, std::chrono::duration<double, std::micro>(n1 - n0).count() / iters);

      ze::List kernel_list(rt, card, ze::List::regular, false, false);
      for (uint32_t i = 0; i < iters; i++)
        kernel_list.launch(lib.get(card, "qwen4exp_up_mix16", "hc_up_mix_xmx16"), {dW, dL, dN, dPlan, dX[1], dB[1]},
                           Q_EMBD / 16, 1, 1, 64);
      kernel_list.close();
      auto k0 = std::chrono::steady_clock::now();
      kernel_list.execute();
      kernel_list.synchronize();
      auto k1 = std::chrono::steady_clock::now();
      best_kernel = std::min(best_kernel, std::chrono::duration<double, std::micro>(k1 - k0).count() / iters);

      ze::List new8_list(rt, card, ze::List::regular, false, false);
      for (uint32_t i = 0; i < iters; i++) {
        new8_list.launch(lib.get(card, "qwen4exp_up_mix16", "hc_up_mix_xmx16"), {dW, dL, dN, dPlan, dX[1], dB[1]},
                         Q_EMBD / 8, 1, 1, 32);
        new8_list.launch(lib.get(card, "common", "quantize_a8"), {dX[1], Q_EMBD, Q_EMBD, nrows, dA[1]},
                         (Q_EMBD / 32 * nrows + 3) / 4, 1, 1, 64);
      }
      new8_list.close();
      auto n80 = std::chrono::steady_clock::now();
      new8_list.execute();
      new8_list.synchronize();
      auto n81 = std::chrono::steady_clock::now();
      best_new8 = std::min(best_new8, std::chrono::duration<double, std::micro>(n81 - n80).count() / iters);

      ze::List kernel8_list(rt, card, ze::List::regular, false, false);
      for (uint32_t i = 0; i < iters; i++)
        kernel8_list.launch(lib.get(card, "qwen4exp_up_mix16", "hc_up_mix_xmx16"), {dW, dL, dN, dPlan, dX[1], dB[1]},
                            Q_EMBD / 8, 1, 1, 32);
      kernel8_list.close();
      auto k80 = std::chrono::steady_clock::now();
      kernel8_list.execute();
      kernel8_list.synchronize();
      auto k81 = std::chrono::steady_clock::now();
      best_kernel8 = std::min(best_kernel8, std::chrono::duration<double, std::micro>(k81 - k80).count() / iters);
    }
    std::printf("hc_up_mix16 perf W=%u: old %.3f us, new16 %.3f us %.2fx, kernel16 %.3f us, new8 %.3f us %.2fx, kernel8 %.3f us\n",
                nrows, best_old, best_new, best_old / best_new, best_kernel, best_new8, best_old / best_new8, best_kernel8);
  }

  std::printf("hc_up_mix16_test: ok\n");
  return 0;
}
