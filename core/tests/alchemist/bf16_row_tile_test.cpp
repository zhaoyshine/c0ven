// matvec_bf16 with one sub-group a work-group against matvec_bf16: the same y bytes and the times of both.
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

  const uint32_t rows = Q_HC_DIM, K = Q_HC_LR, lpr = 4, x_stride = Q_HC_LR + Q_HC, width = STEP_MAX_ROWS, sg = 16;
  const uint32_t rows_old = 64 / lpr, rows_new = sg / lpr;
  auto *dW = static_cast<uint16_t *>(rt.alloc_device(card, (size_t)rows * K * 2));
  auto *dX = static_cast<float *>(rt.alloc_device(card, (size_t)width * x_stride * 4));
  auto *dY0 = static_cast<float *>(rt.alloc_device(card, (size_t)width * rows * 4));
  auto *dY1 = static_cast<float *>(rt.alloc_device(card, (size_t)width * rows * 4));
  std::mt19937 rng(11);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<uint16_t> W((size_t)rows * K);
  std::vector<float> X((size_t)width * x_stride);
  for (auto &v : W) v = to_bf16(normal(rng) * 0.05f);
  for (auto &v : X) v = normal(rng);
  L.copy(dW, W.data(), W.size() * 2);
  L.copy(dX, X.data(), X.size() * 4);
  L.synchronize();

  for (uint32_t ntok : {1u, 2u, 3u, 4u, 6u, 8u, 12u, 16u}) {
    const char *mod = ntok <= STEP_NARROW_ROWS ? "common_r8" : "common";
    std::vector<float> y0((size_t)ntok * rows), y1((size_t)ntok * rows);
    L.launch(lib.get(card, mod, "matvec_bf16"), {dW, rows, K, dX, x_stride, ntok, dY0, rows, 0u, 1.0f, lpr},
             (rows + rows_old - 1) / rows_old, 1, 1, 64);
    L.launch(lib.get(card, "qwen4exp_bf16_rows", "matvec_bf16_rows"),
             {dW, rows, K, dX, x_stride, ntok, dY1, rows, 0u, 1.0f, lpr}, (rows + rows_new - 1) / rows_new, 1, 1, sg);
    L.copy(y0.data(), dY0, y0.size() * 4);
    L.copy(y1.data(), dY1, y1.size() * 4);
    L.synchronize();
    if (std::memcmp(y0.data(), y1.data(), y0.size() * 4) != 0) {
      std::printf("FAIL bf16_row_tile y, %u tokens\n", ntok);
      failures++;
    }
    if (ntok == 16) {
      const uint64_t hash = fnv1a(y0.data(), y0.size() * 4);
      std::printf("bf16_row_tile y hash %016llx first %08x last %08x\n", (unsigned long long)hash, bits(y0[0]),
                  bits(y0[y0.size() - 1]));
      if (rt.cards()[card].is_hpg()) {
        if (hash != 0x377db0c2714e8022ull) {
          std::printf("FAIL bf16_row_tile y hash %016llx, want 377db0c2714e8022\n", (unsigned long long)hash);
          failures++;
        }
        if (bits(y0[0]) != 0x3ba65680u || bits(y0[y0.size() - 1]) != 0xbee836f4u) {
          std::printf("FAIL bf16_row_tile y first/last %08x %08x, want 3ba65680 bee836f4\n", bits(y0[0]),
                      bits(y0[y0.size() - 1]));
          failures++;
        }
      }
    }
  }
  for (uint32_t lpr_alt : {16u, 2u}) {
    const uint32_t ntok = 8;
    std::vector<float> y0((size_t)ntok * rows), y1((size_t)ntok * rows);
    L.launch(lib.get(card, "common_r8", "matvec_bf16"), {dW, rows, K, dX, x_stride, ntok, dY0, rows, 0u, 1.0f, lpr_alt},
             (rows + 64 / lpr_alt - 1) / (64 / lpr_alt), 1, 1, 64);
    L.launch(lib.get(card, "qwen4exp_bf16_rows", "matvec_bf16_rows"),
             {dW, rows, K, dX, x_stride, ntok, dY1, rows, 0u, 1.0f, lpr_alt},
             (rows + sg / lpr_alt - 1) / (sg / lpr_alt), 1, 1, sg);
    L.copy(y0.data(), dY0, y0.size() * 4);
    L.copy(y1.data(), dY1, y1.size() * 4);
    L.synchronize();
    if (std::memcmp(y0.data(), y1.data(), y0.size() * 4) != 0) {
      std::printf("FAIL bf16_row_tile y, lpr %u\n", lpr_alt);
      failures++;
    }
  }
  if (failures) return 1;

  for (uint32_t ntok : {1u, 2u, 8u, 16u}) {
    const char *mod = ntok <= STEP_NARROW_ROWS ? "common_r8" : "common";
    const uint32_t iters = 200, reps = 5;
    double best0 = 1e30, best1 = 1e30;
    for (uint32_t rep = 0; rep < reps; rep++) {
      ze::List old_list(rt, card, ze::List::regular, false, false);
      for (uint32_t i = 0; i < iters; i++)
        old_list.launch(lib.get(card, mod, "matvec_bf16"), {dW, rows, K, dX, x_stride, ntok, dY0, rows, 0u, 1.0f, lpr},
                        (rows + rows_old - 1) / rows_old, 1, 1, 64);
      old_list.close();
      auto o0 = std::chrono::steady_clock::now();
      old_list.execute();
      old_list.synchronize();
      auto o1 = std::chrono::steady_clock::now();
      best0 = std::min(best0, std::chrono::duration<double, std::micro>(o1 - o0).count() / iters);

      ze::List new_list(rt, card, ze::List::regular, false, false);
      for (uint32_t i = 0; i < iters; i++)
        new_list.launch(lib.get(card, "qwen4exp_bf16_rows", "matvec_bf16_rows"),
                        {dW, rows, K, dX, x_stride, ntok, dY1, rows, 0u, 1.0f, lpr}, (rows + rows_new - 1) / rows_new, 1,
                        1, sg);
      new_list.close();
      auto n0 = std::chrono::steady_clock::now();
      new_list.execute();
      new_list.synchronize();
      auto n1 = std::chrono::steady_clock::now();
      best1 = std::min(best1, std::chrono::duration<double, std::micro>(n1 - n0).count() / iters);
    }
    std::printf("bf16_row_tile perf T=%u: old %.3f us, new %.3f us, %.2fx\n", ntok, best0, best1, best0 / best1);
    if (rt.cards()[card].is_hpg() && !(best1 < best0)) {
      std::printf("FAIL bf16_row_tile perf T=%u: new %.3f us not faster than old %.3f us\n", ntok, best1, best0);
      failures++;
    }
  }

  if (failures) return 1;

  std::printf("bf16_row_tile_test: ok\n");
  return 0;
}
