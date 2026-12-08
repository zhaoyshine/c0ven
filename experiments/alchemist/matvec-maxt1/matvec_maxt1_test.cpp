// Experiment: matvec with MAXT=1 against the upstream MAXT=8 at the IQ3_S file's dense shapes; both outputs must match bit for bit.
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "ggml.h"
#include "load/gguf.h"
#include "load/runs.h"
#include "quant.h"
#include "tests/test_util.h"
#include "ze/library.h"

using namespace engine;

namespace {

std::vector<uint8_t> quantize_a8(const std::vector<float> &x) {
  size_t K = x.size();
  std::vector<uint8_t> a(K + K / 8);
  for (size_t u = 0; u < K / 32; u++) {
    float amax = 0;
    for (int i = 0; i < 32; i++) amax = std::fmax(amax, std::fabs(x[32 * u + i]));
    float d = amax / 127.0f, id = d != 0 ? 1.0f / d : 0.0f;
    for (int i = 0; i < 32; i++) a[32 * u + i] = (uint8_t)(int8_t)std::round(x[32 * u + i] * id);
    std::memcpy(a.data() + K + 4 * u, &d, 4);
  }
  return a;
}

struct Shape {
  const char *what;
  uint32_t type;
  uint32_t rows;
  uint32_t K;
  uint32_t lanes;
  bool k_split;
  bool cold;
};

uint64_t align256(uint64_t x) { return (x + 255) & ~255ull; }

}  // namespace

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  const uint32_t card = 0;
  auto *grids = static_cast<uint8_t *>(rt.alloc_device(card, QGRID_BYTES));
  ze::List up(rt, card, ze::List::immediate);
  up.copy(grids, codebooks().data(), QGRID_BYTES);
  up.synchronize();
  std::mt19937 rng(1234);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  int failures = 0;

  const Shape shapes[] = {
      {"head", QT_Q6_K, 124160, 2560, 8, false, false},
      {"gate/up", QT_Q4_K, 320, 2560, 8, false, true},
      {"gate/up", QT_Q4_K, 320, 2560, 8, true, true},
      {"gate/up", QT_IQ4_XS, 320, 2560, 8, false, true},
      {"gate/up", QT_IQ4_XS, 320, 2560, 8, true, true},
      {"gate/up", QT_Q6_K, 320, 2560, 8, false, true},
      {"gate/up", QT_Q6_K, 320, 2560, 8, true, true},
      {"gate/up", QT_Q5_K, 320, 2560, 8, false, true},
      {"gate/up", QT_Q5_K, 320, 2560, 8, true, true},
      {"down", QT_IQ4_NL, 2560, 320, 4, false, true},
      {"down", QT_Q8_0, 2560, 320, 4, false, true},
  };

  for (const Shape &s : shapes) {
    const uint32_t bpr = s.K / quant_block_values(s.type);
    const uint64_t weight_bytes = (uint64_t)s.rows * bpr * quant_block_bytes(s.type);
    std::vector<uint8_t> blocks = test::random_blocks(s.type, (uint64_t)s.rows * bpr, rng);
    std::vector<uint8_t> runs(runs_bytes(s.type, (uint64_t)s.rows * bpr));
    to_runs(s.type, {{blocks.data(), (uint64_t)bpr * quant_block_bytes(s.type), 0, s.rows, 0, bpr}}, runs.data());

    std::vector<float> x(s.K);
    for (auto &v : x) v = normal(rng);
    const std::vector<uint8_t> a8 = quantize_a8(x);
    const uint32_t stride = (uint32_t)a8.size();

    auto *dW = static_cast<uint8_t *>(rt.alloc_device(card, runs.size()));
    auto *dA = static_cast<uint8_t *>(rt.alloc_device(card, a8.size()));
    auto *dY = static_cast<float *>(rt.alloc_host((size_t)s.rows * 4));
    auto *dN = static_cast<uint32_t *>(rt.alloc_device(card, 4));
    up.copy(dW, runs.data(), runs.size());
    up.copy(dA, a8.data(), a8.size());
    const uint32_t one = 1;
    up.copy(dN, &one, 4);
    up.synchronize();

    std::string old_mod = std::string("matvec_") + ggml_type_label(s.type) + "_l" + std::to_string(s.lanes);
    for (auto &c : old_mod) c = (char)std::tolower(c);
    const std::string new_mod = old_mod + "_maxt1";

    const uint32_t rps = 16 / s.lanes;
    const uint32_t gx = s.k_split ? (s.rows + rps - 1) / rps : (s.rows + 4 * rps - 1) / (4 * rps);
    auto launch = [&](ze::List &l, const std::string &mod, const uint8_t *w, float *y) {
      if (s.k_split)
        l.launch(lib.get(card, mod, "matvec_ks"),
                 {w, s.rows, bpr, dA, s.K, stride, dN, y, s.rows, grids, 4u}, gx, 1, 1, 64);
      else
        l.launch(lib.get(card, mod, "matvec"), {w, s.rows, bpr, dA, s.K, stride, dN, y, s.rows, grids}, gx, 1, 1,
                 64);
    };

    std::fill(dY, dY + s.rows, NAN);
    auto *dY2 = static_cast<float *>(rt.alloc_host((size_t)s.rows * 4));
    std::fill(dY2, dY2 + s.rows, NAN);
    launch(up, old_mod, dW, dY);
    launch(up, new_mod, dW, dY2);
    up.synchronize();
    const bool same = std::memcmp(dY, dY2, (size_t)s.rows * 4) == 0;
    failures += !same;

    auto bench = [&](const std::string &mod, const uint8_t *w, uint64_t slot, uint32_t copies, float *y) {
      const uint32_t iters = 32, reps = 7;
      double best = 1e30;
      for (uint32_t r = 0; r < reps; r++) {
        ze::List l(rt, card, ze::List::regular, false, false);
        for (uint32_t i = 0; i < iters; i++)
          launch(l, mod, copies ? w + (uint64_t)((r * iters + i) % copies) * slot : w, y);
        l.close();
        auto t0 = std::chrono::steady_clock::now();
        l.execute();
        l.synchronize();
        auto t1 = std::chrono::steady_clock::now();
        best = std::min(best, std::chrono::duration<double, std::micro>(t1 - t0).count() / iters);
      }
      return best;
    };
    const double old_us = bench(old_mod, dW, 0, 0, dY);
    const double new_us = bench(new_mod, dW, 0, 0, dY2);
    double cold_old_us = 0, cold_new_us = 0;
    uint8_t *dWc = nullptr;
    if (s.cold) {
      const uint32_t copies = 64;
      const uint64_t slot = align256(runs.size());
      dWc = static_cast<uint8_t *>(rt.alloc_device(card, (size_t)copies * slot));
      for (uint32_t c = 0; c < copies; c++) up.copy(dWc + (size_t)c * slot, runs.data(), runs.size());
      up.synchronize();
      cold_old_us = bench(old_mod, dWc, slot, copies, dY);
      cold_new_us = bench(new_mod, dWc, slot, copies, dY2);
    }
    const double gbs = (double)weight_bytes / (old_us * 1e3), nbs = (double)weight_bytes / (new_us * 1e3);
    std::printf("%-8s %-6s rows %6u x %4u lanes %u %-9s: %s, warm old %8.3f us, new %8.3f us, old/new %.2fx, %.1f -> %.1f GB/s",
                s.what, ggml_type_label(s.type), s.rows, s.K, s.lanes, s.k_split ? "matvec_ks" : "matvec",
                same ? "same" : "DIFFER", old_us, new_us, old_us / new_us, gbs, nbs);
    if (s.cold)
      std::printf(", cold old %8.3f us, new %8.3f us, old/new %.2fx, %.1f -> %.1f GB/s", cold_old_us, cold_new_us,
                  cold_old_us / cold_new_us, (double)weight_bytes / (cold_old_us * 1e3),
                  (double)weight_bytes / (cold_new_us * 1e3));
    std::printf("\n");

    rt.free(dW);
    rt.free(dA);
    rt.free(dY);
    rt.free(dY2);
    rt.free(dN);
    if (dWc) rt.free(dWc);
  }

  rt.free(grids);
  if (failures) return 1;
  std::printf("matvec_maxt1_test: ok\n");
  return 0;
}
