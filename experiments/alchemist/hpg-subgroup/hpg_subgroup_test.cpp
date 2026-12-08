// Experiment: matvec.cl's matvec and matvec_ks with an 8-lane sub-group against upstream, bit for bit.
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
  bool k_split;
};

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
  std::mt19937 rng(20261208);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  int failures = 0;

  const Shape shapes[] = {
      {"head", QT_Q6_K, 124160, 2560, false},
      {"gate/up", QT_IQ4_XS, 320, 2560, true},
  };
  const uint32_t lanes = 8, ks = 4;

  for (const Shape &s : shapes) {
    const uint32_t bpr = s.K / quant_block_values(s.type);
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
    auto *dY2 = static_cast<float *>(rt.alloc_host((size_t)s.rows * 4));
    auto *dN = static_cast<uint32_t *>(rt.alloc_device(card, 4));
    up.copy(dW, runs.data(), runs.size());
    up.copy(dA, a8.data(), a8.size());
    const uint32_t one = 1;
    up.copy(dN, &one, 4);
    up.synchronize();

    std::string old_mod = std::string("matvec_") + ggml_type_label(s.type) + "_l" + std::to_string(lanes);
    for (auto &c : old_mod) c = (char)std::tolower(c);
    const std::string new_mod = old_mod + "_hpgsg8";

    const uint32_t rps_old = 16 / lanes, rps_new = 8 / lanes;
    const uint32_t gx_old = s.k_split ? (s.rows + rps_old - 1) / rps_old
                                      : (s.rows + 4 * rps_old - 1) / (4 * rps_old);
    const uint32_t gx_new =
        s.k_split ? (s.rows + rps_new - 1) / rps_new : (s.rows + 8 * rps_new - 1) / (8 * rps_new);
    const uint32_t lx_old = s.k_split ? 16 * ks : 64, lx_new = s.k_split ? 8 * ks : 64;

    auto launch = [&](ze::List &l, const std::string &mod, uint32_t gx, uint32_t lx, float *y) {
      if (s.k_split)
        l.launch(lib.get(card, mod, "matvec_ks"),
                 {dW, s.rows, bpr, dA, s.K, stride, dN, y, s.rows, grids, ks}, gx, 1, 1, lx);
      else
        l.launch(lib.get(card, mod, "matvec"), {dW, s.rows, bpr, dA, s.K, stride, dN, y, s.rows, grids}, gx, 1, 1,
                 lx);
    };

    std::fill(dY, dY + s.rows, NAN);
    std::fill(dY2, dY2 + s.rows, NAN);
    launch(up, old_mod, gx_old, lx_old, dY);
    launch(up, new_mod, gx_new, lx_new, dY2);
    up.synchronize();
    const bool same = std::memcmp(dY, dY2, (size_t)s.rows * 4) == 0;
    failures += !same;

    auto bench = [&](const std::string &mod, uint32_t gx, uint32_t lx, float *y) {
      const uint32_t iters = 32, reps = 7;
      double best = 1e30;
      for (uint32_t r = 0; r < reps; r++) {
        ze::List l(rt, card, ze::List::regular, false, false);
        for (uint32_t i = 0; i < iters; i++) launch(l, mod, gx, lx, y);
        l.close();
        auto t0 = std::chrono::steady_clock::now();
        l.execute();
        l.synchronize();
        auto t1 = std::chrono::steady_clock::now();
        best = std::min(best, std::chrono::duration<double, std::micro>(t1 - t0).count() / iters);
      }
      return best;
    };
    const double old_us = bench(old_mod, gx_old, lx_old, dY);
    const double new_us = bench(new_mod, gx_new, lx_new, dY2);

    std::printf("%-8s %-6s rows %6u x %4u %-9s gx %u/%u lx %u/%u: %s, old %8.3f us, new %8.3f us, old/new %.2fx, "
                "%.1f -> %.1f GB/s\n",
                s.what, ggml_type_label(s.type), s.rows, s.K, s.k_split ? "matvec_ks" : "matvec", gx_old, gx_new,
                lx_old, lx_new, same ? "same" : "DIFFER", old_us, new_us, old_us / new_us,
                (double)runs.size() / (old_us * 1e3), (double)runs.size() / (new_us * 1e3));
    if (!same) {
      uint32_t diff = 0;
      double max_rel = 0;
      for (uint32_t r = 0; r < s.rows; r++) {
        if (std::memcmp(&dY[r], &dY2[r], 4) == 0) continue;
        diff++;
        const double a = dY[r], b = dY2[r];
        max_rel = std::max(max_rel, std::fabs(a - b) / std::fmax(std::fabs(a), 1e-30));
      }
      std::printf("  DIFFER %u of %u rows, max relative error %.3e\n", diff, s.rows, max_rel);
    }

    rt.free(dW);
    rt.free(dA);
    rt.free(dY);
    rt.free(dY2);
    rt.free(dN);
  }

  rt.free(grids);
  if (failures) return 1;
  std::printf("hpg_subgroup_test: ok\n");
  return 0;
}
