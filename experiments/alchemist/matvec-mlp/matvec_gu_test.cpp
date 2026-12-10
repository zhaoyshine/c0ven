#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "ggml.h"
#include "load/gguf.h"
#include "load/runs.h"
#include "models/qwen4exp/alchemist/matvec_gu.h"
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

std::string lower(std::string s) {
  for (auto &c : s) c = (char)std::tolower(c);
  return s;
}

uint32_t bits_of(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

uint32_t ulp_bits(float a, float b) {
  auto key = [](uint32_t u) -> uint64_t {
    return (u & 0x80000000u) ? (uint64_t)(uint32_t)(~u) : (uint64_t)u | 0x80000000u;
  };
  uint64_t ka = key(bits_of(a)), kb = key(bits_of(b));
  return (uint32_t)(ka > kb ? ka - kb : kb - ka);
}

bool same_bits(const float *a, const float *b, size_t n, uint32_t &max_ulp, uint32_t &ndiff) {
  if (std::memcmp(a, b, n * 4) == 0) {
    max_ulp = 0;
    ndiff = 0;
    return true;
  }
  max_ulp = 0;
  ndiff = 0;
  uint32_t shown = 0;
  for (size_t i = 0; i < n; i++) {
    if (bits_of(a[i]) == bits_of(b[i])) continue;
    ndiff++;
    max_ulp = std::max(max_ulp, ulp_bits(a[i], b[i]));
    if (shown < 4) {
      std::printf("    first diff y[%zu]: ref %08x %.9g, fused %08x %.9g\n", i, bits_of(a[i]), a[i], bits_of(b[i]),
                  b[i]);
      shown++;
    }
  }
  return ndiff == 0;
}

double median(double *t, size_t n) {
  std::sort(t, t + n);
  return t[n / 2];
}

}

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

  const uint32_t types[] = {QT_Q4_K, QT_Q5_K, QT_Q6_K, QT_IQ4_XS};
  const uint32_t rows = 320, K = 2560, lanes = 8, ks = 4;
  const uint32_t rps = 16 / lanes, grid = (rows + rps - 1) / rps;
  const uint32_t iters = 32, reps = 7;
  const size_t ymax = (size_t)rows * 8;

  for (uint32_t type : types) {
    const uint32_t bpr = K / quant_block_values(type);
    const uint64_t nblocks = (uint64_t)rows * bpr;
    std::vector<uint8_t> bwg = test::random_blocks(type, nblocks, rng);
    std::vector<uint8_t> bwu = test::random_blocks(type, nblocks, rng);
    std::vector<uint8_t> runsg(runs_bytes(type, nblocks)), runsu(runs_bytes(type, nblocks));
    to_runs(type, {{bwg.data(), (uint64_t)bpr * quant_block_bytes(type), 0, rows, 0, bpr}}, runsg.data());
    to_runs(type, {{bwu.data(), (uint64_t)bpr * quant_block_bytes(type), 0, rows, 0, bpr}}, runsu.data());

    std::vector<std::vector<uint8_t>> a8(8);
    std::vector<uint8_t> act;
    for (uint32_t tk = 0; tk < 8; tk++) {
      std::vector<float> x(K);
      for (auto &v : x) v = normal(rng) * (float)(tk + 1);
      a8[tk] = quantize_a8(x);
      act.insert(act.end(), a8[tk].begin(), a8[tk].end());
    }
    const uint32_t stride = (uint32_t)a8[0].size();

    auto *dWg = static_cast<uint8_t *>(rt.alloc_device(card, runsg.size()));
    auto *dWu = static_cast<uint8_t *>(rt.alloc_device(card, runsu.size()));
    auto *dA = static_cast<uint8_t *>(rt.alloc_device(card, act.size()));
    auto *dN = static_cast<uint32_t *>(rt.alloc_device(card, 4));
    auto *dYgRef = static_cast<float *>(rt.alloc_device(card, ymax * 4));
    auto *dYuRef = static_cast<float *>(rt.alloc_device(card, ymax * 4));
    auto *dYgGu = static_cast<float *>(rt.alloc_device(card, ymax * 4));
    auto *dYuGu = static_cast<float *>(rt.alloc_device(card, ymax * 4));
    up.copy(dWg, runsg.data(), runsg.size());
    up.copy(dWu, runsu.data(), runsu.size());
    up.copy(dA, act.data(), act.size());
    up.synchronize();

    const std::string prod = lower(std::string("matvec_") + ggml_type_label(type) + "_l8");
    const std::string fused = alchemist::matvec_gu_module(type);
    if (!alchemist::matvec_gu_has(type)) {
      std::printf("FAIL matvec_gu_has %s\n", ggml_type_label(type));
      failures++;
    }
    ze_kernel_handle_t k_prod = lib.get(card, prod, "matvec_ks");
    ze_kernel_handle_t k_gu = lib.get(card, fused, "matvec_gu_ks");

    auto launch_prod = [&](ze::List &l, const uint8_t *w, float *y) {
      l.launch(k_prod, {w, rows, bpr, dA, K, stride, dN, y, rows, grids, ks}, grid, 1, 1, 16 * ks);
    };
    auto launch_gu = [&](ze::List &l, float *yg, float *yu) {
      l.launch(k_gu, {dWg, dWu, rows, bpr, dA, K, stride, dN, yg, yu, rows, grids, ks}, grid, 1, 1, 16 * ks);
    };

    for (uint32_t ntok : {1u, 8u}) {
      const size_t yn = (size_t)rows * ntok;
      std::vector<float> hg_ref(yn), hu_ref(yn), hg_gu(yn), hu_gu(yn);
      up.copy(dN, &ntok, 4);
      up.synchronize();

      launch_prod(up, dWg, dYgRef);
      launch_prod(up, dWu, dYuRef);
      launch_gu(up, dYgGu, dYuGu);
      up.copy(hg_ref.data(), dYgRef, yn * 4);
      up.copy(hu_ref.data(), dYuRef, yn * 4);
      up.copy(hg_gu.data(), dYgGu, yn * 4);
      up.copy(hu_gu.data(), dYuGu, yn * 4);
      up.synchronize();

      uint32_t mg = 0, ng = 0, mu = 0, nu = 0;
      const bool same_g = same_bits(hg_ref.data(), hg_gu.data(), yn, mg, ng);
      const bool same_u = same_bits(hu_ref.data(), hu_gu.data(), yn, mu, nu);
      const bool same = same_g && same_u;
      if (!same) failures++;

      auto bench = [&](bool use_gu) {
        double t[reps];
        for (uint32_t rep = 0; rep < reps; rep++) {
          ze::List l(rt, card, ze::List::immediate);
          const auto t0 = std::chrono::steady_clock::now();
          for (uint32_t i = 0; i < iters; i++) {
            if (use_gu)
              launch_gu(l, dYgGu, dYuGu);
            else {
              launch_prod(l, dWg, dYgRef);
              launch_prod(l, dWu, dYuRef);
            }
          }
          l.synchronize();
          const auto t1 = std::chrono::steady_clock::now();
          t[rep] = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
        }
        return median(t, reps);
      };
      launch_gu(up, dYgGu, dYuGu);
      launch_prod(up, dWg, dYgRef);
      launch_prod(up, dWu, dYuRef);
      up.synchronize();
      const double ref_us = bench(false), gu_us = bench(true);
      const bool faster = gu_us < ref_us;
      if (!faster) failures++;

      std::printf("%-6s rows %u x %u ntok %u: %s maxulp %u diffs %u; two launches %.3f us, fused %.3f us, %.2fx%s\n",
                  ggml_type_label(type), rows, K, ntok, same ? "same" : "DIFFER", std::max(mg, mu), ng + nu, ref_us,
                  gu_us, ref_us / gu_us, faster ? "" : " (slower)");
    }

    rt.free(dWg);
    rt.free(dWu);
    rt.free(dA);
    rt.free(dN);
    rt.free(dYgRef);
    rt.free(dYuRef);
    rt.free(dYgGu);
    rt.free(dYuGu);
  }

  rt.free(grids);
  if (failures) return 1;
  std::printf("matvec_gu_test: ok\n");
  return 0;
}
