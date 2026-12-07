// Archived experiment: matvec with two sub-groups a work-group, against the upstream four. Both outputs must match
// bit for bit; the switch is measured on rows 16 to 4096.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <random>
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

  const uint32_t type = QT_IQ3_S, rows = 300, K = 2560, ntok = 16;
  const uint64_t bpr = K / quant_block_values(type);
  std::vector<uint8_t> blocks = test::random_blocks(type, rows * K / quant_block_values(type), rng);
  std::vector<uint8_t> runs(runs_bytes(type, rows * bpr));
  to_runs(type, {{blocks.data(), bpr * quant_block_bytes(type), 0, rows, 0, bpr}}, runs.data());

  std::vector<std::vector<uint8_t>> a8(ntok);
  std::vector<uint8_t> act;
  for (uint32_t tk = 0; tk < ntok; tk++) {
    std::vector<float> x(K);
    for (auto &v : x) v = normal(rng) * (tk + 1);
    a8[tk] = quantize_a8(x);
    act.insert(act.end(), a8[tk].begin(), a8[tk].end());
  }
  const uint32_t stride = (uint32_t)a8[0].size();

  auto *dW = static_cast<uint8_t *>(rt.alloc_device(card, runs.size()));
  auto *dA = static_cast<uint8_t *>(rt.alloc_device(card, act.size()));
  auto *dYu = static_cast<float *>(rt.alloc_host((size_t)rows * ntok * 4));
  auto *dYa = static_cast<float *>(rt.alloc_host((size_t)rows * ntok * 4));
  auto *dN = static_cast<uint32_t *>(rt.alloc_host(4));
  up.copy(dW, runs.data(), runs.size());
  up.copy(dA, act.data(), act.size());
  up.synchronize();

  auto module = [&](bool alch, uint32_t lanes, uint32_t nt) {
    std::string mod = std::string("matvec_") + ggml_type_label(type) + "_l" + std::to_string(lanes);
    for (auto &c : mod) c = (char)std::tolower(c);
    if (nt > 8) mod += "_t16";
    if (alch) mod += "_alch";
    return mod;
  };
  auto groups = [&](bool alch, uint32_t lanes) {
    const uint32_t rpw = (alch ? 2u : 4u) * (16u / lanes);
    return (rows + rpw - 1) / rpw;
  };
  auto launch = [&](ze::List &l, bool alch, uint32_t lanes, uint32_t nt, float *y) {
    *dN = nt;
    l.launch(lib.get(card, module(alch, lanes, nt), "matvec"),
             {dW, rows, (uint32_t)bpr, dA, K, stride, dN, y, rows, grids}, groups(alch, lanes), 1, 1,
             alch ? 32u : 64u);
  };

  for (uint32_t lanes : {16u, 4u}) {
    for (uint32_t nt : {1u, 8u, 16u}) {
      std::fill(dYu, dYu + (size_t)rows * ntok, NAN);
      std::fill(dYa, dYa + (size_t)rows * ntok, NAN);
      launch(up, false, lanes, nt, dYu);
      launch(up, true, lanes, nt, dYa);
      up.synchronize();
      const bool same = std::memcmp(dYu, dYa, (size_t)rows * nt * 4) == 0;
      std::printf("matvec_wg2 lanes %u tokens %u: %s\n", lanes, nt, same ? "same" : "DIFFER");
      if (!same) failures++;
    }
  }

  {
    const uint32_t lanes = 16, iters = 64, reps = 7;
    const uint32_t perf_rows[] = {16, 80, 300, 1024, 4096};
    for (uint32_t pr : perf_rows) {
      *dN = 1;
      auto bench = [&](bool alch) {
        const uint32_t rpw = (alch ? 2u : 4u) * (16u / lanes);
        ze::List l(rt, card, ze::List::regular, false, false);
        for (uint32_t i = 0; i < iters; i++)
          l.launch(lib.get(card, module(alch, lanes, 1), "matvec"),
                   {dW, pr, (uint32_t)bpr, dA, K, stride, dN, dYa, pr, grids}, (pr + rpw - 1) / rpw, 1, 1,
                   alch ? 32u : 64u);
        l.close();
        auto t0 = std::chrono::steady_clock::now();
        l.execute();
        l.synchronize();
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
      };
      double bu = 1e30, ba = 1e30;
      for (uint32_t r = 0; r < reps; r++) {
        bu = std::min(bu, bench(false));
        ba = std::min(ba, bench(true));
      }
      std::printf("matvec_wg2 perf rows %u: four %.3f us, two %.3f us, %.2fx\n", pr, bu, ba, bu / ba);
    }
  }

  if (failures) return 1;
  std::printf("matvec_wg2_test: ok\n");
  return 0;
}
