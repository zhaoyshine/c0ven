// Archived experiment: expert products with sixteen rows a work-group against the 256-GRF modules' thirty-two.
// The outputs must match the matvec fallback bit for bit; the switch is measured for 1, 2, 4 and 8 tokens'
// assignments, with the a8 form of h from quantize_a8.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <random>
#include <vector>

#include "ggml.h"
#include "load/gguf.h"
#include "load/runs.h"
#include "moe_tile.h"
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
  std::mt19937 rng(4321);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  int failures = 0;

  const uint32_t E = 16, PER = 10, EMBD = 2560, FF = 320;
  for (bool down : {false, true}) {
    const uint32_t type = down ? QT_IQ4_NL : QT_IQ3_S;
    const uint32_t rows = down ? 2500 : FF, K = down ? FF : EMBD;
    const uint32_t bpr = K / quant_block_values(type);
    const uint64_t n = (uint64_t)rows * bpr, mat = align256(runs_bytes(type, n));
    const uint64_t slot_bytes = down ? mat : 2 * mat, up_off = mat;
    std::vector<uint8_t> host(E * slot_bytes);
    for (uint32_t e = 0; e < E; e++) {
      uint8_t *s = host.data() + e * slot_bytes;
      const uint64_t rb = (uint64_t)bpr * quant_block_bytes(type);
      std::vector<uint8_t> gb = test::random_blocks(type, n, rng);
      to_runs(type, {{gb.data(), rb, 0, rows, 0, bpr}}, s);
      if (!down) {
        std::vector<uint8_t> ub = test::random_blocks(type, n, rng);
        to_runs(type, {{ub.data(), rb, 0, rows, 0, bpr}}, s + up_off);
      }
    }
    auto *cache = static_cast<uint8_t *>(rt.alloc_device(card, host.size()));
    up.copy(cache, host.data(), host.size());

    for (uint32_t A : {1u, 2u, 4u, 8u}) {
      const uint32_t nasg = A * PER;
      std::vector<MoeGroup> groups;
      std::map<uint32_t, size_t> of;
      for (uint32_t t = 0; t < A; t++) {
        std::vector<uint32_t> pick(E);
        for (uint32_t e = 0; e < E; e++) pick[e] = e;
        std::shuffle(pick.begin(), pick.end(), rng);
        for (uint32_t j = 0; j < PER; j++) {
          uint32_t e = pick[j];
          if (!of.count(e)) {
            of[e] = groups.size();
            MoeGroup G;
            std::memset(&G, 0, sizeof G);
            G.slot = (int32_t)e;
            groups.push_back(G);
          }
          MoeGroup &G = groups[of[e]];
          G.asg[G.n++] = t * PER + j;
        }
      }
      const uint32_t ng = (uint32_t)groups.size();
      std::vector<uint8_t> act;
      for (uint32_t i = 0; i < (down ? nasg : A); i++) {
        std::vector<float> x(K);
        for (auto &v : x) v = normal(rng) * (down ? 0.1f : 1.0f);
        auto a = quantize_a8(x);
        act.insert(act.end(), a.begin(), a.end());
      }
      const uint32_t stride = K + K / 8;
      auto *dG = static_cast<MoeGroup *>(rt.alloc_device(card, nasg * sizeof(MoeGroup)));
      auto *dN = static_cast<uint32_t *>(rt.alloc_device(card, 4));
      auto *dA = static_cast<uint8_t *>(rt.alloc_device(card, act.size()));
      const size_t nout = (size_t)nasg * rows;
      auto *ref = static_cast<float *>(rt.alloc_host(nout * 4));
      auto *got = static_cast<float *>(rt.alloc_host(nout * 4));
      const size_t a8 = (size_t)nasg * (rows + rows / 8);
      auto *ref_a8 = static_cast<uint8_t *>(rt.alloc_host(a8));
      auto *got_a8 = static_cast<uint8_t *>(rt.alloc_host(a8));
      up.copy(dG, groups.data(), ng * sizeof(MoeGroup));
      up.copy(dN, &ng, 4);
      up.copy(dA, act.data(), act.size());
      up.synchronize();

      std::string mv = lower(std::string("matvec_") + ggml_type_label(type) + (down ? "_l4" : "_l16"));
      std::string mo = lower(std::string("moe_") + ggml_type_label(type) + "_g" + std::to_string(A));

      auto launch_ref = [&] {
        if (down)
          up.launch(lib.get(card, mv, "moe_down_g"),
                    {cache, slot_bytes, dG, dN, rows, bpr, 0ull, dA, K, stride, ref, grids}, (rows + 15) / 16, nasg, 1,
                    64);
        else
          up.launch(lib.get(card, mv, "moe_gate_up_g"),
                    {cache, slot_bytes, dG, dN, rows, bpr, up_off, dA, K, stride, PER, ref, grids}, (rows + 3) / 4,
                    nasg, 1, 64);
      };
      auto launch_moe = [&](bool wg16, float *y, uint8_t *ya) {
        const uint32_t wg = wg16 ? 16u : 32u, lx = 16 * wg / (down ? MOE_DOWN_ROWS(type, A) : MOE_GU_ROWS(A));
        const std::string mod = wg16 ? mo + "_wg16" : mo + "_alch";
        if (down)
          up.launch(lib.get(card, mod, "moe_down_g"),
                    {cache, slot_bytes, dG, dN, rows, bpr, 0ull, dA, K, stride, y, grids}, (rows + wg - 1) / wg, nasg, 1,
                    lx);
        else
          up.launch(lib.get(card, mod, "moe_gate_up_g"),
                    {cache, slot_bytes, dG, dN, rows, bpr, up_off, dA, K, stride, PER, y, grids, ya},
                    (rows + wg - 1) / wg, nasg, 1, lx);
      };

      std::fill(ref, ref + nout, NAN);
      std::fill(got, got + nout, NAN);
      std::memset(ref_a8, 0, a8);
      std::memset(got_a8, 0, a8);
      launch_ref();
      launch_moe(true, got, nullptr);
      if (!down) {
        up.launch(lib.get(card, "common", "quantize_a8"), {got, rows, rows, nasg, got_a8}, (rows / 32 * nasg + 3) / 4,
                  1, 1, 64);
        up.launch(lib.get(card, "common", "quantize_a8"), {ref, rows, rows, nasg, ref_a8}, (rows / 32 * nasg + 3) / 4,
                  1, 1, 64);
      }
      up.synchronize();
      size_t differ = 0, nonfinite = 0;
      for (size_t i = 0; i < nout; i++) {
        differ += std::memcmp(&ref[i], &got[i], 4) != 0;
        nonfinite += !std::isfinite(ref[i]);
      }
      if (!down) differ += std::memcmp(ref_a8, got_a8, a8) != 0;
      const bool same = differ == 0 && nonfinite == 0;
      std::printf("moe_wg16 %-4s %-6s A %u: %zu differ, %zu not finite %s\n", down ? "down" : "gate",
                  ggml_type_label(type), A, differ, nonfinite, same ? "same" : "DIFFER");
      if (!same) failures++;

      {
        const uint32_t iters = 32, reps = 5;
        auto bench = [&](bool wg16) {
          ze::List l(rt, card, ze::List::regular, false, false);
          for (uint32_t i = 0; i < iters; i++) {
            launch_moe(wg16, got, wg16 ? nullptr : ref_a8);
            if (wg16 && !down)
              l.launch(lib.get(card, "common", "quantize_a8"), {got, rows, rows, nasg, got_a8},
                       (rows / 32 * nasg + 3) / 4, 1, 1, 64);
          }
          l.close();
          auto t0 = std::chrono::steady_clock::now();
          l.execute();
          l.synchronize();
          auto t1 = std::chrono::steady_clock::now();
          return std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
        };
        double bo = 1e30, bn = 1e30;
        for (uint32_t r = 0; r < reps; r++) {
          bo = std::min(bo, bench(false));
          bn = std::min(bn, bench(true));
        }
        std::printf("moe_wg16 perf %-4s A %u: 32 rows %.3f us, 16 rows %.3f us, %.2fx\n", down ? "down" : "gate", A,
                    bo, bn, bo / bn);
      }
      rt.free(dG);
      rt.free(dN);
      rt.free(dA);
      rt.free(ref);
      rt.free(got);
      rt.free(ref_a8);
      rt.free(got_a8);
    }
    rt.free(cache);
  }

  if (failures) return 1;
  std::printf("moe_wg16_test: ok\n");
  return 0;
}
