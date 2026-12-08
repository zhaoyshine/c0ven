// matvec and matvec_ks with MAXT=1 against the upstream MAXT=8 modules at the file's dense shapes: the same y bits, the
// CPU's values, and the times of both.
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
#include "models/qwen4exp/alchemist/mv_maxt1.h"
#include "models/qwen4exp/alchemist/pref.h"
#include "models/qwen4exp/model_impl.h"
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

double a8_value(const std::vector<uint8_t> &a, size_t K, size_t i) {
  float d;
  std::memcpy(&d, a.data() + K + 4 * (i / 32), 4);
  return (double)d * (int8_t)a[i];
}

std::string lower(std::string s) {
  for (auto &c : s) c = (char)std::tolower(c);
  return s;
}

uint64_t align256(uint64_t x) { return (x + 255) & ~255ull; }

uint64_t fnv1a(const void *p, size_t n) {
  uint64_t h = 1469598103934665603ull;
  const auto *b = static_cast<const unsigned char *>(p);
  for (size_t i = 0; i < n; i++) {
    h ^= b[i];
    h *= 1099511628211ull;
  }
  return h;
}

uint32_t bits_of(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

struct Shape {
  const char *what;
  uint32_t type;
  uint32_t rows;
  uint32_t K;
  uint32_t lanes;
  bool ks;
  uint64_t hash;
  uint32_t first, last;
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
  std::mt19937 rng(1234);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  int failures = 0;
  const bool pref = alchemist_pref_on();

  {
    const uint32_t types[] = {QT_Q4_K, QT_Q5_K, QT_Q6_K, QT_IQ4_XS, QT_IQ4_NL, QT_Q8_0};
    const uint32_t lanes_of[] = {8, 8, 8, 8, 4, 4};
    for (size_t i = 0; i < 6; i++) {
      const uint32_t type = types[i], lanes = lanes_of[i];
      if (!alchemist::mv_maxt1_has(type, lanes)) {
        std::printf("FAIL mv_maxt1_has %s l%u\n", ggml_type_label(type), lanes);
        failures++;
      }
      const std::string base = qwen4exp::detail::mv_module(type, lanes, 1);
      const std::string want = pref ? base + "_maxt1" : base;
      const std::string got = alchemist::mv_maxt1_module(base, type, lanes, 1);
      if (got != want) {
        std::printf("FAIL mv_maxt1_module %s, want %s\n", got.c_str(), want.c_str());
        failures++;
      }
      for (uint32_t W : {2u, 3u, 4u, 6u, 8u, 12u, 16u}) {
        const std::string mod = qwen4exp::detail::mv_module(type, lanes, W);
        if (alchemist::mv_maxt1_module(mod, type, lanes, W) != mod) {
          std::printf("FAIL mv_maxt1_module %s at %u rows\n", mod.c_str(), W);
          failures++;
        }
      }
      if (pref)
        for (const char *k : {"matvec", "matvec_ks"})
          try {
            lib.get(card, base + "_maxt1", k);
          } catch (...) {
            std::printf("FAIL mv_maxt1 module load %s %s\n", base.c_str(), k);
            failures++;
          }
    }
    const uint32_t unsupported[][2] = {{QT_Q3_K, 8},       {QT_Q4_K, 4},      {QT_Q5_K, 4}, {QT_Q6_K, 4},
                                       {QT_IQ4_XS, 4},     {QT_IQ4_NL, 8},    {QT_IQ4_NL, 16}, {QT_Q8_0, 16}};
    for (const auto &u : unsupported) {
      if (alchemist::mv_maxt1_has(u[0], u[1])) {
        std::printf("FAIL mv_maxt1_has %s l%u, want false\n", ggml_type_label(u[0]), u[1]);
        failures++;
      }
      const std::string base = qwen4exp::detail::mv_module(u[0], u[1], 1);
      if (alchemist::mv_maxt1_module(base, u[0], u[1], 1) != base) {
        std::printf("FAIL mv_maxt1_module %s, want the upstream module\n", base.c_str());
        failures++;
      }
    }
  }

  const Shape shapes[] = {
      {"gate/up", QT_Q4_K, 320, 2560, 8, false, 0x3cfdcedf7cfa3018ull, 0x406bcf8f, 0x3f1b471c},
      {"gate/up", QT_Q4_K, 320, 2560, 8, true, 0xf2b21cbbc6b668b2ull, 0xbfcace2c, 0x40eb060b},
      {"gate/up", QT_Q5_K, 320, 2560, 8, false, 0xd8bd6bcb432a777dull, 0x405d7102, 0x40cdba58},
      {"gate/up", QT_Q5_K, 320, 2560, 8, true, 0x7899dde91a291349ull, 0x41164294, 0xc07b50d2},
      {"gate/up", QT_Q6_K, 320, 2560, 8, false, 0x08975ff0331081e5ull, 0xc0005a1d, 0x3fa3b5d1},
      {"gate/up", QT_Q6_K, 320, 2560, 8, true, 0x8a1aa52b3f234574ull, 0xbd38fb60, 0x3f8b2f68},
      {"gate/up", QT_IQ4_XS, 320, 2560, 8, false, 0x3a76aa37d4d6b71aull, 0xbfb8f72e, 0x40204140},
      {"gate/up", QT_IQ4_XS, 320, 2560, 8, true, 0x90054fc303f385eaull, 0x3e4d8db0, 0xc06502ba},
      {"down", QT_IQ4_NL, 2560, 320, 4, false, 0xb350fc0aeb021f5full, 0xbdb458b0, 0x3eb3aec7},
      {"down", QT_Q8_0, 2560, 320, 4, false, 0x120d71b166a5dacfull, 0x400cc7cc, 0xbf51ce52},
  };

  for (const Shape &s : shapes) {
    if (qwen4exp::detail::lanes_for(s.type, s.K) != s.lanes) {
      std::printf("FAIL lanes_for %s K=%u, want lanes %u\n", ggml_type_label(s.type), s.K, s.lanes);
      failures++;
    }
    const uint32_t bpr = s.K / quant_block_values(s.type);
    const uint64_t weight_bytes = (uint64_t)s.rows * bpr * quant_block_bytes(s.type);
    std::vector<uint8_t> blocks = test::random_blocks(s.type, (uint64_t)s.rows * bpr, rng);
    std::vector<uint8_t> runs(runs_bytes(s.type, (uint64_t)s.rows * bpr));
    to_runs(s.type, {{blocks.data(), (uint64_t)bpr * quant_block_bytes(s.type), 0, s.rows, 0, bpr}}, runs.data());
    std::vector<float> wref((size_t)s.rows * s.K);
    ggml_get_type_traits((ggml_type)s.type)->to_float(blocks.data(), wref.data(), (int64_t)((uint64_t)s.rows * s.K));

    std::vector<float> x(s.K);
    for (auto &v : x) v = normal(rng);
    const std::vector<uint8_t> a8 = quantize_a8(x);
    const uint32_t stride = (uint32_t)a8.size();

    auto *dW = static_cast<uint8_t *>(rt.alloc_device(card, runs.size()));
    auto *dA = static_cast<uint8_t *>(rt.alloc_device(card, a8.size()));
    auto *dY = static_cast<float *>(rt.alloc_device(card, (size_t)s.rows * 4));
    auto *dY2 = static_cast<float *>(rt.alloc_device(card, (size_t)s.rows * 4));
    auto *dN = static_cast<uint32_t *>(rt.alloc_device(card, 4));
    up.copy(dW, runs.data(), runs.size());
    up.copy(dA, a8.data(), a8.size());
    const uint32_t one = 1;
    up.copy(dN, &one, 4);
    up.synchronize();

    const std::string old_mod = lower(std::string("matvec_") + ggml_type_label(s.type) + "_l" + std::to_string(s.lanes));
    const std::string new_mod = old_mod + "_maxt1";
    const uint32_t rps = 16 / s.lanes;
    const uint32_t groups = s.ks ? (s.rows + rps - 1) / rps : (s.rows + 4 * rps - 1) / (4 * rps);
    auto launch = [&](ze::List &l, const std::string &mod, const uint8_t *w, float *y) {
      if (s.ks)
        l.launch(lib.get(card, mod, "matvec_ks"), {w, s.rows, bpr, dA, s.K, stride, dN, y, s.rows, grids, 4u}, groups, 1,
                 1, 64);
      else
        l.launch(lib.get(card, mod, "matvec"), {w, s.rows, bpr, dA, s.K, stride, dN, y, s.rows, grids}, groups, 1, 1,
                 64);
    };

    std::vector<float> y0(s.rows), y1(s.rows);
    std::fill(y0.begin(), y0.end(), NAN);
    std::fill(y1.begin(), y1.end(), NAN);
    up.copy(dY, y0.data(), (size_t)s.rows * 4);
    up.copy(dY2, y1.data(), (size_t)s.rows * 4);
    launch(up, old_mod, dW, dY);
    launch(up, new_mod, dW, dY2);
    up.copy(y0.data(), dY, (size_t)s.rows * 4);
    up.copy(y1.data(), dY2, (size_t)s.rows * 4);
    up.synchronize();
    const bool same = std::memcmp(y0.data(), y1.data(), (size_t)s.rows * 4) == 0;
    failures += !same;

    double maxerr = 0, maxref = 0;
    for (uint32_t r = 0; r < s.rows; r++) {
      double ref = 0;
      for (uint64_t i = 0; i < s.K; i++) ref += (double)wref[(size_t)r * s.K + i] * a8_value(a8, s.K, i);
      maxref = std::max(maxref, std::fabs(ref));
      const double e = std::fabs(ref - y1[r]);
      maxerr = std::isnan(e) ? INFINITY : std::max(maxerr, e);
    }
    const double rel = maxerr / maxref;
    const bool ref_ok = rel <= 1e-5;
    failures += !ref_ok;
    const uint64_t hash = fnv1a(y1.data(), (size_t)s.rows * 4);
    std::printf("%-8s %-6s rows %4u x %4u lanes %u %-9s: %s, ref %.2e, hash %016llx, first %08x last %08x\n", s.what,
                ggml_type_label(s.type), s.rows, s.K, s.lanes, s.ks ? "matvec_ks" : "matvec",
                same ? "same" : "DIFFER", rel, (unsigned long long)hash, bits_of(y1[0]), bits_of(y1[s.rows - 1]));
    if (rt.cards()[card].is_hpg() &&
        (hash != s.hash || bits_of(y1[0]) != s.first || bits_of(y1[s.rows - 1]) != s.last)) {
      std::printf("FAIL mv_maxt1 y %016llx %08x %08x, want %016llx %08x %08x\n", (unsigned long long)hash,
                  bits_of(y1[0]), bits_of(y1[s.rows - 1]), (unsigned long long)s.hash, s.first, s.last);
      failures++;
    }

    const auto bench = [&](const std::string &mod, const uint8_t *w, uint64_t slot, uint32_t copies, float *y) {
      const uint32_t iters = 32, reps = 7;
      double best = 1e30;
      for (uint32_t rep = 0; rep < reps; rep++) {
        ze::List l(rt, card, ze::List::regular, false, false);
        for (uint32_t i = 0; i < iters; i++)
          launch(l, mod, copies ? w + (uint64_t)((rep * iters + i) % copies) * slot : w, y);
        l.close();
        const auto t0 = std::chrono::steady_clock::now();
        l.execute();
        l.synchronize();
        const auto t1 = std::chrono::steady_clock::now();
        best = std::min(best, std::chrono::duration<double, std::micro>(t1 - t0).count() / iters);
      }
      return best;
    };
    const double warm_old = bench(old_mod, dW, 0, 0, dY);
    const double warm_new = bench(new_mod, dW, 0, 0, dY2);
    const uint32_t copies = 64;
    const uint64_t slot = align256(runs.size());
    auto *dWc = static_cast<uint8_t *>(rt.alloc_device(card, (size_t)copies * slot));
    for (uint32_t c = 0; c < copies; c++) up.copy(dWc + (size_t)c * slot, runs.data(), runs.size());
    up.synchronize();
    const double cold_old = bench(old_mod, dWc, slot, copies, dY);
    const double cold_new = bench(new_mod, dWc, slot, copies, dY2);
    const double gbs = (double)weight_bytes / (cold_old * 1e3), nbs = (double)weight_bytes / (cold_new * 1e3);
    const bool ok = cold_new < cold_old;
    std::printf("%-8s %-6s dense product: warm old %8.3f us new %8.3f us (%.2fx), cold old %8.3f us new %8.3f us "
                "(%.2fx), %.1f -> %.1f GB/s %s\n",
                s.what, ggml_type_label(s.type), warm_old, warm_new, warm_old / warm_new, cold_old, cold_new,
                cold_old / cold_new, gbs, nbs, ok ? "ok" : "FAIL");
    if (rt.cards()[card].is_hpg() && !ok) failures++;

    rt.free(dW);
    rt.free(dA);
    rt.free(dY);
    rt.free(dY2);
    rt.free(dN);
    rt.free(dWc);
  }

  rt.free(grids);
  if (failures) return 1;
  std::printf("mv_maxt1_test: ok\n");
  return 0;
}
