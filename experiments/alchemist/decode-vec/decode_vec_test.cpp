// decode-vec's modules against the upstream ones at the file's dense shapes: the same y bits, the CPU's values, and
// the cold-cache times of both (experiments/alchemist/decode-vec/README.md). Cold here means the weight copies total
// more than the card's 16 MiB of L2 and rotate, so each launch reads from memory, not from the cache a previous
// launch filled: a hot read would hide the change the loads make.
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

// A dense product's shape: rows, K, the lanes per row lanes_for picks, and whether the model splits its K over a
// work-group (matvec_ks: slices of up to kMvKsRows rows at lanes 8).
struct Shape {
  const char *what;
  uint32_t type, rows, K, lanes;
  bool ks;
};

const Shape kCases[] = {
    {"gate/up", QT_Q4_K, 320, 2560, 8, false},
    {"gate/up", QT_Q5_K, 320, 2560, 8, false},
    {"gate/up", QT_Q6_K, 320, 2560, 8, false},
    {"gate/up", QT_IQ4_XS, 320, 2560, 8, false},
    {"down", QT_IQ4_NL, 2560, 320, 4, false},
    {"down", QT_Q8_0, 2560, 320, 4, false},
};

// The file's shapes, per card: the head's half of the vocabulary, a dense slice, the shared experts' gate/up (few rows,
// K split) and their down.
const Shape kPerf[] = {
    {"head", QT_Q6_K, 124160, 2560, 8, false},
    {"dense", QT_Q4_K, 3072, 2560, 8, false},
    {"dense", QT_Q5_K, 3072, 2560, 8, false},
    {"sh_gate/up", QT_IQ4_XS, 320, 2560, 8, true},
    {"sh_down", QT_IQ4_NL, 2560, 320, 4, false},
    {"sh_down", QT_Q8_0, 2560, 320, 4, false},
};

// The experiment's module for a shape: exp_mvvec_<type>_l<lanes>, with _maxt1 for the steps of one row.
std::string exp_module(const Shape &s, bool maxt1) {
  std::string m = lower(std::string("exp_mvvec_") + ggml_type_label(s.type) + "_l" + std::to_string(s.lanes));
  return maxt1 ? m + "_maxt1" : m;
}

std::string up_module(const Shape &s, bool maxt1) {
  std::string m = lower(std::string("matvec_") + ggml_type_label(s.type) + "_l" + std::to_string(s.lanes));
  return maxt1 ? m + "_maxt1" : m;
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
  uint32_t compares = 0;  // the y comparisons the run made, for the record's count

  // y[t * rows + r] = W[r] . x_t for t < ntok: the model's launch for this shape.
  auto launch = [&](ze::List &l, const std::string &mod, const Shape &s, const uint8_t *w, const uint8_t *act,
                    uint32_t stride, const uint32_t *ntok, float *y) {
    const uint32_t bpr = s.K / quant_block_values(s.type);
    if (s.ks) {
      const uint32_t ks = 4, rps = 16 / s.lanes;
      l.launch(lib.get(card, mod, "matvec_ks"), {w, s.rows, bpr, act, s.K, stride, ntok, y, s.rows, grids, ks},
               (s.rows + rps - 1) / rps, 1, 1, 16 * ks);
    } else {
      const uint32_t rps = 16 / s.lanes;
      l.launch(lib.get(card, mod, "matvec"), {w, s.rows, bpr, act, s.K, stride, ntok, y, s.rows, grids},
               (s.rows + 4 * rps - 1) / (4 * rps), 1, 1, 64);
    }
  };

  // The shapes whose y must be the same as the upstream module's, at every width a step takes: 0 (no rows), the
  // narrow widths, and the widest MAXT.
  for (const Shape &s : kCases) {
    std::vector<Shape> forms = {s};
    if (s.lanes == 8) forms.push_back(Shape{s.what, s.type, s.rows, s.K, s.lanes, true});
    const uint32_t bpr = s.K / quant_block_values(s.type);
    std::vector<uint8_t> blocks = test::random_blocks(s.type, (uint64_t)s.rows * bpr, rng);
    std::vector<uint8_t> runs(runs_bytes(s.type, (uint64_t)s.rows * bpr));
    to_runs(s.type, {{blocks.data(), (uint64_t)bpr * quant_block_bytes(s.type), 0, s.rows, 0, bpr}}, runs.data());
    std::vector<float> wref((size_t)s.rows * s.K);
    ggml_get_type_traits((ggml_type)s.type)->to_float(blocks.data(), wref.data(), (int64_t)((uint64_t)s.rows * s.K));

    std::vector<float> x(8 * s.K);
    for (auto &v : x) v = normal(rng);
    std::vector<uint8_t> a8;
    for (uint32_t t = 0; t < 8; t++) {
      const std::vector<uint8_t> one = quantize_a8(std::vector<float>(x.begin() + t * s.K, x.begin() + (t + 1) * s.K));
      a8.insert(a8.end(), one.begin(), one.end());
    }
    const uint32_t stride = (uint32_t)(s.K + s.K / 8);

    auto *dW = static_cast<uint8_t *>(rt.alloc_device(card, runs.size()));
    auto *dA = static_cast<uint8_t *>(rt.alloc_device(card, a8.size()));
    auto *dY = static_cast<float *>(rt.alloc_device(card, (size_t)8 * s.rows * 4));
    auto *dY2 = static_cast<float *>(rt.alloc_device(card, (size_t)8 * s.rows * 4));
    auto *dN = static_cast<uint32_t *>(rt.alloc_device(card, 4));
    up.copy(dW, runs.data(), runs.size());
    up.copy(dA, a8.data(), a8.size());
    up.synchronize();

    for (const Shape &f : forms) {
      for (uint32_t ntok = 0; ntok <= 8; ntok++) {
        if (ntok == 5 || ntok == 7) continue;  // not a step width the plan holds
        for (bool maxt1 : {false, true}) {
          if (maxt1 && ntok > 1) continue;  // the MAXT=1 build computes one token
          const std::string o = up_module(f, maxt1), n = exp_module(f, maxt1);
          const std::vector<float> nan((size_t)8 * f.rows, NAN);
          up.copy(dY, nan.data(), nan.size() * 4);
          up.copy(dY2, nan.data(), nan.size() * 4);
          const uint32_t nw = ntok;
          up.copy(dN, &nw, 4);
          launch(up, o, f, dW, dA, stride, dN, dY);
          launch(up, n, f, dW, dA, stride, dN, dY2);
          std::vector<float> y0((size_t)8 * f.rows), y1((size_t)8 * f.rows);
          up.copy(y0.data(), dY, y0.size() * 4);
          up.copy(y1.data(), dY2, y1.size() * 4);
          up.synchronize();
          const bool same = std::memcmp(y0.data(), y1.data(), y0.size() * 4) == 0;
          compares++;
          const uint64_t hash = fnv1a(y1.data(), y1.size() * 4);
          std::printf("%-8s %-6s rows %4u x %4u lanes %u %-9s %-9s ntok %u: %s, hash %016llx\n", f.what,
                      ggml_type_label(f.type), f.rows, f.K, f.lanes, f.ks ? "matvec_ks" : "matvec",
                      maxt1 ? "MAXT=1" : "MAXT=8", ntok, same ? "same" : "DIFFER", (unsigned long long)hash);
          failures += !same;

          if (ntok == 1 && !maxt1) {
            double maxerr = 0, maxref = 0;
            for (uint32_t r = 0; r < f.rows; r++) {
              double ref = 0;
              for (uint64_t i = 0; i < f.K; i++) ref += (double)wref[(size_t)r * f.K + i] * a8_value(a8, f.K, i);
              maxref = std::max(maxref, std::fabs(ref));
              const double e = std::fabs(ref - y1[r]);
              maxerr = std::isnan(e) ? INFINITY : std::max(maxerr, e);
            }
            const double rel = maxerr / maxref;
            std::printf("  ref %.2e %s, first %08x last %08x\n", rel, rel <= 1e-5 ? "ok" : "FAIL", bits_of(y1[0]),
                        bits_of(y1[f.rows - 1]));
            failures += !(rel <= 1e-5);
          }
        }
      }
    }

    rt.free(dW);
    rt.free(dA);
    rt.free(dY);
    rt.free(dY2);
    rt.free(dN);
  }

  // Cold-cache times: each shape's weight read at two step widths, the upstream module against the experiment's, the
  // copies rotated so no launch reads what the last one left in L2.
  const uint32_t kIters = 64, kReps = 7;
  const uint64_t kColdBytes = 32ull << 20;  // twice the card's L2
  for (const Shape &s : kPerf) {
    const uint32_t bpr = s.K / quant_block_values(s.type);
    std::vector<uint8_t> blocks = test::random_blocks(s.type, (uint64_t)s.rows * bpr, rng);
    std::vector<uint8_t> runs(runs_bytes(s.type, (uint64_t)s.rows * bpr));
    to_runs(s.type, {{blocks.data(), (uint64_t)bpr * quant_block_bytes(s.type), 0, s.rows, 0, bpr}}, runs.data());
    std::vector<uint8_t>().swap(blocks);

    std::vector<uint8_t> a8;
    for (uint32_t t = 0; t < 8; t++) {
      std::vector<float> x(s.K);
      for (auto &v : x) v = normal(rng);
      const std::vector<uint8_t> one = quantize_a8(x);
      a8.insert(a8.end(), one.begin(), one.end());
    }
    const uint32_t stride = (uint32_t)(s.K + s.K / 8);

    const uint64_t slot = align256(runs.size());
    const uint32_t copies = (uint32_t)std::max<uint64_t>(1, (kColdBytes + slot - 1) / slot);
    auto *dWc = static_cast<uint8_t *>(rt.alloc_device(card, (size_t)copies * slot));
    auto *dA = static_cast<uint8_t *>(rt.alloc_device(card, a8.size()));
    auto *dY = static_cast<float *>(rt.alloc_device(card, (size_t)8 * s.rows * 4));
    auto *dN = static_cast<uint32_t *>(rt.alloc_device(card, 4));
    for (uint32_t c = 0; c < copies; c++) up.copy(dWc + (size_t)c * slot, runs.data(), runs.size());
    up.copy(dA, a8.data(), a8.size());
    up.synchronize();

    auto bench = [&](const std::string &mod, uint32_t ntok, float *y) {
      std::vector<double> t;
      for (uint32_t rep = 0; rep < kReps; rep++) {
        ze::List l(rt, card, ze::List::regular, false, false);
        for (uint32_t i = 0; i < kIters; i++)
          launch(l, mod, s, dWc + (size_t)((rep * kIters + i) % copies) * slot, dA, stride, dN, y);
        l.close();
        const auto t0 = std::chrono::steady_clock::now();
        l.execute();
        l.synchronize();
        const auto t1 = std::chrono::steady_clock::now();
        t.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters);
      }
      std::sort(t.begin(), t.end());
      return t[kReps / 2];
    };

    // Both builds at one row (the modules a one-row step takes), then the MAXT=8 build at the narrower widths, where
    // the guarded loop of the upstream kernel runs all eight token iterations and the break runs ntok of them.
    for (uint32_t ntok : {1u, 2u, 3u, 6u}) {
      for (bool maxt1 : {true, false}) {
        if (maxt1 && ntok != 1) continue;
        const uint32_t nw = ntok;
        up.copy(dN, &nw, 4);
        up.synchronize();
        const std::string o = up_module(s, maxt1), n = exp_module(s, maxt1);
        // The order alternates each rep: a drift in the card's clocks then moves both means, not one.
        const double old_t = bench(o, ntok, dY), new_t = bench(n, ntok, dY);
        const double old_b = bench(o, ntok, dY), new_b = bench(n, ntok, dY);
        const double a = std::min(old_t, old_b), b = std::min(new_t, new_b);
        const double bytes = (double)runs.size();
        const bool ok = b < a * 1.02;
        std::printf("%-10s %-6s rows %6u x %4u lanes %u %-9s ntok %u %s: cold %9.3f -> %9.3f us (%.3fx, %.1f -> "
                    "%.1f GB/s) copies %u %s\n",
                    s.what, ggml_type_label(s.type), s.rows, s.K, s.lanes, s.ks ? "matvec_ks" : "matvec", ntok,
                    maxt1 ? "MAXT=1" : "MAXT=8", a, b, a / b, bytes / (a * 1e3), bytes / (b * 1e3), copies,
                    ok ? "ok" : "SLOWER");
        if (rt.cards()[card].is_hpg() && !ok) failures++;
      }
    }

    rt.free(dWc);
    rt.free(dA);
    rt.free(dY);
    rt.free(dN);
  }

  rt.free(grids);
  std::printf("decode_vec_test: %u comparisons\n", compares);
  if (failures) return 1;
  std::printf("decode_vec_test: ok\n");
  return 0;
}
