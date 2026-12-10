// Level 3 (docs/TESTING.md): matvec_test.cpp's cases for the six weight types the fork's wide-read modules cover, run
// through both the module the upstream path launches and the one mv_vec_module names, whose y must be the same bits and
// within 1e-5 of ggml's dequantisation in double precision. Also the names themselves under both settings of the
// preference, and the two builds' cold-cache times (experiments/alchemist/decode-vec/README.md).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "ggml.h"
#include "load/gguf.h"
#include "load/runs.h"
#include "models/qwen4exp/alchemist/mv_vec.h"
#include "models/qwen4exp/alchemist/pref.h"
#include "models/qwen4exp/model_impl.h"
#include "quant.h"
#include "tests/test_util.h"
#include "ze/library.h"

using namespace engine;

namespace {

// The a8 rule of kernels/common.cl, on the host.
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

// A dense product in the file, per card: the rows and K of one card's slice, and whether the model splits its K over a
// work-group (matvec_ks, for the slices of few rows at lanes 8).
struct Shape {
  const char *what;
  uint32_t type, rows, K, lanes;
  bool ks;
};

const Shape kShapes[] = {
    {"head", QT_Q6_K, 124160, 2560, 8, false},
    {"dense", QT_Q4_K, 3072, 2560, 8, false},
    {"dense", QT_Q5_K, 3072, 2560, 8, false},
    {"sh_gate/up", QT_IQ4_XS, 320, 2560, 8, true},
    {"sh_down", QT_IQ4_NL, 2560, 320, 4, false},
    {"sh_down", QT_Q8_0, 2560, 320, 4, false},
};

// y's bits for kShapes' rows at one row, the width a one-row step runs. A change in the kernels' arithmetic shows here
// first. Only Alchemist cards are held to them: the arithmetic is the JIT build's to place.
struct Baseline {
  uint64_t hash;
  uint32_t first, last;
};

const Baseline kBaseline[] = {
    {0x44b88d5da4902557ull, 0x3f9940d7, 0x3ff0d3fe},  // head Q6_K
    {0xb7d657a4275da9a5ull, 0x3ffbe4cb, 0xc09da772},  // dense Q4_K
    {0xdab4b8b326f80361ull, 0xbfee31ea, 0x3f3621f8},  // dense Q5_K
    {0xe0062aaf9d4e1a0eull, 0xbfe8556b, 0xc08f7bf7},  // sh_gate/up IQ4_XS
    {0x2c1a83d66728fb68ull, 0x3f053e2e, 0x3ee21822},  // sh_down IQ4_NL
    {0x6695335ed7fe1fefull, 0xbfa42eb2, 0x3fb40270},  // sh_down Q8_0
};

// The lanes per row the fork builds for a type.
uint32_t pair_lanes(uint32_t type) { return type == QT_IQ4_NL || type == QT_Q8_0 ? 4 : 8; }

std::string module_of(uint32_t type, uint32_t lanes, uint32_t W, bool vec) {
  const std::string base = qwen4exp::detail::mv_module(type, lanes, W);
  return vec ? alchemist::mv_vec_module(base, type, lanes, W) : base;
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
  const bool pref = alchemist_pref_on();
  int failures = 0;
  uint32_t compared = 0;

  // The names mv_vec_module gives at every width the model takes, the modules they load, and the pairs it leaves alone.
  {
    const uint32_t pairs[][2] = {{QT_Q4_K, 8}, {QT_Q5_K, 8}, {QT_Q6_K, 8},
                                 {QT_IQ4_XS, 8}, {QT_IQ4_NL, 4}, {QT_Q8_0, 4}};
    for (const auto &p : pairs) {
      if (!alchemist::mv_vec_has(p[0], p[1])) {
        std::printf("FAIL mv_vec_has %s l%u\n", ggml_type_label(p[0]), p[1]);
        failures++;
      }
      for (uint32_t W : {1u, 2u, 3u, 4u, 6u, 8u, 12u, 16u}) {
        const std::string base = qwen4exp::detail::mv_module(p[0], p[1], W);
        const std::string want = pref ? base + (W == 1 ? "_maxt1_vec" : "_vec") : base;
        const std::string got = alchemist::mv_vec_module(base, p[0], p[1], W);
        if (got != want) {
          std::printf("FAIL mv_vec_module %s at %u rows, want %s\n", base.c_str(), W, want.c_str());
          failures++;
        }
        if (!pref) continue;
        // A module the model can name must hold both entry points the model launches.
        for (const char *k : {"matvec", "matvec_ks"})
          try {
            lib.get(card, got, k);
          } catch (...) {
            std::printf("FAIL mv_vec module load %s %s\n", got.c_str(), k);
            failures++;
          }
      }
    }
    // Every other pair keeps the upstream module, whatever the preference.
    const uint32_t others[][2] = {{QT_Q3_K, 8},   {QT_Q4_K, 4},    {QT_Q4_K, 16},   {QT_Q5_K, 4},
                                  {QT_Q5_K, 16},  {QT_Q6_K, 4},    {QT_Q6_K, 16},   {QT_IQ4_XS, 4},
                                  {QT_IQ4_XS, 16}, {QT_IQ4_NL, 8}, {QT_IQ4_NL, 16}, {QT_Q8_0, 8},
                                  {QT_Q8_0, 16},  {QT_Q2_K, 8}};
    for (const auto &o : others) {
      if (alchemist::mv_vec_has(o[0], o[1])) {
        std::printf("FAIL mv_vec_has %s l%u, want false\n", ggml_type_label(o[0]), o[1]);
        failures++;
      }
      const std::string base = qwen4exp::detail::mv_module(o[0], o[1], 1);
      if (alchemist::mv_vec_module(base, o[0], o[1], 1) != base) {
        std::printf("FAIL mv_vec_module %s, want the upstream module\n", base.c_str());
        failures++;
      }
    }
    std::printf("mv_vec names: preference %s\n", pref ? "on" : "off");
  }

  // matvec_test.cpp's cases on both modules: the upstream path's and the fork's, at the same width and token count.
  auto check = [&](uint32_t type, const std::string &what, const uint8_t *blocks, uint64_t rows, uint64_t K) {
    const uint32_t lanes = pair_lanes(type);
    const uint64_t bpr = K / quant_block_values(type), n = rows * bpr;
    std::vector<uint8_t> runs(runs_bytes(type, n)), back(runs.size());
    to_runs(type, {{blocks, bpr * quant_block_bytes(type), 0, rows, 0, bpr}}, runs.data());
    from_runs(type, runs.data(), n, back.data());
    EXPECT(std::memcmp(back.data(), blocks, back.size()) == 0, "%s: runs layout is not a permutation",
           ggml_type_label(type));

    std::vector<float> wref(rows * K);
    ggml_get_type_traits((ggml_type)type)->to_float(blocks, wref.data(), (int64_t)(rows * K));

    const uint32_t kWidest = 16;
    std::vector<uint8_t> act;
    std::vector<std::vector<uint8_t>> a8(kWidest);
    for (uint32_t tk = 0; tk < kWidest; tk++) {
      std::vector<float> x(K);
      for (auto &v : x) v = normal(rng) * (tk + 1);
      a8[tk] = quantize_a8(x);
      act.insert(act.end(), a8[tk].begin(), a8[tk].end());
    }
    auto *dW = static_cast<uint8_t *>(rt.alloc_device(card, runs.size()));
    auto *dA = static_cast<uint8_t *>(rt.alloc_device(card, act.size()));
    // Device memory, as the model holds them: the kernels read the token count and write y from the card.
    auto *dY = static_cast<float *>(rt.alloc_device(card, rows * kWidest * sizeof(float)));
    auto *dZ = static_cast<float *>(rt.alloc_device(card, rows * kWidest * sizeof(float)));
    auto *dN = static_cast<uint32_t *>(rt.alloc_device(card, sizeof(uint32_t)));
    up.copy(dW, runs.data(), runs.size());
    up.copy(dA, act.data(), act.size());
    up.synchronize();

    // The K splits matvec_test.cpp checks at lanes 8, then the widths the model takes up to the modules' widest.
    const uint32_t ks_cases[] = {0u, 2u, 4u, 8u};
    for (uint32_t ks : ks_cases) {
      if (ks != 0 && lanes != 8) continue;
      for (uint32_t W : {1u, 8u, 16u}) {
        const std::string old_mod = module_of(type, lanes, W, false);
        const std::string new_mod = module_of(type, lanes, W, true);
        if (new_mod == old_mod) {
          std::printf("FAIL %s at %u rows: the fork's module is the upstream one\n", ggml_type_label(type), W);
          failures++;
        }
        for (uint32_t nt : {1u, W}) {
          const uint32_t rows32 = (uint32_t)rows, bpr32 = (uint32_t)bpr, K32 = (uint32_t)K;
          const uint32_t stride = (uint32_t)a8[0].size(), ystride = rows32;
          auto launch = [&](const std::string &mod, float *y) {
            if (ks == 0)
              up.launch(lib.get(card, mod, "matvec"), {dW, rows32, bpr32, dA, K32, stride, dN, y, ystride, grids},
                        (rows32 + 4 * (16 / lanes) - 1) / (4 * (16 / lanes)), 1, 1, 64);
            else
              up.launch(lib.get(card, mod, "matvec_ks"),
                        {dW, rows32, bpr32, dA, K32, stride, dN, y, ystride, grids, ks},
                        (rows32 + 16 / lanes - 1) / (16 / lanes), 1, 1, 16 * ks);
          };
          std::vector<float> y0(rows * kWidest, NAN), y1(rows * kWidest, NAN);
          up.copy(dY, y0.data(), y0.size() * 4);
          up.copy(dZ, y0.data(), y0.size() * 4);
          up.copy(dN, &nt, 4);
          launch(old_mod, dY);
          launch(new_mod, dZ);
          up.copy(y0.data(), dY, y0.size() * 4);
          up.copy(y1.data(), dZ, y1.size() * 4);
          up.synchronize();
          const bool same = std::memcmp(y0.data(), y1.data(), y0.size() * 4) == 0;
          compared++;
          double maxerr = 0, maxref = 0;
          for (uint32_t tk = 0; tk < nt; tk++)
            for (uint64_t r = 0; r < rows; r++) {
              double ref = 0;
              for (uint64_t i = 0; i < K; i++) ref += (double)wref[r * K + i] * a8_value(a8[tk], K, i);
              maxref = std::max(maxref, std::fabs(ref));
              const double e = std::fabs(ref - y1[tk * rows + r]);
              maxerr = std::isnan(e) ? INFINITY : std::max(maxerr, e);
            }
          const double rel = maxerr / maxref;
          const bool ok = same && rel <= 1e-5;
          failures += !ok;
          std::printf("%-8s %-28s rows %4llu x %5llu, lanes %u, K split %u, %2u rows, tokens %2u: %s, max error "
                      "%.2e, hash %016llx\n",
                      ggml_type_label(type), what.c_str(), (unsigned long long)rows, (unsigned long long)K, lanes,
                      ks ? ks : 1, W, nt, same ? "same" : "DIFFER", rel,
                      (unsigned long long)fnv1a(y1.data(), (size_t)nt * rows * 4));
        }
      }
    }
    rt.free(dW);
    rt.free(dA);
    rt.free(dY);
    rt.free(dZ);
    rt.free(dN);
  };

  // The six types on random blocks, matvec_test.cpp's shape: 300 rows of 2,560 values. With the preference off the two
  // names are one module, so these comparisons and the times below have nothing to compare.
  if (!pref) {
    std::printf("preference off: the names fall back to the upstream modules, nothing to compare against\n");
  } else {
    std::mt19937 block_rng(1234);
    for (const Shape &s : kShapes) {
      std::vector<uint8_t> blocks = test::random_blocks(s.type, 300 * 2560 / quant_block_values(s.type), block_rng);
      check(s.type, "random blocks", blocks.data(), 300, 2560);
    }
  }

  // The file's own rows, the first tensor of each type by name order.
  if (pref) {
    const std::string path = test::model_path();
    if (path.empty()) {
      std::printf("model not found under FLASH_MODEL_DIR: the file's rows not checked\n");
    } else {
      GgufModel model(path);
      std::set<uint32_t> types;
      for (const Shape &s : kShapes) types.insert(s.type);
      for (uint32_t type : types) {
        const GgufTensor *t = nullptr;
        for (auto &[name, ti] : model.tensors())
          if (ti.type == type && name.find("per_layer") == std::string::npos) {
            t = &ti;
            break;
          }
        if (!t) {
          std::printf("no tensor of type %s in the file\n", ggml_type_label(type));
          continue;
        }
        check(type, t->name, t->data, std::min<uint64_t>(t->shape[1], 1000), t->shape[0]);
      }
    }
  }

  if (!pref) {
    // With the preference off the model names the upstream modules: the times would compare a build it never takes.
    std::printf("mv_vec_test: %u comparisons\n", compared);
    if (failures) return 1;
    std::printf("mv_vec_test: ok\n");
    return 0;
  }

  // Cold-cache times: the copies a launch rotates through total more than the card's 16 MiB of L2, so every read comes
  // from memory and the wide loads' saving is not hidden in what the last launch left there.
  const uint32_t kWidest = 16, kIters = 64, kReps = 7;
  const uint64_t kColdBytes = 32ull << 20;
  // A generator per shape: a shape's weights and activations then do not move when another shape's case count does,
  // which keeps the baseline hashes below stable.
  double layer_old = 0, layer_new = 0;  // the shapes of one layer, the ones the early break shortens
  for (size_t i = 0; i < sizeof(kShapes) / sizeof(kShapes[0]); i++) {
    const Shape &s = kShapes[i];
    std::mt19937 perf_rng(99 + (uint32_t)i);
    std::normal_distribution<float> perf_normal(0.0f, 1.0f);
    const uint32_t bpr = s.K / quant_block_values(s.type);
    std::vector<uint8_t> blocks = test::random_blocks(s.type, (uint64_t)s.rows * bpr, perf_rng);
    std::vector<uint8_t> runs(runs_bytes(s.type, (uint64_t)s.rows * bpr));
    to_runs(s.type, {{blocks.data(), (uint64_t)bpr * quant_block_bytes(s.type), 0, s.rows, 0, bpr}}, runs.data());
    std::vector<uint8_t>().swap(blocks);
    std::vector<uint8_t> act;
    for (uint32_t tk = 0; tk < kWidest; tk++) {
      std::vector<float> x(s.K);
      for (auto &v : x) v = perf_normal(perf_rng) * (tk + 1);
      const std::vector<uint8_t> one = quantize_a8(x);
      act.insert(act.end(), one.begin(), one.end());
    }
    const uint32_t stride = (uint32_t)(s.K + s.K / 8), slot = (uint32_t)align256(runs.size());
    const uint32_t copies = (uint32_t)std::max<uint64_t>(1, (kColdBytes + slot - 1) / slot);
    auto *dWc = static_cast<uint8_t *>(rt.alloc_device(card, (size_t)copies * slot));
    auto *dA = static_cast<uint8_t *>(rt.alloc_device(card, act.size()));
    auto *dY = static_cast<float *>(rt.alloc_device(card, (size_t)kWidest * s.rows * 4));
    auto *dN = static_cast<uint32_t *>(rt.alloc_device(card, 4));
    for (uint32_t c = 0; c < copies; c++) up.copy(dWc + (size_t)c * slot, runs.data(), runs.size());
    up.copy(dA, act.data(), act.size());
    up.synchronize();

    auto bench = [&](const std::string &mod) {
      std::vector<double> t;
      for (uint32_t rep = 0; rep < kReps; rep++) {
        ze::List l(rt, card, ze::List::regular, false, false);
        for (uint32_t k = 0; k < kIters; k++) {
          const uint8_t *w = dWc + (size_t)((rep * kIters + k) % copies) * slot;
          if (s.ks)
            l.launch(lib.get(card, mod, "matvec_ks"), {w, s.rows, bpr, dA, s.K, stride, dN, dY, s.rows, grids, 4u},
                     (s.rows + 1) / 2, 1, 1, 64);
          else
            l.launch(lib.get(card, mod, "matvec"), {w, s.rows, bpr, dA, s.K, stride, dN, dY, s.rows, grids},
                     (s.rows + 4 * (16 / s.lanes) - 1) / (4 * (16 / s.lanes)), 1, 1, 64);
        }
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

    // One row runs the _maxt1_vec build, six and twelve the _vec and _t16_vec ones: the widths the model's step
    // lists take (kStepWidths).
    for (uint32_t W : {1u, 8u, 16u}) {
      const uint32_t ntok = W == 1 ? 1 : W == 8 ? 6 : 12;
      up.copy(dN, &ntok, 4);
      up.synchronize();
      const std::string o = module_of(s.type, s.lanes, W, false), n = module_of(s.type, s.lanes, W, true);
      const double old_t = bench(o), new_t = bench(n);
      const double old_b = bench(o), new_b = bench(n);
      const double a = std::min(old_t, old_b), b = std::min(new_t, new_b);
      if (W == 8 && s.rows <= 3072) layer_old += a, layer_new += b;
      // A one-row step drops the guarded MAXT=8 loop for the MAXT=1 build; the steps of several rows are what the
      // early break shortens. The head is at the card's bandwidth in both, and the break's loop costs it a little.
      const bool ok = b < a * (W == 1 ? 1.02 : 1.05);
      failures += rt.cards()[card].is_hpg() && !ok;
      std::printf("%-10s %-6s rows %6u x %4u lanes %u, %u rows, tokens %u: cold %9.3f -> %9.3f us (%.3fx, %.1f -> "
                  "%.1f GB/s) copies %u %s\n",
                  s.what, ggml_type_label(s.type), s.rows, s.K, s.lanes, W, ntok, a, b, a / b,
                  (double)runs.size() / (a * 1e3), (double)runs.size() / (b * 1e3), copies, ok ? "ok" : "SLOWER");
      if (W == 1) {
        const Baseline &want = kBaseline[i];
        std::vector<float> y(s.rows);
        up.copy(y.data(), dY, (size_t)s.rows * 4);
        up.synchronize();
        const uint64_t hash = fnv1a(y.data(), y.size() * 4);
        const uint32_t first = bits_of(y[0]), last = bits_of(y[s.rows - 1]);
        std::printf("  y %016llx %08x %08x, want %016llx %08x %08x\n", (unsigned long long)hash, first, last,
                    (unsigned long long)want.hash, want.first, want.last);
        if (rt.cards()[card].is_hpg() && (hash != want.hash || first != want.first || last != want.last)) {
          std::printf("FAIL %s %s y, want the baseline above\n", s.what, ggml_type_label(s.type));
          failures++;
        }
      }
    }
    rt.free(dWc);
    rt.free(dA);
    rt.free(dY);
    rt.free(dN);
  }
  std::printf("mv_vec layer shapes at six tokens: %9.3f -> %9.3f us (%.3fx)\n", layer_old, layer_new,
              layer_old / layer_new);
  if (rt.cards()[card].is_hpg() && layer_new >= layer_old) {
    std::printf("FAIL mv_vec: the layer's shapes at six tokens do not come out faster\n");
    failures++;
  }

  rt.free(grids);
  std::printf("mv_vec_test: %u comparisons\n", compared);
  if (failures) return 1;
  std::printf("mv_vec_test: ok\n");
  return 0;
}
