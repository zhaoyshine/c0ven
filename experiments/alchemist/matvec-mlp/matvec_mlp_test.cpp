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

uint16_t rd16(const uint8_t *p) {
  uint16_t v;
  std::memcpy(&v, p, 2);
  return v;
}

uint32_t soa_rb(uint32_t type) {
  switch (type) {
    case QT_Q4_K: return 20;
    case QT_Q5_K: return 24;
    case QT_Q6_K: return 36;
    case QT_IQ4_XS: return 20;
    case QT_IQ4_NL: return 16;
    default: return 32;
  }
}

uint32_t soa_meta(uint32_t type) { return type == QT_Q4_K || type == QT_Q5_K ? 4 : 2; }

void to_soa(uint32_t type, const uint8_t *blocks, uint32_t rows, uint32_t bpr, std::vector<uint8_t> &out) {
  const uint32_t qk = quant_block_values(type), bb = quant_block_bytes(type), upb = qk / 32;
  const uint32_t units = bpr * upb, rb = soa_rb(type), mb = soa_meta(type);
  out.assign((size_t)rows * units * rb + (size_t)rows * bpr * mb, 0);
  uint8_t *meta_base = out.data() + (size_t)rows * units * rb;
  for (uint32_t r = 0; r < rows; r++)
    for (uint32_t u = 0; u < units; u++) {
      const uint32_t k = r * bpr + u / upb, s = u % upb;
      const uint8_t *b = blocks + (size_t)k * bb;
      uint8_t *rec = out.data() + ((size_t)r * units + u) * rb;
      if (type == QT_Q4_K || type == QT_Q5_K) {
        const uint32_t sh = 4 * (s & 1);
        const uint8_t *qs = b + (type == QT_Q4_K ? 16 : 48) + 32 * (s / 2);
        for (uint32_t j = 0; j < 16; j++)
          rec[j] = (uint8_t)(((qs[2 * j] >> sh) & 15) | (((qs[2 * j + 1] >> sh) & 15) << 4));
        if (type == QT_Q5_K) {
          const uint8_t *qh = b + 16;
          uint32_t mask = 0;
          for (uint32_t j = 0; j < 32; j++) mask |= (uint32_t)((qh[j] >> s) & 1u) << j;
          std::memcpy(rec + 16, &mask, 4);
        }
        const uint8_t *sc = b + 4;
        uint32_t scale, minv;
        if (s < 4) {
          scale = sc[s] & 63;
          minv = sc[s + 4] & 63;
        } else {
          scale = (sc[s + 4] & 15) | ((sc[s - 4] >> 6) << 4);
          minv = (sc[s + 4] >> 4) | ((sc[s] >> 6) << 4);
        }
        rec[type == QT_Q4_K ? 16 : 20] = (uint8_t)scale;
        rec[type == QT_Q4_K ? 17 : 21] = (uint8_t)minv;
      } else if (type == QT_Q6_K) {
        const uint32_t h = s / 4, q4 = s % 4;
        const uint8_t *ql = b + 64 * h + 32 * (q4 & 1);
        const uint8_t *qh = b + 128 + 32 * h;
        const uint32_t lsh = 4 * (q4 >> 1), hsh = 2 * q4;
        for (uint32_t j = 0; j < 32; j++)
          rec[j] = (uint8_t)(((ql[j] >> lsh) & 15) | (((qh[j] >> hsh) & 3) << 4));
        rec[32] = b[192 + 2 * s];
        rec[33] = b[192 + 2 * s + 1];
      } else if (type == QT_IQ4_XS) {
        std::memcpy(rec, b + 8 + 16 * s, 16);
        const uint32_t sl = (b[4 + s / 2] >> (4 * (s & 1))) & 15;
        const uint32_t sh = (rd16(b + 2) >> (2 * s)) & 3;
        rec[16] = (uint8_t)(sl | (sh << 4));
      } else if (type == QT_IQ4_NL) {
        std::memcpy(rec, b + 2, 16);
      } else {
        std::memcpy(rec, b + 2, 32);
      }
      uint8_t *m = meta_base + (size_t)(r * bpr + u / upb) * mb;
      if (type == QT_Q4_K || type == QT_Q5_K)
        std::memcpy(m, b, 4);
      else if (type == QT_Q6_K)
        std::memcpy(m, b + 208, 2);
      else
        std::memcpy(m, b, 2);
    }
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
      std::printf("    first diff y[%zu]: prod %08x %.9g, var %08x %.9g\n", i, bits_of(a[i]), a[i], bits_of(b[i]),
                  b[i]);
      shown++;
    }
  }
  return false;
}

enum CmdKind { kMatvec = 0, kKs = 1, kGu = 2 };

struct Cmd {
  ze_kernel_handle_t k = nullptr;
  int kind = kMatvec;
  const uint8_t *w = nullptr, *w2 = nullptr, *act = nullptr, *grids = nullptr;
  const uint32_t *ntok = nullptr;
  float *y = nullptr, *y2 = nullptr;
  uint32_t rows = 0, bpr = 0, K = 0, stride = 0, ks = 4, gx = 0, lx = 64, ystride = 0;
};

void issue(const Cmd &c, ze::List &l) {
  if (c.kind == kMatvec)
    l.launch(c.k, {c.w, c.rows, c.bpr, c.act, c.K, c.stride, c.ntok, c.y, c.ystride, c.grids}, c.gx, 1, 1, c.lx);
  else if (c.kind == kKs)
    l.launch(c.k, {c.w, c.rows, c.bpr, c.act, c.K, c.stride, c.ntok, c.y, c.ystride, c.grids, c.ks}, c.gx, 1, 1,
             c.lx);
  else
    l.launch(c.k, {c.w, c.w2, c.rows, c.bpr, c.act, c.K, c.stride, c.ntok, c.y, c.y2, c.ystride, c.grids, c.ks}, c.gx,
             1, 1, c.lx);
}

double bench(ze::Runtime &rt, uint32_t card, const std::vector<Cmd> &cmds, uint32_t iters) {
  std::vector<double> t;
  for (uint32_t rep = 0; rep < 7; rep++) {
    ze::List l(rt, card, ze::List::immediate);
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < iters; i++)
      for (const Cmd &c : cmds) issue(c, l);
    l.synchronize();
    const auto t1 = std::chrono::steady_clock::now();
    t.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / iters);
  }
  std::sort(t.begin(), t.end());
  return t[t.size() / 2];
}

struct Case {
  const char *what;
  uint32_t type, rows, K, lanes;
  bool ks, gu;
};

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

  const Case cases[] = {
      {"gate/up", QT_Q4_K, 320, 2560, 8, true, true},
      {"gate/up", QT_Q5_K, 320, 2560, 8, true, true},
      {"gate/up", QT_Q6_K, 320, 2560, 8, true, true},
      {"gate/up", QT_IQ4_XS, 320, 2560, 8, true, true},
      {"down", QT_IQ4_NL, 2560, 320, 4, false, false},
      {"down", QT_Q8_0, 2560, 320, 4, false, false},
      {"gate/up", QT_Q4_K, 1280, 2560, 8, false, false},
      {"gate/up", QT_Q4_K, 2560, 2560, 8, false, false},
      {"gate/up", QT_Q4_K, 3072, 2560, 8, false, false},
      {"gate/up", QT_Q4_K, 5120, 2560, 8, false, false},
      {"gate/up", QT_Q4_K, 6144, 2560, 8, false, false},
      {"gate/up", QT_Q6_K, 1280, 2560, 8, false, false},
      {"gate/up", QT_Q6_K, 2560, 2560, 8, false, false},
      {"gate/up", QT_Q6_K, 3072, 2560, 8, false, false},
      {"gate/up", QT_Q6_K, 5120, 2560, 8, false, false},
      {"gate/up", QT_Q6_K, 6144, 2560, 8, false, false},
      {"gate/up", QT_IQ4_XS, 1280, 2560, 8, false, false},
      {"gate/up", QT_IQ4_XS, 2560, 2560, 8, false, false},
      {"gate/up", QT_IQ4_XS, 3072, 2560, 8, false, false},
      {"gate/up", QT_IQ4_XS, 5120, 2560, 8, false, false},
      {"gate/up", QT_IQ4_XS, 6144, 2560, 8, false, false},
      {"head", QT_Q6_K, 124160, 2560, 8, false, false},
  };

  try {
    for (const Case &c : cases) {
      const uint32_t bpr = c.K / quant_block_values(c.type);
      const uint64_t nblocks = (uint64_t)c.rows * bpr;
      const uint32_t rps = 16 / c.lanes, rpw = 4 * rps;
      const uint32_t grid_ks = (c.rows + rps - 1) / rps;
      const uint32_t grid_mv = (c.rows + rpw - 1) / rpw;
      const uint32_t iters = c.rows >= 100000 ? 8 : 32;

      std::vector<uint8_t> blocks = test::random_blocks(c.type, nblocks, rng);
      std::vector<uint8_t> runs(runs_bytes(c.type, nblocks));
      to_runs(c.type, {{blocks.data(), (uint64_t)bpr * quant_block_bytes(c.type), 0, c.rows, 0, bpr}}, runs.data());
      std::vector<uint8_t> soa;
      to_soa(c.type, blocks.data(), c.rows, bpr, soa);

      std::vector<uint8_t> blocks2, runs2;
      if (c.gu) {
        blocks2 = test::random_blocks(c.type, nblocks, rng);
        runs2.resize(runs_bytes(c.type, nblocks));
        to_runs(c.type, {{blocks2.data(), (uint64_t)bpr * quant_block_bytes(c.type), 0, c.rows, 0, bpr}},
                runs2.data());
      }

      std::vector<std::vector<uint8_t>> a8(8);
      std::vector<uint8_t> act;
      for (uint32_t tk = 0; tk < 8; tk++) {
        std::vector<float> x(c.K);
        for (auto &v : x) v = normal(rng) * (float)(tk + 1);
        a8[tk] = quantize_a8(x);
        act.insert(act.end(), a8[tk].begin(), a8[tk].end());
      }
      const uint32_t stride = (uint32_t)a8[0].size();
      const uint64_t ymax = (uint64_t)c.rows * 8 * 4;

      auto *dW = static_cast<uint8_t *>(rt.alloc_device(card, runs.size()));
      auto *dWo = static_cast<uint8_t *>(rt.alloc_device(card, soa.size()));
      auto *dA = static_cast<uint8_t *>(rt.alloc_device(card, act.size()));
      auto *dN = static_cast<uint32_t *>(rt.alloc_host(4));
      auto *dYref = static_cast<float *>(rt.alloc_device(card, ymax));
      auto *dYvar = static_cast<float *>(rt.alloc_device(card, ymax));
      uint8_t *dW2 = nullptr;
      float *dY2ref = nullptr, *dY2var = nullptr;
      if (c.gu) {
        dW2 = static_cast<uint8_t *>(rt.alloc_device(card, runs2.size()));
        dY2ref = static_cast<float *>(rt.alloc_device(card, ymax));
        dY2var = static_cast<float *>(rt.alloc_device(card, ymax));
      }
      up.copy(dW, runs.data(), runs.size());
      up.copy(dWo, soa.data(), soa.size());
      up.copy(dA, act.data(), act.size());
      if (c.gu) up.copy(dW2, runs2.data(), runs2.size());
      up.synchronize();

      const std::string ty = lower(ggml_type_label(c.type));
      const std::string base = "matvec_" + ty + "_l" + std::to_string(c.lanes);
      ze_kernel_handle_t k_ref = lib.get(card, base, c.ks ? "matvec_ks" : "matvec");
      ze_kernel_handle_t k_v1 = lib.get(card, base + "_v1", c.ks ? "matvec_ks" : "matvec");
      ze_kernel_handle_t k_v2 = lib.get(card, base + "_v2", c.ks ? "matvec_ks" : "matvec");
      ze_kernel_handle_t k_v3 = lib.get(card, base + "_v3", c.ks ? "matvec_ks" : "matvec");
      ze_kernel_handle_t k_v5 = lib.get(card, base + "_v5", c.ks ? "matvec_ks_soa" : "matvec_soa");
      ze_kernel_handle_t k_gu = c.gu ? lib.get(card, base + "_gu", "matvec_gu_ks") : nullptr;
      ze_kernel_handle_t k_wg2 = nullptr, k_wg8 = nullptr, k_x2 = nullptr, k_half = nullptr;
      if (!c.ks) {
        k_wg2 = lib.get(card, base + "_wg2", "matvec");
        k_wg8 = lib.get(card, base + "_wg8", "matvec");
        k_x2 = lib.get(card, base + "_x2", "matvec");
        k_half = lib.get(card, base + "_half", "matvec");
      }
      const std::string h1mod = c.ks ? base : "matvec_" + ty + "_l16";
      ze_kernel_handle_t k_h1 = lib.get(card, h1mod, c.ks ? "matvec_ks" : "matvec");

      auto cmd = [&](ze_kernel_handle_t k, int kind, const uint8_t *w, const uint8_t *w2, float *y, float *y2,
                     uint32_t gx, uint32_t lx, uint32_t ks) {
        Cmd x;
        x.k = k;
        x.kind = kind;
        x.w = w;
        x.w2 = w2;
        x.act = dA;
        x.grids = grids;
        x.ntok = dN;
        x.y = y;
        x.y2 = y2;
        x.rows = c.rows;
        x.bpr = bpr;
        x.K = c.K;
        x.stride = stride;
        x.ks = ks;
        x.gx = gx;
        x.lx = lx;
        x.ystride = c.rows;
        return x;
      };

      const Cmd ref = cmd(k_ref, c.ks ? kKs : kMatvec, dW, nullptr, dYref, nullptr, c.ks ? grid_ks : grid_mv, 64, 4);
      const Cmd ref_gate = c.gu ? cmd(k_ref, kKs, dW, nullptr, dYref, nullptr, grid_ks, 64, 4) : Cmd{};
      const Cmd ref_up = c.gu ? cmd(k_ref, kKs, dW2, nullptr, dY2ref, nullptr, grid_ks, 64, 4) : Cmd{};

      for (uint32_t ntok : {1u, 8u}) {
        *dN = ntok;
        const size_t yn = (size_t)c.rows * ntok;
        std::vector<float> h_ref(yn), h_var(yn), h_ref2(yn), h_var2(yn);

        issue(ref, up);
        up.synchronize();
        up.copy(h_ref.data(), dYref, yn * 4);
        up.synchronize();
        const double ref1_us = bench(rt, card, {ref}, iters);
        double ref2_us = ref1_us;
        if (c.gu) {
          issue(ref_gate, up);
          issue(ref_up, up);
          up.synchronize();
          up.copy(h_ref.data(), dYref, yn * 4);
          up.copy(h_ref2.data(), dY2ref, yn * 4);
          up.synchronize();
          ref2_us = bench(rt, card, {ref_gate, ref_up}, iters);
        }

        std::printf("%-8s %-6s rows %6u x %4u lanes %u %-9s ntok %u, ref %.3f us%s\n", c.what, ggml_type_label(c.type),
                    c.rows, c.K, c.lanes, c.ks ? "matvec_ks" : "matvec", ntok, c.gu ? ref2_us : ref1_us,
                    c.gu ? " (two launches)" : "");

        auto result = [&](const char *name, const Cmd &v, double ref_us, bool h1) {
          issue(v, up);
          up.synchronize();
          up.copy(h_var.data(), v.y, yn * 4);
          up.synchronize();
          uint32_t max_ulp = 0, ndiff = 0;
          bool same = same_bits(h_ref.data(), h_var.data(), yn, max_ulp, ndiff);
          if (v.kind == kGu) {
            up.copy(h_var2.data(), v.y2, yn * 4);
            up.synchronize();
            uint32_t mu2 = 0, nd2 = 0;
            same = same_bits(h_ref2.data(), h_var2.data(), yn, mu2, nd2) && same;
            max_ulp = std::max(max_ulp, mu2);
            ndiff += nd2;
          }
          const double us = bench(rt, card, {v}, iters);
          const char *bits = h1 ? (same ? "same (H1)" : "DIFFER (H1)") : (same ? "same" : "DIFFER");
          std::printf("  %-8s %-12s %8.3f us  ref %8.3f us  %5.2fx  maxulp %u  diffs %u\n", name, bits, us, ref_us,
                      ref_us / us, max_ulp, ndiff);
          if (!h1 && !same) failures++;
        };

        result("V1 pf1", cmd(k_v1, c.ks ? kKs : kMatvec, dW, nullptr, dYvar, nullptr, c.ks ? grid_ks : grid_mv, 64, 4),
               ref1_us, false);
        result("V2 pf2", cmd(k_v2, c.ks ? kKs : kMatvec, dW, nullptr, dYvar, nullptr, c.ks ? grid_ks : grid_mv, 64, 4),
               ref1_us, false);
        result("V3 unroll", cmd(k_v3, c.ks ? kKs : kMatvec, dW, nullptr, dYvar, nullptr, c.ks ? grid_ks : grid_mv, 64, 4),
               ref1_us, false);
        result("V5 soa", cmd(k_v5, c.ks ? kKs : kMatvec, dWo, nullptr, dYvar, nullptr, c.ks ? grid_ks : grid_mv, 64, 4),
               ref1_us, false);
        if (!c.ks) {
          const uint32_t g_wg2 = (c.rows + 2 * rps - 1) / (2 * rps);
          const uint32_t g_wg8 = (c.rows + 8 * rps - 1) / (8 * rps);
          const uint32_t g_x2 = (c.rows + 8 * rps - 1) / (8 * rps);
          const uint32_t g_half = (c.rows + 2 * rps - 1) / (2 * rps);
          result("V4 wg2/l32", cmd(k_wg2, kMatvec, dW, nullptr, dYvar, nullptr, g_wg2, 32, 4), ref1_us, false);
          result("V4 wg8/l128", cmd(k_wg8, kMatvec, dW, nullptr, dYvar, nullptr, g_wg8, 128, 4), ref1_us, false);
          result("V4 rows x2", cmd(k_x2, kMatvec, dW, nullptr, dYvar, nullptr, g_x2, 64, 4), ref1_us, false);
          result("V4 rows x0.5", cmd(k_half, kMatvec, dW, nullptr, dYvar, nullptr, g_half, 64, 4), ref1_us, false);
        }
        if (c.gu) {
          const Cmd v6 = cmd(k_gu, kGu, dW, dW2, dYvar, dY2var, grid_ks, 64, 4);
          result("V6 gu fused", v6, ref2_us, false);
        }
        {
          const Cmd h1 = c.ks ? cmd(k_h1, kKs, dW, nullptr, dYvar, nullptr, grid_ks, 128, 8)
                              : cmd(k_h1, kMatvec, dW, nullptr, dYvar, nullptr, (c.rows + 3) / 4, 64, 4);
          result("H1", h1, ref1_us, true);
        }
      }

      rt.free(dW);
      rt.free(dWo);
      rt.free(dA);
      rt.free(dYref);
      rt.free(dYvar);
      rt.free(dN);
      if (dW2) rt.free(dW2);
      if (dY2ref) rt.free(dY2ref);
      if (dY2var) rt.free(dY2var);
    }
  } catch (const std::exception &e) {
    std::printf("FAIL: %s\n", e.what());
    return 1;
  }

  rt.free(grids);
  if (failures) return 1;
  std::printf("matvec_mlp_test: ok\n");
  return 0;
}
