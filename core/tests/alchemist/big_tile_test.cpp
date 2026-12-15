// Level 3 (docs/TESTING.md): the Alchemist big-tile prompt products. pack_b and pack_a fill every packed group and no
// word past the buffer, gemm_big_p gives gemm_f16/gemm_bf16's bits in every output form and banded order, dequant_f16_p
// is dequant_f16's values in the packed layout, and the tile is faster than the plain product.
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
#include "models/qwen4exp/alchemist/big_tile.h"
#include "models/qwen4exp/alchemist/pref.h"
#include "quant.h"
#include "tests/test_util.h"
#include "ze/library.h"

using namespace engine;

namespace {

uint16_t to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return (uint16_t)((u + (0x7fffu + ((u >> 16) & 1))) >> 16);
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

std::string lower(std::string s) {
  for (auto &c : s) c = (char)std::tolower(c);
  return s;
}

}  // namespace

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  const uint32_t card = 0;
  ze::List L(rt, card, ze::List::immediate);
  std::mt19937 rng(7);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  int failures = 0;

  {
    bool ok = !alchemist_pref_parse(nullptr) && !alchemist_pref_parse("") && !alchemist_pref_parse("0") &&
              alchemist_pref_parse("1") && alchemist_pref_parse("yes");
    ok = ok && alchemist_pref_on() == alchemist_pref_parse(std::getenv("ALCHEMIST_PREF_ON"));
    if (!ok) {
      std::printf("FAIL alchemist_pref_on\n");
      failures++;
    }
  }

  const bool big = rt.cards()[card].is_hpg();
  if (!big) std::printf("no Alchemist big tile on this card: its kernels not run\n");

  struct BigCase {
    uint32_t mrows, ntok, N, K;
    bool bf, yhalf;
    uint32_t band;
  };
  for (BigCase s : {BigCase{32, 32, 128, 256, false, true, 0}, BigCase{40, 29, 324, 64, false, false, 0},
                    BigCase{37, 37, 513, 320, true, false, 0}, BigCase{64, 51, 320, 256, false, true, 4},
                    BigCase{100, 100, 513, 2560, false, false, 4}, BigCase{256, 137, 2560, 320, true, true, 4},
                    BigCase{4352, 4352, 512, 2560, false, false, 4}}) {
    if (!big) break;
    const uint32_t zero = 0, ks = s.K / 16, nb = (s.N + 7) / 8, nt = (s.mrows + 7) / 8, nt_act = (s.ntok + 7) / 8,
                   sent = 0xDEADBEEFu, yh = s.yhalf ? 1u : 0u;
    const uint64_t ww = (uint64_t)((s.N + 127) / 128) * 16 * ks * 64;
    const uint64_t xw = (uint64_t)((s.mrows + 127) / 128) * 16 * ks * 64;
    std::vector<uint16_t> W((size_t)s.N * s.K), X((size_t)s.mrows * s.K);
    for (size_t i = 0; i < W.size(); i++)
      W[i] = s.bf ? to_bf16(normal(rng) * 0.05f) : ggml_fp32_to_fp16(normal(rng) * 0.05f);
    for (size_t i = 0; i < X.size(); i++) X[i] = s.bf ? to_bf16(normal(rng)) : ggml_fp32_to_fp16(normal(rng));
    const uint64_t pad_w = ww + 64, pad_x = xw + 64;
    std::vector<uint32_t> seed_w(pad_w, sent), seed_x(pad_x, sent), back_w(pad_w), back_x(pad_x);
    const size_t n = (size_t)s.ntok * s.N, elem = s.yhalf ? 2 : 4, out_bytes = (size_t)s.mrows * s.N * elem;
    auto *dW = static_cast<uint16_t *>(rt.alloc_device(card, W.size() * 2));
    auto *dX = static_cast<uint16_t *>(rt.alloc_device(card, X.size() * 2));
    auto *dWp = static_cast<uint32_t *>(rt.alloc_device(card, seed_w.size() * 4));
    auto *dXp = static_cast<uint32_t *>(rt.alloc_device(card, seed_x.size() * 4));
    auto *dT = static_cast<uint32_t *>(rt.alloc_host(4));
    auto *dY1 = static_cast<uint8_t *>(rt.alloc_device(card, out_bytes));
    auto *dY2a = static_cast<uint16_t *>(rt.alloc_device(card, s.yhalf ? out_bytes : 4));
    auto *dYb = static_cast<uint8_t *>(rt.alloc_device(card, out_bytes));
    auto *dY2b = static_cast<uint16_t *>(rt.alloc_device(card, s.yhalf ? out_bytes : 4));
    auto *h1 = static_cast<uint8_t *>(rt.alloc_host(n * elem));
    auto *h2 = static_cast<uint8_t *>(rt.alloc_host(n * elem));
    *dT = s.ntok;
    uint16_t *y2a = s.yhalf ? dY2a : nullptr, *y2b = s.yhalf ? dY2b : nullptr;
    L.copy(dW, W.data(), W.size() * 2);
    L.copy(dX, X.data(), X.size() * 2);
    L.copy(dWp, seed_w.data(), seed_w.size() * 4);
    L.copy(dXp, seed_x.data(), seed_x.size() * 4);
    L.launch(lib.get(card, "pack", "pack_b"), {dW, s.N, s.K, ks, dWp}, (ks + 7) / 8, nb, 1, 64, 1, 1);
    L.launch(lib.get(card, "pack", "pack_a"), {dX, s.mrows, s.K, s.K, ks, dT, dXp}, (ks + 7) / 8, nt, 1, 64, 1, 1);
    L.synchronize();
    L.copy(back_w.data(), dWp, back_w.size() * 4);
    L.copy(back_x.data(), dXp, back_x.size() * 4);
    L.synchronize();
    bool full = true, tail = true, full_x = true, tail_x = true;
    for (uint64_t i = 0; i < (uint64_t)nb * ks * 64; i++) full = full && back_w[i] != sent;
    for (uint64_t i = (uint64_t)nb * ks * 64; i < seed_w.size(); i++) tail = tail && back_w[i] == sent;
    for (uint64_t i = 0; i < (uint64_t)nt_act * ks * 64; i++) full_x = full_x && back_x[i] != sent;
    for (uint64_t i = (uint64_t)nt_act * ks * 64; i < seed_x.size(); i++) tail_x = tail_x && back_x[i] == sent;
    failures += !full;
    failures += !tail;
    failures += !full_x;
    failures += !tail_x;
    if (!full) std::printf("FAIL pack_b T %u/%u N %u K %u: a group left unwritten\n", s.ntok, s.mrows, s.N, s.K);
    if (!tail) std::printf("FAIL pack_b T %u/%u N %u K %u: wrote past the buffer\n", s.ntok, s.mrows, s.N, s.K);
    if (!full_x) std::printf("FAIL pack_a T %u/%u N %u K %u: an active group left unwritten\n", s.ntok, s.mrows, s.N,
                             s.K);
    if (!tail_x) std::printf("FAIL pack_a T %u/%u N %u K %u: wrote past active rows\n", s.ntok, s.mrows, s.N, s.K);
    L.launch(lib.get(card, s.bf ? "gemm_bf16" : "gemm_f16", "gemm"),
             {dW, s.N, s.K, s.K, dX, s.K, dT, (void *)dY1, s.N, yh, zero, 1.0f, y2a, zero, zero,
              y2a ? s.mrows : zero}, (s.N + 127) / 128,
             (s.mrows + 63) / 64, 1, 64);
    L.launch(lib.get(card, s.bf ? "gemm_big_bf16" : "gemm_big", "gemm_big_p"),
             {dWp, dXp, s.N, s.K, dT, (void *)dYb, s.N, yh, zero, 1.0f, (s.N + 127) / 128, y2b, s.mrows, s.band},
             ((s.N + 127) / 128) * ((s.mrows + 127) / 128), 1, 1, 32, 4, 1);
    L.synchronize();
    L.copy(h1, dY1, n * elem);
    L.copy(h2, dYb, n * elem);
    L.synchronize();
    bool same = std::memcmp(h1, h2, n * elem) == 0;
    failures += !same;
    std::printf("gemm_big_p %s %s band %u T %4u/%4u N %4u K %5u: %s\n", s.bf ? "bf16" : "fp16",
                s.yhalf ? "f16" : "f32", s.band, s.ntok, s.mrows, s.N, s.K,
                same ? "same bits as gemm" : "FAIL, not gemm's bits");
    if (s.yhalf) {
      L.copy(h1, dY2a, n * 2);
      L.copy(h2, dY2b, n * 2);
      L.synchronize();
      bool same2 = std::memcmp(h1, h2, n * 2) == 0;
      failures += !same2;
      std::printf("gemm_big_p %s T %4u/%4u N %4u K %5u: Y2 %s\n", s.bf ? "bf16" : "fp16", s.ntok, s.mrows, s.N, s.K,
                  same2 ? "same bits as gemm" : "FAIL, not gemm's bits");
    }
    for (void *p : {static_cast<void *>(dW), static_cast<void *>(dX), static_cast<void *>(dWp),
                    static_cast<void *>(dXp), static_cast<void *>(dT), static_cast<void *>(dY1),
                    static_cast<void *>(dY2a), static_cast<void *>(dYb), static_cast<void *>(dY2b),
                    static_cast<void *>(h1), static_cast<void *>(h2)})
      rt.free(p);
  }

  if (big) {
    struct HcCase {
      uint32_t mrows, ntok, ldy;
    };
    for (HcCase s : {HcCase{4352, 4352, 324}, HcCase{4096, 2855, 324}, HcCase{4352, 3000, 324},
                     HcCase{4352, 2000, 324}, HcCase{4352, 4352, 336}}) {
      const uint32_t N = 324, K = 10240, ks = K / 16, nblk = (N + 127) / 128;
      const uint64_t xcap = (uint64_t)((s.mrows + 127) / 128 * 16) * 384 * 64;
      const uint32_t band = (uint32_t)(xcap / ((uint64_t)ks * 64 * 16)) * 128;
      const uint32_t n_act = s.ntok < s.mrows ? s.ntok : s.mrows;
      std::vector<uint16_t> W((size_t)N * K), X((size_t)s.mrows * K);
      for (size_t i = 0; i < W.size(); i++) W[i] = to_bf16(normal(rng) * 0.05f);
      for (size_t i = 0; i < X.size(); i++) X[i] = to_bf16(normal(rng));
      auto *dW = static_cast<uint16_t *>(rt.alloc_device(card, W.size() * 2));
      auto *dX = static_cast<uint16_t *>(rt.alloc_device(card, X.size() * 2));
      auto *dWp =
          static_cast<uint32_t *>(rt.alloc_device(card, (uint64_t)((N + 127) / 128) * 16 * ks * 64 * 4 + 4096));
      auto *dXp = static_cast<uint32_t *>(
          rt.alloc_device(card, (uint64_t)((s.mrows + 127) / 128) * 16 * ks * 64 * 4 + 4096));
      auto *dT = static_cast<uint32_t *>(rt.alloc_host(4));
      *dT = s.ntok;
      auto *dY1 = static_cast<float *>(rt.alloc_device(card, (size_t)s.mrows * s.ldy * 4));
      auto *dYb = static_cast<float *>(rt.alloc_device(card, (size_t)s.mrows * s.ldy * 4));
      auto *h1 = static_cast<float *>(rt.alloc_host((size_t)n_act * s.ldy * 4));
      auto *h2 = static_cast<float *>(rt.alloc_host((size_t)n_act * s.ldy * 4));
      L.copy(dW, W.data(), W.size() * 2);
      L.copy(dX, X.data(), X.size() * 2);
      L.launch(lib.get(card, "gemm_bf16_t4n2s11", "gemm"),
               {dW, N, K, K, dX, K, dT, dY1, s.ldy, 0u, 0u, 1.0f, static_cast<float *>(nullptr), 0u, 0u, 0u},
               (N + 16 * 2 * 11 - 1) / (16 * 2 * 11), (s.mrows + 31) / 32, 1, 16 * 11);
      L.launch(lib.get(card, "pack", "pack_b"), {dW, N, K, ks, dWp}, (ks + 7) / 8, (N + 7) / 8, 1, 64);
      for (uint32_t off = 0; off < s.mrows; off += band) {
        const uint32_t n = s.mrows - off < band ? s.mrows - off : band;
        L.launch(lib.get(card, "pack", "pack_a"), {dX + (size_t)off * K, n, K, K, ks, dT, dXp}, (ks + 7) / 8,
                 (n + 7) / 8, 1, 64);
        L.launch(lib.get(card, "gemm_big_bf16", "gemm_big_p"),
                 {dWp, dXp, N, K, dT, dYb + (size_t)off * s.ldy, s.ldy, 0u, 0u, 1.0f, nblk,
                  static_cast<uint16_t *>(nullptr), n, 0u},
                 nblk * ((n + 127) / 128), 1, 1, 32, 4, 1);
      }
      L.synchronize();
      L.copy(h1, dY1, (size_t)n_act * s.ldy * 4);
      L.copy(h2, dYb, (size_t)n_act * s.ldy * 4);
      L.synchronize();
      bool same = true;
      for (uint32_t r = 0; r < n_act; r++)
        same = same && std::memcmp(h1 + (size_t)r * s.ldy, h2 + (size_t)r * s.ldy, N * 4) == 0;
      failures += !same;
      std::printf("gemm_big_p bf16 banded hc_down T %u/%u N %u ldy %u K %u band %u: %s\n", s.ntok, s.mrows, N, s.ldy, K,
                  band, same ? "same bits as gemm_bf16_t4n2s11" : "FAIL, not its bits");
      rt.free(dW);
      rt.free(dX);
      rt.free(dWp);
      rt.free(dXp);
      rt.free(dT);
      rt.free(dY1);
      rt.free(dYb);
      rt.free(h1);
      rt.free(h2);
    }
  }

  if (big) {
    auto *grids = static_cast<uint8_t *>(rt.alloc_device(card, QGRID_BYTES));
    L.copy(grids, codebooks().data(), QGRID_BYTES);
    L.synchronize();
    const uint32_t rows = 300, K = 2560, units = K / 32, ksteps = K / 16, sent = 0xDEADBEEFu;
    for (uint32_t type : test::quant_types()) {
      const uint32_t bpr = K / quant_block_values(type);
      std::vector<uint8_t> blocks = test::random_blocks(type, rows * bpr, rng);
      std::vector<uint8_t> runs(runs_bytes(type, (uint64_t)rows * bpr));
      to_runs(type, {{blocks.data(), (uint64_t)bpr * quant_block_bytes(type), 0, rows, 0, bpr}}, runs.data());
      const uint64_t words = (uint64_t)((rows + 127) / 128) * 16 * ksteps * 64;
      const uint64_t written = (uint64_t)((rows + 7) / 8) * ksteps * 64;
      std::vector<uint32_t> seed(words + 64, sent), back(seed.size());
      auto *dW = static_cast<uint8_t *>(rt.alloc_device(card, runs.size()));
      auto *dRef = static_cast<uint16_t *>(rt.alloc_host((size_t)rows * K * 2));
      auto *dP = static_cast<uint32_t *>(rt.alloc_device(card, seed.size() * 4));
      L.copy(dW, runs.data(), runs.size());
      L.copy(dP, seed.data(), seed.size() * 4);
      L.launch(lib.get(card, lower(std::string("qgemm_") + ggml_type_label(type)), "dequant_f16"),
               {dW, rows, bpr, 0u, units, dRef, K, grids}, (rows * units + 63) / 64, 1, 1, 64);
      L.launch(lib.get(card, alchemist::qgemm_pack_module(lower(std::string("qgemm_") + ggml_type_label(type))),
                       "dequant_f16_p"),
               {dW, rows, bpr, 0u, units, dP, ksteps, grids}, (units + 7) / 8, (rows + 7) / 8, 1, 64, 1, 1);
      L.synchronize();
      L.copy(back.data(), dP, back.size() * 4);
      L.synchronize();
      bool same = true, full = true, tail = true;
      for (uint32_t r = 0; r < rows; r++)
        for (uint32_t k = 0; k < K; k++)
          same = same && ((back[((size_t)(r / 8) * ksteps + k / 16) * 64 + ((k % 16) / 2) * 8 + (r % 8)] >>
                           (16 * (k % 2))) &
                           0xffff) == dRef[(size_t)r * K + k];
      for (uint64_t i = 0; i < written; i++) full = full && back[i] != sent;
      for (uint64_t i = written; i < seed.size(); i++) tail = tail && back[i] == sent;
      failures += !same;
      failures += !full;
      failures += !tail;
      std::printf("dequant_f16_p %-6s: %s, %s, %s\n", ggml_type_label(type), same ? "dequant_f16's values" : "FAIL",
                  full ? "every group" : "FAIL, a group left unwritten", tail ? "inside" : "FAIL, past the buffer");
      rt.free(dW);
      rt.free(dRef);
      rt.free(dP);
    }
    std::mt19937 check_rng(99);
    for (uint32_t type : {QT_Q4_K, QT_Q5_K}) {
      const uint32_t rows = 300, K = 2560, bpr = K / quant_block_values(type);
      std::vector<uint8_t> blocks = test::random_blocks(type, rows * bpr, check_rng);
      std::vector<uint8_t> runs(runs_bytes(type, (uint64_t)rows * bpr));
      to_runs(type, {{blocks.data(), (uint64_t)bpr * quant_block_bytes(type), 0, rows, 0, bpr}}, runs.data());
      auto *dW = static_cast<uint8_t *>(rt.alloc_device(card, runs.size()));
      L.copy(dW, runs.data(), runs.size());
      L.synchronize();
      const bool same = alchemist::big_dequant_matches(rt, lib, card, type, dW, rows, K, bpr, grids);
      std::printf("big_dequant_matches %-6s: %s\n", ggml_type_label(type), same ? "dequant_f16's values" : "FAIL");
      failures += !same;
      rt.free(dW);
    }
    rt.free(grids);
  }

  if (big) {
    struct Perf {
      uint32_t T, N, K;
      bool bf;
    };
    for (Perf s : {Perf{512, 2560, 2560, false}, Perf{1024, 2560, 2560, false}, Perf{4352, 2560, 2560, false},
                   Perf{1024, 2560, 2560, true}, Perf{4352, 10240, 2560, true}}) {
      const uint32_t ks = s.K / 16, nblk = (s.N + 127) / 128, mblk = (s.T + 127) / 128;
      const uint64_t ww = (uint64_t)nblk * 16 * ks * 64, xw = (uint64_t)mblk * 16 * ks * 64;
      std::vector<uint16_t> W((size_t)s.N * s.K), X((size_t)s.T * s.K);
      for (size_t i = 0; i < W.size(); i++) W[i] = s.bf ? to_bf16(normal(rng) * 0.05f) : ggml_fp32_to_fp16(normal(rng) * 0.05f);
      for (size_t i = 0; i < X.size(); i++) X[i] = s.bf ? to_bf16(normal(rng)) : ggml_fp32_to_fp16(normal(rng));
      const size_t n = (size_t)s.T * s.N;
      auto *dW = static_cast<uint16_t *>(rt.alloc_device(card, W.size() * 2));
      auto *dX = static_cast<uint16_t *>(rt.alloc_device(card, X.size() * 2));
      auto *dWp = static_cast<uint32_t *>(rt.alloc_device(card, ww * 4 + (64u << 10)));
      auto *dXp = static_cast<uint32_t *>(rt.alloc_device(card, xw * 4 + (64u << 10)));
      auto *dT = static_cast<uint32_t *>(rt.alloc_host(4));
      auto *dYp = static_cast<float *>(rt.alloc_device(card, n * 4));
      auto *dYb = static_cast<float *>(rt.alloc_device(card, n * 4));
      auto *h = static_cast<float *>(rt.alloc_host(n * 4));
      auto *h2 = static_cast<float *>(rt.alloc_host(n * 4));
      *dT = s.T;
      L.copy(dW, W.data(), W.size() * 2);
      L.copy(dX, X.data(), X.size() * 2);
      L.synchronize();
      const uint32_t band = (uint64_t)s.N * s.K * 2 > (12u << 20) ? 4 : 0;
      const uint32_t pband = (uint64_t)s.N * s.K * 2 > (18u << 20) ? 4 : 0;
      auto plain = [&](ze::List &list) {
        list.launch(lib.get(card, s.bf ? "gemm_bf16" : "gemm_f16", "gemm"),
                    {dW, s.N, s.K, s.K, dX, s.K, dT, (void *)dYp, s.N, 0u, 0u, 1.0f, (void *)nullptr, pband, 0u, 0u},
                    (s.N + 127) / 128, (s.T + 63) / 64, 1, 64);
      };
      auto tile = [&](ze::List &list) {
        list.launch(lib.get(card, "pack", "pack_b"), {dW, s.N, s.K, ks, dWp}, (ks + 7) / 8, (s.N + 7) / 8, 1, 64, 1, 1);
        list.launch(lib.get(card, "pack", "pack_a"), {dX, s.T, s.K, s.K, ks, dT, dXp}, (ks + 7) / 8, (s.T + 7) / 8, 1,
                    64, 1, 1);
        list.launch(lib.get(card, s.bf ? "gemm_big_bf16" : "gemm_big", "gemm_big_p"),
                    {dWp, dXp, s.N, s.K, dT, (void *)dYb, s.N, 0u, 0u, 1.0f, nblk, (void *)nullptr, s.T, band},
                    nblk * mblk, 1, 1, 32, 4, 1);
      };
      plain(L);
      tile(L);
      L.synchronize();
      L.copy(h, dYb, n * 4);
      L.copy(h2, dYp, n * 4);
      L.synchronize();
      const bool same = std::memcmp(h, h2, n * 4) == 0;
      failures += !same;
      const uint64_t hash = fnv1a(h, n * 4);
      auto time_it = [&](auto &fn) {
        const uint32_t iters = 20, reps = 3;
        double best = 1e30;
        for (uint32_t r = 0; r < reps; r++) {
          ze::List list(rt, card, ze::List::regular, false, false);
          for (uint32_t i = 0; i < iters; i++) fn(list);
          list.close();
          auto t0 = std::chrono::steady_clock::now();
          list.execute();
          list.synchronize();
          auto t1 = std::chrono::steady_clock::now();
          best = std::min(best, std::chrono::duration<double, std::micro>(t1 - t0).count() / iters);
        }
        return best;
      };
      const double p = time_it(plain), b = time_it(tile);
      std::printf("big tile perf %s T %4u N %4u K %5u: plain %.1f us, tile %.1f us, %.2fx, %s, hash %016llx\n",
                  s.bf ? "bf16" : "fp16", s.T, s.N, s.K, p, b, p / b, same ? "same bits" : "FAIL, not plain's bits",
                  (unsigned long long)hash);
      failures += !(b < p);
      failures += !(p >= 1.5 * b);
      if (!(b < p)) std::printf("FAIL big tile %s T %u: %.1f us not faster than %.1f us\n", s.bf ? "bf16" : "fp16",
                                s.T, b, p);
      if (!(p >= 1.5 * b))
        std::printf("FAIL big tile %s T %u: %.2fx, under the measured 1.5x\n", s.bf ? "bf16" : "fp16", s.T, p / b);
      if (!s.bf && s.T == 1024) {
        const uint64_t want = 0xae97365a98d65d1dull;
        if (want && hash != want) {
          std::printf("FAIL big tile T 1024 hash %016llx, want %016llx\n", (unsigned long long)hash,
                      (unsigned long long)want);
          failures++;
        }
      }
      rt.free(dW);
      rt.free(dX);
      rt.free(dWp);
      rt.free(dXp);
      rt.free(dT);
      rt.free(dYp);
      rt.free(dYb);
      rt.free(h);
      rt.free(h2);
    }
  }

  if (failures) return 1;
  std::printf("big_tile_test: ok\n");
  return 0;
}
