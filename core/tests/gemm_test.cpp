// Level 2 and 3 (docs/TESTING.md): the XMX products of kernels/gemm.cl, fp16 and bf16, against the same 16-bit
// inputs multiplied in double precision. This also checks the register layout of the DPAS builtins that
// kernels/include/builtins.h states. Tolerance 2e-3 of the largest |reference| (TESTING.md, "Tolerances"). The bf16
// modules with other tiles (gemm_bf16_t4n<TN>) and sub-group counts (gemm_bf16_t4n2s11), and the banded order must
// give the plain launch's bits, and the second output Y2 of an fp16 product the first's. On Alchemist, kernels/pack.cl's
// pack_b and pack_a must fill every packed group and no word past the buffer, and kernels/gemm_big.cl's gemm_big_p
// must give gemm_f16's bits.
#include <cmath>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "ggml.h"
#include "test_util.h"
#include "ze/library.h"

using namespace engine;

namespace {

uint16_t to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return (uint16_t)((u + (0x7fffu + ((u >> 16) & 1))) >> 16);
}
float from_bf16(uint16_t h) {
  uint32_t u = (uint32_t)h << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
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
  struct Shape {
    uint32_t T, N, K;
  };
  for (bool bf : {false, true})
    for (Shape s : {Shape{1, 33, 16}, Shape{37, 300, 320}, Shape{100, 513, 2560}, Shape{64, 4, 10240},
                    Shape{37, 2560, 320}}) {
      std::vector<uint16_t> W((size_t)s.N * s.K), X((size_t)s.T * s.K);
      std::vector<double> wf(W.size()), xf(X.size());
      auto fill = [&](std::vector<uint16_t> &v, std::vector<double> &f, float sc) {
        for (size_t i = 0; i < v.size(); i++) {
          float x = normal(rng) * sc;
          v[i] = bf ? to_bf16(x) : ggml_fp32_to_fp16(x);
          f[i] = bf ? from_bf16(v[i]) : ggml_fp16_to_fp32(v[i]);
        }
      };
      fill(W, wf, 0.05f);
      fill(X, xf, 1.0f);
      auto *dW = static_cast<uint16_t *>(rt.alloc_device(card, W.size() * 2));
      auto *dX = static_cast<uint16_t *>(rt.alloc_device(card, X.size() * 2));
      auto *dT = static_cast<uint32_t *>(rt.alloc_host(4));
      auto *dY = static_cast<float *>(rt.alloc_host((size_t)s.T * s.N * 4));
      *dT = s.T;
      L.copy(dW, W.data(), W.size() * 2);
      L.copy(dX, X.data(), X.size() * 2);
      L.synchronize();
      for (uint32_t mode : {0u, 1u}) {
        std::fill(dY, dY + (size_t)s.T * s.N, NAN);
        auto k = lib.get(card, bf ? "gemm_bf16" : "gemm_f16", "gemm");
        uint32_t zero = 0;
        float scale = 0.5f;
        uint16_t *null = nullptr;
        L.launch(k, {dW, s.N, s.K, s.K, dX, s.K, dT, dY, s.N, zero, mode, scale, null, zero}, (s.N + 127) / 128,
                 (s.T + 63) / 64, 1, 64);
        L.synchronize();
        std::vector<float> y0(dY, dY + (size_t)s.T * s.N);
        for (uint32_t band : {1u, 4u}) {
          std::fill(dY, dY + (size_t)s.T * s.N, NAN);
          L.launch(k, {dW, s.N, s.K, s.K, dX, s.K, dT, dY, s.N, zero, mode, scale, null, band}, (s.N + 127) / 128,
                   (s.T + 63) / 64, 1, 64);
          L.synchronize();
          bool same = std::memcmp(y0.data(), dY, y0.size() * 4) == 0;
          failures += !same;
          std::printf("%s T %4u N %4u K %5u mode %u: band %u %s\n", bf ? "bf16" : "fp16", s.T, s.N, s.K, mode, band,
                      same ? "same bits" : "FAIL, not the plain order's bits");
        }
        if (bf) {
          for (uint32_t tn : {2u, 1u}) {
            std::fill(dY, dY + (size_t)s.T * s.N, NAN);
            std::string mod = "gemm_bf16_t4n" + std::to_string(tn);
            L.launch(lib.get(card, mod, "gemm"),
                     {dW, s.N, s.K, s.K, dX, s.K, dT, dY, s.N, zero, mode, scale, null, zero},
                     (s.N + 64 * tn - 1) / (64 * tn), (s.T + 31) / 32, 1, 64);
            L.synchronize();
            bool same = std::memcmp(y0.data(), dY, y0.size() * 4) == 0;
            failures += !same;
            std::printf("%s T %4u N %4u K %5u mode %u: %s\n", mod.c_str(), s.T, s.N, s.K, mode,
                        same ? "same bits" : "FAIL, not gemm_bf16's bits");
          }
          {
            std::fill(dY, dY + (size_t)s.T * s.N, NAN);
            const std::string mod = "gemm_bf16_t4n2s11";
            L.launch(lib.get(card, mod, "gemm"),
                     {dW, s.N, s.K, s.K, dX, s.K, dT, dY, s.N, zero, mode, scale, null, zero},
                     (s.N + 16 * 2 * 11 - 1) / (16 * 2 * 11), (s.T + 31) / 32, 1, 16 * 11);
            L.synchronize();
            const bool same = std::memcmp(y0.data(), dY, y0.size() * 4) == 0;
            failures += !same;
            std::printf("%s T %4u N %4u K %5u mode %u: %s\n", mod.c_str(), s.T, s.N, s.K, mode,
                        same ? "same bits" : "FAIL, not gemm_bf16's bits");
          }
        }
        std::memcpy(dY, y0.data(), y0.size() * 4);
        if (s.N % 32 == 0) {
          // fp16 into Y (rows N apart) and Y2: the same bits.
          const size_t n16 = (size_t)s.T * s.N;
          auto *h1 = static_cast<uint16_t *>(rt.alloc_host(n16 * 2));
          auto *h2 = static_cast<uint16_t *>(rt.alloc_host(n16 * 2));
          std::fill(h1, h1 + n16, 0xffff);
          std::fill(h2, h2 + n16, 0);
          L.launch(k, {dW, s.N, s.K, s.K, dX, s.K, dT, (float *)h1, s.N, 1u, mode, scale, h2, zero}, (s.N + 127) / 128,
                   (s.T + 63) / 64, 1, 64);
          L.synchronize();
          bool same = std::memcmp(h1, h2, n16 * 2) == 0;
          failures += !same;
          std::printf("%s T %4u N %4u K %5u mode %u: fp16 Y2 %s\n", bf ? "bf16" : "fp16", s.T, s.N, s.K, mode,
                      same ? "same bits as Y" : "FAIL, not Y's bits");
          rt.free(h1);
          rt.free(h2);
        }
        double maxerr = 0, maxref = 0;
        for (uint32_t t = 0; t < s.T; t++)
          for (uint32_t n = 0; n < s.N; n++) {
            double r = 0;
            for (uint32_t i = 0; i < s.K; i++) r += wf[(size_t)n * s.K + i] * xf[(size_t)t * s.K + i];
            r *= scale;
            if (mode == 1) r = r / (1 + std::exp(-r));
            maxref = std::max(maxref, std::fabs(r));
            double e = std::fabs(r - dY[(size_t)t * s.N + n]);
            maxerr = std::isnan(e) ? INFINITY : std::max(maxerr, e);
          }
        double rel = maxerr / maxref;
        bool ok = rel <= 2e-3;
        failures += !ok;
        std::printf("%s T %4u N %4u K %5u mode %u: max error %.2e %s\n", bf ? "bf16" : "fp16", s.T, s.N, s.K, mode, rel,
                    ok ? "ok" : "FAIL");
      }
      rt.free(dW);
      rt.free(dX);
      rt.free(dT);
      rt.free(dY);
    }
  {
    const ze::Card &cd = rt.cards()[card];
    const bool big = cd.is_hpg();
    if (!big) std::printf("no Alchemist big tile on this card: pack_b, pack_a, gemm_big_p not run\n");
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
      for (size_t i = 0; i < W.size(); i++) W[i] = s.bf ? to_bf16(normal(rng) * 0.05f) : ggml_fp32_to_fp16(normal(rng) * 0.05f);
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
      std::printf("pack_b T %4u/%4u N %4u K %5u: %s\n", s.ntok, s.mrows, s.N, s.K,
                  full ? "every group packed" : "FAIL, a group left unwritten");
      std::printf("pack_b T %4u/%4u N %4u K %5u: %s\n", s.ntok, s.mrows, s.N, s.K,
                  tail ? "inside the buffer" : "FAIL, wrote past the buffer");
      std::printf("pack_a T %4u/%4u N %4u K %5u: %s\n", s.ntok, s.mrows, s.N, s.K,
                  full_x ? "active groups packed" : "FAIL, an active group left unwritten");
      std::printf("pack_a T %4u/%4u N %4u K %5u: %s\n", s.ntok, s.mrows, s.N, s.K,
                  tail_x ? "inside the active rows" : "FAIL, wrote past active rows");
      L.launch(lib.get(card, s.bf ? "gemm_bf16" : "gemm_f16", "gemm"),
               {dW, s.N, s.K, s.K, dX, s.K, dT, (void *)dY1, s.N, yh, zero, 1.0f, y2a, zero}, (s.N + 127) / 128,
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
  }
  {
    const ze::Card &cd = rt.cards()[card];
    if (cd.is_hpg()) {
      // The prompt path's hc_down: gemm_bf16_t4n2s11 at N=324, K=10240 against the same sum through pack_a +
      // gemm_big_bf16 in the row bands the prompt path chooses from P.xcap. One chunk fills the bucket (4,352 = its
      // n), the other is the benchmark's tail (a 4,096-row bucket holding 2,855 prompt rows).
      struct HcCase {
        uint32_t mrows, ntok;
      };
      for (HcCase s : {HcCase{4352, 4352}, HcCase{4096, 2855}}) {
        const uint32_t N = 324, K = 10240, ks = K / 16, nblk = (N + 127) / 128;
        // P.xcap is the largest packed activation among the chunk's dense products: the K = 6,144 ones.
        const uint64_t xcap = (uint64_t)((s.mrows + 127) / 128 * 16) * 384 * 64;
        const uint32_t band = (uint32_t)(xcap / ((uint64_t)ks * 64 * 16)) * 128;
        const uint32_t n_act = s.ntok < s.mrows ? s.ntok : s.mrows;
        std::vector<uint16_t> W((size_t)N * K), X((size_t)s.mrows * K);
        for (size_t i = 0; i < W.size(); i++) W[i] = to_bf16(normal(rng) * 0.05f);
        for (size_t i = 0; i < X.size(); i++) X[i] = to_bf16(normal(rng));
        auto *dW = static_cast<uint16_t *>(rt.alloc_device(card, W.size() * 2));
        auto *dX = static_cast<uint16_t *>(rt.alloc_device(card, X.size() * 2));
        auto *dWp = static_cast<uint32_t *>(rt.alloc_device(card, (uint64_t)((N + 127) / 128) * 16 * ks * 64 * 4 + 4096));
        auto *dXp = static_cast<uint32_t *>(rt.alloc_device(card, (uint64_t)((s.mrows + 127) / 128) * 16 * ks * 64 * 4 + 4096));
        auto *dT = static_cast<uint32_t *>(rt.alloc_host(4));
        *dT = s.ntok;
        auto *dY1 = static_cast<float *>(rt.alloc_device(card, (size_t)s.mrows * N * 4));
        auto *dYb = static_cast<float *>(rt.alloc_device(card, (size_t)s.mrows * N * 4));
        auto *h1 = static_cast<float *>(rt.alloc_host((size_t)n_act * N * 4));
        auto *h2 = static_cast<float *>(rt.alloc_host((size_t)n_act * N * 4));
        L.copy(dW, W.data(), W.size() * 2);
        L.copy(dX, X.data(), X.size() * 2);
        L.launch(lib.get(card, "gemm_bf16_t4n2s11", "gemm"),
                 {dW, N, K, K, dX, K, dT, dY1, N, 0u, 0u, 1.0f, static_cast<float *>(nullptr), 0u},
                 (N + 16 * 2 * 11 - 1) / (16 * 2 * 11), (s.mrows + 31) / 32, 1, 16 * 11);
        L.launch(lib.get(card, "pack", "pack_b"), {dW, N, K, ks, dWp}, (ks + 7) / 8, (N + 7) / 8, 1, 64);
        for (uint32_t off = 0; off < n_act; off += band) {
          const uint32_t n = n_act - off < band ? n_act - off : band;
          L.launch(lib.get(card, "pack", "pack_a"), {dX + (size_t)off * K, n, K, K, ks, dT, dXp}, (ks + 7) / 8,
                   (n + 7) / 8, 1, 64);
          L.launch(lib.get(card, "gemm_big_bf16", "gemm_big_p"),
                   {dWp, dXp, N, K, dT, dYb + (size_t)off * N, N, 0u, 0u, 1.0f, nblk,
                    static_cast<uint16_t *>(nullptr), n, 0u},
                   nblk * ((n + 127) / 128), 1, 1, 32, 4, 1);
        }
        L.synchronize();
        L.copy(h1, dY1, (size_t)n_act * N * 4);
        L.copy(h2, dYb, (size_t)n_act * N * 4);
        L.synchronize();
        const bool same = std::memcmp(h1, h2, (size_t)n_act * N * 4) == 0;
        failures += !same;
        std::printf("gemm_big_p bf16 banded hc_down T %u/%u N %u K %u band %u: %s\n", s.ntok, s.mrows, N, K, band,
                    same ? "same bits as gemm_bf16_t4n2s11" : "FAIL, not its bits");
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
  }
  EXPECT(failures == 0, "%d case(s) over tolerance", failures);
  std::printf("PASS\n");
  return 0;
}
