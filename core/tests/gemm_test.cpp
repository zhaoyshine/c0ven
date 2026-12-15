// Level 2 and 3 (docs/TESTING.md): the XMX products of kernels/gemm.cl, fp16 and bf16, against the same 16-bit
// inputs multiplied in double precision. This also checks the register layout of the DPAS builtins that
// kernels/include/builtins.h states. Tolerance 2e-3 of the largest |reference| (TESTING.md, "Tolerances"). The bf16
// modules with other tiles (gemm_bf16_t4n<TN>) and sub-group counts (gemm_bf16_t4n2s9, gemm_bf16_t4n2s11), and the
// banded order must give the plain launch's bits, and the second output Y2 of an fp16 product the first's.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <string>
#include <utility>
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

void check_tiles(ze::Runtime &rt, ze::Library &lib, ze::List &list) {
  constexpr uint32_t pitch = 64, size = 17 * pitch, count = 16 * (8 + 16 + 16 + 16);
  constexpr uint16_t sentinel = 0x7e00;
  auto *src = static_cast<uint16_t *>(rt.alloc_host(size * sizeof(uint16_t), 64));
  auto *dst = static_cast<uint16_t *>(rt.alloc_host(size * sizeof(uint16_t), 64));
  auto *cols = static_cast<float *>(rt.alloc_host(256 * sizeof(float)));
  auto *f = static_cast<uint16_t *>(rt.alloc_host(count * sizeof(uint16_t)));
  for (uint32_t i = 0; i < size; i++) src[i] = ggml_fp32_to_fp16(float(i + 1));
  for (int i = 0; i < 256; i++) cols[i] = (i - 127) / 13.0f;
  for (auto [rows, width] : {std::pair{17u, 32u}, std::pair{6u, 32u}, std::pair{17u, 24u}, std::pair{6u, 24u}}) {
    const uint32_t width_b = width * sizeof(uint16_t);
    std::fill_n(dst, size, sentinel);
    std::fill_n(f, count, sentinel);
    list.launch(lib.get(0, "xmx_tiles_test", "xmx_tiles_test"), {src, cols, rows, width_b, f, dst}, 1, 1, 1, 16);
    list.synchronize();
    auto at = [&](uint32_t r, uint32_t c) {
      return r + 1 < rows && 16 + c < width ? src[(r + 1) * pitch + 16 + c] : 0;
    };
    for (uint32_t lane = 0; lane < 16; lane++) {
      for (uint32_t j = 0; j < 16; j++) {
        const uint32_t i = 16 * lane + j;
        if (j < 8) EXPECT(f[8 * lane + j] == at(j, lane), "A lane %u row %u", lane, j);
        EXPECT(f[128 + i] == at(j, lane), "VNNI lane %u row %u", lane, j);
        EXPECT(f[384 + i] == at(lane, j), "transpose lane %u column %u", lane, j);
        EXPECT(f[640 + i] == ggml_fp32_to_fp16(cols[i]), "pack lane %u row %u", lane, j);
      }
    }
    for (uint32_t i = 0; i < size; i++) {
      const uint32_t r = i / pitch, c = i % pitch;
      const bool written = r >= 1 && r < 9 && r < rows && c >= 16 && c < 32 && c < width;
      const uint16_t want = written ? ggml_fp32_to_fp16(cols[16 * (c - 16) + r - 1]) : sentinel;
      EXPECT(dst[i] == want, "store row %u column %u", r, c);
    }
  }
  rt.free(f);
  rt.free(cols);
  rt.free(dst);
  rt.free(src);
}

}  // namespace

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  const uint32_t card = 0;
  ze::List L(rt, card, ze::List::immediate);
  if (!rt.cards()[card].is_hpg()) check_tiles(rt, lib, L);
  std::mt19937 rng(7);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  int failures = 0;
  struct Shape {
    uint32_t T, N, K;
  };
  for (bool bf : {false, true})
    for (Shape s : {Shape{1, 33, 16}, Shape{37, 300, 320}, Shape{100, 513, 2560}, Shape{64, 4, 10240},
                    Shape{37, 2560, 320}, Shape{33, 260, 256}, Shape{33, 324, 320}}) {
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
        L.launch(k, {dW, s.N, s.K, s.K, dX, s.K, dT, dY, s.N, zero, mode, scale, null, zero, zero, zero},
                 (s.N + 127) / 128, (s.T + 63) / 64, 1, 64);
        L.synchronize();
        std::vector<float> y0(dY, dY + (size_t)s.T * s.N);
        for (uint32_t band : {1u, 4u}) {
          std::fill(dY, dY + (size_t)s.T * s.N, NAN);
          L.launch(k, {dW, s.N, s.K, s.K, dX, s.K, dT, dY, s.N, zero, mode, scale, null, band, zero, zero},
                   (s.N + 127) / 128, (s.T + 63) / 64, 1, 64);
          L.synchronize();
          bool same = std::memcmp(y0.data(), dY, y0.size() * 4) == 0;
          failures += !same;
          std::printf("%s T %4u N %4u K %5u mode %u: band %u %s\n", bf ? "bf16" : "fp16", s.T, s.N, s.K, mode, band,
                      same ? "same bits" : "FAIL, not the plain order's bits");
        }
        if (bf) {
          for (auto [tn, sg] : {std::pair<uint32_t, uint32_t>{2, 4}, {1, 4}, {2, 9}, {2, 11}}) {
            std::fill(dY, dY + (size_t)s.T * s.N, NAN);
            std::string mod = "gemm_bf16_t4n" + std::to_string(tn);
            if (sg != 4) mod += "s" + std::to_string(sg);
            L.launch(lib.get(card, mod, "gemm"),
                     {dW, s.N, s.K, s.K, dX, s.K, dT, dY, s.N, zero, mode, scale, null, zero, zero, zero},
                     (s.N + 16 * sg * tn - 1) / (16 * sg * tn), (s.T + 31) / 32, 1, 16 * sg);
            L.synchronize();
            bool same = std::memcmp(y0.data(), dY, y0.size() * 4) == 0;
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
          L.launch(k, {dW, s.N, s.K, s.K, dX, s.K, dT, (float *)h1, s.N, 1u, mode, scale, h2, zero, zero, s.T},
                   (s.N + 127) / 128, (s.T + 63) / 64, 1, 64);
          L.synchronize();
          bool same = std::memcmp(h1, h2, n16 * 2) == 0;
          failures += !same;
          std::printf("%s T %4u N %4u K %5u mode %u: fp16 Y2 %s\n", bf ? "bf16" : "fp16", s.T, s.N, s.K, mode,
                      same ? "same bits as Y" : "FAIL, not Y's bits");
          if (s.T >= 2) {
            const uint32_t y2_r0 = s.T / 3, y2_r1 = (2 * s.T) / 3 + 1;
            std::fill(h2, h2 + n16, 0xa5a5);
            L.launch(k, {dW, s.N, s.K, s.K, dX, s.K, dT, (float *)h1, s.N, 1u, mode, scale, h2, zero, y2_r0, y2_r1},
                     (s.N + 127) / 128, (s.T + 63) / 64, 1, 64);
            L.synchronize();
            bool ok = true;
            for (uint32_t t = 0; t < s.T && ok; t++) {
              const size_t off = (size_t)t * s.N;
              if (t >= y2_r0 && t < y2_r1)
                ok = std::memcmp(h1 + off, h2 + off, (size_t)s.N * 2) == 0;
              else
                for (uint32_t col = 0; col < s.N; col++) ok &= h2[off + col] == 0xa5a5;
            }
            failures += !ok;
            std::printf("%s T %4u N %4u K %5u mode %u: fp16 Y2 [%u,%u) %s\n", bf ? "bf16" : "fp16", s.T, s.N, s.K,
                        mode, y2_r0, y2_r1, ok ? "PASS" : "FAIL");
          }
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
  EXPECT(failures == 0, "%d case(s) over tolerance", failures);
  std::printf("PASS\n");
  return 0;
}
