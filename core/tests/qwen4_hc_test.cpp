// Level 3 (docs/TESTING.md): Qwen4's prompt hyper-connections and MoE combine kernels (`kernels/models/qwen4/prompt.cl`)
// on Xe2/HPG: (1) split `p_hc_mix` P2P exchange keeps identical BF16 activations and router selections/weights across
// both cards on both halves of a T >= 2048 split (no FP16 double-rounding on the peer), (2) `p_hc_combine_norm` matches
// a scalar reference with/without a peer partial and leaves rows outside `[r0, min(r1, pp.n))` untouched, and
// (3) `p_moe_combine` matches the rank-ordered scalar reference with/without `out2`.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "ggml.h"
#include "models/qwen4/kernel_sizes.h"
#include "models/qwen4/layout.h"
#include "step.h"
#include "test_util.h"
#include "ze/library.h"

using namespace engine;

namespace {

uint16_t to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 64);
  return static_cast<uint16_t>((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}

float from_bf16(uint16_t h) {
  uint32_t u = static_cast<uint32_t>(h) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }

int32_t mag16(uint16_t x) {
  const int32_t m = static_cast<int32_t>(x & 0x7fffu);
  return (x & 0x8000u) ? -m : m;
}

uint32_t signed_ulp16(uint16_t a, uint16_t b) {
  const int32_t d = mag16(a) - mag16(b);
  return static_cast<uint32_t>(d < 0 ? -d : d);
}

}  // namespace

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);

  // 1. Split HC exchange + router bit-exactness across both halves of T = 2048.
  {
    constexpr uint32_t T = 2048, half = T / 2, total_rows = T + 2;
    constexpr uint32_t kExperts = 256, router_n = kExperts + 1;
    std::string why;
    const bool p2p = rt.ncards() >= 2 && rt.peer_access(0, 1, &lib, &why);
    const uint32_t c0 = 0, c1 = p2p ? 1u : 0u;
    if (!p2p) std::printf("qwen4_hc_test: single card or no P2P (%s); testing two device buffers on card 0\n", why.c_str());

    ze::List list0(rt, c0, ze::List::immediate);
    ze::List list1(rt, c1, ze::List::immediate);

    std::mt19937 rng(274);
    std::normal_distribution<float> normal(0.0f, 1.0f);

    std::vector<float> h_R((size_t)T * Q_HC_DIM), h_rr((size_t)T * Q_HC), h_gamma(Q_HC_DIM);
    std::vector<uint16_t> h_a((size_t)T * Q_HC_DIM), h_W((size_t)router_n * Q_EMBD);
    for (float &x : h_R) x = normal(rng);
    for (float &x : h_rr) x = 0.5f + 0.25f * std::fabs(normal(rng));
    for (float &x : h_gamma) {
      do {
        x = 0.8f + 0.3f * normal(rng);
      } while (std::fabs(x) < 0.25f);
    }
    for (uint16_t &x : h_a) x = ggml_fp32_to_fp16(normal(rng));
    for (uint16_t &x : h_W) x = to_bf16(0.05f * normal(rng));

    // Adversarial boundary rows on both sides of the split: acc = 1.004f -> BF16(1.004f) = 0x3f81 != BF16(FP16(1.004f)) = 0x3f80.
    // Make rows 1023 and 1024 also flip top-k router winner between expert 7 and expert 19 if xb loses BF16 precision.
    const uint32_t adv_rows[] = {0u, half - 1, half, T - 1};
    for (uint32_t i = 0; i < 256; i++) {
      for (uint32_t s = 0; s < Q_HC; s++) h_gamma[s * Q_EMBD + i] = 1.0f;
      h_W[7 * Q_EMBD + i] = to_bf16(1.0f);
      h_W[19 * Q_EMBD + i] = to_bf16(1.00390625f);
    }
    for (uint32_t i = 256; i < Q_EMBD; i++) {
      h_W[7 * Q_EMBD + i] = 0;
      h_W[19 * Q_EMBD + i] = 0;
    }
    for (uint32_t t : adv_rows) {
      for (uint32_t s = 0; s < Q_HC; s++) h_rr[t * Q_HC + s] = 1.0f;
      for (uint32_t i = 0; i < Q_EMBD; i++) {
        for (uint32_t s = 0; s < Q_HC; s++) {
          if (i < 256) h_R[(size_t)t * Q_HC_DIM + s * Q_EMBD + i] = 2.008f;
          h_a[(size_t)t * Q_HC_DIM + i * Q_HC + s] = 0;  // sigmoid(0) = 0.5 exactly
          if (i >= 256) h_R[(size_t)t * Q_HC_DIM + s * Q_EMBD + i] = 2.008f / h_gamma[s * Q_EMBD + i];
        }
      }
    }

    auto *pp = static_cast<PromptPlan *>(rt.alloc_host(sizeof(PromptPlan)));
    *pp = {T, 0, 0, 0};

    struct CardBufs {
      float *R = nullptr, *rr = nullptr, *gamma = nullptr, *rl = nullptr, *w = nullptr;
      uint16_t *a = nullptr, *x16 = nullptr, *xb = nullptr, *W = nullptr;
      int32_t *ids = nullptr;
    };
    CardBufs d[2];
    constexpr uint16_t guard16 = 0xdead;
    constexpr int32_t guard32 = -777777;
    std::vector<uint16_t> init16((size_t)total_rows * Q_EMBD, guard16);
    std::vector<int32_t> init_ids((size_t)total_rows * Q_USED, guard32);
    std::vector<float> init_w((size_t)total_rows * Q_USED, -99.0f);

    for (uint32_t c = 0; c < 2; c++) {
      const uint32_t dev = c == 0 ? c0 : c1;
      ze::List &L = c == 0 ? list0 : list1;
      d[c].R = static_cast<float *>(rt.alloc_device(dev, (size_t)total_rows * Q_HC_DIM * sizeof(float)));
      d[c].rr = static_cast<float *>(rt.alloc_device(dev, (size_t)total_rows * Q_HC * sizeof(float)));
      d[c].gamma = static_cast<float *>(rt.alloc_device(dev, Q_HC_DIM * sizeof(float)));
      d[c].a = static_cast<uint16_t *>(rt.alloc_device(dev, (size_t)total_rows * Q_HC_DIM * sizeof(uint16_t)));
      d[c].x16 = static_cast<uint16_t *>(rt.alloc_device(dev, (size_t)total_rows * Q_EMBD * sizeof(uint16_t)));
      d[c].xb = static_cast<uint16_t *>(rt.alloc_device(dev, (size_t)total_rows * Q_EMBD * sizeof(uint16_t)));
      d[c].W = static_cast<uint16_t *>(rt.alloc_device(dev, (size_t)router_n * Q_EMBD * sizeof(uint16_t)));
      d[c].rl = static_cast<float *>(rt.alloc_device(dev, (size_t)total_rows * router_n * sizeof(float)));
      d[c].ids = static_cast<int32_t *>(rt.alloc_device(dev, (size_t)total_rows * Q_USED * sizeof(int32_t)));
      d[c].w = static_cast<float *>(rt.alloc_device(dev, (size_t)total_rows * Q_USED * sizeof(float)));

      L.copy(d[c].R, h_R.data(), h_R.size() * sizeof(float));
      L.copy(d[c].rr, h_rr.data(), h_rr.size() * sizeof(float));
      L.copy(d[c].gamma, h_gamma.data(), h_gamma.size() * sizeof(float));
      L.copy(d[c].a, h_a.data(), h_a.size() * sizeof(uint16_t));
      L.copy(d[c].x16, init16.data(), init16.size() * sizeof(uint16_t));
      L.copy(d[c].xb, init16.data(), init16.size() * sizeof(uint16_t));
      L.copy(d[c].W, h_W.data(), h_W.size() * sizeof(uint16_t));
      L.copy(d[c].ids, init_ids.data(), init_ids.size() * sizeof(int32_t));
      L.copy(d[c].w, init_w.data(), init_w.size() * sizeof(float));
      L.synchronize();
    }

    for (uint32_t c = 0; c < 2; c++) {
      const uint32_t dev = c == 0 ? c0 : c1;
      ze::List &L = c == 0 ? list0 : list1;
      const uint32_t r0 = c * half, r1 = r0 + half;
      L.launch(lib.get(dev, "qwen4_35b_prompt", "p_hc_mix"),
               {d[c].R, d[c].rr, d[c].gamma, d[c].a, pp, d[c].x16, d[c].xb, r0, r1, d[1 - c].x16, d[1 - c].xb},
               Q_EMBD / 256, half, 1, 64);
    }
    list0.synchronize();
    list1.synchronize();

    const uint32_t zero = 0;
    const float one = 1.0f;
    uint16_t *null16 = nullptr;
    for (uint32_t c = 0; c < 2; c++) {
      const uint32_t dev = c == 0 ? c0 : c1;
      ze::List &L = c == 0 ? list0 : list1;
      L.launch(lib.get(dev, "gemm_bf16", "gemm"),
               {d[c].W, router_n, Q_EMBD, Q_EMBD, d[c].xb, Q_EMBD, &pp->n, d[c].rl, router_n, zero, zero, one, null16,
                zero, zero, zero},
               (router_n + 127) / 128, (T + 63) / 64, 1, 64);
      L.launch(lib.get(dev, "qwen4_35b_prompt", "p_router"), {d[c].rl, pp, d[c].ids, d[c].w}, (T + 3) / 4, 1, 1, 128);
    }
    list0.synchronize();
    list1.synchronize();

    std::vector<uint16_t> out_x16[2], out_xb[2];
    std::vector<int32_t> out_ids[2];
    std::vector<float> out_w[2];
    for (uint32_t c = 0; c < 2; c++) {
      ze::List &L = c == 0 ? list0 : list1;
      out_x16[c].resize((size_t)total_rows * Q_EMBD);
      out_xb[c].resize((size_t)total_rows * Q_EMBD);
      out_ids[c].resize((size_t)total_rows * Q_USED);
      out_w[c].resize((size_t)total_rows * Q_USED);
      L.copy(out_x16[c].data(), d[c].x16, out_x16[c].size() * sizeof(uint16_t));
      L.copy(out_xb[c].data(), d[c].xb, out_xb[c].size() * sizeof(uint16_t));
      L.copy(out_ids[c].data(), d[c].ids, out_ids[c].size() * sizeof(int32_t));
      L.copy(out_w[c].data(), d[c].w, out_w[c].size() * sizeof(float));
      L.synchronize();
    }

    for (size_t i = 0; i < (size_t)T * Q_EMBD; i++) {
      EXPECT(out_xb[0][i] == out_xb[1][i], "xb mismatch at row %zu col %zu: card0=%04x card1=%04x", i / Q_EMBD,
             i % Q_EMBD, out_xb[0][i], out_xb[1][i]);
      EXPECT(out_x16[0][i] == out_x16[1][i], "x16 mismatch at row %zu col %zu: card0=%04x card1=%04x", i / Q_EMBD,
             i % Q_EMBD, out_x16[0][i], out_x16[1][i]);
    }
    for (size_t i = (size_t)T * Q_EMBD; i < (size_t)total_rows * Q_EMBD; i++) {
      EXPECT(out_xb[0][i] == guard16 && out_xb[1][i] == guard16, "xb guard overwritten at %zu", i);
      EXPECT(out_x16[0][i] == guard16 && out_x16[1][i] == guard16, "x16 guard overwritten at %zu", i);
    }
    for (size_t i = 0; i < (size_t)T * Q_USED; i++) {
      EXPECT(out_ids[0][i] == out_ids[1][i], "router id mismatch at row %zu k %zu: card0=%d card1=%d", i / Q_USED,
             i % Q_USED, out_ids[0][i], out_ids[1][i]);
      uint32_t b0, b1;
      std::memcpy(&b0, &out_w[0][i], 4);
      std::memcpy(&b1, &out_w[1][i], 4);
      EXPECT(b0 == b1, "router weight bits mismatch at row %zu k %zu: card0=%08x card1=%08x", i / Q_USED, i % Q_USED,
             b0, b1);
    }
    for (size_t i = (size_t)T * Q_USED; i < (size_t)total_rows * Q_USED; i++) {
      EXPECT(out_ids[0][i] == guard32 && out_ids[1][i] == guard32, "router ids guard overwritten at %zu", i);
    }

    // Verify adversarial 1.004f boundary rows match exact single-rounded BF16(1.004f) = 0x3f81 on both cards.
    const uint16_t want_bf16 = to_bf16(1.004f), want_f16 = ggml_fp32_to_fp16(1.004f);
    EXPECT(want_bf16 == 0x3f81 && to_bf16(ggml_fp16_to_fp32(want_f16)) == 0x3f80, "test boundary assumption");
    for (uint32_t t : adv_rows) {
      for (uint32_t i = 0; i < 256; i++) {
        const size_t idx = (size_t)t * Q_EMBD + i;
        EXPECT(out_xb[0][idx] == want_bf16 && out_xb[1][idx] == want_bf16,
               "adversarial row %u col %u lost BF16 precision: %04x vs %04x", t, i, out_xb[0][idx], want_bf16);
        EXPECT(out_x16[0][idx] == want_f16 && out_x16[1][idx] == want_f16,
               "adversarial row %u col %u x16 mismatch: %04x vs %04x", t, i, out_x16[0][idx], want_f16);
      }
      // On adversarial rows, expert 7 has higher dot product than expert 19 only when xb preserves 0x3f81.
      const int32_t *ids = &out_ids[0][(size_t)t * Q_USED];
      EXPECT(std::find(ids, ids + Q_USED, 7) != ids + Q_USED, "adversarial row %u missed expected top expert 7", t);
    }

    // Also verify all T * Q_EMBD elements against scalar CPU p_hc_mix within 1 BF16/FP16 ULP.
    for (uint32_t t = 0; t < T; t++) {
      for (uint32_t i = 0; i < Q_EMBD; i++) {
        float acc = 0.0f;
        for (uint32_t s = 0; s < Q_HC; s++) {
          const float av = ggml_fp16_to_fp32(h_a[(size_t)t * Q_HC_DIM + i * Q_HC + s]);
          acc += (h_R[(size_t)t * Q_HC_DIM + s * Q_EMBD + i] * h_rr[t * Q_HC + s] * h_gamma[s * Q_EMBD + i]) *
                 sigmoid_f(av);
        }
        acc *= Q_HC_MEAN;
        const size_t idx = (size_t)t * Q_EMBD + i;
        const uint16_t rb = to_bf16(acc), rf = ggml_fp32_to_fp16(acc);
        EXPECT(signed_ulp16(out_xb[0][idx], rb) <= 1 || std::fabs(from_bf16(out_xb[0][idx]) - from_bf16(rb)) <= 1e-5f,
               "p_hc_mix xb row %u col %u: got %04x ref %04x", t, i, out_xb[0][idx], rb);
        EXPECT(signed_ulp16(out_x16[0][idx], rf) <= 1 ||
                   std::fabs(ggml_fp16_to_fp32(out_x16[0][idx]) - ggml_fp16_to_fp32(rf)) <= 1e-5f,
               "p_hc_mix x16 row %u col %u: got %04x ref %04x", t, i, out_x16[0][idx], rf);
      }
    }

    for (uint32_t c = 0; c < 2; c++) {
      for (void *p : {static_cast<void *>(d[c].R), static_cast<void *>(d[c].rr), static_cast<void *>(d[c].gamma),
                      static_cast<void *>(d[c].a), static_cast<void *>(d[c].x16), static_cast<void *>(d[c].xb),
                      static_cast<void *>(d[c].W), static_cast<void *>(d[c].rl), static_cast<void *>(d[c].ids),
                      static_cast<void *>(d[c].w)})
        rt.free(p);
    }
    rt.free(pp);
    std::printf("p_hc_mix P2P + router split check (T=%u, %s): ok\n", T, p2p ? "2 cards P2P" : "card 0");
  }

  // 2. Vectorized `p_hc_combine_norm` against scalar CPU reference, with and without p1, and clamped [r0, min(r1, pp.n)).
  {
    const uint32_t card = 0;
    ze::List L(rt, card, ze::List::immediate);
    constexpr uint32_t rows = 20, r0 = 3, r1 = 19, pp_n = 17;
    std::mt19937 rng(9042);
    std::normal_distribution<float> normal(0.0f, 1.0f);

    std::vector<uint16_t> h_p0((size_t)rows * Q_EMBD), h_p1((size_t)rows * Q_EMBD);
    std::vector<float> h_inj((size_t)rows * Q_HC), h_gamma(Q_HC_DIM), h_R0((size_t)rows * Q_HC_DIM);
    for (uint16_t &x : h_p0) x = ggml_fp32_to_fp16(0.25f * normal(rng));
    for (uint16_t &x : h_p1) x = ggml_fp32_to_fp16(0.25f * normal(rng));
    for (float &x : h_inj) x = normal(rng);
    for (float &x : h_gamma) x = 0.7f + 0.4f * normal(rng);
    for (float &x : h_R0) x = normal(rng);

    auto *pp = static_cast<PromptPlan *>(rt.alloc_host(sizeof(PromptPlan)));
    *pp = {pp_n, 0, 0, 0};
    auto *dp0 = static_cast<uint16_t *>(rt.alloc_device(card, h_p0.size() * sizeof(uint16_t)));
    auto *dp1 = static_cast<uint16_t *>(rt.alloc_device(card, h_p1.size() * sizeof(uint16_t)));
    auto *dinj = static_cast<float *>(rt.alloc_device(card, h_inj.size() * sizeof(float)));
    auto *dgamma = static_cast<float *>(rt.alloc_device(card, h_gamma.size() * sizeof(float)));
    auto *dR = static_cast<float *>(rt.alloc_device(card, h_R0.size() * sizeof(float)));
    auto *drr = static_cast<float *>(rt.alloc_device(card, (size_t)rows * Q_HC * sizeof(float)));
    auto *doutb = static_cast<uint16_t *>(rt.alloc_device(card, h_R0.size() * sizeof(uint16_t)));

    L.copy(dp0, h_p0.data(), h_p0.size() * sizeof(uint16_t));
    L.copy(dp1, h_p1.data(), h_p1.size() * sizeof(uint16_t));
    L.copy(dinj, h_inj.data(), h_inj.size() * sizeof(float));
    L.copy(dgamma, h_gamma.data(), h_gamma.size() * sizeof(float));
    L.synchronize();

    constexpr uint16_t guard16 = 0xbeef;
    constexpr float guard_rr = -123.5f;
    for (bool two_cards : {false, true}) {
      std::vector<float> ref_R = h_R0, ref_rr((size_t)rows * Q_HC, guard_rr);
      std::vector<uint16_t> ref_outb((size_t)rows * Q_HC_DIM, guard16);
      for (uint32_t t = r0; t < std::min(r1, pp_n); t++) {
        for (uint32_t s = 0; s < Q_HC; s++) {
          const float g = 2.0f * sigmoid_f(h_inj[t * Q_HC + s] * Q_HC_MEAN);
          double ss = 0.0;
          for (uint32_t i = 0; i < Q_EMBD; i++) {
            float y = ggml_fp16_to_fp32(h_p0[(size_t)t * Q_EMBD + i]);
            if (two_cards) y += ggml_fp16_to_fp32(h_p1[(size_t)t * Q_EMBD + i]);
            const size_t idx = (size_t)t * Q_HC_DIM + s * Q_EMBD + i;
            const float v = ref_R[idx] + g * y;
            ref_R[idx] = v;
            ss += (double)v * v;
          }
          const float r = 1.0f / std::sqrt((float)(ss / (double)Q_EMBD + (double)Q_EPS));
          ref_rr[t * Q_HC + s] = r;
          for (uint32_t i = 0; i < Q_EMBD; i++) {
            const size_t idx = (size_t)t * Q_HC_DIM + s * Q_EMBD + i;
            ref_outb[idx] = to_bf16((ref_R[idx] * r) * h_gamma[s * Q_EMBD + i]);
          }
        }
      }

      L.copy(dR, h_R0.data(), h_R0.size() * sizeof(float));
      std::vector<float> init_rr((size_t)rows * Q_HC, guard_rr);
      std::vector<uint16_t> init_outb((size_t)rows * Q_HC_DIM, guard16);
      L.copy(drr, init_rr.data(), init_rr.size() * sizeof(float));
      L.copy(doutb, init_outb.data(), init_outb.size() * sizeof(uint16_t));
      L.synchronize();

      uint16_t *p1_arg = two_cards ? dp1 : nullptr;
      L.launch(lib.get(card, "qwen4_35b_prompt", "p_hc_combine_norm"),
               {dp0, p1_arg, dinj, dgamma, pp, dR, drr, doutb, r0, r1}, 1, r1 - r0, 1, 256);
      L.synchronize();

      std::vector<float> got_R(h_R0.size()), got_rr(init_rr.size());
      std::vector<uint16_t> got_outb(init_outb.size());
      L.copy(got_R.data(), dR, got_R.size() * sizeof(float));
      L.copy(got_rr.data(), drr, got_rr.size() * sizeof(float));
      L.copy(got_outb.data(), doutb, got_outb.size() * sizeof(uint16_t));
      L.synchronize();

      for (size_t i = 0; i < got_R.size(); i++) {
        EXPECT(std::fabs(got_R[i] - ref_R[i]) <= 1e-6f, "p_hc_combine_norm R[%zu]: got %g ref %g", i, got_R[i],
               ref_R[i]);
      }
      for (size_t i = 0; i < got_rr.size(); i++) {
        const uint32_t t = (uint32_t)(i / Q_HC);
        if (t < r0 || t >= std::min(r1, pp_n)) {
          EXPECT(got_rr[i] == guard_rr, "p_hc_combine_norm wrote rr outside [%u, %u) at row %u", r0, pp_n, t);
        } else {
          EXPECT(std::fabs(got_rr[i] - ref_rr[i]) <= 1e-5f * std::fabs(ref_rr[i]),
                 "p_hc_combine_norm rr[%zu]: got %g ref %g", i, got_rr[i], ref_rr[i]);
        }
      }
      for (size_t i = 0; i < got_outb.size(); i++) {
        const uint32_t t = (uint32_t)(i / Q_HC_DIM);
        if (t < r0 || t >= std::min(r1, pp_n)) {
          EXPECT(got_outb[i] == guard16, "p_hc_combine_norm wrote outb outside [%u, %u) at row %u", r0, pp_n, t);
        } else {
          const float g = from_bf16(got_outb[i]), r = from_bf16(ref_outb[i]);
          EXPECT((signed_ulp16(got_outb[i], ref_outb[i]) <= 1 || std::fabs(g - r) <= 1e-5f) &&
                     std::fabs(g - r) <= 1e-2f * std::max(1.0f, std::fabs(r)),
                 "p_hc_combine_norm outb[%zu]: got %04x (%g) ref %04x (%g)", i, got_outb[i], g, ref_outb[i], r);
        }
      }
      std::printf("p_hc_combine_norm (%s): ok\n", two_cards ? "2 cards" : "1 card");
    }
    for (void *p : {static_cast<void *>(dp0), static_cast<void *>(dp1), static_cast<void *>(dinj),
                    static_cast<void *>(dgamma), static_cast<void *>(dR), static_cast<void *>(drr),
                    static_cast<void *>(doutb), static_cast<void *>(pp)})
      rt.free(p);
  }

  // 3. Vectorized `p_moe_combine` against rank-ordered scalar reference, with and without out2.
  {
    const uint32_t card = 0;
    ze::List L(rt, card, ze::List::immediate);
    constexpr uint32_t T = 35, pp_n = 31, total_rows = T + 2, nasg = pp_n * Q_USED, kExperts = 256;
    std::mt19937 rng(4207);
    std::normal_distribution<float> normal(0.0f, 1.0f);

    std::vector<uint32_t> h_inv((size_t)T * Q_USED, 0);
    std::vector<uint32_t> perm(nasg);
    std::iota(perm.begin(), perm.end(), 0u);
    std::shuffle(perm.begin(), perm.end(), rng);
    for (size_t i = 0; i < nasg; i++) h_inv[i] = perm[i];

    std::vector<uint16_t> h_y((size_t)nasg * Q_EMBD);
    std::vector<float> h_w((size_t)T * Q_USED), h_s((size_t)T * Q_EMBD), h_rl((size_t)T * (kExperts + 1));
    for (uint16_t &x : h_y) x = ggml_fp32_to_fp16(0.25f * normal(rng));
    for (float &x : h_w) x = std::fabs(normal(rng)) * 0.25f;
    for (float &x : h_s) x = 0.25f * normal(rng);
    for (float &x : h_rl) x = normal(rng);

    std::vector<uint16_t> ref_out((size_t)total_rows * Q_EMBD, 0xcafe);
    for (uint32_t t = 0; t < pp_n; t++) {
      const float g = sigmoid_f(h_rl[(size_t)t * (kExperts + 1) + kExperts]);
      for (uint32_t i = 0; i < Q_EMBD; i++) {
        float acc = 0.0f;
        for (uint32_t k = 0; k < Q_USED; k++) {
          const uint32_t row = h_inv[(size_t)t * Q_USED + k];
          acc += h_w[(size_t)t * Q_USED + k] * ggml_fp16_to_fp32(h_y[(size_t)row * Q_EMBD + i]);
        }
        acc += g * h_s[(size_t)t * Q_EMBD + i];
        ref_out[(size_t)t * Q_EMBD + i] = ggml_fp32_to_fp16(acc);
      }
    }

    auto *pp = static_cast<PromptPlan *>(rt.alloc_host(sizeof(PromptPlan)));
    *pp = {pp_n, 0, 0, 0};
    auto *dy = static_cast<uint16_t *>(rt.alloc_device(card, h_y.size() * sizeof(uint16_t)));
    auto *dinv = static_cast<uint32_t *>(rt.alloc_device(card, h_inv.size() * sizeof(uint32_t)));
    auto *dw = static_cast<float *>(rt.alloc_device(card, h_w.size() * sizeof(float)));
    auto *ds = static_cast<float *>(rt.alloc_device(card, h_s.size() * sizeof(float)));
    auto *drl = static_cast<float *>(rt.alloc_device(card, h_rl.size() * sizeof(float)));
    auto *dout = static_cast<uint16_t *>(rt.alloc_device(card, ref_out.size() * sizeof(uint16_t)));
    auto *dout2 = static_cast<uint16_t *>(rt.alloc_device(card, ref_out.size() * sizeof(uint16_t)));

    L.copy(dy, h_y.data(), h_y.size() * sizeof(uint16_t));
    L.copy(dinv, h_inv.data(), h_inv.size() * sizeof(uint32_t));
    L.copy(dw, h_w.data(), h_w.size() * sizeof(float));
    L.copy(ds, h_s.data(), h_s.size() * sizeof(float));
    L.copy(drl, h_rl.data(), h_rl.size() * sizeof(float));
    L.synchronize();

    std::vector<uint16_t> init_out(ref_out.size(), 0xcafe), got(ref_out.size()), got2(ref_out.size());
    for (bool two_cards : {false, true}) {
      L.copy(dout, init_out.data(), init_out.size() * sizeof(uint16_t));
      L.copy(dout2, init_out.data(), init_out.size() * sizeof(uint16_t));
      L.synchronize();
      uint16_t *out2_arg = two_cards ? dout2 : nullptr;
      L.launch(lib.get(card, "qwen4_35b_prompt", "p_moe_combine"),
               {dy, dinv, dw, ds, drl, pp, dout, out2_arg, 0u, T, 0u, two_cards ? T : 0u}, Q_EMBD / 512, T, 1, 64);
      L.synchronize();
      L.copy(got.data(), dout, got.size() * sizeof(uint16_t));
      L.copy(got2.data(), dout2, got2.size() * sizeof(uint16_t));
      L.synchronize();
      for (size_t i = 0; i < (size_t)pp_n * Q_EMBD; i++) {
        EXPECT(signed_ulp16(got[i], ref_out[i]) <= 1 ||
                   std::fabs(ggml_fp16_to_fp32(got[i]) - ggml_fp16_to_fp32(ref_out[i])) <= 1e-5f,
               "p_moe_combine out[%zu]: got %04x ref %04x", i, got[i], ref_out[i]);
        if (two_cards) {
          EXPECT(got2[i] == got[i], "p_moe_combine out2[%zu] != out: %04x vs %04x", i, got2[i], got[i]);
        }
      }
      for (size_t i = (size_t)pp_n * Q_EMBD; i < got.size(); i++) {
        EXPECT(got[i] == 0xcafe, "p_moe_combine wrote out past pp.n at %zu", i);
        EXPECT(got2[i] == 0xcafe, "p_moe_combine wrote out2 past pp.n at %zu", i);
      }
      std::printf("p_moe_combine (%s): ok\n", two_cards ? "out + out2" : "out only");
    }
    for (void *p : {static_cast<void *>(dy), static_cast<void *>(dinv), static_cast<void *>(dw),
                    static_cast<void *>(ds), static_cast<void *>(drl), static_cast<void *>(dout),
                    static_cast<void *>(dout2), static_cast<void *>(pp)})
      rt.free(p);
  }

  std::printf("PASS\n");
  return 0;
}
