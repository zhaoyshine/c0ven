// Level 3 (docs/TESTING.md): fused FP16 conv+L2-norm and WY-transform chunked FP16 XMX GDN prompt kernels for
// qwen4exp match the FP64 scalar delta rule across packed multi-run plans, preserve bit-exact single-run vs packed
// parity, match p_gdn_recur + p_gdn_out at the 2-card 3.8 FN shape, and produce bitwise identical results.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "ggml.h"
#include "models/qwen4exp/kernel_sizes.h"
#include "models/qwen4exp/layout.h"
#include "step.h"
#include "test_util.h"
#include "ze/library.h"

using namespace engine;

static double abs_error(double got, double want, const char *tensor, size_t i) {
  const double error = std::abs(got - want);
  EXPECT(std::isfinite(error), "%s[%zu]: got %g, expected %g", tensor, i, got, want);
  return error;
}

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  if (rt.cards()[0].is_hpg()) return test::skip("chunked FP16 XMX GDN requires Xe2");
  ze::Library lib(rt);
  ze::List list(rt, 0, ze::List::immediate);

  ze_kernel_handle_t k_conv = lib.get(0, "qwen4exp_gdn_chunk", "p_gdn_conv_norm_f16");
  ze_kernel_handle_t k_prep = lib.get(0, "qwen4exp_gdn_chunk", "p_gdn_wy_prep");
  ze_kernel_handle_t k_state = lib.get(0, "qwen4exp_gdn_chunk", "p_gdn_state_recur");
  ze_kernel_handle_t k_intra = lib.get(0, "qwen4exp_gdn_chunk", "p_gdn_intra_out");
  ze_kernel_handle_t k_recur = lib.get(0, "qwen4exp_gdn", "p_gdn_recur");
  ze_kernel_handle_t k_out = lib.get(0, "qwen4exp_prompt", "p_gdn_out");

  // 1. Fused p_gdn_conv_norm_f16 + multi-run WY plans (unaligned row0, boundary lengths, g=-120 resets, 1:3 head ratio)
  // vs FP64 scalar conv + SiLU + L2-norm + delta rule + fused gate/norm, plus single-run vs packed bit-exact parity.
  {
    constexpr uint32_t D = Q_GDN_D, keys = 2, heads = 6, nch = (2 * keys + heads) * D;
    constexpr uint32_t rows = 208, slots = 5, max_chunks = (rows + 63) / 64 + PROMPT_MAX_RUNS;
    constexpr uint64_t stride = heads * D * D + 16, conv_stride = Q_GDN_HIST * nch;
    auto floats = [&](size_t n) { return static_cast<float *>(rt.alloc_host(n * sizeof(float))); };
    auto halfs = [&](size_t n) { return static_cast<uint16_t *>(rt.alloc_host(n * sizeof(uint16_t))); };
    float *m = floats(rows * nch), *w_conv = floats(nch * Q_GDN_CONV), *conv_st = floats(slots * conv_stride);
    float *gb = floats(rows * 2 * heads), *gam = floats(heads * max_chunks * 128), *norm = floats(D);
    float *state = floats(slots * stride);
    uint16_t *u16 = halfs(rows * nch), *wu16 = halfs(rows * 2 * heads * D), *kt16 = halfs(keys * max_chunks * D * 64);
    uint16_t *z16 = halfs(rows * heads * D), *raw16 = halfs(rows * heads * D), *o16 = halfs(rows * heads * D);
    auto *runs = static_cast<PromptPlan *>(rt.alloc_host(PROMPT_MAX_RUNS * sizeof(PromptPlan)));

    std::mt19937 rng(7301);
    std::uniform_real_distribution<float> random(-1.0f, 1.0f);
    for (uint32_t i = 0; i < rows * nch; i++) m[i] = random(rng);
    for (uint32_t i = 0; i < nch * Q_GDN_CONV; i++) w_conv[i] = 0.5f * random(rng);
    for (uint32_t i = 0; i < slots * conv_stride; i++) conv_st[i] = random(rng);
    for (uint32_t i = 0; i < rows * heads * D; i++) z16[i] = ggml_fp32_to_fp16(random(rng));
    for (uint32_t d = 0; d < D; d++) norm[d] = 0.5f + 0.5f * random(rng);
    for (uint32_t t = 0; t < rows; t++) {
      for (uint32_t h = 0; h < heads; h++) {
        gb[t * 2 * heads + h] = t % 73 == 41 ? -120.0f : -0.03f * (1 + random(rng));
        gb[t * 2 * heads + heads + h] = (1 + random(rng)) * 0.5f;
      }
    }
    for (uint32_t i = 0; i < slots * stride; i++) state[i] = random(rng);
    std::vector<float> init_state(state, state + slots * stride);
    std::vector<double> ref(state, state + slots * stride);

    auto check = [&](const char *label) {
      std::fill_n(o16, rows * heads * D, (uint16_t)0x7e00);
      std::vector<double> u_ref((size_t)rows * nch, 0.0), out(rows * heads * D, 0.0);
      std::vector<bool> active(rows, false);
      uint32_t max_n = 0;
      for (uint32_t r = 0; r < PROMPT_MAX_RUNS; r++) {
        const auto &p = runs[r];
        max_n = std::max(max_n, p.n);
        for (uint32_t lt = 0; lt < p.n; lt++) {
          const uint32_t t = p.row0 + lt, pos = p.pos0 + lt;
          active[t] = true;
          for (uint32_t h = 0; h < 2 * keys + heads; h++) {
            double ss_u = 0.0;
            for (uint32_t d = 0; d < D; d++) {
              const uint32_t ch = h * D + d;
              double acc = 0.0;
              for (uint32_t j = 0; j < Q_GDN_CONV; j++) {
                const uint32_t back = Q_GDN_HIST - j;
                double mv = lt >= back ? m[(size_t)(t - back) * nch + ch]
                                       : conv_st[(size_t)p.slot * conv_stride +
                                                 ((pos + Q_GDN_HIST - back) % Q_GDN_HIST) * nch + ch];
                acc += w_conv[ch * Q_GDN_CONV + j] * mv;
              }
              double val = acc / (1.0 + std::exp(-acc));
              u_ref[(size_t)t * nch + ch] = val;
              ss_u += val * val;
            }
            if (h < 2 * keys) {
              double inv_u = 1.0 / std::sqrt(ss_u + Q_EPS);
              for (uint32_t d = 0; d < D; d++) u_ref[(size_t)t * nch + h * D + d] *= inv_u;
            }
          }
          for (uint32_t h = 0; h < heads; h++) {
            const double *q = u_ref.data() + (size_t)t * nch + (h % keys) * D, *k = q + keys * D;
            double decay = std::exp((double)gb[t * 2 * heads + h]), beta = gb[t * 2 * heads + heads + h];
            double raw_row[D], ss = 0.0;
            for (uint32_t c = 0; c < D; c++) {
              double *s = ref.data() + p.slot * stride + (h * D + c) * D;
              double sk = 0, sq = 0;
              for (uint32_t d = 0; d < D; d++) sk += s[d] * k[d];
              double delta = beta * (u_ref[(size_t)t * nch + (2 * keys + h) * D + c] - decay * sk);
              for (uint32_t d = 0; d < D; d++) {
                s[d] = decay * s[d] + k[d] * delta;
                sq += q[d] * s[d];
              }
              raw_row[c] = sq / std::sqrt((double)D);
              ss += raw_row[c] * raw_row[c];
            }
            double inv = 1.0 / std::sqrt(ss / (double)D + Q_EPS);
            for (uint32_t c = 0; c < D; c++) {
              double zf = (double)ggml_fp16_to_fp32(z16[(t * heads + h) * D + c]);
              double sig = 1.0 / (1.0 + std::exp(-zf));
              out[(t * heads + h) * D + c] = raw_row[c] * inv * norm[c] * sig;
            }
          }
        }
      }
      uint64_t wu_stride = rows;
      uint32_t nchunks = (max_n + 63) / 64;
      list.launch(k_conv, {m, w_conv, conv_st, conv_stride, keys, heads, runs, u16},
                  2 * keys + heads, nchunks, PROMPT_MAX_RUNS, 64);
      list.launch(k_prep, {u16, nch, gb, keys, heads, runs, wu16, wu_stride, kt16, gam, max_chunks},
                  heads, nchunks, PROMPT_MAX_RUNS, 128);
      list.launch(k_state, {u16, nch, wu16, wu_stride, state, stride, keys, heads, runs, raw16, kt16, gam, max_chunks},
                  heads, D / 32, PROMPT_MAX_RUNS, 64);
      list.launch(k_intra, {u16, nch, gb, wu16, wu_stride, keys, heads, runs, raw16, z16, norm, o16},
                  heads, nchunks, PROMPT_MAX_RUNS, 64);
      list.synchronize();
      double max_out = 0.0, max_state = 0.0;
      for (uint32_t t = 0; t < rows; t++) {
        if (!active[t]) {
          for (uint32_t i = 0; i < heads * D; i++)
            EXPECT(o16[t * heads * D + i] == 0x7e00, "%s: write to inactive row %u", label, t);
          continue;
        }
        for (uint32_t i = 0; i < heads * D; i++) {
          size_t idx = (size_t)t * heads * D + i;
          max_out = std::max(max_out, abs_error(ggml_fp16_to_fp32(o16[idx]), out[idx], "o16", idx));
        }
      }
      for (size_t i = 0; i < ref.size(); i++) max_state = std::max(max_state, abs_error(state[i], ref[i], "state", i));
      EXPECT(max_out < 5e-3 && max_state < 5e-3, "%s: max_o16=%.3e max_state=%.3e", label, max_out, max_state);
    };

    runs[0] = {127, 32, 3, 0};
    runs[1] = {65, 8, 2, 127};
    runs[2] = {1, 0, 1, 192};
    runs[3] = {};
    check("multi_run_1");
    {
      // Running runs[1] alone from row0 = 0 with a smaller wu_stride must match packed multi_run_1 bit for bit.
      constexpr uint32_t n = 65, r0 = 127, slot = 2, sole_T = 128;
      std::vector<uint16_t> packed_o16(o16 + (size_t)r0 * heads * D, o16 + (size_t)(r0 + n) * heads * D);
      std::vector<float> packed_state(state + (size_t)slot * stride, state + (size_t)(slot + 1) * stride);
      float *m1 = floats(sole_T * nch), *gb1 = floats(sole_T * 2 * heads), *state1 = floats(slots * stride);
      uint16_t *u1 = halfs(sole_T * nch), *z1 = halfs(sole_T * heads * D), *wu1 = halfs(sole_T * 2 * heads * D);
      uint16_t *raw1 = halfs(sole_T * heads * D), *o16_1 = halfs(sole_T * heads * D);
      auto *run1 = static_cast<PromptPlan *>(rt.alloc_host(PROMPT_MAX_RUNS * sizeof(PromptPlan)));
      std::memcpy(m1, m + (size_t)r0 * nch, (size_t)n * nch * sizeof(float));
      std::memcpy(gb1, gb + (size_t)r0 * 2 * heads, (size_t)n * 2 * heads * sizeof(float));
      std::memcpy(z1, z16 + (size_t)r0 * heads * D, (size_t)n * heads * D * sizeof(uint16_t));
      std::memcpy(state1, init_state.data(), slots * stride * sizeof(float));
      std::fill_n(o16_1, n * heads * D, (uint16_t)0x7e00);
      run1[0] = {n, 8, slot, 0};
      for (uint32_t i = 1; i < PROMPT_MAX_RUNS; i++) run1[i] = {};
      uint64_t sole_stride = sole_T;
      uint32_t sole_chunks = (n + 63) / 64, sole_max_chunks = sole_chunks + PROMPT_MAX_RUNS;
      list.launch(k_conv, {m1, w_conv, conv_st, conv_stride, keys, heads, run1, u1},
                  2 * keys + heads, sole_chunks, 1, 64);
      list.launch(k_prep, {u1, nch, gb1, keys, heads, run1, wu1, sole_stride, kt16, gam, sole_max_chunks},
                  heads, sole_chunks, 1, 128);
      list.launch(k_state, {u1, nch, wu1, sole_stride, state1, stride, keys, heads, run1, raw1, kt16, gam,
                            sole_max_chunks},
                  heads, D / 32, 1, 64);
      list.launch(k_intra, {u1, nch, gb1, wu1, sole_stride, keys, heads, run1, raw1, z1, norm, o16_1},
                  heads, sole_chunks, 1, 64);
      list.synchronize();
      EXPECT(std::memcmp(o16_1, packed_o16.data(), packed_o16.size() * sizeof(uint16_t)) == 0,
             "alone_vs_packed: o16 differs");
      EXPECT(std::memcmp(state1 + (size_t)slot * stride, packed_state.data(), packed_state.size() * sizeof(float)) == 0,
             "alone_vs_packed: state differs");
      for (void *p : {(void *)run1, (void *)o16_1, (void *)raw1, (void *)wu1, (void *)z1, (void *)u1, (void *)state1,
                      (void *)gb1, (void *)m1})
        rt.free(p);
    }
    runs[0] = {64, 73, 2, 0};
    runs[1] = {129, 159, 3, 64};
    runs[2] = {7, 1, 1, 193};
    runs[3] = {};
    check("multi_run_2");
    for (void *p : {(void *)runs, (void *)o16, (void *)raw16, (void *)state, (void *)norm, (void *)z16, (void *)gam,
                    (void *)kt16, (void *)wu16, (void *)u16, (void *)gb, (void *)conv_st, (void *)w_conv, (void *)m})
      rt.free(p);
  }

  // 2. Full 3.8 FN 2-card per-card shape (T = 4095, nkh = 8, nvh = 24, D = 128) against p_gdn_recur + p_gdn_out,
  // plus bitwise determinism across repeated FP16 WY runs.
  {
    constexpr uint32_t T = 4095, D = Q_GDN_D, nkh = 8, nvh = 24, nch = (2 * nkh + nvh) * D;
    constexpr uint32_t chunks = (T + 63) / 64;
    constexpr uint64_t S_elems = (uint64_t)nvh * D * D;
    float *d_u = static_cast<float *>(rt.alloc_device(0, (size_t)T * nch * 4));
    uint16_t *d_u16 = static_cast<uint16_t *>(rt.alloc_device(0, (size_t)T * nch * 2));
    float *d_gb = static_cast<float *>(rt.alloc_device(0, (size_t)T * 2 * nvh * 4));
    uint16_t *d_wu16 = static_cast<uint16_t *>(rt.alloc_device(0, (size_t)T * 2 * nvh * D * 2));
    uint16_t *d_kt16 = static_cast<uint16_t *>(rt.alloc_device(0, (size_t)nkh * chunks * D * 64 * 2));
    float *d_gam = static_cast<float *>(rt.alloc_device(0, (size_t)nvh * chunks * 128 * 4));
    float *d_z = static_cast<float *>(rt.alloc_device(0, (size_t)T * nvh * D * 4));
    uint16_t *d_z16 = static_cast<uint16_t *>(rt.alloc_device(0, (size_t)T * nvh * D * 2));
    float *d_norm = static_cast<float *>(rt.alloc_device(0, D * 4));
    float *d_S_ref = static_cast<float *>(rt.alloc_device(0, S_elems * 4));
    float *d_S_wy = static_cast<float *>(rt.alloc_device(0, S_elems * 4));
    float *d_S_wy2 = static_cast<float *>(rt.alloc_device(0, S_elems * 4));
    float *d_raw_ref = static_cast<float *>(rt.alloc_device(0, (size_t)T * nvh * D * 4));
    uint16_t *d_raw16_wy = static_cast<uint16_t *>(rt.alloc_device(0, (size_t)T * nvh * D * 2));
    uint16_t *d_o16_ref = static_cast<uint16_t *>(rt.alloc_device(0, (size_t)T * nvh * D * 2));
    uint16_t *d_o16_wy = static_cast<uint16_t *>(rt.alloc_device(0, (size_t)T * nvh * D * 2));
    uint16_t *d_o16_wy2 = static_cast<uint16_t *>(rt.alloc_device(0, (size_t)T * nvh * D * 2));
    auto *runs = static_cast<PromptPlan *>(rt.alloc_host(PROMPT_MAX_RUNS * sizeof(PromptPlan)));
    runs[0] = {T, 0, 0, 0};

    std::vector<float> h_u((size_t)T * nch), h_gb((size_t)T * 2 * nvh), h_S(S_elems);
    std::vector<float> h_z((size_t)T * nvh * D), h_norm(D);
    std::vector<uint16_t> h_u16((size_t)T * nch), h_z16((size_t)T * nvh * D);
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> random(-1.0f, 1.0f);
    for (float &x : h_u) x = random(rng);
    for (float &x : h_z) x = random(rng);
    for (float &x : h_norm) x = 0.5f + 0.5f * random(rng);
    for (uint32_t t = 0; t < T; t++) {
      for (uint32_t h = 0; h < 2 * nkh; h++) {
        float *v = h_u.data() + (size_t)t * nch + h * D;
        double ss = 0;
        for (uint32_t d = 0; d < D; d++) ss += (double)v[d] * v[d];
        for (uint32_t d = 0; d < D; d++) v[d] /= std::sqrt(ss);
      }
      for (uint32_t h = 0; h < nvh; h++) {
        h_gb[(size_t)t * 2 * nvh + h] = (t % 500 == 123) ? -120.0f : -0.02f * (1 + random(rng));
        h_gb[(size_t)t * 2 * nvh + nvh + h] = 0.5f * (1 + random(rng));
      }
    }
    for (size_t i = 0; i < h_u.size(); i++) h_u16[i] = ggml_fp32_to_fp16(h_u[i]);
    for (size_t i = 0; i < h_z.size(); i++) h_z16[i] = ggml_fp32_to_fp16(h_z[i]);
    for (float &x : h_S) x = 0.05f * random(rng);

    list.copy(d_u, h_u.data(), h_u.size() * 4);
    list.copy(d_u16, h_u16.data(), h_u16.size() * 2);
    list.copy(d_gb, h_gb.data(), h_gb.size() * 4);
    list.copy(d_z, h_z.data(), h_z.size() * 4);
    list.copy(d_z16, h_z16.data(), h_z16.size() * 2);
    list.copy(d_norm, h_norm.data(), h_norm.size() * 4);
    list.copy(d_S_ref, h_S.data(), h_S.size() * 4);
    list.copy(d_S_wy, h_S.data(), h_S.size() * 4);
    list.copy(d_S_wy2, h_S.data(), h_S.size() * 4);
    list.barrier();
    uint64_t wu_stride = T;
    list.launch(k_recur, {d_u, nch, d_gb, d_S_ref, S_elems, nkh, nvh, runs, d_raw_ref}, nvh * 8, 1, 1, 64);
    list.launch(k_out, {d_raw_ref, d_z, d_norm, nvh, runs, d_o16_ref}, nvh, T, 1, D);
    list.launch(k_prep, {d_u16, nch, d_gb, nkh, nvh, runs, d_wu16, wu_stride, d_kt16, d_gam, chunks},
                nvh, chunks, 1, 128);
    list.launch(k_state, {d_u16, nch, d_wu16, wu_stride, d_S_wy, S_elems, nkh, nvh, runs, d_raw16_wy, d_kt16,
                          d_gam, chunks},
                nvh, D / 32, 1, 64);
    list.launch(k_intra, {d_u16, nch, d_gb, d_wu16, wu_stride, nkh, nvh, runs, d_raw16_wy, d_z16, d_norm, d_o16_wy},
                nvh, chunks, 1, 64);
    list.barrier();
    list.launch(k_prep, {d_u16, nch, d_gb, nkh, nvh, runs, d_wu16, wu_stride, d_kt16, d_gam, chunks},
                nvh, chunks, 1, 128);
    list.launch(k_state, {d_u16, nch, d_wu16, wu_stride, d_S_wy2, S_elems, nkh, nvh, runs, d_raw16_wy, d_kt16,
                          d_gam, chunks},
                nvh, D / 32, 1, 64);
    list.launch(k_intra, {d_u16, nch, d_gb, d_wu16, wu_stride, nkh, nvh, runs, d_raw16_wy, d_z16, d_norm, d_o16_wy2},
                nvh, chunks, 1, 64);
    list.synchronize();

    std::vector<uint16_t> o16_ref((size_t)T * nvh * D), o16_wy((size_t)T * nvh * D), o16_wy2((size_t)T * nvh * D);
    std::vector<float> s_ref(S_elems), s_wy(S_elems), s_wy2(S_elems);
    list.copy(o16_ref.data(), d_o16_ref, o16_ref.size() * 2);
    list.copy(o16_wy.data(), d_o16_wy, o16_wy.size() * 2);
    list.copy(o16_wy2.data(), d_o16_wy2, o16_wy2.size() * 2);
    list.copy(s_ref.data(), d_S_ref, s_ref.size() * 4);
    list.copy(s_wy.data(), d_S_wy, s_wy.size() * 4);
    list.copy(s_wy2.data(), d_S_wy2, s_wy2.size() * 4);
    list.synchronize();

    double max_o16 = 0, max_S = 0;
    for (size_t i = 0; i < o16_ref.size(); i++)
      max_o16 = std::max(max_o16, abs_error(ggml_fp16_to_fp32(o16_wy[i]), ggml_fp16_to_fp32(o16_ref[i]), "o16", i));
    for (size_t i = 0; i < s_ref.size(); i++) max_S = std::max(max_S, abs_error(s_wy[i], s_ref[i], "state", i));
    EXPECT(max_o16 < 5e-3 && max_S < 5e-3, "4095_vs_recur: max_o16=%.3e max_S=%.3e", max_o16, max_S);
    EXPECT(std::memcmp(o16_wy.data(), o16_wy2.data(), o16_wy.size() * 2) == 0, "4095_determinism: o16 differs");
    EXPECT(std::memcmp(s_wy.data(), s_wy2.data(), s_wy.size() * 4) == 0, "4095_determinism: state differs");

    for (void *p : {(void *)runs, (void *)d_u, (void *)d_u16, (void *)d_gb, (void *)d_wu16, (void *)d_kt16,
                    (void *)d_gam, (void *)d_z, (void *)d_z16, (void *)d_norm, (void *)d_S_ref, (void *)d_S_wy,
                    (void *)d_S_wy2, (void *)d_raw_ref, (void *)d_raw16_wy, (void *)d_o16_ref, (void *)d_o16_wy,
                    (void *)d_o16_wy2})
      rt.free(p);
  }
  return 0;
}
