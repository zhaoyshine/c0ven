// Level 3 (docs/TESTING.md): WY-transform chunked TF32 XMX GDN prompt kernels (with fused RMSNorm+gate output)
// match the FP64 scalar delta rule across packed multi-run plans and match p_gdn_recur + p_gdn_out at Qwen4-35B shape.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "ggml.h"
#include "models/qwen4/kernel_sizes.h"
#include "models/qwen4/layout.h"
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
  if (rt.cards()[0].is_hpg()) return test::skip("chunked TF32 GDN requires Xe2");
  ze::Library lib(rt);
  ze::List list(rt, 0, ze::List::immediate);

  ze_kernel_handle_t k_prep = lib.get(0, "qwen4_35b_gdn_chunk", "p_gdn_wy_prep");
  ze_kernel_handle_t k_state = lib.get(0, "qwen4_35b_gdn_chunk", "p_gdn_state_recur");
  ze_kernel_handle_t k_intra = lib.get(0, "qwen4_35b_gdn_chunk", "p_gdn_intra_out");
  ze_kernel_handle_t k_recur = lib.get(0, "qwen4_35b_gdn", "p_gdn_recur");
  ze_kernel_handle_t k_out = lib.get(0, "qwen4_35b_prompt", "p_gdn_out");

  // 1. Multi-run plans (unaligned row0, boundary lengths, g=-120 resets) vs FP64 scalar delta rule + fused gate/norm.
  {
    constexpr uint32_t D = Q_GDN_D, keys = 2, heads = 4, nch = (2 * keys + heads) * D;
    constexpr uint32_t rows = 208, slots = 5, max_chunks = (rows + 63) / 64 + PROMPT_MAX_RUNS;
    constexpr uint64_t stride = heads * D * D + 16;
    auto floats = [&](size_t n) { return static_cast<float *>(rt.alloc_host(n * sizeof(float))); };
    float *u = floats(rows * nch), *gb = floats(rows * 2 * heads), *wu = floats(rows * nch);
    float *kt = floats(keys * max_chunks * D * 64), *gam = floats(heads * max_chunks * 128);
    float *z = floats(rows * heads * D), *norm = floats(D);
    float *state = floats(slots * stride), *raw = floats(rows * heads * D);
    uint16_t *o16 = static_cast<uint16_t *>(rt.alloc_host(rows * heads * D * sizeof(uint16_t)));
    auto *runs = static_cast<PromptPlan *>(rt.alloc_host(PROMPT_MAX_RUNS * sizeof(PromptPlan)));

    std::mt19937 rng(7301);
    std::uniform_real_distribution<float> random(-1.0f, 1.0f);
    for (uint32_t i = 0; i < rows * nch; i++) u[i] = random(rng);
    for (uint32_t i = 0; i < rows * heads * D; i++) z[i] = random(rng);
    for (uint32_t d = 0; d < D; d++) norm[d] = 0.5f + 0.5f * random(rng);
    for (uint32_t t = 0; t < rows; t++) {
      for (uint32_t h = 0; h < 2 * keys; h++) {
        float *v = u + t * nch + h * D;
        double ss = 0;
        for (uint32_t d = 0; d < D; d++) ss += (double)v[d] * v[d];
        for (uint32_t d = 0; d < D; d++) v[d] /= std::sqrt(ss);
      }
      for (uint32_t h = 0; h < heads; h++) {
        gb[t * 2 * heads + h] = t % 73 == 41 ? -120.0f : -0.03f * (1 + random(rng));
        gb[t * 2 * heads + heads + h] = (1 + random(rng)) * 0.5f;
      }
    }
    for (uint32_t i = 0; i < slots * stride; i++) state[i] = random(rng);
    std::vector<double> ref(state, state + slots * stride);

    auto check = [&](const char *label) {
      std::fill_n(o16, rows * heads * D, (uint16_t)0x7e00);
      std::vector<double> out(rows * heads * D, 0.0);
      std::vector<bool> active(rows, false);
      uint32_t max_n = 0;
      for (uint32_t r = 0; r < PROMPT_MAX_RUNS; r++) {
        const auto &p = runs[r];
        max_n = std::max(max_n, p.n);
        for (uint32_t t = p.row0; t < p.row0 + p.n; t++) {
          active[t] = true;
          for (uint32_t h = 0; h < heads; h++) {
            const float *q = u + t * nch + (h % keys) * D, *k = q + keys * D;
            double decay = std::exp((double)gb[t * 2 * heads + h]), beta = gb[t * 2 * heads + heads + h];
            double raw_row[D], ss = 0.0;
            for (uint32_t c = 0; c < D; c++) {
              double *s = ref.data() + p.slot * stride + (h * D + c) * D;
              double sk = 0, sq = 0;
              for (uint32_t d = 0; d < D; d++) sk += s[d] * k[d];
              double delta = beta * (u[t * nch + (2 * keys + h) * D + c] - decay * sk);
              for (uint32_t d = 0; d < D; d++) {
                s[d] = decay * s[d] + k[d] * delta;
                sq += q[d] * s[d];
              }
              raw_row[c] = sq / std::sqrt((double)D);
              ss += raw_row[c] * raw_row[c];
            }
            double inv = 1.0 / std::sqrt(ss / (double)D + Q_EPS);
            for (uint32_t c = 0; c < D; c++) {
              double sig = 1.0 / (1.0 + std::exp(-(double)z[(t * heads + h) * D + c]));
              out[(t * heads + h) * D + c] = raw_row[c] * inv * norm[c] * sig;
            }
          }
        }
      }
      std::fill_n(gam, heads * max_chunks * 128, -1.0f);
      uint64_t wu_stride = rows;
      uint32_t nchunks = (max_n + 63) / 64;
      list.launch(k_prep, {u, nch, gb, keys, heads, runs, wu, wu_stride, kt, gam, max_chunks},
                  heads, nchunks, PROMPT_MAX_RUNS, 128);
      list.launch(k_state, {u, nch, wu, wu_stride, state, stride, keys, heads, runs, raw, kt, gam, max_chunks},
                  heads, D / 32, PROMPT_MAX_RUNS, 128);
      list.launch(k_intra, {u, nch, gb, wu, wu_stride, keys, heads, runs, raw, z, norm, o16},
                  heads, nchunks, PROMPT_MAX_RUNS, 128);
      list.synchronize();
      // The state update needs the product of decays strictly after each token in its own chunk.
      uint32_t chunk = 0;
      for (uint32_t r = 0; r < PROMPT_MAX_RUNS; r++) {
        const auto &p = runs[r];
        for (uint32_t at = 0; at < p.n; at += 64, chunk++) {
          const uint32_t len = std::min(64u, p.n - at);
          for (uint32_t h = 0; h < heads; h++) {
            const float *suffix = gam + (h * max_chunks + chunk) * 128 + 64;
            double product = 1;
            for (uint32_t i = len; i-- > 0;) {
              EXPECT(std::abs(suffix[i] - product) < 1e-5, "%s: chunk %u head %u suffix[%u]: %g vs %g",
                     label, chunk, h, i, suffix[i], product);
              product *= std::exp((double)gb[(p.row0 + at + i) * 2 * heads + h]);
            }
          }
        }
      }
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
    runs[0] = {64, 73, 2, 0};
    runs[1] = {129, 159, 3, 64};
    runs[2] = {7, 1, 1, 193};
    runs[3] = {};
    check("multi_run_2");

    // Identity Q, K and V isolate each column of both halves of the score tile, on even and odd rows.
    std::fill_n(runs, PROMPT_MAX_RUNS, PromptPlan{});
    runs[0] = {64, 0, 0, 0};
    std::fill_n(state, slots * stride, 0.0f);
    std::fill(ref.begin(), ref.end(), 0.0);
    std::fill_n(u, 64 * nch, 0.0f);
    std::fill_n(z, 64 * heads * D, 0.0f);
    std::fill_n(norm, D, 1.0f);
    for (uint32_t t = 0; t < 64; t++) {
      for (uint32_t h = 0; h < 2 * keys + heads; h++) u[t * nch + h * D + t] = 1.0f;
      std::fill_n(gb + t * 2 * heads, heads, 0.0f);
      std::fill_n(gb + t * 2 * heads + heads, heads, 1.0f);
    }
    check("score_tile_columns");

    // Identical unit keys make I + L all ones on and below the diagonal. With V = I and beta = 1,
    // U exposes its inverse: first differences, including across tile boundaries.
    for (uint32_t t = 0; t < 64; t++)
      for (uint32_t h = 0; h < keys; h++) {
        float *k = u + t * nch + (keys + h) * D;
        k[t] = 0.0f;
        k[0] = 1.0f;
      }
    std::fill_n(wu, rows * nch, 2.0f);
    list.launch(k_prep, {u, nch, gb, keys, heads, runs, wu, uint64_t{rows}, kt, gam, max_chunks},
                heads, 1, PROMPT_MAX_RUNS, 128);
    list.synchronize();
    for (uint32_t h = 0; h < heads; h++)
      for (uint32_t t = 0; t < 64; t++) {
        const float *row = wu + ((heads + h) * rows + t) * D;
        for (uint32_t c = 0; c < D; c++) {
          float expected = c == t ? 1.0f : c + 1 == t ? -1.0f : 0.0f;
          EXPECT(row[c] == expected, "inverse head %u U[%u,%u]: %g vs %g", h, t, c, row[c], expected);
        }
      }

    for (void *p : {(void *)runs, (void *)o16, (void *)raw, (void *)state, (void *)norm, (void *)z, (void *)gam, (void *)kt,
                    (void *)wu, (void *)gb, (void *)u})
      rt.free(p);
  }

  // 2. Qwen4-35B per-card shape on two cards (T = 4095, nkh = 8, nvh = 16, D = 128) against p_gdn_recur + p_gdn_out.
  {
    constexpr uint32_t T = 4095, D = Q_GDN_D, nkh = 8, nvh = 16, nch = (2 * nkh + nvh) * D;
    constexpr uint32_t chunks = (T + 63) / 64;
    constexpr uint64_t S_elems = (uint64_t)nvh * D * D;
    float *d_u = static_cast<float *>(rt.alloc_device(0, (size_t)T * nch * 4));
    float *d_gb = static_cast<float *>(rt.alloc_device(0, (size_t)T * 2 * nvh * 4));
    float *d_wu = static_cast<float *>(rt.alloc_device(0, (size_t)T * nch * 4));
    float *d_kt = static_cast<float *>(rt.alloc_device(0, (size_t)nkh * chunks * D * 64 * 4));
    float *d_gam = static_cast<float *>(rt.alloc_device(0, (size_t)nvh * chunks * 128 * 4));
    float *d_z = static_cast<float *>(rt.alloc_device(0, (size_t)T * nvh * D * 4));
    float *d_norm = static_cast<float *>(rt.alloc_device(0, D * 4));
    float *d_S_ref = static_cast<float *>(rt.alloc_device(0, S_elems * 4));
    float *d_S_wy = static_cast<float *>(rt.alloc_device(0, S_elems * 4));
    float *d_raw_ref = static_cast<float *>(rt.alloc_device(0, (size_t)T * nvh * D * 4));
    float *d_raw_wy = static_cast<float *>(rt.alloc_device(0, (size_t)T * nvh * D * 4));
    uint16_t *d_o16_ref = static_cast<uint16_t *>(rt.alloc_device(0, (size_t)T * nvh * D * 2));
    uint16_t *d_o16_wy = static_cast<uint16_t *>(rt.alloc_device(0, (size_t)T * nvh * D * 2));
    auto *runs = static_cast<PromptPlan *>(rt.alloc_host(PROMPT_MAX_RUNS * sizeof(PromptPlan)));
    runs[0] = {T, 0, 0, 0};

    std::vector<float> h_u((size_t)T * nch), h_gb((size_t)T * 2 * nvh), h_S(S_elems);
    std::vector<float> h_z((size_t)T * nvh * D), h_norm(D);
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
    for (float &x : h_S) x = 0.05f * random(rng);

    list.copy(d_u, h_u.data(), h_u.size() * 4);
    list.copy(d_gb, h_gb.data(), h_gb.size() * 4);
    list.copy(d_z, h_z.data(), h_z.size() * 4);
    list.copy(d_norm, h_norm.data(), h_norm.size() * 4);
    list.copy(d_S_ref, h_S.data(), h_S.size() * 4);
    list.copy(d_S_wy, h_S.data(), h_S.size() * 4);
    list.barrier();
    uint64_t wu_stride = T;
    list.launch(k_recur, {d_u, nch, d_gb, d_S_ref, S_elems, nkh, nvh, runs, d_raw_ref}, nvh * 8, 1, 1, 64);
    list.launch(k_out, {d_raw_ref, d_z, d_norm, nvh, runs, d_o16_ref}, nvh, T, 1, D);
    list.launch(k_prep, {d_u, nch, d_gb, nkh, nvh, runs, d_wu, wu_stride, d_kt, d_gam, chunks}, nvh, chunks, 1, 128);
    list.launch(k_state, {d_u, nch, d_wu, wu_stride, d_S_wy, S_elems, nkh, nvh, runs, d_raw_wy, d_kt, d_gam, chunks},
                nvh, D / 32, 1, 128);
    list.launch(k_intra, {d_u, nch, d_gb, d_wu, wu_stride, nkh, nvh, runs, d_raw_wy, d_z, d_norm, d_o16_wy},
                nvh, chunks, 1, 128);
    list.synchronize();

    std::vector<uint16_t> o16_ref((size_t)T * nvh * D), o16_wy((size_t)T * nvh * D);
    std::vector<float> s_ref(S_elems), s_wy(S_elems);
    list.copy(o16_ref.data(), d_o16_ref, o16_ref.size() * 2);
    list.copy(o16_wy.data(), d_o16_wy, o16_wy.size() * 2);
    list.copy(s_ref.data(), d_S_ref, s_ref.size() * 4);
    list.copy(s_wy.data(), d_S_wy, s_wy.size() * 4);
    list.synchronize();

    double max_o16 = 0, max_S = 0;
    for (size_t i = 0; i < o16_ref.size(); i++)
      max_o16 = std::max(max_o16, abs_error(ggml_fp16_to_fp32(o16_wy[i]), ggml_fp16_to_fp32(o16_ref[i]), "o16", i));
    for (size_t i = 0; i < s_ref.size(); i++) max_S = std::max(max_S, abs_error(s_wy[i], s_ref[i], "state", i));
    EXPECT(max_o16 < 5e-3 && max_S < 5e-3, "4095_vs_recur: max_o16=%.3e max_S=%.3e", max_o16, max_S);

    for (void *p : {(void *)runs, (void *)d_u, (void *)d_gb, (void *)d_wu, (void *)d_kt, (void *)d_gam, (void *)d_z,
                    (void *)d_norm, (void *)d_S_ref, (void *)d_S_wy, (void *)d_raw_ref, (void *)d_raw_wy,
                    (void *)d_o16_ref, (void *)d_o16_wy})
      rt.free(p);
  }
  return 0;
}
