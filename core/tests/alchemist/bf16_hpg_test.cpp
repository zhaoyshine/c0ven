// The BF16 products and hc_up_mix on sub-group block reads (bf16_hpg.cl, hc_up_mix_hpg.cl) against the XMX kernels
// they stand in for: the shapes the decode step, the draft layer and the MTP pass launch, the rows and K that bound
// each kernel's two paths, and the accuracy of both against an FP64 sum.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "models/qwen4exp/alchemist/bf16_hpg.h"
#include "models/qwen4exp/alchemist/pref.h"
#include "models/qwen4exp/kernel_sizes.h"
#include "models/qwen4exp/layout.h"
#include "step.h"
#include "tests/test_util.h"
#include "ze/library.h"

using namespace engine;

namespace {

uint16_t to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return (uint16_t)((u + (0x7fffu + ((u >> 16) & 1))) >> 16);
}

float from_bf16(uint16_t x) {
  const uint32_t u = (uint32_t)x << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

// A product the decode step, the draft layer or the MTP pass launches.
struct Case {
  const char *name;
  uint32_t rows, K;
  uint32_t post_rows;  // the rows post applies to; rows for a plain product
  uint32_t mode;
  float scale;
  bool yb;
  uint32_t y_stride;  // 0: rows
  uint32_t ks;        // the upstream ksplit; 0 for the rule its other products take
  bool real;          // one of the model's 14 products, not a bound
};

// A shape's error against the FP64 sum: the root mean square, and the largest absolute error.
struct Err {
  double rms = 0.0, max = 0.0;
  size_t n = 0;
};

uint64_t fnv1a(const void *p, size_t n) {
  uint64_t h = 1469598103934665603ull;
  const auto *b = static_cast<const unsigned char *>(p);
  for (size_t i = 0; i < n; i++) {
    h ^= b[i];
    h *= 1099511628211ull;
  }
  return h;
}

// The post the kernels apply to a row's sum (bf16_post in bf16_hpg.cl), in FP64.
long double post_ld(long double v, uint32_t r, uint32_t post_rows, long double scale, uint32_t mode) {
  if (r < post_rows) {
    v *= scale;
    if (mode == 1) v = v / (1.0L + expl(-v));
    if (mode == 2) v = 1.0L / (1.0L + expl(-v));
  }
  return v;
}

void add_err(Err &e, double want, float got) {
  const double d = (double)got - want;
  e.rms += d * d;
  if (std::fabs(d) > e.max) e.max = std::fabs(d);
  e.n++;
}

void finish(Err &e) { e.rms = std::sqrt(e.rms / (double)e.n); }

// The float a caller's padding holds: any value the kernel had no business writing differs from it.
const float kPad = -1.2345678e30f;

}  // namespace

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  const uint32_t card = 0;
  ze::List L(rt, card, ze::List::immediate);
  int failures = 0;

  const bool pref = alchemist_pref_on();
  const bool hpg = rt.cards()[card].is_hpg();
  if (pref != alchemist_pref_parse(std::getenv("ALCHEMIST_PREF_ON"))) {
    std::printf("FAIL alchemist_pref_on\n");
    return 1;
  }
  std::printf("bf16_hpg: ALCHEMIST_PREF_ON %d\n", (int)pref);

  // The 14 products: hc_down's 324 rows and the other seven of 1024 or fewer take mv_bf16_ks_hpg, the seven past 1024
  // mv_bf16_hpg. The row counts and K are the model's (core/models/qwen4exp).
  const Case cases[] = {
      {"hc_down", Q_HC_LR + Q_HC, Q_HC * Q_EMBD, Q_HC_LR, 1u, 0.25f, true, 0, 8u, true},
      {"router", 513, Q_EMBD, 513, 0u, 1.0f, false, 0, 0u, true},
      {"ab", 48, Q_EMBD, 48, 0u, 1.0f, false, 0, 0u, true},
      {"idx_w", 640, Q_EMBD, 640, 0u, 1.0f, false, 0, 0u, true},
      {"df_akp", 640, Q_EMBD, 640, 0u, 1.0f, false, 0, 0u, true},
      {"df_mkp", 640, Q_EMBD, 640, 0u, 1.0f, false, 0, 0u, true},
      {"df_kv", 1024, Q_EMBD, 1024, 0u, 1.0f, false, 0, 0u, true},
      {"ple_k", Q_HC * Q_EMBD, Q_EMBD, Q_HC * Q_EMBD, 0u, 1.0f, false, 0, 0u, true},
      {"ple_v", Q_EMBD, Q_EMBD, Q_EMBD, 0u, 1.0f, false, 0, 0u, true},
      {"df_fc", Q_EMBD, DF_FEAT, Q_EMBD, 0u, 1.0f, false, 0, 0u, true},
      {"df_qkv", 3072, Q_EMBD, 3072, 0u, 1.0f, false, 0, 0u, true},
      {"df_o", Q_EMBD, 2048, Q_EMBD, 0u, 1.0f, false, 0, 0u, true},
      {"df_gu", 7680, Q_EMBD, 7680, 0u, 1.0f, false, 0, 0u, true},
      {"df_down", Q_EMBD, 3840, Q_EMBD, 0u, 1.0f, false, 0, 0u, true},
      // The rows either side of each kernel's bounds, and the MTP pass's mix (320 of W's rows into rows 324 apart).
      {"rows_1", 1, 2560, 1, 0u, 1.0f, false, 0, 0u, false},
      {"rows_7", 7, 2560, 7, 2u, 0.5f, true, 0, 0u, false},
      {"rows_8", 8, 2560, 8, 1u, 0.5f, true, 0, 0u, false},
      {"rows_9", 9, 2560, 9, 0u, 1.0f, false, 0, 0u, false},
      {"rows_1024", 1024, 2560, 1024, 0u, 1.0f, false, 0, 0u, false},
      {"rows_1023", 1023, 2560, 1023, 0u, 1.0f, false, 0, 0u, false},
      {"rows_1025", 1025, 2560, 1025, 0u, 1.0f, false, 0, 0u, false},
      {"rows_1026", 1026, 2560, 1026, 0u, 1.0f, false, 0, 0u, false},
      {"rows_1025_k64", 1025, 64, 1025, 0u, 1.0f, false, 0, 0u, false},
      {"rows_320_stride", Q_HC_LR, Q_HC * Q_EMBD, Q_HC_LR, 1u, 0.25f, true, Q_HC_LR + Q_HC, 8u, false},
      {"k320", 300, Q_HC_LR, 300, 0u, 1.0f, false, 0, 0u, false},
      {"k64", 300, 64, 300, 0u, 1.0f, false, 0, 0u, false},
  };

  auto *plan = static_cast<StepPlan *>(rt.alloc_host(sizeof(StepPlan)));
  std::memset(plan, 0, sizeof(StepPlan));
  auto *dPlan = static_cast<StepPlan *>(rt.alloc_device(card, sizeof(StepPlan)));
  const uint32_t *nrows = &dPlan->nrows;
  // The list's width is the step's rows.
  auto ntok_of_plan = [&]() { return plan->nrows ? plan->nrows : 1u; };
  std::mt19937 rng(20261210);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  // The 14 products' samples together: the sum of squares each path's error made over them.
  Err real_ref, real_new;

  for (const Case &cs : cases) {
    const uint32_t rows = cs.rows, K = cs.K, stride = cs.y_stride ? cs.y_stride : rows;
    // The ksplit the upstream branch of the call site passes: 8 for hc_down and the MTP pass's mix, else its rule.
    const uint32_t ref_ks = cs.ks ? cs.ks : (rows < 128 ? 16u : 4u);
    std::vector<uint16_t> W((size_t)rows * K);
    std::vector<float> xf((size_t)STEP_MAX_ROWS * K);
    std::vector<uint16_t> xb(xf.size());
    for (auto &v : W) v = to_bf16(normal(rng) * 0.05f);
    for (auto &v : xf) v = normal(rng);
    for (size_t i = 0; i < xf.size(); i++) xb[i] = to_bf16(xf[i]);

    auto *dW = static_cast<uint16_t *>(rt.alloc_device(card, W.size() * 2));
    auto *dXb = static_cast<uint16_t *>(rt.alloc_device(card, xb.size() * 2));
    auto *dRef = static_cast<float *>(rt.alloc_device(card, (size_t)STEP_MAX_ROWS * stride * 4));
    auto *dNew = static_cast<float *>(rt.alloc_device(card, (size_t)STEP_MAX_ROWS * stride * 4));
    auto *dRaw = static_cast<float *>(rt.alloc_device(card, (size_t)STEP_MAX_ROWS * stride * 4));
    auto *dRefYb = static_cast<uint16_t *>(rt.alloc_device(card, (size_t)STEP_MAX_ROWS * cs.post_rows * 2));
    auto *dNewYb = static_cast<uint16_t *>(rt.alloc_device(card, (size_t)STEP_MAX_ROWS * cs.post_rows * 2));
    auto *dRawNew = static_cast<float *>(rt.alloc_device(card, (size_t)STEP_MAX_ROWS * stride * 4));
    L.copy(dW, W.data(), W.size() * 2);
    L.copy(dXb, xb.data(), xb.size() * 2);
    L.synchronize();

    auto upstream = [&](float *y, uint32_t y_stride, uint32_t mode, float scale, uint32_t post, uint16_t *yb) {
      L.launch(lib.get(card, "common", "mv_xmx_bf16"),
               {dW, rows, K, K, dXb, nrows, y, y_stride, mode, scale, post, ref_ks, yb}, (rows + 15) / 16, 1, 1,
               16 * ref_ks);
    };
    // The call site's choice (model.cpp's bf16mv): the fork's kernel with the switch on, the upstream one otherwise.
    // The list's width is the step's rows, so the module is the build for them.
    auto product = [&](float *y, uint32_t y_stride, uint32_t mode, float scale, uint32_t post, uint16_t *yb) {
      if (pref) {
        alchemist::launch_bf16_hpg(L, [&](const char *name) { return lib.get(card, alchemist::bf16_hpg_module(ntok_of_plan()).c_str(), name); }, dW, rows,
                                   K, dXb, nrows, y, y_stride, mode, scale, post, yb);
      } else {
        upstream(y, y_stride, mode, scale, post, yb);
      }
    };

    for (uint32_t ntok : {1u, 2u, 6u, 8u, 12u}) {
      plan->nrows = ntok;
      L.copy(dPlan, plan, sizeof(StepPlan));
      const size_t ny = (size_t)ntok * stride, nyb = cs.yb ? (size_t)ntok * cs.post_rows : 0;
      std::vector<float> ref(ny), got(ny), raw(ny), rawh(ny);
      std::vector<uint16_t> refb(nyb, 0xffff), gotb(nyb, 0xffff);

      // A row's values end at `rows`; the rest of its stride is the caller's, so a sentinel there must survive.
      const bool padded = stride > rows;
      if (padded) {
        const std::vector<float> pad((size_t)STEP_MAX_ROWS * stride, kPad);
        L.copy(dNew, pad.data(), pad.size() * 4);
        L.copy(dRawNew, pad.data(), pad.size() * 4);
      }

      L.launch(lib.get(card, "common", "mv_xmx_bf16"),
               {dW, rows, K, K, dXb, nrows, dRef, stride, cs.mode, cs.scale, cs.post_rows, ref_ks,
                cs.yb ? dRefYb : nullptr},
               (rows + 15) / 16, 1, 1, 16 * ref_ks);
      product(dNew, stride, cs.mode, cs.scale, cs.post_rows, cs.yb ? dNewYb : nullptr);
      // The same shapes with no post, for the FP64 sum.
      L.launch(lib.get(card, "common", "mv_xmx_bf16"),
               {dW, rows, K, K, dXb, nrows, dRaw, stride, 0u, 1.0f, 0u, ref_ks, (uint16_t *)nullptr},
               (rows + 15) / 16, 1, 1, 16 * ref_ks);
      product(dRawNew, stride, 0u, 1.0f, 0u, nullptr);
      L.copy(ref.data(), dRef, ny * 4);
      L.copy(got.data(), dNew, ny * 4);
      L.copy(raw.data(), dRaw, ny * 4);
      L.copy(rawh.data(), dRawNew, ny * 4);
      if (cs.yb) {
        L.copy(refb.data(), dRefYb, nyb * 2);
        L.copy(gotb.data(), dNewYb, nyb * 2);
      }
      L.synchronize();

      // The FP64 sum of the same weights and activations and the post the kernel owes it, over 32 rows of the shape.
      // The raw pair checks the sum; the posted pair checks scale, silu and sigmoid, on both sides of post_rows.
      Err raw_ref, raw_new, post_ref, post_new;
      const uint32_t sampled = std::min(32u, rows);
      for (uint32_t s = 0; s < sampled; s++) {
        const uint32_t r = sampled == rows ? s : (uint32_t)((uint64_t)s * rows / sampled);
        for (uint32_t t = 0; t < ntok; t++) {
          long double sum = 0.0L;
          for (uint32_t k = 0; k < K; k++)
            sum += (long double)from_bf16(W[(size_t)r * K + k]) * (long double)from_bf16(xb[(size_t)t * K + k]);
          const size_t i = (size_t)t * stride + r;
          add_err(raw_ref, (double)sum, raw[i]);
          add_err(raw_new, (double)sum, rawh[i]);
          const long double posted = post_ld(sum, r, cs.post_rows, cs.scale, cs.mode);
          add_err(post_ref, (double)posted, ref[i]);
          add_err(post_new, (double)posted, got[i]);
        }
      }
      finish(raw_ref);
      finish(raw_new);
      finish(post_ref);
      finish(post_new);

      // yb holds each posted value rounded once more to bf16: the fork may move it by the last bit and no more.
      size_t yb_last = 0, yb_more = 0;
      for (size_t i = 0; i < nyb; i++) {
        const double a = from_bf16(gotb[i]), b = from_bf16(refb[i]);
        const double d = std::fabs(a - b), mag = std::max(std::fabs(a), std::fabs(b));
        if (d == 0.0) continue;
        if (d <= mag / 128.0 * 1.5) yb_last++;
        else yb_more++;
      }

      // Nothing past a row's `rows` values: the padding a stride leaves.
      size_t pad_bad = 0;
      if (padded)
        for (uint32_t t = 0; t < ntok; t++)
          for (uint32_t r = rows; r < stride; r++)
            pad_bad += std::memcmp(&got[(size_t)t * stride + r], &kPad, 4) != 0;

      // A row's own values only: past `rows` a stride holds the caller's padding, which the two launches never agree on.
      size_t diff = 0, yb_diff = 0;
      for (uint32_t t = 0; t < ntok; t++)
        for (uint32_t r = 0; r < rows; r++)
          diff += std::memcmp(&ref[(size_t)t * stride + r], &got[(size_t)t * stride + r], 4) != 0;
      for (size_t i = 0; i < nyb; i++) yb_diff += refb[i] != gotb[i];
      std::printf("%-16s %5ux%-6u T=%-2u fp64 rms %.3e -> %.3e max %.3e -> %.3e | posted %.3e -> %.3e max %.3e -> "
                  "%.3e | y %zu/%zu, yb %zu/%zu (%zu in the last bit)\n",
                  cs.name, rows, K, ntok, raw_ref.rms, raw_new.rms, raw_ref.max, raw_new.max, post_ref.rms,
                  post_new.rms, post_ref.max, post_new.max, diff, (size_t)ntok * rows, yb_diff, nyb, yb_last);
      if (cs.real) {
        real_ref.rms += raw_ref.rms * raw_ref.rms * (double)raw_ref.n;
        real_new.rms += raw_new.rms * raw_new.rms * (double)raw_new.n;
        real_ref.n += raw_ref.n;
        real_new.n += raw_new.n;
      }
      // The scalar sums are not the DPAS ones, so the two differ in the last bits: the fork's rms is within twice the
      // upstream's on every shape (1.9x lower over the 14 products together) and its worst value stays far under 1e-4.
      if (!(raw_new.rms <= 2.0 * raw_ref.rms && raw_new.max < 1e-4)) {
        std::printf("FAIL bf16_hpg %s %ux%u T=%u: rms %.3e against upstream's %.3e, max %.3e\n", cs.name, rows, K, ntok,
                    raw_new.rms, raw_ref.rms, raw_new.max);
        failures++;
      }
      // Post is scale and a monotone activation on the same sums, so its error tracks the sum's. The worst single
      // value of a shape whose K is 64 sits at machine epsilon, where the two orders' maxima differ by chance.
      if (!(post_new.rms <= 2.0 * post_ref.rms && post_new.max <= 3.0 * post_ref.max)) {
        std::printf("FAIL bf16_hpg %s %ux%u T=%u: posted rms %.3e against upstream's %.3e, max %.3e against %.3e\n",
                    cs.name, rows, K, ntok, post_new.rms, post_ref.rms, post_new.max, post_ref.max);
        failures++;
      }
      if (yb_more != 0) {
        std::printf("FAIL bf16_hpg %s %ux%u T=%u: %zu of %zu yb values moved more than the last bit\n", cs.name, rows, K,
                    ntok, yb_more, nyb);
        failures++;
      }
      if (pad_bad != 0) {
        std::printf("FAIL bf16_hpg %s %ux%u T=%u: %zu values past each row's %u written\n", cs.name, rows, K, ntok,
                    pad_bad, rows);
        failures++;
      }
      // hc_down at one row is the upstream kernel's recorded bytes: a change to that kernel or to the branch's
      // arguments moves the hash, which is what the gate-off run is there to catch.
      if (std::strcmp(cs.name, "hc_down") == 0 && ntok == 1 && hpg) {
        const uint64_t h = fnv1a(ref.data(), ny * 4), want = 0x30de59b646990ce5ull;
        if (h != want) {
          std::printf("FAIL bf16_hpg: hc_down's upstream hash %016llx, want %016llx\n", (unsigned long long)h,
                      (unsigned long long)want);
          failures++;
        }
      }
      if (!pref && diff != 0) {
        std::printf("FAIL bf16_hpg %s %ux%u T=%u: the gate-off launch and the reference disagree\n", cs.name, rows, K,
                    ntok);
        failures++;
      }
    }
    for (void *p : {(void *)dW, (void *)dXb, (void *)dRef, (void *)dNew, (void *)dRaw, (void *)dRefYb,
                    (void *)dNewYb, (void *)dRawNew})
      rt.free(p);
  }

  finish(real_ref);
  finish(real_new);
  std::printf("the 14 products: fp64 rms %.3e -> %.3e over %zu values\n", real_ref.rms, real_new.rms, real_new.n);
  if (!(real_new.rms <= real_ref.rms)) {
    std::printf("FAIL bf16_hpg: the 14 products' rms %.3e above upstream's %.3e\n", real_new.rms, real_ref.rms);
    failures++;
  }

  // hc_up_mix_hpg against hc_up_mix_xmx: x, its bf16 and its a8 forms.
  {
    const uint32_t up_rows = Q_EMBD, up_K = Q_HC * Q_HC_LR;
    std::vector<uint16_t> W((size_t)up_rows * up_K), lrb((size_t)STEP_MAX_ROWS * Q_HC_LR);
    std::vector<float> nf((size_t)STEP_MAX_ROWS * Q_HC_DIM);
    for (auto &v : W) v = to_bf16(normal(rng) * 0.05f);
    for (auto &v : lrb) v = to_bf16(normal(rng));
    for (auto &v : nf) v = normal(rng);
    auto *dW = static_cast<uint16_t *>(rt.alloc_device(card, W.size() * 2));
    auto *dLrb = static_cast<uint16_t *>(rt.alloc_device(card, lrb.size() * 2));
    auto *dN = static_cast<float *>(rt.alloc_device(card, nf.size() * 4));
    const size_t nx = (size_t)STEP_MAX_ROWS * Q_EMBD, na8 = (size_t)STEP_MAX_ROWS * (Q_EMBD + Q_EMBD / 8);
    auto *dX0 = static_cast<float *>(rt.alloc_device(card, nx * 4));
    auto *dX1 = static_cast<float *>(rt.alloc_device(card, nx * 4));
    auto *dA0 = static_cast<uint8_t *>(rt.alloc_device(card, na8));
    auto *dA1 = static_cast<uint8_t *>(rt.alloc_device(card, na8));
    auto *dB0 = static_cast<uint16_t *>(rt.alloc_device(card, nx * 2));
    auto *dB1 = static_cast<uint16_t *>(rt.alloc_device(card, nx * 2));
    L.copy(dW, W.data(), W.size() * 2);
    L.copy(dLrb, lrb.data(), lrb.size() * 2);
    L.copy(dN, nf.data(), nf.size() * 4);
    L.synchronize();

    for (uint32_t ntok : {1u, 2u, 6u, 8u, 12u}) {
      plan->nrows = ntok;
      L.copy(dPlan, plan, sizeof(StepPlan));
      const size_t n = (size_t)ntok * Q_EMBD, na = (size_t)ntok * (Q_EMBD + Q_EMBD / 8);
      std::vector<float> x0(n), x1(n);
      std::vector<uint16_t> b0(n), b1(n);
      std::vector<uint8_t> a0(na), a1(na);
      L.launch(lib.get(card, ntok <= STEP_NARROW_ROWS ? "qwen4exp_r8" : "qwen4exp", "hc_up_mix_xmx"),
               {dW, dLrb, dN, dPlan, dX0, dA0, dB0}, Q_EMBD / 32, 1, 1, 128);
      if (pref) {
        alchemist::launch_hc_up_mix_hpg(L, [&](const char *name) { return lib.get(card, "qwen4exp_hc_up_hpg", name); },
                                        dW, dLrb, dN, dPlan, dX1, dA1, dB1, Q_HC * Q_EMBD);
      } else {
        L.launch(lib.get(card, ntok <= STEP_NARROW_ROWS ? "qwen4exp_r8" : "qwen4exp", "hc_up_mix_xmx"),
                 {dW, dLrb, dN, dPlan, dX1, dA1, dB1}, Q_EMBD / 32, 1, 1, 128);
      }
      L.copy(x0.data(), dX0, n * 4);
      L.copy(x1.data(), dX1, n * 4);
      L.copy(b0.data(), dB0, n * 2);
      L.copy(b1.data(), dB1, n * 2);
      L.copy(a0.data(), dA0, na);
      L.copy(a1.data(), dA1, na);
      L.synchronize();

      // Both against the FP64 mix of 64 of the values, every row: the four streams' sums, each with its n and sigmoid.
      // xb is x rounded to bf16 and may move by that round's last bit; xa8's codes follow x.
      Err e0, e1;
      size_t dx = 0, db = 0, db_more = 0, da = 0;
      for (uint32_t v = 0; v < 64; v++) {
        const uint32_t i = (uint32_t)((uint64_t)v * Q_EMBD / 64);
        for (uint32_t m = 0; m < ntok; m++) {
          long double mix = 0.0L;
          for (uint32_t st = 0; st < Q_HC; st++) {
            long double a = 0.0L;
            const uint16_t *wr = W.data() + ((size_t)i * Q_HC + st) * Q_HC_LR;
            for (uint32_t k = 0; k < Q_HC_LR; k++)
              a += (long double)from_bf16(wr[k]) * (long double)from_bf16(lrb[(size_t)m * Q_HC_LR + k]);
            mix += (long double)nf[(size_t)m * Q_HC_DIM + (size_t)st * Q_EMBD + i] / (1.0L + expl(-a));
          }
          mix *= (long double)Q_HC_MEAN;
          const size_t j = (size_t)m * Q_EMBD + i;
          add_err(e0, (double)mix, x0[j]);
          add_err(e1, (double)mix, x1[j]);
        }
      }
      finish(e0);
      finish(e1);
      for (size_t i = 0; i < n; i++) {
        dx += std::memcmp(&x0[i], &x1[i], 4) != 0;
        const double a = from_bf16(b1[i]), b = from_bf16(b0[i]);
        const double d = std::fabs(a - b), mag = std::max(std::fabs(a), std::fabs(b));
        if (d == 0.0) continue;
        db++;
        if (d > mag / 128.0 * 1.5) db_more++;
      }
      for (size_t i = 0; i < na; i++) da += a0[i] != a1[i];
      std::printf("hc_up_mix        T=%-2u x %zu/%zu differ | fp64 rms %.3e -> %.3e max %.3e -> %.3e | xb %zu/%zu (%zu "
                  "past the last bit), xa8 %zu/%zu bytes\n",
                  ntok, dx, n, e0.rms, e1.rms, e0.max, e1.max, db, n, db_more, da, na);
      // The scalar up projection's sums are not the DPAS ones: x moves by the mix's last bits, and never by more than
      // the upstream's own distance from the FP64 mix. A wrong sum or stream order would stand orders of magnitude out.
      if (!(e1.rms <= 2.0 * e0.rms && e1.max <= 3.0 * e0.max && e1.max < 1e-5 && db_more == 0 && da <= na / 50)) {
        std::printf("FAIL hc_up_mix T=%u: fp64 rms %.3e against upstream's %.3e, max %.3e against %.3e; xb %zu past "
                    "the last bit, xa8 %zu/%zu bytes\n",
                    ntok, e1.rms, e0.rms, e1.max, e0.max, db_more, da, na);
        failures++;
      }
      if (!pref && (dx != 0 || db != 0 || da != 0)) {
        std::printf("FAIL hc_up_mix T=%u: the gate-off path is not the upstream kernel\n", ntok);
        failures++;
      }
    }
    for (void *p : {(void *)dW, (void *)dLrb, (void *)dN, (void *)dX0, (void *)dX1, (void *)dA0, (void *)dA1,
                    (void *)dB0, (void *)dB1})
      rt.free(p);
  }

  rt.free(plan);
  rt.free(dPlan);
  if (failures) return 1;
  std::printf("bf16_hpg_test: ok\n");
  return 0;
}
