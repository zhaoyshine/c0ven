// Level 3 (docs/TESTING.md): each DFlash 2 query tile reads its own heads and the right shared KV head.
// Compare the split and merge kernels with a direct softmax over each row's window. No model file.
#include <algorithm>
#include <cmath>

#include "models/qwen4/layout.h"
#include "test_util.h"
#include "ze/library.h"

using namespace engine;

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  ze::List list(rt, 0, ze::List::immediate);
  for (bool small : {false, true}) {
    const char *module = small ? "qwen4_35b_dflash" : "qwen4exp_dflash";
    const uint32_t nq = small ? 16 : 32, nkv = small ? 2 : 8;
    const uint32_t rows = small ? 8 : 3, start = 63, end = start + rows;
    auto buf = [&](size_t n) { return static_cast<float *>(rt.alloc_host(n * sizeof(float))); };
    auto *q = buf(rows * nq * DF_D), *k = buf(end * nkv * DF_D), *v = buf(end * nkv * DF_D);
    auto *part = buf(rows * nq * DF_SPLITS * DF_PART), *out = buf(rows * nq * DF_D);
    auto *outb = static_cast<uint16_t *>(rt.alloc_host(rows * nq * DF_D * 2));
    auto *plan = static_cast<DraftPlan *>(rt.alloc_host(sizeof(DraftPlan)));
    *plan = {};
    plan->nrows = rows;
    std::fill_n(q, rows * nq * DF_D, 0.0f);
    std::fill_n(k, end * nkv * DF_D, 0.0f);
    std::fill_n(out, rows * nq * DF_D, NAN);
    for (uint32_t r = 0; r < rows; r++) {
      plan->rows[r] = {0, start + r, 0, rows, r, 0, {0, 0}};
      for (uint32_t h = 0; h < nq; h++) q[(r * nq + h) * DF_D] = (r + h + 1) * 0.5f;
    }
    for (uint32_t i = 0; i < end; i++)
      for (uint32_t c = 0; c < nkv; c++) {
        k[(i * nkv + c) * DF_D] = std::sin(i * 0.12f + c);
        for (uint32_t d = 0; d < DF_D; d++) v[(i * nkv + c) * DF_D + d] = std::cos(i * 0.08f + c + d * 0.02f);
      }
    void *rk = k, *rv = v;
    if (small) {
      const size_t elements = (size_t)DF_RING * nkv * DF_D;
      auto *kh = static_cast<ggml_fp16_t *>(rt.alloc_host(elements * sizeof(ggml_fp16_t)));
      auto *vh = static_cast<ggml_fp16_t *>(rt.alloc_host(elements * sizeof(ggml_fp16_t)));
      const uint32_t offset = DF_RING - start;
      for (uint32_t r = 0; r < rows; r++) plan->rows[r].pos += offset, plan->rows[r].lo += offset;
      for (uint32_t i = 0; i < end; i++) {
        const size_t at = (size_t)((offset + i) % DF_RING) * nkv * DF_D;
        for (uint32_t d = 0; d < nkv * DF_D; d++) {
          const size_t j = (size_t)i * nkv * DF_D + d;
          k[j] = ggml_fp16_to_fp32(kh[at + d] = ggml_fp32_to_fp16(k[j]));
          v[j] = ggml_fp16_to_fp32(vh[at + d] = ggml_fp32_to_fp16(v[j]));
        }
      }
      rk = kh;
      rv = vh;
    }
    for (bool causal : {false, true}) {
      if (causal && !small) continue;
      plan->causal = causal ? 1u : 0u;
      std::fill_n(out, rows * nq * DF_D, NAN);
      list.launch(lib.get(0, module, "df_attn"), {q, rk, rv, nq, nkv, plan, part},
                  nq / DF_ATTN_HEADS, rows, DF_SPLITS, DF_D);
      list.launch(lib.get(0, module, "df_merge"), {nq, plan, part, out, outb}, nq, rows, 1, DF_D);
      list.synchronize();
      for (uint32_t r = 0; r < rows; r++)
        for (uint32_t h = 0; h < nq; h++) {
          const uint32_t c = h / (nq / nkv);
          const uint32_t hi = causal ? start + r + 1 : end;
          double sums[DF_D]{}, weights = 0;
          for (uint32_t i = r; i < hi; i++) {
            const double w = std::exp(q[(r * nq + h) * DF_D] * k[(i * nkv + c) * DF_D] / std::sqrt((double)DF_D));
            weights += w;
            for (uint32_t d = 0; d < DF_D; d++) sums[d] += w * v[(i * nkv + c) * DF_D + d];
          }
          for (uint32_t d = 0; d < DF_D; d++)
            EXPECT(std::abs(out[(r * nq + h) * DF_D + d] - sums[d] / weights) < 1e-5,
                   "%s causal=%d row %u, head %u, dimension %u", module, (int)causal, r, h, d);
        }
    }
    for (auto p : {q, k, v, part, out}) rt.free(p);
    if (small) { rt.free(rk); rt.free(rv); }
    rt.free(plan);
    rt.free(outb);
  }
  return 0;
}
