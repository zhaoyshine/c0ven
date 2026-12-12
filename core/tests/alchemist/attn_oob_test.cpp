#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

#include "ggml.h"
#include "models/qwen4exp/kernel_sizes.h"
#include "models/qwen4exp/layout.h"
#include "step.h"
#include "tests/test_util.h"
#include "ze/library.h"

using namespace engine;

int main() {
  setenv("ENGINE_NO_P2P", "1", 1);
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  const uint32_t card = 0, n = 10, pos0 = 0, ctx = pos0 + n;
  const uint32_t gqa = Q_ATT_H / Q_ATT_KV, slots = ((gqa + 7) / 8) * 8;
  const uint32_t nq = Q_ATT_H, nkv = Q_ATT_KV, hp = nkv * slots;
  ze::List L(rt, card, ze::List::immediate);
  std::mt19937 rng(5);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<uint16_t> kh((size_t)(ctx + 1) * nkv * Q_ATT_D), vh((size_t)(ctx + 1) * nkv * Q_ATT_D),
      qt((size_t)n * Q_ATT_D * hp, 0);
  std::vector<float> Q((size_t)n * nq * 2 * Q_ATT_D);
  for (size_t i = 0; i < (size_t)ctx * nkv * Q_ATT_D; i++) kh[i] = ggml_fp32_to_fp16(normal(rng));
  for (size_t i = (size_t)ctx * nkv * Q_ATT_D; i < kh.size(); i++) kh[i] = 0x7e00;
  for (size_t i = 0; i < (size_t)ctx * nkv * Q_ATT_D; i++) vh[i] = ggml_fp32_to_fp16(normal(rng));
  for (size_t i = (size_t)ctx * nkv * Q_ATT_D; i < vh.size(); i++) vh[i] = 0x7c00;
  for (auto &x : Q) x = normal(rng) * 2.0f;
  for (uint32_t t = 0; t < n; t++)
    for (uint32_t h = 0; h < nq; h++)
      for (uint32_t d = 0; d < Q_ATT_D; d++) {
        uint16_t v = ggml_fp32_to_fp16(Q[((size_t)t * nq + h) * 2 * Q_ATT_D + d] / 16.0f);
        qt[((size_t)t * Q_ATT_D + d) * hp + h / gqa * slots + h % gqa] = v;
      }
  std::vector<uint32_t> cells((size_t)n * Q_IDX_CELLS, 0xffffffffu), ncells(n, 0);
  for (uint32_t t = 0; t < n - 1; t++) {
    cells[(size_t)t * Q_IDX_CELLS] = 0;
    ncells[t] = 1;
  }
  cells[(size_t)(n - 1) * Q_IDX_CELLS] = ctx;
  ncells[n - 1] = 1;
  auto dev = [&](const void *src, size_t bytes) {
    void *p = rt.alloc_device(card, std::max<size_t>(bytes, 256));
    L.copy(p, src, bytes);
    return p;
  };
  void *dkh = dev(kh.data(), kh.size() * 2), *dvh = dev(vh.data(), vh.size() * 2), *dqt = dev(qt.data(), qt.size() * 2),
       *dQ = dev(Q.data(), Q.size() * 4), *dcells = dev(cells.data(), cells.size() * 4),
       *dn = dev(ncells.data(), n * 4);
  auto *pp = static_cast<PromptPlan *>(rt.alloc_host(sizeof(PromptPlan)));
  *pp = {n, pos0, 0, 0};
  auto *o16 = static_cast<uint16_t *>(rt.alloc_host((size_t)n * nq * Q_ATT_D * 2));
  std::fill(o16, o16 + (size_t)n * nq * Q_ATT_D, 0x7e00);
  L.synchronize();
  const uint32_t rows = 16 / (hp / 8);
  L.launch(lib.get(card, "qwen4exp_attn", "p_attn_xmx"), {dqt, dQ, dkh, dvh, nq, hp, nkv, dcells, dn, pp, o16}, 1,
           (n + rows - 1) / rows, 1, 16 * 16);
  L.synchronize();
  const size_t row = (size_t)nq * Q_ATT_D;
  uint32_t finite_valid = 0, finite_oob = 0;
  for (size_t i = 0; i < row; i++) finite_valid += std::isfinite(ggml_fp16_to_fp32(o16[i]));
  for (size_t i = (size_t)(n - 1) * row; i < (size_t)n * row; i++)
    finite_oob += std::isfinite(ggml_fp16_to_fp32(o16[i]));
  std::printf("attn oob: row with in-range cell has %u of %zu finite; row with cell %u has %u of %zu finite\n",
              finite_valid, row, ctx, finite_oob, row);
  EXPECT(finite_valid == row, "%u of %zu values in the in-range row are not finite", (uint32_t)(row - finite_valid),
         row);
  EXPECT(finite_oob == 0, "%u of %zu values in the out-of-range row stayed finite", finite_oob, row);
  std::printf("PASS\n");
  return 0;
}
