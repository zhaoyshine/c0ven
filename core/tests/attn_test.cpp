// Level 3 (docs/TESTING.md): the prompt path's attention kernel, p_attn_xmx (kernels/models/qwen4exp/prompt_attn.cl),
// against attention in double precision over the same fp16 inputs and the same cells. Rows past 2,051 positions
// attend to the indexer's choice: here random whole blocks, an extra partial block on Flash-Next, and the tail, laid out as p_idx_merge
// lays them out. One case's keys grow along the positions, so that the online softmax's maximum rises many times.
// Tolerance 2e-3 of the largest |reference| (TESTING.md, "Tolerances": fp16 products).
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>

#include "ggml.h"
#include "models/qwen4exp/kernel_sizes.h"
#include "models/qwen4exp/layout.h"
#include "step.h"
#include "test_util.h"
#include "ze/library.h"

using namespace engine;

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  static_assert(Q_ATT_XMX_SG % (Q_ATT_KV * Q_ATT_SLOTS / 8) == 0, "a group must cover whole Flash-Next rows");
  const uint32_t card = 0, n = 41;  // One row in Flash-Next's last work-group with either card count.
  ze::List L(rt, card, ze::List::immediate);
  std::mt19937 rng(5);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  int failures = 0;
  // Each case runs one card's share of the query and KV heads.
  struct Case {
    uint32_t pos0;
    bool rising;
    uint32_t cards;
    uint32_t heads = Q_ATT_H;
  };
  for (Case cs : {Case{0, false, 2}, Case{1500, false, 2}, Case{2100, false, 2}, Case{4000, false, 2},
                  Case{20000, false, 2}, Case{1000, true, 2}, Case{20000, true, 2}, Case{2100, false, 1},
                  Case{20000, true, 1}, Case{2100, false, 1, 16u}, Case{0, false, 2, 16u},
                  Case{1000, true, 2, 16u}}) {
    const uint32_t pos0 = cs.pos0, ctx = pos0 + n;
    const uint32_t gqa = cs.heads / Q_ATT_KV, slots = ((gqa + 7) / 8) * 8;
    const uint32_t nq = cs.heads / cs.cards, nkv = Q_ATT_KV / cs.cards, hp = nkv * slots;
    const char *module = cs.heads == 16u ? "qwen4_35b_attn" : "qwen4exp_attn";
    // K and V for every position, the queries (scaled by 1/16 as the kernel takes them) and the gates.
    std::vector<uint16_t> kh((size_t)(ctx + 1) * nkv * Q_ATT_D), vh((size_t)(ctx + 1) * nkv * Q_ATT_D),
        q16((size_t)n * nq * Q_ATT_D), qt((size_t)n * Q_ATT_D * hp, 0);
    std::vector<float> Q((size_t)n * nq * 2 * Q_ATT_D);
    for (size_t i = 0; i < (size_t)ctx * nkv * Q_ATT_D; i++)
      kh[i] = ggml_fp32_to_fp16(normal(rng) * (cs.rising ? 1.0f + 3.0f * (float)(i / (nkv * Q_ATT_D)) / ctx : 1.0f));
    for (size_t i = (size_t)ctx * nkv * Q_ATT_D; i < kh.size(); i++) kh[i] = 0x7e00;
    for (size_t i = 0; i < (size_t)ctx * nkv * Q_ATT_D; i++) vh[i] = ggml_fp32_to_fp16(normal(rng));
    for (size_t i = (size_t)ctx * nkv * Q_ATT_D; i < vh.size(); i++) vh[i] = 0x7c00;
    for (auto &x : Q) x = normal(rng) * 2.0f;
    for (uint32_t t = 0; t < n; t++)
      for (uint32_t h = 0; h < nq; h++)
        for (uint32_t d = 0; d < Q_ATT_D; d++) {
          uint16_t v = ggml_fp32_to_fp16(Q[((size_t)t * nq + h) * 2 * Q_ATT_D + d] / 16.0f);
          q16[((size_t)t * nq + h) * Q_ATT_D + d] = v;
          qt[((size_t)t * Q_ATT_D + d) * hp + h / gqa * slots + h % gqa] = v;
        }
    // Each row's cells, as p_idx_merge lays them out: the whole blocks in increasing order, then the partial one's
    // `extra` cells on Flash-Next, then the tail.
    std::vector<uint32_t> cells((size_t)n * Q_IDX_CELLS + 32, ctx), ncells(n);
    for (uint32_t t = 0; t < n; t++) {
      uint32_t nkv_t = pos0 + t + 1;
      uint32_t *c = &cells[(size_t)t * Q_IDX_CELLS];
      if (nkv_t <= Q_IDX_CELLS) {
        for (uint32_t i = 0; i < nkv_t; i++) c[i] = i;
        ncells[t] = nkv_t;
        continue;
      }
      uint32_t nb = nkv_t / 4, tail = nkv_t - 4 * nb, extra = cs.heads == 16u ? 0 : Q_IDX_CELLS - Q_IDX_TOPK - tail;
      std::vector<uint32_t> all(nb);
      for (uint32_t b = 0; b < nb; b++) all[b] = b;
      std::shuffle(all.begin(), all.end(), rng);
      uint32_t want = Q_IDX_BLOCKS + (extra > 0);
      std::vector<uint32_t> chosen(all.begin(), all.begin() + want);
      std::sort(chosen.begin(), chosen.end());
      uint32_t worst = extra > 0 ? (uint32_t)(rng() % want) : want, at = 0;
      for (uint32_t i = 0; i < want; i++)
        if (i != worst)
          for (uint32_t k = 0; k < 4; k++) c[at++] = 4 * chosen[i] + k;
      for (uint32_t k = 0; k < extra; k++) c[at++] = 4 * chosen[worst] + k;
      for (uint32_t k = 0; k < tail; k++) c[at++] = 4 * nb + k;
      ncells[t] = at;
    }
    // The reference.
    std::vector<double> ref((size_t)n * nq * Q_ATT_D);
    for (uint32_t t = 0; t < n; t++)
      for (uint32_t h = 0; h < nq; h++) {
        const uint32_t *c = &cells[(size_t)t * Q_IDX_CELLS], kv = h / gqa;
        std::vector<double> s(ncells[t]);
        double mx = -INFINITY;
        for (uint32_t i = 0; i < ncells[t]; i++) {
          double dot = 0;
          for (uint32_t d = 0; d < Q_ATT_D; d++)
            dot += (double)ggml_fp16_to_fp32(q16[((size_t)t * nq + h) * Q_ATT_D + d]) *
                   ggml_fp16_to_fp32(kh[((size_t)c[i] * nkv + kv) * Q_ATT_D + d]);
          s[i] = dot;
          mx = std::max(mx, dot);
        }
        double sum = 0;
        for (auto &v : s) sum += v = std::exp(v - mx);
        for (uint32_t d = 0; d < Q_ATT_D; d++) {
          double acc = 0;
          for (uint32_t i = 0; i < ncells[t]; i++) acc += s[i] * ggml_fp16_to_fp32(vh[((size_t)c[i] * nkv + kv) * Q_ATT_D + d]);
          double gate = Q[((size_t)t * nq + h) * 2 * Q_ATT_D + Q_ATT_D + d];
          ref[((size_t)t * nq + h) * Q_ATT_D + d] = acc / sum / (1 + std::exp(-gate));
        }
      }
    auto dev = [&](const void *src, size_t bytes) {
      void *p = rt.alloc_device(card, std::max<size_t>(bytes, 256));
      L.copy(p, src, bytes);
      return p;
    };
    void *dkh = dev(kh.data(), kh.size() * 2), *dvh = dev(vh.data(), vh.size() * 2), *dqt = dev(qt.data(), qt.size() * 2),
         *dQ = dev(Q.data(), Q.size() * 4), *dcells = dev(cells.data(), cells.size() * 4), *dn = dev(ncells.data(), n * 4);
    auto *pp = static_cast<PromptPlan *>(rt.alloc_host(sizeof(PromptPlan)));
    *pp = {n, pos0, 0, 0};
    // Flash-Next's last eight-head tile has four padded slots. No padded head may write past the last row.
    constexpr size_t guard = 4 * Q_ATT_D;
    auto *o16 = static_cast<uint16_t *>(rt.alloc_host((ref.size() + guard) * sizeof(uint16_t)));
    std::fill_n(o16, ref.size() + guard, 0x7e00);
    L.synchronize();
    const uint32_t sub_groups = cs.heads == 16u ? 16u : Q_ATT_XMX_SG;
    const uint32_t rows = sub_groups / (hp / 8);
    L.launch(lib.get(card, module, "p_attn_xmx"), {dqt, dQ, dkh, dvh, nq, hp, nkv, dcells, dn, pp, o16}, 1,
             (n + rows - 1) / rows, 1, 16 * sub_groups);
    L.synchronize();
    for (size_t i = 0; i < guard; i++)
      EXPECT(o16[ref.size() + i] == 0x7e00, "wrote past attention output at offset %zu", i);
    double maxerr = 0, maxref = 0;
    for (size_t i = 0; i < ref.size(); i++) {
      maxref = std::max(maxref, std::fabs(ref[i]));
      double e = std::fabs(ref[i] - ggml_fp16_to_fp32(o16[i]));
      maxerr = std::isnan(e) ? INFINITY : std::max(maxerr, e);
    }
    double rel = maxerr / maxref;
    bool ok = rel <= 2e-3;
    failures += !ok;
    std::printf("p_attn_xmx, %u query heads, rows %u-%u%s: max error %.2e %s\n", nq, pos0, pos0 + n - 1,
                cs.rising ? ", rising keys" : "", rel, ok ? "ok" : "FAIL");
    for (void *p : {dkh, dvh, dqt, dQ, dcells, dn}) rt.free(p);
    rt.free(pp);
    rt.free(o16);
  }
  EXPECT(failures == 0, "%d case(s) over tolerance", failures);
  std::printf("PASS\n");
  return 0;
}
