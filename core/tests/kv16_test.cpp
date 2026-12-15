// Level 3 (docs/TESTING.md): both Qwen models' p_kv16 against scalar Q8_0 unpacking, bit for bit.
// Shuffled pages cover resident and streamed KV with one or two heads. Unused cells contain NaN bytes.
// Output beyond the prefix and all output for short runs must stay untouched.
#include <algorithm>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include "ggml.h"
#include "models/qwen4/kernel_sizes.h"
#include "models/qwen4/layout.h"
#include "step.h"
#include "test_util.h"
#include "ze/library.h"

using namespace engine;

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  const uint32_t card = 0, slot = 1, slots = 2, npp = 64, pages = slots * npp;
  ze::List L(rt, card, ze::List::immediate);
  std::mt19937 rng(7);
  std::normal_distribution<float> normal(0.0f, 0.05f);
  constexpr uint16_t guard = 0x7e01;
  constexpr uint8_t poison = 0xff;
  int cases = 0;
  struct Case {
    uint32_t pos0, n;
  };
  for (uint32_t nkv : {1u, 2u}) {
    const size_t page_bytes = (size_t)KV_PAGE_CELLS * nkv * KV_HEAD_BYTES, cache_bytes = pages * page_bytes;
    // The slot's pages, shuffled over the cache; every other page is the other slot's.
    std::vector<uint32_t> owned(pages);
    std::iota(owned.begin(), owned.end(), 0u);
    std::shuffle(owned.begin(), owned.end(), rng);
    auto *pt = static_cast<uint32_t *>(rt.alloc_host(pages * sizeof(uint32_t)));
    for (uint32_t p = 0; p < npp; p++) pt[slot * npp + p] = owned[p], pt[(slot ^ 1) * npp + p] = owned[npp + p];
    for (Case cs : {Case{37, PROMPT_SHORT_RUN}, Case{0, 13}, Case{37, 22}, Case{200, 54}}) {
      const uint32_t end = cs.pos0 + cs.n;
      // Every cell starts as NaN bytes; the sequence's cells then get Q8_0 blocks of random scales and values.
      std::vector<uint8_t> kc(cache_bytes, 0xff), vc(cache_bytes, 0xff);
      for (auto *c : {&kc, &vc})
        for (uint32_t pos = 0; pos < end; pos++)
          for (uint32_t h = 0; h < nkv; h++) {
            uint8_t *row = c->data() + (kv_cell(pt[slot * npp + pos / KV_PAGE_CELLS], pos) * nkv + h) * KV_HEAD_BYTES;
            for (uint32_t b = 0; b < Q_ATT_D / 32; b++) {
              const uint16_t d = ggml_fp32_to_fp16(normal(rng));
              std::memcpy(row + b * Q8_BLOCK, &d, 2);
              for (uint32_t i = 0; i < 32; i++) row[b * Q8_BLOCK + 2 + i] = (uint8_t)(rng() & 0xff);
            }
          }
      // The reference: value i of a head row is quant i % 32 of block i / 32 times the block's scale, rounded to fp16.
      std::vector<uint16_t> want[2];
      for (int v = 0; v < 2 && cs.n > PROMPT_SHORT_RUN; v++) {
        want[v].assign((size_t)end * nkv * Q_ATT_D, 0);
        for (uint32_t pos = 0; pos < end; pos++)
          for (uint32_t h = 0; h < nkv; h++) {
            const uint8_t *row =
                (v ? vc : kc).data() + (kv_cell(pt[slot * npp + pos / KV_PAGE_CELLS], pos) * nkv + h) * KV_HEAD_BYTES;
            for (uint32_t i = 0; i < Q_ATT_D; i++) {
              const uint8_t *blk = row + (i / 32) * Q8_BLOCK;
              uint16_t d;
              std::memcpy(&d, blk, 2);
              want[v][((size_t)pos * nkv + h) * Q_ATT_D + i] =
                  ggml_fp32_to_fp16(ggml_fp16_to_fp32(d) * (float)(int8_t)blk[2 + i % 32]);
            }
          }
      }
      void *dkc = rt.alloc_device(card, cache_bytes), *dvc = rt.alloc_device(card, cache_bytes);
      auto *hk = static_cast<uint8_t *>(rt.alloc_host(cache_bytes));
      auto *hv = static_cast<uint8_t *>(rt.alloc_host(cache_bytes));
      std::memcpy(hk, kc.data(), cache_bytes);
      std::memcpy(hv, vc.data(), cache_bytes);
      auto *pp = static_cast<PromptPlan *>(rt.alloc_host(sizeof(PromptPlan)));
      *pp = {cs.n, cs.pos0, slot, 0};
      const size_t out = (size_t)(end + 2 * KV_PAGE_CELLS) * nkv * Q_ATT_D;
      auto *kh = static_cast<uint16_t *>(rt.alloc_host(out * 2)), *vh = static_cast<uint16_t *>(rt.alloc_host(out * 2));
      for (bool streamed : {false, true}) {
        if (streamed) {
          // Only the host owns the full prefix. A device read must see a NaN scale, not a second valid copy.
          L.fill(dkc, &poison, sizeof(poison), cache_bytes);
          L.fill(dvc, &poison, sizeof(poison), cache_bytes);
        } else {
          L.copy(dkc, kc.data(), cache_bytes);
          L.copy(dvc, vc.data(), cache_bytes);
        }
        L.synchronize();
        for (const char *module : {"qwen4_35b_prompt", "qwen4exp_prompt", "qwen4exp_prompt_e256"})
          // The engine launches 4,096 groups; 3 makes each group take many rows or pages.
          for (uint32_t groups : {4096u, 3u}) {
            const char *path = streamed ? "streamed" : "card memory";
            std::printf("%s p_kv16, %u KV heads, positions %u-%u, %s, %u groups\n", module, nkv, cs.pos0, end - 1,
                        path, groups);
            std::fill(kh, kh + out, guard);
            std::fill(vh, vh + out, guard);
            const void *sk = streamed ? hk : nullptr, *sv = streamed ? hv : nullptr;
            L.launch(lib.get(card, module, "p_kv16"), {dkc, dvc, pt, npp, nkv, pp, kh, vh, sk, sv}, 1,
                     groups, 1, 64);
            L.synchronize();
            for (int v = 0; v < 2; v++) {
              const uint16_t *got = v ? vh : kh;
              const size_t n = want[v].size();
              const size_t bad = std::mismatch(want[v].begin(), want[v].end(), got).first - want[v].begin();
              EXPECT(bad == n,
                     "%s, %u KV heads, positions %u-%u, %s, %u groups: position %zu head %zu value %zu is %04x, not %04x",
                     v ? "V" : "K", nkv, cs.pos0, end - 1, path, groups, bad / (nkv * Q_ATT_D), bad / Q_ATT_D % nkv,
                     bad % Q_ATT_D, got[bad], want[v][bad]);
              EXPECT(std::all_of(got + n, got + out, [](uint16_t x) { return x == guard; }),
                     "%s, %u KV heads, positions %u-%u, %s, %u groups: written past position %u", v ? "V" : "K", nkv,
                     cs.pos0, end - 1, path, groups, end - 1);
            }
            cases++;
          }
      }
      for (void *p : {dkc, dvc}) rt.free(p);
      for (void *p : {(void *)hk, (void *)hv, (void *)pp, (void *)kh, (void *)vh}) rt.free(p);
    }
    rt.free(pt);
  }
  std::printf("PASS, %d cases\n", cases);
  return 0;
}
