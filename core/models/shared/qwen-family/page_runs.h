// The order of KV and indexer pages in a Qwen disk checkpoint. Callers own the storage and transfers.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "step.h"

namespace engine::qwen_family {

// Calls f(pointer, bytes, host) for each run of pages of the pool on a card, in the order of a page file's group
// (engine_save_pages): per attention layer, K then V of every page, then the raw and pooled indexer keys of the
// card's own pages (p % C == c, at local page p / C). `host` is true when the run lives in host memory (streamed K/V).
template <class Card, class Shape, class F>
void for_page_runs(Card &card, const Shape &shape, bool streamed, const uint32_t *pages, uint32_t n, F &&f) {
  const uint32_t C = card.C;
  const uint64_t kvb = (uint64_t)KV_PAGE_CELLS * card.nkv * shape.kv_head_bytes();
  const uint64_t rawb = (uint64_t)KV_PAGE_CELLS * shape.idx_key_bytes(), poolb = (uint64_t)shape.idx_d * 4;
  std::vector<uint32_t> own;
  for (uint32_t i = 0; i < n; i++)
    if (pages[i] % C == card.c) own.push_back(pages[i] / C);
  // f over runs of ids in ids[0..m), each id a unit of `unit` bytes at base.
  auto runs = [&](uint8_t *base, uint64_t unit, const uint32_t *ids, std::size_t m, bool host) {
    for (std::size_t i = 0; i < m;) {
      std::size_t j = i + 1;
      while (j < m && ids[j] == ids[j - 1] + 1) j++;
      f(base + ids[i] * unit, (j - i) * unit, host);
      i = j;
    }
  };
  for (uint32_t l = card.l0; l < card.l1; l++) {
    auto &L = card.layers[l];
    if (!L.attn) continue;
    runs(streamed ? L.khost : L.kc, kvb, pages, n, streamed);
    runs(streamed ? L.vhost : L.vc, kvb, pages, n, streamed);
    runs(L.raw, rawb, own.data(), own.size(), false);
    runs(reinterpret_cast<uint8_t *>(L.pooled), poolb, own.data(), own.size(), false);
  }
}

}  // namespace engine::qwen_family
