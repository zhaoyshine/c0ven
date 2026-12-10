// The KV pool and the expert cache share each card's memory (Options::share_kv, ADR-0045). The pool's buffers and
// each layer's cache are ranges of addresses that never move, backed by 2 MB blocks of device memory that do. The
// caller takes the lowest free page first; the blocks of the pages above those in use serve the cache. A page that
// needs its block takes one from the layers whose cached experts are used least; a freed block refills the cache
// with the most used left out, in the swap rounds. The cards always keep room for the whole pool. The blocks are
// moved on a thread beside the steps once no list can read them: a cache block after the maps no longer name its
// slots, a page's block while the page is above those in use. Streamed (Options::kv_resident), K and V are ring
// regions: counted in the ring's own pages, grown to what the slots in use read (kv_need's resident) and shrunk the
// same way, the ring's size on the cards (kst[4]) kept at the pages backed (ring_sync, kvs_trim).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

#include "models/qwen4exp/model_impl.h"
#include "prof/prof.h"

namespace engine::qwen4exp {

using namespace detail;

namespace {

uint64_t cdiv(uint64_t x, uint64_t a) { return (x + a - 1) / a; }

}  // namespace

Model::Region &Model::kv_home(uint32_t x) { return group_card(kv_g_[x], 0).kv[x]; }
const Model::Region &Model::kv_home(uint32_t x) const { return group_card(kv_g_[x], 0).kv[x]; }

// Region x of the KV pool on a card: addresses for the whole pool, its fixed part backed (load_cards' warm-up runs a
// prompt chunk in slot 0's first pages). share_cards backs the rest as needed. unit: bytes a page, or a local page
// of the card's own pages when div is the group's width. cap: a ring region, of that many pages in place of the
// pool's; min_units: units its fixed part holds at least.
uint8_t *Model::kv_region(Card &card, uint32_t x, uint64_t unit, uint32_t div, uint32_t cap, uint32_t min_units) {
  if (kv_unit_.size() <= x) {
    kv_unit_.resize(x + 1);
    kv_div_.resize(x + 1);
    kv_cap_.resize(x + 1);
    kv_ring_.resize(x + 1);
    kv_g_.resize(x + 1);
  }
  kv_unit_[x] = unit;
  kv_div_[x] = div;
  kv_cap_[x] = cap ? cap : kv_pages_;
  kv_ring_[x] = cap != 0;
  kv_g_[x] = card.g;
  if (card.kv.size() < x) card.kv.resize(x);
  if (card.kv.size() != x) throw std::logic_error("kv_region: regions out of order");
  const uint64_t whole = cdiv(cdiv(kv_cap_[x], div) * unit, blk_) * blk_;
  Region r;
  r.va = static_cast<uint8_t *>(rt_->vm_reserve(card.dev, whole));
  const uint64_t units = std::max<uint64_t>(tmax_ / KV_PAGE_CELLS + 1, min_units);
  r.fixed = std::min(whole, cdiv(cdiv(units, div) * unit, blk_) * blk_);
  rt_->vm_map(r.va, r.fixed, rt_->vm_create(card.dev, r.fixed));
  card.kv.push_back(std::move(r));
  return card.kv.back().va;
}

// The pages region x backs with its fixed part and `blocks` blocks.
uint32_t Model::kv_pages_of(uint32_t x, size_t blocks) const {
  const uint64_t bytes = kv_home(x).fixed + blocks * blk_;
  return (uint32_t)std::min<uint64_t>(kv_cap_[x], bytes / kv_unit_[x] * kv_div_[x]);
}

// The blocks region x needs past its fixed part for the pages [0, pages).
size_t Model::kv_blocks_for(uint32_t x, uint32_t pages) const {
  const uint64_t bytes = cdiv(pages, kv_div_[x]) * kv_unit_[x], fixed = kv_home(x).fixed;
  return bytes > fixed ? cdiv(bytes - fixed, blk_) : 0;
}

// The slots layer l's cache holds with its fixed part and `blocks` blocks.
uint32_t Model::cache_slots(uint32_t l, size_t blocks) const {
  const Card &c0 = home(l);
  return (uint32_t)std::min<uint64_t>(shape_.experts, (c0.cache[l].fixed + blocks * blk_) / c0.layers[l].slot_bytes);
}

// The load's split of each card, per group. Fixed parts: the pool's (kv_region) and n_min experts a layer in each
// group, n_min the most that leave room for the rest of the pool and the staging of the experts they leave out; the
// other blocks move. first: the cache takes every block the pool's fixed part leaves; after a sleep, the cards hold
// the experts and back the pages they did. count: each layer's cached experts, in slots 0 .. count - 1.
void Model::share_cards(bool first, const std::vector<uint64_t> &budget, const std::vector<uint64_t> &stg_bytes,
                        std::vector<uint32_t> &count) {
  const uint32_t ng = ngroups();
  const uint32_t nkv = (uint32_t)kv_unit_.size();
  std::vector<uint64_t> sb(shape_.layers);
  for (uint32_t l = 0; l < shape_.layers; l++) sb[l] = home(l).layers[l].slot_bytes;
  auto staging = [&](uint32_t g, uint64_t n) {
    uint64_t mx = 0;
    for (uint32_t l = groups_[g].l0; tmax_ && l < groups_[g].l1; l++)
      mx = std::max(mx, (shape_.experts - n) * stg_bytes[l]);
    return 2 * mx;
  };
  std::vector<size_t> kv_all(ng, 0);
  for (uint32_t x = 0; x < nkv; x++) kv_all[kv_g_[x]] += kv_blocks_for(x, kv_level(x, kv_pages_, kv_res_));
  // The pool is backed from the same budget: what the experts have with all of it backed, as the plan counts it.
  for (auto &card : cards_) {
    uint64_t &b = info_.expert_budget[card->dev];
    b = b > kv_all[card->g] * blk_ ? b - kv_all[card->g] * blk_ : 0;
  }
  auto fits = [&](uint32_t g, uint64_t n) {
    uint64_t b = kv_all[g];
    for (uint32_t l = groups_[g].l0; l < groups_[g].l1; l++) b += cdiv(n * sb[l], blk_);
    return b * blk_ + staging(g, n) <= budget[g];
  };
  if (first) group_floor_.assign(ng, 0);
  std::vector<uint64_t> fixed(shape_.layers, 0);
  std::vector<int64_t> free(ng, 0);
  for (uint32_t g = 0; g < ng; g++) {
    uint64_t n_min = group_floor_[g];
    if (first) {
      while (n_min < shape_.experts && fits(g, n_min + 1)) n_min++;
      if (opt_.experts_per_layer >= 0) n_min = std::min<uint64_t>(n_min, (uint64_t)opt_.experts_per_layer);
      group_floor_[g] = (uint32_t)n_min;
    }
    if (n_min == 0 || !fits(g, n_min))
      throw std::runtime_error(first ? "the cards have no room for the KV pool and an expert cache"
                                     : "the cards no longer have room for the KV pool and the cache they held before the sleep");
    free[g] = (int64_t)((budget[g] - staging(g, n_min)) / blk_);
    for (uint32_t l = groups_[g].l0; l < groups_[g].l1; l++) {
      fixed[l] = cdiv(n_min * sb[l], blk_) * blk_;
      free[g] -= (int64_t)(fixed[l] / blk_);
    }
  }
  nslots_cached_ = *std::min_element(group_floor_.begin(), group_floor_.end());
  auto blocks_for = [&](uint32_t l, uint64_t n) -> size_t {
    return n * sb[l] > fixed[l] ? cdiv(n * sb[l] - fixed[l], blk_) : 0;
  };
  if (first) {
    kv_own_ = kv_pages_;
    ring_own_ = kv_res_;
    for (uint32_t x = 0; x < nkv; x++)
      (kv_ring_[x] ? ring_own_ : kv_own_) = std::min(kv_ring_[x] ? ring_own_ : kv_own_, kv_pages_of(x, 0));
  }
  std::vector<size_t> kv_now(ng, 0);
  for (uint32_t x = 0; x < nkv; x++) kv_now[kv_g_[x]] += kv_blocks_for(x, kv_level(x, kv_own_, ring_own_));
  std::vector<size_t> dyn(shape_.layers, 0);
  for (uint32_t g = 0; g < ng; g++) {
    if (first) {
      auto need = [&](uint64_t n) {
        size_t b = kv_now[g];
        for (uint32_t l = groups_[g].l0; l < groups_[g].l1; l++) b += blocks_for(l, n);
        return b;
      };
      uint64_t n = group_floor_[g];
      uint64_t cap = opt_.experts_per_layer >= 0 ? std::min<uint64_t>(shape_.experts, (uint64_t)opt_.experts_per_layer)
                                                 : shape_.experts;
      while (n < cap && (int64_t)need(n + 1) <= free[g]) n++;
      for (uint32_t l = groups_[g].l0; l < groups_[g].l1; l++) dyn[l] = blocks_for(l, n);
    } else {
      for (uint32_t l = groups_[g].l0; l < groups_[g].l1; l++) dyn[l] = blocks_for(l, count[l]);
    }
    int64_t spare = free[g] - (int64_t)kv_now[g];
    for (uint32_t l = groups_[g].l0; l < groups_[g].l1; l++) spare -= (int64_t)dyn[l];
    if (spare < 0)
      throw std::runtime_error("the cards no longer have room for the KV pool and the cache they held before the sleep");
  }
  for (auto &card : cards_) {
    for (int64_t i = 0; i < free[card->g]; i++) card->spare.push_back(rt_->vm_create(card->dev, blk_));
    card->cache.resize(shape_.layers);
    for (uint32_t l = card->l0; l < card->l1; l++) {
      Region &r = card->cache[l];
      r.va = static_cast<uint8_t *>(rt_->vm_reserve(card->dev, cdiv(shape_.experts * sb[l], blk_) * blk_));
      r.fixed = fixed[l];
      rt_->vm_map(r.va, r.fixed, rt_->vm_create(card->dev, r.fixed));
      card->layers[l].cache = r.va;
      map_cache(*card, l, dyn[l]);
    }
  }
  grow_kv(kv_own_, ring_own_);
  run_vm(false);
  for (uint32_t l = 0; l < shape_.layers; l++) {
    const uint32_t s = cache_slots(l, dyn[l]);
    count[l] = first ? s : std::min(count[l], s);
  }
}

// Layer l's cache on a card at `blocks` blocks past its fixed part: blocks from the spare ones, or back to them. The
// maps are queued (run_vm).
void Model::map_cache(Card &card, uint32_t l, size_t blocks) {
  Region &r = card.cache[l];
  while (r.blocks.size() < blocks) {
    if (card.spare.empty()) throw std::logic_error("map_cache: no spare block");
    r.blocks.push_back(card.spare.back());
    card.spare.pop_back();
    vm_ops_.push_back({r.va + r.fixed + (r.blocks.size() - 1) * blk_, r.blocks.back()});
  }
  while (r.blocks.size() > blocks) {
    vm_ops_.push_back({r.va + r.fixed + (r.blocks.size() - 1) * blk_, nullptr});
    card.spare.push_back(r.blocks.back());
    r.blocks.pop_back();
  }
}

// The pool's pages [0, pages) and the ring's [0, ring) backed on every card, from the spare blocks; the maps queued
// (run_vm).
void Model::grow_kv(uint32_t pages, uint32_t ring) {
  pages = std::min(pages, kv_pages_);
  ring = std::min(ring, kv_res_);
  for (auto &card : cards_)
    for (uint32_t x = 0; x < card->kv.size(); x++) {
      Region &r = card->kv[x];
      if (!r.va) continue;
      while (r.blocks.size() < kv_blocks_for(x, kv_level(x, pages, ring))) {
        if (card->spare.empty()) throw std::logic_error("grow_kv: no spare block");
        r.blocks.push_back(card->spare.back());
        card->spare.pop_back();
        vm_ops_.push_back({r.va + r.fixed + (r.blocks.size() - 1) * blk_, r.blocks.back()});
      }
    }
  own_levels();
}

// kv_own_ and ring_own_ from the blocks the regions hold.
void Model::own_levels() {
  kv_own_ = kv_pages_;
  ring_own_ = kv_res_;
  for (uint32_t x = 0; x < kv_unit_.size(); x++) {
    const uint32_t p = kv_pages_of(x, kv_home(x).blocks.size());
    (kv_ring_[x] ? ring_own_ : kv_own_) = std::min(kv_ring_[x] ? ring_own_ : kv_own_, p);
  }
}

// The blocks of the pool's pages from `pages` up and the ring's from `ring` up back to the spare ones: the caller has
// nothing in the pool's, and the ring is trimmed first, so no list reads them, and the unmaps run beside the steps.
// Pages that the fixed parts or the last block hold give nothing back: then nothing runs and nothing is logged.
void Model::shrink_kv(uint32_t pages, uint32_t ring) {
  const auto t0 = std::chrono::steady_clock::now();
  pages = std::min(pages, kv_pages_);
  ring = std::min(ring, kv_res_);
  bool gave = false;
  if (kv_res_) {
    uint32_t R = kv_res_;
    for (uint32_t x = 0; x < kv_unit_.size(); x++)
      if (kv_ring_[x]) R = std::min(R, kv_pages_of(x, kv_blocks_for(x, ring)));
    if (R < ring_level_) {
      ring_resize(R);
      gave = true;
    }
  }
  for (auto &card : cards_)
    for (uint32_t x = 0; x < card->kv.size(); x++) {
      Region &r = card->kv[x];
      if (!r.va) continue;
      while (r.blocks.size() > kv_blocks_for(x, kv_level(x, pages, ring))) {
        vm_ops_.push_back({r.va + r.fixed + (r.blocks.size() - 1) * blk_, nullptr});
        card->spare.push_back(r.blocks.back());
        r.blocks.pop_back();
        gave = true;
      }
    }
  if (!gave) return;
  own_levels();
  run_vm(true);
  log_share("the KV gave memory back", t0);
}

// The blocks to back the pages [0, pages): the spare ones, then each next block from the layer whose experts it
// would put out are the coldest, by the routing counts, per group.
void Model::plan_evict(uint32_t pages, uint32_t ring, bool beside) {
  PROF_SCOPE_ARGS("swap.evict.plan", kSwap, pages, ring);
  pages = std::min(pages, kv_pages_);
  ring = std::min(ring, kv_res_);
  const uint32_t ng = ngroups();
  std::vector<size_t> need(ng, 0), want(ng, 0);
  for (uint32_t x = 0; x < kv_unit_.size(); x++) {
    const size_t w = kv_blocks_for(x, kv_level(x, pages, ring)), have = kv_home(x).blocks.size();
    need[kv_g_[x]] += w > have ? w - have : 0;
  }
  bool any_evict = false;
  for (uint32_t g = 0; g < ng; g++) {
    const size_t sp = group_card(g, 0).spare.size();
    if (need[g] > sp) {
      want[g] = need[g] - sp;
      any_evict = true;
    }
  }
  if (!any_evict) {
    grow_kv(pages, ring);
    run_vm(beside);
    return;
  }
  struct Side {
    std::vector<uint32_t> cold;  // cached experts, coldest first
    size_t blocks = 0, take = 0;
  };
  std::vector<Side> side(shape_.layers);
  for (uint32_t l = 0; l < shape_.layers; l++) {
    const HostLayer &hl = *host_layers_[l];
    const float *u = &use_[(size_t)l * shape_.experts];
    for (uint32_t e = 0; e < shape_.experts; e++)
      if (hl.slot_of[e] >= 0) side[l].cold.push_back(e);
    std::sort(side[l].cold.begin(), side[l].cold.end(),
              [&](uint32_t a, uint32_t b) { return u[a] != u[b] ? u[a] < u[b] : a > b; });
    side[l].blocks = home(l).cache[l].blocks.size();
  }
  // Experts layer l puts out when it gives up t blocks: those its slots no longer hold.
  auto out = [&](uint32_t l, size_t t) -> size_t {
    const size_t c = side[l].cold.size(), s = cache_slots(l, side[l].blocks - t);
    return c > s ? c - s : 0;
  };
  for (uint32_t g = 0; g < ng; g++) {
    for (size_t w = want[g]; w > 0; w--) {
      int best = -1;
      float best_cost = 0;
      for (uint32_t l = groups_[g].l0; l < groups_[g].l1; l++) {
        Side &sd = side[l];
        if (sd.take == sd.blocks) continue;
        float cost = 0;
        for (size_t i = out(l, sd.take); i < out(l, sd.take + 1); i++)
          cost += use_[(size_t)l * shape_.experts + sd.cold[i]];
        // The cheapest; between equals, the layer with the most experts on the cards.
        if (best < 0 || cost < best_cost ||
            (cost == best_cost && sd.cold.size() - out(l, sd.take) > side[best].cold.size() - out(best, side[best].take)))
          best = (int)l, best_cost = cost;
      }
      if (best < 0) throw std::logic_error("plan_evict: the caches have no blocks left");
      side[best].take++;
    }
  }
  for (uint32_t l = 0; l < shape_.layers; l++) {
    if (!side[l].take) continue;
    const size_t k = out(l, side[l].take);
    const HostLayer &hl = *host_layers_[l];
    if (hl.uncached.size() + k > hl.pieces.size()) throw std::logic_error("plan_evict: no staging position left");
    evict_next_.push_back({l, (uint32_t)side[l].take, (uint32_t)hl.uncached.size(),
                           std::vector<uint32_t>(side[l].cold.begin(), side[l].cold.begin() + (long)k)});
  }
  evict_to_ = pages;
  ring_to_ = ring;
}

void Model::fill_evict(Pool &pool) {
  PROF_SCOPE_ARGS("swap.evict.fill", kIo, 0, 0);
  std::vector<std::pair<const Evict *, uint32_t>> v;
  for (const Evict &ev : evict_next_)
    for (uint32_t k = 0; k < ev.victims.size(); k++) v.push_back({&ev, k});
  pool.run(v.size(), [&](uint64_t i) {
    const Evict &ev = *v[i].first;
    fill_piece(ev.l, ev.victims[v[i].second], host_layers_[ev.l]->pieces[ev.first + v[i].second]);
  });
  for (const Evict &ev : evict_next_)
    for (uint32_t e : ev.victims) release_expert(ev.l, e);
}

// The planned eviction, its pieces filled: the experts in the slots a layer gives up move into the slots below that
// its victims or nothing hold, the victims join the staging, the blocks go to the pool. The copies and the maps are
// waited for once; then no list reads the blocks given up, and beside: they move beside the steps.
void Model::apply_evict(std::chrono::steady_clock::time_point t0, bool beside) {
  PROF_SCOPE_ARGS("swap.evict.apply", kSwap, beside ? 1 : 0, 0);
  std::vector<size_t> keep;  // each eviction's layer's blocks after it
  for (const Evict &ev : evict_next_) {
    HostLayer &hl = *host_layers_[ev.l];
    const uint32_t g = layer_group_[ev.l], W = group_width(g);
    const size_t blocks = home(ev.l).cache[ev.l].blocks.size();
    keep.push_back(blocks - ev.take);
    const uint32_t old = cache_slots(ev.l, blocks), now = cache_slots(ev.l, blocks - ev.take);
    std::vector<int32_t> at(old, -1);
    for (uint32_t e = 0; e < shape_.experts; e++)
      if (hl.slot_of[e] >= 0) at[hl.slot_of[e]] = (int32_t)e;
    std::vector<bool> victim(shape_.experts, false);
    for (uint32_t e : ev.victims) victim[e] = true;
    std::vector<uint32_t> holes;
    for (uint32_t s = 0; s < now; s++)
      if (at[s] < 0 || victim[at[s]]) holes.push_back(s);
    std::vector<std::pair<uint32_t, uint32_t>> moves;  // slot from, slot to
    for (uint32_t s = now, h = 0; s < old; s++)
      if (at[s] >= 0 && !victim[at[s]]) moves.push_back({s, holes.at(h++)});
    // The up list runs in order: each layer's maps are copied after its experts.
    for (uint32_t c = 0; c < W; c++) {
      Card &card = group_card(g, c);
      Layer &L = card.layers[ev.l];
      for (auto [from, to] : moves)
        card.up->copy(L.cache + (uint64_t)to * L.slot_bytes, L.cache + (uint64_t)from * L.slot_bytes, L.slot_bytes);
    }
    for (auto [from, to] : moves) hl.slot_of[at[from]] = (int32_t)to;
    for (uint32_t k = 0; k < ev.victims.size(); k++) {
      const uint32_t e = ev.victims[k], pos = ev.first + k;
      if (pos != hl.uncached.size()) throw std::logic_error("apply_evict: staging out of step");
      uint8_t *p = hl.pieces[pos];
      hl.slot_of[e] = -1;
      hl.stage_of[e] = (int32_t)pos;
      hl.uncached.push_back(e);
      hl.arena[e] = p;
      hl.weights[e] = {p, p + hl.gate_bytes, p + 2 * hl.gate_bytes, hl.down_parts};
    }
    for (uint32_t c = 0; c < W; c++) {
      Card &card = group_card(g, c);
      card.up->copy(card.layers[ev.l].slot_map, hl.slot_of.data(), shape_.experts * 4);
      if (card.pc && !card.pc->stage_map.empty() && card.pc->stage_map[ev.l])
        card.up->copy(card.pc->stage_map[ev.l], hl.stage_of.data(), shape_.experts * 4);
    }
  }
  for (auto &card : cards_) card->up->synchronize();
  for (size_t i = 0; i < evict_next_.size(); i++) {
    const uint32_t l = evict_next_[i].l, g = layer_group_[l];
    for (uint32_t c = 0; c < group_width(g); c++) map_cache(group_card(g, c), l, keep[i]);
  }
  if (!evict_next_.empty()) copies_dirty_ = true;
  evict_next_.clear();
  grow_kv(evict_to_, ring_to_);
  run_vm(beside);
  log_share("the cache gave memory to the KV", t0);
}

// Up to max experts back into the caches, the hottest left out first: into a layer's empty slots, or the slots of a
// spare block. apply_round maps the blocks and copies them in, as for swaps.
void Model::plan_refills(uint32_t max) {
  PROF_SCOPE_ARGS("swap.refill.plan", kSwap, max, 0);
  std::vector<size_t> spare(ngroups());
  for (uint32_t g = 0; g < ngroups(); g++) spare[g] = group_card(g, 0).spare.size();
  struct Side {
    std::vector<uint32_t> hot;   // uncached experts, hottest first
    std::vector<int32_t> empty;  // empty slots, the lowest last
    size_t blocks = 0, next = 0;
  };
  std::vector<Side> side(shape_.layers);
  for (uint32_t l = 0; l < shape_.layers; l++) {
    const HostLayer &hl = *host_layers_[l];
    const float *u = &use_[(size_t)l * shape_.experts];
    Side &sd = side[l];
    sd.hot = hl.uncached;
    std::sort(sd.hot.begin(), sd.hot.end(), [&](uint32_t a, uint32_t b) { return u[a] != u[b] ? u[a] > u[b] : a < b; });
    sd.blocks = home(l).cache[l].blocks.size();
    const uint32_t n = cache_slots(l, sd.blocks);
    std::vector<bool> used(n, false);
    for (uint32_t e = 0; e < shape_.experts; e++)
      if (hl.slot_of[e] >= 0) used[hl.slot_of[e]] = true;
    for (uint32_t s = n; s-- > 0;)
      if (!used[s]) sd.empty.push_back((int32_t)s);
  }
  for (uint32_t done = 0; done < max; done++) {
    int best = -1;
    for (uint32_t l = 0; l < shape_.layers; l++) {
      const Side &sd = side[l];
      if (sd.next == sd.hot.size()) continue;
      const uint32_t g = layer_group_[l];
      if (sd.empty.empty() && (spare[g] == 0 || cache_slots(l, sd.blocks + 1) == cache_slots(l, sd.blocks))) continue;
      if (best < 0 || use_[(size_t)l * shape_.experts + sd.hot[sd.next]] >
                          use_[(size_t)best * shape_.experts + side[best].hot[side[best].next]])
        best = (int)l;
    }
    if (best < 0) break;
    Side &sd = side[best];
    if (sd.empty.empty()) {
      const uint32_t s0 = cache_slots(best, sd.blocks), s1 = cache_slots(best, sd.blocks + 1);
      sd.blocks++;
      spare[layer_group_[best]]--;
      for (uint32_t s = s1; s-- > s0;) sd.empty.push_back((int32_t)s);
    }
    swap_next_.push_back({(uint32_t)best, sd.hot[sd.next++], kNoExpert, nullptr, sd.empty.back()});
    sd.empty.pop_back();
  }
}

// The host's maps after a refill: in takes its slot and leaves the staging; the expert at the last staging position
// takes in's position, its weights moved into in's piece (moves), so the positions stay 0 .. uncached - 1.
void Model::refill_maps(const SwapPlan &w, std::vector<PieceMove> &moves) {
  HostLayer &hl = *host_layers_[w.l];
  const uint32_t pos = (uint32_t)hl.stage_of[w.in], last = (uint32_t)hl.uncached.size() - 1;
  if (pos != last) {
    const uint32_t x = hl.uncached[last];
    uint8_t *p = hl.pieces[pos];
    moves.push_back({p, hl.pieces[last], 2 * hl.gate_bytes + hl.down_bytes});
    hl.arena[x] = p;
    hl.weights[x] = {p, p + hl.gate_bytes, p + 2 * hl.gate_bytes, hl.down_parts};
    hl.stage_of[x] = (int32_t)pos;
    hl.uncached[pos] = x;
  }
  hl.uncached.pop_back();
  hl.stage_of[w.in] = -1;
  hl.arena[w.in] = nullptr;
  hl.weights[w.in] = {};
  hl.slot_of[w.in] = w.slot;
  copies_dirty_ = true;
}

// The staging after the chosen round: its refills as refill_maps leaves it, then its eviction's victims.
Model::Staging Model::staging_after() const {
  Staging st = staging_now();
  auto at = [&](uint32_t l, uint32_t pos) {
    const HostLayer &hl = *host_layers_[l];
    uint8_t *p = hl.pieces[pos];
    return ExpertWeights{p, p + hl.gate_bytes, p + 2 * hl.gate_bytes, hl.down_parts};
  };
  std::vector<std::pair<uint32_t, uint32_t>> refills;  // layer, staging position: the highest first, as apply_round
  for (const SwapPlan &w : swap_next_)
    if (w.out == kNoExpert) refills.push_back({w.l, (uint32_t)host_layers_[w.l]->stage_of[w.in]});
  std::sort(refills.begin(), refills.end(), [](const auto &a, const auto &b) { return a.second > b.second; });
  for (auto [l, pos] : refills) {
    if (pos + 1 != st[l].size()) st[l][pos] = at(l, pos);
    st[l].pop_back();
  }
  for (const Evict &ev : evict_next_)
    for (uint32_t k = 0; k < ev.victims.size(); k++) st[ev.l].push_back(at(ev.l, ev.first + k));
  return st;
}

// After a round that changed the staging: the copy list recorded behind it in place of the one before.
void Model::install_copies() {
  PROF_SCOPE("swap.copies", kSwap);
  if (next_copies_.empty()) return;
  for (size_t c = 0; copies_dirty_ && c < cards_.size(); c++)
    if (next_copies_[c]) std::swap(cards_[c]->pc->copy, next_copies_[c]);
  if (copies_dirty_) copy_count_ = next_copy_count_;
  copies_dirty_ = false;
  for (auto &list : next_copies_)
    if (list) retired_.push_back(std::move(list));
  next_copies_.clear();
}

void Model::kv_need(uint32_t in_use, uint32_t resident) {
  PROF_SCOPE_ARGS("decode.kv_need", kDecode, in_use, resident);
  if (!share_) return;
  kv_want_ = std::min(in_use, kv_pages_);
  ring_want_ = std::min(resident, kv_res_);
  auto backed = [&] { return kv_want_ <= kv_mapped_ && ring_want_ <= ring_mapped_; };
  reap_remap();
  if (!backed()) finish_remap();
  if (!backed()) {
    if (swap_bg_.joinable()) swap_bg_.join();
    apply_round();
    finish_remap();
  }
  if (!backed()) {
    const auto t0 = std::chrono::steady_clock::now();
    plan_evict(std::min(kv_pages_, kv_want_ + kv_margin_), std::min(kv_res_, ring_want_ + kv_margin_), false);
    if (!evict_next_.empty()) {
      fill_evict(*pool_);
      apply_evict(t0, false);
    }
    if (!backed()) throw std::logic_error("kv_need: the pages are not backed");
  }
  ring_sync();
}

void Model::kv_ahead() {
  PROF_SCOPE("decode.kv_ahead", kDecode);
  if (!share_) return;
  reap_remap();
  ring_sync();
  if (!evict_next_.empty()) return;
  if (kv_own_ >= std::min(kv_pages_, kv_want_ + kv_margin_) &&
      (!kv_res_ || ring_own_ >= std::min(kv_res_, ring_want_ + kv_margin_)))
    return;
  if (swap_bg_.joinable()) swap_bg_.join();
  if (!swap_next_.empty()) apply_round();
  plan_evict(std::min(kv_pages_, kv_want_ + 2 * kv_margin_), std::min(kv_res_, ring_want_ + 2 * kv_margin_), true);
  if (!evict_next_.empty()) start_round();  // the eviction only: no swaps chosen with it
}

// The ring's size on the cards (kst[4]) set to R: shrinking, kvs_trim frees the slots from R up first, and the steps
// claim again (kvs_to_). Between steps.
void Model::ring_resize(uint32_t R) {
  PROF_SCOPE_ARGS("io.ring.resize", kIo, R, ring_level_);
  if (!kv_res_ || R == ring_level_) return;
  for (auto &card : cards_) {
    for (uint32_t l = card->l0; l < card->l1; l++) {
      auto &L = card->layers[l];
      if (!L.attn) continue;
      card->up->launch(kernel(card->dev, "qwen4exp", "kvs_trim"), {L.where, L.spage, L.ref, L.kst, R}, 1, 1, 1, 1024);
    }
    card->up->synchronize();
  }
  if (R < ring_level_) std::fill(kvs_to_.begin(), kvs_to_.end(), 0);
  ring_level_ = R;
}

// The ring's size on the cards follows the pages backed now.
void Model::ring_sync() {
  PROF_SCOPE("io.ring.sync", kIo);
  if (kv_res_ && share_) ring_resize(ring_mapped_);
}

void Model::kvs_drop(uint32_t slot, uint32_t pages) {
  PROF_SCOPE_ARGS("io.kvs_drop", kIo, slot, pages);
  if (!kv_res_ || slot >= opt_.slots || pages == 0) return;
  wait_commit();
  for (auto &card : cards_) {
    for (uint32_t l = card->l0; l < card->l1; l++) {
      auto &L = card->layers[l];
      if (!L.attn) continue;
      card->up->launch(kernel(card->dev, "qwen4exp", "kvs_drop"),
                       {card->ptab, npp_, kv_pages_, slot, pages, L.where, L.spage, L.ref}, 64, 1, 1, 256);
    }
    card->up->synchronize();
  }
  std::fill(kvs_to_.begin(), kvs_to_.end(), 0);  // the table may name another slot's pages past the slot's own
}

uint32_t Model::experts_cached() const {
  uint64_t sum = 0;
  for (auto &hl : host_layers_) sum += shape_.experts - (uint32_t)hl->uncached.size();
  return (uint32_t)(sum / shape_.layers);
}

// The queued maps in order, after the last batch: now, or beside the steps on their own thread. Pages leaving the
// pool are not backed from now; pages joining it once the batch ends.
void Model::run_vm(bool beside) {
  PROF_SCOPE_ARGS("io.vm", kIo, beside ? 1 : 0, 0);
  finish_remap();
  kv_mapped_ = std::min(kv_mapped_, kv_own_);
  ring_mapped_ = std::min(ring_mapped_, ring_own_);
  if (vm_ops_.empty()) {
    kv_mapped_ = kv_own_;
    ring_mapped_ = ring_own_;
    return;
  }
  std::vector<VmOp> ops = std::move(vm_ops_);
  vm_ops_.clear();
  auto run = [this](const std::vector<VmOp> &v) {
    for (const VmOp &op : v)
      if (op.block) rt_->vm_map(op.va, blk_, op.block);
      else rt_->vm_unmap(op.va, blk_);
  };
  if (!beside) {
    run(ops);
    kv_mapped_ = kv_own_;
    ring_mapped_ = ring_own_;
    return;
  }
  remap_to_ = kv_own_;
  ring_remap_to_ = ring_own_;
  remap_end_ = false;
  remap_bg_ = std::thread([this, run, ops = std::move(ops)] {
    const auto t0 = std::chrono::steady_clock::now();
    try {
      run(ops);
      std::fprintf(stderr, "engine: %zu blocks mapped or unmapped beside the steps in %.1f ms\n", ops.size(),
                   std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    } catch (const std::exception &ex) {
      remap_err_ = ex.what();
    }
    remap_end_ = true;
  });
}

void Model::finish_remap() {
  if (!remap_bg_.joinable()) return;
  remap_bg_.join();
  kv_mapped_ = remap_to_;
  ring_mapped_ = ring_remap_to_;
  if (!remap_err_.empty()) {
    std::string err = std::move(remap_err_);
    remap_err_.clear();
    throw std::runtime_error("moving the KV split's blocks: " + err);
  }
}

void Model::reap_remap() {
  if (remap_bg_.joinable() && remap_end_) finish_remap();
}

// A change of the split, on stderr: t0, when given, the time it took from.
void Model::log_share(const char *why, std::chrono::steady_clock::time_point t0) {
  uint32_t lo = shape_.experts, hi = 0;
  uint64_t sum = 0;
  for (auto &hl : host_layers_) {
    const uint32_t n = shape_.experts - (uint32_t)hl->uncached.size();
    lo = std::min(lo, n), hi = std::max(hi, n), sum += n;
  }
  char took[32] = "";
  if (t0 != std::chrono::steady_clock::time_point{})
    std::snprintf(took, sizeof took, " in %.1f ms",
                  std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  char ring[64] = "";
  if (kv_res_) std::snprintf(ring, sizeof ring, "; resident ring %u of %u pages, %u wanted", ring_own_, kv_res_, ring_want_);
  size_t spare_min = SIZE_MAX;
  for (uint32_t g = 0; g < ngroups(); g++) spare_min = std::min(spare_min, group_card(g, 0).spare.size());
  std::fprintf(stderr,
               "engine: %s%s: KV pages %u backed, %u in use%s; experts cached a layer %.1f (%u-%u, at least %u); %zu "
               "blocks spare\n",
               why, took, kv_own_, kv_want_, ring, (double)sum / shape_.layers, lo, hi, nslots_cached_, spare_min);
}

}  // namespace engine::qwen4exp
