// The model's recorded steps use a ring of resident KV pages.
#include <algorithm>

#include "model_impl.h"
#include "prof/prof.h"

namespace engine::qwen4exp {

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

}  // namespace engine::qwen4exp
