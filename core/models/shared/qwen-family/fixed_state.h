// Qwen's checkpoint order: each card's DeltaNet convolution and recurrent states, then its PLE history. The caller owns
// synchronization with model steps and checks the slot before copying.
#pragma once

#include <cstdint>

namespace engine::qwen_family {

// Calls f(device pointer, bytes) for each region of the slot's fixed state on a card, in a fixed order.
template <class Card, class F>
void for_regions(Card &card, uint32_t slot, F &&f) {
  for (uint32_t l = card.l0; l < card.l1; l++) {
    auto &L = card.layers[l];
    if (L.attn) continue;
    f(reinterpret_cast<uint8_t *>(L.conv_state + slot * L.conv_stride), L.conv_stride * 4);
    f(reinterpret_cast<uint8_t *>(L.S + slot * L.S_stride), L.S_stride * 4);
  }
  if (card.holds(1))
    f(reinterpret_cast<uint8_t *>(card.ple_hist + slot * card.ple_stride), card.ple_stride * 4);
}

template <class Cards>
uint64_t fixed_state_bytes(const Cards &cards) {
  uint64_t n = 0;
  for (auto &card : cards) for_regions(*card, 0, [&](uint8_t *, uint64_t b) { n += b; });
  return n;
}

template <class Cards>
void read_fixed_state(const Cards &cards, uint32_t slot, uint8_t *dst) {
  for (auto &card : cards) {
    for_regions(*card, slot, [&](uint8_t *p, uint64_t b) {
      card->up->copy(dst, p, b);
      dst += b;
    });
    card->up->synchronize();
  }
}

template <class Cards>
void write_fixed_state(const Cards &cards, uint32_t slot, const uint8_t *src) {
  for (auto &card : cards) {
    for_regions(*card, slot, [&](uint8_t *p, uint64_t b) {
      card->up->copy(p, src, b);
      src += b;
    });
    card->up->synchronize();
  }
}

}  // namespace engine::qwen_family
