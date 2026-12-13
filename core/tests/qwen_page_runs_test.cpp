// Whole-page checkpoint layout for one and two Qwen4 cards. Host buffers stand in for each device and streamed region.
// Each model's private layout header has its own translation unit: qwen4exp's checks are in qwen4exp_page_runs.cpp.
#include <array>
#include <cstdint>
#include <utility>
#include <vector>

#include "models/qwen4/model_impl.h"
#include "models/shared/qwen-family/page_runs.h"
#include "test_util.h"

namespace {

struct Span {
  uint8_t *at;
  uint64_t bytes;
  bool host;
  bool operator==(const Span &) const = default;
};

void check(uint32_t cards, uint32_t c, bool streamed) {
  engine::qwen4::Shape shape{};
  shape.att_key = 256;
  shape.idx_d = 128;
  engine::qwen4::Model::Card card;
  card.c = c;
  card.C = cards;
  card.l0 = 0;
  card.l1 = 3;
  card.nkv = 2 / cards;
  card.layers.resize(3);  // attention, recurrent, attention
  std::array<std::array<std::vector<uint8_t>, 6>, 2> buffers;
  std::vector<Span> expected, actual;
  const uint32_t pages[] = {0, 1, 2, 5};
  const uint32_t kv = 4 * card.nkv * 272, raw = 4 * 136, pooled = 128 * 4;
  for (uint32_t i = 0; i < 2; i++) {
    auto &L = card.layers[2 * i];
    auto &b = buffers[i];
    for (auto &region : b) region.resize(6 * kv);
    L.attn = true;
    L.kc = b[0].data();
    L.vc = b[1].data();
    L.khost = b[2].data();
    L.vhost = b[3].data();
    L.raw = b[4].data();
    L.pooled = reinterpret_cast<float *>(b[5].data());

    // K and V keep the page IDs; the indexer stores only this card's pages, at local page p / cards.
    auto runs_0125 = [&](uint8_t *p, uint32_t bytes, bool host) {
      expected.push_back({p, 3 * bytes, host});
      expected.push_back({p + 5 * bytes, bytes, host});
    };
    runs_0125(streamed ? L.khost : L.kc, kv, streamed);
    runs_0125(streamed ? L.vhost : L.vc, kv, streamed);
    for (auto [p, bytes] : {std::pair{b[4].data(), raw}, std::pair{b[5].data(), pooled}}) {
      if (cards == 1) {
        runs_0125(p, bytes, false);
      } else if (c == 0) {
        expected.push_back({p, 2 * bytes, false});  // pages 0 and 2
      } else {                                      // pages 1 and 5
        expected.push_back({p, bytes, false});
        expected.push_back({p + 2 * bytes, bytes, false});
      }
    }
  }
  engine::qwen_family::for_page_runs(card, shape, streamed, pages, 4, [&](uint8_t *at, uint64_t bytes, bool host) {
    actual.push_back({at, bytes, host});
  });
  EXPECT(actual == expected, "checkpoint runs differ: card %u of %u, streamed = %d", c, cards, streamed);
}

}  // namespace

void check_qwen4exp_page_runs();

int main() {
  for (uint32_t cards : {1u, 2u})
    for (uint32_t c = 0; c < cards; c++)
      for (bool streamed : {false, true}) check(cards, c, streamed);
  check_qwen4exp_page_runs();
  return 0;
}
