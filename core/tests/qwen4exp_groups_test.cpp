// Host-only tests for qwen4exp asymmetric layer groups (groups.h).
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "models/qwen4exp/groups.h"
#include "test_util.h"

using namespace engine::qwen4exp;

namespace {

constexpr uint64_t kGiB = 1ull << 30;

std::vector<std::vector<bool>> full_p2p(uint32_t n) {
  std::vector<std::vector<bool>> m(n, std::vector<bool>(n, true));
  for (uint32_t i = 0; i < n; i++) m[i][i] = false;
  return m;
}

std::vector<std::vector<bool>> no_p2p(uint32_t n) { return std::vector<std::vector<bool>>(n, std::vector<bool>(n, false)); }

void test_default_widths_and_coverage() {
  for (uint32_t n = 1; n <= 8; n++) {
    const auto w = default_group_widths(n);
    uint32_t sum = 0, singles = 0;
    for (uint32_t x : w) {
      EXPECT(x == 1 || x == 2, "width is 1 or 2");
      sum += x;
      if (x == 1) singles++;
    }
    EXPECT(sum == n, "default widths sum to ncards");
    EXPECT(singles <= 1, "at most one single card group");

    std::vector<uint64_t> vram(n, 24 * kGiB);
    const auto gs = plan_groups(n, vram, full_p2p(n), 48);
    EXPECT(gs.size() == w.size(), "group count matches widths");
    EXPECT(page_classes_of(gs) == (n == 1 ? 1u : 2u), "page classes 1 for 1 card, 2 for 2..8");
    uint32_t cur = 0;
    std::vector<bool> seen(n, false);
    for (size_t i = 0; i < gs.size(); i++) {
      EXPECT(gs[i].g == i, "group index matches position");
      EXPECT(gs[i].l0 == cur && gs[i].l1 > gs[i].l0, "contiguous non-empty layer range");
      cur = gs[i].l1;
      for (uint32_t r = 0; r < gs[i].w; r++) {
        EXPECT(gs[i].devs[r] < n && !seen[gs[i].devs[r]], "each physical card used once");
        seen[gs[i].devs[r]] = true;
      }
    }
    EXPECT(cur == 48, "all 48 layers covered");
  }
}

void test_equal_vram_splits() {
  // 3 equal 24 GiB cards without head/draft bias: exact 32 + 16 layers.
  {
    const auto gs = plan_groups(3, {24 * kGiB, 24 * kGiB, 24 * kGiB}, full_p2p(3), 48, 0);
    EXPECT(gs.size() == 2, "3 cards -> 2 groups");
    EXPECT(gs[0].w == 2 && gs[0].l0 == 0 && gs[0].l1 == 32, "3 equal cards: g0 gets 32 layers");
    EXPECT(gs[1].w == 1 && gs[1].l0 == 32 && gs[1].l1 == 48, "3 equal cards: g1 gets 16 layers");
  }
  // 4 equal 24 GiB cards without head/draft bias: exact 24 + 24 layers.
  {
    const auto gs = plan_groups(4, std::vector<uint64_t>(4, 24 * kGiB), full_p2p(4), 48, 0);
    EXPECT(gs.size() == 2 && gs[0].l1 == 24 && gs[1].l1 == 48, "4 equal cards: 24 + 24");
  }
  // 5 equal cards: [19, 19, 10] (Hamilton remainders 0.2, 0.2, 0.6).
  {
    const auto gs = plan_groups(5, std::vector<uint64_t>(5, 24 * kGiB), full_p2p(5), 48, 0);
    EXPECT(gs.size() == 3, "5 cards -> 3 groups");
    EXPECT(gs[0].l1 - gs[0].l0 == 19 && gs[1].l1 - gs[1].l0 == 19 && gs[2].l1 - gs[2].l0 == 10,
           "5 equal cards: 19 + 19 + 10");
  }
  // 7 equal cards: [14, 14, 13, 7].
  {
    const auto gs = plan_groups(7, std::vector<uint64_t>(7, 24 * kGiB), full_p2p(7), 48, 0);
    EXPECT(gs.size() == 4, "7 cards -> 4 groups");
    EXPECT(gs[0].l1 - gs[0].l0 == 14 && gs[1].l1 - gs[1].l0 == 14 && gs[2].l1 - gs[2].l0 == 13 &&
               gs[3].l1 - gs[3].l0 == 7,
           "7 equal cards: 14 + 14 + 13 + 7");
  }
  // 8 equal cards: [12, 12, 12, 12].
  {
    const auto gs = plan_groups(8, std::vector<uint64_t>(8, 24 * kGiB), full_p2p(8), 48, 0);
    EXPECT(gs.size() == 4, "8 cards -> 4 groups");
    for (const auto &g : gs) EXPECT(g.l1 - g.l0 == 12, "8 equal cards: 12 layers each");
  }
}

void test_mixed_vram_and_head_draft() {
  // 24 + 16 + 24 GiB with no P2P: must pair the two 24 GiB cards (0, 2) and leave 16 GiB (1) as single!
  const auto gs = plan_groups(3, {24 * kGiB, 16 * kGiB, 24 * kGiB}, no_p2p(3), 48, 0);
  EXPECT(gs.size() == 2, "3 mixed cards -> 2 groups");
  EXPECT(gs[0].w == 2 && gs[0].devs[0] == 0 && gs[0].devs[1] == 2 && !gs[0].p2p, "pairs the two 24 GiB cards");
  EXPECT(gs[1].w == 1 && gs[1].devs[0] == 1, "leaves 16 GiB card as single");
  EXPECT(gs[0].l1 - gs[0].l0 == 36 && gs[1].l1 - gs[1].l0 == 12, "48 GiB vs 16 GiB -> 36 + 12 layers");

  // With 2 GiB head+draft overhead on the last group: 48 vs 14 -> 37 + 11 layers.
  const auto gd = plan_groups(3, {24 * kGiB, 16 * kGiB, 24 * kGiB}, no_p2p(3), 48, 2 * kGiB);
  EXPECT(gd[0].l1 - gd[0].l0 == 37 && gd[1].l1 - gd[1].l0 == 11, "head+draft shifts 1 layer off the 16 GiB last group");
}

void test_p2p_topology_pairing() {
  // 3 cards where only (0, 2) have P2P: must pair (0, 2) even though (0, 1) comes first in card order.
  auto p = no_p2p(3);
  p[0][2] = p[2][0] = true;
  const auto gs = plan_groups(3, {24 * kGiB, 24 * kGiB, 24 * kGiB}, p, 48, 0);
  EXPECT(gs[0].devs[0] == 0 && gs[0].devs[1] == 2 && gs[0].p2p, "pairs P2P cards (0, 2)");
  EXPECT(gs[1].devs[0] == 1, "leaves non-P2P card 1 as single");

  // 4 cards with two P2P islands (0, 3) and (1, 2).
  auto p4 = no_p2p(4);
  p4[0][3] = p4[3][0] = true;
  p4[1][2] = p4[2][1] = true;
  const auto g4 = plan_groups(4, std::vector<uint64_t>(4, 24 * kGiB), p4, 48, 0);
  EXPECT(g4[0].devs[0] == 0 && g4[0].devs[1] == 3 && g4[0].p2p, "island 0: (0, 3)");
  EXPECT(g4[1].devs[0] == 1 && g4[1].devs[1] == 2 && g4[1].p2p, "island 1: (1, 2)");
}

void test_checkpoint_layout() {
  auto gs = plan_groups(3, {}, full_p2p(3), 48);
  const uint64_t key = checkpoint_layout_of(gs);
  gs[0].p2p = !gs[0].p2p;
  EXPECT(checkpoint_layout_of(gs) == key, "copy transport leaves the disk layout unchanged");
  std::swap(gs[0].devs[1], gs[1].devs[0]);
  EXPECT(checkpoint_layout_of(gs) != key, "the device owning each shard matters");
  std::swap(gs[0].devs[1], gs[1].devs[0]);
  gs[0].l1 = ++gs[1].l0;
  EXPECT(checkpoint_layout_of(gs) != key, "the layer boundary matters");
}

void test_parse_group_widths() {
  EXPECT(parse_group_widths("", 3).empty(), "empty spec returns empty");
  const auto w11 = parse_group_widths("1,1", 2);
  EXPECT(w11.size() == 2 && w11[0] == 1 && w11[1] == 1, "1,1 on 2 cards");
  const auto gs11 = plan_groups(2, {24 * kGiB, 24 * kGiB}, full_p2p(2), 48, 0, w11);
  EXPECT(gs11.size() == 2 && page_classes_of(gs11) == 1, "1,1 has page_classes 1");
  EXPECT(gs11[0].l1 == 24 && gs11[1].l1 == 48, "1,1 splits 48 into 24 + 24");

  const auto w12 = parse_group_widths(" 1 , 2 ", 3);
  EXPECT(w12.size() == 2 && w12[0] == 1 && w12[1] == 2, "1,2 with spaces");

  auto throws = [](const std::string &spec, uint32_t n) {
    try {
      (void)parse_group_widths(spec, n);
      return false;
    } catch (const std::runtime_error &) {
      return true;
    }
  };
  EXPECT(throws("3", 3), "rejects width 3");
  EXPECT(throws("0,2", 2), "rejects width 0");
  EXPECT(throws("2,2", 3), "rejects wrong sum");
  EXPECT(throws("2,,1", 3), "rejects empty element");
  EXPECT(throws("2,x", 3), "rejects non-digit");
}

}  // namespace

int main() {
  test_default_widths_and_coverage();
  test_equal_vram_splits();
  test_mixed_vram_and_head_draft();
  test_p2p_topology_pairing();
  test_checkpoint_layout();
  test_parse_group_widths();
  return 0;
}
