// Asymmetric layer groups of width 1 or 2 for Qwen-family models: topology-aware pairing and weighted layer ranges.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace engine::qwen_family {

struct Group {
  uint32_t g = 0;                  // group index 0 .. ngroups - 1
  uint32_t w = 1;                  // width: 1 or 2 cards
  std::array<uint32_t, 2> devs{};  // physical card indices: devs[0 .. w - 1]
  uint32_t l0 = 0, l1 = 0;         // layers [l0, l1) held by this group
  bool p2p = false;                // w == 2 and both cards have direct peer access
};

// Parse ENGINE_GROUPS (e.g. "2,1" or "1,1") into widths of 1 or 2 summing to ncards.
// Returns an empty vector when spec is empty; throws on invalid syntax, widths, or sum.
std::vector<uint32_t> parse_group_widths(const std::string &spec, uint32_t ncards);

// Default group widths for ncards >= 1: pairs of 2 plus at most one single of 1.
std::vector<uint32_t> default_group_widths(uint32_t ncards);

// Plan groups for ncards with per-card VRAM, symmetric pairwise P2P matrix, total layer count, and
// head/draft overhead bytes subtracted from the last group's weight. Empty widths uses default_group_widths.
std::vector<Group> plan_groups(uint32_t ncards, const std::vector<uint64_t> &vram,
                               const std::vector<std::vector<bool>> &p2p, uint32_t nlayers,
                               uint64_t head_draft_bytes = 0, const std::vector<uint32_t> &widths = {});

// Maximum width across groups (1 or 2): the KV page pool's class count.
uint32_t page_classes_of(const std::vector<Group> &groups);

// Identifies the card order, widths and layer ranges that determine the bytes in a saved checkpoint.
uint64_t checkpoint_layout_of(const std::vector<Group> &groups);

}  // namespace engine::qwen_family
