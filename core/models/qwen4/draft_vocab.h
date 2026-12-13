// Optional token IDs for the Qwen4 DFlash output head. Indices in the sorted map preserve token-ID tie breaks.
#pragma once

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace engine::qwen4 {

struct DraftVocab {
  std::vector<uint32_t> ids;

  static DraftVocab read(const std::filesystem::path &dir, uint32_t vocab) {
    const auto path = dir / "draft-vocab.u32";
    if (!std::filesystem::exists(path)) return {};
    const auto bytes = std::filesystem::file_size(path);
    if (!bytes || bytes % 4 || bytes > 65536 * 4)
      throw std::runtime_error(path.string() + ": expected 1 to 65536 uint32 token IDs");
    DraftVocab map;
    map.ids.resize(bytes / 4);
    std::ifstream file(path, std::ios::binary);
    if (!file.read(reinterpret_cast<char *>(map.ids.data()), bytes) || file.peek() != EOF)
      throw std::runtime_error(path.string() + ": could not read the vocabulary map");
    for (size_t i = 0; i < map.ids.size(); i++)
      if (map.ids[i] >= vocab || (i && map.ids[i] <= map.ids[i - 1]))
        throw std::runtime_error(path.string() + ": token IDs must be in range and strictly increasing");
    return map;
  }

  struct Slice { uint32_t offset, count; };
  Slice slice(uint32_t first, uint32_t rows) const {
    if (ids.empty()) return {first, rows};
    const auto begin = std::lower_bound(ids.begin(), ids.end(), first);
    const auto end = std::lower_bound(begin, ids.end(), first + rows);
    return {(uint32_t)(begin - ids.begin()), (uint32_t)(end - begin)};
  }

  uint32_t token(uint32_t index) const { return ids.empty() ? index : ids.at(index); }
};

}  // namespace engine::qwen4
