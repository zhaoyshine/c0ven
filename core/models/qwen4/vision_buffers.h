// The image encoder's activations and their placement in the prompt regions.
#pragma once

#include <algorithm>
#include <array>
#include <vector>

#include "models/qwen4/vision_sizes.h"
#include "models/shared/quant_ops.h"

namespace engine::qwen4::detail {

inline constexpr uint32_t kVQkvW = V_H * V_HDP;  // fp16 values per row of q, k and v (vision.cl's V_QKV_W)
inline constexpr uint32_t kFramesMax = 2;        // a pair of video frames (section 6)

// The activations' sizes for an image of up to W windows on C cards: per card, rows R = 4 ceil(W / C), and the
// pixels of R patches of two frames.
struct Act {
  uint64_t x, y, a, q, o, h, kv, pix;
};
inline Act act_bytes(uint32_t W, uint32_t C) {
  const uint64_t R = 4ull * ((W + C - 1) / C), N = 4ull * W;
  return {R * V_D * 4, R * V_FF * 4, R * V_D * 2, R * kVQkvW * 2, R * V_D * 2, R * V_FFP * 2, N * kVQkvW * 2,
          R * V_PATCH * kFramesMax};
}

// Places the buffers in the two regions, first fit, the largest first; false when they do not fit.
// at, when given, receives y, h, k, v, x, q, a, o and pix in that order.
inline bool carve(const Act &s, uint8_t *const reg[2], const uint64_t reg_bytes[2], std::array<void **, 9> *at) {
  struct Want {
    uint64_t bytes;
    void **at;
  };
  const uint64_t bytes[9] = {s.y, s.h, s.kv, s.kv, s.x, s.q, s.a, s.o, s.pix};
  std::vector<Want> w;
  for (uint32_t i = 0; i < 9; i++) w.push_back({bytes[i], at ? (*at)[i] : nullptr});
  std::stable_sort(w.begin(), w.end(), [](const Want &p, const Want &q) { return p.bytes > q.bytes; });
  uint64_t used[2] = {0, 0};
  for (const Want &e : w) {
    const uint64_t b = model_ops::align256(e.bytes);
    int r = used[0] + b <= reg_bytes[0] ? 0 : used[1] + b <= reg_bytes[1] ? 1 : -1;
    if (r < 0) return false;
    if (e.at) *e.at = reg[r] + used[r];
    used[r] += b;
  }
  return true;
}

inline uint32_t image_windows(uint32_t limit, uint32_t cards, const uint64_t *const region_bytes[]) {
  for (uint32_t w = limit; w; --w) {
    const Act sizes = act_bytes(w, cards);
    if (std::all_of(region_bytes, region_bytes + cards,
                    [&](const uint64_t *b) { return carve(sizes, nullptr, b, nullptr); }))
      return w;
  }
  return 0;
}

}  // namespace engine::qwen4::detail
