// The raw MTP layer's execution layout. It borrows the target's embedding, final residual, output head and
// decode scratch; its routed experts and their kernel module belong to the draft layer.
#pragma once

#include "models/qwen4exp/shape.h"
#include "quant.h"

namespace engine::qwen4exp {

struct MtpSplit {
  uint32_t nq, nkv, ff;
  uint64_t up_off, down_off, slot_bytes, kv_cell_bytes;  // one K or V cell on this card
};

struct MtpShape {
  struct {
    uint32_t embd, hc;  // token embedding width and streams in a final residual
  } target;
  uint32_t hc_lr, heads, kv_heads, head_dim, experts, used, ff, att_splits;
  static constexpr uint32_t expert_type = QT_IQ4_NL;
  std::string module;
  std::map<std::string, uint64_t> elements;  // validated BF16 words per tensor read by the loader

  uint32_t hc_dim() const { return target.hc * target.embd; }
  MtpSplit split(uint32_t cards) const;
};

// target has passed shape_mismatches. Checks all raw tensors, including experts served from a quantised cache.
// If a planning manifest is present its BF16 shapes must describe the same tensors.
MtpShape read_mtp_shape(const std::string &dir, const Shape &target,
                        const std::map<std::string, GgufTensor> &tensors);

}  // namespace engine::qwen4exp
