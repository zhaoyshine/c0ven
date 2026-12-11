// The raw MTP layer's execution layout. It borrows the target's embedding, final residual, output head and
// decode scratch; its routed experts and their kernel module belong to the draft layer.
#pragma once

#include "load/gguf.h"
#include "quant.h"

namespace engine::qwen_family {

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

// Target fields the raw head's recorded kernels and shared target buffers require.
struct MtpTarget {
  uint32_t embd, vocab, hc, hc_lr, att_key, att_h, att_kv, used, ff, att_splits;
  std::string (*module)(uint32_t experts);  // throws if this model has no such module
};

// target has passed shape_mismatches. Checks all raw tensors, including experts served from a quantised cache.
// If a planning manifest is present its BF16 shapes must describe the same tensors.
MtpShape read_mtp_shape(const std::string &dir, const MtpTarget &target,
                        const std::map<std::string, GgufTensor> &tensors);

template <class Shape>
MtpShape bind_mtp_shape(const std::string &dir, const Shape &s, const std::map<std::string, GgufTensor> &tensors,
                        std::string (*module)(uint32_t)) {
  return read_mtp_shape(dir, {s.embd, s.vocab, s.hc, s.hc_lr, s.att_key, s.att_h, s.att_kv, s.used,
                              s.ff, s.att_splits(), module}, tensors);
}

}  // namespace engine::qwen_family
