// The MTP layer's execution layout, from either a raw BF16 directory or a NextN block in the model GGUF. It borrows
// the target's embedding, final residual, output head and decode scratch; its routed experts and kernel module are its
// own.
#pragma once

#include <optional>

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
  uint32_t gu_type = QT_IQ4_NL, down_type = QT_IQ4_NL;
  std::optional<uint32_t> gguf_layer;  // set when loaded from blk.<layer>.* in the model GGUF
  std::string module;
  std::map<std::string, uint64_t> elements;  // validated BF16 words per tensor read by the raw loader

  uint32_t hc_dim() const { return target.hc * target.embd; }
  MtpSplit split(uint32_t cards) const;
};

// Target fields the MTP head's recorded kernels and shared target buffers require.
struct MtpTarget {
  uint32_t embd, vocab, layers, hc, hc_lr, att_key, att_h, att_kv, used, ff, att_splits;
  std::string (*module)(uint32_t experts);  // throws if this model has no such module
};

// target has passed shape_mismatches. Checks all raw tensors, including experts served from a quantised cache.
// If a planning manifest is present its BF16 shapes must describe the same tensors.
MtpShape read_mtp_shape(const std::string &dir, const MtpTarget &target,
                        const std::map<std::string, GgufTensor> &tensors);

// Checks the NextN block embedded at blk.<target.layers>.* in the model GGUF.
MtpShape read_gguf_mtp_shape(const MtpTarget &target, const std::map<std::string, GgufValue> &meta,
                             const std::map<std::string, GgufTensor> &tensors);

// Dispatches between an embedded NextN block (when path is one of gguf's files) and a raw MTP directory.
MtpShape open_mtp_shape(const std::string &path, const MtpTarget &target, const GgufModel &gguf);

template <class Shape>
MtpShape bind_mtp_shape(const std::string &dir, const Shape &s, const std::map<std::string, GgufTensor> &tensors,
                        std::string (*module)(uint32_t)) {
  return read_mtp_shape(dir, {s.embd, s.vocab, s.layers, s.hc, s.hc_lr, s.att_key, s.att_h, s.att_kv, s.used,
                              s.ff, s.att_splits(), module}, tensors);
}

template <class Shape>
MtpShape bind_gguf_mtp_shape(const Shape &s, const std::map<std::string, GgufValue> &meta,
                             const std::map<std::string, GgufTensor> &tensors, std::string (*module)(uint32_t)) {
  return read_gguf_mtp_shape({s.embd, s.vocab, s.layers, s.hc, s.hc_lr, s.att_key, s.att_h, s.att_kv, s.used,
                              s.ff, s.att_splits(), module}, meta, tensors);
}

template <class Shape>
MtpShape bind_mtp_shape(const std::string &path, const Shape &s, const GgufModel &gguf,
                        std::string (*module)(uint32_t)) {
  return open_mtp_shape(path, {s.embd, s.vocab, s.layers, s.hc, s.hc_lr, s.att_key, s.att_h, s.att_kv, s.used,
                               s.ff, s.att_splits(), module}, gguf);
}

}  // namespace engine::qwen_family
