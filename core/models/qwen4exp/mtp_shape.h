// Bind the raw head to this target's kernels and borrowed buffers.
#pragma once

#include "models/qwen4exp/shape.h"
#include "models/shared/qwen-family/mtp_shape.h"

namespace engine::qwen4exp {

using qwen_family::MtpShape;
using qwen_family::MtpSplit;

MtpShape read_mtp_shape(const std::string &dir, const Shape &target, const std::map<std::string, GgufTensor> &tensors);
MtpShape read_mtp_shape(const std::string &path, const Shape &target, const GgufModel &gguf);
MtpShape read_gguf_mtp_shape(const Shape &target, const std::map<std::string, GgufValue> &meta,
                             const std::map<std::string, GgufTensor> &tensors);

}  // namespace engine::qwen4exp
