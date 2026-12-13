// Native Qwen4 selection and construction, without exposing its private record layouts to other models.
#pragma once

#include "api/model.h"

namespace engine::qwen4 {

bool matches_embedding(int64_t width);
std::unique_ptr<engine::Model> open(const std::string &path, const Options &opt);

}  // namespace engine::qwen4
