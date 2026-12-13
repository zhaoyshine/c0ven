// Selects a native model from the first GGUF shard, without opening a device.
#pragma once

#include <string>

namespace engine {

// Returns the implementation name or throws for an unsupported architecture or invalid header.
std::string model_key(const std::string &path);

}  // namespace engine
