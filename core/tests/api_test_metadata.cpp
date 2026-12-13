// Reads the model's expert count for the C ABI test.
#include <cstdio>
#include <exception>

#include "load/gguf.h"

extern "C" uint32_t api_test_expert_count(const char *path) {
  try {
    engine::GgufModel model(path);
    const auto key = model.get_string("general.architecture") + ".expert_count";
    const int64_t count = model.get_int(key);
    if (count > 0 && count <= UINT32_MAX) return static_cast<uint32_t>(count);
    std::fprintf(stderr, "%s: invalid %s\n", path, key.c_str());
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s: %s\n", path, e.what());
  }
  return 0;
}
