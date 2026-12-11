// Row views of two projections stored as one GGUF tensor. Rows stay in the file's quantised layout.
#pragma once

#include <array>
#include <stdexcept>

#include "load/gguf.h"

namespace engine::qwen4 {

inline void check_matrix(const GgufTensor &t, uint64_t cols, uint64_t rows) {
  if (t.shape.size() != 2 || t.shape[0] != cols || t.shape[1] != rows)
    throw std::runtime_error(t.name + ": expected " + std::to_string(cols) + " x " + std::to_string(rows));
}

inline std::array<GgufTensor, 2> split_weights(const GgufTensor &t, uint64_t cols, uint64_t first, uint64_t second) {
  check_matrix(t, cols, first + second);
  const uint64_t cut = first * t.row_bytes();
  std::array<GgufTensor, 2> pair{t, t};
  pair[0].shape[1] = first;
  pair[0].bytes = cut;
  pair[1].shape[1] = second;
  pair[1].data += cut;
  pair[1].offset += cut;
  pair[1].bytes -= cut;
  return pair;
}

}  // namespace engine::qwen4
