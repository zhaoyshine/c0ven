// A batch of gate, up and down matrices read together into aligned staging memory.
#pragma once

#include <array>
#include <exception>
#include <mutex>
#include <span>

#include "cpu/experts.h"
#include "load/direct.h"
#include "load/gguf.h"

namespace engine::qwen4 {

struct ExpertBatch {
  AlignedBuffer buf;
  std::vector<ExpertWeights> at;

  static uint64_t capacity(uint64_t bytes) {
    constexpr uint64_t A = DirectReader::kAlign;
    return (bytes + A - 1) / A * A + A;
  }

  void read(DirectReader &reader, std::span<const uint32_t> experts, std::array<const GgufTensor *, 3> tensors,
            uint64_t gate_bytes, uint64_t down_bytes, uint64_t stride) {
    const uint64_t size[3] = {gate_bytes, gate_bytes, down_bytes};
    const uint64_t off[3] = {0, capacity(gate_bytes), 2 * capacity(gate_bytes)};
    at.assign(experts.size(), {});
    std::exception_ptr failed;
    std::once_flag first_error;
    reader.pool().run(3 * experts.size(), [&](uint64_t j) {
      try {
        const size_t i = j / 3, w = j % 3;
        const GgufTensor &t = *tensors[w];
        const uint8_t *p = reader.read_one(t.shard, t.offset + experts[i] * size[w], size[w],
                                           buf.get() + i * stride + off[w]);
        (w == 0 ? at[i].gate : w == 1 ? at[i].up : at[i].down) = p;
      } catch (...) {
        std::call_once(first_error, [&] { failed = std::current_exception(); });
      }
    });
    if (failed) std::rethrow_exception(failed);
  }
};

}  // namespace engine::qwen4
