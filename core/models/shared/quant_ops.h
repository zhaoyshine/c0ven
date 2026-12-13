// Host dispatch and packing rules for the shared quantised matvec and MoE kernels.
#pragma once

#include <cctype>
#include <cstdint>
#include <cstring>
#include <string>

#include "load/gguf.h"
#include "moe_tile.h"
#include "quant.h"

namespace engine::model_ops {

inline uint64_t a8_bytes(uint64_t K) { return K + K / 8; }
inline uint64_t align256(uint64_t x) { return (x + 255) & ~255ull; }

inline bool is_raw(uint32_t type) { return type == QT_F32 || type == QT_F16 || type == QT_BF16; }

// Lanes per row for a dense product: 16 for long rows of the i-quants, 8 for Q3_K to Q6_K and IQ4_XS, 4 for short
// rows, the fastest of each (docs/measurements/MEASUREMENTS.md#2026-10-11-kernel-spike). Q2_K's 16 is not measured.
inline uint32_t lanes_for(uint32_t type, uint32_t K) {
  if (K / 32 < 40) return 4;
  if (type == QT_Q3_K || type == QT_Q4_K || type == QT_Q5_K || type == QT_Q6_K || type == QT_IQ4_XS) return 8;
  return 16;
}

// f to bf16 as the kernels' f32_to_bf16 rounds it: to nearest, ties to even; NaN stays NaN.
inline uint16_t bf16_bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 64);
  return (uint16_t)((u + (0x7fffu + ((u >> 16) & 1))) >> 16);
}

// Lanes per row for matvec_bf16 (common.cl): 8 values per lane per read, so short rows share a sub-group.
inline uint32_t bf16_lanes(uint32_t K) { return K >= 1024 ? 16 : K >= 256 ? 4 : 2; }

// kernels/quant/matvec.cl's module for a weight type and lanes per row, for up to ntok tokens a weight read: 8, or 16
// (the _t16 modules) past 8.
inline std::string mv_module(uint32_t type, uint32_t lanes, uint32_t ntok = 1) {
  std::string s = std::string("matvec_") + ggml_type_label(type) + "_l" + std::to_string(lanes);
  if (ntok > 8) s += "_t16";
  for (auto &c : s) c = (char)std::tolower(c);
  return s;
}

// The most assignments a group of a step of W rows holds (layer.cl's group_slots): W, at most MOE_GROUP_MAX.
inline uint32_t moe_group_rows(uint32_t W) { return W < MOE_GROUP_MAX ? W : MOE_GROUP_MAX; }

// kernels/quant/moe.cl's module for an expert type and groups of up to W assignments (W: kStepWidths up to
// MOE_GROUP_MAX, moe_group_rows), or "" when it has no kernel for the type (matvec.cl's then).
inline std::string moe_module(uint32_t type, uint32_t W, bool down) {
  bool has = down ? type == QT_IQ4_NL || type == QT_Q2_0 || type == QT_Q8_0 || type == QT_Q2_K || type == QT_Q5_1
                  : type == QT_IQ2_S || type == QT_IQ3_XXS || type == QT_IQ3_S || type == QT_IQ4_XS ||
                        type == QT_IQ2_XXS || type == QT_IQ2_XS || type == QT_IQ1_S || type == QT_IQ1_M ||
                        type == QT_Q2_K;
  if (!has) return "";
  std::string s = std::string("moe_") + ggml_type_label(type) + "_g" + std::to_string(W);
  for (auto &c : s) c = (char)std::tolower(c);
  return s;
}

inline std::string blk(uint32_t l, const char *name) { return "blk." + std::to_string(l) + "." + name; }

// An expert's down matrix (rows of row_bytes, as the file stores it) into dst as `parts` regions, one after the other:
// region p holds part p of every row's blocks (ExpertWeights::down_parts).
inline void write_down(uint8_t *dst, const uint8_t *src, uint64_t rows, uint64_t row_bytes, uint32_t parts) {
  if (parts == 1) {
    std::memcpy(dst, src, rows * row_bytes);
    return;
  }
  const uint64_t pb = row_bytes / parts;
  for (uint32_t p = 0; p < parts; p++)
    for (uint64_t r = 0; r < rows; r++) std::memcpy(dst + (p * rows + r) * pb, src + r * row_bytes + p * pb, pb);
}

}  // namespace engine::model_ops
