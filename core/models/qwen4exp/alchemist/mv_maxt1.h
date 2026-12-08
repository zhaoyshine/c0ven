// The fork's MAXT=1 build of a dense decode product's module, for the steps of one row.
#pragma once

#include <cstdint>
#include <string>

#include "models/qwen4exp/alchemist/pref.h"
#include "quant.h"

namespace engine::alchemist {

// The type and lanes per row pairs kernels/models/qwen4exp/alchemist/maxt1.cmake builds.
inline bool mv_maxt1_has(uint32_t type, uint32_t lanes) {
  switch (type) {
    case QT_Q4_K:
    case QT_Q5_K:
    case QT_Q6_K:
    case QT_IQ4_XS:
      return lanes == 8;
    case QT_IQ4_NL:
    case QT_Q8_0:
      return lanes == 4;
    default:
      return false;
  }
}

// The module a dense product of W rows takes: base, or its MAXT=1 build when the step is one row's and this build exists.
inline std::string mv_maxt1_module(const std::string &base, uint32_t type, uint32_t lanes, uint32_t W) {
  if (!alchemist_pref_on() || W != 1 || !mv_maxt1_has(type, lanes)) return base;
  return base + "_maxt1";
}

}  // namespace engine::alchemist
