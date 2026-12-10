// The fork's build of a dense decode product's module with wide reads and the row loops' early break, for the weight
// types the IQ3_S file's dense slices take (kernels/models/qwen4exp/alchemist/matvec_vec.cmake).
#pragma once

#include <cstdint>
#include <string>

#include "models/qwen4exp/alchemist/pref.h"
#include "quant.h"

namespace engine::alchemist {

// The type and lanes per row pairs matvec_vec.cmake builds.
inline bool mv_vec_has(uint32_t type, uint32_t lanes) {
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

// The module a dense product of W rows takes: base, or its build with wide reads and the early break when the
// preference is on and this build exists. base is mv_module(type, lanes, W): its _t16 build past 8 rows, which this
// names _t16_vec. Other pairs keep base, as do all of them with the preference off.
inline std::string mv_vec_module(const std::string &base, uint32_t type, uint32_t lanes, uint32_t W) {
  if (!alchemist_pref_on() || !mv_vec_has(type, lanes)) return base;
  return base + (W == 1 ? "_maxt1_vec" : "_vec");
}

}  // namespace engine::alchemist
