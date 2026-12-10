// The fork's fused shared-expert gate+up product: ALCHEMIST_PREF_ON selects it, default on, 0 for the upstream pair.
#pragma once

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

#include "load/gguf.h"
#include "quant.h"

namespace engine::alchemist {

inline bool matvec_gu_parse(const char *v) { return !v || std::strcmp(v, "0") != 0; }

inline const bool kMatvecGuOn = matvec_gu_parse(std::getenv("ALCHEMIST_PREF_ON"));

inline bool matvec_gu_on() { return kMatvecGuOn; }

// The types kernels/models/qwen4exp/alchemist/matvec_gu.cmake builds.
inline bool matvec_gu_has(uint32_t type) {
  switch (type) {
    case QT_Q3_K:
    case QT_Q4_K:
    case QT_Q5_K:
    case QT_Q6_K:
    case QT_IQ4_XS:
      return true;
    default:
      return false;
  }
}

inline std::string matvec_gu_module(uint32_t type) {
  std::string s = std::string("matvec_") + ggml_type_label(type) + "_l8_gu";
  for (auto &c : s) c = (char)std::tolower(c);
  return s;
}

}  // namespace engine::alchemist
