// The hyper-connection down product's ksplit=16 launch, on unless ALCHEMIST_PREF_ON is "0".
#pragma once

#include <cstdlib>
#include <cstring>

namespace engine::alchemist {

inline bool hc_down_ks16_parse(const char *v) { return !v || std::strcmp(v, "0") != 0; }

inline const bool kHcDownKs16 = hc_down_ks16_parse(std::getenv("ALCHEMIST_PREF_ON"));

inline bool hc_down_ks16() { return kHcDownKs16; }

}  // namespace engine::alchemist
