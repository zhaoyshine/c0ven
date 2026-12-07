// The fork's preference switch: ALCHEMIST_PREF_ON selects its optimizations; unset, empty or "0" keeps the upstream path.
#pragma once

#include <cstdlib>
#include <cstring>

namespace engine {

inline bool alchemist_pref_on() {
  const char *v = std::getenv("ALCHEMIST_PREF_ON");
  return v && *v && std::strcmp(v, "0") != 0;
}

}  // namespace engine
