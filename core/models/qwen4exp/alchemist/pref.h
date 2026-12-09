// The fork's preference switch, read once before main and cached. 0 keeps every fork path on the upstream code; unset
// or empty leaves the default-on paths on and the opt-in ones off; any other value turns both on.
#pragma once

#include <cstdlib>
#include <cstring>

namespace engine {

inline bool alchemist_pref_parse(const char *v) {
  return v && *v && std::strcmp(v, "0") != 0;
}

inline bool alchemist_pref_default_on_parse(const char *v) { return !v || std::strcmp(v, "0") != 0; }

inline const bool kAlchemistPrefOn = alchemist_pref_parse(std::getenv("ALCHEMIST_PREF_ON"));
inline const bool kAlchemistPrefDefaultOn = alchemist_pref_default_on_parse(std::getenv("ALCHEMIST_PREF_ON"));

inline bool alchemist_pref_on() { return kAlchemistPrefOn; }
inline bool alchemist_pref_default_on() { return kAlchemistPrefDefaultOn; }

}  // namespace engine
