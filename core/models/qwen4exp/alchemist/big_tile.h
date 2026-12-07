// The fork's Alchemist big-tile prompt products: the packed buffers' allocation and the module name of the
// dequantisation into their layout.
#pragma once

#include <cstdint>
#include <string>

#include "ze/ze.h"

namespace engine::alchemist {

inline std::string qgemm_pack_module(std::string name) { return name + "_p"; }

uint8_t *big_alloc(ze::Runtime &rt, uint32_t card, uint64_t bytes, ze::List &up);

}  // namespace engine::alchemist
