// The fork's Alchemist big-tile prompt products: the packed buffers' allocation and the module name of the
// dequantisation into their layout.
#pragma once

#include <cstdint>
#include <string>

#include "ze/library.h"
#include "ze/ze.h"

namespace engine::alchemist {

inline std::string qgemm_pack_module(std::string name) { return name + "_p"; }

uint8_t *big_alloc(ze::Runtime &rt, uint32_t card, uint64_t bytes, ze::List &up);

// dequant_f16_p's packed values against dequant_f16's, for a runs-layout matrix of rows x K: true when every value
// matches. The kernels take the runs layout's field offsets from the matrix's whole block count, so rows is the
// matrix's and bpr its blocks a row.
bool big_dequant_matches(ze::Runtime &rt, ze::Library &lib, uint32_t dev, uint32_t type, const uint8_t *p,
                         uint32_t rows, uint32_t K, uint32_t bpr, const uint8_t *grids);

}  // namespace engine::alchemist
