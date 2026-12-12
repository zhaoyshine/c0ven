// The hyper-connection partials a step leaves in ex1 and ex2 are host memory, and the list has finished by the time
// this runs: the first layer whose attention partials (ex1) or MoE partials (ex2) are not finite, per card, is the
// first layer where a NaN exists, and that is where its kernel is. The CPU experts' check is later in the step and
// only sees the MoE's input, so it names the layer after the one that made the NaN.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>

namespace engine::alchemist {

// ex1 and ex2 hold [layer][card][rows_block][embd], rows_block STEP_MAX_ROWS; the first `rows` of each card's block
// belong to this step, the rest to earlier ones and are not read. Prints nothing while every layer of both is finite;
// the optional out-parameters name the first block that was not, for a caller that wants to read that layer's buffers.
inline bool scan_partials(const float *ex1, const float *ex2, uint32_t layers, uint32_t cards, uint32_t rows,
                          uint32_t rows_block, uint32_t embd, uint32_t step, uint32_t *first_layer = nullptr,
                          uint32_t *first_half = nullptr, uint32_t *first_card = nullptr) {
  const size_t used = (size_t)rows * embd, per_card = (size_t)rows_block * embd;
  bool any = false;
  uint32_t reported = 0;
  for (uint32_t l = 0; l < layers; l++)
    for (int half = 0; half < 2; half++) {
      const float *e = half ? ex2 : ex1;
      for (uint32_t c = 0; c < cards; c++) {
        const float *p = e + ((size_t)l * cards + c) * per_card;
        uint32_t bad = 0;
        size_t first = used;
        for (size_t i = 0; i < used; i++)
          if (!std::isfinite(p[i])) {
            bad++;
            if (first == used) first = i;
          }
        if (!bad) continue;
        if (!any) {
          std::fprintf(stderr, "engine debug: ---- the step's partials ----\n");
          any = true;
          if (first_layer) *first_layer = l;
          if (first_half) *first_half = (uint32_t)half;
          if (first_card) *first_card = c;
        }
        if (reported++ < 6)
          std::fprintf(stderr, "engine debug: step %u: %s layer %u card %u: %u of %zu not finite, first row %zu dim %zu "
                               "(%g)\n",
                       step, half ? "moe" : "attn", l, c, bad, used, first / embd, first % embd, (double)p[first]);
      }
    }
  return any;
}

}  // namespace engine::alchemist
