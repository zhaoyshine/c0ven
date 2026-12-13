// The Qwen4 indexer candidate and merge kernels against a global block sort. Both card lists run on one GPU.
#include <algorithm>
#include <numeric>
#include <vector>

#include "models/qwen4/kernel_sizes.h"
#include "models/qwen4/layout.h"
#include "test_util.h"
#include "ze/library.h"

using namespace engine;

namespace {

float score(uint32_t b, uint32_t r) { return float((b * 17 + b / 7 + r) % 11); }

std::vector<uint32_t> expected(uint32_t positions, uint32_t r) {
  const uint32_t n = positions / Q_IDX_BLOCK;
  std::vector<uint32_t> blocks(n);
  std::iota(blocks.begin(), blocks.end(), 0u);
  std::stable_sort(blocks.begin(), blocks.end(), [=](uint32_t a, uint32_t b) { return score(a, r) > score(b, r); });
  blocks.resize(std::min<uint32_t>(n, Q_IDX_BLOCKS));
  std::sort(blocks.begin(), blocks.end());
  std::vector<uint32_t> cells;
  for (auto b : blocks)
    for (uint32_t i = 0; i < Q_IDX_BLOCK; ++i) cells.push_back(b * Q_IDX_BLOCK + i);
  for (uint32_t i = n * Q_IDX_BLOCK; i < positions; ++i) cells.push_back(i);
  return cells;
}

}  // namespace

int main() {
  if (!test::gpus()) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  ze::List list(rt, 0, ze::List::immediate);
  constexpr uint32_t rows = 8, max_blocks = 1030, guard = 0xffffffffu;
  auto words = [&](size_t n) { return static_cast<uint32_t *>(rt.alloc_host(n * sizeof(uint32_t))); };
  auto floats = [&](size_t n) { return static_cast<float *>(rt.alloc_host(n * sizeof(float))); };
  auto *step = static_cast<StepPlan *>(rt.alloc_host(sizeof(StepPlan)));
  auto *runs = static_cast<PromptPlan *>(rt.alloc_host(PROMPT_MAX_RUNS * sizeof(PromptPlan)));
  *step = {};
  step->nrows = rows;
  std::fill_n(runs, PROMPT_MAX_RUNS, PromptPlan{});
  auto *scores = floats(rows * max_blocks), *bscores = floats(rows * Q_IDX_BLOCKS);
  auto *merged = floats(rows * 2 * Q_IDX_BLOCKS);
  auto *blocks = words(rows * Q_IDX_BLOCKS), *cand = words(2 * rows * Q_IDX_CAND);
  auto *cells = words(rows * Q_IDX_CELLS), *counts = words(rows);
  for (uint32_t first : {2048u, 4104u}) {
    runs[0] = {rows, first - 1, 0, 0};
    for (uint32_t r = 0; r < rows; ++r) step->rows[r].pos = first + r - 1;
    for (uint32_t cards : {1u, 2u}) {
      for (bool prompt : {false, true}) {
        const char *module = prompt ? "qwen4_35b_prompt" : "qwen4_35b_r8";
        for (uint32_t c = 0; c < cards; ++c) {
          for (uint32_t r = 0; r < rows; ++r)
            for (uint32_t b = 0; b < max_blocks; ++b) scores[r * max_blocks + b] = score(b * cards + c, r);
          const void *plan = prompt ? static_cast<void *>(runs) : static_cast<void *>(step);
          list.launch(lib.get(0, module, prompt ? "p_idx_cand" : "idx_cand"),
                      {scores, max_blocks, plan, blocks, bscores, cand + c * rows * Q_IDX_CAND, c, cards},
                      rows, 1, 1, 1024);
          list.synchronize();
        }
        std::fill_n(cells, rows * Q_IDX_CELLS, guard);
        std::fill_n(counts, rows, guard);
        if (prompt) {
          uint32_t *peer = cards == 2 ? cand + rows * Q_IDX_CAND : nullptr;
          list.launch(lib.get(0, module, "p_idx_merge"), {cand, peer, runs, merged, blocks, cells, counts},
                      rows, 1, 1, 1024);
        } else {
          list.launch(lib.get(0, module, "idx_merge"), {cand, cards, rows, step, merged, blocks, cells, counts},
                      rows, 1, 1, 1024);
        }
        list.synchronize();
        for (uint32_t r = 0; r < rows; ++r) {
          auto want = expected(first + r, r);
          EXPECT(counts[r] == want.size(), "%s: %u cards, %u positions: count %u", module, cards, first + r, counts[r]);
          want.resize(Q_IDX_CELLS, guard);
          EXPECT(std::equal(want.begin(), want.end(), cells + r * Q_IDX_CELLS),
                 "%s: %u cards, %u positions: cells or padding differ", module, cards, first + r);
        }
      }
    }
  }
}
