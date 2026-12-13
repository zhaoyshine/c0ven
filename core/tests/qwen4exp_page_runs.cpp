// Checkpoint runs and fixed state for a grouped qwen4exp card; qwen_page_runs_test.cpp calls it. It is a separate
// translation unit because the Qwen4 and qwen4exp layout headers define the same macros.
#include <cstdint>
#include <vector>

#include "models/qwen4exp/model_impl.h"
#include "models/shared/qwen-family/fixed_state.h"
#include "models/shared/qwen-family/page_runs.h"
#include "test_util.h"

void check_qwen4exp_page_runs() {
  engine::qwen4exp::Shape shape{};
  shape.att_key = 256;
  shape.idx_d = 128;
  engine::qwen4exp::Model::Card card;
  card.c = 0;
  card.C = 1;
  card.l0 = 2;
  card.l1 = 3;  // excludes layer 0 (attention) and layer 1 (PLE)
  card.nkv = 2;
  card.ple_stride = 64;
  card.layers.resize(4);
  card.layers[0].attn = true;
  card.layers[1].conv_stride = 16;
  card.layers[1].S_stride = 32;
  card.layers[2].attn = true;
  card.layers[3].conv_stride = 16;
  card.layers[3].S_stride = 32;
  std::vector<uint8_t> buf(4 * 2 * 272);
  card.layers[2].kc = buf.data();
  card.layers[2].vc = buf.data();
  card.layers[2].raw = buf.data();
  card.layers[2].pooled = reinterpret_cast<float *>(buf.data());
  uint32_t page = 0;
  size_t page_calls = 0;
  engine::qwen_family::for_page_runs(card, shape, false, &page, 1, [&](uint8_t *, uint64_t, bool) { page_calls++; });
  EXPECT(page_calls == 4, "grouped card should emit 4 runs for its single attention layer");
  std::vector<engine::qwen4exp::Model::Card *> cards = {&card};
  EXPECT(engine::qwen_family::fixed_state_bytes(cards) == 0, "card without layer 1 or held GDN has zero fixed state");
  card.l0 = 1;
  EXPECT(engine::qwen_family::fixed_state_bytes(cards) == (16 + 32 + 64) * 4, "card holding layer 1 includes PLE");
}

