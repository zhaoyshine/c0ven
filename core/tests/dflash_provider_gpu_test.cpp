// Compare bound and direct DFlash list calls on the same target features, block sizes and sampler settings.
#include <algorithm>
#include <map>

#include "api/sampling.h"
#ifdef TEST_QWEN4
#include "models/qwen4/model.h"
namespace tested = engine::qwen4;
#else
#include "models/qwen4exp/model.h"
namespace tested = engine::qwen4exp;
#endif
#include "test_util.h"

using namespace engine;
using tested::DfBlock;

namespace {

// TraceRow order depends on elapsed time. Compare every card's kernel names and launch counts. On grouped layouts,
// only the last group's cards run the drafter; the other cards have no DFlash list and an empty trace.
std::vector<std::map<std::string, uint32_t>> trace(const tested::Model &model) {
  std::vector<std::map<std::string, uint32_t>> out(model.info().cards);
  for (uint32_t c = 0; c < out.size(); c++) {
    for (const auto &row : model.df_trace(c)) out[c][row.kernel] = row.launches;
    EXPECT(model.df_on_card(c) == !out[c].empty(), "DFlash trace on a card without the drafter, or none on one with it");
  }
  return out;
}

}  // namespace

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  Options opt;
#ifdef TEST_QWEN4
  const char *path = std::getenv("QWEN4_35B_GGUF"), *dir = std::getenv("QWEN4_DFLASH_DIR");
  if (!path || !dir) return test::skip("set QWEN4_35B_GGUF and QWEN4_DFLASH_DIR");
  opt.draft_dir = dir;
#else
  const std::string path = test::model_path();
  if (path.empty()) return test::skip("model not found under FLASH_MODEL_DIR");
  const char *dir = std::getenv("FLASH_DFLASH_DIR");
  opt.draft_dir = dir ? dir : "/models/dflash";
#endif
  if (!tested::is_dflash_dir(opt.draft_dir)) return test::skip("no DFlash weights in " + opt.draft_dir);
  opt.max_ctx = 256;
  opt.slots = 2;
  opt.prompt_chunk = 64;
  opt.trace = true;
  opt.hugetlb_arena = true;
  opt.rare_on_cpu = false;
  tested::Model model(path, opt);
  auto *provider = model.drafter();
  EXPECT(provider, "no bound DFlash provider");
  const auto inputs = provider->inputs();
  const auto config = tested::read_df_config(opt.draft_dir);
  EXPECT(!inputs.final_residual_f32 && inputs.token_embedding && inputs.output_projection, "wrong target products");
#ifdef TEST_QWEN4
  EXPECT(inputs.layer_mean_bf16.empty() && std::ranges::equal(inputs.layer_attention_input_bf16, config.attention_inputs),
         "wrong mixed attention inputs or layer order");
#else
  EXPECT(inputs.layer_attention_input_bf16.empty() && std::ranges::equal(inputs.layer_mean_bf16, config.targets),
         "wrong layer means or layer order");
#endif

  const DraftSequence a{0, 1}, b{1, 1};
  const StepIn rows[] = {{0, 0, 10}, {0, 1, 11}, {0, 2, 12}, {0, 3, 13}, {1, 0, 20}, {1, 1, 21}};
  const auto prepare = [&] {
    model.reset_slot(0);
    model.reset_slot(1);
    model.step(rows, 6, true);
    const CommitRun committed[] = {{1, 0, 0, 0}, {2, 0, 1, 4}};
    model.commit_runs(committed, 2);
  };
  const DfBlock blocks[] = {{1, 2, 60, 4}, {0, 1, 30, 3}};
  const DraftRequest requests[] = {{b, 2, 60, 3}, {a, 1, 30, 2}};
  const ConfirmedRun confirmed[] = {{a, 0, 1, 30}, {b, 4, 2, 60}};
  engine_settings settings{};
  settings.seed = 129;
  settings.temperature = 0.8f;
  settings.penalty_repeat = 1.2f;
  settings.penalty_last_n = 8;
  const std::array<DraftSampling, 2> states{{{settings, {20, 21, 60}}, {settings, {10, 30}}}};
  prepare();
  model.df_start(0, 0);
  model.df_start(1, 0);
  const auto legacy = model.df_pass(rows, 6, blocks, 2);
  const auto launches = trace(model);
  for (bool together : {false, true}) {
    prepare();
    provider->reset(a, 0);
    provider->reset(b, 0);
    auto histories = states;
    SampleProposals sampler(histories, 0);
    const TargetRows view{RowSource::decode, 0, rows};
    if (!together) provider->advance(view, confirmed, {}, sampler);
    const auto got = together ? provider->advance(view, confirmed, requests, sampler)
                              : provider->advance({}, {}, requests, sampler);
    for (size_t i = 0; i < got.size(); i++) {
      auto history = states[i].history;
      EXPECT(got[i].stop == ProposalStop::budget, "unexpected DFlash stop");
      for (uint32_t k = 0; k < requests[i].max_tokens; k++) {
        const int32_t want = sample_p(legacy[i][k], settings, requests[i].anchor_pos + 1 + k, history).first;
        EXPECT(got[i].tokens.at(k) == want, "different proposal for block %zu row %u", i, k);
        history.push_back(want);
      }
    }
    EXPECT(launches == trace(model), "changed the DFlash block list");
  }

  // The first run spans more rows than p_df_feat captures. Start inside its tail, before a second run's rows.
  const int32_t tokens[] = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21};
  const engine::Model::PromptRun prompts[] = {{0, 0, tokens, 12, kNoToken, kNoToken}, {1, 0, tokens, 2, kNoToken, kNoToken}};
  model.reset_slot(0);
  model.reset_slot(1);
  model.prompt_runs(prompts, 2);
  const StepIn tail[] = {{0, 10, 20}, {0, 11, 21}, {1, 0, 10}, {1, 1, 11}};
  model.df_start(0, 10);
  model.df_start(1, 0);
  model.df_context_prompt(tail, 2, 12);
  model.df_context_prompt(tail + 2, 2, 14);
  const DfBlock prompt_block[] = {{0, 12, 60, 4}};
  const auto prev = model.df_pass(nullptr, 0, prompt_block, 1);
  provider->reset(a, 10);
  provider->reset(b, 0);
  const ConfirmedRun tails[] = {{a, 10, 2, 60}, {b, 12, 2, kNoToken}};
  const DraftRequest ask[] = {{a, 12, 60, 3}};
  std::array<DraftSampling, 1> state{};
  SampleProposals greedy(state, 0);
  const auto got = provider->advance({RowSource::prompt, 10, tail}, tails, ask, greedy);
  EXPECT(got[0].tokens.size() == 3, "prompt block was short");
  for (uint32_t k = 0; k < 3; k++)
    EXPECT(got[0].tokens[k] == prev[0][k].at(0).token, "different proposal from the prompt tail");
  return 0;
}
