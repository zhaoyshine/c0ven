#include "models/shared/qwen-family/dflash_drafter.h"

#include <algorithm>
#include <stdexcept>

namespace engine::qwen_family {

uint32_t df_context_plan(DraftPlan &plan, TargetRows view, std::span<const ConfirmedRun> runs,
                         const StepPlan &step, const PromptPlan *prompt,
                         std::array<DfUpload, PROMPT_MAX_RUNS> &uploads) {
  plan.nrows = 0;
  if (runs.empty()) return 0;
  if (view.source == RowSource::decode) {
    if (view.first > step.nrows || view.rows.size() > step.nrows - view.first)
      throw std::invalid_argument("DFlash context outside the last decode step");
    // The context product reads features in original row order. Holes before another run never write ring cells.
    for (auto &r : plan.rows) r.slot = DRAFT_NO_SLOT;
    for (const auto &run : runs) {
      for (uint32_t i = run.row0; i < run.row0 + run.n; i++) {
        const auto &r = view.rows[i - view.first];
        const auto &src = step.rows[i];
        if (r.slot != src.slot || r.pos != src.pos || (uint32_t)r.token != src.token)
          throw std::invalid_argument("DFlash context differs from its decode row");
        plan.rows[i] = {r.slot, r.pos, 0, 0, 0, DRAFT_NO_HEAD, {0, 0}};
      }
      plan.nrows = std::max(plan.nrows, run.row0 + run.n);
    }
    // The multi-slot verifier uses the whole window's context list, including a rejected suffix of its last slot.
    if (runs.size() > 1) plan.nrows = view.first + (uint32_t)view.rows.size();
    return 0;
  }
  if (!prompt || runs.size() > PROMPT_MAX_RUNS) throw std::invalid_argument("no such DFlash prompt runs");
  uint32_t count = 0;
  for (const auto &run : runs) {
    if (run.n > STEP_MAX_ROWS - plan.nrows) throw std::invalid_argument("too many DFlash prompt rows");
    uint32_t j = 0;
    for (; j < PROMPT_MAX_RUNS; j++) {
      const auto &p = prompt[1 + j];
      if (!p.n || p.slot != run.sequence.slot) continue;
      const uint32_t end = p.row0 + p.n, first = end - std::min<uint32_t>(p.n, STEP_MAX_RUN);
      if (run.row0 < first || run.row0 >= end || run.n > end - run.row0 ||
          view.rows[run.row0 - view.first].pos != p.pos0 + (run.row0 - p.row0))
        throw std::invalid_argument("DFlash prompt context outside captured tail");
      uploads[count++] = {j * STEP_MAX_RUN + (run.row0 - first), plan.nrows, run.n};
      break;
    }
    if (j == PROMPT_MAX_RUNS) throw std::invalid_argument("DFlash prompt context has no producing run");
    for (uint32_t k = 0; k < run.n; k++) {
      const auto &r = view.rows[run.row0 + k - view.first];
      plan.rows[plan.nrows++] = {r.slot, r.pos, 0, 0, 0, DRAFT_NO_HEAD, {0, 0}};
    }
  }
  return count;
}

std::vector<Proposal> DflashDrafter::propose(TargetRows target, std::span<const ConfirmedRun> runs,
                                             std::span<const DraftRequest> requests, ProposalSampler &sampler) {
  PROF_SCOPE_ARGS("draft.dflash", kDraft, requests.size(), runs.size());
  std::vector<Proposal> result(requests.size());
  std::array<DfBlock, STEP_MAX_ROWS> blocks;
  std::array<uint32_t, STEP_MAX_ROWS> request;
  uint32_t nb = 0, rows = 0;
  for (uint32_t i = 0; i < requests.size(); i++) {
    const auto &r = requests[i];
    if (!r.max_tokens) {
      result[i].stop = ProposalStop::budget;
      continue;
    }
    if (r.anchor_pos + 1 >= max_ctx_) continue;
    const uint32_t n = 1 + r.max_tokens;
    if (n > STEP_MAX_ROWS - rows) throw std::invalid_argument("DFlash blocks exceed the recorded pass");
    rows += n;
    blocks[nb] = {r.sequence.slot, r.anchor_pos, r.anchor, n};
    request[nb++] = i;
  }
  if (!nb && runs.empty()) return result;
  const auto candidates = passes_.df_pass_rows(target, runs, std::span(blocks.data(), nb));
  if (candidates.size() != nb) throw std::runtime_error("wrong number of DFlash blocks");
  for (uint32_t b = 0; b < nb; b++) {
    const uint32_t i = request[b];
    const auto &r = requests[i];
    auto &p = result[i];
    if (candidates[b].size() != r.max_tokens) throw std::runtime_error("wrong number of DFlash candidate rows");
    for (uint32_t k = 0; k < r.max_tokens; k++) {
      const uint64_t pos = (uint64_t)r.anchor_pos + 1 + k;
      // Mask rows attend to one another. Keep the requested block width even at the context limit.
      if ((k && pos + 1 >= max_ctx_) || candidates[b][k].empty()) break;
      const int32_t id = sampler.pick(i, (uint32_t)pos, candidates[b][k]);
      if (id == kNoToken) {
        p.stop = ProposalStop::probability;
        break;
      }
      p.tokens.push_back(id);
    }
    if (p.tokens.size() == r.max_tokens) p.stop = ProposalStop::budget;
  }
  return result;
}

}  // namespace engine::qwen_family
