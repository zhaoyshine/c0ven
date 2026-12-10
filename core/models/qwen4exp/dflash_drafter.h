// The bound DFlash 2 block drafter. Its recorded lists consume the target's layer means in place.
#pragma once

#include <array>

#include "api/drafter.h"
#include "models/qwen4exp/alchemist/dflash_drafts.h"
#include "models/qwen4exp/alchemist/pref.h"
#include "prof/prof.h"

namespace engine::qwen4exp {

// Host indices into p_df_feat's [run][tail row] buffer and the packed context for this pass, in feature rows.
struct DfUpload {
  uint32_t src, dst, n;
};

// Fill context rows and return the number of prompt-tail uploads. Runs have passed Drafter's metadata checks.
uint32_t df_context_plan(DraftPlan &plan, TargetRows view, std::span<const ConfirmedRun> runs,
                         const StepPlan &step, const PromptPlan *prompt,
                         std::array<DfUpload, PROMPT_MAX_RUNS> &uploads);

// Each card's block list waits on its context list. Submit every card before the first host wait.
template <class ContextList, class BlockList>
void df_execute(uint32_t cards, uint32_t nctx, uint32_t nblockrows, ContextList context, BlockList block) {
  const uint64_t parent = prof::current_span();
  const prof::Context ctx = prof::context();
  for (uint32_t c = cards; c-- > 0;) {
    if (nctx) {
      const uint64_t t = prof::now_ns();
      context(c).execute();
      static const uint32_t name = prof::intern("df.context.submit");
      prof::emit_child(parent, name, prof::Cat::kDraft, t, prof::now_ns() - t, c, 0, ctx.trace, ctx.slot, ctx.plan);
    }
    if (nblockrows) {
      const uint64_t t = prof::now_ns();
      block(c).execute();
      static const uint32_t name = prof::intern("df.blocks.submit");
      prof::emit_child(parent, name, prof::Cat::kDraft, t, prof::now_ns() - t, c, 0, ctx.trace, ctx.slot, ctx.plan);
    }
  }
  {
    PROF_SCOPE_ARGS("df.wait", kDraft, nblockrows, cards);
    for (uint32_t c = 0; c < cards; c++) {
      if (nblockrows)
        block(c).synchronize();
      else if (nctx)
        context(c).synchronize();
    }
  }
}

using DfCandidates = std::vector<std::vector<std::vector<Candidate>>>;
// A block starts at the sampled anchor; n includes the anchor and subsequent mask rows.
struct DfBlock {
  uint32_t slot, pos;
  int32_t token;
  uint32_t n;
};

// The bound lists and the lower bound of the slot's context ring.
class DflashPasses {
 public:
  virtual ~DflashPasses() = default;
  virtual void df_start(uint32_t slot, uint32_t first) = 0;
  virtual DfCandidates df_pass_rows(TargetRows view, std::span<const ConfirmedRun> runs,
                                    std::span<const DfBlock> blocks) = 0;
};

class DflashDrafter final : public Drafter {
 public:
  DflashDrafter(DflashPasses &passes, uint32_t slots, uint32_t max_ctx, uint32_t vocab,
                std::span<const uint32_t> layers)
      : Drafter(slots, max_ctx, vocab), passes_(passes), layers_(layers) {}
  DraftInputs inputs() const override { return {false, true, true, layers_}; }
  bool proposes_from_history() const override { return true; }
  uint32_t default_tokens() const override {
    if (alchemist_pref_on()) {
      return alchemist::kDflashDrafts;
    } else {
      return STEP_MAX_RUN - 1;
    }
  }
  uint32_t max_tokens() const override { return STEP_MAX_RUN - 1; }

 private:
  void reset_state(DraftSequence seq, uint32_t first) override { passes_.df_start(seq.slot, first); }

  std::vector<Proposal> propose(TargetRows target, std::span<const ConfirmedRun> runs,
                                std::span<const DraftRequest> requests, ProposalSampler &sampler) override;

  DflashPasses &passes_;
  std::span<const uint32_t> layers_;
};

}  // namespace engine::qwen4exp
