// The MTP head's catch-up and chained passes. MtpPasses supplies the bound target's recorded lists (mtp.cpp).
#pragma once

#include "api/drafter.h"

namespace engine::qwen_family {

inline constexpr uint32_t kDraftMaxLayer = 3, kDraftMaxCap = STEP_MAX_RUN - 1;

using MtpScores = std::vector<std::vector<Candidate>>;

// A split prompt copies only the last STEP_MAX_RUN residuals of each run to its peer.
void check_mtp_prompt_rows(const PromptPlan *prompt, const StepIn *rows, uint32_t n, const uint32_t *from);

// The only target operations an MTP provider holds after binding.
class MtpPasses {
 public:
  virtual ~MtpPasses() = default;
  virtual void mtp_start(uint32_t slot, uint32_t first) = 0;
  virtual MtpScores mtp_target_rows(RowSource source, const StepIn *rows, uint32_t n,
                                    const std::vector<uint32_t> &keep, const uint32_t *from) = 0;
  virtual MtpScores mtp_drafts(const StepIn *rows, uint32_t n, const uint32_t *from) = 0;
};

class MtpDrafter final : public Drafter {
 public:
  MtpDrafter(MtpPasses &passes, uint32_t slots, uint32_t max_ctx, uint32_t vocab)
      : Drafter(slots, max_ctx, vocab), passes_(passes) {}
  DraftInputs inputs() const override { return {true, true, true, {}}; }
  uint32_t default_tokens() const override { return kDraftMaxLayer; }
  uint32_t max_tokens() const override { return kDraftMaxCap; }

 private:
  void reset_state(DraftSequence seq, uint32_t first) override { passes_.mtp_start(seq.slot, first); }

  std::vector<Proposal> propose(TargetRows target, std::span<const ConfirmedRun> runs,
                                std::span<const DraftRequest> requests, ProposalSampler &sampler) override;

  MtpPasses &passes_;
};

}  // namespace engine::qwen_family
