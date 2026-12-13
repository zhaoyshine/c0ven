#include "models/shared/qwen-family/mtp_drafter.h"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace engine::qwen_family {

void check_mtp_prompt_rows(const PromptPlan *prompt, const StepIn *rows, uint32_t n, const uint32_t *from) {
  if (!prompt) throw std::invalid_argument("no MTP prompt residuals");
  for (uint32_t r = 0; r < n; r++) {
    const auto retained = [&](const PromptPlan &p) {
      if (p.slot != rows[r].slot || from[r] < p.row0 || rows[r].pos < p.pos0) return false;
      const uint32_t i = from[r] - p.row0;
      return i < p.n && p.n - i <= STEP_MAX_RUN && rows[r].pos - p.pos0 == i;
    };
    if (std::none_of(prompt + 1, prompt + 1 + PROMPT_MAX_RUNS, retained))
      throw std::invalid_argument("MTP row outside retained prompt tail");
  }
}

std::vector<Proposal> MtpDrafter::propose(TargetRows target, std::span<const ConfirmedRun> runs,
                                         std::span<const DraftRequest> requests, ProposalSampler &sampler) {
  std::vector<Proposal> out(requests.size());
  std::array<StepIn, STEP_MAX_ROWS> rows;
  std::array<uint32_t, STEP_MAX_ROWS> from, last;
  if (requests.size() > last.size()) throw std::invalid_argument("too many MTP requests");
  last.fill(UINT32_MAX);
  uint32_t n = 0;
  for (const auto &run : runs) {
    if (run.n > STEP_MAX_RUN || run.n > rows.size() - n) throw std::invalid_argument("too many MTP context rows");
    const auto input = target.rows.subspan(run.row0 - target.first, run.n);
    int32_t successor = run.successor;
    for (size_t i = 0; i < requests.size(); i++)
      if (requests[i].sequence == run.sequence) {
        successor = requests[i].anchor;
        last[i] = n + run.n - 1;
      }
    for (uint32_t k = 0; k < run.n; k++) {
      const int32_t next = k + 1 < run.n ? input[k + 1].token : successor;
      if (next == kNoToken) break;  // no embedding for this cell
      rows[n] = {run.sequence.slot, input[k].pos, next};
      from[n++] = run.row0 + k;
    }
  }
  std::vector<uint32_t> keep, live;
  for (uint32_t i = 0; i < requests.size(); i++) {
    if (!requests[i].max_tokens)
      out[i].stop = ProposalStop::budget;
    else if (last[i] != UINT32_MAX)
      keep.push_back(last[i]), live.push_back(i);
  }
  MtpScores candidates;
  if (n) candidates = passes_.mtp_target_rows(target.source, rows.data(), n, keep, from.data());
  // A cell without its successor could not be written. Its residual expires with this call, so later rows
  // must start a new valid suffix, not attend through that gap.
  for (const auto &run : runs)
    if (run.successor == kNoToken &&
        std::none_of(requests.begin(), requests.end(), [&](const auto &r) { return r.sequence == run.sequence; })) {
      const auto &tail = target.rows[run.row0 - target.first + run.n - 1];
      passes_.mtp_start(run.sequence.slot, tail.pos + 1);
    }
  for (;;) {
    if (candidates.size() != live.size()) throw std::runtime_error("wrong number of MTP candidate rows");
    if (live.empty()) break;
    n = 0;
    for (uint32_t j = 0; j < live.size(); j++) {
      const uint32_t i = live[j];
      const auto &r = requests[i];
      auto &p = out[i];
      if (candidates[j].empty()) {
        // The first row may have no score; an empty chained row falls below the proposal threshold.
        if (!p.tokens.empty()) p.stop = ProposalStop::probability;
        continue;
      }
      const uint32_t pos = r.anchor_pos + 1 + (uint32_t)p.tokens.size();
      const int32_t id = sampler.pick(i, pos, candidates[j]);
      if (id == kNoToken) {
        p.stop = ProposalStop::probability;
        continue;
      }
      if (id < 0 || (uint32_t)id >= vocab()) throw std::runtime_error("MTP sampler returned invalid token");
      p.tokens.push_back(id);
      if (p.tokens.size() == r.max_tokens) {
        p.stop = ProposalStop::budget;
      } else if ((uint64_t)pos + 2 < max_ctx_) {
        rows[n] = {r.sequence.slot, pos - 1, id};
        from[n] = j;
        live[n++] = i;
      }
    }
    live.resize(n);
    if (!n) break;
    candidates = passes_.mtp_drafts(rows.data(), n, from.data());
  }
  return out;
}

}  // namespace engine::qwen_family
