// Compare a provider batch with the same MTP lists driven one sequence at a time, using the positional sampler.
#pragma once

#include <array>
#include <stdexcept>

#include "api/sampling.h"

namespace engine::test {

template <class Passes, class Prepare>
void compare_mtp(Passes &passes, Drafter &provider, Prepare prepare, double min_p, uint32_t cap_a) {
  const DraftSequence A{0, 1}, B{1, 1};
  const std::array<StepIn, 6> input{{{0, 0, 10}, {0, 1, 11}, {0, 2, 12}, {0, 3, 13}, {1, 0, 20}, {1, 1, 21}}};
  const std::array<ConfirmedRun, 2> runs{{{A, 0, 1, 14}, {B, 4, 2, 22}}};
  const std::array<DraftRequest, 2> requests{{{B, 2, 22, 3}, {A, 1, 14, cap_a}}};
  engine_settings settings{};
  settings.seed = 129;
  settings.temperature = 0.75f;
  settings.penalty_last_n = 8;
  settings.penalty_repeat = 1.2f;
  settings.penalty_freq = 0.4f;
  std::array<DraftSampling, 2> states{{{settings, {20, 21, 22}}, {settings, {10, 14}}}};
  std::array<Proposal, 2> want;
  // The legacy catch-up takes the token after each input row. A chained cell at p predicts the token at p+2.
  for (uint32_t i = 0; i < requests.size(); i++) {
    prepare(input);
    const auto &r = requests[i];
    const auto &run = runs[1 - i];
    passes.mtp_start(r.sequence.slot, 0);
    std::vector<StepIn> rows;
    std::vector<uint32_t> from;
    for (uint32_t k = 0; k < run.n; k++) {
      const StepIn &row = input[run.row0 + k];
      rows.push_back({row.slot, row.pos, k + 1 < run.n ? input[run.row0 + k + 1].token : run.successor});
      from.push_back(run.row0 + k);
    }
    const std::vector<uint32_t> keep = r.max_tokens ? std::vector<uint32_t>{run.n - 1} : std::vector<uint32_t>{};
    auto first = passes.mtp_catchup(rows.data(), run.n, keep, from.data());
    auto &p = want[i];
    auto history = states[i].history;
    for (uint32_t k = 0; k < r.max_tokens; k++) {
      const auto c = k ? passes.mtp_draft(run.sequence.slot, r.anchor_pos + k - 1, p.tokens.back(), 0) : first.at(0);
      if (c.empty()) {
        if (k) p.stop = ProposalStop::probability;
        break;
      }
      const auto [id, probability] = sample_p(c, settings, r.anchor_pos + k + 1, history);
      if (probability < min_p) {
        p.stop = ProposalStop::probability;
        break;
      }
      p.tokens.push_back(id);
      history.push_back(id);
    }
    if (p.tokens.size() == r.max_tokens) p.stop = ProposalStop::budget;
  }
  prepare(input);
  provider.reset(A, 0);
  provider.reset(B, 0);
  SampleProposals sampler(states, min_p);
  const auto got = provider.advance({RowSource::decode, 0, input}, runs, requests, sampler);
  for (size_t i = 0; i < want.size(); i++)
    if (want[i].tokens != got.at(i).tokens || want[i].stop != got.at(i).stop)
      throw std::runtime_error("batched MTP proposals or stop differ from the legacy chain");
}

}  // namespace engine::test
