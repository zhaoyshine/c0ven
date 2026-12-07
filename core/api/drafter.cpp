#include "api/drafter.h"

#include <algorithm>
#include <stdexcept>

namespace engine {

const Drafter::Slot &Drafter::checked(DraftSequence seq) const {
  if (seq.slot >= slots_.size() || !slots_[seq.slot].live || slots_[seq.slot].incarnation != seq.incarnation)
    throw std::invalid_argument("draft sequence is not live");
  return slots_[seq.slot];
}

void Drafter::reset(DraftSequence seq, uint32_t first) {
  if (seq.slot >= slots_.size() || first > max_ctx_) throw std::invalid_argument("invalid draft reset");
  auto &slot = slots_[seq.slot];
  if (slot.incarnation && (seq.incarnation < *slot.incarnation || (seq.incarnation == *slot.incarnation && !slot.live)))
    throw std::invalid_argument("stale draft reset");
  slot.live = false;
  reset_state(seq, first);
  slot = {seq.incarnation, true, first, kNoToken};
}

void Drafter::release(DraftSequence seq) {
  checked(seq);
  slots_[seq.slot].live = false;
  release_state(seq);
}

std::vector<Proposal> Drafter::advance(TargetRows target, std::span<const ConfirmedRun> runs,
                                       std::span<const DraftRequest> requests, ProposalSampler &sampler) {
  const uint32_t extent = target.source == RowSource::decode ? STEP_MAX_ROWS : UINT32_MAX;
  if (target.first > extent || target.rows.size() > extent - target.first)
    throw std::invalid_argument("target rows outside the producing pass");
  auto token = [this](int32_t id) { return id >= 0 && (uint32_t)id < vocab_; };
  for (size_t i = 0; i < runs.size(); i++) {
    const auto &run = runs[i];
    const auto &slot = checked(run.sequence);
    if (!run.n || run.row0 < target.first || run.row0 - target.first >= target.rows.size() ||
        run.n > target.rows.size() - (run.row0 - target.first))
      throw std::invalid_argument("confirmed rows outside the target view");
    if (run.n > max_ctx_ - slot.next || (run.successor != kNoToken && !token(run.successor)))
      throw std::invalid_argument("invalid confirmed run");
    for (size_t j = 0; j < i; j++)
      if (runs[j].sequence == run.sequence) throw std::invalid_argument("two confirmed runs of one sequence");
    for (uint32_t k = 0; k < run.n; k++) {
      const StepIn &row = target.rows[run.row0 - target.first + k];
      if (row.slot != run.sequence.slot || row.pos != slot.next + k || !token(row.token) ||
          (!k && slot.successor != kNoToken && row.token != slot.successor))
        throw std::invalid_argument("confirmed row does not continue its sequence");
    }
  }
  for (size_t i = 0; i < requests.size(); i++) {
    const auto &r = requests[i];
    const Slot &slot = checked(r.sequence);
    uint32_t anchor_pos = slot.next;
    int32_t successor = slot.successor;
    for (const auto &run : runs)
      if (run.sequence == r.sequence) {
        anchor_pos += run.n;
        successor = run.successor;
      }
    if (successor != kNoToken && successor != r.anchor)
      throw std::invalid_argument("draft anchor is not the confirmed successor");
    if (r.anchor_pos != anchor_pos || r.anchor_pos >= max_ctx_ || !token(r.anchor) || r.max_tokens > max_tokens())
      throw std::invalid_argument("invalid draft request");
    for (size_t j = 0; j < i; j++)
      if (requests[j].sequence == r.sequence) throw std::invalid_argument("two draft requests for one sequence");
  }
  // Execution errors propagate; the caller must reset the affected sequences before retrying.
  auto out = propose(target, runs, requests, sampler);
  if (out.size() != requests.size()) throw std::runtime_error("wrong number of draft results");
  for (size_t i = 0; i < out.size(); i++)
    if (out[i].tokens.size() > requests[i].max_tokens ||
        (out[i].stop == ProposalStop::budget && out[i].tokens.size() != requests[i].max_tokens) ||
        !std::all_of(out[i].tokens.begin(), out[i].tokens.end(), token))
      throw std::runtime_error("draft result exceeds its budget or vocabulary");
  for (const auto &run : runs) {
    auto &slot = slots_[run.sequence.slot];
    slot.next += run.n;
    slot.successor = run.successor;
  }
  for (const auto &r : requests) slots_[r.sequence.slot].successor = r.anchor;
  return out;
}

}  // namespace engine
