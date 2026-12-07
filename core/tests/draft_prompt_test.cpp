// The C ABI's prompt and checkpoint paths on a target with an optional, row-checking provider. No card.
#include <condition_variable>
#include <tuple>

#include "api/drafter.h"
#include "api/open_engine.h"
#include "cpu/features.h"
#include "fake_model.h"
#include "test_util.h"

namespace {
using namespace engine;
using Row = std::tuple<uint32_t, uint32_t, int32_t>;
using Token = Row;  // slot, position, ID

struct Gate {
  std::mutex mu;
  std::condition_variable cv;
  bool armed = false, reached = false;
  void stop_here() {
    std::unique_lock lk(mu);
    if (!armed) return;
    reached = true;
    cv.notify_one();
    EXPECT(cv.wait_for(lk, std::chrono::seconds(5), [&] { return !armed; }), "release blocked behind a device call");
  }
  void wait() {
    std::unique_lock lk(mu);
    EXPECT(cv.wait_for(lk, std::chrono::seconds(5), [&] { return reached; }), "device call not reached");
  }
  void resume() {
    std::lock_guard lk(mu);
    armed = false;
    cv.notify_one();
  }
};

struct Pass {
  RowSource source;
  DraftSequence id;
  uint32_t first, anchor, budget;
  int32_t successor;
  std::vector<Row> rows;
};

class PromptProvider : public Drafter {
 public:
  PromptProvider(const Options &o, std::vector<Row> &target) : Drafter(o.slots, o.max_ctx, 16), target_(target) {}
  DraftInputs inputs() const override { return {true}; }
  uint32_t default_tokens() const override { return 3; }
  uint32_t max_tokens() const override { return 7; }

  bool history = false;
  bool proposes_from_history() const override { return history; }
  Gate gate;
  std::vector<Pass> passes;
  std::vector<std::tuple<uint32_t, uint64_t, uint32_t>> resets;
  std::vector<DraftSequence> releases;
  const std::thread::id caller = std::this_thread::get_id();

 private:
  std::vector<Row> &target_;
  void reset_state(DraftSequence id, uint32_t first) override {
    EXPECT(std::this_thread::get_id() != caller, "reset on API thread");
    resets.emplace_back(id.slot, id.incarnation, first);
  }
  void release_state(DraftSequence id) override {
    EXPECT(std::this_thread::get_id() != caller, "release on API thread");
    releases.push_back(id);
  }
  std::vector<Proposal> propose(TargetRows target, std::span<const ConfirmedRun> runs,
                                std::span<const DraftRequest> requests, ProposalSampler &) override {
    if (runs.empty()) {
      EXPECT(history && requests.size() == 1 && target.rows.empty(), "expected only a sampled anchor");
      const auto &r = requests.front();
      passes.push_back({target.source, r.sequence, 0, r.anchor_pos, r.max_tokens, r.anchor, {}});
      return {Proposal{{11}, ProposalStop::unavailable}};
    }
    EXPECT(runs.size() == 1 && requests.size() <= 1, "unexpected prompt batch");
    const auto &r = runs[0];
    Pass p{target.source, r.sequence, r.row0, 0, 0, r.successor, {}};
    for (uint32_t j = r.row0; j < r.row0 + r.n; j++) {
      const auto &v = target.rows[j - target.first];
      p.rows.emplace_back(v.slot, v.pos, v.token);
      EXPECT(p.rows.back() == target_.at(j), "row %u is not from the producing pass", j);
    }
    if (!requests.empty()) p.anchor = requests[0].anchor_pos, p.budget = requests[0].max_tokens;
    passes.push_back(std::move(p));
    gate.stop_here();
    return std::vector<Proposal>(requests.size(), Proposal{{11}, ProposalStop::unavailable});
  }
};

int32_t prediction(int32_t input) { return (input + 1) % 16; }

struct PromptModel : test::FakeModel {
  PromptModel(const Options &o, bool enabled) : FakeModel(o) {
    if (enabled) provider = std::make_unique<PromptProvider>(o, captured);
  }
  uint32_t commit_count = 0;
  bool ambiguous = false;
  std::vector<Row> captured;
  std::unique_ptr<PromptProvider> provider;
  Gate gate;
  Drafter *drafter() override { return provider.get(); }
  uint32_t prompt_chunk() const override { return 32; }
  std::vector<std::vector<Candidate>> prompt_runs(const PromptRun *runs, uint32_t n, const int32_t *, uint32_t) override {
    gate.stop_here();
    captured.clear();
    std::vector<std::vector<Candidate>> out;
    for (uint32_t i = 0; i < n; i++) {
      const auto &r = runs[i];
      if (provider)
        for (uint32_t j = 0; j < r.n; j++) captured.emplace_back(r.slot, r.pos0 + j, r.tokens[j]);
      out.push_back({{prediction(r.tokens[r.n - 1]), 1}});
    }
    return out;
  }
  void commit(uint32_t, uint32_t, uint32_t n) override { commit_count = n; }
  std::vector<std::vector<Candidate>> step(const StepIn *r, uint32_t n, bool, StepInput) override {
    gate.stop_here();
    captured.clear();
    std::vector<std::vector<Candidate>> out;
    for (uint32_t j = 0; j < n; j++) {
      if (provider) captured.emplace_back(r[j].slot, r[j].pos, r[j].token);
      out.push_back({{prediction(r[j].token), 1}});
      if (ambiguous) out.back().insert(out.back().begin(), {r[j].token, 2});
    }
    return out;
  }
};

bool enabled;
PromptModel *model;
std::unique_ptr<Model> opener(const std::string &, const Options &opt) {
  auto m = std::make_unique<PromptModel>(opt, enabled);
  model = m.get();
  return m;
}

engine_ctx *open(bool on) {
  enabled = on;
  engine_config c{};
  c.model_path = "fake";
  c.slots = 2;
  c.max_ctx = 64;
  c.checkpoints = 1;
  engine_info info{};
  engine_ctx *e = nullptr;
  EXPECT(open_engine(&c, &info, &e, opener) == ENGINE_OK && !!info.drafting == on, "open");
  return e;
}

void admit(engine_ctx *e, uint32_t s, const std::vector<int32_t> &prompt, engine_settings st = {}) {
  st.max_tokens = 20;
  EXPECT(engine_admit(e, s, &st, prompt.data(), (uint32_t)prompt.size()) == ENGINE_OK, "admit");
}

void submit(engine_ctx *e, uint32_t s, uint32_t piece, uint32_t window, bool map) {
  engine_step_plan plan{};
  plan.npieces = 1;
  plan.pieces[0] = {s, piece};
  plan.window_rows = window;
  std::vector<engine_page_change> pages;
  if (map)
    for (uint32_t j = 0; j < 16; j++) pages.push_back({s, j, 16 * s + j, 0, 0});
  plan.pages = pages.data();
  plan.npages = (uint32_t)pages.size();
  EXPECT(engine_submit(e, &plan) == ENGINE_OK, "submit: %s", engine_last_error(e));
}

std::vector<Token> wait_plan(engine_ctx *e) {
  std::vector<Token> out;
  for (;;) {
    EXPECT(engine_wait(e, 5000) == ENGINE_OK, "plan timed out");
    engine_event events[32];
    uint32_t n;
    EXPECT(engine_poll(e, events, 32, &n) == ENGINE_OK, "poll");
    for (uint32_t i = 0; i < n; i++) {
      const auto &v = events[i];
      if (v.kind == ENGINE_EVENT_STEP) return out;
      if (v.kind == ENGINE_EVENT_TOKEN) out.emplace_back(v.slot, v.value, v.token);
      else EXPECT(v.kind == ENGINE_EVENT_PROMPT, "event %u: %s", v.kind, engine_last_error(e));
    }
  }
}

void lifecycle(bool on) {
  auto *e = open(on);
  auto *d = model->provider.get();
  std::vector<int32_t> prompt;
  for (int i = 0; i < 28; i++) prompt.push_back(i % 15);
  admit(e, 0, prompt);
  submit(e, 0, 9, 1, true);
  EXPECT(wait_plan(e).empty() && (!d || d->passes.empty()), "partial chunk started a draft");
  EXPECT(engine_checkpoint(e, 0, 0) == ENGINE_OK, "checkpoint");
  admit(e, 1, {13});
  submit(e, 1, 1, 1, true);
  EXPECT((wait_plan(e) == std::vector<Token>{{1, 1, 14}}), "window sample");
  submit(e, 0, 0, 1, false);
  EXPECT((wait_plan(e) == std::vector<Token>{{0, 28, 13}, {1, 2, 15}}), "chunk and writer samples");
  if (d) {
    EXPECT(d->passes.size() == 3, "extra prompt work");
    const auto &p = d->passes[1], &w = d->passes[2];
    EXPECT(p.source == RowSource::prompt && p.first == 11 && p.rows.size() == 8 && p.anchor == 28 &&
           p.budget == 3 && p.successor == 13, "wrong prompt tail");
    EXPECT(w.source == RowSource::prompt && w.first == 19 && w.rows.size() == 1 && !w.budget && w.successor == 15,
           "writer context should use its original row without requesting guesses");
  }
  EXPECT(engine_release(e, 0) == ENGINE_OK && engine_release(e, 1) == ENGINE_OK, "release writers");
  admit(e, 0, prompt);
  EXPECT(engine_restore(e, 0, 0) == ENGINE_OK, "restore: %s", engine_last_error(e));
  submit(e, 0, 11, 16, true);
  EXPECT(wait_plan(e).empty(), "partial window emitted a token");
  submit(e, 0, 8, 16, false);
  EXPECT((wait_plan(e) == std::vector<Token>{{0, 28, 13}}), "warm prompt sample");
  if (d) {
    EXPECT(d->passes.size() == 6 && d->releases.size() == 2, "wrong number of warm passes or retirements");
    EXPECT((d->resets == decltype(d->resets){{1, 1, 0}, {0, 1, 20}, {0, 2, 9}}), "reset twice or primed stale KV");
    EXPECT((d->passes[3].id == DraftSequence{0, 2}) && d->passes[3].successor == prompt[17] &&
           d->passes[4].successor == prompt[20] && !d->passes[3].budget && !d->passes[4].budget, "warm successors");
    EXPECT(d->passes[5].successor == 13 && d->passes[5].budget == 3, "final window was ingested twice or unseeded");
  }
  EXPECT(engine_release(e, 0) == ENGINE_OK, "release restored slot");
  admit(e, 0, {2});
  submit(e, 0, 1, 1, true);
  EXPECT((wait_plan(e) == std::vector<Token>{{0, 1, 3}}), "cold reuse");
  if (d) EXPECT((d->resets.back() == std::tuple{0u, uint64_t{3}, 0u}), "nonzero draft origin survived reuse");
  else EXPECT(!model->provider && model->captured.capacity() == 0, "disabled path allocated capture");
  engine_close(e);
}

void reuse_in_flight(bool in_proposal) {
  auto *e = open(true);
  auto &d = *model->provider;
  admit(e, 0, {1, 2, 3});
  Gate &g = in_proposal ? d.gate : model->gate;
  g.armed = true;
  submit(e, 0, 3, 1, true);
  g.wait();
  EXPECT(engine_release(e, 0) == ENGINE_OK, "release in flight");
  admit(e, 0, {7, 8});
  g.resume();
  auto old = wait_plan(e);
  if (in_proposal) EXPECT((old == std::vector<Token>{{0, 3, 4}}), "target sample before release");
  else EXPECT(old.empty() && d.passes.empty(), "stale target output reached a new request");
  submit(e, 0, 2, 1, true);
  EXPECT((wait_plan(e) == std::vector<Token>{{0, 2, 9}}), "reused slot has stale prompt tokens");
  EXPECT((d.passes.back().id == DraftSequence{0, 2} && d.passes.back().rows ==
          std::vector<Row>{{0, 0, 7}, {0, 1, 8}}), "wrong incarnation or stale inputs");
  EXPECT(d.releases.size() == (in_proposal ? 1u : 0u), "retired an unprimed or wrong incarnation");
  engine_close(e);
}

// The read budget includes a window's context pass, even when the same step holds the final prompt token.
void window_timing(bool history) {
  auto *e = open(true);
  auto &d = *model->provider;
  d.history = history;
  admit(e, 0, history ? std::vector<int32_t>{4} : std::vector<int32_t>{4, 5});
  d.gate.armed = true;
  submit(e, 0, 1, 1, true);
  d.gate.wait();
  engine_stats stats{};
  EXPECT(engine_read_stats(e, &stats) == ENGINE_OK && !stats.window_pieces, "window ended before its context pass");
  d.gate.resume();
  const auto tokens = wait_plan(e);
  EXPECT(engine_read_stats(e, &stats) == ENGINE_OK && stats.window_pieces == 1, "missing window time");
  if (history) {
    EXPECT((tokens == std::vector<Token>{{0, 1, 5}}) && d.passes.size() == 2 &&
           d.passes[0].rows.size() == 1 && !d.passes[0].budget && d.passes[0].successor == kNoToken &&
           d.passes[1].rows.empty() && d.passes[1].successor == 5 && d.passes[1].budget == 3, "replayed final context");
  } else {
    EXPECT(tokens.empty() && d.passes.size() == 1 && !d.passes[0].budget && d.passes[0].successor == 5,
           "wrong partial context");
  }
  engine_close(e);
}

void reuse_during_verification() {
  auto *e = open(true);
  engine_settings st{};
  st.penalty_last_n = 4;
  st.penalty_repeat = 1;
  st.penalty_present = 8;
  admit(e, 0, {9}, st);
  submit(e, 0, 1, 1, true);
  EXPECT((wait_plan(e) == std::vector<Token>{{0, 1, 10}}), "verifier anchor");
  model->ambiguous = true;
  model->gate.armed = true;
  engine_step_plan p{};
  p.nslots = 1;
  EXPECT(engine_submit(e, &p) == ENGINE_OK, "submit verifier");
  model->gate.wait();
  EXPECT(engine_release(e, 0) == ENGINE_OK, "release during verifier");
  admit(e, 0, {3});
  model->gate.resume();
  EXPECT(wait_plan(e).empty() && model->commit_count == 2, "old verifier sampled with the new slot's penalties");
  model->ambiguous = false;
  submit(e, 0, 1, 1, true);
  EXPECT((wait_plan(e) == std::vector<Token>{{0, 1, 4}}), "verification changed new request");
  engine_close(e);
}
}  // namespace

int main() {
  if (auto missing = engine::missing_cpu_features(ENGINE_CPU_FEATURES); !missing.empty())
    return test::skip("CPU lacks " + missing);
  lifecycle(true);
  lifecycle(false);
  reuse_in_flight(false);
  reuse_in_flight(true);
  window_timing(false);
  window_timing(true);
  reuse_during_verification();
  std::puts("draft_prompt_test: ok");
}
