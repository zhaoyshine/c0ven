// Level 1 (docs/TESTING.md): the native engine verifies scripted proposals against target logits on the host.
#include "api/open_engine.h"
#include "cpu/features.h"
#include "models/shared/qwen-family/dflash_drafter.h"
#include "models/shared/qwen-family/mtp_drafter.h"
#include "draft_plan.h"
#include "fake_model.h"

namespace {

using namespace engine;
using Logits = std::vector<Candidate>;
using Row = test::DraftToken;
using test::run_plan;
using Run = std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>;  // slot, position, original row, count

enum class Graph { mtp, dflash };
Graph graph;

struct RoundModel : test::FakeModel, qwen_family::MtpPasses, qwen_family::DflashPasses {
  explicit RoundModel(const Options &opt) : FakeModel(opt) {
    if (graph == Graph::mtp)
      provider = std::make_unique<qwen_family::MtpDrafter>(*this, opt.slots, opt.max_ctx, info().vocab);
    else
      provider = std::make_unique<qwen_family::DflashDrafter>(*this, opt.slots, opt.max_ctx, info().vocab,
                                                          std::span<const uint32_t>{});
  }
  std::unique_ptr<Drafter> provider;
  bool fixed_drafts = false, lookup_prompt = false;
  Drafter *drafter() override { return provider.get(); }
  std::vector<std::vector<int32_t>> guesses;
  std::vector<Logits> target;
  std::vector<Row> inputs, successors;
  std::vector<Run> commits;
  std::vector<uint32_t> sources;

  bool step_fits(const StepIn *, uint32_t n) const override { return n <= STEP_MAX_RUN; }

  std::vector<Logits> step(const StepIn *rows, uint32_t n, bool window, StepInput) override {
    inputs.clear();
    for (uint32_t i = 0; i < n; i++) inputs.emplace_back(rows[i].slot, rows[i].pos, rows[i].token);
    if (window) {
      EXPECT(n == target.size(), "window has %u rows, expected %zu", n, target.size());
      return target;
    }
    if (lookup_prompt) return {{{12, 1}}};
    EXPECT(n == 1 && rows[0].pos < 2, "expected a priming step");
    return {{{(int32_t)(6 * rows[0].slot + rows[0].pos + 1), 1}}};
  }
  void commit(uint32_t slot, uint32_t pos, uint32_t n) override { commits = {{slot, pos, 0, n}}; }
  void commit_runs(const CommitRun *runs, uint32_t n) override {
    commits.clear();
    for (uint32_t i = 0; i < n; i++) commits.emplace_back(runs[i].slot, runs[i].pos0, runs[i].row0, runs[i].n);
  }

  // A draft from a measured window reads its original source row. A wrong row changes the next verification.
  Logits first(uint32_t slot, uint32_t pos, uint32_t from) const {
    if (fixed_drafts) return {{11, 1}};
    if (target.empty()) return pos == 1 ? Logits{{guesses.at(slot).at(0), 1}} : Logits{};
    return {target.at(from).front()};
  }

  Logits later(uint32_t slot, uint32_t pos) const {
    if (fixed_drafts) return {{11, 1}};
    const auto &g = guesses.at(slot);
    if (target.empty() && pos >= 2 && pos - 1 < g.size()) return {{g[pos - 1], 1}};
    return {{0, 1}, {1, 1}, {2, 1}, {3, 1}, {4, 1}, {5, 1}};  // below draft_min_p
  }

  void mtp_start(uint32_t, uint32_t) override {}
  std::vector<Logits> mtp_target_rows(RowSource, const StepIn *rows, uint32_t n,
                                      const std::vector<uint32_t> &keep, const uint32_t *from) override {
    sources.assign(from, from + n);
    successors.clear();
    for (uint32_t i = 0; i < n; i++) successors.emplace_back(rows[i].slot, rows[i].pos, rows[i].token);
    std::vector<Logits> out;
    for (uint32_t i : keep) out.push_back(first(rows[i].slot, rows[i].pos, from[i]));
    return out;
  }
  std::vector<Logits> mtp_drafts(const StepIn *rows, uint32_t n, const uint32_t *) override {
    std::vector<Logits> out;
    for (uint32_t i = 0; i < n; i++) out.push_back(later(rows[i].slot, rows[i].pos));
    return out;
  }

  void df_start(uint32_t, uint32_t) override {}
  qwen_family::DfCandidates df_pass_rows(TargetRows view, std::span<const ConfirmedRun> runs,
                                       std::span<const qwen_family::DfBlock> blocks) override {
    sources.clear();
    successors.clear();
    for (const auto &run : runs)
      for (uint32_t k = 0; k < run.n; k++) {
        const uint32_t i = run.row0 + k;
        const StepIn &r = view.rows[i];
        sources.push_back(i);
        successors.emplace_back(r.slot, r.pos, k + 1 < run.n ? view.rows[i + 1].token : run.successor);
      }
    qwen_family::DfCandidates out;
    for (const auto &b : blocks) {
      const auto it = std::find_if(runs.begin(), runs.end(), [&](const auto &r) { return r.sequence.slot == b.slot; });
      EXPECT(it != runs.end(), "decode context and block must share a pass");
      std::vector<Logits> block{first(b.slot, b.pos - 1, it->row0 + it->n - 1)};
      for (uint32_t k = 1; k + 1 < b.n; k++) block.push_back(later(b.slot, b.pos - 1 + k));
      out.push_back(std::move(block));
    }
    return out;
  }
};

RoundModel *model;
std::unique_ptr<Model> open_round_model(const std::string &, const Options &opt) {
  auto m = std::make_unique<RoundModel>(opt);
  model = m.get();
  return m;
}

struct Writer {
  std::vector<int32_t> guesses;
  engine_settings settings{};
};

engine_ctx *open(uint32_t slots) {
  engine_config c{};
  c.model_path = "fake";
  c.slots = slots;
  c.draft_max = 3;
  c.max_ctx = 64;
  engine_ctx *e = nullptr;
  EXPECT(open_engine(&c, nullptr, &e, open_round_model) == ENGINE_OK, "open: %s", engine_last_error(nullptr));
  return e;
}

engine_stats stats(engine_ctx *e) {
  engine_stats value;
  EXPECT(engine_read_stats(e, &value) == ENGINE_OK, "stats");
  return value;
}

engine_ctx *prime(std::initializer_list<Writer> writers) {
  engine_ctx *e = open((uint32_t)writers.size());
  uint32_t s = 0;
  const int32_t prompt = 6;
  // Prime each writer alone so its guesses do not depend on measured round times.
  for (auto w : writers) {
    model->guesses.push_back(std::move(w.guesses));
    w.settings.max_tokens = 32;
    EXPECT(engine_admit(e, s, &w.settings, &prompt, 1) == ENGINE_OK, "admit %u", s);
    run_plan(e, {s}, 2);
    run_plan(e, {s});
    s++;
  }
  return e;
}

engine_settings seeded() {
  engine_settings s{};
  s.seed = 68;
  s.temperature = 1;
  s.penalty_repeat = 1;
  s.penalty_present = 8;
  s.penalty_last_n = 4;
  return s;
}

void unequal_windows(int32_t poison) {
  engine_ctx *e = prime({{{3, 4, 5}}, {{9}, seeded()}});
  // Slot 0 is greedy. Slot 1 penalises its anchor 8, draws 9 and then penalises the newly accepted 9.
  model->target = {{{12, 1.2f}, {3, 1}}, {{poison, 1}}, {{poison, 1}}, {{poison, 1}},
                   {{8, 2}, {10, 1}, {9, 1}}, {{9, 3}, {11, 1}}};
  auto tokens = run_plan(e, {0, 1});
  EXPECT((model->inputs == std::vector<Row>{{0, 2, 2}, {0, 3, 3}, {0, 4, 4}, {0, 5, 5}, {1, 2, 8}, {1, 3, 9}}),
         "anchor and guesses differ");
  EXPECT((tokens == std::vector<Row>{{0, 3, 12}, {1, 3, 9}, {1, 4, 11}}), "wrong replacement or bonus token");
  EXPECT((model->commits == std::vector<Run>{{0, 2, 0, 1}, {1, 2, 4, 2}}), "wrong commit ranges");
  EXPECT((model->sources == std::vector<uint32_t>{0, 4, 5}), "catch-up did not read original rows");
  EXPECT((model->successors == std::vector<Row>{{0, 2, 12}, {1, 2, 9}, {1, 3, 11}}), "wrong confirmed successors");

  const auto st = stats(e);
  EXPECT(st.layer_drafts_1 == 2 && st.layer_drafts_2 == 1 && st.layer_drafts_3 == 1 &&
         st.layer_accepted_1 == 1 && st.layer_accepted_2 == 0 && st.layer_stop_max == 1 && st.layer_stop_p == 1,
         "mixed round counters");

  model->target = {{{12, 1}}, {{10, 1}}, {{9, 1}}, {{14, 1}}};
  tokens = run_plan(e, {0, 1});
  EXPECT((model->inputs == std::vector<Row>{{0, 3, 12}, {0, 4, 12}, {1, 4, 11}, {1, 5, 9}}),
         "next anchors or proposals depend on rejected rows");
  EXPECT((tokens == std::vector<Row>{{0, 4, 12}, {0, 5, 10}, {1, 5, 9}, {1, 6, 14}}), "wrong next tokens");
  engine_close(e);
}

void partial_window() {
  engine_ctx *e = prime({{{4, 5, 6}, seeded()}});
  // At position 3 the anchor 2 is penalised. The draw picks 4; greedy would take 3.
  // At position 4 the newly accepted 4 is in the penalty window, so 7 replaces the second guess.
  model->target = {{{2, 2}, {3, 1}, {4, 1}}, {{4, 3}, {7, 1}}, {{13, 1}}, {{14, 1}}};
  auto tokens = run_plan(e, {0});
  EXPECT((model->inputs == std::vector<Row>{{0, 2, 2}, {0, 3, 4}, {0, 4, 5}, {0, 5, 6}}), "wrong proposals");
  EXPECT((tokens == std::vector<Row>{{0, 3, 4}, {0, 4, 7}}), "wrong penalised target samples");
  EXPECT((model->commits == std::vector<Run>{{0, 2, 0, 2}}), "partial commit");
  EXPECT((model->sources == std::vector<uint32_t>{0, 1}), "partial catch-up");
  EXPECT((model->successors == std::vector<Row>{{0, 2, 4}, {0, 3, 7}}), "wrong partial successors");
  engine_close(e);
}

void unequal_budgets() {
  engine_ctx *e = prime({{{3}}, {{9}}, {{15}}});
  model->fixed_drafts = true;
  model->target.assign(6, {{0, 1}});
  run_plan(e, {0, 1, 2});  // All three reject. Eight rows leave five proposals for the next round.
  model->target.assign(8, {{11, 1}});
  auto tokens = run_plan(e, {0, 1, 2});
  std::vector<uint32_t> depths;
  for (const auto &commit : model->commits) depths.push_back(std::get<3>(commit) - 1);
  std::sort(depths.begin(), depths.end());
  EXPECT(tokens.size() == 8 && (depths == std::vector<uint32_t>{1, 2, 2}), "wrong shared budgets");
  const auto st = stats(e);
  EXPECT(st.layer_drafts == 8 && st.layer_accepted == 5 && st.layer_accepted_1 == 3 &&
         st.layer_accepted_2 == 2 && st.layer_accepted_3 == 0 && st.layer_stop_choice == 3 && st.layer_stop_p == 3,
         "share or depth counters");
  engine_close(e);
}

void lookup_wins() {
  engine_ctx *e = open(1);
  model->fixed_drafts = model->lookup_prompt = true;
  std::vector<int32_t> prompt{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  engine_settings settings{};
  settings.max_tokens = 16;
  EXPECT(engine_admit(e, 0, &settings, prompt.data(), (uint32_t)prompt.size()) == ENGINE_OK, "lookup prompt");
  for (size_t i = 0; i < prompt.size(); i++) run_plan(e, {0}, i == 0 ? 8 : 0);
  model->target = {{{13, 1}}, {{14, 1}}, {{15, 1}}, {{8, 1}}};
  const auto tokens = run_plan(e, {0});
  EXPECT((model->inputs == std::vector<Row>{{0, 26, 12}, {0, 27, 13}, {0, 28, 14}, {0, 29, 15}}),
         "model proposals displaced the lookup");
  EXPECT((tokens == std::vector<Row>{{0, 27, 13}, {0, 28, 14}, {0, 29, 15}, {0, 30, 8}}), "lookup tokens");
  const auto st = stats(e);
  EXPECT(st.lookup_runs == 1 && st.lookup_drafts == 3 && st.lookup_accepted == 3 && st.layer_runs == 0,
         "lookup counted as provider drafts");
  engine_close(e);
}

}  // namespace

int main() {
  if (auto missing = engine::missing_cpu_features(ENGINE_CPU_FEATURES); !missing.empty())
    return test::skip("CPU lacks " + missing);
  for (Graph g : {Graph::mtp, Graph::dflash}) {
    graph = g;
    unequal_windows(0);
    unequal_windows(15);
    partial_window();
    unequal_budgets();
    lookup_wins();
  }
  std::puts("draft_round_test: ok");
}
