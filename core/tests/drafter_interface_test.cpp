// Two test graphs bind to the same target. Neither graph needs a call of its own in the native engine.
#include <array>

#include "api/drafter.h"
#include "api/open_engine.h"
#include "cpu/features.h"
#include "draft_plan.h"
#include "fake_model.h"

namespace {
using namespace engine;

class TokenDrafter final : public Drafter {
 public:
  explicit TokenDrafter(const Options &o) : Drafter(o.slots, o.max_ctx, 16) {}
  DraftInputs inputs() const override { return {}; }
  uint32_t default_tokens() const override { return 3; }
  uint32_t max_tokens() const override { return 3; }

 private:
  void reset_state(DraftSequence, uint32_t) override {}
  std::vector<Proposal> propose(TargetRows, std::span<const ConfirmedRun>, std::span<const DraftRequest> requests,
                                ProposalSampler &) override {
    std::vector<Proposal> out;
    for (const auto &r : requests) {
      auto &p = out.emplace_back();
      for (uint32_t k = 1; k <= r.max_tokens; k++) p.tokens.push_back((r.anchor + k) % vocab());
      p.stop = ProposalStop::budget;
    }
    return out;
  }
};

class HybridDrafter final : public Drafter {
 public:
  HybridDrafter(const Options &o, const std::vector<float> &residual)
      : Drafter(o.slots, o.max_ctx, 16), residual_(residual), seed_(o.slots, kNoToken) {}
  DraftInputs inputs() const override { return {.final_residual_f32 = true}; }
  uint32_t default_tokens() const override { return 3; }
  uint32_t max_tokens() const override { return 3; }

 private:
  const std::vector<float> &residual_;
  std::vector<int32_t> seed_;
  void reset_state(DraftSequence seq, uint32_t) override { seed_[seq.slot] = kNoToken; }
  std::vector<Proposal> propose(TargetRows, std::span<const ConfirmedRun> runs,
                                std::span<const DraftRequest> requests, ProposalSampler &sampler) override {
    for (const auto &run : runs) seed_[run.sequence.slot] = (int32_t)residual_.at(run.row0 + run.n - 1);
    std::vector<Proposal> out(requests.size());
    for (uint32_t i = 0; i < requests.size(); i++) {
      const auto &r = requests[i];
      auto &p = out[i];
      const auto seed = seed_[r.sequence.slot];
      if (seed == kNoToken) continue;
      // Two independent block scores, then one chained score from the sampler's previous choice.
      const std::array<int32_t, 2> block{seed, (seed + 1) % 16};
      for (uint32_t k = 0; k < r.max_tokens; k++) {
        const int32_t id = k < block.size() ? block[k] : (p.tokens.back() + 1) % 16;
        const int32_t pick = sampler.pick(i, r.anchor_pos + 1 + k, {{id, 1}});
        if (pick == kNoToken) break;
        p.tokens.push_back(pick);
      }
      p.stop = p.tokens.size() == r.max_tokens ? ProposalStop::budget : ProposalStop::probability;
    }
    return out;
  }
};

class FloorDrafter final : public Drafter {
 public:
  explicit FloorDrafter(const Options &o) : Drafter(o.slots, o.max_ctx, 16) {}
  DraftInputs inputs() const override { return {}; }
  uint32_t default_tokens() const override { return 3; }
  uint32_t max_tokens() const override { return 3; }
  double default_min_p() const override { return 0.55; }

 private:
  void reset_state(DraftSequence, uint32_t) override {}
  std::vector<Proposal> propose(TargetRows, std::span<const ConfirmedRun>, std::span<const DraftRequest> requests,
                                ProposalSampler &sampler) override {
    std::vector<Proposal> out(requests.size());
    for (uint32_t i = 0; i < requests.size(); i++) {
      const auto &r = requests[i];
      auto &p = out[i];
      for (uint32_t k = 0; k < r.max_tokens; k++) {
        const int32_t id = (r.anchor + 1 + (int32_t)k) % (int32_t)vocab();
        const int32_t alt = (id + 1) % (int32_t)vocab();
        const float lead = k == 0 ? 5.0f : 0.08f;
        const int32_t pick = sampler.pick(i, r.anchor_pos + 1 + k, {{id, lead}, {alt, 0.0f}});
        if (pick == kNoToken) break;
        p.tokens.push_back(pick);
      }
      p.stop = p.tokens.size() == r.max_tokens ? ProposalStop::budget : ProposalStop::probability;
    }
    return out;
  }
};

struct CountingTarget final : test::FakeModel {
  CountingTarget(const std::string &graph, const Options &o) : FakeModel(o) {
    if (graph == "tokens") provider = std::make_unique<TokenDrafter>(o);
    if (graph == "hybrid") provider = std::make_unique<HybridDrafter>(o, residual);
    if (graph == "floor") provider = std::make_unique<FloorDrafter>(o);
  }
  std::vector<float> residual;
  std::unique_ptr<Drafter> provider;
  Drafter *drafter() override { return provider.get(); }
  std::vector<std::vector<Candidate>> step(const StepIn *rows, uint32_t n, bool, StepInput) override {
    if (provider && provider->inputs().final_residual_f32) residual.resize(n);
    std::vector<std::vector<Candidate>> out(n);
    for (uint32_t i = 0; i < n; i++) {
      out[i] = {{(rows[i].token + 1) % 16, 1}};
      if (!residual.empty()) residual[i] = (float)((rows[i].token + 2) % 16);
    }
    return out;
  }
};

CountingTarget *target;
std::unique_ptr<Model> open_target(const std::string &graph, const Options &o) {
  auto m = std::make_unique<CountingTarget>(graph, o);
  target = m.get();
  return m;
}

void verify(const std::string &graph) {
  engine_config c{};
  c.model_path = graph.c_str();
  c.max_ctx = 32;
  engine_info info{};
  engine_ctx *e = nullptr;
  EXPECT(open_engine(&c, &info, &e, open_target) == ENGINE_OK, "open: %s", engine_last_error(nullptr));
  EXPECT((info.drafting != 0) == (graph != "none"), "bound provider");
  engine_settings settings{};
  settings.max_tokens = 16;
  const int32_t prompt = 3;
  EXPECT(engine_admit(e, 0, &settings, &prompt, 1) == ENGINE_OK, "admit");
  std::vector<test::DraftToken> emitted;
  for (uint32_t i = 0; i < 9 && emitted.size() < 9; i++) {
    auto tokens = test::run_plan(e, {0}, i == 0 ? 4 : 0);
    emitted.insert(emitted.end(), tokens.begin(), tokens.end());
  }
  EXPECT(emitted.size() == 9, "output length");
  for (uint32_t i = 0; i < emitted.size(); i++)
    EXPECT((emitted[i] == test::DraftToken{0, 1 + i, 4 + (int32_t)i}), "wrong output at %u", i);
  engine_stats stats{};
  EXPECT(engine_read_stats(e, &stats) == ENGINE_OK, "stats");
  EXPECT(stats.layer_accepted_3 == (graph == "none" ? 0u : 2u), "expected both three-proposal windows to match");
  EXPECT((!target->residual.empty()) == (graph == "hybrid"), "unexpected target feature capture");
  engine_close(e);
}
void verify_default_min_p(float override_min_p) {
  engine_config c{};
  c.model_path = "floor";
  c.max_ctx = 32;
  c.draft_min_p = override_min_p;
  engine_ctx *e = nullptr;
  EXPECT(open_engine(&c, nullptr, &e, open_target) == ENGINE_OK, "open floor: %s", engine_last_error(nullptr));
  engine_settings settings{};
  settings.max_tokens = 16;
  const int32_t prompt = 3;
  EXPECT(engine_admit(e, 0, &settings, &prompt, 1) == ENGINE_OK, "admit floor");
  test::run_plan(e, {0}, 4);
  test::run_plan(e, {0}, 0);
  engine_stats stats{};
  EXPECT(engine_read_stats(e, &stats) == ENGINE_OK, "stats floor");
  if (override_min_p == 0.0f) {
    EXPECT(stats.layer_drafts == 1 && stats.layer_stop_p == 1, "default_min_p did not block 0.52 draft");
  } else {
    EXPECT(stats.layer_drafts == 3 && stats.layer_stop_p == 0, "explicit draft_min_p did not override default");
  }
  engine_close(e);
}
}  // namespace

int main() {
  if (auto missing = engine::missing_cpu_features(ENGINE_CPU_FEATURES); !missing.empty())
    return test::skip("CPU lacks " + missing);
  for (const char *graph : {"none", "tokens", "hybrid"}) verify(graph);
  verify_default_min_p(0.0f);
  verify_default_min_p(0.5f);
  std::puts("drafter_interface_test: ok");
}
