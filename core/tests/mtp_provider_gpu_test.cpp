// The bound MTP provider and single-sequence list calls on the same target, weights, prompt window and seed.
#include <filesystem>

#include "models/qwen4exp/model.h"
#include "mtp_provider_case.h"
#include "test_util.h"

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  const std::string path = test::model_path();
  if (path.empty()) return test::skip("model not found under FLASH_MODEL_DIR");
  engine::Options opt;
  const char *dir = std::getenv("FLASH_MTP_DIR");
  opt.draft_dir = dir ? dir : "/models/mtp";
  if (!std::filesystem::exists(opt.draft_dir)) return test::skip("no MTP directory");
  opt.max_ctx = 256;
  opt.slots = 2;
  opt.hugetlb_arena = true;
  opt.prompt_chunk = 0;
  engine::qwen4exp::Model model(path, opt);
  auto *provider = model.drafter();
  EXPECT(provider, "no bound MTP provider");
  auto prepare = [&](const auto &input) {
    model.reset_slot(0);
    model.reset_slot(1);
    model.step(input.data(), (uint32_t)input.size(), true);
    const CommitRun runs[] = {{1, 0, 0, 0}, {2, 0, 1, 4}};
    model.commit_runs(runs, 2);
  };
  engine::test::compare_mtp(model, *provider, prepare, 0, 2);
  engine::test::compare_mtp(model, *provider, prepare, 0.8, 0);
  return 0;
}
