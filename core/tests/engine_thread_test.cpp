// Level 1 (docs/TESTING.md): the C ABI's engine thread on a model of the test's own. No card. The model notes which
// thread makes each call and whether two calls overlap, which the model's lists do not allow
// (docs/adr/0077-one-thread-uses-the-cards.md). It skips on a CPU that lacks a feature of the tests' ggml build, as
// open_engine refuses one (cpu_features_test).
#include <fcntl.h>
#include <poll.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "fake_model.h"
#include "api/open_engine.h"
#include "cpu/features.h"
#include "engine_api.h"

#define EXPECT(cond, ...)                                       \
  do {                                                          \
    if (!(cond)) {                                              \
      std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
      std::fprintf(stderr, __VA_ARGS__);                        \
      std::fprintf(stderr, "\n");                               \
      std::exit(1);                                             \
    }                                                           \
  } while (0)

namespace {

using namespace engine;

using test::Call;
using test::FakeModel;

FakeModel *fake = nullptr;
uint64_t next_state_bytes = 16;
uint32_t fake_cards = 1;
uint64_t fake_layout = 0;

std::unique_ptr<Model> open_fake(const std::string &, const Options &opt) {
  auto m = std::make_unique<FakeModel>(opt, fake_cards);
  m->state_bytes = next_state_bytes;
  m->layout = fake_layout;
  fake = m.get();
  return m;
}

// Plans that ended before the wait that counts them asked for them: a poll may return more events than the wait wants.
uint32_t carried_ended = 0, carried_errors = 0;

engine_ctx *open_test_engine(uint32_t slots, uint32_t max_ctx, uint32_t checkpoints) {
  engine_config c{};
  c.model_path = "fake";
  c.slots = slots;
  c.max_ctx = max_ctx;
  c.checkpoints = checkpoints;
  carried_ended = carried_errors = 0;
  engine_ctx *e = nullptr;
  EXPECT(open_engine(&c, nullptr, &e, open_fake) == ENGINE_OK, "open: %s", engine_last_error(nullptr));
  return e;
}

void admit(engine_ctx *e, uint32_t slot, const std::vector<int32_t> &prompt, uint32_t max_tokens) {
  engine_settings s{};
  s.max_tokens = max_tokens;
  EXPECT(engine_admit(e, slot, &s, prompt.data(), (uint32_t)prompt.size()) == ENGINE_OK, "admit %u: %s", slot,
         engine_last_error(e));
  EXPECT(engine_admit_images(e, slot, nullptr, 0) == ENGINE_OK, "admit_images %u: %s", slot, engine_last_error(e));
}

// A plan that decodes `slot` and maps its logical pages [0, map) to pages first, first + 1, ...
void submit(engine_ctx *e, uint32_t slot, uint32_t map = 0, uint32_t first = 0) {
  std::vector<engine_page_change> pages;
  for (uint32_t i = 0; i < map; i++) pages.push_back({slot, i, first + i, 0, 0});
  engine_step_plan p{};
  p.nslots = 1;
  p.slots[0] = slot;
  p.npages = (uint32_t)pages.size();
  p.pages = pages.data();
  EXPECT(engine_submit(e, &p) == ENGINE_OK, "submit: %s", engine_last_error(e));
}

// Waits for n plans to end, counting those an earlier wait read past its n; returns how many of them ended with an
// error.
uint32_t wait_plans(engine_ctx *e, uint32_t n) {
  uint32_t ended = 0, errors = 0;
  const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(30);
  while (ended < n) {
    if (carried_ended) {
      const uint32_t take = std::min(carried_ended, n - ended);
      const uint32_t bad = std::min(carried_errors, take);
      ended += take;
      errors += bad;
      carried_ended -= take;
      carried_errors -= bad;
      continue;
    }
    EXPECT(std::chrono::steady_clock::now() < until, "no plan ended in 30 s");
    engine_wait(e, 100);
    engine_event ev[64];
    uint32_t got = 0;
    EXPECT(engine_poll(e, ev, 64, &got) == ENGINE_OK, "poll");
    for (uint32_t i = 0; i < got; i++) {
      if (ev[i].kind != ENGINE_EVENT_STEP && ev[i].kind != ENGINE_EVENT_ERROR) continue;
      carried_ended++;
      carried_errors += ev[i].kind == ENGINE_EVENT_ERROR;
    }
  }
  return errors;
}

// The index of the first call `what` on slot at or after `from`; -1 when none.
int find_call(const std::vector<Call> &calls, const char *what, uint32_t slot, size_t from = 0) {
  for (size_t i = from; i < calls.size(); i++)
    if (calls[i].what == what && calls[i].slot == slot) return (int)i;
  return -1;
}

// Admit hands the reset to the engine thread, which does it, then the images, before the slot's first step.
void test_reset_before_first_plan() {
  engine_ctx *e = open_test_engine(2, 64, 0);
  const std::thread::id caller = std::this_thread::get_id();
  admit(e, 0, {1, 2, 3}, 2);
  EXPECT(find_call(fake->calls(), "reset", 0) < 0, "admit reset the slot on the caller's thread");
  submit(e, 0, 2);
  EXPECT(wait_plans(e, 1) == 0, "the plan failed: %s", engine_last_error(e));
  const std::vector<Call> calls = fake->calls();
  const int r = find_call(calls, "reset", 0), im = find_call(calls, "images", 0), st = find_call(calls, "step", 0);
  EXPECT(r >= 0 && im > r && st > im, "reset %d, images %d, step %d: not in that order", r, im, st);
  EXPECT(calls[r].thread != caller && calls[r].thread == calls[st].thread, "the reset ran off the engine thread");
  EXPECT(calls[im].thread == calls[st].thread, "the images were set off the engine thread");
  submit(e, 0);
  EXPECT(wait_plans(e, 1) == 0, "the second plan failed");
  EXPECT(find_call(fake->calls(), "reset", 0, (size_t)r + 1) < 0, "the slot was reset twice");
  engine_close(e);
}

// A reset that fails ends the next plan with ENGINE_EVENT_ERROR, which the scheduler takes as the engine's failure.
void test_reset_error_is_an_event() {
  engine_ctx *e = open_test_engine(1, 64, 0);
  fake->fail_reset = true;
  admit(e, 0, {1, 2}, 2);
  submit(e, 0, 1);
  EXPECT(wait_plans(e, 1) == 1, "a failed reset did not end its plan with an error");
  EXPECT(std::string(engine_last_error(e)) == "reset failed", "the error says \"%s\"", engine_last_error(e));
  fake->fail_reset = false;
  EXPECT(engine_release(e, 0) == ENGINE_OK, "release");
  admit(e, 0, {1, 2}, 2);
  submit(e, 0, 1);
  EXPECT(wait_plans(e, 1) == 0, "the plan after a failed reset failed: %s", engine_last_error(e));
  engine_close(e);
}

// Admits while the engine thread runs plans for another slot: no model call overlaps another, and the caller's thread
// makes none.
void test_admits_beside_plans() {
  engine_ctx *e = open_test_engine(2, 4096, 0);
  const std::thread::id caller = std::this_thread::get_id();
  admit(e, 1, {1}, 100000);
  submit(e, 1, 4096 / KV_PAGE_CELLS);
  submit(e, 1);
  const uint32_t rounds = 200;
  for (uint32_t i = 0; i < rounds; i++) {
    admit(e, 0, {1, 2}, 2);
    submit(e, 1);
    EXPECT(wait_plans(e, 1) == 0, "a plan failed: %s", engine_last_error(e));
    EXPECT(engine_release(e, 0) == ENGINE_OK, "release");
  }
  EXPECT(wait_plans(e, 2) == 0, "a plan failed: %s", engine_last_error(e));
  EXPECT(!fake->overlap, "two model calls overlapped");
  uint32_t resets = 0;
  for (const Call &c : fake->calls()) {
    EXPECT(c.thread != caller, "the caller's thread called %s", c.what.c_str());
    resets += c.what == "reset" && c.slot == 0;
  }
  EXPECT(resets > 0 && resets <= rounds, "%u resets of slot 0 in %u admits", resets, rounds);
  engine_close(e);
}

// Restore waits for the engine thread, then does the slot's handed-over work itself before it loads the checkpoint, so
// the reset never overwrites what the checkpoint gave.
void test_restore_sets_up_first() {
  engine_ctx *e = open_test_engine(2, 64, 1);
  const std::thread::id caller = std::this_thread::get_id();
  admit(e, 1, {1, 2, 3, 4, 5}, 1);
  submit(e, 1, 2);
  submit(e, 1);
  submit(e, 1);
  EXPECT(wait_plans(e, 3) == 0, "a plan failed: %s", engine_last_error(e));
  EXPECT(engine_checkpoint(e, 1, 0) == ENGINE_OK, "checkpoint: %s", engine_last_error(e));
  admit(e, 0, {1, 2, 3, 9, 9}, 2);
  fake->clear();
  EXPECT(engine_restore(e, 0, 0) == ENGINE_OK, "restore: %s", engine_last_error(e));
  std::vector<Call> calls = fake->calls();
  const int r = find_call(calls, "reset", 0), ld = find_call(calls, "load", 0);
  EXPECT(r >= 0 && ld > r, "reset %d, load %d: not in that order", r, ld);
  EXPECT(calls[r].thread == caller, "restore left the reset to the engine thread, after the load");
  submit(e, 0, 2, 2);
  EXPECT(wait_plans(e, 1) == 0, "the plan after restore failed: %s", engine_last_error(e));
  EXPECT(find_call(fake->calls(), "reset", 0, (size_t)ld + 1) < 0, "the slot was reset after the restore");
  EXPECT(!fake->overlap, "two model calls overlapped");
  engine_close(e);
}

// A page can change its physical number within its class; both file types need the same context and card layout.
void test_disk_files_check_layout() {
  fake_cards = 3;
  char dir[] = "/tmp/engine-thread-test-XXXXXX";
  EXPECT(mkdtemp(dir) != nullptr, "mkdtemp");
  const std::string pages_file = std::string(dir) + "/pages";
  const std::string ck_file = std::string(dir) + "/checkpoint";

  {
    engine_ctx *e = open_test_engine(1, 64, 1);
    admit(e, 0, {1, 2, 3, 4, 5}, 1);
    submit(e, 0, 2);
    EXPECT(wait_plans(e, 1) == 0, "plan failed: %s", engine_last_error(e));
    EXPECT(engine_checkpoint(e, 0, 0) == ENGINE_OK, "checkpoint: %s", engine_last_error(e));
    const uint32_t src[2] = {0, 1};
    EXPECT(engine_save_pages(e, src, 2, pages_file.c_str()) == ENGINE_OK, "save pages: %s", engine_last_error(e));
    EXPECT(engine_save_checkpoint(e, 0, ck_file.c_str()) == ENGINE_OK, "save ck: %s", engine_last_error(e));
    engine_close(e);
  }
  // The checkpoint file's count, after magic, abi, cards, state bytes and max_ctx (CheckpointFileHead).
  uint32_t ntokens = 0;
  {
    std::FILE *f = std::fopen(ck_file.c_str(), "rb");
    EXPECT(f && std::fseek(f, 28, SEEK_SET) == 0 && std::fread(&ntokens, 4, 1, f) == 1 && ntokens > 0,
           "checkpoint file head");
    if (f) std::fclose(f);
  }
  {
    engine_ctx *e = open_test_engine(1, 64, 1);
    const uint32_t dst[2] = {2, 3};
    EXPECT(engine_load_pages(e, dst, 2, pages_file.c_str()) == ENGINE_OK, "load pages: %s", engine_last_error(e));
    EXPECT(fake->backed == 4, "kv_back saw top 4, got %u", fake->backed);
    EXPECT(fake->page_data[2] == std::vector<uint8_t>(8, 1) && fake->page_data[3] == std::vector<uint8_t>(8, 2),
           "loaded page bytes differ");
    EXPECT(engine_load_checkpoint(e, 0, ck_file.c_str(), ntokens + 1) == ENGINE_BAD_ARGUMENT,
           "checkpoint file of another count");
    EXPECT(engine_load_checkpoint(e, 0, ck_file.c_str(), ntokens) == ENGINE_OK, "load ck: %s", engine_last_error(e));
    engine_close(e);
  }
  {
    engine_ctx *e = open_test_engine(1, 128, 1);
    const uint32_t dst[2] = {2, 3};
    EXPECT(engine_load_pages(e, dst, 2, pages_file.c_str()) == ENGINE_BAD_ARGUMENT, "page file of another context");
    EXPECT(engine_load_checkpoint(e, 0, ck_file.c_str(), ntokens) == ENGINE_BAD_ARGUMENT,
           "checkpoint file of another context");
    engine_close(e);
  }
  {
    fake_layout = 42;
    engine_ctx *e = open_test_engine(1, 64, 1);
    const uint32_t dst[2] = {2, 3};
    EXPECT(engine_load_pages(e, dst, 2, pages_file.c_str()) == ENGINE_BAD_ARGUMENT, "page file of another layout");
    EXPECT(engine_load_checkpoint(e, 0, ck_file.c_str(), ntokens) == ENGINE_BAD_ARGUMENT,
           "checkpoint file of another layout");
    engine_close(e);
  }
  fake_layout = 0;
  fake_cards = 1;
  ::unlink(pages_file.c_str());
  ::unlink(ck_file.c_str());
  ::rmdir(dir);
}

// While engine_save_checkpoint writes unlocked, drop, checkpoint and sleep return ENGINE_BUSY without racing.
void test_checkpoint_busy_blocks_drop_and_sleep() {
  char dir[] = "/tmp/engine-thread-fifo-XXXXXX";
  EXPECT(mkdtemp(dir) != nullptr, "mkdtemp");
  const std::string fifo = std::string(dir) + "/ck.fifo";
  EXPECT(::mkfifo(fifo.c_str(), 0600) == 0, "mkfifo");

  next_state_bytes = 2ull << 20;
  engine_ctx *e = open_test_engine(1, 64, 1);
  next_state_bytes = 16;
  admit(e, 0, {1, 2, 3, 4}, 1);
  submit(e, 0, 1);
  EXPECT(wait_plans(e, 1) == 0, "plan failed: %s", engine_last_error(e));
  EXPECT(engine_checkpoint(e, 0, 0) == ENGINE_OK, "checkpoint: %s", engine_last_error(e));
  EXPECT(engine_release(e, 0) == ENGINE_OK, "release");

  const int rfd = ::open(fifo.c_str(), O_RDONLY | O_NONBLOCK);
  EXPECT(rfd >= 0, "open fifo read");
  engine_status save_status = ENGINE_ERROR;
  std::thread writer([&] { save_status = engine_save_checkpoint(e, 0, fifo.c_str()); });

  bool started = false;
  for (int i = 0; i < 500; i++) {
    struct pollfd pfd{rfd, POLLIN, 0};
    if (::poll(&pfd, 1, 10) > 0 && (pfd.revents & POLLIN)) {
      started = true;
      break;
    }
  }
  EXPECT(started, "writer did not open the fifo");
  EXPECT(engine_drop(e, 0) == ENGINE_BUSY, "drop while saving");
  EXPECT(engine_sleep(e) == ENGINE_BUSY, "sleep while saving");

  std::vector<uint8_t> sink(65536);
  for (;;) {
    struct pollfd pfd{rfd, POLLIN, 0};
    EXPECT(::poll(&pfd, 1, 5000) > 0, "fifo reader timed out");
    const ssize_t k = ::read(rfd, sink.data(), sink.size());
    if (k == 0) break;
    EXPECT(k > 0 || errno == EAGAIN, "fifo read failed");
  }
  writer.join();
  ::close(rfd);
  EXPECT(save_status == ENGINE_OK, "save_checkpoint: %s", engine_last_error(e));
  EXPECT(engine_drop(e, 0) == ENGINE_OK, "drop after save: %s", engine_last_error(e));
  EXPECT(engine_sleep(e) == ENGINE_OK, "sleep after save: %s", engine_last_error(e));
  engine_close(e);
  ::unlink(fifo.c_str());
  ::rmdir(dir);
}

// Exceeding ENGINE_MAX_CARDS fails loudly with the card-limit message, and up to ENGINE_MAX_CARDS cards carry all
// per-card fields across open, sleep and wake.
void test_multi_card_abi() {
  engine_config c{};
  c.model_path = "fake";
  c.slots = 1;
  c.max_ctx = 64;
  c.max_cards = ENGINE_MAX_CARDS + 1;
  engine_ctx *e = nullptr;
  EXPECT(open_engine(&c, nullptr, &e, open_fake) == ENGINE_BAD_ARGUMENT, "over max_cards did not fail");
  const std::string err = engine_last_error(nullptr);
  EXPECT(err.find("vLLM") != std::string::npos && err.find("SGLang") != std::string::npos &&
             err.find("ZE_AFFINITY_MASK") != std::string::npos,
         "unexpected max_cards error: %s", err.c_str());

  c.max_cards = ENGINE_MAX_CARDS;
  fake_cards = ENGINE_MAX_CARDS + 1;
  EXPECT(open_engine(&c, nullptr, &e, open_fake) == ENGINE_ERROR, "model over max_cards did not fail");
  EXPECT(std::string(engine_last_error(nullptr)).find("vLLM") != std::string::npos, "unexpected model error: %s",
         engine_last_error(nullptr));

  fake_cards = ENGINE_MAX_CARDS;
  engine_info info{};
  EXPECT(open_engine(&c, &info, &e, open_fake) == ENGINE_OK, "open 8 cards: %s", engine_last_error(nullptr));
  EXPECT(info.api_version == ENGINE_API_VERSION && info.cards == ENGINE_MAX_CARDS, "info cards=%u", info.cards);
  for (uint32_t i = 0; i < ENGINE_MAX_CARDS; i++) {
    EXPECT(info.device_bytes[i] == (uint64_t)(i + 1) * 1024, "device_bytes[%u]", i);
    EXPECT(info.expert_budget[i] == (uint64_t)(i + 1) * 2048, "expert_budget[%u]", i);
    EXPECT(info.copy_bytes_per_s[i] == (double)(i + 1) * 1e9, "copy_bytes_per_s[%u]", i);
  }
  EXPECT(engine_sleep(e) == ENGINE_OK, "sleep: %s", engine_last_error(e));
  engine_info woke{};
  EXPECT(engine_wake(e, &woke) == ENGINE_OK, "wake: %s", engine_last_error(e));
  for (uint32_t i = 0; i < ENGINE_MAX_CARDS; i++) {
    EXPECT(woke.device_bytes[i] == (uint64_t)(i + 1) * 1024, "wake device_bytes[%u]", i);
    EXPECT(woke.expert_budget[i] == (uint64_t)(i + 1) * 2048, "wake expert_budget[%u]", i);
  }
  engine_close(e);
  fake_cards = 1;
}

}  // namespace

int main() {
  if (const std::string missing = engine::missing_cpu_features(ENGINE_CPU_FEATURES); !missing.empty()) {
    std::printf("SKIP: this CPU lacks %s, which the tests' ggml build uses\n", missing.c_str());
    return 77;
  }
  test_reset_before_first_plan();
  test_reset_error_is_an_event();
  test_admits_beside_plans();
  test_restore_sets_up_first();
  test_disk_files_check_layout();
  test_checkpoint_busy_blocks_drop_and_sleep();
  test_multi_card_abi();
  std::printf("engine_thread_test: ok\n");
  return 0;
}
