#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "prof/prof.h"

namespace {

int failures = 0;

void check(bool ok, const char *what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL %s\n", what);
    failures++;
  }
}

bool contains(const std::string &text, const std::string &needle) { return text.find(needle) != std::string::npos; }

}  // namespace

int main() {
  check(!engine::prof::active(), "off by default");
  {
    engine::prof::Scope off(engine::prof::intern("off"), engine::prof::Cat::kControl);
  }

  char path[] = "/tmp/c0ven-prof-test-XXXXXX";
  const int fd = mkstemp(path);
  if (fd < 0) return 77;
  close(fd);

  engine::prof::Config c;
  c.path = path;
  c.level = 3;
  c.gpu = 0;
  c.ring_records = 1024;
  c.flush_ms = 10;
  c.version = "test";
  engine::prof::start(c);
  check(engine::prof::active(), "start turns it on");

  const uint32_t plan = engine::prof::intern("plan.test");
  const uint32_t step = engine::prof::intern("step.test");
  check(plan != 0 && step != 0 && engine::prof::intern("plan.test") == plan, "names are stable");
  {
    engine::prof::ContextGuard ctx(7, 3, 11);
    engine::prof::Scope outer(plan, engine::prof::Cat::kPlan, 5, 9);
    {
      engine::prof::Scope inner(step, engine::prof::Cat::kDecode);
      engine::prof::emit_child(engine::prof::current_span(), step, engine::prof::Cat::kKernel, 1, 2, 0, 0, 7, 3, 11, 0,
                               2);
    }
  }
  {
    std::vector<std::unique_ptr<engine::prof::Scope>> deep;
    for (int i = 0; i < 63; i++)
      deep.push_back(std::make_unique<engine::prof::Scope>(step, engine::prof::Cat::kDecode));
    engine::prof::Scope bottom(step, engine::prof::Cat::kDecode);
    const uint64_t bottom_id = engine::prof::current_span();
    {
      engine::prof::Scope overflow(step, engine::prof::Cat::kDecode);
    }
    check(engine::prof::current_span() == bottom_id, "an overflowed scope keeps the open stack");
    {
      engine::prof::Scope sibling(step, engine::prof::Cat::kDecode);
      check(engine::prof::current_span() == bottom_id, "a span after an overflow keeps its parent");
    }
  }
  auto wave = [step] {
    std::vector<std::thread> threads;
    for (int i = 0; i < 32; i++)
      threads.emplace_back([step] { engine::prof::Scope s(step, engine::prof::Cat::kDecode); });
    for (auto &t : threads) t.join();
  };
  wave();
  engine::prof::flush();
  usleep(20000);
  const size_t states = engine::prof::thread_states();
  wave();
  engine::prof::flush();
  usleep(20000);
  check(engine::prof::thread_states() <= states + 1, "short-lived threads reuse states");
  engine::prof::stop();
  check(!engine::prof::active(), "stop turns it off");

  std::ifstream in(path);
  std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  check(contains(text, "\"schema\":\"c0ven.profile/1\""), "meta line");
  check(contains(text, "\"name\":\"plan.test\""), "outer span");
  check(contains(text, "\"name\":\"step.test\""), "inner span");
  check(contains(text, "\"trace\":7"), "trace id");
  check(contains(text, "\"event\":\"summary\""), "summary line");
  check(contains(text, "\"parent\":0"), "outer has no parent");
  check(contains(text, "\"card\":2"), "a GPU span names its card");
  std::remove(path);

  char rot[] = "/tmp/c0ven-prof-rot-XXXXXX";
  const int rfd = mkstemp(rot);
  if (rfd < 0) return 77;
  close(rfd);
  const std::string rot_path = std::string(rot) + ".jsonl";
  engine::prof::Config rc;
  rc.path = rot_path;
  rc.gpu = 0;
  rc.ring_records = 1 << 16;
  rc.flush_ms = 10;
  rc.max_bytes = 256 * 1024;
  rc.version = "test";
  engine::prof::start(rc);
  for (int i = 0; i < 8000; i++) {
    engine::prof::Scope s(step, engine::prof::Cat::kDecode);
    if ((i + 1) % 500 == 0) usleep(20000);
  }
  engine::prof::stop();
  const std::string part2 = std::string(rot) + "-p2.jsonl";
  std::ifstream rin(part2);
  const std::string rtext((std::istreambuf_iterator<char>(rin)), std::istreambuf_iterator<char>());
  check(contains(rtext, "\"schema\":\"c0ven.profile/1\""), "a later part repeats the meta line");
  check(contains(rtext, "\"event\":\"summary\""), "the summary goes in the last part");
  std::remove(rot_path.c_str());
  std::remove(part2.c_str());
  return failures ? 1 : 0;
}
