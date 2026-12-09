#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "tests/test_util.h"
#include "ze/library.h"
#include "ze/ze.h"

using namespace engine;

namespace {

constexpr uint32_t PARTS = 49;
constexpr uint32_t LAUNCHES = 28;
constexpr uint32_t ROWS = 64;
constexpr uint32_t NCARDS = 2;
constexpr uint32_t V4_GROUP = 7;
constexpr uint32_t WARMUP_STEPS = 3;
constexpr uint32_t BASE_STEPS = 5;
constexpr uint64_t WAIT_NS = 60'000'000'000ull;

uint32_t STEPS = 20;
uint32_t REPS = 5;
uint32_t CPU_US = 100;

using Clock = std::chrono::steady_clock;

struct Step {
  double wall_us = 0;
  double cpu_us = 0;
  double submit_us = 0;
  double wait_us = 0;
  uint32_t submits = 0;
  uint32_t waits = 0;
  std::vector<double> calls;
};

struct Stat {
  double median = 0;
  double lo = 0;
  double hi = 0;
};

double us_between(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::micro>(b - a).count();
}

template <class Fn>
void timed_submit(Step &s, Fn &&fn) {
  const auto t0 = Clock::now();
  fn();
  const double us = us_between(t0, Clock::now());
  s.submits++;
  s.submit_us += us;
  s.calls.push_back(us);
}

template <class Fn>
void timed_wait(Step &s, Fn &&fn) {
  const auto t0 = Clock::now();
  fn();
  s.waits++;
  s.wait_us += us_between(t0, Clock::now());
}

double cpu_work(uint32_t target_us) {
  if (target_us == 0) return 0;
  const auto t0 = Clock::now();
  const auto end = t0 + std::chrono::microseconds(target_us);
  volatile uint64_t x = 0x9e3779b97f4a7c15ull;
  while (Clock::now() < end) {
    for (uint32_t i = 0; i < 256; i++) {
      x ^= x << 13;
      x ^= x >> 7;
      x ^= x << 17;
    }
  }
  return us_between(t0, Clock::now());
}

double percentile(std::vector<double> v, double q) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  const size_t i = (size_t)std::llround(q * (double)(v.size() - 1));
  return v[std::min(i, v.size() - 1)];
}

Stat stat_of(std::vector<double> v) {
  Stat s;
  if (v.empty()) return s;
  std::sort(v.begin(), v.end());
  s.lo = v.front();
  s.hi = v.back();
  const size_t n = v.size();
  s.median = n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
  return s;
}

struct RawCard {
  std::unique_ptr<ze::Queue> queue;
  ze_command_list_handle_t lists[PARTS] = {};

  ~RawCard() {
    if (ze::queue_stuck()) return;
    for (ze_command_list_handle_t l : lists)
      if (l) zeCommandListDestroy(l);
  }
};

struct SubmitWorker {
  ze::List *list = nullptr;
  ze::EventPool *done = nullptr;
  uint32_t card = 0;
  uint32_t epoch = 0;
  uint32_t seen = 0;
  bool quit = false;
  std::mutex mu;
  std::condition_variable cv;
  std::atomic<uint32_t> ready{0};
  Step metrics;
  std::thread thread;

  ~SubmitWorker() { stop(); }

  void begin(uint32_t e) {
    {
      std::lock_guard<std::mutex> lk(mu);
      epoch = e;
    }
    cv.notify_all();
  }

  Step take() {
    std::lock_guard<std::mutex> lk(mu);
    return std::move(metrics);
  }

  void start() {
    thread = std::thread([this] { loop(); });
  }

  void stop() {
    {
      std::lock_guard<std::mutex> lk(mu);
      quit = true;
    }
    cv.notify_all();
    if (thread.joinable()) thread.join();
  }

  void loop() {
    for (;;) {
      uint32_t e = 0;
      {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [this] { return quit || epoch != seen; });
        if (quit) return;
        e = epoch;
      }
      Step s;
      auto submit = [&](uint32_t p) { timed_submit(s, [&] { list->execute_part(p); }); };
      auto sync = [&](uint32_t p) { timed_wait(s, [&] { list->synchronize_part(p); }); };
      submit(0);
      submit(1);
      for (uint32_t mi = 0; mi + 1 < PARTS; mi++) {
        if (mi + 2 < PARTS) submit(mi + 2);
        sync(mi);
        ZE_CHECK(zeEventHostSignal((*done)[card * PARTS + mi]));
      }
      sync(PARTS - 1);
      {
        std::lock_guard<std::mutex> lk(mu);
        seen = e;
        metrics = std::move(s);
      }
      ready.store(e, std::memory_order_release);
      ZE_CHECK(zeEventHostSignal((*done)[card * PARTS + PARTS - 1]));
    }
  }
};

struct Result {
  std::string name;
  uint32_t submits = 0;
  Stat wall, submit_sum, slow, waits, wait_us, cpu, overlap;
  double p50 = 0, p99 = 0, max = 0;
  double base_wall_ms = 0;
  std::vector<double> rep_wall_ms;
};

}

int main(int argc, char **argv) {
  if (argc > 1) STEPS = (uint32_t)std::strtoul(argv[1], nullptr, 10);
  if (argc > 2) CPU_US = (uint32_t)std::strtoul(argv[2], nullptr, 10);
  if (argc > 3) REPS = (uint32_t)std::strtoul(argv[3], nullptr, 10);
  if (STEPS == 0) STEPS = 20;
  if (REPS == 0) REPS = 5;

  const uint32_t gpus = test::gpus();
  if (gpus == 0) return test::no_gpu();
  if (gpus < NCARDS) return test::skip("submit_single_test needs two cards");
  ze::Runtime rt(NCARDS);
  ze::Library lib(rt);

  ze::EventPool ev1(rt, NCARDS * PARTS);
  ze::EventPool ev2(rt, NCARDS * PARTS);
  ze::EventPool ev4(rt, NCARDS * PARTS);

  const size_t words = (size_t)PARTS * LAUNCHES * ROWS;
  std::vector<void *> out(NCARDS);
  std::vector<std::vector<uint32_t>> host(NCARDS), expected(NCARDS);
  std::vector<ze_kernel_handle_t> kernel(NCARDS);
  for (uint32_t c = 0; c < NCARDS; c++) {
    out[c] = rt.alloc_device(c, words * sizeof(uint32_t));
    host[c].resize(words);
    expected[c].resize(words);
    for (uint32_t k = 0; k < PARTS * LAUNCHES; k++)
      for (uint32_t i = 0; i < ROWS; i++) expected[c][(size_t)k * ROWS + i] = i + k;
    kernel[c] = lib.get(c, "smoke", "smoke");
  }

  std::vector<std::unique_ptr<ze::List>> clear(NCARDS);
  for (uint32_t c = 0; c < NCARDS; c++) clear[c] = std::make_unique<ze::List>(rt, c, ze::List::immediate);

  std::vector<std::unique_ptr<ze::List>> split;
  split.reserve(NCARDS);
  for (uint32_t c = 0; c < NCARDS; c++) {
    auto l = std::make_unique<ze::List>(rt, c, ze::List::regular);
    for (uint32_t p = 0; p < PARTS; p++) {
      for (uint32_t j = 0; j < LAUNCHES; j++) {
        const uint32_t bias = p * LAUNCHES + j;
        auto *o = static_cast<uint32_t *>(out[c]) + (size_t)bias * ROWS;
        l->launch(kernel[c], {o, bias}, ROWS, 1, 1, 1);
      }
      if (p + 1 < PARTS) l->split();
    }
    l->close();
    split.push_back(std::move(l));
  }

  std::vector<std::unique_ptr<ze::List>> single(NCARDS);
  for (uint32_t c = 0; c < NCARDS; c++) {
    single[c] = std::make_unique<ze::List>(rt, c, ze::List::regular);
    for (uint32_t p = 0; p < PARTS; p++) {
      for (uint32_t j = 0; j < LAUNCHES; j++) {
        const uint32_t bias = p * LAUNCHES + j;
        auto *o = static_cast<uint32_t *>(out[c]) + (size_t)bias * ROWS;
        single[c]->launch(kernel[c], {o, bias}, ROWS, 1, 1, 1);
      }
      single[c]->signal(ev1[c * PARTS + p]);
    }
    single[c]->close();
  }

  RawCard raw[NCARDS];
  for (uint32_t c = 0; c < NCARDS; c++) {
    raw[c].queue = std::make_unique<ze::Queue>(rt, c);
    for (uint32_t p = 0; p < PARTS; p++) {
      ze_command_list_desc_t ld = {ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC};
      ld.commandQueueGroupOrdinal = raw[c].queue->ordinal();
      ld.flags = ZE_COMMAND_LIST_FLAG_IN_ORDER;
      ZE_CHECK(zeCommandListCreate(rt.context(), rt.cards()[c].device, &ld, &raw[c].lists[p]));
      for (uint32_t j = 0; j < LAUNCHES; j++) {
        const uint32_t bias = p * LAUNCHES + j;
        auto *o = static_cast<uint32_t *>(out[c]) + (size_t)bias * ROWS;
        ZE_CHECK(zeKernelSetArgumentValue(kernel[c], 0, sizeof(o), &o));
        ZE_CHECK(zeKernelSetArgumentValue(kernel[c], 1, sizeof(bias), &bias));
        ZE_CHECK(zeKernelSetGroupSize(kernel[c], 1, 1, 1));
        ze_group_count_t g = {ROWS, 1, 1};
        ZE_CHECK(zeCommandListAppendLaunchKernel(raw[c].lists[p], kernel[c], &g, nullptr, 0, nullptr));
      }
      ZE_CHECK(zeCommandListAppendSignalEvent(raw[c].lists[p], ev4[c * PARTS + p]));
      ZE_CHECK(zeCommandListClose(raw[c].lists[p]));
    }
  }

  const uint32_t zero = 0;
  auto clear_all = [&] {
    for (uint32_t c = 0; c < NCARDS; c++) {
      clear[c]->fill(out[c], &zero, sizeof(zero), words * sizeof(uint32_t));
      clear[c]->synchronize();
    }
  };
  auto verify_all = [&] {
    for (uint32_t c = 0; c < NCARDS; c++) {
      clear[c]->copy(host[c].data(), out[c], words * sizeof(uint32_t));
      clear[c]->synchronize();
      if (std::memcmp(host[c].data(), expected[c].data(), words * sizeof(uint32_t)) != 0) {
        for (size_t i = 0; i < words; i++)
          if (host[c][i] != expected[c][i]) {
            std::fprintf(stderr, "FAIL card %u output[%zu] %u expected %u\n", c, i, host[c][i], expected[c][i]);
            break;
          }
        std::exit(1);
      }
    }
  };

  auto run_split = [&](bool submit_first, uint32_t depth, uint32_t cpu) {
    Step s;
    auto submit_all = [&](uint32_t p) {
      for (uint32_t c = NCARDS; c-- > 0;) timed_submit(s, [&] { split[c]->execute_part(p); });
    };
    auto sync_all = [&](uint32_t p) {
      for (uint32_t c = 0; c < NCARDS; c++) timed_wait(s, [&] { split[c]->synchronize_part(p); });
    };
    const auto t0 = Clock::now();
    if (submit_first) {
      for (uint32_t p = 0; p < depth && p < PARTS; p++) submit_all(p);
      for (uint32_t mi = 0; mi + 1 < PARTS; mi++) {
        if (mi + depth < PARTS) submit_all(mi + depth);
        sync_all(mi);
        s.cpu_us += cpu_work(cpu);
      }
    } else {
      submit_all(0);
      submit_all(1);
      for (uint32_t mi = 0; mi + 1 < PARTS; mi++) {
        sync_all(mi);
        if (mi + 2 < PARTS) submit_all(mi + 2);
        s.cpu_us += cpu_work(cpu);
      }
    }
    sync_all(PARTS - 1);
    s.wall_us = us_between(t0, Clock::now());
    return s;
  };

  auto run_single = [&](uint32_t cpu) {
    Step s;
    const auto t0 = Clock::now();
    for (uint32_t c = 0; c < NCARDS; c++)
      for (uint32_t p = 0; p < PARTS; p++) ZE_CHECK(zeEventHostReset(ev1[c * PARTS + p]));
    for (uint32_t c = NCARDS; c-- > 0;) timed_submit(s, [&] { single[c]->execute(); });
    for (uint32_t mi = 0; mi + 1 < PARTS; mi++) {
      for (uint32_t c = 0; c < NCARDS; c++)
        timed_wait(s, [&] { ZE_CHECK(zeEventHostSynchronize(ev1[c * PARTS + mi], WAIT_NS)); });
      s.cpu_us += cpu_work(cpu);
    }
    for (uint32_t c = 0; c < NCARDS; c++)
      timed_wait(s, [&] { ZE_CHECK(zeEventHostSynchronize(ev1[c * PARTS + PARTS - 1], WAIT_NS)); });
    s.wall_us = us_between(t0, Clock::now());
    return s;
  };

  SubmitWorker workers[NCARDS];
  for (uint32_t c = 0; c < NCARDS; c++) {
    workers[c].list = split[c].get();
    workers[c].done = &ev2;
    workers[c].card = c;
    workers[c].start();
  }
  uint32_t epoch = 0;

  auto run_worker = [&](uint32_t cpu) {
    Step s;
    const auto t0 = Clock::now();
    for (uint32_t c = 0; c < NCARDS; c++)
      for (uint32_t p = 0; p < PARTS; p++) ZE_CHECK(zeEventHostReset(ev2[c * PARTS + p]));
    const uint32_t e = ++epoch;
    for (uint32_t c = 0; c < NCARDS; c++) workers[c].begin(e);
    for (uint32_t mi = 0; mi + 1 < PARTS; mi++) {
      for (uint32_t c = 0; c < NCARDS; c++)
        timed_wait(s, [&] { ZE_CHECK(zeEventHostSynchronize(ev2[c * PARTS + mi], WAIT_NS)); });
      s.cpu_us += cpu_work(cpu);
    }
    for (uint32_t c = 0; c < NCARDS; c++)
      timed_wait(s, [&] { ZE_CHECK(zeEventHostSynchronize(ev2[c * PARTS + PARTS - 1], WAIT_NS)); });
    s.wall_us = us_between(t0, Clock::now());
    for (uint32_t c = 0; c < NCARDS; c++) {
      while (workers[c].ready.load(std::memory_order_acquire) != e) std::this_thread::yield();
      Step w = workers[c].take();
      s.submits += w.submits;
      s.submit_us += w.submit_us;
      s.calls.insert(s.calls.end(), w.calls.begin(), w.calls.end());
      s.waits += w.waits;
      s.wait_us += w.wait_us;
    }
    return s;
  };

  auto run_raw = [&](uint32_t cpu) {
    Step s;
    const auto t0 = Clock::now();
    for (uint32_t c = 0; c < NCARDS; c++)
      for (uint32_t p = 0; p < PARTS; p++) ZE_CHECK(zeEventHostReset(ev4[c * PARTS + p]));
    for (uint32_t c = NCARDS; c-- > 0;) {
      for (uint32_t base = 0; base < PARTS; base += V4_GROUP) {
        const uint32_t n = std::min(V4_GROUP, PARTS - base);
        ze_command_list_handle_t batch[V4_GROUP];
        for (uint32_t i = 0; i < n; i++) batch[i] = raw[c].lists[base + i];
        timed_submit(s, [&] {
          ZE_CHECK(zeCommandQueueExecuteCommandLists(raw[c].queue->handle(), n, batch, nullptr));
        });
      }
    }
    for (uint32_t mi = 0; mi + 1 < PARTS; mi++) {
      for (uint32_t c = 0; c < NCARDS; c++)
        timed_wait(s, [&] { ZE_CHECK(zeEventHostSynchronize(ev4[c * PARTS + mi], WAIT_NS)); });
      s.cpu_us += cpu_work(cpu);
    }
    for (uint32_t c = 0; c < NCARDS; c++)
      timed_wait(s, [&] { ZE_CHECK(zeEventHostSynchronize(ev4[c * PARTS + PARTS - 1], WAIT_NS)); });
    s.wall_us = us_between(t0, Clock::now());
    return s;
  };

  struct Variant {
    std::string name;
    std::function<Step(uint32_t)> run;
  };
  std::vector<Variant> variants = {
      {"V0 submit-then-sync", [&](uint32_t cpu) { return run_split(true, 2, cpu); }},
      {"V0u upstream order", [&](uint32_t cpu) { return run_split(false, 2, cpu); }},
      {"V1 single list", run_single},
      {"V2 submit thread", run_worker},
      {"V3 depth 3", [&](uint32_t cpu) { return run_split(true, 3, cpu); }},
      {"V4 raw 7 lists/call", run_raw},
  };

  auto measure = [&](const Variant &v, uint32_t cpu) {
    clear_all();
    Step s = v.run(cpu);
    verify_all();
    return s;
  };

  std::vector<std::vector<Step>> steps(variants.size());
  std::vector<double> base_wall(variants.size());
  for (size_t i = 0; i < variants.size(); i++)
    for (uint32_t r = 0; r < WARMUP_STEPS; r++) measure(variants[i], CPU_US);
  for (size_t i = 0; i < variants.size(); i++) {
    std::vector<double> w;
    for (uint32_t r = 0; r < BASE_STEPS; r++) w.push_back(measure(variants[i], 0).wall_us);
    base_wall[i] = stat_of(w).median;
  }
  std::vector<std::vector<std::vector<double>>> rep_walls(variants.size());
  for (size_t i = 0; i < variants.size(); i++) rep_walls[i].resize(REPS);
  for (uint32_t rep = 0; rep < REPS; rep++) {
    for (size_t i = 0; i < variants.size(); i++) {
      for (uint32_t r = 0; r < STEPS; r++) {
        Step s = measure(variants[i], CPU_US);
        rep_walls[i][rep].push_back(s.wall_us);
        steps[i].push_back(std::move(s));
      }
    }
  }

  for (uint32_t c = 0; c < NCARDS; c++) workers[c].stop();

  std::vector<Result> results;
  for (size_t i = 0; i < variants.size(); i++) {
    const auto &v = steps[i];
    Result r;
    r.name = variants[i].name;
    r.submits = v.empty() ? 0 : v.front().submits;
    r.base_wall_ms = base_wall[i] / 1000.0;
    std::vector<double> wall, submit_sum, slow, waits, wait_us, cpu, overlap;
    std::vector<double> all_calls;
    for (const Step &s : v) {
      wall.push_back(s.wall_us);
      submit_sum.push_back(s.submit_us);
      slow.push_back((double)std::count_if(s.calls.begin(), s.calls.end(), [](double x) { return x >= 1000.0; }));
      waits.push_back((double)s.waits);
      wait_us.push_back(s.wait_us);
      cpu.push_back(s.cpu_us);
      overlap.push_back(std::max(0.0, s.cpu_us - std::max(0.0, s.wall_us - base_wall[i])));
      all_calls.insert(all_calls.end(), s.calls.begin(), s.calls.end());
    }
    r.wall = stat_of(wall);
    r.submit_sum = stat_of(submit_sum);
    r.slow = stat_of(slow);
    r.waits = stat_of(waits);
    r.wait_us = stat_of(wait_us);
    r.cpu = stat_of(cpu);
    r.overlap = stat_of(overlap);
    if (!all_calls.empty()) {
      r.p50 = percentile(all_calls, 0.50);
      r.p99 = percentile(all_calls, 0.99);
      r.max = *std::max_element(all_calls.begin(), all_calls.end());
    }
    for (uint32_t rep = 0; rep < REPS; rep++) r.rep_wall_ms.push_back(stat_of(rep_walls[i][rep]).median / 1000.0);
    results.push_back(std::move(r));
  }

  std::printf("submit_single_test: %u parts x %u launches/card, %u cards, %u steps x %u reps, cpu %u us/part\n",
              PARTS, LAUNCHES, NCARDS, STEPS, REPS, CPU_US);
  for (const Result &r : results) {
    std::printf("%s\n", r.name.c_str());
    std::printf("  submits %u  wall %8.3f ms [%8.3f..%8.3f]  base %8.3f ms\n", r.submits, r.wall.median / 1000.0,
                r.wall.lo / 1000.0, r.wall.hi / 1000.0, r.base_wall_ms);
    std::printf("  submit sum %8.3f ms  p50 %7.2f us  p99 %8.2f us  max %8.2f us  >1ms %5.1f\n",
                r.submit_sum.median / 1000.0, r.p50, r.p99, r.max, r.slow.median);
    std::printf("  waits %6.1f  wait %8.3f ms  cpu %8.3f ms  overlap %8.3f ms  rep medians", r.waits.median,
                r.wait_us.median / 1000.0, r.cpu.median / 1000.0, r.overlap.median / 1000.0);
    for (double w : r.rep_wall_ms) std::printf(" %.3f", w);
    std::printf(" ms\n");
  }
  return 0;
}
