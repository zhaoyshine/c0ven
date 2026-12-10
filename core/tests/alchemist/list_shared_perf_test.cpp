#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#include "tests/test_util.h"
#include "ze/library.h"
#include "ze/ze.h"

using namespace engine;

namespace {

constexpr uint32_t PARTS = 49, LAUNCHES = 28, ROWS = 64, STEPS = 10, REPS = 5, CPU_US = 100;
constexpr uint64_t kWaitNs = 60'000'000'000ull;

using Clock = std::chrono::steady_clock;

double us_between(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::micro>(b - a).count();
}

void cpu_work(uint32_t us) {
  const auto end = Clock::now() + std::chrono::microseconds(us);
  while (Clock::now() < end) {
  }
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

}  // namespace

int main() {
  const uint32_t gpus = test::gpus();
  if (gpus == 0) return test::no_gpu();
  if (gpus < 2) return test::skip("list_shared_perf_test needs two cards");
  ze::Runtime rt(2);
  ze::Library lib(rt);

  const size_t words = (size_t)PARTS * LAUNCHES * ROWS;
  std::vector<uint32_t *> out(2);
  std::vector<std::vector<uint32_t>> expected(2);
  std::vector<ze_kernel_handle_t> kern(2);
  for (uint32_t c = 0; c < 2; c++) {
    out[c] = static_cast<uint32_t *>(rt.alloc_device(c, words * 4));
    expected[c].resize(words);
    for (uint32_t k = 0; k < PARTS * LAUNCHES; k++)
      for (uint32_t i = 0; i < ROWS; i++) expected[c][(size_t)k * ROWS + i] = i + k;
    kern[c] = lib.get(c, "smoke", "smoke");
  }

  std::vector<std::unique_ptr<ze::EventPool>> events;
  for (uint32_t c = 0; c < 2; c++) events.push_back(std::make_unique<ze::EventPool>(rt, PARTS));

  auto make = [&](bool signal) {
    std::vector<std::unique_ptr<ze::List>> lists;
    for (uint32_t c = 0; c < 2; c++) {
      auto l = std::make_unique<ze::List>(rt, c, ze::List::regular, false, false);
      for (uint32_t p = 0; p < PARTS; p++) {
        for (uint32_t j = 0; j < LAUNCHES; j++) {
          const uint32_t bias = p * LAUNCHES + j;
          l->launch(kern[c], {out[c] + (size_t)bias * ROWS, bias}, ROWS, 1, 1, 1);
        }
        if (p + 1 < PARTS) {
          if (signal)
            l->signal((*events[c])[p]);
          else
            l->split();
        }
      }
      if (signal) l->signal((*events[c])[PARTS - 1]);
      l->close();
      lists.push_back(std::move(l));
    }
    return lists;
  };
  auto split = make(false);
  auto single = make(true);
  if (split[0]->nparts() != PARTS || single[0]->nparts() != 1) {
    std::printf("FAIL nparts: split %u single %u, want %u and 1\n", split[0]->nparts(), single[0]->nparts(), PARTS);
    return 1;
  }

  uint32_t split_submits = 0, single_submits = 0;
  auto reset_events = [&] {
    for (uint32_t c = 0; c < 2; c++)
      for (uint32_t p = 0; p < PARTS; p++) ZE_CHECK(zeEventHostReset((*events[c])[p]));
  };
  auto run_split = [&] {
    auto submit_all = [&](uint32_t p) {
      for (uint32_t c = 2; c-- > 0;) {
        split[c]->execute_part(p);
        split_submits++;
      }
    };
    submit_all(0);
    submit_all(1);
    for (uint32_t mi = 0; mi + 1 < PARTS; mi++) {
      split[0]->synchronize_part(mi);
      if (mi + 2 < PARTS) submit_all(mi + 2);
      cpu_work(CPU_US);
    }
    for (uint32_t c = 0; c < 2; c++) split[c]->synchronize_part(PARTS - 1);
  };
  auto run_single = [&] {
    reset_events();
    for (uint32_t c = 2; c-- > 0;) {
      single[c]->execute();
      single_submits++;
    }
    for (uint32_t mi = 0; mi + 1 < PARTS; mi++) {
      ZE_CHECK(zeEventHostSynchronize((*events[0])[mi], kWaitNs));
      cpu_work(CPU_US);
    }
    for (uint32_t c = 0; c < 2; c++) {
      ZE_CHECK(zeEventHostSynchronize((*events[c])[PARTS - 1], kWaitNs));
      single[c]->synchronize();
    }
  };

  auto time_steps = [&](const auto &fn) {
    const auto t0 = Clock::now();
    for (uint32_t s = 0; s < STEPS; s++) fn();
    return us_between(t0, Clock::now()) / STEPS;
  };
  run_split();
  run_single();
  split_submits = 0;
  single_submits = 0;
  std::vector<double> split_us, single_us;
  for (uint32_t r = 0; r < REPS; r++) {
    if (r % 2 == 0) {
      split_us.push_back(time_steps(run_split));
      single_us.push_back(time_steps(run_single));
    } else {
      single_us.push_back(time_steps(run_single));
      split_us.push_back(time_steps(run_split));
    }
  }
  const double split_med = median(split_us), single_med = median(single_us);

  ze::List copy(rt, 0, ze::List::immediate);
  std::vector<uint32_t> host(words);
  int failures = 0;
  for (uint32_t c = 0; c < 2; c++) {
    copy.copy(host.data(), out[c], words * 4);
    copy.synchronize();
    if (std::memcmp(host.data(), expected[c].data(), words * 4) != 0) {
      std::printf("FAIL card %u output\n", c);
      failures++;
    }
  }

  std::printf("split: %.1f us/step, %u submits/step\n", split_med, split_submits / (REPS * STEPS));
  std::printf("single: %.1f us/step, %u submits/step\n", single_med, single_submits / (REPS * STEPS));
  EXPECT(single_submits / (REPS * STEPS) == 2, "the single list submits once a card");
  EXPECT(split_submits / (REPS * STEPS) == 2 * PARTS, "the split list submits every part");
  EXPECT(single_med < 0.99 * split_med, "the single list is faster by at least one percent");
  EXPECT(failures == 0, "%d output failure(s)", failures);
  for (uint32_t c = 0; c < 2; c++) rt.free(out[c]);
  return failures ? 1 : 0;
}
