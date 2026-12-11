// Level 1 (docs/TESTING.md): the pool the engine's hot pool becomes with ALCHEMIST_PREF_ON, against the one it is
// without it: each index once, the same sums, an exception reaching the caller after the pool has stopped calling f,
// and a destructor that returns. Then the wake cost of a decode step's pattern, which the tests also hold a bound on
// (experiments/alchemist/spin-pool/README.md). The switch is read once per process, so ctest runs this file twice.
// No upstream test copies here: every Pool the existing tests build is unpinned, and only the pinned pool takes the spin.
#include <sched.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "models/qwen4exp/alchemist/pref.h"
#include "tests/test_util.h"
#include "util/alchemist/spin_pool.h"
#include "util/parallel.h"

using namespace engine;

namespace {

using Clock = std::chrono::steady_clock;

constexpr uint32_t kWorkers = 11;  // the engine's hot pool on a 12-core CPU: one thread a core, the caller on core 0

void pause() { asm volatile("pause" ::: "memory"); }

// The first CPU of each physical core this process may run on, as util/parallel.cpp takes them.
std::vector<int> core_cpus() {
  cpu_set_t set;
  CPU_ZERO(&set);
  if (sched_getaffinity(0, sizeof set, &set) != 0) return {};
  std::vector<int> out;
  std::set<std::string> seen;
  for (int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
    if (!CPU_ISSET(cpu, &set)) continue;
    std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/thread_siblings_list");
    std::string siblings;
    if (!std::getline(f, siblings)) return {};
    if (seen.insert(siblings).second) out.push_back(cpu);
  }
  return out;
}

uint64_t square(uint64_t i) { return i * i; }

uint64_t want_sum(uint64_t n) {
  uint64_t want = 0;
  for (uint64_t i = 0; i < n; i++) want += square(i);
  return want;
}

// Runs n indices through the pool, checking that each ran once, and returns the sum they made.
template <class Run>
uint64_t run_once(Run run, uint64_t n, const char *what) {
  std::vector<uint32_t> hits(n, 0);
  std::atomic<uint64_t> sum{0};
  run(n, [&](uint64_t i) {
    hits[i]++;
    sum.fetch_add(square(i), std::memory_order_relaxed);
  });
  for (uint64_t i = 0; i < n; i++)
    EXPECT(hits[i] == 1, "%s: index %llu ran %u times", what, (unsigned long long)i, hits[i]);
  EXPECT(sum.load() == want_sum(n), "%s: sum %llu, want %llu", what, (unsigned long long)sum.load(),
         (unsigned long long)want_sum(n));
  return sum.load();
}

// A few microseconds of work on the thread that runs it, so that the handover is not the whole task.
void busy(uint64_t i) {
  float x = (float)i;
  for (uint32_t k = 0; k < 4096; k++) x = x * 1.0000001f + 1.0f;
  asm volatile("" : "+x"(x));
}

// One thread a task, layers times, with gap_us of idle between the runs: the shape of a decode step's CPU work, which
// comes back once a layer.
template <class P>
void run_layers(P &pool, int layers, int gap_us) {
  for (int layer = 0; layer < layers; layer++) {
    pool.run(kWorkers + 1, busy);
    const Clock::time_point until = Clock::now() + std::chrono::microseconds(gap_us);
    while (Clock::now() < until) pause();
  }
}

// What one run of that pattern costs the pool, the gap taken out: the handover, and the wake of the workers that
// slept through it. The least of rounds rounds: other work on the machine delays a thread now and then, and that
// delay is not what the pool costs when it has the cores.
template <class P>
double run_overhead_us(P &pool, int layers, int gap_us, int rounds, const char *what) {
  std::vector<double> got;
  const uint64_t before = pool.runs_started();
  for (int r = 0; r < rounds; r++) {
    const Clock::time_point t0 = Clock::now();
    run_layers(pool, layers, gap_us);
    const double ran = (double)std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count() / 1000.0;
    got.push_back((ran - (double)layers * gap_us) / layers);
    EXPECT(pool.runs_started() == before + (uint64_t)layers * (r + 1), "%s, after %d rounds: runs_started %llu", what,
           r + 1, (unsigned long long)pool.runs_started());
  }
  std::sort(got.begin(), got.end());
  return got.front();
}

// The wake cost, one pool at a time: a pool left alive while the next one is timed puts its threads on that one's
// cores. The pool with pin as the engine passes it follows the switch; Pool(kWorkers, false) is upstream's, which
// never spins. "window" walks the gaps either side of the spin for the record; ctest checks the two the engine sees.
void measure_gap(int gap, const std::vector<int> &cpus, bool on) {
  double spin_us, sleeping_us, hot_us;
  {
    alchemist::SpinPool spin(kWorkers, cpus);
    spin_us = run_overhead_us(spin, 48, gap, 7, "spin");
  }
  {
    Pool sleeping(kWorkers, false);
    sleeping_us = run_overhead_us(sleeping, 48, gap, 7, "sleep");
  }
  {
    Pool hot(kWorkers, true);
    hot_us = run_overhead_us(hot, 48, gap, 7, "hot");
  }
  std::printf("48 runs over %u threads, %d us apart: spin %.1f us a run, sleep %.1f us, the engine's pool %.1f us "
              "(switch %s)\n",
              kWorkers + 1, gap, spin_us, sleeping_us, hot_us, on ? "on" : "off");
  if (gap > 100) return;
  // A machine with other work on it delays a spinning worker now and then, and the least of a few rounds is what the
  // pool costs when it has the cores: the runs the engine makes are 100 us or less apart.
  EXPECT(spin_us * 1.5 < sleeping_us,
         "with %d us between the runs the spin pool paid %.1f us a run, not 1.5x under the %.1f us of the pool that "
         "sleeps",
         gap, spin_us, sleeping_us);
  if (on) {
    EXPECT(hot_us < spin_us * 1.5, "with the switch on the engine's pool paid %.1f us a run, the spin pool %.1f us, "
                                   "so it is not spinning",
           hot_us, spin_us);
  } else {
    EXPECT(hot_us > spin_us * 1.3, "with the switch off the engine's pool paid %.1f us a run, not 1.3x the %.1f us of "
                                   "the spin pool, so it is spinning",
           hot_us, spin_us);
  }
}

}  // namespace

int main(int argc, char **argv) {
  const std::vector<int> cpus = core_cpus();
  if (cpus.size() <= kWorkers)
    return test::skip("the machine has " + std::to_string(cpus.size()) + " cores, not " + std::to_string(kWorkers + 1));
  const bool on = alchemist_pref_on();

  // The pool the engine builds, and the spin pool itself: the same answer to the same runs. The second unpinned
  // here, so the two do not put 22 threads on 11 cores.
  {
    Pool hot(kWorkers, true);
    alchemist::SpinPool spin(kWorkers, {});
    EXPECT(hot.size() == kWorkers + 1 && spin.size() == kWorkers + 1, "both pools have %u threads", kWorkers + 1);
    for (uint64_t n : {0ull, 1ull, 7ull, 1000ull}) {
      const uint64_t a = run_once([&](uint64_t m, const std::function<void(uint64_t)> &f) { hot.run(m, f); }, n, "hot");
      const uint64_t b = run_once([&](uint64_t m, const std::function<void(uint64_t)> &f) { spin.run(m, f); }, n, "spin");
      EXPECT(a == b, "n %llu: the pools disagree", (unsigned long long)n);
    }
    EXPECT(spin.runs_started() == 4, "the spin pool counted %llu runs of 4", (unsigned long long)spin.runs_started());
  }

  // An exception in one index reaches the caller, and the pool runs the next call.
  {
    alchemist::SpinPool spin(kWorkers, cpus);
    bool threw = false;
    try {
      spin.run(1000, [](uint64_t i) {
        if (i == 7) throw std::runtime_error("index 7");
      });
    } catch (const std::runtime_error &e) {
      threw = std::string(e.what()) == "index 7";
    }
    EXPECT(threw, "the spin pool lost its worker's exception");
    run_once([&](uint64_t n, const std::function<void(uint64_t)> &f) { spin.run(n, f); }, 1000, "spin after a throw");
    threw = false;
    try {
      spin.run(1, [](uint64_t) { throw std::runtime_error("caller"); });
    } catch (const std::runtime_error &e) {
      threw = std::string(e.what()) == "caller";
    }
    EXPECT(threw, "the spin pool lost the caller's exception");
    run_once([&](uint64_t n, const std::function<void(uint64_t)> &f) { spin.run(n, f); }, 1000, "spin after a second throw");
  }

  // A destructor returns with workers spinning, with workers asleep, and with no worker at all.
  {
    for (int kind = 0; kind < 3; kind++) {
      alchemist::SpinPool spin(kWorkers, cpus);
      if (kind) run_once([&](uint64_t n, const std::function<void(uint64_t)> &f) { spin.run(n, f); }, 100, "spin");
      if (kind < 2) std::this_thread::sleep_for(std::chrono::milliseconds(20));  // past the spin: the workers sleep
    }
    alchemist::SpinPool none(0, cpus);
    run_once([&](uint64_t n, const std::function<void(uint64_t)> &f) { none.run(n, f); }, 100, "spin of 0 workers");
    std::atomic<uint32_t> ran{0};
    none.run(10, [&](uint64_t) { ran++; });
    EXPECT(ran.load() == 10, "a pool of no workers ran %u of 10 tasks", ran.load());
  }

  // The wake cost.
  const bool window = argc > 1 && std::string(argv[1]) == "window";
  for (int gap : window ? std::vector<int>{0, 100, 200, 300, 400, 500, 600, 800} : std::vector<int>{0, 100})
    measure_gap(gap, cpus, on);
  std::printf("spin_pool_test: ok\n");
  return 0;
}
