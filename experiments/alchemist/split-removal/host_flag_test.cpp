// Experiment: the poll path's handshake on Alchemist. A work-item publishes a seq into host memory, the host polls it
// and writes the answer flag, and a second work-item waits for it with the engine's fence pattern. See README.md.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include <immintrin.h>

#include "tests/test_util.h"
#include "ze/library.h"

using namespace engine;

namespace {

constexpr uint32_t WORDS = 1u << 18;
constexpr uint32_t UNSET = 0xffffffffu;
constexpr uint32_t MAX_POLLS = 1u << 20;

double us_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}

}

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  const uint32_t card = 0;
  int failures = 0;

  auto *dBuf = static_cast<uint32_t *>(rt.alloc_device(card, WORDS * 4));
  auto *dSeen = static_cast<uint32_t *>(rt.alloc_device(card, 8));
  auto *hSeq = static_cast<uint32_t *>(rt.alloc_host(4));
  auto *ans = static_cast<uint32_t *>(rt.alloc_host(4));
  auto *hSeen = static_cast<uint32_t *>(rt.alloc_host(8));
  ze::List up(rt, card, ze::List::immediate);
  const uint32_t words = WORDS, zero = 0;
  up.fill(dBuf, &zero, sizeof(zero), WORDS * 4);
  up.synchronize();

  const ze_kernel_handle_t kpub = lib.get(card, "host_flag", "publish");
  const ze_kernel_handle_t kwait = lib.get(card, "host_flag", "wait_flag");
  const ze_kernel_handle_t kdelay = lib.get(card, "host_flag", "delay");

  const char *names[] = {"release", "release+sfence", "release+flush", "publish only", "publish+delay"};

  for (uint32_t mode = 0; mode < 5; mode++) {
    double best_poll = 1e30, best_total = 1e30;
    uint32_t seen = 0;
    for (uint32_t rep = 0; rep < 5; rep++) {
      const uint32_t step = 10 + rep;
      std::atomic_ref<uint32_t>(*hSeq).store(UNSET, std::memory_order_relaxed);
      std::atomic_ref<uint32_t>(*ans).store(UNSET, std::memory_order_relaxed);
      up.fill(dSeen, &zero, sizeof(zero), 8);
      up.synchronize();

      ze::List l(rt, card, ze::List::regular, false, false);
      l.launch(kpub, {dBuf, words, step, hSeq}, 1, 1, 1, 512);
      if (mode < 3) l.launch(kwait, {ans, step, MAX_POLLS, dSeen, dSeen + 1}, 1, 1, 1, 1);
      if (mode == 4) l.launch(kdelay, {dBuf, words, 65536}, 1, 1, 1, 512);
      l.close();

      auto t0 = std::chrono::steady_clock::now();
      l.execute();
      bool pub = false;
      while (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(10)) {
        if (std::atomic_ref<uint32_t>(*hSeq).load(std::memory_order_acquire) == step) {
          pub = true;
          break;
        }
        _mm_pause();
      }
      const double poll = us_since(t0);
      if (!pub) {
        std::printf("host_flag %-14s rep %u: the host never saw seq %u\n", names[mode], rep, step);
        std::fflush(stdout);
        failures += mode >= 3;
        ze::mark_stuck();
        break;
      }
      if (mode >= 3) {
        l.synchronize();
        seen++;
        best_poll = std::min(best_poll, poll);
        std::printf("host_flag %-14s rep %u: seq after %.2f us\n", names[mode], rep, poll);
        std::fflush(stdout);
        continue;
      }
      // The engine's miss computation stands between the two stores; 1 ms keeps the work-item spinning.
      const auto spin_until = std::chrono::steady_clock::now() + std::chrono::microseconds(1000);
      while (std::chrono::steady_clock::now() < spin_until) _mm_pause();
      std::atomic_ref<uint32_t>(*ans).store(step, std::memory_order_release);
      if (mode == 1) _mm_sfence();
      if (mode == 2) ze::flush_cpu_writes(ans, 4);
      l.synchronize();
      const double total = us_since(t0);
      up.copy(hSeen, dSeen, 8);
      up.synchronize();
      const bool ok = hSeen[0] != 0;
      std::printf("host_flag %-14s rep %u: seq after %.2f us, answer %s after %u polls, %.2f us\n", names[mode], rep,
                  poll, ok ? "seen" : "MISSED", hSeen[1], total);
      std::fflush(stdout);
      if (!ok) break;
      seen++;
      best_poll = std::min(best_poll, poll);
      best_total = std::min(best_total, total);
    }
    if (seen) {
      if (mode < 3)
        std::printf("host_flag %-14s %u/5: poll %.2f us, total %.2f us\n", names[mode], seen, best_poll, best_total);
      else
        std::printf("host_flag %-14s %u/5: poll %.2f us\n", names[mode], seen, best_poll);
    }
  }

  // One list, the publisher's completion as a host-visible event and the answer as another the host signals: the split
  // path's notification without closing a command list a part.
  {
    ze::EventPool evs(rt, 2);
    auto *dMark = static_cast<uint32_t *>(rt.alloc_device(card, 4));
    const ze_kernel_handle_t kmark = lib.get(card, "host_flag", "mark");
    double best_wait = 1e30, best_total = 1e30;
    uint32_t ok_runs = 0;
    for (uint32_t rep = 0; rep < 5; rep++) {
      const uint32_t step = 10 + rep;
      std::atomic_ref<uint32_t>(*hSeq).store(UNSET, std::memory_order_relaxed);
      up.fill(dMark, &zero, sizeof(zero), 4);
      up.synchronize();
      ZE_CHECK(zeEventHostReset(evs[0]));
      ZE_CHECK(zeEventHostReset(evs[1]));

      ze::List l(rt, card, ze::List::regular, false, false);
      l.launch(kpub, {dBuf, words, step, hSeq}, 1, 1, 1, 512, 1, 1, evs[0]);
      l.wait({evs[1]});
      l.launch(kmark, {dMark}, 1, 1, 1, 1);
      l.close();

      auto t0 = std::chrono::steady_clock::now();
      l.execute();
      const ze_result_t wr = zeEventHostSynchronize(evs[0], 10ull * 1000 * 1000 * 1000);
      const double wait = us_since(t0);
      if (wr != ZE_RESULT_SUCCESS) {
        std::printf("host_flag events         rep %u: no publisher event (%d)\n", rep, (int)wr);
        std::fflush(stdout);
        failures++;
        ze::mark_stuck();
        break;
      }
      const auto spin_until = std::chrono::steady_clock::now() + std::chrono::microseconds(1000);
      while (std::chrono::steady_clock::now() < spin_until) _mm_pause();
      ZE_CHECK(zeEventHostSignal(evs[1]));
      l.synchronize();
      const double total = us_since(t0);
      up.copy(hSeen, dMark, 4);
      up.synchronize();
      const bool ok = hSeen[0] == 1;
      std::printf("host_flag events         rep %u: publisher event after %.2f us, after the answer %s, %.2f us\n", rep,
                  wait, ok ? "ran" : "MISSED", total);
      std::fflush(stdout);
      if (!ok) {
        failures++;
        break;
      }
      ok_runs++;
      best_wait = std::min(best_wait, wait);
      best_total = std::min(best_total, total);
    }
    if (ok_runs) std::printf("host_flag events         %u/5: wait %.2f us, total %.2f us\n", ok_runs, best_wait,
                             best_total);
    rt.free(dMark);
  }

  // The 48-part sequence of the split bench as one list: each part signals its event and the next waits for the host's
  // answer. See split_bench_test's split figure for the same work.
  {
    constexpr uint32_t PARTS = 48;
    ze::EventPool evs(rt, 2 * PARTS);
    double best = 1e30;
    uint32_t ok_runs = 0;
    for (uint32_t rep = 0; rep < 5; rep++) {
      for (uint32_t p = 0; p < 2 * PARTS; p++) ZE_CHECK(zeEventHostReset(evs[p]));
      ze::List l(rt, card, ze::List::regular, false, false);
      for (uint32_t p = 0; p < PARTS; p++) {
        l.launch(kdelay, {dBuf, words, 256}, 1, 1, 1, 512, 1, 1, evs[p]);
        l.wait({evs[PARTS + p]});
      }
      l.close();
      auto t0 = std::chrono::steady_clock::now();
      l.execute();
      bool ok = true;
      for (uint32_t p = 0; p < PARTS && ok; p++) {
        ok = zeEventHostSynchronize(evs[p], 10ull * 1000 * 1000 * 1000) == ZE_RESULT_SUCCESS;
        if (ok) ZE_CHECK(zeEventHostSignal(evs[PARTS + p]));
      }
      if (!ok) {
        std::printf("host_flag parts          rep %u: no event\n", rep);
        std::fflush(stdout);
        failures++;
        ze::mark_stuck();
        break;
      }
      l.synchronize();
      const double total = us_since(t0);
      ok_runs++;
      best = std::min(best, total);
    }
    if (ok_runs) std::printf("host_flag 48 parts one list, events: %u/5, %.2f us\n", ok_runs, best);
  }

  for (void *p : {(void *)dBuf, (void *)dSeen, (void *)hSeq, (void *)ans, (void *)hSeen}) rt.free(p);
  if (failures) {
    std::printf("host_flag_test: %d failures\n", failures);
    return 1;
  }
  std::printf("host_flag_test: ok\n");
  return 0;
}
