// Experiment: 48 recorded parts against one list polling a host seq. See README.md.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>

#include <immintrin.h>

#include "tests/test_util.h"
#include "ze/library.h"

using namespace engine;

namespace {

constexpr uint32_t PARTS = 48;
constexpr uint32_t LINKS = 2;
constexpr uint32_t LX = 512;
constexpr uint32_t GX = 1;
constexpr uint32_t BUF_WORDS = 1u << 18;
constexpr uint32_t UNSET = 0xffffffffu;

double us_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}

template <class F>
double best_us(F &&once) {
  double best = 1e30;
  for (uint32_t r = 0; r < 7; r++) best = std::min(best, once());
  return best;
}

}

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  const uint32_t card = 0;
  ze::List up(rt, card, ze::List::immediate);
  int failures = 0;

  auto *dBuf = static_cast<uint32_t *>(rt.alloc_device(card, BUF_WORDS * sizeof(uint32_t)));
  auto *dCounter = static_cast<uint32_t *>(rt.alloc_device(card, sizeof(uint32_t)));
  auto *hSeq = static_cast<uint32_t *>(rt.alloc_host(sizeof(uint32_t)));
  auto *hCounter = static_cast<uint32_t *>(rt.alloc_host(sizeof(uint32_t)));
  const uint32_t words = BUF_WORDS, zero = 0;
  *hCounter = UNSET;

  up.fill(dBuf, &zero, sizeof(zero), BUF_WORDS * sizeof(uint32_t));
  up.fill(dCounter, &zero, sizeof(zero), sizeof(uint32_t));
  up.synchronize();

  const ze_kernel_handle_t kpart = lib.get(card, "split_bench", "part_kernel");
  const ze_kernel_handle_t kseq = lib.get(card, "split_bench", "seq_kernel");

  auto reset_counter = [&]() {
    up.fill(dCounter, &zero, sizeof(zero), sizeof(uint32_t));
    up.synchronize();
  };
  auto read_counter = [&]() {
    up.copy(hCounter, dCounter, sizeof(uint32_t));
    up.synchronize();
    return *hCounter;
  };

  ze::List la(rt, card, ze::List::regular, false, false);
  for (uint32_t p = 0; p < PARTS; p++) {
    la.launch(kpart, {dBuf, dCounter, words, p}, GX, 1, 1, LX);
    if (p + 1 < PARTS) la.split();
  }
  la.close();

  ze::List lb(rt, card, ze::List::regular, false, false);
  for (uint32_t p = 0; p < PARTS; p++) lb.launch(kseq, {dBuf, dCounter, hSeq, words, p}, GX, 1, 1, LX);
  lb.close();

  ze::List lc(rt, card, ze::List::regular, false, false);
  for (uint32_t p = 0; p < PARTS; p++) lc.launch(kpart, {dBuf, dCounter, words, p}, GX, 1, 1, LX);
  lc.close();

  const double record_us = best_us([&]() {
    ze::List l(rt, card, ze::List::regular, false, false);
    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t p = 0; p < PARTS; p++) {
      l.launch(kpart, {dBuf, dCounter, words, p}, GX, 1, 1, LX);
      if (p + 1 < PARTS) l.split();
    }
    l.close();
    return us_since(t0);
  });

  const double a_us = best_us([&]() {
    reset_counter();
    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t p = 0; p < LINKS; p++) la.execute_part(p);
    for (uint32_t p = 0; p < PARTS; p++) {
      la.synchronize_part(p);
      if (p + 2 < PARTS) la.execute_part(p + 2);
    }
    return us_since(t0);
  });
  const uint32_t a_counter = read_counter();

  double b_poll_us = 1e30, b_sync_us = 1e30;
  uint32_t b_seq = UNSET;
  for (uint32_t rep = 0; rep < 7; rep++) {
    reset_counter();
    std::atomic_ref<uint32_t>(*hSeq).store(UNSET, std::memory_order_relaxed);
    auto t0 = std::chrono::steady_clock::now();
    lb.execute();
    uint64_t spins = 0;
    while (std::atomic_ref<uint32_t>(*hSeq).load(std::memory_order_acquire) != PARTS - 1) {
      _mm_pause();
      if ((++spins & 0xffff) == 0 && std::chrono::steady_clock::now() - t0 > std::chrono::seconds(10)) break;
    }
    b_seq = std::atomic_ref<uint32_t>(*hSeq).load(std::memory_order_acquire);
    const double poll = us_since(t0);
    if (b_seq != PARTS - 1) {
      ze::mark_stuck();
      EXPECT(false, "the host seq never reached %u", PARTS - 1);
    }
    lb.synchronize();
    b_poll_us = std::min(b_poll_us, poll);
    b_sync_us = std::min(b_sync_us, us_since(t0));
  }
  const uint32_t b_counter = read_counter();

  const double c_us = best_us([&]() {
    reset_counter();
    auto t0 = std::chrono::steady_clock::now();
    lc.execute();
    lc.synchronize();
    return us_since(t0);
  });
  const uint32_t c_counter = read_counter();

  const uint32_t last = PARTS - 1;
  const bool a_ok = a_counter == last;
  const bool b_ok = b_seq == last && b_counter == last;
  const bool c_ok = c_counter == last;
  std::printf("split removal correctness: A counter=%u %s, B seq=%u counter=%u %s, C counter=%u %s\n", a_counter,
              a_ok ? "last" : "WRONG", b_seq, b_counter, b_ok ? "last" : "WRONG", c_counter, c_ok ? "last" : "WRONG");
  failures += !a_ok + !b_ok + !c_ok;

  auto per_part = [](double us) { return us / PARTS; };
  auto step_ms = [](double us) { return us / PARTS * 49.0 / 1000.0; };
  std::printf("split removal us per 48 parts: A %.2f (%.2f/part), B poll %.2f (%.2f/part), B sync %.2f (%.2f/part), C %.2f (%.2f/part)\n",
              a_us, per_part(a_us), b_poll_us, per_part(b_poll_us), b_sync_us, per_part(b_sync_us), c_us, per_part(c_us));
  std::printf("split removal us: record+split %.2f (%.2f/part), A-C %.2f, A-B poll %.2f, A-B sync %.2f\n", record_us,
              per_part(record_us), a_us - c_us, a_us - b_poll_us, a_us - b_sync_us);
  std::printf("split removal per 49-part step: A %.3f ms, B poll %.3f ms, B sync %.3f ms, C %.3f ms\n", step_ms(a_us),
              step_ms(b_poll_us), step_ms(b_sync_us), step_ms(c_us));

  for (void *p : {(void *)dBuf, (void *)dCounter, (void *)hSeq, (void *)hCounter}) rt.free(p);
  if (failures) return 1;
  std::printf("split_bench_test: ok\n");
  return 0;
}
