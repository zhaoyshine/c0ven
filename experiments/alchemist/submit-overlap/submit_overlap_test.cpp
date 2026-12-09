// Experiment: submitting the next part before waiting for the previous one. See README.md.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "tests/test_util.h"
#include "ze/ze.h"

using namespace engine;

namespace {

uint32_t LAUNCHES = 2400;
constexpr uint32_t PARTS = 4;
constexpr uint32_t ROWS = 64;
constexpr uint32_t REPS = 9;

double us_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}

struct Run {
  double us = 0;
  double submit_us = 0;
  uint32_t slow = 0;
};

}  // namespace

int main(int argc, char **argv) {
  if (argc > 1) LAUNCHES = static_cast<uint32_t>(std::strtoul(argv[1], nullptr, 10));
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  const uint32_t card = 0;
  const auto &c = rt.cards()[card];
  ze::Module mod(rt, card, ENGINE_KERNEL_DIR "/" + c.ip() + "/smoke.bin");
  const ze_kernel_handle_t k = mod.kernel("smoke");
  auto *out = static_cast<uint32_t *>(rt.alloc_host(ROWS * sizeof(uint32_t)));

  ze::List L(rt, card, ze::List::regular);
  for (uint32_t p = 0; p < PARTS; p++) {
    for (uint32_t i = 0; i < LAUNCHES; i++) L.launch(k, {out, p}, ROWS, 1, 1, 64, 1, 1, nullptr);
    if (p + 1 < PARTS) L.split();
  }
  L.close();
  auto order = [&](bool submit_first) {
    Run r;
    const auto t0 = std::chrono::steady_clock::now();
    auto part = [&](uint32_t p) {
      const auto s0 = std::chrono::steady_clock::now();
      L.execute_part(p);
      const double us = us_since(s0);
      r.submit_us += us;
      r.slow += us > 1000.0;
    };
    part(0);
    part(1);
    for (uint32_t mi = 0; mi + 2 < PARTS; mi++) {
      if (submit_first) {
        part(mi + 2);
        L.synchronize_part(mi);
      } else {
        L.synchronize_part(mi);
        part(mi + 2);
      }
    }
    L.synchronize_part(PARTS - 2);
    L.synchronize_part(PARTS - 1);
    r.us = us_since(t0);
    return r;
  };
  Run a, b;
  for (uint32_t rep = 0; rep < REPS; rep++) {
    const Run x = order(false), y = order(true);
    if (a.us == 0 || x.us < a.us) a = x;
    if (b.us == 0 || y.us < b.us) b = y;
  }
  std::printf("%u parts x %u launches, one list resubmitted\n", PARTS, LAUNCHES);
  std::printf("  sync then submit : %8.1f us, submit %7.1f us, %u submits over 1 ms\n", a.us, a.submit_us, a.slow);
  std::printf("  submit then sync : %8.1f us, submit %7.1f us, %u submits over 1 ms\n", b.us, b.submit_us, b.slow);
  std::printf("  ratio            : %.3fx\n", a.us / b.us);
  rt.free(out);
  return 0;
}
