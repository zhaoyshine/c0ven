#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "tests/test_util.h"
#include "ze/library.h"
#include "ze/ze.h"

using namespace engine;

namespace {

constexpr uint64_t kWaitNs = 60'000'000'000ull;

}  // namespace

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  const uint32_t card = 0;
  const uint32_t parts = 5, launches = 7, rows = 64;
  const size_t words = (size_t)parts * launches * rows;
  auto *out_split = static_cast<uint32_t *>(rt.alloc_device(card, words * 4));
  auto *out_single = static_cast<uint32_t *>(rt.alloc_device(card, words * 4));
  auto *host = static_cast<uint32_t *>(rt.alloc_host(words * 4));
  std::vector<uint32_t> expected(words);
  for (uint32_t k = 0; k < parts * launches; k++)
    for (uint32_t i = 0; i < rows; i++) expected[(size_t)k * rows + i] = i + k;
  const ze_kernel_handle_t kern = lib.get(card, "smoke", "smoke");

  ze::EventPool events(rt, parts);
  ze::List split(rt, card, ze::List::regular, false, false);
  ze::List single(rt, card, ze::List::regular, false, false);
  auto record = [&](ze::List &l, uint32_t *out, bool signal) {
    for (uint32_t p = 0; p < parts; p++) {
      for (uint32_t j = 0; j < launches; j++) {
        const uint32_t bias = p * launches + j;
        l.launch(kern, {out + (size_t)bias * rows, bias}, rows, 1, 1, 1);
      }
      if (p + 1 < parts) {
        if (signal)
          l.signal(events[p]);
        else
          l.split();
      }
    }
    if (signal) l.signal(events[parts - 1]);
    l.close();
  };
  record(split, out_split, false);
  record(single, out_single, true);

  ze::List copy(rt, card, ze::List::immediate);
  int failures = 0;
  auto check = [&](const char *what) {
    copy.copy(host, out_split, words * 4);
    copy.synchronize();
    if (std::memcmp(host, expected.data(), words * 4) != 0) {
      std::printf("FAIL %s: split list differs\n", what);
      failures++;
    }
    copy.copy(host, out_single, words * 4);
    copy.synchronize();
    if (std::memcmp(host, expected.data(), words * 4) != 0) {
      std::printf("FAIL %s: single list differs\n", what);
      failures++;
    }
  };
  auto reset = [&] {
    for (uint32_t p = 0; p < parts; p++) ZE_CHECK(zeEventHostReset(events[p]));
  };

  if (split.nparts() != parts || single.nparts() != 1) {
    std::printf("FAIL nparts: split %u single %u, want %u and 1\n", split.nparts(), single.nparts(), parts);
    failures++;
  }

  for (uint32_t run = 0; run < 2; run++) {
    for (uint32_t p = 0; p < parts; p++) {
      split.execute_part(p);
      split.synchronize_part(p);
    }
    reset();
    single.execute();
    for (uint32_t p = 0; p < parts; p++) {
      ZE_CHECK(zeEventHostSynchronize(events[p], kWaitNs));
      if (p + 1 == parts) single.synchronize();
    }
    check(run == 0 ? "part waits, first run" : "part waits, second run");
  }

  reset();
  single.execute();
  single.synchronize();
  check("whole-list wait");

  auto *out_one = static_cast<uint32_t *>(rt.alloc_device(card, rows * 4));
  ze::EventPool one_event(rt, 1);
  {
    const uint32_t zero = 0;
    ze::List one(rt, card, ze::List::regular, false, false);
    one.launch(kern, {out_one, zero}, rows, 1, 1, 1);
    one.signal(one_event[0]);
    one.close();
    if (one.nparts() != 1) {
      std::printf("FAIL one-part nparts %u, want 1\n", one.nparts());
      failures++;
    }
    ZE_CHECK(zeEventHostReset(one_event[0]));
    one.execute();
    ZE_CHECK(zeEventHostSynchronize(one_event[0], kWaitNs));
    one.synchronize();
    copy.copy(host, out_one, rows * 4);
    copy.synchronize();
    if (std::memcmp(host, expected.data(), rows * 4) != 0) {
      std::printf("FAIL one-part list differs\n");
      failures++;
    }
  }

  rt.free(out_one);
  rt.free(out_split);
  rt.free(out_single);
  rt.free(host);
  if (failures) return 1;
  std::printf("PASS\n");
  return 0;
}
