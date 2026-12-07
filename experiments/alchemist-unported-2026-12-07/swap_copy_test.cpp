// Archived experiment: a swap round's copies on one regular list a card, against one immediate submit each.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

#include "models/qwen4exp/alchemist/pref.h"
#include "swap_copy.h"
#include "tests/test_util.h"
#include "ze/library.h"

using namespace engine;

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  const uint32_t cards = (uint32_t)rt.cards().size();
  int failures = 0;

  {
    bool ok = !alchemist_pref_parse(nullptr) && !alchemist_pref_parse("") && !alchemist_pref_parse("0") &&
              alchemist_pref_parse("1") && alchemist_pref_parse("yes");
    ok = ok && alchemist_pref_on() == alchemist_pref_parse(std::getenv("ALCHEMIST_PREF_ON"));
    if (!ok) {
      std::printf("FAIL alchemist_pref_on\n");
      failures++;
    }
  }

  const uint32_t width = 2048, nsmall = 32, nbig = 8;
  const size_t big = 4u << 20;
  std::vector<std::vector<uint8_t>> sm(cards), bg(cards), out(cards);
  std::vector<uint8_t *> dsmall(cards), dbig(cards);
  for (uint32_t c = 0; c < cards; c++) {
    sm[c].resize((size_t)nsmall * width);
    bg[c].resize((size_t)nbig * big);
    out[c].resize((size_t)nsmall * width);
    dsmall[c] = static_cast<uint8_t *>(rt.alloc_device(c, (size_t)nsmall * width));
    dbig[c] = static_cast<uint8_t *>(rt.alloc_device(c, (size_t)nbig * big));
  }
  std::vector<std::unique_ptr<ze::List>> immediate;
  for (uint32_t c = 0; c < cards; c++) immediate.push_back(std::make_unique<ze::List>(rt, c, ze::List::immediate));

  {
    std::mt19937 rng(17);
    for (auto &b : sm[0]) b = (uint8_t)rng();
    alchemist::SwapCopyLists batch(rt, cards);
    for (uint32_t k = 0; k < nsmall; k++)
      batch.card(0).copy(dsmall[0] + (size_t)k * width, sm[0].data() + (size_t)k * width, width);
    batch.flush();
    ze::List rb(rt, 0, ze::List::immediate);
    rb.copy(out[0].data(), dsmall[0], (size_t)nsmall * width);
    rb.synchronize();
    const bool same = std::memcmp(out[0].data(), sm[0].data(), (size_t)nsmall * width) == 0;
    std::printf("swap_copy bytes: %s\n", same ? "same" : "DIFFER");
    if (!same) failures++;
  }

  auto round = [&](int arm) {
    std::unique_ptr<alchemist::SwapCopyLists> batch;
    if (arm != 0) batch = std::make_unique<alchemist::SwapCopyLists>(rt, cards, arm == 2);
    for (uint32_t c = 0; c < cards; c++) {
      ze::List &l = arm == 0 ? *immediate[c] : batch->card(c);
      for (uint32_t k = 0; k < nbig; k++) l.copy(dbig[c] + (size_t)k * big, bg[c].data() + (size_t)k * big, big);
      for (uint32_t k = 0; k < nsmall; k++)
        l.copy(dsmall[c] + (size_t)k * width, sm[c].data() + (size_t)k * width, width);
    }
    if (arm == 0) {
      for (auto &l : immediate) l->synchronize();
    } else {
      batch->flush();
    }
  };

  const uint32_t reps = 20;
  double best[3] = {1e30, 1e30, 1e30};
  round(0);
  round(1);
  round(2);
  for (uint32_t r = 0; r < reps; r++) {
    for (int arm = 0; arm < 3; arm++) {
      auto t0 = std::chrono::steady_clock::now();
      round(arm);
      auto t1 = std::chrono::steady_clock::now();
      best[arm] = std::min(best[arm], std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
  }
  std::printf("swap_copy perf: immediate %.1f us, regular %.1f us, copy engine %.1f us\n", best[0], best[1], best[2]);
  if (!(best[1] < best[0]) && !(best[2] < best[0])) {
    std::printf("FAIL batched copies not faster than immediate\n");
    failures++;
  }

  if (failures) return 1;
  std::printf("swap_copy_test: ok\n");
  return 0;
}
