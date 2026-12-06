// Submit a decode plan and collect its (slot, position, token) events through the plan's completion.
#pragma once

#include <chrono>
#include <initializer_list>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "engine_api.h"
#include "test_util.h"

namespace test {

using DraftToken = std::tuple<uint32_t, uint32_t, int32_t>;

inline std::vector<DraftToken> run_plan(engine_ctx *e, std::initializer_list<uint32_t> slots,
                                        uint32_t pages_per_slot = 0) {
  engine_step_plan plan{};
  std::vector<engine_page_change> pages;
  for (uint32_t s : slots) {
    plan.slots[plan.nslots++] = s;
    for (uint32_t j = 0; j < pages_per_slot; j++) pages.push_back({s, j, pages_per_slot * s + j, 0, 0});
  }
  plan.npages = (uint32_t)pages.size();
  plan.pages = pages.data();
  EXPECT(engine_submit(e, &plan) == ENGINE_OK, "submit: %s", engine_last_error(e));
  std::vector<DraftToken> tokens;
  const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (std::chrono::steady_clock::now() < until) {
    engine_wait(e, 100);
    engine_event ev[32];
    uint32_t n = 0;
    EXPECT(engine_poll(e, ev, 32, &n) == ENGINE_OK, "poll");
    for (uint32_t i = 0; i < n; i++) {
      const auto &v = ev[i];
      if (v.kind == ENGINE_EVENT_TOKEN) tokens.emplace_back(v.slot, v.value, v.token);
      else if (v.kind == ENGINE_EVENT_STEP) return tokens;
      else EXPECT(v.kind == ENGINE_EVENT_PROMPT, "unexpected event %u: %s", v.kind, engine_last_error(e));
    }
  }
  throw std::runtime_error("plan did not finish");
}

}  // namespace test
