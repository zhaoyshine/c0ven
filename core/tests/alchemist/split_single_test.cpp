#include <stdexcept>
#include <string>
#include <vector>

#include "models/qwen4exp/alchemist/pref.h"
#include "models/qwen4exp/alchemist/split_single.h"
#include "tests/test_util.h"

using namespace engine::alchemist;

namespace {

struct Harness {
  uint32_t ncards = 2;
  size_t nmiss = 3, nparts = 4;
  std::vector<int> order;
  std::vector<std::vector<int>> execs;
  std::vector<std::vector<int>> syncs;
  std::vector<int> miss_signals;
  int ngram_signals = 0;
  bool stuck = false;
  bool throw_reset = false;
  uint32_t throw_reset_c = 0;
  bool throw_exec = false;
  uint32_t throw_exec_c = 0;
  bool throw_sync = false;
  uint32_t throw_sync_c = 0, throw_sync_part = 0;
  bool throw_ngram = false;
  bool throw_miss = false;
  size_t throw_miss_i = 0;
  bool fail_cleanup_signal = false;
  bool throw_cleanup_sync = false;
  bool sync_timeout_sticks = false;

  Harness(uint32_t cards = 2, size_t misses = 3)
      : ncards(cards), nmiss(misses), nparts(misses + 1), execs(cards), syncs(cards), miss_signals(misses, 0) {}

  void run() {
    run_split_single(
        ncards, nmiss, nparts,
        [&](uint32_t c) {
          if (throw_reset && c == throw_reset_c) throw std::runtime_error("injected reset failure");
          order.push_back(static_cast<int>(c));
        },
        [&](uint32_t c) {
          if (throw_exec && c == throw_exec_c) throw std::runtime_error("injected execute failure");
          order.push_back(100 + static_cast<int>(c));
          execs[c].push_back(0);
        },
        [&](uint32_t c, uint32_t part) {
          syncs[c].push_back(static_cast<int>(part));
          if (throw_sync && c == throw_sync_c && part == throw_sync_part) {
            if (sync_timeout_sticks) stuck = true;
            throw std::runtime_error("injected sync failure");
          }
          if (throw_cleanup_sync && stuck == false && part > 0) {
            throw std::runtime_error("cleanup sync failure");
          }
        },
        [&]() {
          if (throw_ngram) throw std::runtime_error("injected ngram failure");
          ngram_signals++;
        },
        [&]() noexcept {
          if (fail_cleanup_signal) return false;
          ngram_signals++;
          return true;
        },
        [&](size_t mi) {
          if (throw_miss && mi == throw_miss_i) throw std::runtime_error("injected miss compute failure");
        },
        [&](size_t mi) { miss_signals[mi]++; },
        [&](size_t mi) noexcept {
          if (fail_cleanup_signal) return false;
          miss_signals[mi]++;
          return true;
        },
        [&]() noexcept { return stuck; }, [&]() noexcept { stuck = true; });
  }
};

template <class Fn>
std::string catch_what(Fn &&fn) {
  try {
    fn();
  } catch (const std::exception &e) {
    return e.what();
  }
  return "";
}

}  // namespace

int main() {
  EXPECT(!engine::alchemist_pref_default_on_parse("0"), "0 turns the default-on path off");
  EXPECT(engine::alchemist_pref_default_on_parse(nullptr), "an unset switch leaves the default-on path on");
  EXPECT(engine::alchemist_pref_default_on_parse(""), "an empty switch leaves the default-on path on");
  EXPECT(engine::alchemist_pref_default_on_parse("1"), "1 leaves the default-on path on");
  EXPECT(engine::alchemist_pref_default_on() ==
             engine::alchemist_pref_default_on_parse(std::getenv("ALCHEMIST_PREF_ON")),
         "the cached switch matches the environment");

  {
    Harness h(2, 3);
    h.run();
    EXPECT(!h.stuck, "normal run leaves stuck false");
    EXPECT(h.ngram_signals == 1, "ngram signaled once");
    for (int s : h.miss_signals) EXPECT(s == 1, "each miss event signaled once");
    EXPECT((h.order == std::vector<int>{0, 1, 101, 100}), "every card resets before either submits, card 1 first");
    EXPECT((h.execs[0] == std::vector<int>{0}) && (h.execs[1] == std::vector<int>{0}),
           "each card submits the whole list once");
    EXPECT((h.syncs[0] == std::vector<int>{0, 1, 2, 3}), "card 0 waits every part event");
    EXPECT((h.syncs[1] == std::vector<int>{3}), "card 1 waits the last part event");
  }

  {
    Harness h(2, 0);
    h.run();
    EXPECT(!h.stuck, "a step with no miss leaves stuck false");
    EXPECT(h.ngram_signals == 1, "ngram signaled once");
    EXPECT((h.execs[0] == std::vector<int>{0}) && (h.execs[1] == std::vector<int>{0}), "both cards submit once");
    EXPECT((h.syncs[0] == std::vector<int>{0}) && (h.syncs[1] == std::vector<int>{0}), "both cards wait the only part");
  }

  {
    Harness h(2, 1);
    h.run();
    EXPECT(!h.stuck, "a step with one miss leaves stuck false");
    EXPECT(h.miss_signals[0] == 1, "the miss event signaled once");
    EXPECT((h.syncs[0] == std::vector<int>{0, 1}) && (h.syncs[1] == std::vector<int>{1}),
           "card 0 waits both parts, card 1 the last");
  }

  {
    Harness h(2, 3);
    h.nparts = 5;
    EXPECT(catch_what([&] { h.run(); }) == "a single-submission step has one part before each miss and one past the last",
           "a part count other than misses + 1 throws");
    EXPECT(h.order.empty(), "a wrong part count submits nothing");
    EXPECT(!h.stuck, "a wrong part count leaves stuck false");
  }

  {
    Harness h(2, 3);
    h.throw_ngram = true;
    EXPECT(catch_what([&] { h.run(); }) == "injected ngram failure", "ngram failure propagated");
    EXPECT(!h.stuck, "cleanup after the one submission keeps stuck false");
    EXPECT(h.ngram_signals == 1, "cleanup signals ngram event");
    for (int s : h.miss_signals) EXPECT(s == 1, "cleanup signals every miss event");
    EXPECT((h.syncs[0] == std::vector<int>{3}) && (h.syncs[1] == std::vector<int>{3}),
           "both cards wait the last part event");
  }

  {
    Harness h(2, 3);
    h.throw_miss = true;
    h.throw_miss_i = 0;
    EXPECT(catch_what([&] { h.run(); }) == "injected miss compute failure", "miss failure propagated");
    EXPECT(!h.stuck, "miss failure cleanup keeps stuck false");
    EXPECT(h.ngram_signals == 1, "ngram signaled once");
    for (int s : h.miss_signals) EXPECT(s == 1, "cleanup signals every miss event");
    EXPECT((h.syncs[0] == std::vector<int>{0, 3}) && (h.syncs[1] == std::vector<int>{3}),
           "card 0 waited part 0 before the failure, both drain the last part");
  }

  {
    Harness h(2, 3);
    h.throw_reset = true;
    h.throw_reset_c = 1;
    EXPECT(catch_what([&] { h.run(); }) == "injected reset failure", "reset failure propagated");
    EXPECT(!h.stuck, "no submission after a reset failure leaves stuck false");
    EXPECT((h.execs[0].empty() && h.execs[1].empty()), "no card submits");
    EXPECT((h.syncs[0].empty() && h.syncs[1].empty()), "nothing drained");
  }

  {
    Harness h(2, 3);
    h.throw_exec = true;
    h.throw_exec_c = 1;
    EXPECT(catch_what([&] { h.run(); }) == "injected execute failure", "execute failure propagated");
    EXPECT(!h.stuck, "nothing submitted leaves stuck false");
    EXPECT(h.miss_signals[0] == 0 && h.miss_signals[1] == 0, "no misses signaled");
    EXPECT(h.syncs[0].empty() && h.syncs[1].empty(), "nothing drained");
  }

  {
    Harness h(2, 3);
    h.throw_exec = true;
    h.throw_exec_c = 0;
    EXPECT(catch_what([&] { h.run(); }) == "injected execute failure", "asymmetric execute failure propagated");
    EXPECT(h.stuck, "asymmetric submission marks queue stuck instead of draining");
    EXPECT(h.miss_signals[0] == 0 && h.miss_signals[1] == 0, "no extra signals when stuck");
    EXPECT(h.syncs[1].empty(), "card 1 not drained when submission is asymmetric");
  }

  {
    Harness h(2, 2);
    h.throw_sync = true;
    h.throw_sync_c = 0;
    h.throw_sync_part = 0;
    h.sync_timeout_sticks = true;
    EXPECT(catch_what([&] { h.run(); }) == "injected sync failure", "sync failure propagated");
    EXPECT(h.stuck, "timeout keeps stuck true");
    EXPECT(h.miss_signals[0] == 0, "no cleanup signals when already stuck");
    EXPECT(h.syncs[1].empty(), "no cleanup sync when already stuck");
  }

  {
    Harness h(2, 2);
    h.throw_miss = true;
    h.throw_miss_i = 0;
    h.fail_cleanup_signal = true;
    EXPECT(catch_what([&] { h.run(); }) == "injected miss compute failure", "miss failure propagated");
    EXPECT(h.stuck, "a failed cleanup signal marks queue stuck");
    EXPECT(h.syncs[1].empty(), "no drain after a failed cleanup signal");
  }

  {
    Harness h(2, 2);
    h.throw_ngram = true;
    h.throw_cleanup_sync = true;
    EXPECT(catch_what([&] { h.run(); }) == "injected ngram failure", "original error wins over cleanup sync error");
    EXPECT(h.stuck, "failed cleanup drain marks queue stuck");
  }
  return 0;
}
