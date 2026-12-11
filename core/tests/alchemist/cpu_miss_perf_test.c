// A 256-token decode on two cards with the fork's swap cadence and with the upstream's, each in a server of its own
// (the switch is read once, at a process's start). The fork's must take fewer swap rounds a plan, less of the engine
// thread's time in them, and more tokens a second (experiments/alchemist/cpu-swap-vram/README.md). No draft layer: the
// rounds' count and their place in a step are what this measures, and they do not need one.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "engine_api.h"

#define CHECK(cond, ...)                                    \
  do {                                                      \
    if (!(cond)) {                                          \
      fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
      fprintf(stderr, __VA_ARGS__);                         \
      fprintf(stderr, "\n");                                \
      exit(1);                                              \
    }                                                       \
  } while (0)

static const int32_t prompt[] = {
    248045, 846, 198, 814, 20139, 1204, 264, 5010, 2336, 13081, 45776, 13, 17227, 71159, 321, 1724, 26153, 11, 321,
    1910, 948, 1754, 369, 279, 2577, 5576, 13, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271};

static uint32_t npp;
static uint32_t kv_free;

struct arm {
  double tok_s;
  double swap_ms_plan;
  double rounds_plan;
  double misses_row;
  unsigned long long swap_rounds, plans, swaps;
};

static double now_s(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void submit_pages(engine_ctx *e, const engine_page_change *changes, uint32_t n) {
  engine_step_plan plan;
  memset(&plan, 0, sizeof plan);
  plan.npages = n;
  plan.pages = changes;
  plan.kv_free = kv_free;
  CHECK(engine_submit(e, &plan) == ENGINE_OK, "submit pages: %s", engine_last_error(e));
  for (int step_done = 0; !step_done;) {
    CHECK(engine_wait(e, 60000) == ENGINE_OK, "no event within 60 s");
    engine_event ev[16];
    uint32_t got = 0;
    CHECK(engine_poll(e, ev, 16, &got) == ENGINE_OK, "poll");
    for (uint32_t i = 0; i < got; i++) {
      CHECK(ev[i].kind != ENGINE_EVENT_ERROR, "engine error: %s", engine_last_error(e));
      if (ev[i].kind == ENGINE_EVENT_STEP) step_done = 1;
    }
  }
}

static void own_pages(engine_ctx *e, uint32_t slot, uint32_t first) {
  engine_page_change *c = calloc(npp, sizeof *c);
  CHECK(c != NULL, "calloc");
  for (uint32_t i = first; i < npp; i++) c[i - first] = (engine_page_change){slot, i, slot * npp + i, 0, 0};
  submit_pages(e, c, npp - first);
  free(c);
}

static engine_status admit(engine_ctx *e, uint32_t slot, const engine_settings *s, const int32_t *p, uint32_t n) {
  engine_status st = engine_admit(e, slot, s, p, n);
  if (st == ENGINE_OK) own_pages(e, slot, 0);
  return st;
}

static int run(engine_ctx *e, uint32_t slot, int32_t *out, uint32_t cap, double *decode_s) {
  uint32_t got = 0;
  int done = 0;
  double first = 0, last = 0;
  while (!done) {
    engine_step_plan plan;
    memset(&plan, 0, sizeof plan);
    plan.kv_free = kv_free;
    plan.nslots = 1;
    plan.slots[0] = slot;
    CHECK(engine_submit(e, &plan) == ENGINE_OK, "submit");
    for (int step_done = 0; !step_done;) {
      CHECK(engine_wait(e, 60000) == ENGINE_OK, "no event within 60 s");
      engine_event ev[16];
      uint32_t n = 0;
      CHECK(engine_poll(e, ev, 16, &n) == ENGINE_OK, "poll");
      for (uint32_t i = 0; i < n; i++) {
        CHECK(ev[i].kind != ENGINE_EVENT_ERROR, "engine error: %s", engine_last_error(e));
        if (ev[i].kind == ENGINE_EVENT_TOKEN && got < cap) {
          if (!got) first = now_s();
          out[got++] = ev[i].token;
          last = now_s();
        }
        if (ev[i].kind == ENGINE_EVENT_DONE) done = 1;
        if (ev[i].kind == ENGINE_EVENT_STEP) step_done = 1;
      }
    }
  }
  *decode_s = last > first ? last - first : 0;
  return (int)got;
}

static uint64_t sub(uint64_t a, uint64_t b) { return a > b ? a - b : 0; }

// One server, the switch as the environment has it: a decode of 256 tokens after a warmup, its counters and its rate.
static int one_arm(const char *path, struct arm *a) {
  engine_config cfg;
  memset(&cfg, 0, sizeof cfg);
  cfg.flags = ENGINE_CONFIG_HUGETLB | ENGINE_CONFIG_SWAPS;
  cfg.model_path = path;
  cfg.max_ctx = 1024;
  cfg.slots = 1;
  engine_info info;
  engine_ctx *e = NULL;
  if (engine_open(&cfg, &info, &e) != ENGINE_OK) {
    fprintf(stderr, "open: %s\n", engine_last_error(NULL));
    return 1;
  }
  npp = info.pages_per_slot;
  engine_settings s;
  memset(&s, 0, sizeof s);
  s.max_tokens = 256;
  const uint32_t np = sizeof prompt / sizeof prompt[0];
  int32_t warm[128];
  double warm_s;
  CHECK(admit(e, 0, &s, prompt, np) == ENGINE_OK, "admit");
  CHECK(run(e, 0, warm, 128, &warm_s) == 128, "warmup");
  CHECK(engine_release(e, 0) == ENGINE_OK, "release");

  engine_stats before, st;
  CHECK(engine_read_stats(e, &before) == ENGINE_OK, "stats");
  int32_t out[256];
  double dt;
  CHECK(admit(e, 0, &s, prompt, np) == ENGINE_OK, "admit");
  const int got = run(e, 0, out, 256, &dt);
  CHECK(got == 256, "the decode wrote %d tokens", got);
  CHECK(engine_release(e, 0) == ENGINE_OK, "release");
  CHECK(engine_read_stats(e, &st) == ENGINE_OK, "stats");
  engine_close(e);

  const uint64_t plans = sub(st.steps, before.steps) + sub(st.rounds, before.rounds);
  const uint64_t rounds = sub(st.swap_rounds, before.swap_rounds);
  const uint64_t misses = sub(st.step_misses, before.step_misses) + sub(st.round_misses, before.round_misses);
  const uint64_t rows = sub(st.step_rows, before.step_rows) + sub(st.round_rows, before.round_rows);
  const double swap_ms = (double)sub(st.swap_ns, before.swap_ns) / 1e6;
  a->tok_s = dt > 0 ? 255.0 / dt : 0;
  a->swap_ms_plan = plans ? swap_ms / (double)plans : 0;
  a->rounds_plan = plans ? (double)rounds / (double)plans : 0;
  a->misses_row = rows ? (double)misses / (double)rows : 0;
  a->swap_rounds = rounds;
  a->plans = plans;
  a->swaps = sub(st.swaps, before.swaps);
  printf("ARM tok_s=%.3f swap_ms=%.4f rounds_per_plan=%.4f misses_row=%.2f swap_rounds=%llu plans=%llu swaps=%llu\n",
         a->tok_s, a->swap_ms_plan, a->rounds_plan, a->misses_row, (unsigned long long)a->swap_rounds,
         (unsigned long long)a->plans, (unsigned long long)a->swaps);
  return 0;
}

// One arm in a server of its own, its ARM line read back.
static int child_arm(const char *self, const char *path, int pref, struct arm *a) {
  char cmd[4096], line[512];
  snprintf(cmd, sizeof cmd, "'%s' --arm '%s'", self, path);
  char on[2];
  snprintf(on, sizeof on, "%d", pref);
  setenv("ALCHEMIST_PREF_ON", on, 1);
  FILE *p = popen(cmd, "r");
  CHECK(p != NULL, "popen");
  a->tok_s = a->swap_ms_plan = a->rounds_plan = a->misses_row = 0;
  a->swap_rounds = a->plans = a->swaps = 0;
  int seen = 0;
  while (fgets(line, sizeof line, p)) {
    if (!seen && sscanf(line,
                        "ARM tok_s=%lf swap_ms=%lf rounds_per_plan=%lf misses_row=%lf swap_rounds=%llu plans=%llu "
                        "swaps=%llu",
                        &a->tok_s, &a->swap_ms_plan, &a->rounds_plan, &a->misses_row, &a->swap_rounds, &a->plans,
                        &a->swaps) == 7)
      seen = 1;
    else
      fputs(line, stdout);
  }
  CHECK(pclose(p) == 0, "the arm with ALCHEMIST_PREF_ON=%d failed", pref);
  CHECK(seen, "the arm with ALCHEMIST_PREF_ON=%d printed no counters", pref);
  printf("ALCHEMIST_PREF_ON=%d: %.2f tokens/s, %.4f ms a plan in swap rounds, %.4f rounds a plan, %.1f misses a row, "
         "%llu rounds and %llu swaps in %llu plans\n",
         pref, a->tok_s, a->swap_ms_plan, a->rounds_plan, a->misses_row, a->swap_rounds, a->swaps, a->plans);
  return 0;
}

static double median2(double a, double b) { return 0.5 * (a + b); }

int main(int argc, char **argv) {
  const int arm = argc == 3 && strcmp(argv[1], "--arm") == 0;
  if (!arm && argc != 2) {
    fprintf(stderr, "usage: cpu_miss_perf_test <first shard>\n");
    return 1;
  }
  const char *path = argv[arm ? 2 : 1];
  FILE *f = fopen(path, "rb");
  if (!f) {
    printf("SKIP: model not found\n");
    return 77;
  }
  fclose(f);
  if (arm) {  // one server's arm, the switch being this process's environment
    struct arm a;
    return one_arm(path, &a);
  }
  char self[4096];
  const ssize_t n = readlink("/proc/self/exe", self, sizeof self - 1);
  CHECK(n > 0 && (size_t)n < sizeof self, "the test's own path");
  self[n] = '\0';
  setenv("ENGINE_NO_P2P", "1", 1);  // the two A770s have no peer access

  struct arm on[2], off[2];
  child_arm(self, argv[1], 1, &on[0]);
  child_arm(self, argv[1], 0, &off[0]);
  child_arm(self, argv[1], 0, &off[1]);
  child_arm(self, argv[1], 1, &on[1]);

  const double tok_on = median2(on[0].tok_s, on[1].tok_s), tok_off = median2(off[0].tok_s, off[1].tok_s);
  const double swap_on = median2(on[0].swap_ms_plan, on[1].swap_ms_plan);
  const double swap_off = median2(off[0].swap_ms_plan, off[1].swap_ms_plan);
  const double rounds_on = median2(on[0].rounds_plan, on[1].rounds_plan);
  const double rounds_off = median2(off[0].rounds_plan, off[1].rounds_plan);
  const double miss_on = median2(on[0].misses_row, on[1].misses_row);
  const double miss_off = median2(off[0].misses_row, off[1].misses_row);

  CHECK(on[0].swap_rounds > 0 && on[1].swap_rounds > 0 && off[0].swap_rounds > 0 && off[1].swap_rounds > 0,
        "an arm ran no swap rounds, so nothing here is measured");
  CHECK(on[0].swaps > 0 && off[0].swaps > 0, "an arm swapped no expert");

  printf("the fork %.2f tokens/s against upstream's %.2f; swaps %.4f against %.4f rounds a plan; %.4f against %.4f "
         "ms a plan in them; misses a row %.1f against %.1f\n",
         tok_on, tok_off, rounds_on, rounds_off, swap_on, swap_off, miss_on, miss_off);
  // The cadence waits longer between rounds; each round still costs the engine thread, so a plan carries less of it.
  CHECK(rounds_on <= 0.75 * rounds_off, "the fork's rounds a plan, %.4f, against upstream's %.4f", rounds_on,
        rounds_off);
  CHECK(swap_on < swap_off, "the fork's swap time a plan, %.4f ms, against upstream's %.4f", swap_on, swap_off);
  // The deferred rounds cost misses, which is what the next step's CPU work shows: a share of them is the tuning's
  // price, and this is where it is recorded.
  CHECK(miss_on <= 3.0 * miss_off, "the fork's misses a row, %.1f, against upstream's %.1f", miss_on, miss_off);
  CHECK(tok_on >= 1.02 * tok_off, "the fork's rate, %.2f tokens/s, against upstream's %.2f", tok_on, tok_off);
  printf("PASS\n");
  return 0;
}
