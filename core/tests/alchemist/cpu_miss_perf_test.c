// A 256-token decode on two cards with the switch on and off, each arm in a server of its own (the switch is read
// once, at a process's start), ABBA so that drift lands on both sides. The rounds a plan and the swap time in them
// are the cadence's own; the rate is the whole switch's, which also carries the branch's other changes
// (experiments/alchemist/cpu-swap-vram/README.md). No draft layer: the rounds' count and their place in a step are
// what this measures.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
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
// The pool pages this test maps: a 291-token decode reads 73, and the expert cache keeps the room a server leaves it.
static uint32_t pages_owned = 256;

struct arm {
  double tok_s;
  double swap_ms_plan;
  double rounds_plan;
  double misses_row;
  unsigned long long swap_rounds, plans, swaps;
  unsigned long long tokhash;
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
  const uint32_t last = first + pages_owned < npp ? first + pages_owned : npp;
  for (uint32_t i = first; i < last; i++) c[i - first] = (engine_page_change){slot, i, slot * npp + i, 0, 0};
  submit_pages(e, c, last - first);
  free(c);
}

static engine_status admit(engine_ctx *e, uint32_t slot, const engine_settings *s, const int32_t *p, uint32_t n) {
  engine_status st = engine_admit(e, slot, s, p, n);
  if (st == ENGINE_OK) own_pages(e, slot, 0);
  return st;
}

static int run(engine_ctx *e, uint32_t slot, int32_t *out, uint32_t cap, double *decode_s, uint32_t *dropped) {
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
        if (ev[i].kind == ENGINE_EVENT_TOKEN) {
          last = now_s();
          if (got < cap) {
            if (!got) first = now_s();
            out[got++] = ev[i].token;
          } else if (dropped) {
            (*dropped)++;
          }
        }
        if (ev[i].kind == ENGINE_EVENT_DONE) done = 1;
        if (ev[i].kind == ENGINE_EVENT_STEP) step_done = 1;
      }
    }
  }
  if (decode_s) *decode_s = last > first ? last - first : 0;
  return (int)got;
}

static uint64_t sub(uint64_t a, uint64_t b) { return a > b ? a - b : 0; }

// One server, the switch as the environment has it: a warmup of 64 tokens, then a decode of 256 with its counters and
// its rate. Each admit has its own settings, so the warmup decodes only what it is given.
static int one_arm(const char *path, struct arm *a) {
  engine_config cfg;
  memset(&cfg, 0, sizeof cfg);
  // The server's plan (engine/api/native.py): the pool's pages share their memory with the expert cache, the cache
  // holds 188 experts a layer, KV streams 8192 pages a slot with the rest in host memory (ADR-0008 item 3), and the
  // pool is 8192 pages, 32768 tokens, past the 291 a decode here writes. The engine's own budget sizes a cache the
  // staging cannot then upload once the switch's big-tile buffers are away from it.
  cfg.flags = ENGINE_CONFIG_HUGETLB | ENGINE_CONFIG_SWAPS | ENGINE_CONFIG_SHARE_KV | ENGINE_CONFIG_EXPERTS_SET;
  cfg.experts_per_layer = 188;
  cfg.model_path = path;
  cfg.max_ctx = 262144;  // the context the recorded arms decode in
  cfg.slots = 1;
  cfg.prompt_chunk = 4352;
  cfg.kv_pages = 8192;
  cfg.kv_resident_cells = 8192 * 4;
  engine_info info;
  engine_ctx *e = NULL;
  if (engine_open(&cfg, &info, &e) != ENGINE_OK) {
    fprintf(stderr, "open: %s\n", engine_last_error(NULL));
    return 1;
  }
  npp = info.pages_per_slot;
  kv_free = info.kv_pages - pages_owned;
  engine_settings s;
  memset(&s, 0, sizeof s);
  s.max_tokens = 256;
  const uint32_t np = sizeof prompt / sizeof prompt[0];
  int32_t warm[64];
  CHECK(admit(e, 0, &(engine_settings){.max_tokens = 64}, prompt, np) == ENGINE_OK, "admit");
  CHECK(run(e, 0, warm, 64, NULL, NULL) == 64, "warmup");
  CHECK(engine_release(e, 0) == ENGINE_OK, "release");

  engine_stats before, st;
  CHECK(engine_read_stats(e, &before) == ENGINE_OK, "stats");
  int32_t out[256];
  double dt;
  uint32_t dropped = 0;
  CHECK(admit(e, 0, &s, prompt, np) == ENGINE_OK, "admit");
  const int got = run(e, 0, out, 256, &dt, &dropped);
  CHECK(got == 256, "the decode wrote %d tokens", got);
  CHECK(dropped == 0, "the decode emitted %u tokens past the 256 counted", dropped);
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
  // The tokens the arm emitted, hashed: two arms' sequences are compared, not asserted, since the cadence moves the
  // experts a step computes on and a rounding may part them.
  unsigned long long h = 1469598103934665603ull;
  for (int i = 0; i < got; i++) h = (h ^ (unsigned int)out[i]) * 1099511628211ull;
  a->tokhash = h;
  printf("ARM tok_s=%.3f swap_ms=%.4f rounds_per_plan=%.4f misses_row=%.2f swap_rounds=%llu plans=%llu swaps=%llu "
         "tokhash=%llx\n",
         a->tok_s, a->swap_ms_plan, a->rounds_plan, a->misses_row, (unsigned long long)a->swap_rounds,
         (unsigned long long)a->plans, (unsigned long long)a->swaps, a->tokhash);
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
  a->swap_rounds = a->plans = a->swaps = a->tokhash = 0;
  int seen = 0;
  while (fgets(line, sizeof line, p)) {
    if (!seen && sscanf(line,
                        "ARM tok_s=%lf swap_ms=%lf rounds_per_plan=%lf misses_row=%lf swap_rounds=%llu plans=%llu "
                        "swaps=%llu tokhash=%llx",
                        &a->tok_s, &a->swap_ms_plan, &a->rounds_plan, &a->misses_row, &a->swap_rounds, &a->plans,
                        &a->swaps, &a->tokhash) == 8)
      seen = 1;
    else
      fputs(line, stdout);
  }
  const int status = pclose(p);
  if (WIFEXITED(status) && WEXITSTATUS(status) == 77) return 77;  // the child found no model
  CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0, "the arm with ALCHEMIST_PREF_ON=%d failed", pref);
  CHECK(seen, "the arm with ALCHEMIST_PREF_ON=%d printed no counters", pref);
  printf("ALCHEMIST_PREF_ON=%d: %.2f tokens/s, %.4f ms a plan in swap rounds, %.4f rounds a plan, %.1f misses a row, "
         "%llu rounds and %llu swaps in %llu plans\n",
         pref, a->tok_s, a->swap_ms_plan, a->rounds_plan, a->misses_row, a->swap_rounds, a->swaps, a->plans);
  return 0;
}

// Two arms' figures averaged: the ABBA order puts drift on both sides alike, so the mean is the figure.
static double mean2(double a, double b) { return 0.5 * (a + b); }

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
  if (child_arm(self, argv[1], 1, &on[0]) == 77) return 77;
  if (child_arm(self, argv[1], 0, &off[0]) == 77) return 77;
  if (child_arm(self, argv[1], 0, &off[1]) == 77) return 77;
  if (child_arm(self, argv[1], 1, &on[1]) == 77) return 77;

  const double tok_on = mean2(on[0].tok_s, on[1].tok_s), tok_off = mean2(off[0].tok_s, off[1].tok_s);
  const double swap_on = mean2(on[0].swap_ms_plan, on[1].swap_ms_plan);
  const double swap_off = mean2(off[0].swap_ms_plan, off[1].swap_ms_plan);
  const double rounds_on = mean2(on[0].rounds_plan, on[1].rounds_plan);
  const double rounds_off = mean2(off[0].rounds_plan, off[1].rounds_plan);
  const double miss_on = mean2(on[0].misses_row, on[1].misses_row);
  const double miss_off = mean2(off[0].misses_row, off[1].misses_row);

  CHECK(on[0].swap_rounds > 0 && on[1].swap_rounds > 0 && off[0].swap_rounds > 0 && off[1].swap_rounds > 0,
        "an arm ran no swap rounds, so nothing here is measured");
  CHECK(on[0].swaps > 0 && on[1].swaps > 0 && off[0].swaps > 0 && off[1].swaps > 0, "an arm swapped no expert");

  printf("the fork %.2f tokens/s against upstream's %.2f; swaps %.4f against %.4f rounds a plan; %.4f against %.4f "
         "ms a plan in them; misses a row %.1f against %.1f\n",
         tok_on, tok_off, rounds_on, rounds_off, swap_on, swap_off, miss_on, miss_off);
  // The two sides' token sequences, recorded rather than asserted: the cadence changes the experts a step computes on.
  const int same_tokens = on[0].tokhash == off[0].tokhash && on[1].tokhash == off[0].tokhash &&
                          off[1].tokhash == off[0].tokhash;
  printf("tokens: %s (on %llx %llx, off %llx %llx)\n", same_tokens ? "identical" : "differ",
         (unsigned long long)on[0].tokhash, (unsigned long long)on[1].tokhash, (unsigned long long)off[0].tokhash,
         (unsigned long long)off[1].tokhash);
  // The cadence waits longer between rounds; each round still costs the engine thread, so a plan carries less of it.
  CHECK(rounds_on <= 0.75 * rounds_off, "the fork's rounds a plan, %.4f, against upstream's %.4f", rounds_on,
        rounds_off);
  CHECK(swap_on < swap_off, "the fork's swap time a plan, %.4f ms, against upstream's %.4f", swap_on, swap_off);
  // The deferred rounds cost misses, which is what the next step's CPU work shows: a share of them is the tuning's
  // price.
  CHECK(miss_on <= 2.0 * miss_off, "the fork's misses a row, %.1f, against upstream's %.1f", miss_on, miss_off);
  // Ten per cent, an arm's spread being about eight: the recorded effect is a third.
  CHECK(tok_on >= 1.10 * tok_off, "the fork's rate, %.2f tokens/s, against upstream's %.2f", tok_on, tok_off);
  printf("PASS\n");
  return 0;
}
