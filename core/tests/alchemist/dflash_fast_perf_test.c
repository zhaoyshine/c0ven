/* The DFlash 2 draft path end to end with ALCHEMIST_PREF_ON on and off, one server an arm (the switch is read once, at
 * a process's start): a 256-token greedy decode's draft pass, its rate, and the tokens it gave.
 *
 * The tokens are recorded, not asserted across the arms: the fork's BF16 products already round differently from the
 * upstream ones (experiments/alchemist/hc-down-scalar/README.md), so an arm's text cannot be the other's. What this
 * asserts is that the fork reproduces its own tokens, that its draft pass is the shorter one, and that its rate is
 * the higher; the draft layer's attention keeps its contract in core/tests/alchemist/df_attn_hpg_test.cpp, which
 * compares it with the upstream kernel value by value. experiments/alchemist/df-skip/ gives the round's own figures. */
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

enum { kTokens = 256 };
static uint32_t npp;
static uint32_t kv_free;
// The pool pages this test maps: a 291-token decode reads 73, and the expert cache keeps the room a server leaves it.
static uint32_t pages_owned = 256;

struct arm {
  double tok_s;
  double draft_us;   // the drafter's pass a plan: its context and its block layers
  double round_us;
  unsigned long long drafts, accepted, rounds, passes;
  unsigned long long tokhash;
};

static double now_s(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t sub(uint64_t a, uint64_t b) { return a > b ? a - b : 0; }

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

static void own_pages(engine_ctx *e, uint32_t slot) {
  engine_page_change *c = calloc(pages_owned, sizeof *c);
  CHECK(c != NULL, "calloc");
  const uint32_t last = pages_owned < npp ? pages_owned : npp;
  for (uint32_t i = 0; i < last; i++) c[i] = (engine_page_change){slot, i, slot * npp + i, 0, 0};
  submit_pages(e, c, last);
  free(c);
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

// One server, the switch as the environment has it: a prompt read and a warmup of 32 tokens on another slot, then the
// decode this measures.
static int one_arm(const char *path, const char *drafter, struct arm *a) {
  engine_config cfg;
  memset(&cfg, 0, sizeof cfg);
  // ADR-0016's deterministic switches, which the tokens need (ADR-0029): no adaptive swaps, and so no share of the
  // pool with the expert cache, which is 188 experts a layer. KV streams 8192 pages a slot, the rest in host memory
  // (ADR-0008 item 3).
  cfg.flags = ENGINE_CONFIG_HUGETLB | ENGINE_CONFIG_EXPERTS_SET;
  cfg.experts_per_layer = 188;
  cfg.model_path = path;
  cfg.max_ctx = 262144;
  cfg.slots = 1;
  cfg.prompt_chunk = 4352;
  cfg.kv_pages = 8192;
  cfg.kv_resident_cells = 8192 * 4;
  cfg.mtp_dir = drafter;
  engine_info info;
  engine_ctx *e = NULL;
  if (engine_open(&cfg, &info, &e) != ENGINE_OK) {
    fprintf(stderr, "open: %s\n", engine_last_error(NULL));
    return 1;
  }
  CHECK(info.drafting == 1, "drafting not on, so there is no draft pass to time");
  npp = info.pages_per_slot;
  kv_free = info.kv_pages - pages_owned;
  engine_settings s;
  memset(&s, 0, sizeof s);
  s.max_tokens = kTokens;
  const uint32_t np = sizeof prompt / sizeof prompt[0];
  int32_t warm[32];
  double warm_s;
  CHECK(engine_admit(e, 0, &(engine_settings){.max_tokens = 32}, prompt, np) == ENGINE_OK, "admit");
  own_pages(e, 0);
  CHECK(run(e, 0, warm, 32, &warm_s) == 32, "warmup");
  CHECK(engine_release(e, 0) == ENGINE_OK, "release");

  engine_stats before, st;
  CHECK(engine_read_stats(e, &before) == ENGINE_OK, "stats");
  int32_t out[kTokens];
  double dt;
  CHECK(engine_admit(e, 0, &s, prompt, np) == ENGINE_OK, "admit");
  own_pages(e, 0);
  const int got = run(e, 0, out, kTokens, &dt);
  CHECK(got == kTokens, "the decode wrote %d tokens", got);
  CHECK(engine_release(e, 0) == ENGINE_OK, "release");
  CHECK(engine_read_stats(e, &st) == ENGINE_OK, "stats");
  engine_close(e);

  const uint64_t passes = sub(st.draft_passes, before.draft_passes);
  const uint64_t rounds = sub(st.rounds, before.rounds);
  a->tok_s = dt > 0 ? (double)(kTokens - 1) / dt : 0;
  a->draft_us = passes ? (double)sub(st.draft_ns, before.draft_ns) * 1e-3 / (double)passes : 0;
  a->round_us = rounds ? (double)sub(st.round_ns, before.round_ns) * 1e-3 / (double)rounds : 0;
  a->drafts = sub(st.layer_drafts, before.layer_drafts);
  a->accepted = sub(st.layer_accepted, before.layer_accepted);
  a->rounds = rounds;
  a->passes = passes;
  unsigned long long h = 1469598103934665603ull;
  for (int i = 0; i < got; i++) h = (h ^ (unsigned int)out[i]) * 1099511628211ull;
  a->tokhash = h;
  printf("ARM tok_s=%.3f draft_us=%.1f round_us=%.1f drafts=%llu accepted=%llu rounds=%llu passes=%llu tokhash=%llx\n",
         a->tok_s, a->draft_us, a->round_us, a->drafts, a->accepted, a->rounds, a->passes, a->tokhash);
  return 0;
}

// One arm in a server of its own, its ARM line read back.
static int child_arm(const char *self, const char *path, const char *drafter, int pref, struct arm *a) {
  char cmd[4096], line[1024];
  snprintf(cmd, sizeof cmd, "'%s' --arm '%s' '%s'", self, path, drafter);
  char on[2];
  snprintf(on, sizeof on, "%d", pref);
  setenv("ALCHEMIST_PREF_ON", on, 1);
  FILE *p = popen(cmd, "r");
  CHECK(p != NULL, "popen");
  memset(a, 0, sizeof *a);
  int seen = 0;
  while (fgets(line, sizeof line, p)) {
    if (!seen && sscanf(line,
                        "ARM tok_s=%lf draft_us=%lf round_us=%lf drafts=%llu accepted=%llu rounds=%llu passes=%llu "
                        "tokhash=%llx",
                        &a->tok_s, &a->draft_us, &a->round_us, &a->drafts, &a->accepted, &a->rounds, &a->passes,
                        &a->tokhash) == 8)
      seen = 1;
    else
      fputs(line, stdout);
  }
  const int status = pclose(p);
  if (WIFEXITED(status) && WEXITSTATUS(status) == 77) return 77;  // the child found no model
  CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0, "the arm with ALCHEMIST_PREF_ON=%d failed", pref);
  CHECK(seen, "the arm with ALCHEMIST_PREF_ON=%d printed no counters", pref);
  printf("ALCHEMIST_PREF_ON=%d: %.2f tokens/s, a draft pass %.1f us, %llu drafts (%.2f accepted a round) in %llu "
         "rounds\n",
         pref, a->tok_s, a->draft_us, a->drafts,
         a->rounds ? (double)a->accepted / (double)a->rounds : 0.0, a->rounds);
  return 0;
}

int main(int argc, char **argv) {
  const int arm = argc == 4 && strcmp(argv[1], "--arm") == 0;
  if (!arm && argc != 2) {
    fprintf(stderr, "usage: dflash_fast_perf_test <first shard>\n");
    return 1;
  }
  const char *path = argv[arm ? 2 : 1];
  FILE *f = fopen(path, "rb");
  if (!f) {
    printf("SKIP: model not found\n");
    return 77;
  }
  fclose(f);
  const char *drafter = arm ? argv[3]
                        : getenv("FLASH_DFLASH_DIR")
                            ? getenv("FLASH_DFLASH_DIR")
                            : access("/models/dflash/config.json", R_OK) == 0 ? "/models/dflash" : NULL;
  if (!drafter) {
    printf("SKIP: no DFlash directory\n");
    return 77;
  }
  if (arm) {
    struct arm a;
    return one_arm(path, drafter, &a);
  }
  char self[4096];
  const ssize_t n = readlink("/proc/self/exe", self, sizeof self - 1);
  CHECK(n > 0 && (size_t)n < sizeof self, "the test's own path");
  self[n] = '\0';
  setenv("ENGINE_NO_P2P", "1", 1);  // the two A770s have no peer access

  // The fork twice, the switch off between them: the two fork arms must give one text, which is what a change to the
  // drafter must leave alone, and the order puts drift on the two sides alike.
  struct arm on[2], off;
  if (child_arm(self, path, drafter, 1, &on[0]) == 77) return 77;
  if (child_arm(self, path, drafter, 0, &off) == 77) return 77;
  if (child_arm(self, path, drafter, 1, &on[1]) == 77) return 77;

  printf("the fork %.2f and %.2f tokens/s against upstream's %.2f; a draft pass %.1f and %.1f against %.1f us\n",
         on[0].tok_s, on[1].tok_s, off.tok_s, on[0].draft_us, on[1].draft_us, off.draft_us);
  printf("tokens: the fork's %s (%llx %llx), upstream's %llx\n",
         on[0].tokhash == on[1].tokhash ? "repeat" : "differ between its own runs",
         (unsigned long long)on[0].tokhash, (unsigned long long)on[1].tokhash, (unsigned long long)off.tokhash);
  for (int i = 0; i < 2; i++)
    CHECK(on[i].rounds > 0 && on[i].drafts > 0 && on[i].accepted > 0,
          "the fork made no drafted round that accepted anything");
  CHECK(off.rounds > 0 && off.drafts > 0, "upstream drafted nothing, so there is no pass to compare with");
  // A change to the drafter leaves the main model's tokens as they were: the fork's own runs agree.
  CHECK(on[0].tokhash == on[1].tokhash, "the fork's own runs gave different texts: %llx against %llx",
        (unsigned long long)on[0].tokhash, (unsigned long long)on[1].tokhash);
  // The drafter's pass reads the fork's kernels: its weights moved off the XMX, and its attention in one block read.
  CHECK(on[0].draft_us < off.draft_us && on[1].draft_us < off.draft_us,
        "the fork's draft pass, %.1f and %.1f us, against upstream's %.1f", on[0].draft_us, on[1].draft_us,
        off.draft_us);
  // A pass is a part of a plan, so the rate follows it weakly: the assertion is the direction, an arm's spread being
  // about five per cent (the recorded effect is a third).
  const double on_mean = 0.5 * (on[0].tok_s + on[1].tok_s);
  printf("the fork's rate %.2f times upstream's\n", on_mean / off.tok_s);
  CHECK(on_mean > off.tok_s, "the fork's rate, %.2f tokens/s, against upstream's %.2f", on_mean, off.tok_s);
  printf("PASS\n");
  return 0;
}
