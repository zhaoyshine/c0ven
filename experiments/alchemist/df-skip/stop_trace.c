/* Experiment: each plan's draft round, plan by plan, for df-skip's replay (README.md). With drafting on it prints one
 * CSV line a plan: the counters the plan added and the draft layer's pass in it. With drafting off it prints the plain
 * step a slot's decode costs, which is what a skipped request leaves. */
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
      fprintf(stderr, __VA_ARGS__);                          \
      fprintf(stderr, "\n");                                \
      exit(1);                                              \
    }                                                       \
  } while (0)

static const int32_t prompt[] = {
    248045, 846, 198, 814, 20139, 1204, 264, 5010, 2336, 13081, 45776, 13, 17227, 71159, 321, 1724, 26153, 11, 321,
    1910, 948, 1754, 369, 279, 2577, 5576, 13, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271};

static uint32_t npp;
static uint32_t kv_free;
// The pages this trace maps: the server's plan leaves the rest of the pool to the expert cache, and a 548-position
// decode reads 137.
static uint32_t pages_owned = 256;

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
  engine_page_change *c = calloc(npp, sizeof *c);
  CHECK(c != NULL, "calloc");
  const uint32_t last = pages_owned < npp ? pages_owned : npp;
  for (uint32_t i = 0; i < last; i++) c[i] = (engine_page_change){slot, i, slot * npp + i, 0, 0};
  submit_pages(e, c, last);
  free(c);
}

int main(int argc, char **argv) {
  CHECK(argc == 4 || argc == 6, "usage: stop_trace <first shard> <tokens> on|off [temperature top_p]");
  const char *path = argv[1];
  const uint32_t want = (uint32_t)atoi(argv[2]);
  const int drafting = strcmp(argv[3], "on") == 0;
  FILE *f = fopen(path, "rb");
  if (!f) {
    printf("SKIP: model not found\n");
    return 77;
  }
  fclose(f);
  const char *drafter = getenv("FLASH_DFLASH_DIR") ? getenv("FLASH_DFLASH_DIR")
                        : access("/models/dflash/config.json", R_OK) == 0 ? "/models/dflash" : NULL;
  if (drafting && !drafter) {
    printf("SKIP: no DFlash directory\n");
    return 77;
  }

  engine_config cfg;
  memset(&cfg, 0, sizeof cfg);
  // The server's plan (engine/api/native.py), as cpu_miss_perf_test takes it: the pool's pages share their memory
  // with the expert cache, 188 experts a layer, and 8192 pages of KV in VRAM.
  cfg.flags = ENGINE_CONFIG_HUGETLB | ENGINE_CONFIG_SWAPS | ENGINE_CONFIG_SHARE_KV | ENGINE_CONFIG_EXPERTS_SET;
  cfg.experts_per_layer = 188;
  cfg.model_path = path;
  cfg.max_ctx = 262144;
  cfg.slots = 1;
  cfg.prompt_chunk = 4352;
  cfg.kv_pages = 8192;
  cfg.kv_resident_cells = 8192 * 4;
  cfg.mtp_dir = drafting ? drafter : NULL;
  engine_info info;
  engine_ctx *e = NULL;
  CHECK(engine_open(&cfg, &info, &e) == ENGINE_OK, "open: %s", engine_last_error(NULL));
  npp = info.pages_per_slot;
  kv_free = info.kv_pages - pages_owned;
  engine_settings s;
  memset(&s, 0, sizeof s);
  s.max_tokens = want;
  // A request's sampler: greedy unless the command line gives a temperature and a top_p, a draft's probability then
  // being the sampler's own.
  if (argc == 6) {
    s.temperature = (float)atof(argv[4]);
    s.top_p = (float)atof(argv[5]);
    s.seed = 20261214;
  }
  const uint32_t np = sizeof prompt / sizeof prompt[0];
  CHECK(engine_admit(e, 0, &s, prompt, np) == ENGINE_OK, "admit");
  own_pages(e, 0);

  engine_stats prev, st;
  CHECK(engine_read_stats(e, &prev) == ENGINE_OK, "stats");
  printf("# drafting %s, %u tokens, %u pages a slot\n", drafting ? "on" : "off", want, npp);
  if (drafting)
    printf("plan,tokens,steps,rounds,runs,stop_p,stop_max,stop_share,stop_choice,drafts,accepted,round_us,step_us,"
           "draft_us,passes,wall_us\n");
  uint32_t got = 0, plan_n = 0;
  double first = 0, last = 0;
  int done = 0;
  while (!done) {
    engine_step_plan plan;
    memset(&plan, 0, sizeof plan);
    plan.kv_free = kv_free;
    plan.nslots = 1;
    plan.slots[0] = 0;
    const double t0 = now_s();
    CHECK(engine_submit(e, &plan) == ENGINE_OK, "submit");
    uint32_t plan_tokens = 0;
    for (int step_done = 0; !step_done;) {
      CHECK(engine_wait(e, 60000) == ENGINE_OK, "no event within 60 s");
      engine_event ev[16];
      uint32_t n = 0;
      CHECK(engine_poll(e, ev, 16, &n) == ENGINE_OK, "poll");
      for (uint32_t i = 0; i < n; i++) {
        CHECK(ev[i].kind != ENGINE_EVENT_ERROR, "engine error: %s", engine_last_error(e));
        if (ev[i].kind == ENGINE_EVENT_TOKEN) {
          if (!got) first = now_s();
          last = now_s();
          got++;
          plan_tokens++;
        }
        if (ev[i].kind == ENGINE_EVENT_DONE) done = 1;
        if (ev[i].kind == ENGINE_EVENT_STEP) step_done = 1;
      }
    }
    const double wall_us = (now_s() - t0) * 1e6;
    CHECK(engine_read_stats(e, &st) == ENGINE_OK, "stats");
    if (drafting)
      printf("%u,%u,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%.1f,%.1f,%.1f,%llu,%.1f\n", plan_n++, plan_tokens,
             (unsigned long long)sub(st.steps, prev.steps), (unsigned long long)sub(st.rounds, prev.rounds),
             (unsigned long long)sub(st.layer_runs, prev.layer_runs),
             (unsigned long long)sub(st.layer_stop_p, prev.layer_stop_p),
             (unsigned long long)sub(st.layer_stop_max, prev.layer_stop_max),
             (unsigned long long)sub(st.layer_stop_share, prev.layer_stop_share),
             (unsigned long long)sub(st.layer_stop_choice, prev.layer_stop_choice),
             (unsigned long long)sub(st.layer_drafts, prev.layer_drafts),
             (unsigned long long)sub(st.layer_accepted, prev.layer_accepted),
             (double)sub(st.round_ns, prev.round_ns) * 1e-3, (double)sub(st.step_ns, prev.step_ns) * 1e-3,
             (double)sub(st.draft_ns, prev.draft_ns) * 1e-3, (unsigned long long)sub(st.draft_passes, prev.draft_passes),
             wall_us);
    prev = st;
  }
  const double dt = last > first ? last - first : 0;
  printf("SUMMARY plans %u tokens %u decode_s %.3f tok_s %.2f steps %llu rounds %llu runs %llu stop_p %llu "
         "stop_max %llu drafts %llu accepted %llu step_us %.1f round_us %.1f draft_us %.1f passes %llu\n",
         plan_n, got, dt, dt > 0 ? (double)(got - 1) / dt : 0, (unsigned long long)st.steps,
         (unsigned long long)st.rounds, (unsigned long long)st.layer_runs, (unsigned long long)st.layer_stop_p,
         (unsigned long long)st.layer_stop_max, (unsigned long long)st.layer_drafts,
         (unsigned long long)st.layer_accepted, (double)st.step_ns * 1e-3 / (st.steps ? st.steps : 1),
         (double)st.round_ns * 1e-3 / (st.rounds ? st.rounds : 1),
         (double)st.draft_ns * 1e-3 / (st.draft_passes ? st.draft_passes : 1), (unsigned long long)st.draft_passes);
  engine_close(e);
  return 0;
}
