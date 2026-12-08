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

static int compare_double(const void *a, const void *b) {
  const double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

static double median(double *v, int n) {
  qsort(v, (size_t)n, sizeof *v, compare_double);
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static double arm(const char *label, const char *path, const char *drafter, uint32_t draft_max, int32_t *tokens,
                  engine_stats *stats, double *speeds, int reps) {
  engine_config cfg;
  memset(&cfg, 0, sizeof cfg);
  cfg.flags = ENGINE_CONFIG_HUGETLB;
  cfg.model_path = path;
  cfg.max_ctx = 1024;
  cfg.slots = 1;
  cfg.mtp_dir = drafter;
  cfg.draft_max = draft_max;
  engine_info info;
  engine_ctx *e = NULL;
  CHECK(engine_open(&cfg, &info, &e) == ENGINE_OK, "open: %s", engine_last_error(NULL));
  CHECK(info.drafting == 1, "drafting not on");
  npp = info.pages_per_slot;
  engine_settings s;
  memset(&s, 0, sizeof s);
  s.max_tokens = 128;
  uint32_t np = sizeof prompt / sizeof prompt[0];
  int32_t warm[128];
  double warm_s;
  CHECK(admit(e, 0, &s, prompt, np) == ENGINE_OK, "admit");
  CHECK(run(e, 0, warm, 128, &warm_s) == 128, "warmup");
  CHECK(engine_release(e, 0) == ENGINE_OK, "release");
  for (int r = 0; r < reps; r++) {
    int32_t out[128];
    double dt;
    CHECK(admit(e, 0, &s, prompt, np) == ENGINE_OK, "admit");
    CHECK(run(e, 0, out, 128, &dt) == 128, "run");
    CHECK(engine_release(e, 0) == ENGINE_OK, "release");
    if (r == 0) memcpy(tokens, out, sizeof out);
    speeds[r] = dt > 0 ? 127.0 / dt : 0;
    printf("%s run %d: %.2f tok/s\n", label, r + 1, speeds[r]);
  }
  CHECK(engine_read_stats(e, stats) == ENGINE_OK, "stats");
  engine_close(e);
  return median(speeds, reps);
}

int main(int argc, char **argv) {
  CHECK(argc == 2, "usage: dflash_drafts_perf_test <first shard>");
  FILE *f = fopen(argv[1], "rb");
  if (!f) {
    printf("SKIP: model not found\n");
    return 77;
  }
  fclose(f);
  const char *drafter = getenv("FLASH_DFLASH_DIR") ? getenv("FLASH_DFLASH_DIR")
                        : access("/models/dflash/config.json", R_OK) == 0 ? "/models/dflash" : NULL;
  if (!drafter) {
    printf("SKIP: no DFlash directory\n");
    return 77;
  }
  int32_t five[128], seven[128], again[128];
  double s5[5], s7[5], s7b[5], s5b[5];
  engine_stats st5, st7, st7b, st5b;
  arm("default 5", argv[1], drafter, 0, five, &st5, s5, 5);
  arm("explicit 7", argv[1], drafter, 7, seven, &st7, s7, 5);
  arm("explicit 7", argv[1], drafter, 7, again, &st7b, s7b, 5);
  CHECK(memcmp(seven, again, sizeof seven) == 0, "the 7-draft arms differ");
  arm("default 5", argv[1], drafter, 0, again, &st5b, s5b, 5);
  CHECK(memcmp(five, again, sizeof five) == 0, "the default arms differ");
  CHECK(memcmp(five, seven, sizeof five) == 0, "the 5- and 7-draft outputs differ");
  double all5[10], all7[10];
  for (int i = 0; i < 5; i++) all5[i] = s5[i], all5[5 + i] = s5b[i], all7[i] = s7[i], all7[5 + i] = s7b[i];
  const double med5 = median(all5, 10), med7 = median(all7, 10);
  printf("default 5: median %.2f tok/s; explicit 7: median %.2f tok/s; ratio %.3f\n", med5, med7, med5 / med7);
  printf("5: rounds %llu, layer drafts %llu (5: %llu, 6: %llu, 7: %llu), accepted %llu, stop max %llu, stop p %llu\n",
         (unsigned long long)st5.rounds, (unsigned long long)st5.layer_drafts,
         (unsigned long long)st5.layer_drafts_5, (unsigned long long)st5.layer_drafts_6,
         (unsigned long long)st5.layer_drafts_7, (unsigned long long)st5.layer_accepted,
         (unsigned long long)st5.layer_stop_max, (unsigned long long)st5.layer_stop_p);
  printf("7: rounds %llu, layer drafts %llu (5: %llu, 6: %llu, 7: %llu), accepted %llu, stop max %llu, stop p %llu\n",
         (unsigned long long)st7.rounds, (unsigned long long)st7.layer_drafts,
         (unsigned long long)st7.layer_drafts_5, (unsigned long long)st7.layer_drafts_6,
         (unsigned long long)st7.layer_drafts_7, (unsigned long long)st7.layer_accepted,
         (unsigned long long)st7.layer_stop_max, (unsigned long long)st7.layer_stop_p);
  CHECK(st5.rounds > 0 && st5.layer_drafts_5 > 0, "the default made no five-draft rounds");
  CHECK(st7.rounds > 0 && st7.layer_drafts_6 > 0 && st7.layer_drafts_7 > 0, "the 7-draft arm made no six- or seven-draft rounds");
  CHECK(st5.layer_drafts_6 == 0 && st5.layer_drafts_7 == 0, "the default drafted past five");
  CHECK(med5 > med7, "five drafts are slower: %.2f against %.2f tok/s", med5, med7);
  printf("PASS\n");
  return 0;
}
