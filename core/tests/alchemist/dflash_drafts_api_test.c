#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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
static const int32_t expect[] = {32,   5010, 2336, 318,  269,   5010,  1898, 8,     13640, 6679, 310,
                                 2663, 1608, 264,  5010, 709,   13,    64446, 11,   1396,  1328,  13640,
                                 310,  264,  4752, 1857, 303,   449,   16045, 1287, 13,    4213};
static const int32_t prompt_long[] = {
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 830, 11553, 13, 5044, 1683, 15060, 1472, 279, 3274, 11,
    9307, 1328, 30800, 11, 2814, 47675, 25605, 11, 321, 60445, 55404, 11, 27224, 11, 321, 30246, 303, 279, 1534,
    4087, 13, 248046, 198, 248045, 846, 198, 32, 5257, 10583, 264, 7803, 506, 220, 15, 24, 25, 19, 15, 321, 33060,
    220, 16, 20, 21, 12754, 506, 264, 23271, 220, 22, 17, 12754, 7294, 13, 1049, 1179, 45369, 220, 16, 17, 4276,
    321, 33060, 2361, 220, 24, 15, 12754, 506, 220, 21, 15, 12754, 7294, 13, 2332, 1092, 854, 1503, 424, 16821, 30,
    248046, 198, 248045, 74455, 198, 248068, 198};
static const int32_t expect_long[] = {
    1596, 1144, 4087, 4145, 33633, 13, 14235, 12204, 13, 25291, 10583, 220, 15, 24, 25, 19};
static const uint32_t nl = sizeof prompt_long / sizeof prompt_long[0];

static uint32_t npp;
static uint32_t kv_free;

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

static int run_with(engine_ctx *e, uint32_t slot, uint32_t chunk, int32_t *out, uint32_t cap) {
  uint32_t got = 0, done = 0, prompt_done = chunk == 0;
  while (!done) {
    engine_step_plan plan;
    memset(&plan, 0, sizeof plan);
    plan.kv_free = kv_free;
    if (!prompt_done) {
      plan.npieces = 1;
      plan.pieces[0].slot = slot;
      plan.pieces[0].tokens = chunk;
    } else {
      plan.nslots = 1;
      plan.slots[0] = slot;
    }
    CHECK(engine_submit(e, &plan) == ENGINE_OK, "submit");
    for (int step_done = 0; !step_done;) {
      CHECK(engine_wait(e, 60000) == ENGINE_OK, "no event within 60 s");
      engine_event ev[16];
      uint32_t n = 0;
      CHECK(engine_poll(e, ev, 16, &n) == ENGINE_OK, "poll");
      for (uint32_t i = 0; i < n; i++) {
        CHECK(ev[i].kind != ENGINE_EVENT_ERROR, "engine error: %s", engine_last_error(e));
        if (ev[i].kind == ENGINE_EVENT_TOKEN && got < cap) out[got++] = ev[i].token;
        if (ev[i].kind == ENGINE_EVENT_TOKEN) prompt_done = 1;
        if (ev[i].kind == ENGINE_EVENT_DONE) done = 1;
        if (ev[i].kind == ENGINE_EVENT_STEP) step_done = 1;
      }
    }
  }
  return (int)got;
}

static int run(engine_ctx *e, uint32_t slot, const engine_settings *s, int32_t *out, uint32_t cap) {
  (void)s;
  return run_with(e, slot, 0, out, cap);
}

static void run_two(engine_ctx *e, int32_t *out0, int32_t *out1, int *n0, int *n1) {
  int done0 = 0, done1 = 0;
  *n0 = *n1 = 0;
  while (!done0 || !done1) {
    engine_step_plan plan;
    memset(&plan, 0, sizeof plan);
    if (!done0) plan.slots[plan.nslots++] = 0;
    if (!done1) plan.slots[plan.nslots++] = 1;
    CHECK(engine_submit(e, &plan) == ENGINE_OK, "submit");
    for (int step_done = 0; !step_done;) {
      CHECK(engine_wait(e, 60000) == ENGINE_OK, "no event within 60 s");
      engine_event ev[16];
      uint32_t n = 0;
      CHECK(engine_poll(e, ev, 16, &n) == ENGINE_OK, "poll");
      for (uint32_t i = 0; i < n; i++) {
        CHECK(ev[i].kind != ENGINE_EVENT_ERROR, "engine error: %s", engine_last_error(e));
        if (ev[i].kind == ENGINE_EVENT_TOKEN && ev[i].slot == 0 && *n0 < 64) out0[(*n0)++] = ev[i].token;
        if (ev[i].kind == ENGINE_EVENT_TOKEN && ev[i].slot == 1 && *n1 < 64) out1[(*n1)++] = ev[i].token;
        if (ev[i].kind == ENGINE_EVENT_DONE) *(ev[i].slot ? &done1 : &done0) = 1;
        if (ev[i].kind == ENGINE_EVENT_STEP) step_done = 1;
      }
    }
  }
}

int main(int argc, char **argv) {
  CHECK(argc == 2, "usage: dflash_drafts_api_test <first shard>");
  FILE *f = fopen(argv[1], "rb");
  if (!f) {
    printf("SKIP: model not found\n");
    return 77;
  }
  fclose(f);
  const char *drafters[2] = {
      getenv("FLASH_MTP_DIR") ? getenv("FLASH_MTP_DIR")
      : access("/models/mtp/mtp-manifest.json", R_OK) == 0 ? "/models/mtp" : NULL,
      getenv("FLASH_DFLASH_DIR") ? getenv("FLASH_DFLASH_DIR")
      : access("/models/dflash/config.json", R_OK) == 0 ? "/models/dflash" : NULL};
  if (!drafters[1]) {
    printf("SKIP: no DFlash directory\n");
    return 77;
  }
  int ran = 0;
  for (int dk = 0; dk < 2; dk++) {
    if (!drafters[dk]) continue;
    ran = 1;
    printf("drafter: %s\n", drafters[dk]);
    engine_config cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.flags = ENGINE_CONFIG_HUGETLB;
    cfg.model_path = argv[1];
    cfg.max_ctx = 1024;
    cfg.slots = 2;
    cfg.checkpoints = 2;
    cfg.mtp_dir = drafters[dk];
    engine_info info;
    engine_ctx *e = NULL;
    CHECK(engine_open(&cfg, &info, &e) == ENGINE_OK, "open with drafting: %s", engine_last_error(NULL));
    CHECK(info.drafting == 1, "drafting not on");
    npp = info.pages_per_slot;
    engine_settings s;
    memset(&s, 0, sizeof s);
    s.max_tokens = 32;
    s.n_stop = 0;
    uint32_t np = sizeof prompt / sizeof prompt[0];
    int32_t out[64], out1[64];
    int n, n1;
    engine_timing tr[256];
    int32_t plain[64];
    CHECK(admit(e, 0, &s, prompt, np) == ENGINE_OK && admit(e, 1, &s, prompt, np) == ENGINE_OK, "admit");
    run_two(e, plain, out1, &n, &n1);
    CHECK(n == 32 && n1 == 32, "two slots drafting: %d and %d tokens", n, n1);
    for (int i = 0; i < 16; i++)
      CHECK(plain[i] == expect[i], "two slots, token %d: %d, expected %d", i, plain[i], expect[i]);
    for (int i = 0; i < 32; i++) CHECK(out1[i] == plain[i], "two slots, token %d: %d and %d", i, plain[i], out1[i]);
    uint32_t rounds2 = 0, nt3 = 0;
    CHECK(engine_read_timing(e, tr, 256, &nt3) == ENGINE_OK, "timing");
    for (uint32_t i = 0; i < nt3; i++) rounds2 += tr[i].kind == ENGINE_TIMING_ROUND;
    CHECK(rounds2 > 0, "no draft round ran for two slots");
    CHECK(engine_release(e, 0) == ENGINE_OK && engine_release(e, 1) == ENGINE_OK, "release both");
    CHECK(admit(e, 0, &s, prompt, np) == ENGINE_OK, "admit");
    n = run(e, 0, &s, out, 64);
    CHECK(n == 32, "drafting: %d tokens", n);
    for (int i = 0; i < 32; i++)
      CHECK(out[i] == plain[i], "drafting, token %d: %d, with two slots %d", i, out[i], plain[i]);
    engine_slot_stats sst;
    CHECK(engine_read_slot_stats(e, 0, &sst) == ENGINE_OK, "slot stats");
    CHECK(sst.rounds > 0 && sst.rounds <= sst.steps && sst.accepted <= sst.drafts && sst.steps + sst.accepted + 1 >= 32,
          "slot stats: %llu steps, %llu rounds, %llu of %llu drafts accepted", (unsigned long long)sst.steps,
          (unsigned long long)sst.rounds, (unsigned long long)sst.accepted, (unsigned long long)sst.drafts);
    CHECK(sst.lookup_accepted <= sst.lookup_drafts && sst.lookup_drafts <= sst.drafts, "slot stats: lookup");
    engine_stats cs;
    CHECK(engine_read_stats(e, &cs) == ENGINE_OK, "stats");
    CHECK(cs.rounds > 0 && cs.layer_runs + cs.lookup_runs >= cs.rounds && cs.round_ns > 0, "stats: %llu rounds",
          (unsigned long long)cs.rounds);
    CHECK(cs.layer_accepted <= cs.layer_drafts && cs.lookup_accepted <= cs.lookup_drafts, "stats: accepted");
    CHECK(cs.layer_ns + cs.lookup_ns == cs.round_ns, "stats: the rounds' time by source");
    printf("drafting: %llu rounds, %llu of %llu layer drafts and %llu of %llu lookup drafts accepted\n",
           (unsigned long long)cs.rounds, (unsigned long long)cs.layer_accepted, (unsigned long long)cs.layer_drafts,
           (unsigned long long)cs.lookup_accepted, (unsigned long long)cs.lookup_drafts);
    CHECK(engine_release(e, 0) == ENGINE_OK, "release");
    s.penalty_last_n = 64;
    s.penalty_repeat = 1.3f;
    s.penalty_freq = 0.5f;
    CHECK(admit(e, 0, &s, prompt, np) == ENGINE_OK && admit(e, 1, &s, prompt, np) == ENGINE_OK, "admit");
    run_two(e, plain, out1, &n, &n1);
    CHECK(n == 32 && n1 == 32, "penalised, plain: %d and %d tokens", n, n1);
    CHECK(engine_release(e, 0) == ENGINE_OK && engine_release(e, 1) == ENGINE_OK, "release both");
    CHECK(admit(e, 0, &s, prompt, np) == ENGINE_OK, "admit");
    n = run(e, 0, &s, out, 64);
    CHECK(n == 32, "penalised, drafting: %d tokens", n);
    for (int i = 0; i < 32; i++)
      CHECK(out[i] == plain[i], "penalised, drafting, token %d: %d, plainly %d", i, out[i], plain[i]);
    CHECK(engine_release(e, 0) == ENGINE_OK, "release");
    s.penalty_last_n = 0;
    s.penalty_repeat = 1.0f;
    s.penalty_freq = 0.0f;
    CHECK(admit(e, 0, &s, prompt, np) == ENGINE_OK, "admit");
    n = run_with(e, 0, 64, out, 64);
    CHECK(n == 32, "drafting after windows: %d tokens", n);
    for (int i = 0; i < 16; i++) CHECK(out[i] == expect[i], "drafting after windows, token %d", i);
    CHECK(engine_release(e, 0) == ENGINE_OK, "release");
    CHECK(admit(e, 0, &s, prompt_long, nl) == ENGINE_OK, "admit");
    n = run_with(e, 0, 80, out, 64);
    CHECK(n == 32, "drafting after the prompt path: %d tokens", n);
    for (int i = 0; i < 16; i++) CHECK(out[i] == expect_long[i], "drafting after the prompt path, token %d", i);
    uint32_t rounds = 0, nt2 = 0;
    CHECK(engine_read_timing(e, tr, 256, &nt2) == ENGINE_OK, "timing");
    for (uint32_t i = 0; i < nt2; i++) rounds += tr[i].kind == ENGINE_TIMING_ROUND;
    CHECK(rounds > 0, "no draft round ran");
    printf("drafting: the 32 tokens of two slots drafting together, %u and %u draft rounds\n", rounds2, rounds);
    engine_close(e);
  }
  if (!ran) {
    printf("SKIP: no drafter\n");
    return 77;
  }
  printf("PASS\n");
  return 0;
}
