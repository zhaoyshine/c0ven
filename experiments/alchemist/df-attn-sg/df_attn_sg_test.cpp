// Experiment: df_attn with a sub-group a cell against the upstream kernel, its error and its time, at the cells and
// blocks a round has (n = 64, 512, 2048; nb = 1, 4, 6). Both kernels run on one A770; the ring is read where the
// block's positions lie. See README.md.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "models/qwen4exp/layout.h"
#include "step.h"
#include "tests/test_util.h"
#include "ze/library.h"

using namespace engine;

// The split's cells, the values it writes, and the pairs a block's rows make (dflash.cl's macros).
#define DF_SPLIT 64
#define DF_SPLITS ((DF_WINDOW + STEP_MAX_RUN + DF_SPLIT - 1) / DF_SPLIT)
#define DF_PART (DF_D + 2)

namespace {

using Clock = std::chrono::steady_clock;

double us_between(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::micro>(b - a).count();
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

struct Case {
  uint32_t n;   // cells from the block's lo to its last position
  uint32_t nb;  // the block's rows
};

// A block of nb rows whose first row is row 0 and whose last position is pos, attending from lo.
void plan_of(DraftPlan *plan, const Case &c, uint32_t slot) {
  *plan = {};
  plan->nrows = c.nb;
  const uint32_t lo = DF_RING - c.n - 64;  // inside the ring, wrapped only when pos passes it
  const uint32_t pos = lo + c.n - c.nb;
  for (uint32_t r = 0; r < c.nb; r++)
    plan->rows[r] = {slot, pos - c.nb + 1 + r, 0, c.nb, lo, r == 0 ? DRAFT_NO_HEAD : r, {0, 0}};
}

}  // namespace

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  ze::Library *lp = &lib;
  const uint32_t card = 0;
  const uint32_t nq = DF_H, nkv = DF_KV, rows = STEP_MAX_ROWS;
  const uint32_t splits = (DF_WINDOW + STEP_MAX_RUN + 63) / 64;

  const Case cases[] = {{64, 1},  {64, 2},  {64, 3},  {64, 4},  {64, 5},  {64, 6},
                        {512, 1}, {512, 2}, {512, 3}, {512, 4}, {512, 5}, {512, 6},
                        {2048, 1}, {2048, 2}, {2048, 3}, {2048, 4}, {2048, 5}, {2048, 6}, {2048, 7}, {2048, 8}, {512, 8}};

  std::mt19937 rng(20261214);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<float> hq((size_t)rows * nq * DF_D), hk((size_t)DF_RING * nkv * DF_D), hv(hk.size());
  for (auto &v : hq) v = normal(rng);
  for (auto &v : hk) v = normal(rng);
  for (auto &v : hv) v = normal(rng);

  auto *dQ = static_cast<float *>(rt.alloc_device(card, hq.size() * 4));
  auto *dK = static_cast<float *>(rt.alloc_device(card, hk.size() * 4));
  auto *dV = static_cast<float *>(rt.alloc_device(card, hv.size() * 4));
  const size_t part_n = (size_t)rows * nq * splits * DF_PART;
  auto *dPart = static_cast<float *>(rt.alloc_device(card, part_n * 4));
  auto *hPart = static_cast<float *>(rt.alloc_host(part_n * 4));
  auto *dPlan = static_cast<DraftPlan *>(rt.alloc_device(card, sizeof(DraftPlan)));
  auto *hPlan = static_cast<DraftPlan *>(rt.alloc_host(sizeof(DraftPlan)));

  ze::List up(rt, card, ze::List::immediate);
  up.copy(dQ, hq.data(), hq.size() * 4);
  up.copy(dK, hk.data(), hk.size() * 4);
  up.copy(dV, hv.data(), hv.size() * 4);
  up.synchronize();

  auto launch = [&](ze::List &l, const char *name, DraftPlan *plan) {
    l.launch(lp->get(card, "qwen4exp_dfattn_sg", name), {dQ, dK, dV, nq, nkv, plan, dPart}, nkv, rows, splits, DF_D);
  };

  double worst = 0.0, ratio_worst = 1e9, ratio_pre = 0.0;
  int failures = 0;
  for (const Case &c : cases) {
    plan_of(hPlan, c, 0);
    ze::List cl(rt, card, ze::List::immediate);
    cl.copy(dPlan, hPlan, sizeof(DraftPlan));
    cl.synchronize();

    // The upstream kernel's part, then the fork's: the difference over every value either wrote.
    const float nan = NAN;
    for (size_t i = 0; i < part_n; i++) hPart[i] = nan;
    ze::List rl(rt, card, ze::List::immediate);
    launch(rl, "df_attn", dPlan);
    rl.copy(hPart, dPart, part_n * 4);
    rl.synchronize();
    std::vector<float> ref(hPart, hPart + part_n);
    ze::List al(rt, card, ze::List::immediate);
    launch(al, "df_attn_sg", dPlan);
    al.copy(hPart, dPart, part_n * 4);
    al.synchronize();
    double err = 0.0;
    size_t written = 0;
    for (size_t i = 0; i < part_n; i++) {
      if (std::isnan(ref[i]) && std::isnan(hPart[i])) continue;
      written++;
      err = std::max(err, (double)std::fabs(ref[i] - hPart[i]));
    }
    worst = std::max(worst, err);

    // Time: 200 launches in one list, five rounds, the kernel that went first alternating so a drifting clock moves
    // both.
    // The fork's with the read prefetched, checked as well.
    ze::List v2(rt, card, ze::List::immediate);
    for (size_t i = 0; i < part_n; i++) hPart[i] = nan;
    v2.launch(lp->get(card, "qwen4exp_dfattn_sg", "df_attn_sg2"), {dQ, dK, dV, nq, nkv, dPlan, dPart}, nkv, rows, splits,
              DF_D);
    v2.copy(hPart, dPart, part_n * 4);
    v2.synchronize();
    double err2 = 0.0;
    for (size_t i = 0; i < part_n; i++)
      if (!(std::isnan(ref[i]) && std::isnan(hPart[i]))) err2 = std::max(err2, (double)std::fabs(ref[i] - hPart[i]));

    auto time_one = [&](const char *name) {
      ze::List l(rt, card, ze::List::regular, false, false);
      for (uint32_t i = 0; i < 200; i++) launch(l, name, dPlan);
      l.close();
      const auto t0 = Clock::now();
      l.execute();
      l.synchronize();
      return us_between(t0, Clock::now()) / 200.0;
    };
    for (uint32_t i = 0; i < 20; i++) launch(up, "df_attn_sg", dPlan);
    up.synchronize();
    std::vector<double> ref_us, alt_us;
    for (uint32_t round = 0; round < 5; round++) {
      const bool ref_first = round % 2 == 0;
      const double a = time_one(ref_first ? "df_attn" : "df_attn_sg");
      const double b = time_one(ref_first ? "df_attn_sg" : "df_attn");
      (ref_first ? ref_us : alt_us).push_back(a);
      (ref_first ? alt_us : ref_us).push_back(b);
    }
    // The same rounds for the four-pair butterfly.
    ze::List v3(rt, card, ze::List::immediate);
    for (size_t i = 0; i < part_n; i++) hPart[i] = nan;
    v3.launch(lp->get(card, "qwen4exp_dfattn_sg", "df_attn_sg3"), {dQ, dK, dV, nq, nkv, dPlan, dPart}, nkv, rows, splits,
              DF_D);
    v3.copy(hPart, dPart, part_n * 4);
    v3.synchronize();
    double err3 = 0.0;
    for (size_t i = 0; i < part_n; i++)
      if (!(std::isnan(ref[i]) && std::isnan(hPart[i]))) err3 = std::max(err3, (double)std::fabs(ref[i] - hPart[i]));
    std::vector<double> bf_us, w8_us;
    for (uint32_t round = 0; round < 5; round++) bf_us.push_back(time_one("df_attn_sg3"));
    const double bf = median(bf_us);
    for (uint32_t round = 0; round < 5; round++) w8_us.push_back(time_one("df_attn_sg4"));
    const double w8 = median(w8_us);
    ze::List v4(rt, card, ze::List::immediate);
    for (size_t i = 0; i < part_n; i++) hPart[i] = nan;
    v4.launch(lp->get(card, "qwen4exp_dfattn_sg", "df_attn_sg4"), {dQ, dK, dV, nq, nkv, dPlan, dPart}, nkv, rows, splits,
              DF_D);
    v4.copy(hPart, dPart, part_n * 4);
    v4.synchronize();
    double err4 = 0.0;
    for (size_t i = 0; i < part_n; i++)
      if (!(std::isnan(ref[i]) && std::isnan(hPart[i]))) err4 = std::max(err4, (double)std::fabs(ref[i] - hPart[i]));
    // The same rounds for the prefetching variant.
    std::vector<double> pre_us;
    for (uint32_t round = 0; round < 5; round++) pre_us.push_back(time_one("df_attn_sg2"));
    const double p2 = median(pre_us);
    const double r = median(ref_us), f = median(alt_us);
    ratio_worst = std::min(ratio_worst, r / bf);
    ratio_pre = std::max(ratio_pre, r / w8);
    std::printf("n=%-5u nb=%u  %7.1f | pack4 %7.1f (%5.2fx) | pack8 %7.1f (%5.2fx) | err %.1e\n", c.n, c.nb, r, bf, r / bf,
                w8, r / w8, std::max(err, std::max(err3, err4)));
    std::fflush(stdout);
    if (!(err < 1e-5)) {
      std::printf("FAIL n=%u nb=%u: max_abs_err %.3e\n", c.n, c.nb, err);
      failures++;
    }
  }
  if (ratio_worst < 2.5) {
    std::printf("FAIL: the least speedup is %.2fx, under 2.5x\n", ratio_worst);
    failures++;
  }
  std::printf("%s: worst error %.3e, least pack4 speedup %.2fx, least pack8 speedup %.2fx\n",
              failures ? "FAIL" : "PASS", worst, ratio_worst, ratio_pre);
  return failures ? 1 : 0;
}
