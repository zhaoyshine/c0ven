// ALCHEMIST_PREF_ON's df_attn (alchemist/df_attn_hpg.cl) against the upstream kernel: the same splits and the same
// merged output for the cells, blocks and ring positions a round has, and the time the fork's kernel saves.
//
// The fork's kernel scores a cell with one sub-group and reduces four pairs' sums together, so its sums are not the
// upstream kernel's order. It must write every value the upstream kernel writes, since df_merge and the head read
// them; the drafts it feeds are the main model's to verify (dflash_fast_perf_test.c).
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

// The split's cells, the values it writes, and the pairs a block's rows make (alchemist/df_attn_hpg.cl).
#define DF_SPLIT 64
#define DF_SPLITS ((DF_WINDOW + STEP_MAX_RUN + DF_SPLIT - 1) / DF_SPLIT)
#define DF_PART (DF_D + 2)
#define DF_GQA (DF_H / DF_KV)

namespace {

using Clock = std::chrono::steady_clock;

double us_between(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::micro>(b - a).count();
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// A block of nb rows whose last is at pos, attending from lo = pos - n + 1: n cells, as a round's block has them. Its
// later rows attend from lo + r * spread, a spread of one being a decode's blocks; a spread of DF_SPLIT leaves whole
// splits before a row's window. False when a row's window would start after its own position.
bool plan_of(DraftPlan *plan, uint32_t n, uint32_t nb, uint32_t pos, uint32_t spread) {
  *plan = {};
  const uint32_t lo = pos + 1 - n;
  for (uint32_t r = 0; r < nb; r++) {
    const uint32_t row_lo = lo + r * spread, row_pos = pos - nb + 1 + r;
    if (row_lo > row_pos) return false;
    plan->rows[r] = {0, row_pos, 0, nb, row_lo, r ? r : DRAFT_NO_HEAD, {0, 0}};
  }
  plan->nrows = nb;
  return true;
}

// The least speedup a block width keeps, from the cells of a decode's window and of a short one
// (experiments/alchemist/df-attn-sg/README.md). A block of 8 rows, which a client asking for seven drafts makes, is
// 0.96x the upstream kernel's and is reported, not asserted.
double floor_for(uint32_t nb) {
  return nb == 1 ? 1.70 : nb == 2 ? 1.40 : nb <= 6 ? 1.00 : 0.0;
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

  std::mt19937 rng(20261214);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<float> hq((size_t)rows * nq * DF_D), hk((size_t)DF_RING * nkv * DF_D), hv(hk.size());
  for (auto &v : hq) v = normal(rng);
  for (auto &v : hk) v = normal(rng);
  for (auto &v : hv) v = normal(rng);

  auto *dQ = static_cast<float *>(rt.alloc_device(card, hq.size() * 4));
  auto *dK = static_cast<float *>(rt.alloc_device(card, hk.size() * 4));
  auto *dV = static_cast<float *>(rt.alloc_device(card, hv.size() * 4));
  const size_t part_n = (size_t)rows * nq * splits * DF_PART, out_n = (size_t)rows * nq * DF_D;
  auto *dPart = static_cast<float *>(rt.alloc_device(card, part_n * 4));
  auto *hPart = static_cast<float *>(rt.alloc_host(part_n * 4));
  auto *dOut = static_cast<float *>(rt.alloc_device(card, out_n * 4));
  auto *hOut = static_cast<float *>(rt.alloc_host(out_n * 4));
  auto *dOutb = static_cast<uint16_t *>(rt.alloc_device(card, out_n * 2));
  auto *dPlan = static_cast<DraftPlan *>(rt.alloc_device(card, sizeof(DraftPlan)));
  auto *hPlan = static_cast<DraftPlan *>(rt.alloc_host(sizeof(DraftPlan)));
  const std::vector<float> poison(part_n, NAN), poison_out(out_n, NAN);

  ze::List up(rt, card, ze::List::immediate);
  up.copy(dQ, hq.data(), hq.size() * 4);
  up.copy(dK, hk.data(), hk.size() * 4);
  up.copy(dV, hv.data(), hv.size() * 4);
  up.synchronize();

  // A pass of one kernel: its splits over a poisoned buffer, then the merge, so a kernel that wrote nothing leaves
  // the poison and cannot pass for the other's values.
  auto arm = [&](const char *module, const char *name, DraftPlan *plan, std::vector<float> &part,
                 std::vector<float> &out) {
    ze::List l(rt, card, ze::List::immediate);
    l.copy(dPart, poison.data(), part_n * 4);
    l.copy(dOut, poison_out.data(), out_n * 4);
    l.launch(lp->get(card, module, name), {dQ, dK, dV, nq, nkv, plan, dPart}, nkv, rows, splits, DF_D);
    l.launch(lp->get(card, "qwen4exp_dflash", "df_merge"), {nq, plan, dPart, dOut, dOutb}, nq, rows, 1, DF_D);
    l.copy(hPart, dPart, part_n * 4);
    l.copy(hOut, dOut, out_n * 4);
    l.synchronize();
    part.assign(hPart, hPart + part_n);
    out.assign(hOut, hOut + out_n);
  };
  // The values the upstream kernel and the merge wrote, against the fork's, and whether the two wrote the same
  // entries: a value either writes and the other leaves poisoned is a difference like any other.
  auto compare = [](const std::vector<float> &a, const std::vector<float> &b, double &err) {
    size_t written = 0;
    bool same = true;
    err = 0.0;
    for (size_t i = 0; i < a.size(); i++) {
      if (std::isnan(a[i]) != std::isnan(b[i])) same = false;
      if (std::isnan(a[i])) continue;
      written++;
      err = std::max(err, (double)std::fabs(a[i] - b[i]));
    }
    if (!same) err = INFINITY;
    return written;
  };

  // The shapes a round has: a block's cells from its first row's window start, its rows, and the ring's positions. A
  // decode's rows attend from lo + r; the masked shape's from lo + r * DF_SPLIT, so whole splits fall before a row's
  // window and its scores are all -INFINITY.
  struct Layout {
    const char *what;
    bool from_n;  // the block's last position is its last cell's, so its first row's lo is 0
    uint32_t pos;
    uint32_t spread;
  };
  const Layout layouts[] = {
      {"plain", true, 0, 1},   {"masked", true, 0, DF_SPLIT},
      {"ring end", false, DF_RING - 3, 1}, {"wrapped", false, DF_RING + 3, 1},
  };
  // A layout's block ends at its last layout position, or one cell before its first: n cells from lo = 0.
  const uint32_t cells[] = {1, 63, 64, 65, 512, 2048};
  const uint32_t widths[] = {1, 2, 6, 8};

  double worst = 0.0, worst_out = 0.0;
  size_t cases = 0;
  int failures = 0;
  for (const Layout &lay : layouts) {
    for (uint32_t n : cells) {
      for (uint32_t nb : widths) {
        if (nb > n) continue;
        if (n > 1 && n < nb) continue;
        const uint32_t pos = lay.from_n ? n - 1 : lay.pos;
        if (lay.from_n ? n < nb : pos + 1 < n) continue;
        if (!plan_of(hPlan, n, nb, pos, lay.spread)) continue;
        ze::List cl(rt, card, ze::List::immediate);
        cl.copy(dPlan, hPlan, sizeof(DraftPlan));
        cl.synchronize();
        std::vector<float> ref, ref_out, fork, fork_out;
        arm("qwen4exp_dflash", "df_attn", dPlan, ref, ref_out);
        arm("qwen4exp_dflash_alch", "df_attn_hpg", dPlan, fork, fork_out);
        double err, err_out;
        const size_t written = compare(ref, fork, err), merged = compare(ref_out, fork_out, err_out);
        cases++;
        worst = std::max(worst, err);
        worst_out = std::max(worst_out, err_out);
        if (written == 0 || merged == 0) {
          std::printf("FAIL %s n=%u nb=%u: the upstream kernel wrote %zu values and merged %zu\n", lay.what, n, nb,
                      written, merged);
          failures++;
        } else if (!(err < 1e-5) || !(err_out < 1e-5)) {
          std::printf("FAIL %s n=%u nb=%u: the splits differ by %.3e, their merge by %.3e\n", lay.what, n, nb, err,
                      err_out);
          failures++;
        }
      }
    }
  }
  std::printf("%zu shapes: the splits agree within %.3e, their merge within %.3e\n", cases, worst, worst_out);

  // The time: 200 launches in one list, five rounds, the kernel that went first alternating. The ratios are the
  // assertion, so the test runs alone (ctest's RUN_SERIAL): another process on the card moves them, as it moves
  // bf16_hpg_perf_test's.
  double least[9];
  for (double &v : least) v = 1e9;
  for (uint32_t n : {64u, 512u, 2048u}) {
    for (uint32_t nb : widths) {
      plan_of(hPlan, n, nb, n - 1, 1);
      ze::List cl(rt, card, ze::List::immediate);
      cl.copy(dPlan, hPlan, sizeof(DraftPlan));
      cl.synchronize();
      auto time_one = [&](const char *module, const char *name) {
        ze::List l(rt, card, ze::List::regular, false, false);
        for (uint32_t i = 0; i < 200; i++)
          l.launch(lp->get(card, module, name), {dQ, dK, dV, nq, nkv, dPlan, dPart}, nkv, rows, splits, DF_D);
        l.close();
        const auto t0 = Clock::now();
        l.execute();
        l.synchronize();
        return us_between(t0, Clock::now()) / 200.0;
      };
      for (uint32_t i = 0; i < 20; i++)
        up.launch(lp->get(card, "qwen4exp_dflash", "df_attn"), {dQ, dK, dV, nq, nkv, dPlan, dPart}, nkv, rows, splits,
                  DF_D);
      up.synchronize();
      std::vector<double> ref_us, fork_us;
      for (uint32_t round = 0; round < 5; round++) {
        const bool ref_first = round % 2 == 0;
        const double a = time_one("qwen4exp_dflash", "df_attn");
        const double b = time_one("qwen4exp_dflash_alch", "df_attn_hpg");
        (ref_first ? ref_us : fork_us).push_back(a);
        (ref_first ? fork_us : ref_us).push_back(b);
      }
      const double r = median(ref_us), f = median(fork_us), ratio = r / f;
      std::printf("n=%-5u nb=%u  %8.2f -> %8.2f us (%.2fx)%s\n", n, nb, r, f, ratio,
                  nb <= 6 ? "" : "  the width a client asking for seven drafts makes");
      if (nb <= 6) least[nb] = std::min(least[nb], ratio);
    }
  }
  for (uint32_t nb : widths) {
    if (nb > 6) continue;
    std::printf("least speedup at %u-row blocks: %.2fx (want %.2fx)\n", nb, least[nb], floor_for(nb));
    if (least[nb] < floor_for(nb)) {
      std::printf("FAIL nb=%u: the least speedup %.2fx is under %.2fx\n", nb, least[nb], floor_for(nb));
      failures++;
    }
  }
  if (failures) return 1;
  std::printf("PASS\n");
  return 0;
}
