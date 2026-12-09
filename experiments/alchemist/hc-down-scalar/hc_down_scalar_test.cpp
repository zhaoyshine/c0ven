#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "models/qwen4exp/kernel_sizes.h"
#include "step.h"
#include "tests/test_util.h"
#include "ze/library.h"

using namespace engine;

namespace {

uint16_t to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return (uint16_t)((u + (0x7fffu + ((u >> 16) & 1))) >> 16);
}

uint32_t fbits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

uint32_t ordered(uint32_t u) { return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }

struct Diff {
  size_t count = 0;
  uint32_t max_ulp = 0;
};

Diff compare_f32(const std::vector<float> &a, const std::vector<float> &b) {
  Diff d;
  for (size_t i = 0; i < a.size(); i++) {
    if (std::memcmp(&a[i], &b[i], 4) == 0) continue;
    d.count++;
    const uint32_t x = ordered(fbits(a[i])), y = ordered(fbits(b[i]));
    const uint32_t u = x > y ? x - y : y - x;
    if (u > d.max_ulp) d.max_ulp = u;
  }
  return d;
}

size_t diff_count_u16(const std::vector<uint16_t> &a, const std::vector<uint16_t> &b) {
  size_t n = 0;
  for (size_t i = 0; i < a.size(); i++) n += a[i] != b[i];
  return n;
}

struct Variant {
  std::string name;
  std::function<void(ze::List &, float *, uint16_t *)> run;
  bool must_match;
};

}

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  const uint32_t card = 0;
  ze::List L(rt, card, ze::List::immediate);
  int failures = 0;

  const uint32_t N = Q_HC_LR + Q_HC, K = Q_HC * Q_EMBD, post = Q_HC_LR, ksplit = 8, max_rows = STEP_MAX_ROWS;
  const uint32_t mode = 1;
  const float scale = 0.25f;
  const uint32_t gx = (N + 15) / 16, lx = 16 * ksplit;
  const uint32_t lanes = rt.cards()[card].is_hpg() ? 8 : 16;
  const uint32_t ntiles = gx * 16 / lanes, ksteps = K / 16;

  std::mt19937 rng(20261209);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<uint16_t> W((size_t)N * K), xb((size_t)max_rows * K);
  std::vector<float> xf((size_t)max_rows * K);
  for (auto &v : W) v = to_bf16(normal(rng) * 0.05f);
  for (auto &v : xf) v = normal(rng);
  for (size_t i = 0; i < xf.size(); i++) xb[i] = to_bf16(xf[i]);

  std::vector<uint32_t> packed((size_t)ntiles * ksteps * lanes * 8, 0);
  for (uint32_t tile = 0; tile < ntiles; tile++)
    for (uint32_t ks = 0; ks < ksteps; ks++)
      for (uint32_t lane = 0; lane < lanes; lane++) {
        const uint32_t n = tile * lanes + lane;
        if (n >= N) continue;
        for (uint32_t j = 0; j < 8; j++) {
          const uint32_t lo = W[(size_t)n * K + ks * 16 + 2 * j];
          const uint32_t hi = W[(size_t)n * K + ks * 16 + 2 * j + 1];
          packed[((size_t)(tile * ksteps + ks) * 8 + j) * lanes + lane] = lo | (hi << 16);
        }
      }

  auto *plan = static_cast<StepPlan *>(rt.alloc_host(sizeof(StepPlan)));
  std::memset(plan, 0, sizeof(StepPlan));
  auto *dPlan = static_cast<StepPlan *>(rt.alloc_device(card, sizeof(StepPlan)));
  auto *dW = static_cast<uint16_t *>(rt.alloc_device(card, W.size() * 2));
  auto *dWp = static_cast<uint32_t *>(rt.alloc_device(card, packed.size() * 4));
  auto *dXb = static_cast<uint16_t *>(rt.alloc_device(card, xb.size() * 2));
  auto *dPart = static_cast<float *>(rt.alloc_device(card, (size_t)ksplit * max_rows * N * 4));
  auto *dY = static_cast<float *>(rt.alloc_device(card, (size_t)max_rows * N * 4));
  auto *dYb = static_cast<uint16_t *>(rt.alloc_device(card, (size_t)max_rows * post * 2));
  L.copy(dW, W.data(), W.size() * 2);
  L.copy(dWp, packed.data(), packed.size() * 4);
  L.copy(dXb, xb.data(), xb.size() * 2);
  L.synchronize();

  const uint32_t tasks = N * ksplit;
  auto ref = [&](ze::List &l, float *y, uint16_t *yb) {
    l.launch(lib.get(card, "common", "mv_xmx_bf16"),
             {dW, N, K, K, dXb, &dPlan->nrows, y, N, mode, scale, post, ksplit, yb}, gx, 1, 1, lx);
  };
  auto dpas = [&](uint32_t ks) {
    return [&, ks](ze::List &l, float *y, uint16_t *yb) {
      l.launch(lib.get(card, "hc_down_dpas", "hc_down_dpas"),
               {dW, N, K, K, dXb, &dPlan->nrows, y, N, mode, scale, post, ks, yb}, gx, 1, 1, 16 * ks);
    };
  };
  auto v1 = [&](uint32_t depth) {
    return [&, depth](ze::List &l, float *y, uint16_t *yb) {
      const char *mod = depth == 1 ? "hc_down_v1_p1" : depth == 2 ? "hc_down_v1_p2" : "hc_down_v1_p4";
      l.launch(lib.get(card, mod, "hc_down_v1"),
               {dW, N, K, K, dXb, &dPlan->nrows, y, N, mode, scale, post, ksplit, yb}, gx, 1, 1, lx);
    };
  };
  auto partial = [&](const char *mod, const char *kernel) {
    return [&, mod, kernel](ze::List &l, float *y, uint16_t *yb) {
      l.launch(lib.get(card, mod, kernel), {dW, N, K, dXb, &dPlan->nrows, dPart, ksplit}, (tasks + 127) / 128, 1, 1,
               128);
      l.launch(lib.get(card, "hc_down_reduce", "hc_down_part_reduce"),
               {dPart, N, &dPlan->nrows, N, mode, scale, post, ksplit, y, yb}, (N + 63) / 64, 1, 1, 64);
    };
  };
  auto v4 = [&](const char *mod) {
    return [&, mod](ze::List &l, float *y, uint16_t *yb) {
      l.launch(lib.get(card, mod, "hc_down_v4"), {dW, N, K, dXb, &dPlan->nrows, dPart, ksplit}, (tasks + 7) / 8, 1, 1,
               128);
      l.launch(lib.get(card, "hc_down_reduce", "hc_down_part_reduce"),
               {dPart, N, &dPlan->nrows, N, mode, scale, post, ksplit, y, yb}, (N + 63) / 64, 1, 1, 64);
    };
  };

  const std::vector<Variant> variants = {
      {"production", ref, true},
      {"dpas k8", dpas(8), true},
      {"v1 pipe1", v1(1), true},
      {"v1 pipe2", v1(2), true},
      {"v1 pipe4", v1(4), true},
      {"v2 k16", dpas(16), false},
      {"v2 k32", dpas(32), false},
      {"v3 scalar", partial("hc_down_v3", "hc_down_v3"), false},
      {"v4 seq", v4("hc_down_v4_seq"), false},
      {"v4 tree", v4("hc_down_v4_tree"), false},
      {"v4 quad", v4("hc_down_v4_quad"), false},
      {"v4 8x8", v4("hc_down_v4_8x8"), false},
      {"v5 packed", [&](ze::List &l, float *y, uint16_t *yb) {
         l.launch(lib.get(card, "hc_down_v5", "hc_down_v5"),
                  {dWp, N, K, K, dXb, &dPlan->nrows, y, N, mode, scale, post, ksplit, yb}, gx, 1, 1, lx);
       }, true},
  };

  for (uint32_t ntok : {1u, 8u}) {
    plan->nrows = ntok;
    L.copy(dPlan, plan, sizeof(StepPlan));
    L.synchronize();
    const size_t ny = (size_t)ntok * N, nyb = (size_t)ntok * post;
    std::vector<float> refy(ny), y(ny);
    std::vector<uint16_t> refyb(nyb), yb(nyb);
    auto capture = [&](const std::function<void(ze::List &, float *, uint16_t *)> &fn, std::vector<float> &out,
                       std::vector<uint16_t> &outb) {
      out.assign(ny, NAN);
      outb.assign(nyb, 0xffff);
      L.copy(dY, out.data(), ny * 4);
      L.copy(dYb, outb.data(), nyb * 2);
      fn(L, dY, dYb);
      L.copy(out.data(), dY, ny * 4);
      L.copy(outb.data(), dYb, nyb * 2);
      L.synchronize();
    };
    capture(ref, refy, refyb);
    std::printf("hc_down_scalar ntok=%u\n", ntok);
    std::printf("%-12s %-28s %10s %8s\n", "variant", "bits", "us", "vs prod");
    bool v4_match = false;
    double prod_us = 0.0;
    for (const Variant &v : variants) {
      capture(v.run, y, yb);
      const Diff d = compare_f32(refy, y);
      const size_t db = diff_count_u16(refyb, yb);
      const bool same = d.count == 0 && db == 0;
      char bits[48];
      if (same) {
        std::snprintf(bits, sizeof bits, "same");
      } else {
        std::snprintf(bits, sizeof bits, "DIFF y%zu ulp%u yb%zu", d.count, d.max_ulp, db);
      }
      const uint32_t iters = 64, reps = 7;
      v.run(L, dY, dYb);
      L.synchronize();
      std::vector<double> times;
      for (uint32_t r = 0; r < reps; r++) {
        ze::List l(rt, card, ze::List::immediate);
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t i = 0; i < iters; i++) v.run(l, dY, dYb);
        l.synchronize();
        const auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / iters);
      }
      std::sort(times.begin(), times.end());
      const double us = times[reps / 2];
      if (v.name == "production") prod_us = us;
      std::printf("%-12s %-28s %10.2f %7.2fx\n", v.name.c_str(), bits, us, prod_us > 0.0 ? prod_us / us : 0.0);
      if (v.must_match && !same) failures++;
      if (v.name.rfind("v4 ", 0) == 0 && same) v4_match = true;
    }
    if (!v4_match) std::printf("v4: no reduce order reproduces the DPAS bits\n");
  }

  for (void *p : {(void *)plan, (void *)dPlan, (void *)dW, (void *)dWp, (void *)dXb, (void *)dPart, (void *)dY,
                  (void *)dYb})
    rt.free(p);
  if (failures) return 1;
  std::printf("hc_down_scalar_test: ok\n");
  return 0;
}
