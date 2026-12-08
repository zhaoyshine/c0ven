// Experiment: router_group's 10 KB jobs->x store, isolated and in the real W=1 kernel with host and device jobs.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "moe_tile.h"
#include "models/qwen4exp/kernel_sizes.h"
#include "models/qwen4exp/layout.h"
#include "step.h"
#include "tests/test_util.h"
#include "ze/library.h"

using namespace engine;

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  const uint32_t card = 0;
  ze::List up(rt, card, ze::List::immediate);
  int failures = 0;

  const uint32_t bytes = Q_EMBD * 4;
  std::mt19937 rng(20261208);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<float> x(Q_EMBD);
  for (auto &v : x) v = normal(rng);
  std::vector<uint8_t> ff(bytes, 0xff);

  auto *dX = static_cast<float *>(rt.alloc_device(card, bytes));
  auto *dDst = static_cast<float *>(rt.alloc_device(card, bytes));
  auto *dTile = static_cast<float *>(rt.alloc_device(card, bytes));
  auto *hJobs = static_cast<MissJob *>(rt.alloc_host(sizeof(MissJob)));
  auto *dJobs = static_cast<MissJob *>(rt.alloc_device(card, sizeof(MissJob)));
  auto *hOut = static_cast<float *>(rt.alloc_host(bytes));
  std::memset(hJobs, 0, sizeof(MissJob));
  up.copy(dX, x.data(), bytes);
  up.synchronize();

  auto launch_host = [&](ze::List &l, const char *mod, uint32_t lx) {
    l.launch(lib.get(card, mod, "pcie_store_host"), {dX, hJobs}, 1, 1, 1, lx);
  };
  auto launch_dev = [&](ze::List &l, const char *mod, uint32_t lx, float *dst) {
    l.launch(lib.get(card, mod, "pcie_store_dev"), {dX, dst}, 1, 1, 1, lx);
  };
  auto check_device = [&](const char *mod, uint32_t lx) {
    up.copy(dDst, ff.data(), bytes);
    launch_dev(up, mod, lx, dDst);
    up.copy(hOut, dDst, bytes);
    up.synchronize();
    return std::memcmp(hOut, x.data(), bytes) == 0;
  };
  auto check_spread = [&]() {
    up.copy(dTile, ff.data(), bytes);
    up.launch(lib.get(card, "pcie_store", "pcie_store_spread"), {dX, dTile}, 80, 1, 1, 128);
    up.copy(hOut, dTile, bytes);
    up.synchronize();
    return std::memcmp(hOut, x.data(), bytes) == 0;
  };

  up.copy(hJobs->x, ff.data(), bytes);
  launch_host(up, "pcie_store", 128);
  up.synchronize();
  const bool host128_ok = std::memcmp(hJobs->x, x.data(), bytes) == 0;
  up.copy(hJobs->x, ff.data(), bytes);
  launch_host(up, "pcie_store_w16", 256);
  up.synchronize();
  const bool host256_ok = std::memcmp(hJobs->x, x.data(), bytes) == 0;
  const bool dev128_ok = check_device("pcie_store", 128);
  const bool dev256_ok = check_device("pcie_store_w16", 256);
  const bool spread_ok = check_spread();
  std::printf("router_group pcie write correctness: host lx=128 %s, host lx=256 %s, dev lx=128 %s, dev lx=256 %s, spread %s\n",
              host128_ok ? "same" : "DIFFER", host256_ok ? "same" : "DIFFER", dev128_ok ? "same" : "DIFFER",
              dev256_ok ? "same" : "DIFFER", spread_ok ? "same" : "DIFFER");
  failures += !host128_ok + !host256_ok + !dev128_ok + !dev256_ok + !spread_ok;

  auto run = [](ze::List &a) {
    auto t0 = std::chrono::steady_clock::now();
    a.execute();
    a.synchronize();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
  };
  auto run2 = [](ze::List &a, ze::List &b) {
    auto t0 = std::chrono::steady_clock::now();
    a.execute();
    b.execute();
    a.synchronize();
    b.synchronize();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
  };
  auto time = [&](auto &&once) {
    const uint32_t iters = 64, reps = 7;
    double best = 1e30;
    for (uint32_t r = 0; r < reps; r++) best = std::min(best, once(iters) / iters);
    return best;
  };

  const double host128 = time([&](uint32_t iters) {
    ze::List l(rt, card, ze::List::regular, false, false);
    for (uint32_t i = 0; i < iters; i++) launch_host(l, "pcie_store", 128);
    l.close();
    return run(l);
  });
  const double host256 = time([&](uint32_t iters) {
    ze::List l(rt, card, ze::List::regular, false, false);
    for (uint32_t i = 0; i < iters; i++) launch_host(l, "pcie_store_w16", 256);
    l.close();
    return run(l);
  });
  const double dev128 = time([&](uint32_t iters) {
    ze::List l(rt, card, ze::List::regular, false, false);
    for (uint32_t i = 0; i < iters; i++) launch_dev(l, "pcie_store", 128, dJobs->x);
    l.close();
    return run(l);
  });
  const double dev256 = time([&](uint32_t iters) {
    ze::List l(rt, card, ze::List::regular, false, false);
    for (uint32_t i = 0; i < iters; i++) launch_dev(l, "pcie_store_w16", 256, dJobs->x);
    l.close();
    return run(l);
  });
  const double dev_copy = time([&](uint32_t iters) {
    ze::List l(rt, card, ze::List::regular, false, false);
    ze::List c(rt, card, ze::List::regular, true, false);
    for (uint32_t i = 0; i < iters; i++) {
      launch_dev(l, "pcie_store", 128, dJobs->x);
      c.copy(hJobs->x, dJobs->x, bytes);
    }
    l.close();
    c.close();
    return run2(l, c);
  });
  const double copy_only = time([&](uint32_t iters) {
    ze::List c(rt, card, ze::List::regular, true, false);
    for (uint32_t i = 0; i < iters; i++) c.copy(hJobs->x, dJobs->x, bytes);
    c.close();
    return run(c);
  });
  const double spread = time([&](uint32_t iters) {
    ze::List l(rt, card, ze::List::regular, false, false);
    for (uint32_t i = 0; i < iters; i++)
      l.launch(lib.get(card, "pcie_store", "pcie_store_spread"), {dX, dTile}, 80, 1, 1, 128);
    l.close();
    return run(l);
  });

  auto report = [&](const char *what, double us) {
    std::printf("router_group pcie write %-22s %7.3f us, 48x %6.3f ms, %.2fx\n", what, us, us * 48 / 1000.0,
                host128 / us);
  };
  report("host gx=1 lx=128", host128);
  report("host gx=1 lx=256", host256);
  report("dev gx=1 lx=128", dev128);
  report("dev gx=1 lx=256", dev256);
  report("dev lx=128 + copy", dev_copy);
  report("copy 10KB only", copy_only);
  report("spread gx=80 lx=128", spread);

  const uint32_t experts = 512, rlx = 128;
  const char *rmod = "qwen4exp_r8";
  const uint32_t group_bytes = Q_USED * sizeof(MoeGroup);
  std::vector<float> rl(experts + 1), rx(Q_EMBD);
  std::vector<int32_t> slot_map(experts);
  for (auto &v : rl) v = normal(rng);
  for (auto &v : rx) v = normal(rng);
  for (uint32_t e = 0; e < experts; e++) slot_map[e] = e < 16 ? (int32_t)e : -1;
  StepPlan plan;
  std::memset(&plan, 0, sizeof(plan));
  plan.nrows = 1;
  plan.step = 1;

  auto *dPlan = static_cast<StepPlan *>(rt.alloc_device(card, sizeof(StepPlan)));
  auto *dRl = static_cast<float *>(rt.alloc_device(card, (experts + 1) * 4));
  auto *dSlotMap = static_cast<int32_t *>(rt.alloc_device(card, experts * 4));
  auto *dRx = static_cast<float *>(rt.alloc_device(card, bytes));
  auto *dIds = static_cast<int32_t *>(rt.alloc_device(card, Q_USED * 4));
  auto *dWr = static_cast<float *>(rt.alloc_device(card, Q_USED * 4));
  auto *dSlots = static_cast<int32_t *>(rt.alloc_device(card, Q_USED * 4));
  auto *dNmiss = static_cast<uint32_t *>(rt.alloc_device(card, 4));
  auto *dGroups = static_cast<MoeGroup *>(rt.alloc_device(card, group_bytes));
  auto *dNg = static_cast<uint32_t *>(rt.alloc_device(card, 4));
  auto *hDevJobs = static_cast<MissJob *>(rt.alloc_host(sizeof(MissJob)));
  auto *hIds = static_cast<int32_t *>(rt.alloc_host(Q_USED * 4));
  auto *hW = static_cast<float *>(rt.alloc_host(Q_USED * 4));
  auto *hSlots = static_cast<int32_t *>(rt.alloc_host(Q_USED * 4));
  auto *hNmiss = static_cast<uint32_t *>(rt.alloc_host(4));
  auto *hGroups = static_cast<MoeGroup *>(rt.alloc_host(group_bytes));
  auto *hNg = static_cast<uint32_t *>(rt.alloc_host(4));
  std::vector<uint8_t> zeros(group_bytes, 0);
  std::memset(hJobs, 0, sizeof(MissJob));
  std::memset(hDevJobs, 0, sizeof(MissJob));
  up.copy(dPlan, &plan, sizeof(StepPlan));
  up.copy(dRl, rl.data(), (experts + 1) * 4);
  up.copy(dSlotMap, slot_map.data(), experts * 4);
  up.copy(dRx, rx.data(), bytes);
  up.copy(dJobs, hDevJobs, sizeof(MissJob));
  up.synchronize();

  auto launch_router = [&](ze::List &l, MissJob *jobs) {
    l.launch(lib.get(card, rmod, "router_group"),
             {dRl, dSlotMap, dRx, dIds, dWr, dSlots, dNmiss, jobs, dPlan, dGroups, dNg}, 1, 1, 1, rlx);
  };
  auto read_out = [&]() {
    up.copy(hIds, dIds, Q_USED * 4);
    up.copy(hW, dWr, Q_USED * 4);
    up.copy(hSlots, dSlots, Q_USED * 4);
    up.copy(hNmiss, dNmiss, 4);
    up.copy(hNg, dNg, 4);
    up.copy(hGroups, dGroups, group_bytes);
    up.synchronize();
  };

  up.copy(dGroups, zeros.data(), group_bytes);
  launch_router(up, hJobs);
  up.synchronize();
  read_out();
  std::vector<int32_t> ids0(hIds, hIds + Q_USED), slots0(hSlots, hSlots + Q_USED);
  std::vector<float> w0(hW, hW + Q_USED);
  const uint32_t nmiss0 = *hNmiss, ngroups0 = *hNg;
  std::vector<MoeGroup> groups0(hGroups, hGroups + Q_USED);
  MissJob job0 = *hJobs;

  up.copy(dJobs, hDevJobs, sizeof(MissJob));
  up.copy(dGroups, zeros.data(), group_bytes);
  launch_router(up, dJobs);
  up.synchronize();
  read_out();
  up.copy(hDevJobs, dJobs, sizeof(MissJob));
  up.synchronize();
  const std::vector<int32_t> ids1(hIds, hIds + Q_USED), slots1(hSlots, hSlots + Q_USED);
  const std::vector<float> w1(hW, hW + Q_USED);
  const uint32_t nmiss1 = *hNmiss, ngroups1 = *hNg;
  const std::vector<MoeGroup> groups1(hGroups, hGroups + Q_USED);

  const bool router_ok = std::memcmp(ids0.data(), ids1.data(), Q_USED * 4) == 0 &&
                         std::memcmp(slots0.data(), slots1.data(), Q_USED * 4) == 0 &&
                         std::memcmp(w0.data(), w1.data(), Q_USED * 4) == 0 && nmiss0 == nmiss1 &&
                         ngroups0 == ngroups1 && std::memcmp(groups0.data(), groups1.data(), group_bytes) == 0 &&
                         std::memcmp(&job0, hDevJobs, sizeof(MissJob)) == 0 &&
                         std::memcmp(hJobs->x, rx.data(), bytes) == 0;
  std::printf("router_group jobs: host/device %s, nmiss %u, ngroups %u, seq %u\n", router_ok ? "same" : "DIFFER",
              nmiss0, ngroups0, job0.seq);
  failures += !router_ok;

  const double router_host = time([&](uint32_t iters) {
    ze::List l(rt, card, ze::List::regular, false, false);
    for (uint32_t i = 0; i < iters; i++) launch_router(l, hJobs);
    l.close();
    return run(l);
  });
  const double router_dev = time([&](uint32_t iters) {
    ze::List l(rt, card, ze::List::regular, false, false);
    for (uint32_t i = 0; i < iters; i++) launch_router(l, dJobs);
    l.close();
    return run(l);
  });
  std::printf("router_group W=1 gx=1 lx=%u: host jobs %.3f us, device jobs %.3f us, %.2fx\n", rlx, router_host,
              router_dev, router_host / router_dev);
  std::printf("router_group 48 launches: host %.3f ms, device %.3f ms, delta %.3f ms\n", router_host * 48 / 1000.0,
              router_dev * 48 / 1000.0, (router_host - router_dev) * 48 / 1000.0);

  for (void *p : {(void *)dX, (void *)dDst, (void *)dTile, (void *)hJobs, (void *)dJobs, (void *)hOut,
                  (void *)dPlan, (void *)dRl, (void *)dSlotMap, (void *)dRx, (void *)dIds, (void *)dWr, (void *)dSlots,
                  (void *)dNmiss, (void *)dGroups, (void *)dNg, (void *)hDevJobs, (void *)hIds, (void *)hW,
                  (void *)hSlots, (void *)hNmiss, (void *)hGroups, (void *)hNg})
    rt.free(p);
  if (failures) return 1;
  std::printf("pcie_store_test: ok\n");
  return 0;
}
