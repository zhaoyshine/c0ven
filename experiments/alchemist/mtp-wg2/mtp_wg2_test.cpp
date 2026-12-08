// Experiment: the MTP's expert products (matvec.cl's moe_gate_up_g and moe_down_g) with two sub-groups a work-group,
// against the upstream four. Both outputs must match bit for bit; the MTP's launch shapes are timed.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "ggml.h"
#include "load/runs.h"
#include "moe_tile.h"
#include "quant.h"
#include "tests/test_util.h"
#include "ze/library.h"

using namespace engine;

namespace {

std::vector<uint8_t> quantize_a8(const std::vector<float> &x) {
  size_t K = x.size();
  std::vector<uint8_t> a(K + K / 8);
  for (size_t u = 0; u < K / 32; u++) {
    float amax = 0;
    for (int i = 0; i < 32; i++) amax = std::fmax(amax, std::fabs(x[32 * u + i]));
    float d = amax / 127.0f, id = d != 0 ? 1.0f / d : 0.0f;
    for (int i = 0; i < 32; i++) a[32 * u + i] = (uint8_t)(int8_t)std::round(x[32 * u + i] * id);
    std::memcpy(a.data() + K + 4 * u, &d, 4);
  }
  return a;
}

uint64_t align256(uint64_t x) { return (x + 255) & ~255ull; }

}  // namespace

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  const uint32_t card = 0;
  auto *grids = static_cast<uint8_t *>(rt.alloc_device(card, QGRID_BYTES));
  ze::List up(rt, card, ze::List::immediate);
  up.copy(grids, codebooks().data(), QGRID_BYTES);
  up.synchronize();

  // The MTP layer of docs/model/tensors-IQ3_S.json on two cards: an expert width of 320 a card, an embedding of 2,560
  // and 10 assignments a row. 16 cache slots and up to 3 draft rows.
  const uint32_t type = QT_IQ4_NL, EMBED = 2560, FF = 320, NSLOT = 16, USED = 10, WR = 3;
  const uint32_t qk = quant_block_values(type);
  std::mt19937 rng(4321);
  std::normal_distribution<float> normal(0.0f, 1.0f);

  const uint32_t bpr_gu = EMBED / qk, gu_blocks = FF * bpr_gu;
  const uint64_t gu_mat = align256(runs_bytes(type, gu_blocks)), gu_slot = 2 * gu_mat, gu_up = gu_mat;
  const uint32_t bpr_dn = FF / qk, dn_blocks = EMBED * bpr_dn;
  const uint64_t dn_mat = align256(runs_bytes(type, dn_blocks));

  std::vector<uint8_t> gu_host(NSLOT * gu_slot), dn_host(NSLOT * dn_mat);
  for (uint32_t e = 0; e < NSLOT; e++) {
    std::vector<uint8_t> gb = test::random_blocks(type, gu_blocks, rng);
    to_runs(type, {{gb.data(), (uint64_t)bpr_gu * quant_block_bytes(type), 0, FF, 0, bpr_gu}}, gu_host.data() + e * gu_slot);
    std::vector<uint8_t> ub = test::random_blocks(type, gu_blocks, rng);
    to_runs(type, {{ub.data(), (uint64_t)bpr_gu * quant_block_bytes(type), 0, FF, 0, bpr_gu}},
            gu_host.data() + e * gu_slot + gu_up);
    std::vector<uint8_t> db = test::random_blocks(type, dn_blocks, rng);
    to_runs(type, {{db.data(), (uint64_t)bpr_dn * quant_block_bytes(type), 0, EMBED, 0, bpr_dn}},
            dn_host.data() + e * dn_mat);
  }

  std::vector<uint8_t> xa, ha;
  const uint32_t gu_stride = EMBED + EMBED / 8, dn_stride = FF + FF / 8;
  for (uint32_t t = 0; t < WR; t++) {
    std::vector<float> x(EMBED);
    for (auto &v : x) v = normal(rng);
    auto a = quantize_a8(x);
    xa.insert(xa.end(), a.begin(), a.end());
    std::vector<float> h(FF);
    for (auto &v : h) v = normal(rng) * 0.1f;
    auto b = quantize_a8(h);
    ha.insert(ha.end(), b.begin(), b.end());
  }

  std::vector<MoeGroup> groups;
  for (uint32_t m = 0; m < WR * USED; m++) {
    const uint32_t e = m % 3;  // three experts' slots, so a group fills and splits at MOE_GROUP_MAX
    MoeGroup *g = nullptr;
    for (auto &cand : groups)
      if (cand.slot == (int32_t)e && cand.n < MOE_GROUP_MAX) g = &cand;
    if (!g) {
      MoeGroup G;
      std::memset(&G, 0, sizeof G);
      G.slot = (int32_t)e;
      groups.push_back(G);
      g = &groups.back();
    }
    g->asg[g->n++] = m;
  }
  const uint32_t ng = (uint32_t)groups.size();

  auto *gu_cache = static_cast<uint8_t *>(rt.alloc_device(card, gu_host.size()));
  auto *dn_cache = static_cast<uint8_t *>(rt.alloc_device(card, dn_host.size()));
  auto *dA = static_cast<uint8_t *>(rt.alloc_device(card, xa.size()));
  auto *dH = static_cast<uint8_t *>(rt.alloc_device(card, ha.size()));
  auto *dG = static_cast<MoeGroup *>(rt.alloc_device(card, ng * sizeof(MoeGroup)));
  auto *dN = static_cast<uint32_t *>(rt.alloc_device(card, 4));
  up.copy(gu_cache, gu_host.data(), gu_host.size());
  up.copy(dn_cache, dn_host.data(), dn_host.size());
  up.copy(dA, xa.data(), xa.size());
  up.copy(dH, ha.data(), ha.size());
  up.copy(dG, groups.data(), ng * sizeof(MoeGroup));
  up.copy(dN, &ng, 4);
  up.synchronize();

  const size_t gu_out = (size_t)WR * USED * FF, dn_out = (size_t)WR * USED * EMBED;
  auto *gu_old = static_cast<float *>(rt.alloc_host(gu_out * 4));
  auto *gu_new = static_cast<float *>(rt.alloc_host(gu_out * 4));
  auto *dn_old = static_cast<float *>(rt.alloc_host(dn_out * 4));
  auto *dn_new = static_cast<float *>(rt.alloc_host(dn_out * 4));

  auto launch_gu = [&](ze::List &l, const std::string &mod, uint32_t gx, uint32_t lx, float *y) {
    l.launch(lib.get(card, mod, "moe_gate_up_g"),
             {gu_cache, gu_slot, dG, dN, FF, bpr_gu, gu_up, dA, EMBED, gu_stride, USED, y, grids}, gx, WR * USED, 1, lx);
  };
  auto launch_dn = [&](ze::List &l, const std::string &mod, uint32_t gx, uint32_t lx, float *y) {
    l.launch(lib.get(card, mod, "moe_down_g"),
             {dn_cache, dn_mat, dG, dN, EMBED, bpr_dn, (uint64_t)0, dH, FF, dn_stride, y, grids}, gx, WR * USED, 1, lx);
  };

  std::fill(gu_old, gu_old + gu_out, NAN);
  std::fill(gu_new, gu_new + gu_out, NAN);
  std::fill(dn_old, dn_old + dn_out, NAN);
  std::fill(dn_new, dn_new + dn_out, NAN);
  launch_gu(up, "matvec_iq4_nl_l16", (FF + 3) / 4, 64, gu_old);
  launch_gu(up, "matvec_iq4_nl_l16_wg2", (FF + 1) / 2, 32, gu_new);
  launch_dn(up, "matvec_iq4_nl_l4", (EMBED + 15) / 16, 64, dn_old);
  launch_dn(up, "matvec_iq4_nl_l4_wg2", (EMBED + 7) / 8, 32, dn_new);
  up.synchronize();
  const bool gu_same = std::memcmp(gu_old, gu_new, gu_out * 4) == 0;
  const bool dn_same = std::memcmp(dn_old, dn_new, dn_out * 4) == 0;
  std::printf("mtp_wg2 gate/up: %s (%zu values), down: %s (%zu values)\n", gu_same ? "same" : "DIFFER", gu_out,
              dn_same ? "same" : "DIFFER", dn_out);

  auto bench = [&](auto &&launch, const std::string &mod, uint32_t gx, uint32_t lx, float *y) {
    const uint32_t iters = 64, reps = 7;
    double best = 1e30;
    for (uint32_t r = 0; r < reps; r++) {
      ze::List l(rt, card, ze::List::regular, false, false);
      for (uint32_t i = 0; i < iters; i++) launch(l, mod, gx, lx, y);
      l.close();
      auto t0 = std::chrono::steady_clock::now();
      l.execute();
      l.synchronize();
      auto t1 = std::chrono::steady_clock::now();
      best = std::min(best, std::chrono::duration<double, std::micro>(t1 - t0).count() / iters);
    }
    return best;
  };
  const double gu_four = bench(launch_gu, "matvec_iq4_nl_l16", (FF + 3) / 4, 64, gu_new);
  const double gu_two = bench(launch_gu, "matvec_iq4_nl_l16_wg2", (FF + 1) / 2, 32, gu_new);
  const double dn_four = bench(launch_dn, "matvec_iq4_nl_l4", (EMBED + 15) / 16, 64, dn_new);
  const double dn_two = bench(launch_dn, "matvec_iq4_nl_l4_wg2", (EMBED + 7) / 8, 32, dn_new);
  std::printf("mtp_wg2 perf gate/up: four %.3f us, two %.3f us, %.2fx\n", gu_four, gu_two, gu_four / gu_two);
  std::printf("mtp_wg2 perf down:    four %.3f us, two %.3f us, %.2fx\n", dn_four, dn_two, dn_four / dn_two);

  int failures = !gu_same + !dn_same;
  for (void *p : {(void *)grids, (void *)gu_cache, (void *)dn_cache, (void *)dA, (void *)dH, (void *)dG, (void *)dN,
                  (void *)gu_old, (void *)gu_new, (void *)dn_old, (void *)dn_new})
    rt.free(p);
  if (failures) return 1;
  std::printf("mtp_wg2_test: ok\n");
  return 0;
}
