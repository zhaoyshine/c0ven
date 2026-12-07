#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <vector>

#include "ggml.h"
#include "load/gguf.h"
#include "load/runs.h"
#include "models/qwen4exp/alchemist/pref.h"
#include "models/qwen4exp/model_impl.h"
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

std::string lower(std::string s) {
  for (auto &c : s) c = (char)std::tolower(c);
  return s;
}

uint64_t align256(uint64_t x) { return (x + 255) & ~255ull; }

uint64_t fnv1a(const void *p, size_t n) {
  uint64_t h = 1469598103934665603ull;
  const auto *b = static_cast<const unsigned char *>(p);
  for (size_t i = 0; i < n; i++) {
    h ^= b[i];
    h *= 1099511628211ull;
  }
  return h;
}

uint32_t bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

double a8_value(const std::vector<uint8_t> &a, size_t K, size_t i) {
  float d;
  std::memcpy(&d, a.data() + K + 4 * (i / 32), 4);
  return (double)d * (int8_t)a[i];
}

double swiglu(double g, double u, double L) {
  if (L > 0) {
    g = std::min(g, L);
    u = std::clamp(u, -L, L);
  }
  return g / (1 + std::exp(-g)) * u;
}

}  // namespace

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  std::string path = test::model_path();
  std::unique_ptr<GgufModel> model;
  if (path.empty())
    std::printf("model not found under FLASH_MODEL_DIR: the file's experts not checked\n");
  else
    model = std::make_unique<GgufModel>(path);
  ze::Runtime rt;
  ze::Library lib(rt);
  const uint32_t card = 0;
  int failures = 0;

  {
    bool ok = !alchemist_pref_parse(nullptr) && !alchemist_pref_parse("") && !alchemist_pref_parse("0") &&
              alchemist_pref_parse("1") && alchemist_pref_parse("yes");
    ok = ok && alchemist_pref_on() == alchemist_pref_parse(std::getenv("ALCHEMIST_PREF_ON"));
    if (!ok) {
      std::printf("FAIL alchemist_pref_on\n");
      failures++;
    }
    const uint32_t all_types[] = {QT_IQ2_S, QT_IQ3_XXS, QT_IQ3_S, QT_IQ4_XS, QT_IQ2_XXS, QT_IQ2_XS, QT_IQ1_S,
                                  QT_IQ1_M, QT_Q2_K, QT_IQ4_NL, QT_Q2_0, QT_Q8_0, QT_Q5_1};
    for (bool down : {false, true})
      for (uint32_t type : all_types)
        for (uint32_t W : {1u, 2u, 3u, 4u, 6u, 8u}) {
          const std::string got = qwen4exp::detail::moe_module(type, W, down);
          if (got.empty()) continue;
          const std::string base = lower(std::string("moe_") + ggml_type_label(type) + "_g" + std::to_string(W));
          const std::string want = alchemist_pref_on() ? base + "_alch" : base;
          if (got != want) {
            std::printf("FAIL moe_module %s, want %s\n", got.c_str(), want.c_str());
            failures++;
            continue;
          }
          try {
            lib.get(card, got, down ? "moe_down_g" : "moe_gate_up_g");
          } catch (...) {
            std::printf("FAIL moe_module load %s\n", got.c_str());
            failures++;
          }
        }
    if (!qwen4exp::detail::moe_module(QT_Q4_0, 8, false).empty()) {
      std::printf("FAIL moe_module QT_Q4_0 is not empty\n");
      failures++;
    }
  }

  auto *grids = static_cast<uint8_t *>(rt.alloc_device(card, QGRID_BYTES));
  ze::List up(rt, card, ze::List::immediate);
  up.copy(grids, codebooks().data(), QGRID_BYTES);
  up.synchronize();

  const uint32_t E = 16, PER = 10, EMBD = 2560, FF = 320, FF_RANDOM = 512, GU_ROWS = 320, DOWN_ROWS = 2500;
  std::mt19937 rng(4321);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  for (bool down : {false, true}) {
    std::vector<uint32_t> types = down ? std::vector<uint32_t>{QT_IQ4_NL, QT_Q2_0, QT_Q8_0, QT_Q2_K, QT_Q5_1}
                                       : std::vector<uint32_t>{QT_IQ2_S, QT_IQ3_XXS, QT_IQ3_S, QT_IQ4_XS, QT_IQ2_XXS,
                                                               QT_IQ2_XS, QT_IQ1_S, QT_IQ1_M, QT_Q2_K};
    for (uint32_t type : types) {
      for (bool random : {true, false}) {
        const GgufTensor *g = nullptr, *u = nullptr;
        for (uint32_t l = 0; !random && model && !g &&
                             model->tensors().count("blk." + std::to_string(l) + ".ffn_gate_exps.weight");
             l++) {
          std::string b = "blk." + std::to_string(l) + ".";
          const GgufTensor &t = model->tensor(b + (down ? "ffn_down_exps.weight" : "ffn_gate_exps.weight"));
          if (t.type == type) {
            g = &t;
            u = down ? nullptr : &model->tensor(b + "ffn_up_exps.weight");
          }
        }
        if (!random && !g) {
          if (model)
            std::printf("%-5s %-8s no experts of the type in this file, skipped\n", down ? "down" : "gate",
                        ggml_type_label(type));
          continue;
        }
        const uint32_t rows = down ? DOWN_ROWS : GU_ROWS, K = down ? (random ? FF_RANDOM : FF) : EMBD;
        const uint32_t bpr = K / quant_block_values(type);
        const uint64_t n = (uint64_t)rows * bpr, mat = align256(runs_bytes(type, n));
        const uint64_t slot_bytes = down ? mat : 2 * mat, up_off = mat;
        std::vector<uint8_t> host(E * slot_bytes);
        for (uint32_t e = 0; e < E; e++) {
          uint8_t *s = host.data() + e * slot_bytes;
          if (random) {
            const uint64_t rb = (uint64_t)bpr * quant_block_bytes(type);
            std::vector<uint8_t> gb = test::random_blocks(type, n, rng);
            to_runs(type, {{gb.data(), rb, 0, rows, 0, bpr}}, s);
            if (!down) {
              std::vector<uint8_t> ub = test::random_blocks(type, n, rng);
              to_runs(type, {{ub.data(), rb, 0, rows, 0, bpr}}, s + up_off);
            }
            continue;
          }
          const uint64_t per_expert = g->bytes / g->shape[2];
          to_runs(type, {{g->data + e * per_expert, g->row_bytes(), 0, rows, 0, bpr}}, s);
          if (u) to_runs(type, {{u->data + e * per_expert, u->row_bytes(), 0, rows, 0, bpr}}, s + up_off);
        }
        auto *cache = static_cast<uint8_t *>(rt.alloc_device(card, host.size()));
        up.copy(cache, host.data(), host.size());

        for (uint32_t A : {1u, 2u, 3u, 4u, 6u, 8u}) {
          const uint32_t nasg = A * PER;
          std::vector<MoeGroup> groups;
          std::map<uint32_t, size_t> of;
          for (uint32_t t = 0; t < A; t++) {
            std::vector<uint32_t> pick(E);
            for (uint32_t e = 0; e < E; e++) pick[e] = e;
            std::shuffle(pick.begin(), pick.end(), rng);
            for (uint32_t j = 0; j < PER; j++) {
              uint32_t e = pick[j];
              if (!of.count(e)) {
                of[e] = groups.size();
                MoeGroup G;
                std::memset(&G, 0, sizeof G);
                G.slot = (int32_t)e;
                groups.push_back(G);
              }
              MoeGroup &G = groups[of[e]];
              G.asg[G.n++] = t * PER + j;
            }
          }
          uint32_t ng = (uint32_t)groups.size();
          std::vector<uint8_t> act;
          for (uint32_t i = 0; i < (down ? nasg : A); i++) {
            std::vector<float> x(K);
            for (auto &v : x) v = normal(rng) * (down ? 0.1f : 1.0f);
            auto a = quantize_a8(x);
            act.insert(act.end(), a.begin(), a.end());
          }
          const uint32_t stride = K + K / 8;
          auto *dG = static_cast<MoeGroup *>(rt.alloc_device(card, nasg * sizeof(MoeGroup)));
          auto *dN = static_cast<uint32_t *>(rt.alloc_device(card, 4));
          auto *dA = static_cast<uint8_t *>(rt.alloc_device(card, act.size()));
          const size_t nout = (size_t)nasg * rows;
          auto *ref = static_cast<float *>(rt.alloc_host(nout * 4));
          auto *old = static_cast<float *>(rt.alloc_host(nout * 4));
          auto *newv = static_cast<float *>(rt.alloc_host(nout * 4));
          const size_t a8 = (size_t)nasg * (rows + rows / 8);
          auto *ref_a8 = static_cast<uint8_t *>(rt.alloc_host(a8));
          auto *old_a8 = static_cast<uint8_t *>(rt.alloc_host(a8));
          auto *new_a8 = static_cast<uint8_t *>(rt.alloc_host(a8));
          std::memset(ref_a8, 0, a8);
          std::memset(old_a8, 0, a8);
          std::memset(new_a8, 0, a8);
          up.copy(dG, groups.data(), ng * sizeof(MoeGroup));
          up.copy(dN, &ng, 4);
          up.copy(dA, act.data(), act.size());
          up.synchronize();
          std::fill(ref, ref + nout, NAN);
          std::fill(old, old + nout, NAN);
          std::fill(newv, newv + nout, NAN);

          std::string mv = lower(std::string("matvec_") + ggml_type_label(type) + (down ? "_l4" : "_l16"));
          std::string mm = lower(std::string("moe_") + ggml_type_label(type) + "_g" + std::to_string(A));
          std::string ma = mm + "_alch";
          if (down) {
            uint32_t lx = 16 * MOE_WG_ROWS / MOE_DOWN_ROWS(type, A);
            uint64_t off = 0;
            up.launch(lib.get(card, mv, "moe_down_g"),
                      {cache, slot_bytes, dG, dN, rows, bpr, off, dA, K, stride, ref, grids}, (rows + 15) / 16, nasg,
                      1, 64);
            up.launch(lib.get(card, mm, "moe_down_g"),
                      {cache, slot_bytes, dG, dN, rows, bpr, off, dA, K, stride, old, grids},
                      (rows + MOE_WG_ROWS - 1) / MOE_WG_ROWS, nasg, 1, lx);
            up.launch(lib.get(card, ma, "moe_down_g"),
                      {cache, slot_bytes, dG, dN, rows, bpr, off, dA, K, stride, newv, grids},
                      (rows + MOE_WG_ROWS - 1) / MOE_WG_ROWS, nasg, 1, lx);
          } else {
            uint32_t lx = 16 * MOE_WG_ROWS / MOE_GU_ROWS(A);
            up.launch(lib.get(card, mv, "moe_gate_up_g"),
                      {cache, slot_bytes, dG, dN, rows, bpr, up_off, dA, K, stride, PER, ref, grids}, (rows + 3) / 4,
                      nasg, 1, 64);
            up.launch(lib.get(card, mm, "moe_gate_up_g"),
                      {cache, slot_bytes, dG, dN, rows, bpr, up_off, dA, K, stride, PER, old, grids, old_a8},
                      (rows + MOE_WG_ROWS - 1) / MOE_WG_ROWS, nasg, 1, lx);
            up.launch(lib.get(card, ma, "moe_gate_up_g"),
                      {cache, slot_bytes, dG, dN, rows, bpr, up_off, dA, K, stride, PER, newv, grids, new_a8},
                      (rows + MOE_WG_ROWS - 1) / MOE_WG_ROWS, nasg, 1, lx);
            up.launch(lib.get(card, "common", "quantize_a8"), {ref, rows, rows, nasg, ref_a8}, (rows / 32 * nasg + 3) / 4,
                      1, 1, 64);
          }
          up.synchronize();
          size_t dnr = 0, dor = 0, don = 0, anr = 0, aon = 0, nonfinite = 0;
          for (size_t i = 0; i < nout; i++) {
            dnr += std::memcmp(&ref[i], &newv[i], 4) != 0;
            dor += std::memcmp(&ref[i], &old[i], 4) != 0;
            don += std::memcmp(&old[i], &newv[i], 4) != 0;
            nonfinite += !std::isfinite(ref[i]);
          }
          if (!down) {
            anr += std::memcmp(ref_a8, new_a8, a8) != 0;
            aon += std::memcmp(old_a8, new_a8, a8) != 0;
          }
          bool ok = dnr == 0 && dor == 0 && don == 0 && anr == 0 && aon == 0 && nonfinite == 0;
          failures += !ok;
          std::printf("%-5s %-8s %-6s A=%u: %2u groups, %zu values: new-ref %zu, old-ref %zu, old-new %zu, a8 %zu/%zu, "
                      "%zu not finite %s\n",
                      down ? "down" : "gate", ggml_type_label(type), random ? "random" : "file", A, ng, nout, dnr, dor,
                      don, anr, aon, nonfinite, ok ? "ok" : "FAIL");
          rt.free(dG);
          rt.free(dN);
          rt.free(dA);
          rt.free(ref);
          rt.free(old);
          rt.free(newv);
          rt.free(ref_a8);
          rt.free(old_a8);
          rt.free(new_a8);
        }
        rt.free(cache);
      }
    }
  }

  {
    const ggml_type type = GGML_TYPE_IQ4_XS;
    const uint32_t NEXP = 4, NTOK = 4, LPER = 2, nasg = NTOK * LPER, K = 512, rows = 64;
    const uint32_t bpr = K / quant_block_values(type);
    const size_t rb = ggml_row_size(type, K);
    std::vector<std::vector<uint8_t>> gq(NEXP), uq(NEXP);
    std::vector<std::vector<float>> gw(NEXP), uw(NEXP);
    ggml_quantize_init(type);
    std::mt19937 rng3(10);
    std::normal_distribution<float> normal3(0.0f, 1.0f);
    for (uint32_t e = 0; e < NEXP; e++) {
      for (auto *pair : {&gq, &uq}) {
        std::vector<float> f((size_t)rows * K);
        for (auto &v : f) v = normal3(rng3) * 0.35f;
        (*pair)[e].resize(rows * rb);
        ggml_quantize_chunk(type, f.data(), (*pair)[e].data(), 0, rows, K, nullptr);
      }
      gw[e].resize((size_t)rows * K);
      uw[e].resize((size_t)rows * K);
      ggml_get_type_traits(type)->to_float(gq[e].data(), gw[e].data(), (int64_t)gw[e].size());
      ggml_get_type_traits(type)->to_float(uq[e].data(), uw[e].data(), (int64_t)uw[e].size());
    }
    auto expert_of = [&](uint32_t a) { return (a / LPER + a % LPER) % NEXP; };
    std::vector<std::vector<float>> x(NTOK, std::vector<float>(K));
    for (auto &t : x)
      for (auto &v : t) v = normal3(rng3);
    std::vector<double> g8((size_t)nasg * rows), u8(g8.size());
    std::vector<uint8_t> act;
    for (uint32_t t = 0; t < NTOK; t++) {
      auto a = quantize_a8(x[t]);
      act.insert(act.end(), a.begin(), a.end());
      for (uint32_t j = 0; j < LPER; j++) {
        const uint32_t m = t * LPER + j, e = expert_of(m);
        for (uint32_t r = 0; r < rows; r++) {
          double ga = 0, ua = 0;
          for (uint32_t i = 0; i < K; i++) {
            double xa = a8_value(a, K, i);
            ga += gw[e][(size_t)r * K + i] * xa;
            ua += uw[e][(size_t)r * K + i] * xa;
          }
          g8[(size_t)m * rows + r] = ga;
          u8[(size_t)m * rows + r] = ua;
        }
      }
    }
    auto refs = [&](double lim) {
      std::vector<double> h(g8.size());
      for (size_t i = 0; i < g8.size(); i++) h[i] = swiglu(g8[i], u8[i], lim);
      return h;
    };
    {
      auto a = refs(0), b = refs(10.0);
      double d = 0, m = 0;
      for (size_t i = 0; i < a.size(); i++) d = std::max(d, std::fabs(a[i] - b[i])), m = std::max(m, std::fabs(a[i]));
      if (!(d / m > 1e-2)) {
        std::printf("FAIL limit10 changes h by only %.2e\n", d / m);
        failures++;
      }
    }
    const uint64_t mat = align256(runs_bytes(type, (uint64_t)rows * bpr)), slot_bytes = 2 * mat, up_off = mat;
    std::vector<uint8_t> host(NEXP * slot_bytes);
    for (uint32_t e = 0; e < NEXP; e++) {
      to_runs(type, {{gq[e].data(), rb, 0, rows, 0, bpr}}, host.data() + e * slot_bytes);
      to_runs(type, {{uq[e].data(), rb, 0, rows, 0, bpr}}, host.data() + e * slot_bytes + up_off);
    }
    std::vector<MoeGroup> groups(NEXP);
    for (uint32_t e = 0; e < NEXP; e++) {
      std::memset(&groups[e], 0, sizeof(MoeGroup));
      groups[e].slot = (int32_t)e;
    }
    for (uint32_t m = 0; m < nasg; m++) {
      MoeGroup &G = groups[expert_of(m)];
      G.asg[G.n++] = m;
    }
    const uint32_t ng = NEXP, stride = K + K / 8;
    auto *cache = static_cast<uint8_t *>(rt.alloc_device(card, host.size()));
    auto *dG = static_cast<MoeGroup *>(rt.alloc_device(card, ng * sizeof(MoeGroup)));
    auto *dN = static_cast<uint32_t *>(rt.alloc_device(card, 4));
    auto *dA = static_cast<uint8_t *>(rt.alloc_device(card, act.size()));
    up.copy(cache, host.data(), host.size());
    up.copy(dG, groups.data(), ng * sizeof(MoeGroup));
    up.copy(dN, &ng, 4);
    up.copy(dA, act.data(), act.size());
    up.synchronize();
    const size_t nout = (size_t)nasg * rows;
    auto *hm = static_cast<float *>(rt.alloc_host(nout * 4));
    auto *ho = static_cast<float *>(rt.alloc_host(nout * 4));
    auto *hn = static_cast<float *>(rt.alloc_host(nout * 4));
    uint8_t *no_a8 = nullptr;
    for (bool limited : {false, true}) {
      const std::string sfx = limited ? "_limit10" : "";
      std::fill(hm, hm + nout, NAN);
      std::fill(ho, ho + nout, NAN);
      std::fill(hn, hn + nout, NAN);
      up.launch(lib.get(card, "matvec_iq4_xs_l16" + sfx, "moe_gate_up_g"),
                {cache, slot_bytes, dG, dN, rows, bpr, up_off, dA, K, stride, LPER, hm, grids}, (rows + 3) / 4, ng, 1,
                64);
      up.launch(lib.get(card, "moe_iq4_xs_g2" + sfx, "moe_gate_up_g"),
                {cache, slot_bytes, dG, dN, rows, bpr, up_off, dA, K, stride, LPER, ho, grids, no_a8},
                (rows + MOE_WG_ROWS - 1) / MOE_WG_ROWS, ng, 1, 16 * MOE_WG_ROWS / MOE_GU_ROWS(2));
      up.launch(lib.get(card, "moe_iq4_xs_g2" + sfx + "_alch", "moe_gate_up_g"),
                {cache, slot_bytes, dG, dN, rows, bpr, up_off, dA, K, stride, LPER, hn, grids, no_a8},
                (rows + MOE_WG_ROWS - 1) / MOE_WG_ROWS, ng, 1, 16 * MOE_WG_ROWS / MOE_GU_ROWS(2));
      up.synchronize();
      auto ref = refs(limited ? 10.0 : 0.0);
      double em = 0, eo = 0, en = 0, mr = 0;
      for (size_t i = 0; i < nout; i++) {
        mr = std::max(mr, std::fabs(ref[i]));
        em = std::max(em, std::fabs(ref[i] - hm[i]));
        eo = std::max(eo, std::fabs(ref[i] - ho[i]));
        en = std::max(en, std::fabs(ref[i] - hn[i]));
      }
      size_t don = 0, dmv = 0, dmn = 0, nonfinite = 0;
      for (size_t i = 0; i < nout; i++) {
        don += std::memcmp(&ho[i], &hn[i], 4) != 0;
        dmv += std::memcmp(&hm[i], &ho[i], 4) != 0;
        dmn += std::memcmp(&hm[i], &hn[i], 4) != 0;
        nonfinite += !std::isfinite(hm[i]) || !std::isfinite(ho[i]) || !std::isfinite(hn[i]);
      }
      bool ok = em / mr <= 1e-5 && eo / mr <= 1e-5 && en / mr <= 1e-5 && don == 0 && dmv == 0 && dmn == 0 &&
                nonfinite == 0;
      failures += !ok;
      std::printf("limit10 %-5s matvec %.2e moe %.2e alch %.2e, old-new %zu, matvec-moe %zu/%zu, %zu not finite %s\n",
                  limited ? "limit" : "plain", em / mr, eo / mr, en / mr, don, dmv, dmn, nonfinite, ok ? "ok" : "FAIL");
    }
    for (void *p : {(void *)cache, (void *)dG, (void *)dN, (void *)dA, (void *)hm, (void *)ho, (void *)hn})
      rt.free(p);
  }

  for (bool down : {false, true}) {
    const uint32_t type = down ? QT_IQ4_NL : QT_IQ3_S;
    const uint32_t rows = down ? DOWN_ROWS : GU_ROWS, K = down ? FF : EMBD, A = 8, nasg = A * PER;
    const uint32_t bpr = K / quant_block_values(type);
    const uint64_t n = (uint64_t)rows * bpr, mat = align256(runs_bytes(type, n));
    const uint64_t slot_bytes = down ? mat : 2 * mat, up_off = mat;
    std::vector<uint8_t> host(E * slot_bytes);
    std::mt19937 prng(down ? 99 : 98);
    std::normal_distribution<float> pnormal(0.0f, 1.0f);
    for (uint32_t e = 0; e < E; e++) {
      uint8_t *s = host.data() + e * slot_bytes;
      const uint64_t rb = (uint64_t)bpr * quant_block_bytes(type);
      std::vector<uint8_t> gb = test::random_blocks(type, n, prng);
      to_runs(type, {{gb.data(), rb, 0, rows, 0, bpr}}, s);
      if (!down) {
        std::vector<uint8_t> ub = test::random_blocks(type, n, prng);
        to_runs(type, {{ub.data(), rb, 0, rows, 0, bpr}}, s + up_off);
      }
    }
    std::vector<MoeGroup> groups;
    std::map<uint32_t, size_t> of;
    for (uint32_t t = 0; t < A; t++) {
      std::vector<uint32_t> pick(E);
      for (uint32_t e = 0; e < E; e++) pick[e] = e;
      std::shuffle(pick.begin(), pick.end(), prng);
      for (uint32_t j = 0; j < PER; j++) {
        uint32_t e = pick[j];
        if (!of.count(e)) {
          of[e] = groups.size();
          MoeGroup G;
          std::memset(&G, 0, sizeof G);
          G.slot = (int32_t)e;
          groups.push_back(G);
        }
        MoeGroup &G = groups[of[e]];
        G.asg[G.n++] = t * PER + j;
      }
    }
    const uint32_t ng = (uint32_t)groups.size();
    std::vector<uint8_t> act;
    for (uint32_t i = 0; i < (down ? nasg : A); i++) {
      std::vector<float> x(K);
      for (auto &v : x) v = pnormal(prng) * (down ? 0.1f : 1.0f);
      auto a = quantize_a8(x);
      act.insert(act.end(), a.begin(), a.end());
    }
    const uint32_t stride = K + K / 8;
    auto *cache = static_cast<uint8_t *>(rt.alloc_device(card, host.size()));
    auto *dG = static_cast<MoeGroup *>(rt.alloc_device(card, ng * sizeof(MoeGroup)));
    auto *dN = static_cast<uint32_t *>(rt.alloc_device(card, 4));
    auto *dA = static_cast<uint8_t *>(rt.alloc_device(card, act.size()));
    auto *y = static_cast<float *>(rt.alloc_device(card, (size_t)nasg * rows * 4));
    auto *ha8 = static_cast<uint8_t *>(rt.alloc_device(card, (size_t)nasg * (rows + rows / 8)));
    up.copy(cache, host.data(), host.size());
    up.copy(dG, groups.data(), ng * sizeof(MoeGroup));
    up.copy(dN, &ng, 4);
    up.copy(dA, act.data(), act.size());
    up.synchronize();
    const std::string mm = lower(std::string("moe_") + ggml_type_label(type) + "_g" + std::to_string(A));
    const std::string ma = mm + "_alch";
    const uint32_t gx = (rows + MOE_WG_ROWS - 1) / MOE_WG_ROWS;
    const uint32_t lx = down ? 16 * MOE_WG_ROWS / MOE_DOWN_ROWS(type, A) : 16 * MOE_WG_ROWS / MOE_GU_ROWS(A);
    auto launch = [&](ze::List &l, const std::string &mod) {
      if (down)
        l.launch(lib.get(card, mod, "moe_down_g"),
                 {cache, slot_bytes, dG, dN, rows, bpr, (uint64_t)0, dA, K, stride, y, grids}, gx, nasg, 1, lx);
      else
        l.launch(lib.get(card, mod, "moe_gate_up_g"),
                 {cache, slot_bytes, dG, dN, rows, bpr, up_off, dA, K, stride, PER, y, grids, ha8}, gx, nasg, 1, lx);
    };
    const uint32_t iters = 20, reps = 5;
    double best_old = 1e30, best_new = 1e30;
    for (uint32_t rep = 0; rep < reps; rep++) {
      ze::List lo(rt, card, ze::List::regular, false, false);
      for (uint32_t i = 0; i < iters; i++) launch(lo, mm);
      lo.close();
      auto o0 = std::chrono::steady_clock::now();
      lo.execute();
      lo.synchronize();
      auto o1 = std::chrono::steady_clock::now();
      best_old = std::min(best_old, std::chrono::duration<double, std::micro>(o1 - o0).count() / iters);

      ze::List ln(rt, card, ze::List::regular, false, false);
      for (uint32_t i = 0; i < iters; i++) launch(ln, ma);
      ln.close();
      auto n0 = std::chrono::steady_clock::now();
      ln.execute();
      ln.synchronize();
      auto n1 = std::chrono::steady_clock::now();
      best_new = std::min(best_new, std::chrono::duration<double, std::micro>(n1 - n0).count() / iters);
    }
    std::printf("moe_grf perf %-5s %-8s A=%u rows=%u: old %.3f us, alch %.3f us, %.2fx\n", down ? "down" : "gate",
                ggml_type_label(type), A, rows, best_old, best_new, best_old / best_new);
    const bool hpg = rt.cards()[card].is_hpg();
    if (hpg && !down && !(best_new < best_old)) {
      std::printf("FAIL moe_grf perf %-8s A=%u: alch %.3f us not faster than old %.3f us\n", ggml_type_label(type), A,
                  best_new, best_old);
      failures++;
    }
    if (hpg && down && best_new > best_old * 1.05) {
      std::printf("FAIL moe_grf perf %-8s A=%u: alch %.3f us over old %.3f us by more than 5%%\n",
                  ggml_type_label(type), A, best_new, best_old);
      failures++;
    }
    std::vector<float> yhost((size_t)nasg * rows);
    up.copy(yhost.data(), y, yhost.size() * 4);
    up.synchronize();
    const uint64_t hash = fnv1a(yhost.data(), yhost.size() * 4);
    const uint32_t first = bits(yhost[0]), last = bits(yhost[yhost.size() - 1]);
    std::printf("moe_grf %-5s %-8s A=8 hash %016llx first %08x last %08x\n", down ? "down" : "gate",
                ggml_type_label(type), (unsigned long long)hash, first, last);
    if (hpg) {
      const uint64_t want = down ? 0x188a89815e834374ull : 0x6d39808b80593780ull;
      const uint32_t want_first = down ? 0xbc00e6a0u : 0x3e5e79a7u;
      const uint32_t want_last = down ? 0xbd54bc3eu : 0xbe15bfa4u;
      if (hash != want || first != want_first || last != want_last) {
        std::printf("FAIL moe_grf %-5s %-8s A=8 hash %016llx first %08x last %08x\n", down ? "down" : "gate",
                    ggml_type_label(type), (unsigned long long)hash, first, last);
        failures++;
      }
    }
    for (void *p : {(void *)cache, (void *)dG, (void *)dN, (void *)dA, (void *)y, (void *)ha8}) rt.free(p);
  }

  for (void *p : {(void *)grids}) rt.free(p);
  if (failures) return 1;
  std::printf("moe_grf_test: ok\n");
  return 0;
}
