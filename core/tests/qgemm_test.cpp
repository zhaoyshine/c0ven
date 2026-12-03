// Level 3 (docs/TESTING.md): the prompt path's quantised products of kernels/quant/qgemm.cl, on random blocks of
// every type the engine reads and on real weights of the file, against ggml's CPU dequantisation of the same blocks
// multiplied in double precision by the same fp16 activations. dequant_f16; moe_gate_up_t and moe_down_t in the runs
// layout (cached experts) and the file's (streamed experts), for card 1's half of an expert, so the slices start
// mid-row. On Alchemist, dequant_f16_p must write the same values in the packed layout of kernels/gemm_big.cl and no
// word past the buffer. Tolerance 2e-3 of the largest |reference| (TESTING.md, "Tolerances": fp16 products).
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <set>

#include "ggml.h"
#include "load/gguf.h"
#include "load/runs.h"
#include "moe_tile.h"
#include "quant.h"
#include "test_util.h"
#include "ze/library.h"

using namespace engine;

namespace {

std::string lower(std::string s) {
  for (auto &c : s) c = (char)std::tolower(c);
  return s;
}

uint64_t align256(uint64_t x) { return (x + 255) & ~255ull; }

struct Checker {
  int failures = 0;
  void check(const char *what, const std::vector<double> &ref, const uint16_t *got) {
    double maxerr = 0, maxref = 0;
    for (size_t i = 0; i < ref.size(); i++) {
      maxref = std::max(maxref, std::fabs(ref[i]));
      double e = std::fabs(ref[i] - ggml_fp16_to_fp32(got[i]));
      maxerr = std::isnan(e) ? INFINITY : std::max(maxerr, e);
    }
    // A reference past fp16's range would come back inf from a right kernel: the test's data is wrong.
    EXPECT(maxref < 65504.0, "%s: reference %.3e, past fp16's range", what, maxref);
    double rel = maxerr / maxref;
    bool ok = rel <= 2e-3;
    failures += !ok;
    std::printf("%-58s max error %.2e %s\n", what, rel, ok ? "ok" : "FAIL");
  }
};

}  // namespace

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  const uint32_t card = 0;
  auto *grids = static_cast<uint8_t *>(rt.alloc_device(card, QGRID_BYTES));
  ze::List L(rt, card, ze::List::immediate);
  L.copy(grids, codebooks().data(), QGRID_BYTES);
  L.synchronize();
  std::mt19937 rng(99);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  Checker ck;

  // dequant_f16 on rows x K of type blocks (the file's layout).
  auto dequant = [&](uint32_t type, const std::string &name, const uint8_t *blocks, uint32_t rows, uint32_t K) {
    const uint32_t bpr = K / quant_block_values(type), units = K / 32;
    std::vector<uint8_t> runs(runs_bytes(type, (uint64_t)rows * bpr));
    to_runs(type, {{blocks, (uint64_t)bpr * quant_block_bytes(type), 0, rows, 0, bpr}}, runs.data());
    std::vector<float> wf((size_t)rows * K);
    ggml_get_type_traits((ggml_type)type)->to_float(blocks, wf.data(), (int64_t)wf.size());
    auto *dW = static_cast<uint8_t *>(rt.alloc_device(card, runs.size()));
    auto *dO = static_cast<uint16_t *>(rt.alloc_host((size_t)rows * K * 2));
    L.copy(dW, runs.data(), runs.size());
    uint32_t zero = 0;
    L.launch(lib.get(card, "qgemm_" + lower(ggml_type_label(type)), "dequant_f16"),
             {dW, rows, bpr, zero, units, dO, K, grids}, (rows * units + 63) / 64, 1, 1, 64);
    L.synchronize();
    std::vector<double> ref(wf.begin(), wf.end());
    std::string what = std::string("dequant_f16 ") + ggml_type_label(type) + " " + name;
    ck.check(what.c_str(), ref, dO);
    rt.free(dW);
    rt.free(dO);
  };

  const ze::Card &cd = rt.cards()[card];
  const bool big = (cd.ip_version >> 22) == 12 && ((cd.ip_version >> 14) & 0xff) == 55;
  if (!big) std::printf("no Alchemist big tile on this card: dequant_f16_p not run\n");
  auto dequant_p = [&](uint32_t type, const std::string &name, const uint8_t *blocks, uint32_t rows, uint32_t K) {
    if (!big || K % 32) return;
    const uint32_t bpr = K / quant_block_values(type), units = K / 32, ksteps = K / 16, sent = 0xDEADBEEFu;
    const uint64_t words = (uint64_t)((rows + 127) / 128) * 16 * ksteps * 64;
    std::vector<uint8_t> runs(runs_bytes(type, (uint64_t)rows * bpr));
    to_runs(type, {{blocks, (uint64_t)bpr * quant_block_bytes(type), 0, rows, 0, bpr}}, runs.data());
    std::vector<uint32_t> seed(8 * words + 64, sent), back(seed.size());
    auto *dW = static_cast<uint8_t *>(rt.alloc_device(card, runs.size()));
    auto *dP = static_cast<uint32_t *>(rt.alloc_device(card, seed.size() * 4));
    L.copy(dW, runs.data(), runs.size());
    L.copy(dP, seed.data(), seed.size() * 4);
    uint32_t zero = 0;
    L.launch(lib.get(card, "qgemm_" + lower(ggml_type_label(type)), "dequant_f16_p"),
             {dW, rows, bpr, zero, units, dP, ksteps, grids}, ((rows + 7) / 8) * units, 1, 1, 8, 1, 1);
    L.synchronize();
    L.copy(back.data(), dP, back.size() * 4);
    L.synchronize();
    std::vector<float> wf((size_t)rows * K);
    ggml_get_type_traits((ggml_type)type)->to_float(blocks, wf.data(), (int64_t)wf.size());
    std::vector<uint16_t> got(wf.size());
    for (uint32_t r = 0; r < rows; r++)
      for (uint32_t k = 0; k < K; k++)
        got[(size_t)r * K + k] =
            (uint16_t)(back[((size_t)(r / 8) * ksteps + k / 16) * 64 + ((k % 16) / 2) * 8 + (r % 8)] >> (16 * (k % 2)));
    const std::string what = std::string("dequant_f16_p ") + ggml_type_label(type) + " " + name;
    ck.check(what.c_str(), std::vector<double>(wf.begin(), wf.end()), got.data());
    bool full = true, tail = true;
    for (uint64_t i = 0; i < (uint64_t)((rows + 7) / 8) * ksteps * 64; i++) full = full && back[i] != sent;
    for (uint64_t i = words; i < seed.size(); i++) tail = tail && back[i] == sent;
    ck.failures += !full;
    ck.failures += !tail;
    std::printf("%-58s %s\n", (what + ": every group").c_str(), full ? "written" : "FAIL, a group left unwritten");
    std::printf("%-58s %s\n", (what + ": buffer").c_str(), tail ? "inside" : "FAIL, wrote past the buffer");
    rt.free(dW);
    rt.free(dP);
  };

  // The expert products: card 1's half of an expert of F rows (gate and up) or F values a row (down), so the slices
  // start mid-row; 75 assignments in two tiles (64 + 11).
  const uint32_t E = 2560, nasg = 75;
  std::vector<uint16_t> X((size_t)nasg * E);
  std::vector<double> xf(X.size());
  for (size_t i = 0; i < X.size(); i++) {
    X[i] = ggml_fp32_to_fp16(normal(rng));
    xf[i] = ggml_fp16_to_fp32(X[i]);
  }
  auto *dX = static_cast<uint16_t *>(rt.alloc_device(card, X.size() * 2));
  auto *dOut = static_cast<uint16_t *>(rt.alloc_host((size_t)nasg * E * 2));
  auto *dTiles = static_cast<MoeTile *>(rt.alloc_host(2 * sizeof(MoeTile)));
  auto *dN = static_cast<uint32_t *>(rt.alloc_host(4));
  dTiles[0] = {0, 0, 0, MOE_TILE};
  dTiles[1] = {0, 0, MOE_TILE, nasg - MOE_TILE};
  *dN = 2;
  // The expert kernels may take X and h with every 4 values permuted by sigma (shared/quant.h, quant_pairs_sigma),
  // and write h so; these are both orders.
  auto sigma = [](uint32_t i) { return (i & ~3u) | ((i & 1u) << 1) | ((i >> 1) & 1u); };
  std::vector<uint16_t> Xp(X.size());
  for (size_t i = 0; i < X.size(); i++) Xp[i] = X[i - i % E + sigma((uint32_t)(i % E))];
  auto *dXp = static_cast<uint16_t *>(rt.alloc_device(card, X.size() * 2));
  L.copy(dX, X.data(), X.size() * 2);
  L.copy(dXp, Xp.data(), X.size() * 2);
  L.synchronize();

  // moe_gate_up_t on rows f0 .. f0 + half of gate and up, F rows of E values each (the file's layout).
  auto gate_up = [&](uint32_t type, const std::string &name, const uint8_t *gd, const uint8_t *ud, uint32_t half,
                     uint32_t f0, bool file) {
    const uint32_t bpr = E / quant_block_values(type);
    const uint64_t rb = (uint64_t)bpr * quant_block_bytes(type);
    std::vector<uint8_t> buf;
    uint64_t up_off;
    if (file) {
      up_off = align256(half * rb);
      buf.assign(2 * up_off, 0);
      std::memcpy(buf.data(), gd + f0 * rb, half * rb);
      std::memcpy(buf.data() + up_off, ud + f0 * rb, half * rb);
    } else {
      uint64_t sb = runs_bytes(type, (uint64_t)half * bpr);
      up_off = align256(sb);
      buf.assign(2 * up_off, 0);
      to_runs(type, {{gd, rb, f0, half, 0, bpr}}, buf.data());
      to_runs(type, {{ud, rb, f0, half, 0, bpr}}, buf.data() + up_off);
    }
    std::vector<float> gw((size_t)half * E), uw((size_t)half * E);
    ggml_get_type_traits((ggml_type)type)->to_float(gd + f0 * rb, gw.data(), (int64_t)gw.size());
    ggml_get_type_traits((ggml_type)type)->to_float(ud + f0 * rb, uw.data(), (int64_t)uw.size());
    std::vector<double> ref((size_t)nasg * half);
    for (uint32_t a = 0; a < nasg; a++)
      for (uint32_t r = 0; r < half; r++) {
        double gs = 0, us = 0;
        for (uint32_t i = 0; i < E; i++) {
          gs += (double)gw[(size_t)r * E + i] * xf[(size_t)a * E + i];
          us += (double)uw[(size_t)r * E + i] * xf[(size_t)a * E + i];
        }
        ref[(size_t)a * half + r] = gs / (1 + std::exp(-gs)) * us;
      }
    auto *dW = static_cast<uint8_t *>(rt.alloc_device(card, buf.size() + QUANT_FILE_PAD));
    L.copy(dW, buf.data(), buf.size());
    uint64_t slot_bytes = buf.size();
    std::string mod = "qgemm_" + lower(ggml_type_label(type)) + (file ? "_file" : "");
    const uint32_t sig = quant_pairs_sigma(type);
    for (uint32_t hsig : {0u, 1u}) {  // h in its own order, or in sigma order for a down type that takes it
      std::fill(dOut, dOut + (size_t)nasg * half, 0x7e00);
      L.launch(lib.get(card, mod, "moe_gate_up_t"),
               {dW, slot_bytes, dTiles, dN, half, bpr, up_off, sig ? dXp : dX, E, E, dOut, hsig, grids}, half / 64, 2,
               1, 64);
      L.synchronize();
      std::vector<uint16_t> back((size_t)nasg * half);
      for (size_t i = 0; i < back.size(); i++)
        back[i] = dOut[i - i % half + (hsig ? sigma((uint32_t)(i % half)) : (uint32_t)(i % half))];
      std::string what = std::string("moe_gate_up_t ") + ggml_type_label(type) + (file ? " file " : " runs ") + name +
                         (hsig ? " h sigma" : "");
      ck.check(what.c_str(), ref, back.data());
    }
    rt.free(dW);
  };

  // moe_down_t on values f0 .. f0 + half of each of E rows of F values (the file's layout).
  auto down = [&](uint32_t type, const std::string &name, const uint8_t *dd, uint32_t F, uint32_t half, uint32_t f0,
                  bool file) {
    const uint32_t qk = quant_block_values(type);
    const uint64_t rb = (uint64_t)F / qk * quant_block_bytes(type);
    std::vector<uint16_t> Hh((size_t)nasg * half), Hp(Hh.size());
    std::vector<double> hf(Hh.size());
    for (size_t i = 0; i < Hh.size(); i++) {
      Hh[i] = ggml_fp32_to_fp16(normal(rng) * 0.1f);
      hf[i] = ggml_fp16_to_fp32(Hh[i]);
    }
    for (size_t i = 0; i < Hh.size(); i++) Hp[i] = Hh[i - i % half + sigma((uint32_t)(i % half))];
    const std::vector<uint16_t> &hin = quant_pairs_sigma(type) ? Hp : Hh;
    std::vector<uint8_t> buf;
    uint32_t bpr, b0;
    if (file) {
      buf.assign(dd, dd + E * rb);
      bpr = F / qk;
      b0 = f0 / qk;
    } else {
      bpr = half / qk;
      b0 = 0;
      buf.assign(runs_bytes(type, (uint64_t)E * bpr), 0);
      to_runs(type, {{dd, rb, 0, E, f0 / qk, bpr}}, buf.data());
    }
    std::vector<float> dw((size_t)E * F);
    ggml_get_type_traits((ggml_type)type)->to_float(dd, dw.data(), (int64_t)dw.size());
    std::vector<double> ref((size_t)nasg * E);
    for (uint32_t a = 0; a < nasg; a++)
      for (uint32_t r = 0; r < E; r++) {
        double s = 0;
        for (uint32_t i = 0; i < half; i++) s += (double)dw[(size_t)r * F + f0 + i] * hf[(size_t)a * half + i];
        ref[(size_t)a * E + r] = s;
      }
    auto *dH = static_cast<uint16_t *>(rt.alloc_device(card, hin.size() * 2));
    auto *dW = static_cast<uint8_t *>(rt.alloc_device(card, buf.size() + QUANT_FILE_PAD));
    L.copy(dH, hin.data(), hin.size() * 2);
    L.copy(dW, buf.data(), buf.size());
    std::fill(dOut, dOut + (size_t)nasg * E, 0x7e00);
    uint64_t slot_bytes = buf.size(), down_off = 0;
    std::string mod = "qgemm_" + lower(ggml_type_label(type)) + (file ? "_file" : "");
    L.launch(lib.get(card, mod, "moe_down_t"),
             {dW, slot_bytes, down_off, dTiles, dN, E, bpr, b0, dH, half, dOut, grids}, E / 64, 2, 1, 64);
    L.synchronize();
    std::string what = std::string("moe_down_t ") + ggml_type_label(type) + (file ? " file " : " runs ") + name;
    ck.check(what.c_str(), ref, dOut);
    rt.free(dW);
    rt.free(dH);
  };

  // Every type the engine reads, on random blocks: 200 rows of 2,560 values for dequant_f16; experts of 1,024 rows
  // (gate and up) and of 1,024 values a row (down), whose halves of 512 hold whole blocks of every type.
  for (uint32_t type : test::quant_types()) {
    const uint32_t qk = quant_block_values(type), F = 1024;
    std::vector<uint8_t> dense = test::random_blocks(type, 200 * E / qk, rng);
    dequant(type, "random blocks", dense.data(), 200, E);
    dequant_p(type, "random blocks", dense.data(), 200, E);
    std::vector<uint8_t> g = test::random_blocks(type, F * E / qk, rng), u = test::random_blocks(type, F * E / qk, rng);
    std::vector<uint8_t> d = test::random_blocks(type, E * F / qk, rng);
    for (bool file : {false, true}) {
      gate_up(type, "random blocks", g.data(), u.data(), F / 2, F / 2, file);
      down(type, "random blocks", d.data(), F, F / 2, F / 2, file);
    }
  }

  std::string path = test::model_path();
  if (path.empty()) {
    std::printf("model not found under FLASH_MODEL_DIR: the file's weights not checked\n");
  } else {
    GgufModel model(path);
    // dequant_f16 on the first 200 rows of a dense tensor of each quantised type the file has.
    std::set<uint32_t> dense_types;
    for (auto &[name, ti] : model.tensors())
      if (quant_block_values(ti.type) > 1 && name.find("exps") == std::string::npos &&
          name.find("per_layer") == std::string::npos)
        dense_types.insert(ti.type);
    for (uint32_t type : dense_types) {
      const GgufTensor *t = nullptr;
      for (auto &[name, ti] : model.tensors())
        if (ti.type == type && name.find("exps") == std::string::npos && name.find("per_layer") == std::string::npos) {
          t = &ti;
          break;
        }
      EXPECT(t, "no dense tensor of type %s", ggml_type_label(type));
      dequant(type, t->name, t->data, 200, (uint32_t)t->shape[0]);
      dequant_p(type, t->name, t->data, 200, (uint32_t)t->shape[0]);
    }

    // Expert 7 of one layer per gate type, and of one per down type: card 1's half of 640.
    const uint32_t F = 640, e = 7;
    std::vector<uint32_t> gate_layers, down_layers;
    std::vector<uint32_t> seen_g, seen_d;
    for (uint32_t l = 0; l < 48; l++) {
      uint32_t gt = model.tensor("blk." + std::to_string(l) + ".ffn_gate_exps.weight").type;
      uint32_t dt = model.tensor("blk." + std::to_string(l) + ".ffn_down_exps.weight").type;
      if (std::find(seen_g.begin(), seen_g.end(), gt) == seen_g.end()) seen_g.push_back(gt), gate_layers.push_back(l);
      if (std::find(seen_d.begin(), seen_d.end(), dt) == seen_d.end()) seen_d.push_back(dt), down_layers.push_back(l);
    }
    for (bool file : {false, true}) {
      for (uint32_t l : gate_layers) {
        const GgufTensor &g = model.tensor("blk." + std::to_string(l) + ".ffn_gate_exps.weight");
        const GgufTensor &u = model.tensor("blk." + std::to_string(l) + ".ffn_up_exps.weight");
        const uint64_t eb = g.bytes / 512;
        gate_up(g.type, "blk." + std::to_string(l), g.data + e * eb, u.data + e * eb, F / 2, F / 2, file);
      }
      for (uint32_t l : down_layers) {
        const GgufTensor &d = model.tensor("blk." + std::to_string(l) + ".ffn_down_exps.weight");
        const uint64_t eb = d.bytes / 512;
        down(d.type, "blk." + std::to_string(l), d.data + e * eb, F, F / 2, F / 2, file);
      }
    }
  }
  EXPECT(ck.failures == 0, "%d case(s) over tolerance", ck.failures);
  std::printf("PASS\n");
  return 0;
}
