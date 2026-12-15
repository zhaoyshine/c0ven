#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "models/qwen4exp/alchemist/big_tile.h"
#include "models/qwen4exp/model_impl.h"

namespace engine::alchemist {

// Alchemist's xe can hand a large buffer two virtual pages of one physical page: write a word per index, read back.
uint8_t *big_alloc(ze::Runtime &rt, uint32_t card, uint64_t bytes, ze::List &up) {
  bytes = (bytes + 3) & ~3ull;
  std::vector<uint32_t> seed(bytes / 4);
  for (size_t i = 0; i < seed.size(); i++) seed[i] = 0xA5C3A5C3u ^ (uint32_t)i;
  for (int t = 0; t < 4; t++) {
    auto *p = static_cast<uint8_t *>(rt.alloc_device(card, bytes));
    up.copy(p, seed.data(), bytes);
    up.synchronize();
    std::vector<uint32_t> back(seed.size());
    up.copy(back.data(), p, bytes);
    up.synchronize();
    bool ok = true;
    for (size_t i = 0; i < back.size() && ok; i++) ok = back[i] == seed[i];
    if (ok) return p;
    std::fprintf(stderr, "engine: card %u: a %.1f MiB buffer read back wrong; allocating again\n", card,
                 bytes / 1048576.0);
    rt.free(p);
  }
  return static_cast<uint8_t *>(rt.alloc_device(card, bytes));
}

}  // namespace engine::alchemist

namespace engine::alchemist {

bool big_dequant_matches(ze::Runtime &rt, ze::Library &lib, uint32_t dev, uint32_t type, const uint8_t *p,
                         uint32_t rows, uint32_t K, uint32_t bpr, const uint8_t *grids) {
  const uint32_t units = K / 32, ksteps = K / 16;
  const uint64_t words = (uint64_t)((rows + 127) / 128) * 16 * ksteps * 64;
  auto *dRef = static_cast<uint16_t *>(rt.alloc_device(dev, (size_t)rows * K * 2));
  auto *dP = static_cast<uint32_t *>(rt.alloc_device(dev, words * 4));
  std::string mod = std::string("qgemm_") + ggml_type_label(type);
  for (auto &ch : mod) ch = (char)std::tolower(ch);
  ze::List L(rt, dev, ze::List::immediate);
  L.launch(lib.get(dev, mod, "dequant_f16"), {p, rows, bpr, 0u, units, dRef, K, grids},
           (rows * units + 63) / 64, 1, 1, 64);
  L.launch(lib.get(dev, qgemm_pack_module(mod), "dequant_f16_p"), {p, rows, bpr, 0u, units, dP, ksteps, grids},
           (units + 7) / 8, (rows + 7) / 8, 1, 64, 1, 1);
  L.synchronize();
  std::vector<uint16_t> ref((size_t)rows * K);
  std::vector<uint32_t> back(words);
  L.copy(ref.data(), dRef, ref.size() * 2);
  L.copy(back.data(), dP, back.size() * 4);
  L.synchronize();
  size_t bad = 0;
  for (uint32_t r = 0; r < rows; r++)
    for (uint32_t k = 0; k < K; k++)
      bad += (uint16_t)(back[((size_t)(r / 8) * ksteps + k / 16) * 64 + ((k % 16) / 2) * 8 + (r % 8)] >>
                        (16 * (k % 2))) != ref[(size_t)r * K + k];
  if (bad)
    std::fprintf(stderr, "engine: big tile self-check: dequant_f16_p %s differs in %zu of %u values\n",
                 ggml_type_label(type), bad, rows * K);
  rt.free(dRef);
  rt.free(dP);
  return bad == 0;
}

}  // namespace engine::alchemist

namespace engine::qwen4exp {

// The big tile against gemm_f16/gemm_bf16, bit for bit, on this card's driver: a driver that gets the shape, partial
// ntok, fp32/fp16 output, banded order or packed layout wrong is caught at load, and the plain path stays for the card.
bool Model::big_self_check(uint32_t c) {
  struct Form {
    uint32_t mrows, ntok, N, K, ldy;
    bool bf, yhalf;
    uint32_t band;
  };
  bool ok = true;
  const uint32_t zero = 0;
  for (const Form f : {Form{128, 128, 128, 256, 128, false, true, 0},
                       Form{256, 137, 324, 64, 336, false, false, 0},
                       Form{256, 193, 513, 320, 513, true, false, 4},
                       Form{256, 256, 320, 256, 320, false, true, 4}}) {
    const uint32_t ks = f.K / 16, nbw = (f.N + 7) / 8, nbx = (f.mrows + 7) / 8;
    const uint64_t wg = (uint64_t)((f.N + 127) / 128) * 16, xg = (uint64_t)((f.mrows + 127) / 128) * 16;
    ze::List L(*rt_, c, ze::List::immediate);
    std::vector<uint16_t> W((size_t)f.N * f.K), X((size_t)f.mrows * f.K);
    const uint16_t base = f.bf ? 0x3f80 : 0x3c00;
    for (size_t i = 0; i < W.size(); i++) W[i] = (uint16_t)(base + (i % 13));
    for (size_t i = 0; i < X.size(); i++) X[i] = (uint16_t)(base + (i % 7));
    auto *dW = static_cast<uint16_t *>(rt_->alloc_device(c, W.size() * 2));
    auto *dX = static_cast<uint16_t *>(rt_->alloc_device(c, X.size() * 2));
    auto *dT = static_cast<uint32_t *>(rt_->alloc_host(4));
    const size_t elem = f.yhalf ? 2 : 4, out_bytes = (size_t)f.mrows * f.ldy * elem;
    auto *dRef = static_cast<uint8_t *>(rt_->alloc_device(c, out_bytes));
    auto *dR2 = static_cast<uint16_t *>(rt_->alloc_device(c, f.yhalf ? out_bytes : 4));
    auto *dY = static_cast<uint8_t *>(rt_->alloc_device(c, out_bytes));
    auto *dY2 = static_cast<uint16_t *>(rt_->alloc_device(c, f.yhalf ? out_bytes : 4));
    auto *dWp = static_cast<uint32_t *>(rt_->alloc_device(c, wg * ks * 64 * 4 + (64u << 10)));
    auto *dXp = static_cast<uint32_t *>(rt_->alloc_device(c, xg * ks * 64 * 4 + (64u << 10)));
    *dT = f.ntok;
    const uint32_t yh = f.yhalf ? 1u : 0u;
    uint16_t *r2 = f.yhalf ? dR2 : nullptr, *y2 = f.yhalf ? dY2 : nullptr;
    uint32_t r2_r1 = r2 ? f.mrows : zero;
    L.copy(dW, W.data(), W.size() * 2);
    L.copy(dX, X.data(), X.size() * 2);
    L.launch(kernel(c, f.bf ? "gemm_bf16" : "gemm_f16", "gemm"),
             {dW, f.N, f.K, f.K, dX, f.K, dT, (void *)dRef, f.ldy, yh, zero, 1.0f, r2, zero, zero, r2_r1},
             (f.N + 127) / 128, (f.mrows + 63) / 64, 1, 64);
    L.launch(kernel(c, "pack", "pack_b"), {dW, f.N, f.K, ks, dWp}, (ks + 7) / 8, nbw, 1, 64, 1, 1);
    L.launch(kernel(c, "pack", "pack_a"), {dX, f.mrows, f.K, f.K, ks, dT, dXp}, (ks + 7) / 8, nbx, 1, 64, 1, 1);
    L.launch(kernel(c, f.bf ? "gemm_big_bf16" : "gemm_big", "gemm_big_p"),
             {dWp, dXp, f.N, f.K, dT, (void *)dY, f.ldy, yh, zero, 1.0f, (f.N + 127) / 128, y2, f.mrows, f.band},
             ((f.N + 127) / 128) * ((f.mrows + 127) / 128), 1, 1, 32, 4, 1);
    L.synchronize();
    auto *h0 = static_cast<uint8_t *>(rt_->alloc_host(out_bytes));
    auto *h1 = static_cast<uint8_t *>(rt_->alloc_host(out_bytes));
    auto *h3 = static_cast<uint16_t *>(rt_->alloc_host(f.yhalf ? out_bytes : 4));
    L.copy(h0, dRef, out_bytes);
    L.copy(h1, dY, out_bytes);
    if (f.yhalf) L.copy(h3, dY2, out_bytes);
    L.synchronize();
    size_t bad = 0, bad2 = 0;
    for (uint32_t t = 0; t < f.ntok; t++)
      for (size_t i = 0; i < (size_t)f.N * elem; i++)
        bad += h0[(size_t)t * f.ldy * elem + i] != h1[(size_t)t * f.ldy * elem + i];
    if (f.yhalf) {
      const auto *h1u = reinterpret_cast<const uint16_t *>(h1);
      for (uint32_t t = 0; t < f.ntok; t++)
        for (size_t i = 0; i < f.N; i++) bad2 += h1u[(size_t)t * f.ldy + i] != h3[(size_t)t * f.ldy + i];
    }
    if (bad || bad2)
      std::fprintf(stderr, "engine: big tile self-check T %u/%u N %u ldy %u K %u %s %s band %u: %zu B differ, %zu in Y2\n",
                   f.ntok, f.mrows, f.N, f.ldy, f.K, f.bf ? "bf16" : "f16", f.yhalf ? "f16" : "f32", f.band, bad,
                   bad2);
    ok = ok && bad == 0 && bad2 == 0;
    rt_->free(h0);
    rt_->free(h1);
    rt_->free(h3);
    rt_->free(dW);
    rt_->free(dX);
    rt_->free(dT);
    rt_->free(dRef);
    rt_->free(dR2);
    rt_->free(dY);
    rt_->free(dY2);
    rt_->free(dWp);
    rt_->free(dXp);
  }
  // big_dense's extra kernel: dequant_f16_p's packed values against dequant_f16's, for each dense type the card holds.
  // Both take the runs layout's field offsets from the matrix's whole block count, so rows is the matrix's.
  {
    Card &card = *cards_[c];
    std::vector<std::pair<uint32_t, const Mat *>> dense;
    for (uint32_t l = card.l0; l < card.l1; l++) {
      auto &L = card.layers[l];
      for (const Mat *m : {&L.qkv, &L.z, &L.out, &L.q, &L.k, &L.v, &L.o, &L.sh_gate, &L.sh_up, &L.sh_down}) {
        if (detail::is_raw(m->type) || m->rows < 128 || m->K % 32 != 0) continue;
        bool seen = false;
        for (auto &d : dense) seen = seen || d.first == m->type;
        if (!seen) dense.push_back({m->type, m});
      }
    }
    for (auto &[type, m] : dense)
      ok = alchemist::big_dequant_matches(*rt_, *lib_, c, type, m->p, m->rows, m->K, m->bpr, card.grids) && ok;
  }
  return ok;
}

void Model::big_prompt_buffers(Card &card) {
  PromptCard &P = *card.pc;
  uint64_t w16 = 0;
  for (uint32_t l = card.l0; l < card.l1; l++) {
    auto &L = card.layers[l];
    for (const Mat *m : {&L.qkv, &L.z, &L.out, &L.q, &L.k, &L.v, &L.o, &L.sh_gate, &L.sh_up, &L.sh_down})
      w16 = std::max<uint64_t>(w16, (uint64_t)m->rows * m->K);
  }
  P.w16 = static_cast<uint16_t *>(rt_->alloc_device(card.dev, std::max<uint64_t>(w16 * 2, 256)));
}

// The packed operands take device memory the expert cache was sized without: allocate them from the reserve, after
// load_experts, so the switch does not change the cache. A card with no room keeps the plain path.
void Model::big_check_cards() {
  if (!tmax_) return;
  // The big tile reads whole 128-row tiles of the packed operands: a matrix's rows are rounded up to that tile, so a
  // shape whose N or rows are not a multiple of 128 still reads within its allocation (kernels/gemm_big.cl's stage).
  auto packed_rows = [](uint64_t rows) { return (rows + 127) / 128 * 16; };
  for (auto &card : cards_) {
    if (!card->pc) continue;
    PromptCard &P = *card->pc;
    if (!rt_->cards()[card->dev].is_hpg()) continue;
    uint64_t pk_w = 0, pk_x = 0;
    const uint64_t T = tmax_;
    for (uint32_t l = card->l0; l < card->l1; l++) {
      auto &L = card->layers[l];
      for (const Mat *m : {&L.qkv, &L.z, &L.out, &L.q, &L.k, &L.v, &L.o, &L.sh_gate, &L.sh_up, &L.sh_down}) {
        const uint64_t ks = (m->K + 15) / 16;
        pk_w = std::max<uint64_t>(pk_w, packed_rows(m->rows) * ks * 64);
        pk_x = std::max<uint64_t>(pk_x, packed_rows(T) * ks * 64);
      }
    }
    // gemm's other big-tile products (hc_up, PLE, indexer, router); hc_down is banded by big_hc_down, and Ly.ab
    // (N<128) stays on gemm_hpg, so P.xp does not grow 4x for K=hc_dim.
    for (const auto &[rows, K] : {std::pair<uint64_t, uint64_t>{shape_.hc_dim(), shape_.hc_lr},
                                  {shape_.hc_dim(), shape_.embd},
                                  {shape_.embd, shape_.embd},
                                  {(uint64_t)(shape_.idx_h + 1) * shape_.idx_d, shape_.embd},
                                  {(uint64_t)shape_.experts + 1, shape_.embd}}) {
      const uint64_t ks = (K + 15) / 16;
      pk_w = std::max<uint64_t>(pk_w, packed_rows(rows) * ks * 64);
      pk_x = std::max<uint64_t>(pk_x, packed_rows(T) * ks * 64);
    }
    const uint64_t want = pk_w * 4 + (64u << 10) + pk_x * 4 + (64u << 10);
    if (rt_->device_bytes(card->dev) + want > rt_->cards()[card->dev].memory) continue;
    P.wp = reinterpret_cast<uint32_t *>(alchemist::big_alloc(*rt_, card->dev, pk_w * 4 + (64u << 10), *card->up));
    P.wcap = pk_w;
    P.xp = reinterpret_cast<uint32_t *>(alchemist::big_alloc(*rt_, card->dev, pk_x * 4 + (64u << 10), *card->up));
    P.xcap = pk_x;
    P.big_ok = big_self_check(card->dev);
    std::fprintf(stderr, "engine: card %u: big tile %s (check against gemm_f16)\n", card->dev, P.big_ok ? "on" : "off");
    std::fflush(stderr);
    if (!P.big_ok) {
      rt_->free(P.wp);
      rt_->free(P.xp);
      P.wp = P.xp = nullptr;
      P.wcap = P.xcap = 0;
    }
  }
}

bool Model::big_gemm(ze::List &list, uint32_t dev, const uint16_t *W, uint32_t N, uint32_t K, const uint16_t *x,
                     uint32_t ldx, void *y, uint32_t ldy, bool bf16, bool yhalf, uint32_t mode, float scale,
                     uint16_t *y2, ze_event_handle_t sig, const uint32_t *n, uint32_t rows) {
  PromptCard &P = *cards_[dev]->pc;
  const uint32_t ks = K / 16;
  const uint64_t ww = (uint64_t)((N + 127) / 128) * 16 * ks * 64;
  const uint64_t xw = (uint64_t)((rows + 127) / 128) * 16 * ks * 64;
  if (!(rt_->cards()[dev].is_hpg() && P.big_ok && P.wp && P.xp && ww <= P.wcap && xw <= P.xcap && K % 32 == 0 &&
        rows >= 128 && N >= 128))
    return false;
  const std::string tag = " " + std::to_string(N) + "x" + std::to_string(K) + " T" + std::to_string(rows);
  if (opt_.trace) list.label(std::string("pack_b") + tag);
  list.launch(kernel(dev, "pack", "pack_b"), {W, N, K, ks, P.wp}, (ks + 7) / 8, (N + 7) / 8, 1, 64, 1, 1);
  if (opt_.trace) list.label(std::string("pack_a") + tag);
  list.launch(kernel(dev, "pack", "pack_a"), {x, rows, K, ldx, ks, n, P.xp}, (ks + 7) / 8, (rows + 7) / 8, 1, 64, 1,
              1);
  const uint32_t nblk = (N + 127) / 128, mblk = (rows + 127) / 128;
  const uint32_t band = (uint64_t)N * K * 2 > (12u << 20) ? 4 : 0;
  if (opt_.trace) list.label(std::string("gemm_big_p") + tag);
  list.launch(kernel(dev, bf16 ? "gemm_big_bf16" : "gemm_big", "gemm_big_p"),
              {P.wp, P.xp, N, K, n, y, ldy, yhalf ? 1u : 0u, mode, scale, nblk, y2, rows, band}, nblk * mblk, 1, 1, 32,
              4, 1, sig);
  return true;
}

bool Model::big_dense(ze::List &list, uint32_t dev, const Mat &m, const uint16_t *x, uint32_t ldx, void *y,
                      uint32_t ldy, bool yhalf, uint16_t *y2, ze_event_handle_t sig, uint32_t T) {
  PromptCard &P = *cards_[dev]->pc;
  const uint32_t units = m.K / 32, kstep = m.K / 16;
  const uint64_t ww = (uint64_t)((m.rows + 127) / 128) * 16 * kstep * 64;
  const uint64_t xw = (uint64_t)((T + 127) / 128) * 16 * kstep * 64;
  if (!(rt_->cards()[dev].is_hpg() && P.wp && P.xp && P.big_ok && T >= 128 && m.rows >= 128 && ww <= P.wcap &&
        xw <= P.xcap && m.K % 32 == 0))
    return false;
  std::string mod = std::string("qgemm_") + ggml_type_label(m.type);
  for (auto &c : mod) c = (char)std::tolower(c);
  const uint32_t nblk = (m.rows + 127) / 128, mblk = (T + 127) / 128;
  const uint32_t band = (uint64_t)m.rows * m.K * 2 > (12u << 20) ? 4 : 0;
  const std::string tag = " " + std::to_string(m.rows) + "x" + std::to_string(m.K) + " T" + std::to_string(T);
  if (opt_.trace) list.label(std::string("dequant_f16_p") + tag);
  list.launch(kernel(dev, alchemist::qgemm_pack_module(mod), "dequant_f16_p"),
              {m.p, m.rows, m.bpr, 0u, units, P.wp, kstep, cards_[dev]->grids}, (units + 7) / 8, (m.rows + 7) / 8, 1,
              64, 1, 1);
  if (opt_.trace) list.label(std::string("pack_a") + tag);
  list.launch(kernel(dev, "pack", "pack_a"), {x, T, m.K, ldx, kstep, &pplan_->n, P.xp}, (kstep + 7) / 8,
              (T + 7) / 8, 1, 64, 1, 1);
  if (opt_.trace) list.label(std::string("gemm_big_p") + tag);
  list.launch(kernel(dev, "gemm_big", "gemm_big_p"),
              {P.wp, P.xp, m.rows, m.K, &pplan_->n, y, ldy, yhalf ? 1u : 0u, 0u, 1.0f, nblk, y2, T, band},
              nblk * mblk, 1, 1, 32, 4, 1, sig);
  return true;
}

// hc_down's packed big tile, in row bands that fit P.xcap: the same k16 sums as gemm_hpg. hc_down is the one dense
// product whose K-packed A outgrows P.xcap at 4,352 rows, so it is banded here instead of falling back to gemm_hpg.
bool Model::big_hc_down(ze::List &list, uint32_t dev, const uint16_t *W, const uint16_t *x, uint32_t ldx, float *y,
                        uint32_t ldy, const uint32_t *nt, uint32_t rows) {
  PromptCard &P = *cards_[dev]->pc;
  const uint32_t K = shape_.hc_dim(), N = shape_.hc_lr + shape_.hc, ks = K / 16;
  auto packed_rows = [](uint64_t r) { return (r + 127) / 128 * 16; };
  const uint64_t ww = packed_rows(N) * ks * 64;
  const uint32_t fit = P.xcap ? (uint32_t)(P.xcap / ((uint64_t)ks * 64 * 16)) : 0;
  const uint32_t band = fit * 128;
  if (!(rt_->cards()[dev].is_hpg() && P.big_ok && P.wp && P.xp && ww <= P.wcap && K % 32 == 0 && N >= 128 &&
        band >= 128 && rows >= 128))
    return false;
  const float one = 1.0f;
  if (opt_.trace) list.label("pack_b " + std::to_string(N) + "x" + std::to_string(K) + " T" + std::to_string(rows));
  list.launch(kernel(dev, "pack", "pack_b"), {W, N, K, ks, P.wp}, (ks + 7) / 8, (N + 7) / 8, 1, 64);
  const uint32_t nblk = (N + 127) / 128;
  // The list is cached per bucket: launch every band now, and the kernels mask by *ntok at execution.
  for (uint32_t off = 0; off < rows; off += band) {
    const uint32_t n = std::min(band, rows - off);
    if (opt_.trace) list.label("pack_a " + std::to_string(N) + "x" + std::to_string(K) + " T" + std::to_string(n));
    list.launch(kernel(dev, "pack", "pack_a"), {x + (size_t)off * ldx, n, K, ldx, ks, nt, P.xp}, (ks + 7) / 8,
                (n + 7) / 8, 1, 64);
    if (opt_.trace) list.label("gemm_big_p " + std::to_string(N) + "x" + std::to_string(K) + " T" + std::to_string(n));
    list.launch(kernel(dev, "gemm_big_bf16", "gemm_big_p"),
                {P.wp, P.xp, N, K, nt, y + (size_t)off * ldy, ldy, 0u, 0u, one, nblk,
                 static_cast<uint16_t *>(nullptr), n, 0u},
                nblk * ((n + 127) / 128), 1, 1, 32, 4, 1);
  }
  return true;
}

}  // namespace engine::qwen4exp

