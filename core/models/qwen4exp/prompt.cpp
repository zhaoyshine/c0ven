// The prompt path: a chunk of up to prompt_chunk tokens, in runs of consecutive tokens of up to PROMPT_MAX_RUNS
// sequences, in one pass on both cards (docs/DEVELOPING.md, "How a prompt chunk runs"). Each card records lists per
// chunk size (the powers of two from 64, and prompt_chunk) at load, one for a run and one for several; the kernels
// read the plans (PromptPlan) in host memory, so a list serves every chunk up to its size. The kernels that follow a
// sequence run once for all the runs, but for p_kv16 and the long runs' attention, once a run. The cards exchange fp16 partial sums twice per layer (ADR-0030).
#include <immintrin.h>
#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <thread>
#include <vector>

#include "models/qwen4exp/model_impl.h"

namespace engine::qwen4exp {

using namespace detail;

namespace {

// The events' kinds.
constexpr uint32_t kEx = 0, kStaged = 1, kFree = 2, kNgram = 3, kIdx = 4, kMix = 5, kLast = 6, kRouted = 7, kXg = 8, kCpu = 9;

uint32_t bucket(uint32_t n, uint32_t tmax) {
  uint32_t b = 64;
  while (b < n && b < tmax) b *= 2;
  return std::min(b, tmax);
}

// p_kv16's groups along the positions, each taking every kKv16Groups-th one.
constexpr uint32_t kKv16Groups = 4096;

// The most tiles the experts' assignments can take: every expert's last tile may be partial.
uint32_t max_tiles(uint32_t T, uint32_t used, uint32_t experts) {
  return (T * used + MOE_TILE - 1) / MOE_TILE + experts;
}

// The hyper-connections' down and inject products in one: low_rank + count values per row (324), stored a multiple of
// 16 apart (336: 64-byte rows).
uint32_t lri_w(const Shape &s) { return (s.hc_lr + s.hc + 15) / 16 * 16; }

}  // namespace

// kind kEx and kMix: (layer, exchange or block 0 or 1 as layer * 2 + which, card); kStaged, kFree, kRouted, kXg and
// kCpu: (layer, card); kNgram: the one event the host signals when the chunk's n-gram rows are in; kLast: (0, card).
uint32_t Model::pev(uint32_t kind, uint32_t layer, uint32_t c) const {
  const uint32_t C = ncards_, mix = 4 * shape_.layers * C + 1 + shape_.attn_layers() * C;
  if (kind == kEx) return layer * C + c;  // layer here is 2 l + which
  if (kind == kNgram) return 4 * shape_.layers * C;
  if (kind == kIdx) return 4 * shape_.layers * C + 1 + layer * C + c;  // layer here is the attention layer's index
  if (kind == kMix) return mix + layer * C + c;
  if (kind == kLast) return mix + 2 * shape_.layers * C + c;
  if (kind == kRouted) return mix + 2 * shape_.layers * C + C + layer * C + c;
  if (kind == kXg) return mix + 3 * shape_.layers * C + C + layer * C + c;
  if (kind == kCpu) return mix + 4 * shape_.layers * C + C + layer * C + c;
  return 2 * shape_.layers * C + (kind - 1) * shape_.layers * C + layer * C + c;
}

void Model::load_prompt(Card &card) {
  const uint16_t zero16 = 0;
  card.pc = std::make_unique<PromptCard>();
  PromptCard &P = *card.pc;
  const uint64_t T = tmax_;
  auto dev = [&](uint64_t bytes) { return static_cast<uint8_t *>(rt_->alloc_device(card.c, std::max<uint64_t>(bytes, 256))); };
  auto f32 = [&](uint64_t n) { return reinterpret_cast<float *>(dev(n * 4)); };
  auto u16 = [&](uint64_t n) { return reinterpret_cast<uint16_t *>(dev(n * 2)); };
  auto u32 = [&](uint64_t n) { return reinterpret_cast<uint32_t *>(dev(n * 4)); };
  P.R = f32(T * shape_.hc_dim());
  P.inj[0] = f32(T * shape_.hc);
  P.inj[1] = f32(T * shape_.hc);
  P.lr = f32(T * lri_w(shape_));
  P.rr = f32(T * shape_.hc);
  P.lrb = u16(T * shape_.hc_lr);
  P.x16 = u16(T * shape_.embd);
  P.xb = u16(T * shape_.embd);
  P.ab = f32(T * 2 * card.nvh);
  P.gb = f32(T * 2 * card.nvh);
  const uint64_t ow = std::max(card.nvh * shape_.gdn_d, card.nq * shape_.att_key);
  P.o16 = u16(T * ow);
  // Region A: the mix (n, nb, a), the experts (xg, hg, yg), or the PLE module (pk, N).
  {
    uint64_t mix = align256(T * shape_.hc_dim() * 2) * 2;
    uint64_t moe = align256(T * shape_.used * shape_.embd * 2) * 2 + align256(T * shape_.used * card.ff * 2);
    uint64_t ple = align256(T * shape_.hc_dim() * 4) * 2;
    P.reg_bytes[0] = std::max({mix, moe, ple});
    uint8_t *r = P.reg[0] = ncards_ == 1 ? static_cast<uint8_t *>(rt_->alloc_device_mapped(card.c, P.reg_bytes[0], P.reg0_cpu))
                                         : dev(P.reg_bytes[0]);
    P.a = reinterpret_cast<uint16_t *>(r);
    P.nb = reinterpret_cast<uint16_t *>(r + align256(T * shape_.hc_dim() * 2));
    P.xg = reinterpret_cast<uint16_t *>(r);
    P.yg = reinterpret_cast<uint16_t *>(r + align256(T * shape_.used * shape_.embd * 2));
    P.hg = reinterpret_cast<uint16_t *>(r + 2 * align256(T * shape_.used * shape_.embd * 2));
    P.pk = reinterpret_cast<float *>(r);
    P.N = reinterpret_cast<float *>(r + align256(T * shape_.hc_dim() * 4));
  }
  // Region B: DeltaNet (m, z, u, raw) or attention (Q, K, V, iq, scores, blocks, bscores, cells).
  {
    // The scores of this card's blocks only, as p_idx_score_xmx writes them: rows nbl apart.
    const uint64_t nbl = (opt_.max_ctx / shape_.idx_block + ncards_ - 1) / ncards_;
    uint64_t gdn[] = {T * card.nch * 4, T * card.nvh * shape_.gdn_d * 4, T * card.nch * 4,
                      T * card.nvh * shape_.gdn_d * 4};
    uint64_t att[] = {T * card.nq * 2 * shape_.att_key * 4, T * card.nkv * shape_.att_key * 4,
                      T * card.nkv * shape_.att_key * 4,
                      T * (shape_.idx_h + 1) * shape_.idx_d * 4, T * nbl * 4, T * (shape_.idx_blocks() + 1) * 4,
                      T * (shape_.idx_blocks() + 1) * 4, T * shape_.idx_cells() * 4};
    uint64_t sg = 0, sa = 0;
    for (uint64_t b : gdn) sg += align256(b);
    for (uint64_t b : att) sa += align256(b);
    P.reg_bytes[1] = std::max(sg, sa);
    uint8_t *r = P.reg[1] = dev(P.reg_bytes[1]);
    uint8_t *at = r;
    float **gp[] = {&P.m, &P.z, &P.u, &P.raw};
    for (int i = 0; i < 4; i++) *gp[i] = reinterpret_cast<float *>(at), at += align256(gdn[i]);
    at = r;
    void **ap[] = {(void **)&P.Q, (void **)&P.K, (void **)&P.V, (void **)&P.iq, (void **)&P.scores,
                   (void **)&P.blocks, (void **)&P.bscores, (void **)&P.cells};
    for (int i = 0; i < 8; i++) *ap[i] = at, at += align256(att[i]);
  }
  P.ncells = u32(T);
  P.cand = u32(T * shape_.idx_cand());
  if (ncards_ == 1 || p2p_) P.cand_peer = u32(T * shape_.idx_cand());
  P.merged = f32(T * 2 * (shape_.idx_blocks() + 1));
  P.kh = u16((uint64_t)opt_.max_ctx * card.nkv * shape_.att_key);
  P.vh = u16((uint64_t)opt_.max_ctx * card.nkv * shape_.att_key);
  P.apart = f32((uint64_t)PROMPT_MAX_RUNS * PROMPT_SHORT_RUN * card.nq * shape_.att_splits() * (shape_.att_key + 2));
  P.hp = card.nkv * Q_ATT_SLOTS;
  P.qt = u16(T * shape_.att_key * P.hp);
  // The pooled keys split for p_idx_score_xmx (p_idx_ksplit).
  P.ikh = u16((uint64_t)kv_pages_ / ncards_ * shape_.idx_d);
  P.ikl = u16((uint64_t)kv_pages_ / ncards_ * shape_.idx_d);
  P.iqh = u16(T * shape_.idx_d * shape_.idx_h);  // and the queries (p_idx_qsplit)
  P.iql = u16(T * shape_.idx_d * shape_.idx_h);
  if (kv_res_) P.kvst = dev((uint64_t)2 * T * card.nkv * shape_.kv_head_bytes());  // p_attn_prep's staging, K then V
  card.up->fill(P.qt, &zero16, 2, T * shape_.att_key * P.hp * 2);
  P.rl = f32(T * (shape_.experts + 1));
  P.ids = reinterpret_cast<int32_t *>(u32(T * shape_.used));
  P.w = f32(T * shape_.used);
  P.cnt = u32(shape_.experts);
  P.base = u32(shape_.experts);
  P.cursor = u32(shape_.experts);
  P.inv = u32(T * shape_.used);
  P.ntiles_c = u32(1);
  P.ntiles_s = u32(1);
  P.tiles_c = reinterpret_cast<MoeTile *>(dev(max_tiles((uint32_t)T, shape_.used, shape_.experts) * sizeof(MoeTile)));
  P.tiles_s = reinterpret_cast<MoeTile *>(dev(max_tiles((uint32_t)T, shape_.used, shape_.experts) * sizeof(MoeTile)));
  P.shg = f32(T * card.ff);
  P.shu = f32(T * card.ff);
  P.shh = u16(T * card.ff);
  P.s = f32(T * shape_.embd);
  P.part = u16(T * shape_.embd);
  if (ncards_ == 1 || p2p_) {
    P.recv[0] = u16(T * shape_.embd);
    P.recv[1] = u16(T * shape_.embd);
  }
  P.ub = u16(T * shape_.embd);
  P.pv = f32(T * shape_.embd);
  P.gates = f32(T * shape_.hc);
  uint64_t w16 = 0, pk_w = 0, pk_x = 0;
  // The big tile reads whole 128-row tiles of the packed operands: a matrix's rows are rounded up to that tile, so a
  // shape whose N or rows are not a multiple of 128 still reads within its allocation (kernels/gemm_big.cl's stage).
  auto packed_rows = [](uint64_t rows) { return (rows + 127) / 128 * 16; };
  for (auto &L : card.layers)
    for (const Mat *m : {&L.qkv, &L.z, &L.out, &L.q, &L.k, &L.v, &L.o, &L.sh_gate, &L.sh_up, &L.sh_down}) {
      w16 = std::max<uint64_t>(w16, (uint64_t)m->rows * m->K);
      const uint64_t ks = (m->K + 15) / 16;
      pk_w = std::max<uint64_t>(pk_w, packed_rows(m->rows) * ks * 64);
      pk_x = std::max<uint64_t>(pk_x, packed_rows(T) * ks * 64);  // the activation tile's words
    }
  // gemm()'s other big-tile products (hc_up, PLE, indexer, router); hc_down (N=324, K=10240) and Ly.ab (N<128) stay on
  // gemm_hpg so P.xp does not grow 4x for K=hc_dim.
  for (const auto &[rows, K] : {std::pair<uint64_t, uint64_t>{shape_.hc_dim(), shape_.hc_lr},
                                {shape_.hc_dim(), shape_.embd},
                                {shape_.embd, shape_.embd},
                                {(uint64_t)(shape_.idx_h + 1) * shape_.idx_d, shape_.embd},
                                {(uint64_t)shape_.experts + 1, shape_.embd}}) {
    const uint64_t ks = (K + 15) / 16;
    pk_w = std::max<uint64_t>(pk_w, packed_rows(rows) * ks * 64);
    pk_x = std::max<uint64_t>(pk_x, packed_rows(T) * ks * 64);
  }
  if (rt_->cards()[card.c].is_hpg()) {
    // Share one weight scratch buffer between w16 (fallback dequant) and wp (big-tile packed weights).
    const uint64_t wbytes = std::max(w16 * 2, pk_w * 4 + (64u << 10));
    uint8_t *wbuf = dev(wbytes);
    P.w16 = reinterpret_cast<uint16_t *>(wbuf);
    P.wp = reinterpret_cast<uint32_t *>(wbuf);
    P.wcap = pk_w;
    P.xp = reinterpret_cast<uint32_t *>(dev(pk_x * 4 + (64u << 10)));
    P.xcap = pk_x;
  } else {
    P.w16 = u16(w16);
  }
  if ((opt_.profile_routing || opt_.adapt_swaps) && card.c == 0) {
    const uint32_t z = 0;
    P.prof = u32(shape_.layers * shape_.experts);
    card.up->fill(P.prof, &z, 4, shape_.layers * shape_.experts * 4);
    card.up->synchronize();
  }
  const uint32_t zero = 0;
  card.up->fill(P.cnt, &zero, 4, shape_.experts * 4);
  card.up->synchronize();
}

// The staging buffer, the experts' staging maps, and the copy list that streams the experts a chunk of more than
// kFetchRows needs: every layer's uncached experts, card c's half of gate and up and its region of down, into slot
// l % 2, after the chunk's list has freed that slot (event kFree of layer l - 2); event kStaged of layer l says they
// are in. A slot holds every expert the cache may leave out of the largest layer (HostLayer::pieces). Shorter chunks
// fetch their experts on the fetch list (fetch_experts).
void Model::record_prompt_copy(Card &card) {
  PromptCard &P = *card.pc;
  for (auto &hl : host_layers_) P.stage_slot = std::max<uint64_t>(P.stage_slot, hl->pieces.size() * hl->stg_bytes);
  if (P.stage_slot)
    P.stage = static_cast<uint8_t *>(rt_->alloc_device_mapped(card.c, 2 * P.stage_slot + QUANT_FILE_PAD, P.stage_cpu));
  for (uint32_t l = 0; l < shape_.layers; l++)
    P.stage_map.push_back(upload<int32_t>(card, host_layers_[l]->stage_of.data(), shape_.experts * 4));
  if (copy_2d_arena_ || !P.stage_cpu) P.copy = prompt_copies(card, staging_now(), copy_count_);
  if (P.stage_slot) {
    P.routed = static_cast<uint32_t *>(rt_->alloc_host((size_t)shape_.layers * shape_.experts * 4));
    // Written once here, so the first chunk's reads of the counts take no page faults (fetch_experts counts them).
    std::memset(P.routed, 0, (size_t)shape_.layers * shape_.experts * 4);
    // The staging buffer written once by the runtime, through an immediate list: pages touched through the mapping
    // before the runtime's first copy into them fault again after it (ADR-0065), so that copy comes first.
    ze::List warm(*rt_, card.c, ze::List::immediate, true);
    const HostLayer &hl = *host_layers_[0];
    const uint64_t piece = hl.stg_up_off;
    for (uint64_t off = 0; off < 2 * P.stage_slot; off += piece)
      warm.copy(P.stage + off, hl.pieces[0], std::min(piece, 2 * P.stage_slot - off));
    warm.synchronize();
    // Once more through the mapping, after that copy: the first write to each page takes a fault, and pages written
    // before the runtime's first copy fault again after it (ADR-0065). The zeros clobber the copy's bytes; nothing
    // reads the buffer before a chunk stages its experts over them.
    const bool wb = rt_->cards()[card.c].writeback_mapping;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint64_t off = 0; off < 2 * P.stage_slot; off += 4096) {
      *(volatile uint8_t *)(P.stage_cpu + off) = 0;
      if (wb) ze::flush_cpu_writes(P.stage_cpu + off, 1);
    }
    _mm_sfence();
    std::fprintf(stderr, "engine: card %u: the staging buffer's %.2f GiB touched through the mapping in %.0f ms\n",
                 card.c, 2.0 * P.stage_slot / (1ull << 30),
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    // On one card the CPU also computes the rarest experts, and writes their rows of yg the same way.
    if (opt_.rare_on_cpu && ncards_ == 1 && P.reg0_cpu) {
      const uint64_t bytes = (uint64_t)std::min(tmax_, kFetchRows) * shape_.used * shape_.embd * 2;
      if (!xg_host_) xg_host_ = static_cast<uint16_t *>(rt_->alloc_host(bytes));
      P.xg_host = xg_host_;
      P.yg_cpu = P.reg0_cpu + (reinterpret_cast<uint8_t *>(P.yg) - P.reg[0]);
      uint8_t *yg = reinterpret_cast<uint8_t *>(P.yg);
      for (uint64_t off = 0; off < bytes; off += piece) warm.copy(yg + off, hl.pieces[0], std::min(piece, bytes - off));
      warm.synchronize();
      for (uint64_t off = 0; off < bytes; off += 4096) {
        *(volatile uint8_t *)(P.yg_cpu + off) = 0;
        if (wb) ze::flush_cpu_writes(P.yg_cpu + off, 1);
      }
      _mm_sfence();
    }
  }
}

// Every card has a staging buffer or none, as every card stages the same experts.
uint32_t Model::fetch_rows() const {
  if (cards_.empty() || !cards_[0]->pc || !cards_[0]->pc->stage_cpu) return 0;
  return copy_2d_arena_ ? kFetchRows : tmax_;
}

// The chunk's list copies each layer's routing counts to P.routed and signals kRouted after p_moe_count; it waits
// on kStaged before the staged experts' products. Each layer's experts go into slot l % 2 once kFree of layer l - 2
// says the chunk is done with it. Every expert the chunk routes to is staged before kStaged, so the products are the
// recorded list's; which experts go ahead of the router changes only the time.
void Model::fetch_experts(uint32_t c, const std::vector<std::vector<uint32_t>> &order, bool rare) {
  Card &card = *cards_[c];
  PromptCard &P = *card.pc;
  const bool wb = rt_->cards()[c].writeback_mapping;
  const uint64_t f0 = (uint64_t)c * card.ff;
  // Expert e of layer l into its staging position: the same three copies as prompt_copies' for a run of one, written
  // through the CPU's mapping of the buffer (docs/measurements/MEASUREMENTS.md#2026-11-05-staging-through-a-mapping).
  auto one = [&](const HostLayer &hl, uint8_t *slot, uint32_t e) {
    const ExpertWeights &w = hl.weights[e];
    const uint64_t half = card.ff * hl.gate_row_bytes, dpart = hl.down_bytes / hl.down_parts;
    const uint64_t d0 = hl.down_parts > 1 ? c * dpart : 0;
    uint8_t *to = P.stage_cpu + (slot - P.stage) + (uint64_t)hl.stage_of[e] * hl.stg_bytes;
    std::memcpy(to, w.gate + f0 * hl.gate_row_bytes, half);
    std::memcpy(to + hl.stg_up_off, w.up + f0 * hl.gate_row_bytes, half);
    std::memcpy(to + hl.stg_down_off, w.down + d0, dpart);
    if (wb) {
      ze::flush_cpu_writes(to, half);
      ze::flush_cpu_writes(to + hl.stg_up_off, half);
      ze::flush_cpu_writes(to + hl.stg_down_off, dpart);
    }
  };
  // Bounded as ze::List::synchronize is: a list whose engine was reset never signals.
  auto wait = [](ze_event_handle_t e) {
    const ze_result_t r = zeEventHostSynchronize(e, 60'000'000'000ull);
    if (r == ZE_RESULT_NOT_READY) throw std::runtime_error("fetch_experts: the chunk's list stopped signalling");
    ZE_CHECK(r);
  };
  std::vector<uint8_t> done(shape_.experts);
  const uint32_t cpu_rows = rare ? kCpuRows : 0;
  // The thread's page faults while it writes each layer's experts and waits for the router. The load's touch leaves
  // none for the mapping's writes, so any here say the driver moved the buffer, or the CPU's writes fault for another
  // reason, and the chunk was slower for it (ADR-0065).
  long faults = 0;
  for (uint32_t l = 0; l < shape_.layers; l++) {
    const HostLayer &hl = *host_layers_[l];
    uint8_t *slot = P.stage + (l % 2) * P.stage_slot;
    const ze_event_handle_t routed = (*pevents_)[pev(kRouted, l, c)];
    if (l >= 2) wait((*pevents_)[pev(kFree, l - 2, c)]);
    rusage r0 = {};
    getrusage(RUSAGE_THREAD, &r0);
    std::fill(done.begin(), done.end(), 0);
    for (uint32_t e : order[l]) {
      if (zeEventQueryStatus(routed) == ZE_RESULT_SUCCESS) break;
      one(hl, slot, e);
      done[e] = 1;
    }
    wait(routed);
    const uint32_t *cnt = P.routed + (size_t)l * shape_.experts;
    for (uint32_t e : hl.uncached)
      if (cnt[e] > cpu_rows && !done[e]) one(hl, slot, e);
    (void)ze::readback_mapped_byte(P.stage_cpu, wb);
    rusage r1 = {};
    getrusage(RUSAGE_THREAD, &r1);
    faults += r1.ru_minflt - r0.ru_minflt + r1.ru_majflt - r0.ru_majflt;
    ZE_CHECK(zeEventHostSignal((*pevents_)[pev(kStaged, l, c)]));
  }
  if (faults > 0)
    std::fprintf(stderr, "engine: card %u: a short chunk's writes to the staging buffer took %ld page faults\n", c,
                 faults);
}

void Model::rare_experts() {
  PromptCard &P = *cards_[0]->pc;
  const bool wb = rt_->cards()[0].writeback_mapping;
  const uint32_t E = shape_.embd;
  struct Rows {
    uint32_t base, n, tok;  // the expert's first row in xg and yg, its row count, and its first row here
  };
  std::vector<Rows> rows;
  std::vector<CpuExperts::Job> jobs;
  std::vector<float> x, y;
  std::vector<uint16_t> y16;
  std::vector<uint8_t> uncached(shape_.experts);
  for (uint32_t l = 0; l < shape_.layers; l++) {
    const ze_result_t r = zeEventHostSynchronize((*pevents_)[pev(kXg, l, 0)], 60'000'000'000ull);
    if (r == ZE_RESULT_NOT_READY) throw std::runtime_error("the chunk's list stopped signalling");
    ZE_CHECK(r);
    const HostLayer &hl = *host_layers_[l];
    const uint32_t *cnt = P.routed + (size_t)l * shape_.experts;
    std::fill(uncached.begin(), uncached.end(), 0);
    for (uint32_t e : hl.uncached) uncached[e] = 1;
    rows.clear(), jobs.clear();
    uint32_t tok = 0, base = 0;
    for (uint32_t e = 0; e < shape_.experts; e++) {
      const uint32_t n = cnt[e];
      if (n && uncached[e] && n <= kCpuRows) {
        rows.push_back({base, n, tok});
        for (uint32_t i = 0; i < n; i++) jobs.push_back({hl.weights[e], tok++, 1.0f});
      }
      base += n;
    }
    if (tok) {
      x.resize((size_t)tok * E), y.resize((size_t)tok * E), y16.resize((size_t)tok * E);
      const bool pairs = quant_pairs_sigma(hl.shape.gate_type);  // p_moe_scatter's order of xg
      pool_->run(rows.size(), [&](uint64_t i) {
        const Rows &g = rows[i];
        for (uint32_t j = 0; j < g.n; j++) {
          float *v = x.data() + (size_t)(g.tok + j) * E;
          ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(P.xg_host + (size_t)(g.base + j) * E), v, E);
          if (pairs)
            for (uint32_t k = 0; k + 3 < E; k += 4) std::swap(v[k + 1], v[k + 2]);
        }
      });
      cpu_->compute_many(hl.shape, jobs, tok, x.data(), E, y.data(), E);
      pool_->run(tok, [&](uint64_t i) {
        ggml_fp32_to_fp16_row(y.data() + i * E, reinterpret_cast<ggml_fp16_t *>(y16.data() + i * E), E);
      });
      uint16_t *to = reinterpret_cast<uint16_t *>(P.yg_cpu);
      for (const Rows &g : rows) {
        std::memcpy(to + (size_t)g.base * E, y16.data() + (size_t)g.tok * E, (size_t)g.n * E * 2);
        if (wb) ze::flush_cpu_writes(to + (size_t)g.base * E, (size_t)g.n * E * 2);
      }
      (void)ze::readback_mapped_byte(P.yg_cpu, wb);  // returns once the writes before it have reached the card
    }
    ZE_CHECK(zeEventHostSignal((*pevents_)[pev(kCpu, l, 0)]));
  }
}

Model::Staging Model::staging_now() const {
  Staging st(shape_.layers);
  for (uint32_t l = 0; l < shape_.layers; l++)
    for (uint32_t e : host_layers_[l]->uncached) {
      // From the arena piece, not the weights: a swap's outgoing expert reads from the piece the swap thread filled
      // until its move into this one is settled (settle_moves).
      const HostLayer &hl = *host_layers_[l];
      uint8_t *p = hl.arena[e];
      st[l].push_back({p, p + hl.gate_bytes, p + 2 * hl.gate_bytes, hl.down_parts});
    }
  return st;
}

// The copy list that stages each layer's experts st names, from their arena pieces. A swap leaves each staging slot's
// piece where it was (swap_maps), so the list is recorded again only when the uncached experts grow or shrink
// (kv_share.cpp). copies: the list's copies.
std::unique_ptr<ze::List> Model::prompt_copies(Card &card, const Staging &st, uint32_t &copies) {
  PromptCard &P = *card.pc;
  auto list = std::make_unique<ze::List>(*rt_, card.c, ze::List::regular, true);
  ze::List &L = *list;
  const uint64_t f0 = (uint64_t)card.c * card.ff;
  copies = 0;
  for (uint32_t l = 0; l < shape_.layers; l++) {
    const HostLayer &hl = *host_layers_[l];
    const std::vector<ExpertWeights> &sw = st[l];
    if (l >= 2) L.wait({(*pevents_)[pev(kFree, l - 2, card.c)]});
    uint8_t *slot = P.stage + (l % 2) * P.stage_slot;
    const uint64_t half = card.ff * hl.gate_row_bytes, dpart = hl.down_bytes / hl.down_parts;
    const uint64_t d0 = hl.down_parts > 1 ? card.c * dpart : 0;
    // Experts adjacent in the arena (load lays them out so) take one region copy a matrix: each copy has a fixed
    // cost, higher from the anonymous arena (docs/measurements/MEASUREMENTS.md#2026-10-17-anon-arena-default). A run ends at a
    // piece's end or where a swap put an expert in a spare piece.
    const uint64_t stride = align256(2 * hl.gate_bytes + hl.down_bytes);
    if (!rt_->cards()[card.c].copy_2d_arena) {
      for (size_t i = 0; i < sw.size(); i++) {
        const ExpertWeights &w = sw[i];
        uint8_t *dst = slot + i * hl.stg_bytes;
        L.copy(dst, w.gate + f0 * hl.gate_row_bytes, half);
        L.copy(dst + hl.stg_up_off, w.up + f0 * hl.gate_row_bytes, half);
        L.copy(dst + hl.stg_down_off, w.down + d0, dpart);
        copies += 3;
      }
    } else {
      for (size_t i = 0, n; i < sw.size(); i += n) {
        const ExpertWeights &w = sw[i];
        for (n = 1; i + n < sw.size(); n++) {
          const ExpertWeights &x = sw[i + n];
          if (x.gate != w.gate + n * stride || x.up != w.up + n * stride || x.down != w.down + n * stride) break;
        }
        uint8_t *dst = slot + i * hl.stg_bytes;
        L.copy_rows(dst, hl.stg_bytes, w.gate + f0 * hl.gate_row_bytes, stride, half, n);
        L.copy_rows(dst + hl.stg_up_off, hl.stg_bytes, w.up + f0 * hl.gate_row_bytes, stride, half, n);
        L.copy_rows(dst + hl.stg_down_off, hl.stg_bytes, w.down + d0, stride, dpart, n);
        copies += 3;
      }
    }
    L.signal((*pevents_)[pev(kStaged, l, card.c)]);
  }
  L.close();
  return list;
}

// The list for chunks of up to T rows in up to `runs` runs (1 or PROMPT_MAX_RUNS).
// On Alchemist
ze::List &Model::prompt_list(Card &card, uint32_t T, uint32_t runs) {
  PromptCard &P = *card.pc;
  const uint32_t key = runs << 16 | T;
  auto it = P.lists.find(key);
  if (it != P.lists.end()) return *it->second;
  if (rt_->cards()[card.c].is_hpg() && P.lists.size() >= 4) {
    const uint32_t keep = 1u << 16 | tmax_;
    for (auto victim = P.lists.begin(); victim != P.lists.end();) {
      if (victim->first != keep && victim->first != P.last) {
        if (auto tit = P.trace.find(victim->first); tit != P.trace.end()) {
          rt_->free(tit->second);
          P.trace.erase(tit);
        }
        victim = P.lists.erase(victim);
        break;
      }
      ++victim;
    }
  }
  auto list = std::make_unique<ze::List>(*rt_, card.c, ze::List::regular);
  ze::List &L = *list;
  if (opt_.trace) {
    const size_t cap = 1 << 16;
    P.trace[key] = static_cast<uint64_t *>(rt_->alloc_host(cap * 8));
    L.trace(P.trace[key], cap);
  }
  const uint32_t c = card.c, C = ncards_;
  auto q4 = [&](const char *name) { return kernel(c, prompt_module_, name); };
  const PromptPlan *pp = pplan_;
  // The runs' plans and positions, for the kernels that follow a sequence: each runs once for all of them, by row or
  // with a group a run (z, `runs` of them); p_kv16 and the long runs' attention once a run, as kh and vh hold one.
  auto run = [&](uint32_t r) { return pplan_ + 1 + r; };
  auto *runs_p = run(0);
  const uint32_t pstride = ppos_run();
  const float one = 1.0f;
  const uint32_t zero = 0;
  const uint32_t nb_max = opt_.max_ctx / shape_.idx_block, mt = max_tiles(T, shape_.used, shape_.experts);
  // Track
  // skip
  // overwrites
  struct PackedA {
    const uint16_t *x = nullptr;
    uint32_t rows = 0, K = 0, ldx = 0;
    const uint32_t *ntok = nullptr;
  } packed_a;
  auto invalidate_pack_a = [&] { packed_a = {}; };
  auto pack_a_cached = [&](const uint16_t *x, uint32_t rows, uint32_t K, uint32_t ldx, uint32_t ks, const uint32_t *nt,
                           const std::string &tag) {
    if (packed_a.x == x && packed_a.rows == rows && packed_a.K == K && packed_a.ldx == ldx && packed_a.ntok == nt)
      return;
    if (opt_.trace) L.label(std::string("pack_a") + tag);
    L.launch(kernel(c, "pack", "pack_a"), {x, rows, K, ldx, ks, nt, P.xp}, (ks + 7) / 8, (rows + 7) / 8, 1, 64, 1, 1);
    packed_a = {x, rows, K, ldx, nt};
  };
  const bool hpg = rt_->cards()[c].is_hpg();
  // tm tiles of 8 tokens and tn tiles of 16 rows a sub-group, sg sub-groups a work-group (kernels/gemm.cl): 8, 2
  // and 4, or for bf16 4, 2 or 1 and 4 (modules gemm_bf16_t4n<tn>), or 4, 2 and 11 (gemm_bf16_t4n2s11). y2: a second
  // fp16 output, or null. nt and rows, for x and y from a row other than 0: where the count of tokens is, and the most.
  // Weights larger than the cards' 18 MiB cache (docs/measurements/MEASUREMENTS.md#2026-10-11-level-zero-report) are taken in
  // bands of 4 blocks of rows.
  auto gemm = [&](bool bf16, const uint16_t *W, uint32_t N, uint32_t K, const uint16_t *x, uint32_t ldx, void *y,
                  uint32_t ldy, bool yhalf, uint32_t mode, float scale, ze_event_handle_t sig = nullptr,
                  uint32_t tm = 8, uint32_t tn = 2, uint16_t *y2 = nullptr, uint32_t sg = 4,
                  const uint32_t *nt = nullptr, uint32_t rows = 0) {
    uint32_t yh = yhalf ? 1 : 0;
    const uint32_t *n = nt ? nt : &pplan_->n;
    if (!rows) rows = T;
    std::string mod = bf16 ? "gemm_bf16" : "gemm_f16";
    if (tm != 8 || tn != 2) mod += "_t" + std::to_string(tm) + "n" + std::to_string(tn);
    if (sg != 4) mod += "s" + std::to_string(sg);
    // Alchemist: the operands to the DPAS layout and the 128 x 128 tile (kernels/gemm_big.cl), the same sums as
    // gemm's. Where the packed copy does not fit the chunk's buffers, the plain loop stays. N and rows need not be
    // multiples of the tile: the epilogue masks what lies outside them and the stage fills the groups past the packed
    // rows with zero.
    const uint32_t ks = K / 16;
    const uint64_t ww = (uint64_t)((N + 127) / 128) * 16 * ks * 64;
    const uint64_t xw = (uint64_t)((rows + 127) / 128) * 16 * ks * 64;
    const bool big = hpg && P.big_ok && P.wp && P.xp && ww <= P.wcap && xw <= P.xcap && K % 32 == 0 && rows >= 128 &&
                     N >= 128;
    if (big) {
      const std::string tag = " " + std::to_string(N) + "x" + std::to_string(K) + " T" + std::to_string(rows);
      if (opt_.trace) L.label(std::string("pack_b") + tag);
      L.launch(kernel(c, "pack", "pack_b"), {W, N, K, ks, P.wp}, (ks + 7) / 8, (N + 7) / 8, 1, 64, 1, 1);
      pack_a_cached(x, rows, K, ldx, ks, n, tag);
      const uint32_t nblk = (N + 127) / 128, mblk = (rows + 127) / 128;
      const uint32_t band = (uint64_t)N * K * 2 > (12u << 20) ? 4 : 0;
      if (opt_.trace) L.label(std::string("gemm_big_p") + tag);
      L.launch(kernel(c, bf16 ? "gemm_big_bf16" : "gemm_big", "gemm_big_p"),
               {P.wp, P.xp, N, K, n, y, ldy, yhalf ? 1u : 0u, mode, scale, nblk, y2, rows, band}, nblk * mblk, 1, 1, 32,
               4, 1, sig);
      return;
    }
    if (opt_.trace) L.label(std::string(bf16 ? "gemm_bf16 " : "gemm_f16 ") + std::to_string(N) + "x" + std::to_string(K));
    const uint32_t band = (uint64_t)N * K * 2 > (18u << 20) ? 4 : 0;
    L.launch(kernel(c, mod, "gemm"), {W, N, K, K, x, ldx, n, y, ldy, yh, mode, scale, y2, band},
             (N + kSgSize * tn * sg - 1) / (kSgSize * tn * sg), (rows + 8 * tm - 1) / (8 * tm), 1, kSgSize * sg, 1,
             1, sig);
  };
  auto dense = [&](const Mat &m, const uint16_t *x, uint32_t ldx, void *y, uint32_t ldy, bool yhalf,
                   uint16_t *y2 = nullptr, ze_event_handle_t sig = nullptr) {
    std::string mod = std::string("qgemm_") + ggml_type_label(m.type);
    for (auto &ch : mod) ch = (char)std::tolower(ch);
    const uint32_t units = m.K / 32;
    // Alchemist: dequantise straight into the packed layout and multiply with the big tile (kernels/gemm_big.cl).
    const uint32_t kstep = m.K / 16;
    const uint64_t ww = (uint64_t)((m.rows + 127) / 128) * 16 * kstep * 64;
    const uint64_t xw = (uint64_t)((T + 127) / 128) * 16 * kstep * 64;
    const bool big = hpg && P.wp && P.xp && P.big_ok && T >= 128 && m.rows >= 128 && ww <= P.wcap && xw <= P.xcap &&
                     m.K % 32 == 0;
    if (big) {
      const uint32_t nblk = (m.rows + 127) / 128, mblk = (T + 127) / 128;
      const uint32_t band = (uint64_t)m.rows * m.K * 2 > (12u << 20) ? 4 : 0;
      const std::string tag = " " + std::to_string(m.rows) + "x" + std::to_string(m.K) + " T" + std::to_string(T);
      if (opt_.trace) L.label(std::string("dequant_f16_p") + tag);
      L.launch(kernel(c, mod, "dequant_f16_p"), {m.p, m.rows, m.bpr, zero, units, P.wp, kstep, card.grids},
               (units + 7) / 8, (m.rows + 7) / 8, 1, 64, 1, 1);
      pack_a_cached(x, T, m.K, ldx, kstep, &pplan_->n, tag);
      if (opt_.trace) L.label(std::string("gemm_big_p") + tag);
      L.launch(kernel(c, "gemm_big", "gemm_big_p"),
               {P.wp, P.xp, m.rows, m.K, &pplan_->n, y, ldy, yhalf ? 1u : 0u, 0u, 1.0f, nblk, y2, T, band}, nblk * mblk,
               1, 1, 32, 4, 1, sig);
      return;
    }
    L.launch(kernel(c, mod, "dequant_f16"), {m.p, m.rows, m.bpr, zero, units, P.w16, m.K, card.grids},
             (m.rows * units + 63) / 64, 1, 1, 64);
    gemm(false, P.w16, m.rows, m.K, x, ldx, y, ldy, yhalf, 0, 1.0f, sig, 8, 2, y2);
  };
  // An exchange: the kernel that makes each card's fp16 partial also writes it into the other card's memory (with peer
  // access, docs/measurements/MEASUREMENTS.md#2026-10-15-prompt-exchange-stores) or into pinned host memory (pex_,
  // ADR-0080), and signals; both cards add the two partials in card order, so their residuals stay the same. Exchange
  // e = 2 l + which uses slot e % 2: a card writes e + 2 only after the other card has sent e + 1, which follows
  // reading e.
  PromptCard *peer = C > 1 && p2p_ ? cards_[1 - c]->pc.get() : nullptr;
  // From layer 1's PLE module on, a chunk of kHcSplitRows or more splits the hyper-connections' rows between the
  // cards when peer access is available: card c keeps R for rows r0 .. r1 - 1 (prows_[c] of them) and sends the other
  // card its rows of the mixed x (event kMix). Without peer access, both cards compute every row (ADR-0080).
  const bool split = C > 1 && p2p_ && T >= kHcSplitRows;
  const bool fetch = T <= fetch_rows() && P.stage_cpu;  // the host fetches the uncached experts (fetch_experts)
  const uint32_t cpu_rows = fetch && T <= kFetchRows && P.xg_host ? kCpuRows : 0;
  const uint32_t half = split ? T / 2 : T;
  uint32_t r0 = 0, r1 = T;  // this card's rows, all of them until the split
  const uint32_t *nown = &pplan_->n;
  auto pex_slot = [&](uint32_t e, uint32_t who) -> uint16_t * {
    return pex_ + ((size_t)(e % 2) * C + who) * tmax_ * shape_.embd;
  };
  // next_norm: the norm of the block that follows, done with the combine (p_hc_combine_norm), or null.
  auto exchange = [&](uint32_t l, uint32_t which, const float *inj, const float *next_norm) {
    const uint16_t *p0 = P.part, *p1 = nullptr;
    if (C > 1) {
      const uint32_t e = 2 * l + which;
      const uint16_t *mine = p2p_ ? P.recv[e % 2] : pex_slot(e, 1 - c);
      L.wait({(*pevents_)[pev(kEx, e, 1 - c)]});
      p0 = c == 0 ? P.part : mine;
      p1 = c == 0 ? mine : P.part;
    }
    if (next_norm)
      L.launch(q4("p_hc_combine_norm"), {p0, p1, inj, next_norm, pp, P.R, P.rr, P.nb, r0, r1}, shape_.hc, r1 - r0, 1,
               256);
    else
      L.launch(q4("p_hc_combine"), {p0, p1, inj, pp, P.R, r0, r1}, shape_.embd / 64, r1 - r0, 1, 64);
  };
  // hc_down's packed big tile, in row bands that fit P.xcap: the same k16 sums as gemm_hpg (gemm_test checks
  // gemm_big_p against gemm_f16/bf16). hc_down is the one dense product whose K-packed A outgrows P.xcap at 4,352
  // rows, so it is banded here instead of falling back to gemm_hpg.
  auto hc_down = [&](const uint16_t *W, const uint16_t *x, uint32_t ldx, float *y, uint32_t ldy, const uint32_t *nt,
                     uint32_t rows) {
    const uint32_t K = shape_.hc_dim(), N = shape_.hc_lr + shape_.hc, ks = K / 16;
    auto packed_rows = [](uint64_t r) { return (r + 127) / 128 * 16; };
    const uint64_t ww = packed_rows(N) * ks * 64;
    const uint32_t fit = P.xcap ? (uint32_t)(P.xcap / ((uint64_t)ks * 64 * 16)) : 0;
    const uint32_t band = fit * 128;
    if (!(hpg && P.big_ok && P.wp && P.xp && ww <= P.wcap && K % 32 == 0 && N >= 128 && band >= 128 && rows >= 128)) {
      gemm(true, W, N, K, x, ldx, y, ldy, false, 0, one, nullptr, 4, 2, nullptr, (N + 31) / 32, nt, rows);
      return;
    }
    if (opt_.trace) L.label("pack_b " + std::to_string(N) + "x" + std::to_string(K) + " T" + std::to_string(rows));
    L.launch(kernel(c, "pack", "pack_b"), {W, N, K, ks, P.wp}, (ks + 7) / 8, (N + 7) / 8, 1, 64);
    const uint32_t nblk = (N + 127) / 128;
    const uint32_t n_act = std::min(rows, *nt);  // rows are the bucket's; the gemm() path writes only *ntok of them
    for (uint32_t off = 0; off < n_act; off += band) {
      const uint32_t n = std::min(band, n_act - off);
      if (opt_.trace) L.label("pack_a " + std::to_string(N) + "x" + std::to_string(K) + " T" + std::to_string(n));
      L.launch(kernel(c, "pack", "pack_a"), {x + (size_t)off * ldx, n, K, ldx, ks, nt, P.xp}, (ks + 7) / 8,
               (n + 7) / 8, 1, 64);
      if (opt_.trace) L.label("gemm_big_p " + std::to_string(N) + "x" + std::to_string(K) + " T" + std::to_string(n));
      L.launch(kernel(c, "gemm_big_bf16", "gemm_big_p"),
               {P.wp, P.xp, N, K, nt, y + (size_t)off * ldy, ldy, 0u, 0u, one, nblk,
                static_cast<uint16_t *>(nullptr), n, 0u},
               nblk * ((n + 127) / 128), 1, 1, 32, 4, 1);
    }
  };

  // normed: the combine before it already did the norm.
  // block: 2 l + i, for the event that says this card's rows of x are in the other card's.
  auto hc_mix = [&](const Layer &Ly, uint32_t i, bool normed, uint32_t block) {
    const uint32_t rows = r1 - r0;
    if (!normed) L.launch(q4("p_hc_norm"), {P.R, Ly.hc_norm[i], pp, P.rr, P.nb, r0, r1}, shape_.hc, rows, 1, 256);
    // Tiles of 4 tokens: faster with K or N short (docs/measurements/MEASUREMENTS.md#2026-10-15-prompt-gemm-tiles). From 1,024
    // rows one work-group takes all 324 columns, reading its tokens once (docs/measurements/MEASUREMENTS.md#2026-10-17-hc-lowrank).
    const uint16_t *nb = P.nb + (size_t)r0 * shape_.hc_dim();
    const uint32_t lrw = lri_w(shape_), lr_cols = shape_.hc_lr + shape_.hc;
    float *lr = P.lr + (size_t)r0 * lrw;
    if (rows >= 1024)  // every column in one work-group: a tile of 32 columns for each 32 of them (11 for 324)
      hc_down(Ly.hc_down[i], nb, shape_.hc_dim(), lr, lrw, nown, rows);
    else
      gemm(true, Ly.hc_down[i], lr_cols, shape_.hc_dim(), nb, shape_.hc_dim(), lr, lrw, false, 0, one, nullptr, 4, 1,
           nullptr, 4, nown, rows);
    L.launch(q4("p_hc_lr"), {P.lr, lrw, pp, P.lrb, P.inj[i], r0, r1}, (lr_cols + 63) / 64, rows, 1,
             64);
    invalidate_pack_a();
    gemm(true, Ly.hc_up[i], shape_.hc_dim(), shape_.hc_lr, P.lrb + (size_t)r0 * shape_.hc_lr, shape_.hc_lr,
         P.a + (size_t)r0 * shape_.hc_dim(), shape_.hc_dim(), true, 0, one, nullptr, 4, 2, nullptr, 4, nown, rows);
    const bool send = r1 - r0 < T;
    L.launch(q4("p_hc_mix"), {P.R, P.rr, Ly.hc_norm[i], P.a, pp, P.x16, P.xb, r0, r1, send ? peer->x16 : nullptr,
                              send ? peer->xb : nullptr},
             shape_.embd / 256, rows, 1, 64, 1, 1, send ? (*pevents_)[pev(kMix, block, c)] : nullptr);
    if (send) L.wait({(*pevents_)[pev(kMix, block, 1 - c)]});
    invalidate_pack_a();
  };

  L.launch(q4("p_hc_init"), {pembed_, pp, P.R}, shape_.hc_dim() / 64, T, 1, 64);
  for (uint32_t l = 0; l < shape_.layers; l++) {
    Layer &Ly = card.layers[l];
    HostLayer &hl = *host_layers_[l];
    if (l == 1) {  // the PLE module
      L.wait({(*pevents_)[pev(kNgram, 0, 0)]});
      // The rows as bf16, from host memory in one copy: a kernel reading them there is slow.
      L.copy(P.ub, pngram16_, (size_t)T * shape_.embd * 2);
      invalidate_pack_a();
      gemm(true, card.ple_k, shape_.hc_dim(), shape_.embd, P.ub, shape_.embd, P.pk, shape_.hc_dim(), false, 0, one);
      gemm(true, card.ple_v, shape_.embd, shape_.embd, P.ub, shape_.embd, P.pv, shape_.embd, false, 0, one);
      L.launch(q4("p_ple_gate"), {P.pk, P.R, card.ple_gk, card.ple_gq, pp, P.gates}, shape_.hc, T, 1, 256);
      L.launch(q4("p_ple_norm"), {P.pv, P.gates, card.ple_gc, pp, P.N}, shape_.hc, T, 1, 256);
      L.launch(q4("p_ple_conv"), {P.N, P.pv, P.gates, card.ple_conv, card.ple_hist, card.ple_stride, runs_p, P.R},
               shape_.hc_dim() / 64, T, 1, 64);
      L.launch(q4("p_ple_save"), {P.N, card.ple_hist, card.ple_stride, runs_p}, shape_.hc_dim() / 64, 1, runs, 64);
      if (split) r0 = c * half, r1 = r0 + half, nown = prows_ + c;
    }
    hc_mix(Ly, 0, l >= 2, 2 * l);  // after layer 0 the PLE module stands between the combine and the norm
    // Where this card's partial of exchange `which` also goes, and the event that says it is there.
    auto peer_part = [&](uint32_t which) -> uint16_t * {
      if (C <= 1) return nullptr;
      const uint32_t e = 2 * l + which;
      return p2p_ ? peer->recv[e % 2] : pex_slot(e, c);
    };
    auto sent = [&](uint32_t which) { return C > 1 ? (*pevents_)[pev(kEx, 2 * l + which, c)] : nullptr; };
    if (!Ly.attn) {
      const uint32_t nch = card.nch, nvo = card.nvh * shape_.gdn_d;
      dense(Ly.qkv, P.x16, shape_.embd, P.m, nch, false);
      dense(Ly.z, P.x16, shape_.embd, P.z, nvo, false);
      gemm(true, Ly.ab, 2 * card.nvh, shape_.embd, P.xb, shape_.embd, P.ab, 2 * card.nvh, false, 0, one, nullptr, 4, 1);
      L.launch(q4("p_gdn_conv"), {P.m, Ly.conv, Ly.conv_state, Ly.conv_stride, nch, runs_p, P.u}, (nch + 63) / 64, T,
               1, 64);
      L.launch(q4("p_gdn_conv_save"), {P.m, Ly.conv_state, Ly.conv_stride, nch, runs_p}, (nch + 63) / 64, 1, runs,
               64);
      L.launch(q4("p_gdn_l2norm"), {P.u, nch, pp}, 2 * card.nkh, T, 1, shape_.gdn_d);
      L.launch(q4("p_gdn_gates"), {P.ab, Ly.A, Ly.dt, card.nvh, pp, P.gb}, 1, T, 1, 64);
      L.launch(kernel(c, "qwen4exp_gdn", "p_gdn_recur"),
               {P.u, nch, P.gb, Ly.S, Ly.S_stride, card.nkh, card.nvh, runs_p, P.raw}, card.nvh * 8, 1, runs, 64);
      L.launch(q4("p_gdn_out"), {P.raw, P.z, Ly.ssm_norm, card.nvh, pp, P.o16}, card.nvh, T, 1, shape_.gdn_d);
      invalidate_pack_a();
      dense(Ly.out, P.o16, nvo, P.part, shape_.embd, true, peer_part(0), sent(0));
    } else {
      const uint32_t nqo = card.nq * shape_.att_key;
      dense(Ly.q, P.x16, shape_.embd, P.Q, card.nq * 2 * shape_.att_key, false);
      dense(Ly.k, P.x16, shape_.embd, P.K, card.nkv * shape_.att_key, false);
      dense(Ly.v, P.x16, shape_.embd, P.V, card.nkv * shape_.att_key, false);
      gemm(true, Ly.idx_w, (shape_.idx_h + 1) * shape_.idx_d, shape_.embd, P.xb, shape_.embd, P.iq,
           (shape_.idx_h + 1) * shape_.idx_d, false, 0, one);
      L.launch(q4("p_attn_prep"), {P.Q, P.K, P.V, Ly.qn, Ly.kn, card.nq, card.nkv, Ly.kc, Ly.vc, card.ptab, npp_,
                                   runs_p, ppos_, pstride, P.qt, P.hp, kv_res_ ? P.kvst : nullptr,
                                   kv_res_ ? P.kvst + (uint64_t)T * card.nkv * shape_.kv_head_bytes() : nullptr,
                                   Ly.where, yarn_fs_, yarn_low_, yarn_high_},
               card.nq + card.nkv, T, 1, shape_.att_key);
      if (kv_res_)
        L.launch(q4("p_kv_flush"), {P.kvst, P.kvst + (uint64_t)T * card.nkv * shape_.kv_head_bytes(), Ly.khost,
                                    Ly.vhost, card.ptab, npp_, card.nkv, runs_p}, (T + 15) / 16, 1, 1, 256);
      // The indexer, split by position: each card scores its own blocks, the cards swap their best, both merge.
      const uint32_t nbl = (nb_max + C - 1) / C;
      L.launch(q4("p_idx_prep"),
               {P.iq, Ly.iqn, Ly.raw, card.ptab, npp_, runs_p, ppos_, pstride, c, C, yarn_fs_, yarn_low_, yarn_high_},
               shape_.idx_h + 1, T, 1, shape_.idx_d);
      L.launch(q4("p_idx_pool"),
               {Ly.raw, card.ptab, npp_, Ly.ikn, Ly.pooled, runs_p, ppos_, pstride, c, C, yarn_fs_, yarn_low_, yarn_high_},
               T / shape_.idx_block + 1, 1, runs, shape_.idx_d);
      L.launch(q4("p_idx_ksplit"), {Ly.pooled, card.ptab, npp_, nbl, runs_p, P.ikh, P.ikl, c, C}, nbl, 1, runs,
               shape_.idx_d);
      L.launch(q4("p_idx_qsplit"), {P.iq, P.iqh, P.iql}, T, 1, 1, shape_.idx_d);
      L.launch(kernel(c, "qwen4exp_attn", "p_idx_score_xmx"),
               {P.iqh, P.iql, P.ikh, P.ikl, card.ptab, npp_, nbl, runs_p, P.scores, c, C}, (nbl + kIdxXmxBlocks - 1) / kIdxXmxBlocks,
               (T + kIdxXmxRows - 1) / kIdxXmxRows, runs, 16 * kIdxXmxSg);
      L.launch(q4("p_idx_cand"), {P.scores, nbl, runs_p, P.blocks, P.bscores, P.cand, c, C}, T, 1, 1, 1024);
      const uint32_t *c0 = P.cand, *c1 = nullptr;
      if (C > 1) {
        uint32_t *dst = p2p_ ? peer->cand_peer : picand_ + (size_t)c * tmax_ * shape_.idx_cand();
        const uint32_t *other = p2p_ ? P.cand_peer : picand_ + (size_t)(1 - c) * tmax_ * shape_.idx_cand();
        L.copy(dst, P.cand, (size_t)T * shape_.idx_cand() * 4, (*pevents_)[pev(kIdx, Ly.idx, c)]);
        L.wait({(*pevents_)[pev(kIdx, Ly.idx, 1 - c)]});
        c0 = c == 0 ? P.cand : other;
        c1 = c == 0 ? other : P.cand;
      }
      L.launch(q4("p_idx_merge"),
               {c0, c1, runs_p, P.merged, P.blocks, P.bscores, P.cells, P.ncells}, T, 1, 1, 1024);
      // The short runs attend from the 8-bit cache, all in one launch.
      L.launch(kernel(c, "qwen4exp_attn", "p_attn_rows"),
               {P.Q, Ly.kc, Ly.vc, card.ptab, npp_, card.nq, card.nkv, P.cells, P.ncells, runs_p, P.apart, Ly.khost,
                Ly.vhost},
               card.nkv,
               runs * PROMPT_SHORT_RUN, shape_.att_splits(), shape_.att_key);
      L.launch(kernel(c, "qwen4exp_attn", "p_attn_rows_merge"), {P.Q, card.nq, P.ncells, runs_p, P.apart, P.o16},
               card.nq, runs * PROMPT_SHORT_RUN, 1, shape_.att_key);
      // kh and vh hold one sequence: each long run converts its own, then attends.
      const uint32_t xmx_rows = kAttXmxSubGroups / (P.hp / 8);  // 8 rows on two cards, 4 on one
      for (uint32_t r = 0; r < runs; r++) {
        L.launch(q4("p_kv16"), {Ly.kc, Ly.vc, card.ptab, npp_, card.nkv, run(r), P.kh, P.vh, Ly.khost, Ly.vhost},
                 (2 * card.nkv * shape_.att_key / 32 + 63) / 64, kKv16Groups, 1, 64);
        L.launch(kernel(c, "qwen4exp_attn", "p_attn_xmx"),
                 {P.qt, P.Q, P.kh, P.vh, card.nq, P.hp, card.nkv, P.cells, P.ncells, run(r), P.o16}, 1,
                 (T + xmx_rows - 1) / xmx_rows, 1, 16 * kAttXmxSubGroups);
      }
      invalidate_pack_a();
      dense(Ly.o, P.o16, nqo, P.part, shape_.embd, true, peer_part(0), sent(0));
    }
    exchange(l, 0, P.inj[0], Ly.hc_norm[1]);

    // The MoE block.
    hc_mix(Ly, 1, true, 2 * l + 1);
    gemm(true, Ly.router, shape_.experts + 1, shape_.embd, P.xb, shape_.embd, P.rl, shape_.experts + 1, false, 0, one);
    L.launch(q4("p_router"), {P.rl, pp, P.ids, P.w}, (T + 3) / 4, 1, 1, 128);
    const uint32_t nasg = T * shape_.used;
    L.launch(q4("p_moe_count"), {P.ids, pp, P.cnt}, (nasg + 63) / 64, 1, 1, 64);
    if (fetch)
      L.copy(P.routed + (size_t)l * shape_.experts, P.cnt, shape_.experts * 4, (*pevents_)[pev(kRouted, l, c)]);
    L.launch(q4("p_moe_scan"), {P.cnt, Ly.slot_map, P.stage_map[l], P.base, P.cursor, P.tiles_c, P.ntiles_c,
                                P.tiles_s, P.ntiles_s, P.prof ? P.prof + l * shape_.experts : nullptr, cpu_rows},
             1, 1, 1, shape_.experts);
    L.launch(q4("p_moe_fill"), {P.ids, pp, P.base, P.cursor, P.inv}, (nasg + 63) / 64, 1, 1, 64);
    const uint32_t xsig = quant_pairs_sigma(Ly.gu_type), hsig = quant_pairs_sigma(Ly.down_type);
    L.launch(q4("p_moe_scatter"), {P.x16, P.inv, pp, xsig, P.xg}, 1, T, 1, shape_.embd / 8);
    if (cpu_rows) L.copy(P.xg_host, P.xg, nasg * shape_.embd * 2, (*pevents_)[pev(kXg, l, c)]);
    const uint32_t gbpr = shape_.embd / quant_block_values(Ly.gu_type), dqk = quant_block_values(Ly.down_type);
    std::string gm = std::string("qgemm_") + ggml_type_label(Ly.gu_type), dm = std::string("qgemm_") +
                                                                                ggml_type_label(Ly.down_type);
    for (auto &ch : gm) ch = (char)std::tolower(ch);
    for (auto &ch : dm) ch = (char)std::tolower(ch);
    const uint32_t E = shape_.embd, ff = card.ff;
    uint8_t *stage = P.stage + (l % 2) * P.stage_slot;
    // The cached experts and the shared expert first: they give the staging its last moments. Each expert's rows of
    // hg and yg are its own, so the order changes no result.
    if (nslots_cached_ > 0) {
      L.launch(kernel(c, gm, "moe_gate_up_t"), {Ly.cache, Ly.slot_bytes, P.tiles_c, P.ntiles_c, ff, gbpr, Ly.up_off,
                                                P.xg, E, E, P.hg, hsig, card.grids}, ff / 64, mt, 1, 64);
      uint32_t dbpr = ff / dqk;
      L.launch(kernel(c, dm, "moe_down_t"), {Ly.cache, Ly.slot_bytes, Ly.down_off, P.tiles_c, P.ntiles_c, E, dbpr, zero,
                                             P.hg, ff, P.yg, card.grids}, E / 64, mt, 1, 64);
    }
    dense(Ly.sh_gate, P.x16, shape_.embd, P.shg, ff, false);
    dense(Ly.sh_up, P.x16, shape_.embd, P.shu, ff, false);
    L.launch(q4("p_swiglu"), {P.shg, P.shu, ff, pp, P.shh}, (ff + 63) / 64, T, 1, 64);
    invalidate_pack_a();
    dense(Ly.sh_down, P.shh, ff, P.s, shape_.embd, false);
    L.wait({(*pevents_)[pev(kStaged, l, c)]});
    if (cpu_rows) L.wait({(*pevents_)[pev(kCpu, l, c)]});
    if (!hl.pieces.empty())
      L.launch(kernel(c, gm + "_file", "moe_gate_up_t"), {stage, hl.stg_bytes, P.tiles_s, P.ntiles_s, ff, gbpr,
                                                          hl.stg_up_off, P.xg, E, E, P.hg, hsig, card.grids}, ff / 64, mt, 1, 64);
    if (!hl.pieces.empty()) {
      // The staged down holds this card's blocks of each row only, unless the arena keeps it whole.
      const bool part = hl.down_parts > 1;
      uint32_t dbpr = (part ? ff : shape_.ff) / dqk, b0 = part ? 0 : c * ff / dqk;
      L.launch(kernel(c, dm + "_file", "moe_down_t"), {stage, hl.stg_bytes, hl.stg_down_off, P.tiles_s, P.ntiles_s, E,
                                                       dbpr, b0, P.hg, ff, P.yg, card.grids}, E / 64, mt, 1, 64);
    }
    L.signal((*pevents_)[pev(kFree, l, c)]);
    L.launch(q4("p_moe_combine"), {P.yg, P.inv, P.w, P.s, P.rl, pp, P.part, peer_part(1)},
             shape_.embd / 128, T, 1, 64, 1, 1, sent(1));
    exchange(l, 1, P.inj[1], l >= 1 && l + 1 < shape_.layers ? card.layers[l + 1].hc_norm[0] : nullptr);
    // DFlash 2 reads each run's last rows of the layer's output (dflash.cpp), from the card that holds them.
    for (uint32_t k = 0; df_on_ && k < DF_LAYERS; k++) {
      if (l != dfc_.targets[k]) continue;
      const uint32_t f0 = split || c == 0 ? r0 : 0, f1 = split || c == 0 ? r1 : 0;
      L.launch(kernel(c, "qwen4exp_dflash", "p_df_feat"), {P.R, runs_p, k, f0, f1, pfeat_}, shape_.embd / 64,
               STEP_MAX_RUN, runs, 64);
    }
  }
  if (split) {  // each run's rows the head and the draft layer read, on both cards
    L.launch(q4("p_hc_share"), {P.R, runs_p, r0, r1, peer->R}, shape_.hc_dim() / 64, STEP_MAX_RUN, runs, 64, 1, 1,
             (*pevents_)[pev(kLast, 0, c)]);
    L.wait({(*pevents_)[pev(kLast, 0, 1 - c)]});
  }
  // Each run's last row's head, as in the decode step: run r's in row r.
  L.launch(q4("p_take_last"), {P.R, runs_p, card.R}, shape_.hc_dim() / 64, 1, runs, 64);
  record_head(L, card, head_plan_, runs);
  L.close();
  ze::List &ref = *list;
  P.lists[key] = std::move(list);
  return ref;
}

std::vector<Candidate> Model::prompt(uint32_t slot, uint32_t pos0, const int32_t *tokens, uint32_t n, int32_t p1,
                                     int32_t p2, const int32_t *next, uint32_t next_n) {
  const PromptRun run{slot, pos0, tokens, n, p1, p2};
  return std::move(prompt_runs(&run, 1, next, next_n)[0]);
}

std::vector<std::vector<Candidate>> Model::prompt_runs(const PromptRun *runs, uint32_t nruns, const int32_t *next,
                                                       uint32_t next_n) {
  if (tmax_ == 0) throw std::runtime_error("the prompt path is off");
  if (nruns == 0 || nruns > PROMPT_MAX_RUNS) throw std::runtime_error("a prompt chunk takes 1 to 4 runs");
  uint32_t n = 0;
  for (uint32_t r = 0; r < nruns; r++) {
    const PromptRun &q = runs[r];
    if (q.slot >= opt_.slots) throw std::runtime_error("slot out of range");
    if (q.n == 0 || q.n > tmax_) throw std::runtime_error("prompt chunk out of range");
    if (q.pos0 + q.n > opt_.max_ctx) throw std::runtime_error("prompt past the context");
    for (uint32_t k = 0; k < r; k++)
      if (runs[k].slot == q.slot) throw std::runtime_error("a prompt chunk takes one run a sequence");
    n += q.n;
  }
  if (n > tmax_) throw std::runtime_error("prompt chunk out of range");
  if (nruns > 1) next = nullptr;
  wait_commit();
  if (move_bg_.joinable()) move_bg_.join();  // the staging copies read arena places the last swap round still fills
  if (copies_dirty_) {
    if (cards_[0]->pc->copy) {
      const auto t0 = std::chrono::steady_clock::now();
      const Staging st = staging_now();
      for (auto &card : cards_) {
        if (copy_2d_arena_)
          retired_.push_back(std::move(card->pc->copy));
        else
          card->pc->copy.reset();
        card->pc->copy = prompt_copies(*card, st, copy_count_);
      }
      std::fprintf(stderr, "engine: the prompt path's staging copies recorded again in %.1f ms, %u copies a card\n",
                   std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
                   copy_count_);
    }
    copies_dirty_ = false;
  }
  const uint32_t T = bucket(n, tmax_), R = nruns > 1 ? PROMPT_MAX_RUNS : 1;
  const bool fetch = T <= fetch_rows() && cards_[0]->pc->stage_cpu;
  const bool rare = fetch && T <= kFetchRows && cards_[0]->pc->xg_host;
  std::vector<ze::List *> lists;
  for (auto &card : cards_) {
    lists.push_back(&prompt_list(*card, T, R));
    card->pc->last = R << 16 | T;
  }

  ++plan_->step;
  pplan_[0] = {n, runs[0].pos0, runs[0].slot, 0};
  prows_[0] = std::min(n, T / 2), prows_[1] = n - prows_[0];  // each card's rows when they split (prompt_list)
  head_plan_->nrows = nruns;
  head_plan_->nhead = nruns;
  const GgufTensor &te = gguf_.tensor("token_embd.weight");
  auto to_float = ggml_get_type_traits((ggml_type)te.type)->to_float;
  std::vector<uint32_t> row0(nruns);
  for (uint32_t r = 0, at = 0; r < PROMPT_MAX_RUNS; r++) {
    if (r >= nruns) {
      pplan_[1 + r] = {0, 0, 0, 0};
      continue;
    }
    const PromptRun &q = runs[r];
    row0[r] = at;
    pplan_[1 + r] = {q.n, q.pos0, q.slot, at};
    // The positions of the run's cells, from its first block's first cell (step.h).
    uint32_t *ppos = ppos_ + (size_t)r * ppos_run();
    const uint32_t base = q.pos0 / shape_.idx_block * shape_.idx_block;
    for (uint32_t e = 0; e < q.pos0 + q.n - base; e++) {
      const auto p = position(q.slot, base + e);
      for (uint32_t k = 0; k < 3; k++) ppos[4 * e + k] = p[k];
    }
    pool_->run(q.n, [&](uint64_t t) {
      const uint32_t E = shape_.embd;
      to_float(te.data + (uint64_t)q.tokens[t] * te.row_bytes(), pembed_ + (at + t) * E, E);
    });
    place_images(q.slot, q.pos0, q.n, at);
    at += q.n;
  }
  for (uint32_t i = 0; i < pevents_->size(); i++) ZE_CHECK(zeEventHostReset((*pevents_)[i]));
  // A short chunk's uncached experts, each layer's hottest first by the swap counts (then by id): a thread a card
  // fetches them (fetch_experts). A thread that fails signals its card's remaining kStaged, so the lists end, and
  // its error is thrown once they have.
  std::vector<std::vector<uint32_t>> order;
  std::vector<std::exception_ptr> fetch_err(ncards_);
  std::vector<std::thread> fetchers;
  struct JoinAll {
    std::vector<std::thread> &t;
    ~JoinAll() {
      for (auto &x : t)
        if (x.joinable()) x.join();
    }
  } join_fetchers{fetchers};
  if (fetch) {
    order.resize(shape_.layers);
    for (uint32_t l = 0; l < shape_.layers; l++) {
      const float *u = &use_[(size_t)l * shape_.experts];
      order[l] = host_layers_[l]->uncached;
      std::sort(order[l].begin(), order[l].end(),
                [&](uint32_t a, uint32_t b) { return u[a] != u[b] ? u[a] > u[b] : a < b; });
    }
    for (uint32_t c = 0; c < ncards_; c++)
      fetchers.emplace_back([this, c, rare, &order, &fetch_err] {
        try {
          fetch_experts(c, order, rare);
        } catch (...) {
          fetch_err[c] = std::current_exception();
          for (uint32_t l = 0; l < shape_.layers; l++) zeEventHostSignal((*pevents_)[pev(kStaged, l, c)]);
        }
      });
  }
  for (uint32_t c = ncards_; c-- > 0;) {
    if (!fetch) cards_[c]->pc->copy->execute();
    lists[c]->execute();
  }
  // The n-gram rows, read while the cards run layer 0; they wait for the event just before layer 1 (ADR-0015). A
  // chunk the last one named as next has its rows already, read during that run, since a gather can outlast layer 0
  // (docs/measurements/MEASUREMENTS.md#2026-10-17-ngram-ahead).
  const PromptRun &q0 = runs[0];
  const bool ahead = nruns == 1 && ahead_.valid && ahead_.slot == q0.slot && ahead_.pos0 == q0.pos0 &&
                     ahead_.p1 == q0.p1 && ahead_.p2 == q0.p2 && ahead_.tokens.size() == n &&
                     std::equal(q0.tokens, q0.tokens + n, ahead_.tokens.begin());
  ahead_.valid = false;
  const float *rows = ahead ? ahead_.rows.data() : pngram_;
  if (!ahead)
    for (uint32_t r = 0; r < nruns; r++)
      ngram_->gather_many(runs[r].tokens, runs[r].n, runs[r].p1, runs[r].p2, pngram_ + (size_t)row0[r] * shape_.embd);
  pool_->run(n, [&](uint64_t t) {
    const uint32_t E = shape_.embd;
    for (uint32_t i = 0; i < E; i++) pngram16_[t * E + i] = bf16_bits(rows[t * E + i]);
  });
  ZE_CHECK(zeEventHostSignal((*pevents_)[pev(kNgram, 0, 0)]));
  // The next chunk's rows, on a thread of its own while the host waits for the cards; it ends before this call does,
  // so the n-gram cache has one user at a time.
  std::thread gather_next;
  bool gathered = false;
  struct Join {
    std::thread &t;
    ~Join() {
      if (t.joinable()) t.join();
    }
  } join{gather_next};
  if (next && next_n > 0 && next_n <= tmax_) {
    ahead_.slot = q0.slot;
    ahead_.pos0 = q0.pos0 + n;
    ahead_.p1 = q0.tokens[n - 1];
    ahead_.p2 = n >= 2 ? q0.tokens[n - 2] : q0.p1;
    ahead_.tokens.assign(next, next + next_n);
    ahead_.rows.resize((size_t)tmax_ * shape_.embd);
    gather_next = std::thread([this, &gathered] {
      try {  // a failed read is the next chunk's to report, when it reads its rows itself
        ngram_->gather_many(ahead_.tokens.data(), (uint32_t)ahead_.tokens.size(), ahead_.p1, ahead_.p2,
                            ahead_.rows.data());
        gathered = true;
      } catch (...) {
      }
    });
  }
  // A failure here signals the remaining kCpu, so the list ends, and is thrown once it has, as a fetch thread's is.
  std::exception_ptr rare_err;
  if (rare) {
    try {
      rare_experts();
    } catch (...) {
      rare_err = std::current_exception();
      for (uint32_t l = 0; l < shape_.layers; l++) zeEventHostSignal((*pevents_)[pev(kCpu, l, 0)]);
    }
  }
  for (uint32_t c = 0; c < ncards_; c++) {
    lists[c]->synchronize();
    if (!fetch) cards_[c]->pc->copy->synchronize();
  }
  for (auto &x : fetchers) x.join();
  for (auto &e : fetch_err)
    if (e) std::rethrow_exception(e);
  if (rare_err) std::rethrow_exception(rare_err);
  if (gather_next.joinable()) {
    gather_next.join();
    ahead_.valid = gathered;
  }
  std::vector<std::vector<Candidate>> out(nruns);
  for (uint32_t r = 0; r < nruns; r++) {
    auto &o = out[r];
    for (uint32_t c = 0; c < ncards_; c++) {
      const size_t base = ((size_t)c * STEP_MAX_ROWS + r) * opt_.candidates;
      for (uint32_t i = 0; i < top_n_[c * STEP_MAX_ROWS + r]; i++) o.push_back({(int32_t)top_idx_[base + i], top_val_[base + i]});
    }
    std::sort(o.begin(), o.end(), [](const Candidate &a, const Candidate &b) {
      return a.logit != b.logit ? a.logit > b.logit : a.token < b.token;
    });
    if (o.size() > opt_.candidates) o.resize(opt_.candidates);
  }
  return out;
}

std::vector<uint32_t> Model::routing_counts() const {
  std::vector<uint32_t> v(shape_.layers * shape_.experts, 0);
  const PromptCard *P = cards_[0]->pc.get();
  if (!P || !P->prof) return v;
  cards_[0]->up->copy(v.data(), P->prof, v.size() * 4);
  cards_[0]->up->synchronize();
  return v;
}

std::vector<TraceRow> trace_rows(const ze::List &L, const uint64_t *ts, const ze::Card &card) {
  std::map<std::string, TraceRow> by;
  for (size_t i = 0; i < L.trace_names().size(); i++) {
    uint64_t d = (ts[i + 1] - ts[i]) & card.timestamp_mask;
    TraceRow &r = by[L.trace_names()[i]];
    r.kernel = L.trace_names()[i];
    r.launches++;
    r.ms += 1e3 * (double)d / (double)card.timer_hz;
  }
  std::vector<TraceRow> rows;
  for (auto &[k, r] : by) rows.push_back(r);
  std::sort(rows.begin(), rows.end(), [](const TraceRow &a, const TraceRow &b) { return a.ms > b.ms; });
  return rows;
}

std::vector<TraceRow> Model::prompt_trace(uint32_t c) const {
  const PromptCard &P = *cards_.at(c)->pc;
  auto it = P.trace.find(P.last);
  if (it == P.trace.end()) return {};
  return trace_rows(*P.lists.at(P.last), it->second, rt_->cards()[c]);
}

std::vector<TraceRow> Model::step_trace(uint32_t c) const {
  const Card &card = *cards_.at(c);
  auto it = card.trace.find(last_width_);
  if (it == card.trace.end()) return {};
  return trace_rows(*card.lists.at(last_width_), it->second, rt_->cards()[c]);
}

}  // namespace engine::qwen4exp
