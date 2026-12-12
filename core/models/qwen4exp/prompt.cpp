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

#include "models/qwen4exp/alchemist/capture.h"
#include "models/qwen4exp/alchemist/capture_host.h"
#include "models/qwen4exp/alchemist/pref.h"
#include "models/qwen4exp/model_impl.h"
#include "util/alchemist/debug.h"

namespace engine::qwen4exp {

using namespace detail;

namespace {

// The events' kinds.
constexpr uint32_t kEx = 0, kStaged = 1, kFree = 2, kNgram = 3, kIdx = 4, kMix = 5, kLast = 6, kRouted = 7, kXg = 8,
                   kCpu = 9, kHand = 10;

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

// kind kEx and kMix: (2 l + which, rank); kStaged, kFree, kRouted, kXg and kCpu: (layer, rank); kNgram: the one event
// the host signals when the chunk's n-gram rows are in; kLast: (0, rank); kHand: (0, sender physical card).
uint32_t Model::pev(uint32_t kind, uint32_t layer, uint32_t c) const {
  const uint32_t W = page_classes_, L = shape_.layers;
  const uint32_t mix = 4 * L * W + 1 + shape_.attn_layers() * W;
  if (kind == kEx) return layer * W + c;  // layer here is 2 l + which
  if (kind == kNgram) return 4 * L * W;
  if (kind == kIdx) return 4 * L * W + 1 + layer * W + c;  // layer here is the attention layer's index
  if (kind == kMix) return mix + layer * W + c;
  if (kind == kLast) return mix + 2 * L * W + c;
  if (kind == kRouted) return mix + 2 * L * W + W + layer * W + c;
  if (kind == kXg) return mix + 3 * L * W + W + layer * W + c;
  if (kind == kCpu) return mix + 4 * L * W + W + layer * W + c;
  if (kind == kHand) return mix + 5 * L * W + W + c;
  return 2 * L * W + (kind - 1) * L * W + layer * W + c;
}

void Model::load_prompt(Card &card) {
  const uint16_t zero16 = 0;
  card.pc = std::make_unique<PromptCard>();
  PromptCard &P = *card.pc;
  const uint64_t T = tmax_;
  auto dev = [&](uint64_t bytes) {
    return static_cast<uint8_t *>(rt_->alloc_device(card.dev, std::max<uint64_t>(bytes, 256)));
  };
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
  P.alc_zero = static_cast<float *>(rt_->alloc_host(4));
  *P.alc_zero = 0.0f;
  // Region A: the mix (n, nb, a), the experts (xg, hg, yg), or the PLE module (pk, N).
  {
    uint64_t mix = align256(T * shape_.hc_dim() * 2) * 2;
    uint64_t moe = align256(T * shape_.used * shape_.embd * 2) * 2 + align256(T * shape_.used * card.ff * 2);
    uint64_t ple = align256(T * shape_.hc_dim() * 4) * 2;
    P.reg_bytes[0] = std::max({mix, moe, ple});
    uint8_t *r = P.reg[0] = ncards_ == 1
                                ? static_cast<uint8_t *>(rt_->alloc_device_mapped(card.dev, P.reg_bytes[0], P.reg0_cpu))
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
    const uint64_t nbl = (opt_.max_ctx / shape_.idx_block + card.C - 1) / card.C;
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
  if (card.C == 1 || card.p2p) P.cand_peer = u32(T * shape_.idx_cand());
  P.merged = f32(T * 2 * (shape_.idx_blocks() + 1));
  P.kh = u16((uint64_t)opt_.max_ctx * card.nkv * shape_.att_key);
  P.vh = u16((uint64_t)opt_.max_ctx * card.nkv * shape_.att_key);
  P.apart = f32((uint64_t)PROMPT_MAX_RUNS * PROMPT_SHORT_RUN * card.nq * shape_.att_splits() * (shape_.att_key + 2));
  P.hp = card.nkv * Q_ATT_SLOTS;
  P.qt = u16(T * shape_.att_key * P.hp);
  if (engine::alchemist::debug_on()) {
    uint32_t s_stride = 0;
    for (const Layer &L : card.layers) s_stride = std::max(s_stride, L.S ? (uint32_t)L.S_stride : 0u);
    const engine::alchemist::CaptureLayout cap =
        engine::alchemist::capture_layout(card.nq, P.hp, card.nkv, shape_.embd, shape_.hc_dim(), s_stride, (uint32_t)T);
    P.cap_dump_bytes = cap.total;
    P.cap_dump = static_cast<uint8_t *>(rt_->alloc_host(cap.total));
    P.cap_hit = u32(8);
    P.cap_status = u32(T * 4);
    P.cap_o16_shadow = u16(T * ow);
    std::fprintf(stderr, "engine debug: capture buffers: %.2f MiB a card\n", cap.total / 1048576.0);
  }
  // The pooled keys split for p_idx_score_xmx (p_idx_ksplit).
  P.ikh = u16((uint64_t)kv_pages_ / card.C * shape_.idx_d);
  P.ikl = u16((uint64_t)kv_pages_ / card.C * shape_.idx_d);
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
  if (card.C == 1 || card.p2p) {
    P.recv[0] = u16(T * shape_.embd);
    P.recv[1] = u16(T * shape_.embd);
  }
  P.ub = u16(T * shape_.embd);
  P.pv = f32(T * shape_.embd);
  P.gates = f32(T * shape_.hc);
  if (alchemist_pref_on()) {
    big_prompt_buffers(card);
  } else {
    uint64_t w16 = 0;
    for (uint32_t l = card.l0; l < card.l1; l++) {
      auto &L = card.layers[l];
      for (const Mat *m : {&L.qkv, &L.z, &L.out, &L.q, &L.k, &L.v, &L.o, &L.sh_gate, &L.sh_up, &L.sh_down})
        w16 = std::max<uint64_t>(w16, (uint64_t)m->rows * m->K);
    }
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
// kFetchRows needs: each held layer's uncached experts into slot (l - card.l0) % 2.
void Model::record_prompt_copy(Card &card) {
  PromptCard &P = *card.pc;
  const HostLayer *warm_hl = nullptr;
  for (uint32_t l = card.l0; l < card.l1; l++) {
    const HostLayer &hl = *host_layers_[l];
    P.stage_slot = std::max<uint64_t>(P.stage_slot, hl.pieces.size() * hl.stg_bytes);
    if (!warm_hl && !hl.pieces.empty()) warm_hl = &hl;
  }
  if (P.stage_slot)
    P.stage = static_cast<uint8_t *>(rt_->alloc_device_mapped(card.dev, 2 * P.stage_slot + QUANT_FILE_PAD, P.stage_cpu));
  P.stage_map.assign(shape_.layers, nullptr);
  for (uint32_t l = card.l0; l < card.l1; l++)
    P.stage_map[l] = upload<int32_t>(card, host_layers_[l]->stage_of.data(), shape_.experts * 4);
  if (P.stage_slot && (copy_2d_arena_ || !P.stage_cpu)) P.copy = prompt_copies(card, staging_now(), copy_count_);
  if (P.stage_slot && warm_hl) {
    P.routed = static_cast<uint32_t *>(rt_->alloc_host((size_t)shape_.layers * shape_.experts * 4));
    // Written once here, so the first chunk's reads of the counts take no page faults (fetch_experts counts them).
    std::memset(P.routed, 0, (size_t)shape_.layers * shape_.experts * 4);
    // The staging buffer written once by the runtime, through an immediate list: pages touched through the mapping
    // before the runtime's first copy into them fault again after it (ADR-0065), so that copy comes first.
    ze::List warm(*rt_, card.dev, ze::List::immediate, true);
    const HostLayer &hl = *warm_hl;
    const uint64_t piece = hl.stg_up_off;
    for (uint64_t off = 0; off < 2 * P.stage_slot; off += piece)
      warm.copy(P.stage + off, hl.pieces[0], std::min(piece, 2 * P.stage_slot - off));
    warm.synchronize();
    // Once more through the mapping, after that copy: the first write to each page takes a fault, and pages written
    // before the runtime's first copy fault again after it (ADR-0065). The zeros clobber the copy's bytes; nothing
    // reads the buffer before a chunk stages its experts over them.
    const bool wb = rt_->cards()[card.dev].writeback_mapping;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint64_t off = 0; off < 2 * P.stage_slot; off += 4096) {
      *(volatile uint8_t *)(P.stage_cpu + off) = 0;
      if (wb) ze::flush_cpu_writes(P.stage_cpu + off, 1);
    }
    _mm_sfence();
    std::fprintf(stderr, "engine: card %u: the staging buffer's %.2f GiB touched through the mapping in %.0f ms\n",
                 card.dev, 2.0 * P.stage_slot / (1ull << 30),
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

uint32_t Model::fetch_rows() const {
  bool any = false;
  for (const auto &card : cards_)
    if (card->pc && card->pc->stage_slot) {
      if (!card->pc->stage_cpu) return 0;
      any = true;
    }
  if (!any) return 0;
  return copy_2d_arena_ ? kFetchRows : tmax_;
}

void Model::fetch_experts(uint32_t dev, const std::vector<std::vector<uint32_t>> &order, bool rare) {
  Card &card = *cards_[dev];
  PromptCard &P = *card.pc;
  const bool wb = rt_->cards()[dev].writeback_mapping;
  const uint32_t c = card.c;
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
  long faults = 0;
  for (uint32_t l = card.l0; l < card.l1; l++) {
    const HostLayer &hl = *host_layers_[l];
    uint8_t *slot = P.stage + ((l - card.l0) % 2) * P.stage_slot;
    const ze_event_handle_t routed = (*pevents_)[pev(kRouted, l, c)];
    if (l >= card.l0 + 2) wait((*pevents_)[pev(kFree, l - 2, c)]);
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
  fetch_faults_[dev < 2 ? dev : 1] += faults;
  if (faults > 0)
    std::fprintf(stderr, "engine: card %u: a short chunk's writes to the staging buffer took %ld page faults\n", dev,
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
  auto list = std::make_unique<ze::List>(*rt_, card.dev, ze::List::regular, true);
  ze::List &L = *list;
  const uint64_t f0 = (uint64_t)card.c * card.ff;
  copies = 0;
  for (uint32_t l = card.l0; l < card.l1; l++) {
    const HostLayer &hl = *host_layers_[l];
    const std::vector<ExpertWeights> &sw = st[l];
    if (l >= card.l0 + 2) L.wait({(*pevents_)[pev(kFree, l - 2, card.c)]});
    uint8_t *slot = P.stage + ((l - card.l0) % 2) * P.stage_slot;
    const uint64_t half = card.ff * hl.gate_row_bytes, dpart = hl.down_bytes / hl.down_parts;
    const uint64_t d0 = hl.down_parts > 1 ? card.c * dpart : 0;
    const uint64_t stride = align256(2 * hl.gate_bytes + hl.down_bytes);
    if (!rt_->cards()[card.dev].copy_2d_arena) {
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
ze::List &Model::prompt_list(Card &card, uint32_t T, uint32_t runs) {
  PromptCard &P = *card.pc;
  const uint32_t key = runs << 16 | T;
  auto it = P.lists.find(key);
  if (it != P.lists.end()) return *it->second;
  auto list = std::make_unique<ze::List>(*rt_, card.dev, ze::List::regular);
  ze::List &L = *list;
  if (opt_.trace) {
    const size_t cap = 1 << 16;
    P.trace[key] = static_cast<uint64_t *>(rt_->alloc_host(cap * 8));
    L.trace(P.trace[key], cap);
  }
  const uint32_t c = card.c, C = card.C, dev = card.dev;
  const bool gp2p = card.p2p;
  auto q4 = [&](const char *name) { return kernel(dev, prompt_module_, name); };
  const PromptPlan *pp = pplan_;
  auto run = [&](uint32_t r) { return pplan_ + 1 + r; };
  auto *runs_p = run(0);
  const uint32_t pstride = ppos_run();
  const float one = 1.0f;
  const uint32_t zero = 0;
  const uint32_t nb_max = opt_.max_ctx / shape_.idx_block, mt = max_tiles(T, shape_.used, shape_.experts);
  const bool cap_on = engine::alchemist::debug_on() && P.cap_dump;
  ze_kernel_handle_t cap_scan = nullptr, cap_cells = nullptr, cap_dump = nullptr, cap_merge = nullptr;
  engine::alchemist::CapturePointers cap_p{};
  const uint32_t *cap_c0 = nullptr, *cap_c1 = nullptr;
  if (cap_on) {
    cap_scan = kernel(dev, "qwen4exp_capture", "capture_scan");
    cap_cells = kernel(dev, "qwen4exp_capture", "capture_cells");
    cap_dump = kernel(dev, "qwen4exp_capture", "capture_dump");
    cap_merge = kernel(dev, "qwen4exp_capture", "p_idx_merge_dbg");
    uint32_t s_stride = 0;
    for (const Layer &Lc : card.layers) s_stride = std::max(s_stride, Lc.S ? (uint32_t)Lc.S_stride : 0u);
    const engine::alchemist::CaptureLayout cap_l =
        engine::alchemist::capture_layout(card.nq, P.hp, card.nkv, shape_.embd, shape_.hc_dim(), s_stride, T);
    cap_p = engine::alchemist::capture_pointers(P.cap_dump, cap_l);
    if (C > 1 && !gp2p) {
      cap_c0 = picand_;
      cap_c1 = picand_ + (size_t)tmax_ * shape_.idx_cand();
    } else {
      cap_c0 = P.cand;
      cap_c1 = C > 1 ? (gp2p ? P.cand_peer : nullptr) : nullptr;
    }
    const uint32_t none = 0xffffffffu;
    L.fill(P.cap_hit, &zero, 4, 8 * 4);
    L.fill(P.cap_hit + 1, &none, 4, 3 * 4);
    L.fill(P.cap_dump, &zero, 4, sizeof(::CaptureMeta));
  }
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
    auto plain = [&] {
      if (opt_.trace)
        L.label(std::string(bf16 ? "gemm_bf16 " : "gemm_f16 ") + std::to_string(N) + "x" + std::to_string(K));
      const uint32_t band = (uint64_t)N * K * 2 > (18u << 20) ? 4 : 0;
      L.launch(kernel(dev, mod, "gemm"), {W, N, K, K, x, ldx, n, y, ldy, yh, mode, scale, y2, band},
               (N + kSgSize * tn * sg - 1) / (kSgSize * tn * sg), (rows + 8 * tm - 1) / (8 * tm), 1, kSgSize * sg, 1,
               1, sig);
    };
    if (alchemist_pref_on()) {
      if (!big_gemm(L, dev, W, N, K, x, ldx, y, ldy, bf16, yhalf, mode, scale, y2, sig, n, rows)) plain();
    } else {
      plain();
    }
  };
  auto dense = [&](const Mat &m, const uint16_t *x, uint32_t ldx, void *y, uint32_t ldy, bool yhalf,
                   uint16_t *y2 = nullptr, ze_event_handle_t sig = nullptr) {
    std::string mod = std::string("qgemm_") + ggml_type_label(m.type);
    for (auto &ch : mod) ch = (char)std::tolower(ch);
    const uint32_t units = m.K / 32;
    auto plain = [&] {
      L.launch(kernel(dev, mod, "dequant_f16"), {m.p, m.rows, m.bpr, zero, units, P.w16, m.K, card.grids},
               (m.rows * units + 63) / 64, 1, 1, 64);
      gemm(false, P.w16, m.rows, m.K, x, ldx, y, ldy, yhalf, 0, 1.0f, sig, 8, 2, y2);
    };
    if (alchemist_pref_on()) {
      if (!big_dense(L, dev, m, x, ldx, y, ldy, yhalf, y2, sig, T)) plain();
    } else {
      plain();
    }
  };
  PromptCard *peer = C > 1 && gp2p ? group_card(card.g, 1 - c).pc.get() : nullptr;
  const bool split = C > 1 && gp2p && T >= kHcSplitRows;
  const bool fetch = P.stage_slot > 0 && T <= fetch_rows() && P.stage_cpu != nullptr;
  const uint32_t cpu_rows = ncards_ == 1 && fetch && T <= kFetchRows && P.xg_host ? kCpuRows : 0;
  const uint32_t half = T / 2;
  uint32_t r0 = 0, r1 = T;
  const uint32_t *nown = &pplan_->n;
  bool split_active = false;
  auto group_splits = [&](uint32_t g, bool at_end) {
    const uint32_t lcheck = at_end ? groups_[g].l1 : groups_[g].l0;
    return lcheck > 1 && group_width(g) > 1 && groups_[g].p2p && T >= kHcSplitRows;
  };
  // Whether boundary g -> g + 1 copies P.R directly via peer access rather than through phandoff_host_.
  auto direct_handoff = [&](uint32_t g) {
    const uint32_t ng = g + 1, sw = group_width(g), dw = group_width(ng);
    const bool ss = group_splits(g, true), ds = group_splits(ng, false);
    if (ss && ds) return peer_access(groups_[g].devs[0], groups_[ng].devs[0]) &&
                         peer_access(groups_[g].devs[1], groups_[ng].devs[1]);
    if (ss) {
      for (uint32_t s = 0; s < sw; s++)
        for (uint32_t d = 0; d < dw; d++)
          if (!peer_access(groups_[g].devs[s], groups_[ng].devs[d])) return false;
      return true;
    }
    for (uint32_t d = 0; d < dw; d++)
      if (!peer_access(groups_[g].devs[0], groups_[ng].devs[d])) return false;
    return true;
  };
  auto pex_slot = [&](uint32_t e, uint32_t who) -> uint16_t * {
    return pex_ + ((size_t)(engine::alchemist::debug_on() ? e : e % 2) * page_classes_ + who) * tmax_ * shape_.embd;
  };
  auto capture_row = [&](uint32_t l, uint32_t which, uint32_t cr0, uint32_t cr1, bool cells_check) {
    if (!cap_on || cr1 <= cr0) return;
    const uint16_t *pex = pex_slot(2 * l + which, c);
    L.launch(cap_scan, {P.part, shape_.embd, cr0, cr1, P.cap_hit, pex, 64u}, cr1 - cr0, 1, 1, 256);
    if (cells_check)
      L.launch(cap_cells, {P.cells, P.ncells, 0u, T, runs_p, opt_.max_ctx, P.cap_hit}, T, 1, 1, 256);
    const Layer &Ly = card.layers[l];
    const float *S = nullptr;
    uint32_t s_stride = 0;
    for (uint32_t q = l + 1; q-- > card.l0;) {
      if (!card.layers[q].S) continue;
      S = card.layers[q].S;
      s_stride = (uint32_t)card.layers[q].S_stride;
      break;
    }
    ::CaptureArgs a{};
    a.layer = l;
    a.mixer = which;
    a.rows = T;
    a.max_ctx = opt_.max_ctx;
    a.npp = npp_;
    a.kv_cells = kv_pages_ * KV_PAGE_CELLS;
    a.nq = card.nq;
    a.hp = P.hp;
    a.nkv = card.nkv;
    a.embd = shape_.embd;
    a.hc_dim = shape_.hc_dim();
    a.s_stride = s_stride;
    a.cand_stride = CAP_CAND;
    a.has_khost = Ly.khost ? 1u : 0u;
    a.attn = Ly.attn ? 1u : 0u;
    a.o16_stride = Ly.attn ? card.nq * shape_.att_key : card.nvh * shape_.gdn_d;
    L.launch(cap_dump,
             {P.cap_hit, cap_p.meta, P.cap_status, P.cells, P.ncells, cap_c0, cap_c1, P.qt, P.Q, P.cap_o16_shadow,
              P.o16, P.part, pex,
              P.kh, P.vh, Ly.khost, Ly.vhost, card.ptab, P.merged, P.blocks, P.bscores, P.R, S, runs_p, cap_p.cells,
              cap_p.status, cap_p.cand, cap_p.cand + CAP_CAND, cap_p.qt, cap_p.q, cap_p.o16, cap_p.o16_live,
              cap_p.part, cap_p.pex,
              cap_p.kh, cap_p.vh, cap_p.khost, cap_p.vhost, cap_p.ptab, cap_p.cellmap, cap_p.merged, cap_p.blocks,
              cap_p.bscores, cap_p.rrow, cap_p.srow, a},
             1, 1, 1, 1024);
  };
  // next_norm: the norm of the block that follows, done with the combine (p_hc_combine_norm), or null.
  auto exchange = [&](uint32_t l, uint32_t which, const float *inj, const float *next_norm) {
    const uint16_t *p0 = P.part, *p1 = nullptr;
    if (C > 1) {
      const uint32_t e = 2 * l + which;
      const uint16_t *mine = gp2p ? P.recv[e % 2] : pex_slot(e, 1 - c);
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
  auto hc_mix = [&](const Layer &Ly, uint32_t i, bool normed, uint32_t block) {
    const uint32_t rows = r1 - r0;
    if (!normed) L.launch(q4("p_hc_norm"), {P.R, Ly.hc_norm[i], pp, P.rr, P.nb, r0, r1}, shape_.hc, rows, 1, 256);
    const uint16_t *nb = P.nb + (size_t)r0 * shape_.hc_dim();
    const uint32_t lrw = lri_w(shape_), lr_cols = shape_.hc_lr + shape_.hc;
    float *lr = P.lr + (size_t)r0 * lrw;
    auto plain = [&] {
      if (rows >= 1024)  // every column in one work-group: a tile of 32 columns for each 32 of them (11 for 324)
        gemm(true, Ly.hc_down[i], lr_cols, shape_.hc_dim(), nb, shape_.hc_dim(), lr, lrw, false, 0, one, nullptr, 4, 2,
             nullptr, (lr_cols + 31) / 32, nown, rows);
      else
        gemm(true, Ly.hc_down[i], lr_cols, shape_.hc_dim(), nb, shape_.hc_dim(), lr, lrw, false, 0, one, nullptr, 4, 1,
             nullptr, 4, nown, rows);
    };
    if (alchemist_pref_on()) {
      if (!(rows >= 1024 && big_hc_down(L, dev, Ly.hc_down[i], nb, shape_.hc_dim(), lr, lrw, nown, rows))) plain();
    } else {
      plain();
    }
    L.launch(q4("p_hc_lr"), {P.lr, lrw, pp, P.lrb, P.inj[i], r0, r1}, (lr_cols + 63) / 64, rows, 1,
             64);
    gemm(true, Ly.hc_up[i], shape_.hc_dim(), shape_.hc_lr, P.lrb + (size_t)r0 * shape_.hc_lr, shape_.hc_lr,
         P.a + (size_t)r0 * shape_.hc_dim(), shape_.hc_dim(), true, 0, one, nullptr, 4, 2, nullptr, 4, nown, rows);
    const bool send = r1 - r0 < T;
    L.launch(q4("p_hc_mix"), {P.R, P.rr, Ly.hc_norm[i], P.a, pp, P.x16, P.xb, r0, r1, send ? peer->x16 : nullptr,
                              send ? peer->xb : nullptr},
             shape_.embd / 256, rows, 1, 64, 1, 1, send ? (*pevents_)[pev(kMix, block, c)] : nullptr);
    if (send) L.wait({(*pevents_)[pev(kMix, block, 1 - c)]});
  };

  if (card.first()) {
    L.launch(q4("p_hc_init"), {pembed_, pp, P.R}, shape_.hc_dim() / 64, T, 1, 64);
  } else {
    const uint32_t prev_g = card.g - 1;
    const bool ss = group_splits(prev_g, true), ds = group_splits(card.g, false);
    if (ds) {
      r0 = c * half;
      r1 = r0 + half;
      nown = prows_ + c;
      split_active = true;
    }
    const bool direct = direct_handoff(prev_g);
    if (ss && ds && direct) {
      L.wait({(*pevents_)[pev(kHand, 0, groups_[prev_g].devs[c])]});
    } else if (ss) {
      L.wait({(*pevents_)[pev(kHand, 0, groups_[prev_g].devs[0])],
              (*pevents_)[pev(kHand, 0, groups_[prev_g].devs[1])]});
      if (!direct)
        L.copy(P.R + (size_t)r0 * shape_.hc_dim(), phandoff_host_ + (size_t)r0 * shape_.hc_dim(),
               (size_t)(r1 - r0) * shape_.hc_dim() * 4);
    } else {
      L.wait({(*pevents_)[pev(kHand, 0, groups_[prev_g].devs[0])]});
      if (!direct)
        L.copy(P.R + (size_t)r0 * shape_.hc_dim(), phandoff_host_ + (size_t)r0 * shape_.hc_dim(),
               (size_t)(r1 - r0) * shape_.hc_dim() * 4);
    }
  }
  for (uint32_t l = card.l0; l < card.l1; l++) {
    Layer &Ly = card.layers[l];
    HostLayer &hl = *host_layers_[l];
    if (l == 1) {  // the PLE module
      L.wait({(*pevents_)[pev(kNgram, 0, 0)]});
      // The rows as bf16, from host memory in one copy: a kernel reading them there is slow.
      L.copy(P.ub, pngram16_, (size_t)T * shape_.embd * 2);
      gemm(true, card.ple_k, shape_.hc_dim(), shape_.embd, P.ub, shape_.embd, P.pk, shape_.hc_dim(), false, 0, one);
      gemm(true, card.ple_v, shape_.embd, shape_.embd, P.ub, shape_.embd, P.pv, shape_.embd, false, 0, one);
      L.launch(q4("p_ple_gate"), {P.pk, P.R, card.ple_gk, card.ple_gq, pp, P.gates}, shape_.hc, T, 1, 256);
      L.launch(q4("p_ple_norm"), {P.pv, P.gates, card.ple_gc, pp, P.N}, shape_.hc, T, 1, 256);
      L.launch(q4("p_ple_conv"), {P.N, P.pv, P.gates, card.ple_conv, card.ple_hist, card.ple_stride, runs_p, P.R},
               shape_.hc_dim() / 64, T, 1, 64);
      L.launch(q4("p_ple_save"), {P.N, card.ple_hist, card.ple_stride, runs_p}, shape_.hc_dim() / 64, 1, runs, 64);
      if (split) {
        r0 = c * half;
        r1 = r0 + half;
        nown = prows_ + c;
        split_active = true;
      }
    }
    hc_mix(Ly, 0, l >= 2 && l > card.l0, 2 * l);
    auto peer_part = [&](uint32_t which) -> uint16_t * {
      if (C <= 1) return nullptr;
      const uint32_t e = 2 * l + which;
      return gp2p ? peer->recv[e % 2] : pex_slot(e, c);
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
      L.launch(kernel(dev, "qwen4exp_gdn", "p_gdn_recur"),
               {P.u, nch, P.gb, Ly.S, Ly.S_stride, card.nkh, card.nvh, runs_p, P.raw}, card.nvh * 8, 1, runs, 64);
      L.launch(q4("p_gdn_out"), {P.raw, P.z, Ly.ssm_norm, card.nvh, pp, P.o16}, card.nvh, T, 1, shape_.gdn_d);
      if (cap_on) L.copy(P.cap_o16_shadow, P.o16, (size_t)T * card.nvh * shape_.gdn_d * 2);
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
      L.launch(kernel(dev, "qwen4exp_attn", "p_idx_score_xmx"),
               {P.iqh, P.iql, P.ikh, P.ikl, card.ptab, npp_, nbl, runs_p, P.scores, c, C}, (nbl + kIdxXmxBlocks - 1) / kIdxXmxBlocks,
               (T + kIdxXmxRows - 1) / kIdxXmxRows, runs, 16 * kIdxXmxSg);
      L.launch(q4("p_idx_cand"), {P.scores, nbl, runs_p, P.blocks, P.bscores, P.cand, c, C}, T, 1, 1, 1024);
      const uint32_t *c0 = P.cand, *c1 = nullptr;
      if (C > 1) {
        uint32_t *dst = gp2p ? peer->cand_peer : picand_ + (size_t)c * tmax_ * shape_.idx_cand();
        const uint32_t *other = gp2p ? P.cand_peer : picand_ + (size_t)(1 - c) * tmax_ * shape_.idx_cand();
        L.copy(dst, P.cand, (size_t)T * shape_.idx_cand() * 4, (*pevents_)[pev(kIdx, Ly.idx, c)]);
        L.wait({(*pevents_)[pev(kIdx, Ly.idx, 1 - c)]});
        c0 = c == 0 ? P.cand : other;
        c1 = c == 0 ? other : P.cand;
      }
      if (cap_on)
        L.launch(cap_merge, {c0, c1, runs_p, P.merged, P.blocks, P.bscores, P.cells, P.ncells, P.cap_status}, T, 1, 1,
                 1024);
      else
        L.launch(q4("p_idx_merge"),
                 {c0, c1, runs_p, P.merged, P.blocks, P.bscores, P.cells, P.ncells}, T, 1, 1, 1024);
      L.launch(kernel(dev, "qwen4exp_attn", "p_attn_rows"),
               {P.Q, Ly.kc, Ly.vc, card.ptab, npp_, card.nq, card.nkv, P.cells, P.ncells, runs_p, P.apart, Ly.khost,
                Ly.vhost},
               card.nkv,
               runs * PROMPT_SHORT_RUN, shape_.att_splits(), shape_.att_key);
      L.launch(kernel(dev, "qwen4exp_attn", "p_attn_rows_merge"), {P.Q, card.nq, P.ncells, runs_p, P.apart, P.o16},
               card.nq, runs * PROMPT_SHORT_RUN, 1, shape_.att_key);
      const uint32_t xmx_rows = kAttXmxSubGroups / (P.hp / 8);
      for (uint32_t r = 0; r < runs; r++) {
        L.launch(q4("p_kv16"), {Ly.kc, Ly.vc, card.ptab, npp_, card.nkv, run(r), P.kh, P.vh, Ly.khost, Ly.vhost},
                 (2 * card.nkv * shape_.att_key / 32 + 63) / 64, kKv16Groups, 1, 64);
        if (alchemist_pref_on() && rt_->cards()[dev].is_hpg())
          L.launch(kernel(dev, "qwen4exp_attn_alc", "p_attn_xmx_alc"),
                   {P.qt, P.Q, P.kh, P.vh, card.nq, P.hp, card.nkv, P.cells, P.ncells, run(r), P.o16, P.alc_zero}, 1,
                   (T + xmx_rows - 1) / xmx_rows, 1, 16 * kAttXmxSubGroups);
        else
          L.launch(kernel(dev, "qwen4exp_attn", "p_attn_xmx"),
                   {P.qt, P.Q, P.kh, P.vh, card.nq, P.hp, card.nkv, P.cells, P.ncells, run(r), P.o16}, 1,
                   (T + xmx_rows - 1) / xmx_rows, 1, 16 * kAttXmxSubGroups);
      }
      if (cap_on) L.copy(P.cap_o16_shadow, P.o16, (size_t)T * card.nq * shape_.att_key * 2);
      dense(Ly.o, P.o16, nqo, P.part, shape_.embd, true, peer_part(0), sent(0));
    }
    capture_row(l, 0, r0, r1, Ly.attn);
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
    uint8_t *stage = P.stage + ((l - card.l0) % 2) * P.stage_slot;
    if (Ly.cache) {
      L.launch(kernel(dev, gm, "moe_gate_up_t"), {Ly.cache, Ly.slot_bytes, P.tiles_c, P.ntiles_c, ff, gbpr, Ly.up_off,
                                                  P.xg, E, E, P.hg, hsig, card.grids}, ff / 64, mt, 1, 64);
      uint32_t dbpr = ff / dqk;
      L.launch(kernel(dev, dm, "moe_down_t"), {Ly.cache, Ly.slot_bytes, Ly.down_off, P.tiles_c, P.ntiles_c, E, dbpr,
                                               zero, P.hg, ff, P.yg, card.grids}, E / 64, mt, 1, 64);
    }
    dense(Ly.sh_gate, P.x16, shape_.embd, P.shg, ff, false);
    dense(Ly.sh_up, P.x16, shape_.embd, P.shu, ff, false);
    L.launch(q4("p_swiglu"), {P.shg, P.shu, ff, pp, P.shh}, (ff + 63) / 64, T, 1, 64);
    dense(Ly.sh_down, P.shh, ff, P.s, shape_.embd, false);
    if (P.stage_slot) L.wait({(*pevents_)[pev(kStaged, l, c)]});
    if (cpu_rows) L.wait({(*pevents_)[pev(kCpu, l, c)]});
    if (!hl.pieces.empty())
      L.launch(kernel(dev, gm + "_file", "moe_gate_up_t"), {stage, hl.stg_bytes, P.tiles_s, P.ntiles_s, ff, gbpr,
                                                            hl.stg_up_off, P.xg, E, E, P.hg, hsig, card.grids},
               ff / 64, mt, 1, 64);
    if (!hl.pieces.empty()) {
      const bool part = hl.down_parts > 1;
      uint32_t dbpr = (part ? ff : shape_.ff) / dqk, b0 = part ? 0 : c * ff / dqk;
      L.launch(kernel(dev, dm + "_file", "moe_down_t"), {stage, hl.stg_bytes, hl.stg_down_off, P.tiles_s, P.ntiles_s,
                                                         E, dbpr, b0, P.hg, ff, P.yg, card.grids}, E / 64, mt, 1, 64);
    }
    if (P.stage_slot) L.signal((*pevents_)[pev(kFree, l, c)]);
    L.launch(q4("p_moe_combine"), {P.yg, P.inv, P.w, P.s, P.rl, pp, P.part, peer_part(1)},
             shape_.embd / 128, T, 1, 64, 1, 1, sent(1));
    capture_row(l, 1, r0, r1, false);
    exchange(l, 1, P.inj[1], l >= 1 && l + 1 < card.l1 ? card.layers[l + 1].hc_norm[0] : nullptr);
    // DFlash 2 reads each run's last rows of the layer's output (dflash.cpp), from the card that holds them.
    for (uint32_t k = 0; df_on_ && k < DF_LAYERS; k++) {
      if (l != dfc_.targets[k]) continue;
      const uint32_t f0 = split_active || c == 0 ? r0 : 0, f1 = split_active || c == 0 ? r1 : 0;
      L.launch(kernel(dev, "qwen4exp_dflash", "p_df_feat"), {P.R, runs_p, k, f0, f1, pfeat_}, shape_.embd / 64,
               STEP_MAX_RUN, runs, 64);
    }
  }
  if (!card.last()) {
    const uint32_t next_g = card.g + 1, dw = group_width(next_g);
    const bool ds = group_splits(next_g, false), direct = direct_handoff(card.g);
    const ze_event_handle_t sig = (*pevents_)[pev(kHand, 0, dev)];
    if (split_active) {
      const size_t off = (size_t)r0 * shape_.hc_dim(), bytes = (size_t)(r1 - r0) * shape_.hc_dim() * 4;
      if (direct && ds) {
        L.copy(group_card(next_g, c).pc->R + off, P.R + off, bytes, sig);
      } else if (direct) {
        for (uint32_t d = 0; d < dw; d++)
          L.copy(group_card(next_g, d).pc->R + off, P.R + off, bytes, d + 1 == dw ? sig : nullptr);
      } else {
        L.copy(phandoff_host_ + off, P.R + off, bytes, sig);
      }
    } else if (c == 0) {
      if (direct && ds) {
        for (uint32_t d = 0; d < dw; d++) {
          const size_t off = (size_t)d * half * shape_.hc_dim(), bytes = (size_t)half * shape_.hc_dim() * 4;
          L.copy(group_card(next_g, d).pc->R + off, P.R + off, bytes, d + 1 == dw ? sig : nullptr);
        }
      } else if (direct) {
        const size_t bytes = (size_t)T * shape_.hc_dim() * 4;
        for (uint32_t d = 0; d < dw; d++)
          L.copy(group_card(next_g, d).pc->R, P.R, bytes, d + 1 == dw ? sig : nullptr);
      } else {
        L.copy(phandoff_host_, P.R, (size_t)T * shape_.hc_dim() * 4, sig);
      }
    }
  } else {
    if (split_active) {  // each run's rows the head and the draft layer read, on both cards of the last group
      L.launch(q4("p_hc_share"), {P.R, runs_p, r0, r1, peer->R}, shape_.hc_dim() / 64, STEP_MAX_RUN, runs, 64, 1, 1,
               (*pevents_)[pev(kLast, 0, c)]);
      L.wait({(*pevents_)[pev(kLast, 0, 1 - c)]});
    }
    // Each run's last row's head, as in the decode step: run r's in row r.
    L.launch(q4("p_take_last"), {P.R, runs_p, card.R}, shape_.hc_dim() / 64, 1, runs, 64);
    record_head(L, card, head_plan_, runs);
  }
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

// Debug: the buffers the chunk read at one layer, for the chunk whose first exchange was not finite. The 8-bit K and V
// are host memory, so their scan reads them in place; the indexer's pooled keys, p_kv16's fp16 K and V and the cells are
// device memory and come back through the card's immediate list. No list is running here.
void Model::debug_chunk_inputs(uint32_t l, uint32_t c, uint32_t pos0, uint32_t n, uint32_t T, uint32_t row) {
  Card &card = *cards_[c];
  const Layer &Ly = card.layers[l];
  PromptCard &P = *card.pc;
  const uint64_t page_bytes = (uint64_t)KV_PAGE_CELLS * card.nkv * shape_.kv_head_bytes();
  // Every Q8_0 block's scale: finite, and small enough that d * 127 is an fp16 value at all.
  auto kv = [&](const char *what, const uint8_t *p) {
    if (!p) {
      std::fprintf(stderr, "engine debug: layer %u card %u %s: no buffer\n", l, c, what);
      return;
    }
    const uint64_t bytes = (uint64_t)kv_pages_ * page_bytes, blocks = bytes / Q8_BLOCK;
    uint32_t bad = 0, big = 0;
    for (uint64_t k = 0; k < blocks; k++) {
      uint16_t h;
      std::memcpy(&h, p + k * Q8_BLOCK, 2);
      if ((h & 0x7c00u) == 0x7c00u) bad++;
      else if (std::fabs((double)ggml_fp16_to_fp32(h)) * 127.0 > 65504.0) big++;
    }
    std::fprintf(stderr, "engine debug: layer %u card %u %s: %u of %llu scales not finite, %u with |d| * 127 past fp16\n",
                 l, c, what, bad, (unsigned long long)blocks, big);
  };
  kv("khost", Ly.khost);
  kv("vhost", Ly.vhost);
  // The indexer's pooled keys, the pages this chunk wrote.
  if (Ly.pooled) {
    const uint32_t own = kv_pages_ / page_classes_;
    const uint32_t pages = std::min<uint32_t>(own, (pos0 + n) / KV_PAGE_CELLS + 1);
    std::vector<float> v((size_t)pages * shape_.idx_d);
    card.up->copy(v.data(), Ly.pooled, v.size() * 4);
    card.up->synchronize();
    uint32_t bad = 0;
    for (float x : v) bad += !std::isfinite(x);
    std::fprintf(stderr, "engine debug: layer %u card %u pooled: %u of %zu not finite\n", l, c, bad, v.size());
  }
  // The fp16 K and V p_kv16 made from the cache for this chunk's attention, by position.
  const uint32_t rows = std::min<uint32_t>(pos0 + n, (uint32_t)opt_.max_ctx);
  for (int half = 0; half < 2; half++) {
    const uint16_t *p = half ? P.vh : P.kh;
    if (!p) continue;
    std::vector<uint16_t> v((size_t)rows * card.nkv * shape_.att_key);
    card.up->copy(v.data(), p, v.size() * 2);
    card.up->synchronize();
    uint32_t bad = 0;
    for (uint16_t h : v) bad += (h & 0x7c00u) == 0x7c00u;
    std::fprintf(stderr, "engine debug: layer %u card %u %s: %u of %zu not finite\n", l, c, half ? "vh" : "kh", bad,
                 v.size());
  }
  // The cells the indexer chose. A cell number is global (kv_cell: page * KV_PAGE_CELLS + pos % KV_PAGE_CELLS), so the
  // one bound that matters is the chunk's own last position: a cell past it reads a K or V this chunk never wrote.
  {
    const size_t nc = (size_t)T * shape_.idx_cells();
    std::vector<uint32_t> v(nc);
    card.up->copy(v.data(), P.cells, nc * 4);
    card.up->synchronize();
    const uint32_t last = (pos0 + n) / KV_PAGE_CELLS, all = (uint32_t)((uint64_t)kv_pages_ * KV_PAGE_CELLS);
    uint32_t ahead = 0, past_all = 0, most = 0;
    for (uint32_t x : v) {
      ahead += x >= last;
      past_all += x >= all;
      most = std::max(most, x);
    }
    std::fprintf(stderr,
                 "engine debug: layer %u card %u cells: %u of %zu past the chunk's last cell %u, %u past the cache's "
                 "%u, largest %u\n",
                 l, c, ahead, nc, last, past_all, all, most);
    // The bad row's own count. A row with no cells leaves the attention's softmax sum at zero and p_attn_xmx divides
    // by it, which is a NaN whole head wide before the output projection spreads it over the row.
    if (row < T) {
      uint32_t k = 0;
      card.up->copy(&k, P.ncells + row, 4);
      card.up->synchronize();
      std::vector<uint32_t> row_cells(std::max<uint32_t>(1, std::min<uint32_t>(k, 8)));
      card.up->copy(row_cells.data(), P.cells + (size_t)row * shape_.idx_cells(), row_cells.size() * 4);
      card.up->synchronize();
      std::fprintf(stderr, "engine debug: layer %u card %u row %u: %u cells; first", l, c, row, k);
      for (uint32_t x : row_cells) std::fprintf(stderr, " %u", x);
      std::fprintf(stderr, "\n");
    }
  }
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
  fetch_faults_[0] = fetch_faults_[1] = 0;  // debug: this chunk's staging faults, per card
  if (move_bg_.joinable()) move_bg_.join();  // the staging copies read arena places the last swap round still fills
  if (copies_dirty_) {
    bool any_copy = false;
    for (auto &card : cards_) any_copy |= (card->pc && card->pc->copy);
    if (any_copy) {
      const auto t0 = std::chrono::steady_clock::now();
      const Staging st = staging_now();
      for (auto &card : cards_) {
        if (!card->pc || !card->pc->copy) continue;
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
  const uint32_t frows = fetch_rows();
  std::vector<bool> card_fetch(ncards_, false);
  bool any_fetch = false;
  for (uint32_t d = 0; d < ncards_; d++) {
    card_fetch[d] = cards_[d]->pc->stage_slot > 0 && T <= frows && cards_[d]->pc->stage_cpu != nullptr;
    any_fetch |= card_fetch[d];
  }
  const bool rare = ncards_ == 1 && card_fetch[0] && T <= kFetchRows && cards_[0]->pc->xg_host != nullptr;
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
  if (any_fetch) {
    order.resize(shape_.layers);
    for (uint32_t l = 0; l < shape_.layers; l++) {
      const float *u = &use_[(size_t)l * shape_.experts];
      order[l] = host_layers_[l]->uncached;
      std::sort(order[l].begin(), order[l].end(),
                [&](uint32_t a, uint32_t b) { return u[a] != u[b] ? u[a] > u[b] : a < b; });
    }
    for (uint32_t d = 0; d < ncards_; d++) {
      if (!card_fetch[d]) continue;
      fetchers.emplace_back([this, d, rare, &order, &fetch_err] {
        try {
          fetch_experts(d, order, rare);
        } catch (...) {
          fetch_err[d] = std::current_exception();
          const Card &card = *cards_[d];
          for (uint32_t l = card.l0; l < card.l1; l++) zeEventHostSignal((*pevents_)[pev(kStaged, l, card.c)]);
        }
      });
    }
  }
  for (uint32_t d = ncards_; d-- > 0;) {
    if (cards_[d]->pc->stage_slot && !card_fetch[d]) cards_[d]->pc->copy->execute();
    lists[d]->execute();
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
  for (uint32_t d = 0; d < ncards_; d++) {
    lists[d]->synchronize();
    if (cards_[d]->pc->stage_slot && !card_fetch[d]) cards_[d]->pc->copy->synchronize();
  }
  for (auto &x : fetchers) x.join();
  for (auto &e : fetch_err)
    if (e) std::rethrow_exception(e);
  if (rare_err) std::rethrow_exception(rare_err);
  if (gather_next.joinable()) {
    gather_next.join();
    ahead_.valid = gathered;
  }
  const uint32_t last_w = last_width();
  // Debug: whether this chunk ended with candidates that are not finite, and whether its staging writes faulted: one
  // line, so a NaN in the chunk and a page-fault storm in the same chunk are read together rather than guessed apart.
  // Only the cells this chunk wrote are read. The buffer is a card-major [run][candidates] block that earlier steps
  // filled, and scanning all of it reports their leftovers as this chunk's NaN.
  if (engine::alchemist::debug_on()) {
    uint32_t bad = 0, seen = 0, bad_run = 0xffffffffu, bad_card = 0;
    for (uint32_t c = 0; c < last_w; c++)
      for (uint32_t r = 0; r < nruns; r++) {
        const uint32_t k = top_n_[c * STEP_MAX_ROWS + r];
        seen += k;
        for (uint32_t i = 0; i < k; i++) {
          const size_t at = ((size_t)c * STEP_MAX_ROWS + r) * opt_.candidates + i;
          if (std::isfinite(top_val_[at])) continue;
          bad++;
          if (bad_run == 0xffffffffu) bad_run = r, bad_card = c;
        }
      }
    if (bad || fetch_faults_[0] || fetch_faults_[1]) {
      char first[64] = "";
      if (bad_run != 0xffffffffu) std::snprintf(first, sizeof first, " (first run %u card %u)", bad_run, bad_card);
      std::fprintf(stderr,
                   "engine debug: chunk of %u rows: %u of %u candidate values not finite%s; staging page faults card 0 "
                   "%ld card 1 %ld\n",
                   n, bad, seen, first, fetch_faults_[0], ncards_ > 1 ? fetch_faults_[1] : 0);
    }
    // Every layer's two exchanges are in pex_ (debug: one slot a layer), so the first of them that is not finite is the
    // first place the NaN reached the residual, and reading it costs no copy: pex_ is host memory. Rows past the ones
    // this chunk wrote hold an earlier chunk's values and are not read.
    uint32_t first_e = 0xffffffffu, first_card = 0, first_row = 0, first_dim = 0;
    if (bad)
      for (uint32_t e = 0; e < 2 * shape_.layers && first_e == 0xffffffffu; e++)
        for (uint32_t c = 0; c < ncards_ && first_e == 0xffffffffu; c++) {
          const uint16_t *p = pex_ + ((size_t)e * page_classes_ + c) * tmax_ * shape_.embd;
          for (uint32_t r = 0; r < n && first_e == 0xffffffffu; r++)
            for (uint32_t i = 0; i < shape_.embd; i++)
              if ((p[(size_t)r * shape_.embd + i] & 0x7c00u) == 0x7c00u) {
                first_e = e, first_card = c, first_row = r, first_dim = i;
                break;
              }
        }
    if (first_e != 0xffffffffu) {
      const uint32_t bl = first_e / 2;
      std::fprintf(stderr,
                   "engine debug: chunk's first exchange that is not finite: layer %u %s card %u, row %u dim %u\n", bl,
                   first_e % 2 ? "moe" : "mixer", first_card, first_row, first_dim);
      debug_chunk_inputs(bl, first_card, runs[0].pos0, n, T, first_row);
    }
    // Debug: the GDN state at the chunk's end, only when this chunk's candidates are not finite: the readback is 108 MB
    // a chunk, which moves the timing the failure depends on.
    if (bad)
      for (uint32_t r = 0; r < nruns; r++) debug_gdn_state(runs[r].slot, "chunk's end", true);
    for (uint32_t cc = 0; cc < ncards_; cc++) {
      PromptCard &PC = *cards_[cc]->pc;
      if (!PC.cap_dump) continue;
      const auto *m = reinterpret_cast<const ::CaptureMeta *>(PC.cap_dump);
      if (m->magic != CAP_MAGIC) continue;
      uint32_t ss = 0;
      for (const Layer &Lc : cards_[cc]->layers) ss = std::max(ss, Lc.S ? (uint32_t)Lc.S_stride : 0u);
      const auto lay = engine::alchemist::capture_layout(cards_[cc]->nq, PC.hp, cards_[cc]->nkv, shape_.embd,
                                                         shape_.hc_dim(), ss, tmax_);
      const auto cp = engine::alchemist::capture_pointers(PC.cap_dump, lay);
      const uint32_t nc = std::min<uint32_t>(m->ncells, Q_IDX_CELLS);
      std::vector<uint32_t> row(cp.cells, cp.cells + nc);
      uint32_t over = 0, dup = 0, mx = 0;
      for (uint32_t x : row) {
        over += x >= m->nkv;
        mx = std::max(mx, x);
      }
      std::sort(row.begin(), row.end());
      for (uint32_t i = 1; i < row.size(); i++) dup += row[i] == row[i - 1];
      char trg[32] = "";
      if (m->trigger & CAP_PARTIAL) std::strcat(trg, " partial");
      if (m->trigger & CAP_HOST) std::strcat(trg, " host");
      if (m->trigger & CAP_CELLS) std::strcat(trg, " cells");
      if (m->trigger & CAP_CELLS_ZERO) std::strcat(trg, " zero");
      std::fprintf(stderr,
                   "engine debug: capture card %u: trigger%s layer %u %s row %u dim %u bits 0x%04x; ncells %u (past "
                   "the row %u, largest %u, duplicates %u); merge n0 %u n1 %u sorted %u inv 0x%08x; cells past the "
                   "cache %u, K/V not finite %u, host first 0x%08x\n",
                   cc, trg, m->layer, m->mixer ? "moe" : "mixer", m->row, m->dim, m->bits, m->ncells, over, mx, dup,
                   m->st_n0, m->st_n1, m->st_flags, m->st_inv, m->cell_bad, m->kv_bad, m->host_bad);
      static uint32_t cap_no = 0;
      char path[160];
      std::snprintf(path, sizeof path, "/tmp/alchemist-capture-%u-c%u.bin", cap_no++, cc);
      if (FILE *f = std::fopen(path, "wb")) {
        std::fwrite(PC.cap_dump, 1, (size_t)PC.cap_dump_bytes, f);
        std::fclose(f);
        std::fprintf(stderr, "engine debug: capture written to %s\n", path);
      }
    }
  }
  std::vector<std::vector<Candidate>> out(nruns);
  for (uint32_t r = 0; r < nruns; r++) {
    auto &o = out[r];
    for (uint32_t c = 0; c < last_w; c++) {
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
  for (uint32_t g = 0; g < ngroups(); g++) {
    const Card &card = group_card(g, 0);
    const PromptCard *P = card.pc.get();
    if (!P || !P->prof) continue;
    const size_t off = (size_t)card.l0 * shape_.experts;
    const size_t n = (size_t)(card.l1 - card.l0) * shape_.experts;
    card.up->copy(v.data() + off, P->prof + off, n * 4);
    card.up->synchronize();
  }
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
