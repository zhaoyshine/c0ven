// qwen4exp's loading, its arena of uncached experts, and the decode step (model.h).
#include "models/qwen4exp/model_impl.h"

#include <array>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <immintrin.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>

#include "ggml.h"
#include "load/runs.h"
#include "models/qwen4exp/alchemist/bf16_hpg.h"
#include "models/qwen4exp/alchemist/mv_maxt1.h"
#include "models/qwen4exp/alchemist/partials_scan.h"
#include "models/qwen4exp/alchemist/pref.h"
#include "models/qwen4exp/alchemist/split_single.h"
#include "util/alchemist/debug.h"
#include "models/qwen4exp/layout.h"
#include "models/shared/split_decode.h"
#include "quant.h"
#include "util/cache_dir.h"

namespace engine::qwen4exp {

using namespace detail;

namespace {

// A routing profile (tools/route_profile.cpp): lines "layer expert count", '#' starting a comment line.
std::vector<uint64_t> read_routing_profile(const std::string &path, uint32_t layers, uint32_t experts) {
  std::vector<uint64_t> v((size_t)layers * experts, 0);
  FILE *f = std::fopen(path.c_str(), "r");
  if (!f) throw std::runtime_error("cannot read the routing profile " + path);
  char line[256];
  while (std::fgets(line, sizeof line, f)) {
    if (line[0] == '#') continue;
    unsigned l, e;
    unsigned long long c;
    if (std::sscanf(line, "%u %u %llu", &l, &e, &c) == 3 && l < layers && e < experts) v[(size_t)l * experts + e] = c;
  }
  std::fclose(f);
  return v;
}

}  // namespace

ze_kernel_handle_t Model::kernel(uint32_t card, const std::string &module, const std::string &name) {
  return lib_->get(card, module, name);
}

uint32_t Model::ncards_of(const Card &card) { return card.C; }

uint32_t Model::ev(uint32_t layer, uint32_t which) const { return layer * (2 * page_classes_ + 2) + which; }
uint32_t Model::ngram_ev() const { return shape_.layers * (2 * page_classes_ + 2); }
uint32_t Model::idx_ev(uint32_t attn, uint32_t c) const {
  return shape_.layers * (2 * page_classes_ + 2) + 1 + attn * page_classes_ + c;
}
uint32_t Model::handoff_ev(uint32_t dev) const {
  return shape_.layers * (2 * page_classes_ + 2) + 1 + shape_.attn_layers() * page_classes_ + dev;
}
uint32_t Model::df_tap_ev(uint32_t k) const { return handoff_ev(0) + ncards_ + k; }

template <class T>
T *Model::upload(Card &card, const void *src, size_t bytes) {
  auto *p = static_cast<T *>(rt_->alloc_device(card.dev, bytes));
  if (src) {
    card.up->copy(p, src, bytes);
    card.up->synchronize();
  }
  return p;
}
// Also used by prompt.cpp and mtp.cpp.
template int32_t *Model::upload<int32_t>(Card &, const void *, size_t);
template uint32_t *Model::upload<uint32_t>(Card &, const void *, size_t);
template uint16_t *Model::upload<uint16_t>(Card &, const void *, size_t);
template uint8_t *Model::upload<uint8_t>(Card &, const void *, size_t);
template float *Model::upload<float>(Card &, const void *, size_t);
template StepPlan *Model::upload<StepPlan>(Card &, const void *, size_t);
template DraftPlan *Model::upload<DraftPlan>(Card &, const void *, size_t);

// A card's share of a weight: the given row ranges, and within each row the given ranges of values (all of the row
// when empty), in that order, in the runs layout (raw rows for BF16, F16 and F32). A range of values starts and ends
// on the type's block edges.
Model::Mat Model::mat(Card &card, const GgufTensor &t, const Ranges &rows, const Ranges &cols) {
  Mat m;
  m.type = t.type;
  uint64_t qk = quant_block_values(t.type);
  uint64_t bpr_full = t.shape[0] / qk;
  Ranges bc = cols.empty() ? Ranges{{0, bpr_full}} : Ranges{};
  for (auto &c : cols) {
    if (c.first % qk || c.second % qk)
      throw std::runtime_error(t.name + ": a column range does not fall on " + ggml_type_label(t.type) + " blocks");
    bc.push_back({c.first / qk, c.second / qk});
  }
  uint64_t nb = 0, nr = 0;
  for (auto &r : bc) nb += r.second;
  for (auto &r : rows) nr += r.second;
  m.rows = (uint32_t)nr;
  m.bpr = (uint32_t)nb;
  m.K = (uint32_t)(nb * qk);
  std::vector<uint8_t> buf(nr * nb * quant_block_bytes(t.type));
  if (is_raw(t.type)) {
    uint8_t *dst = buf.data();
    uint32_t bb = quant_block_bytes(t.type);
    for (auto &rr : rows)
      for (uint64_t r = rr.first; r < rr.first + rr.second; r++)
        for (auto &c : bc) {
          std::memcpy(dst, t.data + r * t.row_bytes() + c.first * bb, c.second * bb);
          dst += c.second * bb;
        }
  } else {
    std::vector<SliceSpec> specs;
    if (cols.empty()) {
      for (auto &rr : rows) specs.push_back({t.data, t.row_bytes(), rr.first, rr.second, 0, bpr_full});
    } else {
      for (auto &rr : rows)
        for (uint64_t r = rr.first; r < rr.first + rr.second; r++)
          for (auto &c : bc) specs.push_back({t.data, t.row_bytes(), r, 1, c.first, c.second});
    }
    to_runs(t.type, specs, buf.data());
  }
  m.p = upload<uint8_t>(card, buf.data(), buf.size());
  return m;
}

Model::Model(const std::string &path, const Options &opt) : opt_(opt), gguf_(path) {
  auto t0 = std::chrono::steady_clock::now();
  if (gguf_.get_string("general.architecture") != "qwen4exp") throw std::runtime_error("not a qwen4exp model");
  shape_ = read_shape(gguf_.metadata(), gguf_.tensors());
  image_shape_ = image_shape_of(gguf_.metadata());
  if (const auto bad = shape_mismatches(shape_, gguf_.tensors()); !bad.empty()) {
    std::string why = bad[0];
    for (size_t i = 1; i < std::min<size_t>(bad.size(), 5); i++) why += "; " + bad[i];
    if (bad.size() > 5) why += "; and " + std::to_string(bad.size() - 5) + " more";
    throw std::runtime_error(path + ": this build cannot run a file of this shape: " + why);
  }
  if (!opt_.routing_profile) opt_.routing_profile = ENGINE_QWEN4EXP_ROUTING_PROFILE;
  if (opt_.max_ctx % shape_.idx_block) throw std::runtime_error("max_ctx must be a multiple of 4");
  const bool dflash = !opt_.draft_dir.empty() && is_dflash_dir(opt_.draft_dir);
  if (!opt_.draft_dir.empty() && !dflash) mtp_shape_ = read_mtp_shape(opt_.draft_dir, shape_, gguf_.tensors());
  rt_ = std::make_unique<ze::Runtime>(1);
  if (opt_.max_cards > kMaxCards) throw std::runtime_error(too_many_cards_error(opt_.max_cards));
  if (opt_.max_cards == kMaxCards && rt_->ncards() > kMaxCards)
    throw std::runtime_error(too_many_cards_error(rt_->ncards()));
  ncards_ = std::min(opt_.max_cards, rt_->ncards());
  if (ncards_ < 1 || ncards_ > kMaxCards)
    throw std::runtime_error("card count " + std::to_string(ncards_) + " out of range 1.." + std::to_string(kMaxCards));
  for (uint32_t c = 0; c < ncards_; c++) {
    host_poll_ = host_poll_ && rt_->cards()[c].host_flag_polling;
    copy_2d_arena_ = copy_2d_arena_ && rt_->cards()[c].copy_2d_arena;
  }
  lib_ = std::make_unique<ze::Library>(*rt_);
  layer_module_ = expert_module("qwen4exp", shape_.experts);
  prompt_module_ = expert_module("qwen4exp_prompt", shape_.experts);
  // The copy engines read an anonymous arena through a userptr binding of each copy's source (ADR-0035, item 2), which
  // needs no shared system USM. Out of fault mode (ADR-0037) the cards report none: 0x0 here.
  for (uint32_t c = 0; c < ncards_ && opt_.anon_arena; c++)
    std::fprintf(stderr, "engine: %s: shared system USM capabilities 0x%x\n", rt_->cards()[c].name.c_str(),
                 rt_->cards()[c].shared_system);
  p2p_mat_.assign(ncards_, std::vector<bool>(ncards_, false));
  if (ncards_ > 1) {
    const char *no_p2p = std::getenv("ENGINE_NO_P2P");
    if (no_p2p && *no_p2p && std::strcmp(no_p2p, "0") != 0) {
      std::fprintf(stderr, "engine: peer access disabled by ENGINE_NO_P2P; exchanges go through host memory\n");
    } else {
      for (uint32_t a = 0; a < ncards_; a++) {
        for (uint32_t b = a + 1; b < ncards_; b++) {
          std::string why;
          const bool ok = rt_->peer_access(a, b, lib_.get(), &why);
          p2p_mat_[a][b] = p2p_mat_[b][a] = ok;
          if (!ok)
            std::fprintf(stderr, "engine: no peer access between cards %u and %u (%s)\n", a, b, why.c_str());
        }
      }
    }
  }
  std::vector<uint32_t> widths;
  if (const char *ge = std::getenv("ENGINE_GROUPS"); ge && *ge) widths = parse_group_widths(ge, ncards_);
  std::vector<uint64_t> card_vram(ncards_, 0);
  for (uint32_t d = 0; d < ncards_; d++) card_vram[d] = rt_->cards()[d].memory;
  uint64_t head_draft = gguf_.tensor("output.weight").bytes;
  if (!opt_.draft_dir.empty()) head_draft += dflash ? (1536ull << 20) : (2048ull << 20);
  groups_ = plan_groups(ncards_, card_vram, p2p_mat_, shape_.layers, head_draft, widths);
  page_classes_ = page_classes_of(groups_);
  if (mtp_shape_) mtp_split_ = mtp_shape_->split(last_width());
  layer_group_.assign(shape_.layers, 0);
  bool any_pair = false, any_no_p2p_pair = false;
  for (const Group &g : groups_) {
    for (uint32_t l = g.l0; l < g.l1; l++) layer_group_[l] = g.g;
    if (g.w > 1) {
      any_pair = true;
      if (!g.p2p) any_no_p2p_pair = true;
    }
  }
  p2p_ = any_pair && !any_no_p2p_pair;
  if (const auto bad = split_mismatches(shape_, gguf_.tensors(), page_classes_); !bad.empty())
    throw std::runtime_error(path + ": this file does not split over " + std::to_string(page_classes_) + " cards: " +
                             bad[0]);
  if (ngroups() > 1) {
    std::string desc;
    for (const Group &g : groups_) {
      if (!desc.empty()) desc += ", ";
      desc += "g" + std::to_string(g.g) + "[";
      for (uint32_t r = 0; r < g.w; r++) desc += (r ? "," : "") + std::to_string(g.devs[r]);
      desc += "] layers " + std::to_string(g.l0) + "-" + std::to_string(g.l1 - 1);
      if (g.w > 1) desc += g.p2p ? " (p2p)" : " (host)";
    }
    std::fprintf(stderr, "engine: %u cards in %u groups: %s\n", ncards_, ngroups(), desc.c_str());
  }
  npp_ = (opt_.max_ctx / KV_PAGE_CELLS + page_classes_ - 1) / page_classes_ * page_classes_;
  kv_pages_ = opt_.kv_pages ? (opt_.kv_pages + page_classes_ - 1) / page_classes_ * page_classes_ : opt_.slots * npp_;
  if (opt_.kv_resident) {
    const uint64_t r = (uint64_t)opt_.slots * ((opt_.kv_resident + KV_PAGE_CELLS - 1) / KV_PAGE_CELLS);
    kv_res_ = r < kv_pages_ ? (uint32_t)r : 0;  // a pool no larger than the resident pages is not streamed
    const uint32_t run_claims = STEP_MAX_RUN * kvs_row_claims(shape_);
    if (kv_res_ && kv_res_ <= run_claims)
      throw std::runtime_error("kv_resident must leave more than " +
                               std::to_string(run_claims * KV_PAGE_CELLS / opt_.slots) + " cells a slot resident");
  }
  // Sharing moves experts in and out of the cache, so it needs the swaps, and a cache the engine sizes.
  share_ = opt_.share_kv && opt_.adapt_swaps && opt_.experts_per_layer < 0;
  if (share_) blk_ = rt_->vm_block(0);
  pool_ = std::make_unique<Pool>(opt_.cpu_threads > 1 ? opt_.cpu_threads - 1 : 0, true);
  cpu_ = std::make_unique<CpuExperts>(*pool_);
  info_.loader_threads = loader_threads();
  ngram_ = std::make_unique<qwen_family::Ngram>(gguf_, 1u << 20, 128, opt_.ngram_in_ram, info_.loader_threads,
                                   opt_.ngram_huge_bytes);
  info_.ngram_in_ram = ngram_->in_ram();
  info_.ngram_cache_rows = ngram_->cache_rows();
  info_.ngram_huge_bytes = ngram_->huge_bytes();
  if (!info_.ngram_in_ram) info_.ngram_read_us = ngram_->read_latency_us();
  for (uint32_t c = 0; c < ncards_; c++) info_.copy_bytes_per_s[c] = measure_copy(c);
  events_ = std::make_unique<ze::EventPool>(*rt_, handoff_ev(0) + ncards_ + DF_LAYERS);

  plan_ = static_cast<StepPlan *>(rt_->alloc_host(sizeof(StepPlan)));
  std::memset(plan_, 0, sizeof(StepPlan));
  embed_ = static_cast<float *>(rt_->alloc_host(STEP_MAX_ROWS * shape_.embd * 4));
  ngram_u_ = static_cast<float *>(rt_->alloc_host(STEP_MAX_ROWS * shape_.embd * 4));
  ex1_ = static_cast<float *>(rt_->alloc_host((size_t)shape_.layers * page_classes_ * STEP_MAX_ROWS * shape_.embd * 4));
  ex2_ = static_cast<float *>(rt_->alloc_host((size_t)shape_.layers * page_classes_ * STEP_MAX_ROWS * shape_.embd * 4));
  jobs_ = static_cast<MissJob *>(rt_->alloc_host((size_t)shape_.layers * STEP_MAX_ROWS * sizeof(MissJob)));
  std::memset(jobs_, 0, (size_t)shape_.layers * STEP_MAX_ROWS * sizeof(MissJob));
  ans_seq_ = static_cast<uint32_t *>(rt_->alloc_host((size_t)shape_.layers * 64));
  std::memset(ans_seq_, 0, (size_t)shape_.layers * 64);
  stuck_ = static_cast<uint32_t *>(rt_->alloc_host(64));
  *stuck_ = 0;
  cpu_y_ = static_cast<float *>(rt_->alloc_host((size_t)shape_.layers * STEP_MAX_ROWS * shape_.embd * 4));
  icand_ = static_cast<uint32_t *>(
      rt_->alloc_host((size_t)shape_.attn_layers() * page_classes_ * STEP_MAX_ROWS * shape_.idx_cand() * 4));
  const uint32_t last_w = last_width();
  top_idx_ = static_cast<uint32_t *>(rt_->alloc_host((size_t)last_w * STEP_MAX_ROWS * opt_.candidates * 4));
  top_val_ = static_cast<float *>(rt_->alloc_host((size_t)last_w * STEP_MAX_ROWS * opt_.candidates * 4));
  top_n_ = static_cast<uint32_t *>(rt_->alloc_host(last_w * STEP_MAX_ROWS * 4));
  if (ngroups() > 1)
    handoff_host_ =
        static_cast<float *>(rt_->alloc_host((size_t)(ngroups() - 1) * STEP_MAX_ROWS * shape_.hc_dim() * 4));
  head_plan_ = static_cast<StepPlan *>(rt_->alloc_host(sizeof(StepPlan)));
  std::memset(head_plan_, 0, sizeof(StepPlan));
  head_plan_->nrows = 1;
  head_plan_->nhead = 1;
  cplan_ = static_cast<CommitPlan *>(rt_->alloc_host(sizeof(CommitPlan)));
  std::memset(cplan_, 0, sizeof(CommitPlan));
  yarn_fs_ = opt_.max_ctx > shape_.context ? (float)shape_.context / (float)opt_.max_ctx : 1.0f;
  q_yarn_range(shape_.context, shape_.rot, shape_.rope_base, &yarn_low_, &yarn_high_);
  rope_ = static_cast<SlotRope *>(rt_->alloc_host(opt_.slots * sizeof(SlotRope)));
  std::memset(rope_, 0, opt_.slots * sizeof(SlotRope));
  images_.resize(opt_.slots);
  blocks_.resize(opt_.slots);
  slot_gen_.assign(opt_.slots, 0);
  kvs_to_.assign(opt_.slots, 0);

  tmax_ = std::min(opt_.prompt_chunk, opt_.max_ctx / 64 * 64);
  kv_margin_ = std::max<uint32_t>(2048, 2 * tmax_ / KV_PAGE_CELLS);  // two prompt chunks, or 8,192 positions
  if (tmax_) {
    if (opt_.prompt_chunk % 64) throw std::runtime_error("prompt_chunk must be a multiple of 64");
    pevents_ = std::make_unique<ze::EventPool>(
        *rt_, 9 * shape_.layers * page_classes_ + 1 + shape_.attn_layers() * page_classes_ + page_classes_ + ncards_);
    pplan_ = static_cast<PromptPlan *>(rt_->alloc_host((1 + PROMPT_MAX_RUNS) * sizeof(PromptPlan)));
    std::memset(pplan_, 0, (1 + PROMPT_MAX_RUNS) * sizeof(PromptPlan));
    prows_ = static_cast<uint32_t *>(rt_->alloc_host(2 * 4));
    std::memset(prows_, 0, 2 * 4);
    ppos_ = static_cast<uint32_t *>(rt_->alloc_host((size_t)PROMPT_MAX_RUNS * ppos_run() * 4));
    std::memset(ppos_, 0, (size_t)PROMPT_MAX_RUNS * ppos_run() * 4);
    pembed_ = static_cast<float *>(rt_->alloc_host((size_t)tmax_ * shape_.embd * 4));
    pngram_ = static_cast<float *>(rt_->alloc_host((size_t)tmax_ * shape_.embd * 4));
    pngram16_ = static_cast<uint16_t *>(rt_->alloc_host((size_t)tmax_ * shape_.embd * 2));
    std::memset(pngram16_, 0, (size_t)tmax_ * shape_.embd * 2);
    if (any_no_p2p_pair) {
      // ALCHEMIST_DEBUG keeps every layer's two exchanges instead of the two slots the copies reuse: a chunk that ends
      // with a NaN then names the layer and card whose exchange carried it first. The cost is pinned host memory,
      // 2 * layers * cards * chunk rows * 2,560 * 2 bytes.
      const uint32_t slots = engine::alchemist::debug_on() ? 2 * shape_.layers : 2;
      pex_ = static_cast<uint16_t *>(rt_->alloc_host((size_t)slots * page_classes_ * tmax_ * shape_.embd * 2));
      if (slots > 2)
        std::fprintf(stderr, "engine: debug: every layer's exchange partials kept: %.2f GiB\n",
                     2.0 * slots * page_classes_ * tmax_ * shape_.embd * 2 / (1ull << 30));
      picand_ = static_cast<uint32_t *>(rt_->alloc_host((size_t)page_classes_ * tmax_ * shape_.idx_cand() * 4));
    }
    if (ngroups() > 1)
      phandoff_host_ = static_cast<float *>(rt_->alloc_host((size_t)tmax_ * shape_.hc_dim() * 4));
  }
  if (dflash) init_dflash();
  if (mtp_shape_) {
    mplan_ = static_cast<StepPlan *>(rt_->alloc_host(sizeof(StepPlan)));
    std::memset(mplan_, 0, sizeof(StepPlan));
    mrest_ = static_cast<StepPlan *>(rt_->alloc_host(sizeof(StepPlan)));
    std::memset(mrest_, 0, sizeof(StepPlan));
    membed_ = static_cast<float *>(rt_->alloc_host(STEP_MAX_ROWS * shape_.embd * 4));
    mex1_ = static_cast<float *>(rt_->alloc_host((size_t)last_w * STEP_MAX_ROWS * shape_.embd * 4));
    mex2_ = static_cast<float *>(rt_->alloc_host((size_t)last_w * STEP_MAX_ROWS * shape_.embd * 4));
    mtop_idx_ = static_cast<uint32_t *>(rt_->alloc_host((size_t)last_w * STEP_MAX_ROWS * opt_.candidates * 4));
    mtop_val_ = static_cast<float *>(rt_->alloc_host((size_t)last_w * STEP_MAX_ROWS * opt_.candidates * 4));
    mtop_n_ = static_cast<uint32_t *>(rt_->alloc_host(last_w * STEP_MAX_ROWS * 4));
    mevents_ = std::make_unique<ze::EventPool>(*rt_, 2 * last_w);
  }
  use_.assign((size_t)shape_.layers * shape_.experts, 0.0f);
  load_cards(true);
  if (df_on_)
    drafter_ = std::make_unique<qwen_family::DflashDrafter>(static_cast<DflashPasses &>(*this), opt_.slots,
                                                           opt_.max_ctx, shape_.vocab, dfc_.targets);
  else if (mtp_shape_)
    drafter_ = std::make_unique<qwen_family::MtpDrafter>(static_cast<MtpPasses &>(*this), opt_.slots,
                                                        opt_.max_ctx, shape_.vocab);
  info_.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// Everything on the cards, from the file: the weights, each card's share of the cached experts, the state and the
// buffers, the recorded lists, and a warm-up chunk. first: the constructor's load, which also chooses the cached
// experts and fills the arena with the others; after a sleep, the cards cache the experts they cached when they slept.
void Model::load_cards(bool first) {
  const auto t0 = std::chrono::steady_clock::now();
  reader_ = std::make_unique<DirectReader>(gguf_.files(), info_.loader_threads);
  struct Done {
    Model *m;
    ~Done() {
      m->unstage();
      m->reader_.reset();
    }
  } done{this};
  cards_.resize(ncards_);
  for (const Group &g : groups_) {
    for (uint32_t r = 0; r < g.w; r++) {
      const uint32_t dev = g.devs[r];
      auto card = std::make_unique<Card>();
      card->dev = dev;
      card->g = g.g;
      card->c = r;
      card->C = g.w;
      card->l0 = g.l0;
      card->l1 = g.l1;
      card->p2p = g.p2p;
      card->last_ = g.g + 1 == ngroups();
      card->up = std::make_unique<ze::List>(*rt_, dev, ze::List::immediate);
      card->page_copy = std::make_unique<ze::List>(*rt_, dev, ze::List::regular, true);
      cards_[dev] = std::move(card);
    }
  }
  ring_level_ = 0;
  std::fill(kvs_to_.begin(), kvs_to_.end(), 0);  // the ring starts empty
  for (auto &card : cards_) load_card(*card);
  if (tmax_)
    for (auto &card : cards_) load_prompt(*card);
  load_vision(first);
  if (mtp_shape_)
    for (auto &card : cards_)
      if (card->last()) load_mtp(*card);
  if (df_on_)
    for (auto &card : cards_)
      if (card->last()) load_dflash(*card);
  load_experts(first);
  if (alchemist_pref_on()) big_check_cards();
  ring_sync();
  miss_layers_.clear();
  for (uint32_t l = 0; l < shape_.layers; l++)
    if (share_ || !host_layers_[l]->uncached.empty()) miss_layers_.push_back(l);
  if (!host_poll_ && !miss_layers_.empty())
    miss_events_ = std::make_unique<ze::EventPool>(*rt_, (uint32_t)miss_layers_.size());
  else
    miss_events_.reset();
  std::fprintf(stderr, "engine: read %.2f GB of weights with O_DIRECT in %.2f s%s\n", reader_->bytes_read() / 1e9,
               std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
               first ? ", the arena with them" : "");
  reader_.reset();
  if (first && opt_.anon_arena) {
    settle_arena();
    info_.host_read_bytes_per_s = measure_host_read();
  }
  for (auto &card : cards_) {
    for (uint32_t W : kStepWidths) {
      record(*card, W);
      if (kv_res_) record(*card, W, false);  // the steps whose pages are claimed already
      if (W == STEP_MAX_RUN) {
        record(*card, W, true, false);
        if (kv_res_) record(*card, W, false, false);
      }
    }
    record_commit(*card);
    if (mtp_shape_ && card->last()) {
      for (uint32_t W = 1; W <= STEP_MAX_ROWS; W *= 2) {
        record_mtp(*card, W, 0, false);
        for (uint32_t Wr = 1; Wr <= W; Wr *= 2) record_mtp(*card, W, Wr, false);
        record_mtp(*card, W, W, true);
      }
    }
    if (df_on_ && card->last())
      for (uint32_t W = 1; W <= STEP_MAX_ROWS; W *= 2) {
        record_df(*card, W, false);
        for (uint32_t Wh = 1; Wh <= W; Wh *= 2) record_df(*card, W, true, Wh);
      }
  }
  if (tmax_) {
    for (auto &card : cards_) record_prompt_copy(*card);
    vision_slots();
    // Every chunk size's lists now, so no request waits for one to be recorded. The engine reads a short prompt piece
    // as decode windows, so a chunk of several runs is seldom under 256 rows; a smaller one's lists are recorded when
    // first used.
    for (uint32_t T = 64;; T = std::min(2 * T, tmax_)) {
      for (auto &card : cards_) prompt_list(*card, T, 1);
      if (T >= 256)
        for (auto &card : cards_) prompt_list(*card, T, PROMPT_MAX_RUNS);
      if (T == tmax_) break;
    }
  }
  for (uint32_t s = 0; s < opt_.slots; s++) reset_slot(s);
  if (tmax_) {
    // One chunk of the largest size, once, because a list's first run is much slower than the next ones. Varied
    // tokens, so the experts' tiles and the attention's sparse rows run as for a real prompt.
    std::vector<int32_t> warm(tmax_);
    for (uint32_t i = 0; i < tmax_; i++) warm[i] = (int32_t)((7919ull * i + 13) % 150000);
    prompt(0, 0, warm.data(), tmax_, kNoToken, kNoToken);
    reset_slot(0);
  }
  info_.cards = ncards_;
  info_.experts_per_layer = experts_cached();
  if (share_) log_share("loaded");
  info_.arena_anon = opt_.anon_arena;
  info_.vocab = shape_.vocab;
  for (uint32_t c = 0; c < ncards_; c++) info_.device_bytes[c] = rt_->device_bytes(c);
  // The file's pages back to the host, but the token embedding's, which each step reads: everything else is on the
  // cards or in the arena now, and a swap reads its experts again. Otherwise the mapping holds most of the file in
  // the page cache (docs/measurements/MEASUREMENTS.md#2026-10-14-decode-stalls) on a host short of memory (MEASUREMENTS.md#the-test-machine).
  for (const auto &[name, t] : gguf_.tensors())
    if (name != "token_embd.weight") gguf_.release(t);
  // Every page of the arena mapped for the CPU before the first step, after a sleep too. The load wrote them all,
  // but the CPU's mappings may be gone, and an expert's first miss would fault
  // (docs/measurements/MEASUREMENTS.md#2026-10-15-arena-touch).
  std::vector<std::pair<const uint8_t *, uint64_t>> pieces;
  for (auto &hl : host_layers_)
    for (const uint8_t *p : hl->arena)
      if (p) pieces.push_back({p, 2 * hl->gate_bytes + hl->down_bytes});
  pool_->run(pieces.size(), [&](uint64_t i) {
    for (uint64_t o = 0; o < pieces[i].second; o += 4096) (void)*(volatile const uint8_t *)(pieces[i].first + o);
  });
}

void Model::sleep() {
  if (asleep_) return;
  wait_commit();
  if (swap_bg_.joinable()) swap_bg_.join();
  settle_moves();
  finish_remap();
  // A swap round's choice not yet applied: its pieces go back to the spares; its halves were for these cards.
  for (const SwapPlan &w : swap_next_) {
    const HostLayer &hl = *host_layers_[w.l];
    if (w.piece) spares_[align256(2 * hl.gate_bytes + hl.down_bytes)].push_back(w.piece);
  }
  swap_next_.clear();
  evict_next_.clear();  // its victims stay cached; their pieces stay free positions
  next_copies_.clear();
  retired_.clear();
  venc_slot_ = -1;  // the last image encoded is no slot's any more
  for (auto &card : cards_) {
    for (auto &[w, ts] : card->trace) rt_->free(ts);
    if (card->df)
      for (auto &[w, ts] : card->df->trace) rt_->free(ts);
    if (card->pc)
      for (auto &[t, ts] : card->pc->trace) rt_->free(ts);
  }
  cards_.clear();  // the lists and their queues
  for (uint32_t c = 0; c < ncards_; c++) {
    rt_->free_card(c);
    info_.device_bytes[c] = 0;
  }
  asleep_ = true;
}

void Model::wake() {
  if (!asleep_) return;
  auto t0 = std::chrono::steady_clock::now();
  try {
    load_cards(false);
  } catch (...) {
    asleep_ = false;
    sleep();  // what the failed load put on the cards
    throw;
  }
  asleep_ = false;
  info_.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// The host's free memory in blocks of 2 MiB or more, from /proc/buddyinfo: a line per zone, then the free blocks of
// each order. All the memory there could be if the file cannot be read.
static uint64_t free_huge_blocks() {
  std::ifstream f("/proc/buddyinfo");
  if (!f) return UINT64_MAX;
  uint64_t bytes = 0;
  const int huge_order = 9;
  for (std::string line; std::getline(f, line);) {
    std::istringstream words(line);
    std::string node, id, zone, name;
    words >> node >> id >> zone >> name;
    uint64_t count;
    for (int order = 0; words >> count; order++)
      if (order >= huge_order) bytes += count * (4096ull << order);
  }
  return bytes;
}

// One arena piece from the host's reserved huge pages (vm.nr_hugepages), of the default huge page size; null when
// too few are free. The kernel never moves or swaps these pages, so the cards' bindings of them stay valid and need no
// lock. A private mapping reserves its pages at mmap, so a short pool fails here and not at a later fault.
void *Model::hugetlb_piece() {
  void *m = mmap(nullptr, kArenaPiece, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
  if (m != MAP_FAILED) return m;
  if (!hugetlb_short_) {
    const int e = errno;
    std::fprintf(stderr,
                 "engine: the arena: no reserved huge pages for piece %zu (mmap: %s); it and the pieces after it "
                 "are in the process's own memory\n",
                 anon_pieces_.size(), std::strerror(e));
    hugetlb_short_ = true;
  }
  return nullptr;
}

// need bytes of the arena, in pieces of 1 GiB, as small pieces are slower to allocate and to read
// (docs/measurements/MEASUREMENTS.md#2026-10-13-design-inputs). With Options::anon_arena (the default, ADR-0035) a piece is the
// process's own memory, 2 MiB aligned for huge pages, which the driver cannot take from the CPU; without it, the
// driver's host memory (DESIGN.md, section 6). With Options::hugetlb_arena a piece comes from the host's reserved huge
// pages first, and from the process's own memory once they run out.
uint8_t *Model::arena_piece(uint64_t need) {
  if (arena_left_ < need) {
    void *reserved = opt_.anon_arena && opt_.hugetlb_arena ? hugetlb_piece() : nullptr;
    if (reserved) {
      arena_at_ = static_cast<uint8_t *>(reserved);
      anon_pieces_.push_back({reserved, kArenaPiece, arena_at_, 0, false, true});
    } else if (opt_.anon_arena) {
      const uint64_t huge = 2ull << 20, bytes = kArenaPiece + huge;
      void *m = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      if (m == MAP_FAILED) throw std::runtime_error("anon_arena: mmap of a piece failed");
      // Locked as the load fills it: a page the kernel swaps out drops the cards' userptr bindings of it, and a copy
      // that faults it back in under reclaim can fail and reset the copy engine. A memory lock too small for it
      // (Docker's default) stops the load, unless ENGINE_UNLOCKED_ARENA is set (docs/DEVELOPING.md).
      if (mlock2(m, bytes, MLOCK_ONFAULT) != 0) {
        const int e = errno;
        if (!std::getenv("ENGINE_UNLOCKED_ARENA")) {
          munmap(m, bytes);
          throw std::runtime_error(std::string("anon_arena: the arena cannot be locked in memory (mlock2: ") +
                                   std::strerror(e) +
                                   "); run the container with --ulimit memlock=-1:-1, or set ENGINE_UNLOCKED_ARENA=1 "
                                   "to load it unlocked");
        }
        if (!arena_lock_errno_) arena_lock_errno_ = e;
      }
      arena_at_ = reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(m) + huge - 1) & ~(huge - 1));
      // The pieces that may take huge pages: settled at the first such piece, before any is filled.
      if (!thp_settled_) {
        const uint64_t blocks = free_huge_blocks();
        huge_pieces_ = blocks > kKeepFreeHuge ? (blocks - kKeepFreeHuge) / kArenaPiece : 0;
        thp_settled_ = true;
      }
      const bool in_huge = thp_pieces_++ < huge_pieces_;
      anon_pieces_.push_back({m, bytes, arena_at_, 0, in_huge, false});
      madvise(arena_at_, kArenaPiece, in_huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
    } else {
      arena_at_ = static_cast<uint8_t *>(rt_->alloc_host(kArenaPiece));
    }
    arena_left_ = kArenaPiece;
  }
  uint8_t *p = arena_at_;
  arena_at_ += need;
  arena_left_ -= need;
  if (opt_.anon_arena && !anon_pieces_.empty()) anon_pieces_.back().used = kArenaPiece - arena_left_;
  return p;
}

// Each huge piece's filled part in huge pages before any list binds it (record_prompt_copy). Compaction moves small
// pages, locked ones too while vm.compact_unevictable_allowed is 1, but not huge ones, and khugepaged would collapse
// the small ones later, under the bindings. Best effort: a range the kernel cannot collapse now stays in small pages.
void Model::settle_arena() {
  const uint64_t huge = 2ull << 20;
  const auto t0 = std::chrono::steady_clock::now();
  uint64_t ranges = 0, collapsed = 0;
  uint64_t reserved = 0;
  for (const AnonPiece &a : anon_pieces_)
    if (a.reserved)
      reserved++;
    else
      for (uint64_t o = 0; o + huge <= a.used; o += huge, ranges++)
        if (a.in_huge && madvise(a.at + o, huge, MADV_COLLAPSE) == 0) collapsed++;
  const std::string lock = arena_lock_errno_ ? std::string("not locked (mlock2: ") + std::strerror(arena_lock_errno_) +
                                                   "), so the kernel may swap it out"
                                             : "locked in memory";
  std::fprintf(stderr,
               "engine: the arena: %llu of %llu pieces in reserved huge pages; of the rest, %llu of %llu 2 MiB ranges "
               "in huge pages, in %.2f s; %s\n",
               (unsigned long long)reserved, (unsigned long long)anon_pieces_.size(), (unsigned long long)collapsed,
               (unsigned long long)ranges,
               std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), lock.c_str());
}

// The loader's thread count: probed on the largest shard, and kept in ENGINE_CACHE_DIR beside the draft layer's
// cache, keyed by that shard's device, inode, size and time, so a later start does not probe again. A shard too short
// to probe gives DirectReader's default, not kept. ENGINE_LOADER_THREADS sets it.
unsigned Model::loader_threads() {
  if (const char *e = std::getenv("ENGINE_LOADER_THREADS")) return (unsigned)std::max(1, std::atoi(e));
  const std::string shard = DirectReader::largest(gguf_.files());
  struct stat st;
  std::string cache;
  if (const char *dir = engine::cache_dir(); dir && ::stat(shard.c_str(), &st) == 0) {
    char name[96];
    std::snprintf(name, sizeof name, "/loader-%llx-%llx-%llx-%llx.txt", (unsigned long long)st.st_dev,
                  (unsigned long long)st.st_ino, (unsigned long long)st.st_size, (unsigned long long)st.st_mtime);
    cache = std::string(dir) + name;
    if (FILE *f = std::fopen(cache.c_str(), "r")) {
      unsigned n = 0;
      double rate = 0;
      const bool ok = std::fscanf(f, "%u %lf", &n, &rate) == 2 && n > 0;
      std::fclose(f);
      if (ok) {
        info_.loader_bytes_per_s = rate;
        return n;
      }
    }
  }
  double rate = 0;
  const unsigned n = DirectReader::probe_threads(shard, &rate);
  info_.loader_bytes_per_s = rate;
  if (rate == 0) {
    std::fprintf(stderr, "engine: the loader reads the model file with %u threads: %s is too short to probe\n", n,
                 shard.c_str());
    return n;
  }
  std::fprintf(stderr, "engine: the loader reads the model file at %.2f GB/s with %u threads, the fastest of 4, 8 and 16\n",
               rate / 1e9, n);
  if (!cache.empty())
    if (FILE *f = std::fopen(cache.c_str(), "w")) {
      std::fprintf(f, "%u %.0f\n", n, rate);
      std::fclose(f);
    }
  return n;
}

// One card's copy engine reading pinned host memory: 4 copies of 256 MiB into a buffer on the card, after one to warm
// up, both freed before the load sizes anything.
double Model::measure_copy(uint32_t card) {
  constexpr size_t kBytes = 256ull << 20;
  void *host = rt_->alloc_host(kBytes);
  void *dev = rt_->alloc_device(card, kBytes);
  std::memset(host, 1, kBytes);
  ze::List l(*rt_, card, ze::List::immediate, true);
  l.copy(dev, host, kBytes);
  l.synchronize();
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < 4; i++) l.copy(dev, host, kBytes);
  l.synchronize();
  const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  rt_->free(dev);
  rt_->free(host);
  const double rate = 4.0 * kBytes / s;
  std::fprintf(stderr, "engine: card %u's copy engine reads pinned host memory at %.1f GB/s\n", card, rate / 1e9);
  return rate;
}

// The rate the CPU's expert workers read the arena, the bound on its misses: one pass over up to 4 GiB of its pieces by
// every worker, 4 MiB a task.
double Model::measure_host_read() {
  constexpr uint64_t kTask = 4ull << 20, kMost = 4ull << 30;
  std::vector<const uint64_t *> tasks;
  for (const AnonPiece &a : anon_pieces_)
    for (uint64_t o = 0; o + kTask <= a.used && tasks.size() * kTask < kMost; o += kTask)
      tasks.push_back(reinterpret_cast<const uint64_t *>(a.at + o));
  if (tasks.empty()) return 0;
  std::atomic<uint64_t> sink{0};
  const auto t0 = std::chrono::steady_clock::now();
  pool_->run(tasks.size(), [&](uint64_t i) {
    uint64_t x = 0;
    for (uint64_t w = 0; w < kTask / 8; w++) x ^= tasks[i][w];
    sink.fetch_xor(x, std::memory_order_relaxed);
  });
  const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const double rate = (double)(tasks.size() * kTask) / s;
  std::fprintf(stderr, "engine: the CPU's %u workers read the arena at %.1f GB/s (%.2f GiB in %.3f s; %llx)\n",
               pool_->size(), rate / 1e9, tasks.size() * kTask / 1073741824.0, s, (unsigned long long)sink.load());
  return rate;
}

Model::~Model() {
  wait_commit();
  if (swap_bg_.joinable()) swap_bg_.join();
  if (move_bg_.joinable()) move_bg_.join();
  if (remap_bg_.joinable()) remap_bg_.join();
  for (const AnonPiece &a : anon_pieces_) munmap(a.map, a.map_bytes);
}

const GgufTensor &Model::src(const std::string &name) {
  if (auto it = staged_.find(name); it != staged_.end()) return it->second.t;
  const GgufTensor &t = gguf_.tensor(name);
  StagedTensor x{t, aligned_buffer(DirectReader::span(t.offset, t.bytes))};
  x.t.data = reader_->read(t.shard, t.offset, t.bytes, x.buf.get());
  return staged_.emplace(name, std::move(x)).first->second.t;
}

void Model::load_card(Card &card) {
  const uint32_t C = card.C, c = card.c;
  card.nkh = shape_.gdn_kh / C;
  card.nvh = shape_.gdn_vh / C;
  card.nch = 2 * card.nkh * shape_.gdn_d + card.nvh * shape_.gdn_d;
  card.nq = shape_.att_h / C;
  card.nkv = shape_.att_kv / C;
  card.ff = shape_.ff / C;
  card.vocab_n = card.last() ? shape_.vocab / C : 0;
  card.vocab0 = card.last() ? c * card.vocab_n : 0;
  const uint32_t kh0 = c * card.nkh, q0 = c * card.nq, kv0 = c * card.nkv, f0 = c * card.ff;
  const uint32_t S = opt_.slots;

  card.grids = upload<uint8_t>(card, codebooks().data(), QGRID_BYTES);
  auto raw = [&](const std::string &name) {
    const GgufTensor &t = src(name);
    if (t.type == QT_F16) {  // only blk.1.ple_conv1d: widened to f32 once
      std::vector<float> f(t.elements());
      ggml_get_type_traits(GGML_TYPE_F16)->to_float(t.data, f.data(), (int64_t)f.size());
      return upload<uint8_t>(card, f.data(), f.size() * 4);
    }
    return upload<uint8_t>(card, t.data, t.bytes);
  };
  auto need_f32 = [&](const GgufTensor &t) {
    if (t.type != QT_F32 && t.type != QT_F16)
      throw std::runtime_error(t.name + " is " + ggml_type_label(t.type) + "; the engine reads it as F32");
  };
  auto f32 = [&](const std::string &name) {
    need_f32(src(name));
    return reinterpret_cast<float *>(raw(name));
  };
  // A tensor the kernels take as BF16, as BF16 values from the type the file stores it in. A file may store one in
  // another type (blk.1.ple_key is Q2_0 in the Q2_0 file; Unsloth's UD-IQ4_XS has Q8_0 and F32 ones). F32 values are
  // rounded to BF16, exactly when their low 16 bits are zero (f32_inexact counts the others); a quantised type is
  // widened by ggml and rounded (a Q8_0 value can need 18 bits of significand, BF16 keeps 8).
  uint64_t f32_values = 0, f32_inexact = 0;
  auto bf16_values = [&](const GgufTensor &t) {
    std::vector<uint16_t> b(t.elements());
    if (t.type == QT_BF16) {
      std::memcpy(b.data(), t.data, t.bytes);
    } else if (t.type == QT_F32) {
      for (size_t i = 0; i < b.size(); i++) {
        uint32_t u;
        float f;
        std::memcpy(&u, t.data + 4 * i, 4);
        std::memcpy(&f, &u, 4);
        f32_inexact += (u & 0xffffu) != 0;
        b[i] = bf16_bits(f);
      }
      f32_values += b.size();
    } else {
      if (quant_block_bytes(t.type) == 0)
        throw std::runtime_error(t.name + " is " + ggml_type_label(t.type) + "; the engine cannot read it as BF16");
      std::vector<float> f(b.size());
      ggml_get_type_traits((ggml_type)t.type)->to_float(t.data, f.data(), (int64_t)f.size());
      for (size_t i = 0; i < f.size(); i++) b[i] = bf16_bits(f[i]);
    }
    return b;
  };
  auto up16 = [&](const std::vector<uint16_t> &v) { return upload<uint16_t>(card, v.data(), v.size() * 2); };
  auto bf16 = [&](const std::string &name) {
    const GgufTensor &t = src(name);
    if (t.type == QT_BF16) return reinterpret_cast<uint16_t *>(raw(name));
    return up16(bf16_values(t));
  };
  // Two tensors' BF16 values one after the other, in one upload.
  auto bf16_pair = [&](const std::string &a, const std::string &b) {
    std::vector<uint16_t> v = bf16_values(src(a)), w = bf16_values(src(b));
    v.insert(v.end(), w.begin(), w.end());
    return up16(v);
  };
  // The hyper-connections' up projections, rows reordered from stream-major (s * embd + i) to value-major
  // (i * 4 + s), so the 4 streams of a value sit in 4 neighbouring rows: the prompt path sums them inside its product
  // (gemm_hcmix), and the decode step's hc_mix reads them so.
  auto hc_up_rows = [&](const std::string &name) {
    const GgufTensor &t = src(name);
    const std::vector<uint16_t> w = bf16_values(t);
    const uint64_t K = t.shape[0];
    const uint32_t hc = shape_.hc, E = shape_.embd;
    std::vector<uint16_t> v(w.size());
    for (uint32_t st = 0; st < hc; st++)
      for (uint32_t i = 0; i < E; i++)
        std::memcpy(&v[((uint64_t)i * hc + st) * K], &w[((uint64_t)st * E + i) * K], K * 2);
    return up16(v);
  };
  auto gather_f32 = [&](const std::string &name, const Ranges &idx, uint32_t width) {
    const GgufTensor &t = src(name);
    if (t.type != QT_F32)
      throw std::runtime_error(t.name + " is " + ggml_type_label(t.type) + "; the engine reads it as F32");
    const float *src = reinterpret_cast<const float *>(t.data);
    std::vector<float> v;
    for (auto &r : idx)
      for (uint64_t i = r.first; i < r.first + r.second; i++)
        v.insert(v.end(), src + i * width, src + (i + 1) * width);
    return upload<float>(card, v.data(), v.size() * 4);
  };

  // The GDN heads of this card: key heads [kh0, kh0 + nkh), value heads kh + gdn_kh j, j-major.
  Ranges vh, qkv_rows, z_rows, out_cols;
  for (uint32_t j = 0; j < shape_.gdn_vh / shape_.gdn_kh; j++) vh.push_back({shape_.gdn_kh * j + kh0, card.nkh});
  qkv_rows.push_back({shape_.gdn_d * kh0, shape_.gdn_d * card.nkh});
  qkv_rows.push_back({shape_.gdn_kh * shape_.gdn_d + shape_.gdn_d * kh0, shape_.gdn_d * card.nkh});
  for (auto &r : vh)
    qkv_rows.push_back({2 * shape_.gdn_kh * shape_.gdn_d + shape_.gdn_d * r.first, shape_.gdn_d * r.second});
  for (auto &r : vh) z_rows.push_back({shape_.gdn_d * r.first, shape_.gdn_d * r.second});
  for (auto &r : vh) out_cols.push_back({shape_.gdn_d * r.first, shape_.gdn_d * r.second});

  uint32_t gi = 0, ai = 0;
  card.layers.resize(shape_.layers);
  for (uint32_t l = 0; l < shape_.layers; l++) {
    Layer &L = card.layers[l];
    L.attn = shape_.attn(l);
    L.idx = L.attn ? ai++ : gi++;
    if (!card.holds(l)) continue;
    const char *hn[2][4] = {{"hc_attn_norm.weight", "hc_attn_down.weight", "hc_attn_up.weight", "hc_attn_inject.weight"},
                            {"hc_ffn_norm.weight", "hc_ffn_down.weight", "hc_ffn_up.weight", "hc_ffn_inject.weight"}};
    for (int i = 0; i < 2; i++) {
      L.hc_norm[i] = f32(blk(l, hn[i][0]));
      // down's 320 rows, then inject's 4: one product for both in the prompt path
      L.hc_down[i] = bf16_pair(blk(l, hn[i][1]), blk(l, hn[i][3]));
      L.hc_inj[i] = L.hc_down[i] + (size_t)shape_.hc_lr * shape_.hc_dim();
      L.hc_up[i] = hc_up_rows(blk(l, hn[i][2]));
    }
    if (!L.attn) {
      L.qkv = mat(card, src(blk(l, "attn_qkv.weight")), qkv_rows);
      L.z = mat(card, src(blk(l, "attn_gate.weight")), z_rows);
      L.out = mat(card, src(blk(l, "ssm_out.weight")), {{0, shape_.embd}}, out_cols);
      {
        std::vector<uint16_t> v;
        for (const char *n : {"ssm_alpha.weight", "ssm_beta.weight"}) {
          const GgufTensor &t = src(blk(l, n));
          const std::vector<uint16_t> w = bf16_values(t);
          const uint64_t K = t.shape[0];
          for (auto &r : vh) v.insert(v.end(), w.begin() + r.first * K, w.begin() + (r.first + r.second) * K);
        }
        L.ab = up16(v);
      }
      std::vector<std::pair<uint64_t, uint64_t>> ch;  // conv channels follow qkv's rows
      for (auto &r : qkv_rows) ch.push_back(r);
      L.conv = gather_f32(blk(l, "ssm_conv1d.weight"), ch, shape_.gdn_conv);
      L.A = gather_f32(blk(l, "ssm_a"), vh, 1);
      L.dt = gather_f32(blk(l, "ssm_dt.bias"), vh, 1);
      L.ssm_norm = f32(blk(l, "ssm_norm.weight"));
      L.conv_stride = (uint64_t)(shape_.gdn_conv - 1) * card.nch;  // the conv's history: its kernel less one row
      L.S_stride = (uint64_t)card.nvh * shape_.gdn_d * shape_.gdn_d;
      L.conv_state = upload<float>(card, nullptr, S * L.conv_stride * 4);
      L.wu = upload<float>(card, nullptr, (size_t)STEP_MAX_ROWS * card.nch * 4);
      L.wgb = upload<float>(card, nullptr, (size_t)STEP_MAX_ROWS * 2 * card.nvh * 4);
      L.wm = upload<float>(card, nullptr, (size_t)STEP_MAX_ROWS * card.nch * 4);
      L.S = upload<float>(card, nullptr, S * L.S_stride * 4);
    } else {
      L.q = mat(card, src(blk(l, "attn_q.weight")), {{2 * shape_.att_key * q0, 2 * shape_.att_key * card.nq}});
      L.k = mat(card, src(blk(l, "attn_k.weight")), {{shape_.att_key * kv0, shape_.att_key * card.nkv}});
      L.v = mat(card, src(blk(l, "attn_v.weight")), {{shape_.att_key * kv0, shape_.att_key * card.nkv}});
      L.o = mat(card, src(blk(l, "attn_output.weight")), {{0, shape_.embd}},
                {{shape_.att_key * q0, shape_.att_key * card.nq}});
      L.qn = f32(blk(l, "attn_q_norm.weight"));
      L.kn = f32(blk(l, "attn_k_norm.weight"));
      L.iqn = f32(blk(l, "indexer.q_norm.weight"));
      L.ikn = f32(blk(l, "indexer.k_norm.weight"));
      L.idx_w = bf16_pair(blk(l, "indexer.q_proj.weight"), blk(l, "indexer.k_proj.weight"));
      // The pool of pages (layout.h); the indexer's keys of this card's pages only (split by position: DESIGN.md,
      // section 4).
      const uint64_t cells = (uint64_t)kv_pages_ * KV_PAGE_CELLS, own = (uint64_t)kv_pages_ / C;
      const uint64_t page_bytes = (uint64_t)KV_PAGE_CELLS * card.nkv * shape_.kv_head_bytes();
      if (kv_res_) {
        // Streamed (ADR-0008 item 3): kc and vc hold a ring of up to kv_res_ pages, backed as the ring grows where the
        // pool shares the cards' memory (kv_share.cpp), from a part that holds the claims of a step of STEP_MAX_RUN
        // rows at least (a wider step runs where the ring holds its claims: step_fits); the host copies, allocated
        // once, hold every page.
        uint32_t R0 = kv_res_;
        if (share_) {
          const uint32_t x = 4 * L.idx, floor = STEP_MAX_RUN * kvs_row_claims(shape_) + 1;
          L.kc = kv_region(card, x, page_bytes, 1, kv_res_, floor);
          L.vc = kv_region(card, x + 1, page_bytes, 1, kv_res_, floor);
          R0 = kv_pages_of(x, 0);
        } else {
          L.kc = upload<uint8_t>(card, nullptr, kv_res_ * page_bytes);
          L.vc = upload<uint8_t>(card, nullptr, kv_res_ * page_bytes);
        }
        ring_level_ = ring_level_ ? std::min(ring_level_, R0) : R0;
        const size_t h = ((size_t)card.c * shape_.attn_layers() + L.idx) * 2;
        if (kv_host_.size() < (size_t)page_classes_ * shape_.attn_layers() * 2)
          kv_host_.resize((size_t)page_classes_ * shape_.attn_layers() * 2, nullptr);
        if (!kv_host_[h]) {
          kv_host_[h] = static_cast<uint8_t *>(rt_->alloc_host(kv_pages_ * page_bytes));
          kv_host_[h + 1] = static_cast<uint8_t *>(rt_->alloc_host(kv_pages_ * page_bytes));
        }
        L.khost = kv_host_[h];
        L.vhost = kv_host_[h + 1];
        std::vector<uint32_t> none(std::max<size_t>(kv_pages_, kv_res_), KV_NO_PAGE), zero(none.size(), 0);
        L.where = upload<uint32_t>(card, none.data(), (size_t)kv_pages_ * 4);
        L.spage = upload<uint32_t>(card, none.data(), (size_t)kv_res_ * 4);
        L.ref = upload<uint32_t>(card, zero.data(), (size_t)kv_res_ * 4);
        L.mark = upload<uint32_t>(card, zero.data(), (size_t)kv_pages_ * 4);
        // kst: {hand, epoch, misses, 0, R}. The epoch starts at 1 so the first step's (2) takes a 0 stamp as free,
        // not as referenced last step (CLOCK's second chance), which would leave it no victim.
        std::array<uint32_t, 8> kst0{0, 1, 0, 0, R0, 0, 0, 0};
        L.kst = upload<uint32_t>(card, kst0.data(), 32);
        L.miss = upload<uint32_t>(card, nullptr, (size_t)2 * kvs_max_miss(shape_) * 4);
      }
      if (share_) {  // backed as pages come into use (kv_share.cpp)
        const uint32_t x = 4 * L.idx;
        if (!kv_res_) {
          L.kc = kv_region(card, x, page_bytes, 1);
          L.vc = kv_region(card, x + 1, page_bytes, 1);
        }
        L.raw = kv_region(card, x + 2, KV_PAGE_CELLS * shape_.idx_key_bytes(), C);
        L.pooled = reinterpret_cast<float *>(kv_region(card, x + 3, shape_.idx_d * 4, C));
      } else {
        if (!kv_res_) {
          L.kc = upload<uint8_t>(card, nullptr, cells * card.nkv * shape_.kv_head_bytes());
          L.vc = upload<uint8_t>(card, nullptr, cells * card.nkv * shape_.kv_head_bytes());
        }
        L.raw = upload<uint8_t>(card, nullptr, own * KV_PAGE_CELLS * shape_.idx_key_bytes());
        L.pooled = upload<float>(card, nullptr, own * shape_.idx_d * 4);
      }
    }
    L.router = bf16_pair(blk(l, "ffn_gate_inp.weight"), blk(l, "ffn_gate_inp_shexp.weight"));
    L.sh_gate = mat(card, src(blk(l, "ffn_gate_shexp.weight")), {{f0, card.ff}});
    L.sh_up = mat(card, src(blk(l, "ffn_up_shexp.weight")), {{f0, card.ff}});
    L.sh_down = mat(card, src(blk(l, "ffn_down_shexp.weight")), {{0, shape_.embd}}, {{f0, card.ff}});
    unstage();
  }

  if (card.last()) {
    card.out_norm = f32("output_hc_norm.weight");
    card.out_down = bf16("output_hc_down.weight");
    card.out_up = hc_up_rows("output_hc_up.weight");
    card.head = mat(card, src("output.weight"), {{card.vocab0, card.vocab_n}});
  }
  if (card.holds(1)) {
    card.ple_k = bf16("blk.1.ple_key.weight");
    card.ple_v = bf16("blk.1.ple_value.weight");
    card.ple_gk = f32("blk.1.ple_norm_key.weight");
    card.ple_gq = f32("blk.1.ple_norm_query.weight");
    card.ple_gc = f32("blk.1.ple_norm_conv.weight");
    card.ple_conv = f32("blk.1.ple_conv1d.weight");
  }
  if (card.dev == 0 && f32_values)
    std::fprintf(stderr, "engine: F32 tensors read as BF16: %llu of %llu values rounded\n",
                 (unsigned long long)f32_inexact, (unsigned long long)f32_values);
  {
    // Each slot's own run of pages while they fit in the pool; page 0 past it, until set_pages.
    std::vector<uint32_t> t((size_t)S * npp_);
    for (size_t i = 0; i < t.size(); i++) t[i] = i < kv_pages_ ? (uint32_t)i : 0;
    card.ptab = upload<uint32_t>(card, t.data(), t.size() * 4);
  }
  if (card.holds(1)) {
    card.ple_stride = (uint64_t)shape_.ple_hist() * shape_.hc_dim();
    card.ple_hist = upload<float>(card, nullptr, S * card.ple_stride * 4);
  }
  unstage();

  // The decode step's buffers, for STEP_MAX_ROWS rows.
  constexpr size_t W = STEP_MAX_ROWS;
  auto fbuf = [&](size_t n) { return upload<float>(card, nullptr, W * n * 4); };
  const size_t nbl = (opt_.max_ctx / shape_.idx_block + card.C - 1) / card.C;
  const size_t att_row = (size_t)card.nq * shape_.att_splits() * (shape_.att_key + 2);  // attn_split's parts
  float *turns = fbuf(std::max({nbl, att_row, (size_t)card.vocab_n}));
  card.R = fbuf(shape_.hc_dim());
  card.n = fbuf(shape_.hc_dim());
  card.plan = upload<StepPlan>(card, nullptr, sizeof(StepPlan));
  card.xb16 = upload<uint16_t>(card, nullptr, (size_t)STEP_MAX_ROWS * shape_.hc_dim() * 2);
  card.lrb16 = upload<uint16_t>(card, nullptr, (size_t)STEP_MAX_ROWS * shape_.hc_lr * 2);
  card.xbf16 = upload<uint16_t>(card, nullptr, (size_t)STEP_MAX_ROWS * shape_.embd * 2);
  card.ngb16 = upload<uint16_t>(card, nullptr, (size_t)STEP_MAX_ROWS * shape_.embd * 2);
  card.lr = fbuf(shape_.hc_lr + shape_.hc);  // the down product's 320 values, then its 4 inject rows
  card.a = fbuf(shape_.hc_dim());
  // the inject values are this + shape_.hc_lr (the down product writes both)
  card.inj[0] = fbuf(shape_.hc_lr + shape_.hc);
  card.inj[1] = fbuf(shape_.hc_lr + shape_.hc);
  card.x = fbuf(shape_.embd);
  card.m = fbuf(card.nch);
  card.z = fbuf(card.nvh * shape_.gdn_d);
  card.ab = fbuf(2 * card.nvh);
  card.gb = fbuf(2 * card.nvh);
  card.u = fbuf(card.nch);
  card.o = fbuf(std::max(card.nvh * shape_.gdn_d, card.nq * shape_.att_key));
  card.Q = fbuf(card.nq * 2 * shape_.att_key);
  card.Kt = fbuf(card.nkv * shape_.att_key);
  card.Vt = fbuf(card.nkv * shape_.att_key);
  card.idxq = fbuf(shape_.idx_h * shape_.idx_d + shape_.idx_d);
  card.scores = turns;
  card.bscores = fbuf(shape_.idx_blocks() + 1);
  card.att = turns;
  card.blocks = upload<uint32_t>(card, nullptr, W * (shape_.idx_blocks() + 1) * 4);
  card.cells = upload<uint32_t>(card, nullptr, W * shape_.idx_cells() * 4);
  card.ncells = upload<uint32_t>(card, nullptr, W * 4);
  card.rl = fbuf(std::max(shape_.experts, mtp_shape_ ? mtp_shape_->experts : 0u) + 1);  // the main layers' routers and the draft layer's
  card.w = fbuf(shape_.used);
  card.ids = upload<int32_t>(card, nullptr, W * shape_.used * 4);
  card.merged = fbuf(2 * (shape_.idx_blocks() + 1));
  card.icand = upload<uint32_t>(card, nullptr, W * shape_.idx_cand() * 4);
  card.slots = upload<int32_t>(card, nullptr, W * shape_.used * 4);
  card.nmiss = upload<uint32_t>(card, nullptr, shape_.layers * W * 4);
  card.groups = reinterpret_cast<MoeGroup *>(upload<uint8_t>(card, nullptr, W * shape_.used * sizeof(MoeGroup)));
  card.ngroups = upload<uint32_t>(card, nullptr, 4);
  card.h = fbuf((size_t)shape_.used * card.ff);
  card.y = fbuf((size_t)shape_.used * shape_.embd);
  card.shg = fbuf(card.ff);
  card.shu = fbuf(card.ff);
  card.shh = fbuf(card.ff);
  card.s = fbuf(shape_.embd);
  card.pk = fbuf(shape_.hc_dim());
  card.pv = fbuf(shape_.embd);
  card.gates = fbuf(shape_.hc);
  card.N = fbuf(shape_.hc_dim());
  card.logits = turns;
  card.xa8 = upload<uint8_t>(card, nullptr, W * a8_bytes(shape_.embd));
  card.oa8 = upload<uint8_t>(card, nullptr, W * a8_bytes(std::max(card.nvh * shape_.gdn_d, card.nq * shape_.att_key)));
  card.ha8 = upload<uint8_t>(card, nullptr, W * shape_.used * a8_bytes(card.ff));
  card.sha8 = upload<uint8_t>(card, nullptr, W * a8_bytes(card.ff));
  card.yo = fbuf(shape_.embd);
  if (card.C > 1 && card.p2p) card.xp = upload<float>(card, nullptr, (size_t)2 * card.C * STEP_MAX_ROWS * shape_.embd * 4);
}

// Which experts each group's cards cache, and the arena of the others for the CPU. Each card in group g holds 1 / g.w
// of every cached expert in [g.l0, g.l1).
void Model::load_experts(bool first) {
  // Bytes per slot and staging bytes per layer (following the group that holds the layer).
  std::vector<uint64_t> slot_bytes(shape_.layers), stg_bytes(shape_.layers);
  for (uint32_t l = 0; l < shape_.layers; l++) {
    const GgufTensor &gt = gguf_.tensor(blk(l, "ffn_gate_exps.weight")),
                     &dt = gguf_.tensor(blk(l, "ffn_down_exps.weight"));
    const uint32_t g = layer_group_[l], W = group_width(g);
    const Card &c0 = group_card(g, 0);
    const uint64_t gb = runs_bytes(gt.type, (uint64_t)c0.ff * (shape_.embd / quant_block_values(gt.type)));
    const uint64_t db = runs_bytes(dt.type, (uint64_t)shape_.embd * (c0.ff / quant_block_values(dt.type)));
    for (uint32_t r = 0; r < W; r++) {
      Layer &L = group_card(g, r).layers[l];
      L.gu_type = gt.type;
      L.down_type = dt.type;
      L.up_off = align256(gb);
      L.down_off = L.up_off + align256(gb);
      L.slot_bytes = L.down_off + align256(db);
    }
    slot_bytes[l] = c0.layers[l].slot_bytes;
    const uint64_t gh = align256((uint64_t)c0.ff * gt.row_bytes());
    stg_bytes[l] = 2 * gh + align256(dt.bytes / shape_.experts / W);
  }
  const uint32_t ng = ngroups();
  auto staging = [&](uint32_t g, uint64_t n) {
    if (tmax_ == 0) return (uint64_t)0;
    uint64_t mx = 0;
    for (uint32_t l = groups_[g].l0; l < groups_[g].l1; l++) mx = std::max(mx, (shape_.experts - n) * stg_bytes[l]);
    return 2 * mx;
  };
  std::vector<uint64_t> budget(ng, UINT64_MAX);
  for (auto &card : cards_) {
    const uint64_t total = rt_->cards()[card->dev].memory;
    const uint64_t maps = 2 * (uint64_t)(card->l1 - card->l0) * shape_.experts * 4;
    const uint64_t used = rt_->device_bytes(card->dev) + maps;
    const uint64_t free = total > used + opt_.reserve_bytes ? total - used - opt_.reserve_bytes : 0;
    info_.expert_budget[card->dev] = free;
    budget[card->g] = std::min(budget[card->g], free);
  }
  std::vector<uint64_t> profile;
  std::vector<uint32_t> count(shape_.layers, 0);
  if (share_) {
    // After a sleep, each layer's cached experts in slots 0 .. count - 1, in their order before it.
    for (uint32_t l = 0; !first && l < shape_.layers; l++) {
      HostLayer &hl = *host_layers_[l];
      std::vector<std::pair<int32_t, uint32_t>> by;
      for (uint32_t e = 0; e < shape_.experts; e++)
        if (hl.slot_of[e] >= 0) by.push_back({hl.slot_of[e], e});
      std::sort(by.begin(), by.end());
      for (uint32_t i = 0; i < by.size(); i++) hl.slot_of[by[i].second] = (int32_t)i;
      count[l] = (uint32_t)by.size();
    }
    share_cards(first, budget, stg_bytes, count);
    if (first && !opt_.routing_profile->empty())
      profile = read_routing_profile(*opt_.routing_profile, shape_.layers, shape_.experts);
  } else {
    if (first) group_floor_.assign(ng, 0);
    for (uint32_t g = 0; g < ng; g++) {
      uint64_t per_set = 0;
      for (uint32_t l = groups_[g].l0; l < groups_[g].l1; l++) per_set += slot_bytes[l];
      uint64_t n = group_floor_[g];
      if (first) {
        n = std::min<uint64_t>(shape_.experts, budget[g] / per_set);
        while (n > 0 && n * per_set + staging(g, n) > budget[g]) n--;
        if (opt_.experts_per_layer >= 0) n = std::min<uint64_t>(n, (uint64_t)opt_.experts_per_layer);
        group_floor_[g] = (uint32_t)n;
      } else if (n * per_set + staging(g, n) > budget[g]) {
        throw std::runtime_error("the cards no longer have room for the experts they cached before the sleep");
      }
      for (uint32_t l = groups_[g].l0; l < groups_[g].l1; l++) count[l] = (uint32_t)n;
    }
    nslots_cached_ = *std::min_element(group_floor_.begin(), group_floor_.end());
    if (first && !opt_.routing_profile->empty())
      profile = read_routing_profile(*opt_.routing_profile, shape_.layers, shape_.experts);
  }

  struct Batch {
    uint32_t l, first, count;
  };
  std::vector<std::vector<uint32_t>> order(shape_.layers);
  std::vector<Batch> batches;
  constexpr uint32_t kBatch = 64;
  uint64_t per_expert = 0;
  constexpr uint64_t A = DirectReader::kAlign;
  auto cap = [](uint64_t bytes) { return (bytes + A - 1) / A * A + A; };
  for (uint32_t l = 0; l < shape_.layers; l++) {
    if (first)
      host_layers_.push_back(
          host_layer(l, count[l], profile, stg_bytes[l], share_ ? shape_.experts - cache_slots(l, 0) : 0));
    const HostLayer &hl = *host_layers_[l];
    std::vector<uint32_t> &o = order[l];
    o.resize(count[l]);
    for (uint32_t e = 0; e < shape_.experts; e++)
      if (hl.slot_of[e] >= 0) o[hl.slot_of[e]] = e;
    if (first)
      for (uint32_t e = 0; e < shape_.experts; e++)
        if (hl.slot_of[e] < 0) o.push_back(e);
    for (uint32_t i = 0; i < o.size(); i += kBatch)
      batches.push_back({l, i, std::min<uint32_t>(kBatch, (uint32_t)o.size() - i)});
    per_expert = std::max(per_expert, 2 * cap(hl.gate_bytes) + cap(hl.down_bytes));
    const uint32_t g = layer_group_[l];
    for (uint32_t r = 0; r < group_width(g); r++) {
      Card &card = group_card(g, r);
      Layer &L = card.layers[l];
      L.slot_map = upload<int32_t>(card, hl.slot_of.data(), shape_.experts * 4);
      if (count[l] && !share_) L.cache = upload<uint8_t>(card, nullptr, count[l] * L.slot_bytes);
    }
  }
  struct Staged {
    AlignedBuffer buf;
    std::vector<ExpertWeights> at;
  };
  Staged st[2];
  for (Staged &x : st) x.buf = aligned_buffer(kBatch * per_expert);
  uint64_t slot_max = 0;
  for (uint32_t l = 0; l < shape_.layers; l++) slot_max = std::max(slot_max, slot_bytes[l]);
  std::vector<std::vector<uint8_t>> runs(page_classes_, std::vector<uint8_t>(kBatch * slot_max));
  auto read = [&](Staged &x, const Batch &B) {
    const GgufTensor *t[3] = {&gguf_.tensor(blk(B.l, "ffn_gate_exps.weight")),
                              &gguf_.tensor(blk(B.l, "ffn_up_exps.weight")),
                              &gguf_.tensor(blk(B.l, "ffn_down_exps.weight"))};
    const HostLayer &hl = *host_layers_[B.l];
    const uint64_t size[3] = {hl.gate_bytes, hl.gate_bytes, hl.down_bytes};
    const uint64_t off[3] = {0, cap(hl.gate_bytes), 2 * cap(hl.gate_bytes)};
    x.at.assign(B.count, {});
    reader_->pool().run(3 * B.count, [&](uint64_t j) {
      const uint32_t i = (uint32_t)(j / 3), w = (uint32_t)(j % 3), e = order[B.l][B.first + i];
      const uint8_t *p = reader_->read_one(t[w]->shard, t[w]->offset + e * size[w], size[w],
                                           x.buf.get() + i * per_expert + off[w]);
      (w == 0 ? x.at[i].gate : w == 1 ? x.at[i].up : x.at[i].down) = p;
    });
  };
  auto place = [&](const Staged &x, const Batch &B) {
    HostLayer &hl = *host_layers_[B.l];
    const uint32_t g = layer_group_[B.l], W = group_width(g);
    const uint32_t cached = B.first < count[B.l] ? std::min<uint32_t>(B.count, count[B.l] - B.first) : 0;
    const uint32_t gt = hl.shape.gate_type, dt = hl.shape.down_type, dqk = quant_block_values(dt);
    const uint64_t gbpr = shape_.embd / quant_block_values(gt), grb = hl.gate_row_bytes;
    const uint64_t drb = hl.down_bytes / shape_.embd;
    pool_->run((uint64_t)cached * W + (B.count - cached), [&](uint64_t j) {
      if (j >= (uint64_t)cached * W) {
        const uint32_t i = cached + (uint32_t)(j - (uint64_t)cached * W), e = order[B.l][B.first + i];
        uint8_t *p = hl.arena[e];
        std::memcpy(p, x.at[i].gate, hl.gate_bytes);
        std::memcpy(p + hl.gate_bytes, x.at[i].up, hl.gate_bytes);
        write_down(p + 2 * hl.gate_bytes, x.at[i].down, shape_.embd, drb, hl.down_parts);
        return;
      }
      const uint32_t r = (uint32_t)(j / cached), i = (uint32_t)(j % cached);
      const Card &card = group_card(g, r);
      const Layer &L = card.layers[B.l];
      const uint32_t f0 = card.c * card.ff;
      uint8_t *slot = runs[r].data() + i * L.slot_bytes;
      to_runs(gt, {{x.at[i].gate, grb, f0, card.ff, 0, gbpr}}, slot);
      to_runs(gt, {{x.at[i].up, grb, f0, card.ff, 0, gbpr}}, slot + L.up_off);
      to_runs(dt, {{x.at[i].down, drb, 0, shape_.embd, f0 / dqk, card.ff / dqk}}, slot + L.down_off);
    });
    if (!cached) return;
    for (uint32_t r = 0; r < W; r++) {
      Card &card = group_card(g, r);
      const Layer &L = card.layers[B.l];
      card.up->copy(L.cache + (uint64_t)B.first * L.slot_bytes, runs[r].data(), (uint64_t)cached * L.slot_bytes);
    }
    for (uint32_t r = 0; r < W; r++) group_card(g, r).up->synchronize();
  };
  std::thread reading;
  std::exception_ptr failed;
  try {
    if (!batches.empty()) read(st[0], batches[0]);
    for (size_t b = 0; b < batches.size(); b++) {
      if (b + 1 < batches.size())
        reading = std::thread([&, b] {
          try {
            read(st[(b + 1) % 2], batches[b + 1]);
          } catch (...) {
            failed = std::current_exception();
          }
        });
      place(st[b % 2], batches[b]);
      if (reading.joinable()) reading.join();
      if (failed) std::rethrow_exception(failed);
    }
  } catch (...) {
    if (reading.joinable()) reading.join();
    throw;
  }
}

// Layer l's host side: which n experts the cards cache, and the others' arena pieces.
std::unique_ptr<Model::HostLayer> Model::host_layer(uint32_t l, uint64_t n, const std::vector<uint64_t> &profile,
                                                    uint64_t stg_bytes, uint32_t positions) {
  auto hl = std::make_unique<HostLayer>();
  const GgufTensor &g = gguf_.tensor(blk(l, "ffn_gate_exps.weight")), &d = gguf_.tensor(blk(l, "ffn_down_exps.weight"));
  hl->shape = {g.type, d.type, shape_.embd, shape_.ff};
  hl->slot_of.assign(shape_.experts, -1);
  hl->stage_of.assign(shape_.experts, -1);
  // The n experts the profile routes to most (ties to the lower id), or the first n without one.
  {
    std::vector<uint32_t> order(shape_.experts);
    for (uint32_t e = 0; e < shape_.experts; e++) order[e] = e;
    if (!profile.empty())
      std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return profile[l * shape_.experts + a] > profile[l * shape_.experts + b];
      });
    std::sort(order.begin(), order.begin() + n);  // slots in id order
    for (uint32_t i = 0; i < n; i++) hl->slot_of[order[i]] = (int32_t)i;
  }
  const uint64_t eg = g.bytes / shape_.experts, ed = d.bytes / shape_.experts;  // one expert's matrix
  hl->gate_bytes = eg;
  hl->down_bytes = ed;
  hl->gate_row_bytes = g.row_bytes();
  hl->down_parts = group_width(layer_group_[l]);
  hl->stg_up_off = align256((uint64_t)home(l).ff * g.row_bytes());
  hl->stg_down_off = 2 * hl->stg_up_off;
  hl->stg_bytes = stg_bytes;
  hl->weights.resize(shape_.experts);
  hl->arena.assign(shape_.experts, nullptr);
  for (uint32_t e = 0; e < shape_.experts; e++) {
    if (hl->slot_of[e] >= 0) continue;
    auto *p = arena_piece(align256(2 * eg + ed));  // filled by load_experts' pipeline
    hl->arena[e] = p;
    hl->weights[e] = {p, p + eg, p + 2 * eg, hl->down_parts};
    hl->stage_of[e] = (int32_t)hl->uncached.size();
    hl->uncached.push_back(e);
    hl->pieces.push_back(p);
    info_.arena_bytes += 2 * eg + ed;
  }
  // With sharing, a piece for every expert the cache may leave out, after the others (kv_share.cpp).
  while (hl->pieces.size() < positions) {
    hl->pieces.push_back(arena_piece(align256(2 * eg + ed)));
    info_.arena_bytes += 2 * eg + ed;
  }
  return hl;
}

// y[t] = m x[t] for the *ntok tokens of a8 activations (read when the list runs, at most W), rows of m.rows apart.
void Model::matvec(ze::List &list, Card &card, const Mat &m, const uint8_t *act, float *y, uint32_t W,
                   const uint32_t *ntok, ze_event_handle_t signal) {
  uint32_t lanes = lanes_for(m.type, m.K);
  uint32_t stride = (uint32_t)a8_bytes(m.K);
  if (opt_.trace)
    list.label(std::string("matvec ") + ggml_type_label(m.type) + " " + std::to_string(m.rows) + "x" + std::to_string(m.K));
  if (m.rows <= kMvKsRows && lanes == 8) {
    // Few rows: K split over 4 sub-groups of 8 lanes per row (matvec_ks), so that the card has enough of them.
    const uint32_t ks = 4;
    if (alchemist_pref_on()) {
      list.launch(kernel(card.dev, alchemist::mv_maxt1_module(mv_module(m.type, 8, W), m.type, 8, W), "matvec_ks"),
                  {m.p, m.rows, m.bpr, act, m.K, stride, ntok, y, m.rows, card.grids, ks}, (m.rows + 1) / 2, 1, 1,
                  16 * ks, 1, 1, signal);
    } else {
      list.launch(kernel(card.dev, mv_module(m.type, 8, W), "matvec_ks"),
                  {m.p, m.rows, m.bpr, act, m.K, stride, ntok, y, m.rows, card.grids, ks}, (m.rows + 1) / 2, 1, 1,
                  16 * ks, 1, 1, signal);
    }
    return;
  }
  if (alchemist_pref_on()) {
    auto k = kernel(card.dev, alchemist::mv_maxt1_module(mv_module(m.type, lanes, W), m.type, lanes, W), "matvec");
    uint32_t rows_per_wg = 4 * (16 / lanes);
    list.launch(k, {m.p, m.rows, m.bpr, act, m.K, stride, ntok, y, m.rows, card.grids},
                (m.rows + rows_per_wg - 1) / rows_per_wg, 1, 1, 64, 1, 1, signal);
  } else {
    auto k = kernel(card.dev, mv_module(m.type, lanes, W), "matvec");
    uint32_t rows_per_wg = 4 * (16 / lanes);
    list.launch(k, {m.p, m.rows, m.bpr, act, m.K, stride, ntok, y, m.rows, card.grids},
                (m.rows + rows_per_wg - 1) / rows_per_wg, 1, 1, 64, 1, 1, signal);
  }
}

// The decode step for up to W rows, recorded once per card and width (kStepWidths): the kernels read the step plan
// in host memory, so a list serves any step of up to W rows, and the kernels skip the rows past the plan's. A list may
// omit the KV claim if its pages are already claimed, and the head if another prompt window follows.
void Model::record(Card &card, uint32_t W, bool kvs, bool head) {
  const uint32_t key = step_list_key(W, kvs, head);
  size_t gmiss_count = 0;
  for (uint32_t l : miss_layers_)
    if (card.holds(l)) gmiss_count++;
  const bool host_events = !host_poll_ && gmiss_count > 0;
  // Not in order: the launches between L.together(true) and L.together(false) read the same inputs and write their
  // own outputs, so they may run side by side; each other command waits for those before it.
  std::unique_ptr<ze::List> list;
  const bool split_single = host_events && alchemist_pref_default_on();
  if (host_events) {
    if (!card.step_queue) card.step_queue = std::make_unique<ze::Queue>(*rt_, card.dev, false, false);
    list = std::make_unique<ze::List>(*rt_, *card.step_queue);
    if (split_single) card.split_events[key] = std::make_unique<ze::EventPool>(*rt_, (uint32_t)gmiss_count + 1);
  } else {
    list = std::make_unique<ze::List>(*rt_, card.dev, ze::List::regular, false, false);
  }
  ze::List &L = *list;
  const uint32_t c = card.c, C = card.C, dev = card.dev;
  auto common = [&](const char *name) { return kernel(dev, rows_module("common", W), name); };
  auto q4 = [&](const char *name) { return kernel(dev, rows_module(layer_module_, W), name); };
  const float one = 1.0f, quarter = 1.0f / (float)shape_.hc;  // the hyper-connections' 1 / hc (4 streams: a quarter)
  const uint32_t zero = 0, mode_silu = 1;
  // The kernels read the plan from the card's copy: a word in host memory makes each launch slower
  // (docs/measurements/MEASUREMENTS.md#2026-10-16-bf16-products-occupancy).
  const StepPlan *plan = card.plan;
  const uint32_t *nrows = &plan->nrows;

  if (opt_.trace) {
    card.trace[key] = static_cast<uint64_t *>(rt_->alloc_host(8192 * 8));
    L.trace(card.trace[key], 8192);
  }
  L.copy(card.plan, plan_, sizeof(StepPlan));
  // The BF16 products, on the XMX units with bf16 activations (xb: STEP_MAX_ROWS rows of K), as the reference rounds a
  // BF16 product's activation (docs/spec/MODEL_LAYER.md, section 6) and the prompt path's gemm_bf16 takes it. K split
  // in 4, or in 16 for a few rows.
  uint16_t *no_yb = nullptr;
  auto bf16mv = [&](const uint16_t *W_, uint32_t rows, uint32_t K, const uint16_t *xb, float *y) {
    const uint32_t ks = rows < 128 ? 16 : 4;
    if (opt_.trace) L.label("mv_xmx_bf16 " + std::to_string(rows) + "x" + std::to_string(K));
    if (alchemist_pref_on()) {
      alchemist::launch_bf16_hpg(L, [&](const char *name) { return kernel(dev, alchemist::bf16_hpg_module(W), name); }, W_, rows,
                                 K, xb, nrows, y, rows, zero, one, rows, no_yb);
    } else {
      L.launch(common("mv_xmx_bf16"), {W_, rows, K, K, xb, nrows, y, rows, zero, one, rows, ks, no_yb},
               (rows + 15) / 16, 1, 1, 16 * ks);
    }
  };
  auto quant = [&](const float *x, uint32_t K, uint32_t ntok, uint8_t *out) {
    uint32_t units = K / 32 * ntok;
    L.launch(common("quantize_a8"), {x, K, K, ntok, out}, (units + 3) / 4, 1, 1, 64);
  };
  // The hyper-connection mix of block i (0: mixer, 1: MoE) into card.x and its a8 card.xa8. down's 320 rows and
  // inject's 4 follow each other in memory: one product (matvec_bf16_ks, a work-group per row) writes lr then the
  // inject values into lri.
  // normed: the exchange before it did the norm (hc_combine_norm).
  auto hc_mix = [&](const float *norm, const uint16_t *down, const uint16_t *up, float *lri, bool normed) {
    const uint32_t post = shape_.hc_lr, lw = shape_.hc_lr + shape_.hc;
    if (!normed) L.launch(q4("rms_norm"), {card.R, norm, plan, card.n, card.xb16}, shape_.hc, W, 1, 256);
    // On the XMX units, with bf16 activations as the reference's BF16 products take them: the norm wrote xb16, and
    // the down product writes lr as bf16 for the up product. K split in 8, faster than 16 for 1-8 rows
    // (docs/measurements/MEASUREMENTS.md#2026-10-15-hc-down-split).
    if (opt_.trace) L.label("mv_xmx_bf16 down");
    if (alchemist_pref_on()) {
      alchemist::launch_bf16_hpg(L, [&](const char *name) { return kernel(dev, alchemist::bf16_hpg_module(W), name); }, down, lw,
                                 shape_.hc_dim(), card.xb16, nrows, lri, lw, mode_silu, quarter, post, card.lrb16);
    } else {
      L.launch(common("mv_xmx_bf16"), {down, lw, shape_.hc_dim(), shape_.hc_dim(), card.xb16, nrows, lri, lw, mode_silu,
                                       quarter, post, 8u, card.lrb16}, (lw + 15) / 16, 1, 1, 16 * 8);
    }
    if (alchemist_pref_on()) {
      alchemist::launch_hc_up_mix_hpg(L, [&](const char *name) { return kernel(dev, "qwen4exp_hc_up_hpg", name); }, up,
                                      card.lrb16, card.n, plan, card.x, card.xa8, card.xbf16, shape_.hc_dim());
    } else {
      L.launch(q4("hc_up_mix_xmx"), {up, card.lrb16, card.n, plan, card.x, card.xa8, card.xbf16},
               shape_.hc_dim() / 128, 1, 1, 128);
    }
  };
  // next_norm: the norm of the block that follows, done with the combine, or null.
  auto exchange = [&](float *partials, uint32_t layer, uint32_t base, const float *inj, const float *next_norm) {
    if (C > 1) L.wait({(*events_)[ev(layer, base + (1 - c))]});
    const uint32_t lw = shape_.hc_lr + shape_.hc;
    const uint32_t rows_apart = STEP_MAX_ROWS;  // each card's block in ex1_ and ex2_ holds STEP_MAX_ROWS rows
    if (next_norm) {
      if (alchemist_pref_on()) {
        L.launch(kernel(dev, "qwen4exp_hc_split", "hc_combine_pair"), {partials, C, rows_apart, inj, lw, plan, card.R},
                 shape_.embd / 64, W, 1, 64);
        L.launch(kernel(dev, "qwen4exp_hc_split", "hc_norm_next"), {card.R, next_norm, plan, card.n, card.xb16},
                 shape_.hc, W, 1, 256);
      } else {
        L.launch(q4("hc_combine_norm"), {partials, C, rows_apart, inj, lw, next_norm, plan, card.R, card.n, card.xb16},
                 shape_.hc, W, 1, 256);
      }
    } else {
      L.launch(q4("hc_combine"), {partials, C, rows_apart, inj, lw, plan, card.R}, shape_.embd / 64, W, 1, 64);
    }
  };
  const size_t ex_layer = (size_t)page_classes_ * STEP_MAX_ROWS * shape_.embd;  // floats per layer in ex1_ and ex2_
  const bool peer = C > 1 && card.p2p && W > 1;
  auto xp_block = [&](const Card &to, uint32_t k) { return to.xp + ((size_t)k * C + c) * STEP_MAX_ROWS * shape_.embd; };
  auto send_peer = [&](uint32_t k, uint32_t layer, uint32_t base) {
    L.copy(xp_block(group_card(card.g, 1 - c), k), xp_block(card, k), (size_t)W * shape_.embd * 4,
           (*events_)[ev(layer, base + c)]);
  };
  auto direct_handoff = [&](uint32_t g) {
    const uint32_t ng = g + 1, sw = group_width(g), dw = group_width(ng);
    for (uint32_t r = 0; r < dw; r++) {
      const uint32_t src_dev = groups_[g].devs[r < sw ? r : 0];
      if (!peer_access(src_dev, groups_[ng].devs[r])) return false;
    }
    return true;
  };
  auto out_product = [&](const Mat &m, float *p1, uint32_t layer) {
    if (W == 1) {
      matvec(L, card, m, card.oa8, p1, W, nrows, (*events_)[ev(layer, c)]);
      return;
    }
    if (peer) {
      matvec(L, card, m, card.oa8, xp_block(card, 0), W, nrows);
      send_peer(0, layer, 0);
      return;
    }
    matvec(L, card, m, card.oa8, card.yo, W, nrows);
    L.copy(p1, card.yo, (size_t)W * shape_.embd * 4, (*events_)[ev(layer, c)]);
  };

  if (card.first()) {
    L.launch(q4("hc_init"), {embed_, plan, card.R}, shape_.hc_dim() / 64, W, 1, 64);
  } else {
    const uint32_t prev_g = card.g - 1;
    if (direct_handoff(prev_g)) {
      L.wait({(*events_)[handoff_ev(dev)]});
    } else {
      // Handoff events belong to the receiving group; a host copy is shared by all its cards.
      L.wait({(*events_)[handoff_ev(groups_[card.g].devs[0])]});
      L.copy(card.R, handoff_host_ + (size_t)prev_g * STEP_MAX_ROWS * shape_.hc_dim(),
             (size_t)W * shape_.hc_dim() * 4);
    }
  }
  if (df_on_ && card.last() && ngroups() > 1) {
    std::vector<ze_event_handle_t> taps;
    for (uint32_t k = 0; k < DF_LAYERS; k++)
      if (dfc_.targets[k] < card.l0) taps.push_back((*events_)[df_tap_ev(k)]);
    if (!taps.empty()) {
      for (ze_event_handle_t e : taps) L.wait({e});
      L.copy(card.df->feat, df_feat_host_, (size_t)W * DF_FEAT * 2);
    }
  }
  bool normed = false;  // the layer's first norm done by the exchange before it
  size_t mi = 0;
  while (mi < miss_layers_.size() && miss_layers_[mi] < card.l0) mi++;
  size_t part = 0;
  for (uint32_t l = card.l0; l < card.l1; l++) {
    Layer &Ly = card.layers[l];
    if (l == 1) {  // the PLE module (MODEL_IO.md, 1.3), after the host has read the rows (ADR-0015)
      L.wait({(*events_)[ngram_ev()]});
      L.launch(common("to_bf16_rows"), {ngram_u_, shape_.embd, shape_.embd, nrows, card.ngb16}, shape_.embd / 64, W,
               1, 64);
      bf16mv(card.ple_k, shape_.hc_dim(), shape_.embd, card.ngb16, card.pk);
      bf16mv(card.ple_v, shape_.embd, shape_.embd, card.ngb16, card.pv);
      L.launch(q4("ple_gate"), {card.pk, card.R, card.ple_gk, card.ple_gq, plan, card.gates}, shape_.hc, W, 1, 256);
      L.launch(q4("ple_norm"), {card.pv, card.gates, card.ple_gc, plan, card.N}, shape_.hc, W, 1, 256);
      L.launch(q4("ple_conv"), {card.N, card.pv, card.gates, card.ple_conv, card.ple_hist, card.ple_stride, plan, card.R},
               shape_.hc_dim() / 64, 1, 1, 64);
    }
    hc_mix(Ly.hc_norm[0], Ly.hc_down[0], Ly.hc_up[0], card.inj[0], normed);
    float *p1 = ex1_ + l * ex_layer + (size_t)c * STEP_MAX_ROWS * shape_.embd;
    if (!Ly.attn) {
      L.together(true);
      matvec(L, card, Ly.qkv, card.xa8, card.m, W, nrows);
      matvec(L, card, Ly.z, card.xa8, card.z, W, nrows);
      bf16mv(Ly.ab, 2 * card.nvh, shape_.embd, card.xbf16, card.ab);
      L.together(false);
      // u, the gates and m stay in the layer's own buffers, for a window's commit.
      L.launch(q4("gdn_conv"), {card.m, Ly.conv, Ly.conv_state, Ly.conv_stride, card.nch, 2 * card.nkh, plan, Ly.wu,
                                Ly.wm}, card.nch / shape_.gdn_d, 1, 1, shape_.gdn_d);
      L.launch(q4("gdn_recur"), {Ly.wu, card.nch, card.ab, Ly.A, Ly.dt, Ly.wgb, card.z, Ly.S, Ly.S_stride, Ly.ssm_norm,
                                 card.nkh, card.nvh, plan, card.o, card.oa8}, card.nvh, W, 1,
               4 * shape_.gdn_d);
      out_product(Ly.out, p1, l);
    } else {
      L.together(true);
      matvec(L, card, Ly.q, card.xa8, card.Q, W, nrows);
      matvec(L, card, Ly.k, card.xa8, card.Kt, W, nrows);
      matvec(L, card, Ly.v, card.xa8, card.Vt, W, nrows);
      bf16mv(Ly.idx_w, shape_.idx_h * shape_.idx_d + shape_.idx_d, shape_.embd, card.xbf16, card.idxq);
      L.together(false);
      L.together(true);
      L.launch(q4("attn_prep"), {card.Q, card.Kt, card.Vt, Ly.qn, Ly.kn, card.nq, card.nkv, Ly.kc, Ly.vc, card.ptab,
                                 npp_, plan, rope_, Ly.khost, Ly.vhost, Ly.where, yarn_fs_, yarn_low_, yarn_high_},
               card.nq + card.nkv, W, 1, shape_.att_key);
      // The indexer, split by position: each card scores its own blocks and sends its best; both merge the same.
      L.launch(q4("idx_prep"),
               {card.idxq, Ly.iqn, Ly.raw, card.ptab, npp_, plan, rope_, c, C, yarn_fs_, yarn_low_, yarn_high_},
               shape_.idx_h + 1, W, 1, shape_.idx_d);
      L.together(false);
      L.launch(q4("idx_pool"),
               {Ly.raw, card.ptab, npp_, Ly.ikn, Ly.pooled, plan, rope_, c, C, yarn_fs_, yarn_low_, yarn_high_}, W, 1, 1,
               shape_.idx_d);
      uint32_t nbl = (opt_.max_ctx / shape_.idx_block + C - 1) / C;
      L.launch(q4("idx_score"), {card.idxq, Ly.pooled, card.ptab, npp_, nbl, plan, card.scores, c, C},
               (nbl + 63) / 64, W, 1, 64);
      // This card's list goes to its own memory, then in one copy to host memory: faster than the kernel writing
      // host memory a pair at a time.
      uint32_t *cand = icand_ + (size_t)Ly.idx * page_classes_ * STEP_MAX_ROWS * shape_.idx_cand();
      L.launch(q4("idx_cand"), {card.scores, nbl, plan, card.blocks, card.bscores, card.icand, c, C}, W, 1, 1, 1024);
      L.copy(cand + (size_t)c * STEP_MAX_ROWS * shape_.idx_cand(), card.icand, (size_t)W * shape_.idx_cand() * 4,
             (*events_)[idx_ev(Ly.idx, c)]);
      if (C > 1) L.wait({(*events_)[idx_ev(Ly.idx, 1 - c)]});
      const uint32_t rows_apart_c = STEP_MAX_ROWS;
      L.launch(q4("idx_merge"), {cand, C, rows_apart_c, plan, card.merged, card.blocks, card.bscores, card.cells,
                                 card.ncells}, W, 1, 1, 1024);
      if (kv_res_ && kvs) {  // streamed: every page the rows read gets a resident copy before the attention reads it
        L.launch(q4("kvs_claim"), {card.ptab, npp_, kv_pages_, card.cells, card.ncells, plan, Ly.where, Ly.spage,
                                   Ly.ref, Ly.mark, Ly.kst, kKvsAhead, Ly.miss, kvs_max_miss(shape_)}, 1, 1, 1, 1024);
        L.launch(q4("kvs_gather"), {Ly.khost, Ly.vhost, Ly.kc, Ly.vc, card.nkv, Ly.kst, Ly.miss, kvs_max_miss(shape_)},
                 1024, 1, 1, 64);
      }
      L.launch(q4("attn_split"), {card.Q, Ly.kc, Ly.vc, card.ptab, npp_, card.nq, card.nkv, card.cells, card.ncells,
                                  plan, card.att, Ly.where}, card.nkv, W, shape_.att_splits(), shape_.att_key);
      L.launch(q4("attn_merge"), {card.Q, card.nq, card.ncells, plan, card.att, card.o, card.oa8}, card.nq, W, 1,
               shape_.att_key);
      out_product(Ly.o, p1, l);
    }
    exchange(peer ? card.xp : ex1_ + l * ex_layer, l, 0, card.inj[0] + shape_.hc_lr, Ly.hc_norm[1]);

    // The MoE block. The router's chain (the router, then the routed experts) and the shared expert's run side by
    // side, a step of each at a time.
    hc_mix(Ly.hc_norm[1], Ly.hc_down[1], Ly.hc_up[1], card.inj[1], true);
    MissJob *jobs = c == 0 ? jobs_ + (size_t)l * STEP_MAX_ROWS : nullptr;
    uint32_t *nmiss = card.nmiss + l * STEP_MAX_ROWS;
    L.together(true);
    bf16mv(Ly.router, shape_.experts + 1, shape_.embd, card.xbf16, card.rl);
    matvec(L, card, Ly.sh_gate, card.xa8, card.shg, W, nrows);
    matvec(L, card, Ly.sh_up, card.xa8, card.shu, W, nrows);
    L.together(false);
    // With cached experts, the router also groups them (router_group), so an expert several rows need is decoded
    // once for all of them.
    L.together(true);
    if (!Ly.cache)
      L.launch(q4("router"), {card.rl, Ly.slot_map, card.x, card.ids, card.w, card.slots, nmiss, jobs, plan}, W, 1, 1,
               kSgSize);
    else
      L.launch(q4("router_group"), {card.rl, Ly.slot_map, card.x, card.ids, card.w, card.slots, nmiss, jobs, plan,
                                    card.groups, card.ngroups}, 1, 1, 1, group_wg(W));
    L.launch(q4("swiglu_a8"), {card.shg, card.shu, card.ff, plan, card.sha8}, (card.ff / 32 + 3) / 4, W, 1, 64);
    L.together(false);
    const bool layer_split = host_events && mi < miss_layers_.size() && miss_layers_[mi] == l;
    if (layer_split) {
      if (split_single)
        L.signal((*card.split_events.at(key))[(uint32_t)part]);
      else
        L.split();
    }
    if (Ly.cache) {
      const uint32_t A = moe_group_rows(W);
      std::string gm = moe_module(Ly.gu_type, A, false), dm = moe_module(Ly.down_type, A, true);
      uint32_t rpw = gm.empty() ? 4 : MOE_WG_ROWS, lx = gm.empty() ? 64 : kSgSize * MOE_WG_ROWS / MOE_GU_ROWS(A);
      uint32_t gbpr = shape_.embd / quant_block_values(Ly.gu_type);
      uint32_t K = shape_.embd, xs = (uint32_t)a8_bytes(shape_.embd), per = shape_.used;
      L.together(true);
      if (gm.empty())
        L.launch(kernel(dev, mv_module(Ly.gu_type, 16), "moe_gate_up_g"),
                 {Ly.cache, Ly.slot_bytes, card.groups, card.ngroups, card.ff, gbpr, Ly.up_off, card.xa8, K, xs, per,
                  card.h, card.grids},
                 (card.ff + rpw - 1) / rpw, W * shape_.used, 1, lx);
      else
        L.launch(kernel(dev, gm, "moe_gate_up_g"),
                 {Ly.cache, Ly.slot_bytes, card.groups, card.ngroups, card.ff, gbpr, Ly.up_off, card.xa8, K, xs, per,
                  card.h, card.grids, card.ha8},
                 (card.ff + rpw - 1) / rpw, W * shape_.used, 1, lx);
      matvec(L, card, Ly.sh_down, card.sha8, card.s, W, nrows);
      L.together(false);
      if (gm.empty()) quant(card.h, card.ff, W * shape_.used, card.ha8);
      uint32_t drpw = dm.empty() ? 16 : MOE_WG_ROWS;
      uint32_t dlx = dm.empty() ? 64 : kSgSize * MOE_WG_ROWS / MOE_DOWN_ROWS(Ly.down_type, A);
      uint32_t dbpr = card.ff / quant_block_values(Ly.down_type);
      uint32_t stride = (uint32_t)a8_bytes(card.ff);
      L.launch(kernel(dev, dm.empty() ? mv_module(Ly.down_type, 4) : dm, "moe_down_g"),
               {Ly.cache, Ly.slot_bytes, card.groups, card.ngroups, shape_.embd, dbpr, Ly.down_off, card.ha8, card.ff,
                stride, card.y, card.grids},
               (shape_.embd + drpw - 1) / drpw, W * shape_.used, 1, dlx);
    } else {
      matvec(L, card, Ly.sh_down, card.sha8, card.s, W, nrows);
    }
    if (layer_split) {
      if (c == 0) L.wait({(*miss_events_)[(uint32_t)mi]});
      mi++;
      part++;
    } else if (c == 0) {
      L.launch(q4("cpu_wait"), {nmiss, ans_seq_ + 16 * l, plan, stuck_}, 1, 1, 1, 1);
    }
    float *p2 = ex2_ + l * ex_layer + (size_t)c * STEP_MAX_ROWS * shape_.embd;
    const float *cpu = c == 0 ? cpu_y_ + (size_t)l * STEP_MAX_ROWS * shape_.embd : nullptr;
    if (peer) {
      L.launch(q4("moe_combine"), {card.y, card.w, card.slots, card.s, card.rl, cpu, nmiss, plan, xp_block(card, 1)},
               shape_.embd / 64, W, 1, 64);
      send_peer(1, l, C);
    } else {
      L.launch(q4("moe_combine"), {card.y, card.w, card.slots, card.s, card.rl, cpu, nmiss, plan, p2},
               shape_.embd / 64, W, 1, 64, 1, 1, (*events_)[ev(l, C + c)]);
    }
    // The next layer's first norm with this combine, but before layer 1 (PLE) or a group boundary.
    normed = l + 1 < card.l1 && l + 1 != 1;
    exchange(peer ? card.xp + (size_t)C * STEP_MAX_ROWS * shape_.embd : ex2_ + l * ex_layer, l, C,
             card.inj[1] + shape_.hc_lr,
             normed ? card.layers[l + 1].hc_norm[0] : nullptr);
    // DFlash 2 reads the layer's output (dflash.cpp). Earlier groups stage into df_feat_host_ for the last group.
    for (uint32_t k = 0; df_on_ && k < DF_LAYERS; k++) {
      if (l != dfc_.targets[k]) continue;
      if (card.last())
        L.launch(kernel(dev, "qwen4exp_dflash", "df_feat"), {card.R, k, plan, card.df->feat}, shape_.embd / 64, W, 1, 64);
      else if (c == 0)
        L.launch(kernel(dev, "qwen4exp_dflash", "df_feat"), {card.R, k, plan, df_feat_host_}, shape_.embd / 64, W, 1, 64,
                 1, 1, (*events_)[df_tap_ev(k)]);
    }
  }
  if (!card.last()) {
    const uint32_t next_g = card.g + 1, dw = group_width(next_g);
    const size_t bytes = (size_t)W * shape_.hc_dim() * 4;
    if (direct_handoff(card.g)) {
      for (uint32_t r = 0; r < dw; r++)
        if ((r < C ? r : 0) == c) {
          Card &dst = group_card(next_g, r);
          L.copy(dst.R, card.R, bytes, (*events_)[handoff_ev(dst.dev)]);
        }
    } else if (c == 0) {
      L.copy(handoff_host_ + (size_t)card.g * STEP_MAX_ROWS * shape_.hc_dim(), card.R, bytes,
             (*events_)[handoff_ev(groups_[next_g].devs[0])]);
    }
  } else if (head) {
    record_head(L, card, plan, W);
  }
  if (split_single) L.signal((*card.split_events.at(key))[(uint32_t)gmiss_count]);
  L.close();
  card.lists[key] = std::move(list);
}

// A window's commit (CommitPlan): the accepted rows' recurrent state, replayed from what the window kept.
void Model::record_commit(Card &card) {
  card.commit = std::make_unique<ze::List>(*rt_, card.dev, ze::List::regular);
  ze::List &L = *card.commit;
  auto q4 = [&](const char *name) { return kernel(card.dev, layer_module_, name); };
  for (uint32_t l = card.l0; l < card.l1; l++) {
    auto &Ly = card.layers[l];
    if (Ly.attn) continue;
    L.launch(q4("gdn_conv_commit"), {Ly.wm, Ly.conv_state, Ly.conv_stride, card.nch, cplan_}, (card.nch + 63) / 64, 1, 1,
             64);
    L.launch(q4("gdn_commit"), {Ly.wu, card.nch, Ly.wgb, Ly.S, Ly.S_stride, card.nkh, card.nvh, cplan_}, card.nvh, 1, 1,
             4 * shape_.gdn_d);
  }
  if (card.holds(1))
    L.launch(q4("ple_commit"), {card.N, card.ple_hist, card.ple_stride, cplan_}, shape_.hc_dim() / 64, 1, 1, 64);
  L.close();
}

void Model::commit(uint32_t slot, uint32_t pos0, uint32_t n) {
  CommitRun run{n, pos0, slot, 0};
  commit_runs(&run, 1);
}

void Model::commit_runs(const CommitRun *runs, uint32_t n) {
  if (n == 0 || n > STEP_MAX_ROWS) throw std::runtime_error("commit out of range");
  for (uint32_t k = 0; k < n; k++)
    if (runs[k].slot >= opt_.slots || runs[k].n == 0 || runs[k].row0 + runs[k].n > STEP_MAX_ROWS)
      throw std::runtime_error("commit out of range");
  wait_commit();
  cplan_->nruns = n;
  std::copy(runs, runs + n, cplan_->runs);
  for (auto &card : cards_) card->commit->execute();
  commit_pending_ = true;
}

void Model::wait_commit() {
  if (!commit_pending_) return;
  for (auto &card : cards_) card->commit->synchronize();
  commit_pending_ = false;
}

// The final mixer and this card's share of the head (MODEL_IO.md, section 2), from the residuals in card.R: the 64
// largest logits of each of the plan's last nhead rows into the host's candidate buffers, from row 0. plan gives the
// rows.
void Model::record_head(ze::List &L, Card &card, const StepPlan *plan, uint32_t W) {
  const uint32_t c = card.c, dev = card.dev;
  auto common = [&](const char *name) { return kernel(dev, rows_module("common", W), name); };
  auto q4 = [&](const char *name) { return kernel(dev, rows_module(layer_module_, W), name); };
  const float one = 1.0f, quarter = 1.0f / (float)shape_.hc;  // the hyper-connections' 1 / hc (4 streams: a quarter)
  const uint32_t zero = 0, mode_silu = 1, gs = shape_.embd;
  uint16_t *no_bf16 = nullptr;
  L.launch(q4("rms_norm"), {card.R, card.out_norm, plan, card.n, no_bf16}, shape_.hc, W, 1, 256);
  {
    uint32_t post = shape_.hc_lr, lw = shape_.hc_lr + shape_.hc;
    L.launch(common("matvec_bf16_ks"), {card.out_down, shape_.hc_lr, shape_.hc_dim(), card.n, shape_.hc_dim(),
                                        &plan->nrows, card.lr, lw, mode_silu, quarter, post}, shape_.hc_lr, 1, 1, 256);
    uint32_t lpr = bf16_lanes(shape_.hc_lr);
    if (alchemist_pref_on()) {
      L.launch(kernel(dev, "qwen4exp_bf16_rows", "matvec_bf16_rows"),
               {card.out_up, shape_.hc_dim(), shape_.hc_lr, card.lr, lw, W, card.a, shape_.hc_dim(), zero, one, lpr},
               (shape_.hc_dim() + kSgSize / lpr - 1) / (kSgSize / lpr), 1, 1, kSgSize);
    } else {
      L.launch(common("matvec_bf16"), {card.out_up, shape_.hc_dim(), shape_.hc_lr, card.lr, lw, W, card.a,
                                       shape_.hc_dim(), zero, one, lpr},
               (shape_.hc_dim() + 64 / lpr - 1) / (64 / lpr), 1, 1, 64);
    }
  }
  L.launch(q4("hc_mix"), {card.n, card.a, plan, card.x}, shape_.embd / 64, W, 1, 64);
  uint32_t units = shape_.embd / 32 * W;
  L.launch(common("quantize_a8_last"), {card.x, gs, gs, &plan->nrows, &plan->nhead, card.xa8}, (units + 3) / 4, 1, 1,
           64);
  matvec(L, card, card.head, card.xa8, card.logits, W, &plan->nhead);
  uint32_t *ti = top_idx_ + (size_t)c * STEP_MAX_ROWS * opt_.candidates;
  float *tv = top_val_ + (size_t)c * STEP_MAX_ROWS * opt_.candidates;
  L.launch(common("topk_rows"), {card.logits, card.vocab_n, card.vocab_n, opt_.candidates, card.vocab0, &plan->nhead, ti,
                                 tv, top_n_ + (size_t)c * STEP_MAX_ROWS}, W, 1, 1, 1024);
}

std::vector<float> Model::logits(uint32_t row) {
  if (row >= STEP_MAX_ROWS) throw std::runtime_error("no such row");
  std::vector<float> v(shape_.vocab);
  for (auto &card : cards_)
    if (card->last())
      card->up->copy(v.data() + card->vocab0, card->logits + (size_t)row * card->vocab_n, (size_t)card->vocab_n * 4);
  for (auto &card : cards_)
    if (card->last()) card->up->synchronize();
  return v;
}

void Model::reset_slot(uint32_t slot) {
  if (slot >= opt_.slots) throw std::runtime_error("slot out of range");
  wait_commit();
  images_[slot].clear();
  blocks_[slot].clear();
  const uint32_t zero = 0;
  for (auto &card : cards_) {
    for (uint32_t l = card->l0; l < card->l1; l++) {
      auto &L = card->layers[l];
      if (L.attn) continue;
      card->up->fill(L.conv_state + slot * L.conv_stride, &zero, 4, L.conv_stride * 4);
      card->up->fill(L.S + slot * L.S_stride, &zero, 4, L.S_stride * 4);
    }
    if (card->holds(1)) card->up->fill(card->ple_hist + slot * card->ple_stride, &zero, 4, card->ple_stride * 4);
    card->up->synchronize();
  }
}

std::vector<Candidate> Model::step(uint32_t slot, uint32_t pos, int32_t token, int32_t p1, int32_t p2) {
  StepIn r{slot, pos, token, p1, p2};
  return std::move(step(&r, 1)[0]);
}

bool Model::step_fits(const StepIn *rows, uint32_t n) const {
  return step_fits_ring(rows, n, kv_res_ != 0, kvs_row_claims(shape_), ring_level_);
}

bool step_fits_ring(const StepIn *rows, uint32_t n, bool streamed, uint32_t row_claims, uint32_t ring) {
  if (n == 0 || n > STEP_MAX_ROWS) return false;
  if (!streamed || n <= STEP_MAX_RUN) return true;
  uint64_t claims = 0;
  for (uint32_t r = 0; r < n; r++) {
    bool first = true;
    for (uint32_t q = 0; q < r && first; q++) first = rows[q].slot != rows[r].slot;
    if (!first) continue;
    uint32_t k = 0, last = 0;
    for (uint32_t q = r; q < n; q++)
      if (rows[q].slot == rows[r].slot) k++, last = std::max(last, rows[q].pos);
    claims += std::min<uint64_t>((uint64_t)k * row_claims, last / KV_PAGE_CELLS + 1 + kKvsAhead);
  }
  return claims < ring;
}

// Debug: the GDN layers' state for one slot, on both cards. A state that grows without bound ends at inf, and inf - inf
// is the NaN that keeps the layer NaN for every later row of the slot; a state that jumps from a small value to NaN was
// written by an operation, not by growth. `quiet` prints only the layers that are not finite, plus one line per card
// with the largest magnitude over the layers.
void Model::debug_gdn_state(uint32_t slot, const char *where, bool quiet) {
  std::vector<float> v;
  float card_max[2] = {0.0f, 0.0f};
  for (uint32_t l = 0; l < shape_.layers; l++) {
    if (shape_.attn(l)) continue;
    bool line = !quiet;
    std::string row;
    for (uint32_t c = 0; c < ncards_; c++) {
      Card &card = *cards_[c];
      const Layer &Ly = card.layers[l];
      if (!Ly.S || !Ly.S_stride) continue;
      v.resize((size_t)Ly.S_stride);
      card.up->copy(v.data(), Ly.S + (size_t)slot * Ly.S_stride, v.size() * 4);
      card.up->synchronize();
      float mx = 0.0f;
      uint32_t inf = 0, nan = 0;
      for (float x : v) {
        if (std::isnan(x)) nan++;
        else if (std::isinf(x)) inf++;
        else mx = std::max(mx, std::fabs(x));
      }
      if (c < 2) card_max[c] = std::max(card_max[c], mx);
      if (inf || nan) line = true;
      char b[96];
      std::snprintf(b, sizeof b, " card %u max %g (%u inf, %u nan);", c, (double)mx, inf, nan);
      row += b;
    }
    if (line) std::fprintf(stderr, "engine debug: %s slot %u layer %u S:%s\n", where, slot, l, row.c_str());
  }
  std::fprintf(stderr, "engine debug: %s slot %u: max |S| over the GDN layers, card 0 %g, card 1 %g\n", where, slot,
               (double)card_max[0], (double)card_max[1]);
}

std::vector<std::vector<Candidate>> Model::step(const StepIn *rows, uint32_t n, bool window, StepInput input) {
  if (n == 0 || n > STEP_MAX_ROWS) throw std::runtime_error("a step takes 1 to STEP_MAX_ROWS rows");
  const bool head = input != StepInput::prompt_prefix;
  if (!head && n != STEP_MAX_RUN) throw std::logic_error("a prompt prefix must fill its window");
  if (window)
    for (uint32_t r = 1; r < n; r++) {
      bool same = rows[r].slot == rows[r - 1].slot;
      for (uint32_t q = 0; q + 1 < r && !same; q++)
        if (rows[q].slot == rows[r].slot) throw std::runtime_error("a window has one run of rows a sequence");
      if (same && rows[r].pos != rows[r - 1].pos + 1)
        throw std::runtime_error("a window's run is consecutive positions of one sequence");
    }
  for (uint32_t r = 0; r < n; r++) {
    if (rows[r].slot >= opt_.slots) throw std::runtime_error("slot out of range");
    if (rows[r].pos >= opt_.max_ctx) throw std::runtime_error("position past the context");
  }
  if (!step_fits(rows, n)) throw std::logic_error("the ring cannot hold the step's claims");
  wait_commit();
  const uint32_t W = step_width(n);
  // Streamed: the claim runs unless every row's pages are claimed already (kvs_to_), which only the rows that read
  // every cell (a context within the indexer's width) can be.
  bool kvs = false;
  const uint32_t idx_cells = shape_.idx_cells();
  for (uint32_t r = 0; kv_res_ && r < n && !kvs; r++)
    kvs = rows[r].pos + 1 > idx_cells || kvs_to_[rows[r].slot] <= rows[r].pos;
  const uint32_t key = step_list_key(W, !kv_res_ || kvs, head);
  last_width_ = key;
  plan_->nrows = n;
  plan_->nhead = input == StepInput::decode ? n : head ? 1 : 0;
  plan_->window = window ? 1 : 0;
  plan_->step++;
  const GgufTensor &te = gguf_.tensor("token_embd.weight");
  auto to_float = ggml_get_type_traits((ggml_type)te.type)->to_float;
  const uint32_t E = shape_.embd;  // a local: the plan's writes below may alias a member
  for (uint32_t r = 0; r < n; r++) {
    plan_->rows[r] = {rows[r].slot, rows[r].pos, (uint32_t)rows[r].token, r + plan_->nhead >= n ? STEP_ROW_LOGITS : 0};
    to_float(te.data + (uint64_t)rows[r].token * te.row_bytes(), embed_ + (size_t)r * E, E);
    bool first = true;  // the slot's first row of the step sets its rotation
    for (uint32_t q = 0; q < r; q++) first = first && rows[q].slot != rows[r].slot;
    if (first) set_rope(rows[r].slot, rows[r].pos, true);
  }
  for (uint32_t i = 0; i < events_->size(); i++) ZE_CHECK(zeEventHostReset((*events_)[i]));
  stats_ = {};
  std::vector<CpuExperts::Job> jobs;
  std::vector<float> xs((size_t)n * E);
  const uint32_t step = plan_->step;
  auto gather_ngram = [&] {
    // The n-gram rows, all read at once while the cards run layer 0 (ADR-0015); they wait for the event before layer 1.
    int32_t t[STEP_MAX_ROWS], p1[STEP_MAX_ROWS], p2[STEP_MAX_ROWS];
    for (uint32_t r = 0; r < n; r++) t[r] = rows[r].token, p1[r] = rows[r].p1, p2[r] = rows[r].p2;
    ngram_->gather_rows(t, p1, p2, n, ngram_u_);
    ZE_CHECK(zeEventHostSignal((*events_)[ngram_ev()]));
  };
  // Debug: a layer's own buffers on one card, one slot. Called only where no list is running: card.up is an in-order
  // immediate list, so a copy on it submitted from inside a miss callback queues behind the step's own list, which is
  // waiting for that callback. `state` asks for the GDN state: S and the conv state outlive a step, so NaN in them
  // keeps the layer NaN for every later row of the slot.
  auto dump_card_buffers = [&](uint32_t c, uint32_t l, uint32_t slot, bool state) {
    Card &card = *cards_[c];
    const Layer &Ly = card.layers[l];
    auto report = [&](const char *what, const float *p, uint64_t stride) {
      if (!p || !stride) {
        std::fprintf(stderr, "engine debug: layer %u slot %u card %u %s: no buffer\n", l, slot, c, what);
        return;
      }
      std::vector<float> v((size_t)stride);
      card.up->copy(v.data(), p + (size_t)slot * stride, v.size() * 4);
      card.up->synchronize();
      uint32_t bad = 0;
      for (float x : v) bad += !std::isfinite(x);
      std::fprintf(stderr, "engine debug: layer %u slot %u card %u %s: %u of %zu not finite; first %g %g\n", l, slot, c,
                   what, bad, v.size(), (double)v[0], v.size() > 1 ? (double)v[1] : 0.0);
    };
    if (state) {
      report("S (gdn state)", Ly.S, Ly.S_stride);
      report("conv state", Ly.conv_state, Ly.conv_stride);
    }
    // These three are rolling buffers: at the step's end they hold the last layer's, not layer l's. Their value is
    // that the step that made the NaN leaves them all NaN, which no rolling buffer is for any other step.
    report("residual at the step's end", card.R, (uint64_t)shape_.hc_dim());
    report("inj at the step's end", card.inj[0], (uint64_t)shape_.hc_lr + shape_.hc);
    report("moe input at the step's end", card.x, (uint64_t)shape_.embd);
  };

  // Debug: the bad-hit report, once for the first miss the check catches and once for a later one. This layer's ex2 is
  // not written yet (its moe_combine runs after these misses), so reading it would print the step before's value and
  // hide where the NaN is; the layer before this one has both of its exchanges done, and reading that is what says
  // whether the NaN came in with the MoE's output or was made inside this layer.
  auto dump_bad_miss = [&](uint32_t l, HostLayer &hl) {
    const ExpertWeights &w0 = jobs.front().expert;
    uint32_t e0 = 0xffffffffu, piece = 0xffffffffu;
    for (uint32_t e = 0; e < shape_.experts && e0 == 0xffffffffu; e++)
      if (hl.weights[e].gate == w0.gate) e0 = e;
    for (uint32_t i = 0; i < hl.pieces.size() && piece == 0xffffffffu; i++)
      if (hl.pieces[i] == w0.gate) piece = i;
    static uint32_t reported = 0;
    uint32_t nan_rows = 0;
    for (uint32_t r = 0; r < n; r++) {
      const float *xr = xs.data() + (size_t)r * E;
      uint32_t k = 0;
      while (k < E && std::isfinite(xr[k])) k++;
      nan_rows += k < E;
    }
    std::fprintf(stderr, "engine debug: ---- bad CPU misses ----\n");
    std::fprintf(stderr,
                 "engine debug: layer %u (%s), plan step %u, rows %u (%u NaN), jobs %zu, uncached %zu pieces %zu\n", l,
                 reported++ ? "a later miss the check caught" : "the first miss the check caught", step, n, nan_rows,
                 jobs.size(), hl.uncached.size(), hl.pieces.size());
    for (uint32_t r = 0; r < n && r < STEP_MAX_ROWS; r++)
      std::fprintf(stderr, "engine debug: row %u slot %u pos %u\n", r, plan_->rows[r].slot, plan_->rows[r].pos);
    for (uint32_t r = 0; r < n; r++) {
      const MissJob &J = jobs_[(size_t)l * STEP_MAX_ROWS + r];
      std::fprintf(stderr, "engine debug: record r%u seq %u (step %u) nmiss %u ids", r, J.seq, step, J.nmiss);
      for (uint32_t k = 0; k < J.nmiss && k < MISS_USED; k++) std::fprintf(stderr, " %d", J.ids[k]);
      std::fprintf(stderr, " w");
      for (uint32_t k = 0; k < J.nmiss && k < MISS_USED; k++)
        std::fprintf(stderr, " %.6g%s", (double)J.w[k], std::isfinite(J.w[k]) ? "" : "(nan)");
      std::fprintf(stderr, "\n");
    }
    std::fprintf(stderr, "engine debug: expert %u piece %d gate %p up %p down %p stage %d slot %d arena %p\n", e0,
                 piece == 0xffffffffu ? -1 : (int)piece, (void *)w0.gate, (void *)w0.up, (void *)w0.down,
                 e0 < shape_.experts ? hl.stage_of[e0] : -2, e0 < shape_.experts ? hl.slot_of[e0] : -2,
                 e0 < shape_.experts ? (void *)hl.arena[e0] : nullptr);
    std::fprintf(stderr, "engine debug: x");
    for (uint32_t i = 0; i < 8 && i < E; i++) std::fprintf(stderr, " %.6g", (double)xs[(size_t)(n - 1) * E + i]);
    std::fprintf(stderr, "  y");
    for (uint32_t i = 0; i < 8 && i < E; i++)
      std::fprintf(stderr, " %.6g",
                   (double)cpu_y_[(size_t)l * STEP_MAX_ROWS * E + (size_t)(n - 1) * E + i]);
    std::fprintf(stderr, "\n");
    // The same jobs with the router's weight set to 1. A finite result does not clear the weights: the quantiser takes
    // its scale from fmax over the input, so an all-NaN input becomes a zero scale and zero codes, and 0 * 1.0 = 0
    // while 0 * NaN = NaN. Only a non-finite result here says anything, and it says the weights are bad.
    std::vector<float> probe(xs.begin(), xs.begin() + (size_t)n * E), pout((size_t)n * E, 0.0f);
    auto one = jobs;
    for (auto &j : one) j.w = 1.0f;
    cpu_->compute_many(hl.shape, one, n, probe.data(), E, pout.data(), E);
    uint32_t pbad = 0;
    for (uint32_t i = 0; i < E; i++) pbad += !std::isfinite(pout[(size_t)(n - 1) * E + i]);
    std::fprintf(stderr, "engine debug: with w=1: %u of %u sums not finite; swap_next %zu evict_next %zu "
                         "copies_dirty %d swap_busy %d move_bg %d kv %u/%u/%u ring %u\n",
                 pbad, E, swap_next_.size(), evict_next_.size(), (int)copies_dirty_, swap_busy_.load(),
                 (int)move_bg_.joinable(), kv_want_, kv_own_, kv_mapped_, ring_mapped_);
    // The hyper-connection partials: host memory each card writes and the combine reads. This layer's first exchange is
    // done, its second is not; the layer before has both.
    auto partial = [&](const char *what, const float *base, uint32_t layer) {
      uint32_t cards_bad = 0;
      for (uint32_t c = 0; c < page_classes_; c++) {
        const float *hp = base + ((size_t)layer * page_classes_ + c) * (size_t)STEP_MAX_ROWS * E;
        uint32_t bad = 0;
        for (size_t i = 0; i < (size_t)n * E; i++) bad += !std::isfinite(hp[i]);
        std::fprintf(stderr,
                     "engine debug: hc partials %s layer %u card %u: %u of %zu not finite; first %g %g\n", what, layer,
                     c, bad, (size_t)n * E, (double)hp[0], (double)hp[1]);
        cards_bad += bad > 0;
      }
      return cards_bad;
    };
    partial("ex1", ex1_, l);
    uint32_t moe_bad = 0;
    if (l > 0) {
      partial("ex1", ex1_, l - 1);
      moe_bad = partial("ex2", ex2_, l - 1);
      for (uint32_t r = 0; r < n; r++) {
        const MissJob &J = jobs_[(size_t)(l - 1) * STEP_MAX_ROWS + r];
        uint32_t xbad = 0;
        for (uint32_t i = 0; i < E; i++) xbad += !std::isfinite(J.x[i]);
        std::fprintf(stderr,
                     "engine debug: layer %u record r%u: seq %u (step %u) nmiss %u, %u of %u of its x not finite\n",
                     l - 1, r, J.seq, step, J.nmiss, xbad, E);
      }
      std::fprintf(stderr, "engine debug: moe partials of layer %u: %u of %u cards not finite\n", l - 1, moe_bad,
                   page_classes_);
    }
    // The layer's own buffers are read at the step's end instead: a list that is still running is what a copy here
    // would wait behind, and the step would never finish.
    engine::alchemist::debug_bytes("gate", w0.gate, 48);
    engine::alchemist::debug_bytes("down", w0.down, 48);
  };
  const bool host_events = !host_poll_ && !miss_layers_.empty();
  if (host_events) {
    for (uint32_t i = 0; i < miss_events_->size(); i++) ZE_CHECK(zeEventHostReset((*miss_events_)[i]));
    bool ngram_done = false;
    for (uint32_t g = 0; g < ngroups(); g++) {
      const Group &grp = groups_[g];
      std::vector<size_t> gmiss;
      for (size_t mi = 0; mi < miss_layers_.size(); mi++)
        if (miss_layers_[mi] >= grp.l0 && miss_layers_[mi] < grp.l1) gmiss.push_back(mi);
      const bool holds_ple = grp.l0 <= 1 && 1 < grp.l1;
      if (gmiss.empty()) {
        for (uint32_t c = grp.w; c-- > 0;) group_card(g, c).lists.at(key)->execute();
        if (holds_ple && !ngram_done) {
          gather_ngram();
          ngram_done = true;
        }
        for (uint32_t c = 0; c < grp.w; c++) group_card(g, c).lists.at(key)->synchronize();
      } else if (alchemist_pref_default_on()) {
        const size_t nparts = group_card(g, 0).split_events.at(key)->size();
        alchemist::run_split_single(
            grp.w, gmiss.size(), nparts,
            [&](uint32_t c) {
              const Card &pc = group_card(g, c);
              const auto &parts = *pc.split_events.at(key);
              if (parts.size() != nparts || pc.lists.at(key)->nparts() != 1)
                throw std::logic_error("the single-submission step list and its part events disagree");
              for (uint32_t p = 0; p < parts.size(); p++) ZE_CHECK(zeEventHostReset(parts[p]));
            },
            [&](uint32_t c) { group_card(g, c).lists.at(key)->execute(); },
            [&](uint32_t c, uint32_t part) {
              const Card &pc = group_card(g, c);
              alchemist::wait_part_event((*pc.split_events.at(key))[part], pc.dev);
              if (part + 1 == nparts) pc.lists.at(key)->synchronize();
            },
            [&]() {
              if (holds_ple && !ngram_done) {
                gather_ngram();
                ngram_done = true;
              }
            },
            [&]() noexcept {
              return !holds_ple || ngram_done || zeEventHostSignal((*events_)[ngram_ev()]) == ZE_RESULT_SUCCESS;
            },
            [&](size_t local_mi) {
              const uint32_t l = miss_layers_[gmiss[local_mi]];
              jobs.clear();
              HostLayer &hl = *host_layers_[l];
              for (uint32_t r = 0; r < n; r++) {
                MissJob &J = jobs_[(size_t)l * STEP_MAX_ROWS + r];
                const uint32_t nm = J.nmiss;
                if (opt_.adapt_swaps) note_routing(l, J.all, shape_.used, input == StepInput::decode ? 1.0f : kPromptRouting);
                if (nm == 0) continue;
                if (engine::alchemist::debug_on() && J.seq != step) {
                  engine::alchemist::debug_note("miss record of another step: seq, step, layer", J.seq, step, l);
                  engine::alchemist::debug_dump_now("a miss record is not this step's");
                }
                std::memcpy(xs.data() + (size_t)r * E, J.x, E * 4);
                for (uint32_t k = 0; k < nm; k++) {
                  const int32_t id = J.ids[k];
                  if (engine::alchemist::debug_on() && (id < 0 || (uint32_t)id >= shape_.experts)) {
                    engine::alchemist::debug_note("miss id outside the experts: layer, id, nmiss", l, (uint32_t)id, nm);
                    engine::alchemist::debug_dump_now("a miss id lies outside the experts");
                    continue;
                  }
                  jobs.push_back({hl.weights[id], r, J.w[k]});
                }
              }
              if (!jobs.empty()) {
                stats_.misses += (uint32_t)jobs.size();
                stats_.layers_missed++;
                cpu_->compute_many(hl.shape, jobs, n, xs.data(), E, cpu_y_ + (size_t)l * STEP_MAX_ROWS * E, E);
                _mm_sfence();
                if (engine::alchemist::debug_take_bad()) {
                  static int reports = 0;
                  if (reports++ < 2) {
                    dump_bad_miss(l, hl);
                  }
                  engine::alchemist::debug_dump_now("a CPU expert input or sum is not finite");
                }
              }
            },
            [&](size_t local_mi) { ZE_CHECK(zeEventHostSignal((*miss_events_)[(uint32_t)gmiss[local_mi]])); },
            [&](size_t local_mi) noexcept {
              return zeEventHostSignal((*miss_events_)[(uint32_t)gmiss[local_mi]]) == ZE_RESULT_SUCCESS;
            },
            []() noexcept { return ze::queue_stuck(); }, []() noexcept { ze::mark_stuck(); });
      } else {
        model_ops::run_split_decode(
            grp.w, gmiss.size(),
            [&](uint32_t c, uint32_t part) { group_card(g, c).lists.at(key)->execute_part(part); },
            [&](uint32_t c, uint32_t part) { group_card(g, c).lists.at(key)->synchronize_part(part); },
            [&]() {
              if (holds_ple && !ngram_done) {
                gather_ngram();
                ngram_done = true;
              }
            },
            [&]() noexcept {
              return !holds_ple || ngram_done || zeEventHostSignal((*events_)[ngram_ev()]) == ZE_RESULT_SUCCESS;
            },
            [&](size_t local_mi) {
              const uint32_t l = miss_layers_[gmiss[local_mi]];
              jobs.clear();
              HostLayer &hl = *host_layers_[l];
              for (uint32_t r = 0; r < n; r++) {
                MissJob &J = jobs_[(size_t)l * STEP_MAX_ROWS + r];
                const uint32_t nm = J.nmiss;
                if (opt_.adapt_swaps) note_routing(l, J.all, shape_.used, input == StepInput::decode ? 1.0f : kPromptRouting);
                if (nm == 0) continue;
                if (engine::alchemist::debug_on() && J.seq != step) {
                  engine::alchemist::debug_note("miss record of another step: seq, step, layer", J.seq, step, l);
                  engine::alchemist::debug_dump_now("a miss record is not this step's");
                }
                std::memcpy(xs.data() + (size_t)r * E, J.x, E * 4);
                for (uint32_t k = 0; k < nm; k++) {
                  const int32_t id = J.ids[k];
                  if (engine::alchemist::debug_on() && (id < 0 || (uint32_t)id >= shape_.experts)) {
                    engine::alchemist::debug_note("miss id outside the experts: layer, id, nmiss", l, (uint32_t)id, nm);
                    engine::alchemist::debug_dump_now("a miss id lies outside the experts");
                    continue;
                  }
                  jobs.push_back({hl.weights[id], r, J.w[k]});
                }
              }
              if (!jobs.empty()) {
                stats_.misses += (uint32_t)jobs.size();
                stats_.layers_missed++;
                cpu_->compute_many(hl.shape, jobs, n, xs.data(), E, cpu_y_ + (size_t)l * STEP_MAX_ROWS * E, E);
                _mm_sfence();
                if (engine::alchemist::debug_take_bad()) {
                  static int reports = 0;
                  if (reports++ < 2) {
                    dump_bad_miss(l, hl);
                  }
                  engine::alchemist::debug_dump_now("a CPU expert input or sum is not finite");
                }
              }
            },
            [&](size_t local_mi) { ZE_CHECK(zeEventHostSignal((*miss_events_)[(uint32_t)gmiss[local_mi]])); },
            [&](size_t local_mi) noexcept {
              return zeEventHostSignal((*miss_events_)[(uint32_t)gmiss[local_mi]]) == ZE_RESULT_SUCCESS;
            },
            []() noexcept { return ze::queue_stuck(); }, []() noexcept { ze::mark_stuck(); });
      }
    }
  } else {
    for (uint32_t c = ncards_; c-- > 0;) cards_[c]->lists.at(key)->execute();
    gather_ngram();
    for (uint32_t l = 0; l < shape_.layers; l++) {
      // The layer's records (ADR-0011): spin until card 0 publishes each row's for this step; then all the rows'
      // misses at once, each expert's weights read once.
      jobs.clear();
      HostLayer &hl = *host_layers_[l];
      for (uint32_t r = 0; r < n; r++) {
        MissJob &J = jobs_[(size_t)l * STEP_MAX_ROWS + r];
        std::atomic_ref<uint32_t> seq(J.seq);
        auto t0 = std::chrono::steady_clock::now();
        for (uint32_t k = 0; seq.load(std::memory_order_acquire) != step; k++) {
          _mm_pause();
          if ((k & 0xffff) == 0 && std::chrono::steady_clock::now() - t0 > std::chrono::seconds(10))
            throw std::runtime_error("card 0 did not publish layer " + std::to_string(l) + "'s experts");
        }
        const uint32_t nm = J.nmiss;
        if (opt_.adapt_swaps) note_routing(l, J.all, shape_.used, input == StepInput::decode ? 1.0f : kPromptRouting);
        if (nm == 0) continue;  // the skip
        std::memcpy(xs.data() + (size_t)r * E, J.x, E * 4);
        for (uint32_t k = 0; k < nm; k++) jobs.push_back({hl.weights[J.ids[k]], r, J.w[k]});
      }
      if (jobs.empty()) continue;
      stats_.misses += (uint32_t)jobs.size();
      stats_.layers_missed++;
      cpu_->compute_many(hl.shape, jobs, n, xs.data(), E, cpu_y_ + (size_t)l * STEP_MAX_ROWS * E, E);
      std::atomic_ref<uint32_t>(ans_seq_[16 * l]).store(step, std::memory_order_release);
    }
    for (auto &card : cards_) card->lists.at(key)->synchronize();
  }
  if (*stuck_) throw std::runtime_error("card 0 gave up waiting for the CPU's experts");
  if (kvs) {
    // The claim may have taken any other slot's pages; a step's slot that read every cell is claimed through its
    // position and kKvsAhead pages past it (one past the indexer's width claimed only the cells it chose).
    std::fill(kvs_to_.begin(), kvs_to_.end(), 0);
    for (uint32_t r = 0; r < n; r++) {
      uint32_t &to = kvs_to_[rows[r].slot];
      if (rows[r].pos + 1 <= idx_cells)
        to = std::max(to, std::min(npp_ * KV_PAGE_CELLS, (rows[r].pos / KV_PAGE_CELLS + 1 + kKvsAhead) * KV_PAGE_CELLS));
    }
  }

  if (engine::alchemist::debug_on()) {
    uint32_t bad_layer = 0xffffffffu;
    const bool partials_bad = alchemist::scan_partials(ex1_, ex2_, shape_.layers, page_classes_, n, STEP_MAX_ROWS,
                                                      shape_.embd, step, &bad_layer);
    // Debug: the first bad layer's own buffers and every GDN layer's state, now that both lists have finished. This is
    // the only place a readback is safe: card.up is an in-order immediate list, and a copy from inside a miss callback
    // queues behind the step's list, which is waiting for that callback. The state read here is the one the step loaded:
    // gdn_commit, which writes it, runs on its own list after the step returns. One shot: the first bad step is the one
    // to look at, and a second read of the same state says nothing new.
    static bool states_read = false;
    if (partials_bad && !states_read) {
      states_read = true;
      const uint32_t slot = plan_->rows[0].slot;
      for (uint32_t c = 0; c < page_classes_; c++)
        dump_card_buffers(c, bad_layer, slot, !shape_.attn(bad_layer));
      debug_gdn_state(slot, "the state the bad step loaded", false);
    }
  }

  std::vector<std::vector<Candidate>> out(n);
  const uint32_t h0 = n - plan_->nhead, last_w = last_width();  // the head's first row
  for (uint32_t r = h0; r < n; r++) {
    auto &o = out[r];
    for (uint32_t c = 0; c < last_w; c++) {
      size_t base = ((size_t)c * STEP_MAX_ROWS + r - h0) * opt_.candidates;
      for (uint32_t i = 0; i < top_n_[c * STEP_MAX_ROWS + r - h0]; i++)
        o.push_back({(int32_t)top_idx_[base + i], top_val_[base + i]});
    }
    std::sort(o.begin(), o.end(), [](const Candidate &a, const Candidate &b) {
      return a.logit != b.logit ? a.logit > b.logit : a.token < b.token;
    });
    if (o.size() > opt_.candidates) o.resize(opt_.candidates);
  }
  return out;
}

}  // namespace engine::qwen4exp
