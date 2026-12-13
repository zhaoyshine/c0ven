// Recorded MTP passes for catch-up and chained proposals.
// Cell i pairs the target's final residual at i with the token at i + 1 to predict the token at i + 2.
#include <algorithm>
#include <stdexcept>

#include "ggml.h"
#include "models/qwen4exp/alchemist/bf16_hpg.h"
#include "models/qwen4exp/alchemist/pref.h"
#include "models/qwen4exp/model_impl.h"

namespace engine::qwen4exp {

using namespace detail;

// One MTP pass of W rows: catch-up (hidden from the main model's final residuals of the last decode step, card.R row
// from the source map) or, with chain, one draft step (hidden from that row of the MTP's own residual R before
// it). Every row writes its cell; the plan's first Wr rows (mrest_) then run the rest of the layer and the head. Wr 0
// writes cells only. Each row's cell is written before any row attends, so the rows may come in any order.
void Model::record_mtp(Card &card, uint32_t W, uint32_t Wr, bool chain) {
  MtpCard &M = *card.mtp;
  const auto &s = *mtp_shape_;
  const auto &split = mtp_split_;
  auto list = std::make_unique<ze::List>(*rt_, card.dev, ze::List::regular);
  ze::List &L = *list;
  const uint32_t c = card.c, C = card.C, E = s.target.embd;
  auto common = [&](const char *name) { return kernel(card.dev, rows_module("common", W), name); };
  auto q4 = [&](const char *name) { return kernel(card.dev, rows_module(s.module, W), name); };
  // The kernels read the plans from the card's copies, as the decode step's do.
  const StepPlan *pl = M.plan, *pr = Wr < W ? M.rest : M.plan;
  const uint32_t *nrows = &M.plan->nrows, *nrest = &pr->nrows;
  const float one = 1.0f, quarter = 1.0f / (float)s.target.hc;  // the hyper-connections' 1 / hc (4 streams: a quarter)
  const uint32_t zero = 0, mode_silu = 1, from_pad = 1;
  L.copy(M.plan, mplan_, sizeof(StepPlan));
  if (pr != pl) L.copy(M.rest, mrest_, sizeof(StepPlan));
  // The BF16 products on the XMX units with bf16 activations (xb: STEP_MAX_ROWS rows of K), as the decode step's
  // (docs/measurements/MEASUREMENTS.md#2026-10-16-draft-layer-xmx). Every product here has 128 rows or more: K split in 4.
  uint16_t *no_yb = nullptr;
  auto bf16mv = [&](const uint16_t *Wt, uint32_t rows, uint32_t K, const uint16_t *xb, const uint32_t *ntok, float *y,
                    ze_event_handle_t signal = nullptr) {
    if (alchemist_pref_on()) {
      alchemist::launch_bf16_hpg(L, [&](const char *name) { return kernel(card.dev, alchemist::bf16_hpg_module(W), name); }, Wt,
                                 rows, K, xb, ntok, y, rows, zero, one, rows, no_yb, signal);
    } else {
      L.launch(common("mv_xmx_bf16"), {Wt, rows, K, K, xb, ntok, y, rows, zero, one, rows, 4u, no_yb},
               (rows + 15) / 16, 1, 1, 16 * 4, 1, 1, signal);
    }
  };
  auto to_bf16 = [&](const float *x, uint32_t K, const uint32_t *ntok, uint16_t *xb, uint32_t width) {
    L.launch(common("to_bf16_rows"), {x, K, K, ntok, xb}, K / 64, width, 1, 64);
  };
  const uint32_t lw = s.hc_lr + s.target.hc, post = s.hc_lr;
  // The hyper-connection mix into card.x, its a8 card.xa8 and its bf16 card.xbf16, as the decode step's hc_mix.
  auto hc_mix = [&](const float *norm, const uint16_t *down, const uint16_t *up, float *lri, uint32_t down_rows,
                    const StepPlan *p, uint32_t w) {
    L.launch(q4("rms_norm"), {M.R, norm, p, card.n, card.xb16}, s.target.hc, w, 1, 256);
    if (alchemist_pref_on()) {
      alchemist::launch_bf16_hpg(L, [&](const char *name) { return kernel(card.dev, alchemist::bf16_hpg_module(W), name); }, down,
                                 down_rows, s.hc_dim(), card.xb16, &p->nrows, lri, lw, mode_silu, quarter, post,
                                 card.lrb16);
    } else {
      L.launch(common("mv_xmx_bf16"), {down, down_rows, s.hc_dim(), s.hc_dim(), card.xb16, &p->nrows, lri,
                                       lw, mode_silu, quarter, post, 8u, card.lrb16}, (down_rows + 15) / 16, 1, 1,
               16 * 8);
    }
    if (alchemist_pref_on()) {
      alchemist::launch_hc_up_mix_hpg(L, [&](const char *name) { return kernel(card.dev, "qwen4exp_hc_up_hpg", name); },
                                      up, card.lrb16, card.n, p, card.x, card.xa8, card.xbf16, s.hc_dim());
    } else {
      L.launch(q4("hc_up_mix_xmx"), {up, card.lrb16, card.n, p, card.x, card.xa8, card.xbf16}, s.hc_dim() / 128, 1, 1,
               128);
    }
  };
  const uint32_t rows_apart = STEP_MAX_ROWS;
  auto exchange = [&](uint32_t which, float *partials, const float *inj) {
    if (C > 1) L.wait({(*mevents_)[which * C + (1 - c)]});
    L.launch(q4("hc_combine"), {partials, C, rows_apart, inj, lw, pr, M.R}, E / 64, Wr, 1, 64);
  };

  // The input (MODEL_IO.md, 3, steps 1-3).
  L.launch(q4("mtp_norm_e"), {membed_, M.ge, pl, M.en}, W, 1, 1, 256);
  to_bf16(M.en, E, nrows, card.xbf16, W);
  bf16mv(M.fc_e, E, E, card.xbf16, nrows, M.e);
  L.launch(q4("mtp_norm_h"), {chain ? M.R : card.R, M.gh, from_pad, pl, M.hn}, W, 1, 1, 256);
  // fc_hidden takes each of the 4 streams: the streams as rows of E, 8 to a read of the weights.
  const uint32_t stream_rows = s.target.hc * W;
  to_bf16(M.hn, E, M.counts + stream_rows, card.xb16, stream_rows);
  for (uint32_t r0 = 0; r0 < stream_rows; r0 += 8)
    bf16mv(M.fc_h, E, E, card.xb16 + (size_t)r0 * E, M.counts + std::min(8u, stream_rows - r0), M.hs + (size_t)r0 * E);
  L.launch(q4("mtp_sum"), {M.hs, M.e, pl, M.R}, s.hc_dim() / 64, W, 1, 64);
  // Attention, densely over its own cells: every row's K and V into its cell, then the rest's rows attend.
  hc_mix(M.hc_norm[0], M.hc_down[0], M.hc_up[0], card.inj[0], lw, pl, W);
  bf16mv(M.q, split.nq * 2 * s.head_dim, E, card.xbf16, nrows, card.Q);
  bf16mv(M.k, split.nkv * s.head_dim, E, card.xbf16, nrows, card.Kt);
  bf16mv(M.v, split.nkv * s.head_dim, E, card.xbf16, nrows, card.Vt);
  // The draft layer's KV is not paged: no table, and each slot's own run of pages (layout.h).
  const uint32_t *no_table = nullptr, mnpp = opt_.max_ctx / KV_PAGE_CELLS;
  const uint8_t *no_kv = nullptr;  // the draft layer's KV is not streamed
  // No YaRN: the layer attends only over the window's own cells, far inside the trained distances (ADR-0073).
  L.launch(q4("attn_prep"), {card.Q, card.Kt, card.Vt, M.qn, M.kn, split.nq, split.nkv, M.kc, M.vc, no_table, mnpp, pl,
                             rope_, no_kv, no_kv, no_table, 1.0f, yarn_low_, yarn_high_},
             split.nq + split.nkv, W, 1, s.head_dim);
  if (Wr > 0) {
    L.launch(q4("mtp_cells"), {M.first, pr, card.cells, card.ncells}, Wr, 1, 1, 256);
    L.launch(q4("attn_split"), {card.Q, M.kc, M.vc, no_table, mnpp, split.nq, split.nkv, card.cells, card.ncells, pr,
                                card.att, no_table}, split.nkv, Wr, s.att_splits, s.head_dim);
    uint8_t *no_a8 = nullptr;
    L.launch(q4("attn_merge"), {card.Q, split.nq, card.ncells, pr, card.att, card.o, no_a8}, split.nq, Wr, 1,
             s.head_dim);
    float *p1 = mex1_ + (size_t)c * STEP_MAX_ROWS * E;
    to_bf16(card.o, split.nq * s.head_dim, nrest, card.xb16, Wr);
    bf16mv(M.o, E, split.nq * s.head_dim, card.xb16, nrest, p1, (*mevents_)[0 * C + c]);
    exchange(0, mex1_, card.inj[0] + s.hc_lr);
    // The MoE block: every expert on the cards.
    hc_mix(M.hc_norm[1], M.hc_down[1], M.hc_up[1], card.inj[1], lw, pr, Wr);
    bf16mv(M.router, s.experts + 1, E, card.xbf16, nrest, card.rl);
    uint32_t *nmiss = card.nmiss;  // scratch: the MTP has no misses
    MissJob *nojobs = nullptr;
    L.launch(q4("router"), {card.rl, M.slot_map, card.x, card.ids, card.w, card.slots, nmiss, nojobs, pr}, Wr, 1, 1,
             kSgSize);
    L.launch(q4("moe_group"), {card.slots, pr, card.groups, card.ngroups}, 1, 1, 1, group_wg(W));
    {
      const uint32_t gqk = quant_block_values(s.gu_type);
      uint32_t gbpr = E / gqk, xs = (uint32_t)a8_bytes(E), per = s.used, K = E;
      L.launch(kernel(card.dev, mv_module(s.gu_type, 16), "moe_gate_up_g"),
               {M.cache, split.slot_bytes, card.groups, card.ngroups, split.ff, gbpr, split.up_off, card.xa8, K, xs, per, card.h,
                card.grids}, (split.ff + 3) / 4, Wr * s.used, 1, 64);
      L.launch(common("quantize_a8"), {card.h, split.ff, split.ff, Wr * s.used, card.ha8},
               (split.ff / 32 * Wr * s.used + 3) / 4, 1, 1, 64);
      const uint32_t dqk = quant_block_values(s.down_type);
      uint32_t dbpr = split.ff / dqk, stride = (uint32_t)a8_bytes(split.ff);
      L.launch(kernel(card.dev, mv_module(s.down_type, 4), "moe_down_g"),
               {M.cache, split.slot_bytes, card.groups, card.ngroups, E, dbpr, split.down_off, card.ha8, split.ff, stride, card.y,
                card.grids}, (E + 15) / 16, Wr * s.used, 1, 64);
    }
    bf16mv(M.sh_gate, split.ff, E, card.xbf16, nrest, card.shg);
    bf16mv(M.sh_up, split.ff, E, card.xbf16, nrest, card.shu);
    L.launch(q4("swiglu_rows"), {card.shg, card.shu, split.ff, pr, card.shh}, (split.ff + 63) / 64, Wr, 1, 64);
    to_bf16(card.shh, split.ff, nrest, card.xb16, Wr);
    bf16mv(M.sh_down, E, split.ff, card.xb16, nrest, card.s);
    float *p2 = mex2_ + (size_t)c * STEP_MAX_ROWS * E;
    const float *nocpu = nullptr;
    L.launch(q4("moe_combine"), {card.y, card.w, card.slots, card.s, card.rl, nocpu, nmiss, pr, p2}, E / 64, Wr, 1, 64, 1,
             1, (*mevents_)[1 * C + c]);
    exchange(1, mex2_, card.inj[1] + s.hc_lr);
    // The MTP's own final mixer, then the main head (step 5), from its residual R (kept for the next draft step).
    hc_mix(M.mx_norm, M.mx_down, M.mx_up, card.lr, s.hc_lr, pr, Wr);
    matvec(L, card, card.head, card.xa8, card.logits, Wr, nrest);
    uint32_t *ti = mtop_idx_ + (size_t)c * STEP_MAX_ROWS * opt_.candidates;
    float *tv = mtop_val_ + (size_t)c * STEP_MAX_ROWS * opt_.candidates;
    L.launch(common("topk_rows"), {card.logits, card.vocab_n, card.vocab_n, opt_.candidates, card.vocab0, nrest, ti, tv,
                                   mtop_n_ + (size_t)c * STEP_MAX_ROWS}, Wr, 1, 1, 1024);
  }
  L.close();
  if (chain)
    M.chains[W] = std::move(list);
  else
    M.lists[W * 16 + Wr] = std::move(list);
}

// rows[0, nkeep) run the whole layer; src_rows: row r's hidden input, the 4-bit field r.
std::vector<std::vector<Candidate>> Model::run_mtp(const StepIn *rows, uint32_t n, uint32_t nkeep, bool chain,
                                                   uint64_t src_rows) {
  if (!mtp_shape_) throw std::runtime_error("the draft layer is not loaded");
  uint32_t W = 1, Wr = nkeep ? 1 : 0;
  while (W < n) W *= 2;
  while (Wr < nkeep) Wr *= 2;
  if (chain || Wr == W) nkeep = n, Wr = W;  // the rest's rows would be padded to all of them
  mplan_->nrows = n;
  mplan_->step++;
  mplan_->window = 0;
  mplan_->pad = (uint32_t)src_rows;
  mplan_->pad2[0] = (uint32_t)(src_rows >> 32);
  const GgufTensor &te = gguf_.tensor("token_embd.weight");
  auto to_float = ggml_get_type_traits((ggml_type)te.type)->to_float;
  const uint32_t E = mtp_shape_->target.embd;  // a local: the plan's writes below may alias a member
  for (uint32_t r = 0; r < n; r++) {
    mplan_->rows[r] = {rows[r].slot, rows[r].pos, (uint32_t)rows[r].token, STEP_ROW_LOGITS};
    to_float(te.data + (uint64_t)rows[r].token * te.row_bytes(), membed_ + (size_t)r * E, E);
    // The draft layer's rows may sit on an image's tokens at the end of a prompt chunk: it only drafts, so they turn
    // by the offset before the image. The slot's earliest row sets it.
    bool first = true;
    for (uint32_t q = 0; q < n; q++)
      first = first && (q == r || rows[q].slot != rows[r].slot || rows[q].pos > rows[r].pos);
    if (first) set_rope(rows[r].slot, rows[r].pos, false);
  }
  if (Wr < W) {
    *mrest_ = *mplan_;
    mrest_->nrows = nkeep;
  }
  const uint32_t lg = ngroups() - 1, C = last_width();
  for (uint32_t i = 0; i < mevents_->size(); i++) ZE_CHECK(zeEventHostReset((*mevents_)[i]));
  std::vector<ze::List *> lists;
  for (uint32_t c = 0; c < C; c++) {
    Card &card = group_card(lg, c);
    lists.push_back(chain ? card.mtp->chains.at(W).get() : card.mtp->lists.at(W * 16 + Wr).get());
  }
  for (uint32_t c = C; c-- > 0;) lists[c]->execute();
  for (uint32_t c = 0; c < C; c++) lists[c]->synchronize();
  std::vector<std::vector<Candidate>> out(Wr ? nkeep : 0);
  for (uint32_t r = 0; r < out.size(); r++) {
    auto &o = out[r];
    for (uint32_t c = 0; c < C; c++) {
      size_t base = ((size_t)c * STEP_MAX_ROWS + r) * opt_.candidates;
      for (uint32_t i = 0; i < mtop_n_[c * STEP_MAX_ROWS + r]; i++) o.push_back({(int32_t)mtop_idx_[base + i], mtop_val_[base + i]});
    }
    std::sort(o.begin(), o.end(), [](const Candidate &a, const Candidate &b) {
      return a.logit != b.logit ? a.logit > b.logit : a.token < b.token;
    });
    if (o.size() > opt_.candidates) o.resize(opt_.candidates);
  }
  return out;
}

// The catch-up's rows reordered, keep's first: row r of the pass reads card.R row from[order[r]] (order[r] without from).
std::vector<std::vector<Candidate>> Model::catchup(const StepIn *rows, uint32_t n, const std::vector<uint32_t> &keep,
                                                   const uint32_t *from) {
  std::vector<uint32_t> order(keep);
  std::vector<bool> kept(n, false);
  for (uint32_t r : keep) {
    if (r >= n || kept[r]) throw std::runtime_error("a catch-up keeps each of its rows at most once");
    kept[r] = true;
  }
  for (uint32_t r = 0; r < n; r++)
    if (!kept[r]) order.push_back(r);
  std::vector<StepIn> ro(n);
  uint64_t src = 0;
  for (uint32_t r = 0; r < n; r++) {
    ro[r] = rows[order[r]];
    const uint32_t f = from ? from[order[r]] : order[r];
    if (f >= STEP_MAX_ROWS) throw std::runtime_error("a catch-up row reads a row past the last step");
    src |= q_mtp_pack_row(r, f);
  }
  auto out = run_mtp(ro.data(), n, (uint32_t)keep.size(), false, src);
  out.resize(keep.size());
  return out;
}

std::vector<std::vector<Candidate>> Model::mtp_catchup(const StepIn *rows, uint32_t n, const std::vector<uint32_t> &keep,
                                                       const uint32_t *from) {
  // The main model's final residuals of the last step's rows are the hidden inputs: card.R row r (or from[r]).
  if (n == 0 || n > STEP_MAX_ROWS) throw std::runtime_error("a catch-up takes 1 to STEP_MAX_ROWS rows");
  return catchup(rows, n, keep, from);
}

std::vector<std::vector<Candidate>> Model::mtp_target_rows(RowSource source, const StepIn *rows, uint32_t n,
                                                          const std::vector<uint32_t> &keep, const uint32_t *from) {
  if (!n || n > STEP_MAX_ROWS) throw std::invalid_argument("invalid MTP catch-up width");
  if (source == RowSource::decode) {
    for (uint32_t r = 0; r < n; r++) {
      if (from[r] >= plan_->nrows || plan_->rows[from[r]].slot != rows[r].slot ||
          plan_->rows[from[r]].pos != rows[r].pos)
        throw std::invalid_argument("MTP row does not match the last decode pass");
    }
    return mtp_catchup(rows, n, keep, from);
  }
  qwen_family::check_mtp_prompt_rows(pplan_, rows, n, from);
  const size_t H = shape_.hc_dim();
  for (uint32_t r = 0; r < n;) {
    uint32_t end = r + 1;
    while (end < n && from[end] == from[end - 1] + 1) end++;
    for (auto &card : cards_)
      if (card->mtp) card->up->copy(card->R + r * H, card->pc->R + from[r] * H, (end - r) * H * sizeof(float));
    r = end;
  }
  for (auto &card : cards_)
    if (card->mtp) card->up->synchronize();
  return catchup(rows, n, keep, nullptr);
}

std::vector<Candidate> Model::mtp_draft(uint32_t slot, uint32_t pos, int32_t token, uint32_t src_row) {
  StepIn r{slot, pos, token, kNoToken, kNoToken};
  return std::move(run_mtp(&r, 1, 1, true, src_row)[0]);
}

std::vector<std::vector<Candidate>> Model::mtp_drafts(const StepIn *rows, uint32_t n, const uint32_t *src_rows) {
  if (n == 0 || n > STEP_MAX_ROWS) throw std::runtime_error("a draft pass takes 1 to STEP_MAX_ROWS rows");
  uint64_t src = 0;
  for (uint32_t r = 0; r < n; r++) {
    if (src_rows[r] >= STEP_MAX_ROWS) throw std::runtime_error("a draft's source row is past the last pass");
    for (uint32_t q = 0; q < r; q++)
      if (rows[q].slot == rows[r].slot) throw std::runtime_error("a draft pass takes one row a sequence");
    src |= q_mtp_pack_row(r, src_rows[r]);
  }
  return run_mtp(rows, n, n, true, src);
}

void Model::mtp_start(uint32_t slot, uint32_t first) {
  if (!mtp_shape_) return;
  for (auto &card : cards_) {
    if (!card->mtp) continue;
    auto &m = *card->mtp;
    if (m.first_host.at(slot) == first) continue;
    card->up->copy(m.first + slot, &first, 4);
    card->up->synchronize();
    m.first_host[slot] = first;
  }
}

}  // namespace engine::qwen4exp
