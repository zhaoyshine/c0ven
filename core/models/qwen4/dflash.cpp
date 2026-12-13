// The DFlash 2 drafter (docs/MODEL_FILES.md, "The DFlash 2 drafter"; ADR-0050): five Qwen3-shaped layers that read
// the main model's hidden states at five layers and draft a block of positions in one pass. Split by heads and MLP
// rows as the draft layer is (docs/DESIGN.md, section 5), with two exchanges a layer; each slot keeps the drafter's K
// and V of its last DF_RING positions. Its BF16 weights and config are the files as published.
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "ggml-cpu.h"
#include "models/qwen4/model_impl.h"
#include "util/json.h"

namespace engine::qwen4 {

using namespace detail;

namespace {

float bf16f(uint16_t h) {
  uint32_t u = (uint32_t)h << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

// The drafter's model.safetensors: each tensor's absolute byte range, from the file's header (an 8-byte length, then
// JSON). Every tensor the core loads is BF16; the file's others, the candidate selector's, are not read.
struct DfFile {
  struct Fd {
    int v;
    ~Fd() {
      if (v >= 0) ::close(v);
    }
  };
  struct Range {
    uint64_t begin, end;
    std::string dtype;
  };
  std::string path;
  Fd fd;
  std::map<std::string, Range> ranges;

  explicit DfFile(const std::string &dir)
      : path(dir + "/" + kDfWeights), fd{::open(path.c_str(), O_RDONLY | O_CLOEXEC)} {
    if (fd.v < 0) throw std::runtime_error("cannot open " + path);
    uint64_t n = 0;
    if (::pread(fd.v, &n, 8, 0) != 8 || n > (64u << 20)) fail("no safetensors header");
    std::string text(n, '\0');
    if (::pread(fd.v, text.data(), n, 8) != (ssize_t)n) fail("a short safetensors header");
    const Json header = parse_json(text);
    auto check_projection = [&](const std::string &name, uint32_t rows, uint32_t cols) {
      const Json *tensor = header.find(name);
      if (!tensor) return;  // tensor() reports missing weights when requested.
      const Json *shape = tensor->find("shape");
      if (shape && shape->kind == Json::Kind::Array && shape->array.size() == 2 &&
          shape->array[0].kind == Json::Kind::Number && shape->array[0].number == rows &&
          shape->array[1].kind == Json::Kind::Number && shape->array[1].number == cols) return;

      std::ostringstream error;
      error << name << " has shape ";
      if (!shape || shape->kind != Json::Kind::Array) {
        error << (shape ? "<not an array>" : "<missing>");
      } else {
        error << '[';
        error.precision(17);
        for (size_t i = 0; i < shape->array.size(); i++) {
          if (i) error << ',';
          if (shape->array[i].kind == Json::Kind::Number) error << shape->array[i].number;
          else error << "<not a number>";
        }
        error << ']';
      }
      error << ", required [" << rows << ',' << cols << ']';
      fail(error.str());
    };
    for (uint32_t l = 0; l < DF_LAYERS; l++) {
      const std::string p = "layers." + std::to_string(l) + ".";
      check_projection(p + "self_attn.q_proj.weight", DF_H * DF_D, DF_EMBD);
      check_projection(p + "self_attn.k_proj.weight", DF_KV * DF_D, DF_EMBD);
      check_projection(p + "self_attn.v_proj.weight", DF_KV * DF_D, DF_EMBD);
      check_projection(p + "self_attn.o_proj.weight", DF_EMBD, DF_H * DF_D);
      check_projection(p + "mlp.gate_proj.weight", DF_FF, DF_EMBD);
      check_projection(p + "mlp.up_proj.weight", DF_FF, DF_EMBD);
      check_projection(p + "mlp.down_proj.weight", DF_EMBD, DF_FF);
    }
    for (const auto &[name, t] : header.object) {
      if (name == "__metadata__") continue;
      const Json &off = t.at("data_offsets");
      if (off.array.size() != 2) fail(name + " has no data_offsets pair");
      ranges[name] = {8 + n + (uint64_t)off.array[0].number, 8 + n + (uint64_t)off.array[1].number,
                      t.at("dtype").string};
    }
  }
  [[noreturn]] void fail(const std::string &what) const { throw std::runtime_error(path + ": " + what); }

  // The tensor's `elements` BF16 words.
  std::vector<uint16_t> tensor(const std::string &name, size_t elements) const {
    auto it = ranges.find(name);
    if (it == ranges.end()) fail("no tensor " + name);
    const auto &[begin, end, dtype] = it->second;
    if (dtype != "BF16") fail(name + " is " + dtype + ", not BF16");
    if (end - begin != elements * 2) fail("the DFlash 2 tensor " + name + " has the wrong size");
    std::vector<uint16_t> v(elements);
    size_t got = 0;
    while (got < elements * 2) {
      ssize_t r = ::pread(fd.v, reinterpret_cast<uint8_t *>(v.data()) + got, elements * 2 - got, (off_t)(begin + got));
      if (r <= 0) fail("a short read of " + name);
      got += (size_t)r;
    }
    ::posix_fadvise(fd.v, (off_t)begin, (off_t)(end - begin), POSIX_FADV_DONTNEED);  // read once a load (ADR-0032)
    return v;
  }
};

}  // namespace

std::vector<uint16_t> read_df_tensor(const std::string &dir, const std::string &name, size_t elements) {
  return DfFile(dir).tensor(name, elements);
}

DfConfig read_df_config(const std::string &dir) {
  const std::string path = dir + "/" + kDfConfig;
  std::ifstream f(path);
  if (!f) throw std::runtime_error(path + " is missing");
  const Json config = parse_json(std::string(std::istreambuf_iterator<char>(f), {}));
  // The values a key holds: config.json's top level, dflash_config's and rope_parameters' together.
  std::map<std::string, std::vector<double>> kv;
  auto add = [&](const Json &obj) {
    for (const auto &[key, v] : obj.object) {
      if (v.kind == Json::Kind::Number) kv[key] = {v.number};
      if (v.kind == Json::Kind::Array)
        for (const Json &x : v.array)
          if (x.kind == Json::Kind::Number) kv[key].push_back(x.number);
    }
  };
  add(config);
  add(config.at("dflash_config"));
  add(config.at("rope_parameters"));
  auto one = [&](const char *key) {
    auto it = kv.find(key);
    if (it == kv.end() || it->second.size() != 1) throw std::runtime_error(path + ": no single value for " + key);
    return it->second[0];
  };
  const double hidden = one("hidden_size");
  if (hidden != DF_EMBD) throw std::runtime_error(path + ": unsupported DFlash 2 hidden_size");
  auto check = [&](const char *key, double expected) {
    if (one(key) != expected) throw std::runtime_error(path + ": " + key + " differs from the compiled drafter");
  };
  check("num_hidden_layers", DF_LAYERS);
  check("num_attention_heads", DF_H);
  check("num_key_value_heads", DF_KV);
  check("head_dim", DF_D);
  check("intermediate_size", DF_FF);
  check("conv_group_size", DF_GROUP);
  check("sliding_window", DF_WINDOW);
  check("rope_theta", DF_ROPE_BASE);
  check("block_size", STEP_MAX_RUN);
  check("conv_kernel_size", 2);
  if ((float)one("rms_norm_eps") != DF_EPS) throw std::runtime_error("DFlash 2's rms_norm_eps differs from this build's");
  DfConfig c{};
  c.embd = (uint32_t)hidden;
  c.heads = (uint32_t)one("num_attention_heads");
  c.kv_heads = (uint32_t)one("num_key_value_heads");
  c.ff = (uint32_t)one("intermediate_size");
  c.rope_base = (float)one("rope_theta");
  const double mask = one("mask_token_id");
  if (!(mask >= 0 && mask <= INT32_MAX && mask == std::trunc(mask)))
    throw std::runtime_error(path + ": mask_token_id must be a non-negative integer");
  c.mask_token = (int32_t)mask;
  if (const Json *causal = config.find("is_causal")) {
    if (causal->kind != Json::Kind::Bool) throw std::runtime_error(path + ": is_causal must be a boolean");
    c.is_causal = causal->boolean;
  }
  const auto &t = kv["target_layer_ids"];
  if (t.size() != DF_LAYERS) throw std::runtime_error(path + ": target_layer_ids is not one layer for each of its own");
  for (uint32_t k = 0; k < DF_LAYERS; k++) {
    if (!(t[k] >= 0 && t[k] < UINT32_MAX && t[k] == std::trunc(t[k])) || (k && t[k] <= t[k - 1]))
      throw std::runtime_error(path + ": target_layer_ids must be increasing non-negative integers");
    c.attention_inputs[k] = (uint32_t)t[k] + 1;
  }
  return c;
}

void DfConfig::check_target_layers(uint32_t layers) const {
  for (uint32_t input : attention_inputs)
    if (input >= layers)
      throw std::runtime_error("DFlash 2 needs the mixer after target layer " + std::to_string(input - 1) +
                               "; the model has " + std::to_string(layers) + " layers");
}

bool is_dflash_dir(const std::string &dir) {
  if (::access((dir + "/" + kDfWeights).c_str(), R_OK) == 0 && ::access((dir + "/" + kDfConfig).c_str(), R_OK) == 0)
    return true;
  if (::access((dir + "/dflash-manifest.json").c_str(), R_OK) == 0)
    throw std::runtime_error(dir + " holds DFlash 2 split into one file a tensor, which is no longer read: put the "
                                   "drafter's model.safetensors and config.json there (docs/MODEL_FILES.md)");
  return false;
}

void Model::init_dflash() {
  dfc_ = read_df_config(opt_.draft_dir);
  df_vocab_ = DraftVocab::read(opt_.draft_dir, shape_.vocab);
  if (shape_.embd != dfc_.embd)
    throw std::runtime_error("DFlash 2 reads hidden states of " + std::to_string(dfc_.embd) +
                             " values; the model's are " + std::to_string(shape_.embd));
  if (dfc_.heads % ncards_ || dfc_.kv_heads % ncards_ || dfc_.ff % ncards_)
    throw std::runtime_error("DFlash 2 does not split over these cards");
  dfc_.check_target_layers(shape_.layers);
  if (dfc_.mask_token < 0 || (uint32_t)dfc_.mask_token >= shape_.vocab)
    throw std::runtime_error("DFlash 2's mask token is outside the model's vocabulary");
  df_on_ = true;
  dfcplan_ = static_cast<DraftPlan *>(rt_->alloc_host(sizeof(DraftPlan)));
  dfbplan_ = static_cast<DraftPlan *>(rt_->alloc_host(sizeof(DraftPlan)));
  std::memset(dfcplan_, 0, sizeof(DraftPlan));
  std::memset(dfbplan_, 0, sizeof(DraftPlan));
  dfembed_ = static_cast<float *>(rt_->alloc_host(STEP_MAX_ROWS * dfc_.embd * 4));
  dfex_ = static_cast<float *>(rt_->alloc_host((size_t)2 * DF_LAYERS * ncards_ * STEP_MAX_ROWS * dfc_.embd * 4));
  dtop_idx_ = static_cast<uint32_t *>(rt_->alloc_host((size_t)ncards_ * STEP_MAX_ROWS * opt_.candidates * 4));
  dtop_val_ = static_cast<float *>(rt_->alloc_host((size_t)ncards_ * STEP_MAX_ROWS * opt_.candidates * 4));
  dtop_n_ = static_cast<uint32_t *>(rt_->alloc_host(ncards_ * STEP_MAX_ROWS * 4));
  // The exchanges' events, then one a card: its context pass is done (each list runs on a queue of its own).
  devents_ = std::make_unique<ze::EventPool>(*rt_, (2 * DF_LAYERS + 1) * ncards_);
  const size_t pf = (size_t)PROMPT_MAX_RUNS * STEP_MAX_RUN * DF_FEAT * 2;
  pfeat_ = static_cast<uint16_t *>(rt_->alloc_host(pf));
  std::memset(pfeat_, 0, pf);
  dffirst_.assign(opt_.slots, 0);
}

void Model::load_dflash(Card &card) {
  const std::string dir = opt_.draft_dir;
  card.df = std::make_unique<DfCard>();
  DfCard &D = *card.df;
  const uint32_t c = card.c, C = ncards_, E = dfc_.embd;
  D.vocab = df_vocab_.slice(card.vocab0, card.vocab_n);
  if (!df_vocab_.ids.empty() && D.vocab.count)
    D.token_ids = upload<uint32_t>(card, df_vocab_.ids.data() + D.vocab.offset, D.vocab.count * sizeof(uint32_t));
  D.nq = dfc_.heads / C;
  D.nkv = dfc_.kv_heads / C;
  D.ff = dfc_.ff / C;
  auto dev16 = [&](const std::vector<uint16_t> &v) { return upload<uint16_t>(card, v.data(), v.size() * 2); };
  auto devf = [&](const std::vector<uint16_t> &h) {
    std::vector<float> f(h.size());
    for (size_t i = 0; i < h.size(); i++) f[i] = bf16f(h[i]);
    return upload<float>(card, f.data(), f.size() * 4);
  };
  const DfFile file(dir);
  auto tensor = [&](const std::string &n, size_t el) { return file.tensor(n, el); };
  auto rows = [&](const std::vector<uint16_t> &w, size_t K, size_t r0, size_t n) {
    return std::vector<uint16_t>(w.begin() + r0 * K, w.begin() + (r0 + n) * K);
  };
  auto cols = [&](const std::vector<uint16_t> &w, size_t nrows, size_t K, size_t k0, size_t n) {
    std::vector<uint16_t> v(nrows * n);
    for (size_t r = 0; r < nrows; r++) std::memcpy(&v[r * n], &w[r * K + k0], n * 2);
    return v;
  };
  const size_t qd = (size_t)D.nq * DF_D, kd = (size_t)D.nkv * DF_D;
  D.fc = dev16(tensor("fc.weight", (size_t)E * DF_FEAT));
  D.hnorm = devf(tensor("hidden_norm.weight", E));
  D.norm = devf(tensor("norm.weight", E));
  for (uint32_t l = 0; l < DF_LAYERS; l++) {
    DfCard::Layer &Ly = D.layers[l];
    const std::string p = "layers." + std::to_string(l) + ".";
    Ly.in_norm = devf(tensor(p + "input_layernorm.weight", E));
    Ly.post_norm = devf(tensor(p + "post_attention_layernorm.weight", E));
    Ly.qn = devf(tensor(p + "self_attn.q_norm.weight", DF_D));
    Ly.kn = devf(tensor(p + "self_attn.k_norm.weight", DF_D));
    // q, k and v as one product's rows, and gate and up: a row's sums do not depend on the rows beside it.
    auto join = [](std::vector<std::vector<uint16_t>> parts) {
      std::vector<uint16_t> v;
      for (auto &p : parts) v.insert(v.end(), p.begin(), p.end());
      return v;
    };
    Ly.qkv = dev16(join({rows(tensor(p + "self_attn.q_proj.weight", (size_t)dfc_.heads * DF_D * E), E, c * qd, qd),
                         rows(tensor(p + "self_attn.k_proj.weight", (size_t)dfc_.kv_heads * DF_D * E), E, c * kd, kd),
                         rows(tensor(p + "self_attn.v_proj.weight", (size_t)dfc_.kv_heads * DF_D * E), E, c * kd, kd)}));
    Ly.o = dev16(cols(tensor(p + "self_attn.o_proj.weight", (size_t)E * dfc_.heads * DF_D), E, dfc_.heads * DF_D, c * qd, qd));
    Ly.gu = dev16(join({rows(tensor(p + "mlp.gate_proj.weight", (size_t)dfc_.ff * E), E, (size_t)c * D.ff, D.ff),
                        rows(tensor(p + "mlp.up_proj.weight", (size_t)dfc_.ff * E), E, (size_t)c * D.ff, D.ff)}));
    Ly.down = dev16(cols(tensor(p + "mlp.down_proj.weight", (size_t)E * dfc_.ff), E, dfc_.ff, (size_t)c * D.ff, D.ff));
    Ly.abase = devf(tensor(p + "attention_conv.base_kernel", 4 * E));
    Ly.akp = dev16(tensor(p + "attention_conv.kernel_projection.weight", (size_t)DF_KP * E));
    Ly.mbase = devf(tensor(p + "mlp_conv.base_kernel", 4 * E));
    Ly.mkp = dev16(tensor(p + "mlp_conv.kernel_projection.weight", (size_t)DF_KP * E));
    const size_t ring = (size_t)opt_.slots * DF_RING * kd * sizeof(uint16_t);
    Ly.rk = upload<uint16_t>(card, nullptr, ring);
    Ly.rv = upload<uint16_t>(card, nullptr, ring);
  }
  constexpr size_t W = STEP_MAX_ROWS;
  auto fbuf = [&](size_t n) { return upload<float>(card, nullptr, W * n * 4); };
  // The bf16 rows mv_xmx_bf16 reads are zeroed once: it reads whole tiles of 8, also past a pass's rows.
  auto bbuf = [&](size_t n) {
    std::vector<uint16_t> z(W * n, 0);
    return upload<uint16_t>(card, z.data(), z.size() * 2);
  };
  D.feat = bbuf(DF_FEAT);
  D.ctx = fbuf(E);
  D.ctxb = bbuf(E);
  D.h = fbuf(E);
  D.x = fbuf(E);
  D.xb = bbuf(E);
  D.xc = fbuf(E);
  D.xcb = bbuf(E);
  D.dyn = fbuf(DF_KP);
  D.qkv = fbuf(qd + 2 * kd);
  D.q = fbuf(qd);
  // df_attn's splits: [row][query head][DF_SPLITS][DF_D + 2] (kernels/models/qwen4/dflash.cl).
  D.part = fbuf(D.nq * DF_SPLITS * DF_PART);
  D.o = fbuf(qd);
  D.ob = bbuf(qd);
  D.gu = fbuf(2 * D.ff);
  D.gub = bbuf(D.ff);
  D.hn = fbuf(E);
  D.cplan = upload<DraftPlan>(card, nullptr, sizeof(DraftPlan));
  D.bplan = upload<DraftPlan>(card, nullptr, sizeof(DraftPlan));
}

// A context pass of W rows (the last decode step's features into each slot's ring) or, with block, a block pass of W
// rows whose head reads Wh of them (each block's rows after its first; the first's logits are the decode step's).
void Model::record_df(Card &card, uint32_t W, bool block, uint32_t Wh) {
  DfCard &D = *card.df;
  auto list = std::make_unique<ze::List>(*rt_, card.c, ze::List::regular);
  ze::List &L = *list;
  const uint32_t c = card.c, C = ncards_, E = dfc_.embd;
  auto df = [&](const char *name) { return kernel(c, shape_.module("dflash"), name); };
  auto common = [&](const char *name) { return kernel(c, rows_module("common", W), name); };
  const uint32_t zero = 0, nq = D.nq, nkv = D.nkv, qd = nq * DF_D, kd = nkv * DF_D;
  const float one = 1.0f;
  DraftPlan *pl = block ? D.bplan : D.cplan;
  const uint32_t *nrows = &pl->nrows;
  uint16_t *no_yb = nullptr;
  // The BF16 products on the XMX units with bf16 activations (xb: STEP_MAX_ROWS rows of K), K split in 4, as the draft
  // layer's.
  auto bf16mv = [&](const uint16_t *Wt, uint32_t rows, uint32_t K, const uint16_t *xb, float *y,
                    ze_event_handle_t signal = nullptr) {
    if (opt_.trace) L.label("mv_xmx_bf16 " + std::to_string(rows) + "x" + std::to_string(K));
    L.launch(common("mv_xmx_bf16"), {Wt, rows, K, K, xb, nrows, y, rows, zero, one, rows, 4u, no_yb},
             (rows + 15) / 16, 1, 1, 16 * 4, 1, 1, signal);
  };
  L.copy(pl, block ? dfbplan_ : dfcplan_, sizeof(DraftPlan));
  if (!block) {
    // The context: fc and its norm, then each layer's keys and values of it (the layers' inputs never see it).
    bf16mv(D.fc, E, DF_FEAT, D.feat, D.ctx);
    float *no_out = nullptr;
    L.launch(df("df_norm"), {D.ctx, D.hnorm, pl, no_out, D.ctxb}, W, 1, 1, 256);
    const float *no_q = nullptr;
    float *no_qout = nullptr;
    const uint32_t kvd = 2 * kd;
    for (uint32_t l = 0; l < DF_LAYERS; l++) {
      DfCard::Layer &Ly = D.layers[l];
      bf16mv(Ly.qkv + (size_t)qd * E, kvd, E, D.ctxb, D.qkv);  // k and v
      L.launch(df("df_prep"), {no_q, D.qkv, D.qkv + kd, kvd, no_qout, Ly.qn, Ly.kn, zero, nkv, Ly.rk, Ly.rv, pl}, nkv,
               W, 1, DF_D);
    }
    L.signal((*devents_)[2 * DF_LAYERS * C + c]);
    L.close();
    D.ctx_lists[W] = std::move(list);
    return;
  }
  const uint32_t key = df_key(W, Wh);
  if (opt_.trace) {
    D.trace[key] = static_cast<uint64_t *>(rt_->alloc_host(8192 * 8));
    L.trace(D.trace[key], 8192);
  }
  L.wait({(*devents_)[2 * DF_LAYERS * C + c]});  // the ring holds the context's keys and values
  L.copy(D.h, dfembed_, (size_t)W * E * 4);
  // Exchange x, as the draft layer's: each card's product writes its partial sums into its block of dfex_ in host
  // memory and signals; each card waits for the other's, then adds both. With peer access, from 2 rows, as the decode
  // step's: the product writes into the card's block of xp (two exchanges' worth, used in turn), which is copied to
  // the same block of the other card's.
  uint32_t x = 0;
  const bool peer = p2p_ && W > 1;
  auto partial = [&](uint32_t ex, uint32_t from) {
    if (peer) return cards_[c]->xp + ((size_t)(ex % 2) * C + from) * STEP_MAX_ROWS * E;
    return dfex_ + ((size_t)ex * C + from) * STEP_MAX_ROWS * E;
  };
  auto event = [&]() { return C > 1 && !peer ? (*devents_)[x * C + c] : nullptr; };
  auto send = [&]() {
    if (!peer) return;
    float *to = cards_[1 - c]->xp + ((size_t)(x % 2) * C + c) * STEP_MAX_ROWS * E;
    L.copy(to, partial(x, c), (size_t)W * E * 4, (*devents_)[x * C + c]);
  };
  auto exchange = [&](const float *base) {
    send();
    if (C > 1) L.wait({(*devents_)[x * C + (1 - c)]});
    L.launch(df("df_finish"), {partial(x, 0), C, D.dyn, base, pl, D.h}, E / 64, W, 1, 64);
    x++;
  };
  const uint32_t qkvd = qd + 2 * kd;
  for (uint32_t l = 0; l < DF_LAYERS; l++) {
    DfCard::Layer &Ly = D.layers[l];
    // Attention: the norm, the convolution before it, q k v, the queries and keys normed and turned, the block's
    // keys and values into the ring, attention over the ring, o; then the convolution after it.
    L.launch(df("df_norm"), {D.h, Ly.in_norm, pl, D.x, D.xb}, W, 1, 1, 256);
    bf16mv(Ly.akp, DF_KP, E, D.xb, D.dyn);
    L.launch(df("df_conv"), {D.x, D.dyn, Ly.abase, pl, D.xc, D.xcb}, E / 64, W, 1, 64);
    bf16mv(Ly.qkv, qkvd, E, D.xcb, D.qkv);
    L.launch(df("df_prep"), {D.qkv, D.qkv + qd, D.qkv + qd + kd, qkvd, D.q, Ly.qn, Ly.kn, nq, nkv, Ly.rk, Ly.rv, pl},
             nq + nkv, W, 1, DF_D);
    L.launch(df("df_attn"), {D.q, Ly.rk, Ly.rv, nq, nkv, pl, D.part}, nq / DF_ATTN_HEADS, W, DF_SPLITS, DF_D);
    L.launch(df("df_merge"), {nq, pl, D.part, D.o, D.ob}, nq, W, 1, DF_D);
    bf16mv(Ly.o, E, qd, D.ob, partial(x, c), event());
    exchange(Ly.abase);
    // The MLP, between its own convolutions.
    L.launch(df("df_norm"), {D.h, Ly.post_norm, pl, D.x, D.xb}, W, 1, 1, 256);
    bf16mv(Ly.mkp, DF_KP, E, D.xb, D.dyn);
    L.launch(df("df_conv"), {D.x, D.dyn, Ly.mbase, pl, D.xc, D.xcb}, E / 64, W, 1, 64);
    bf16mv(Ly.gu, 2 * D.ff, E, D.xcb, D.gu);
    L.launch(df("df_swiglu"), {D.gu, D.ff, pl, D.gub}, (D.ff + 63) / 64, W, 1, 64);
    bf16mv(Ly.down, E, D.ff, D.gub, partial(x, c), event());
    exchange(Ly.mbase);
  }
  // The final norm of the rows the head reads, packed from row 0; then the main model's head and their largest logits.
  const uint32_t *nhead = &pl->nhead;
  auto head = [&](const char *name) { return kernel(c, rows_module("common", Wh), name); };
  L.launch(df("df_norm_head"), {D.h, D.norm, pl, D.hn}, W, 1, 1, 256);
  const uint32_t units = E / 32 * Wh, gs = E;
  L.launch(head("quantize_a8"), {D.hn, gs, gs, Wh, card.xa8}, (units + 3) / 4, 1, 1, 64);
  if (df_vocab_.ids.empty()) {
    matvec(L, card, card.head, card.xa8, card.logits, Wh, nhead);
  } else if (D.vocab.count) {
    const auto &m = card.head;
    const uint32_t lanes = lanes_for(m.type, m.K), group = 4 * (16 / lanes);
    L.launch(kernel(c, mv_module(m.type, lanes, Wh), "matvec_indexed"),
             {m.p, m.rows, m.bpr, card.xa8, m.K, (uint32_t)a8_bytes(m.K), nhead, card.logits, card.vocab_n,
              card.grids, D.token_ids, card.vocab0, D.vocab.count}, (D.vocab.count + group - 1) / group, 1, 1, 64);
  }
  uint32_t *ti = dtop_idx_ + (size_t)c * STEP_MAX_ROWS * opt_.candidates;
  float *tv = dtop_val_ + (size_t)c * STEP_MAX_ROWS * opt_.candidates;
  L.launch(head("topk_rows"), {card.logits, card.vocab_n, D.vocab.count, opt_.candidates, D.vocab.offset, nhead, ti, tv,
                               dtop_n_ + (size_t)c * STEP_MAX_ROWS},
           Wh, 1, 1, 1024);
  L.close();
  D.block_lists[key] = std::move(list);
}

DfCandidates Model::df_pass(const StepIn *ctx, uint32_t nctx, const DfBlock *blocks, uint32_t nblocks) {
  if (!df_on_) throw std::runtime_error("DFlash 2 is not loaded");
  if (nctx > STEP_MAX_ROWS) throw std::runtime_error("a context pass takes at most STEP_MAX_ROWS rows");
  dfcplan_->nrows = nctx;
  for (uint32_t r = 0; r < nctx; r++) {
    if (ctx[r].slot >= opt_.slots) throw std::runtime_error("slot out of range");
    dfcplan_->rows[r] = {ctx[r].slot, ctx[r].pos, 0, 0, 0, DRAFT_NO_HEAD, {0, 0}};
  }
  return df_submit(blocks, nblocks);
}

DfCandidates Model::df_pass_rows(TargetRows view, std::span<const ConfirmedRun> runs,
                                 std::span<const DfBlock> blocks) {
  std::array<qwen_family::DfUpload, PROMPT_MAX_RUNS> uploads;
  const uint32_t n = df_context_plan(*dfcplan_, view, runs, *plan_, pplan_, uploads);
  for (uint32_t i = 0; i < n; i++) {
    const auto [src, dst, count] = uploads[i];
    for (auto &card : cards_)
      card->up->copy(card->df->feat + (size_t)dst * DF_FEAT, pfeat_ + (size_t)src * DF_FEAT,
                     (size_t)count * DF_FEAT * 2);
  }
  if (n)
    for (auto &card : cards_) card->up->synchronize();
  return df_submit(blocks.data(), (uint32_t)blocks.size());
}

DfCandidates Model::df_submit(const DfBlock *blocks, uint32_t nblocks) {
  const uint32_t nctx = dfcplan_->nrows;
  uint32_t nb = 0;
  for (uint32_t b = 0; b < nblocks; b++) {
    if (blocks[b].n == 0 || blocks[b].slot >= opt_.slots) throw std::runtime_error("a block is empty or past the slots");
    if (blocks[b].n > STEP_MAX_RUN) throw std::runtime_error("a block takes at most STEP_MAX_RUN rows");
    for (uint32_t q = 0; q < b; q++)
      if (blocks[q].slot == blocks[b].slot) throw std::runtime_error("a pass takes one block a sequence");
    nb += blocks[b].n;
  }
  if (nb > STEP_MAX_ROWS) throw std::runtime_error("a pass's blocks take at most STEP_MAX_ROWS rows");
  auto width = [](uint32_t n) {
    uint32_t W = 1;
    while (W < n) W *= 2;
    return W;
  };
  if (nb) {
    const GgufTensor &te = gguf_.tensor("token_embd.weight");
    auto to_float = ggml_get_type_traits((ggml_type)te.type)->to_float;
    uint32_t r = 0, h = 0;
    for (uint32_t b = 0; b < nblocks; b++) {
      const DfBlock &bk = blocks[b];
      for (uint32_t j = 0; j < bk.n; j++, r++) {
        const uint32_t pos = bk.pos + j;
        uint32_t lo = std::max(dffirst_[bk.slot], pos + 1 > DF_WINDOW ? pos + 1 - DF_WINDOW : 0u);
        lo = std::min(lo, bk.pos);
        dfbplan_->rows[r] = {bk.slot, pos, r - j, bk.n, lo, j == 0 ? DRAFT_NO_HEAD : h++, {0, 0}};
        const int32_t tok = j == 0 ? bk.token : dfc_.mask_token;
        to_float(te.data + (uint64_t)tok * te.row_bytes(), dfembed_ + (size_t)r * dfc_.embd, dfc_.embd);
      }
    }
    dfbplan_->nrows = nb;
    dfbplan_->nhead = nb - nblocks;
    dfbplan_->causal = dfc_.is_causal ? 1u : 0u;
  }
  for (uint32_t i = 0; i < devents_->size(); i++) ZE_CHECK(zeEventHostReset((*devents_)[i]));
  if (!nctx)
    for (uint32_t c = 0; c < ncards_; c++) ZE_CHECK(zeEventHostSignal((*devents_)[2 * DF_LAYERS * ncards_ + c]));
  const uint32_t ctx_width = width(nctx);
  const uint32_t block_key = nb ? df_key(width(nb), width(std::max(nb - nblocks, 1u))) : 0;
  const auto ctx_list = [&](uint32_t c) -> ze::List & { return *cards_[c]->df->ctx_lists.at(ctx_width); };
  const auto block_list = [&](uint32_t c) -> ze::List & {
    DfCard &d = *cards_[c]->df;
    d.last = block_key;
    return *d.block_lists.at(d.last);
  };
  qwen_family::df_execute(ncards_, nctx, nb, ctx_list, block_list);
  std::vector<std::vector<std::vector<Candidate>>> out(nblocks);
  uint32_t r = 0;  // the head's rows
  for (uint32_t b = 0; b < nblocks; b++) {
    out[b].resize(blocks[b].n - 1);
    for (uint32_t j = 1; j < blocks[b].n; j++, r++) {
      auto &o = out[b][j - 1];
      for (uint32_t c = 0; c < ncards_; c++) {
        size_t base = ((size_t)c * STEP_MAX_ROWS + r) * opt_.candidates;
        for (uint32_t i = 0; i < dtop_n_[c * STEP_MAX_ROWS + r]; i++)
          o.push_back({(int32_t)df_vocab_.token(dtop_idx_[base + i]), dtop_val_[base + i]});
      }
      std::sort(o.begin(), o.end(), [](const Candidate &a, const Candidate &b) {
        return a.logit != b.logit ? a.logit > b.logit : a.token < b.token;
      });
      if (o.size() > opt_.candidates) o.resize(opt_.candidates);
    }
  }
  return out;
}

void Model::df_context_prompt(const StepIn *rows, uint32_t n, uint32_t end) {
  if (!df_on_) throw std::runtime_error("DFlash 2 is not loaded");
  if (n == 0 || n > STEP_MAX_RUN) throw std::runtime_error("a prompt context takes 1 to STEP_MAX_RUN rows");
  // The run that ends at row end: p_df_feat kept its last rows' features.
  for (uint32_t r = 0; r < PROMPT_MAX_RUNS; r++) {
    const PromptPlan &pp = pplan_[1 + r];
    if (pp.n == 0 || pp.row0 + pp.n != end) continue;
    // Only the run's rows in its last chunk have features: a shorter run gives fewer context rows.
    const uint32_t m = std::min<uint32_t>(pp.n, STEP_MAX_RUN);
    if (n > m) {
      rows += n - m;
      n = m;
    }
    const uint16_t *src = pfeat_ + ((size_t)r * STEP_MAX_RUN + m - n) * DF_FEAT;
    for (auto &card : cards_) card->up->copy(card->df->feat, src, (size_t)n * DF_FEAT * 2);
    for (auto &card : cards_) card->up->synchronize();
    df_pass(rows, n, nullptr, 0);
    return;
  }
  throw std::runtime_error("no prompt run ends at that row");
}

void Model::df_start(uint32_t slot, uint32_t first) {
  if (!df_on_ || slot >= opt_.slots) throw std::runtime_error("no such DFlash 2 slot");
  dffirst_[slot] = first;
}

std::vector<TraceRow> Model::df_trace(uint32_t c) const {
  const DfCard *D = df_on_ ? cards_.at(c)->df.get() : nullptr;
  if (!D || !D->trace.count(D->last)) return {};
  return trace_rows(*D->block_lists.at(D->last), D->trace.at(D->last), rt_->cards()[c]);
}

std::vector<uint16_t> Model::df_features(uint32_t row) {
  if (!df_on_ || row >= STEP_MAX_ROWS) throw std::runtime_error("no such DFlash 2 features");
  std::vector<uint16_t> v(DF_FEAT);
  Card &card = *cards_[0];
  card.up->copy(v.data(), card.df->feat + (size_t)row * DF_FEAT, DF_FEAT * 2);
  card.up->synchronize();
  return v;
}

std::vector<float> Model::df_hidden() {
  if (!df_on_) throw std::runtime_error("DFlash 2 is not loaded");
  std::vector<float> v((size_t)STEP_MAX_ROWS * dfc_.embd);
  Card &card = *cards_[0];
  card.up->copy(v.data(), card.df->hn, v.size() * 4);
  card.up->synchronize();
  return v;
}

}  // namespace engine::qwen4
