// The raw MTP layer: weights, per-slot KV and recorded lists for catch-up and chained proposals.
// Cell i pairs the target's final residual at i with the token at i + 1 to predict the token at i + 2.
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "ggml-cpu.h"
#include "load/runs.h"
#include "models/qwen4exp/alchemist/bf16_hpg.h"
#include "models/qwen4exp/alchemist/pref.h"
#include "models/qwen4exp/model_impl.h"
#include "util/cache_dir.h"

namespace engine::qwen4exp {

using namespace detail;

namespace {

float bf16f(uint16_t h) {
  uint32_t u = (uint32_t)h << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

// FNV-1a over bytes, then over 8-byte words for bulk data: a key and an integrity check, not a cryptographic hash.
uint64_t fnv(const void *p, size_t n, uint64_t h = 1469598103934665603ull) {
  const uint8_t *b = static_cast<const uint8_t *>(p);
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    uint64_t w;
    std::memcpy(&w, b + i, 8);
    h = (h ^ w) * 1099511628211ull;
  }
  for (; i < n; i++) h = (h ^ b[i]) * 1099511628211ull;
  return h;
}

// The cache of a card's quantised draft experts (ENGINE_CACHE_DIR): a header, then the card's slots exactly as
// uploaded. Bump the version when the quantisation, the runs layout or ggml's quantiser changes what is written.
struct CacheHeader {
  char magic[8];
  uint64_t key, payload_bytes, payload_hash;
};
constexpr char CACHE_MAGIC[8] = {'F', 'N', 'M', 'T', 'P', 'X', '0', '1'};

bool read_all(int fd, void *p, size_t n) {
  for (size_t got = 0; got < n;) {
    ssize_t k = ::read(fd, static_cast<uint8_t *>(p) + got, n - got);
    if (k <= 0) return false;
    got += (size_t)k;
  }
  return true;
}

bool write_all(int fd, const void *p, size_t n) {
  for (size_t put = 0; put < n;) {
    ssize_t k = ::write(fd, static_cast<const uint8_t *>(p) + put, n - put);
    if (k <= 0) return false;
    put += (size_t)k;
  }
  return true;
}

// The key: what is written (type, cards, card, sizes) and what it is made from (the MTP directory's manifest, which
// holds each tensor's sha256; without one, the expert tensors' sizes and times).
uint64_t cache_key(const std::string &dir, const std::string &what) {
  uint64_t h = fnv(what.data(), what.size());
  std::string manifest = dir + "/mtp-manifest.json";
  int fd = ::open(manifest.c_str(), O_RDONLY | O_CLOEXEC);
  struct stat st {};
  if (fd >= 0 && ::fstat(fd, &st) == 0) {
    std::string m((size_t)st.st_size, '\0');
    if (read_all(fd, m.data(), m.size())) h = fnv(m.data(), m.size(), h);
    ::close(fd);
    return h;
  }
  if (fd >= 0) ::close(fd);
  for (const char *n : {"mtp.layers.0.mlp.experts.gate_up_proj", "mtp.layers.0.mlp.experts.down_proj"}) {
    if (::stat((dir + "/" + n).c_str(), &st) != 0) continue;
    uint64_t v[3] = {(uint64_t)st.st_size, (uint64_t)st.st_mtim.tv_sec, (uint64_t)st.st_mtim.tv_nsec};
    h = fnv(v, sizeof v, h);
  }
  return h;
}

}  // namespace


// One tensor of the MTP directory, BF16, as raw words.
static std::vector<uint16_t> mtp_tensor(const std::string &dir, const std::string &name, size_t elements) {
  std::string path = dir + "/" + name;
  int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) throw std::runtime_error("cannot open the MTP tensor " + path);
  std::vector<uint16_t> v(elements);
  size_t got = 0;
  while (got < elements * 2) {
    ssize_t n = ::read(fd, reinterpret_cast<uint8_t *>(v.data()) + got, elements * 2 - got);
    if (n <= 0) break;
    got += (size_t)n;
  }
  ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);  // read once a load: its pages back to the host (ADR-0032)
  ::close(fd);
  if (got != elements * 2) throw std::runtime_error("the MTP tensor " + name + " is short");
  return v;
}

void Model::load_mtp(Card &card) {
  const std::string dir = opt_.draft_dir;
  const auto &s = *mtp_shape_;
  const auto &split = mtp_split_;
  card.mtp = std::make_unique<MtpCard>();
  MtpCard &M = *card.mtp;
  const uint32_t c = card.c, C = card.C, E = s.target.embd, ff = split.ff, f0 = c * ff;
  const uint32_t q0 = c * split.nq, kv0 = c * split.nkv;
  auto dev16 = [&](const std::vector<uint16_t> &v) { return upload<uint16_t>(card, v.data(), v.size() * 2); };
  auto devf = [&](const std::vector<float> &v) { return upload<float>(card, v.data(), v.size() * 4); };
  auto tensor = [&](const std::string &n) { return mtp_tensor(dir, n, s.elements.at(n)); };
  // Every norm weight here takes +1, as llama.cpp's converter does for the main layers but the DeltaNet's
  // (conversion/qwen.py, Qwen3NextModel.modify_tensors).
  auto norm = [&](const std::string &n) {
    auto h = tensor(n);
    const size_t el = h.size();
    std::vector<float> f(el);
    for (size_t i = 0; i < el; i++) f[i] = bf16f(h[i]) + 1.0f;
    return devf(f);
  };
  auto rows = [&](const std::vector<uint16_t> &w, size_t K, size_t r0, size_t n) {
    return std::vector<uint16_t>(w.begin() + r0 * K, w.begin() + (r0 + n) * K);
  };
  auto cols = [&](const std::vector<uint16_t> &w, size_t nrows, size_t K, size_t k0, size_t n) {
    std::vector<uint16_t> v(nrows * n);
    for (size_t r = 0; r < nrows; r++) std::memcpy(&v[r * n], &w[r * K + k0], n * 2);
    return v;
  };
  // The up projection's rows, value-major (row 4 i + s), as the main layers'.
  auto up_rows = [&](const std::vector<uint16_t> &w) {
    const uint32_t hc = s.target.hc, lr = s.hc_lr;
    std::vector<uint16_t> v(w.size());
    for (uint32_t stream = 0; stream < hc; stream++)
      for (uint32_t i = 0; i < E; i++)
        std::memcpy(&v[((size_t)i * hc + stream) * lr], &w[((size_t)stream * E + i) * lr], lr * 2);
    return v;
  };

  M.ge = norm("mtp.pre_fc_norm_embedding.weight");
  M.gh = norm("mtp.pre_fc_norm_hidden.weight");
  M.fc_e = dev16(tensor("mtp.fc_embedding.weight"));
  M.fc_h = dev16(tensor("mtp.fc_hidden.weight"));
  const char *hcn[2] = {"mtp.layers.0.attn_hyper_connection.", "mtp.layers.0.mlp_hyper_connection."};
  for (int i = 0; i < 2; i++) {
    std::string p = hcn[i];
    M.hc_norm[i] = norm(p + "hc_norm.weight");
    auto down = tensor(p + "input_mix_weight_down.weight");
    auto inj = tensor(p + "block_inject_weight.weight");
    down.insert(down.end(), inj.begin(), inj.end());
    M.hc_down[i] = dev16(down);
    M.hc_up[i] = dev16(up_rows(tensor(p + "input_mix_weight_up.weight")));
  }
  M.q = dev16(rows(tensor("mtp.layers.0.self_attn.q_proj.weight"), E,
                   (size_t)2 * s.head_dim * q0, (size_t)2 * s.head_dim * split.nq));
  M.k = dev16(rows(tensor("mtp.layers.0.self_attn.k_proj.weight"), E,
                   (size_t)s.head_dim * kv0, (size_t)s.head_dim * split.nkv));
  M.v = dev16(rows(tensor("mtp.layers.0.self_attn.v_proj.weight"), E,
                   (size_t)s.head_dim * kv0, (size_t)s.head_dim * split.nkv));
  M.o = dev16(cols(tensor("mtp.layers.0.self_attn.o_proj.weight"), E,
                   s.heads * s.head_dim,
                   (size_t)s.head_dim * q0, (size_t)s.head_dim * split.nq));
  M.qn = norm("mtp.layers.0.self_attn.q_norm.weight");
  M.kn = norm("mtp.layers.0.self_attn.k_norm.weight");
  {
    auto r = tensor("mtp.layers.0.mlp.gate.weight");
    auto g = tensor("mtp.layers.0.mlp.shared_expert_gate.weight");
    r.insert(r.end(), g.begin(), g.end());
    M.router = dev16(r);
  }
  M.sh_gate = dev16(rows(tensor("mtp.layers.0.mlp.shared_expert.gate_proj.weight"), E, f0, ff));
  M.sh_up = dev16(rows(tensor("mtp.layers.0.mlp.shared_expert.up_proj.weight"), E, f0, ff));
  M.sh_down = dev16(cols(tensor("mtp.layers.0.mlp.shared_expert.down_proj.weight"), E, s.ff, f0, ff));
  M.mx_norm = norm("mtp.hyper_connection_mixer.hc_norm.weight");
  M.mx_down = dev16(tensor("mtp.hyper_connection_mixer.input_mix_weight_down.weight"));
  M.mx_up = dev16(up_rows(tensor("mtp.hyper_connection_mixer.input_mix_weight_up.weight")));

  // Each routed expert shares the main cache's runs layout.
  {
    const uint32_t qt = s.expert_type;
    const uint32_t qk = quant_block_values(qt);
    M.cache = upload<uint8_t>(card, nullptr, (uint64_t)s.experts * split.slot_bytes);
    std::vector<int32_t> map(s.experts);
    for (uint32_t e = 0; e < s.experts; e++) map[e] = (int32_t)e;
    M.slot_map = upload<int32_t>(card, map.data(), s.experts * 4);
    const uint32_t batch = 32;
    const uint64_t payload = (uint64_t)s.experts * split.slot_bytes;
    std::vector<uint8_t> buf((size_t)batch * split.slot_bytes);

    // Quantising is slow (docs/measurements/MEASUREMENTS.md#2026-10-16-load-phases), so the result can be kept in
    // ENGINE_CACHE_DIR, one file per card. A file that does not match is ignored and written again.
    const char *cache_env = engine::cache_dir();
    std::string cache_path;
    uint64_t key = 0;
    bool cached = false;
    if (cache_env && *cache_env) {
      const std::string what = "mtp-experts qt=" + std::to_string(qt) + " cards=" + std::to_string(C) +
                               " card=" + std::to_string(c) + " ff=" + std::to_string(ff) + " slot=" +
                               std::to_string(split.slot_bytes) + " up=" + std::to_string(split.up_off) +
                               " down=" + std::to_string(split.down_off) + " experts=" + std::to_string(s.experts);
      key = cache_key(dir, what);
      char name[64];
      std::snprintf(name, sizeof name, "/mtp-experts-%016llx-card%u.bin", (unsigned long long)key, c);
      cache_path = std::string(cache_env) + name;
      // The directory and its parents; existing ones are fine.
      for (size_t i = 1, n = std::strlen(cache_env); i <= n; i++)
        if (i == n || cache_env[i] == '/') ::mkdir(std::string(cache_env, i).c_str(), 0755);
      int fd = ::open(cache_path.c_str(), O_RDONLY | O_CLOEXEC);
      if (fd >= 0) {
        CacheHeader h{};
        bool ok = read_all(fd, &h, sizeof h) && std::memcmp(h.magic, CACHE_MAGIC, 8) == 0 && h.key == key &&
                  h.payload_bytes == payload;
        uint64_t hash = fnv(nullptr, 0);
        for (uint32_t e0 = 0; ok && e0 < s.experts; e0 += batch) {
          ok = read_all(fd, buf.data(), buf.size());
          if (!ok) break;
          hash = fnv(buf.data(), buf.size(), hash);
          card.up->copy(M.cache + (uint64_t)e0 * split.slot_bytes, buf.data(), (uint64_t)batch * split.slot_bytes);
          card.up->synchronize();
        }
        ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        ::close(fd);
        cached = ok && hash == h.payload_hash;
        if (!cached)
          std::fprintf(stderr, "engine: the draft layer's cache %s does not match; quantising again\n",
                       cache_path.c_str());
      }
    }
    if (!cached) {
      auto gu = tensor("mtp.layers.0.mlp.experts.gate_up_proj");
      auto dn = tensor("mtp.layers.0.mlp.experts.down_proj");
      const size_t grow = ggml_row_size((ggml_type)qt, E), drow = ggml_row_size((ggml_type)qt, ff);
      // Written to a temporary file and renamed into place once complete, so a reader never sees half a file.
      std::string tmp = cache_path.empty() ? "" : cache_path + ".tmp." + std::to_string(::getpid());
      int out = tmp.empty() ? -1 : ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
      CacheHeader head{};
      std::memcpy(head.magic, CACHE_MAGIC, 8);
      head.key = key;
      head.payload_bytes = payload;
      head.payload_hash = fnv(nullptr, 0);
      bool writing = out >= 0 && write_all(out, &head, sizeof head);
      for (uint32_t e0 = 0; e0 < s.experts; e0 += batch) {
        pool_->run(batch, [&](uint64_t i) {
          const uint32_t e = e0 + (uint32_t)i;
          std::vector<float> f((size_t)std::max(ff, E) * E);
          std::vector<uint8_t> q((size_t)std::max<size_t>(ff * grow, E * drow));
          uint8_t *slot = buf.data() + i * split.slot_bytes;
          // gate_up_proj holds [gate; up], each split by rows.
          for (int which = 0; which < 2; which++) {
            const uint16_t *src = &gu[((size_t)e * 2 * s.ff + (size_t)which * s.ff + f0) * E];
            for (size_t j = 0; j < (size_t)ff * E; j++) f[j] = bf16f(src[j]);
            ggml_quantize_chunk((ggml_type)qt, f.data(), q.data(), 0, ff, E, nullptr);
            to_runs(qt, {{q.data(), grow, 0, ff, 0, E / qk}}, slot + (which ? split.up_off : 0));
          }
          // Down splits by columns.
          const uint16_t *src = &dn[(size_t)e * E * s.ff];
          for (size_t r = 0; r < E; r++)
            for (size_t j = 0; j < ff; j++) f[r * ff + j] = bf16f(src[r * s.ff + f0 + j]);
          ggml_quantize_chunk((ggml_type)qt, f.data(), q.data(), 0, E, ff, nullptr);
          to_runs(qt, {{q.data(), drow, 0, E, 0, ff / qk}}, slot + split.down_off);
        });
        card.up->copy(M.cache + (uint64_t)e0 * split.slot_bytes, buf.data(), (uint64_t)batch * split.slot_bytes);
        card.up->synchronize();
        if (writing) {
          head.payload_hash = fnv(buf.data(), buf.size(), head.payload_hash);
          writing = write_all(out, buf.data(), buf.size());
        }
      }
      if (out >= 0) {
        writing = writing && ::pwrite(out, &head, sizeof head, 0) == (ssize_t)sizeof head && ::fsync(out) == 0;
        ::posix_fadvise(out, 0, 0, POSIX_FADV_DONTNEED);
        ::close(out);
        if (!writing || ::rename(tmp.c_str(), cache_path.c_str()) != 0) {
          ::unlink(tmp.c_str());
          std::fprintf(stderr, "engine: could not write the draft layer's cache %s\n", cache_path.c_str());
        }
      } else if (!cache_path.empty()) {
        std::fprintf(stderr, "engine: could not create the draft layer's cache %s\n", tmp.c_str());
      }
    }
  }
  M.kv_stride = (uint64_t)opt_.max_ctx * split.kv_cell_bytes;
  M.kc = upload<uint8_t>(card, nullptr, opt_.slots * M.kv_stride);
  M.vc = upload<uint8_t>(card, nullptr, opt_.slots * M.kv_stride);
  constexpr size_t W = STEP_MAX_ROWS;
  auto fbuf = [&](size_t n) { return upload<float>(card, nullptr, W * n * 4); };
  M.R = fbuf(s.hc_dim());
  M.e = fbuf(E);
  M.en = fbuf(E);
  M.hn = fbuf(s.hc_dim());
  M.hs = fbuf(s.hc_dim());
  M.first = upload<uint32_t>(card, nullptr, opt_.slots * 4);
  M.first_host.assign(opt_.slots, 0);
  card.up->copy(M.first, M.first_host.data(), opt_.slots * 4);  // ordered before the counts upload below
  M.plan = upload<StepPlan>(card, nullptr, sizeof(StepPlan));
  M.rest = upload<StepPlan>(card, nullptr, sizeof(StepPlan));
  {
    std::vector<uint32_t> n(s.target.hc * W + 1);
    for (uint32_t i = 0; i < n.size(); i++) n[i] = i;
    M.counts = upload<uint32_t>(card, n.data(), n.size() * 4);
  }
}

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
      const uint32_t qk = quant_block_values(s.expert_type);
      uint32_t gbpr = E / qk, xs = (uint32_t)a8_bytes(E), per = s.used, K = E;
      L.launch(kernel(card.dev, mv_module(s.expert_type, 16), "moe_gate_up_g"),
               {M.cache, split.slot_bytes, card.groups, card.ngroups, split.ff, gbpr, split.up_off, card.xa8, K, xs, per, card.h,
                card.grids}, (split.ff + 3) / 4, Wr * s.used, 1, 64);
      L.launch(common("quantize_a8"), {card.h, split.ff, split.ff, Wr * s.used, card.ha8},
               (split.ff / 32 * Wr * s.used + 3) / 4, 1, 1, 64);
      uint32_t dbpr = split.ff / qk, stride = (uint32_t)a8_bytes(split.ff);
      L.launch(kernel(card.dev, mv_module(s.expert_type, 4), "moe_down_g"),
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
  if (!pplan_) throw std::invalid_argument("no MTP prompt residuals");
  for (uint32_t r = 0; r < n; r++) {
    bool found = false;
    for (uint32_t i = 1; i <= PROMPT_MAX_RUNS; i++) {
      const auto &p = pplan_[i];
      if (p.slot == rows[r].slot && from[r] >= p.row0 && from[r] - p.row0 < p.n &&
          p.n - (from[r] - p.row0) <= STEP_MAX_RUN &&
          rows[r].pos == p.pos0 + (from[r] - p.row0)) found = true;
    }
    if (!found) throw std::invalid_argument("MTP row does not match the last prompt pass");
  }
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
