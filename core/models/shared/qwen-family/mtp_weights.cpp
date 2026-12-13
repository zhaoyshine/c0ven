// Load the MTP layer (from a raw BF16 directory or a NextN block in the model GGUF) and its per-card expert cache.
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

#include "ggml.h"
#include "load/runs.h"
#include "model_impl.h"
#include "util/cache_dir.h"

namespace engine::QWEN_MODEL {

using namespace detail;

namespace {

float bf16f(uint16_t h) {
  uint32_t u = (uint32_t)h << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

void raw_to_float(uint32_t type, const uint8_t *src, float *dst, size_t n) {
  if (type == QT_F32) {
    std::memcpy(dst, src, n * sizeof(float));
  } else {
    ggml_get_type_traits((ggml_type)type)->to_float(src, dst, (int64_t)n);
  }
}

std::vector<uint16_t> gguf_bf16(const GgufTensor &t) {
  std::vector<uint16_t> b(t.elements());
  if (t.type == QT_BF16) {
    std::memcpy(b.data(), t.data, t.bytes);
  } else if (t.type == QT_F32) {
    for (size_t i = 0; i < b.size(); i++) {
      float f;
      std::memcpy(&f, t.data + 4 * i, 4);
      b[i] = bf16_bits(f);
    }
  } else {
    if (quant_block_bytes(t.type) == 0)
      throw std::runtime_error(t.name + " is " + ggml_type_label(t.type) + "; the MTP loader cannot read it as BF16");
    std::vector<float> f(b.size());
    ggml_get_type_traits((ggml_type)t.type)->to_float(t.data, f.data(), (int64_t)f.size());
    for (size_t i = 0; i < f.size(); i++) b[i] = bf16_bits(f[i]);
  }
  return b;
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
  const bool from_gguf = s.gguf_layer.has_value();
  const uint32_t L = s.gguf_layer.value_or(0);
  auto tensor = [&](const std::string &raw, const char *gguf_suffix) {
    return from_gguf ? gguf_bf16(src(blk(L, gguf_suffix))) : mtp_tensor(dir, raw, s.elements.at(raw));
  };
  // Raw BF16 norms take +1 (llama.cpp's converter already shifts GGUF norms).
  auto norm = [&](const std::string &raw, const char *gguf_suffix) {
    if (from_gguf) {
      const GgufTensor &t = src(blk(L, gguf_suffix));
      if (t.type == QT_F32) return upload<float>(card, t.data, t.bytes);
      std::vector<float> f(t.elements());
      raw_to_float(t.type, t.data, f.data(), f.size());
      return devf(f);
    }
    auto h = mtp_tensor(dir, raw, s.elements.at(raw));
    std::vector<float> f(h.size());
    for (size_t i = 0; i < h.size(); i++) f[i] = bf16f(h[i]) + 1.0f;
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

  M.ge = norm("mtp.pre_fc_norm_embedding.weight", "nextn.enorm.weight");
  M.gh = norm("mtp.pre_fc_norm_hidden.weight", "nextn.hnorm.weight");
  if (from_gguf) {
    // eh_proj holds [fc_embedding | fc_hidden] along columns (ggml shape {2*E, E}).
    const auto eh = gguf_bf16(src(blk(L, "nextn.eh_proj.weight")));
    M.fc_e = dev16(cols(eh, E, 2 * (size_t)E, 0, E));
    M.fc_h = dev16(cols(eh, E, 2 * (size_t)E, E, E));
  } else {
    M.fc_e = dev16(tensor("mtp.fc_embedding.weight", ""));
    M.fc_h = dev16(tensor("mtp.fc_hidden.weight", ""));
  }
  const char *hcn[2] = {"mtp.layers.0.attn_hyper_connection.", "mtp.layers.0.mlp_hyper_connection."};
  const char *ghn[2][5] = {
      {"hc_attn_norm.weight", "hc_attn_down_inject.weight", "hc_attn_down.weight", "hc_attn_inject.weight",
       "hc_attn_up.weight"},
      {"hc_ffn_norm.weight", "hc_ffn_down_inject.weight", "hc_ffn_down.weight", "hc_ffn_inject.weight",
       "hc_ffn_up.weight"},
  };
  for (int i = 0; i < 2; i++) {
    std::string p = hcn[i];
    M.hc_norm[i] = norm(p + "hc_norm.weight", ghn[i][0]);
    if (from_gguf && gguf_.find(blk(L, ghn[i][1]))) {
      M.hc_down[i] = dev16(gguf_bf16(src(blk(L, ghn[i][1]))));
    } else {
      auto down = tensor(p + "input_mix_weight_down.weight", ghn[i][2]);
      auto inj = tensor(p + "block_inject_weight.weight", ghn[i][3]);
      down.insert(down.end(), inj.begin(), inj.end());
      M.hc_down[i] = dev16(down);
    }
    M.hc_up[i] = dev16(up_rows(tensor(p + "input_mix_weight_up.weight", ghn[i][4])));
  }
  M.q = dev16(rows(tensor("mtp.layers.0.self_attn.q_proj.weight", "attn_q.weight"), E,
                   (size_t)2 * s.head_dim * q0, (size_t)2 * s.head_dim * split.nq));
  M.k = dev16(rows(tensor("mtp.layers.0.self_attn.k_proj.weight", "attn_k.weight"), E,
                   (size_t)s.head_dim * kv0, (size_t)s.head_dim * split.nkv));
  M.v = dev16(rows(tensor("mtp.layers.0.self_attn.v_proj.weight", "attn_v.weight"), E,
                   (size_t)s.head_dim * kv0, (size_t)s.head_dim * split.nkv));
  M.o = dev16(cols(tensor("mtp.layers.0.self_attn.o_proj.weight", "attn_output.weight"), E,
                   s.heads * s.head_dim, (size_t)s.head_dim * q0, (size_t)s.head_dim * split.nq));
  M.qn = norm("mtp.layers.0.self_attn.q_norm.weight", "attn_q_norm.weight");
  M.kn = norm("mtp.layers.0.self_attn.k_norm.weight", "attn_k_norm.weight");
  {
    auto r = tensor("mtp.layers.0.mlp.gate.weight", "ffn_gate_inp.weight");
    auto g = tensor("mtp.layers.0.mlp.shared_expert_gate.weight", "ffn_gate_inp_shexp.weight");
    r.insert(r.end(), g.begin(), g.end());
    M.router = dev16(r);
  }
  M.sh_gate = dev16(rows(tensor("mtp.layers.0.mlp.shared_expert.gate_proj.weight", "ffn_gate_shexp.weight"), E, f0, ff));
  M.sh_up = dev16(rows(tensor("mtp.layers.0.mlp.shared_expert.up_proj.weight", "ffn_up_shexp.weight"), E, f0, ff));
  M.sh_down = dev16(cols(tensor("mtp.layers.0.mlp.shared_expert.down_proj.weight", "ffn_down_shexp.weight"), E, s.ff, f0, ff));
  M.mx_norm = norm("mtp.hyper_connection_mixer.hc_norm.weight", "nextn.hc_head_norm.weight");
  M.mx_down = dev16(tensor("mtp.hyper_connection_mixer.input_mix_weight_down.weight", "nextn.hc_head_down.weight"));
  M.mx_up = dev16(up_rows(tensor("mtp.hyper_connection_mixer.input_mix_weight_up.weight", "nextn.hc_head_up.weight")));

  // Each routed expert shares the main cache's runs layout.
  M.cache = upload<uint8_t>(card, nullptr, (uint64_t)s.experts * split.slot_bytes);
  {
    std::vector<int32_t> map(s.experts);
    for (uint32_t e = 0; e < s.experts; e++) map[e] = (int32_t)e;
    M.slot_map = upload<int32_t>(card, map.data(), s.experts * 4);
  }
  if (from_gguf) {
    const uint32_t gqk = quant_block_values(s.gu_type), dqk = quant_block_values(s.down_type);
    const GgufTensor *gu_fused = gguf_.find(blk(L, "ffn_gate_up_exps.weight")) ? &src(blk(L, "ffn_gate_up_exps.weight"))
                                                                               : nullptr;
    const GgufTensor *g_exps = gu_fused ? nullptr : &src(blk(L, "ffn_gate_exps.weight"));
    const GgufTensor *u_exps = gu_fused ? nullptr : &src(blk(L, "ffn_up_exps.weight"));
    const GgufTensor &dn_exps = src(blk(L, "ffn_down_exps.weight"));
    const bool gu_raw = is_raw(gu_fused ? gu_fused->type : g_exps->type), dn_raw = is_raw(dn_exps.type);
    const size_t grow = gu_raw ? ggml_row_size((ggml_type)s.gu_type, E) : 0;
    const size_t drow = dn_raw ? ggml_row_size((ggml_type)s.down_type, ff) : 0;
    const uint32_t batch = std::min<uint32_t>(32, s.experts);
    std::vector<uint8_t> buf((size_t)batch * split.slot_bytes);
    for (uint32_t e0 = 0; e0 < s.experts; e0 += batch) {
      const uint32_t nb = std::min(batch, s.experts - e0);
      pool_->run(nb, [&](uint64_t i) {
        const uint32_t e = e0 + (uint32_t)i;
        uint8_t *slot = buf.data() + i * split.slot_bytes;
        std::vector<float> f;
        std::vector<uint8_t> q;
        if (gu_raw || dn_raw) f.resize((size_t)std::max(ff, E) * E), q.resize(std::max<size_t>(ff * grow, E * drow));
        for (int which = 0; which < 2; which++) {
          const GgufTensor &gt = gu_fused ? *gu_fused : *(which ? u_exps : g_exps);
          const uint64_t stride_rows = gu_fused ? 2 * s.ff : s.ff, r0 = (gu_fused && which ? s.ff : 0) + f0;
          const uint8_t *base = gt.data + (uint64_t)e * stride_rows * gt.row_bytes();
          if (!gu_raw) {
            to_runs(s.gu_type, {{base, gt.row_bytes(), r0, ff, 0, E / gqk}}, slot + (which ? split.up_off : 0));
          } else {
            raw_to_float(gt.type, base + r0 * gt.row_bytes(), f.data(), (size_t)ff * E);
            ggml_quantize_chunk((ggml_type)s.gu_type, f.data(), q.data(), 0, ff, E, nullptr);
            to_runs(s.gu_type, {{q.data(), grow, 0, ff, 0, E / gqk}}, slot + (which ? split.up_off : 0));
          }
        }
        const uint8_t *dn_base = dn_exps.data + (uint64_t)e * E * dn_exps.row_bytes();
        if (!dn_raw) {
          to_runs(s.down_type, {{dn_base, dn_exps.row_bytes(), 0, E, f0 / dqk, ff / dqk}}, slot + split.down_off);
        } else {
          const uint32_t eb = quant_block_bytes(dn_exps.type);
          for (size_t r = 0; r < E; r++)
            raw_to_float(dn_exps.type, dn_base + r * dn_exps.row_bytes() + (size_t)f0 * eb, f.data() + r * ff, ff);
          ggml_quantize_chunk((ggml_type)s.down_type, f.data(), q.data(), 0, E, ff, nullptr);
          to_runs(s.down_type, {{q.data(), drow, 0, E, 0, ff / dqk}}, slot + split.down_off);
        }
      });
      card.up->copy(M.cache + (uint64_t)e0 * split.slot_bytes, buf.data(), (uint64_t)nb * split.slot_bytes);
      card.up->synchronize();
    }
    unstage();
  } else {
    const uint32_t qt = s.gu_type;
    const uint32_t qk = quant_block_values(qt);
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
      auto gu = mtp_tensor(dir, "mtp.layers.0.mlp.experts.gate_up_proj",
                           s.elements.at("mtp.layers.0.mlp.experts.gate_up_proj"));
      auto dn = mtp_tensor(dir, "mtp.layers.0.mlp.experts.down_proj",
                           s.elements.at("mtp.layers.0.mlp.experts.down_proj"));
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

}  // namespace engine::QWEN_MODEL
