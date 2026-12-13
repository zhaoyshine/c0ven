#include "models/shared/qwen-family/mtp_shape.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <variant>

#include "util/json.h"

namespace engine::qwen_family {

namespace {

void check_borrowed_tensors(const MtpTarget &target, const std::map<std::string, GgufTensor> &tensors) {
  for (const char *name : {"token_embd.weight", "output.weight"}) {
    const auto it = tensors.find(name);
    if (it == tensors.end() || it->second.shape != std::vector<uint64_t>{target.embd, target.vocab})
      throw std::runtime_error(std::string("the MTP layer needs one target row of embedding width per token in ") + name);
  }
}

void finish_mtp_shape(MtpShape &s, const MtpTarget &target) {
  s.module = target.module(s.experts);
  if (s.hc_lr != target.hc_lr || s.head_dim != target.att_key || s.heads != target.att_h || s.kv_heads != target.att_kv)
    throw std::runtime_error("the MTP attention or hyper-connection shape differs from the target's decode kernels");
  if (s.ff != target.ff)
    throw std::runtime_error("the MTP expert width differs from the target's decode scratch");
  s.used = target.used;
  s.att_splits = target.att_splits;
}

bool is_raw_type(uint32_t type) { return type == QT_F32 || type == QT_F16 || type == QT_BF16; }

uint32_t resolve_expert_type(const GgufTensor &t) {
  if (is_raw_type(t.type)) return QT_IQ4_NL;
  if (t.type != QT_Q8_1 && t.type != QT_Q8_K && quant_block_values(t.type) > 1 && quant_block_bytes(t.type) > 0)
    return t.type;
  throw std::runtime_error(t.name + " has unsupported MTP expert type " + ggml_type_label(t.type));
}

}  // namespace

MtpSplit MtpShape::split(uint32_t cards) const {
  if ((cards != 1 && cards != 2) || heads % cards || kv_heads % cards || ff % cards)
    throw std::runtime_error("the MTP layer does not split over " + std::to_string(cards) + " cards");
  const uint32_t f = ff / cards;
  const uint32_t gqk = quant_block_values(gu_type), dqk = quant_block_values(down_type);
  // to_bf16_rows launches one group per 64 shared-expert values; the routed products take whole quant blocks.
  if (f % 64 || !gqk || !dqk || target.embd % gqk || f % dqk || f > hc_dim())
    throw std::runtime_error("the MTP layer's expert width per card does not fit its products or borrowed scratch: " +
                             std::to_string(f));
  const uint64_t gmat = (uint64_t)target.embd * f / gqk * quant_block_bytes(gu_type);
  const uint64_t dmat = (uint64_t)target.embd * f / dqk * quant_block_bytes(down_type);
  const uint64_t ga = (gmat + 255) & ~255ull;
  const uint64_t da = (dmat + 255) & ~255ull;
  return {heads / cards, kv_heads / cards, f, ga, 2 * ga, 2 * ga + da,
          (uint64_t)(kv_heads / cards) * (head_dim / 32) * quant_block_bytes(QT_Q8_0)};
}

MtpShape read_mtp_shape(const std::string &dir, const MtpTarget &target,
                        const std::map<std::string, GgufTensor> &tensors) {
  namespace fs = std::filesystem;
  const fs::path root(dir);
  check_borrowed_tensors(target, tensors);
  const std::string mlp = "mtp.layers.0.mlp.", attn = "mtp.layers.0.self_attn.";
  auto bytes = [&](const std::string &name) {
    std::error_code ec;
    const uint64_t n = fs::file_size(root / name, ec);
    if (ec) throw std::runtime_error("cannot size the MTP tensor " + (root / name).string() + ": " + ec.message());
    return n;
  };
  auto rows = [&](const std::string &name, uint64_t cols) {
    const uint64_t n = bytes(name), row = cols * 2;
    if (!row || !n || n % row || n / row > UINT32_MAX)
      throw std::runtime_error("the MTP tensor " + name + " does not hold whole BF16 rows of width " +
                               std::to_string(cols));
    return (uint32_t)(n / row);
  };
  MtpShape s{};
  s.target = {target.embd, target.hc};
  const uint64_t E = target.embd, H = s.hc_dim();
  s.hc_lr = rows("mtp.hyper_connection_mixer.input_mix_weight_down.weight", H);
  s.head_dim = rows(attn + "q_norm.weight", 1);
  s.heads = rows(attn + "q_proj.weight", 2 * E * s.head_dim);
  s.kv_heads = rows(attn + "k_proj.weight", E * s.head_dim);
  s.experts = rows(mlp + "gate.weight", E);
  s.ff = rows(mlp + "shared_expert.gate_proj.weight", E);
  finish_mtp_shape(s, target);

  std::optional<Json> manifest;
  if (const auto file = root / "mtp-manifest.json"; fs::exists(file)) {
    std::ifstream f(file);
    if (!f) throw std::runtime_error("cannot open " + file.string());
    manifest = parse_json(std::string(std::istreambuf_iterator<char>(f), {}));
  }
  auto tensor = [&](const std::string &name, std::initializer_list<uint64_t> dims) {
    uint64_t words = 1;
    for (uint64_t d : dims) words *= d;
    if (bytes(name) != words * 2)
      throw std::runtime_error("the MTP tensor " + name + " must hold " + std::to_string(words * 2) + " bytes");
    if (manifest) {
      const auto &entry = manifest->at(name);
      const auto &shape = entry.at("shape");
      const auto same_dim = [](const Json &v, uint64_t d) { return v.kind == Json::Kind::Number && v.number == (double)d; };
      if (entry.at("dtype").string != "BF16" || shape.kind != Json::Kind::Array ||
          !std::equal(shape.array.begin(), shape.array.end(), dims.begin(), dims.end(), same_dim))
        throw std::runtime_error("the MTP manifest's dtype or shape disagrees with the loader for " + name);
    }
    s.elements.emplace(name, words);
  };
  tensor("mtp.pre_fc_norm_embedding.weight", {E});
  tensor("mtp.pre_fc_norm_hidden.weight", {H});
  tensor("mtp.fc_embedding.weight", {E, E});
  tensor("mtp.fc_hidden.weight", {E, E});
  for (const std::string p : {"mtp.layers.0.attn_hyper_connection.", "mtp.layers.0.mlp_hyper_connection.",
                              "mtp.hyper_connection_mixer."}) {
    tensor(p + "hc_norm.weight", {H});
    tensor(p + "input_mix_weight_down.weight", {s.hc_lr, H});
    tensor(p + "input_mix_weight_up.weight", {H, s.hc_lr});
    if (p != "mtp.hyper_connection_mixer.") tensor(p + "block_inject_weight.weight", {target.hc, H});
  }
  tensor(attn + "q_proj.weight", {2ull * s.heads * s.head_dim, E});
  tensor(attn + "k_proj.weight", {(uint64_t)s.kv_heads * s.head_dim, E});
  tensor(attn + "v_proj.weight", {(uint64_t)s.kv_heads * s.head_dim, E});
  tensor(attn + "o_proj.weight", {E, (uint64_t)s.heads * s.head_dim});
  tensor(attn + "q_norm.weight", {s.head_dim});
  tensor(attn + "k_norm.weight", {s.head_dim});
  tensor(mlp + "gate.weight", {s.experts, E});
  tensor(mlp + "shared_expert_gate.weight", {1, E});
  tensor(mlp + "shared_expert.gate_proj.weight", {s.ff, E});
  tensor(mlp + "shared_expert.up_proj.weight", {s.ff, E});
  tensor(mlp + "shared_expert.down_proj.weight", {E, s.ff});
  tensor(mlp + "experts.gate_up_proj", {s.experts, 2ull * s.ff, E});
  tensor(mlp + "experts.down_proj", {s.experts, E, s.ff});
  // The planner omits the indexer (MTP attends densely) and counts every other manifest entry.
  if (manifest)
    for (const auto &[name, _] : manifest->object)
      if (!s.elements.contains(name) && name.find(".indexer.") == std::string::npos)
        throw std::runtime_error("unexpected MTP tensor in the planning manifest: " + name);
  return s;
}

MtpShape read_gguf_mtp_shape(const MtpTarget &target, const std::map<std::string, GgufValue> &meta,
                             const std::map<std::string, GgufTensor> &tensors) {
  check_borrowed_tensors(target, tensors);
  const auto it_nextn = meta.find("qwen4exp.nextn_predict_layers");
  const int64_t *nextn = it_nextn != meta.end() ? std::get_if<int64_t>(&it_nextn->second) : nullptr;
  if (!nextn || *nextn < 1)
    throw std::runtime_error("the GGUF has no embedded MTP layer (qwen4exp.nextn_predict_layers missing or 0)");

  const uint32_t L = target.layers;
  const std::string p = "blk." + std::to_string(L) + ".";
  auto find = [&](const std::string &suffix) -> const GgufTensor * {
    auto it = tensors.find(p + suffix);
    return it != tensors.end() ? &it->second : nullptr;
  };
  auto req = [&](const std::string &suffix) -> const GgufTensor & {
    if (const auto *t = find(suffix)) return *t;
    throw std::runtime_error("missing embedded MTP tensor: " + p + suffix);
  };
  auto check_bf16 = [](const GgufTensor &t) {
    if (!is_raw_type(t.type) && quant_block_bytes(t.type) == 0)
      throw std::runtime_error(t.name + " is " + ggml_type_label(t.type) + "; the MTP loader cannot read it as BF16");
  };
  auto check_norm = [&](const std::string &suffix, uint64_t elements,
                        std::optional<std::vector<uint64_t>> alt = std::nullopt) {
    const auto &t = req(suffix);
    if (!is_raw_type(t.type))
      throw std::runtime_error(t.name + " is " + ggml_type_label(t.type) + "; the MTP loader reads norms as F32/F16/BF16");
    const bool ok = t.shape == std::vector<uint64_t>{elements} || (alt && t.shape == *alt);
    if (!ok) throw std::runtime_error("embedded MTP norm " + t.name + " has unexpected shape");
  };
  auto check_matrix = [&](const std::string &suffix, uint64_t cols, uint64_t rows) {
    const auto &t = req(suffix);
    check_bf16(t);
    if (t.shape != std::vector<uint64_t>{cols, rows})
      throw std::runtime_error("embedded MTP tensor " + t.name + " has unexpected shape");
  };
  auto rows_of = [&](const std::string &suffix, uint64_t cols) -> uint32_t {
    const auto &t = req(suffix);
    check_bf16(t);
    if (t.shape.size() != 2 || t.shape[0] != cols || !t.shape[1] || t.shape[1] > UINT32_MAX)
      throw std::runtime_error("embedded MTP tensor " + t.name + " does not have width " + std::to_string(cols));
    return (uint32_t)t.shape[1];
  };

  if (!find("nextn.eh_proj.weight"))
    throw std::runtime_error("the GGUF has no embedded MTP layer at " + p);

  MtpShape s{};
  s.target = {target.embd, target.hc};
  const uint64_t E = target.embd, H = s.hc_dim();
  const std::vector<uint64_t> hc_shape{E, target.hc};

  s.hc_lr = rows_of("nextn.hc_head_down.weight", H);
  {
    const auto &qn = req("attn_q_norm.weight");
    if (!is_raw_type(qn.type) || qn.shape.size() != 1 || !qn.shape[0] || qn.shape[0] > UINT32_MAX)
      throw std::runtime_error("embedded MTP tensor " + qn.name + " has unexpected shape or type");
    s.head_dim = (uint32_t)qn.shape[0];
  }
  const uint32_t q_rows = rows_of("attn_q.weight", E);
  if (q_rows % (2 * s.head_dim))
    throw std::runtime_error("embedded MTP tensor " + p + "attn_q.weight rows do not match head_dim");
  s.heads = q_rows / (2 * s.head_dim);
  const uint32_t k_rows = rows_of("attn_k.weight", E);
  if (k_rows % s.head_dim)
    throw std::runtime_error("embedded MTP tensor " + p + "attn_k.weight rows do not match head_dim");
  s.kv_heads = k_rows / s.head_dim;
  s.experts = rows_of("ffn_gate_inp.weight", E);
  s.ff = rows_of("ffn_gate_shexp.weight", E);
  finish_mtp_shape(s, target);

  for (const char *n : {"nextn.hnorm.weight", "nextn.hc_head_norm.weight", "hc_attn_norm.weight", "hc_ffn_norm.weight"})
    check_norm(n, H, hc_shape);
  check_norm("nextn.enorm.weight", E);
  check_norm("attn_k_norm.weight", s.head_dim);
  const std::pair<const char *, std::pair<uint64_t, uint64_t>> mats[] = {
      {"nextn.eh_proj.weight", {2 * E, E}},
      {"nextn.hc_head_up.weight", {s.hc_lr, H}},
      {"hc_attn_up.weight", {s.hc_lr, H}},
      {"hc_ffn_up.weight", {s.hc_lr, H}},
      {"attn_v.weight", {E, (uint64_t)s.kv_heads * s.head_dim}},
      {"attn_output.weight", {(uint64_t)s.heads * s.head_dim, E}},
      {"ffn_up_shexp.weight", {E, s.ff}},
      {"ffn_down_shexp.weight", {s.ff, E}},
  };
  for (const auto &[name, dims] : mats) check_matrix(name, dims.first, dims.second);
  for (const std::string k : {"hc_attn_", "hc_ffn_"}) {
    if (find(k + "down_inject.weight")) {
      check_matrix(k + "down_inject.weight", H, (uint64_t)s.hc_lr + target.hc);
    } else {
      check_matrix(k + "down.weight", H, s.hc_lr);
      check_matrix(k + "inject.weight", H, target.hc);
    }
  }
  const auto &sg = req("ffn_gate_inp_shexp.weight");
  check_bf16(sg);
  if (sg.shape != std::vector<uint64_t>{E} && sg.shape != std::vector<uint64_t>{E, 1})
    throw std::runtime_error("embedded MTP tensor " + sg.name + " has unexpected shape");

  if (const auto *gu = find("ffn_gate_up_exps.weight")) {
    if (gu->shape != std::vector<uint64_t>{E, 2ull * s.ff, s.experts})
      throw std::runtime_error("embedded MTP tensor " + gu->name + " has unexpected shape");
    s.gu_type = resolve_expert_type(*gu);
  } else {
    const auto &g = req("ffn_gate_exps.weight"), &u = req("ffn_up_exps.weight");
    const std::vector<uint64_t> ex_shape{E, s.ff, s.experts};
    if (g.shape != ex_shape || u.shape != ex_shape)
      throw std::runtime_error("embedded MTP expert gate/up tensors have unexpected shape");
    if (g.type != u.type)
      throw std::runtime_error(g.name + " is " + ggml_type_label(g.type) + ", but " + u.name + " is " +
                               ggml_type_label(u.type));
    s.gu_type = resolve_expert_type(g);
  }
  const auto &dn = req("ffn_down_exps.weight");
  if (dn.shape != std::vector<uint64_t>{s.ff, E, s.experts})
    throw std::runtime_error("embedded MTP tensor " + dn.name + " has unexpected shape");
  s.down_type = resolve_expert_type(dn);
  s.gguf_layer = L;
  return s;
}

MtpShape open_mtp_shape(const std::string &path, const MtpTarget &target, const GgufModel &gguf) {
  namespace fs = std::filesystem;
  std::error_code ec;
  if (!fs::is_regular_file(path, ec)) return read_mtp_shape(path, target, gguf.tensors());
  for (const std::string &f : gguf.files())
    if (fs::equivalent(path, f, ec) && !ec) return read_gguf_mtp_shape(target, gguf.metadata(), gguf.tensors());
  throw std::runtime_error("draft_dir is a file, not this model's GGUF: " + path);
}

}  // namespace engine::qwen_family
