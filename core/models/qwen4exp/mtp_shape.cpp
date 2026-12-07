#include "models/qwen4exp/mtp_shape.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <stdexcept>

#include "util/json.h"

namespace engine::qwen4exp {

MtpSplit MtpShape::split(uint32_t cards) const {
  if ((cards != 1 && cards != 2) || heads % cards || kv_heads % cards || ff % cards)
    throw std::runtime_error("the MTP layer does not split over " + std::to_string(cards) + " cards");
  const uint32_t f = ff / cards, qk = quant_block_values(expert_type);
  // to_bf16_rows launches one group per 64 shared-expert values; the routed down product takes whole IQ4_NL blocks.
  if (f % 64 || f % qk || target.embd % qk || f > hc_dim())
    throw std::runtime_error("the MTP layer's expert width per card does not fit its products or borrowed scratch: " +
                             std::to_string(f));
  const uint64_t matrix = (uint64_t)target.embd * f / qk * quant_block_bytes(expert_type);
  const uint64_t aligned = (matrix + 255) & ~255ull;
  return {heads / cards, kv_heads / cards, f, aligned, 2 * aligned, 3 * aligned,
          (uint64_t)(kv_heads / cards) * (head_dim / 32) * Q8_BLOCK};
}

MtpShape read_mtp_shape(const std::string &dir, const Shape &target,
                        const std::map<std::string, GgufTensor> &tensors) {
  namespace fs = std::filesystem;
  const fs::path root(dir);
  for (const char *name : {"token_embd.weight", "output.weight"}) {
    const auto it = tensors.find(name);
    if (it == tensors.end() || it->second.shape != std::vector<uint64_t>{target.embd, target.vocab})
      throw std::runtime_error(std::string("the MTP layer needs one target row of embedding width per token in ") + name);
  }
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
  if (!experts_built(s.experts))
    throw std::runtime_error("the MTP router has no kernel module for " + std::to_string(s.experts) + " experts");
  if (s.hc_lr != target.hc_lr || s.head_dim != target.att_key || s.heads != target.att_h || s.kv_heads != target.att_kv)
    throw std::runtime_error("the MTP attention or hyper-connection shape differs from the target's decode kernels");
  if (s.ff != target.ff)
    throw std::runtime_error("the MTP expert width differs from the target's decode scratch");
  s.used = target.used;
  s.att_splits = target.att_splits();
  s.module = expert_module("qwen4exp", s.experts);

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

}  // namespace engine::qwen4exp
