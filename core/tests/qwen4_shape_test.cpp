// Level 1 (docs/TESTING.md): the released Qwen4 decoder layout, its optional NextN block and packed weights.
#include <array>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "models/qwen4/kernel_sizes.h"
#include "models/qwen4/layout.h"
#include "models/qwen4/packed_weights.h"
#include "models/qwen4/shape.h"
#include "test_util.h"

using engine::GgufTensor;
using engine::GgufValue;
using engine::qwen4::read_shape;
using engine::qwen4::shape_mismatches;
using engine::qwen4::split_mismatches;

namespace {

using Meta = std::map<std::string, GgufValue>;
using Tensors = std::map<std::string, GgufTensor>;

// File dimensions not fixed by the Qwen4 kernels.
constexpr uint32_t kLayers = 40, kKeyHeads = 16, kValueHeads = 32, kFF = 512, kVocab = 248320, kExperts = 256;

// The compress ratios of a file of this many layers: the indexer's block on every fourth layer.
std::vector<int64_t> ratios_for(uint32_t layers) {
  std::vector<int64_t> ratios(layers, 0);
  for (uint32_t l = 3; l < layers; l += 4) ratios[l] = Q_IDX_BLOCK;
  return ratios;
}

// The shared GGUF identifier is independent of the chosen decoder.
Meta good_meta() {
  Meta m;
  const auto set = [&](const std::string &key, GgufValue v) { m["qwen4exp." + key] = std::move(v); };
  set("embedding_length", (int64_t)Q_EMBD);
  set("block_count", (int64_t)kLayers);
  set("hyper_connection.count", (int64_t)Q_HC);
  set("hyper_connection.low_rank", (int64_t)Q_HC_LR);
  set("ssm.group_count", (int64_t)kKeyHeads);
  set("ssm.time_step_rank", (int64_t)kValueHeads);
  set("ssm.state_size", (int64_t)Q_GDN_D);
  set("ssm.inner_size", (int64_t)(kValueHeads * Q_GDN_D));
  set("ssm.conv_kernel", (int64_t)Q_GDN_CONV);
  set("attention.head_count", (int64_t)Q_ATT_H);
  set("attention.head_count_kv", (int64_t)Q_ATT_KV);
  set("attention.key_length", (int64_t)Q_ATT_D);
  set("attention.value_length", (int64_t)Q_ATT_D);
  set("context_length", (int64_t)1048576);
  set("rope.dimension_count", (int64_t)Q_ROT);
  set("rope.freq_base", (double)Q_ROPE_BASE);
  set("rope.dimension_sections", std::vector<int64_t>{Q_ROPE_SEC_T, Q_ROPE_SEC_H, Q_ROPE_SEC_W, 0});
  set("attention.layer_norm_rms_epsilon", (double)Q_EPS);
  set("attention.indexer.head_count", (int64_t)Q_IDX_H);
  set("attention.indexer.key_length", (int64_t)Q_IDX_D);
  set("attention.indexer.top_k", (int64_t)Q_IDX_TOPK);
  set("attention.compress_ratios", ratios_for(kLayers));
  set("full_attention_interval", (int64_t)4);
  set("expert_count", (int64_t)kExperts);
  set("expert_used_count", (int64_t)Q_USED);
  set("expert_feed_forward_length", (int64_t)kFF);
  set("expert_shared_feed_forward_length", (int64_t)kFF);
  set("ple.head_vocab_sizes", std::vector<int64_t>(16, 1));
  set("embedding_length_per_layer_input", (int64_t)128);
  set("ple.ngram_size", (int64_t)Q_PLE_DIL);
  set("ple.conv_kernel", (int64_t)4);
  return m;
}

void add(Tensors &t, const std::string &name, std::vector<uint64_t> shape) {
  GgufTensor g;
  g.name = name;
  g.shape = std::move(shape);
  t[name] = g;
}

Tensors tensors_for(uint64_t experts, uint32_t layers = kLayers, uint32_t embd = Q_EMBD, uint32_t ff = kFF) {
  Tensors t;
  add(t, "output.weight", {embd, kVocab});
  for (uint32_t l = 0; l < layers; l++) {
    const std::string b = "blk." + std::to_string(l) + ".";
    add(t, b + "ffn_gate_exps.weight", {embd, ff, experts});
    add(t, b + "ffn_up_exps.weight", {embd, ff, experts});
    add(t, b + "ffn_down_exps.weight", {ff, embd, experts});
    add(t, b + "ffn_gate_inp.weight", {embd, experts});
    if ((l + 1) % 4 != 0) {
      add(t, b + "attn_qkv_gate.weight", {embd, 2 * (kKeyHeads + kValueHeads) * Q_GDN_D});
      add(t, b + "ssm_beta_alpha.weight", {embd, 2 * kValueHeads});
    }
  }
  return t;
}

std::vector<std::string> mismatches(const Meta &m, const Tensors &t) { return shape_mismatches(read_shape(m, t), t); }

bool names(const std::vector<std::string> &bad, const std::string &text) {
  for (const std::string &b : bad)
    if (b.find(text) != std::string::npos) return true;
  return false;
}

std::string read_error(const Meta &m, const Tensors &t) {
  try {
    read_shape(m, t);
  } catch (const std::runtime_error &e) {
    return e.what();
  }
  return "";
}

}  // namespace

int main() {
  // Qwen4-35B-A3B has the same expert count as Coder but a different embedding, router and attention layout.
  {
    Meta m = good_meta();
    auto t = tensors_for(kExperts);
    t["blk.0.ffn_down_exps.weight"].type = QT_Q4_K;
    const auto s = read_shape(m, t);
    EXPECT(shape_mismatches(s, t).empty(), "35B-A3B shape");
    EXPECT(s.idx_cells() == Q_IDX_CELLS && s.idx_cand() == Q_IDX_CAND, "QSA result and candidate row strides");
    EXPECT(s.att_slots() == 8 && s.attn_layers() == 10, "35B-A3B attention layout");
    EXPECT(s.expert_module("", 256) == "qwen4_35b", "35B-A3B layer module");
    EXPECT(s.expert_module("prompt", 256) == "qwen4_35b_prompt", "35B-A3B prompt module");
    EXPECT(s.module("attn") == "qwen4_35b_attn", "35B-A3B attention module");
    EXPECT(split_mismatches(s, t, 2).empty(), "the 256-column down shard is a whole Q4_K block");
    EXPECT(!s.experts_built(512), "no 512-expert MTP module for 35B-A3B");
    Meta with_nextn = m;
    with_nextn["qwen4exp.block_count"] = (int64_t)41;
    with_nextn["qwen4exp.nextn_predict_layers"] = (int64_t)1;
    auto &ratios = std::get<std::vector<int64_t>>(with_nextn["qwen4exp.attention.compress_ratios"]);
    ratios.push_back(4);
    const auto decoder = read_shape(with_nextn, t);
    EXPECT(decoder.layers == 40 && shape_mismatches(decoder, t).empty(), "NextN is not a decoder layer");
    add(t, "blk.40.nextn.eh_proj.weight", {2 * Q_EMBD, Q_EMBD});
    EXPECT(read_shape(with_nextn, t).layers == 40, "accept a materialized NextN block");
    with_nextn["qwen4exp.nextn_predict_layers"] = (int64_t)2;
    const auto tail_error = read_error(with_nextn, t);
    EXPECT(tail_error.find("nextn_predict_layers") != std::string::npos &&
               tail_error.find("blk.39.") != std::string::npos,
           "NextN cannot hide a decoder block");
    with_nextn["qwen4exp.nextn_predict_layers"] = (int64_t)1;
    ratios.pop_back();
    EXPECT(!read_error(with_nextn, t).empty(), "cannot truncate an incomplete per-block table");
    with_nextn["qwen4exp.nextn_predict_layers"] = (int64_t)42;
    EXPECT(!read_error(with_nextn, t).empty(), "cannot remove more than block_count layers");
    m["qwen4exp.expert_count"] = (int64_t)512;
    m["qwen4exp.expert_used_count"] = (int64_t)10;
    m["qwen4exp.hyper_connection.low_rank"] = (int64_t)320;
    const auto bad = mismatches(m, t);
    EXPECT(names(bad, "expert_count") && names(bad, "expert_used_count") && names(bad, "hyper_connection.low_rank"),
           "do not mix independently supported sizes across shapes");
  }

  {
    const auto m = good_meta();
    auto t = tensors_for(kExperts);
    t["output.weight"].shape = {Q_EMBD / 2, 2ull * kVocab};
    const auto error = read_error(m, t);
    EXPECT(error.find("output.weight") != std::string::npos &&
               error.find(std::to_string(Q_EMBD / 2)) != std::string::npos &&
               error.find(std::to_string(Q_EMBD)) != std::string::npos,
           "output.weight must match the embedding width");
    t["output.weight"].shape = {kVocab, Q_EMBD};
    EXPECT(read_error(m, t).find("output.weight") != std::string::npos, "reject a transposed output.weight");
  }

  {
    auto m = good_meta();
    auto t = tensors_for(kExperts);
    t.erase("blk.0.attn_qkv_gate.weight");
    EXPECT(names(mismatches(m, t), "blk.0.attn_qkv_gate.weight is missing"), "require the packed GDN projection");
    t = tensors_for(kExperts);
    m["qwen4exp.ssm.time_step_rank"] = (int64_t)kKeyHeads;
    m["qwen4exp.ssm.inner_size"] = (int64_t)(kKeyHeads * Q_GDN_D);
    const auto bad = mismatches(m, t);
    EXPECT(names(bad, "blk.0.attn_qkv_gate.weight") && names(bad, "blk.0.ssm_beta_alpha.weight"),
           "both packed GDN projections must agree with the head counts");
  }

  {
    auto m = good_meta();
    m["qwen4exp.expert_feed_forward_length"] = (int64_t)256;
    m["qwen4exp.expert_shared_feed_forward_length"] = (int64_t)256;
    auto t = tensors_for(kExperts, kLayers, Q_EMBD, 256);
    t["blk.0.ffn_down_exps.weight"].type = QT_Q8_0;
    add(t, "blk.0.ffn_down_shexp.weight", {256, Q_EMBD});
    t["blk.0.ffn_down_shexp.weight"].type = QT_Q4_K;
    const auto s = read_shape(m, t);
    EXPECT(split_mismatches(s, t, 1).empty(), "256 columns fit both down blocks on one card");
    const auto bad = split_mismatches(s, t, 2);
    EXPECT(bad.size() == 1 && names(bad, "blk.0.ffn_down_shexp.weight"),
           "reject a split across a shared down quantization block");
  }

  {
    const auto t = tensors_for(kExperts);
    const auto s = read_shape(good_meta(), t);
    EXPECT(names(split_mismatches(s, t, 4), "card count 4"), "reject four cards for the decoder split");
    EXPECT(names(split_mismatches(s, t, 0), "card count 0"), "reject zero cards before dividing");
  }

  {
    auto t = tensors_for(kExperts);
    auto &gate = t.at("blk.0.ffn_gate_exps.weight");
    auto &up = t.at("blk.0.ffn_up_exps.weight");
    gate.type = QT_Q4_K;
    gate.bytes = engine::ggml_type_bytes(gate.type, gate.elements());
    up.type = QT_Q5_K;
    up.bytes = engine::ggml_type_bytes(up.type, up.elements());
    const auto bad = mismatches(good_meta(), t);
    EXPECT(bad.size() == 1 && names(bad, "blk.0.ffn_gate_exps.weight") && names(bad, "blk.0.ffn_up_exps.weight") &&
               names(bad, "Q4_K") && names(bad, "Q5_K"),
           "expert gate and up must use the same quantization type");
  }

  {
    auto m = good_meta();
    const auto t = tensors_for(kExperts);
    EXPECT(read_shape(m, t).ple_hist() == 9, "released PLE history is nine positions");
    m["qwen4exp.ple.conv_kernel"] = (int64_t)3;
    EXPECT(names(mismatches(m, t), "ple.conv_kernel"), "reject a PLE convolution width of three");
  }

  {
    auto m = good_meta();
    m["qwen4exp.context_length"] = (int64_t)0;
    EXPECT(names(mismatches(m, tensors_for(kExperts)), "context_length is 0"), "reject a zero trained context");
  }

  // Quantised rows use block bytes for the cut, both in the staging buffer and in the shard.
  {
    std::array<uint8_t, 5 * Q8_BLOCK> data{};
    data[3 * Q8_BLOCK] = 37;
    GgufTensor t{"pair", QT_Q8_0, {32, 5}, 1, 4096, data.size(), data.data()};
    const auto [a, b] = engine::qwen4::split_weights(t, 32, 3, 2);
    EXPECT(a.rows() == 3 && a.offset == t.offset && a.bytes == 3 * Q8_BLOCK, "first projection");
    EXPECT(b.rows() == 2 && b.bytes == 2 * Q8_BLOCK && b.offset == t.offset + a.bytes && *b.data == 37,
           "second projection starts after the first one's quantised rows");
    try {
      engine::qwen4::split_weights(t, 32, 1, 2);
      EXPECT(false, "incomplete row count accepted");
    } catch (const std::runtime_error &) {}
  }

  return 0;
}
