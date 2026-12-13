// Bind a synthetic raw 35B head to the target without loading its weights or opening a card.
#include <unistd.h>
#include <filesystem>
#include <fstream>

#include "models/qwen4/mtp_shape.h"
#include "test_util.h"

int main() {
  namespace fs = std::filesystem;
  char tmp[] = "/tmp/qwen4-mtp-shape-XXXXXX";
  EXPECT(::mkdtemp(tmp), "mkdtemp");
  const fs::path dir(tmp);
  auto raw = [&](const std::string &name, uint64_t words) {
    std::ofstream(dir / name).close();
    fs::resize_file(dir / name, words * 2);
  };
  constexpr uint32_t e = 2048, streams = 4, h = streams * e, lr = 256, heads = 16, kv = 2, d = 256;
  constexpr uint32_t experts = 256, ff = 512, vocab = 248320;
  raw("mtp.pre_fc_norm_embedding.weight", e);
  raw("mtp.pre_fc_norm_hidden.weight", h);
  raw("mtp.fc_embedding.weight", e * e);
  raw("mtp.fc_hidden.weight", e * e);
  for (const std::string p : {"mtp.hyper_connection_mixer.", "mtp.layers.0.attn_hyper_connection.",
                              "mtp.layers.0.mlp_hyper_connection."}) {
    raw(p + "hc_norm.weight", h);
    raw(p + "input_mix_weight_down.weight", lr * h);
    raw(p + "input_mix_weight_up.weight", h * lr);
    if (p != "mtp.hyper_connection_mixer.") raw(p + "block_inject_weight.weight", streams * h);
  }
  const std::string attn = "mtp.layers.0.self_attn.", mlp = "mtp.layers.0.mlp.";
  raw(attn + "q_proj.weight", 2 * heads * d * e);
  raw(attn + "k_proj.weight", kv * d * e);
  raw(attn + "v_proj.weight", kv * d * e);
  raw(attn + "o_proj.weight", e * heads * d);
  raw(attn + "q_norm.weight", d);
  raw(attn + "k_norm.weight", d);
  raw(mlp + "gate.weight", experts * e);
  raw(mlp + "shared_expert_gate.weight", e);
  for (const char *mat : {"gate_proj", "up_proj", "down_proj"}) raw(mlp + "shared_expert." + mat + ".weight", ff * e);
  raw(mlp + "experts.gate_up_proj", 2 * experts * ff * e);
  raw(mlp + "experts.down_proj", experts * e * ff);

  engine::qwen4::Shape target{};
  target.embd = e;
  target.layers = 40;
  target.hc = streams;
  target.hc_lr = lr;
  target.att_h = heads;
  target.att_kv = kv;
  target.att_key = d;
  target.idx_topk = 2048;
  target.idx_block = 4;
  target.used = 8;
  target.ff = ff;
  target.experts = experts;
  target.vocab = vocab;
  std::map<std::string, engine::GgufTensor> tensors;
  for (const char *name : {"token_embd.weight", "output.weight"}) tensors[name].shape = {e, vocab};
  const auto bind = [&] { return engine::qwen4::read_mtp_shape(dir.string(), target, tensors); };
  const auto head = bind();
  EXPECT(head.module == "qwen4_35b" && head.experts == experts && head.used == 8, "wrong Qwen4 router or module");
  for (uint32_t cards : {1u, 2u}) {
    const auto s = head.split(cards);
    EXPECT(s.ff == ff / cards && s.nq == heads / cards && s.nkv == kv / cards, "incorrect row split");
    EXPECT(s.slot_bytes == 1769472 / cards && s.kv_cell_bytes == 544 / cards, "incorrect expert or KV layout");
  }

  raw(mlp + "gate.weight", 512 * e);
  try {
    bind();
    EXPECT(false, "accepted an MTP router with no Qwen4 kernel");
  } catch (const std::runtime_error &error) {
    EXPECT(std::string(error.what()).find("512") != std::string::npos, "wrong router error: %s", error.what());
  }
  fs::remove_all(dir);

  // Embedded NextN block in the model GGUF: fused HC down/inject, separate quantised gate/up experts.
  std::map<std::string, engine::GgufValue> meta;
  meta["qwen4exp.nextn_predict_layers"] = (int64_t)1;
  auto add = [&](const std::string &suffix, std::vector<uint64_t> shape, uint32_t type) {
    const std::string name = "blk.40." + suffix;
    engine::GgufTensor t;
    t.name = name;
    t.type = type;
    t.shape = std::move(shape);
    tensors[name] = std::move(t);
  };
  add("nextn.enorm.weight", {e}, QT_F32);
  add("nextn.hnorm.weight", {h}, QT_F32);
  add("nextn.eh_proj.weight", {2 * e, e}, QT_Q8_0);
  add("nextn.hc_head_norm.weight", {e, streams}, QT_F32);
  add("nextn.hc_head_down.weight", {h, lr}, QT_Q8_0);
  add("nextn.hc_head_up.weight", {lr, h}, QT_Q8_0);
  for (const std::string k : {"hc_attn_", "hc_ffn_"}) {
    add(k + "norm.weight", {h}, QT_F32);
    add(k + "down_inject.weight", {h, lr + streams}, QT_Q8_0);
    add(k + "up.weight", {lr, h}, QT_Q8_0);
  }
  add("attn_q.weight", {e, 2 * heads * d}, QT_Q6_K);
  add("attn_k.weight", {e, kv * d}, QT_Q6_K);
  add("attn_v.weight", {e, kv * d}, QT_Q6_K);
  add("attn_output.weight", {heads * d, e}, QT_Q6_K);
  add("attn_q_norm.weight", {d}, QT_F32);
  add("attn_k_norm.weight", {d}, QT_F32);
  add("ffn_gate_inp.weight", {e, experts}, QT_F32);
  add("ffn_gate_inp_shexp.weight", {e}, QT_F32);
  add("ffn_gate_shexp.weight", {e, ff}, QT_Q8_0);
  add("ffn_up_shexp.weight", {e, ff}, QT_Q8_0);
  add("ffn_down_shexp.weight", {ff, e}, QT_Q8_0);
  add("ffn_gate_exps.weight", {e, ff, experts}, QT_Q4_K);
  add("ffn_up_exps.weight", {e, ff, experts}, QT_Q4_K);
  add("ffn_down_exps.weight", {ff, e, experts}, QT_Q5_1);

  const auto ghead = engine::qwen4::read_gguf_mtp_shape(target, meta, tensors);
  EXPECT(ghead.gguf_layer == 40u && ghead.gu_type == QT_Q4_K && ghead.down_type == QT_Q5_1, "GGUF MTP types");
  EXPECT(ghead.module == "qwen4_35b" && ghead.experts == experts, "GGUF MTP module");
  for (uint32_t cards : {1u, 2u}) {
    const auto s = ghead.split(cards);
    const uint64_t gmat = (uint64_t)e * (ff / cards) / 256 * 144;
    const uint64_t dmat = (uint64_t)e * (ff / cards) / 32 * 24;
    const uint64_t ga = (gmat + 255) & ~255ull, da = (dmat + 255) & ~255ull;
    EXPECT(s.up_off == ga && s.down_off == 2 * ga && s.slot_bytes == 2 * ga + da, "GGUF MTP quant slot bytes");
  }

  // Raw BF16 fused gate_up_exps + separate HC down/inject quantise to IQ4_NL.
  tensors.erase("blk.40.ffn_gate_exps.weight");
  tensors.erase("blk.40.ffn_up_exps.weight");
  add("ffn_gate_up_exps.weight", {e, 2 * ff, experts}, QT_BF16);
  add("ffn_down_exps.weight", {ff, e, experts}, QT_BF16);
  tensors.erase("blk.40.hc_attn_down_inject.weight");
  add("hc_attn_down.weight", {h, lr}, QT_BF16);
  add("hc_attn_inject.weight", {h, streams}, QT_BF16);
  const auto rhead = engine::qwen4::read_gguf_mtp_shape(target, meta, tensors);
  EXPECT(rhead.gu_type == QT_IQ4_NL && rhead.down_type == QT_IQ4_NL, "raw GGUF MTP experts quantise to IQ4_NL");

  // Unsupported expert quant type is refused.
  tensors["blk.40.ffn_down_exps.weight"].type = QT_Q8_K;
  try {
    (void)engine::qwen4::read_gguf_mtp_shape(target, meta, tensors);
    EXPECT(false, "accepted unsupported QT_Q8_K MTP expert type");
  } catch (const std::runtime_error &error) {
    EXPECT(std::string(error.what()).find("unsupported") != std::string::npos, "wrong error: %s", error.what());
  }
  tensors["blk.40.ffn_down_exps.weight"].type = QT_BF16;

  // Missing nextn metadata is refused.
  meta["qwen4exp.nextn_predict_layers"] = (int64_t)0;
  try {
    (void)engine::qwen4::read_gguf_mtp_shape(target, meta, tensors);
    EXPECT(false, "accepted GGUF with nextn_predict_layers == 0");
  } catch (const std::runtime_error &error) {
    EXPECT(std::string(error.what()).find("nextn_predict_layers") != std::string::npos, "wrong error: %s", error.what());
  }
}
