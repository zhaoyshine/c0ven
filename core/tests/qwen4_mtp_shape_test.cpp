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
}
