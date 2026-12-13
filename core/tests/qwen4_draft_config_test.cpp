// The Qwen4 DFlash reader accepts the 35B head and rejects mixed head counts.
#include <unistd.h>

#include <filesystem>
#include <fstream>

#include "models/qwen4/model.h"
#include "test_util.h"

int main() {
  const auto dir = std::filesystem::temp_directory_path() / ("qwen4_draft_config." + std::to_string(getpid()));
  std::filesystem::create_directories(dir);
  using engine::qwen4::DraftVocab;
  auto vocab = DraftVocab::read(dir, 100);
  EXPECT(vocab.slice(50, 50).offset == 50 && vocab.slice(50, 50).count == 50 && vocab.token(97) == 97,
         "absent vocabulary uses all rows");
  auto write_ids = [&](std::vector<uint32_t> ids) {
    std::ofstream(dir / "draft-vocab.u32", std::ios::binary)
        .write(reinterpret_cast<const char *>(ids.data()), ids.size() * sizeof(uint32_t));
  };
  write_ids({1, 46, 50, 98});
  vocab = DraftVocab::read(dir, 100);
  for (uint32_t cards : {1u, 2u})
    for (uint32_t c = 0; c < cards; c++) {
      const auto shard = vocab.slice(c * 100 / cards, 100 / cards);
      EXPECT(shard.count == 4 / cards && shard.offset == c * 4 / cards, "pruned shard");
      EXPECT(vocab.token(shard.offset + shard.count - 1) == (c + 1 == cards ? 98u : 46u), "global token ID");
    }
  EXPECT(vocab.slice(51, 47).count == 0, "empty shard");
  for (const auto &bad : std::vector<std::vector<uint32_t>>{{}, {1, 1}, {2, 1}, {100}, std::vector<uint32_t>(65537)}) {
    write_ids(bad);
    try {
      DraftVocab::read(dir, 100);
      EXPECT(false, "invalid vocabulary accepted");
    } catch (const std::runtime_error &) {}
  }
  std::ofstream(dir / "draft-vocab.u32", std::ios::binary).put('x');
  try {
    DraftVocab::read(dir, 100);
    EXPECT(false, "truncated token ID accepted");
  } catch (const std::runtime_error &) {}
  auto write = [&](uint32_t heads, const char *extra = "") {
    std::ofstream(dir / "config.json") << R"({"hidden_size":2048,"head_dim":128,"num_hidden_layers":5,
      "num_key_value_heads":2,"num_attention_heads":)" << heads << R"(,"intermediate_size":6144,
      "rope_parameters":{"rope_theta":10000000},"rms_norm_eps":0.000001,"sliding_window":2048,)"
      << extra << R"("dflash_config":{"block_size":8,"conv_group_size":16,"conv_kernel_size":2,
      "mask_token_id":248077,"target_layer_ids":[19,23,27,31,35]}})";
  };
  write(16);
  const auto config = engine::qwen4::read_df_config(dir.string());
  EXPECT(config.embd == 2048 && config.heads == 16 && config.kv_heads == 2 && config.ff == 6144, "draft dimensions");
  EXPECT(config.rope_base == 10000000, "draft rotation");
  EXPECT(!config.is_causal, "is_causal defaults to false when absent");
  write(16, R"("is_causal":true,)");
  EXPECT(engine::qwen4::read_df_config(dir.string()).is_causal, "is_causal true");
  write(16, R"("is_causal":false,)");
  EXPECT(!engine::qwen4::read_df_config(dir.string()).is_causal, "is_causal false");
  write(16, R"("is_causal":1,)");
  try {
    engine::qwen4::read_df_config(dir.string());
    EXPECT(false, "non-boolean is_causal accepted");
  } catch (const std::runtime_error &) {}
  write(16);
  const std::array<uint32_t, 5> layers{20, 24, 28, 32, 36};
  EXPECT(config.attention_inputs == layers, "mixed inputs follow the configured target layers");
  config.check_target_layers(40);
  try {
    config.check_target_layers(36);
    EXPECT(false, "target at the last decoder layer has no following attention input");
  } catch (const std::runtime_error &) {}
  write(32);
  try {
    engine::qwen4::read_df_config(dir.string());
    EXPECT(false, "mixed head counts accepted");
  } catch (const std::runtime_error &) {}
  const std::string key = "layers.0.self_attn.k_proj.weight";
  const std::string header = "{\"" + key + R"(":{"dtype":"BF16","shape":[2048,256],"data_offsets":[0,1048576]}})";
  const uint64_t length = header.size();
  {
    std::ofstream file(dir / "model.safetensors", std::ios::binary);
    file.write(reinterpret_cast<const char *>(&length), sizeof(length));
    file.write(header.data(), length);
    file.seekp(1048576 - 1, std::ios::cur).put('\0');
  }
  try {
    engine::qwen4::read_df_tensor(dir.string(), key, 256 * 2048);
    EXPECT(false, "accepted %s with shape [2048,256] instead of [256,2048]", key.c_str());
  } catch (const std::runtime_error &e) {
    const std::string error = e.what();
    EXPECT(error.find(key) != std::string::npos && error.find("[2048,256]") != std::string::npos &&
               error.find("[256,2048]") != std::string::npos, "wrong shape error: %s", e.what());
  }
  std::filesystem::remove_all(dir);
  return 0;
}
