// Check both Qwen models' PLE hashes and direct GGUF row reads at their native widths. No GPU or checkpoint.
#include <unistd.h>

#include <array>
#include <cerrno>
#include <filesystem>
#include <string_view>
#include <system_error>

#include "gguf.h"
#include "models/shared/qwen-family/ngram.h"
#include "test_util.h"

namespace {

using engine::qwen_family::kNgramHeads;
using engine::qwen_family::Ngram;
using RowIds = std::array<uint64_t, kNgramHeads>;

template <uint32_t width>
void check(const std::string &path, bool bad_offset = false) {
  constexpr uint32_t rows = 64, eos = 11;
  ggml_context *ctx = ggml_init({1 << 20, nullptr, false});
  gguf_context *gguf = gguf_init_empty();
  gguf_set_val_u32(gguf, "qwen4exp.embedding_length", kNgramHeads * width);
  gguf_set_val_u32(gguf, "qwen4exp.ple.eos_token_id", eos);
  gguf_set_val_u32(gguf, "qwen4exp.ple.heads_per_ngram", kNgramHeads / 2);
  const uint32_t mult[3] = {1, 3, 5};
  uint32_t vocab[kNgramHeads], offsets[kNgramHeads];
  for (uint32_t h = 0; h < kNgramHeads; h++) {
    vocab[h] = h % 2 ? 5 : 3;
    offsets[h] = h ? offsets[h - 1] + vocab[h - 1] : 0;
  }
  if (bad_offset) offsets[kNgramHeads - 1] = rows - 1;
  gguf_set_arr_data(gguf, "qwen4exp.ple.layer_multipliers", GGUF_TYPE_UINT32, mult, 3);
  gguf_set_arr_data(gguf, "qwen4exp.ple.head_vocab_sizes", GGUF_TYPE_UINT32, vocab, kNgramHeads);
  gguf_set_arr_data(gguf, "qwen4exp.ple.head_offsets", GGUF_TYPE_UINT32, offsets, kNgramHeads);

  auto *table = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, width, rows);
  ggml_set_name(table, "per_layer_token_embd.weight");
  for (uint32_t r = 0; r < rows; r++)
    for (uint32_t x = 0; x < width; x++)
      static_cast<ggml_bf16_t *>(table->data)[r * width + x] = ggml_fp32_to_bf16((int)r - (int)x);
  gguf_add_tensor(gguf, table);
  EXPECT(gguf_write_to_file(gguf, path.c_str(), false), "writing %s", path.c_str());
  gguf_free(gguf);
  ggml_free(ctx);

  engine::GgufModel model(path);
  const auto &t = model.tensor("per_layer_token_embd.weight");
  EXPECT(t.shard == 0, "the table is in the single shard");
  if (bad_offset) {
    try {
      Ngram ngram(model, 16, 2);
    } catch (const std::runtime_error &e) {
      EXPECT(std::string(e.what()).find("outside the n-gram table") != std::string::npos, "%s", e.what());
      return;
    }
    EXPECT(false, "head offset beyond the table accepted");
  }
  Ngram ngram(model, 16, 2);
  bool crossed = false;
  auto token = [&](int32_t p1, int32_t p2, const RowIds &want) {
    EXPECT(ngram.rows(5, p1, p2) == want, "wrong hash rows at width %u, predecessors %d %d", width, p1, p2);
    std::array<float, width * kNgramHeads> values;
    ngram.gather(5, p1, p2, values.data());
    for (uint32_t h = 0; h < kNgramHeads; h++) {
      const uint64_t start = t.offset + want[h] * t.row_bytes();
      crossed |= start / 4096 != (start + t.row_bytes() - 1) / 4096;
      for (uint32_t x = 0; x < width; x++)
        EXPECT(values[h * width + x] == (int)want[h] - (int)x, "width %u, head %u, value %u", width, h, x);
    }
  };
  const RowIds history = {0, 6, 8, 14, 16, 22, 24, 30, 34, 37, 42, 45, 50, 53, 58, 61};
  const RowIds reset_first = {0, 4, 8, 12, 16, 20, 24, 28, 33, 39, 41, 47, 49, 55, 57, 63};
  const RowIds reset_older = {0, 6, 8, 14, 16, 22, 24, 30, 33, 37, 41, 45, 49, 53, 57, 61};
  token(2, 7, history);
  token(eos, 7, reset_first);  // an EOS forgets older tokens even when they are present
  token(engine::kNoToken, 7, reset_first);
  token(2, eos, reset_older);
  token(2, engine::kNoToken, reset_older);
  EXPECT(crossed, "the gathered rows at width %u must include a row across a page boundary", width);
}

}  // namespace

int main() {
  std::string dir = (std::filesystem::current_path() / "ngram_single_test.XXXXXX").string();
  EXPECT(::mkdtemp(dir.data()), "cannot make a temporary directory");
  int status = 0;
  try {
    check<128>(dir + "/qwen4.gguf");
    check<160>(dir + "/flash-next.gguf");
    check<128>(dir + "/bad-head.gguf", true);
  } catch (const std::system_error &e) {
    if (e.code() == std::error_code(EINVAL, std::generic_category()) &&
        std::string_view(e.what()).starts_with("cannot open the n-gram table's shard with O_DIRECT")) {
      status = test::skip(e.what());
    } else {
      std::fprintf(stderr, "FAIL: %s\n", e.what());
      status = 1;
    }
  }
  std::filesystem::remove_all(dir);
  return status;
}
