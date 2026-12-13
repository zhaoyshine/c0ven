// A short shard must fail the batch on the caller, even when several pool workers read past its end.
#include <unistd.h>

#include "models/qwen4/expert_batch.h"
#include "test_util.h"

int main() {
  char path[] = "qwen4_expert_read.XXXXXX";
  const int fd = mkstemp(path);
  EXPECT(fd >= 0, "creating the empty shard failed");
  close(fd);
  try {
    engine::DirectReader reader({path}, 4);
    unlink(path);
    engine::GgufTensor tensor{};
    const std::vector<uint32_t> experts(64, 0);
    engine::qwen4::ExpertBatch batch;
    const uint64_t stride = 3 * batch.capacity(1);
    batch.buf = engine::aligned_buffer(experts.size() * stride);
    try {
      batch.read(reader, experts, {&tensor, &tensor, &tensor}, 1, 1, stride);
      EXPECT(false, "the empty shard supplied an expert");
    } catch (const std::runtime_error &error) {
      EXPECT(std::string(error.what()) == std::string(path) + " is shorter than its tensor table says",
             "unexpected read error: %s", error.what());
    }
  } catch (const std::runtime_error &error) {
    unlink(path);
    if (std::string(error.what()).find("with O_DIRECT") != std::string::npos) return test::skip(error.what());
    throw;
  }
  return 0;
}
