// The image encoder's window limit on one card at the prompt region sizes for these row counts.
#include "models/qwen4/vision_buffers.h"
#include "test_util.h"

int main() {
  using engine::qwen4::detail::image_windows;
  for (auto [rows, largest] : {std::pair{128u, 123u}, {512u, 492u}, {64u, 61u}}) {
    const uint64_t bytes[] = {rows * 8ull * (2048 * 2 * 2 + 512 * 2), rows * (8192ull + 4096 + 8192 + 4096) * 4};
    const uint64_t *regions[] = {bytes};
    const uint32_t windows = image_windows(rows - 2, 1, regions);
    EXPECT(windows == largest, "%u prompt rows: got %u windows, expected %u", rows, windows, largest);
  }
  const uint64_t empty[] = {0, 0};
  const uint64_t *regions[] = {empty};
  EXPECT(image_windows(126, 1, regions) == 0, "empty regions cannot hold one window");
}
