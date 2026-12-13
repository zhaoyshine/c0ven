// Qwen4's tiled decode and commit must give the same gates, packed output and state as
// the whole-head DeltaNet kernels used by qwen4exp. No model file is needed.
#include <algorithm>

#include "models/qwen4/kernel_sizes.h"
#include "models/qwen4/layout.h"
#include "test_util.h"
#include "ze/library.h"

using namespace engine;

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  ze::List list(rt, 0, ze::List::immediate);
  constexpr uint32_t D = Q_GDN_D, H = 2, KH = 1, K = H * D, N = 4, slots = 4, nch = (2 * KH + H) * D;
  constexpr uint64_t stride = K * D;
  constexpr uint32_t bytes = N * (K + K / 8);
  std::mt19937 rng(236);
  auto floats = [&](size_t n) {
    auto *p = static_cast<float *>(rt.alloc_host(n * sizeof(float)));
    for (size_t i = 0; i < n; i++) p[i] = std::uniform_real_distribution<float>(-0.2f, 0.2f)(rng);
    return p;
  };
  auto *u = floats(N * nch), *ab = floats(N * 2 * H), *A = floats(H), *dt = floats(H);
  auto *z = floats(N * K), *norm = floats(D), *initial = floats(slots * stride);
  auto *plan = static_cast<StepPlan *>(rt.alloc_host(sizeof(StepPlan)));
  auto *cp = static_cast<CommitPlan *>(rt.alloc_host(sizeof(CommitPlan)));
  *plan = {};
  plan->nrows = N;
  *cp = {};
  cp->nruns = 2;
  cp->runs[0] = {1, 0, 2, 0};
  cp->runs[1] = {2, 0, 1, 2};

  float *gb[3], *state[3], *out[3];
  uint8_t *oa[3];
  for (int t = 0; t < 3; t++) {
    gb[t] = floats(N * 2 * H);
    state[t] = floats(slots * stride);
    out[t] = floats(N * K);
    oa[t] = static_cast<uint8_t *>(rt.alloc_host(bytes));
  }
  for (uint32_t mode = 0; mode < 3; mode++) {
    plan->window = mode == 2;
    plan->apart = mode == 0;
    constexpr uint32_t ids[][N] = {{2, 1, 3, 0}, {2, 1, 2, 1}, {2, 2, 1, 1}};
    for (uint32_t r = 0; r < N; r++) plan->rows[r].slot = ids[mode][r];
    for (int t = 0; t < 3; t++) {
      const char *module = t ? "qwen4_35b" : "qwen4exp";
      auto kernel = [&](const char *name) { return lib.get(0, module, name); };
      std::copy_n(initial, slots * stride, state[t]);
      std::memset(oa[t], t ? 0xff : 0, bytes);
      if (t == 2) {
        list.launch(kernel("gdn_recur_tiled"), {u, nch, ab, A, dt, gb[t], state[t], stride, KH, H, plan, out[t]},
                    H, N + 1, GDN_TILES, D / GDN_TILES * GDN_PARTS);
        list.launch(kernel("gdn_output"), {out[t], norm, z, H, plan, oa[t]}, H, N + 1, 1, D * GDN_PARTS);
      } else {
        list.launch(kernel("gdn_recur"), {u, nch, ab, A, dt, gb[t], z, state[t], stride, norm, KH, H, plan, out[t],
                                         oa[t]}, H, N + 1, 1, 4 * D);
      }
      list.synchronize();
      if (plan->window) {
        EXPECT(!std::memcmp(state[t], initial, slots * stride * sizeof(float)), "verify wrote state before commit");
        const uint32_t tiles = t ? GDN_TILES : 1;
        list.launch(kernel("gdn_commit"), {u, nch, gb[t], state[t], stride, KH, H, cp}, H, 1, tiles, 4 * D / tiles);
        list.synchronize();
      }
    }
    for (int t : {1, 2}) {
      EXPECT(!std::memcmp(gb[0], gb[t], N * 2 * H * sizeof(float)), "mode %u variant %d: gates differ", mode, t);
      EXPECT(!std::memcmp(oa[0], oa[t], bytes), "mode %u variant %d: packed output differs", mode, t);
      EXPECT(!std::memcmp(state[0], state[t], slots * stride * sizeof(float)), "mode %u variant %d: state differs",
             mode, t);
    }
  }
}
