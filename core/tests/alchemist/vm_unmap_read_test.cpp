// What a list reads from a block the host unmaps under it, and what it reads when the unmap waits for the list. The
// engine's KV split and expert cache move blocks this way (kv_share.cpp: "A move waits until no command list can read
// the block"), so a piece or a step still running when a block leaves its place would read whatever the driver gives
// for a gone page. The hypothesis this test was written to check was that the reads come back 0xFFFF, which as fp16 and
// as f32 is not finite, and that a norm or a sum spreads that over a whole row: the NaN a long prompt produces.
//
// Measured on two A770s, twenty rounds each: the reads come back 0. A read under a move is wrong (a row's sum falls from
// 64 to 57-59) and stays finite, so this family is ruled out as the NaN's source. The test stays as the record of that
// measurement: the finite checks are what a future driver change would break, and the exact 64.0 is what a read that
// waits for its block must give.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "models/qwen4exp/kernel_sizes.h"
#include "models/qwen4exp/layout.h"
#include "step.h"
#include "tests/test_util.h"
#include "ze/library.h"

using namespace engine;

namespace {

constexpr size_t kMiB = 1u << 20;
constexpr size_t kBlock = 2 * kMiB;  // the block the engine maps, 2 MiB as ze_blocks
constexpr int kPasses = 64;          // kernel launches the list runs while the host remaps

size_t not_finite(const std::vector<float> &v) {
  size_t n = 0;
  for (float x : v) n += !std::isfinite(x);
  return n;
}

size_t differing(const std::vector<float> &v, float want, float tol) {
  size_t n = 0;
  for (float y : v) n += !(std::fabs(y - want) <= tol);
  return n;
}

}  // namespace

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  const uint32_t card = 0;
  ze_kernel_handle_t combine = lib.get(card, "qwen4exp_hc_split", "hc_combine_pair");
  int failures = 0;

  // Block 0 holds the sum, block 1 the operands a move takes away and gives back, block 2 the operands it leaves.
  const size_t region = 4 * kBlock;
  auto *va = static_cast<uint8_t *>(rt.vm_reserve(card, region));
  std::vector<ze_physical_mem_handle_t> blocks;
  for (int i = 0; i < 3; i++) blocks.push_back(rt.vm_create(card, kBlock));
  rt.vm_map(va, kBlock, blocks[0]);
  rt.vm_map(va + kBlock, kBlock, blocks[1]);

  const uint32_t W = STEP_MAX_ROWS, lw = Q_HC_LR + Q_HC;
  auto *R = reinterpret_cast<float *>(va);           // block 0
  auto *P = reinterpret_cast<float *>(va + kBlock);  // block 1
  auto *inject = static_cast<float *>(rt.alloc_device(card, (size_t)W * lw * 4));
  auto *plan = static_cast<StepPlan *>(rt.alloc_device(card, sizeof(StepPlan)));
  const size_t rn = (size_t)W * Q_HC_DIM;
  std::vector<float> host_P((size_t)W * Q_EMBD, 1.0f), host_inj((size_t)W * lw, 0.0f), zero(rn, 0.0f);
  StepPlan host_plan{};
  host_plan.nrows = W;

  {
    ze::List init(rt, card, ze::List::immediate);
    init.copy(P, host_P.data(), host_P.size() * 4);
    init.fill(R, zero.data(), sizeof(float), rn * 4);
    init.copy(inject, host_inj.data(), host_inj.size() * 4);
    init.copy(plan, &host_plan, sizeof host_plan);
    init.synchronize();
  }

  // The list a piece or a step runs: kPasses launches reading the operand block and adding their sums into the block
  // the move leaves alone.
  ze::Queue queue(rt, card, false, true);
  ze::List work(rt, queue);
  for (int i = 0; i < kPasses; i++)
    work.launch(combine, {P, 1u, W, inject, lw, plan, R}, Q_EMBD / 64, W, 1, 64);
  work.close();
  ze::List blank(rt, queue);
  blank.fill(R, zero.data(), sizeof(float), rn * 4);
  blank.close();

  const float want = (float)kPasses;  // each pass adds 2 sigmoid(0) * 1.0
  std::vector<float> out(rn, 0.0f);
  size_t iterations = 20, nan = 0, bad = 0;
  // Part 1: the host takes the operands' block away while the list reads it, as a move that does not wait does.
  for (size_t i = 0; i < iterations; i++) {
    blank.execute();
    work.execute();
    rt.vm_unmap(va + kBlock, kBlock);
    rt.vm_map(va + kBlock, kBlock, blocks[1]);
    work.synchronize();
    ze::List back(rt, card, ze::List::immediate);
    back.copy(out.data(), R, rn * 4);
    back.synchronize();
    nan += not_finite(out);
    bad += differing(out, want, want * 1e-4f);
  }
  if (!nan && !bad) {
    std::printf(
        "a block unmapped under the list that reads it leaves its reads at %.1f over %zu runs: the engine may move "
        "the cache's blocks beside a step\n",
        (double)want, iterations);
  } else {
    std::printf("reproduced: a block unmapped under the list that reads it gives %zu not finite and %zu not %.1f; the "
                "first row's sums %g %g %g\n",
                nan, bad, (double)want, (double)out[0], (double)out[1], (double)out[2]);
  }

  // Part 2: the list finishes first, as a move that waits for the commit does; its reads are exact.
  nan = bad = 0;
  for (size_t i = 0; i < iterations; i++) {
    blank.execute();
    work.execute();
    work.synchronize();
    rt.vm_unmap(va + kBlock, kBlock);
    rt.vm_map(va + kBlock, kBlock, blocks[1]);
    ze::List back(rt, card, ze::List::immediate);
    back.copy(out.data(), R, rn * 4);
    back.synchronize();
    nan += not_finite(out);
    bad += differing(out, want, want * 1e-4f);
  }
  if (nan || bad) {
    std::printf("FAIL a block taken after the list that reads it finished corrupted its reads: %zu not finite, %zu not "
                "%.1f\n",
                nan, bad, (double)want);
    failures++;
  } else {
    std::printf("a block taken after the list that reads it finished leaves its reads at %.1f over %zu runs\n",
                (double)want, iterations);
  }

  // Part 3: a block mapped for the first time, never written: what a kernel reads from memory no one has filled, as
  // the ring's slots and the cache's blocks are before their gather and copy.
  {
    const ze_physical_mem_handle_t fresh = rt.vm_create(card, kBlock);
    auto *va2 = static_cast<uint8_t *>(rt.vm_reserve(card, kBlock));
    rt.vm_map(va2, kBlock, fresh);
    std::vector<float> v(rn, 0.0f);
    ze::List read(rt, card, ze::List::immediate);
    read.copy(v.data(), va2, rn * 4);
    read.synchronize();
    const size_t nf = not_finite(v);
    std::printf("a block mapped for the first time reads %zu of %zu values not finite; first %g %g %g\n", nf, rn,
                (double)v[0], (double)v[1], (double)v[2]);
    rt.vm_unmap(va2, kBlock);
  }

  if (failures) return 1;
  std::printf("vm_unmap_read_test: ok\n");
  return 0;
}
