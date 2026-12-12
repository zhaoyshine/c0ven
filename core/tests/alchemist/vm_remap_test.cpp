// Two Level Zero behaviours the KV split's remap rests on, on one card: a kernel recorded before a block is mapped
// reads it once the block is, and a block's map or unmap beside a list that reads other blocks does not corrupt that
// list's reads. Copies and appends into an unmapped range are refused at record time
// (ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY), so only kernels can be recorded early.
//
// Scope: one card, four blocks, one kernel. That is what the record-time rules need, and it is not a test of the engine's
// layout: 48 layers of cache and the KV regions across two cards are not reached here, so a pass says nothing about
// them. The gap between a block leaving and a list reading it is in vm_unmap_read_test, which measured that a read there
// gives 0 rather than 0xFFFF, so a move beside a running list makes values wrong and keeps them finite.
#include <algorithm>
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
constexpr int kPasses = 64;          // kernel launches the list runs between the host's remaps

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

  // Three blocks of a four-block region: the first holds the output, the second the operands, the third is the one
  // mapped and unmapped beside a running list, as the KV split's remap is.
  const size_t region = 4 * kBlock;
  auto *va = static_cast<uint8_t *>(rt.vm_reserve(card, region));
  std::vector<ze_physical_mem_handle_t> blocks;
  for (int i = 0; i < 3; i++) blocks.push_back(rt.vm_create(card, kBlock));
  rt.vm_map(va, kBlock, blocks[0]);

  const uint32_t W = STEP_MAX_ROWS, lw = Q_HC_LR + Q_HC;
  auto *R = reinterpret_cast<float *>(va);                                                    // block 0
  auto *P = reinterpret_cast<float *>(va + kBlock);                                           // block 1, unmapped for now
  auto *inject = static_cast<float *>(rt.alloc_device(card, (size_t)W * lw * 4));             // outside the region
  auto *plan = static_cast<StepPlan *>(rt.alloc_device(card, sizeof(StepPlan)));              // outside the region
  const size_t rn = (size_t)W * Q_HC_DIM;
  std::vector<float> host_P((size_t)W * Q_EMBD, 1.0f), host_inj((size_t)W * lw, 0.0f), zero(rn, 0.0f);
  StepPlan host_plan{};
  host_plan.nrows = W;

  // Sanity: the same kernel on plain allocations, so a failure below is the mapping's and not the launch's.
  {
    auto *Pd = static_cast<float *>(rt.alloc_device(card, host_P.size() * 4));
    auto *Rd = static_cast<float *>(rt.alloc_device(card, rn * 4));
    ze::List s(rt, card, ze::List::immediate);
    s.copy(Pd, host_P.data(), host_P.size() * 4);
    s.fill(Rd, zero.data(), sizeof(float), rn * 4);
    s.copy(inject, host_inj.data(), host_inj.size() * 4);
    s.copy(plan, &host_plan, sizeof host_plan);
    s.launch(combine, {Pd, 1u, W, inject, lw, plan, Rd}, Q_EMBD / 64, W, 1, 64);
    std::vector<float> o(rn, 0.0f);
    s.copy(o.data(), Rd, rn * 4);
    s.synchronize();
    if (differing(o, 1.0f, 1e-5f) || not_finite(o)) {
      std::printf("FAIL the combine kernel on plain allocations: %zu wrong\n", differing(o, 1.0f, 1e-5f));
      failures++;
    }
  }

  // Part 1: a list recorded while its operands' block was unmapped, executed once the block is, must read it.
  {
    ze::List L(rt, card, ze::List::regular);
    L.launch(combine, {P, 1u, W, inject, lw, plan, R}, Q_EMBD / 64, W, 1, 64);
    L.close();
    rt.vm_map(va + kBlock, kBlock, blocks[1]);
    ze::List init(rt, card, ze::List::immediate);
    init.copy(P, host_P.data(), host_P.size() * 4);
    init.fill(R, zero.data(), sizeof(float), rn * 4);
    init.copy(inject, host_inj.data(), host_inj.size() * 4);
    init.copy(plan, &host_plan, sizeof host_plan);
    init.synchronize();
    L.execute();
    L.synchronize();
    std::vector<float> out(rn, 0.0f);
    ze::List back(rt, card, ze::List::immediate);
    back.copy(out.data(), R, rn * 4);
    back.synchronize();
    const size_t bad = differing(out, 1.0f, 1e-5f) + not_finite(out);
    if (bad) {
      std::printf("FAIL a recorded kernel does not read a block mapped after it was recorded: %zu of %zu wrong\n",
                  bad, rn);
      failures++;
    } else {
      std::printf("a kernel recorded before its block was mapped reads it\n");
    }
  }

  // Part 2: the same kernel reading blocks 0 and 1 while block 2 is unmapped and mapped again beside it. Its reads
  // must stay what the blocks hold: 1.0 summed kPasses times, never 0xFFFF or NaN.
  rt.vm_map(va + 2 * kBlock, kBlock, blocks[2]);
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
  for (size_t i = 0; i < iterations; i++) {
    blank.execute();
    work.execute();
    // Beside the list, as the KV split's remap runs beside the steps: the third block leaves its place and comes back.
    rt.vm_unmap(va + 2 * kBlock, kBlock);
    rt.vm_map(va + 2 * kBlock, kBlock, blocks[2]);
    work.synchronize();
    ze::List back(rt, card, ze::List::immediate);
    back.copy(out.data(), R, rn * 4);
    back.synchronize();
    nan += not_finite(out);
    bad += differing(out, want, want * 1e-4f);
  }
  if (nan || bad) {
    std::printf("FAIL a block mapped and unmapped beside the list corrupts its reads: %zu not finite, %zu not %.1f\n",
                nan, bad, (double)want);
    failures++;
  } else {
    std::printf("a block mapped and unmapped beside the list leaves its reads at %.1f over %zu runs\n", (double)want,
                iterations);
  }

  if (failures) return 1;
  std::printf("vm_remap_test: ok\n");
  return 0;
}
