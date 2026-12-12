// nf_scan (kernels/models/qwen4exp/alchemist/nf_scan.cl) answers one question about a block of fp16 values: does it
// hold an inf or a NaN. It reads the exponent bits, so the answer does not depend on a conversion: every fp16 value
// whose five exponent bits are ones is inf or NaN, and every other one is finite.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "tests/test_util.h"
#include "ze/library.h"

using namespace engine;

namespace {

// fp16 bit patterns: 1.0, -2.0, the smallest subnormal, inf, -inf, a quiet NaN, a signalling NaN.
constexpr uint16_t kValues[] = {0x3c00, 0xc000, 0x0001, 0x7c00, 0xfc00, 0x7e00, 0x7c01};

uint32_t run(ze::Runtime &rt, ze::Library &lib, uint32_t card, const std::vector<uint16_t> &v, bool *flag) {
  auto *x = static_cast<uint16_t *>(rt.alloc_device(card, v.size() * 2));
  auto *f = static_cast<uint32_t *>(rt.alloc_device(card, 4));
  const uint32_t zero = 0;
  ze::List up(rt, card, ze::List::immediate);
  up.copy(x, v.data(), v.size() * 2);
  up.copy(f, &zero, 4);
  up.synchronize();
  ze::List list(rt, card, ze::List::immediate);
  const uint32_t n = (uint32_t)v.size();
  list.launch(lib.get(card, "qwen4exp_nf_scan", "nf_scan"), {x, n, f}, (n + 16383) / 16384, 1, 1, 64);
  list.synchronize();
  uint32_t out = 0;
  ze::List down(rt, card, ze::List::immediate);
  down.copy(&out, f, 4);
  down.synchronize();
  *flag = out != 0;
  return out;
}

}  // namespace

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  ze::Library lib(rt);
  const uint32_t card = 0;
  int failures = 0;

  // Every finite pattern, the smallest subnormal included: no word may be set.
  std::vector<uint16_t> finite;
  for (uint32_t i = 0; i < 4096; i++)
    if ((i & 0x7c00u) != 0x7c00u) finite.push_back((uint16_t)i);
  for (uint16_t v : kValues)
    if ((v & 0x7c00u) != 0x7c00u) finite.push_back(v);
  bool flag = true;
  const uint32_t a = run(rt, lib, card, finite, &flag);
  if (a || flag) {
    std::printf("nf_scan set %u for %zu finite values\n", a, finite.size());
    failures++;
  }
  // One inf among them, then one NaN: either sets the word.
  for (uint16_t bad : {uint16_t{0x7c00}, uint16_t{0x7e00}, uint16_t{0xfc00}}) {
    std::vector<uint16_t> v = finite;
    v.push_back(bad);
    const uint32_t b = run(rt, lib, card, v, &flag);
    if (!b || !flag) {
      std::printf("nf_scan missed %04x among %zu values: %u\n", bad, v.size(), b);
      failures++;
    }
  }

  std::printf("nf_scan: %s\n", failures ? "FAILED" : "ok");
  return failures ? 1 : 0;
}
