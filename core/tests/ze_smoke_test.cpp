// A kernel built by ocloc runs on every card, and a card waits on an event another card signals: the form of the
// exchanges between the cards. The lists are regular (recorded) lists, submitted in reverse order so that each
// wait is submitted before its signal; an immediate list blocks the host in that case. ENGINE_EXPECT_GPUS=N makes
// it fail unless N cards ran.
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <memory>
#include <sstream>
#include <string>

#include "prof/prof.h"
#include "test_util.h"
#include "ze/library.h"
#include "ze/ze.h"

using namespace engine;

namespace {

int64_t json_int(const std::string &line, const char *key) {
  const std::string pat = std::string("\"") + key + "\":";
  const size_t p = line.find(pat);
  return p == std::string::npos ? -1 : std::strtoll(line.c_str() + p + pat.size(), nullptr, 10);
}

}  // namespace

int main() {
  if (test::gpus() == 0) return test::no_gpu();
  ze::Runtime rt;
  const uint32_t n = 1024;
  std::vector<std::unique_ptr<ze::Module>> mods;
  std::vector<std::unique_ptr<ze::List>> lists;
  ze::EventPool events(rt, rt.ncards());
  auto *buf = static_cast<uint32_t *>(rt.alloc_host(n * sizeof(uint32_t) * rt.ncards()));
  for (uint32_t i = 0; i < n * rt.ncards(); i++) buf[i] = 0xffffffffu;
  for (uint32_t c = 0; c < rt.ncards(); c++) {
    const auto &card = rt.cards()[c];
    std::printf("card %u: %s at %s, %.2f GiB, shared system USM 0x%x\n", c, card.name.c_str(), card.pci.c_str(),
                card.memory / 1073741824.0, card.shared_system);
    mods.push_back(std::make_unique<ze::Module>(rt, c, ENGINE_KERNEL_DIR "/" + card.ip() + "/smoke.bin"));
    lists.push_back(std::make_unique<ze::List>(rt, c, ze::List::regular));
  }
  // Card c writes its slice with bias c; card c > 0 first waits for card c - 1's event.
  for (uint32_t c = rt.ncards(); c-- > 0;) {
    uint32_t *slice = buf + c * n;
    uint32_t bias = 1000 * c;
    auto k = mods[c]->kernel("smoke");
    if (c > 0) lists[c]->wait({events[c - 1]});
    lists[c]->launch(k, {slice, bias}, n / 64, 1, 1, 64, 1, 1, events[c]);
    lists[c]->close();
  }
  for (uint32_t c = rt.ncards(); c-- > 0;) lists[c]->execute();
  for (auto &l : lists) l->synchronize();
  uint32_t bad = 0;
  for (uint32_t c = 0; c < rt.ncards(); c++)
    for (uint32_t i = 0; i < n; i++) bad += buf[c * n + i] != i + 1000 * c;
  EXPECT(bad == 0, "%u values wrong", bad);

  // copy_rows on each card's copy engine, in the prompt path's shape: rows of a wide source pitch into a narrower one.
  {
    const size_t rows = 5, width = 300, sp = 1000, dp = 512;
    auto *src = static_cast<uint8_t *>(rt.alloc_host(rows * sp));
    auto *back = static_cast<uint8_t *>(rt.alloc_host(rows * dp));
    for (size_t i = 0; i < rows * sp; i++) src[i] = (uint8_t)(i * 7 + 3);
    for (uint32_t c = 0; c < rt.ncards(); c++) {
      auto *dev = static_cast<uint8_t *>(rt.alloc_device(c, rows * dp));
      const uint8_t zero = 0;
      ze::List L(rt, c, ze::List::immediate, true);
      L.fill(dev, &zero, 1, rows * dp);
      L.copy_rows(dev, dp, src + 7, sp, width, rows);
      L.copy(back, dev, rows * dp);
      L.synchronize();
      uint32_t wrong = 0;
      for (size_t r = 0; r < rows; r++)
        for (size_t i = 0; i < dp; i++) wrong += back[r * dp + i] != (i < width ? src[7 + r * sp + i] : 0);
      EXPECT(wrong == 0, "card %u: copy_rows, %u bytes wrong", c, wrong);
      rt.free(dev);
    }
    rt.free(src);
    rt.free(back);
  }
  // Resubmitting one regular list after reset_list() must execute the second recording rather than seeing the old fence.
  {
    auto *out = static_cast<uint32_t *>(rt.alloc_host(n * sizeof(uint32_t)));
    for (uint32_t i = 0; i < n; i++) out[i] = 0xffffffffu;
    ze::List L(rt, 0, ze::List::regular);
    uint32_t bias = 3000;
    const ze_kernel_handle_t k = mods[0]->kernel("smoke");
    L.launch(k, {out, bias}, n / 64, 1, 1, 64);
    L.close();
    L.execute();
    L.synchronize();
    uint32_t wrong = 0;
    for (uint32_t i = 0; i < n; i++) wrong += out[i] != i + bias;
    EXPECT(wrong == 0, "reset_list run 1: %u values wrong", wrong);

    L.reset_list();
    bias = 7000;
    L.launch(k, {out, bias}, n / 64, 1, 1, 64);
    L.close();
    L.execute();
    L.synchronize();
    for (uint32_t i = 0; i < n; i++) wrong += out[i] != i + bias;
    EXPECT(wrong == 0, "reset_list run 2: %u values wrong", wrong);
    rt.free(out);
  }
  // A split regular list on a shared out-of-order queue must execute its parts in split order.
  {
    auto *out = static_cast<uint32_t *>(rt.alloc_host(n * sizeof(uint32_t)));
    for (uint32_t i = 0; i < n; i++) out[i] = 0xffffffffu;
    ze::Queue q(rt, 0, false, false);
    ze::List L(rt, q);
    const ze_kernel_handle_t k = mods[0]->kernel("smoke");
    const uint32_t b0 = 4000, b1 = 9000;
    L.launch(k, {out, b0}, n / 64, 1, 1, 64);
    L.split();
    L.launch(k, {out, b1}, n / 64, 1, 1, 64);
    L.close();
    L.execute_part(0);
    L.execute_part(1);
    L.synchronize_part(1);
    uint32_t wrong = 0;
    for (uint32_t i = 0; i < n; i++) wrong += out[i] != i + b1;
    EXPECT(wrong == 0, "split list ordering: %u values wrong", wrong);
    rt.free(out);
  }
  {
    char path[] = "/tmp/c0ven-ze-prof-XXXXXX";
    const int pfd = mkstemp(path);
    EXPECT(pfd >= 0, "profile test: mkstemp");
    if (pfd >= 0) {
      close(pfd);
      prof::Config pc;
      pc.path = path;
      pc.level = 1;
      pc.gpu = 2;
      pc.stacks = false;
      pc.flush_ms = 10;
      pc.version = "test";
      prof::start(pc);
      auto *out = static_cast<uint32_t *>(rt.alloc_host(n * sizeof(uint32_t)));
      for (uint32_t i = 0; i < n; i++) out[i] = 0xffffffffu;
      ze::EventPool sig(rt, 2);
      std::vector<std::unique_ptr<ze::List>> lists2;
      {
        prof::Scope outer(prof::intern("test.gpu"), prof::Cat::kDecode);
        for (uint32_t c = 0; c < rt.ncards(); c++) {
          auto L = std::make_unique<ze::List>(rt, c, ze::List::regular);
          L->enable_gpu_profile(2, 64);
          const ze_kernel_handle_t k = mods[c]->kernel("smoke");
          L->launch(k, {out, 5000u}, n / 64, 1, 1, 64, 1, 1, sig[0]);
          L->split();
          L->launch(k, {out, 6000u}, n / 64, 1, 1, 64, 1, 1, sig[1], {sig[0]});
          L->close();
          lists2.push_back(std::move(L));
        }
        auto run = [&] {
          for (uint32_t c = rt.ncards(); c-- > 0;) lists2[c]->execute_part(0);
          for (uint32_t c = rt.ncards(); c-- > 0;) lists2[c]->execute_part(1);
          lists2[0]->synchronize_part(0);
          lists2[0]->synchronize_part(1);
          for (uint32_t c = 1; c < rt.ncards(); c++) lists2[c]->synchronize_part(1);
        };
        run();
        run();
      }
      uint32_t wrong = 0;
      for (uint32_t i = 0; i < n; i++) wrong += out[i] != i + 6000u;
      EXPECT(wrong == 0, "profiled launches with relayed signals: %u values wrong", wrong);
      rt.free(out);
      prof::stop();
      std::ifstream in(path);
      const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
      uint32_t kernels = 0, flagged = 0, boundary_gaps = 0, uncarded_gaps = 0, inside = 0;
      uint32_t submits = 0, waits = 0, resets = 0;
      int64_t outer_start = -1, outer_end = -1;
      std::vector<std::pair<int64_t, int64_t>> windows;
      std::istringstream lines(text);
      for (std::string line; std::getline(lines, line);) {
        if (line.find("\"name\":\"test.gpu\"") != std::string::npos) {
          outer_start = json_int(line, "start_ns");
          outer_end = outer_start + json_int(line, "dur_ns");
        }
        if (line.find("\"cat\":\"gpu.gap\"") != std::string::npos && line.find("\"a1\":0") != std::string::npos) {
          boundary_gaps++;
          if (line.find("\"card\":") == std::string::npos) uncarded_gaps++;
        }
        if (line.find("\"name\":\"card.submit\"") != std::string::npos) submits++;
        if (line.find("\"name\":\"card.wait\"") != std::string::npos) waits++;
        if (line.find("\"name\":\"card.reset\"") != std::string::npos) resets++;
        if (line.find("\"name\":\"smoke\"") == std::string::npos) continue;
        kernels++;
        if (line.find("\"flags\":[\"gpu\"") != std::string::npos) flagged++;
        windows.emplace_back(json_int(line, "start_ns"), json_int(line, "dur_ns"));
      }
      for (const auto &[start, dur] : windows) inside += start >= outer_start && start + dur <= outer_end;
      const size_t half = windows.size() / 2;
      int64_t first_max = 0, second_min = INT64_MAX;
      for (size_t i = 0; i < windows.size(); i++) {
        if (i < half) first_max = std::max(first_max, windows[i].first);
        else second_min = std::min(second_min, windows[i].first);
      }
      std::remove(path);
      EXPECT(kernels == 4 * rt.ncards(), "profile: %u kernel spans, expected %u", kernels, 4 * rt.ncards());
      EXPECT(flagged == kernels, "profile: %u of %u kernel spans carry the gpu flag", flagged, kernels);
      EXPECT(boundary_gaps >= 2 * rt.ncards(), "profile: %u split-part gaps for %u cards", boundary_gaps, rt.ncards());
      EXPECT(uncarded_gaps == 0, "profile: %u split-part gaps name no card", uncarded_gaps);
      EXPECT(inside == kernels, "profile: %u of %u kernel spans lie inside their host span", inside, kernels);
      EXPECT(half && second_min > first_max, "profile: the second run's spans start after the first run's");
      EXPECT(submits == 4 * rt.ncards(), "profile: %u card.submit spans, expected %u", submits, 4 * rt.ncards());
      EXPECT(resets == 4 * rt.ncards(), "profile: %u card.reset spans, expected %u", resets, 4 * rt.ncards());
      EXPECT(waits == 2 * (rt.ncards() + 1), "profile: %u card.wait spans, expected %u", waits,
             2 * (rt.ncards() + 1));
    }
  }
  // An immediate list records a second batch after its first synchronize.
  {
    char path[] = "/tmp/c0ven-ze-prof-imm-XXXXXX";
    const int pfd = mkstemp(path);
    EXPECT(pfd >= 0, "immediate profile test: mkstemp");
    if (pfd >= 0) {
      close(pfd);
      prof::Config pc;
      pc.path = path;
      pc.level = 1;
      pc.gpu = 2;
      pc.stacks = false;
      pc.flush_ms = 10;
      pc.version = "test";
      prof::start(pc);
      auto *out = static_cast<uint32_t *>(rt.alloc_host(n * sizeof(uint32_t)));
      for (uint32_t i = 0; i < n; i++) out[i] = 0xffffffffu;
      const ze_kernel_handle_t k = mods[0]->kernel("smoke");
      {
        prof::Scope outer(prof::intern("test.gpu.imm"), prof::Cat::kDecode);
        ze::List L(rt, 0, ze::List::immediate);
        L.enable_gpu_profile(2, 8);
        L.launch(k, {out, 7100u}, n / 64, 1, 1, 64);
        L.synchronize();
        L.launch(k, {out, 8100u}, n / 64, 1, 1, 64);
        L.synchronize();
      }
      prof::stop();
      std::ifstream in(path);
      const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
      uint32_t kernels = 0;
      std::istringstream lines(text);
      for (std::string line; std::getline(lines, line);)
        if (line.find("\"cat\":\"kernel\"") != std::string::npos && line.find("\"name\":\"smoke\"") != std::string::npos)
          kernels++;
      EXPECT(kernels == 2, "profile: an immediate list wrote %u kernel spans, expected 2", kernels);
      uint32_t wrong = 0;
      for (uint32_t i = 0; i < n; i++) wrong += out[i] != i + 8100u;
      EXPECT(wrong == 0, "profiled immediate launches: %u values wrong", wrong);
      rt.free(out);
      std::remove(path);
    }
  }
  if (rt.ncards() > 1) {
    ze::Library lib(rt);
    const uint64_t h0 = rt.host_bytes(), d0 = rt.device_bytes(0), d1 = rt.device_bytes(1);
    std::string why;
    const bool ok = rt.peer_access(0, 1, &lib, &why);
    EXPECT(rt.host_bytes() == h0 && rt.device_bytes(0) == d0 && rt.device_bytes(1) == d1,
           "peer_access leaked memory");
    std::printf("peer access 0 <-> 1: %s\n", ok ? "yes" : why.c_str());
  }
  if (const char *e = std::getenv("ENGINE_EXPECT_GPUS"))
    EXPECT(rt.ncards() == (uint32_t)std::atoi(e), "%u cards ran, ENGINE_EXPECT_GPUS=%s", rt.ncards(), e);
  std::printf("PASS: %u card(s)\n", rt.ncards());
  return 0;
}
