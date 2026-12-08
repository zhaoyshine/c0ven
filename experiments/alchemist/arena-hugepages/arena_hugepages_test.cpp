// Experiment: host arena read bandwidth by page backing (default, THP, hugetlb, no-THP).
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kHuge = 2ull << 20;
constexpr unsigned kThreads = 12;
constexpr int kRuns = 5;
constexpr double kUpperBoundGBs = 31.4;
constexpr uint64_t kHugePagesPerGiB = kGiB / kHuge;

volatile uint64_t g_sink;

struct Piece {
  void *map = nullptr;
  size_t map_len = 0;
  uint8_t *at = nullptr;
  uint64_t len = 0;
  bool hugetlb = false;
  bool locked = false;
  int lock_errno = 0;
};

struct Variant {
  const char *name;
  bool hugepage;
  bool no_hugepage;
  bool hugetlb;
  bool collapse;
};

uint64_t meminfo_kb(const char *key) {
  std::ifstream f("/proc/meminfo");
  std::string k, rest;
  uint64_t v = 0;
  while (f >> k) {
    if (k == key) {
      f >> v;
      return v;
    }
    std::getline(f, rest);
  }
  return 0;
}

void release(Piece &p) {
  if (p.map) munmap(p.map, p.map_len);
  p = Piece{};
}

Piece alloc_anon(uint64_t len, int advice) {
  Piece p;
  p.map_len = len + kHuge;
  void *m = mmap(nullptr, p.map_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (m == MAP_FAILED) {
    p.lock_errno = errno;
    return p;
  }
  p.map = m;
  const uintptr_t base = reinterpret_cast<uintptr_t>(m);
  const uintptr_t aligned = (base + kHuge - 1) & ~(kHuge - 1);
  const size_t head = aligned - base, tail = p.map_len - head - len;
  if (head) munmap(reinterpret_cast<void *>(base), head);
  if (tail) munmap(reinterpret_cast<void *>(aligned + len), tail);
  p.at = reinterpret_cast<uint8_t *>(aligned);
  p.len = len;
#if defined(__linux__) && defined(MLOCK_ONFAULT)
  if (mlock2(p.at, len, MLOCK_ONFAULT) == 0)
    p.locked = true;
  else
#endif
    if (mlock(p.at, len) == 0)
      p.locked = true;
    else
      p.lock_errno = errno;
  if (advice == MADV_HUGEPAGE)
    madvise(p.at, len, MADV_HUGEPAGE);
  else if (advice == MADV_NOHUGEPAGE)
    madvise(p.at, len, MADV_NOHUGEPAGE);
  return p;
}

Piece alloc_hugetlb(uint64_t len) {
  Piece p;
  int flags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB;
#ifdef MAP_HUGE_2MB
  flags |= MAP_HUGE_2MB;
#endif
  void *m = mmap(nullptr, len, PROT_READ | PROT_WRITE, flags, -1, 0);
  if (m == MAP_FAILED) {
    p.lock_errno = errno;
    return p;
  }
  p.map = m;
  p.map_len = len;
  p.at = static_cast<uint8_t *>(m);
  p.len = len;
  p.hugetlb = true;
  return p;
}

uint64_t collapse_piece(const Piece &p) {
#ifdef MADV_COLLAPSE
  uint64_t ok = 0;
  for (uint64_t o = 0; o + kHuge <= p.len; o += kHuge)
    if (madvise(p.at + o, kHuge, MADV_COLLAPSE) == 0) ok++;
  return ok;
#else
  (void)p;
  return 0;
#endif
}

struct SmapsInfo {
  uint64_t anon_huge_kb = 0;
  uint64_t kernel_kb = 0;
  uint64_t mmu_kb = 0;
};

std::vector<SmapsInfo> read_smaps(const std::vector<Piece> &ps) {
  std::vector<SmapsInfo> infos(ps.size());
  std::ifstream f("/proc/self/smaps");
  std::string line;
  int cur = -1;
  while (std::getline(f, line)) {
    unsigned long long s, e;
    if (!line.empty() && line[0] != ' ' && line[0] != '\t' &&
        std::sscanf(line.c_str(), "%llx-%llx", &s, &e) == 2) {
      cur = -1;
      for (size_t i = 0; i < ps.size(); i++) {
        const uintptr_t a = reinterpret_cast<uintptr_t>(ps[i].at);
        if (s == a || (s < a && a < e)) {
          cur = static_cast<int>(i);
          break;
        }
      }
      continue;
    }
    if (cur < 0) continue;
    uint64_t v = 0;
    if (std::sscanf(line.c_str(), "AnonHugePages: %" SCNu64 " kB", &v) == 1)
      infos[cur].anon_huge_kb += v;
    else if (std::sscanf(line.c_str(), "KernelPageSize: %" SCNu64 " kB", &v) == 1)
      infos[cur].kernel_kb = std::max(infos[cur].kernel_kb, v);
    else if (std::sscanf(line.c_str(), "MMUPageSize: %" SCNu64 " kB", &v) == 1)
      infos[cur].mmu_kb = std::max(infos[cur].mmu_kb, v);
  }
  return infos;
}

uint64_t read_pass(const std::vector<Piece> &ps, uint64_t total, unsigned threads) {
  std::vector<uint64_t> sums(threads, 0);
  std::vector<std::thread> ts;
  const uint64_t len = ps.front().len;
  const uint64_t per = (total / threads) & ~7ull;
  for (unsigned t = 0; t < threads; t++) {
    const uint64_t begin = t * per;
    const uint64_t end = (t + 1 == threads) ? (total & ~7ull) : begin + per;
    ts.emplace_back([&, t, begin, end] {
      uint64_t sum = 0;
      uint64_t g = begin;
      while (g < end) {
        const uint64_t pi = g / len;
        const uint64_t off = g - pi * len;
        const uint64_t local_end = std::min(end - pi * len, len);
        const uint8_t *p = ps[pi].at;
        for (uint64_t o = off; o < local_end; o += 8)
          sum += *reinterpret_cast<const uint64_t *>(p + o);
        g = pi * len + local_end;
      }
      sums[t] = sum;
    });
  }
  for (auto &th : ts) th.join();
  uint64_t sum = 0;
  for (const uint64_t v : sums) sum += v;
  return sum;
}

double measure(const std::vector<Piece> &ps, uint64_t total) {
  g_sink = read_pass(ps, total, kThreads);
  double best = 1e300;
  for (int r = 0; r < kRuns; r++) {
    const auto t0 = std::chrono::steady_clock::now();
    g_sink = read_pass(ps, total, kThreads);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    best = std::min(best, static_cast<double>(total) / sec / 1e9);
  }
  return best;
}

struct Coverage {
  uint64_t ranges = 0;
  uint64_t huge_bytes = 0;
  double pct() const { return ranges ? 100.0 * static_cast<double>(huge_bytes) / static_cast<double>(ranges * kHuge) : 0.0; }
};

Coverage coverage_of(const Piece &p, const SmapsInfo &s) {
  Coverage c;
  c.ranges = p.len / kHuge;
  if (p.hugetlb || s.kernel_kb == kHuge / 1024)
    c.huge_bytes = p.len;
  else
    c.huge_bytes = std::min<uint64_t>(p.len, s.anon_huge_kb * 1024);
  return c;
}

std::string lock_state(const Piece &p) {
  if (p.hugetlb) return "reserved huge pages, unlocked";
  if (p.locked) return "locked";
  return std::string("unlocked (") + std::strerror(p.lock_errno) + ")";
}

struct Result {
  const char *name = nullptr;
  bool measured = false;
  double gbs = 0;
  double coverage = 0;
};

}  // namespace

int main() {
  const uint64_t avail_kb = meminfo_kb("MemAvailable:");
  const size_t pieces = avail_kb > (8ull << 20) ? 4 : 2;
  const uint64_t hp_total = meminfo_kb("HugePages_Total:"), hp_free = meminfo_kb("HugePages_Free:");
  std::printf("arena_hugepages: %zu pieces x 1 GiB, %u threads, %d runs, min GB/s; MemAvailable %.1f GiB\n", pieces,
              kThreads, kRuns, static_cast<double>(avail_kb) / (1 << 20));
  std::printf("arena_hugepages: HugePages_Total %llu, HugePages_Free %llu\n", (unsigned long long)hp_total,
              (unsigned long long)hp_free);

  const Variant variants[] = {
      {"default", false, false, false, false},
      {"madvise(MADV_HUGEPAGE)+MADV_COLLAPSE", true, false, false, true},
      {"MAP_HUGETLB|MAP_HUGE_2MB", false, false, true, false},
      {"madvise(MADV_NOHUGEPAGE)", false, true, false, false},
  };
  std::vector<Result> results;
  double baseline = 0;

  for (const Variant &v : variants) {
    Result r;
    r.name = v.name;
    size_t n = pieces;
    if (v.hugetlb) {
      if (hp_free == 0) {
        std::printf("arena_hugepages: %s: skipped, HugePages_Free is 0\n", v.name);
        results.push_back(r);
        continue;
      }
      n = std::min<size_t>(pieces, hp_free / kHugePagesPerGiB);
      if (n == 0) {
        std::printf("arena_hugepages: %s: skipped, %llu free huge pages is under one 1 GiB piece\n", v.name,
                    (unsigned long long)hp_free);
        results.push_back(r);
        continue;
      }
    }

    std::vector<Piece> ps;
    bool alloc_failed = false;
    for (size_t i = 0; i < n; i++) {
      Piece p = v.hugetlb ? alloc_hugetlb(kGiB) : alloc_anon(kGiB, v.hugepage ? MADV_HUGEPAGE : v.no_hugepage ? MADV_NOHUGEPAGE : 0);
      if (!p.map) {
        std::printf("arena_hugepages: %s: piece %zu: mmap failed: %s\n", v.name, i, std::strerror(p.lock_errno));
        alloc_failed = true;
        break;
      }
      ps.push_back(p);
    }
    if (alloc_failed || ps.empty()) {
      for (Piece &p : ps) release(p);
      if (v.name == variants[0].name) return 77;
      results.push_back(r);
      continue;
    }

    for (Piece &p : ps) std::memset(p.at, 0xA5, p.len);
    uint64_t collapsed = 0;
    if (v.collapse)
      for (const Piece &p : ps) collapsed += collapse_piece(p);

    const uint64_t total = n * kGiB;
    const std::vector<SmapsInfo> infos = read_smaps(ps);
    const double gbs = measure(ps, total);

    uint64_t ranges = 0, huge_bytes = 0;
    std::printf("arena_hugepages: %s: %zu pieces, %s", v.name, n, lock_state(ps.front()).c_str());
    if (v.collapse) std::printf(", MADV_COLLAPSE %llu/%llu ranges", (unsigned long long)collapsed,
                                (unsigned long long)(n * kHugePagesPerGiB));
    std::printf("\n");
    for (size_t i = 0; i < ps.size(); i++) {
      const Coverage c = coverage_of(ps[i], infos[i]);
      ranges += c.ranges;
      huge_bytes += c.huge_bytes;
      std::printf("  piece %zu at %p: KernelPageSize %llu kB, MMUPageSize %llu kB, AnonHugePages %llu kB, "
                  "%llu/%llu ranges, %.1f%%\n",
                  i, static_cast<void *>(ps[i].at), (unsigned long long)infos[i].kernel_kb,
                  (unsigned long long)infos[i].mmu_kb, (unsigned long long)infos[i].anon_huge_kb,
                  (unsigned long long)(c.huge_bytes / kHuge), (unsigned long long)c.ranges, c.pct());
    }
    r.measured = true;
    r.gbs = gbs;
    r.coverage = ranges ? 100.0 * static_cast<double>(huge_bytes) / static_cast<double>(ranges * kHuge) : 0.0;
    if (!baseline) baseline = gbs;
    std::printf("arena_hugepages: %s: %.2f GB/s, %.1f%% of 2 MiB ranges in huge pages\n", v.name, gbs, r.coverage);

    for (Piece &p : ps) release(p);
    results.push_back(r);
  }

  std::printf("arena_hugepages: upper bound %.1f GB/s\n", kUpperBoundGBs);
  for (const Result &r : results) {
    if (!r.measured) {
      std::printf("arena_hugepages: %s: not measured\n", r.name);
      continue;
    }
    const double vs_base = baseline > 0 ? 100.0 * (r.gbs - baseline) / baseline : 0.0;
    const double vs_bound = 100.0 * (r.gbs - kUpperBoundGBs) / kUpperBoundGBs;
    std::printf("arena_hugepages: %s: %.2f GB/s vs default %+.1f%%, vs %.1f GB/s %+.1f%%\n", r.name, r.gbs, vs_base,
                kUpperBoundGBs, vs_bound);
  }
  return 0;
}
