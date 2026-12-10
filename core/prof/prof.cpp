#include "prof/prof.h"

#include "engine_api.h"

#include <dlfcn.h>
#include <pthread.h>
#include <signal.h>
#include <sys/syscall.h>
#include <ucontext.h>
#include <unistd.h>
#include <unwind.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cxxabi.h>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "prof/ring.h"

namespace engine::prof {
namespace {

constexpr size_t kMaxDepth = 64;
constexpr size_t kSampleRecords = 1024;
constexpr uint64_t kLostNone = UINT64_MAX;
constexpr uint32_t kCards = 8;

const char *cat_name(uint16_t c) {
  switch (static_cast<Cat>(c)) {
    case Cat::kRequest: return "request";
    case Cat::kQueue: return "queue";
    case Cat::kPlan: return "plan";
    case Cat::kPrompt: return "prompt";
    case Cat::kDecode: return "decode";
    case Cat::kDraft: return "draft";
    case Cat::kLayer: return "layer";
    case Cat::kKernel: return "kernel";
    case Cat::kCopy: return "copy";
    case Cat::kCpuExpert: return "cpu.expert";
    case Cat::kCpuPool: return "cpu.pool";
    case Cat::kSwap: return "swap";
    case Cat::kIo: return "io";
    case Cat::kNgram: return "ngram";
    case Cat::kLoad: return "load";
    case Cat::kSync: return "sync";
    case Cat::kControl: return "control";
    case Cat::kSample: return "sample";
    case Cat::kGpuGap: return "gpu.gap";
  }
  return "other";
}

struct ThreadState {
  ThreadState(size_t cap, bool stacks, uint16_t s) : ring(cap), samples(stacks ? kSampleRecords : 0), slot(s) {}

  Ring<Record> ring;
  Ring<StackSample> samples;
  uint16_t slot = 0;
  std::atomic<uint64_t> seq{0};
  size_t depth = 0;
  uint64_t stack[kMaxDepth] = {};
  Context ctx;
  uint32_t tid = 0;
  pthread_t thread{};
  uint64_t session = 0;  // the start() that last announced this state's thread line
  std::atomic<bool> alive{true};
  std::atomic<bool> samplable{true};
  std::atomic<uint64_t> lost_samples{0};
  std::unique_ptr<char[]> alt_stack;
  char name[16] = {};

  uint64_t begin(uint64_t *parent, uint16_t *flags) {
    const uint64_t id = (static_cast<uint64_t>(slot) << 48) | (seq.fetch_add(1, std::memory_order_relaxed) + 1);
    *parent = depth ? stack[depth - 1] : 0;
    *flags = 0;
    if (depth < kMaxDepth)
      stack[depth++] = id;
    else
      *flags |= kDepthOverflow;
    return id;
  }

  uint64_t leaf(uint64_t *parent) {
    const uint64_t id = (static_cast<uint64_t>(slot) << 48) | (seq.fetch_add(1, std::memory_order_relaxed) + 1);
    *parent = depth ? stack[depth - 1] : 0;
    return id;
  }

  void note_lost(uint64_t id) {
    uint64_t first = lost_first.load(std::memory_order_relaxed);
    while (id < first && !lost_first.compare_exchange_weak(first, id, std::memory_order_relaxed)) {
    }
    uint64_t last = lost_last.load(std::memory_order_relaxed);
    while (id > last && !lost_last.compare_exchange_weak(last, id, std::memory_order_relaxed)) {
    }
    lost_count.fetch_add(1, std::memory_order_relaxed);
  }

  void emit(Record &r) {
    r.thread_slot = slot;
    if (!ring.try_push(r)) note_lost(r.id);
  }

  std::atomic<uint64_t> lost_first{kLostNone};
  std::atomic<uint64_t> lost_last{0};
  std::atomic<uint64_t> lost_count{0};
};

struct Profiler {
  ~Profiler() {
    if (on.load(std::memory_order_relaxed)) stop();
  }

  std::atomic<bool> on{false};
  std::atomic<bool> stopping{false};
  std::atomic<uint64_t> session{0};
  Config cfg;
  std::mutex mu;  // threads, start/stop
  std::condition_variable cv;
  std::vector<std::shared_ptr<ThreadState>> threads;
  std::atomic<uint16_t> next_slot{1};

  std::mutex name_mu;
  std::unordered_map<std::string, uint32_t> name_ids;
  std::vector<std::string> names{std::string()};

  std::mutex ctl_mu;
  std::vector<std::string> ctl;

  std::thread writer;
  std::thread sampler;
  std::atomic<bool> sampling_on{false};
  struct sigaction prev_sig {};
  bool sig_installed = false;
  FILE *f = nullptr;
  std::string buf;
  std::string meta;
  std::atomic<uint64_t> bytes{0};
  std::atomic<uint64_t> spans{0};
  std::atomic<uint64_t> samples{0};
  std::atomic<uint64_t> dropped{0};
  std::atomic<uint64_t> lost{0};
  uint64_t started_ns = 0;
  std::atomic<uint64_t> files{0};
  std::string base_path;
  bool failed = false;

  std::string name_of(uint32_t id) {
    std::lock_guard<std::mutex> lk(name_mu);
    return id < names.size() ? names[id] : std::string();
  }

  uint32_t intern_name(const char *s) {
    if (!s || !*s) return 0;
    std::lock_guard<std::mutex> lk(name_mu);
    auto it = name_ids.find(s);
    if (it != name_ids.end()) return it->second;
    const uint32_t id = static_cast<uint32_t>(names.size());
    names.emplace_back(s);
    name_ids.emplace(names.back(), id);
    return id;
  }
};

Profiler &profiler() {
  static Profiler p;
  return p;
}

void json_escape(std::string &out, const std::string &s) {
  out += '"';
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char b[8];
          std::snprintf(b, sizeof b, "\\u%04x", c);
          out += b;
        } else {
          out += static_cast<char>(c);
        }
    }
  }
  out += '"';
}

void announce(Profiler &p, const ThreadState &ts) {
  char head[96];
  std::snprintf(head, sizeof head, "{\"event\":\"thread\",\"slot\":%u,\"tid\":%u,\"name\":", ts.slot, ts.tid);
  std::string line(head);
  json_escape(line, std::string(ts.name, strnlen(ts.name, sizeof ts.name)));
  line += "}\n";
  std::lock_guard<std::mutex> lk(p.ctl_mu);
  p.ctl.emplace_back(std::move(line));
}

thread_local ThreadState *tls_state = nullptr;
thread_local bool tls_no_sample = false;

struct TlsHolder {
  std::shared_ptr<ThreadState> state;
  ~TlsHolder() {
    if (state) state->alive.store(false, std::memory_order_relaxed);
  }
};
thread_local TlsHolder tls_holder;

struct UnwindBuf {
  StackSample *sample;
};

_Unwind_Reason_Code unwind_cb(struct _Unwind_Context *ctx, void *p) {
  auto *b = static_cast<UnwindBuf *>(p);
  const uintptr_t ip = _Unwind_GetIP(ctx);
  if (ip && b->sample->n < 64) b->sample->pc[b->sample->n++] = ip;
  return _URC_NO_REASON;
}

void on_sigprof(int, siginfo_t *, void *uctx) {
  ThreadState *ts = tls_state;
  if (!ts || !ts->alive.load(std::memory_order_relaxed) || !ts->samplable.load(std::memory_order_relaxed)) return;
  StackSample s;
  s.id = (static_cast<uint64_t>(ts->slot) << 48) | (ts->seq.fetch_add(1, std::memory_order_relaxed) + 1);
  s.trace = ts->ctx.trace, s.plan = ts->ctx.plan, s.slot = ts->ctx.slot, s.thread_slot = ts->slot;
  if (auto *uc = static_cast<ucontext_t *>(uctx)) s.pc[s.n++] = uc->uc_mcontext.gregs[REG_RIP];
  UnwindBuf b{&s};
  _Unwind_Backtrace(unwind_cb, &b);
  if (!ts->samples.try_push(s)) ts->lost_samples.fetch_add(1, std::memory_order_relaxed);
}

ThreadState &state() {
  Profiler &p = profiler();
  if (!tls_holder.state) {
    std::shared_ptr<ThreadState> ts;
    {
      std::lock_guard<std::mutex> lk(p.mu);
      for (auto &c : p.threads)
        if (!c->alive.load(std::memory_order_acquire) && c->ring.empty() && c->samples.empty() &&
            (!p.cfg.stacks || c->samples.capacity())) {
          ts = c;
          break;
        }
      if (!ts) {
        ts = std::make_shared<ThreadState>(p.cfg.ring_records, p.cfg.stacks, p.next_slot.fetch_add(1));
        p.threads.push_back(ts);
      }
      // Fill the identity before alive lets the sampler read it. alive is published under mu so the writer cannot
      // recycle a state a new thread is claiming.
      ts->depth = 0;
      ts->ctx = {};
      ts->tid = static_cast<uint32_t>(::syscall(SYS_gettid));
      ts->thread = pthread_self();
      pthread_getname_np(ts->thread, ts->name, sizeof ts->name);
      ts->session = 0;
      ts->lost_first.store(kLostNone, std::memory_order_relaxed);
      ts->lost_last.store(0, std::memory_order_relaxed);
      ts->lost_count.store(0, std::memory_order_relaxed);
      ts->lost_samples.store(0, std::memory_order_relaxed);
      ts->samplable.store(!tls_no_sample, std::memory_order_relaxed);
      ts->session = p.session.load(std::memory_order_relaxed);
      announce(p, *ts);
      ts->alive.store(true, std::memory_order_release);
    }
    if (p.cfg.stacks) {
      if (!ts->alt_stack) ts->alt_stack = std::make_unique<char[]>(1 << 16);
      stack_t ss{};
      ss.ss_sp = ts->alt_stack.get();
      ss.ss_size = 1 << 16;
      ss.ss_flags = 0;
      sigaltstack(&ss, nullptr);
    }
    tls_state = ts.get();
    tls_holder.state = std::move(ts);
  }
  ThreadState &ts = *tls_holder.state;
  const uint64_t session = p.session.load(std::memory_order_relaxed);
  if (ts.session != session) {
    // The writer never reads the identity fields: the owning thread writes the thread line itself.
    ts.session = session;
    announce(p, ts);
  }
  return ts;
}

void append_flags(std::string &out, uint16_t flags) {
  if (!flags) return;
  out += ",\"flags\":[";
  bool first = true;
  const std::pair<uint16_t, const char *> all[] = {{static_cast<uint16_t>(kGpu), "gpu"},
                                                   {static_cast<uint16_t>(kOrphan), "orphan"},
                                                   {static_cast<uint16_t>(kDepthOverflow), "depth_overflow"},
                                                   {static_cast<uint16_t>(kTruncated), "truncated"},
                                                   {static_cast<uint16_t>(kExplicitParent), "explicit_parent"}};
  for (const auto &[bit, name] : all) {
    if (!(flags & bit)) continue;
    if (!first) out += ',';
    out += '"';
    out += name;
    out += '"';
    first = false;
  }
  out += ']';
}

std::string demangle(const char *name) {
  if (!name) return {};
  int status = 0;
  char *out = abi::__cxa_demangle(name, nullptr, nullptr, &status);
  if (status != 0 || !out) return name;
  std::string s(out);
  std::free(out);
  return s;
}

void append_sample(std::string &out, const StackSample &s) {
  char head[192];
  std::snprintf(head, sizeof head,
                "{\"event\":\"sample\",\"id\":%llu,\"trace\":%llu,\"plan\":%u,\"slot\":%d,\"tid\":%u,\"stack\":[",
                static_cast<unsigned long long>(s.id), static_cast<unsigned long long>(s.trace),
                static_cast<unsigned>(s.plan), s.slot == UINT32_MAX ? -1 : static_cast<int>(s.slot),
                static_cast<unsigned>(s.thread_slot));
  out += head;
  for (uint16_t i = 0; i < s.n; i++) {
    if (i) out += ',';
    char pc[40];
    std::snprintf(pc, sizeof pc, "{\"pc\":\"0x%llx\"", static_cast<unsigned long long>(s.pc[i]));
    out += pc;
    Dl_info info{};
    if (dladdr(reinterpret_cast<void *>(s.pc[i]), &info) && info.dli_sname && *info.dli_sname) {
      out += ",\"sym\":";
      json_escape(out, demangle(info.dli_sname));
    }
    out += '}';
  }
  out += "]}\n";
}

}  // namespace

bool active() { return profiler().on.load(std::memory_order_relaxed); }
bool gpu_on() { return active() && profiler().cfg.gpu != 0; }
const Config &config() { return profiler().cfg; }

uint64_t now_ns() {
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::steady_clock::now().time_since_epoch())
                                   .count());
}

uint32_t intern(const char *name) { return profiler().intern_name(name); }

Context context() {
  if (!active()) return {};
  return state().ctx;
}

uint64_t current_span() {
  if (!active()) return 0;
  ThreadState &s = state();
  return s.depth ? s.stack[s.depth - 1] : 0;
}

ContextGuard::ContextGuard(uint64_t trace, uint32_t slot, uint32_t plan) {
  on_ = active();
  if (!on_) return;
  ThreadState &s = state();
  saved_ = s.ctx;
  s.ctx = {trace, slot, plan};
}

ContextGuard::~ContextGuard() {
  if (on_) state().ctx = saved_;
}

Scope::Scope(uint32_t name, Cat cat, uint64_t a0, uint64_t a1) {
  on_ = active();
  if (!on_) return;
  name_ = name, cat_ = cat, a0_ = a0, a1_ = a1;
  ThreadState &s = state();
  start_ = now_ns();
  trace_ = s.ctx.trace, slot_ = s.ctx.slot, plan_ = s.ctx.plan;
  id_ = s.begin(&parent_, &flags_);
}

Scope::Scope(uint32_t name, Cat cat, uint64_t start_ns, uint64_t end_ns, uint64_t a0, uint64_t a1) {
  if (!active()) return;
  ThreadState &s = state();
  Record r;
  r.id = s.leaf(&r.parent);
  r.trace = s.ctx.trace, r.slot = s.ctx.slot, r.plan = s.ctx.plan;
  r.name = name, r.cat = static_cast<uint16_t>(cat);
  r.start_ns = start_ns, r.dur_ns = end_ns > start_ns ? end_ns - start_ns : 0;
  r.arg0 = a0, r.arg1 = a1;
  s.emit(r);
}

Scope::~Scope() {
  if (!on_) return;
  ThreadState &s = state();
  if (s.depth && !(flags_ & kDepthOverflow)) s.depth--;
  Record r;
  r.id = id_, r.parent = parent_;
  r.trace = trace_, r.slot = slot_, r.plan = plan_;
  r.name = name_, r.cat = static_cast<uint16_t>(cat_), r.flags = flags_;
  r.start_ns = start_;
  const uint64_t end = now_ns();
  r.dur_ns = end > start_ ? end - start_ : 0;
  r.arg0 = a0_, r.arg1 = a1_;
  s.emit(r);
}

void emit_child(uint64_t parent, uint32_t name, Cat cat, uint64_t start_ns, uint64_t dur_ns, uint64_t a0, uint64_t a1,
                uint64_t trace, uint32_t slot, uint32_t plan, uint16_t flags, uint32_t card) {
  if (!active()) return;
  ThreadState &s = state();
  Record r;
  r.id = s.leaf(&r.parent);
  r.parent = parent;
  r.flags |= kExplicitParent | flags;
  r.trace = trace, r.slot = slot, r.plan = plan;
  r.name = name, r.cat = static_cast<uint16_t>(cat);
  r.start_ns = start_ns, r.dur_ns = dur_ns, r.arg0 = a0, r.arg1 = a1;
  r.card = card;
  s.emit(r);
}

void gpu_clock(uint32_t card, uint64_t timer_hz, uint64_t mask, int64_t offset_ns, int64_t error_ns,
               const char *source) {
  Profiler &p = profiler();
  if (!p.on.load(std::memory_order_relaxed) || card >= kCards) return;
  char line[512];
  std::snprintf(line, sizeof line,
                "{\"event\":\"gpu_clock\",\"card\":%u,\"timer_hz\":%llu,\"mask\":\"0x%llx\",\"offset_ns\":%lld,"
                "\"error_ns\":%lld,\"source\":\"%s\"}\n",
                card, static_cast<unsigned long long>(timer_hz), static_cast<unsigned long long>(mask),
                static_cast<long long>(offset_ns), static_cast<long long>(error_ns), source ? source : "");
  std::lock_guard<std::mutex> lk(p.ctl_mu);
  p.ctl.emplace_back(line);
}

void no_sample() {
  tls_no_sample = true;
  if (tls_state) tls_state->samplable.store(false, std::memory_order_relaxed);
}

void gpu_run(uint32_t card, const GpuLaunch *launches, size_t n, const uint64_t *ns, size_t n_ns, uint64_t parent,
             uint64_t trace, uint32_t slot, uint32_t plan, bool pairs) {
  if (!active() || !launches || !ns || card >= kCards) return;
  if (pairs) {
    for (size_t i = 0; i < n; i++) {
      const size_t a = 2 * i, b = 2 * i + 1;
      if (b >= n_ns) break;
      const uint64_t start = ns[a], end = ns[b];
      const GpuLaunch &l = launches[i];
      emit_child(parent, l.name, static_cast<Cat>(l.cat), start, end > start ? end - start : 0, l.layer, l.extra,
                 trace, slot, plan, kGpu, card);
      if (i + 1 < n && b + 1 < n_ns) {
        const uint64_t gap0 = end, gap1 = ns[b + 1];
        if (gap1 > gap0) {
          static const uint32_t kGap = intern("gpu.gap");
          emit_child(parent, kGap, Cat::kGpuGap, gap0, gap1 - gap0, card, l.layer, trace, slot, plan, kGpu, card);
        }
      }
    }
    return;
  }
  // One span per layer, from its first launch's start to its last launch's end.
  for (size_t i = 0; i < n;) {
    const uint32_t layer = launches[i].layer;
    const size_t begin = i;
    while (i < n && launches[i].layer == layer) i++;
    const size_t end = i;
    const uint64_t start = ns[2 * begin], stop = ns[2 * end - 1];
    static const uint32_t kLayer = intern("layer");
    emit_child(parent, kLayer, Cat::kLayer, start, stop > start ? stop - start : 0, layer, end - begin, trace, slot,
               plan, kGpu, card);
  }
}

void start(const Config &c) {
  Profiler &p = profiler();
  if (p.on.load()) return;
  p.cfg = c;
  p.stopping.store(false);
  p.sampling_on.store(false);
  p.bytes.store(0);
  p.spans.store(0);
  p.samples.store(0);
  p.dropped.store(0);
  p.lost.store(0);
  p.files.store(0);
  p.buf.clear();
  p.base_path = c.path;
  p.failed = false;
  {
    std::lock_guard<std::mutex> lk(p.ctl_mu);
    p.ctl.clear();
  }
  p.session.fetch_add(1, std::memory_order_relaxed);
  p.f = std::fopen(c.path.c_str(), "w");
  if (p.f) {
    p.base_path = c.path;
  } else {
    const size_t slash = c.path.rfind('/');
    const std::string alt = "/tmp/" + (slash == std::string::npos ? c.path : c.path.substr(slash + 1));
    p.f = std::fopen(alt.c_str(), "w");
    if (!p.f) {
      p.failed = true;
      return;
    }
    p.base_path = alt;
  }
  std::fprintf(stderr, "engine: profile: %s\n", p.base_path.c_str());
  p.files = 1;
  p.started_ns = now_ns();
  char meta[512];
  std::snprintf(meta, sizeof meta,
                "{\"event\":\"meta\",\"schema\":\"c0ven.profile/1\",\"created_ns\":%llu,\"pid\":%d,"
                "\"version\":\"%s\",\"abi\":%d,\"clock\":\"CLOCK_MONOTONIC\",\"level\":%d,\"gpu\":%d,"
                "\"stacks\":%s,\"slots\":%u,\"cards\":%u}\n",
                static_cast<unsigned long long>(p.started_ns), static_cast<int>(::getpid()), c.version.c_str(),
                ENGINE_API_VERSION, c.level, c.gpu, c.stacks ? "true" : "false", c.slots, c.cards);
  p.meta = meta;
  p.buf += p.meta;
  p.writer = std::thread([&p] {
    uint64_t part_bytes = 0;
    bool rotate_failed = false;
    for (;;) {
      std::vector<std::shared_ptr<ThreadState>> threads;
      {
        std::lock_guard<std::mutex> lk(p.mu);
        threads = p.threads;
      }
      {
        std::lock_guard<std::mutex> lk(p.ctl_mu);
        for (std::string &line : p.ctl) p.buf += line;
        p.ctl.clear();
      }
      bool any = false;
      for (auto &ts : threads) {
        Record r;
        while (ts->ring.pop(r)) {
          any = true;
          p.spans++;
          const std::string name = p.name_of(r.name);
          char head[256];
          std::snprintf(head, sizeof head,
                        "{\"event\":\"span\",\"id\":%llu,\"parent\":%llu,\"trace\":%llu,\"name\":",
                        static_cast<unsigned long long>(r.id), static_cast<unsigned long long>(r.parent),
                        static_cast<unsigned long long>(r.trace));
          p.buf += head;
          json_escape(p.buf, name);
          char rest[320];
          std::snprintf(rest, sizeof rest,
                        ",\"cat\":\"%s\",\"tid\":%u,\"plan\":%u,\"slot\":%d,\"start_ns\":%llu,\"dur_ns\":%llu,"
                        "\"args\":{\"a0\":%llu,\"a1\":%llu}",
                        cat_name(r.cat), ts->slot, r.plan, r.slot == UINT32_MAX ? -1 : static_cast<int>(r.slot),
                        static_cast<unsigned long long>(r.start_ns), static_cast<unsigned long long>(r.dur_ns),
                        static_cast<unsigned long long>(r.arg0), static_cast<unsigned long long>(r.arg1));
          p.buf += rest;
          if (r.card != UINT32_MAX) {
            char on_card[32];
            std::snprintf(on_card, sizeof on_card, ",\"card\":%u", r.card);
            p.buf += on_card;
          }
          append_flags(p.buf, r.flags);
          p.buf += "}\n";
        }
        StackSample sm;
        while (ts->samples.pop(sm)) {
          p.samples.fetch_add(1, std::memory_order_relaxed);
          append_sample(p.buf, sm);
        }
        const uint64_t sl = ts->lost_samples.exchange(0);
        if (sl) p.dropped.fetch_add(sl, std::memory_order_relaxed);
        const uint64_t d = ts->lost_count.exchange(0);
        if (d) {
          const uint64_t first = ts->lost_first.exchange(kLostNone);
          const uint64_t last = ts->lost_last.exchange(0);
          p.lost += d;
          char line[192];
          std::snprintf(line, sizeof line,
                        "{\"event\":\"lost\",\"tid\":%u,\"first\":%llu,\"last\":%llu,\"count\":%llu}\n", ts->slot,
                        static_cast<unsigned long long>(first == kLostNone ? 0 : first),
                        static_cast<unsigned long long>(last), static_cast<unsigned long long>(d));
          p.buf += line;
        }
      }
      if (p.buf.size() >= (1u << 20) || p.failed) {
        if (p.f && (!p.buf.empty())) {
          const size_t w = std::fwrite(p.buf.data(), 1, p.buf.size(), p.f);
          p.bytes += w;
          part_bytes += w;
          p.buf.clear();
          std::fflush(p.f);
        }
        if (p.f && !rotate_failed && p.cfg.max_bytes && part_bytes >= p.cfg.max_bytes) {
          const uint64_t part = p.files.load(std::memory_order_relaxed) + 1;
          std::string next = p.base_path;
          if (next.size() >= 6 && next.compare(next.size() - 6, 6, ".jsonl") == 0) next.resize(next.size() - 6);
          next += "-p" + std::to_string(part) + ".jsonl";
          if (FILE *nf = std::fopen(next.c_str(), "w")) {
            std::fclose(p.f);
            p.f = nf;
            p.files.store(part, std::memory_order_relaxed);
            part_bytes = std::fwrite(p.meta.data(), 1, p.meta.size(), p.f);
            p.bytes += part_bytes;
            std::fflush(p.f);
            std::fprintf(stderr, "engine: profile: %s\n", next.c_str());
          } else {
            rotate_failed = true;
            std::fprintf(stderr, "engine: profile: cannot start %s; the part keeps growing\n", next.c_str());
          }
        }
      }
      if (any) continue;
      std::unique_lock<std::mutex> lk(p.mu);
      const bool done = p.stopping.load();
      if (done) break;
      // Wake at least every 20 ms while idle: a dead thread's ring must drain before its state can be reused.
      p.cv.wait_for(lk, std::chrono::milliseconds(p.cfg.flush_ms < 20 ? p.cfg.flush_ms : 20),
                    [&p] { return p.stopping.load(); });
    }
    if (p.f && !p.buf.empty()) {
      p.bytes += std::fwrite(p.buf.data(), 1, p.buf.size(), p.f);
      p.buf.clear();
    }
    char summary[256];
    std::snprintf(summary, sizeof summary,
                  "{\"event\":\"summary\",\"spans\":%llu,\"samples\":%llu,\"dropped\":%llu,\"lost\":%llu,"
                  "\"bytes\":%llu,\"files\":%llu,\"elapsed_ns\":%llu}\n",
                  static_cast<unsigned long long>(p.spans.load()),
                  static_cast<unsigned long long>(p.samples.load()),
                  static_cast<unsigned long long>(p.dropped.load()),
                  static_cast<unsigned long long>(p.lost.load()), static_cast<unsigned long long>(p.bytes.load()),
                  static_cast<unsigned long long>(p.files.load()),
                  static_cast<unsigned long long>(now_ns() - p.started_ns));
    if (p.f) {
      std::fwrite(summary, 1, std::strlen(summary), p.f);
      std::fflush(p.f);
      std::fclose(p.f);
      p.f = nullptr;
    }
  });
  p.on.store(true);
}

void start_sampling() {
  Profiler &p = profiler();
  if (!p.on.load(std::memory_order_relaxed) || !p.cfg.stacks) return;
  if (p.sampling_on.exchange(true)) return;
  struct sigaction sa {};
  sa.sa_sigaction = on_sigprof;
  sa.sa_flags = SA_SIGINFO | SA_ONSTACK | SA_RESTART;
  sigemptyset(&sa.sa_mask);
  if (sigaction(SIGPROF, &sa, &p.prev_sig) != 0) {
    p.sampling_on.store(false);
    return;
  }
  p.sig_installed = true;
  p.sampler = std::thread([&p] {
    while (!p.stopping.load(std::memory_order_relaxed)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      std::vector<std::shared_ptr<ThreadState>> threads;
      {
        std::lock_guard<std::mutex> lk(p.mu);
        threads = p.threads;
      }
      for (auto &ts : threads)
        if (ts->alive.load(std::memory_order_acquire) && ts->samplable.load(std::memory_order_relaxed) && ts->thread)
          pthread_kill(ts->thread, SIGPROF);
    }
  });
}

void stop() {
  Profiler &p = profiler();
  if (!p.on.load()) return;
  p.on.store(false);
  p.stopping.store(true);
  p.cv.notify_all();
  if (p.sampler.joinable()) p.sampler.join();
  p.sampling_on.store(false);
  if (p.sig_installed) {
    sigaction(SIGPROF, &p.prev_sig, nullptr);
    p.sig_installed = false;
  }
  if (p.writer.joinable()) p.writer.join();
}

void flush() { profiler().cv.notify_all(); }

Stats stats() {
  Profiler &p = profiler();
  return {p.spans.load(std::memory_order_relaxed),
          p.dropped.load(std::memory_order_relaxed) + p.lost.load(std::memory_order_relaxed),
          p.bytes.load(std::memory_order_relaxed), p.files.load(std::memory_order_relaxed)};
}

size_t thread_states() {
  Profiler &p = profiler();
  std::lock_guard<std::mutex> lk(p.mu);
  return p.threads.size();
}

}  // namespace engine::prof
