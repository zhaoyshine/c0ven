// The runtime profiler: when on, every instrumented scope and every GPU launch becomes one record in a JSONL stream.
// start() is called once at engine_open, before any instrumented code runs (docs/PROFILING.md).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace engine::prof {

enum class Cat : uint16_t {
  kRequest = 1,
  kQueue,
  kPlan,
  kPrompt,
  kDecode,
  kDraft,
  kLayer,
  kKernel,
  kCopy,
  kCpuExpert,
  kCpuPool,
  kSwap,
  kIo,
  kNgram,
  kLoad,
  kSync,
  kControl,
  kSample,
  kGpuGap,
};

enum Flag : uint16_t {
  kGpu = 1u << 0,
  kOrphan = 1u << 1,
  kDepthOverflow = 1u << 2,
  kTruncated = 1u << 3,
  kExplicitParent = 1u << 4,
};

// 80 bytes: written by the owning thread into its ring, read only by the writer thread.
struct Record {
  uint64_t id = 0;        // (thread_slot << 48) | a per-thread sequence number from 1
  uint64_t parent = 0;
  uint64_t trace = 0;     // the request's id; 0 for work no one request owns
  uint64_t start_ns = 0;  // the steady clock, or the card's clock converted to it (kGpu)
  uint64_t dur_ns = 0;
  uint64_t arg0 = 0;      // rows, misses, bytes, slots mask, layer, ...
  uint64_t arg1 = 0;
  uint32_t name = 0;  // interned in the profiler's name table
  uint16_t cat = 0;
  uint16_t flags = 0;
  uint32_t slot = UINT32_MAX;
  uint32_t plan = 0;
  uint16_t thread_slot = 0;
  uint32_t card = UINT32_MAX;  // the card a GPU span ran on; UINT32_MAX for host spans
};

// One sampled call stack: the interrupted PC first, then the return addresses the unwinder found.
struct StackSample {
  uint64_t id = 0;
  uint64_t trace = 0;
  uint64_t plan = 0;
  uint32_t slot = UINT32_MAX;
  uint16_t thread_slot = 0;
  uint16_t n = 0;
  uint64_t pc[64] = {};
};

struct Config {
  std::string path;          // empty: off
  int level = 3;             // 1 host, 2 host and layers, 3 everything
  int gpu = 2;               // 0 off, 1 per layer, 2 per launch
  bool stacks = true;        // sample call stacks at 50 Hz
  size_t ring_records = 16384;
  uint64_t max_bytes = 0;    // 0: one file
  unsigned flush_ms = 1000;
  std::string version;
  uint32_t slots = 0;
  uint32_t cards = 0;
};

bool active();
bool gpu_on();
const Config &config();

// Starts, or stops, the profiler. start() is ignored while it is already on; stop() drains every ring, writes the
// summary and joins the writer. Neither is on the hot path.
void start(const Config &c);
// Starts the 50 Hz stack sampler. engine_open calls it once the model is loaded, so startup is not sampled; spans
// and GPU timestamps are recorded from the start.
void start_sampling();
// A short-lived thread: spans and GPU time are recorded, but the sampler does not signal it.
void no_sample();
void stop();
void flush();

struct Stats {
  uint64_t spans = 0;
  uint64_t dropped = 0;
  uint64_t bytes = 0;
  uint64_t files = 0;
};
Stats stats();
// The registered thread states, kept for reuse: a short-lived thread takes that of an exited one.
size_t thread_states();

// Resolves a name to its table id. The per-call-site static in PROF_SCOPE keeps the lookup off the hot path.
uint32_t intern(const char *name);
uint64_t now_ns();
uint64_t current_span();

struct Context {
  uint64_t trace = 0;
  uint32_t slot = UINT32_MAX;
  uint32_t plan = 0;
};
Context context();

class ContextGuard {
 public:
  ContextGuard(uint64_t trace, uint32_t slot, uint32_t plan);
  ~ContextGuard();
  ContextGuard(const ContextGuard &) = delete;
  ContextGuard &operator=(const ContextGuard &) = delete;

 private:
  bool on_ = false;
  Context saved_;
};

class Scope {
 public:
  // Opens a span on the calling thread; the parent is the span open there.
  Scope(uint32_t name, Cat cat, uint64_t a0 = 0, uint64_t a1 = 0);
  // Emits an already measured span on the calling thread, under the open one.
  Scope(uint32_t name, Cat cat, uint64_t start_ns, uint64_t end_ns, uint64_t a0, uint64_t a1);
  ~Scope();
  Scope(const Scope &) = delete;
  Scope &operator=(const Scope &) = delete;

 private:
  bool on_ = false;
  uint32_t name_ = 0;
  Cat cat_ = Cat::kControl;
  uint64_t a0_ = 0, a1_ = 0;
  uint64_t id_ = 0, parent_ = 0, start_ = 0;
  uint16_t flags_ = 0;
  uint64_t trace_ = 0;
  uint32_t slot_ = UINT32_MAX;
  uint32_t plan_ = 0;
};

// A span from another thread (a pool worker, a background thread), under parent.
void emit_child(uint64_t parent, uint32_t name, Cat cat, uint64_t start_ns, uint64_t dur_ns, uint64_t a0, uint64_t a1,
                uint64_t trace, uint32_t slot, uint32_t plan, uint16_t flags = 0, uint32_t card = UINT32_MAX);

// GPU launches in one command list. ns holds each launch's start and end on the steady clock, two per launch in pairs
// mode, or two per layer in layers mode (with layer set on the launches).
struct GpuLaunch {
  uint32_t card = 0;
  uint32_t layer = UINT32_MAX;
  uint32_t name = 0;
  uint16_t cat = static_cast<uint16_t>(Cat::kKernel);
  uint16_t flags = 0;
  uint32_t extra = 0;
};
void gpu_clock(uint32_t card, uint64_t timer_hz, uint64_t mask, int64_t offset_ns, int64_t error_ns,
               const char *source);
void gpu_run(uint32_t card, const GpuLaunch *launches, size_t n, const uint64_t *ns, size_t n_ns, uint64_t parent,
             uint64_t trace, uint32_t slot, uint32_t plan, bool pairs);

}  // namespace engine::prof

#define PROF_JOIN2(a, b) a##b
#define PROF_JOIN(a, b) PROF_JOIN2(a, b)
#define PROF_SCOPE(name, category)                                                     \
  static const uint32_t PROF_JOIN(prof_name_, __LINE__) = ::engine::prof::intern(name); \
  ::engine::prof::Scope PROF_JOIN(prof_scope_, __LINE__)(PROF_JOIN(prof_name_, __LINE__), \
                                                         ::engine::prof::Cat::category)
#define PROF_SCOPE_ARGS(name, category, a0, a1)                                                    \
  static const uint32_t PROF_JOIN(prof_name_, __LINE__) = ::engine::prof::intern(name);            \
  ::engine::prof::Scope PROF_JOIN(prof_scope_, __LINE__)(PROF_JOIN(prof_name_, __LINE__),          \
                                                         ::engine::prof::Cat::category, a0, a1)
#define PROF_MEASURED(name, category, start_ns, end_ns, a0, a1)                                    \
  static const uint32_t PROF_JOIN(prof_name_, __LINE__) = ::engine::prof::intern(name);            \
  ::engine::prof::Scope PROF_JOIN(prof_scope_, __LINE__)(PROF_JOIN(prof_name_, __LINE__),          \
                                                         ::engine::prof::Cat::category, start_ns, end_ns, a0, a1)
