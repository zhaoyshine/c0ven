// The fork's investigation output, quiet until something goes wrong. The token path's last events sit in a small ring;
// a non-finite logit, a non-finite expert sum, or one token repeating on and on dumps the ring with what led to it.
// ALCHEMIST_DEBUG=1 turns the ring and the dump on; nothing is printed before a trigger.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace engine::alchemist {

inline bool debug_on() {
  static const bool on = [] {
    const char *v = std::getenv("ALCHEMIST_DEBUG");
    return v && *v && std::strcmp(v, "0") != 0;
  }();
  return on;
}

// Whether the prompt path keeps every layer's exchange partials instead of the two the copies reuse: ALCHEMIST_NF_KEEP,
// which costs 2 * layers * cards * chunk rows * 2,560 * 2 bytes of pinned memory and lets a chunk read back the first
// exchange that was not finite, with its values, rather than one word about it.
inline bool nf_keep() {
  static const bool on = [] {
    const char *v = std::getenv("ALCHEMIST_NF_KEEP");
    return v && *v && std::strcmp(v, "0") != 0;
  }();
  return on;
}

// Whether the KV split's remap waits for the steps instead of running beside them: ALCHEMIST_SYNC_REMAP, for the runs
// that tell a remap from the reads it may break.
inline bool sync_remap() {
  static const bool on = [] {
    const char *v = std::getenv("ALCHEMIST_SYNC_REMAP");
    return v && *v && std::strcmp(v, "0") != 0;
  }();
  return on;
}

namespace detail {

// One event of the token path. Which fields mean what depends on kind.
struct Event {
  uint64_t t;     // counts events, not a clock
  uint32_t kind;  // 1 token, 2 candidates, 5 moves, 6 not finite, 7 note
  uint32_t slot;
  uint32_t a, b, c;
  int32_t token;
  float f0, f1;
  const char *tag;  // a note's name, a string literal
};

inline constexpr size_t kRingSize = 1 << 13;
inline Event ring[kRingSize];
inline size_t ring_at = 0, ring_size = 0;
inline uint64_t clock_ = 0;
inline std::mutex mu;
inline int dumps = 0;
inline int32_t last_id = 0;
inline uint32_t run = 0, longest_run = 0, longest_id = 0;

inline void line(const Event &e) {
  switch (e.kind) {
    case 1:
      std::fprintf(stderr, "  [%llu] token slot %u pos %u id %d run %u\n", (unsigned long long)e.t, e.slot, e.a,
                   e.token, e.b);
      break;
    case 2:
      std::fprintf(stderr, "  [%llu] candidates slot %u pos %u top %d %.4f next %.4f\n", (unsigned long long)e.t, e.slot,
                   e.a, e.token, (double)e.f0, (double)e.f1);
      break;
    case 5:
      std::fprintf(stderr, "  [%llu] moves %u, %u read after write\n", (unsigned long long)e.t, e.a, e.b);
      break;
    case 6:
      std::fprintf(stderr, "  [%llu] not finite slot %u pos %u: %d of %u inputs, %u of %u sums\n",
                   (unsigned long long)e.t, e.slot, e.a, e.token, e.b, e.c, (unsigned)e.f0);
      break;
    case 7:
      std::fprintf(stderr, "  [%llu] %s: %u %u %u\n", (unsigned long long)e.t, e.tag, e.a, e.b, e.c);
      break;
  }
}

// Prints the ring, oldest first, then forgets it: at most four times a process.
inline void dump(const char *why) {
  std::lock_guard<std::mutex> lk(mu);
  if (dumps >= 4) return;
  dumps++;
  std::fprintf(stderr, "engine debug: %s; the %zu events before it:\n", why, ring_size);
  for (size_t i = 0; i < ring_size; i++) line(ring[(ring_at + kRingSize - ring_size + i) % kRingSize]);
  std::fflush(stderr);
}

inline void push(uint32_t kind, uint32_t slot, uint32_t a, int32_t token, uint32_t b = 0, uint32_t c = 0,
                 float f0 = 0.0f, float f1 = 0.0f, const char *tag = nullptr) {
  if (!debug_on()) return;
  std::lock_guard<std::mutex> lk(mu);
  Event &e = ring[ring_at];
  e = Event{++clock_, kind, slot, a, b, c, token, f0, f1, tag};
  ring_at = (ring_at + 1) % kRingSize;
  if (ring_size < kRingSize) ring_size++;
}

}  // namespace detail

// One emitted token. A run of the same id at rising positions is the collapse, so the twelfth dumps the ring.
inline void debug_token(uint32_t slot, uint32_t pos, int32_t token, uint32_t generated) {
  if (!debug_on()) return;
  uint32_t run;
  {
    std::lock_guard<std::mutex> lk(detail::mu);
    detail::run = token == detail::last_id ? detail::run + 1 : 1;
    detail::last_id = token;
    run = detail::run;
    if (run > detail::longest_run) detail::longest_run = run, detail::longest_id = (uint32_t)token;
  }
  detail::push(1, slot, pos, token, run);
  if (run == 12) detail::dump("the same token 12 times running");
  (void)generated;
}

// The candidates a row returned: how many, the top logit and the next. A non-finite one dumps the ring at once.
template <class Candidate>
inline void debug_candidates(uint32_t slot, uint32_t pos, const std::vector<Candidate> &c) {
  if (!debug_on() || c.empty()) return;
  const float top = c[0].logit, next = c.size() > 1 ? c[1].logit : top;
  detail::push(2, slot, pos, c[0].token, 0, 0, top, next);
  if (!std::isfinite((double)top)) detail::dump("a candidate logit is not finite");
}

// A round's staging moves: a move whose source is another move's destination is a read-after-write hazard while the
// pool copies them side by side.
template <class Move>
inline void debug_moves(const char *what, const std::vector<Move> &moves) {
  if (!debug_on()) return;
  (void)what;
  size_t hazards = 0;
  for (size_t i = 0; i < moves.size(); i++)
    for (size_t j = 0; j < moves.size(); j++) hazards += (i != j && moves[i].from == moves[j].to);
  detail::push(5, 0, (uint32_t)moves.size(), 0, (uint32_t)hazards);
}

// A named event with up to three counts: a swap round's sizes, a KV change's pages, a remap's operations.
inline void debug_note(const char *tag, uint32_t a, uint32_t b = 0, uint32_t c = 0) {
  detail::push(7, 0, a, 0, b, c, 0.0f, 0.0f, tag);
}

// Whether the last CPU expert pass on this thread produced a non-finite sum, which the caller clears once it has named
// the layer and the experts it fed. Per thread: the cards' miss callbacks run on different threads, and one flag for
// all of them would let a report name the layer of a miss another thread made.
inline bool &bad_last() {
  static thread_local bool bad = false;
  return bad;
}

// The first bytes of a buffer the caller suspects, in hex, on the same line the dump follows.
inline void debug_bytes(const char *what, const void *p, size_t n) {
  if (!debug_on() || !p) return;
  std::fprintf(stderr, "engine debug: %s bytes:", what);
  for (size_t i = 0; i < n; i++) std::fprintf(stderr, " %02x", static_cast<const unsigned char *>(p)[i]);
  std::fprintf(stderr, "\n");
}

// Dumps the ring now, for a caller that has just named the event's layer or expert in a note of its own.
inline void debug_dump_now(const char *why) {
  if (debug_on()) detail::dump(why);
}

inline bool debug_take_bad() {
  if (!debug_on() || !bad_last()) return false;
  bad_last() = false;
  return true;
}

// The CPU experts' last token: its input and summed output, and how many of each are not finite. Dumps when any are.
inline void debug_finite(uint32_t slot, uint32_t pos, uint32_t bad_in, uint32_t inputs, uint32_t bad_out,
                         uint32_t outputs) {
  if (!debug_on() || (!bad_in && !bad_out)) return;
  bad_last() = true;
  detail::push(6, slot, pos, (int32_t)bad_in, inputs, bad_out, (float)outputs);
}

// The longest run of one token the process emitted, and that id.
inline uint32_t debug_longest_run(uint32_t *id) {
  std::lock_guard<std::mutex> lk(detail::mu);
  if (id) *id = detail::longest_id;
  return detail::longest_run;
}

}  // namespace engine::alchemist
