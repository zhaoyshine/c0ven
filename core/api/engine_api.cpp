// The C ABI over the core (include/engine_api.h). One engine thread runs the queued step plans, in order: a plan's
// page changes, its prompt pieces through the prompt path, then one decode step for its decode slots, batched. The
// caller's thread only copies requests in, queues plans, takes events out, asks for checkpoints and puts the engine to
// sleep and wakes it. It calls the model only once the engine thread is idle (drain), and hands it other model work
// (Slot::reset_due), since the model's lists take one thread at a time (docs/adr/0077-one-thread-uses-the-cards.md).
#include "engine_api.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>

#include <cstdio>
#include <cstdlib>
#include <condition_variable>
#include <cstddef>
#include <cstring>
#include <ctime>
#include <deque>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

#include "api/draft_gate.h"
#include "api/drafter.h"
#include "api/lookup.h"
#include "api/model.h"
#include "api/open_engine.h"
#include "api/sampling.h"
#include "api/swap_cadence.h"
#include "cpu/features.h"
#include "prof/prof.h"
#include "ze/ze.h"

using engine::Candidate;
using engine::DraftSequence;
using engine::kNoToken;
using engine::penalised;
using engine::row_after;
using engine::row_at;
using engine::sample_p;
using engine::StepIn;
using engine::StepInput;

namespace prof = engine::prof;

namespace {

// An image or frame pair of a slot's prompt; its pixels are shared with the checkpoints taken while it was in the slot.
struct SlotImage {
  uint32_t first = 0, grid_h = 0, grid_w = 0, frames = 1;
  std::shared_ptr<const std::vector<uint8_t>> pixels;
  bool operator==(const SlotImage &o) const {
    return first == o.first && grid_h == o.grid_h && grid_w == o.grid_w && frames == o.frames &&
           (pixels == o.pixels || *pixels == *o.pixels);
  }
};

// The images whose blocks start before position end.
std::vector<SlotImage> images_before(const std::vector<SlotImage> &ims, uint32_t end) {
  std::vector<SlotImage> v;
  for (const SlotImage &im : ims)
    if (im.first < end) v.push_back(im);
  return v;
}

// Why a slot's drafting from the draft layer stopped where it did (engine_stats.layer_stop_*).
enum DraftStop : uint8_t {
  kStopNone,   // no drafts made since the last round, or stopped at the context's end
  kStopMax,    // reached draft_max
  kStopShare,  // reached the fewer drafts the round's share of the window's rows gave it
  kStopP,      // a draft fell below draft_min_p
  kStopChoice, // reached the fewer drafts the round's choice (shared_drafts) gave it, below its share of the rows
};

// engine_stats' counters by a draft's position in its slot's run, 1 to kDepths (a run holds STEP_MAX_RUN rows).
constexpr uint32_t kDepths = STEP_MAX_RUN - 1;
constexpr uint64_t engine_stats::*kDraftsAt[kDepths] = {
    &engine_stats::layer_drafts_1, &engine_stats::layer_drafts_2, &engine_stats::layer_drafts_3,
    &engine_stats::layer_drafts_4, &engine_stats::layer_drafts_5, &engine_stats::layer_drafts_6,
    &engine_stats::layer_drafts_7};
constexpr uint64_t engine_stats::*kAcceptedAt[kDepths] = {
    &engine_stats::layer_accepted_1, &engine_stats::layer_accepted_2, &engine_stats::layer_accepted_3,
    &engine_stats::layer_accepted_4, &engine_stats::layer_accepted_5, &engine_stats::layer_accepted_6,
    &engine_stats::layer_accepted_7};

struct Slot {
  uint64_t incarnation = 0;
  bool prime_draft = true;  // the next confirmed run starts a new suffix
  bool used = false;
  engine_settings settings{};
  std::vector<int32_t> prompt;
  std::vector<int32_t> tokens;  // everything fed so far, prompt first
  uint32_t fed = 0;             // positions computed
  int32_t next = kNoToken;      // the token sampled last, fed at the next step
  uint32_t generated = 0;
  bool done = false;
  std::vector<int32_t> drafts;  // the draft layer's proposals for the positions after next
  DraftStop draft_stop = kStopNone;  // why the draft layer's drafts in drafts end where they do
  std::vector<SlotImage> images;
  bool stalled = false;         // STALLED was sent, and no page has been mapped since
  uint32_t windows_end = UINT32_MAX;  // where the last prompt piece read as decode windows ended
  engine::Lookup lookup;        // the slot's own tokens, for drafts from earlier runs of them
  engine::DraftOdds odds;
  uint32_t asked = 0;           // the drafts asked of the draft layer for drafts, which may hold fewer
  uint64_t choice = 0;          // the trial's choice that shared out drafts (TrialPick); 0 for drafts made otherwise
  bool lookup_round = false;    // drafts holds the lookup's drafts
  engine_slot_stats stats{};
  uint64_t trace_id = 0;        // the control plane's request id (engine_tag_request), 0 untagged
  uint64_t received_ns = 0;     // when the control plane received the request
  uint64_t admit_ns = 0;        // when engine_admit took it
  uint64_t last_ns = 0;         // when a plan last computed it
  bool resident = false;        // its pages count for the streamed pool's ring (kv_resident)
  // Admit's and admit_images' work on the model, which the engine thread does before its next plan (set_up): the
  // slot's state reset, and the model given images.
  bool reset_due = false, images_due = false;

  // Its drafts: d, of ask asked, ended by stop, shared out by the trial's choice from (0 for none). Every change to
  // drafts goes through these, so choice is always that of the drafts held.
  void set_drafts(std::vector<int32_t> d, uint32_t ask, DraftStop stop, uint64_t from = 0) {
    drafts = std::move(d), asked = ask, draft_stop = stop, choice = from;
  }
  void clear_drafts() { drafts.clear(), draft_stop = kStopNone, choice = 0; }
};

// A used slot no plan has computed for this long leaves the streamed pool's resident ring (kv_resident): the cards'
// memory goes to the experts the requests in progress need.
constexpr uint64_t kIdleResident = 300ull * 1000000000ull;

// With swaps on, once no plan has come for kIdleAfter, the engine thread runs swap rounds on the counts as they stand,
// one each time the swap thread is done, checked every kIdleStep, until a round chooses nothing: the cache catches up
// with the routing, and the KV pool and the cache settle, while nothing waits on them (docs/DESIGN.md, Swaps).
constexpr auto kIdleAfter = std::chrono::milliseconds(100);
constexpr auto kIdleStep = std::chrono::milliseconds(5);

// A prompt piece of at most the plan's window_rows tokens is read as decode windows of forced rows: a prompt chunk
// stages every uncached expert whatever its size, so a short piece is faster as windows
// (docs/measurements/MEASUREMENTS.md#2026-10-17-prompt-windows). A plan that says 0 gets this many.
constexpr uint32_t kWindowPrompt = 64;

struct Checkpoint {
  uint8_t *data = nullptr;      // pinned host memory: a slot's fixed state
  uint64_t bytes = 0;
  std::vector<int32_t> tokens;  // the positions it holds
  std::vector<SlotImage> images;  // the images whose blocks start among them
  bool full = false;
  bool busy = false;            // save/load checkpoint running without mu
};

// A queued plan, with its page changes.
struct Queued {
  engine_step_plan plan;
  std::vector<engine_page_change> pages;
};

thread_local std::string open_error;

uint64_t now_ns() {
  return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch()).count();
}

// The always-on profile's file: under profiles/ in ENGINE_CACHE_DIR when set, else TMPDIR, else /tmp, one per run.
std::string profile_path() {
  std::timespec ts{};
  ::clock_gettime(CLOCK_REALTIME, &ts);
  std::tm tm{};
  ::localtime_r(&ts.tv_sec, &tm);
  char name[128];
  std::snprintf(name, sizeof name, "c0ven-profile-%04d%02d%02d-%02d%02d%02d-%03ld.jsonl", tm.tm_year + 1900,
                tm.tm_mon + 1, tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec, ts.tv_nsec / 1000000);
  const char *dir = std::getenv("ENGINE_CACHE_DIR");
  const char *tmp = std::getenv("TMPDIR");
  std::string base = dir && *dir ? dir : (tmp && *tmp ? tmp : "/tmp");
  while (!base.empty() && base.back() == '/') base.pop_back();
  std::error_code ec;
  std::string folder = base + "/profiles";
  std::filesystem::create_directories(folder, ec);
  if (!std::filesystem::is_directory(folder, ec)) {
    folder = "/tmp/profiles";
    std::filesystem::create_directories(folder, ec);
    if (!std::filesystem::is_directory(folder, ec)) return std::string("/tmp/") + name;
  }
  return folder + "/" + name;
}

constexpr size_t kTimingRing = 4096;

}  // namespace

struct engine_ctx {
  std::unique_ptr<engine::Model> model;
  engine::Drafter *drafter = nullptr;  // borrowed from model
  std::vector<uint64_t> draft_live;  // last incarnation reset on the provider, or zero; empty without a provider
  std::vector<uint32_t> prime_runs;  // indices in confirmed that start a fresh suffix
  std::vector<engine::ConfirmedRun> confirmed;
  std::vector<engine::DraftRequest> requests;
  std::vector<engine::DraftSampling> sampling;
  engine::ImageShape image_shape;  // the model's
  engine_info info{};
  std::vector<Slot> slots;
  std::vector<Checkpoint> checkpoints;
  uint32_t draft_max = 0;  // drafts per round at most: engine_config.draft_max, or the model's default
  double draft_min_p = 0.5;
  bool swaps = false;  // ENGINE_CONFIG_SWAPS
  std::mutex mu;
  std::condition_variable cv, events_cv, idle_cv;
  std::deque<Queued> plans;
  // The page tables (include/engine_api.h): each slot's row as the engine thread has applied it, and how many of its
  // pages are mapped then (mapped) and once every queued plan has run (queued_mapped). Under mu, but table only on
  // the engine thread.
  std::vector<std::vector<uint32_t>> table;
  std::vector<uint32_t> mapped, queued_mapped;
  std::vector<uint32_t> top;  // per slot: one past its highest mapped page, as applied; engine thread
  std::deque<engine_event> events;
  std::deque<engine_timing> timing;
  uint32_t plans_done = 0, plans_taken = 0;
  bool running = false;  // a plan is being run
  bool idle_due = false;  // with swaps on, a plan has run since the idle rounds last settled (idle_rounds)
  bool prompt_ended = false;  // the plan being run read some slot's last prompt token
  uint64_t step_end_ns = 0;   // where the plan's decode step or round ended; 0 until it has run one
  uint32_t writers = 0;  // the slots the plan being run decoded
  uint32_t writing_at_start = 0;  // the slots writing when the plan being run began (writing_slots)
  uint32_t shared_choices = 0;  // shared_drafts' choices, for its kSharedCheck; under mu
  uint32_t shared_turns = 0;    // its choices by choose_shared_drafts, whose close slots take turns; under mu
  engine::WindowTimes window_times;  // decode steps of one slot and rounds of any number, by their rows
  // Steps and rounds of several slots: their windows by their rows and misses, and what follows up to the draft
  // layer's drafts by the window's rows. What shared_drafts weighs drafts against. Under mu.
  engine::RoundTimes several_times;
  engine::WindowTimes drafter_times;
  // The wide count against the even split, by the number of slots; the trial's choice behind the drafts shared out
  // last; and the trial's choices so far, which number them. Under mu.
  engine::RoundTrial trials[ENGINE_MAX_STEP_SLOTS + 1];
  engine::TrialPick trial_pick;
  uint64_t trial_choices = 0;
  engine::SwapCadence swap_cadence;  // when the next swap round is due; under mu
  engine_stats stats{};  // the counters (include/engine_api.h); the model's are copied in at each plan's end
  uint64_t t_open = 0;
  bool retire_due = false;  // release invalidates the slot under mu; the engine thread retires its provider state
  bool stop = false;
  bool asleep = false;
  bool prof_on = false;
  uint64_t checkpoint_bytes = 0;
  uint8_t *bounce = nullptr;  // pinned: a group of pages on their way to or from a file (engine_save_pages)
  uint64_t bounce_bytes = 0;
  std::string error;
  std::thread thread;

  // Under mu.
  void emit(engine_event ev) {
    events.push_back(ev);
    events_cv.notify_all();
  }
  void record(engine_timing t) {
    if (timing.size() == kTimingRing) timing.pop_front();
    timing.push_back(t);
    if (t.kind == ENGINE_TIMING_DECODE || t.kind == ENGINE_TIMING_ROUND) step_end_ns = t.end_ns;
  }

  bool media(int32_t tok) const { return engine::is_media(image_shape, tok); }

  // The last tokens of hist the penalties count, oldest first, without image and video tokens, which llama.cpp's
  // server leaves out too (docs/spec/MODEL_IO.md, section 2.4); empty without penalties.
  std::vector<int32_t> penalty_window(const std::vector<int32_t> &hist, const engine_settings &s) const {
    std::vector<int32_t> w;
    if (!penalised(s)) return w;
    for (size_t i = hist.size(); i > 0 && w.size() < s.penalty_last_n; i--)
      if (!media(hist[i - 1])) w.push_back(hist[i - 1]);
    std::reverse(w.begin(), w.end());
    return w;
  }

  // The positions slot s has pages for. Under mu.
  uint32_t mapped_cells(uint32_t s) const { return mapped[s] * KV_PAGE_CELLS; }

  // Slot s needs a page for position pos: it waits, and says so once. Under mu.
  void stall(uint32_t s, uint32_t pos) {
    Slot &sl = slots[s];
    if (sl.stalled) return;
    sl.stalled = true;
    stats.stalls++;
    emit({ENGINE_EVENT_STALLED, s, kNoToken, pos});
  }

  // A plan's page changes, in order: copies between pages, then the slots' rows written to the cards. Runs on the
  // engine thread; submit checked them.
  void apply_pages(const std::vector<engine_page_change> &changes) {
    PROF_SCOPE_ARGS("io.pages", kIo, changes.size(), 0);
    std::vector<std::pair<uint32_t, uint32_t>> dirty(slots.size(), {UINT32_MAX, 0});  // logical pages [lo, hi)
    for (const engine_page_change &c : changes) {
      if (c.page != ENGINE_NO_PAGE) {
        if (c.cells) model->copy_cells(c.source, c.page, c.cells);
        table[c.slot][c.logical] = c.page;
        dirty[c.slot].first = std::min(dirty[c.slot].first, c.logical);
        dirty[c.slot].second = std::max(dirty[c.slot].second, c.logical + 1);
      }
      std::lock_guard<std::mutex> lk(mu);
      if (c.page == ENGINE_NO_PAGE) {
        mapped[c.slot] = std::min(mapped[c.slot], c.logical);
      } else {
        if (c.logical == mapped[c.slot]) mapped[c.slot]++;
        slots[c.slot].stalled = false;
      }
    }
    for (uint32_t s = 0; s < dirty.size(); s++)
      if (dirty[s].first < dirty[s].second)
        model->set_pages(s, dirty[s].first, table[s].data() + dirty[s].first, dirty[s].second - dirty[s].first);
    std::vector<bool> changed(slots.size(), false);
    for (const engine_page_change &c : changes) changed[c.slot] = true;
    std::lock_guard<std::mutex> lk(mu);
    for (uint32_t s = 0; s < slots.size(); s++) {
      if (!changed[s]) continue;
      top[s] = 0;
      for (uint32_t i = 0; i < mapped[s]; i++) top[s] = std::max(top[s], table[s][i] + 1);
    }
  }

  // The pages a plan may touch (Model::kv_need): the caller's in use, the pages its changes name, and every page
  // its slots map.
  uint32_t kv_in_use(const engine_step_plan &plan, const std::vector<engine_page_change> &changes) const {
    const uint32_t P = model->kv_pages();
    uint32_t n = P - std::min(plan.kv_free, P);
    for (const engine_page_change &c : changes) {
      if (c.page != ENGINE_NO_PAGE) n = std::max(n, c.page + 1);
      if (c.cells) n = std::max(n, c.source + 1);
    }
    for (uint32_t i = 0; i < plan.nslots && i < ENGINE_MAX_STEP_SLOTS; i++) n = std::max(n, top[plan.slots[i]]);
    for (uint32_t i = 0; i < plan.npieces && i < ENGINE_MAX_PROMPT_PIECES; i++) n = std::max(n, top[plan.pieces[i].slot]);
    return std::min(n, P);
  }

  // The pages the streamed pool's ring keeps resident (Model::kv_need): what the plan's slots and the slots a plan
  // computed within kIdleResident have mapped, with this plan's changes. A used slot idle longer leaves the ring
  // (drops: the slot and its mapped pages, for Model::kvs_drop) and no longer counts; a released one only stops
  // counting, as its pages may be another slot's by now.
  uint32_t kv_resident(const engine_step_plan &plan, const std::vector<engine_page_change> &changes, uint64_t now,
                       std::vector<std::pair<uint32_t, uint32_t>> &drops) {
    std::lock_guard<std::mutex> lk(mu);
    std::vector<bool> in(slots.size(), false);
    for (uint32_t i = 0; i < plan.nslots && i < ENGINE_MAX_STEP_SLOTS; i++)
      if (plan.slots[i] < slots.size()) in[plan.slots[i]] = true;
    for (uint32_t i = 0; i < plan.npieces && i < ENGINE_MAX_PROMPT_PIECES; i++)
      if (plan.pieces[i].slot < slots.size()) in[plan.pieces[i].slot] = true;
    for (const engine_page_change &c : changes)
      if (c.slot < slots.size() && c.page != ENGINE_NO_PAGE) in[c.slot] = true;
    uint32_t n = 0;
    for (uint32_t s = 0; s < slots.size(); s++) {
      Slot &sl = slots[s];
      if (in[s]) {
        sl.last_ns = now;
        sl.resident = true;
      } else if (!sl.used) {
        sl.resident = false;
      } else if (sl.resident && now - sl.last_ns > kIdleResident) {
        drops.push_back({s, mapped[s]});
        sl.resident = false;
      }
      if (!sl.resident) continue;
      uint32_t m = mapped[s];
      for (const engine_page_change &c : changes)
        if (c.slot == s && c.page != ENGINE_NO_PAGE) m = std::max(m, c.logical + 1);
      n += m;
    }
    return n;
  }

  // Emits tok, the slot's token for position pos, and ends the request if it must. Returns whether it ended. Under
  // mu.
  bool emit_token(uint32_t s, int32_t tok, uint32_t pos) {
    Slot &sl = slots[s];
    sl.next = tok;
    sl.generated++;
    emit({ENGINE_EVENT_TOKEN, s, tok, pos});
    bool stop_tok = false;
    for (uint32_t i = 0; i < sl.settings.n_stop && i < ENGINE_MAX_STOP; i++) stop_tok |= sl.settings.stop[i] == tok;
    if (stop_tok || sl.generated >= sl.settings.max_tokens) {
      sl.done = true;
      emit({ENGINE_EVENT_DONE, s, tok, stop_tok ? (uint32_t)ENGINE_DONE_STOP : (uint32_t)ENGINE_DONE_LENGTH});
    } else if (pos >= info.max_ctx) {
      sl.done = true;
      emit({ENGINE_EVENT_DONE, s, tok, ENGINE_DONE_CONTEXT});
    }
    static const uint32_t kToken = prof::intern("decode.token");
    static const uint32_t kRequest = prof::intern("request");
    if (prof::active()) {
      const uint64_t now = prof::now_ns();
      prof::emit_child(prof::current_span(), kToken, prof::Cat::kDecode, now, 0, pos,
                       static_cast<uint64_t>(static_cast<uint32_t>(tok)), sl.trace_id, s, prof::context().plan);
      if (sl.done && sl.trace_id) {
        const uint64_t begin = sl.received_ns ? sl.received_ns : sl.admit_ns;
        prof::emit_child(0, kRequest, prof::Cat::kRequest, begin, now > begin ? now - begin : 0, sl.generated,
                         stop_tok ? 1 : 0, sl.trace_id, s, prof::context().plan);
      }
    }
    return sl.done;
  }

  // After a slot computed position fed - 1 and its candidates are known (the last prompt position or a decode row):
  // samples, emits and ends the request if it must. Under mu.
  void produce(uint32_t s, const std::vector<Candidate> &cand) {
    PROF_SCOPE("decode.sample", kDecode);
    Slot &sl = slots[s];
    emit_token(s, sample_p(cand, sl.settings, sl.fed, penalty_window(sl.tokens, sl.settings)).first, sl.fed);
  }

  // The tokens before a slot's first draft, for its penalties: what it has fed, then the token sampled last. Under mu.
  std::vector<int32_t> draft_history(const Slot &sl) const {
    std::vector<int32_t> h = penalty_window(sl.tokens, sl.settings);
    if (penalised(sl.settings)) h.push_back(sl.next);
    return h;
  }

  // Why drafting that ended with got drafts, of most at most, stopped: at draft_max, at most for the reason limit
  // (share_limit), or at the context's end.
  DraftStop reached(size_t got, uint32_t most, DraftStop limit = kStopShare) const {
    if (got >= draft_max) return kStopMax;
    return got >= most ? limit : kStopNone;
  }

  // Why a slot of n in a round of several may make share drafts, for engine_stats.layer_stop_*: kStopChoice when
  // the round's choice (shared_drafts) gave it fewer than draft_max and fewer than its even part of the step's
  // rows (at most a slot's run), kStopShare otherwise (reached counts draft_max first).
  DraftStop share_limit(uint32_t n, uint32_t share) const {
    if (n >= STEP_MAX_ROWS) return kStopShare;
    const uint32_t rows = std::min<uint32_t>((STEP_MAX_ROWS - n) / n, STEP_MAX_RUN - 1);
    return share < rows && share < draft_max ? kStopChoice : kStopShare;
  }

  // Sequence identities are read under mu. Admission may reuse a slot while its old pass runs.
  DraftSequence sequence(uint32_t s) const { return {s, slots[s].incarnation}; }
  bool current(DraftSequence seq) const { return slots[seq.slot].used && sequence(seq.slot) == seq; }

  // Reuse the batch metadata between engine-thread passes. TargetRows itself lives only across advance.
  void begin_drafts() {
    PROF_SCOPE("draft.begin", kDraft);
    prime_runs.clear();
    confirmed.clear();
    requests.clear();
    sampling.clear();
  }

  void confirm_draft(DraftSequence seq, uint32_t row0, uint32_t n, int32_t successor) {
    PROF_SCOPE("draft.confirm", kDraft);
    Slot &sl = slots[seq.slot];
    if (sl.prime_draft) {
      prime_runs.push_back((uint32_t)confirmed.size());
      sl.prime_draft = false;
    }
    confirmed.push_back({seq, row0, n, successor});
  }

  void request_draft(DraftSequence seq, uint32_t most, std::vector<int32_t> hist) {
    PROF_SCOPE("draft.request", kDraft);
    const Slot &sl = slots[seq.slot];
    requests.push_back({seq, sl.fed, sl.next, most});
    sampling.push_back({sl.settings, std::move(hist)});
  }

  std::vector<engine::Proposal> advance_drafts(engine::TargetRows target) {
    PROF_SCOPE("draft.advance", kDraft);
    for (uint32_t i : prime_runs) {
      const auto &run = confirmed[i];
      draft_live[run.sequence.slot] = 0;  // a failed reset invalidates the preceding suffix too
      drafter->reset(run.sequence, target.rows[run.row0 - target.first].pos);
      draft_live[run.sequence.slot] = run.sequence.incarnation;
    }
    engine::SampleProposals sampler(sampling, draft_min_p);
    return drafter->advance(target, confirmed, requests, sampler);
  }

  void finish_drafts(std::vector<engine::Proposal> out, uint64_t choice_id = 0) {
    PROF_SCOPE("draft.finish", kDraft);
    for (size_t i = 0; i < out.size(); i++) {
      const auto &r = requests[i];
      auto &p = out[i];
      Slot &sl = slots[r.sequence.slot];
      if (!current(r.sequence) || sl.done) continue;
      DraftStop stop = kStopNone;
      if (p.stop == engine::ProposalStop::probability) stop = kStopP;
      if (p.stop == engine::ProposalStop::budget)
        stop = reached(p.tokens.size(), r.max_tokens, share_limit((uint32_t)requests.size(), r.max_tokens));
      sl.set_drafts(std::move(p.tokens), r.max_tokens, stop, choice_id);
    }
  }

  // The drafts each row's slot of a step or round of several slots may make for the next: kSharedDrafts each of
  // kEvenRows rows every kSharedCheck-th time; else choose_shared_drafts' even split, or its wide count where the
  // slots' trial takes it. A wide count of STEP_MAX_ROWS rows at most, where the model would take the next round's
  // rows with its drafts, past this round's rows and the next's (STEP_MAX_RUN each). Where a split leaves some slots
  // one draft more, slots close in tokens take it in turns, a choice at a time. rows are those of the slots that will
  // draft, two at least. choice_id is the trial's choice where a trial made this one (trial_pick), else 0: the slots
  // keep it with their drafts (Slot::set_drafts). Under mu.
  std::vector<uint32_t> shared_drafts(const std::vector<StepIn> &rows, uint64_t &choice_id) {
    const uint32_t n = (uint32_t)rows.size();
    const uint32_t first = shared_choices % n;
    trial_pick = {};
    choice_id = 0;
    if (++shared_choices % engine::kSharedCheck == 0)
      return engine::even_drafts(n, engine::kSharedDrafts, engine::kEvenRows, draft_max, first);
    std::vector<engine::DraftOdds> odds;
    for (const StepIn &r : rows) odds.push_back(slots[r.slot].odds);
    auto fits = [&](const std::vector<uint32_t> &d) {
      std::vector<StepIn> next;
      for (uint32_t i = 0; i < n; i++)
        for (uint32_t j = 0; j <= d[i]; j++) next.push_back({rows[i].slot, rows[i].pos + 2 * STEP_MAX_RUN - j});
      return model->step_fits(next.data(), (uint32_t)next.size());
    };
    engine::SharedChoice c = engine::choose_shared_drafts(odds, draft_max, STEP_MAX_ROWS, several_times,
                                                          drafter_times, shared_turns++, fits);
    if (c.wide.empty() || n > ENGINE_MAX_STEP_SLOTS) return c.even;
    const bool wide = trials[n].wide(c);
    trial_pick = {wide ? 1 : 0, n, wide ? c.wide_tokens : c.even_tokens, wide ? c.wide_ms : c.even_ms,
                  ++trial_choices};
    choice_id = trial_pick.choice;
    return wide ? c.wide : c.even;
  }

  // A step or round of several slots: its window of rows from t0 to t1, when its rows' tokens are sampled (a round's
  // and a step's alike), for which the CPU computed misses experts, and the draft layer's drafts after it, up to now,
  // which the trial behind the round's drafts counts (arm, of arm_n slots; -1 for none). Under mu.
  void time_several(uint32_t rows, uint64_t t0, uint64_t t1, uint32_t misses, int arm = -1, uint32_t arm_n = 0) {
    const double drafter_ms = (now_ns() - t1) * 1e-6;
    several_times.add(rows, (t1 - t0) * 1e-6, misses);
    drafter_times.add(rows, drafter_ms);
    if (arm >= 0) trials[arm_n].add_time(arm == 1, drafter_ms);
  }

  // A draft round's window of n rows that took ns, and a slot's run in it: k drafts verified, a accepted, from the
  // lookup or the draft layer. Under mu.
  void count_round(size_t n, uint64_t ns, const engine::StepStats &ss) {
    stats.rounds++;
    stats.round_rows += n;
    stats.round_ns += ns;
    stats.round_misses += ss.misses;
    stats.round_layers_missed += ss.layers_missed;
    round_ns = ns;
  }
  // drafted: the slot's drafts before the window took k of them; short: the window's rows, not the context or the
  // slot's pages, took fewer.
  void count_run(Slot &sl, bool lookup, uint32_t k, uint32_t a, size_t drafted = 0, bool short_window = false) {
    sl.stats.steps++;
    sl.stats.rounds++;
    sl.stats.drafts += k;
    sl.stats.accepted += a;
    if (lookup) {
      sl.stats.lookup_rounds++;
      sl.stats.lookup_drafts += k;
      sl.stats.lookup_accepted += a;
      stats.lookup_runs++;
      stats.lookup_drafts += k;
      stats.lookup_accepted += a;
      stats.lookup_ns += round_ns;
    } else {
      stats.layer_runs++;
      stats.layer_drafts += k;
      stats.layer_accepted += a;
      stats.layer_ns += round_ns;
      for (uint32_t j = 0; j < k && j < kDepths; j++) stats.*kDraftsAt[j] += 1;
      for (uint32_t j = 0; j < a && j < kDepths; j++) stats.*kAcceptedAt[j] += 1;
      const DraftStop why = k < drafted ? (short_window ? kStopShare : kStopNone) : sl.draft_stop;
      stats.layer_stop_max += why == kStopMax;
      stats.layer_stop_share += why == kStopShare;
      stats.layer_stop_p += why == kStopP;
      stats.layer_stop_choice += why == kStopChoice;
    }
    round_ns = 0;  // a round of several slots counts its time once, to the layer
  }
  uint64_t round_ns = 0;  // the round being counted

  // Whether a slot still has prompt to read. Under mu.
  bool reading() const {
    for (const Slot &sl : slots)
      if (sl.used && !sl.done && sl.fed < sl.prompt.size()) return true;
    return false;
  }

  // The slots that have read their whole prompt and are not done. Under mu.
  uint32_t writing_slots() const {
    uint32_t n = 0;
    for (const Slot &sl : slots) n += sl.used && !sl.done && sl.fed >= sl.prompt.size();
    return n;
  }

  // A prompt piece as read from its slot before it runs.
  struct Piece {
    uint32_t slot = 0, pos0 = 0, n = 0;
    uint64_t incarnation = 0;
    int32_t after = kNoToken;  // successor from this prompt, if the piece does not end it
    std::vector<int32_t> toks, next;  // next: the slot's piece expected after this one, for its n-gram rows
    int32_t p1 = kNoToken, p2 = kNoToken, p3 = kNoToken;  // the tokens before pos0, p1 the nearest
    bool windowed = false, restart = false;
    bool writer = false;  // a writing slot's next token, read beside the prompt pieces (add_writers)
  };

  // Reads the piece's tokens from its slot. False when there is nothing to read: the slot is gone or done, or its next
  // cell has no page (it stalls). Runs on the engine thread.
  bool prepare_piece(engine_prompt_piece pc, uint32_t window, Piece &pi) {
    std::lock_guard<std::mutex> lk(mu);
    if (pc.slot >= slots.size()) return false;
    Slot &sl = slots[pc.slot];
    if (!sl.used || sl.reset_due || sl.done || sl.fed >= sl.prompt.size() || info.prompt_chunk == 0) return false;
    const uint32_t pos0 = sl.fed, left = (uint32_t)sl.prompt.size() - pos0;
    uint32_t n = std::min(left, info.prompt_chunk);
    if (pc.tokens) n = std::min(n, pc.tokens);
    if (mapped_cells(pc.slot) <= pos0) {
      stall(pc.slot, pos0);
      return false;
    }
    n = std::min(n, mapped_cells(pc.slot) - pos0);
    pi.slot = pc.slot;
    pi.incarnation = sl.incarnation;
    if (pos0 + n < sl.prompt.size()) pi.after = sl.prompt[pos0 + n];
    pi.pos0 = pos0;
    pi.n = n;
    pi.toks.assign(sl.prompt.begin() + pos0, sl.prompt.begin() + pos0 + n);
    const StepIn r0 = row_at(pc.slot, pos0, pi.toks[0], sl.tokens);
    pi.p1 = r0.p1, pi.p2 = r0.p2, pi.p3 = r0.p3;
    // A decode step takes no cell of an image's block: such a piece goes by the prompt path.
    bool image = false;
    for (const SlotImage &im : sl.images)
      image |= im.first < pos0 + n && im.first + (im.grid_h / 2) * (im.grid_w / 2) > pos0;
    pi.windowed = n <= window && !image;
    pi.restart = sl.windows_end != pos0;
    // The piece expected next, of the same size, so its n-gram rows are read while this one runs. A short one is
    // read as windows, which gather their own rows.
    const uint32_t nn = std::min(left - n, pc.tokens ? std::min(pc.tokens, info.prompt_chunk) : info.prompt_chunk);
    if (!pi.windowed && nn > window)
      pi.next.assign(sl.prompt.begin() + pos0 + n, sl.prompt.begin() + pos0 + n + nn);
    return true;
  }

  // Writing slots whose next token joins the chunk as a run of one row, while the chunk has runs to spare: they get a
  // token from the chunk instead of waiting it out, and the chunk has staged every expert their rows route to, so the
  // CPU computes none. A short run attends from the 8-bit cache as the decode step does (prompt_attn.cl, p_attn_rows).
  // None joins a chunk that already has prompt_chunk rows. Under mu.
  void add_writers(std::vector<Piece> &pieces) {
    uint32_t rows = 0;
    for (const Piece &pi : pieces) rows += pi.n;
    for (uint32_t s = 0; s < slots.size() && pieces.size() < PROMPT_MAX_RUNS && rows < info.prompt_chunk; s++) {
      const Slot &sl = slots[s];
      if (!sl.used || sl.reset_due || sl.done || sl.fed < sl.prompt.size() || sl.fed >= info.max_ctx || sl.fed >= mapped_cells(s))
        continue;
      if (std::any_of(pieces.begin(), pieces.end(), [&](const Piece &pi) { return pi.slot == s; })) continue;
      Piece pi;
      pi.slot = s;
      pi.incarnation = sl.incarnation;
      pi.pos0 = sl.fed;
      pi.n = 1;
      pi.toks = {sl.next};
      const StepIn r0 = row_at(s, sl.fed, sl.next, sl.tokens);
      pi.p1 = r0.p1, pi.p2 = r0.p2, pi.p3 = r0.p3;
      pi.writer = true;
      rows++;
      pieces.push_back(std::move(pi));
    }
  }

  // Append the target's confirmed inputs and sample at the prompt's end. Under mu.
  void piece_read(const Piece &pi, const std::vector<Candidate> &cand) {
    Slot &sl = slots[pi.slot];
    sl.tokens.insert(sl.tokens.end(), pi.toks.begin(), pi.toks.end());
    sl.fed = pi.pos0 + pi.n;
    if (pi.writer) {
      sl.stats.steps++;
      produce(pi.slot, cand);
      sl.clear_drafts();
      return;
    }
    if (drafter) sl.lookup.index(sl.tokens);
    emit({ENGINE_EVENT_PROMPT, pi.slot, kNoToken, sl.fed});
    if (sl.fed == sl.prompt.size()) {
      prompt_ended = true;
      produce(pi.slot, cand);
    }
  }

  // The prompt pass retains the tail of each run. A writer contributes one context row and asks for no guesses.
  void prompt_tail(const Piece &pi, const std::vector<Candidate> &cand, uint32_t end) {
    const DraftSequence seq{pi.slot, pi.incarnation};
    const uint32_t k = std::min<uint32_t>(pi.n, STEP_MAX_RUN);
    {
      std::lock_guard<std::mutex> lk(mu);
      if (!current(seq)) return;
      piece_read(pi, cand);
      if (!drafter) return;
      Slot &sl = slots[pi.slot];
      if (!pi.writer) {
        sl.prime_draft = true;  // a long chunk does not feed the draft KV before its final tail
        if (pi.after != kNoToken || sl.done) return;
      }
      begin_drafts();
      confirm_draft(seq, end - k, k, sl.next);
      if (!pi.writer) request_draft(seq, draft_max, draft_history(sl));
    }
    std::array<StepIn, STEP_MAX_RUN> tail;
    for (uint32_t i = 0; i < k; i++) tail[i] = {pi.slot, pi.pos0 + pi.n - k + i, pi.toks[pi.n - k + i]};
    auto d = advance_drafts({engine::RowSource::prompt, end - k, std::span(tail.data(), k)});
    if (!d.empty()) {
      std::lock_guard<std::mutex> lk(mu);
      finish_drafts(std::move(d));
    }
  }

  // Pieces of different slots through the prompt path as one chunk: the experts are staged once for all their rows
  // (Model::prompt_runs). Writing slots join it while it has runs to spare (add_writers). Runs on the engine thread.
  void prompt_chunk(uint32_t plan, std::vector<Piece> &pieces) {
    {
      std::lock_guard<std::mutex> lk(mu);
      add_writers(pieces);
    }
    std::vector<engine::Model::PromptRun> runs;
    uint32_t n = 0, wrote = 0;
    for (const Piece &pi : pieces) {
      runs.push_back({pi.slot, pi.pos0, pi.toks.data(), pi.n, pi.p1, pi.p2, pi.p3});
      n += pi.n;
      wrote += pi.writer;
    }
    const Piece &first = pieces[0];
    const bool one = pieces.size() == 1 && !first.next.empty();
    uint64_t t0 = now_ns();
    auto cand = model->prompt_runs(runs.data(), (uint32_t)runs.size(), one ? first.next.data() : nullptr,
                                   one ? (uint32_t)first.next.size() : 0);
    {
      std::lock_guard<std::mutex> lk(mu);
      const uint64_t t1 = now_ns();
      record({ENGINE_TIMING_PROMPT, plan, n, 0, t0, t1});
      PROF_MEASURED("prompt.chunk", kPrompt, t0, t1, n, plan);
      stats.prompt_chunks++;
      stats.prompt_rows += n - wrote;
      stats.prompt_ns += t1 - t0;
    }
    for (uint32_t r = 0, end = 0; r < pieces.size(); r++) {
      end += pieces[r].n;
      prompt_tail(pieces[r], cand[r], end);
    }
    pieces.clear();
  }

  // A plan's prompt pieces. Those of different slots that the prompt path reads go as one chunk, up to
  // PROMPT_MAX_RUNS of them and prompt_chunk rows; a short one goes as windows when it comes. Runs on the engine
  // thread.
  void prompt_pieces(uint32_t plan, const engine_step_plan &sp) {
    const uint32_t window = sp.window_rows ? sp.window_rows : kWindowPrompt;
    std::vector<Piece> chunk;
    uint32_t rows = 0;
    auto flush = [&] {
      if (chunk.empty()) return;
      prompt_chunk(plan, chunk);
      rows = 0;
      if (swaps) model->note_prompt_routing(engine::count_prompt_routing(writing_at_start));
    };
    for (uint32_t i = 0; i < sp.npieces && i < ENGINE_MAX_PROMPT_PIECES; i++) {
      // A piece of a slot already in the chunk starts where that one ends.
      for (const Piece &pi : chunk)
        if (pi.slot == sp.pieces[i].slot) {
          flush();
          break;
        }
      Piece pi;
      if (!prepare_piece(sp.pieces[i], window, pi)) continue;
      if (pi.windowed) {  // its slot is not in the chunk, which can wait for it
        prompt_windows(plan, pi);
        if (swaps) model->note_prompt_routing(engine::count_prompt_routing(writing_at_start));
        continue;
      }
      if (chunk.size() == PROMPT_MAX_RUNS || rows + pi.n > info.prompt_chunk) flush();
      rows += pi.n;
      chunk.push_back(std::move(pi));
    }
    flush();
  }

  // Each forced window consumes the current step's rows before the next step overwrites them.
  void prompt_windows(uint32_t plan, const Piece &pi) {
    const DraftSequence seq{pi.slot, pi.incarnation};
    const uint64_t t0 = now_ns();
    StepIn row{pi.slot, pi.pos0, pi.toks[0], pi.p1, pi.p2, pi.p3};
    for (uint32_t i = 0; i < pi.n; i += STEP_MAX_RUN) {
      const uint32_t w = std::min<uint32_t>(STEP_MAX_RUN, pi.n - i);
      std::vector<StepIn> rows;
      for (uint32_t k = i; k < i + w; k++) {
        if (k > 0) row = row_after(row, pi.toks[k]);
        rows.push_back(row);
      }
      const bool last = i + w == pi.n;
      auto out = model->step(rows.data(), w, true, last ? StepInput::prompt_last : StepInput::prompt_prefix);
      model->commit(pi.slot, pi.pos0 + i, w);
      const bool end = last && pi.after == kNoToken;
      const bool context = drafter && (!end || drafter->proposes_from_history());
      if (context) {
        {
          std::lock_guard<std::mutex> lk(mu);
          if (!current(seq)) return;
          if (i == 0 && pi.restart) slots[pi.slot].prime_draft = true;
          begin_drafts();
          confirm_draft(seq, 0, w, last ? pi.after : pi.toks[i + w]);
        }
        advance_drafts({engine::RowSource::decode, 0, rows});
      }
      if (!last) continue;
      {
        std::lock_guard<std::mutex> lk(mu);
        if (!current(seq)) return;
        // Context available before sampling belongs to the scheduler's window time; proposals do not.
        const uint64_t t1 = now_ns();
        record({ENGINE_TIMING_PROMPT, plan, pi.n, 0, t0, t1});
        PROF_MEASURED("prompt.windows", kPrompt, t0, t1, pi.n, plan);
        stats.window_pieces++;
        stats.window_rows += pi.n;
        stats.window_ns += t1 - t0;
        piece_read(pi, out.back());
        Slot &sl = slots[pi.slot];
        sl.windows_end = sl.fed;
        if (!drafter || !end || sl.done) return;
        begin_drafts();
        if (!context) {
          if (i == 0 && pi.restart) sl.prime_draft = true;
          confirm_draft(seq, 0, w, sl.next);
        }
        request_draft(seq, draft_max, draft_history(sl));
      }
      auto d = advance_drafts(context ? engine::TargetRows{} : engine::TargetRows{engine::RowSource::decode, 0, rows});
      std::lock_guard<std::mutex> lk(mu);
      finish_drafts(std::move(d));
    }
  }

  // One decode step for the plan's slots, batched. Runs on the engine thread.
  void decode(uint32_t plan, const engine_step_plan &p) {
    std::vector<StepIn> rows;
    std::vector<uint32_t> who;
    std::array<DraftSequence, ENGINE_MAX_STEP_SLOTS> seq;
    engine::StepChoice choice;
    {
      std::unique_lock<std::mutex> lk(mu);
      for (uint32_t i = 0; i < p.nslots && i < ENGINE_MAX_STEP_SLOTS; i++) {
        uint32_t s = p.slots[i];
        if (s >= slots.size() || std::find(who.begin(), who.end(), s) != who.end()) continue;
        Slot &sl = slots[s];
        if (!sl.used || sl.reset_due || sl.done) continue;
        if (sl.fed >= info.max_ctx) {
          sl.done = true;
          emit({ENGINE_EVENT_DONE, s, kNoToken, ENGINE_DONE_CONTEXT});
          continue;
        }
        if (sl.fed >= mapped_cells(s)) {
          stall(s, sl.fed);
          continue;
        }
        int32_t tok = sl.fed < sl.prompt.size() ? sl.prompt[sl.fed] : sl.next;
        uint32_t pos = sl.fed;
        seq[who.size()] = sequence(s);
        rows.push_back(row_at(s, pos, tok, sl.tokens));
        who.push_back(s);
      }
      writers = (uint32_t)rows.size();
      if (rows.empty()) return;
      PROF_SCOPE("decode.choose", kDecode);
      Slot &sl = slots[who[0]];
      if (rows.size() == 1 && drafter && sl.fed >= sl.prompt.size()) {
        // A lone writing slot's own tokens may give better drafts than the draft layer
        // (docs/adr/0041-drafts-from-the-slots-own-tokens.md).
        std::vector<int32_t> look =
            sl.lookup.drafts(sl.tokens, rows[0].token, STEP_MAX_RUN - 1, [this](int32_t t) { return media(t); });
        const uint32_t take = engine::choose_drafts(sl.odds, (uint32_t)sl.drafts.size(), draft_max,
                                                    (uint32_t)look.size(), STEP_MAX_RUN, window_times);
        sl.lookup_round = take > 0;
        if (take) look.resize(take), sl.set_drafts(std::move(look), take, sl.draft_stop);
      }
      // A lone writing slot with drafts runs a round; several, all writing and some with drafts, run their windows in
      // one. Also while another slot reads its prompt: the scheduler owes the writers time, not steps, and a round
      // gives more tokens in it (api/draft_gate.h, docs/adr/0071-writers-draft-while-a-slot-reads-its-prompt.md).
      std::vector<engine::GateRow> gate;
      std::vector<std::vector<int32_t>> ds;
      for (uint32_t s : who) {
        const Slot &w = slots[s];
        gate.push_back({w.fed >= w.prompt.size(), w.generated, !w.drafts.empty()});
        ds.push_back(w.drafts);
      }
      choice = engine::choose_step(drafter != nullptr, reading(), gate);
      if (choice.kind != engine::StepKind::kStep) {
        stats.reading_rounds += choice.beside_reader;
        if (choice.kind == engine::StepKind::kRound)
          round(std::move(lk), plan, seq[0], rows[0], ds[0]);
        else
          rounds(std::move(lk), plan, std::span(seq.data(), rows.size()), rows, ds);
        return;
      }
    }
    uint64_t t0 = now_ns();
    auto out = model->step(rows.data(), (uint32_t)rows.size());
    if (drafter) begin_drafts();
    uint64_t choice_id = 0;
    uint64_t sampled;  // the rows' tokens sampled: the end of the window as a round of several slots times it
    uint32_t misses;   // the experts the CPU computed in the step
    {
      std::lock_guard<std::mutex> lk(mu);
      const uint64_t t1 = now_ns();
      const engine::StepStats &ss = model->last_stats();
      misses = ss.misses;
      record({ENGINE_TIMING_DECODE, plan, (uint32_t)rows.size(), ss.misses, t0, t1});
      PROF_MEASURED("decode.step", kDecode, t0, t1, rows.size(), ss.misses);
      if (rows.size() == 1) window_times.add(1, (t1 - t0) * 1e-6);
      swap_cadence.step((uint32_t)rows.size(), ss.layers_missed, (t1 - t0) * 1e-6);
      stats.steps++;
      stats.step_rows += rows.size();
      stats.step_ns += t1 - t0;
      stats.step_misses += ss.misses;
      stats.step_layers_missed += ss.layers_missed;
      stats.undrafted_steps += choice.undrafted;
      stats.reading_steps += choice.undrafted && choice.beside_reader;
      for (size_t i = 0; i < rows.size(); i++) {
        uint32_t s = who[i];
        Slot &sl = slots[s];
        if (!current(seq[i])) continue;
        sl.tokens.push_back(rows[i].token);
        sl.fed = rows[i].pos + 1;
        if (sl.fed < sl.prompt.size()) {
          if (sl.fed % 512 == 0) emit({ENGINE_EVENT_PROMPT, s, kNoToken, sl.fed});
          if (drafter) confirm_draft(seq[i], (uint32_t)i, 1, sl.prompt[sl.fed]);
          continue;
        }
        if (sl.fed == sl.prompt.size()) emit({ENGINE_EVENT_PROMPT, s, kNoToken, sl.fed});
        if (sl.fed > sl.prompt.size()) sl.stats.steps++;  // the row was one of its own tokens
        produce(s, out[i]);
        sl.clear_drafts();
        if (drafter) confirm_draft(seq[i], (uint32_t)i, 1, sl.next);
      }
      sampled = now_ns();
      if (!drafter || confirmed.empty()) return;
      if (confirmed.size() == 1) {
        const auto seq = confirmed.front().sequence;
        const Slot &sl = slots[seq.slot];
        if (!sl.done && sl.fed >= sl.prompt.size()) request_draft(seq, draft_max, draft_history(sl));
      } else {
        std::vector<StepIn> writing;
        for (const auto &run : confirmed) {
          const Slot &sl = slots[run.sequence.slot];
          if (!sl.done && sl.fed >= sl.prompt.size()) writing.push_back(rows[run.row0]);
        }
        const uint32_t n = (uint32_t)writing.size();
        const auto share = n > 1 ? shared_drafts(writing, choice_id) : std::vector<uint32_t>(n, draft_max);
        for (uint32_t i = 0; i < n; i++) {
          const uint32_t s = writing[i].slot;
          request_draft(sequence(s), share[i], draft_history(slots[s]));
        }
      }
    }
    auto d = advance_drafts({engine::RowSource::decode, 0, rows});
    std::lock_guard<std::mutex> lk(mu);
    finish_drafts(std::move(d), choice_id);
    if (rows.size() > 1) time_several((uint32_t)rows.size(), t0, sampled, misses);
  }

  // A draft round for one slot (docs/spec/STRATA_DECODE.md, sections 1-3): row 0 (the token sampled last) and the
  // drafts verified in one window; the drafts accepted while each equals the token sampled after the row before it,
  // and the next token after them; the accepted rows committed; the draft layer catches up and drafts again.
  void round(std::unique_lock<std::mutex> gate, uint32_t plan, DraftSequence seq, StepIn row0,
             const std::vector<int32_t> &drafts) {
    const uint32_t s = row0.slot, p = row0.pos;
    uint32_t k = (uint32_t)std::min<size_t>(drafts.size(), info.max_ctx - 1 - p);
    k = std::min<uint32_t>(k, STEP_MAX_RUN - 1);
    k = std::min(k, mapped_cells(s) - 1 - p);  // decode checked p under the same lock
    std::vector<StepIn> rows{row0};
    for (uint32_t j = 0; j < k; j++) rows.push_back(row_after(rows.back(), drafts[j]));
    const uint64_t t0 = now_ns();
    const auto settings = slots[s].settings;
    auto hist = penalty_window(slots[s].tokens, settings);
    gate.unlock();
    auto out = model->step(rows.data(), (uint32_t)rows.size(), true);
    std::vector<int32_t> picks;
    const bool pen = penalised(settings);
    uint32_t a = 0;
    for (; a <= k; a++) {
      PROF_SCOPE_ARGS("decode.sample", kDecode, a, 0);
      if (pen) hist.push_back(rows[a].token);
      picks.push_back(sample_p(out[a], settings, p + a + 1, hist).first);
      if (a == k || drafts[a] != picks[a]) break;
    }
    model->commit(s, p, a + 1);
    {
      std::lock_guard<std::mutex> lk(mu);
      const uint64_t t1 = now_ns();
      const engine::StepStats &ss = model->last_stats();
      record({ENGINE_TIMING_ROUND, plan, (uint32_t)rows.size(), ss.misses, t0, t1});
      PROF_MEASURED("decode.round", kDecode, t0, t1, rows.size(), ss.misses);
      window_times.add((uint32_t)rows.size(), (t1 - t0) * 1e-6);
      swap_cadence.step((uint32_t)rows.size(), ss.layers_missed, (t1 - t0) * 1e-6);
      Slot &sl = slots[s];
      if (!current(seq)) return;
      count_round(rows.size(), t1 - t0, ss);
      count_run(sl, sl.lookup_round, k, a, drafts.size());
      if (sl.lookup_round)
        sl.odds.lookup_round(a, k);
      else if (k)
        sl.odds.layer_round(a, k);
      sl.lookup_round = false;
      for (uint32_t j = 0; j <= a; j++) sl.tokens.push_back(rows[j].token);
      sl.fed = p + a + 1;
      bool done = false;
      for (uint32_t j = 0; j <= a && !done; j++) done = emit_token(s, picks[j], p + j + 1);
      sl.clear_drafts();
      if (done) return;
      begin_drafts();
      confirm_draft(seq, 0, a + 1, picks[a]);
      if (pen) hist.push_back(picks[a]);
      request_draft(seq, draft_max, std::move(hist));
    }
    auto d = advance_drafts({engine::RowSource::decode, 0, rows});
    std::lock_guard<std::mutex> lk(mu);
    finish_drafts(std::move(d));
  }

  // A draft round for several slots in one window (round, slot by slot): each slot's run of rows, its token sampled
  // last and its drafts, as many as the window's rows allow. Each run is accepted and committed as round's one, then
  // the draft layer catches up on each run's accepted rows and drafts again for every slot. Runs on the engine thread.
  void rounds(std::unique_lock<std::mutex> gate, uint32_t plan, std::span<const DraftSequence> seq,
              const std::vector<StepIn> &row0, const std::vector<std::vector<int32_t>> &drafts) {
    const uint32_t ns = (uint32_t)row0.size();
    std::vector<uint32_t> start(ns), k(ns), asked(ns);  // each slot's run, its drafts, and the drafts asked of it
    std::vector<bool> short_window(ns);  // the round's rows, not the context or the slot's pages, took fewer
    std::vector<StepIn> rows;
    int arm;  // the trial behind these drafts, of these slots, and its estimates
    double est_tokens, est_ms;
    {
      std::vector<uint64_t> held(ns);  // the trial's choice behind each slot's drafts
      for (uint32_t i = 0; i < ns; i++) held[i] = slots[row0[i].slot].choice;
      arm = engine::trial_arm(trial_pick, held);
      est_tokens = trial_pick.tokens, est_ms = trial_pick.ms;
      trial_pick = {};
      // Each slot's drafts that its context, its mapped pages and a run have room for (place), and of them those it
      // made.
      std::vector<uint32_t> place(ns), made(ns);
      for (uint32_t i = 0; i < ns; i++) {
        const uint32_t s = row0[i].slot, p = row0[i].pos;
        place[i] = std::min<uint32_t>({info.max_ctx - 1 - p, mapped_cells(s) - 1 - p, STEP_MAX_RUN - 1});
        made[i] = std::min<uint32_t>((uint32_t)drafts[i].size(), place[i]);
      }
      // STEP_MAX_ROWS rows at most, the drafts made shared out by window_drafts; where the model cannot take them now
      // (Model::step_fits), STEP_MAX_RUN, and the round is no trial's, whose estimates were for the wider round. The
      // drafts asked of a slot that keeps every draft it made are those it was asked for, so DraftOdds' places see
      // where the draft layer stopped; of one that drops some, those it keeps.
      for (const uint32_t cap : {(uint32_t)STEP_MAX_ROWS, (uint32_t)STEP_MAX_RUN}) {
        k = engine::window_drafts(made, cap, shared_choices % ns);
        rows.clear();
        for (uint32_t i = 0; i < ns; i++) {
          start[i] = (uint32_t)rows.size();
          asked[i] = k[i] < made[i] ? k[i] : std::min(slots[row0[i].slot].asked, place[i]);
          short_window[i] = k[i] < made[i];
          rows.push_back(row0[i]);
          for (uint32_t j = 0; j < k[i]; j++) rows.push_back(row_after(rows.back(), drafts[i][j]));
        }
        if (model->step_fits(rows.data(), (uint32_t)rows.size())) break;
        arm = -1;
      }
    }
    const uint32_t n = (uint32_t)rows.size();
    const uint64_t t0 = now_ns();
    std::vector<engine_settings> settings(ns);
    std::vector<std::vector<int32_t>> hist(ns);
    for (uint32_t i = 0; i < ns; i++) {
      const Slot &sl = slots[row0[i].slot];
      settings[i] = sl.settings;
      hist[i] = penalty_window(sl.tokens, settings[i]);
    }
    gate.unlock();
    auto out = model->step(rows.data(), n, true);
    std::vector<std::vector<int32_t>> picks(ns);
    std::vector<uint32_t> acc(ns);
    std::vector<CommitRun> runs;
    for (uint32_t i = 0; i < ns; i++) {
      const uint32_t p = row0[i].pos;
      const bool pen = penalised(settings[i]);
      uint32_t a = 0;
      for (; a <= k[i]; a++) {
        PROF_SCOPE_ARGS("decode.sample", kDecode, a, 0);
        if (pen) hist[i].push_back(rows[start[i] + a].token);
        picks[i].push_back(sample_p(out[start[i] + a], settings[i], p + a + 1, hist[i]).first);
        if (a == k[i] || drafts[i][a] != picks[i][a]) break;
      }
      acc[i] = a;
      runs.push_back({a + 1, p, row0[i].slot, start[i]});
    }
    model->commit_runs(runs.data(), ns);
    std::vector<bool> live(ns, false);
    std::vector<uint32_t> share;  // the drafts each live slot may make next round, in order
    uint64_t choice_id = 0;       // the trial's choice behind them, if any
    uint64_t t1;
    uint32_t misses;  // the experts the CPU computed in the round
    {
      std::lock_guard<std::mutex> lk(mu);
      t1 = now_ns();
      const engine::StepStats &ss = model->last_stats();
      misses = ss.misses;
      record({ENGINE_TIMING_ROUND, plan, n, ss.misses, t0, t1});
      PROF_MEASURED("decode.rounds", kDecode, t0, t1, n, ss.misses);
      window_times.add(n, (t1 - t0) * 1e-6);
      swap_cadence.step(n, ss.layers_missed, (t1 - t0) * 1e-6);
      count_round(n, t1 - t0, ss);
      if (arm >= 0) {
        double written = 0;
        for (uint32_t i = 0; i < ns; i++) written += acc[i] + 1;
        trials[ns].add_round(arm == 1, written, (t1 - t0) * 1e-6, est_tokens, est_ms);
      }
      begin_drafts();
      for (uint32_t i = 0; i < ns; i++) {
        const uint32_t s = row0[i].slot, p = row0[i].pos, a = acc[i];
        Slot &sl = slots[s];
        if (!current(seq[i])) continue;
        count_run(sl, false, k[i], a, drafts[i].size(), short_window[i]);
        if (k[i] || asked[i]) sl.odds.layer_round(a, k[i], asked[i]);
        for (uint32_t j = 0; j <= a; j++) sl.tokens.push_back(rows[start[i] + j].token);
        sl.fed = p + a + 1;
        bool done = false;
        for (uint32_t j = 0; j <= a && !done; j++) done = emit_token(s, picks[i][j], p + j + 1);
        sl.clear_drafts();
        live[i] = !done;
        confirm_draft(seq[i], start[i], a + 1, picks[i][a]);
      }
      std::vector<StepIn> next;  // the live slots' rows: those that draft
      for (uint32_t i = 0; i < ns; i++)
        if (live[i]) next.push_back(row0[i]);
      share = next.size() > 1 ? shared_drafts(next, choice_id) : std::vector<uint32_t>(next.size(), draft_max);
      for (uint32_t i = 0, j = 0; i < ns; i++)
        if (live[i]) {
          if (penalised(settings[i])) hist[i].push_back(picks[i][acc[i]]);
          request_draft(seq[i], share[j++], std::move(hist[i]));
        }
    }
    auto d = advance_drafts({engine::RowSource::decode, 0, rows});
    std::lock_guard<std::mutex> lk(mu);
    finish_drafts(std::move(d), choice_id);
    time_several(n, t0, t1, misses, arm, ns);
  }

  void run() {
    for (;;) {
      engine_step_plan plan;
      std::vector<engine_page_change> pages;
      uint32_t seq;
      uint64_t trace = 0;
      uint32_t trace_slot = UINT32_MAX;
      try {
        std::vector<SetUp> work;
        {
          std::unique_lock<std::mutex> lk(mu);
          idle_rounds(lk);
          if (retire_due) {
            retire_drafts(lk);
            continue;
          }
          if (stop) return;
          if (plans.empty()) continue;
          plan = plans.front().plan;
          pages = std::move(plans.front().pages);
          plans.pop_front();
          seq = ++plans_taken;
          running = true;
          prompt_ended = false;
          step_end_ns = 0;
          writers = 0;
          writing_at_start = writing_slots();
          work = take_set_up();
          uint32_t one = UINT32_MAX;
          bool same = true;
          auto note = [&](uint32_t s) {
            if (s >= slots.size()) return;
            if (one == UINT32_MAX)
              one = s;
            else if (one != s)
              same = false;
          };
          for (uint32_t i = 0; i < plan.nslots && i < ENGINE_MAX_STEP_SLOTS; i++) note(plan.slots[i]);
          for (uint32_t i = 0; i < plan.npieces && i < ENGINE_MAX_PROMPT_PIECES; i++) note(plan.pieces[i].slot);
          if (one != UINT32_MAX && same && slots[one].used && slots[one].trace_id) {
            trace = slots[one].trace_id;
            trace_slot = one;
          }
        }
        prof::ContextGuard prof_ctx(trace, trace_slot, seq);
        PROF_SCOPE_ARGS("plan", kPlan, seq, trace_slot);
        const uint64_t t_plan = now_ns();
        set_up(work);
        std::vector<std::pair<uint32_t, uint32_t>> drops;
        const uint32_t resident = kv_resident(plan, pages, t_plan, drops);
        for (auto [s, n] : drops) model->kvs_drop(s, n);
        model->kv_need(kv_in_use(plan, pages), resident);
        apply_pages(pages);
        prompt_pieces(seq, plan);
        decode(seq, plan);
        {
          // What the plan's decode did after its step or round: the sampling and the draft layer's pass. It is part
          // of the plan's time, which the owed time counts (docs/adr/0071-writers-draft-while-a-slot-reads-its-prompt.md).
          std::lock_guard<std::mutex> lk(mu);
          if (step_end_ns) {
            const uint64_t t = now_ns();
            record({ENGINE_TIMING_DRAFT, seq, 0, 0, step_end_ns, t});
            PROF_MEASURED("draft.pass", kDraft, step_end_ns, t, writers, seq);
            stats.draft_passes++;
            stats.draft_ns += t - step_end_ns;
          }
        }
        idle_due = swaps;
        // A swap round after a plan that ended a prompt, and otherwise once the time the CPU's misses have cost since
        // the last round reaches that round's time, within 4 to 16 plans of it (api/swap_cadence.h); 4 and 16 until
        // both are known, and 16 while several slots write. None while a prompt is read and no slot writes
        // (docs/adr/0074-swap-rounds-beside-a-prompt.md). While several slots write, the round's swaps are shared
        // out: the cache follows several requests' routing at once.
        bool run_round;
        {
          std::lock_guard<std::mutex> lk(mu);
          swap_cadence.plan();
          run_round = engine::swap_round_runs(prompt_ended, swap_cadence.due(writers), reading(), writing_slots());
        }
        uint64_t swapped = 0, swap_ns = 0;
        if (swaps && run_round) {
          const uint64_t t0 = now_ns();
          swapped = model->swap_round(64 / std::max<uint32_t>(1, writers));
          swap_ns = now_ns() - t0;
          PROF_MEASURED("swap.round", kSwap, t0, t0 + swap_ns, swapped, writers);
        }
        model->kv_ahead();
        const engine::NgramStats ng = model->ngram_stats();
        std::lock_guard<std::mutex> lk(mu);
        stats.plans++;
        stats.busy_ns += now_ns() - t_plan;
        if (swap_ns) {
          swap_cadence.round(swap_ns * 1e-6);
          stats.swap_rounds++;
          stats.swaps += swapped;
          stats.swap_ns += swap_ns;
        }
        stats.ngram_rows = ng.rows;
        stats.ngram_hits = ng.hits;
        stats.ngram_reads = ng.reads;
        stats.experts_cached = model->experts_cached();
        stats.experts_floor = model->experts_floor();
        emit({ENGINE_EVENT_STEP, 0, kNoToken, ++plans_done});
      } catch (const std::exception &ex) {
        std::lock_guard<std::mutex> lk(mu);
        error = ex.what();
        plans_done++;
        emit({ENGINE_EVENT_ERROR, 0, kNoToken, ENGINE_ERROR});
      }
      std::lock_guard<std::mutex> lk(mu);
      running = false;
      idle_cv.notify_all();
    }
  }

  // A release may arrive during a provider pass, or before the first pass has reset its sequence.
  void retire_drafts(std::unique_lock<std::mutex> &lk) {
    PROF_SCOPE("draft.retire", kDraft);
    retire_due = false;
    std::vector<DraftSequence> retired;
    for (uint32_t s = 0; s < draft_live.size(); s++) {
      DraftSequence id{s, draft_live[s]};
      if (id.incarnation && !current(id)) {
        retired.push_back(id);
        draft_live[s] = 0;
      }
    }
    running = true;
    lk.unlock();
    try {
      for (auto id : retired) drafter->release(id);
    } catch (const std::exception &ex) {
      lk.lock();
      error = ex.what();
      emit({ENGINE_EVENT_ERROR, 0, kNoToken, ENGINE_ERROR});
    }
    if (!lk.owns_lock()) lk.lock();
    running = false;
    idle_cv.notify_all();
  }

  // Waits for a plan, running swap rounds while none comes (kIdleAfter). A round counts as a plan running, so drain
  // waits for it. Under the lock lk.
  void idle_rounds(std::unique_lock<std::mutex> &lk) {
    const auto last = std::chrono::steady_clock::now();
    bool ran = false;  // the first round runs whatever the last chose: it also moves memory between the KV and the cache
    while (!stop && !retire_due && plans.empty()) {
      if (!idle_due || asleep) {
        cv.wait(lk, [&] { return stop || retire_due || !plans.empty(); });
        return;
      }
      if (cv.wait_for(lk, kIdleStep, [&] { return stop || retire_due || !plans.empty(); })) return;
      // A sleep may have come while it waited: the loop's top then waits for the wake.
      if (asleep || std::chrono::steady_clock::now() - last < kIdleAfter || !model->swaps_ready()) continue;
      if (ran && model->swaps_settled()) {
        idle_due = false;
        continue;
      }
      ran = true;
      running = true;
      lk.unlock();
      uint64_t swapped = 0;
      const uint64_t t0 = now_ns();
      try {
        swapped = model->swap_round(64, false);
      } catch (const std::exception &ex) {
        lk.lock();
        error = ex.what();
        idle_due = running = false;
        idle_cv.notify_all();
        emit({ENGINE_EVENT_ERROR, 0, kNoToken, ENGINE_ERROR});
        return;
      }
      const uint64_t t1 = now_ns();
      PROF_MEASURED("swap.round", kSwap, t0, t1, swapped, 0);
      lk.lock();
      running = false;
      idle_cv.notify_all();
      stats.swap_rounds++;
      stats.idle_rounds++;
      stats.swaps += swapped;
      stats.swap_ns += t1 - t0;
    }
  }

  // Waits until every queued plan has run. Under the lock lk.
  void drain(std::unique_lock<std::mutex> &lk) {
    idle_cv.wait(lk, [&] { return plans.empty() && !retire_due && !running; });
  }

  // A slot's work on the model that admit and admit_images hand over (Slot::reset_due, images_due).
  struct SetUp {
    uint32_t slot;
    bool reset;
    std::optional<std::vector<SlotImage>> images;
  };

  // Takes the work due for slot `only`, or for every admitted slot. Under mu.
  std::vector<SetUp> take_set_up(uint32_t only = UINT32_MAX) {
    std::vector<SetUp> work;
    for (uint32_t s = 0; s < slots.size(); s++) {
      Slot &sl = slots[s];
      if ((only != UINT32_MAX && s != only) || !sl.used || !(sl.reset_due || sl.images_due)) continue;
      work.push_back({s, sl.reset_due, sl.images_due ? std::optional(sl.images) : std::nullopt});
      sl.reset_due = sl.images_due = false;
    }
    return work;
  }

  // Does it on the model: the state reset first, as it forgets the images. On the engine thread before a plan, not
  // under mu; or under mu by a call that has drained, so the engine thread is idle.
  void set_up(const std::vector<SetUp> &work) {
    PROF_SCOPE_ARGS("decode.setup", kDecode, work.size(), 0);
    for (const SetUp &w : work) {
      if (w.reset) model->reset_slot(w.slot);
      if (!w.images) continue;
      std::vector<engine::Image> mi;
      for (const SlotImage &im : *w.images)
        mi.push_back({im.first, im.frames, im.grid_h, im.grid_w, im.pixels->data()});
      model->set_images(w.slot, mi.data(), (uint32_t)mi.size());
    }
  }

  // Whether the engine sleeps, with the error saying so. Under mu.
  bool sleeping() {
    if (asleep) error = "the engine is asleep";
    return asleep;
  }

  // The checkpoints' pinned memory, each a slot's fixed state (docs/DESIGN.md, section 6): at open and at a wake, never
  // on the token path. Under mu.
  void pin_checkpoints() {
    for (auto &ck : checkpoints) {
      if (!ck.data) ck.data = static_cast<uint8_t *>(model->alloc_pinned(checkpoint_bytes));
      ck.bytes = checkpoint_bytes;
    }
  }
  void unpin_checkpoints() {
    for (auto &ck : checkpoints) {
      if (ck.data) model->free_pinned(ck.data);
      ck = Checkpoint{};
    }
    if (bounce) model->free_pinned(bounce);
    bounce = nullptr;
    bounce_bytes = 0;
  }

  // The bounce buffer, at least `bytes`. Under mu, drained.
  uint8_t *bounce_for(uint64_t bytes) {
    if (bounce_bytes < bytes) {
      if (bounce) model->free_pinned(bounce);
      bounce = nullptr;
      bounce_bytes = 0;
      bounce = static_cast<uint8_t *>(model->alloc_pinned(bytes));
      bounce_bytes = bytes;
    }
    return bounce;
  }
};

namespace engine {

engine_status open_engine(const engine_config *config, engine_info *info, engine_ctx **out, OpenModel opener) {
  static_assert(engine::kMaxCards == ENGINE_MAX_CARDS, "ENGINE_MAX_CARDS must match engine::kMaxCards");
  if (!config || !config->model_path || !out) return ENGINE_BAD_ARGUMENT;
  bool prof_started = false;
  if (config->max_cards > ENGINE_MAX_CARDS) {
    open_error = too_many_cards_error(config->max_cards);
    return ENGINE_BAD_ARGUMENT;
  }
  try {
    if (const std::string missing = engine::missing_cpu_features(ENGINE_CPU_FEATURES); !missing.empty())
      throw std::runtime_error("this CPU lacks " + missing + ", which this library's ggml build (level " ENGINE_CPU_LEVEL
                               ") uses for the experts the cards do not hold; load libengine.so, which picks a level "
                               "the CPU has (cmake/ggml.cmake)");
    engine::Options opt;
    if (config->slots) opt.slots = config->slots;
    if (config->max_ctx) opt.max_ctx = config->max_ctx;
    if (config->max_cards) opt.max_cards = config->max_cards;
    if (config->flags & ENGINE_CONFIG_EXPERTS_SET) opt.experts_per_layer = config->experts_per_layer;
    if (config->cpu_threads) opt.cpu_threads = config->cpu_threads;
    if (config->reserve_bytes) opt.reserve_bytes = config->reserve_bytes;
    if (config->prompt_chunk || (config->flags & ENGINE_CONFIG_PROMPT_SET)) opt.prompt_chunk = config->prompt_chunk;
    if (config->routing_profile) opt.routing_profile = config->routing_profile;
    if (config->mtp_dir) opt.draft_dir = config->mtp_dir;
    if (config->vision_path) opt.vision_path = config->vision_path;
    opt.kv_pages = config->kv_pages;
    opt.kv_resident = config->kv_resident_cells;
    opt.adapt_swaps = (config->flags & ENGINE_CONFIG_SWAPS) != 0;
    opt.rare_on_cpu = opt.adapt_swaps;  // both change a request's rounding; --deterministic turns both off
    opt.share_kv = (config->flags & ENGINE_CONFIG_SHARE_KV) != 0;
    opt.ngram_in_ram = (config->flags & ENGINE_CONFIG_NGRAM_RAM) != 0;
    opt.hugetlb_arena = (config->flags & ENGINE_CONFIG_HUGETLB) != 0;
    opt.ngram_huge_bytes = config->ngram_huge_bytes;
    auto e = std::make_unique<engine_ctx>();
    {
      prof::Config pc;
      pc.path = profile_path();
      pc.level = 3;
      pc.gpu = 2;
      pc.stacks = true;
      pc.version = ENGINE_VERSION;
      pc.slots = opt.slots;
      pc.cards = opt.max_cards;  // the most the model may use; the loaded count is in engine_info
      pc.ring_records = 1 << 16;
      // A long-lived server would otherwise grow one file without bound.
      pc.max_bytes = 1ull << 30;
      prof::start(pc);
      e->prof_on = prof::active();
      prof_started = e->prof_on;
    }
    if (e->prof_on) opt.profile_gpu = 2;
    e->model = opener(config->model_path, opt);
    e->image_shape = e->model->image_shape();
    const auto &li = e->model->info();
    if (li.cards > ENGINE_MAX_CARDS) throw std::runtime_error(too_many_cards_error(li.cards));
    e->info.api_version = ENGINE_API_VERSION;
    e->info.cards = li.cards;
    e->info.slots = opt.slots;
    e->info.max_ctx = opt.max_ctx;
    e->info.experts_per_layer = li.experts_per_layer;
    e->info.vocab = li.vocab;
    for (uint32_t c = 0; c < ENGINE_MAX_CARDS; c++) {
      e->info.device_bytes[c] = li.device_bytes[c];
      e->info.expert_budget[c] = li.expert_budget[c];
      e->info.copy_bytes_per_s[c] = li.copy_bytes_per_s[c];
    }
    e->info.arena_bytes = li.arena_bytes;
    e->info.load_seconds = li.seconds;
    e->info.host_read_bytes_per_s = li.host_read_bytes_per_s;
    e->info.loader_threads = li.loader_threads;
    e->info.ngram_in_ram = li.ngram_in_ram ? 1 : 0;
    e->info.loader_bytes_per_s = li.loader_bytes_per_s;
    e->info.ngram_read_us = li.ngram_read_us;
    e->info.ngram_cache_rows = li.ngram_cache_rows;
    e->info.ngram_huge_bytes = li.ngram_huge_bytes;
    e->info.prompt_chunk = e->model->prompt_chunk();
    e->info.fetch_rows = e->model->fetch_rows();
    e->info.decode_weight = e->model->decode_weight();
    e->info.max_step_rows = STEP_MAX_ROWS;
    e->drafter = e->model->drafter();
    e->info.drafting = e->drafter != nullptr;
    e->info.image_tokens_max = e->model->image_tokens_max();
    e->info.kv_pages = e->model->kv_pages();
    e->info.pages_per_slot = e->model->pages_per_slot();
    e->info.page_classes = e->model->page_classes();
    e->info.checkpoint_layout = e->model->checkpoint_layout();
    if (e->drafter) {
      e->draft_max = config->draft_max ? std::min({config->draft_max, (uint32_t)STEP_MAX_RUN - 1,
                                                   e->drafter->max_tokens()})
                                       : e->drafter->default_tokens();
      e->draft_min_p = config->draft_min_p > 0 ? config->draft_min_p : e->drafter->default_min_p();
    } else if (config->draft_min_p > 0) {
      e->draft_min_p = config->draft_min_p;
    }
    e->swaps = opt.adapt_swaps;
    // The rounds until one chooses nothing, before any request: a load's first round can record the prompt path's copy
    // list again, and a request behind that round would wait for it.
    if (e->swaps) {
      do {
        e->model->swap_round(64, false);
        while (!e->model->swaps_ready()) std::this_thread::sleep_for(kIdleStep);
      } while (!e->model->swaps_settled());
    }
    e->t_open = now_ns();
    e->stats.experts_cached = e->model->experts_cached();
    e->stats.experts_floor = e->model->experts_floor();
    // The checkpoints, each a slot's fixed state, in pinned host memory: allocated now, never on the token path
    // (docs/DESIGN.md, section 6).
    uint32_t nck = config->checkpoints;
    e->checkpoint_bytes = e->model->slot_state_bytes();
    e->checkpoints.resize(nck);
    e->pin_checkpoints();
    e->info.checkpoints = nck;
    e->slots.resize(opt.slots);
    if (e->drafter) e->draft_live.resize(opt.slots);
    e->table.assign(opt.slots, std::vector<uint32_t>(e->info.pages_per_slot, 0));
    e->mapped.assign(opt.slots, 0);
    e->queued_mapped.assign(opt.slots, 0);
    e->top.assign(opt.slots, 0);
    // The model is loaded: sample stacks from here on, not through the load.
    prof::start_sampling();
    e->thread = std::thread([p = e.get()] { p->run(); });
    if (info) *info = e->info;
    *out = e.release();
    return ENGINE_OK;
  } catch (const std::exception &ex) {
    if (prof_started) prof::stop();
    open_error = ex.what();
    return ENGINE_ERROR;
  }
}

}  // namespace engine

extern "C" {

engine_status engine_open(const engine_config *config, engine_info *info, engine_ctx **out) {
  return engine::open_engine(config, info, out, engine::open_model);
}

engine_status engine_admit(engine_ctx *e, uint32_t slot, const engine_settings *settings, const int32_t *prompt,
                           uint32_t n_prompt) {
  prof::ContextGuard trace_ctx(0, slot, 0);
  PROF_SCOPE("request.admit", kRequest);
  if (!e || !settings || (!prompt && n_prompt) || n_prompt == 0) return ENGINE_BAD_ARGUMENT;
  std::lock_guard<std::mutex> lk(e->mu);
  if (slot >= e->slots.size()) return ENGINE_BAD_ARGUMENT;
  if (n_prompt > e->info.max_ctx) return ENGINE_BAD_ARGUMENT;
  if (!(settings->min_p >= 0.0f && settings->min_p <= 1.0f)) return ENGINE_BAD_ARGUMENT;
  if (penalised(*settings) && !(settings->penalty_repeat > 0.0f)) return ENGINE_BAD_ARGUMENT;
  if (e->sleeping()) return ENGINE_ERROR;
  Slot &sl = e->slots[slot];
  if (sl.used) return ENGINE_BUSY;
  const uint64_t incarnation = sl.incarnation + 1;
  sl = Slot{};
  sl.incarnation = incarnation;
  sl.used = true;
  sl.reset_due = true;  // the engine thread may be running a plan on the lists the reset uses
  sl.settings = *settings;
  e->mapped[slot] = e->queued_mapped[slot] = 0;
  sl.prompt.assign(prompt, prompt + n_prompt);
  sl.admit_ns = now_ns();
  return ENGINE_OK;
}

engine_status engine_tag_request(engine_ctx *e, uint32_t slot, uint64_t request_id, uint64_t received_ns) {
  prof::ContextGuard trace_ctx(request_id, slot, 0);
  PROF_SCOPE("request.tag", kRequest);
  if (!e) return ENGINE_BAD_ARGUMENT;
  std::lock_guard<std::mutex> lk(e->mu);
  if (slot >= e->slots.size() || !e->slots[slot].used) return ENGINE_BAD_ARGUMENT;
  Slot &sl = e->slots[slot];
  sl.trace_id = request_id;
  sl.received_ns = received_ns;
  if (request_id && prof::active()) {
    static const uint32_t kQueue = prof::intern("request.queue");
    const uint64_t begin = received_ns ? received_ns : sl.admit_ns;
    const uint64_t now = now_ns();
    prof::emit_child(0, kQueue, prof::Cat::kQueue, begin, now > begin ? now - begin : 0, sl.prompt.size(), 0,
                     request_id, slot, 0);
  }
  return ENGINE_OK;
}

engine_status engine_admit_images(engine_ctx *e, uint32_t slot, const engine_image *images, uint32_t n) {
  prof::ContextGuard trace_ctx(0, slot, 0);
  PROF_SCOPE_ARGS("request.images", kRequest, n, 0);
  if (!e || (!images && n)) return ENGINE_BAD_ARGUMENT;
  std::lock_guard<std::mutex> lk(e->mu);
  if (slot >= e->slots.size()) return ENGINE_BAD_ARGUMENT;
  if (e->sleeping()) return ENGINE_ERROR;
  Slot &sl = e->slots[slot];
  if (!sl.used || sl.fed != 0) return ENGINE_BAD_ARGUMENT;
  if (n && !e->info.image_tokens_max) {
    e->error = "no image encoder: open with vision_path";
    return ENGINE_BAD_ARGUMENT;
  }
  std::vector<SlotImage> ims;
  const engine::ImageShape &sh = e->image_shape;
  uint32_t end = 0;
  for (uint32_t i = 0; i < n; i++) {
    const engine_image &im = images[i];
    const uint64_t tokens = engine::image_block_tokens(sh, im.frames, im.grid_h, im.grid_w);
    if (!im.pixels || !tokens || tokens > e->info.image_tokens_max || im.first < end ||
        im.first + tokens > sl.prompt.size()) {
      e->error = "image " + std::to_string(i) + ": out of range, out of order, too large or not 1 or 2 frames";
      return ENGINE_BAD_ARGUMENT;
    }
    const int32_t pad = im.frames == 1 ? sh.image_token : sh.video_token;
    for (uint64_t t = im.first; t < im.first + tokens; t++)
      if (sl.prompt[t] != pad) {
        e->error = "image " + std::to_string(i) + ": the prompt's block is not " +
                   (im.frames == 1 ? "image" : "video") + " tokens";
        return ENGINE_BAD_ARGUMENT;
      }
    end = (uint32_t)(im.first + tokens);
    auto px = std::make_shared<const std::vector<uint8_t>>(im.pixels,
                                                           im.pixels + engine::image_bytes(sh, tokens, im.frames));
    ims.push_back({im.first, im.grid_h, im.grid_w, im.frames, px});
  }
  // The checks above are all that the model's set_images makes, which runs on the engine thread (set_up).
  sl.images = std::move(ims);
  sl.images_due = true;
  return ENGINE_OK;
}

engine_status engine_release(engine_ctx *e, uint32_t slot) {
  if (!e) return ENGINE_BAD_ARGUMENT;
  std::lock_guard<std::mutex> lk(e->mu);
  if (slot >= e->slots.size()) return ENGINE_BAD_ARGUMENT;
  prof::ContextGuard trace_ctx(e->slots[slot].trace_id, slot, 0);
  PROF_SCOPE("request.release", kControl);
  if (e->drafter && e->slots[slot].used) {
    e->retire_due = true;
    e->cv.notify_one();
  }
  e->slots[slot].used = false;
  return ENGINE_OK;
}

engine_status engine_submit(engine_ctx *e, const engine_step_plan *plan) {
  if (!e || !plan || plan->nslots > ENGINE_MAX_STEP_SLOTS || plan->npieces > ENGINE_MAX_PROMPT_PIECES ||
      (plan->npages && !plan->pages))
    return ENGINE_BAD_ARGUMENT;
  std::lock_guard<std::mutex> lk(e->mu);
  if (e->sleeping()) return ENGINE_ERROR;
  if (e->plans.size() >= 64) return ENGINE_BUSY;
  uint32_t trace_slot = UINT32_MAX;
  bool several = false;
  for (uint32_t i = 0; i < plan->nslots + plan->npieces && !several; i++) {
    const uint32_t s = i < plan->nslots ? plan->slots[i] : plan->pieces[i - plan->nslots].slot;
    if (s >= e->slots.size()) continue;
    if (trace_slot == UINT32_MAX)
      trace_slot = s;
    else if (trace_slot != s)
      several = true;
  }
  if (several) trace_slot = UINT32_MAX;
  prof::ContextGuard trace_ctx(trace_slot != UINT32_MAX ? e->slots[trace_slot].trace_id : 0, trace_slot, 0);
  PROF_SCOPE("request.submit", kControl);
  // The page changes against the tables as the plans queued before leave them, all or none.
  const uint32_t C = e->info.page_classes ? e->info.page_classes : std::max<uint32_t>(1, e->info.cards);
  const uint32_t kvp = e->info.kv_pages, npp = e->info.pages_per_slot;
  std::vector<uint32_t> after = e->queued_mapped;
  for (uint32_t i = 0; i < plan->npages; i++) {
    const engine_page_change &c = plan->pages[i];
    std::string bad;
    if (c.slot >= e->slots.size() || c.logical > after[c.slot] || c.logical >= npp)
      bad = "logical page out of order or past the slot's table";
    else if (c.page != ENGINE_NO_PAGE && (c.page >= kvp || c.page % C != c.logical % C))
      bad = "page out of the pool, or on the wrong card for its logical page";
    else if (c.page != ENGINE_NO_PAGE && c.cells &&
             (c.cells >= KV_PAGE_CELLS || c.source >= kvp || c.source % C != c.page % C))
      bad = "copy from a page out of the pool or on the wrong card, or of a whole page";
    if (!bad.empty()) {
      e->error = "page change " + std::to_string(i) + " (slot " + std::to_string(c.slot) + ", logical " +
                 std::to_string(c.logical) + "): " + bad;
      return ENGINE_BAD_ARGUMENT;
    }
    if (c.page == ENGINE_NO_PAGE)
      after[c.slot] = c.logical;
    else if (c.logical == after[c.slot])
      after[c.slot]++;
  }
  e->queued_mapped = std::move(after);
  e->plans.push_back({*plan, std::vector<engine_page_change>(plan->pages, plan->pages + plan->npages)});
  e->plans.back().plan.pages = nullptr;
  e->cv.notify_all();
  return ENGINE_OK;
}

engine_status engine_poll(engine_ctx *e, engine_event *buf, uint32_t cap, uint32_t *n) {
  if (!e || (!buf && cap) || !n) return ENGINE_BAD_ARGUMENT;
  std::lock_guard<std::mutex> lk(e->mu);
  uint32_t k = 0;
  while (k < cap && !e->events.empty()) {
    buf[k++] = e->events.front();
    e->events.pop_front();
  }
  *n = k;
  return ENGINE_OK;
}

engine_status engine_wait(engine_ctx *e, uint32_t timeout_ms) {
  if (!e) return ENGINE_BAD_ARGUMENT;
  std::unique_lock<std::mutex> lk(e->mu);
  bool ready = e->events_cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] { return !e->events.empty(); });
  return ready ? ENGINE_OK : ENGINE_TIMEOUT;
}

engine_status engine_checkpoint(engine_ctx *e, uint32_t slot, uint32_t id) {
  if (!e) return ENGINE_BAD_ARGUMENT;
  std::unique_lock<std::mutex> lk(e->mu);
  if (slot >= e->slots.size() || id >= e->checkpoints.size()) return ENGINE_BAD_ARGUMENT;
  if (e->sleeping()) return ENGINE_ERROR;
  e->drain(lk);
  if (e->sleeping()) return ENGINE_ERROR;
  Slot &sl = e->slots[slot];
  if (!sl.used) return ENGINE_BAD_ARGUMENT;
  Checkpoint &ck = e->checkpoints[id];
  if (ck.busy) {
    e->error = "checkpoint " + std::to_string(id) + " is busy";
    return ENGINE_BUSY;
  }
  try {
    e->set_up(e->take_set_up(slot));  // drained: the engine thread is idle
    e->model->save_slot(slot, ck.data);
  } catch (const std::exception &ex) {
    e->error = ex.what();
    return ENGINE_ERROR;
  }
  ck.tokens.assign(sl.tokens.begin(), sl.tokens.begin() + sl.fed);
  ck.images = images_before(sl.images, sl.fed);
  ck.full = true;
  e->stats.checkpoints_taken++;
  return ENGINE_OK;
}

engine_status engine_restore(engine_ctx *e, uint32_t slot, uint32_t id) {
  if (!e) return ENGINE_BAD_ARGUMENT;
  std::unique_lock<std::mutex> lk(e->mu);
  if (slot >= e->slots.size() || id >= e->checkpoints.size()) return ENGINE_BAD_ARGUMENT;
  if (e->sleeping()) return ENGINE_ERROR;
  e->drain(lk);
  if (e->sleeping()) return ENGINE_ERROR;
  Slot &sl = e->slots[slot];
  Checkpoint &ck = e->checkpoints[id];
  if (ck.busy) {
    e->error = "checkpoint " + std::to_string(id) + " is busy";
    return ENGINE_BUSY;
  }
  if (!sl.used || !ck.full || sl.fed != 0) return ENGINE_BAD_ARGUMENT;
  // The checkpoint's tokens must start the slot's prompt, and leave at least one to read (its last row's logits are
  // not kept).
  if (ck.tokens.size() >= sl.prompt.size() || !std::equal(ck.tokens.begin(), ck.tokens.end(), sl.prompt.begin()))
    return ENGINE_BAD_ARGUMENT;
  if (images_before(sl.images, (uint32_t)ck.tokens.size()) != ck.images) return ENGINE_BAD_ARGUMENT;
  try {
    e->set_up(e->take_set_up(slot));  // drained: the engine thread is idle
    e->model->load_slot(slot, ck.data);
  } catch (const std::exception &ex) {
    e->error = ex.what();
    return ENGINE_ERROR;
  }
  // A target checkpoint carries no draft KV. The first confirmed run starts at its actual suffix.
  sl.prime_draft = true;
  sl.tokens = ck.tokens;
  sl.fed = (uint32_t)ck.tokens.size();
  e->stats.restores++;
  return ENGINE_OK;
}

engine_status engine_drop(engine_ctx *e, uint32_t id) {
  if (!e) return ENGINE_BAD_ARGUMENT;
  std::lock_guard<std::mutex> lk(e->mu);
  if (id >= e->checkpoints.size()) return ENGINE_BAD_ARGUMENT;
  if (e->checkpoints[id].busy) {
    e->error = "checkpoint " + std::to_string(id) + " is busy";
    return ENGINE_BUSY;
  }
  e->checkpoints[id].full = false;
  e->checkpoints[id].tokens.clear();
  e->checkpoints[id].images.clear();
  return ENGINE_OK;
}

namespace {

// The disk tier's files (include/engine_api.h). A page file: PageFileHead, the n pages' classes (one byte each), then
// the pages in groups of `group`, each group as Model::read_pages lays it out. A checkpoint file: CheckpointFileHead,
// the tokens, then the fixed state.
constexpr uint64_t kPageMagic = 0x3247504b4e455643ull;        // "CVENKPG2"
constexpr uint64_t kCheckpointMagic = 0x3254504b4e455643ull;  // "CVENKPT2"
constexpr uint64_t kGroupBytes = 32ull << 20;                 // a group's bytes at most: the bounce buffer

struct PageFileHead {
  uint64_t magic;
  uint32_t abi, cards;
  uint64_t page_bytes;
  uint32_t max_ctx, n, group, classes;
  uint64_t layout;
};
static_assert(sizeof(PageFileHead) == 48);

struct CheckpointFileHead {
  uint64_t magic;
  uint32_t abi, cards;
  uint64_t state_bytes;
  uint32_t max_ctx, ntokens;
  uint64_t layout;
};
static_assert(sizeof(CheckpointFileHead) == 40);

// A file written or read whole, out of the page cache: the tier's files are read once, long after they are
// written, and the host's memory is the experts' and the KV's.
class File {
 public:
  File(const std::string &path, bool write) : path_(path), write_(write) {
    fd_ = write ? ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644)
                : ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd_ < 0) throw std::runtime_error(path + ": " + std::strerror(errno));
#ifdef POSIX_FADV_SEQUENTIAL
    if (!write) ::posix_fadvise(fd_, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
  }
  File(const File &) = delete;
  File &operator=(const File &) = delete;
  ~File() {
    if (fd_ < 0) return;
    ::close(fd_);
    if (write_ && !done_) ::unlink(path_.c_str());
  }
  void put(const void *p, uint64_t n) {
    for (auto *b = static_cast<const uint8_t *>(p); n;) {
      const ssize_t k = ::write(fd_, b, n);
      if (k < 0 && errno == EINTR) continue;
      if (k <= 0) throw std::runtime_error(path_ + ": " + (k < 0 ? std::strerror(errno) : "short write"));
      b += k, n -= (uint64_t)k;
    }
  }
  void get(void *p, uint64_t n) {
    for (auto *b = static_cast<uint8_t *>(p); n;) {
      const ssize_t k = ::read(fd_, b, n);
      if (k < 0 && errno == EINTR) continue;
      if (k <= 0) throw std::runtime_error(path_ + ": " + (k < 0 ? std::strerror(errno) : "the file is short"));
      b += k, n -= (uint64_t)k;
    }
  }
  // Starts asynchronous writeback on writes (DiskTier batches fdatasync across the checkpoint's files) and drops
  // read pages from the page cache.
  void finish() {
#if defined(__linux__) && defined(SYNC_FILE_RANGE_WRITE)
    if (write_) (void)::sync_file_range(fd_, 0, 0, SYNC_FILE_RANGE_WRITE);
#endif
#ifdef POSIX_FADV_DONTNEED
    if (!write_) ::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
#endif
    done_ = true;
  }

 private:
  std::string path_;
  bool write_;
  bool done_ = false;
  int fd_ = -1;
};

}  // namespace

engine_status engine_save_pages(engine_ctx *e, const uint32_t *pages, uint32_t n, const char *path) {
  if (!e || !path || (n && !pages)) return ENGINE_BAD_ARGUMENT;
  std::unique_lock<std::mutex> lk(e->mu);
  if (e->sleeping()) return ENGINE_ERROR;
  const uint32_t P = e->model->kv_pages(), classes = e->info.page_classes;
  for (uint32_t i = 0; i < n; i++)
    if (pages[i] >= P) return ENGINE_BAD_ARGUMENT;
  e->drain(lk);
  if (e->sleeping()) return ENGINE_ERROR;
  try {
    const uint64_t pb = e->model->kv_page_bytes();
    const uint32_t group = (uint32_t)std::max<uint64_t>(1, kGroupBytes / pb);
    uint8_t *buf = e->bounce_for(std::min<uint64_t>(group, std::max<uint32_t>(n, 1)) * pb);
    File f(path, true);
    const PageFileHead head{kPageMagic, ENGINE_API_VERSION, e->info.cards, pb, e->info.max_ctx, n, group, classes,
                            e->info.checkpoint_layout};
    f.put(&head, sizeof head);
    std::vector<uint8_t> cls(n);
    for (uint32_t i = 0; i < n; i++) cls[i] = (uint8_t)(pages[i] % classes);
    f.put(cls.data(), n);
    for (uint32_t i = 0; i < n; i += group) {
      const uint32_t g = std::min(group, n - i);
      e->model->read_pages(pages + i, g, buf);
      f.put(buf, g * pb);
    }
    f.finish();
  } catch (const std::exception &ex) {
    e->error = ex.what();
    return ENGINE_ERROR;
  }
  return ENGINE_OK;
}

engine_status engine_load_pages(engine_ctx *e, const uint32_t *pages, uint32_t n, const char *path) {
  if (!e || !path || (n && !pages)) return ENGINE_BAD_ARGUMENT;
  std::unique_lock<std::mutex> lk(e->mu);
  if (e->sleeping()) return ENGINE_ERROR;
  const uint32_t P = e->model->kv_pages(), classes = e->info.page_classes;
  uint32_t top = 0;
  for (uint32_t i = 0; i < n; i++) {
    if (pages[i] >= P) return ENGINE_BAD_ARGUMENT;
    top = std::max(top, pages[i] + 1);
  }
  e->drain(lk);
  if (e->sleeping()) return ENGINE_ERROR;
  try {
    const uint64_t pb = e->model->kv_page_bytes();
    File f(path, false);
    PageFileHead head{};
    f.get(&head, sizeof head);
    if (head.magic != kPageMagic || head.abi != ENGINE_API_VERSION || head.cards != e->info.cards ||
        head.classes != classes || head.layout != e->info.checkpoint_layout || head.page_bytes != pb ||
        head.max_ctx != e->info.max_ctx || head.n != n || head.group == 0 ||
        head.group > std::max<uint64_t>(1, kGroupBytes / pb)) {
      e->error = std::string(path) + ": a page file of another layout, context or count";
      return ENGINE_BAD_ARGUMENT;
    }
    std::vector<uint8_t> cls(n);
    f.get(cls.data(), n);
    for (uint32_t i = 0; i < n; i++)
      if (cls[i] != pages[i] % classes) {
        e->error = std::string(path) + ": page " + std::to_string(i) + " was saved from another page class";
        return ENGINE_BAD_ARGUMENT;
      }
    if (top) e->model->kv_back(top);
    uint8_t *buf = e->bounce_for(std::min<uint64_t>(head.group, std::max<uint32_t>(n, 1)) * pb);
    for (uint32_t i = 0; i < n; i += head.group) {
      const uint32_t g = std::min(head.group, n - i);
      f.get(buf, g * pb);
      e->model->write_pages(pages + i, g, buf);
    }
    f.finish();
  } catch (const std::exception &ex) {
    e->error = ex.what();
    return ENGINE_ERROR;
  }
  return ENGINE_OK;
}

engine_status engine_save_checkpoint(engine_ctx *e, uint32_t id, const char *path) {
  if (!e || !path) return ENGINE_BAD_ARGUMENT;
  std::unique_lock<std::mutex> lk(e->mu);
  if (id >= e->checkpoints.size()) return ENGINE_BAD_ARGUMENT;
  if (e->sleeping()) return ENGINE_ERROR;
  Checkpoint &ck = e->checkpoints[id];
  if (ck.busy) {
    e->error = "checkpoint " + std::to_string(id) + " is busy";
    return ENGINE_BUSY;
  }
  if (!ck.full || !ck.images.empty()) {
    e->error = "checkpoint " + std::to_string(id) + (ck.full ? " holds images" : " is empty");
    return ENGINE_BAD_ARGUMENT;
  }
  // busy protects ck from drop, checkpoint, restore and sleep while the write runs unlocked.
  ck.busy = true;
  const std::vector<int32_t> tokens = ck.tokens;
  const uint8_t *data = ck.data;
  const uint64_t bytes = ck.bytes;
  const CheckpointFileHead head{kCheckpointMagic, ENGINE_API_VERSION, e->info.cards, bytes,
                                e->info.max_ctx, (uint32_t)tokens.size(), e->info.checkpoint_layout};
  lk.unlock();
  std::string error;
  try {
    File f(path, true);
    f.put(&head, sizeof head);
    f.put(tokens.data(), tokens.size() * sizeof(int32_t));
    f.put(data, bytes);
    f.finish();
  } catch (const std::exception &ex) {
    error = ex.what();
  }
  lk.lock();
  e->checkpoints[id].busy = false;
  if (error.empty()) return ENGINE_OK;
  e->error = error;
  return ENGINE_ERROR;
}

engine_status engine_load_checkpoint(engine_ctx *e, uint32_t id, const char *path, uint32_t ntokens) {
  if (!e || !path || ntokens == 0) return ENGINE_BAD_ARGUMENT;
  std::unique_lock<std::mutex> lk(e->mu);
  if (id >= e->checkpoints.size()) return ENGINE_BAD_ARGUMENT;
  if (e->sleeping()) return ENGINE_ERROR;
  Checkpoint &ck = e->checkpoints[id];
  if (ck.busy) {
    e->error = "checkpoint " + std::to_string(id) + " is busy";
    return ENGINE_BUSY;
  }
  ck.busy = true;
  ck.full = false;  // until the whole state is in
  ck.tokens.clear();
  ck.images.clear();
  uint8_t *data = ck.data;
  const uint64_t bytes = ck.bytes;
  const uint32_t cards = e->info.cards, max_ctx = e->info.max_ctx;
  const uint64_t layout = e->info.checkpoint_layout;
  lk.unlock();  // as engine_save_checkpoint
  engine_status status = ENGINE_OK;
  std::string error;
  std::vector<int32_t> tokens;
  try {
    File f(path, false);
    CheckpointFileHead head{};
    f.get(&head, sizeof head);
    if (head.magic != kCheckpointMagic || head.abi != ENGINE_API_VERSION || head.cards != cards || head.layout != layout ||
        head.state_bytes != bytes || head.max_ctx != max_ctx || head.ntokens != ntokens || ntokens > max_ctx) {
      error = std::string(path) + ": a checkpoint file of another layout, context or count";
      status = ENGINE_BAD_ARGUMENT;
    } else {
      tokens.assign(head.ntokens, 0);
      f.get(tokens.data(), (uint64_t)head.ntokens * sizeof(int32_t));
      f.get(data, bytes);
      f.finish();
    }
  } catch (const std::exception &ex) {
    error = ex.what();
    status = ENGINE_ERROR;
  }
  lk.lock();
  Checkpoint &done = e->checkpoints[id];
  done.busy = false;
  if (status != ENGINE_OK) {
    e->error = error;
    return status;
  }
  done.tokens = std::move(tokens);
  done.full = true;
  return ENGINE_OK;
}

engine_status engine_read_timing(engine_ctx *e, engine_timing *buf, uint32_t cap, uint32_t *n) {
  if (!e || (!buf && cap) || !n) return ENGINE_BAD_ARGUMENT;
  std::lock_guard<std::mutex> lk(e->mu);
  uint32_t k = 0;
  while (k < cap && !e->timing.empty()) {
    buf[k++] = e->timing.front();
    e->timing.pop_front();
  }
  *n = k;
  return ENGINE_OK;
}

engine_status engine_read_stats(engine_ctx *e, engine_stats *out) {
  if (!e || !out) return ENGINE_BAD_ARGUMENT;
  std::lock_guard<std::mutex> lk(e->mu);
  *out = e->stats;
  out->up_ns = now_ns() - e->t_open;
  return ENGINE_OK;
}

engine_status engine_read_profile(engine_ctx *e, engine_profile_stats *out) {
  if (!e || !out) return ENGINE_BAD_ARGUMENT;
  *out = engine_profile_stats{};
  out->enabled = e->prof_on ? 1 : 0;
  if (!e->prof_on) return ENGINE_OK;
  const prof::Stats s = prof::stats();
  const prof::Config &c = prof::config();
  out->spans = s.spans;
  out->dropped = s.dropped;
  out->bytes = s.bytes;
  out->files = s.files;
  out->level = static_cast<uint32_t>(c.level);
  out->gpu = static_cast<uint32_t>(c.gpu);
  out->stacks = c.stacks ? 1 : 0;
  return ENGINE_OK;
}

engine_status engine_read_slot_stats(engine_ctx *e, uint32_t slot, engine_slot_stats *out) {
  if (!e || !out) return ENGINE_BAD_ARGUMENT;
  std::lock_guard<std::mutex> lk(e->mu);
  if (slot >= e->slots.size() || !e->slots[slot].used) return ENGINE_BAD_ARGUMENT;
  *out = e->slots[slot].stats;
  return ENGINE_OK;
}

engine_status engine_sleep(engine_ctx *e) {
  if (!e) return ENGINE_BAD_ARGUMENT;
  std::unique_lock<std::mutex> lk(e->mu);
  auto busy = [&]() -> bool {
    for (uint32_t s = 0; s < e->slots.size(); s++)
      if (e->slots[s].used) {
        e->error = "slot " + std::to_string(s) + " is admitted";
        return true;
      }
    for (uint32_t i = 0; i < e->checkpoints.size(); i++)
      if (e->checkpoints[i].busy) {
        e->error = "checkpoint " + std::to_string(i) + " is busy";
        return true;
      }
    return false;
  };
  if (e->asleep) return ENGINE_OK;
  if (busy()) return ENGINE_BUSY;
  e->drain(lk);
  if (e->asleep) return ENGINE_OK;
  if (busy()) return ENGINE_BUSY;
  try {
    e->model->sleep();
    e->unpin_checkpoints();
  } catch (const std::exception &ex) {
    e->error = ex.what();
    return ENGINE_ERROR;
  }
  e->asleep = true;
  for (uint32_t c = 0; c < ENGINE_MAX_CARDS; c++) e->info.device_bytes[c] = 0;
  return ENGINE_OK;
}

engine_status engine_wake(engine_ctx *e, engine_info *info) {
  if (!e) return ENGINE_BAD_ARGUMENT;
  std::lock_guard<std::mutex> lk(e->mu);
  if (e->asleep) {
    try {
      e->pin_checkpoints();
      e->model->wake();
    } catch (const std::exception &ex) {
      e->error = ex.what();
      e->unpin_checkpoints();
      return ENGINE_ERROR;
    }
    e->asleep = false;
    // The model woke with its own table (each slot its own run of pages); Python maps every slot afresh.
    for (auto &row : e->table) std::fill(row.begin(), row.end(), 0u);
    std::fill(e->mapped.begin(), e->mapped.end(), 0u);
    std::fill(e->queued_mapped.begin(), e->queued_mapped.end(), 0u);
    const auto &li = e->model->info();
    e->info.experts_per_layer = li.experts_per_layer;
    for (uint32_t c = 0; c < ENGINE_MAX_CARDS; c++) {
      e->info.device_bytes[c] = li.device_bytes[c];
      e->info.expert_budget[c] = li.expert_budget[c];
    }
    e->info.fetch_rows = e->model->fetch_rows();
    e->info.decode_weight = e->model->decode_weight();
    e->info.load_seconds = li.seconds;
  }
  if (info) *info = e->info;
  return ENGINE_OK;
}

// A copy of the error, taken under mu, as the engine thread sets it when a plan fails.
const char *engine_last_error(const engine_ctx *e) {
  if (!e) return open_error.c_str();
  thread_local std::string copy;
  std::lock_guard<std::mutex> lk(const_cast<engine_ctx *>(e)->mu);
  copy = e->error;
  return copy.c_str();
}

void engine_close(engine_ctx *e) {
  if (!e) return;
  {
    std::lock_guard<std::mutex> lk(e->mu);
    e->stop = true;
  }
  e->cv.notify_all();
  if (e->thread.joinable()) e->thread.join();
  const bool prof_on = e->prof_on;
  delete e;
  if (prof_on) prof::stop();
}

int engine_queue_stuck(void) { return engine::ze::queue_stuck() ? 1 : 0; }

engine_status engine_cards(engine_card *cards, uint32_t cap, uint32_t *n) {
  if (!n) return ENGINE_BAD_ARGUMENT;
  try {
    engine::ze::Runtime rt(1);
    const auto &found = rt.cards();
    *n = (uint32_t)found.size();
    for (uint32_t i = 0; cards && i < cap && i < found.size(); i++) {
      const auto &c = found[i];
      engine_card &o = cards[i];
      o = engine_card{};
      std::snprintf(o.name, sizeof o.name, "%s", c.name.c_str());
      std::snprintf(o.pci, sizeof o.pci, "%s", c.pci.c_str());
      o.memory = c.memory;
      o.device_id = c.device_id;
      o.ip_version = c.ip_version;
      o.xe_cores = c.xe_cores;
      o.pcie_gen = c.pcie_gen;
      o.pcie_width = c.pcie_width;
      o.pcie_bytes_per_s = c.pcie_bytes_per_s;
    }
    return ENGINE_OK;
  } catch (const std::exception &ex) {
    open_error = ex.what();
    return ENGINE_ERROR;
  }
}

uint32_t engine_abi_layout(engine_abi_row *table, uint32_t cap) {
#define ROW(s, f) {#s "." #f, (uint32_t)offsetof(s, f), (uint32_t)sizeof(((s *)nullptr)->f)}
#define SIZE(s) {#s, 0, (uint32_t)sizeof(s)}
  static const engine_abi_row rows[] = {
      ROW(engine_config, model_path), ROW(engine_config, slots), ROW(engine_config, max_ctx),
      ROW(engine_config, max_cards), ROW(engine_config, experts_per_layer), ROW(engine_config, cpu_threads),
      ROW(engine_config, flags), ROW(engine_config, reserve_bytes), ROW(engine_config, prompt_chunk),
      ROW(engine_config, checkpoints), ROW(engine_config, routing_profile), ROW(engine_config, mtp_dir),
      ROW(engine_config, draft_max), ROW(engine_config, draft_min_p), ROW(engine_config, vision_path),
      ROW(engine_config, kv_pages), ROW(engine_config, kv_resident_cells), ROW(engine_config, ngram_huge_bytes),
      SIZE(engine_config),
      ROW(engine_profile_stats, spans), ROW(engine_profile_stats, dropped), ROW(engine_profile_stats, bytes),
      ROW(engine_profile_stats, files), ROW(engine_profile_stats, enabled), ROW(engine_profile_stats, level),
      ROW(engine_profile_stats, gpu), ROW(engine_profile_stats, stacks), SIZE(engine_profile_stats),
      ROW(engine_info, api_version), ROW(engine_info, cards), ROW(engine_info, slots), ROW(engine_info, max_ctx),
      ROW(engine_info, experts_per_layer), ROW(engine_info, vocab), ROW(engine_info, device_bytes),
      ROW(engine_info, arena_bytes), ROW(engine_info, load_seconds), ROW(engine_info, prompt_chunk),
      ROW(engine_info, checkpoints), ROW(engine_info, max_step_rows), ROW(engine_info, drafting),
      ROW(engine_info, image_tokens_max), ROW(engine_info, kv_pages), ROW(engine_info, pages_per_slot),
      ROW(engine_info, host_read_bytes_per_s), ROW(engine_info, loader_threads), ROW(engine_info, ngram_in_ram),
      ROW(engine_info, loader_bytes_per_s), ROW(engine_info, ngram_read_us), ROW(engine_info, copy_bytes_per_s),
      ROW(engine_info, expert_budget), ROW(engine_info, fetch_rows), ROW(engine_info, decode_weight),
      ROW(engine_info, ngram_cache_rows), ROW(engine_info, ngram_huge_bytes), ROW(engine_info, page_classes),
      ROW(engine_info, checkpoint_layout),
      SIZE(engine_info),
      ROW(engine_settings, temperature), ROW(engine_settings, top_k), ROW(engine_settings, top_p),
      ROW(engine_settings, max_tokens), ROW(engine_settings, seed), ROW(engine_settings, n_stop),
      ROW(engine_settings, stop), ROW(engine_settings, min_p), ROW(engine_settings, penalty_last_n),
      ROW(engine_settings, penalty_repeat), ROW(engine_settings, penalty_freq), ROW(engine_settings, penalty_present),
      SIZE(engine_settings),
      ROW(engine_page_change, slot), ROW(engine_page_change, logical), ROW(engine_page_change, page),
      ROW(engine_page_change, source), ROW(engine_page_change, cells), SIZE(engine_page_change),
      ROW(engine_prompt_piece, slot), ROW(engine_prompt_piece, tokens), SIZE(engine_prompt_piece),
      ROW(engine_step_plan, nslots), ROW(engine_step_plan, slots), ROW(engine_step_plan, npieces),
      ROW(engine_step_plan, pieces), ROW(engine_step_plan, npages), ROW(engine_step_plan, pages),
      ROW(engine_step_plan, kv_free), ROW(engine_step_plan, window_rows), SIZE(engine_step_plan),
      ROW(engine_event, kind), ROW(engine_event, slot), ROW(engine_event, token), ROW(engine_event, value),
      SIZE(engine_event),
      ROW(engine_timing, kind), ROW(engine_timing, plan), ROW(engine_timing, rows), ROW(engine_timing, misses),
      ROW(engine_timing, start_ns), ROW(engine_timing, end_ns), SIZE(engine_timing),
      ROW(engine_image, first), ROW(engine_image, grid_h), ROW(engine_image, grid_w), ROW(engine_image, frames),
      ROW(engine_image, pixels), SIZE(engine_image),
      ROW(engine_stats, up_ns), ROW(engine_stats, plans), ROW(engine_stats, busy_ns), ROW(engine_stats, prompt_chunks),
      ROW(engine_stats, prompt_rows), ROW(engine_stats, prompt_ns), ROW(engine_stats, window_pieces),
      ROW(engine_stats, window_rows), ROW(engine_stats, window_ns), ROW(engine_stats, steps), ROW(engine_stats, step_rows),
      ROW(engine_stats, step_ns), ROW(engine_stats, step_misses), ROW(engine_stats, step_layers_missed),
      ROW(engine_stats, undrafted_steps), ROW(engine_stats, rounds), ROW(engine_stats, round_rows),
      ROW(engine_stats, round_ns), ROW(engine_stats, round_misses), ROW(engine_stats, round_layers_missed),
      ROW(engine_stats, layer_runs), ROW(engine_stats, layer_drafts), ROW(engine_stats, layer_accepted),
      ROW(engine_stats, layer_ns), ROW(engine_stats, lookup_runs), ROW(engine_stats, lookup_drafts),
      ROW(engine_stats, lookup_accepted), ROW(engine_stats, lookup_ns), ROW(engine_stats, swap_rounds),
      ROW(engine_stats, swaps), ROW(engine_stats, swap_ns), ROW(engine_stats, stalls),
      ROW(engine_stats, checkpoints_taken), ROW(engine_stats, restores), ROW(engine_stats, ngram_rows),
      ROW(engine_stats, ngram_hits), ROW(engine_stats, ngram_reads), ROW(engine_stats, experts_cached),
      ROW(engine_stats, experts_floor), ROW(engine_stats, idle_rounds), ROW(engine_stats, reading_steps),
      ROW(engine_stats, reading_rounds), ROW(engine_stats, draft_passes), ROW(engine_stats, draft_ns),
      ROW(engine_stats, layer_drafts_1),
      ROW(engine_stats, layer_drafts_2), ROW(engine_stats, layer_drafts_3), ROW(engine_stats, layer_drafts_4),
      ROW(engine_stats, layer_drafts_5), ROW(engine_stats, layer_drafts_6), ROW(engine_stats, layer_drafts_7),
      ROW(engine_stats, layer_accepted_1), ROW(engine_stats, layer_accepted_2), ROW(engine_stats, layer_accepted_3),
      ROW(engine_stats, layer_accepted_4), ROW(engine_stats, layer_accepted_5), ROW(engine_stats, layer_accepted_6),
      ROW(engine_stats, layer_accepted_7), ROW(engine_stats, layer_stop_max), ROW(engine_stats, layer_stop_share),
      ROW(engine_stats, layer_stop_p), ROW(engine_stats, layer_stop_choice), SIZE(engine_stats),
      ROW(engine_slot_stats, steps), ROW(engine_slot_stats, rounds), ROW(engine_slot_stats, drafts),
      ROW(engine_slot_stats, accepted), ROW(engine_slot_stats, lookup_rounds), ROW(engine_slot_stats, lookup_drafts),
      ROW(engine_slot_stats, lookup_accepted), SIZE(engine_slot_stats),
      ROW(engine_card, name), ROW(engine_card, pci), ROW(engine_card, memory), ROW(engine_card, device_id),
      ROW(engine_card, ip_version), ROW(engine_card, xe_cores), ROW(engine_card, pcie_gen),
      ROW(engine_card, pcie_width), ROW(engine_card, reserved), ROW(engine_card, pcie_bytes_per_s), SIZE(engine_card),
      ROW(engine_abi_row, name), ROW(engine_abi_row, offset), ROW(engine_abi_row, size), SIZE(engine_abi_row),
  };
#undef ROW
#undef SIZE
  uint32_t n = sizeof rows / sizeof rows[0];
  if (table)
    for (uint32_t i = 0; i < n && i < cap; i++) table[i] = rows[i];
  return n;
}

}  // extern "C"
