// Host model for tests that submit plans to the native engine. Work calls record their thread and detect overlap.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "api/model.h"

namespace test {

using namespace engine;

struct Call {
  std::string what;
  uint32_t slot;
  std::thread::id thread;
};

// Every call that does work notes itself and holds the model for a while, so a call from another thread overlaps it.
class FakeModel : public Model {
 public:
  explicit FakeModel(const Options &o, uint32_t cards = 1) : opt_(o) {
    info_.cards = cards;
    info_.vocab = 16;
    for (uint32_t c = 0; c < std::min(cards, kMaxCards); c++) {
      info_.device_bytes[c] = (uint64_t)(c + 1) * 1024;
      info_.expert_budget[c] = (uint64_t)(c + 1) * 2048;
      info_.copy_bytes_per_s[c] = (double)(c + 1) * 1e9;
    }
  }

  std::vector<Call> calls() {
    std::lock_guard<std::mutex> lk(mu_);
    return calls_;
  }
  void clear() {
    std::lock_guard<std::mutex> lk(mu_);
    calls_.clear();
  }
  std::atomic<bool> overlap{false};
  std::atomic<bool> fail_reset{false};

  void reset_slot(uint32_t slot) override {
    In in(*this, "reset", slot, 200);
    if (fail_reset) throw std::runtime_error("reset failed");
  }
  void set_images(uint32_t slot, const Image *, uint32_t) override { In in(*this, "images", slot); }
  uint32_t image_tokens_max() const override { return 0; }
  ImageShape image_shape() const override { return {}; }

  std::vector<std::vector<Candidate>> step(const StepIn *rows, uint32_t n, bool, StepInput) override {
    In in(*this, "step", rows[0].slot, 300);
    return std::vector<std::vector<Candidate>>(n, std::vector<Candidate>{Candidate{7, 1.0f}});
  }
  void commit(uint32_t, uint32_t, uint32_t) override { In in(*this, "commit", 0); }
  void commit_runs(const CommitRun *, uint32_t) override { In in(*this, "commit", 0); }

  std::vector<std::vector<Candidate>> prompt_runs(const PromptRun *, uint32_t, const int32_t *, uint32_t) override {
    throw std::logic_error("no prompt path");
  }
  uint32_t prompt_chunk() const override { return 0; }  // a prompt is read a token a step
  uint32_t fetch_rows() const override { return 0; }
  uint32_t decode_weight() const override { return 0; }

  uint64_t slot_state_bytes() override { return state_bytes; }
  void save_slot(uint32_t slot, uint8_t *dst) override {
    In in(*this, "save", slot);
    std::memset(dst, (int)(slot + 1), state_bytes);
  }
  void load_slot(uint32_t slot, const uint8_t *) override { In in(*this, "load", slot); }
  void *alloc_pinned(size_t bytes) override { return new uint8_t[bytes](); }
  void free_pinned(void *p) override { delete[] static_cast<uint8_t *>(p); }

  void sleep() override { In in(*this, "sleep", 0); }
  void wake() override { In in(*this, "wake", 0); }

  uint64_t checkpoint_layout() const override { return layout; }
  uint32_t page_classes() const override { return std::min(2u, info_.cards); }
  uint32_t kv_pages() const override { return opt_.slots * pages_per_slot(); }
  uint32_t pages_per_slot() const override { return opt_.max_ctx / KV_PAGE_CELLS; }
  void set_pages(uint32_t slot, uint32_t, const uint32_t *, uint32_t) override { In in(*this, "pages", slot); }
  void copy_cells(uint32_t, uint32_t, uint32_t) override { In in(*this, "cells", 0); }
  void kv_need(uint32_t, uint32_t) override { In in(*this, "kv", 0); }
  void kv_ahead() override { In in(*this, "kv", 0); }
  void kvs_drop(uint32_t slot, uint32_t) override { In in(*this, "kv", slot); }
  void kv_back(uint32_t pages) override {
    In in(*this, "kv", 0);
    backed = std::max(backed, pages);
  }
  uint64_t kv_page_bytes() const override { return 8; }
  void read_pages(const uint32_t *pages, uint32_t n, uint8_t *dst) override {
    In in(*this, "read pages", 0);
    for (uint32_t i = 0; i < n; i++) {
      auto it = page_data.find(pages[i]);
      if (it != page_data.end())
        std::memcpy(dst + (size_t)i * 8, it->second.data(), 8);
      else
        std::memset(dst + (size_t)i * 8, (int)(pages[i] + 1), 8);
    }
  }
  void write_pages(const uint32_t *pages, uint32_t n, const uint8_t *src) override {
    In in(*this, "write pages", 0);
    for (uint32_t i = 0; i < n; i++) {
      auto &buf = page_data[pages[i]];
      buf.assign(src + (size_t)i * 8, src + (size_t)(i + 1) * 8);
    }
  }

  uint64_t layout = 0;
  uint64_t state_bytes = 16;
  uint32_t backed = 0;
  std::map<uint32_t, std::vector<uint8_t>> page_data;

  void note_prompt_routing(bool) override {}
  uint32_t swap_round(uint32_t, bool) override { return 0; }
  bool swaps_ready() const override { return true; }
  bool swaps_settled() const override { return true; }

  const LoadInfo &info() const override { return info_; }
  const StepStats &last_stats() const override { return stats_; }
  uint32_t experts_cached() const override { return 0; }
  uint32_t experts_floor() const override { return 0; }
  NgramStats ngram_stats() const override { return {}; }

 private:
  struct In {
    FakeModel &m;
    In(FakeModel &model, const char *what, uint32_t slot, int hold_us = 50) : m(model) {
      if (m.inside_.fetch_add(1) != 0) m.overlap = true;
      {
        std::lock_guard<std::mutex> lk(m.mu_);
        m.calls_.push_back({what, slot, std::this_thread::get_id()});
      }
      std::this_thread::sleep_for(std::chrono::microseconds(hold_us));
    }
    ~In() { m.inside_.fetch_sub(1); }
  };

  Options opt_;
  LoadInfo info_;
  StepStats stats_;
  std::atomic<int> inside_{0};
  std::mutex mu_;
  std::vector<Call> calls_;
};

}  // namespace test
