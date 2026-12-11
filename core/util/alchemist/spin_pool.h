// A pool whose workers wait for their next run in a short spin before they sleep, so that short runs cost no wake and
// no allocation. A run returns once every worker has been through it: a worker the kernel holds off a core delays
// that run, which is what keeps fn out of its hands after the caller's frame ends.
#pragma once

#include <immintrin.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <pthread.h>
#include <sched.h>
#include <thread>
#include <vector>

namespace engine::alchemist {

class SpinPool {
 public:
  // cpus: the CPUs the caller may pin to, worker i taking cpus[i + 1], as the pool it replaces does; a worker past
  // the list, or a CPU of -1, runs unpinned. Run must not be called by two threads at once, nor while the pool is
  // being destroyed.
  SpinPool(unsigned workers, const std::vector<int> &cpus);
  ~SpinPool();
  SpinPool(const SpinPool &) = delete;
  SpinPool &operator=(const SpinPool &) = delete;

  // Calls f(i) for every i in [0, n), spread over the workers and the caller; returns when all are done. The first
  // exception a call throws stops the calls that thread would make and is rethrown here, once no thread is still
  // inside f.
  void run(uint64_t n, const std::function<void(uint64_t)> &f);
  unsigned size() const { return nthreads_ + 1; }
  // How many times run has been called. For the thread that calls run, between runs.
  uint64_t runs_started() const { return generation_.load(std::memory_order_relaxed); }

 private:
  void work(int cpu);
  void take();

  // How long a worker waits in the spin for its next run before it sleeps; past that the pool costs what the one it
  // replaces does (experiments/alchemist/spin-pool/README.md).
  static constexpr int kSpinUs = 500;
  // Workers check the clock once every kClockMask + 1 pauses, not every one.
  static constexpr uint32_t kClockMask = 1023;

  std::vector<std::thread> threads_;
  uint32_t nthreads_ = 0;

  // The run's work: fn and n belong to the caller and are written before generation rises, so a worker that sees the
  // new generation reads them after it. Only the caller writes them, and only once no worker is inside take().
  const std::function<void(uint64_t)> *fn_ = nullptr;
  uint64_t n_ = 0;

  // generation rises once per run; next hands out the run's indices; remaining counts the threads still to finish it,
  // the caller included, so a run returns only when no thread can still read fn or n; sleepers counts the workers in
  // the sleep path, and a run notifies the condition only when it is above 0.
  alignas(64) std::atomic<uint64_t> generation_{0};
  alignas(64) std::atomic<uint64_t> next_{0};
  alignas(64) std::atomic<uint32_t> remaining_{0};
  alignas(64) std::atomic<uint32_t> sleepers_{0};
  alignas(64) std::atomic<bool> stop_{false};

  std::mutex mu_;
  std::condition_variable work_cv_;
  // The first exception a run threw, held apart from the run's own state.
  std::mutex error_mu_;
  std::exception_ptr error_;
};

// The pool the engine's hot pool becomes, or null: `on` is the fork's switch (pref.h), and a machine with no core of
// its own to give the last worker keeps the pool that sleeps, since an unpinned worker that spins cannot be sure it is
// not taking a core from a worker that has work.
inline std::unique_ptr<SpinPool> spin_pool(unsigned workers, const std::vector<int> &cpus, bool on) {
  if (!on || cpus.size() <= workers) return nullptr;
  return std::make_unique<SpinPool>(workers, cpus);
}

inline SpinPool::SpinPool(unsigned workers, const std::vector<int> &cpus) : nthreads_(workers) {
  // Worker i on cpus[i + 1], the calling thread keeping cpus[0]; every worker unpinned when the list is too short, as
  // the pool this replaces pins them.
  const bool pinned = cpus.size() > workers;
  threads_.reserve(workers);
  for (unsigned i = 0; i < workers; i++)
    threads_.emplace_back([this, cpu = pinned ? cpus[i + 1] : -1] { work(cpu); });
}

inline SpinPool::~SpinPool() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    stop_.store(true, std::memory_order_relaxed);
  }
  work_cv_.notify_all();
  for (auto &t : threads_) t.join();
}

inline void SpinPool::work(int cpu) {
  if (cpu >= 0) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof set, &set);
  }
  uint64_t seen = 0;
  for (;;) {
    if (stop_.load(std::memory_order_relaxed)) return;
    uint64_t gen = generation_.load(std::memory_order_acquire);
    if (gen == seen) {
      const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(kSpinUs);
      uint32_t spins = 0;
      do {
        _mm_pause();
        if ((++spins & kClockMask) == 0 && std::chrono::steady_clock::now() >= until) break;
        gen = generation_.load(std::memory_order_acquire);
      } while (gen == seen);
    }
    if (gen == seen) {
      // Sleeps, and tells the caller through sleepers that a run must notify. The counter is raised under the lock
      // and the generation is read here with seq_cst, so either this worker sees the run that passed, or the run
      // sees this worker.
      std::unique_lock<std::mutex> lk(mu_);
      sleepers_.fetch_add(1, std::memory_order_seq_cst);
      work_cv_.wait(lk, [&] {
        return stop_.load(std::memory_order_relaxed) || generation_.load(std::memory_order_seq_cst) != seen;
      });
      sleepers_.fetch_sub(1, std::memory_order_relaxed);
      lk.unlock();
      if (stop_.load(std::memory_order_relaxed)) return;
      gen = generation_.load(std::memory_order_seq_cst);
      if (gen == seen) continue;
    }
    seen = gen;
    take();
    remaining_.fetch_sub(1, std::memory_order_acq_rel);
  }
}

inline void SpinPool::take() {
  const std::function<void(uint64_t)> &f = *fn_;
  const uint64_t n = n_;
  try {
    for (uint64_t i; (i = next_.fetch_add(1, std::memory_order_relaxed)) < n;) f(i);
  } catch (...) {
    std::lock_guard<std::mutex> lk(error_mu_);
    if (!error_) error_ = std::current_exception();
  }
}

inline void SpinPool::run(uint64_t n, const std::function<void(uint64_t)> &f) {
  {
    std::lock_guard<std::mutex> lk(error_mu_);
    error_ = nullptr;
  }
  fn_ = &f;
  n_ = n;
  next_.store(0, std::memory_order_relaxed);
  remaining_.store(nthreads_ + 1, std::memory_order_relaxed);
  generation_.fetch_add(1, std::memory_order_seq_cst);
  if (sleepers_.load(std::memory_order_seq_cst) != 0) {
    std::lock_guard<std::mutex> lk(mu_);
    work_cv_.notify_all();
  }
  take();
  remaining_.fetch_sub(1, std::memory_order_acq_rel);
  // The run is over only when every thread has left f: a worker still to read fn or n is still to decrement.
  while (remaining_.load(std::memory_order_acquire) != 0) _mm_pause();
  std::exception_ptr error;
  {
    std::lock_guard<std::mutex> lk(error_mu_);
    error = error_;
    error_ = nullptr;
  }
  if (error) std::rethrow_exception(error);
}

}  // namespace engine::alchemist
