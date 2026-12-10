// A single producer, single consumer ring of fixed records: the owning thread pushes, the profiler's writer pops.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace engine::prof {

template <typename T>
class Ring {
 public:
  explicit Ring(size_t capacity) : slots_(capacity) {}

  bool try_push(const T &v) {
    const uint64_t head = head_.load(std::memory_order_relaxed);
    const uint64_t tail = tail_.load(std::memory_order_acquire);
    if (head - tail == slots_.size()) return false;
    slots_[head % slots_.size()] = v;
    head_.store(head + 1, std::memory_order_release);
    return true;
  }

  bool pop(T &v) {
    const uint64_t tail = tail_.load(std::memory_order_relaxed);
    const uint64_t head = head_.load(std::memory_order_acquire);
    if (tail == head) return false;
    v = slots_[tail % slots_.size()];
    tail_.store(tail + 1, std::memory_order_release);
    return true;
  }

  size_t capacity() const { return slots_.size(); }

  bool empty() const {
    return tail_.load(std::memory_order_acquire) == head_.load(std::memory_order_acquire);
  }

 private:
  std::vector<T> slots_;
  std::atomic<uint64_t> head_{0};
  std::atomic<uint64_t> tail_{0};
};

}  // namespace engine::prof
