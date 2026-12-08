// The Level Zero layer: one driver, one context holding every card, memory, modules, kernels, command lists and
// events. Nothing above this file includes ze_api.h except through it. The features the design considered are
// mapped in docs/measurements/LEVEL_ZERO.md.
#pragma once

#include <level_zero/ze_api.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "prof/prof.h"

namespace engine::ze {

// Throws std::runtime_error naming the call and the result code.
void check(ze_result_t r, const char *what);
#define ZE_CHECK(call) ::engine::ze::check((call), #call)

// zeInit, with the cards' VMs out of page-fault mode (ADR-0037). The process's first zeInit fixes the mode, so every
// caller goes through this one.
ze_result_t init();

// True once a list has timed out or a device was lost in this process: the driver's calls, and its teardown at a
// normal exit, would wait on the stuck queue.
bool queue_stuck();
// Marks queues stuck so destructors skip Level Zero teardown after partial submission or device loss.
void mark_stuck();
// Evaluates a peer-probe Level Zero result: returns true on success, marks stuck and throws on
// ZE_RESULT_ERROR_DEVICE_LOST or a timed ZE_RESULT_NOT_READY, and records *why and returns false on other errors.
bool check_peer_probe(ze_result_t r, const std::string &what, std::string *why, bool timed = false);

struct Card {
  ze_device_handle_t device = nullptr;
  std::string name;
  std::string pci;                 // bus address, "0000:03:00.0"
  uint64_t memory = 0;             // device-local memory, bytes: the physical size where the driver reports it
  uint64_t max_alloc = 0;          // maxMemAllocSize
  uint32_t compute_ordinal = 0;    // command queue group with compute
  uint32_t copy_ordinal = UINT32_MAX;  // a copy-only group, if the card has one
  uint64_t timer_hz = 0;          // the global timestamp's ticks per second
  uint64_t timestamp_mask = 0;    // its valid bits
  uint64_t kernel_ts_mask = 0;    // kernel timestamps' valid bits
  uint32_t shared_system = 0;     // sharedSystemAllocCapabilities: how the card reaches the host's own memory
  uint32_t device_id = 0;
  uint32_t ip_version = 0;        // ze_device_ip_version_ext_t: architecture << 22 | release << 14 | revision
  std::string ip() const;         // "20.1.0", as ocloc names it; "" when not reported
  bool is_hpg() const {
    const uint32_t major = ip_version >> 22;
    const uint32_t rel = (ip_version >> 14) & 0xff;
    return major == 12 && rel >= 55 && rel <= 57;
  }  // Alchemist (DG2 / Xe-HPG): 12.55.x, 12.56.x, 12.57.x
  uint32_t xe_cores = 0;          // slices x subslices per slice
  int32_t pcie_gen = -1, pcie_width = -1;  // the link's most, as the driver reports it; -1: unknown
  int64_t pcie_bytes_per_s = -1;
  // Runtime capabilities derived from ip_version and environment overrides.
  bool host_flag_polling = true;   // EU polling of host-written completion flags during decode
  bool writeback_mapping = false;  // mapped device allocations require cache-line flushes
  bool copy_2d_arena = true;       // copy_rows supports host arena strides above 256 KiB
};

// Flushes CPU cache lines covering [p, p + bytes) and orders them before later stores or PCIe readbacks.
void flush_cpu_writes(const void *p, size_t bytes);
// Issues a memory fence (flushing the line first when writeback is true) and reads one mapped byte over PCIe.
uint8_t readback_mapped_byte(const void *p, bool writeback);

class Library;

class Runtime {
 public:
  // Takes the first driver with GPUs, and every GPU it lists (ZE_AFFINITY_MASK narrows them). Throws when fewer
  // than min_cards are found.
  explicit Runtime(uint32_t min_cards = 1);
  ~Runtime();
  Runtime(const Runtime &) = delete;
  Runtime &operator=(const Runtime &) = delete;

  ze_context_handle_t context() const { return ctx_; }
  const std::vector<Card> &cards() const { return cards_; }
  uint32_t ncards() const { return (uint32_t)cards_.size(); }

  // Device memory on one card; host memory in the context, which every card and the CPU read.
  void *alloc_device(uint32_t card, size_t bytes, size_t align = 256);
  void *alloc_host(size_t bytes, size_t align = 4096);
  // Device memory the CPU can also write, at `cpu`, with no driver call in between; throws where the system will not
  // export or map it (ADR-0065). While the memory is on the card, xe maps it write-combining (xe_ttm_io_mem_reserve
  // sets ttm_write_combined). A full fence then sends the CPU's writes out of its write-combining buffers (Intel SDM
  // vol. 3A, "Buffering of Write Combining Memory Locations"), and a read of the memory after it returns only once
  // those writes have arrived, as PCIe does not let a read pass earlier writes on the same path (PCI Express Base
  // Specification, "Transaction Ordering Rules"). So the writes have reached the card once the CPU has run a full fence
  // and read the memory back. That holds only for a write-combining or uncached mapping: in a write-back one the writes
  // would sit in the CPU's cache. Where the driver has pushed the memory out to host memory, the mapping is of host
  // pages, which the card reads coherently. A page's first write takes a fault. Pages written before the runtime's
  // first copy into the memory fault again after it, for a reason not known, so touch them after that copy.
  void *alloc_device_mapped(uint32_t card, size_t bytes, uint8_t *&cpu, size_t align = 256);
  void free(void *p);
  // Frees every device allocation on the card; host memory stays (a sleep: ADR-0032).
  void free_card(uint32_t card);
  uint64_t device_bytes(uint32_t card) const { return device_bytes_.at(card); }
  uint64_t host_bytes() const { return host_bytes_; }
  // Whether cards a and b transfer device memory directly both ways: checks zeDeviceCanAccessPeer and
  // zeDeviceGetP2PProperties, verifies a kernel's 64-byte stores into the other card's memory each way before a
  // small copy each way on a regular list (constructing a local Library when lib is null). Sets *why on false.
  bool peer_access(uint32_t a, uint32_t b, Library *lib = nullptr, std::string *why = nullptr);

  // Virtual memory (docs/measurements/LEVEL_ZERO.md, row 32): a reserved range of addresses whose blocks are mapped to device
  // memory and unmapped again, while the range stays where it is. vm_block is the granularity of both for large
  // ranges. A block of device memory backs one range at a time; vm_create counts it in device_bytes. free_card
  // unmaps and frees the card's ranges and blocks too.
  uint64_t vm_block(uint32_t card);
  void *vm_reserve(uint32_t card, size_t bytes);
  ze_physical_mem_handle_t vm_create(uint32_t card, size_t bytes);
  void vm_map(void *va, size_t bytes, ze_physical_mem_handle_t block);
  void vm_unmap(void *va, size_t bytes);

 private:
  void unmap_cpu(void *p);

  ze_driver_handle_t driver_ = nullptr;
  ze_context_handle_t ctx_ = nullptr;
  std::vector<Card> cards_;
  std::vector<uint64_t> device_bytes_;
  uint64_t host_bytes_ = 0;
  std::map<void *, std::pair<int, size_t>> allocs_;  // card (-1: host), bytes
  std::map<void *, std::pair<int, size_t>> ranges_;  // reserved: card, bytes
  std::map<ze_physical_mem_handle_t, std::pair<int, size_t>> blocks_;  // card, bytes
  std::map<void *, size_t> mapped_;  // mapped address, bytes
  std::map<void *, std::pair<void *, size_t>> cpu_maps_;  // allocation: its CPU mapping, bytes
};

class Kernel;

// A module built ahead of time by ocloc, loaded on one card: its native binary, or with spirv_options its SPIR-V,
// which the driver compiles with those build options.
class Module {
 public:
  Module(Runtime &rt, uint32_t card, const std::string &path, const std::string *spirv_options = nullptr);
  ~Module();
  Module(const Module &) = delete;
  Module &operator=(const Module &) = delete;
  ze_kernel_handle_t kernel(const std::string &name);  // created once, owned by the module

 private:
  ze_module_handle_t mod_ = nullptr;
  std::map<std::string, ze_kernel_handle_t> kernels_;
};

// One kernel argument: a value of any size, or a pointer.
struct Arg {
  size_t size;
  const void *value;
  template <class T>
  Arg(const T &v) : size(sizeof(T)), value(&v) {}
};

// A pool of events every card and the host can signal and wait on.
class EventPool {
 public:
  EventPool(Runtime &rt, uint32_t count, bool timestamps = false);
  ~EventPool();
  EventPool(const EventPool &) = delete;
  EventPool &operator=(const EventPool &) = delete;
  ze_event_handle_t operator[](uint32_t i) const { return events_.at(i); }
  uint32_t size() const { return (uint32_t)events_.size(); }

 private:
  ze_event_pool_handle_t pool_ = nullptr;
  std::vector<ze_event_handle_t> events_;
};

// A command queue on one card, shared when recording a regular list in parts (List::split).
class Queue {
 public:
  Queue(Runtime &rt, uint32_t card, bool copy_engine = false, bool in_order = true);
  ~Queue();
  Queue(const Queue &) = delete;
  Queue &operator=(const Queue &) = delete;
  ze_command_queue_handle_t handle() const { return queue_; }
  uint32_t card() const { return card_; }
  uint32_t ordinal() const { return ordinal_; }
  bool in_order() const { return in_order_; }

 private:
  uint32_t card_;
  uint32_t ordinal_;
  bool in_order_;
  ze_command_queue_handle_t queue_ = nullptr;
};

// A command list on one card, either immediate (runs as appended) or regular (recorded, then executed as many times
// as wanted on the card's queue). Each command waits for the ones before it, but in a list made with in_order false
// the launches recorded between together(true) and together(false) may run at the same time, and the next command
// waits for all of them (docs/measurements/MEASUREMENTS.md#2026-10-16-decode-launches-together).
// One thread at a time may call a list, its fence included: Level Zero does not lock them
// (docs/adr/0077-one-thread-uses-the-cards.md). A build with ENGINE_CHECK_LISTS, or without NDEBUG, throws from a
// call made while another thread is inside one.
class List {
 public:
  enum Kind { immediate, regular };
  List(Runtime &rt, uint32_t card, Kind kind, bool copy_engine = false, bool in_order = true);
  List(Runtime &rt, Queue &queue, bool trace = false);
  ~List();
  List(const List &) = delete;
  List &operator=(const List &) = delete;

  // Sets the arguments in order and appends the launch. Group counts are in work-groups.
  void launch(ze_kernel_handle_t k, std::initializer_list<Arg> args, uint32_t gx, uint32_t gy, uint32_t gz,
              uint32_t lx, uint32_t ly = 1, uint32_t lz = 1, ze_event_handle_t signal = nullptr,
              std::initializer_list<ze_event_handle_t> wait = {});
  void copy(void *dst, const void *src, size_t bytes, ze_event_handle_t signal = nullptr,
            std::initializer_list<ze_event_handle_t> wait = {});
  // rows copies of width bytes in one command: row r from src + r * src_pitch to dst + r * dst_pitch.
  void copy_rows(void *dst, size_t dst_pitch, const void *src, size_t src_pitch, size_t width, size_t rows);
  void fill(void *dst, const void *pattern, size_t pattern_size, size_t bytes);
  void wait(std::initializer_list<ze_event_handle_t> events);
  void signal(ze_event_handle_t e);
  void reset(ze_event_handle_t e);
  void barrier();
  // Not in order only, and not while tracing: launches from together(true) to together(false) may overlap.
  void together(bool on);
  void timestamp(uint64_t *dst);  // the card's global timestamp, written when the list reaches it
  // Tracing (DESIGN.md, section 7): from here on, the card's timestamp after every launch into ts (host memory, cap
  // entries) and the kernel's name in trace_names(). ts[0] is written where trace() is called; launch i ends at
  // ts[i + 1].
  void trace(uint64_t *ts, size_t cap);
  void label(std::string name) { label_ = std::move(name); }  // names the next launch in the trace instead
  const std::vector<std::string> &trace_names() const { return trace_names_; }

  // Runtime profile (docs/PROFILING.md): a kernel-timestamp event per launch, the launches emitted after the fence.
  // mode 1 emits one span per layer, 2 one per launch.
  void enable_gpu_profile(uint32_t mode, size_t max_launches);
  void profile_layer(uint32_t layer) { prof_layer_ = layer; }
  void emit_prof(uint32_t part);

  void split();                       // regular lists: close the current part and start another on the same queue
  void close();                       // regular lists: end recording
  void execute();                     // regular lists: submit on the card's queue (does not wait)
  void execute_part(uint32_t part);   // regular lists: submit one part of a split list
  void synchronize();                 // waits for everything submitted so far
  void synchronize_part(uint32_t part);  // waits for one submitted part of a split list
  void reset_list();                  // regular lists: empty it for recording again
  uint32_t nparts() const { return (uint32_t)parts_.size(); }

  uint32_t card() const { return card_; }
  Kind kind() const { return kind_; }

 private:
  friend class Runtime;
  struct Part {
    ze_command_list_handle_t list = nullptr;
    ze_fence_handle_t fence = nullptr;
    bool submitted = false;
  };
  // Marks the thread inside the list's calls (ENGINE_CHECK_LISTS): another thread's call throws, and the same
  // thread's nested calls pass.
  struct OneUser {
    explicit OneUser(List &l);
    ~OneUser();
    List &l;
    bool outer = false;
  };
  std::atomic<std::thread::id> user_{};

  ze_event_handle_t prof_event(size_t i);

  Runtime &rt_;
  uint32_t card_;
  uint32_t ordinal_;
  Kind kind_;
  bool in_order_, together_ = false, owns_queue_ = true;
  ze_command_list_handle_t list_ = nullptr;
  ze_command_queue_handle_t queue_ = nullptr;
  ze_fence_handle_t fence_ = nullptr;
  bool submitted_ = false;
  std::vector<Part> parts_;
  std::vector<ze_event_pool_handle_t> split_pools_;
  std::vector<ze_event_handle_t> split_events_;
  uint64_t *trace_ = nullptr;
  size_t trace_cap_ = 0;
  std::vector<std::string> trace_names_;

  bool prof_ = false;
  uint32_t prof_mode_ = 0;
  uint32_t prof_layer_ = UINT32_MAX;
  size_t prof_cap_ = 0;
  uint64_t prof_kernel_mask_ = ~0ull;
  std::vector<prof::GpuLaunch> prof_launches_;
  std::vector<ze_event_handle_t> prof_events_;
  std::vector<ze_event_pool_handle_t> prof_pools_;
  std::vector<size_t> prof_part_begin_{0};
  std::vector<uint64_t> prof_parent_, prof_trace_;
  std::vector<uint32_t> prof_slot_, prof_plan_;
  std::vector<bool> prof_emitted_;
  std::vector<bool> prof_submitted_;
  std::vector<uint64_t> prof_ns_;
  uint64_t prof_prev_end_ns_ = 0, prof_prev_parent_ = 0, prof_prev_trace_ = 0;
  uint32_t prof_prev_part_ = 0, prof_prev_slot_ = UINT32_MAX, prof_prev_plan_ = 0;
  bool prof_has_prev_ = false;
  std::string label_;
};

// Reads a whole file; throws if it cannot.
std::vector<uint8_t> read_file(const std::string &path);

}  // namespace engine::ze
