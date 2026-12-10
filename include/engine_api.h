/* The engine core's C ABI: the one boundary between the Python control plane and the C++ core (ADR-0022,
 * docs/DESIGN.md section 3). Rules:
 *   - C++ never calls Python: no callbacks.
 *   - Only the plain structs below and buffers cross; every call returns an engine_status; no exception crosses.
 *   - C++ owns all memory and threads; Python owns every decision.
 *   - The core's engine thread runs the plans. A call on the caller's thread never uses a command list, fence or event
 *     while the engine thread may: it waits for the queued plans (checkpoint, restore, sleep) or leaves the work to
 *     the engine thread, before its next plan (admit, admit_images) (docs/adr/0077-one-thread-uses-the-cards.md).
 * engine/api/abi.py mirrors this file by hand; engine_abi_layout() lets a test check every size and offset.
 * Symbols carry the prefix engine_ (ADR-0024, item 2). */
#ifndef ENGINE_API_H
#define ENGINE_API_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(ENGINE_API_EXPORT)
#define ENGINE_API __attribute__((visibility("default")))
#else
#define ENGINE_API
#endif

#define ENGINE_API_VERSION 27
#define ENGINE_MAX_CARDS 8

typedef enum {
  ENGINE_OK = 0,
  ENGINE_ERROR = 1,         /* see engine_last_error */
  ENGINE_BAD_ARGUMENT = 2,
  ENGINE_BUSY = 3,          /* the slot is in use, the plan queue is full, or a slot is admitted at a sleep */
  ENGINE_TIMEOUT = 4
} engine_status;

typedef struct engine_ctx engine_ctx;

/* What open loads and allocates. Zero means the default given here. */
typedef struct {
  const char *model_path;      /* the first shard of the GGUF */
  uint32_t slots;              /* sequences resident at once; default 1, at most 8 decode together */
  uint32_t max_ctx;            /* positions per sequence, a multiple of 4; default 32768 */
  uint32_t max_cards;          /* 1 to ENGINE_MAX_CARDS; 0: up to ENGINE_MAX_CARDS */
  int32_t experts_per_layer;   /* experts cached on the cards per layer; negative or 0 with the flag: as many as fit */
  uint32_t cpu_threads;        /* the CPU's expert workers, the engine thread among them; default 16 */
  uint32_t flags;              /* ENGINE_CONFIG_* */
  uint64_t reserve_bytes;      /* device memory per card the core does not count on; default 1 GiB */
  uint32_t prompt_chunk;       /* tokens per prompt pass at most, a multiple of 64; default 4352; with the flag, 0
                                  turns the prompt path off */
  uint32_t checkpoints;        /* slot checkpoints held in host memory, each a slot's fixed state; 0: none */
  const char *routing_profile; /* the profile that chooses the cached experts; null: the engine's own */
  const char *mtp_dir;         /* drafter directory (docs/MODEL_FILES.md); null or empty: no drafting */
  uint32_t draft_max;          /* drafts per round at most, 1-7; default: 3 for MTP, 7 for DFlash 2, 5 with
                                  ALCHEMIST_PREF_ON */
  float draft_min_p;           /* a draft is the request's sampler's pick from the drafter's candidates; drafting
                                  stops at one whose probability under the sampler is below this; default 0.5 */
  const char *vision_path;     /* the image encoder's file (the mmproj GGUF); null: no images. Needs the prompt path */
  uint32_t kv_pages;           /* the KV cache's pages of 4 cells, rounded up to a multiple of page_classes;
                                  default: slots x the context's */
  uint32_t kv_resident_cells;  /* K and V cells per slot kept in VRAM, the rest in host memory (ADR-0008 item 3);
                                  0: every cell */
  uint64_t ngram_huge_bytes;   /* bytes of the host's reserved huge pages for the n-gram table, a multiple of their
                                  size (ADR-0070): with NGRAM_RAM the table's first part, the rest in the process's
                                  own memory; without it the row cache, as many rows as they hold, when that is more
                                  than the default 1,048,576. If they cannot be mapped, the log says so and the table
                                  is read from the file with the default cache. 0: none */
} engine_config;

#define ENGINE_CONFIG_EXPERTS_SET 1u  /* experts_per_layer is meaningful, 0 included */
#define ENGINE_CONFIG_PROMPT_SET 2u   /* prompt_chunk is meaningful, 0 included */
#define ENGINE_CONFIG_SWAPS 4u        /* adaptive swaps: the cached experts follow the routing, a round once the CPU's
                                         misses have cost as much time as the last round took, 4 to 16 plans apart (4
                                         before both are known; 16 while several slots write); changes which
                                         experts the CPU computes, so their rounding */
#define ENGINE_CONFIG_SHARE_KV 8u     /* with SWAPS and the experts not set: the KV pages the plans leave free (kv_free)
                                         lend their memory to the expert cache, so it holds more experts while the
                                         pool holds less */
#define ENGINE_CONFIG_NGRAM_RAM 16u   /* the whole n-gram table read into RAM at open, rows served from it */
#define ENGINE_CONFIG_HUGETLB 32u     /* the expert arena in the host's reserved huge pages (vm.nr_hugepages) while they
                                         last, the rest in the process's own memory; the log says how many pieces */

/* What open reports. */
typedef struct {
  uint32_t api_version;
  uint32_t cards;
  uint32_t slots;
  uint32_t max_ctx;
  uint32_t experts_per_layer;
  uint32_t vocab;
  uint64_t device_bytes[ENGINE_MAX_CARDS];
  uint64_t arena_bytes;        /* host memory holding the experts the cards do not cache */
  double load_seconds;
  uint32_t prompt_chunk;       /* 0: prompts go one token per step */
  uint32_t checkpoints;
  uint32_t max_step_rows;      /* rows a round's window of several slots holds at most, drafts included; a plan has
                                  ENGINE_MAX_STEP_SLOTS decode slots at most */
  uint32_t drafting;           /* 1: a plan whose decode slots all write runs a round of drafts verified in a window */
  uint32_t image_tokens_max;   /* the most tokens an image may have; 0: no images */
  uint32_t kv_pages;           /* the KV cache's pages */
  uint32_t pages_per_slot;     /* logical pages a slot can map: the context's, rounded up to a multiple of page_classes */
  double host_read_bytes_per_s; /* the CPU workers' read of the arena at open, bytes a second; 0: not measured */
  uint32_t loader_threads;     /* threads reading the model file, the fastest of 4, 8 and 16 on its largest shard,
                                  or 8 when that shard is under 1 GiB (ENGINE_LOADER_THREADS sets it; a probed choice
                                  is kept in ENGINE_CACHE_DIR) */
  uint32_t ngram_in_ram;       /* 1: the n-gram table is in RAM */
  double loader_bytes_per_s;   /* their read rate in the probe; 0: not measured (ENGINE_LOADER_THREADS is set, or
                                  the largest shard is too short to probe) */
  double ngram_read_us;        /* one 4 KiB row read from the file at open, microseconds; 0 with the table in RAM */
  double copy_bytes_per_s[ENGINE_MAX_CARDS];  /* each card's copy engine reading pinned host memory, bytes a second */
  uint64_t expert_budget[ENGINE_MAX_CARDS];   /* per card: the device memory left for the expert cache at load, once
                                                 everything else is allocated, the whole KV pool backed and
                                                 reserve_bytes kept free */
  uint32_t fetch_rows;         /* the most rows a prompt chunk may have and still fetch only the uncached experts its
                                  router picks; a longer one copies every uncached expert; 0: every chunk is staged
                                  one way (all experts cached, or a model with one path) */
  uint32_t decode_weight;      /* what a decode token is worth in prompt rows when the scheduler sizes a prompt piece
                                  beside writers; 0: decode does not count */
  uint64_t ngram_cache_rows;   /* rows the n-gram table's cache holds */
  uint64_t ngram_huge_bytes;   /* the n-gram table's or its cache's bytes in reserved huge pages */
  uint32_t page_classes;       /* KV page pool classes: logical page i maps to p with p % page_classes == i % page_classes */
  uint64_t checkpoint_layout;  /* opaque identifier of the card layout of saved KV pages and checkpoint state */
} engine_info;

/* A request's sampling and stopping, copied once by admit. The core samples in llama.cpp's order: penalties, top-k,
 * top-p, min-p, temperature (docs/spec/MODEL_IO.md, section 2.4). A sampled token depends only on the seed, its
 * position and the tokens before it, never on how the work was split into steps. */
#define ENGINE_MAX_STOP 8
typedef struct {
  float temperature;           /* 0: greedy */
  uint32_t top_k;              /* 0 or above the engine's candidates (64): 64 */
  float top_p;                 /* 0 or 1: off */
  uint32_t max_tokens;         /* new tokens at most */
  uint64_t seed;
  uint32_t n_stop;
  int32_t stop[ENGINE_MAX_STOP];  /* token ids that end the request (kept as its last token) */
  float min_p;                 /* keep the tokens at least min_p times as likely as the top one; 0: off */
  uint32_t penalty_last_n;     /* the penalties count the last this many tokens before the one sampled, the prompt's
                                  included and image and video tokens not; 0: no penalties */
  float penalty_repeat;        /* a counted token's logit divided by it (multiplied when <= 0); 1: off */
  float penalty_freq;          /* subtracted from a counted token's logit once per occurrence; 0: off */
  float penalty_present;       /* subtracted from a counted token's logit once; 0: off */
} engine_settings;

/* The KV cache is paged, and the caller keeps the page table (docs/DESIGN.md, section 4). A page is 4 cells: logical
 * page i of a slot holds its positions 4i .. 4i + 3. Each card has kv_pages pages; a page id names the same page on
 * every card. Logical page i maps only to a page p with p % page_classes == i % page_classes. A slot's pages are
 * mapped from its logical page 0 up, with no gap; admit unmaps them all. A slot reads and writes only through its
 * mapped pages: reaching a position past them stalls (ENGINE_EVENT_STALLED) until a plan maps more. Drafts stop
 * short of them. A page may be mapped in several slots, for a shared prefix: a slot
 * writes the cells of the positions it computes, so a page is shared only once its 4 cells are computed. */
#define ENGINE_NO_PAGE 0xffffffffu
typedef struct {
  uint32_t slot;
  uint32_t logical;            /* at most the slot's mapped pages: the next one, or one mapped already */
  uint32_t page;               /* the page it maps to; ENGINE_NO_PAGE: unmap logical and every page after it */
  uint32_t source;             /* with cells: the page to copy from first */
  uint32_t cells;              /* 0-3: copy the first cells cells of source into page, then map it (the partial last
                                  page of a shared prefix); source and page alike modulo page_classes */
} engine_page_change;

/* One plan: page changes, applied in order before anything else; some slots' prompt pieces, each of up to window_rows
 * tokens with no image as decode windows, a longer one through the prompt path; then one decode step for the decode slots,
 * batched (up to ENGINE_MAX_STEP_SLOTS). A slot still reading its prompt may be in decode: it then reads its next
 * prompt token in the step. The scheduler decides the mix and the pieces' sizes (ADR-0017). With drafting, a plan
 * whose decode slots are all writing runs a round: each slot's drafts verified in one window, and up to draft_max + 1
 * tokens out for a lone slot, and for each of several about the same number (some one more where the rows do not
 * share out evenly), as many as give the most tokens a millisecond while no slot writes slower than in a window of 8
 * rows (2 until the core has timed windows). The slots share the window's max_step_rows rows, or 8 where the cards'
 * memory cannot take more at the moment, so each drafts fewer as there are more of them. Several slots run a round
 * only while no slot has prompt left to read, and not for one's second token. */
#define ENGINE_MAX_STEP_SLOTS 8
#define ENGINE_MAX_PROMPT_PIECES 4
typedef struct {
  uint32_t slot;
  uint32_t tokens;             /* prompt tokens to read now, at most prompt_chunk; 0: as many as remain, up to it */
} engine_prompt_piece;

typedef struct {
  uint32_t nslots;             /* decode slots */
  uint32_t slots[ENGINE_MAX_STEP_SLOTS];
  uint32_t npieces;
  engine_prompt_piece pieces[ENGINE_MAX_PROMPT_PIECES];
  uint32_t npages;
  const engine_page_change *pages;  /* npages changes, copied by submit */
  uint32_t kv_free;            /* the pages at the top of the pool the caller holds nothing in, after the changes:
                                  ids kv_pages - kv_free and up; 0 says none. With ENGINE_CONFIG_SHARE_KV their memory
                                  may serve the expert cache until a plan maps them again */
  uint32_t window_rows;        /* prompt pieces of at most this many tokens, with no image, are read as decode windows;
                                  0: 64 */
} engine_step_plan;

typedef enum {
  ENGINE_EVENT_TOKEN = 1,      /* slot sampled token; value: its position */
  ENGINE_EVENT_PROMPT = 2,     /* slot read prompt tokens; value: how many so far */
  ENGINE_EVENT_DONE = 3,       /* slot finished; value: ENGINE_DONE_* */
  ENGINE_EVENT_STEP = 4,       /* a submitted plan finished; value: the plan's sequence number from 1 */
  ENGINE_EVENT_ERROR = 5,      /* value: an engine_status; engine_last_error says more */
  ENGINE_EVENT_STALLED = 6     /* slot waits for a page; value: the position it needs. Once until pages are mapped */
} engine_event_kind;

#define ENGINE_DONE_STOP 1     /* a stop token */
#define ENGINE_DONE_LENGTH 2   /* max_tokens */
#define ENGINE_DONE_CONTEXT 3  /* the slot's context is full */

typedef struct {
  uint32_t kind;
  uint32_t slot;
  int32_t token;
  uint32_t value;
} engine_event;

/* One timing record (docs/DESIGN.md, section 7): a prompt piece, a decode step or round, or the draft pass after one, as the engine ran it. */
typedef enum {
  ENGINE_TIMING_PROMPT = 1,
  ENGINE_TIMING_DECODE = 2,
  ENGINE_TIMING_ROUND = 3,     /* a draft round: rows = the window's rows, misses as decode */
  ENGINE_TIMING_DRAFT = 4      /* the rest of a plan's decode after its step or round: the draft layer's pass; rows 0 */
} engine_timing_kind;

typedef struct {
  uint32_t kind;
  uint32_t plan;               /* the plan's sequence number */
  uint32_t rows;               /* prompt tokens, or decode rows */
  uint32_t misses;             /* experts the CPU computed (decode) */
  uint64_t start_ns;           /* steady clock */
  uint64_t end_ns;
} engine_timing;

/* The engine's counters since open (docs/DESIGN.md, section 7): sums over everything the engine thread ran. A reader
 * takes two snapshots and differences them. Times are the steady clock's nanoseconds, as the timing records'. */
typedef struct {
  uint64_t up_ns;              /* since open */
  uint64_t plans;              /* plans run */
  uint64_t busy_ns;            /* the engine thread's time in plans */
  uint64_t prompt_chunks;      /* prompt chunks through the prompt path */
  uint64_t prompt_rows;
  uint64_t prompt_ns;
  uint64_t window_pieces;      /* prompt pieces read as decode windows */
  uint64_t window_rows;
  uint64_t window_ns;
  uint64_t steps;              /* decode steps that verified no drafts */
  uint64_t step_rows;
  uint64_t step_ns;
  uint64_t step_misses;        /* experts the CPU computed in them */
  uint64_t step_layers_missed; /* layers with a miss, summed over them */
  uint64_t undrafted_steps;    /* of the steps, with drafting on, those whose rows were all writing: no slot had a draft */
  uint64_t rounds;             /* draft rounds: windows that verified drafts, of one slot or several */
  uint64_t round_rows;
  uint64_t round_ns;
  uint64_t round_misses;
  uint64_t round_layers_missed;
  uint64_t layer_runs;         /* a slot's run in a round with the draft layer's drafts */
  uint64_t layer_drafts;       /* drafts verified in them */
  uint64_t layer_accepted;
  uint64_t layer_ns;           /* the rounds' time, by the source of a lone slot's drafts; several slots' to the layer */
  uint64_t lookup_runs;        /* a slot's run with drafts from its own tokens (ADR-0041) */
  uint64_t lookup_drafts;
  uint64_t lookup_accepted;
  uint64_t lookup_ns;
  uint64_t swap_rounds;        /* swap rounds run (ENGINE_CONFIG_SWAPS) */
  uint64_t swaps;              /* experts swapped in them */
  uint64_t swap_ns;            /* the engine thread's time in them */
  uint64_t stalls;             /* ENGINE_EVENT_STALLED sent */
  uint64_t checkpoints_taken;
  uint64_t restores;
  uint64_t ngram_rows;         /* the n-gram table's rows asked for (ADR-0015) */
  uint64_t ngram_hits;         /* of them, served by its cache */
  uint64_t ngram_reads;        /* rows read from the SSD */
  uint64_t experts_cached;     /* experts cached per layer at the last plan's end, the mean over the layers */
  uint64_t experts_floor;      /* the fewest the load keeps room for, whatever the KV pool holds (ENGINE_CONFIG_SHARE_KV) */
  uint64_t idle_rounds;        /* of the swap rounds, those run while no plan came */
  uint64_t reading_steps;      /* of the undrafted steps, those run while another slot read its prompt */
  uint64_t reading_rounds;     /* of the rounds, those run while another slot read its prompt */
  uint64_t draft_passes;       /* ENGINE_TIMING_DRAFT records: what a plan's decode did after its step or round */
  uint64_t draft_ns;           /* their time */
  uint64_t layer_drafts_1;     /* of layer_drafts, those verified at position 1 of the slot's run, ... 7 */
  uint64_t layer_drafts_2;
  uint64_t layer_drafts_3;
  uint64_t layer_drafts_4;
  uint64_t layer_drafts_5;
  uint64_t layer_drafts_6;
  uint64_t layer_drafts_7;
  uint64_t layer_accepted_1;   /* of layer_accepted, those at position 1, ... 7: accepted_n / drafts_n is the share
                                  of runs that verified n drafts whose first n were all accepted */
  uint64_t layer_accepted_2;
  uint64_t layer_accepted_3;
  uint64_t layer_accepted_4;
  uint64_t layer_accepted_5;
  uint64_t layer_accepted_6;
  uint64_t layer_accepted_7;
  uint64_t layer_stop_max;     /* of layer_runs, those whose drafting reached the most a slot drafts (draft_max, at
                                  most 7) */
  uint64_t layer_stop_share;   /* those that reached the fewer rows the round's share gave the slot, or whose window
                                  held fewer rows than its drafts */
  uint64_t layer_stop_p;       /* those that stopped at a draft below draft_min_p; the rest stopped at the context's
                                  end or the slot's pages */
  uint64_t layer_stop_choice;  /* those that reached the fewer drafts the core chose for a round of several writing
                                  slots, below the slot's share of the rows and draft_max */
} engine_stats;

/* One slot's counters since admit: its own decode, not its prompt. */
typedef struct {
  uint64_t steps;              /* decode steps and rounds that fed it one of its own tokens */
  uint64_t rounds;             /* of them, draft rounds */
  uint64_t drafts;             /* drafts verified for it */
  uint64_t accepted;
  uint64_t lookup_rounds;      /* of the rounds, those with drafts from its own tokens */
  uint64_t lookup_drafts;
  uint64_t lookup_accepted;
} engine_slot_stats;

/* The profiler's totals since open (docs/PROFILING.md): the spans written, those its rings dropped (and so are
 * missing from the file), the bytes written, and the file parts. The profile is always on. */
typedef struct {
  uint64_t spans;
  uint64_t dropped;
  uint64_t bytes;
  uint64_t files;
  uint32_t enabled;
  uint32_t level;
  uint32_t gpu;
  uint32_t stacks;
} engine_profile_stats;

/* Loads the model and allocates everything. Blocks until ready. */
ENGINE_API engine_status engine_open(const engine_config *config, engine_info *info, engine_ctx **out);

/* Copies a request into a free slot: its settings and prompt ids. Its pages are unmapped, and the engine thread
 * resets the slot's state before the next plan it runs, or checkpoint or restore does first; a failure there ends that
 * plan with ENGINE_EVENT_ERROR. Does not wait. No queued plan may name the slot, in its decode slots, pieces or page
 * changes. ENGINE_BAD_ARGUMENT for min_p outside [0, 1], or a penalty with penalty_repeat <= 0. */
ENGINE_API engine_status engine_admit(engine_ctx *e, uint32_t slot, const engine_settings *settings, const int32_t *prompt,
                           uint32_t n_prompt);

/* An image, or a pair of a video's frames, in an admitted prompt (docs/spec/MODEL_VISION.md). Its block of
 * grid_h * grid_w / 4 tokens starts at prompt index first; the prompt holds the image token there, or the video token
 * for a pair of frames. pixels: grid_h x grid_w patches in the encoder's order (merge windows row-major, each window's
 * four patches row-major), each frames x 768 bytes of 8-bit RGB, frame, channel, row, column. */
typedef struct {
  uint32_t first;
  uint32_t grid_h, grid_w;     /* in patches of 16 pixels, both even */
  uint32_t frames;             /* 1: a still image; 2: a pair of a video's frames (section 6) */
  const uint8_t *pixels;
} engine_image;

/* Gives an admitted slot the images and frame pairs of its prompt, in order, their blocks apart: they set the positions of every
 * prompt token from the first image on, and the encoder turns each into its block's rows when the prompt reaches
 * it. Copies the pixels, which the engine thread gives the model with admit's reset. Before the slot's first plan, and
 * before restore; at most image_tokens_max tokens an image. */
ENGINE_API engine_status engine_admit_images(engine_ctx *e, uint32_t slot, const engine_image *images, uint32_t n);

/* Tags an admitted slot with the control plane's request id and arrival time (the steady clock), so the profile's
 * request, plan and token spans name the request. 0 clears it. Does not change scheduling. */
ENGINE_API engine_status engine_tag_request(engine_ctx *e, uint32_t slot, uint64_t request_id, uint64_t received_ns);

/* Frees a slot. A slot named in a plan still queued is skipped. */
ENGINE_API engine_status engine_release(engine_ctx *e, uint32_t slot);

/* Queues a step plan. Does not wait. BAD_ARGUMENT if a page change breaks the rules above, counting the changes of
 * the plans queued before it. */
ENGINE_API engine_status engine_submit(engine_ctx *e, const engine_step_plan *plan);

/* Moves up to cap events into buf; *n receives how many. Does not wait. */
ENGINE_API engine_status engine_poll(engine_ctx *e, engine_event *buf, uint32_t cap, uint32_t *n);

/* Waits until an event is ready or timeout_ms passes (ENGINE_TIMEOUT). */
ENGINE_API engine_status engine_wait(engine_ctx *e, uint32_t timeout_ms);

/* Copies slot's fixed state (its recurrent state: not the KV, which stays in its pages) into checkpoint id
 * (< checkpoints), with its token history, so a later request sharing the prefix restores it instead of reading it
 * again. The caller keeps the pages of the checkpoint's positions. Waits for the plans queued before it. */
ENGINE_API engine_status engine_checkpoint(engine_ctx *e, uint32_t slot, uint32_t id);

/* Copies checkpoint id into slot, which must be admitted: the slot then holds the checkpoint's positions, and its own
 * prompt continues after them (the checkpoint's tokens must be a prefix of the slot's prompt, and the images whose
 * blocks start inside it the same images, pixel for pixel). The caller maps the checkpoint's pages into the slot, the
 * last one copied when the checkpoint ends inside it, in a plan before the slot's next. */
ENGINE_API engine_status engine_restore(engine_ctx *e, uint32_t slot, uint32_t id);

/* Empties checkpoint id. */
ENGINE_API engine_status engine_drop(engine_ctx *e, uint32_t id);

/* The disk tier (docs/CACHING.md): files of KV pages and of checkpoints, which the caller names, keeps and removes. A
 * file records the ABI, cards, checkpoint_layout, max_ctx and the bytes a page or a checkpoint holds. Loading a file
 * of another layout fails with ENGINE_BAD_ARGUMENT. Page calls wait for queued plans.
 * Save and load checkpoint calls run without blocking queued plans and return ENGINE_BUSY if another call is already
 * reading or writing that checkpoint. Calls fail with ENGINE_ERROR when a file cannot be written or read; a file a save
 * could not finish is removed. */

/* Writes the KV of pages[0..n) to the file at path, replacing it: every cell of each page, as the plans queued before
 * it left them. */
ENGINE_API engine_status engine_save_pages(engine_ctx *e, const uint32_t *pages, uint32_t n, const char *path);

/* Reads a file engine_save_pages wrote into pages[0..n), n the file's count: the file's i-th page into pages[i],
 * which must be of the class of the page it was saved from (p % page_classes). The caller holds the pages, and no queued
 * plan writes them. */
ENGINE_API engine_status engine_load_pages(engine_ctx *e, const uint32_t *pages, uint32_t n, const char *path);

/* Writes checkpoint id, which must hold a state and no image, to the file at path: its fixed state and its tokens. */
ENGINE_API engine_status engine_save_checkpoint(engine_ctx *e, uint32_t id, const char *path);

/* Reads a file engine_save_checkpoint wrote, of ntokens tokens, into checkpoint id. It then holds that state and those
 * tokens, as if engine_checkpoint had taken it; the caller keeps the KV pages of its positions (engine_load_pages). A
 * file of another count fails as one of another layout. */
ENGINE_API engine_status engine_load_checkpoint(engine_ctx *e, uint32_t id, const char *path, uint32_t ntokens);

/* Moves up to cap timing records into buf, oldest first; *n receives how many. A full ring drops the oldest. */
ENGINE_API engine_status engine_read_timing(engine_ctx *e, engine_timing *buf, uint32_t cap, uint32_t *n);

/* Copies the counters into *out. Awake or asleep. */
ENGINE_API engine_status engine_read_stats(engine_ctx *e, engine_stats *out);

/* Copies the profiler's totals into *out; zeros when it is off. */
ENGINE_API engine_status engine_read_profile(engine_ctx *e, engine_profile_stats *out);

/* Copies an admitted slot's counters into *out; ENGINE_BAD_ARGUMENT for a slot not admitted. */
ENGINE_API engine_status engine_read_slot_stats(engine_ctx *e, uint32_t slot, engine_slot_stats *out);

/* Sleep (ADR-0032): frees everything the engine holds on the cards, the image encoder's included, and the
 * checkpoints, and keeps the host's copy of the experts the cards do not cache and of the encoder's weights, so a
 * wake reads only the cards' part of the model again. Waits for the queued plans; ENGINE_BUSY while a slot is
 * admitted. While asleep, admit, admit_images, submit, checkpoint and restore fail with ENGINE_ERROR; the checkpoints
 * are empty. Sleeping twice does nothing. */
ENGINE_API engine_status engine_sleep(engine_ctx *e);

/* Loads the cards again, with the experts they cached when the engine slept, and pins the checkpoints. Blocks until
 * ready; info, if not null, receives what open reported, with this load's device bytes and seconds. On failure the
 * engine stays asleep. Waking an engine that is awake only fills info. */
ENGINE_API engine_status engine_wake(engine_ctx *e, engine_info *info);

/* The last error's message, valid until the next call on e (or for open's failures, with e null). */
ENGINE_API const char *engine_last_error(const engine_ctx *e);

/* Frees everything. Once a command list has timed out ("did not finish a list"), the cards' memory and queues stay,
 * as the driver's calls would wait on the stuck queue. */
ENGINE_API void engine_close(engine_ctx *e);

/* 1 once a command list has timed out in this process, else 0. The driver's teardown at a normal exit waits on the
 * stuck queue, so the caller then ends the process with _exit. Otherwise it exits normally: the teardown stops the
 * driver's loop on each card's copy engine, and a process that ends with one running can leave that copy engine unable
 * to run the next process's work. */
ENGINE_API int engine_queue_stuck(void);

/* One card the engine can use, as Level Zero reports it (ZE_AFFINITY_MASK applies). */
typedef struct {
  char name[64];
  char pci[16];                /* bus address, "0000:03:00.0" */
  uint64_t memory;             /* device-local memory, bytes */
  uint32_t device_id;
  uint32_t ip_version;         /* architecture << 22 | release << 14 | revision; 0: not reported */
  uint32_t xe_cores;
  int32_t pcie_gen;            /* the link's most, as the driver reports it; -1: unknown */
  int32_t pcie_width;          /* lanes; -1: unknown */
  uint32_t reserved;
  int64_t pcie_bytes_per_s;    /* -1: unknown */
} engine_card;

/* Lists the cards without opening an engine: up to cap of them into cards (which may be null), and how many there are
 * into *n. Errors as engine_open's, read with engine_last_error(null). */
ENGINE_API engine_status engine_cards(engine_card *cards, uint32_t cap, uint32_t *n);

/* For the ABI test: one row per field of every struct above, name "struct.field" with its offset and size, then
 * one row per struct, name "struct", with offset 0 and its size. Returns the number of rows; table may be null. */
typedef struct {
  const char *name;
  uint32_t offset;
  uint32_t size;
} engine_abi_row;
ENGINE_API uint32_t engine_abi_layout(engine_abi_row *table, uint32_t cap);

#ifdef __cplusplus
}
#endif

#endif
