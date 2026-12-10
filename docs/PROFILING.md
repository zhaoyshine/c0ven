# Profiling

The engine writes a runtime profile every run: one or more JSONL files of hierarchical spans, each with an exact start
and duration, plus sampled C++ call stacks. Every plan is recorded in full: host work, each card's kernel launches and
the time between them.

This page holds the decisions and their reasons.

## Where it writes

The profiler is always on. `engine_open` starts it, `engine_close` stops it, and the core prints the file's path to
stderr. The path is `ENGINE_CACHE_DIR/profiles/c0ven-profile-<YYYYMMDD-HHMMSS-mmm>.jsonl` when that variable is set,
else `$TMPDIR/profiles/...`, else `/tmp/profiles/...`; the name holds the run's start time, and the `profiles` folder
is created when it is missing.

Once a part holds 1 GiB of records, the next flush starts the next part, named as the first with `-p2`, `-p3` and so
on before `.jsonl`; each part repeats the `meta` line, and the core prints its path. Pass every part to
`tools/profile.py`.

There are no switches. Every plan is recorded in full: host scopes, a kernel-timestamp event per launch, 50 Hz stack
samples. It cannot start later: recorded lists bake the events and metadata at record time.

## What a span is

| Field | Meaning |
| --- | --- |
| `id` | `(thread slot << 48) | sequence`, unique in the file |
| `parent` | the enclosing span's `id`, 0 for a root |
| `trace` | the request's id, 0 for work that serves several requests or none |
| `name` | stable: `request`, `request.queue`, `request.admit`, `request.tag`, `request.images`, `request.submit`, `request.release`, `plan`, `prompt.chunk`, `prompt.windows`, `decode.setup`, `decode.step`, `decode.round`, `decode.rounds`, `decode.choose`, `decode.embed`, `decode.sample`, `decode.readback`, `decode.commit`, `decode.commit.wait`, `decode.token`, `decode.kvs`, `decode.kv_need`, `decode.kv_ahead`, `decode.gpu`, `decode.gpu.submit`, `decode.gpu.sync`, `decode.split`, `card.reset`, `card.submit`, `card.wait`, `draft.pass`, `draft.begin`, `draft.confirm`, `draft.request`, `draft.advance`, `draft.finish`, `draft.retire`, `draft.dflash`, `df.plan`, `df.upload`, `df.submit`, `df.context.submit`, `df.blocks.submit`, `df.wait`, `df.readback`, `df.context_prompt`, `swap.round`, `swap.plan`, `swap.apply`, `swap.start`, `swap.choose`, `swap.fill`, `swap.release`, `swap.stage`, `swap.settle`, `swap.copies`, `swap.file`, `swap.bg`, `swap.evict.plan`, `swap.evict.fill`, `swap.evict.apply`, `swap.refill.plan`, `layer`, `sync.layer`, `cpu.expert`, `cpu.expert.rare`, `cpu.pool`, `ngram`, `io.*`, `gpu.gap`, and the launch's kernel name |
| `cat` | `request`, `queue`, `plan`, `prompt`, `decode`, `draft`, `layer`, `kernel`, `copy`, `cpu.expert`, `cpu.pool`, `swap`, `io`, `ngram`, `load`, `sync`, `control`, `sample`, `gpu.gap` |
| `tid` | the profiler's thread slot, named by the file's `thread` line |
| `plan` | the plan's sequence number, 0 when none |
| `slot` | the request's slot, -1 when the span serves none or several |
| `start_ns`, `dur_ns` | nanoseconds on the host's steady clock |
| `args.a0`, `args.a1` | rows, misses, bytes, layer, position or another count the site gives |
| `card` | the card a GPU span ran on (`kernel`, `gpu.gap`, `layer`); absent on host spans |
| `flags` | `gpu`, `orphan`, `depth_overflow`, `truncated`, `explicit_parent` |

Host spans use `CLOCK_MONOTONIC`, the same clock as Python's `time.monotonic_ns()`. A request's span starts at the
arrival time the scheduler tagged the slot with, so it includes the wait for a slot.

## The hierarchy

    request                     arrival -> DONE, from engine_tag_request
    request.queue               arrival -> admit
    request.admit, request.tag  admit and the scheduler's tag
    request.submit, release     a plan queued, a slot freed
    plan                        one plan on the engine thread
      decode.setup              the slot resets and images before the plan
      decode.kv_need, kv_ahead  the KV pool's pages and what the cache takes
      io.pages                  the plan's page copies
      prompt.chunk, windows     measured leaves: one chunk, one read as windows
      decode.choose             the lookup and the step or round chosen
      decode.embed, ngram       the rows' embeddings and the n-gram rows
      decode.gpu, decode.split  a list's execution or its split parts
        cpu.expert, cpu.pool    the CPU's expert work, in a split part or the plan
      decode.kvs                the KV claims after a step
      decode.readback           the rows' candidates read back
      decode.sample             one row sampled
      decode.step, round, rounds  measured leaves: a step, a round, rounds
      decode.commit, commit.wait  the commit list submitted, then waited for
      decode.token              one sampled token, with its request and slot
      draft.begin, confirm, request, finish, retire
      draft.advance             the drafter's pass on the engine thread
        draft.dflash            the DFlash drafter's proposal
          df.plan, df.upload    the context planned and its features copied
          df.submit             the DFlash pass
            df.context.submit   each card's context list
            df.blocks.submit    each card's block list
            df.wait             the first host wait
            df.readback         the block's candidates read back
      draft.pass                measured leaf: sampling and the draft layer
      swap.round                measured leaf: a swap round after the plan
      swap.plan                 the model's swap round
        swap.apply, swap.start, swap.settle
          swap.bg, swap.choose, swap.fill, swap.release, swap.stage
        swap.evict.plan, swap.evict.fill, swap.evict.apply, swap.refill.plan
      io.experts.fetch, io.copies, io.vm, io.ring.*, io.state.*, io.page.*
        sync.layer            a layer's wait for the card's records
      card.reset, card.submit, card.wait  a part's event resets, its queue submission and the host's wait for its fence
      the launch's kernel name, then gpu.gap  each launch and the time to the next
      gpu.gap                   the time between two launches

A plan that names one tagged slot carries that `trace`; one that batches several carries `trace` 0 and, in `args`,
the slots it served. A kernel launch is not separable per request; per-token spans are.

## GPU time

Each launch's event is created in a pool with `ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP`, and
`zeEventQueryKernelTimestamp` gives its start and end after the fence. A kernel's span is that window on the card's
timer (`timer_hz`; [LEVEL_ZERO.md](measurements/LEVEL_ZERO.md)). A kernel timestamp holds the timer's low
`kernelTimestampValidBits` bits (`kernel_ts_mask`). The thread that synchronizes the list takes each value's run
nearest a reference read with `zeDeviceGetGlobalTimestamps` beside the steady clock after the fence, so a wrap
between launches does not move the span; a part emitted more than half the timer's period after it ran is too old to
place. A `gpu_clock` line records the timer and its error bound:

    {"event":"gpu_clock","card":0,"timer_hz":19200000,"mask":"0xffffffffffffffff","offset_ns":-1234,
     "error_ns":200,"source":"zeDeviceGetGlobalTimestamps"}

`gpu=pairs` emits one span per launch; launches keep the `together()` overlap. `gpu=layers` emits one span per layer
instead, from its first launch's start to its last launch's end.

A kernel's duration is the device's own execution window, not the host's submit time. The difference between them is
the `gpu.gap` spans, the host scopes around the list, and, in pairs mode, the wait between the parts of a split
list: a part's first launch to the previous part's last launch is a `gpu.gap` too.

`card.wait` and `gpu.gap` measure the same stall from the two sides: `card.wait` is the host's block in the card's
fence or queue, `gpu.gap` is the card idle over that window. A part whose `card.wait` ends long after its last kernel
waits on the driver; one whose `gpu.gap` opens after a completed `card.submit` waits on the host. Every part a card submits reaches
the profile, including the parts the host synchronized only through that card's last part.

## Sampled call stacks

Sampling starts when the model has loaded, so startup and load are not sampled. A sampler thread then sends `SIGPROF`
to each registered thread every 20 ms. The handler records the
interrupted PC and up to 64 return addresses with `_Unwind_Backtrace`; the writer resolves them with `dladdr` and
demangles C++ names. Each sample is one line:

    {"event":"sample","id":9060,"trace":7,"plan":55,"slot":-1,"tid":1,
     "stack":[{"pc":"0x55d0...","sym":"engine::qwen4exp::Model::step(...)"}, ...]}

Only dynamic symbols resolve. Static functions and inlined frames stay addresses; `addr2line -f -C -i -e
build/core/libengine.so` resolves them offline.

## The file

    {"event":"meta","schema":"c0ven.profile/1","created_ns":...,"pid":...,"version":"0.28.3","abi":27,
     "clock":"CLOCK_MONOTONIC","level":3,"gpu":2,"stacks":true,"slots":2,"cards":2}
    {"event":"thread","slot":1,"tid":4243,"name":"engine"}
    {"event":"span","id":17,"parent":9,"trace":7,"name":"matvec","cat":"kernel","tid":1,"plan":55,
     "slot":-1,"start_ns":1000000123,"dur_ns":4521,"args":{"a0":12,"a1":0}}
    {"event":"lost","tid":1,"first":901,"last":940,"count":40}
    {"event":"summary","spans":182344,"samples":2100,"dropped":40,"lost":0,"bytes":40123456,"files":1,
     "elapsed_ns":9500000000}

The writer never blocks the engine: a full ring drops the new record and writes a `lost` line with the id range. A
thread's ring holds 65,536 records. The `summary` counts what was written and lost.

## Reading it

    python -m tools.profile summary run.jsonl          # spans by category and name, self time, p50/p99
    python -m tools.profile chrome run.jsonl -o trace.json
    python -m tools.profile folded run.jsonl -o folded.txt
    python -m tools.profile artifacts run.jsonl        # summary.json, trace.json, folded.txt beside the input
    python -m tools.profile check run.jsonl            # exit 1 on a schema, id, parent or duration violation

`trace.json` opens in Perfetto or `chrome://tracing`; `folded.txt` feeds `flamegraph.pl` or `inferno`. All three are
derived from the same raw spans; self time is a span's duration less the union of its children's.

## Limits

- The profiler makes a run slower than an unprofiled build would be; use it to attribute time, not to claim a
  performance number. On 256 decode tokens it cost 5-10%
  ([MEASUREMENTS.md](measurements/MEASUREMENTS.md#2026-12-08-profile-overhead)).
- Host durations are `steady_clock` nanoseconds; each read costs about 20 ns (*estimate*: one `clock_gettime` through
  the vDSO, a cost the test machine has not measured). A span's start and end are separate reads, so nested spans
  agree to that cost.
- GPU spans are kernel-timestamp windows; the timer's tick and the host/device pairing at query time bound their
  absolute error, and the `gpu_clock` line records the timer's error bound.
- Sampled stacks miss frames the unwinder cannot walk and do not resolve static or inlined symbols.
