# Profiling

The engine writes a runtime profile every run: one JSONL file of hierarchical spans, each with an exact start and
duration, plus sampled C++ call stacks. Every plan is recorded in full: host work, each card's kernel launches and
the time between them.

This page holds the decisions and their reasons.

## Where it writes

The profiler is always on. `engine_open` starts it, `engine_close` stops it, and the core prints the file's path to
stderr. The path is `ENGINE_CACHE_DIR/profiles/c0ven-profile-<YYYYMMDD-HHMMSS-mmm>.jsonl` when that variable is set,
else `$TMPDIR/profiles/...`, else `/tmp/profiles/...`; the name holds the run's start time, and the `profiles` folder
is created when it is missing.

There are no switches. Every plan is recorded in full: host scopes, a timestamp pair around every kernel launch,
100 Hz stack samples. It cannot start later: recorded lists bake the timestamps and metadata at record time.

## What a span is

| Field | Meaning |
| --- | --- |
| `id` | `(thread slot << 48) | sequence`, unique in the file |
| `parent` | the enclosing span's `id`, 0 for a root |
| `trace` | the request's id, 0 for work that serves several requests or none |
| `name` | stable: `request`, `request.queue`, `plan`, `prompt.chunk`, `decode.step`, `decode.round`, `decode.token`, `layer`, `kernel:<ze name>`, `cpu.*`, `swap.round`, `io.*` |
| `cat` | `request`, `queue`, `plan`, `prompt`, `decode`, `draft`, `layer`, `kernel`, `copy`, `cpu.expert`, `cpu.pool`, `swap`, `io`, `ngram`, `load`, `sync`, `sample`, `gpu.gap` |
| `tid` | the profiler's thread slot, named by the file's `thread` line |
| `plan` | the plan's sequence number, 0 when none |
| `slot` | the request's slot, -1 when the span serves none or several |
| `start_ns`, `dur_ns` | nanoseconds on the host's steady clock |
| `args.a0`, `args.a1` | rows, misses, bytes, layer, position or another count the site gives |
| `flags` | `gpu`, `orphan`, `depth_overflow`, `truncated`, `explicit_parent` |

Host spans use `CLOCK_MONOTONIC`, the same clock as Python's `time.monotonic_ns()`. A request's span starts at the
arrival time the scheduler tagged the slot with, so it includes the wait for a slot.

## The hierarchy

    request                     arrival -> DONE, from engine_tag_request
    request.queue               arrival -> admit
    plan                        one plan on the engine thread
      prompt.chunk              one prompt path chunk, its measured window
      prompt.windows            a short piece read as decode windows
      decode.step               a decode step that verified no drafts
      decode.round(s)           a round or several slots' rounds
      draft.pass                sampling and the draft layer after a step or round
      swap.round                a swap round run after the plan
      kernel:<name>             each launch, under the plan that recorded the list
      gpu.gap                   the time between two launches
      cpu.expert, cpu.pool      the CPU's expert work and a pool worker's run
      decode.token              one sampled token, with its request and slot

A plan that names one tagged slot carries that `trace`; one that batches several carries `trace` 0 and, in `args`,
the slots it served. A kernel launch is not separable per request; per-token spans are.

## GPU time

Each card's global timestamp has a tick of about 52 ns (`timer_hz`, `timestamp_mask`;
[LEVEL_ZERO.md](measurements/LEVEL_ZERO.md)). A `gpu_clock` line gives the conversion and its error bound:

    {"event":"gpu_clock","card":0,"timer_hz":19200000,"mask":"0xffffffffffffffff","offset_ns":-1234,
     "error_ns":200,"source":"zeDeviceGetGlobalTimestamps"}

`gpu=pairs` writes a timestamp with `zeCommandListAppendWriteGlobalTimestamp` before and after every launch; a
kernel's span is the pair. This keeps each window attributable and therefore turns off `together()` overlap while
on. `gpu=layers` emits one span per layer instead, from its first launch's start to its last launch's end.

A kernel's duration is the device's own execution window, not the host's submit time. The difference between them is
the `gpu.gap` spans and the host scopes around the list.

## Sampled call stacks

Sampling starts when the model has loaded, so startup and load are not sampled. A sampler thread then sends `SIGPROF`
to each registered thread every 10 ms. The handler records the
interrupted PC and up to 64 return addresses with `_Unwind_Backtrace`; the writer resolves them with `dladdr` and
demangles C++ names. Each sample is one line:

    {"event":"sample","id":9060,"trace":7,"plan":55,"slot":-1,"tid":1,
     "stack":[{"pc":"0x55d0...","sym":"engine::qwen4exp::Model::step(...)"}, ...]}

Only dynamic symbols resolve. Static functions and inlined frames stay addresses; `addr2line -f -C -i -e
build/core/libengine.so` resolves them offline.

## The file

    {"event":"meta","schema":"c0ven.profile/1","created_ns":...,"pid":...,"version":"0.27.0","abi":24,
     "clock":"CLOCK_MONOTONIC","level":3,"gpu":2,"stacks":true,"slots":2,"cards":2}
    {"event":"thread","slot":1,"tid":4243,"name":"engine"}
    {"event":"span","id":17,"parent":9,"trace":7,"name":"kernel:matvec","cat":"kernel","tid":1,"plan":55,
     "slot":-1,"start_ns":1000000123,"dur_ns":4521,"args":{"a0":12,"a1":0}}
    {"event":"lost","tid":1,"first":901,"last":940,"count":40}
    {"event":"summary","spans":182344,"samples":2100,"dropped":40,"lost":0,"bytes":40123456,"files":1,
     "elapsed_ns":9500000000}

The writer never blocks the engine: a full ring drops the new record and writes a `lost` line with the id range. The
`summary` counts what was written and lost.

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
  performance number.
- `together()` overlap is off while recording GPU windows, so overlapped launches appear serialized.
- Host durations are `steady_clock` nanoseconds; each read costs about 20 ns. A span's start and end are separate
  reads, so nested spans agree to that cost.
- GPU durations carry the tick (52 ns) and the timestamp command's write latency; the `gpu_clock` line gives the
  calibration's error bound.
- Sampled stacks miss frames the unwinder cannot walk and do not resolve static or inlined symbols.
