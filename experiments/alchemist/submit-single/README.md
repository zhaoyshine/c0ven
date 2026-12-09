# submit-single

## 目的

测量 decode split 循环的提交开销：每卡 49 个 part，每步约 98 次 `zeCommandQueueExecuteCommandLists`。比较单 list 加事件、独立提交线程、预提交深度和 raw 多 list 提交。合成负载只测量提交与等待的固定成本，真实驱动停顿以 profile 为准。

## 测量条件

- 双 A770（IP 12.55.8），`ENGINE_NO_P2P=1`，Release 构建。
- 2 卡 × 49 part × 28 次 `smoke` 启动 = 1372 次启动/卡/步。list 只录制一次，随后重复 100 步以上。
- 默认 20 步 × 5 次重复，CPU 工作 100 µs/part，共 part 0..47 的 48 段（约 4.81 ms/步）。
- 每步开始用立即 list 清零输出，结束后回读并逐值核对 `i + bias`；清零与回读不计入 wall。
- 每次提交用 `steady_clock` 计时。p50/p99/max 为全部提交调用的合并分位；其余为每步统计量在所有步上的中位数。
- `overlap = clamp(cpu - max(0, wall - base), 0, cpu)`，`base` 为同一变体在 CPU=0 下 5 步的 wall 中位数。它估计未增加 wall 的 CPU 工作。
- V2 的 waits 同时计 worker 的 fence 等待和主线程的 event 等待，因此为 196；其余变体为 98。

## 变体

| 变体 | 改动 |
| --- | --- |
| V0 | 每卡 49 个独立 part list；先提交 part mi+2，再同步 part mi。 |
| V0u | 上游 `split_decode.h` 的顺序：先同步 part mi，再提交 part mi+2。 |
| V1 | 每卡每步一个 regular list，每个 part 边界 signal 一个 host-visible event，`execute()` 提交一次；主机逐个 `zeEventHostSynchronize`，两次等待之间做 CPU 工作。 |
| V2 | 每卡一个 worker 线程，独占该卡的 V0 list 并提交；主线程等待 worker 的完成 event 并做同样的 CPU 工作。list 始终只由一个线程调用（ADR-0077）。 |
| V3 | V0 的预提交深度改为 3：先提交 part mi+3，再同步 part mi。 |
| V4 | 直接用 `zeCommandQueueExecuteCommandLists`，每次调用提交 7 个 part list（`numCommandLists=7`），共 14 次/步；每个 part list 末尾 signal event，主机按 event 等待。 |

V0 采用先提交后同步的顺序。上游 `core/models/qwen4exp/split_decode.h:75-81` 实际是先 `synchronize_part(mi)` 再 `execute_part(mi+2)`，所以另记 V0u 作为对照。

## 接线与运行

集成方在 `core/tests/CMakeLists.txt` 增加一行（本改动不改构建）：

```cmake
engine_test(submit_single_test GPU SOURCES ${CMAKE_SOURCE_DIR}/experiments/alchemist/submit-single/submit_single_test.cpp)
```

运行：

```sh
ENGINE_NO_P2P=1 ./submit_single_test [steps] [cpu_us] [reps]
```

默认 `20 100 5`。少于两张卡时返回 77 跳过。

## 参考设计

- Aila `src/models/Qwen4ExpL0Decode.cpp:889-908`：整个 token 的 48 层录进一个 `full_cl`，在 `:1305-1315` 一次 `zeCommandQueueExecuteCommandLists` 提交；A770 上声称 +28–35% tok/s。
- inferzero `zero/clrt.h:320-334`：ARC_BATCH 把 kernel 录进 regular list 再整表回放，Pro B60 上 700 个小 kernel 从逐个提交 2.56 µs/个降到 0.66 µs/个。

## 预期与实测

预期：V1 把每步 98 次提交降到 2 次（每卡 1 次），停顿暴露随调用次数增加；单次调用越慢，收益越大。

默认参数实测（双卡，5 次重复，表中为每步中位数；p50/p99/max 为全部调用合并分位）：

| 变体 | submits | wall ms | base ms | submit sum ms | p50 us | p99 us | max us | >1ms | waits | cpu ms | overlap ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 98 | 5.068 | 2.171 | 0.200 | 1.95 | 5.19 | 22.67 | 0 | 98 | 4.810 | 1.913 |
| V0u | 98 | 5.071 | 2.173 | 0.199 | 1.95 | 5.18 | 62.02 | 0 | 98 | 4.810 | 1.911 |
| V1 | 2 | 4.882 | 1.764 | 0.005 | 3.00 | 8.44 | 11.62 | 0 | 98 | 4.809 | 1.692 |
| V2 | 98 | 4.887 | 2.186 | 0.214 | 2.08 | 6.17 | 13.50 | 0 | 196 | 4.809 | 2.107 |
| V3 | 98 | 5.066 | 2.172 | 0.201 | 1.96 | 5.25 | 14.14 | 0 | 98 | 4.809 | 1.916 |
| V4 | 14 | 4.913 | 2.025 | 0.063 | 4.44 | 8.71 | 13.20 | 0 | 98 | 4.809 | 1.921 |

- 合成条件没有任何 ≥1 ms 提交。V1 相对 V0 的 wall 降低 3.7%（5.068 → 4.882 ms），无 CPU 的 base 降低 18.7%（2.171 → 1.764 ms）；提交调用 98 → 2。
- V2 提交次数仍是 98，但提交移到 worker 后 wall 与 V1 相同（4.887 ms），说明主机侧提交成本被 CPU 工作覆盖。
- V4 每次提交 7 个 list：14 次提交，wall 4.913 ms，介于 V1 和 V0 之间。
- V0u 与 V0 在合成负载下无差别；真实驱动停顿下两者的差别由 profile 判断。
- 本机没有复现真实 decode 中 1,129 次 ≥1 ms、单次最高 0.597 s 的提交停顿；合成结果的差异只来自固定调用成本。
- 上表在修正 `smoke` 启动几何之前测得（原为每 part 64×64 个工作项，现为 64 个）；提交与等待的结论不变，耗时以 `core/tests/alchemist/list_shared_perf_test.cpp` 为准。

## profile 脚本

```sh
python3 experiments/alchemist/submit-single/submit_profile.py <profile.jsonl> [更多分片] \
  [--bucket-ms 500] [--big-ms 1]
```

单遍流式读取，输出：

- `card.submit` 的 count/sum/mean/p50/p99/max，以及每卡 count/sum。
- `card.submit >= --big-ms` 的 count/sum/占比，按 `--bucket-ms` 时间桶的 count/sum，按 parent span 名的 count/sum。
- `gpu.gap` 的总 count/sum，每卡 count/sum；`gpu.gap >= --big-ms` 的 count/sum。
- 这些大 gap 与 `card.submit` ∪ `cpu.expert` ∪ `cpu.pool` 的 union overlap，以及分别与三类的 overlap；每卡的大 gap 数与 overlap。

本机 profile（`c0ven-profile-20261209-145549-369.jsonl`，5,903,047 spans，24.5 s）复现：

- `card.submit` 105,356 次，29.393 s，p50 8.57 µs，p99 19.294 ms，max 597.008 ms。
- ≥1 ms 的提交 1,129 次，27.872 s，占提交总时间 94.8%；parent 为 `decode.split` 1,110 次（25.612 s）、`df.submit` 8 次（1.066 s）、`(root)` 2 次（1.168 s）、`decode.commit` 4 次、`plan` 2 次；另有 3 次提交的 parent span 未在文件中出现（同一个 id）。
- `gpu.gap` 2,761,805 个，75.361 s；卡 0 37.353 s，卡 1 38.008 s。
- ≥1 ms 的 gap 4,796 个，58.436 s；union overlap 58.207 s（99.6%）；其中 `card.submit` 50.908 s、`cpu.expert` 6.320 s、`cpu.pool` 8.036 s。卡 0 大 gap 28.679 s / overlap 28.611 s，卡 1 29.757 s / 29.597 s。

## 限制

- 合成 `smoke` 内核和合成 CPU 工作不能复现真实驱动的提交停顿；V0/V1 的真实差值要在 decode profile 上量。
- `smoke` 每次只写 64 个值，part 的执行时间远小于生产；CPU 工作与设备执行的比例可调（`cpu_us` 参数）。
- profile 脚本的 overlap 依赖 profile 把 GPU 时间戳锚定到 host steady clock；跨时钟误差由每张卡的 `gpu_clock` 行给出。

## 文件

- `submit_single_test.cpp`：2 卡合成 harness，V0/V0u/V1/V2/V3/V4，输出校验与统计。
- `submit_profile.py`：profile JSONL 流式测量。
