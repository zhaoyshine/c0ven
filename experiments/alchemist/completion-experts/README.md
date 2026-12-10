# 专家 down 按完成序推进（负优化）

路径：`experiments/alchemist/completion-experts/`。文件名：`core/cpu/alchemist/completion_experts.h`、`core/tests/alchemist/cpu_experts_completion_test.cpp`。方法或行数：`completion_run`（`completion_experts.h:27`）；`compute_many` 的开关分支在 `core/cpu/experts.cpp:268-273`。

优化前行为：`compute_many` 的 `hr != 0` 路径是一个 pool job，`[0, ngu)` 跑 gate/up，其后的 down 任务自旋等 `gu_done == ngu`，即等所有专家的 gate/up 都做完。优化后行为：同一个 pool job，`[0, ngu)` 仍是 gate/up，其后每个（专家完成序, 行 tile）一个任务，某专家的 gate/up 全部做完就放行它自己的 down，行 tile 的最后一个任务按 job 序把各专家的结果归约进 y。输出与上游逐位相同（`cpu_experts_test` 的全部用例在开关两侧逐行一致，`cpu_experts_completion_test` 断言 `compute_many == compute` 与 `runs_started()` 为 1）。

优化前耗时：12 线程、6 个 miss 专家、E 2560、F 640、gate/up IQ3_S、down IQ4_NL、6 组权重轮转（冷读）时，每层 miss 一次 0.29 ms（1 token）/ 0.84 ms（6 token）。优化后耗时：0.27–0.29 ms（1 token）/ 0.78–0.80 ms（6 token）。

## 测量

机器：Ryzen 9 5900X，12 核 24 线程。worker 绑 11 个物理核（`Pool(11, true)`，12 线程），调用线程不绑定。

命令：`ALCHEMIST_PREF_ON=0|1 ./build-haswell/core/tests/alchemist/cpu_experts_completion_test`，ABBA 顺序跑 3 轮，每档 5 次取最小。

| 形状 | 上游（0） | 完成序（1） | 比值 |
|---|---|---|---|
| 6 专家 × 1 token，热 | 0.27–0.29 ms | 0.27–0.30 ms | 1.00x |
| 6 专家 × 1 token，冷 | 0.28–0.30 ms | 0.26–0.32 ms | 1.00x |
| 6 专家 × 6 token，热 | 0.79–0.85 ms | 0.80–0.84 ms | 0.98–1.00x |
| 6 专家 × 6 token，冷 | 0.83–0.85 ms | 0.78–0.80 ms | 1.05x |

## 为什么没收益

- **gate/up 只占这一层 CPU 侧工作的一小部分。** 6 个专家、E 2560、F 640 时，gate 与 up 是 6 × 2 × 640 × 2560 项乘积，down 是 6 × 2560 × 640 × token 数；1 token 时两者相当，6 token 时 down 是 gate/up 的 3 倍。全局 barrier 的长尾上限就是 gate/up 那一段的最后一个任务，实测约 7%，而模型里 `4 核空等` 的假设把 gate/up 当成了主要工作量。
- **分成更细的 down 任务要付原子与等待。** down 任务从 80 个变成 480 个，每个都做一次 `tile_left` 递减，等 `ready[k]` 的线程空转；1 token 时多出来的开销把长尾的收益吃掉（表中 1 token 为 0）。
- **6 token 的 5% 在 ABBA 的离散范围内。** 上游臂自身在 0.78–0.85 ms 之间摆动，5% 小于这个范围，按 [ADR-0016](../../../docs/adr/0016-how-a-change-is-judged.md) 判不出。

## 未做与待定

- 端到端 tok/s 未测：本次会话没有模型文件与卡（`FLASH_MODEL_DIR` 未设置，沙箱没有 `/dev/dri`）。
- `cpu_experts_completion_test` 的性能段只断言「池比单线程快 2.5x」（`cpu_experts_completion_test.cpp:359`），它证明池在工作，**不证明本改动比上游快**；`Pool(0)` 与 `Pool(11)` 在同一个开关下走同一条路径。要断言比上游快，得在同一进程里同时可调用两条路径，或按 ADR-0016 做跨进程 ABBA，并把期望值写进断言。
- 分支 `perf/alchemist-completion-experts` 保留为 draft：逐位一致成立，但按上表不满足「更快」的验收项。
