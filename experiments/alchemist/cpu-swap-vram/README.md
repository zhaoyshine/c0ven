# 交换降频与交换池单线程

路径：`experiments/alchemist/cpu-swap-vram/`。文件名：`bench.py`、`start.sh`。方法或行数：`swap_cadence_due`（`core/models/qwen4exp/alchemist/swap_tuning.h:12`）的 `kSwapMinPlans` 16、`kSwapMaxPlans` 32；`swap_pool_`（`core/models/qwen4exp/swap.cpp:230`）1 个工作线程。

优化前行为：单写者每 4 个 plan 一轮，至多每 16 个；交换池 3 个工作线程。优化后行为：单写者每 16 个 plan 一轮，至多每 32 个，多写者每 32 个；交换池 1 个工作线程。

优化前耗时：生产构建 512 token decode 45.41 tok/s（6 次，40.98–48.15），草案接受 1.806 次/run。优化后耗时：58.14 tok/s（6 次，53.00–61.96），1.938 次/run。profiler 构建：`swap.round` 2.23 → 0.55 ms/步，引擎线程 `cpu.pool` 8.97 → 8.30 ms/步，交换轮数（5 次 run 合计）386 → 103。

## 测量

固定 prompt（`csv-warm`、`csv-ab-0..2`），512 token，双 A770，`ENGINE_NO_P2P=1`，`ALCHEMIST_PREF_ON=1`。

生产构建（`opt/alchemist-wt-spin/build`，无 profiler），两臂交替 ABBA，每次服务起 3 run：

| 臂 | tok/s（6 次） | 中位 |
| --- | --- | ---: |
| 4/16，3 workers | 44.98 48.15 45.83 40.98 41.95 46.85 | 45.41 |
| 16/32，1 worker | 53.00 61.96 58.01 54.31 61.29 58.28 | 58.14 |

profiler 构建（`prof/alchemist-decode` 合入 PR 26、PR 27 与本次改动），5 run 取中位：

| 配置 | tok/s（5 次） | 中位 | `swap.round` ms/步 | 轮数 | misses/行 | `cpu.pool` ms/步 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4/16，3 workers | 43.5 46.2 45.2 43.7 38.5 | 43.7 | 2.23 | 386 | 42.8 | 8.97 |
| 16/32，3 workers | 43.4 48.1 50.7 47.0 47.0 | 47.0 | 0.55 | 103 | 65.6 | 8.30 |

ABBA（profiler 构建，每臂 3 次×2）：

- 交换池 3 → 1：47.97 → 49.98 tok/s 中位（47.3 → 50.6 均值）。

## 未接线

- 每轮 swap 数 64 → 16 或 32：45.7/47.4 vs 48.6 tok/s 中位，misses/行 139/116 vs 83；保持 64（随机 prompt，各 3 次）。
- 每轮 swap 数 64 → 24：未单独测过；16 与 32 都低于 64，故保持 64。
- 严格门槛 2.0/1.5+1 → 4.0/2.0+2：ABBA 50.53 → 49.98 中位，无收益，保持 2.0/1.5+1。
- 交换线程 nice 10 并绑到热池留给引擎线程的核：50.2 → 50.7 中位（5 次），1% 内；且交换池的 worker 仍由引擎线程创建、nice 0 不绑核，改的只是发起线程，不接线。
- DFlash 五层投影转 Q8_0：专家缓存 188 → 193，misses/行 71.5 → 59.4；草案接受 1.831 → 1.633 次/run（−10.8%），超过 2% 门限，tok/s 50.2 → 50.7 在噪声内。降精度换不到速率，不接线。
- `kDflashDrafts` 5 → 4 或 3：接受 1.644/1.477 次/run，tok/s 47.5/47.1 vs 50.2；保持 5。
