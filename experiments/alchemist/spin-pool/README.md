# 热池自旋等待

路径：`experiments/alchemist/spin-pool/`。文件名：`core/util/alchemist/spin_pool.h`、`core/tests/alchemist/spin_pool_test.cpp`。方法或行数：`SpinPool`（`spin_pool.h:23`）的 `kSpinUs`（`spin_pool.h:47`）；`Pool` 的开关分支在 `core/util/parallel.cpp:40-47`、`parallel.cpp:90-107`。

优化前行为：`Pool::run` 每次 `make_shared<Job>`、加锁换 `job_`、`notify_all`，worker 算完回 `cv_.wait`；`Model::pool_`（`core/models/qwen4exp/model.cpp:233`）每层一次 run。优化后行为：绑核的热池改由 `SpinPool` 承接，worker 先自旋 500 µs 等下一代，run 走一个 `generation` 加一个下标计数，不分配、不唤醒仍在自旋的 worker。输出与 `runs_started()` 与上游一致，异常在池停止调用 f 之后抛给调用者（`spin_pool_test.cpp` 断言）。自旋要每个 worker 有自己的一核：`cpu_threads` 默认 16 在 12 核上建 15 个 worker，热池仍睡眠，`Pool` 启动时打印一行说明。

优化前耗时：48 次 run、每次 12 个约 5.8 µs 的任务，两次 run 间隔 100 µs 时每次 run 的交接与唤醒 17.3–18.4 µs。优化后耗时：同一模式 6.1–6.3 µs（2.8x）；间隔到 500 µs 仍是 6.4 µs，600 µs 起 worker 入睡，回到 16.4 µs，与上游同档。

## 测量

机器：Ryzen 9 5900X，12 核 24 线程，Linux 6.x，无卡参与。worker 绑到 11 个物理核（`cpus[1..11]`），调用线程不绑定，与引擎一致。

命令：`./build-haswell/core/tests/alchemist/spin_pool_test window`（`ALCHEMIST_PREF_ON` 未设置）。

| run 间隔 | SpinPool µs/次 | Pool（上游，睡眠）µs/次 | 比值 |
|---|---|---|---|
| 0 µs | 7.6 | 13.4 | 1.8x |
| 100 µs | 6.3 | 17.7 | 2.8x |
| 200 µs | 6.1 | 17.0 | 2.8x |
| 300 µs | 6.3 | 16.9 | 2.7x |
| 400 µs | 6.5 | 17.0 | 2.6x |
| 500 µs | 6.4 | 18.4 | 2.9x |
| 600 µs | 16.4 | 19.5 | 1.2x |
| 800 µs | 16.6 | 19.9 | 1.2x |

数字是 `(48 次 run 的墙钟 − 48 × gap) / 48`，取 7 轮的最小值：本机还有别的负载，偶尔延迟一个线程，那不是池有核可用时的成本。每次 run 12 个任务，每个任务是 4096 次浮点乘加的循环。

## 整步（gap 里有事做）

池自己的开销只是一个窗口的数字。这一段把 gap 换成真实的宿主工作：每层 4 MB 的 memcpy（提交与搬运的量级），
调用线程不绑核，48 层，取 5 轮最小值。

| gap | 睡眠池 | 自旋池 |
|---|---|---|
| 0 µs | 7.39 ms | 3.92 ms（1.9x） |
| 100 µs | 9.43 ms | 8.70 ms（1.08x） |
| 300 µs | 19.00 ms | 18.43 ms（1.03x） |
| 700 µs | 38.38 ms | 38.38 ms（1.00x） |

在窗口内仍是净收益，超出窗口是平手，不是净损失：自旋的 worker 在 gap 里占着 11 个核，但调用线程的拷贝没有被
拖慢到抵掉它。注意这条测量的条件是「调用线程不绑核」；把调用线程绑到 `cpus[0]`、同时池的 worker 也绑在
`cpus[1..11]` 时，睡眠池的 worker 反而抢不到核，唤醒退化到 74 µs/次，整步结果失真，不能这样测。

## 未证实之处

- **层间隔未测。** decode 每步 48 层，每层一次 `compute_many`；两次 run 的间隔是这一层卡上工作的时间减去 CPU 侧的时间，没有 trace 就不能确定它是否落在 500 µs 以内。27 tok/s 时一层的墙钟约 0.77 ms，若 CPU 侧占 0.3 ms，间隔约 0.47 ms，仍在窗口内；若 CPU 侧占得更少，间隔会超出窗口，收益为 0，但不会更慢（500 µs 之后与上游同档）。
- **端到端 tok/s 未测。** 本次会话没有模型文件与卡（`FLASH_MODEL_DIR` 未设置，沙箱没有 `/dev/dri`），`bench-decode` 跑不了。需要按 [ADR-0016](../../../docs/adr/0016-how-a-change-is-judged.md) 的 ABBA 顺序在宿主机上补测。
- **一个被推迟的 worker 会推迟这次 run。** `remaining_` 计的是线程数（`spin_pool.h:157`），run 要等每个 worker 都进过一次，才能确定 `fn` 不在任何 worker 手里；上游只等最后一个下标跑完。调度器把某个绑核 worker 换出去时，这一层会等它回来。换回「只等下标跑完」需要每次 run 一份任务对象（上游正因如此每次分配一个 `shared_ptr<Job>`），与本次去分配的目标相抵，所以保留并在 `spin_pool.h` 的文件头写明。
- `docs/measurements/MEASUREMENTS.md` 的记录来自另一台机器（7945HX、B60），本机数字没有加进去。
