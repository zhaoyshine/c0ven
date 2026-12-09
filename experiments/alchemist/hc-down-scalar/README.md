# hc_down 标量路径实验

验证 `common.cl` 的 `mv_xmx_bf16` 在 hc_down 形状（N=324，K=10240，bf16，ksplit=8，grid 21，local 128，mode=1，scale=0.25，post_rows=320）之外能否找到逐位一致且更快的实现。生产路径 p50 约 136 µs/次，decode 占 26.9 s / 104 s，带宽约 48 GB/s（卡 455 GB/s）。

测量条件：双 A770，`ENGINE_NO_P2P=1`，运行时内核二进制 12.55.8。所有正确性比较为 `y`（fp32）与 `yb`（bf16）的 `memcmp`。

## 变体

| 变体 | 模块 / 内核 | 机制 | 逐位预期 |
|---|---|---|---|
| production | `common` / `mv_xmx_bf16` | 参考 | — |
| dpas k8 | `hc_down_dpas` / `hc_down_dpas` | 生产内核逐行拷贝，ksplit 可变 | 相同 |
| v1 pipe1/2/4 | `hc_down_v1_p{1,2,4}` / `hc_down_v1` | `xmx_load_b` 提前 1/2/4 个 k-step，DPAS 顺序不变 | 相同 |
| v2 k16/k32 | `hc_down_dpas`，ksplit 16/32 | 更多 K 切分，求和分组改变 | 不同，仅测占用率余量 |
| v3 scalar | `hc_down_v3` / `hc_down_v3` + `hc_down_part_reduce` | 每 (row, slice) 一线程，1280 项按 k 顺序串行 `fma` | 仅当 DPAS 的 16 项 dot 是串行 FMA 链 |
| v4 seq/tree/quad/8x8 | `hc_down_v4_{seq,tree,quad,8x8}` / `hc_down_v4` + `hc_down_part_reduce` | 每 (row, slice) 一个 16-lane 子组，每个 16 值块按候选顺序归约后累加 | 4 种顺序中至多一种 |
| v5 packed | `hc_down_v5` / `hc_down_v5` | 生产内核，B tile 改从预打包 SoA 用 `intel_sub_group_block_read8` 读 | 相同 |

V4 的四种归约顺序：`seq` 为 0..15 串行；`tree` 为 `xor 1/2/4/8` 的二叉归约；`quad` 为 4 个部分和（步长 4 串行）再二叉合并；`8x8` 为两个 8 项串行半和再相加。V3 与 V4 的部分和按 q=0..7 顺序合并，再走 production 的 scale/silu/yb。

测试只把 production 拷贝、v1、v5 的差异判为失败；v2/v3/v4 的差异打印计数、最大 ULP 与该变体耗时，用于判断哪种求和顺序能复现 DPAS 位。

## 实测

双 A770 单卡运行，`ENGINE_NO_P2P=1`，12.55.8 内核。本测试单独启动时 production p50 约 50.5 µs（ntok=1）/95.8 µs（ntok=8）；decode profile 的 136 µs 含并发争用。

| 变体 | ntok=1 逐位 | ntok=1 µs | 加速 | ntok=8 逐位 | ntok=8 µs | 加速 |
|---|---|---|---|---|---|---|
| production | — | 50.53 | 1.00x | — | 95.78 | 1.00x |
| dpas k8 | 相同 | 50.63 | 1.00x | 相同 | 96.67 | 0.99x |
| v1 pipe1 | 相同 | 55.19 | 0.92x | 相同 | 98.76 | 0.97x |
| v1 pipe2 | 相同 | 59.85 | 0.84x | 相同 | 105.61 | 0.91x |
| v1 pipe4 | 相同 | 112.94 | 0.45x | 相同 | 182.58 | 0.52x |
| v2 k16 | 不同（ulp 769，yb 相同） | 27.67 | 1.83x | 不同（ulp 3386，yb 相同） | 62.55 | 1.53x |
| v2 k32 | 不同（ulp 256，yb 相同） | 17.32 | 2.92x | 不同（ulp 4218，yb 1 个） | 44.07 | 2.17x |
| v3 scalar | 不同（ulp 4099，yb 相同） | 289.17 | 0.17x | 不同（ulp 6646，yb 相同） | 1370.37 | 0.07x |
| v4 seq | 不同（ulp 3074，yb 相同） | 59.52 | 0.85x | 不同（ulp 3074，yb 相同） | 303.86 | 0.32x |
| v4 tree | 不同（ulp 2049，yb 相同） | 53.55 | 0.94x | 不同（ulp 2049，yb 相同） | 257.58 | 0.37x |
| v4 quad | 不同（ulp 2049，yb 相同） | 54.23 | 0.93x | 不同（ulp 2556，yb 相同） | 268.87 | 0.36x |
| v4 8x8 | 不同（ulp 3074，yb 相同） | 56.11 | 0.90x | 不同（ulp 3074，yb 相同） | 273.67 | 0.35x |
| v5 packed | 相同 | 47.64 | 1.06x | 相同 | 92.90 | 1.03x |

结论：

- 预读 B tile 保持逐位，但不更快；DPAS 顺序不变时提前加载没有收益。
- ksplit 16/32 是本形状的占用率余量：快 1.5–2.9x，但 q 分组改变，不能逐位落地。
- 四种标量 16 项归约顺序都复现不了 DPAS 的位：`yb`（bf16）全部相同，`y` 低位差 2k–6.6k ULP。硬件 DPAS 的 16 项 dot 不是串行 FMA 链，也不是这几种树形顺序；标量路径不能按项目规则替换生产内核。
- V5 用预打包 SoA + `intel_sub_group_block_read8` 保持逐位，快 3–6%，但需要额外 6.6 MB 打包权重与一次打包步骤。


## 端到端

生产 `common` 模块的 ksplit=16 检查在 `hc_ks16_prod_test.cpp`（`hc_ks16.h` 是 worktree 的门开关；启动从 `8u`/local 128 改为 `16u`/local 256）：ntok=1 54.88 → 29.83 µs（1.84x），ntok=8 95.94 → 61.13 µs（1.57x）；`yb` 逐位相同，`y` 最大差 769/3386 ULP。

decode 下（双 A770，`ENGINE_NO_P2P=1`，deterministic）同一次启动的记录窗口只 101.3 → 80.1 µs（1.26x），hc_down 约占每卡步时 22%，净收益约 4.5%。两次 `bench-decode` 为 22.4 → 23.3 和 22.2 tok/s（基线 22.4），在 ±5% 运行噪声内，端到端无稳定增益；5/5 轮对话文本与基线不同：4 个 inject logits 的 fp32 差 1–2 ULP，经 MoE 路由放大。非逐位，未落地。

## 参考

- inferzero `zero/kernels/ops_flashnext.cl:877` `hc_down1`：同 324x10240，每 (row, K-slice) 一个 16-lane 子组，8 个 1280 切片，B60 上 32.7 µs。
- Aila `perf/qwen4exp/HcDecodeVariant.cpp:39-100`、`docs/Qwen38FlashNext_A770_Handoff.md:155`：每子组一行、vec8 加载、预读深度 1..4，HC down WG64/128 严格逐位。
- XeStrata `src/kernels/xe/bf16_gemv.cpp:238-286`：32-lane 子组、128-bit 加载、双累加器。
- llama.cpp `ggml/src/ggml-sycl/dmmv.cpp:42,244`：每 16-lane 子组一行，不走 XMX。

## 接入

实验文件不加入构建目标。集成需要两处：

```cmake
include(${CMAKE_SOURCE_DIR}/experiments/alchemist/hc-down-scalar/hc_down_scalar.cmake)
engine_test(hc_down_scalar_test GPU SOURCES ${CMAKE_SOURCE_DIR}/experiments/alchemist/hc-down-scalar/hc_down_scalar_test.cpp)
```

第一行放在 `kernels/CMakeLists.txt` 中 `engine_add_kernel_module` 已定义之后，第二行放在 `core/tests/CMakeLists.txt`。运行：

```sh
ENGINE_NO_P2P=1 ctest -R hc_down_scalar_test --output-on-failure
```

测试输出每个 ntok（1、8）的变体表：逐位结果、中位耗时（immediate list，64 次 × 7 组取中位）、相对 production 的加速比。
