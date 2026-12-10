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
| ks hpg | 不同（见下节） | 5.49 | 9.20x | 不同（yb 1 个） | 18.45 | 5.20x |
| hybrid | 注入行相同 | 57.48 | 0.88x | 注入行相同 | 112.24 | 0.85x |

结论：

- 预读 B tile 保持逐位，但不更快；DPAS 顺序不变时提前加载没有收益。
- ksplit 16/32 是本形状的占用率余量：快 1.5–2.9x，但 q 分组改变，不能逐位落地。
- 四种标量 16 项归约顺序都复现不了 DPAS 的位：`yb`（bf16）全部相同，`y` 低位差 2k–6.6k ULP。硬件 DPAS 的 16 项 dot 不是串行 FMA 链，也不是这几种树形顺序；标量路径不能按项目规则替换生产内核。
- V5 用预打包 SoA + `intel_sub_group_block_read8` 保持逐位，快 3–6%，但需要额外 6.6 MB 打包权重与一次打包步骤。

## 标量 GEMV（main-alchemist 的 mv_bf16_ks_hpg）

`hc_down_ks.cl` 原样拷贝 main-alchemist `kernels/common.cl:231` 的 `mv_bf16_ks_hpg`：每行一个 256 线程工作组，K 切 8 给 8 个 16-lane 子组，子组内每 lane 按 8 值块累加、`sg_sum` 归约，8 个切片按 q 顺序相加。启动与 production 相同（N=324、K=10240、ksplit=8、local=128、mode=silu、scale=0.25、post=320、yb）。

同一进程 64 次 × 7 组取中位；时钟噪声大，比值取自同一轮：

| ntok | production µs | ks µs | 加速 | down 行位差 | 注入行位差 | yb 差 |
|---|---|---|---|---|---|---|
| 1 | 50.52 | 5.49 | 9.20x | 248/320，最大 1282 ULP | 3/4，最大 12 ULP | 0 |
| 2 | 57.05 | 7.42 | 7.69x | 497/640，最大 1545 | 7/8，最大 12 | 0 |
| 8 | 95.84 | 18.45 | 5.20x | 2004/2560，最大 2748 | 25/32，最大 56 | 1 |
| 16 | 177.82 | 35.22 | 5.05x | 4036/5120，最大 2748 | 55/64，最大 80 | 1 |

32 批 × 8 行随机激活（81920 个 down 值）：down 行 64882 个不同，yb 翻转 23 个（15/32 批），注入行 903/1024 个不同、最大 6144 ULP。

与 long double 精确和对比（ntok=1，16 批随机激活 × 324 列，raw sums，mode=0、scale=1、post_rows=0）：production RMS 1.284e-6、最大 5.405e-6、最大相对 4.35e-4、正确舍入 593/5184；ks hpg RMS 4.87e-7、最大 2.553e-6、最大相对 3.42e-4、正确舍入 1304/5184。标量路径的 RMS 与最大误差更小，正确舍入约为 DPAS 的 2.2 倍；两者 4590/5184 个值不同，最大 3072 ULP。

真实数据（`HC_REAL_GGUF` 指向模型第一分片）：权重取 `blk.L.hc_attn_down.weight` 与 `hc_attn_inject.weight`；激活取 layer 0 的真输入——16 个 prompt token 的 embedding 经 `hc_init` + `rms_norm`（真 `hc_attn_norm.weight`）得到；其它层复用这 16 行作为真残差流样本。同口径对 long double：

| 层 | production RMS / 最大相对 / 正确舍入 | ks hpg RMS / 最大相对 / 正确舍入 |
|---|---|---|
| 0 | 4.96e-6 / 4.51e-5 / 1206 | 1.67e-6 / 3.76e-6 / 2769 |
| 1 | 5.19e-6 / 1.53e-3 / 505 | 1.33e-6 / 6.57e-4 / 1266 |
| 24 | 1.96e-6 / 3.54e-4 / 678 | 7.02e-7 / 5.36e-5 / 1606 |
| 47 | 1.82e-6 / 2.89e-3 / 530 | 6.69e-7 / 4.52e-4 / 1272 |

标量路径在四层上 RMS 低 2.7–3.9x、最大误差低 4–10x、正确舍入多 1.9–2.5x；位差仍在（ntok=8 时 yb 2 个，sweep 32/81920，注入行最大 6 ULP）。

消费面：`card.inj[i]` 的前 320 行 fp32 无读取方；下游只读 `lrb16`（320 行 bf16）与 `inj[i] + hc_lr` 的 4 个注入行。逐位落地要求 yb 与 4 个注入行同时一致。

用 production 的 XMX 内核只算 4 个注入行（`inj xmx`）：ntok=1 51.07 µs、ntok=8 91.81 µs，与 N=324 的 50.52/95.84 µs 基本相同。DPAS 链的 80 步延迟与 N 无关；hybrid（标量算 320 行 + XMX 算注入行）为 0.85–0.88x。注入行与 yb 的回退都不能靠 XMX 子启动。

`experiments/alchemist/dpas-order/` 的 85 种候选求和结构最高命中 59.44%，不是简单 fp32 顺序、正确舍入和或 24–32 位定点累加。标量路径不能逐位复现 DPAS。


## 其余 14 个 BF16 乘积与 hc_up_mix

`hc_hpg_shapes_test.cpp` 把生产内核推到 decode 步、DFlash 与 MTP 的 14 个乘积上，加上 hc_up_mix：`mv_bf16_ks_hpg`（rows ≤ 1024）与 `mv_bf16_hpg`（rows > 1024，两行一个子组、整个 K 在 lane 上），源码是 `kernels/models/qwen4exp/alchemist/bf16_hpg.cl`，步宽 ≤ 8 用 `qwen4exp_bf16_hpg_r8`（`-DSTEP_ROWS=8`），其余用 `qwen4exp_bf16_hpg`；`hc_up_mix_hpg.cl` 在本实验里以 `hc_up_hpg_probe` 编译。

计时为 regular list 20 次一组、5 轮 ABBA 取中位（暖），以及每次启动前一次 64 MB 拷贝（冷）后 5 次取最小；双 A770 单卡，`ENGINE_NO_P2P=1`，12.55.8。加速比相对 `mv_xmx_bf16`（`hc_up_mix` 相对 `hc_up_mix_xmx`），production 用调用点自己的参数（hc_down 的 ksplit=8）。

| 形状 | rows × K | 暖 T=1 | 暖 T=8 | 暖 T=16 | 冷 T=1 | 冷 T=16 | 生产 RMS | 标量 RMS |
|---|---|---|---|---|---|---|---|---|
| hc_down | 324×10240 | 12.16x | 8.83x | 9.67x | 5.16x | 7.20x | 1.816e-06 | 4.624e-07 |
| router | 513×2560 | 6.00x | 4.45x | 5.04x | 5.24x | 3.76x | 3.517e-07 | 1.624e-07 |
| ab | 48×2560 | 2.81x | 2.60x | 3.36x | 3.97x | 3.34x | 1.771e-07 | 2.221e-07 |
| idx_w | 640×2560 | 5.69x | 4.45x | 4.97x | 4.84x | 4.09x | 4.507e-07 | 2.044e-07 |
| df_akp | 640×2560 | 5.67x | 4.43x | 4.98x | 4.79x | 4.00x | 5.642e-07 | 1.657e-07 |
| df_mkp | 640×2560 | 5.67x | 4.38x | 4.99x | 4.72x | 4.02x | 5.120e-07 | 2.111e-07 |
| df_kv | 1024×2560 | 4.29x | 4.10x | 4.65x | 3.61x | 3.91x | 3.912e-07 | 1.879e-07 |
| ple_k | 10240×2560 | 1.02x | 1.35x | 1.21x | 1.27x | 1.61x | 3.771e-07 | 1.914e-07 |
| ple_v | 2560×2560 | 4.47x | 2.76x | 2.46x | 2.30x | 1.52x | 2.940e-07 | 2.062e-07 |
| df_fc | 2560×12800 | 1.89x | 2.13x | 2.11x | 2.01x | 2.11x | 1.894e-06 | 1.374e-06 |
| df_qkv | 3072×2560 | 3.91x | 2.64x | 2.45x | 1.98x | 1.43x | 4.228e-07 | 2.358e-07 |
| df_o | 2560×2048 | 4.24x | 2.71x | 2.38x | 2.82x | 1.55x | 2.945e-07 | 1.747e-07 |
| df_gu | 7680×2560 | 1.02x | 1.62x | 1.53x | 1.39x | 2.20x | 3.425e-07 | 2.468e-07 |
| df_down | 2560×3840 | 1.63x | 1.19x | 1.05x | 1.78x | 1.52x | 5.076e-07 | 2.740e-07 |
| hc_up_mix | 2560×1280 | 1.47x | 0.88x | 0.82x | 2.16x | 1.78x | — | — |

误差为 16 行 × ntok 个值与 long double 精确和之比（RMS，T=1）；14 个乘积合起来 32 行 × 5 个 ntok 共 12,992 个值，生产 8.533e-7、标量 4.176e-7。`ab` 在 T=1/2 上标量略差（1.77e-7 → 2.22e-7），其余 13 个都更低；`yb` 逐位或每 2560 个值 1 个末位之差，`xa8` 每行约 8 个字节的量化码不同。

K 一次扫完、步内各行共用同一遍权重读，与 `mv_xmx_bf16` 的 `acc[MV_TILES]` 一致：16 行时 `mv_bf16_hpg` 仍只读一遍 W。

**8 行构建**（`hc_hpg_r8_test.cpp`，两种构建 ABBA、200 次一组、6 轮取中位）：r8 对 r16 为 0.98–1.06x，9 个形状 × 4 个步宽里 33 个快 1–6%，`df_qkv` T=1 与 `df_gu` T=1/2 慢 1–2%。累加器从 32 个减到 16 个对占用率的影响很小；按上游 `common` / `common_r8` 的惯例保留。

**y 在 host 内存**（`ENGINE_NO_P2P=1` 时 DFlash 的 `o`、`down` 与 MTP 的 `o` 把部分和写进 `dfex_` / `mex1_`）：标量内核由 lane 0 写 4 字节的散写，上游是 16 lane 合并写 64 字节。`bf16_hpg_perf_test` 里 y 取 `alloc_host`：df_o 暖 41.86 → 7.86 µs（5.32x）、冷 2.80x；df_down 暖 81.39 → 50.90 µs（1.60x）、冷 2.12x，与 y 在显存时（4.24x、1.63x）相当，窄写没有拖慢。

`hc_up_mix_hpg` 按 8 行一片扫 W，T>8 时读两遍，且标量代价随 token 线性增长：暖态 1.47x（T=1）降到 0.82x（T=16）。改成对 16 行一次扫完（SLM 从 10 KB 变 20 KB）实测更差：T=1 1.39x、T=8 0.84x、T=16 0.83x，占用率的损失大于省下的一次权重读，保留 8 行分片。

结论：

- 权重放得进 L2 的形状（≤ 1024 行，2.6–6.6 MB）是延迟受限，DPAS 链的 80 步是瓶颈，标量路径 2.6–12.2x。
- `ple_k` 与 `df_gu` 是带宽受限：39–52 MB 的权重各读一遍，生产的 197 µs 与 167 µs 已是 330 GB/s 上下（卡 455 GB/s），标量路径贴着同一上限，暖态只有 1.02x。冷态 1.27–2.29x 的差距来自 B tile 的跨行读取：`xmx_load_b` 每步取 16 行 × 32 字节，标量块读一次 256 字节连续。
- `hc_up_mix` 暖态在 T≥6 慢于 XMX（0.95x/0.88x/0.82x）：XMX 每读一次权重摊到更多 token。冷态 1.78–2.16x，因为 6.5 MB 的 up 权重在步间被挤出 L2，decode 里它总在冷态。
- 因此任务书里"−17 ~ −19 ms/步"的估计前提（每个乘积都像 hc_down 一样快 5–9x）不成立：`ple_k`、`df_gu` 合计占 `mv_xmx_bf16` 的大头，它们冷态只给 1.3–2.2x。端到端 tok/s 未测（本机无模型文件）。

## 端到端

生产 `common` 模块的 ksplit=16 检查在 `hc_ks16_prod_test.cpp`（`hc_ks16.h` 是 worktree 的门开关；启动从 `8u`/local 128 改为 `16u`/local 256）：ntok=1 54.88 → 29.83 µs（1.84x），ntok=8 95.94 → 61.13 µs（1.57x）；`yb` 逐位相同，`y` 最大差 769/3386 ULP。

decode 下（双 A770，`ENGINE_NO_P2P=1`，deterministic）同一次启动的记录窗口只 101.3 → 80.1 µs（1.26x），hc_down 约占每卡步时 22%，净收益约 4.5%。两次 `bench-decode` 为 22.4 → 23.3 和 22.2 tok/s（基线 22.4），在 ±5% 运行噪声内，端到端无稳定增益；5/5 轮对话文本与基线不同：4 个 inject logits 的 fp32 差 1–2 ULP，经 MoE 路由放大。非逐位，未落地。

## 参考

- inferzero `zero/kernels/ops_flashnext.cl:877` `hc_down1`：同 324x10240，每 (row, K-slice) 一个 16-lane 子组，8 个 1280 切片，B60 上 32.7 µs。
- Aila `perf/qwen4exp/HcDecodeVariant.cpp:39-100`、`docs/Qwen38FlashNext_A770_Handoff.md:155`：每子组一行、vec8 加载、预读深度 1..4，HC down WG64/128 严格逐位。
- XeStrata `src/kernels/xe/bf16_gemv.cpp:238-286`：32-lane 子组、128-bit 加载、双累加器。
- llama.cpp `ggml/src/ggml-sycl/dmmv.cpp:42,244`：每 16-lane 子组一行，不走 XMX。

## 接入

实验文件不加入构建目标。集成需要四处：

```cmake
include(${CMAKE_SOURCE_DIR}/experiments/alchemist/hc-down-scalar/hc_down_scalar.cmake)
engine_test(hc_down_scalar_test GPU SOURCES ${CMAKE_SOURCE_DIR}/experiments/alchemist/hc-down-scalar/hc_down_scalar_test.cpp)
engine_test(hc_hpg_shapes_test GPU SOURCES ${CMAKE_SOURCE_DIR}/experiments/alchemist/hc-down-scalar/hc_hpg_shapes_test.cpp)
engine_test(hc_hpg_r8_test GPU SOURCES ${CMAKE_SOURCE_DIR}/experiments/alchemist/hc-down-scalar/hc_hpg_r8_test.cpp)
```

第一行放在 `kernels/CMakeLists.txt` 中 `engine_add_kernel_module` 已定义之后，后三行放在 `core/tests/CMakeLists.txt`。运行：

```sh
ENGINE_NO_P2P=1 ctest -R "hc_down_scalar_test|hc_hpg_" --output-on-failure
```

`hc_down_scalar_test` 输出每个 ntok（1、8）的变体表：逐位结果、中位耗时（immediate list，64 次 × 7 组取中位）、相对 production 的加速比。`hc_hpg_shapes_test` 输出上面那张表：14 个乘积加 hc_up_mix 在 ntok 1/2/6/8/12/16 上的暖、冷耗时与对 long double 的 RMS、最大误差。`hc_hpg_r8_test` 输出 8 行构建对 16 行构建的 ABBA 计时。
