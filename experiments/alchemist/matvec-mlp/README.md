# matvec-mlp：稠密量化 GEMV 变体

稠密 `matvec` / `matvec_ks`（`kernels/quant/matvec.cl`）在 104 s decode profile 里占 13–15 s、370k 次启动、均值 39 µs。小切片（`matvec_ks` rows=320 K=2560，`matvec` rows=2560 K=320）只有 34–90 GB/s，是启动/并行度不足；head Q6_K 124160×2560 是带宽控制（约 364 GB/s）。

本实验只加实验模块，不改生产代码。所有 bitwise 变体保留生产的 lane 分配（`lane`、`lane+LANES`）、每 lane 的 unit 顺序与 `lanes_sum` 子组归约。

## 变体

| 变体 | 内容 | 模块后缀 |
|---|---|---|
| V1 | 预取深度 1：解码 unit u+du 与 unit u 的点积重叠 | `_v1` |
| V2 | 预取深度 2：三缓冲，解码 u+2du 与 u 重叠 | `_v2` |
| V3 | 两 unit 展开：先解码 u、u+du，再依次累加 u、u+du | `_v3` |
| V4 | 启动形状：WG_SG=2/l32、WG_SG=8/l128、每 WG 行数 ×2、×0.5 | `_wg2` `_wg8` `_x2` `_half` |
| V5 | 一次性 SoA 重排：每行每 unit 一条记录（unit 字节、scale、min），块级 d/dmin 另存 | `_v5` |
| V6 | gate+up 融合：一次启动同时算两段行，共享同一 unit 的 activation 读取 | `_gu` |
| H1 | 仅测吞吐，不 bitwise，不提议落地：l16 每行、`matvec_ks` ks=8 | 生产模块 |

V5 记录大小：Q4_K 20 B、Q5_K 24 B、Q6_K 36 B、IQ4_XS 20 B、IQ4_NL 16 B、Q8_0 32 B；块级元数据 Q4_K/Q5_K 4 B（d、dmin），其余 2 B（d）。重排后相邻 lane 读相邻记录，同一 lane 的 unit 记录按 `units` 跨步。

H1 的 l16 直接加载生产 `matvec_<type>_l16`，ks=8 直接给生产 l8 模块传 `ks=8`。

## 测试

`matvec_mlp_test` 对每个形状和 ntok=1/8：

- 用 `to_runs` 与 `test::random_blocks` 建 runs 权重，a8 规则同 `core/tests/matvec_test.cpp`；
- 每个 bitwise 变体与生产 `matvec_<type>_l<lanes>` / `matvec_ks` 逐位比较（`memcmp`，不一致时打印前 4 个差异与最大 ULP）；
- 立即列表计时，7 次取中位数，每次 32 次启动（head 8 次）。

形状：Q4_K/Q5_K/Q6_K/IQ4_XS rows=320 K=2560（`matvec_ks` ks=4，grid 160，local 64）；IQ4_NL/Q8_0 rows=2560 K=320（`matvec`，grid 160，local 64）；Q4_K/Q6_K/IQ4_XS rows=1280/2560/3072/5120/6144 K=2560（`matvec`，rows_per_wg 8）；Q6_K 124160×2560 带宽控制。

测量条件：双 A770，`ENGINE_NO_P2P=1`，运行时 12.55.8 内核二进制。

## 结果

实测一轮（立即列表，7 次中位数），所有 bitwise 变体 `maxulp 0`、`diffs 0`。

| 形状 | 结论 |
|---|---|
| gate/up 320×2560 `matvec_ks` ks=4（Q4_K/Q5_K/Q6_K/IQ4_XS） | V6 1.11–1.58x，唯一稳定收益；V1 0.81–1.15x、V3 0.82–1.25x、V5 0.89–1.18x；V2 0.10–0.95x |
| down 2560×320 `matvec`（IQ4_NL/Q8_0） | V1/V2/V5 0.88–1.03x；V4 0.69–1.02x；V3 IQ4_NL 0.04–0.11x |
| gate/up 1280–6144×2560 `matvec`（Q4_K/Q6_K/IQ4_XS） | V1 0.79–1.01x；V2 Q4_K 0.04–0.16x，其余 0.78–1.02x；V3 IQ4_XS 0.06–0.19x，Q4_K/Q6_K 0.94–1.00x；V5 0.39–1.02x；V4 0.56–1.02x |
| head Q6_K 124160×2560 | V1–V4 0.95–1.01x；V5 0.73–0.76x |
| H1（仅测吞吐） | l16 在 1280 行达 1.26–1.77x，5120–6144 行降到 0.86–0.98x；ks=8 1.01–1.39x；均非 bitwise |

V2 在 Q4_K 上、V3 在 IQ4 类型上大幅回退，其余类型接近 1x。V4 的 0.5/2 行数倍率没有收益。V5 把每条记录及其 scale/min 读成连续内存，仍不比为 runs 布局的合并读快。

V6 一次启动共享 activation 读取，两段行各自保持原累加顺序；这个 1.11–1.58x 是对“串行两次启动”测的。生产里两次启动在 `together(true)` 区内可重叠，见下节：V6 在生产基线下不成立，已判为负优化。

## 生产基线与端到端

生产把 `sh_gate`/`sh_up` 两次启动放在同一个 `together(true)` 区（in_order=false），设备上两次启动几乎完全重叠。诊断用同一 `together` 结构、regular list、设备时间戳（41 次轮转，10 次预热，p10–p90 ±2%）测得每次 region 的设备时间（µs）：

| 类型 | 串行两次 | together 两次 | 融合 | 每 WG 一段的拆分 | 单次启动 |
|---|---:|---:|---:|---:|---:|
| Q4_K | 31.82 | 20.52 | 33.02 | 21.98 | 20.05 |
| Q5_K | 33.13 | 21.09 | 34.48 | 22.60 | 20.94 |
| Q6_K | 29.43 | 18.59 | 30.21 | 19.32 | 18.75 |
| IQ4_XS | 32.19 | 27.14 | 45.00 | 28.49 | 20.52 |

（ntok=6，DFlash 5 草稿。）together 两次只比单次启动多 ≤0.5 µs（Q4_K/Q5_K/Q6_K），而融合重现了串行两次的时间；ntok=8 时 together 24.27/25.37/22.14/32.34，融合 40.16/41.30/37.03/52.76（1.63–1.67x）；ntok=1（`_maxt1` 生产模块）together 10.47/10.73/9.17/12.71，融合 19.79/18.59/15.21/27.29。IGC 报告融合版溢出 13 个变量（普通版 6 个），IQ4_XS 最差。

覆盖面：IQ3_S 的 48 层里只有 16 层 gate/up 同类型（每卡 8 层）能走融合；一张卡 `card.ff=640 > kMvKsRows` 永远不走；W=1 时融合会绕过 `_maxt1` 模块（该路径 1.7–2.2x 回退）。端到端预测成本 ~0.1 ms/步；实测 22.4 → 21.6 tok/s 是运行噪声。结论：负优化，不落地。worktree 的生产接线（`matvec_gu.h`、`matvec_gu.cl`、`matvec_gu.cmake`、`matvec_gu_test.cpp`）只作为记录保留；`matvec_gu_test` 的“两次串行启动”基线不是生产行为，不能用来判定收益。

## 接入

在 `kernels/CMakeLists.txt` 末尾加一行：

```cmake
include(${CMAKE_SOURCE_DIR}/experiments/alchemist/matvec-mlp/matvec_mlp.cmake)
```

在 `core/tests/CMakeLists.txt` 的 GPU 测试段加一行：

```cmake
engine_test(matvec_mlp_test GPU SOURCES ${CMAKE_SOURCE_DIR}/experiments/alchemist/matvec-mlp/matvec_mlp_test.cpp)
```

运行：

```sh
ENGINE_NO_P2P=1 ./build/core/tests/matvec_mlp_test
```

## 参考

- llama.cpp SYCL reordered MMVQ：每 16-lane 子组一行，K-quant 权重一次重排为 `[qs][scales][dm]`，每 lane 8 字节切片连续；`ggml/src/ggml-sycl/mmvq.cpp:81-113,1431-1448`，`quants.hpp:111-180`，`vecdotq.hpp:625-696`，转换 `ggml-sycl.cpp:4567-4661`。
- inferzero `gemv` / `gemv_v`：预取窗口、按 lane 向量读权重切片；`zero/kernels/decode.cl:1301-1356,1717-1858`，`zero/strategy/gemv.h:195-279`。
- XeStrata `native_mmvq`：布局按 (type, K, N, device) 选择，两行/子组显式 bit-exact；`src/kernels/xe/native_mmvq.cpp:70-153`，`native_mmvq_kernels.hpp:292-338,666-772`。
