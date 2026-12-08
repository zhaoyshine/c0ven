# 实验记录

## Overview

本目录记录从其他分支移植到本分支、在双 A770 上实测后才决定是否落地的优化。

## 记录方式

- 每个实验一个文件夹，放源码、模块构建文件和测试；这些文件是测量件，不加入构建目标。
- 测量条件：双 A770，`ENGINE_NO_P2P=1`，运行时 12.55.8 内核二进制。
- 正确性以与旧逻辑逐位一致为准；性能记录新旧耗时与比值。
- 结果分三类：已完成（已落地）、负优化（实测不更快，不落地）、待确定（未测或不可测，注明原因）。

## 已完成优化

- **256-GRF decode expert kernels**：decode 专家内核按每线程 256 GRF 编译，替代上游模块。`moe_grf_test`：gate A=8 924.6 → 62.3 µs（14.84x），down 0.97x（5% 内）。
- **Alchemist big-tile prompt products**：prompt 产品改走 128×128 工作组的 big tile，操作数用 DPAS 布局。`big_tile_test`：fp16/bf16 3.13–4.32x（T512–4352）。
- **hc_down banded big tile**：big tile 路径内，336 宽行距的 hc_down 同位。加速计入上项 3.13–4.32x。
- **Hyper-connection combine split**：`hc_combine_norm` 拆成 combine 与 norm 两次启动。`hc_split_test`：W=1/2/8 14.0–15.1 → 6.1–6.5 µs（2.30–2.31x）。
- **bf16 out product 每工作组 4 行**：out product 的 `matvec_bf16` 从每工作组 16 行降到 4 行（一个 16-lane 子组）；上游目标 `mv_bf16_hpg` 本分支没有，改在 `matvec_bf16` 上。`bf16_row_tile_test`：T=1/2/8/16 11.3→8.5、14.5→11.1、36.2→29.7、65.3→54.9 µs（1.19–1.32x）。

## 负优化

- **swap 批量拷贝**：一轮的 cache 与 map 拷贝放在每卡一个普通列表上，替代逐条立即拷贝。6.2 ms → 11.9–13.5 ms，host 源逐条 bind 约 52 µs。
- **matvec `WG_SG=2`**：量化产品每工作组两个 sub-group（32 线程）。rows 16–4096 为 0.83–0.88x。
- **moe `MOE_WG_ROWS=16`**：256-GRF 专家模块每工作组 16 行。A=1–8 为 0.95–1.03x，随 token 数与乘积混合。
- **layer 256-GRF**：layer 模块每线程 256 GRF。`hc_up_mix_xmx` 1–16 rows 为 1.00x。
- **`hc_up_mix_xmx16`**：`hc_up_mix_xmx` 改为每工作组 64 线程（16 个值），xa 交给 `quantize_a8`；与旧输出逐位相同。1/2/8/16 行 0.89/0.92/0.97/1.01x；单内核在 8/16 行略快，多出的启动约 1.6 µs。

## 有加速但未落地

- **MTP expert 两项子组 launch**：`matvec.cl` 的 IQ4_NL 专家模块按每工作组 2 个子组（32 线程）编译，MTP 的 gate/up 与 down 换用该模块。`mtp_wg2_test`：gate/up 48.96 → 33.97 µs（1.44x），down 17.83 → 17.52 µs（1.02x），输出逐位相同。DFlash 路径没有 MTP 专家块，当前部署用不到，暂不落地。

## 待确定优化

- **HPG sub-group kernel rewrite**：layer 与产品内核按 HPG 子组重写。改动大，未声明 FP 顺序不变。

正向对照：已落地的 256-GRF 专家模块在 8 个 token 的分配下，上游模块 2,302 µs，256-GRF 模块 63 µs。
