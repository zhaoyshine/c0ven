# 实验记录

## Overview

本目录记录从其他分支移植到本分支、在双 A770 上实测后才决定是否落地的优化。

## 记录方式

- 每个实验一个文件夹，放源码、模块构建文件和测试；这些文件是测量件，不加入构建目标。
- 测量条件：双 A770，`ENGINE_NO_P2P=1`，运行时 12.55.8 内核二进制。
- 正确性以与旧逻辑逐位一致为准
- 精确记录的性能测试的新旧耗时与比值
- 结果分三类：已完成（已落地）、负优化（实测不更快或收益不抵改动，不落地）、有加速但未落地（机制已验证，需端到端确认）。

## 已完成优化

- **256-GRF decode expert kernels**：decode 专家内核按每线程 256 GRF 编译，替代上游模块。`moe_grf_test`：gate A=8 924.6 → 62.3 µs（14.84x），down 0.97x（5% 内）。
- **Alchemist big-tile prompt products**：prompt 产品改走 128×128 工作组的 big tile，操作数用 DPAS 布局。`big_tile_test`：fp16/bf16 3.13–4.32x（T512–4352）。
- **hc_down banded big tile**：big tile 路径内，336 宽行距的 hc_down 同位。加速计入上项 3.13–4.32x。
- **Hyper-connection combine split**：`hc_combine_norm` 拆成 combine 与 norm 两次启动。`hc_split_test`：W=1/2/8 14.0–15.1 → 6.1–6.5 µs（2.30–2.31x）。
- **bf16 out product 每工作组 4 行**：out product 的 `matvec_bf16` 从每工作组 16 行降到 4 行（一个 16-lane 子组）；上游目标 `mv_bf16_hpg` 本分支没有，改在 `matvec_bf16` 上。`bf16_row_tile_test`：T=1/2/8/16 11.3→8.5、14.5→11.1、36.2→29.7、65.3→54.9 µs（1.19–1.32x）。
- **`MAXT=1` 量化乘积**（`matvec-maxt1/`）：`ALCHEMIST_PREF_ON` 且步宽为 1 时，dense 乘积换用 `-DMAXT=1` 编译的模块（Q4_K/Q5_K/Q6_K/IQ4_XS 的 l8，IQ4_NL/Q8_0 的 l4；其余组合回退原模块）。`mv_maxt1_test`：输出逐位相同；head Q6_K 124,160×2,560 1.00x；冷缓存 gate/up 1.13–1.61x，down 1.09–1.14x；warm 1.19–1.55x。

## 负优化

- **swap 批量拷贝**：一轮的 cache 与 map 拷贝放在每卡一个普通列表上，替代逐条立即拷贝。6.2 ms → 11.9–13.5 ms，host 源逐条 bind 约 52 µs。
- **matvec `WG_SG=2`**：量化产品每工作组两个 sub-group（32 线程）。rows 16–4096 为 0.83–0.88x。
- **moe `MOE_WG_ROWS=16`**：256-GRF 专家模块每工作组 16 行。A=1–8 为 0.95–1.03x，随 token 数与乘积混合。
- **layer 256-GRF**：layer 模块每线程 256 GRF。`hc_up_mix_xmx` 1–16 rows 为 1.00x。
- **`hc_up_mix_xmx16`**：`hc_up_mix_xmx` 改为每工作组 64 线程（16 个值），xa 交给 `quantize_a8`；与旧输出逐位相同。1/2/8/16 行 0.89/0.92/0.97/1.01x；单内核在 8/16 行略快，多出的启动约 1.6 µs。
- **HPG 8-lane 子组重写**（`hpg-subgroup/`）：`matvec` Q6_K 124,160×2,560 650.7 → 632.5 µs（1.03x），`matvec_ks` IQ4_XS 320×2,560 5.06 → 4.77 µs（1.06x），输出逐位相同。仅这两个产品内核，layer 内核未验证。
- **hc_down 打包 DPAS + K-split**（`hc-down-pack/`）：打包输出逐位相同，50.2 → 48.0 µs/次（1.04x，ntok=1；ntok=2/8 为 1.03x/1.02x）。SoA 打包（每 lane 用 `intel_sub_group_block_read8` 读 32 字节）也逐位相同，ntok=1/2/8 为 47.4/54.8/93.1 µs（对旧 1.06x/1.03x/1.02x，对 AoS 1.01x/1.00x/0.99x）。对照 `matvec_bf16_ks` 同维度 13.1 µs（old/ref 3.82x），但其 FP 顺序不同且 act 为 float，不能逐位落地。声称的 107 → 23–28 µs 未复现。
- **小行 BF16 打包**（`bf16-small-pack/`）：输出逐位相同。冷缓存每步 2.129 → 2.062 ms（1.03x）；router/idx_w 1.01x（启动受限），ab 1.13x、ple_k 1.07x、ple_v 1.05x。声称的 2.28 → 1.2–1.4 ms 未复现。
- **路由前移**（`router-early/`）：profile 同设备时间戳显示 router 主导组 1、router_group 主导组 2；前移量 0.004–0.013 ms/步（together 重叠）到 1.40–1.41 ms/步（串行上界），低于声称的 2.0–2.4 ms。主机是瓶颈，前移不等于 tok/s 增益。
- **host arena 全落 hugepages**（`arena-hugepages/`）：本机 `HugePages_Total=0`，hugetlb 不可测。THP `MADV_HUGEPAGE+COLLAPSE` 使 4 GiB 区间 100% 落大页，读 33.88 GB/s 对默认 33.54、`MADV_NOHUGEPAGE` 32.87（−2.0%–+1.0%），未复现 28.5 → 31.4（9%）。
- **`router_group` 剥离 PCIe 写**（`router-group-pcie/`）：真实 `router_group` W=1，host jobs 8.30 µs 对 device jobs 8.23 µs（1.01x），48 次 0.399 vs 0.395 ms，差 0.004 ms；单独的 10 KB store host 1.98 vs device 2.17 µs。声称的单次 33.6 µs / 1.61 ms 未复现。
- **`hc_up_mix_xmx` 权重打包**（`hc-up-mix-pack/`）：输出逐位相同。冷缓存 W=1 23.33 → 20.71 µs（1.13x），W=2 1.13x、W=8 1.06x、W=16 1.03x；声称的 33.7 → 21 µs 未复现。
- **`hc_norm_next` / `gdn_recur` 提占用率**（`gdn-occupancy/`）：输出逐位相同（o、state、oa8）。`hc_norm_next` 0.82–0.84x；`gdn_recur` rows=1 gy=1 10.94 → 11.91 µs（0.92x），rows=16 122.7 → 125.4 µs（0.98x）。
- **去掉 49 个 part 的 split/fence**（`split-removal/`）：4.02 ms 的差额是每层的主机往返，不是 split 本身。内核写 host 内存的 seq 在 list 内对主机不可见（`host_flag_test`：单独 publish 0.12 ms 可见，后接 9 ms 内核则 9.26 ms 可见）；改用 GPU 事件通知可见（123 µs），但 48 part 单 list + 事件 5.69 ms 对 split 5.91 ms，只省 0.22 ms。端到端 `ENGINE_NO_HOST_POLL=0` 的请求全部 completion=0（`profile-20261208-145240.md`）；该 profile 的步时 51.8 ms 中 23.48 ms 在等 CPU 专家，split 自身 gap 仅 1.35 ms/步。

## 有加速但未落地

- **MTP expert 两项子组 launch**：`matvec.cl` 的 IQ4_NL 专家模块按每工作组 2 个子组（32 线程）编译，MTP 的 gate/up 与 down 换用该模块。`mtp_wg2_test`：gate/up 48.96 → 33.97 µs（1.44x），down 17.83 → 17.52 µs（1.02x），输出逐位相同。DFlash 路径没有 MTP 专家块，当前部署用不到，暂不落地。

正向对照：已落地的 256-GRF 专家模块在 8 个 token 的分配下，上游模块 2,302 µs，256-GRF 模块 63 µs。
