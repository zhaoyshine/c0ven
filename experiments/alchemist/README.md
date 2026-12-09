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

- **256-GRF decode expert kernels**：decode 专家内核按每线程 256 GRF 编译，替代上游模块。`moe_grf_test`：gate A=8 923.6 → 62.3 µs（14.82x），down 0.98x（5% 内）。
- **Alchemist big-tile prompt products**：prompt 产品改走 128×128 工作组的 big tile，操作数用 DPAS 布局。`big_tile_test`：fp16/bf16 3.14–4.33x（T512–4352）。
- **hc_down banded big tile**：big tile 路径内，336 宽行距的 hc_down 同位。加速计入上项 3.13–4.32x。
- **Hyper-connection combine split**：`hc_combine_norm` 拆成 combine 与 norm 两次启动。`hc_split_test`：W=1/2/8 14.1–15.0 → 6.1–6.6 µs（2.29–2.31x）。
- **bf16 out product 每工作组 4 行**：out product 的 `matvec_bf16` 从每工作组 16 行降到 4 行（一个 16-lane 子组）；上游目标 `mv_bf16_hpg` 本分支没有，改在 `matvec_bf16` 上。`bf16_row_tile_test`：T=1/2/8/16 11.27→8.55、14.47→11.16、36.16→29.72、65.16→54.89 µs（1.19–1.32x）。
- **`MAXT=1` 量化乘积**（`matvec-maxt1/`）：`ALCHEMIST_PREF_ON` 且步宽为 1 时，dense 乘积换用 `-DMAXT=1` 编译的模块（Q4_K/Q5_K/Q6_K/IQ4_XS 的 l8，IQ4_NL/Q8_0 的 l4；其余组合回退原模块）。`mv_maxt1_test`：输出逐位相同；head Q6_K 124,160×2,560 1.00x；冷缓存 gate/up 1.12–1.58x，down 1.09–1.15x；warm 1.19–1.54x。
- **DFlash 2 默认草稿 7 → 5**（`dflash-drafts/`）：`ALCHEMIST_PREF_ON` 开时 `default_tokens()` 返回 5，上限仍为 7。`dflash_drafts_perf_test`：输出逐 token 相同；三次 ABBA 默认 5 中位 47.40–47.93 tok/s，显式 7 为 45.46–46.29（1.035–1.043x）；5 的 6、7 号草稿计数为 0。
- **decode split 单次提交**（`submit-single/`）：每卡整个 step 录成一个 regular list，每个 miss 层边界 `signal` 一个 host-visible event，每步每卡 `execute()` 一次，主机按 part 等待事件。默认开启，`ALCHEMIST_PREF_ON=0` 回退上游逐 part 提交。`list_shared_perf_test`：每步提交 98 → 2。双 A770，`ENGINE_NO_P2P=1`，deterministic：decode 22.4 → 29.8–30.6 tok/s（两次运行），端到端 5/5 逐 token 相同，prompt 612 tok/s 不变（[record](../../docs/measurements/MEASUREMENTS.md#2026-12-09-alchemist-submit-single)）。

## 负优化

- **swap 批量拷贝**：一轮的 cache 与 map 拷贝放在每卡一个普通列表上，替代逐条立即拷贝。6.09 ms → 12.54 ms（普通列表）/12.02 ms（copy engine）。
- **matvec `WG_SG=2`**：量化产品每工作组两个 sub-group（32 线程）。输出逐位相同，rows 16–4096 为 0.83–0.88x。
- **moe `MOE_WG_ROWS=16`**：256-GRF 专家模块每工作组 16 行。输出逐位相同，A=1–8 为 0.95–1.02x。
- **layer 256-GRF**：layer 模块每线程 256 GRF。`hc_up_mix_xmx` 1/2/8/16 rows 为 1.00/1.01/1.01/1.00x。
- **`hc_up_mix_xmx16`**：`hc_up_mix_xmx` 改为每工作组 64 线程（16 个值），xa 交给 `quantize_a8`；与旧输出逐位相同。1/2/8/16 行 0.89/0.92/0.97/1.01x；单内核在 8/16 行略快，多出的启动约 1.6 µs。
- **HPG 8-lane 子组重写**（`hpg-subgroup/`）：`matvec` Q6_K 124,160×2,560 651.2 → 632.4 µs（1.03x），`matvec_ks` IQ4_XS 320×2,560 5.06 → 4.78 µs（1.06x），输出逐位相同。仅这两个产品内核，layer 内核未验证。
- **hc_down 打包 DPAS + K-split**（`hc-down-pack/`）：打包输出逐位相同，50.16 → 48.04 µs/次（1.04x，ntok=1；ntok=2/8 为 1.03x/1.03x）。SoA 打包（每 lane 用 `intel_sub_group_block_read8` 读 32 字节）也逐位相同，ntok=1/2/8 为 47.34/54.80/94.48 µs（对旧 1.06x/1.03x/1.01x，对 AoS 1.01x/1.00x/0.98x）。对照 `matvec_bf16_ks` 同维度 13.11 µs（old/ref 3.83x），但其 FP 顺序不同且 act 为 float，不能逐位落地。声称的 107 → 23–28 µs 未复现。
- **小行 BF16 打包**（`bf16-small-pack/`）：输出逐位相同。冷缓存每步 2.129 → 2.062 ms（1.03x）；router/idx_w 1.01x（启动受限），ab 1.13x、ple_k 1.07x、ple_v 1.06x。声称的 2.28 → 1.2–1.4 ms 未复现。
- **路由前移**（`router-early/`）：profile 同设备时间戳显示 router 主导组 1、router_group 主导组 2；前移量 0.004–0.013 ms/步（together 重叠）到 1.40–1.41 ms/步（串行上界），低于声称的 2.0–2.4 ms。主机是瓶颈，前移不等于 tok/s 增益。
- **host arena 全落 hugepages**（`arena-hugepages/`）：本机 `HugePages_Total=0`，hugetlb 不可测。THP `MADV_HUGEPAGE+COLLAPSE` 使 4 GiB 区间 100% 落大页，读 31.22 GB/s 对默认 30.48、`MADV_NOHUGEPAGE` 28.73（+2.4%/−5.8%），未复现 28.5 → 31.4（9%）。
- **`router_group` 剥离 PCIe 写**（`router-group-pcie/`）：真实 `router_group` W=1，host jobs 8.23 µs 对 device jobs 8.22 µs（1.00x），48 次 0.395 vs 0.394 ms，差 0.001 ms；单独的 10 KB store host 1.95 vs device 2.14 µs。声称的单次 33.6 µs / 1.61 ms 未复现。
- **`hc_up_mix_xmx` 权重打包**（`hc-up-mix-pack/`）：输出逐位相同。冷缓存 W=1 23.27 → 20.66 µs（1.13x），W=2/8/16 为 1.13x/1.06x/1.03x；声称的 33.7 → 21 µs 未复现。
- **`hc_norm_next` / `gdn_recur` 提占用率**（`gdn-occupancy/`）：输出逐位相同（o、state、oa8）。`hc_norm_next` 0.81–0.84x；`gdn_recur` rows=1 gy=1 10.93 → 11.80 µs（0.93x），rows=16 122.6 → 125.2 µs（0.98x）。
- **去掉 49 个 part 的 split/fence**（`split-removal/`）：4.03 ms 的差额是每层的主机往返，不是 split 本身。内核写 host 内存的 seq 在 list 内对主机不可见（`host_flag_test`：单独 publish 0.12 ms 可见，后接 9 ms 内核则 9.26 ms 可见）；改用 GPU 事件通知可见（123 µs），但 48 part 单 list + 事件 5.69 ms 对 split 5.92 ms，只省 0.23 ms。端到端 `ENGINE_NO_HOST_POLL=0` 的请求全部 completion=0；步时的主项是等 CPU 专家（`router-early/README.md`：moe_down_g 后 gap 490.7 µs/层）。
- **hc_down ksplit 8 → 16**（`hc-down-scalar/`）：`mv_xmx_bf16` 的 hc_down 启动改为 ksplit=16/local=256。孤立 54.88 → 29.83 µs（1.84x，ntok=1）、95.94 → 61.13 µs（1.57x，ntok=8），`yb` 逐位相同、`y` 最大差 769/3386 ULP；decode 下记录窗口只 101.3 → 80.1 µs（1.26x），hc_down 约占步时 22%，净 ~4.5%，低于 ±5% 噪声：两次 decode 22.4 → 23.3/22.2 tok/s（基线 22.4），无稳定增益；e2e 5/5 轮文本不同（inject 1–2 ULP 经 MoE 路由放大）。非逐位，未落地。
- **gate+up 融合**（`matvec-mlp/`）：`matvec_gu_ks` 一次启动算共享专家的 gate/up。对“串行两次启动”是 1.11–1.58x（逐位相同），但生产把两次启动放在同一 `together` 区，设备上几乎完全重叠：together 两次只比单次启动多 ≤0.5 µs，融合反而重现串行时间（ntok=6 +11–18 µs；ntok=8 为 together 的 1.63–1.67x）。只有 16/48 层 gate/up 同类型可走；一张卡 `card.ff=640 > 512` 永不走；W=1 还绕过 `_maxt1`（1.7–2.2x 回退）。端到端 22.4 → 21.6 tok/s 为噪声，~0.1 ms/步的预测也无收益。未落地。

## 有加速但未落地

- **MTP expert 两项子组 launch**：`matvec.cl` 的 IQ4_NL 专家模块按每工作组 2 个子组（32 线程）编译，MTP 的 gate/up 与 down 换用该模块。`mtp_wg2_test`：gate/up 37.09 → 33.90 µs（1.09x），down 17.72 → 17.46 µs（1.02x），输出逐位相同。DFlash 路径没有 MTP 专家块，当前部署用不到，暂不落地。

## 待优化

- **part 提交与 fence 等待串行**（`submit-overlap/`）：prof 分支的 profile（128 token，decode 窗口 18.87 s）里 `card.submit` 占 10.88 s（57.6%），其中 477 次 ≥1 ms、均值 22.6 ms，其间设备空闲 9.99 s（92%）、执行内核 73 ms（1%）。`split_decode.h` 的顺序是先 `synchronize_part(mi)` 再 `execute_part(mi+2)`，提交不覆盖执行。本分支最小验证 `submit_overlap_test`（单卡，4 个 part，同一 list 反复提交）：2400/9600/24000 launches per part 下两序比值 0.959/1.000/1.003x，无 ≥1 ms 提交，提交合计 20.4–132.6 µs。合成条件复现不出 13.5–22.6 ms 的提交尖峰，重排收益未证实，需在真实 decode 上以 `ALCHEMIST_PREF_ON` 开关实测。
- **hc_down（`mv_xmx_bf16` gx=21，324×10240 bf16）**：decode profile（103 步，双卡 93 ms/步）里 192 次/步，p50 134.8 µs，26.7 ms/步，占 decode GPU 的 28.7%。llama.cpp 的 M=1 bf16 GEMV 不走 XMX，用标量 DMMV（每 16-lane 子组一行，`ggml-sycl/dmmv.cpp:53`）；inferzero 的 `hc_down1` 同样每子组一行、K 切 8（`ops_flashnext.cl:877`）。本机同形状标量 `matvec_bf16_ks` 为 13.11 µs（`hc-down-pack/`），比 DPAS 快 3.8x，但求和顺序不同；能否逐位复现 DPAS 的 16 项求和未验证。
- **`matvec`（稠密量化乘积）**：362 次/步，均值 36 µs，13.1 ms/步，占 14.1%。llama.cpp 的 mmvq 每 16-lane 子组默认一行，rows > 6272 且 3–4 列时改两行，快 8–15%（`ggml-sycl/mmvq.cpp:52`）；现实现 Q6_K 用 8 lanes（每子组两行）。inferzero 的 `gemv_v` 另有窗口与寄存器预读（`decode.cl:2152`）。本机真实 rows 下 lanes 16 与 8 的取舍、预读的收益未测。
- **`hc_up_mix_xmx`（N=10240，K=320 bf16）**：192 次/步，43.7 µs/次，8.4 ms/步，占 9.0%。inferzero 的 `hc_up1` 每子组算一列、4 流复用一次读，并把 down partial 求和、silu、mix、量化融进同一 kernel（`ops_flashnext.cl:976`）；llama.cpp 无对应融合。每列一子组与现 16 值/子组的耗时、以及 DPAS 的 20 次 k16 求和能否在标量路径逐位复现，未测。
