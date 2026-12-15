# 实验记录

## Overview

本目录记录从其他分支移植到本分支、在双 A770 上实测后才决定是否落地的优化。

## 记录方式

- 每个实验一个文件夹，放源码、模块构建文件和测试；这些文件是测量件，不加入构建目标。
- 测量条件：双 A770，`ENGINE_NO_P2P=1`，运行时 12.55.8 内核二进制。
- 正确性以与旧逻辑逐位一致为准；不逐位的条目在行为项注明。
- 每条只记七项：路径、文件名、方法或行数、优化前行为、优化后行为、优化前耗时、优化后耗时。
- 分类：
  - 负优化：实测不更快，或收益不抵改动，不落地。
  - 正优化但是不bit for bit：更快，但输出与旧逻辑不逐位一致，不落地。
  - 正优化但目前无用：更快且逐位一致，当前部署路径用不到。
  - 待确认优化：机制有依据，收益尚未在真实 decode 上证实。
  - 已确认待实施：更快且逐位一致，等待接线落地。

## 负优化

**swap 批量拷贝**

路径：`experiments/alchemist/swap-copies/`。文件名：`swap_copy.h`。方法或行数：`SwapCopyLists`（第 12 行），一轮的 cache 与 map 拷贝录到每卡一个普通列表，`flush()` 一次提交。优化前行为：拷贝逐条立即提交。优化后行为：每卡一个普通列表批量提交，可选 copy engine。优化前耗时：6.09 ms。优化后耗时：12.54 ms（普通列表）、12.02 ms（copy engine）。

**matvec `WG_SG=2`**

路径：`experiments/alchemist/matvec-wg2/`。文件名：`matvec_wg2.cmake`；`kernels/quant/matvec.cl`。方法或行数：`matvec_wg2.cmake:5` 的 `-DWG_SG=2`；`matvec.cl:14-15` 为默认值。优化前行为：默认 `WG_SG=4`，每工作组 4 个 sub-group（64 线程）。优化后行为：每工作组 2 个 sub-group（32 线程），输出逐位相同。优化前耗时：rows 16/80/300/1024/4096 为 5.435/5.641/5.868/6.116/11.219 µs。优化后耗时：6.506/6.812/6.906/7.159/12.794 µs（0.83–0.88x）。

**moe `MOE_WG_ROWS=16`**

路径：`experiments/alchemist/moe-wg16/`。文件名：`moe_wg16.cmake`；`kernels/quant/moe.cl`。方法或行数：`moe_wg16.cmake:5` 的 `-DMOE_WG_ROWS=16 -cl-intel-256-GRF-per-thread`。优化前行为：原有每工作组行数。优化后行为：每工作组 16 行，输出逐位相同。优化前耗时：gate A=1/2/4/8 为 21.895/35.208/42.766/62.031 µs，down A=1/2/4/8 为 19.434/28.160/34.584/43.946 µs。优化后耗时：gate 22.906/36.700/42.535/62.991 µs，down 18.836/27.361/33.907/44.394 µs（0.96–1.03x）。

**layer 256-GRF**

路径：`experiments/alchemist/layer-grf/`。文件名：`layer_grf.cmake`；`kernels/models/qwen4exp/layer.cl`。方法或行数：`layer_grf.cmake:9` 的 `-cl-intel-256-GRF-per-thread`。优化前行为：默认 GRF/线程。优化后行为：每线程 256 GRF。优化前耗时：`hc_up_mix_xmx` 1/2/8/16 行为 15.377/17.368/29.115/51.878 µs。优化后耗时：15.380/17.218/29.058/51.703 µs（1.00–1.01x）。

**`hc_up_mix_xmx16`**

路径：`experiments/alchemist/hc-up-mix16/`。文件名：`hc_up_mix.cl`。方法或行数：`hc_up_mix_xmx16`（第 8 行），每工作组 64 线程（16 个值），xa 交给 `quantize_a8`。优化前行为：每工作组 128 线程（32 个值），内核内写 xa。优化后行为：每工作组 64 线程，输出逐位相同。优化前耗时：W=1/2/8/16 为 13.824/15.988/27.822/51.510 µs。优化后耗时：15.524/17.321/28.714/51.240 µs（0.89–1.01x）；单内核 8/16 行略快，多出的启动约 1.6 µs。

**HPG 8-lane 子组重写**

路径：`experiments/alchemist/hpg-subgroup/`。文件名：`hpg_subgroup.cl`。方法或行数：第 1–6 行的 `SG_SIZE 8`、`WG_SG 8`；内核 `matvec`（第 47 行）、`matvec_ks`（第 65 行）。优化前行为：16-wide sub-group，LANES 8/16。优化后行为：8-lane sub-group，输出逐位相同。优化前耗时：Q6_K 124,160×2,560 650.633 µs；IQ4_XS 320×2,560 5.056 µs。优化后耗时：633.426 µs（1.03x）；4.765 µs（1.06x）。仅这两个产品内核，layer 内核未验证。

**hc_down 打包 DPAS + K-split**

路径：`experiments/alchemist/hc-down-pack/`。文件名：`hc_down_pack.cl`。方法或行数：`hc_down_pack_partial`（第 14 行）、`hc_down_pack_partial_soa`（第 42 行）；B tile 预打包成 DPAS 布局，K split 8，SoA 版每 lane 用 `intel_sub_group_block_read8` 读 32 字节。优化前行为：每 lane 从原布局读 B tile。优化后行为：从打包布局读，输出逐位相同。优化前耗时：ntok=1/2/8 为 54.221/56.661/95.086 µs。优化后耗时：AoS 48.041/54.816/93.562 µs（1.02–1.15x），SoA 47.331/54.807/94.390 µs（1.01–1.15x）；对照 `matvec_bf16_ks` 同维度 13.100 µs。声称的 107 → 23–28 µs 未复现。

**小行 BF16 打包**

路径：`experiments/alchemist/bf16-small-pack/`。文件名：`bf16_small_pack.cl`。方法或行数：`mv_xmx_bf16_pack`（第 17 行），W 预打包成 `[ceil(N/8)][K/16][8][16]`，8 lane 的 32 B 为一段 256 B。优化前行为：按原布局读 W。优化后行为：按打包布局读，输出逐位相同。优化前耗时：每步 warm 2059.295 µs、cold 2129.521 µs；router 25.697、ab 8.706、idx_w 25.713、ple_k 152.179、ple_v 51.666 µs。优化后耗时：每步 warm 2033.278 µs（1.01x）、cold 2062.219 µs（1.03x）；router 25.561、ab 8.557、idx_w 25.587、ple_k 141.440、ple_v 49.792 µs。声称的 2.28 → 1.2–1.4 ms 未复现。

**路由前移**

路径：`experiments/alchemist/router-early/`。文件名：`router_early_analysis.py`。方法或行数：profile 设备时间戳按层算组区间；提议顺序 router → router_group → split，共享专家移到 split 后。优化前行为：router、sh_gate、sh_up 在组 1，router_group、swiglu 在组 2，split 在组 2 barrier 后。优化后行为：共享专家移到 split 后。优化前耗时：每层 router 25.65、router_group 33.61、sh_gate 9.82、sh_up 9.17、swiglu 7.88 µs；组 1/组 2 区间 45.78/42.06 µs。优化后耗时：前移量 0.004–0.013 ms/步（together 重叠）、1.40–1.41 ms/步（串行上界）；主机是瓶颈，前移不等于 tok/s 增益，声称的 2.0–2.4 ms 不成立。

**host arena 全落 hugepages**

路径：`experiments/alchemist/arena-hugepages/`。文件名：`arena_hugepages_test.cpp`。方法或行数：`MADV_HUGEPAGE + MADV_COLLAPSE` 覆盖 2×1 GiB host arena；本机 `HugePages_Total=0`，hugetlb 不可测。优化前行为：默认 THP，读 35.02 GB/s。优化后行为：79.9% 的 2 MiB 区间落大页。优化前耗时：35.02 GB/s（`MADV_NOHUGEPAGE` 22.87 GB/s）。优化后耗时：22.78 GB/s（对默认 −35.0%）。声称的 28.5 → 31.4（9%）未复现。

**`router_group` 剥离 PCIe 写**

路径：`experiments/alchemist/router-group-pcie/`。文件名：`pcie_store.cl`。方法或行数：`pcie_store_host`（第 5 行）、`pcie_store_dev`（第 11 行）、`pcie_store_spread`（第 16 行）；10 KB `jobs->x` store 从 PCIe host 写改为 device 写，另测按 group 分散写。优化前行为：host store。优化后行为：device store。优化前耗时：host jobs W=1 10.417 µs，48 次 0.500 ms；10 KB store lx=256 1.841 µs。优化后耗时：device jobs 10.417 µs（1.00x），48 次 0.500 ms；10 KB store lx=256 2.002 µs。声称的单次 33.6 µs / 1.61 ms 未复现。

**`hc_up_mix_xmx` 权重打包**

路径：`experiments/alchemist/hc-up-mix-pack/`。文件名：`hc_up_mix_pack.cl`。方法或行数：`hc_up_mix_xmx_pack`（第 16 行），W 预打包成 `[N/8][K/16][8][16]`。优化前行为：按原布局读 W。优化后行为：按打包布局读，输出逐位相同。优化前耗时：冷缓存 W=1/2/8/16 为 23.218/24.765/35.749/57.824 µs；warm W=1 15.188 µs。优化后耗时：冷缓存 20.755/21.893/33.719/56.019 µs（1.03–1.13x）；warm W=1 14.133 µs（1.07x）。声称的 33.7 → 21 µs 未复现。

**`hc_norm_next` / `gdn_recur` 提占用率**

路径：`experiments/alchemist/gdn-occupancy/`。文件名：`gdn_occupancy.cl`。方法或行数：`hc_norm_next_seg`（第 43 行）+ `hc_norm_next_merge`（第 59 行）拆两段；`gdn_recur_split`（第 80 行）+ `gdn_recur_finish`（第 138 行）拆四段；归约顺序不变。优化前行为：`hc_norm_next`、`gdn_recur` 各单内核。优化后行为：按段拆成多次启动，输出逐位相同（o、state、oa8）。优化前耗时：`hc_norm_next` W=1/2/8/16 为 3.834/3.835/4.083/4.373 µs；`gdn_recur` rows=1 gy=1、rows=1 gy=16、rows=2、rows=8、rows=16 为 10.935/11.023/18.315/63.047/122.597 µs。优化后耗时：`hc_norm_next` 4.567/4.636/5.020/5.349 µs（0.81–0.84x）；`gdn_recur` 11.792/11.946/19.501/64.769/125.237 µs（0.92–0.98x）。

**去掉 49 个 part 的 split/fence**

路径：`experiments/alchemist/split-removal/`。文件名：`split_bench.cl`；`host_flag.cl`。方法或行数：`part_kernel`、`seq_kernel`（`split_bench.cl:14,20`）；`publish`、`wait_flag`（`host_flag.cl:5,20`）；48 个 part 录进一个 list，主机轮询可见 seq 或等 GPU 事件。优化前行为：49 个 part，每个 split/fence。优化后行为：48 个 part 单 list + 事件通知。优化前耗时：48 part 5,912.96 µs，折合 49 part 6.036 ms/步。优化后耗时：单 list + 事件 5,681.84 µs（省 231.12 µs）；无通知的 seq 轮询 1,896.73 µs，折合 49 part 1.936 ms/步。内核写 host 内存的 seq 在 list 内对主机不可见：单独 publish 122.81 µs 可见，后接 9 ms 内核则 9,257.53 µs 可见；事件通知 123.78 µs。`ENGINE_NO_HOST_POLL=0` 的请求全部 completion=0；步时主项是等 CPU 专家（`router-early/`：moe_down_g 后 gap 490.7 µs/层）。

**gate+up 融合**

路径：`experiments/alchemist/matvec-mlp/`。文件名：`matvec_gu.cl`；`matvec_gu.h`。方法或行数：`matvec_gu_ks`（`matvec_gu.cl:43`），一次启动同时算共享专家的 gate/up，共享同一 unit 的 activation 读取。优化前行为：`sh_gate`/`sh_up` 两次启动放在同一 `together` 区。优化后行为：单次启动。优化前耗时：串行两次 31.82/33.13/29.43/32.19 µs；together 20.52/21.09/18.59/27.14 µs（Q4_K/Q5_K/Q6_K/IQ4_XS，ntok=6）。优化后耗时：融合 33.02/34.48/30.21/45.00 µs；ntok=8 为 together 的 1.63–1.67x。端到端 22.4 → 21.6 tok/s 为噪声，~0.1 ms/步的预测无收益。

**decode 的向量化解码与行循环提前退出**

路径：`experiments/alchemist/decode-vec/`。文件名：`decode_vec.h`；`matvec_vec.cl`。方法或行数：`iq4_unpack`（第 114 行）的 `vload4`；`decode_unit`（第 150 行）里 Q8_0 的 `vload8`、Q4_0/Q5_0/Q5_1、Q3_K/Q5_K/Q6_K（各 `vload4`×2）、Q4_K 的 `vload8`、Q2_0/IQ3_XXS/IQ3_S 的 `vload2`、IQ2_S 的 `ld_u32`；`load_act`（第 510 行）的 `vload4`×2；`matvec_vec.cl` 的 `row_dot`（第 48 行）、`row_dot_g`（第 119 行）的 `if (t >= ntok) break;`。优化前行为：逐字段 `dec_u32`，MAXT 个 token 迭代全部展开、每个体判空。优化后行为：整块读、越过行数即退出，输出逐位相同（90 组 `memcmp == 0`）。优化前耗时：MAXT=1（一行步用的模块）Q4_K 3,072×2,560 14.340 µs、Q5_K 16.645、Q6_K 124,160×2,560 651.770、IQ4_XS 320×2,560 5.037、IQ4_NL 2,560×320 4.609、Q8_0 4.051；MAXT=8 的 dense Q4_K ntok 1/6 为 17.418/27.932 µs。优化后耗时：14.274（1.005x）、16.632（1.001x）、651.864（1.000x）、5.048（0.998x）、4.653（0.990x）、4.059（0.998x）：MAXT=1 下提前退出是死代码，这一档就是向量化读本身，等于无收益；MAXT=8 的 dense 快 1.19x/1.07x，但 head 在 ntok=6 慢 1.6%，一行步在接线前已是 MAXT=1 模块（与 break 版同级），加权 6 行步约省 0.16 ms、1 行步 0 ms，不抵 fork 一个头文件与 18 个模块的代价。本机双 A770 手动复测并确认：不接线。

**df.blocks 退避跳过**

路径：`experiments/alchemist/df-skip/`。文件名：`stop_trace.c`、`replay.py`。方法或行数：每 plan 读 `engine_stats` 差值，记逐轮 stop 与耗时；`replay.py` 重放 (trigger_streak, skip_steps)。优化前行为：每个请求都跑 5 层 block pass（中位 5.0 ms）加 lm_head。优化后行为：规格的触发条件“kStopP 且 0 草案”在 150 与 163 轮里一次都没出现，状态机不会置位；“accept 0 的轮”占 10.7%/19.6% 但下一轮再浪费的概率 0.000/0.125（基准 0.080/0.144），不聚集。优化前耗时：一轮 77.2 ms 出 3.33 token，加 5.0 ms draft pass 为 24.7 ms/token；普通步 33.3 ms 出 1 token，加一次 context pass 为 33.4。优化后耗时：规格策略 0 次触发、0 收益；其余信号 × (2,1)/(2,2)/(3,2)/(1,1) 的净得失在 ±1.6% 以内，多数为负。

## 正优化但是不bit for bit

**hc_down ksplit 8 → 16**

路径：`experiments/alchemist/hc-down-scalar/`。文件名：`hc_ks16.h`；`hc_ks16_prod_test.cpp`。方法或行数：`hc_down_ks16`（`hc_ks16.h:9-13`）；`mv_xmx_bf16` 的 hc_down 启动改为 ksplit=16/local=256。优化前行为：ksplit=8，local=128。优化后行为：ksplit=16，local=256；`yb` 逐位相同，`y` 最大差 769/3386 ULP。优化前耗时：ntok=1/8 54.88/95.94 µs；decode 记录窗口 101.3 µs。优化后耗时：ntok=1/8 29.83/61.13 µs（1.84x/1.57x）；decode 记录窗口 80.1 µs（1.26x），hc_down 约占步时 22%，净 ~4.5%，低于 ±5% 噪声：两次 decode 22.4 → 23.3/22.2 tok/s，无稳定增益；e2e 5/5 轮文本不同（1–2 ULP 经 MoE 路由放大）。

**`mv_bf16_ks_hpg`（hc_down 标量 GEMV）**

路径：`experiments/alchemist/hc-down-scalar/`、`experiments/alchemist/dpas-order/`。文件名：`hc_down_ks.cl`；`dpas_probe.cl`。方法或行数：`mv_bf16_ks_hpg` 为 main-alchemist `kernels/common.cl:231` 的原样拷贝，每行一个 256 线程工作组，K 切 8 给 8 个 16-lane 子组；`dpas_probe` 每子组一条 k16 DPAS，共 85 种候选求和结构。优化前行为：`mv_xmx_bf16`，8 个 8-lane 子组按 K 切片，DPAS k16 链。优化后行为：标量 GEMV；down 行约 78% 值不同、注入行 88% 不同、yb 每 2560 值约 1 个翻转；对 long double 精确和（16 批 × 324 列）标量 RMS 4.87e-7、最大 2.55e-6、正确舍入 1304/5184，production 为 1.28e-6、5.41e-6、593/5184；真实权重（层 0/1/24/47）与层 0 真激活上标量 RMS 低 2.7–3.9x、正确舍入多 1.9–2.5x；XMX 只算 4 个注入行仍要 51.1 µs（N=324 为 50.5 µs），hybrid 0.85–0.88x；DPAS 探针最高命中 59.44%，不能逐位复现。优化前耗时：ntok=1/2/8/16 为 50.52/57.05/95.84/177.82 µs。优化后耗时：5.49/7.42/18.45/35.22 µs（9.20/7.69/5.20/5.05x）。

**其余 14 个 BF16 乘积与 `hc_up_mix_hpg`**

路径：`experiments/alchemist/hc-down-scalar/`。文件名：`bf16_hpg.cl`；`hc_up_mix_hpg.cl`（生产路径在 `kernels/models/qwen4exp/alchemist/`）；`hc_hpg_shapes_test.cpp`；`hc_hpg_r8_test.cpp`。方法或行数：`mv_bf16_ks_hpg`（rows ≤ 1024，每行一个工作组，K 切 4 或 8）与 `mv_bf16_hpg`（rows > 1024，两行一个 16-lane 子组、整个 K 在 lane 上，4 个子组一工作组），移植 main-alchemist `kernels/common.cl:231` 与 `:262`，K 对一步的所有行只扫一遍，按 `-DSTEP_ROWS=8` 与 16 各编一个模块；`hc_up_mix_hpg` 移植 main-alchemist `kernels/models/qwen4exp/layer.cl:113-205`，local 256（16 子组），每子组 2 个值，8 行一片。优化前行为：`mv_xmx_bf16`（DPAS k16 链）与 `hc_up_mix_xmx`。优化后行为：标量块读；14 个乘积合起来对 long double 的 RMS 8.533e-7 → 4.176e-7（32 行 × 5 个 ntok × 14 个乘积，12,992 个值），`ab` 在 T=1/2 略差、其余 13 个更低；`yb` 逐位或每 2560 个值 1 个末位之差，`xa8` 每行约 8 个字节的量化码不同。优化前耗时（暖，T=1）：hc_down 112.34、router 29.72、ab 12.11、idx_w 29.51、df_akp 29.51、df_mkp 29.63、df_kv 29.82、ple_k 155.20、ple_v 56.78、df_fc 327.35、df_qkv 56.98、df_o 46.79、df_gu 121.29、df_down 91.00、hc_up_mix 17.52 µs。优化后耗时：9.24（12.16x）、4.95（6.00x）、4.31（2.81x）、5.19（5.69x）、5.21（5.67x）、5.23（5.67x）、6.95（4.29x）、152.42（1.02x）、12.71（4.47x）、173.46（1.89x）、14.57（3.91x）、11.04（4.24x）、118.50（1.02x）、55.98（1.63x）、11.88（1.47x）µs；`ple_k` 与 `df_gu` 的权重 39–52 MB 各读一遍，两者都贴着 330 GB/s 的带宽上限，暖态只 1.02x，冷态 1.27–2.29x；T=16 时 ple_k 1.21x、df_gu 1.53x。`hc_up_mix` 暖态随 token 数下降（T=8 0.88x、T=16 0.82x），冷态 1.78–2.16x；改成 16 行一次扫完更差（T=1 1.39x）。y 在 host 内存时（`ENGINE_NO_P2P=1` 下 DFlash 的 `o`/`down`）df_o 5.32x、df_down 1.60x，窄写没有拖慢。8 行构建对 16 行构建 0.98–1.06x。端到端 tok/s 未测。

## 正优化但目前无用

**MTP expert 两项子组 launch**

路径：`experiments/alchemist/mtp-wg2/`。文件名：`mtp_wg2.cmake`；`kernels/quant/matvec.cl`。方法或行数：`mtp_wg2.cmake:2-6` 的 `-DWG_SG=2`，IQ4_NL 专家模块每工作组 32 线程；MTP 的 gate/up 与 down 换用该模块。优化前行为：默认 `WG_SG=4`，每工作组 64 线程。优化后行为：每工作组 32 线程，输出逐位相同；DFlash 路径没有 MTP 专家块，当前部署用不到。优化前耗时：gate/up 45.026 µs；down 17.731 µs。优化后耗时：gate/up 33.875 µs（1.33x）；down 17.415 µs（1.02x）。

## 待确认优化

**part 提交与 fence 等待串行**

路径：`experiments/alchemist/submit-overlap/`。文件名：`submit_overlap_test.cpp`。方法或行数：`split_decode.h` 先 `synchronize_part(mi)` 再 `execute_part(mi+2)`；提议先提交、后同步。优化前行为：同步 part mi 之后才提交 part mi+2，提交不覆盖执行。优化后行为：先提交 part mi+2，再同步 part mi。优化前耗时：profile（128 token，decode 窗口 18.87 s）`card.submit` 10.88 s（57.6%），477 次 ≥1 ms、均值 22.6 ms；设备空闲 9.99 s（92%），执行内核 73 ms（1%）。优化后耗时：单卡 4 part 合成测试 2400/9600/24000 launches/part 两序比值 0.959/1.000/1.003x，提交合计 20.4–132.6 µs，无 ≥1 ms 提交；合成条件复现不出 13.5–22.6 ms 提交尖峰，重排收益未证实，需真实 decode 实测。

**matvec 稠密量化乘积**

路径：`experiments/alchemist/matvec-mlp/`。文件名：`kernels/quant/matvec.cl`。方法或行数：llama.cpp mmvq 每 16-lane 子组默认一行，rows > 6272 且 3–4 列时改两行（`ggml-sycl/mmvq.cpp:52`）；inferzero `gemv_v` 有窗口与寄存器预读（`decode.cl:2152`）。优化前行为：Q6_K 用 8 lanes，每子组两行。优化后行为：16 lanes 每行，加预读窗口。优化前耗时：362 次/步，均值 36 µs，13.1 ms/步，占 14.1%。优化后耗时：真实 rows 下 lanes 16 与 8 的取舍、预读收益未测。

**`hc_up_mix_xmx`（N=10240，K=320 bf16）**

路径：`experiments/alchemist/hc-up-mix16/`。文件名：`kernels/models/qwen4exp/layer.cl`。方法或行数：`hc_up_mix_xmx`（第 110 行）；inferzero `hc_up1` 每子组算一列、4 流复用一次读，并把 down partial 求和、silu、mix、量化融进同一 kernel（`ops_flashnext.cl:976`）。优化前行为：每 16 值一个子组，四段分开启动。优化后行为：每列一子组，四段融合。优化前耗时：192 次/步，43.7 µs/次，8.4 ms/步，占 9.0%。优化后耗时：耗时与 DPAS 的 20 次 k16 求和能否逐位复现未测。

**`mv_bf16_hpg`**

路径：main-alchemist 的 `kernels/common.cl`（本分支无实验）。文件名：`common.cl`。方法或行数：`mv_bf16_hpg`（第 262 行）、`bf16_row_accum`（第 134 行）、`bf16_post`（第 125 行）；行数大于 1024 的 bf16 乘积，行数不超过 1024 时用 `mv_bf16_ks_hpg`（第 231 行）。优化前行为：`mv_xmx_bf16`（第 198 行），每工作组 16 行，K 切 4/16。优化后行为：每子组 2 行、每工作组 4 行（32 线程）。优化前耗时：未测。优化后耗时：未测。

**`hc_up_mix_xmx` 的 HPG 标量版**

路径：main-alchemist 的 `kernels/models/qwen4exp/layer.cl`（本分支无实验）。文件名：`layer.cl`。方法或行数：第 113 行的 `ENGINE_HPG` 分支；每工作组 32 个值，`per_sg = 32 / nsg`，`lru` 暂存 lrb，`ns[8][Q_HC][32]` 协作暂存 `n`，`xs[8][32]` 汇总后写 x/xa/xb。优化前行为：XMX 版 `hc_up_mix_xmx`（`REQD_XMX_SG`），dpas 做 up 投影。优化后行为：标量 up 与 mix。优化前耗时：未测。优化后耗时：未测。

**`hc_combine_norm` 的 float4 改写**

路径：main-alchemist 的 `kernels/models/qwen4exp/layer.cl`（本分支无实验）。文件名：`layer.cl`。方法或行数：`hc_combine_norm`（第 358 行），`REQD_SG`；按 `lid`、`lid + 256`、`lid + 512` 三带 `vload4`/`vstore4`。优化前行为：每 256 个值一轮的标量循环，先把 `v`/`y`/`y1` 全部读入。优化后行为：三带 float4 读写，`dot(v, v)` 求和。优化前耗时：未测。优化后耗时：未测。

**`attn_split` 的 q 布局与 4 路点积**

路径：main-alchemist 的 `kernels/models/qwen4exp/layer.cl`（本分支无实验）。文件名：`layer.cl`。方法或行数：`attn_split`（第 903 行）；`q[ATT_GQA][16][17]` 的 padding 布局，16 项点积按 4 个部分和 `(p0 + p1) + (p2 + p3)` 合并。优化前行为：`q[ATT_GQA][Q_ATT_D]`，16 项串行累加。优化后行为：padded 布局，4 路 fma。优化前耗时：未测。优化后耗时：未测。

**route 的单遍 softmax**

路径：main-alchemist 的 `kernels/models/qwen4exp/layer.cl`（本分支无实验）。文件名：`layer.cl`。方法或行数：`route`（第 1062 行）；在 topk 读 logits 的循环里同时求 `mx` 与 `sum`，`sub_group_reduce_max`/`sub_group_reduce_add`，不再调 `rt_softmax`。优化前行为：`rt_softmax(logits)` 单独扫一遍 logits。优化后行为：与 topk 同一遍。优化前耗时：未测。优化后耗时：未测。

**`gdn_recur`(W=1)、`attn_split`、`router_group` 的 256-GRF 变体**

路径：main-alchemist 的 `core/models/qwen4exp/model.cpp` 与 `kernels/models/qwen4exp/CMakeLists.txt`（本分支无实验）。文件名：`model.cpp`。方法或行数：`q4_256` 用于 `gdn_recur`（第 1552 行，仅 `W == 1`）、`attn_split`（第 1595 行）、`router_group`（第 1620 行）；模块 `qwen4exp_256`/`_256_r8`。优化前行为：`q4`，默认 GRF。优化后行为：这三个入口用每线程 256 GRF 的模块。优化前耗时：未测。优化后耗时：未测；`layer-grf/` 只测了 `hc_up_mix_xmx`（1.00–1.01x）。

## 已接线

**热池自旋等待**

路径：`experiments/alchemist/spin-pool/`。文件名：`core/util/alchemist/spin_pool.h`；`core/tests/alchemist/spin_pool_test.cpp`。方法或行数：`SpinPool`（`spin_pool.h:23`）的 `kSpinUs`（`spin_pool.h:47`）；`Pool` 的开关分支在 `core/util/parallel.cpp:40-47`、`parallel.cpp:90-107`。优化前行为：`Pool::run` 每次 `make_shared<Job>`、加锁换 `job_`、`notify_all`，worker 算完回 `cv_.wait`。优化后行为：绑核的 `Model::pool_` 改由 `SpinPool` 承接，worker 先自旋 500 µs 等下一代，run 不分配、不唤醒仍在自旋的 worker，输出与 `runs_started()` 与上游一致。自旋要求每个 worker 有自己的一核：`cpu_threads` 默认 16 在 12 核上建 15 个 worker，热池仍睡眠，启动时打印一行说明。优化前耗时：48 次 run（每次 12 个 5.8 µs 的任务）间隔 100 µs 时每次 run 17.3–18.4 µs。优化后耗时：同一模式 6.1–6.3 µs（2.8x），间隔 500 µs 以内成立，600 µs 起与上游同档；层间隔未测，端到端 tok/s 未测。

**交换降频与交换池单线程**

路径：`experiments/alchemist/cpu-swap-vram/`。文件名：`bench.py`、`start.sh`。方法或行数：`swap_cadence_due`（`core/models/qwen4exp/alchemist/swap_tuning.h:12`）的 `kSwapMinPlans` 16、`kSwapMaxPlans` 32；`swap_pool_`（`core/models/qwen4exp/swap.cpp:230`）1 个 worker。优化前行为：单写者每 4 个 plan 一轮，至多每 16 个；交换池 3 个 worker。优化后行为：每 16 个 plan 一轮，至多每 32 个；交换池 1 个 worker。优化前耗时：生产构建 512 token decode 45.41 tok/s（6 次，40.98–48.15）。优化后耗时：58.14 tok/s（6 次，53.00–61.96）；profiler 构建 `swap.round` 2.23 → 0.55 ms/步，交换轮数 386 → 103。

**df_attn 子组块读**

路径：`experiments/alchemist/df-attn-sg/`；生产 `kernels/models/qwen4exp/alchemist/df_attn_hpg.cl`。文件名：`df_attn_sg.cl`、`df_attn_hpg.cl`。方法或行数：`df_attn_hpg`（第 22 行），每 sub-group 一个 cell，`sg_read_f32_8` 一次读 128 个 float，4 路 FMA，4 对打包一次 `intel_sub_group_shuffle_xor` 归约；`core/models/qwen4exp/dflash.cpp:358` 的开关分支。优化前行为：每 work-item 一个 cell 的一半 pair，8 次 `vload16` 跨步读。优化后行为：cell 只读一次；`part` 与上游差 ≤9.5e-6，`df_merge` 之后 ≤6.0e-7；fork 自身两次运行 token 一致（与上游臂的文本因 fork 既有 BF16 舍入差异而不同，记录不断言）。优化前耗时：n=2048、块 1/2/6 行为 140.4/148.7/168.0 µs。优化后耗时：71.2/89.0/152.9 µs（1.97x/1.67x/1.10x）；8 行块（客户端把 draft_max 设到 7）0.96x，fork 默认 5 个草案是 6 行块。

## 已确认待实施

无。
