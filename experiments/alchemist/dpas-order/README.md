# DPAS k16 求和顺序探针

判断 Xe-HPG 8×16×8 bf16 DPAS 的一条 k16 点积能否用标量 fp32 运算逐位复现，为 hc_down 的标量路径提供依据。

测量条件：双 A770 单卡，`ENGINE_NO_P2P=1`，运行时内核二进制 12.55.8。

方法：`dpas_probe.cl` 的每个 8-lane 子组执行一条 `intel_sub_group_bf16_bf16_matrix_mad_k16`。A 按 `kernels/include/xmx_hpg.h` 的 `xmx_load_a8` 布局（lane 持 2 个 K，分量 m 为行），B 按 `xmx_load_b`（lane 为列），C 为随机 fp32 累加器。8192 个探针 × 8×8 结果 = 524288 条点积。bf16×bf16 的乘积在 fp32 中精确，差异只来自加法顺序和精度。主机按同一布局重算，对比候选结构。

命中率（与硬件结果逐位一致）：

| 候选 | 命中 |
|---|---|
| 对齐定点，26 位小数，就近舍入 | 59.44% |
| 正确舍入的精确和（double 累加后一次舍入） | 58.74% |
| stride-4 分组精确和 | 55.43% |
| 逐项累加，acc 在首 | 49.34% |
| 二叉归约后加 acc | 45.43% |
| half8、pair、cons-4、stride-4 树、tree acc leaf、seq acc at、RZ 等其余候选 | ≤54.20% |

没有候选达到 100%。DPAS 的 16 项点积不是任何一种简单 fp32 顺序，不是正确舍入的精确和，也不是 24–32 位定点累加。

接入：`dpas_order.cmake` 加入 `kernels/CMakeLists.txt`，`dpas_order_test` 加入 `core/tests/CMakeLists.txt`，运行 `ENGINE_NO_P2P=1 ctest -R dpas_order_test`。
