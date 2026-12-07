# 移植优化记录

已完成优化：
- 256-GRF decode expert kernels：`moe_grf_test` gate A=8 924.6 → 62.3 µs（14.84x），down 0.97x（5% 内）
- Alchemist big-tile prompt products：`big_tile_test` fp16/bf16 3.13–4.32x（T512–4352）
- hc_down banded big tile：big tile 路径内，336 宽行距的 hc_down 同位；加速计入上项 3.13–4.32x
- Hyper-connection combine split：`hc_split_test` W=1/2/8 14.0–15.1 → 6.1–6.5 µs（2.30–2.31x）

负优化：
- swap 批量拷贝：6.2 ms → 11.9–13.5 ms，host 源逐条 bind 约 52 µs
- matvec `WG_SG=2`：rows 16–4096 为 0.83–0.88x
- moe `MOE_WG_ROWS=16`：A=1–8 为 0.95–1.03x，随 token 数与乘积混合
- layer 256-GRF（`hc_up_mix_xmx`）：1–16 rows 为 1.00x

待确定优化：
- HPG sub-group kernel rewrite：layer 与产品内核按 HPG 子组重写，改动大，未声明 FP 顺序不变
- `hc_up_mix_xmx16`：上游以 HPG 标量 `hc_up_mix` 为参照；本分支参照是 XMX 内核，未验证逐位相同
- bf16 product 四行一 work-group：目标是 `mv_bf16_hpg`，本分支没有该内核
- MTP expert 两项子组 launch：依赖 matvec `WG_SG=2`，该项已判负

# Unported alchemist optimizations

Four optimizations on `main-alchemist` that `alchemist` lacks, ported far enough to measure. Each keeps the
upstream output's bits. None is faster on this machine. The numbers are a rerun after a reboot with no background
load. Measured 2026-12-07 on two A770 cards with `ENGINE_NO_P2P=1` and the runtime's 12.55.8 kernel binaries.

The files here are the measurements, not build targets. To wire one back in, follow [Rebuild](#rebuild).

| Item | Change | Measured |
| --- | --- | --- |
| Swap copies | A round's cache and map copies on one regular list a card | immediate 6.2 ms; regular 11.9–13.5 ms; copy engine 11.9 ms |
| matvec work-groups | `-DWG_SG=2`, 32 threads a work-group | 0.83–0.88x on rows 16, 80, 300, 1,024 and 4,096 |
| Expert product work-groups | `-DMOE_WG_ROWS=16` on the 256-GRF modules, h's a8 from `quantize_a8` | 0.95–1.03x, mixed by token count and product |
| Layer 256 GRF | `qwen4exp_grf` modules at 256 GRF per thread | `hc_up_mix_xmx` 1.00x on 1, 2, 8 and 16 rows |

The immediate swap path wins because recording a host-source copy on a list binds the source (about 52 µs a
copy here) while an immediate append costs about 2 µs. A copy-engine list does not avoid the bind.

The positive control is the already-applied 256-GRF expert modules (`kernels/models/qwen4exp/alchemist/moe_grf.cmake`):
at gate and up with 8 tokens' assignments, the upstream module takes 2,302 µs and the 256-GRF module 63 µs. The
harness finds real wins.

Not measured: the HPG sub-group kernel rewrite, which is large and does not claim the same floating-point order;
and `hc_up_mix_xmx16`, whose upstream reference is the scalar HPG kernel this branch does not have (the branch's
reference is the XMX kernel).

## Rebuild

1. `kernels/quant/matvec.cl`: put `#define WG_SG 4` inside `#ifndef WG_SG`.
2. `shared/moe_tile.h`: put `#define MOE_WG_ROWS 32` inside `#ifndef MOE_WG_ROWS`.
3. `kernels/CMakeLists.txt`: include `matvec_wg2.cmake` and `moe_wg16.cmake`.
4. `kernels/models/qwen4exp/CMakeLists.txt`: include `layer_grf.cmake`.
5. `core/tests/CMakeLists.txt`: add the four tests, with their sources' full paths:

```cmake
engine_test(swap_copy_test GPU SOURCES ${CMAKE_SOURCE_DIR}/experiments/alchemist-unported-2026-12-07/swap_copy_test.cpp)
engine_test(matvec_wg2_test GPU SOURCES ${CMAKE_SOURCE_DIR}/experiments/alchemist-unported-2026-12-07/matvec_wg2_test.cpp)
engine_test(moe_wg16_test GPU SOURCES ${CMAKE_SOURCE_DIR}/experiments/alchemist-unported-2026-12-07/moe_wg16_test.cpp)
engine_test(hc_up_grf_test GPU SOURCES ${CMAKE_SOURCE_DIR}/experiments/alchemist-unported-2026-12-07/hc_up_grf_test.cpp)
```

6. Build the targets and run each with `ENGINE_NO_P2P=1`. `swap_copy_test` includes `swap_copy.h` from its own
   directory; the other three include the branch's headers.
