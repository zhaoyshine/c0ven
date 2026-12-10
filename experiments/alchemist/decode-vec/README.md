# decode 的向量化解码与行循环提前退出

main-alchemist 的 `kernels/quant/decode.h` 用 `vload2/4/8` 一次读整块字段，`kernels/quant/matvec.cl` 用
`if (t >= ntok) break;` 让 token 循环提前退出。本目录把它们实测，再决定是否接线。结论：接线了，收益在多行步上，
一行步是一个换一个的同档；数字见下面「实测」，代码在 `kernels/models/qwen4exp/alchemist/`。

测量条件：双 A770 单卡运行，`ENGINE_NO_P2P=1`，内核二进制 12.55.8。冷读：每个形状分配多份权重副本，总量
≥ 32 MiB（A770 的 L2 是 16 MiB），64 次发射在一份副本上轮转后再换下一份，7 轮取中位。热读会把改动省下的
指令数藏在 L2 里，看不出差别。

## 文件

| 文件 | 内容 |
|---|---|
| `decode_vec.h` | `kernels/quant/decode.h` 的拷贝，合入 main-alchemist 的 `#ifndef LAYOUT_FILE` 向量化分支 |
| `matvec_vec.cl` | `kernels/quant/matvec.cl` 的拷贝，`#include "decode_vec.h"`，`row_dot`/`row_dot_g` 的 token 循环改 `break` |
| `decode_vec.cmake` | 6 组 (type, lanes) × MAXT=8/1 的实验模块 `exp_mvvec_<type>_l<lanes>[_maxt1]` |
| `decode_vec_test.cpp` | 逐位比较与冷读计时 |

runs 布局下这些类型被向量读的字段，偏移与每块步长都是 4 字节的倍数（`shared/quant.h:88-160`）；W 与 `ld_u32`
的要求相同，4 字节对齐。所以向量读不引入新的对齐前提。

6 组 (type, lanes)：Q4_K/Q5_K/Q6_K/IQ4_XS 用 lanes 8，IQ4_NL/Q8_0 用 lanes 4。

## 接线（测量件不入构建目标）

```
kernels/CMakeLists.txt:     include(${CMAKE_SOURCE_DIR}/experiments/alchemist/decode-vec/decode_vec.cmake)
core/tests/CMakeLists.txt:  engine_test(decode_vec_test GPU SOURCES
                              ${CMAKE_SOURCE_DIR}/experiments/alchemist/decode-vec/decode_vec_test.cpp)
```

测试在沙箱内看不到 `/dev/dri`，用用户级 systemd 在宿主命名空间跑：
`systemd-run --user --wait --collect --pipe --quiet /bin/sh build/run_tests_host.sh -R decode_vec_test -V`。

接进生产的是 `kernels/models/qwen4exp/alchemist/` 下的同名文件，由 `core/tests/alchemist/mv_vec_test.cpp`
覆盖：108 组比较，`ALCHEMIST_PREF_ON=1` 与 `=0` 两档各一个用例。十六个 token 的档（`_t16_vec`）也在其中。

## 正确性

6 组类型 × {matvec, matvec_ks（lanes 8）} × ntok = 0/1/2/3/4/6/8 × MAXT=1/8，与上游同 lanes 模块的 `y` 逐字节
`memcmp == 0`，共 90 组。ntok=1 的每组另与 CPU 双精度值比，相对误差 7.1e-08–1.06e-07。ntok 越界（0）两边都不
写 `y`，保留调用前的 NaN 位型。

## 实测

冷读，µs；「旧」是上游 `matvec_<type>_l<lanes>`（`W == 1` 时是 `_maxt1`），「新」是 `_vec` / `_t16_vec` /
`_maxt1_vec`。下表是接线后 `mv_vec_test` 的输出。

| 形状 | W=1, n=1 | W=8, n=6 | W=16, n=12 |
|---|---|---|---|
| head Q6_K 124,160×2,560 | 652.191 → 651.795（1.001x） | 772.271 → 785.327（0.983x） | 1,143.185 → 1,082.645（1.056x） |
| dense Q4_K 3,072×2,560 | 17.406 → 14.274（1.219x） | 27.927 → 26.147（1.068x） | 48.713 → 42.464（1.147x） |
| dense Q5_K 3,072×2,560 | 19.370 → 16.641（1.164x） | 30.050 → 28.409（1.058x） | 50.834 → 46.660（1.089x） |
| sh_gate/up IQ4_XS 320×2,560 | 5.914 → 5.047（1.172x） | 9.774 → 9.875（0.990x） | 19.075 → 18.414（1.036x） |
| sh_down IQ4_NL 2,560×320 | 5.286 → 4.625（1.143x） | 7.320 → 6.980（1.049x） | 12.118 → 11.280（1.074x） |
| sh_down Q8_0 2,560×320 | 4.437 → 4.059（1.093x） | 6.498 → 6.421（1.012x） | 9.712 → 9.263（1.048x） |
| 层内后五个形状合计 | — | 81.569 → 77.833（1.048x） | — |

## 结论

两处改动分工清楚，各归一类。

向量化读本身没有收益。MAXT=1 的循环只有一次迭代，提前退出在其中是死代码，所以那一档量到的就是向量化读：
实验里的六组形状 0.990–1.005x。一行步在接线前用 `maxt1.cmake` 的 MAXT=1 模块，接线后换成 `_maxt1_vec`，
两者同级；表里 `W=1` 那列的 1.09–1.22x 是对着**上游 MAXT=8 模块**（开关关掉时走的那个）比的，不是相对接线前。

提前退出对多行步有效，宽度越大越明显。`W=8`（六个 token）dense 1.07 倍、sh_down 1.05 倍、sh_gate/up 0.99 倍
（行少 K 长，本来就受带宽限制）、head 0.98 倍。`W=16`（十二个 token）连 head 都快 5.6%：十六个迭代里有四个
不再展开。head 的 652 µs 是 400 GB/s 的带宽下限，指令数不是它的瓶颈，它在两个宽度上的差别只来自跳过的迭代。

层内五个形状在六 token 下合计 81.6 → 77.8 µs（1.05x）。按每步调用次数加权（估算：head 1 次、dense 2 次 ×
48 层、sh_gate/up 2 次 × 48 层、sh_down 1 次 × 48 层）的 6 行步约省 0.17 ms，1 行步约省 0。

计划里这道门是：6 行步省 0.8–1.0 ms，冷缓存加速不低于 5%，否则止损。实测没到这个数——1 行步是把既有的 MAXT=1
模块换成一个同档的，6 行步只有 0.17 ms，head 在六 token 还慢 1.6%。接线是按 owner 的决定做的：多行步的收益
成立且逐位一致，代价是 fork 一个头文件、一个内核源文件与 18 个模块。

## 参考

- main-alchemist `kernels/quant/decode.h:108` `iq4_unpack`、`:146` `decode_unit`、`:504` `load_act`。
- main-alchemist `kernels/quant/matvec.cl:43`、`:115`。
- `experiments/alchemist/README.md`「已落地」里的两条即本实验的结论。
