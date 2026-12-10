# decode 的向量化解码与行循环提前退出

main-alchemist 的 `kernels/quant/decode.h` 用 `vload2/4/8` 一次读整块字段，`kernels/quant/matvec.cl` 用
`if (t >= ntok) break;` 让 token 循环提前退出。本目录把它们量在本分支，结论：负优化，不接线。本机双 A770
手动复测并确认过。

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

## 正确性

6 组类型 × {matvec, matvec_ks（lanes 8）} × ntok = 0/1/2/3/4/6/8 × MAXT=1/8，与上游同 lanes 模块的 `y` 逐字节
`memcmp == 0`，共 90 组。ntok=1 的每组另与 CPU 双精度值比，相对误差 7.1e-08–1.06e-07。ntok 越界（0）两边都不
写 `y`，保留调用前的 NaN 位型。

## 实测

冷读，µs；「旧」是上游 `matvec_<type>_l<lanes>`，「新」是 `exp_mvvec_` 同名模块。`MAXT=1` 的循环只有一次
迭代，提前退出在其中是死代码，所以那一档量到的就是向量化读本身；这一档又是一行步在生产里用的模块
（`maxt1.cmake`）。

| 形状 | MAXT | ntok | 旧 | 新 | 加速 |
|---|---|---|---|---|---|
| head Q6_K 124,160×2,560 | 1 | 1 | 651.770 | 651.864 | 1.000x |
| head Q6_K 124,160×2,560 | 8 | 1 | 652.239 | 650.595 | 1.003x |
| head Q6_K 124,160×2,560 | 8 | 6 | 773.240 | 786.094 | 0.984x |
| dense Q4_K 3,072×2,560 | 1 | 1 | 14.340 | 14.274 | 1.005x |
| dense Q4_K 3,072×2,560 | 8 | 1 | 17.418 | 14.653 | 1.189x |
| dense Q4_K 3,072×2,560 | 8 | 6 | 27.932 | 26.123 | 1.069x |
| dense Q5_K 3,072×2,560 | 1 | 1 | 16.645 | 16.632 | 1.001x |
| dense Q5_K 3,072×2,560 | 8 | 1 | 19.382 | 16.867 | 1.149x |
| dense Q5_K 3,072×2,560 | 8 | 6 | 30.029 | 28.479 | 1.054x |
| sh_gate/up IQ4_XS 320×2,560 | 1 | 1 | 5.037 | 5.048 | 0.998x |
| sh_gate/up IQ4_XS 320×2,560 | 8 | 1 | 5.908 | 5.437 | 1.087x |
| sh_gate/up IQ4_XS 320×2,560 | 8 | 6 | 9.773 | 9.866 | 0.991x |
| sh_down IQ4_NL 2,560×320 | 1 | 1 | 4.609 | 4.653 | 0.990x |
| sh_down IQ4_NL 2,560×320 | 8 | 1 | 5.270 | 4.758 | 1.108x |
| sh_down IQ4_NL 2,560×320 | 8 | 6 | 7.331 | 6.987 | 1.049x |
| sh_down Q8_0 2,560×320 | 1 | 1 | 4.051 | 4.059 | 0.998x |
| sh_down Q8_0 2,560×320 | 8 | 1 | 4.425 | 4.203 | 1.053x |
| sh_down Q8_0 2,560×320 | 8 | 6 | 6.524 | 6.422 | 1.016x |

## 结论

向量化读本身没有收益：六组形状 0.990–1.005x。

提前退出只对 MAXT=8 模块、ntok < MAXT 的步有效，且只在小形状上：dense 3,072×2,560 在 ntok 1/2/3 快
1.19/1.18/1.16 倍，ntok=6 是 1.07 倍；head 在 ntok=6 慢 1.6%，sh_gate/up 慢 0.9%。head 的 650 µs 是 400 GB/s
的带宽下限，指令数不是它的瓶颈。

一行步是 decode 的主体，而它在接线前就用 `maxt1.cmake` 的 MAXT=1 模块（14.340 µs），break 版是 14.653 µs，
两者同级——本分支早先那次「一行步换 MAXT=1 模块」的改动已经把这块收益拿走了。

按每步调用次数加权（估算：head 1 次、dense 2 次 × 48 层、sh_gate/up 2 次 × 48 层、sh_down 1 次 × 48 层）：
6 行步约省 0.16 ms，1 行步约省 0。plan 的预期是 0.8–1.0 ms/步。收益不抵改动：要留下它得 fork 一个 795 行的
头文件、一个 161 行的内核源文件，再加 18 个模块，而换来的只是多行步的那一点点。

另有一组更宽档的数字在接线版上量到（`core/tests/alchemist/mv_vec_test.cpp`，PR #29）：12 个 token 时六个形状
都更快，1.04–1.15x，head 也有 1.056x，因为 16 次迭代里有 4 次不再展开。那组数改变了多行步的幅度，没有改变
一行步（decode 的主体）为 0 这个结论，所以仍判负优化。

本机（双 A770）手动复测并确认：按负优化处理，不接线。

## 参考

- main-alchemist `kernels/quant/decode.h:108` `iq4_unpack`、`:146` `decode_unit`、`:504` `load_act`。
- main-alchemist `kernels/quant/matvec.cl:43`、`:115`。
