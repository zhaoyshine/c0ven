# 路由前移的最小验证

## 口径

| 项 | 值 |
| --- | --- |
| 主 profile | `cache/profiles/c0ven-profile-20261208-145240-414.jsonl`（719 MB，1,281 个 `decode.split`） |
| 对照 | `c0ven-profile-20261208-155411-153.jsonl`（713 MB，1,281 步）；`c0ven-profile-20261208-155743-427.jsonl`（366 MB，641 步） |
| 脚本 | `experiments/alchemist/router-early/router_early_analysis.py`，stdlib，流式 |
| 运行 | `python3 router_early_analysis.py <profile>`（719 MB 约 12 s） |
| 时钟 | kernel 与 `gpu.gap` 用设备时间戳；`cpu.expert`、`decode.split` 用 `CLOCK_MONOTONIC` |

- 每个 `decode.split` 是一个 decode step；其直接子 span 的发射顺序即命令列表顺序。
- kernel span 的 `args.a0` 是层；`gpu.gap` 的 `args.a1` 是层。区间用 kernel 的 `start_ns` 与 `dur_ns`，同一设备时钟。
- 只对 kernel 与 `gpu.gap` 的时长求和；`cpu.expert` 只用来定位 part 边界，不做跨时钟相减。
- part 边界没有显式 span：每个 miss 层的 `swiglu_a8` 之后紧跟一个 `cpu.expert`。步的 part 数 = `cpu.expert` 数 + 1。
- 层内实测顺序（主 profile 61,488/61,488 层一致）：`hc_up_mix_xmx` → `mv_xmx_bf16`（gx=33，router）→ `matvec_ks`（sh_gate）→ `matvec_ks`（sh_up）→ `router_group` → `swiglu_a8` → [`cpu.expert`] → `moe_gate_up_g`。

## 结构与顺序

| 指标 | 145240 | 155411 | 155743 |
| --- | ---: | ---: | ---: |
| router_group / 步 | 48 | 48 | 48 |
| cpu.expert / 步（均值，p50） | 47.69, 48 | 47.72, 48 | 47.70, 48 |
| part / 步（cpu.expert + 1，均值，p50） | 48.69, 49 | 48.72, 49 | 48.70, 49 |
| 顺序符合的层 | 61,488/61,488 | 61,488/61,488 | 30,768/30,768 |
| swiglu 后紧跟 cpu.expert | 61,088/61,088 | 61,129/61,129 | 30,577/30,577 |
| swiglu 与 split 之间的其它 kernel | 0 | 0 | 0 |

## 每层时长（145240，µs）

| span | count | mean | p50 | p90 |
| --- | ---: | ---: | ---: | ---: |
| router bf16mv | 61,488 | 25.65 | 25.52 | 26.25 |
| sh_gate | 61,488 | 9.82 | 9.69 | 11.15 |
| sh_up | 61,488 | 9.17 | 9.27 | 11.20 |
| router_group | 61,488 | 33.61 | 32.76 | 36.82 |
| swiglu_a8 | 61,488 | 7.88 | 7.92 | 7.97 |
| cpu.expert（CPU 取专家，432 µs 窗口） | 61,088 | 432.19 | 406.18 | 640.34 |
| gpu.gap after moe_down_g | 61,488 | 490.69 | 330.89 | 583.44 |

## together 组与同设备重叠

代码把 `router`、`sh_gate`、`sh_up` 放在第一个 `together(true/false)` 组，`router_group`、`swiglu_a8` 放在第二个组，组之间是 barrier（`core/models/qwen4exp/model.cpp:1504-1521`）。decode 的 list 以 `in_order=false` 创建（`model.cpp:1304`），所以组内 launch 在生产中可以重叠（`core/ze/ze.h:193-195`）。

按设备时间戳逐层算区间：

| 指标 | count | mean µs | p50 µs | p90 µs |
| --- | ---: | ---: | ---: | ---: |
| 组1 区间（router 起，到三者最晚结束） | 61,488 | 45.78 | 46.20 | 48.13 |
| 组1 max（三者最长） | 61,488 | 25.65 | 25.52 | 26.25 |
| 组2 区间（router_group 起，到两者最晚结束） | 61,488 | 42.06 | 41.25 | 45.31 |
| 组2 max（两者最长） | 61,488 | 33.61 | 32.76 | 36.82 |

- 组1 内 router、sh_gate、sh_up 有重叠的层：0/61,488。组1 max 是 router 的层：61,483/61,488。
- 组2 内 router_group 与 swiglu 有重叠的层：0/61,488。组2 max 是 router_group 的层：61,488/61,488。
- profile 的 kernel 严格串行，相邻 gap 均值 0.63 µs，与 tracing 对每次 launch 插 barrier 的行为一致（`core/ze/ze.cpp:601`、`:667`）；这个串行调度是 profile 的产物，不能当作生产调度。生产按 `together` 组可重叠（`docs/measurements/MEASUREMENTS.md` 的 2026-10-16 行：一次 decode step 17.52 → 16.74 ms）；组 max 给出前移的下界，串行 profile 给出上界。
- split 边界在组2 的 barrier 之后；profile 中 `cpu.expert` 紧接在组2 最后一个 span（swiglu）之后，61,088/61,088 层成立。

## 估算与结论

当前到 split 的 GPU 时间按组算：`max(router, sh_gate, sh_up) + max(router_group, swiglu)`。提议的顺序是 router → router_group → split，共享专家移到 split 之后；router_group 依赖 router，所以提议时间为 `router + router_group`。

| 量 | 每层 µs | ms/步 145240 | 155411 | 155743 |
| --- | ---: | ---: | ---: | ---: |
| 观察到的前移（串行 profile） | 29.4 | 1.40 | 1.41 | 1.41 |
| 组 max 前移（together，生产） | 0.1–0.3 | 0.013 | 0.004 | 0.008 |
| A = router_group + swiglu（串行账） | 41.5 | 1.98 | 1.98 | 1.99 |
| B = sh_gate + sh_up + swiglu（串行账） | 26.9 | 1.28 | 1.28 | 1.29 |

结论：声称的 2.0–2.4 ms 不成立。router 主导组1（25.65 µs），router_group 主导组2（33.61 µs），两组之和在移动前后都是约 59.3 µs。组内充分重叠时前移约 0（0.004–0.013 ms/步，p50 0）；组内完全不重叠时前移是串行账的 1.40–1.41 ms/步（29.4 µs/层）。两者都低于 2.0–2.4。A=1.98 和 B=1.28 只是串行账上的 kernel 时长，不是可实现的前移量。

## 等待窗口

| 指标 | 145240 | 155411 | 155743 |
| --- | ---: | ---: | ---: |
| gpu.gap 合计 ms/步（均值） | 24.83 | 25.01 | 32.29 |
| moe_down_g 后 gap 的每层 p50 µs | 330.9 | 345.1 | 430.9 |
| 该 gap 的 ms/步（均值 / p50） | 23.55 / 16.91 | 23.70 / 17.45 | 31.08 / 20.88 |
| 层窗口 ≥ B | 97.89% | 97.99% | 97.30% |

窗口大于 B，但前移量本身已接近 0，窗口大小不再影响结论。

## 假设与不可靠处

- 跨时钟：kernel 与 `gpu.gap` 用设备时钟，`cpu.expert` 用 host 时钟。本分析只用 kernel/gap 的时长求和与同设备区间重叠，用发射顺序定位 part 边界，没有跨时钟相减。
- profile 的串行调度与 tracing 的逐 launch barrier 一致，不是生产的 `together` 调度。生产前移量取决于组内实际重叠程度：上界是串行账的 1.40–1.41 ms/步，下界是组 max 账的约 0；两者都低于 2.0–2.4。本数据不能测出生产中的实际重叠，只能给出区间。
- 组 max 的判定用串行 profile 的 kernel 时长；生产中重叠可能让各 kernel 变慢，但 router 领先 sh_gate 约 16 µs、router_group 领先 swiglu 约 26 µs，主导关系不变。
- part 边界靠 `cpu.expert` 在子 span 序列中的位置推断，profile 没有显式的 split span。
- 前移量不等于墙钟收益。profile 显示 GPU 在 `moe_down_g` 后大量空闲等主机（23.6–31.1 ms/步），主机侧是瓶颈；即使有前移，也不能据此声称 tok/s 提升。
- 主 profile 有 400/61,488 层（0.65%）没有 `cpu.expert`，即该层没有 split；前移统计只计有 split 的层。
