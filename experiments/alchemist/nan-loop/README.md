# 长上下文把回包变成同一个词

## 现象

服务用 `make start` 起在双 A770 上（`ENGINE_NO_P2P=1`，`--context 262144`，slots 1，drafts 与 adaptive swaps 都开）。
请求的上下文长到几万 token 之后，回包从某一刻起变成同一个词反复出现（"凭着我……"），并一直持续到 `max_tokens`。
短上下文（1–2 万 token）不出现。

## 直接原因：采样用的是 NaN

`core/api/sampling.cpp` 的 `sample_p` 在候选 logit 全为 NaN 时不会报错：

- `std::stable_sort` 的比较全为 false，顺序不变；
- top-p / min-p 的 `acc >= top_p` 恒为 false，候选集不缩；
- `sum = NaN`、`r = NaN`，累减循环永远不命中，最后 `return c[k-1]` —— 每步返回同一个固定候选。

同一个 token 被反复采样出来，草稿层从同一状态出发也只给那一个 token，所以接受率是 100%。日志里对应这一行：

```
engine debug: candidates slot 0 pos 27282 top 124176 nan next 124191 nan
```

这是**症状**：logits 是 NaN 才是要查的。改 `sample_p` 只能让这一路不吐同一个词，模型的 NaN 还在。

## 第四次命中：首发点就是 attention 层，输入全有限

`alchemist-debug-2026-12-12-1918.log`（本次提交）：48 层的模型跑在 43 GB 可用内存上（`vm.nr_hugepages` 已还回系统），
交换缓冲按层保留。

```
engine debug: chunk of 4188 rows: 128 of 128 candidate values not finite (first run 0 card 0); staging page faults card 0 0 card 1 0
engine debug: chunk's first exchange that is not finite: layer 7 mixer card 0, row 3038 dim 0
engine debug: layer 7 card 0 khost: 0 of 2097152 scales not finite, 0 with |d| * 127 past fp16
engine debug: layer 7 card 0 vhost: 0 of 2097152 scales not finite, 0 with |d| * 127 past fp16
engine debug: layer 7 card 0 pooled: 0 of 524416 not finite
engine debug: layer 7 card 0 kh: 0 of 4194304 not finite
engine debug: layer 7 card 0 vh: 0 of 4194304 not finite
engine debug: chunk of 2264 rows: 128 of 128 candidate values not finite (first run 0 card 0); staging page faults card 0 0 card 1 2
engine debug: chunk's first exchange that is not finite: layer 8 mixer card 0, row 0 dim 0
engine debug: chunk's end slot 0: max |S| over the GDN layers, card 0 20.5447, card 1 7.55926
```

读法：

- **首发交换是 layer 7 的 mixer，card 0，row 3038，dim 0**。layer 7 是 attention 层（`attn(l) = (l + 1) % 4 == 0`），
  它后面的 layer 8 是 GDN 层；这正是"`4k` 层、前一层是 attention"那一族。
- **layer 6 的两个交换都有限**（扫描按 `e` 升序，先扫到 12、13），所以进入 layer 7 的残差是有限的。
- **layer 7 的输入全有限**：`khost`/`vhost` 各 2,097,152 个 Q8_0 scale 全有限、`|d| * 127` 都没有超 fp16，
  `pooled` 524,416 个值全有限，`kh`/`vh` 各 4,194,304 个 fp16 全有限。所以 NaN 不是从 KV 读进来的。
- **`max·|S|` 是 20.5 / 7.6**，正常量级：状态没有增长到 inf，layer 8 的 S 全 NaN 是被输入带坏的。
- 下一 chunk 里 layer 8 的 mixer 在 **row 0** 就 NaN，说明 NaN 从该 chunk 的第一行起就在（状态已被毒化）。

于是范围从"某一层"收到 **attention 层 7 的 mixer，第 3038 行**：`p_attn_prep` → `p_kv16` → `p_attn_rows` /
`p_attn_xmx` → `dense(Ly.o, …)` 这一段里的某一个，从有限输入算出 NaN。

后来由抓现场定案：坏行的 `ncells` 合法、merge 列表有序、`P.kh`/`P.vh`/`P.qt`/`P.Q` 全有限；
`p_attn_xmx` 的输出只有 dims 0–7 × heads 0–7 一个 8×8 tile（64 个 fp16）坏，其余 3,008 个值正确。同一行的输入
单独在设备上回放，隔离的 kernel 算出正确结果（3.24e-4 vs fp64）。所以问题不在 merge、越界或数据，而在编译后的
`p_attn_xmx` 指令；见"根因与修复"。

## PR #32 事故日志里的四处误读

那次事故（plan step 2003，pos 55,336–55,340 共 5 行）的日志已不再随仓库提交；下面几行是从它引的：

```
engine debug: layer 20 (first with a NaN row: 1), plan step 2003, rows 5 (5 NaN), jobs 35, uncached 324 pieces 334
engine debug: with w=1: 0 of 2560 sums not finite; swap_next 0 evict_next 17 kv 14080/15420/15420 ring 8192
engine debug: hc partials ex1 at layer 20: 12800 of 12800 not finite; first nan nan
engine debug: hc partials ex2 at layer 20: 0 of 12800 not finite; first -0.0163525 0.00762653 -0.00776883
```

原来的四条读法都错了：

| 原来的说法 | 实际 |
| --- | --- |
| "layer 20 是 attention 层" | `shape.h:33` 的 `attn(l) = (l + 1) % attn_interval == 0`：layer 20 是 **Gated DeltaNet 层**，attention 层是 3,7,11,… |
| "`ex1`/`ex2` 里只有一张卡那半边 NaN" | 旧代码只打了 card 0 的块（`l * page_classes_ * STEP_MAX_ROWS * E`），card 1 的块根本没读 |
| "`ex2` 正常，所以残差流进来是有限的" | 打这一行时**本层 `moe_combine` 还没跑**，`ex2[l]` 是上一步的旧值，它只能说明"上一步有限" |
| "`w=1` 复算全有限，专家权重被洗清" | q8 量化的 `amax` 走 `fmax`：全 NaN 的输入扫出 `amax = 0`，scale 为 0、码全 0，`0 * 1.0 = 0`。这是**假阴性**，既洗不清权重也证明不了输入 |

## 已排除（都是实测，不是推理）

- **KV 丢页**（`kvs_drop`/`kvs_claim`、beside remap）：`core/tests/alchemist/vm_unmap_read_test.cpp` 在双 A770 上各
  20 轮量到 —— 列表正在读某块时 unmap 该块，行和从 64 掉到 57–59、**0 个非有限值**；等读完再 unmap 恒为 64.0；
  首次 map 且从未写过的块**全 0**。驱动对"块没了"给 0，**不给 0xFFFF**：结果错，但有限。另外 `kvs_drop` 只在
  空闲 300 s 的 slot 上跑，事故日志里 0 次。
- **staging 缺页**（`fetch_experts` 经 dma-buf 写专家）：`alchemist-debug-2026-12-12-1918.log` 里出错的那个 chunk
  两张卡都是 **0** 次缺页，而前几个 chunk 各有 1 次缺页、候选值全有限。缺页与 NaN 不同 chunk，相关性也不成立。
- **`grow_kv`/`run_vm`/`ring_resize`**：事故时 kv 14080/15420/15420、ring 8192 全部稳定映射，最后一次增长隔了
  6,472 条事件、12 个请求。
- **前缀 checkpoint**：`--checkpoints=0` 仍塌。
- **`--deterministic`**：从不复现是真的，但它关的是 `SWAPS | SHARE_KV`（`engine/api/native.py`），**没有关流式 KV
  池**；4 次 0 命中在 1/6–1/8 的概率下纯属随机的可能是 48%–59%，不足以定案。
- **merge 列表撕裂 / 跨卡陈旧读**：两卡 peer 读 8/8 轮都是新值；合法 merge 与标量参考逐 cell 相同。构造的
  stale 列表会撕裂（7 个洞、28 个外来 cell），但抓到的三行都没有洞、没有重复、没有越过本行的 cell。
- **cell 越界**：synthetic 的 cell = ctx 会让整行非有限（`attn_oob_test`），但抓到的三行所有 cell 都在本行范围内。
- **softmax 的 0/0**：抓到的行 `ncells` 非零、cell 列表合法，`p_attn_xmx` 的归一分母不会出现 0/0；日志里的
  `-nan` 来自被写坏的 8×8 tile，不是空行。

## 三次命中的读数

`repro.py --fresh`（每轮重启服务）跑 41k token 的长文，共命中 3 次 / 约 13 次请求；同样内容 30k 的 14 次一次没中。

**第一次**（日志已被后续运行覆盖）：`prompt 41257 token, completion 1024, longest run 1024 of id 124173`，
`layer 12 (first with a NaN row), plan step 12, rows 5, pos 41252..41256`；layer 0..11 的 CPU miss 全有限。

**第二次**（14:24，日志已被覆盖）：坏 chunk 的 staging 缺页为 0，`ex1[20]` 双卡全 NaN 而 `ex1[19]`/`ex2[19]` 双卡
全有限；随后 `card 0 did not finish a list in 60 s`。

**第三次**（14:52，日志已被下一次运行覆盖）：prompt 约 44k，同一 slot 一路正常到 layer 39。

```
engine debug: chunk of 3304 rows: 128 of 2048 candidate values not finite; staging page faults card 0 0 card 1 0
engine debug: ---- bad CPU misses ----
engine debug: layer 40 (the first miss the check caught), plan step 2933, rows 5 (5 NaN), jobs 30, uncached 332 pieces 334
engine debug: row 0..4 slot 0 pos 44264..44268
engine debug: hc partials ex1 layer 40 card 0: 12800 of 12800 not finite; first nan nan
engine debug: hc partials ex1 layer 40 card 1: 12800 of 12800 not finite; first nan nan
engine debug: hc partials ex1 layer 39 card 0: 0 of 12800 not finite; first -0.14568 0.0525555
engine debug: hc partials ex1 layer 39 card 1: 0 of 12800 not finite; first 0.0833648 -0.166584
engine debug: hc partials ex2 layer 39 card 0: 0 of 12800 not finite; first 0.0162621 0.00352039
engine debug: hc partials ex2 layer 39 card 1: 0 of 12800 not finite; first 0.036939 0.0412137
engine debug: moe partials of layer 39: 0 of 2 cards not finite
engine debug: ---- the step's partials ----
engine debug: step 2933: attn layer 40 card 0: 12800 of 12800 not finite, first row 0 dim 0 (nan)
engine debug: step 2933: attn layer 40 card 1: 12800 of 12800 not finite, first row 0 dim 0 (nan)
engine debug: step 2933: moe layer 40 card 0: 12800 of 12800 not finite, first row 0 dim 0 (nan)
engine debug: step 2933: moe layer 40 card 1: 12800 of 12800 not finite, first row 0 dim 0 (nan)
engine debug: step 2933: attn layer 41 card 0: 12800 of 12800 not finite, first row 0 dim 0 (nan)
engine debug: step 2933: attn layer 41 card 1: 12800 of 12800 not finite, first row 0 dim 0 (nan)
engine debug: layer 40 slot 0 card 0 S (gdn state): 393216 of 393216 not finite; first nan nan
engine debug: layer 40 slot 0 card 0 conv state: 0 of 15360 not finite; first -1.28101 0.348405
engine debug: layer 41 slot 0 card 0 S (gdn state): 393216 of 393216 not finite; first nan nan
engine debug: layer 41 slot 0 card 0 conv state: 15360 of 15360 not finite; first nan nan
```

读法（每一条都能在日志里对上）：

- **最后一个有限阶段是 layer 39 的 MoE 输出**（`ex2[39]` 双卡全有限），**第一处 NaN 是 layer 40 的 mixer 输出**
  （`ex1[40]` 双卡、12,800 个值全 NaN）。layer 39 的 CPU 记录 `x` 也全有限。
- **两张卡同时全 NaN、5 行全 NaN**：两张卡跑同一段非 MoE 计算（只有专家按卡分），所以这是**确定性**的，不是某张卡
  的设备偶发。
- **layer 40 的 `S` 全 393,216 个值 NaN，而 `conv_state` 15,360 个值全有限**。`conv_state` 只依赖当前 token 的
  `q/k`（有限），`S` 依赖上一步的 `S`：状态是在**更早一步**被写成 NaN 的。
- 这一步是 5 行 window（`gdn_recur` 在 window 里不写 `S`，由 `gdn_commit` 事后重放），而回读发生在 `step()` 末尾、
  `commit` 之前 —— 所以读到的是**这一步加载的那个 `S`**，它进这一步时已经是 NaN。
- 两个写 `S` 的 kernel 都不产出 `ex1`/`ex2`：`gdn_commit`（window 后被接受行数的重放，`layer.cl:338`）和 prompt 路径
  的 `p_gdn_recur`（`prompt_gdn.cl`，chunk 末写回）。所以那次毒化在 `scan_partials` 眼里是**静默**的 —— 这解释了
  "为什么第一处可见的 NaN 已经是 layer 40 的输出，而状态早就坏了"。
- 第二处 CPU 命中在 layer 41，`layer 40 record x 2560/2560 not finite`，`moe partials of layer 40: 2 of 2 cards not
  finite`：下游全被 40 带坏，不是新事件。
- 上一次（14:24）的 `did not finish a list in 60 s` 是**探针自己造成的**：回读曾放在 miss 回调里，而 `card.up` 是
  in-order 的 immediate 列表，copy 会排在正在等这个回调的 step 列表后面。第一次命中（没有回读探针时）是正常返回
  1024 个同 id token 的，没有挂住。回读现在只在 step 末尾做。

## 探针（只在 `ALCHEMIST_DEBUG=1` 下跑，关掉时零开销）

| 位置 | 打印什么 | 为什么 |
| --- | --- | --- |
| `alchemist/partials_scan.h` | 步末按 `[layer][card][STEP_MAX_ROWS][embd]` 扫 `ex1_`/`ex2_`，第一处非有限值的 layer/buffer/card/行/维，并把该 layer 号交给调用者 | 步长必须是 `STEP_MAX_ROWS`，写成行数 `n` 会让 layer 号错位 |
| `prompt.cpp` chunk 出口 | 候选值非有限数 + 本 chunk 两张卡 staging 缺页数 + `chunk's end` 各 GDN 层的 `max·|S|`、inf/NaN 个数 | 只读本 chunk 写过的格（`c < last_w`、`r < nruns`）：缓冲区跨步复用，扫全量会把上一步的残留报成本 chunk 的 NaN |
| `model.cpp` `dump_bad_miss` | 本层 `ex1`（双卡）、上一层 `ex1`+`ex2`（双卡）、上一层 `jobs_` 的 `nmiss` 与 `x` 有限性、`moe partials of layer L-1: N of 2 cards not finite`、量化权重首字节 | 本层 `ex2` 此刻未写，读它是旧值；只读 host 缓冲，不做回读 |
| `model.cpp` `dump_card_buffers` | 第一坏层的 `S`/`conv_state`/`R`/`inj[0]`/`inj[1]`/`x`，双卡，缓冲缺失打印 `no buffer`；`R`/`inj`/`x` 标明是"步末的值" | `R`/`inj`/`x` 是滚动缓冲，步末只代表最后一层，不能当 `l` 层的输入 |
| `model.cpp` `debug_gdn_state` | 每个 GDN 层的 `S`：两卡的 `max·|S|`、inf 数、NaN 数；安静模式只打非有限的层 + 两卡的 `max·|S|` 汇总 | 量级区分"增长到 inf 再 inf-inf"与"一步跳到 NaN"；只在没有列表运行时调用 |
| `debug.h` `bad_last()` | `thread_local` | 原先是全局 flag：两张卡的 miss 回调在不同线程，一个线程置位、另一个线程 `take`，报出来的层号会是错的 |
| `pex_` 每层一个交换槽（仅 debug） | `chunk's first exchange that is not finite: layer L mixer/moe card C, row R dim D` | 交换缓冲原先只有两槽、每层复用，chunk 末只剩最后两层；分层后是 host 内存，扫描零拷贝。48 层 × 2 交换 × 2 卡 × 4,352 行 × 2,560 × 2 B = 4.28 GB 固定内存 |
| `debug_chunk_inputs`（同一命中点） | 该层 `khost`/`vhost` 的每个 Q8_0 `scale`（非有限数、`|d| * 127` 超 fp16 的数）、`pooled` 到本 chunk 写到的页、`P.kh`/`P.vh` 到 `pos0 + n`、`P.cells` 里越过页内单元数的下标 | 首发层确定后立刻查它自己的输入，而不是再猜 |

## 怎么复现

```sh
# 交互式（自己抓日志）
ALCHEMIST_DEBUG=1 make start 2>&1 | tee /tmp/alchemist-debug.log

# 或者脚本跑，每轮重启服务（塌的都发生在"刚起服务的第一条请求"上）
/home/x570/workspace/ai/dual-intel-arc-a770-llm-bench/qwen3.8-flash-next-c0ven-iq3-s/.venv/bin/python \
  experiments/alchemist/nan-loop/repro.py --attempts 8 --chars 110000 --max-tokens 1024 --fresh
```

- `start.sh` 的服务参数与 `cpu-swap-vram` 一致（slots 1、context 262144、hugepages、`ALCHEMIST_DEBUG=1`）。
- 每轮日志留在 `<cache>/server-N.log`。
- `ALCHEMIST_DEBUG` 只读一次；不设置时环形缓冲不进事件、不输出任何东西。

## 根因与修复

抓现场用 `kernels/models/qwen4exp/alchemist/capture.cl` 与 `prompt.cpp` 的 `capture_row`：`ALCHEMIST_DEBUG=1` 时
每层扫描 `P.part`，第一个非有限行命中后导出该行的 cells、merge 状态、候选、qt/Q、pre-dense 的 `o16`、K/V、页表、R/S。
三次命中的行（layer 43 row 2825 pos0 32768；layer 27 row 737 pos0 45824；layer 31 row 2395 pos0 16384）读数一致：

- merge 列表有序（n0 = n1 = 513），cell 都在本行范围内，无重复；`P.kh`/`P.vh` 全有限，`P.qt`/`P.Q` 有限。
- `p_attn_xmx` 的输出只有 dims 0–7 × heads 0–7 一个 8×8 tile（64 个 fp16）坏，其余 3,008 个值正确；
  pre-dense 与 post-dense 的 `o16` 逐 half 相同。
- 同一行的输入单独在设备上启动上游 `p_attn_xmx`，结果正确（3.24e-4 vs fp64）；抓到的坏输出与它恰好差这 64 个 half。

反汇编上游 kernel：输出累加器的 DPAS 被编译成 `dpas.8x8 ... null:f`，`null` 在真实流水线里没有按零生效，
写坏一个 8×8 输出 tile。`dense` 把坏值扩散到整行 2,560 维，再经相邻 GDN 层的 `p_hc_norm` 的 `rsqrt(ss)` 毒化
48 个 head 的 `S`；下一 chunk 从第一行起全 NaN。merge、越界与数据都被上面的读数排除。

修复是 fork 的 `kernels/models/qwen4exp/alchemist/p_attn_xmx_alc.cl`：DPAS 输出累加器的初值从字面量 0 改为从
`zero[0]`（宿主写 0）读取，编译器不能折成 `null`。host 在 `alchemist_pref_on() && is_hpg()` 时启动
`qwen4exp_attn_alc/p_attn_xmx_alc`，否则走上游 `qwen4exp_attn/p_attn_xmx`；上游 `prompt_attn_hpg.cl` 未改。

反汇编确认修复版的输出 DPAS 用真实寄存器（r70/r80/r88）。kernel 里仍有 3 处 `{Atomic}` 的 `null`：那是编译器把
目的寄存器当累加器的编码，DPAS 前有运行时零的 `mov`，不是未初始化的累加器。钉住的 ocloc 26.40.40196.8 /
IGC 2.42.6 也仍生成 `null`，所以这个 workaround 与工具链版本无关。

验证：`ALCHEMIST_DEBUG=1`、`ALCHEMIST_PREF_ON=1`、`ENGINE_NO_P2P=1` 下 4 次 67.6k token 的长跑无 capture 命中、
无非有限值；`attn_test`、`attn_oob_test`、`capture_test` 通过。
