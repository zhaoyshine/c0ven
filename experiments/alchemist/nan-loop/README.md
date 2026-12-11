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

于是同一个 token 被反复采样出来，草稿层从同一状态出发也只给那一个 token，所以接受率是 100%。
日志里对应的就是这一行：

```
engine debug: candidates slot 0 pos 27282 top 124176 nan next 124191 nan
```

## 已排除的路径

每一项都用 `ALCHEMIST_DEBUG=1` 的现场或独立测试核对过，不是推测：

- **专家权重没坏**：坏的那一步里 `w=1` 复算 2560 个 sum 全有限，权重指针就是该 layer 的 piece，`gate/down` 首字节是正常量化数据。
- **miss 记录不是旧记录**：`record ... seq 2003 (step 2003)`，`ids` 全在 0..511，`nmiss` 与 `MISS_USED` 一致。
- **`split_single` 的 part 事件顺序正常**：每次等待的 part 都小于 parts，且记录已属于当前 step。
- **swap/refill 的 move 没有 RAW 依赖**：所有运行 `read after write` 计数为 0（`refill_maps` 理论上能生成 `4→3`、`3→1` 这种链，这里没命中）。
- **后台 KV 重映射不是原因**：`ALCHEMIST_SYNC_REMAP=1` 把 `run_vm` 强制同步后，30k prompt 仍塌 1/8。
- **预录 List 读"后映射"块正常**：`vm_remap_test`（本次一并提交）里，块映射前录制的 kernel 之后读到 1.0；同区间内一边 unmap/map 一边跑 list，20 轮输出恒为 64.0。
- **前缀 checkpoint 不是原因**：`--engine-arg=--checkpoints=0` 仍塌 1/6。
- **关闭 SHARE_KV + SWAPS（`--engine-arg=--deterministic`）从未复现**：30k prompt 4 次全部正常，这条是唯一没塌的配置。

## 定案级证据

`alchemist-debug-2026-12-12.log` 里那次事故（layer 20，plan step 2003，pos 55,336–55,340 共 5 行）：

```
engine debug: layer 20 (first with a NaN row: 1), plan step 2003, rows 5 (5 NaN), jobs 35, uncached 324 pieces 334
engine debug: row 0..4 slot 0 pos 55336 55337 55338 55339 55340
engine debug: record r0..r4 seq 2003 (step 2003) nmiss 7 ids 0 1 2 3 4 6 9 w nan(nan) ×7
engine debug: x nan …   y nan …
engine debug: with w=1: 0 of 2560 sums not finite; swap_next 0 evict_next 17 kv 14080/15420/15420 ring 8192
engine debug: hc partials ex1 at layer 20: 12800 of 12800 not finite; first nan nan nan
engine debug: hc partials ex2 at layer 20: 0 of 12800 not finite; first -0.0163525 0.00762653 -0.00776883
```

读法：`ex1` 是两张卡写 attention 输出的 host 缓冲（每卡一段 `STEP_MAX_ROWS * embd`），这一段全 NaN；同一 layer 的
第二处交换 `ex2` 正常。也就是说 **NaN 在 attention 输出的那一刻就已经存在，且只出现在一张卡的那半边**；
残差流进入该 layer 时还是有限的，专家、路由权重、miss 记录都由 `w=1` 复算洗清。

## 未决方向

一张卡的 attention 读到空单元才会一次产出整段 NaN（0xFFFF 按 fp16 就是 NaN）。能造成"读空"的只有流式 KV 池：
页被 `kvs_drop` 还回池子之后，`kvs_claim` 没把它重新拿回来，attention 就从该卡读到空页。这也解释了为什么
`--deterministic`（关 SHARE_KV，没有丢页与 claim）从不复现。

下一步验证（尚未执行）：在 `kvs_drop` 处只记录不执行，看是否不再出现；或核对 `kvs_claim` 的前瞻页数与 indexer 宽度。

## 怎么复现与取日志

```
make build
ALCHEMIST_DEBUG=1 make start 2>&1 | tee /tmp/alchemist-debug.log
```

`ALCHEMIST_DEBUG` 只读一次；不设置时 `core/util/alchemist/debug.h` 的环形缓冲不进事件、不输出任何东西。
坏命中时每个进程最多打两段现场、四段环形事件；健康时只在前端每请求打一行：

```
frontend debug: 68195 prompt tokens, max_new 32768, temperature 1.0, top_k 20, top_p 0.95, penalties 0/1.0, seed 0:
 tool_calls after 1137 tokens, 408 steps, drafts 728/1072, longest run 2 of id 22
```
