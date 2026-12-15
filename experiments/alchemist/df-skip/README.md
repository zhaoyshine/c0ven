# df.blocks 退避跳过

草案草稿为空时，5 层 block pass 加 lm_head 是白跑的。原计划在“连续 kStopP 且草案为空”之后跳过若干次
`request_draft`（仍调 `confirm_draft` 让 KV ring 不缺位）。本实验先在真实 decode 上量出这个条件到底多久出现一次、
浪费的轮是否聚集，再决定是否接线。

## 方法

`stop_trace.c` 用 C ABI 跑一次 512 token 的单 slot decode，每个 plan 后读 `engine_stats` 的差值，记一行：
本轮的 steps/rounds、`layer_runs`、四种 stop 计数、drafts、accepted、`round_ns`、`step_ns`、`draft_ns`
（后者是采样加整次 draft pass，含 context 与 block 两段）。

`replay.py` 读这份轨迹，算三件事：空跑轮的比例、浪费轮之间的条件概率、以及给定 (trigger_streak, skip_steps)
的净得失（被跳过的轮按它自己的每 token 毫秒数，与普通步比）。

配置：生产构建（188 专家、8192 页 KV、swaps、`ALCHEMIST_PREF_ON=1`、`ENGINE_NO_P2P=1`），512 token，一个 36 token
的 prompt。两条轨迹：贪心采样，以及 temperature 0.7 / top_p 0.9。

## 轨迹

| | 贪心 | temp 0.7 |
| --- | ---: | ---: |
| plans | 201 | 222 |
| 轮 / 普通步 | 150 / 51 | 163 / 59 |
| 每轮草案数 | 1:16 2:24 3:27 4:28 5:55 | 1:25 2:34 3:22 4:17 5:65 |
| 每轮接受数 | 0:16 1:40 2:33 3:22 4:17 5:22 | 0:32 1:48 2:27 3:19 4:17 5:20 |
| stop 于 p / max | 95 / 55 | 98 / 65 |
| 轮中位数 | 77.2 ms | 73.0 ms |
| 普通步中位数（加一次 context pass） | 33.4 ms | 33.6 ms |
| draft pass 中位数 | 5.0 ms | 4.9 ms |
| 一轮产出 | 3.33 token，(77.2 + 5.0)/3.33 = 24.7 ms/token | 3.01 token，25.9 ms/token |

## 结论

1. **触发条件不出现。** “kStopP 且 0 草案”的轮数：两条轨迹都是 0 / 150、0 / 163。第一个草案只要在 draft_min_p
   之上就一定会出草案；`drafts.empty()` 实际不可达，所以按规格实现的退避状态机永远不会置位，是空操作。
2. **浪费的轮不聚集。** 换“本轮一个草案都没被接受”作信号：10.7% 与 19.6% 的轮，但下一轮继续浪费的概率是
   0.000 与 0.125，基准率 0.080 与 0.144，即没有正相关。“只出 1 个草案”同样不聚集。退避要靠“上一次白跑”
   预测“下一次白跑”，这个预测不成立。
3. **跳过 productive 轮一定亏。** 一轮 24.7–25.9 ms/token（含 draft pass），普通步 33.4 ms/token；把一轮换成普通步，每 token 更贵。
   只有真正白跑（accept 0）的轮跳过才划算，而它们不可预测。
4. 重放各种 (trigger, skip) × 6 个信号的净得失都在 ±1.6% 以内，多数为负；规格策略恰好是 0。双 A770 上实测
   净 tok/s 因此不做——跳过次数为 0 时硬件上不会有差别。

结论：不接线。按计划的口径，“连续 kStopP 聚集性弱、收益为负，则本 PR 只落 df_attn”。
