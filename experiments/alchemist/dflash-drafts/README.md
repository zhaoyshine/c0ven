# DFlash 2 默认草稿 7 → 5

`ALCHEMIST_PREF_ON` 开时，DFlash 2 的 `default_tokens()` 返回 5；关时仍是上游的 7。`max_tokens()` 仍为 7。

## 测量

双 A770，`ENGINE_NO_P2P=1`，IQ3_S，DFlash 2，单槽 1024 上下文，贪心 128 token，ABBA 各 3 次。在仓库根目录执行：

```
cmake --build build/alchemist --target dflash_drafts_perf_test
ENGINE_NO_P2P=1 ALCHEMIST_PREF_ON=1 FLASH_DFLASH_DIR=<dflash> \
  ./build/alchemist/core/tests/dflash_drafts_perf_test <first shard>
```

- 输出：默认 5 与显式 7 的 128 个 token 逐 token 相同。
- 速度：三次 ABBA 的默认 5 中位 47.40–47.93 tok/s，显式 7 中位 45.46–46.29 tok/s，1.035–1.043x。
- 草稿：默认 5 的 `layer_drafts_6`、`layer_drafts_7` 为 0；显式 7 在同一请求上达到 6、7 号草稿。
- 停止：最近一次默认 5 的 `layer_stop_max` 72、`layer_stop_p` 156；显式 7 为 36、186。
