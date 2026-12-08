@AGENTS.md

## 测试环境

双 A770 不支持 p2p；启用 p2p 会重启设备。跑测试必须带 `ENGINE_NO_P2P=1`。

## VERSION

本项目不更新 VERSION，覆盖 AGENTS.md 的版本规则。

## 改动上游逻辑

本仓库 fork 自 avra-m3/c0ven，上游逻辑须保持原样，随时可通过开关切回。改到上游逻辑时：

- 开关为环境变量 `ALCHEMIST_PREF_ON`：进程启动时读取一次并缓存为 bool，`alchemist_pref_on()` 只返回缓存值，调用点不再 `std::getenv`。未设置或值为 `0` 为关，其余值为开。默认关；关闭时只走原有逻辑，上游代码不受影响。
- 新逻辑放 `alchemist/` 子目录：`core/models/qwen4exp/alchemist/`、`kernels/models/qwen4exp/alchemist/`、`core/tests/alchemist/`；被改动的原文件只插入开关分支。

逻辑代码
```cpp
if (alchemist_pref_on()) {
    alchemist::new_logic(...);
} else {
    upstream_path(...);
}
```

原始测试
```cpp
# 测试代码，走原有逻辑
```

新逻辑测试
```cpp
# 正确性测试： 1:1 复制原有逻辑的测试代码，但走新逻辑
# 性能测试
# 实测测试
```

## 性能改动要求

- 输出与原有逻辑 bit-for-bit 相同，附本机实测加速数据。
- 正确性测试：受影响的原有用例 1:1 复制到 `alchemist/` 下的新测试文件，默认走新逻辑，输出和原有逻辑 bit-for-bit 相同。
- 性能测试：断言比原有逻辑快的性能测试。
- 实测测试：在实际硬件上运行测试并记录结果作为断言期望项。
- 提交前在本地跑通新、旧两套全量测试。

## 修复改动要求

改正的错误由测试记录，期望值取实际运行结果。

## review 要求

启动最少 3 轮代码对抗性 review 来 review 这次修改：
- 1 轮为 `/code-review medium <这次改动>`，必须要求是这次改动，不然就变成和main分支的对比了
- 1 轮聚焦边界条件，对比原有逻辑和新改动的差异，确保新改动不破坏原有逻辑，
- 1 轮 review 关注改动是否严格按照if (alchemist_pref_on()) { ... } else { ... } 结构改动，确保原有逻辑不被破坏；和 alchemist 的新代码是否都在 alchemist/ 子目录下的新文件中。

## 可参考项目

`~/workspace/ai` 下有非常成熟且专业的开源项目，多多参考。
