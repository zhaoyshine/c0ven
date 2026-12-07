@AGENTS.md

## 跑测试必须带 ENGINE_NO_P2P=1

当前设备为双 A770 显卡，不支持p2p，使用p2p会导致设备重启。

## 不更新 VERSION

本项目不更新 VERSION，避免出现版本不一致的情况。

## 开发方式

本项目是 fork 自 https://github.com/avra-m3/c0ven，原项目更新频繁，导致代码改动有两个问题：
- 代码改动影响原有avra-m3的逻辑，也就是main分支
- merge 代码时冲突过多

**当你改动了 avra-m3（也就是main分支）的逻辑时，请务必遵守以下所有要求**：
- 依赖一个全新的环境变量 `ALCHEMIST_PREF_ON`，用 `std::getenv("ALCHEMIST_PREF_ON")` 读取：未设置或 `0` 为关，其余值为开
- 默认不开启，关闭时走原有逻辑，原有逻辑不受影响
- 开启后全局走新的逻辑；关闭后全局走原有逻辑

**新的逻辑代码**：
- 尽可能的放到新的文件中，并且在原有文件中以最小改动方式插入
- 新的逻辑，要有新的测试覆盖，必须额外包含实际运行的真实结果作为期望结果
- 受新逻辑影响的原有测试用例 1:1 复制到新的测试文件中

伪代码例子：

新逻辑写入新文件如 new_logic.cpp
```new_logic.cpp
全新计算逻辑
```

在原始代码中用 `alchemist_pref_on()` 判断该变量是否开启
```original_code.cpp
if (alchemist_pref_on()) {
    // 新逻辑，调用 new_logic.cpp 的代码
} else {
    // 原有逻辑
}
```

原始测试如 original_test.cpp
```original_test.cpp
# 测试代码，走原有逻辑
```

新逻辑测试 new_logic_test.cpp
```new_logic_test.cpp
# 新逻辑测试代码；受影响的原有用例 1:1 复制走新逻辑
```

**期望的结果**：
`ALCHEMIST_PREF_ON` 关闭时，上游代码路径不变，上游测试原样通过；打开后才启用本仓库的改动。
改动包括 A 系列的加速与修复；加速不改变计算结果，输出与上游 bit-for-bit 一致，修复改正的错误由测试记录。
