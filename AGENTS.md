# Working rules

For people and agents alike.

- **Changes:** as pull requests, one small, coherent change each, titled by what it does. The owner reviews them.
- **Version:** each pull request raises [`VERSION`](VERSION) above its base's, in a commit of its own: the minor
  number for a change to the server's options, its API or the model files it accepts, the patch number for any other
  ([ADR-0042](docs/adr/0042-version-numbers.md)). The `version` workflow fails a pull request that does not.
- **Decisions:** [ADRs](docs/adr/README.md) bind and are immutable. [ADR-0014](docs/adr/0014-how-work-is-done.md)
  says how work is done.
- **Layout:** [ADR-0024](docs/adr/0024-repository-layout.md) says where code goes. A change that departs from it
  first needs a new ADR that supersedes it.
- **No Strata code** ([ADR-0001](docs/adr/0001-level-zero-from-scratch.md)). Specs describe its behaviour in prose,
  tables and diagrams, citing its source at a pinned commit.

## Writing docs

- A page in `docs/` is a reference for users or developers, and the one source of truth for its subject. The
  README's [Documentation](README.md#documentation) list names each page's subject. A new page needs a subject no
  page holds.
- Plans, hypotheses, status and designs for work not yet built go in
  [GitHub issues](https://github.com/avra-m3/c0ven/issues) ([ADR-0014](docs/adr/0014-how-work-is-done.md)
  item 1), not in `docs/`. Once the work is built, the pages it changes describe it, and each decision it made is
  an ADR.
- Write reference, not narrative. Say what is, in the present tense. Leave out how a page or a fact came to be:
  who wrote it, what was tried first, what a review found. A date belongs next to the value it qualifies, not in the
  story of the page.
- Plain words, short sentences. Simple English over technical shorthand where both say the same.
- No codenames. Name the thing, or link the record, ADR or issue that holds it: not "P27 measured", "H9" or
  "stage 5". Names a reader types or searches for stay: files, functions, kernels, tests, flags, prompts, ADR
  numbers, commits.
- Each measured number links the row of [docs/measurements/MEASUREMENTS.md](docs/measurements/MEASUREMENTS.md) it comes from.
- An unmeasured number is labelled *estimate*, with its method.
- One home per fact; elsewhere, link to it: Level Zero calls in [LEVEL_ZERO.md](docs/measurements/LEVEL_ZERO.md), the model's and
  Strata's behaviour in [docs/spec/](docs/spec/).

## Writing code comments

- A comment says what the code cannot: why it is this way, an invariant, a unit, a layout or a contract. One or two
  lines is usual, four at most. A file's header says what the file is for in at most five lines. A fact that does
  not fit goes next to the line it concerns, or in a doc the comment links.
- No measurements, timings, dates or the story of an experiment in a comment. If the reason rests on a measurement,
  give the reason in a short clause and the record's path.
- Do not restate the code, describe earlier versions, or use codenames.
- Public interfaces (`include/engine_api.h`, public Python functions and classes) document their contract in full:
  each field or argument, units, ownership and errors. Tersely.

## Avoid repetitive structure

In docs and comments alike, repeated shapes read as machine-made
([Signs of AI writing](https://en.wikipedia.org/wiki/Wikipedia:Signs_of_AI_writing)). Check drafts for:

- Lists for non-parallel items; prose suits connected points. Bold lead-ins only in reference lists, like this page's.
- Threes by habit. Give as many items as exist.
- Denying unmade claims: "not just X, but Y", "Y rather than X".
- "Serves as", "stands as", "features". Write "is".
- Trailing "-ing" commentary ("…, highlighting…"). A consequence that matters gets its own sentence and evidence.
- Synonyms for one thing.
- Recaps, "key takeaways", closing outlooks.
- Bold beyond definitions and warnings.
- Frequent em dashes.
- Title-case or skipped headings, horizontal rules, emoji.
- Sentences sharing one opening or rhythm.

# 用户偏好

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
- 参考 `experiments/alchemist/README.md` 先做最小验证
- 输出与原有逻辑 bit-for-bit 相同，附本机实测加速数据
- 正确性测试：受影响的原有用例 1:1 复制到 `alchemist/` 下的新测试文件，默认走新逻辑，输出和原有逻辑 bit-for-bit 相同
- 性能测试：断言比原有逻辑快的性能测试
- 实测测试：在实际硬件上运行测试并记录结果作为断言期望项
- 提交前在本地跑通新、旧两套全量测试

## 修复改动要求

改正的错误由测试记录，期望值取实际运行结果。

## review 要求

启动最少 3 轮代码对抗性 review 来 review 这次修改：
- 1 轮为 `/code-review medium <这次改动>`，必须要求是这次改动，不然就变成和main分支的对比了
- 1 轮聚焦边界条件，对比原有逻辑和新改动的差异，确保新改动不破坏原有逻辑，
- 1 轮 review 关注改动是否严格按照if (alchemist_pref_on()) { ... } else { ... } 结构改动，确保原有逻辑不被破坏；和 alchemist 的新代码是否都在 alchemist/ 子目录下的新文件中。

## 可参考项目

`~/workspace/ai` 下的推理项目成熟专业，可全程参考：
- /inferzero Intel iGPU（Xe-LPG/Xe2/Xe3）上的 Level Zero C++ 推理引擎，GGUF 加载与 int8 DP4a 计算可参考。
- /llama.cpp 全平台 C/C++ 推理引擎，GGUF 格式与各 GPU backend 的通用参考。
- /Strata 全显卡（NVIDIA RTX、AMD Radeon、Intel Arc、Apple Silicon 等）桌面本地 AI 平台，支持 Qwen3.8-Flash-Next，与本项目直接相关；XeStrata 的上游。
- /XeStrata 面向 Intel Arc/AMD/NVIDIA 的本地 AI 平台，核心模型为 Qwen3.8-Flash-Next，与本项目直接相关。
- /Xenithium Intel Arc Pro B70/B65/B60 上的 Linux C++20 推理引擎与 OpenAI 兼容 server，多卡部署可参考。
- /Aila Intel Arc（Xe-HPG/DG2）上的 C++/SYCL/Level Zero 推理引擎，Aurex ESIMD XMX kernel 与 NF4/BF16 量化可参考，支持 Qwen3.8-Flash-Next。
- /vllm 高吞吐 GPU 推理引擎，调度、KV cache 与 XPU 路径可参考。
- /vllm-xpu-kernels vLLM 的 Intel GPU 自定义 kernel 库，XPU kernel 写法可参考。
- /openvino Intel 推理工具包，模型转换与 Intel GPU 部署可参考。
- /openvino.genai OpenVINO 的生成式 AI 运行时，LLM pipeline 与 tokenizer 可参考。
- /ipex-llm Intel 的 LLM 加速库，覆盖 Intel GPU（iGPU、Arc、Flex、Max）、NPU 与 CPU，集成 llama.cpp、vLLM、Ollama 等，支持 FP8/FP6/FP4/INT4 低比特与 XPU 加速；项目已归档。
