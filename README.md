# CANN-EvoAgent

[English](README.en.md) · [CPU 快速运行](#在-cpu-上运行) · [昇腾实机指南](docs/ascend.md) · [已公开的算子实现](https://github.com/ai-jiaqian/cannbench-operator-solutions)

CANN-EvoAgent 用 **MemRL** 让编程 Agent 在编写 Ascend C 算子时复用以往的开发经验。模型参数保持不变。每次任务结束，系统保存代码改动、评测证据和反思。下一次检索时，相关性决定候选范围，过去使用这些经验后的任务结果影响排序。

这个仓库包含运行引擎、记忆算法、CANNBench 任务插件、Pi Worker、构建与评测脚本，以及可在 CPU 上复现记忆更新的测试。历史评测中选出的算子源码单独收录在[算子目录](https://github.com/ai-jiaqian/cannbench-operator-solutions/blob/main/CATALOG.md)。

## 在 CPU 上运行

使用 Python 3.11。安装 Python 依赖后，示例无需联网、模型密钥、Node.js 或 NPU。

```bash
git clone https://github.com/ai-jiaqian/CANN-EvoAgent.git
cd CANN-EvoAgent
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python examples/run_memrl_offline.py
```

使用 uv 时，在仓库根目录执行 `uv run --locked --python 3.11 python examples/run_memrl_offline.py` 即可创建环境并运行示例。

示例按六个算子描述执行两轮。模型输出、嵌入和任务判定采用固定测试数据。记忆形成、检索、上下文注入、价值更新及 SQLite 事件记录均由实际引擎完成。首轮的前两行结果如下。

```json
{"epoch": 0, "operator": "exp", "groups": 0, "candidates": 0, "injected": [], "reward": 1.0, "updated_q": {}}
{"epoch": 0, "operator": "log", "groups": 1, "candidates": 1, "injected": ["exp@0"], "reward": 1.0, "updated_q": {"exp@0": 0.55}}
```

第一条经验由 exp 产生。处理 log 时，系统把这条经验写进上下文。log 成功后，exp 这条经验的 Q 从 0.5 升到 0.55。第二轮故意给出错误答案，可以看到实际注入的旧记忆被降权。示例退出后清理临时数据，不产生算子性能成绩。

## 一次任务如何影响下一次任务

```mermaid
flowchart LR
    T[算子签名与公式] --> R[按算子组召回]
    B[(经验库)] --> R
    R --> S[相似度与 Q 重排序]
    Q[记忆价值 Q] --> S
    S --> A[Agent 编写算子]
    K[只读知识与 Skill] --> A
    A --> V[编译与 NPU 评测]
    V -->|错误与分用例耗时| A
    V --> F[独立终评]
    F --> M[整理证据与反思]
    M --> B
    F -->|奖励本次注入的旧记忆| Q
```

1. **从新工作区开始。** 每轮使用通用模板。Agent 可以参考历史代码差异、失败用例和反思。静态知识与 Skill 单独加载。
2. **先选算子，再选经验。** 仅对名称、签名、公式语义做向量检索。按算子分组，保留相似度为正的前 5 组。展开全部组员，按 `0.5 × z(组相似度) + 0.5 × z(Q)` 排序，最多注入 3 条。多个名额可以来自同一个算子。
3. **先验证正确性，再优化。** Agent 根据编译和逐用例反馈修改代码。首次全对后的性能测量作为基线，此后每次改动都复测正确性，最后选择实测得分最高的合规全对版本，交给独立评测器。
4. **分开保存事实和判断。** 终评结果、错误、候选及代码差异属于执行证据。模型总结的原因和策略带有未验证标记。失败经历也能沉淀为经验。
5. **依据后续任务结果更新价值。** 初始 Q 为 0.5，更新公式为 `Q ← 0.9Q + 0.1r`。成功得 +1，有效失败或违规得 −1，基础设施故障跳过。实际注入的每条旧记忆获得相同反馈，新记忆没有自奖励。已提交的经验对同轮后启动的任务可见。

这套配置用正确性奖励学习记忆价值，用实测性能选择代码。被注入的多条记忆共享一次任务的奖励，单次提分无法说明某一条记忆贡献了多少。

## 在昇腾上运行

参阅[实机步骤](docs/ascend.md)、[任务快照](docs/snapshot.md)和[模型与主机配置](docs/resources.md)。实机需要独立 Linux 昇腾环境、CANN、匹配的 Torch NPU、推理和嵌入服务，以及自行取得的 CANNBench、Skill 与知识资源。运行前请隔离生成代码的执行环境。910B3 测试配置缺少命名空间沙箱。

```bash
bash examples/run_cann.sh --help
# 完成实机配置后，默认仅预检一个算子的两轮计划
bash examples/run_cann.sh
# 显式启动才会调用模型、占用设备并可能产生费用
bash examples/run_cann.sh --run
```

实机脚本选择 Arm C 和 group-aware-v2，使用二值奖励。每个任务最多进行 4 次 Agent 性能评测，独立终评单独执行。脚本从空记忆开始，不包含历史检查点，不会向排行榜自动投稿。

## 源码与验证

| 想了解的内容 | 源码 |
| --- | --- |
| 算子任务、工具与终评 | [CANNBench](python/memrl/tasks/cann_bench.py) · [任务启动器](plugins/task-cann-bench/run_qwen_cann_abc_pilot.py) |
| 证据提取、反思、提示词注入 | [形成](python/memrl/memory/formers.py) · [注入](python/memrl/memory/injector.py) |
| 分组检索、重排序、信用分配 | [召回](python/memrl/memory/recall.py) · [选择](python/memrl/memory/selection.py) · [更新](python/memrl/memory/learner.py) |
| 跨轮调度、检查点、事件和原始证据 | [实验](python/memrl/experiment/runner.py) · [引擎](python/memrl/engine/runner.py) · [存储](python/memrl/storage) |
| 模型请求、会话与工具协议 | [Pi Worker](plugins/runtime-pi-sdk) · [协议](protocol/agent-runtime-v1.schema.json) |

完整测试和实机工作区搜索需要 ripgrep（命令名 `rg`）。在 Ubuntu 上执行 `sudo apt-get install ripgrep`，在 macOS 上执行 `brew install ripgrep`。

```bash
python -m pip install -e '.[dev]'
python -m pytest tests/test_memrl_offline.py -ra
# 用 Node.js 22.19+ 构建 Worker 后运行完整测试
npm --prefix plugins/runtime-pi-sdk/ts-worker ci
PI_OFFLINE=1 npm --prefix plugins/runtime-pi-sdk/ts-worker test
npm --prefix plugins/runtime-pi-sdk/scripts/fake-openai-server test
python -m pytest -ra
```

Linux 可以运行额外的进程隔离与设备队列测试。若需持久化演示和恢复运行，执行 `python examples/run_synthetic_abc.py --root runs/abc`，再次使用同一路径可验证已完成的任务不会重复执行。该示例使用通用合成任务和 A/B/C 三组配置。

本仓代码沿用 [Apache-2.0](LICENSE)。外部模型、工具链、基准和知识资源遵循各自的许可。算法背景见 [MemRL](https://github.com/ai-jiaqian/MemRL)。
