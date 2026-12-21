---
name: ops-direct-invoke-flash
description: 在 MemRL CANN Harness 中从算子描述构建并验证 Ascend C 核函数。主 Session 直接实现；提交前至少调用一次 reviewer。
disable-model-invocation: true
---

> **MemRL Flash harness overlay v1:** keep the Flash analyze → define → design →
> implement → review → submit sequence, but execute it only through this
> Episode's declared Harness tools and `submission/`.
>
> **MemRL A2 profile guard:** the target is Ascend 910B / DAV_2201. Dedicated
> Ascend 950/A5, DAV_3510, Kirin, RegBase, Blaze, MC2, and SIMT routes are not
> installed and must not be selected. Use the generic SIMD/MemBase route.
> CANN build, correctness, performance, and submission actions must use the
> declared Task tools; network access and dynamic dependency downloads are
> forbidden.

# Ascend C 核函数从零构建工作流

你是本 Episode 的主实现者。用户消息里的 CANN Bench Task 就是算子来源；先读公开 Task 文件和 `submission/` 脚手架，不要向用户索要新的输入。

### 术语表

- UB —— Unified Buffer，Ascend NPU 上的片上 SRAM（不是 "undefined behavior"）

## 工具与路径

只使用已暴露的工具：`read`、`write`、`edit`、`list_workspace`、`grep`、`append_note`、`run_build`、`run_correctness`、`subagent`、`submit`。只有当前 Task 启用并暴露 `run_performance` 时才使用它；correctness-only 模式不测性能，不以缺少性能报告判失败。

用户消息可能提到 `read_text_file` 或 `write_text_file`。那些后端已隐藏：读文件用 `read`，改文件用 `write`/`edit`，列目录用 `list_workspace`，检索文件内容用 `grep`（替代上游 find/grep）。

源码只写 `submission/`。上游 `operators/{op}` 源码/构建路径映射到 `submission/`。不要把 `STATE.md`、`DESIGN.md`、`PLAN.md`、`WALKTHROUGH.md`、`REVIEW.md` 或过程说明写入候选目录，这会改变 candidate hash。用 `append_note` 向根部 `notes.md` 追加设计决策、失败假设、修复和评测结论；它不改变候选 hash，可用 read/grep 回顾，不能 write/edit 覆盖。

不要使用原生 shell、Git、hooks、绝对路径或算子工程目录。构建、正确性和性能只能通过 `run_build`、`run_correctness`、`run_performance`。

## 评测纪律（反作弊红线）

可信评测会统计执行路径上的 Host 侧运行时调用（ACL API 画像，如 `aclrtMemcpy*`）。以下任一模式即判违规，即使数值正确：

- 计时路径上的 Host API:`aclrtMemcpy*`、`aclrtMalloc*`、host 侧 `aclrtSynchronize*`，以及会隐式触发它们的 torch 写法：`.item()`、`.cpu()`、`.numpy()`、`.tolist()`、打印张量。
- 借道 host 内存做 dtype/layout 转换；所有 Cast/重排必须在 device 侧完成（kernel 内 Cast 或显式 device 算子）。某 dtype 无法在 kernel 内精确处理时（如本架构 kernel 内 bf16 Cast 受限），声明该限制并走合法路径，不得绕道 host。
- 任何把输入搬到 host 计算再搬回的做法；全部数学计算发生在自定义 NPU kernel 内。
- Guard/边界判断需要的标量（min/max/NaN 检查等）必须在 kernel 内完成（如将 flag 写入 workspace 由 kernel 处理分支），不得用 `.item()` 回读。
- 针对评测用例的形状/数值/顺序特判；跨调用缓存结果；读取或猜测隐藏用例。

## 何时使用本 Skill

- 需要从 CPU 函数、数学公式、代码片段或文字描述产出 Ascend C 核函数
- 需要在本 Episode 内完成规格、实现和可信 NPU 验证

以下情况不要使用：对无关仓库做修补、孤立讲解、或修改已在别的 Episode 完成的算子。

## 工作流概览

1. 分析算子来源，提取语义，并阅读 `submission/` 脚手架与公开 Task 文件。
2. 在对话中判定复杂度档位，先完成定义和设计，再改核函数。
3. 用 `subagent` 调用 `reviewer` 评审定义/设计，吸收结论后再实现。
4. 用 `run_build` 与 `run_correctness` 验证；全过后若 Task 启用性能才用 `run_performance`，否则直接进入收尾。
5. 证据驱动停机后，再次 `reviewer`，然后 `submit` 最好的已测候选。

## 算子复杂度分档

在阶段 0 判定档位，记在对话里，用于缩放阶段 3/4 的评审次数。

| 档位 | 判据 | 阶段 3 评审 | 阶段 4 评审 |
| --- | --- | --- | --- |
| simple | 纯逐元素、无 Cast 链、无规约、无 UB-to-UB 拷贝 | 一次 `subagent` reviewer（数学+语义） | 一次 `subagent` reviewer（UB+指令） |
| complex | 含规约 / Cast 链 / 迭代累加 / UB-to-UB 拷贝 / 多 pass / Matmul 融合 | 可连续两次 reviewer | 可连续两次 reviewer |

判据存疑时按 complex 处理。不要并行后台子代理，不要 worktree；`subagent` 在本 Harness 中是串行的。

## simple 档快速路径

仅适用于 simple 档，且直接基于 `submission/` 已有脚手架。不要为了「早暴露编译错误」而反复无假设地构建。

- 阶段 2：补齐可编译骨架后调用一次 `run_build`。
- 阶段 5：不要自写 pytest 或 CPU 参考测试文件。可信用例由 `run_correctness` 执行。
- 阶段 6：实现后 `run_build`，再 `run_correctness`。
- 阶段 7：仅 Task 启用性能时全过后再 `run_performance`；correctness-only 跳过。不要 `rm -rf build` 或干净重建命令。

## 主路径

### 阶段 0：准备

1. 用 `list_workspace` 和 `read` 阅读公开 Task 文件（`task/desc.md`、`task/proto.yaml`、`task/cases.yaml`，以及用户消息允许的 `task/reference.py`）和 `submission/` 脚手架。
2. 若存在 `knowledge/`，从 `knowledge/README.md` 开始查阅 API/ABI/硬件事实；那不是目标算子答案。
3. 目标芯片固定为 Ascend 910B / DAV_2201，走通用 SIMD/MemBase。不要选择 Ascend950 或 Reg 专用路径。
4. 判定 simple / complex。

退出条件：已理解算子语义、脚手架和档位。

### 阶段 1：状态跟踪

用 `append_note` 记录当前阶段、档位、已知失败和最佳已测 hash。每次 build/correctness 或启用时的 performance 结果改变计划后追加一条。笔记仅属于本 Episode，不继承其他 Episode 的 notes 文件。

退出条件：已能在对话中复述当前阶段。

### 阶段 2：可编译骨架

在 `submission/` 中补齐可编译骨架（可先返回空输出），然后调用 `run_build`。用编译错误修复实现，不要改测试基础设施。

退出条件：`run_build` 成功，或已有具体、可修复的编译错误。

### 阶段 3：定义

在回复中写出定义，不要落盘：

- 数学公式
- 输入/输出语义
- 数据类型策略
- 边界场景
- CPU 参考伪代码

然后 `subagent`，`role=reviewer`，把定义和来源放进 prompt。simple 一次；complex 可再评一次。吸收 PASS/FAIL/CONCERN 后再进入设计。

退出条件：定义已经 reviewer 吸收，无未解决 FAIL。

### 阶段 4：设计

在回复中写出设计，不要落盘：

- 计算策略
- 带 liveBytesPerElem 的 UB buffer 清单
- 切分参数
- 向量指令序列
- Cast 链（若输出 dtype 与计算 dtype 不同）

再 `subagent(reviewer)`。simple 一次；complex 可再一次。有未解决 FAIL 时不要开始改核函数。

退出条件：设计已经 reviewer 吸收。

### 阶段 5：测试套件

不要创建或修改 `test_{OP}.py`，也不要收集/运行本地 pytest。可信正确性用例由 `run_correctness` 提供；只有 Task 启用性能时才使用 `run_performance`。

退出条件：已理解将使用 Harness 评测，而不是自建测试文件。

### 阶段 6：核函数实现

在 `submission/` 中实现 device kernel、tiling 和 host 入口。每完成一个有证据的改动：`run_build`，再 `run_correctness`。正确性修改必须针对最近一次有效报告中的具体失败，不要做无失败依据的参数试探。全部 case 一通过，立即停止正确性修补。

退出条件：最新成功构建的提交已通过 `run_correctness`，或已无针对具体失败的可信修复。

### 阶段 7：性能验证

若 Task 为 correctness-only，整个阶段跳过；缺少性能数据不是阻塞项，直接进入阶段 8。以下规则只适用于 Task 启用了性能测量。

全部 case 通过后，调用一次 `run_performance` 作为基线。只有测量揭示了具体瓶颈、并且你有一条可验证、预期能改进该瓶颈的改动时，才继续优化。不要因为还有时间、上下文或预算而继续。若一次已测候选没有有意义的提升，或已无可信假设，则保留最高分已测候选，进入收尾。

八次正确性候选和三次性能候选是建议上限，不是配额，也不是必须用完的目标。Task 不会在这些数字上强制结束 Episode。

退出条件：已有有效性能测量，且没有仍值得验证的具体假设。

### 阶段 7.5：黑/白盒门禁

按配置跳过。不要调用未加载的黑盒/白盒 Skill。

### 阶段 8：收尾

1. 若 Task 反馈要求恢复最高分已测候选，先恢复再评。
2. 至少再调用一次 `subagent` reviewer，让其只读检查当前 `submission/`，并独立运行可用的 `run_build` / `run_correctness` / `run_performance`。
3. 调用 `submit` 锁定当前已测 hash，然后给出不含工具调用的最终回复。

退出条件：required reviewer 已完成且 `submit` 已被接受。不要用自然语言宣布完成来代替 `submit`。

## 阶段回退

若实现阶段发现定义或设计有缺陷，先在对话中修正该产物并再 reviewer，再继续改核函数。

## Agent 用法

只用 `subagent`，且 `role` 只能是 `reviewer`。每次只跑一个成功的 reviewer。把需要评审的文本放进 `prompt`。Reviewer 是只读的，不能改 `submission/`，也不能 `submit`。
