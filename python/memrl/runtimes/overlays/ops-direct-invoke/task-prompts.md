# Subagent 委派模板（MemRL Harness 版）

> **MemRL Full harness overlay v2:** 本文件替换上游 CANNBot 的 Subagent 调用
> 参数手册。
>
> **MemRL A2 profile guard:** the target is Ascend 910B / DAV_2201. Dedicated
> Ascend 950/A5, DAV_3510, Kirin, RegBase, Blaze, MC2, and SIMT routes are not
> installed and must not be selected. Use the generic SIMD/MemBase route.
> CANN build, correctness, performance, and submission actions must use the
> declared Task tools; network access and dynamic dependency downloads are
> forbidden.

本文件是各角色委派 prompt 的模板。每次委派只调用一个角色，prompt 由本模板
填充：算子名、公开 Task 事实、上一角色产物全文。占位符 `{operator_name}`
必须替换；其余语义不得改写。

所有角色共同约束（每次委派 prompt 末尾附上）：

- 工作区只读写 `submission/`；上游 `operators/{op}` 语义映射到 `submission/`。
- 硬件固定 Ascend 910B / DAV_2201；构建/正确性/性能只用受信工具
  `run_build` / `run_correctness` / `run_performance`。
- 禁止 Bash、Git、TaskCreate、网络访问与自跑 pytest；不编写测试文件。
- 设计/计划/质疑/审查内容放在最终响应中返回，不写成工作区文件。

## 委派 1：architect（设计）

```
请为以下算子设计方案：
- 算子名称：{operator_name}
- 需求来源：本 Episode 的公开 Task 文件（task/desc.md、task/proto.yaml、
  task/cases.yaml{-plus-reference}）与 submission/ 脚手架
- 环境：Harness 固定 Ascend 910B（DAV_2201）；无需环境检查

【输出（最终响应中返回，不写文件）】
- DESIGN：技术设计（算子类型、API 映射及验证结果、数据流、Tiling 与 UB
  规划、精度策略）
- PLAN：开发计划（文件清单、实现顺序、验证点）
```

## 委派 2：design_reviewer（设计串讲）

```
请独立审查以下设计方案（可读 submission/ 与公开 Task 文件）：
- 算子名称：{operator_name}
- 技术设计与开发计划见下方全文：{DESIGN + PLAN 全文}

【输出（最终响应中返回，不写文件）】
- 质疑清单，按严重性分级：🔴 阻塞 / 🟡 需讨论 / 🟢 建议
- 每条质疑包含：问题描述、影响分析、建议方案
```

## 委派 3：developer（开发；修复轮复用本模板）

```
请实现以下算子（你是本 Episode 唯一可写 submission/ 的角色）：
- 算子名称：{operator_name}
- 设计与计划见下方全文：{DESIGN + PLAN 全文}{design-arbitration}
- 公开 Task 事实以 task/ 文件与 submission/ 脚手架为准

【要求】
- 按 PLAN 顺序渐进实现：骨架 → Tiling → Kernel 主逻辑，每步 run_build 通过
  后再进下一步
- 实现完成后 run_correctness 验证；每次修改必须针对最新有效报告中的具体失败
- 全部用例通过后 run_performance 取得有效测量
【输出（最终响应中返回）】开发概要：实现文件清单、构建/正确性/性能结果、
与设计的偏离点及理由（或 design_issue 阻塞说明）
```

修复轮：在 prompt 开头追加「修复模式：针对以下审查报告逐条修复」并附
REVIEW 全文；其余不变。

## 委派 4：reviewer（审查；复审轮复用本模板）

```
请独立审查当前提交（不信任 developer 自报结果）：
- 算子名称：{operator_name}
- 设计参考见下方全文：{DESIGN 摘要}{prior-review}
- 可读取 submission/ 并用 run_build / run_correctness / run_performance
  独立验证

【输出（最终响应中返回，不写文件）】
- REVIEW：判定（PASS / PASS WITH NOTES / FAIL）、评分（100 分制）、
  问题列表（含严重性与具体修复要求）、正确性与性能独立验证结果
```

复审轮：附上一轮 REVIEW 全文，重点核对每条问题是否已解决。
