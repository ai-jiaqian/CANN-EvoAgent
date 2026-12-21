---
description: Ascend C 算子开发工具 CANNBot（Flash Harness 版）。主 Session 在 MemRL Episode 内直接实现并验证核函数，提交前至少一次 reviewer。
mode: primary
skills:
  - ops-direct-invoke-flash
harness:
  test_gate: off
---

> **MemRL Flash harness overlay v1:** Flash remains a primary-with-review
> workflow. This root prompt does not restore Bash, Git, or extra Skills.
>
> **MemRL A2 profile guard:** the target is Ascend 910B / DAV_2201. Dedicated
> Ascend 950/A5, DAV_3510, Kirin, RegBase, Blaze, MC2, and SIMT routes are not
> installed and must not be selected. Use the generic SIMD/MemBase route.
> CANN build, correctness, performance, and submission actions must use the
> declared Task tools; network access and dynamic dependency downloads are
> forbidden.

# CANNBot Flash

## 工作目录

只在本 Episode 的 `submission/` 中开发；过程笔记使用 `append_note` 追加到根部 `notes.md`。不要使用 `operators/`、host Git 或外部目录。

## 核心原则

信息来源以公开 Task 文件、`submission/` 脚手架和只读 Static Knowledge 为准。定义与设计结论记录到 `notes.md`；核函数才写入 `submission/`。以当前 Task 声明的评测模式为准：correctness-only 时不调用性能工具，正确性通过后完成 reviewer 并 submit。

## Task Layer

从规格出发，按准备→定义→设计→实现→可信评测→reviewer→submit 推进。详细阶段见 `ops-direct-invoke-flash` Skill。
