---
name: ascendc-docs-search
description: Ascend C 开发资源检索技能（MemRL Harness 映射版）。通过 grep/list_workspace 在只读资源包内检索 API 文档、示例代码与实现参考。当需要查询 API 用法、函数签名、示例代码或兼容性信息时使用。
---

> **MemRL A2 profile guard:** the target is Ascend 910B / DAV_2201. Dedicated
> Ascend 950/A5, DAV_3510, Kirin, RegBase, Blaze, MC2, and SIMT routes are not
> installed and must not be selected. Use the generic SIMD/MemBase route.
> CANN build, correctness, performance, and submission actions must use the
> declared Task tools; network access and dynamic dependency downloads are
> forbidden.

# Ascend C 开发资源检索（Harness 版）

## 资源包布局

本环境的 asc-devkit 资源以只读方式挂载在工作区内，**没有** shell、`find`、`grep` 命令，也没有 `$ASC_DEVKIT_DIR` 环境变量与在线搜索。检索只能用 `grep`、`list_workspace` 和文件读取工具。

资源根：`.pi-resources/cannbot_ops_direct_a2_v2/`（下文简写为 `<RES>`），其下：

| 资源类型 | 路径 | 说明 |
|---------|------|------|
| API 文档 | `<RES>/asc-devkit/docs/zh/api/` | 全部 API 参考（按 SIMD-API/Utils-API 等分类的英文目录树） |
| API 文档索引 | `<RES>/skills/ascendc-docs-search/references/api-index.md` | 先查它定位 API 所属大类与子目录 |
| 示例代码 | `<RES>/asc-devkit/examples/` | 入门算子、库函数、规约等完整示例（含 `.asc` kernel 源码） |
| 实现参考 | `<RES>/asc-devkit/impl/` | 底层实现（含 tiling 参考） |
| 头文件 | `<RES>/asc-devkit/include/` | `kernel_operator.h` 等全部 API 头文件，确认函数签名/宏/类型以这里为准 |

## 检索方法

### 1. 先查索引定位目录

读取 `<RES>/skills/ascendc-docs-search/references/api-index.md`，确定目标 API 所属的大类和子目录路径，再进入对应子目录检索，避免全树扫描。

### 2. 按内容检索

用 `grep` 在 API 文档树中搜关键词（函数名、类型名、错误码）：

- pattern 填关键词（如 `AscendC::Add`、`LocalTensor`），path 填 `.pi-resources/cannbot_ops_direct_a2_v2/asc-devkit/docs/zh/api`，需要时用 glob（如 `*.md`）缩小范围。
- 在示例中找用法：path 换成 `.pi-resources/cannbot_ops_direct_a2_v2/asc-devkit/examples`。
- 确认真实签名：path 换成 `.pi-resources/cannbot_ops_direct_a2_v2/asc-devkit/include`，pattern 填函数名。

### 3. API 变体检索（重要）

Ascend C 存在大量带数字后缀的 API 变体（如 `Add.md` 与 `Add-25.md`），同名变体的函数签名、参数、语义可能完全不同。列出某 API 的全部变体：用 `grep`，pattern 填该 API 名，glob 填 `API名*.md`（glob 会按文件名过滤候选），path 填 API 文档树；逐一读取命中的变体文档确认差异，不要只看无后缀版本。

### 4. 目录浏览

用 `list_workspace`（path 填 `<RES>/asc-devkit/...` 下具体子目录，recursive 按需）浏览文档/示例目录结构；返回条目受上限截断时，改用更深的子目录或 grep。

## 检索优先级

1. `references/api-index.md` 定位分类目录
2. API 文档树（`.pi-resources/cannbot_ops_direct_a2_v2/asc-devkit/docs/zh/api`）
3. 示例代码（`.pi-resources/cannbot_ops_direct_a2_v2/asc-devkit/examples`）
4. 实现参考（`.pi-resources/cannbot_ops_direct_a2_v2/asc-devkit/impl`）
5. 头文件核对签名（`.pi-resources/cannbot_ops_direct_a2_v2/asc-devkit/include`）

本地资源不足时**停止并说明缺口**，不要尝试联网搜索或安装依赖；本环境没有网络。

## 环境兼容性

目标环境固定：Ascend 910B（A2）、NpuArch `DAV_2201`。查阅资料时确认 API 适用于该架构；SIMT/Kirin/RegBase/Blaze/MC2/Ascend 950 专属路线不可用。

## 参考资料

- [API 文档索引](references/api-index.md)
- [示例代码目录](references/example-catalog.md)
- [环境兼容性表](references/compatibility.md)
