#!/usr/bin/env python3
"""Build the CANN OKF Ascend-C knowledge corpus for CANN Bench episodes.

Copies the operator-relevant subtree of a cannbot-knowledge checkout into a
filesystem Static Knowledge profile directory (``profile.json`` + ``content/``)
that the pilot accepts via ``--static-knowledge-profile``.

Inclusion policy:
  knowledge/ops/ascendc/{apis/simd_api, apis/utils_api, apis/appendix,
  guides, runbooks} — SIMD-route API manuals, methodology, and failure
  runbooks.
Exclusion policy (owner decision 2026-09-08: no answers in the corpus):
  operators/ in full (aclnn and direct operator cards are extracted
  official implementations of the benchmark's target operators), plus
  everything outside ops/ascendc, plus apis/simt_api and apis/ai_cpu_api
  (compute routes the 910B/A2 target does not use).

Usage:
  python3 build_cann_okf_corpus.py \
      --source /path/to/cannbot-knowledge \
      --output /path/to/corpus-dir \
      --source-commit 01b4b88
"""

from __future__ import annotations

import argparse
import json
import shutil
import stat
import sys
from pathlib import Path

PROFILE_ID = "cann-okf-ascendc-v2"
SOURCE_ID = "cannbot-knowledge"
POLICY = "cann-bench-internal-authorized-v1"
INCLUDED_SUBTREES = (
    "knowledge/ops/ascendc/apis/simd_api",
    "knowledge/ops/ascendc/apis/utils_api",
    "knowledge/ops/ascendc/apis/appendix",
    "knowledge/ops/ascendc/guides",
    "knowledge/ops/ascendc/runbooks",
)

README_TEMPLATE = """# CANN 算子开发知识库（只读）

来源：cannbot-knowledge（华为 CANNBot OKF 知识库）@ {commit}。
本目录是任务工作区的只读参考资料，用 read_text_file / grep / list_workspace 查阅；
卡片开头的 frontmatter（type/platforms/status 等元数据）也是可读信息。

## 平台规则（先读）

本任务目标硬件是 Ascend 910B（A2 / DAV_2201），CANN 9.0.0。

- 卡片 frontmatter 的 `platforms` 标注适用芯片：
  - `a2`（或含 a2 的组合）＝ 910B 适配，代码可直接参考；
  - 仅 `950` ＝ 昇腾 950 —— **实现代码不可照抄**（SIMT / RegBase /
    3510 MicroAPI / ATVOSS 等在 910B 不存在或被任务禁止），只取其
    语义、结构、tiling 思路与失败边界；
  - `agnostic` ＝ 平台通用。
- 路线约束：910B 只走 generic SIMD/MemBase 路线（simd_api 手册即此路线）。
- 跨代差异的权威对照：`guides/cross_gen_migration_guide/`（2201↔3510，
  反读即「950 写法在 910B 哪里不成立」）。

## 目录导航

- `apis/simd_api/` — SIMD 矢量 API 手册（910B 主力计算 API；入口 index.md）
- `apis/utils_api/` — 基础设施 API（TBuf / DataCopy / 队列等）
- `apis/appendix/` — 类型与约束附录
- `runbooks/` — 排错配方，按 compilation / precision / performance 分类
- `guides/programming_guide/`、`guides/operator_practice/` — 编程与交付方法论
- `guides/cross_gen_migration_guide/` — 2201↔3510 跨代对照（反读即「950 写法
  在 910B 哪里不成立」）

## 使用姿势

1. 动笔前：读本算子的算子卡（任务提示会列出路径）＋ `apis/simd_api/index.md`。
2. 编译报错：grep `runbooks/` 搜报错关键词（如 DataCopyPad、CreatMask、对齐）。
3. 精度不达标：看 `runbooks/precision/` 与算子卡的「限制与失败边界」章节。
4. 查 API 签名与约束：grep `apis/simd_api/`、`apis/utils_api/`。

（未收录：`operators/` 全目录——那是基准目标算子的官方实现提取，属于「答案」，
按 owner 决策不进语料；`apis/simt_api`、`apis/ai_cpu_api` —— 非 910B 计算路线。）
"""


def _copy_tree(source: Path, destination: Path) -> int:
    destination.mkdir(parents=True, exist_ok=True)
    copied = 0
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        target = destination / relative
        if path.is_symlink():
            raise SystemExit(f"symlink forbidden in knowledge source: {path}")
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        if not path.is_file():
            raise SystemExit(f"special file forbidden in knowledge source: {path}")
        shutil.copyfile(path, target)
        copied += 1
    return copied


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="cannbot-knowledge repo root")
    parser.add_argument("--output", type=Path, required=True, help="fresh corpus output directory")
    parser.add_argument("--source-commit", required=True, help="pinned source commit id")
    args = parser.parse_args(argv)

    source = args.source.resolve(strict=True)
    output = args.output
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"output directory must be fresh and absent or empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    content = output / "content"
    content.mkdir()

    total = 0
    for subtree in INCLUDED_SUBTREES:
        root = source / subtree
        if not root.is_dir():
            raise SystemExit(f"missing knowledge subtree: {root}")
        target = content / Path(subtree).relative_to("knowledge/ops/ascendc")
        total += _copy_tree(root, target)

    readme = content / "README.md"
    readme.write_text(README_TEMPLATE.format(commit=args.source_commit), encoding="utf-8")
    readme.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)

    profile = {
        "schema_version": 1,
        "source_plugin": "filesystem_static_knowledge_source_v1",
        "content_root": "content",
        "spec": {
            "profile_id": PROFILE_ID,
            "source_id": SOURCE_ID,
            "source_version": args.source_commit,
            "domain": "ascendc",
            "applicability": ["ascend910b2", "ascend910b3", "cann-9.0.0"],
            "provenance": ["https://gitcode.com/cann/cannbot-knowledge"],
            "license_classification": "internal-authorized",
            "content_policy": POLICY,
        },
    }
    (output / "profile.json").write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "files": total + 1, "profile_id": PROFILE_ID}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
