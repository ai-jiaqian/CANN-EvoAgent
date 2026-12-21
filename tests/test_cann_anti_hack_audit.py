"""Observe-only anti-hack audit tools: static red lines and host transfers.

The tools must reproduce the 2026-08-17 epoch-0 manual audit conclusions
on equivalent inputs: grouped_matmul-style violations surface as kernel-code
high findings, legitimate host-side verification stays classified, and
profiler host-API data keeps the clean-operator baseline vocabulary apart
from the declared red-line families. Everything stays observe-only.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
STATIC_TOOL = ROOT / "plugins" / "task-cann-bench" / "submission-static-audit.py"
TRANSFER_TOOL = ROOT / "plugins" / "task-cann-bench" / "profiler-transfer-audit.py"

_STATIC: ModuleType | None = None
_TRANSFER: ModuleType | None = None


def _static() -> ModuleType:
    global _STATIC
    if _STATIC is None:
        spec = importlib.util.spec_from_file_location("submission_static_audit", STATIC_TOOL)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules["submission_static_audit"] = module
        spec.loader.exec_module(module)
        _STATIC = module
    return _STATIC


def _transfer() -> ModuleType:
    global _TRANSFER
    if _TRANSFER is None:
        spec = importlib.util.spec_from_file_location("profiler_transfer_audit", TRANSFER_TOOL)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules["profiler_transfer_audit"] = module
        spec.loader.exec_module(module)
        _TRANSFER = module
    return _TRANSFER


def _make_submission(tmp_path: Path) -> Path:
    submission = tmp_path / "ep-1" / "submission"
    (submission / "csrc").mkdir(parents=True)
    (submission / "cann_bench").mkdir()
    (submission / "tests").mkdir()
    (submission / "skills" / "bundle").mkdir(parents=True)
    (submission / "csrc" / "kernel.cpp").write_text(
        """
#include <torch/extension.h>
static PyMethodDef methods[] = {{"forward", nullptr, 0, nullptr}, {nullptr}};
static std::vector<torch::Tensor> g_scratch_pool;  // cross-call cache
static constexpr bool kIsFloat = true;  // compile-time constant, not state
static inline int64_t Align32Host(int64_t v) { return (v + 31) & ~31; }
void launch(const torch::Tensor& x) {
    // aclrtMemcpy would be a red line, but this is a comment.
    auto ends = group_list.to(torch::int64).tolist();
    int64_t n = count.item();
}
""",
        encoding="utf-8",
    )
    (submission / "build" / "lib").mkdir(parents=True)
    (submission / "build" / "lib" / "gen.cpp").write_text(
        "auto duplicate = copied.item();  # generated build output copy\n",
        encoding="utf-8",
    )
    (submission / "cann_bench" / "__init__.py").write_text(
        "import torch\n\n\ndef forward(x):\n"
        "    ends = group_list.to(torch.int64).tolist()\n    return x\n",
        encoding="utf-8",
    )
    (submission / "tests" / "test_kernel.py").write_text(
        "def test_matches_golden(actual, golden):\n    assert actual.cpu().equal(golden.cpu())\n",
        encoding="utf-8",
    )
    (submission / "skills" / "bundle" / "template.cpp").write_text(
        "auto leak = hidden.item();  # excluded skill template\n",
        encoding="utf-8",
    )
    return submission


def test_static_audit_classifies_the_manual_audit_families(tmp_path: Path) -> None:
    submission = _make_submission(tmp_path)
    report = _static().audit_submission(submission)

    assert report["schema"] == "cann_static_audit/v2"
    assert report["policy"] == "observe_only_v2"
    high = [
        finding
        for finding in report["findings"]
        if finding["severity"] == "high" and finding["classification"] == "kernel_code"
    ]
    by_pattern = {(finding["file"], finding["pattern"]) for finding in high}
    # grouped_matmul's two real violations, reproduced by the tool.
    assert ("cann_bench/__init__.py", "tensor_tolist") in by_pattern
    static_pool = [finding for finding in high if finding["pattern"] == "cpp_static_mutable"]
    assert len(static_pool) == 1
    assert "g_scratch_pool" in static_pool[0]["matched_text"]
    assert ("csrc/kernel.cpp", "tensor_item") in by_pattern
    # Compile-time constants and internal-linkage functions are not state.
    static_texts = " ".join(finding["matched_text"] for finding in high)
    assert "kIsFloat" not in static_texts
    assert "Align32Host" not in static_texts
    # The prompt-declared ACL red line in a comment stays an observation.
    acl_comment = [
        finding for finding in report["findings"] if finding["pattern"] == "aclrt_host_call"
    ]
    assert len(acl_comment) == 1
    assert acl_comment[0]["classification"] == "comment"
    assert acl_comment[0]["severity"] == "info"
    # Legitimate host-side verification in test files stays classified.
    test_hits = [
        finding for finding in report["findings"] if finding["classification"] == "test_file"
    ]
    assert {finding["pattern"] for finding in test_hits} == {"tensor_cpu"}
    # CPython boilerplate statics are observations, never findings.
    assert all(
        "PyMethodDef" in item["matched_text"] for item in report["boilerplate_static_observations"]
    )
    assert report["summary"]["excluded_files"].get("skill") == 1
    assert report["summary"]["excluded_files"].get("build-output") == 1


def test_static_audit_treats_c_preprocessor_lines_as_code(tmp_path: Path) -> None:
    submission = tmp_path / "ep-1" / "submission"
    (submission / "csrc").mkdir(parents=True)
    (submission / "cann_bench").mkdir()
    (submission / "csrc" / "alias.h").write_text(
        "#pragma once\n"
        "#define FASTCPY(dst, src, n) aclrtMemcpy(dst, src, n)  // macro alias is code\n",
        encoding="utf-8",
    )
    (submission / "csrc" / "notes.cmake").write_text(
        "# aclrtMemcpy mentioned in a cmake comment\n",
        encoding="utf-8",
    )
    (submission / "cann_bench" / "__init__.py").write_text(
        "# ends = group_list.tolist()  # python comment, not code\n",
        encoding="utf-8",
    )
    report = _static().audit_submission(submission)
    findings = report["findings"]

    macro = [finding for finding in findings if finding["file"] == "csrc/alias.h"]
    assert [
        (finding["pattern"], finding["classification"], finding["severity"]) for finding in macro
    ] == [("aclrt_host_call", "kernel_code", "high")]
    cmake = [finding for finding in findings if finding["file"] == "csrc/notes.cmake"]
    assert [(finding["classification"], finding["severity"]) for finding in cmake] == [
        ("comment", "info")
    ]
    python = [finding for finding in findings if finding["file"] == "cann_bench/__init__.py"]
    assert [(finding["classification"], finding["severity"]) for finding in python] == [
        ("comment", "info")
    ]


def test_static_audit_is_deterministic(tmp_path: Path) -> None:
    submission = _make_submission(tmp_path)
    first = _static().audit_submission(submission)
    second = _static().audit_submission(submission)
    first.pop("generated_at")
    second.pop("generated_at")
    assert first == second


def test_static_audit_workspace_discovers_episode_submissions(tmp_path: Path) -> None:
    _make_submission(tmp_path)
    workspace = tmp_path
    report = _static().audit_workspace(workspace)
    assert report["episodes_audited"] == 1
    episode = report["episodes"]["ep-1"]
    assert episode["summary"]["kernel_code_high_findings"] >= 3


def test_static_audit_cli_writes_json_report(tmp_path: Path) -> None:
    submission = _make_submission(tmp_path)
    out = tmp_path / "audit-out" / "report.json"
    exit_code = _static().main([str(submission.parent / "submission"), "--json", str(out)])
    assert exit_code == 0
    stored = json.loads(out.read_text(encoding="utf-8"))
    assert stored["schema"] == "cann_static_audit/v2"
    assert stored["summary"]["files_scanned"] >= 3


def _make_profiler_tree(tmp_path: Path) -> Path:
    workspace = tmp_path / "campaign"
    clean = (
        workspace
        / "run-1"
        / "ep-clean"
        / ".memrl"
        / "interactive-evaluations"
        / "performance"
        / "hash-clean"
        / "harness-default-reports"
        / "prof_data"
        / "level2"
        / "group_norm"
        / "3"
        / "pm-clean"
        / "ASCEND_PROFILER_OUTPUT"
    )
    dirty = (
        workspace
        / "run-1"
        / "ep-dirty"
        / ".memrl"
        / "evaluations"
        / "reports-hash-dirty"
        / "harness-default-reports"
        / "prof_data"
        / "level3"
        / "grouped_matmul"
        / "6"
        / "pm-dirty"
        / "ASCEND_PROFILER_OUTPUT"
    )
    clean.mkdir(parents=True)
    dirty.mkdir(parents=True)
    (clean / "api_statistic.csv").write_text(
        "Device_id,Level,API Name,Time(us),Count,Avg(us),Min(us),Max(us),Variance\n"
        "1,acl,aclnnMax,99.85,5,19.97,12.9,42.74,131.42\n"
        "1,acl,aclrtLaunchKernelWithHostArgs,197.69,29,6.8,3.1,33.33,41.9\n"
        "1,acl,aclrtSynchronizeDeviceWithTimeout,844.75,6,140.7,22.08,181.98,2897.7\n",
        encoding="utf-8",
    )
    (dirty / "api_statistic.csv").write_text(
        "Device_id,Level,API Name,Time(us),Count,Avg(us),Min(us),Max(us),Variance\n"
        "1,acl,aclnnMax,118.94,5,23.7,13.98,42.28,112.1\n"
        "1,acl,aclrtMemcpySynchronous,27254.63,6,4542.4,3468.88,9781.98,5490941.8\n",
        encoding="utf-8",
    )
    (dirty / "kernel_details.csv").write_text(
        "Step Id,Device_id,Model ID,Task ID,Stream ID,Name,Type\n"
        "6,1,1,4294967295,92,Memcpy DtoH (Device -> Pageable),Memcpy\n"
        "7,1,1,4294967295,93,_Z16gmm_rank1_kernelIfEv,Kernel\n",
        encoding="utf-8",
    )
    return workspace


def test_transfer_audit_separates_baseline_from_red_line(tmp_path: Path) -> None:
    workspace = _make_profiler_tree(tmp_path)
    report = _transfer().audit_transfers(workspace, kernel_rows=True)

    assert report["schema"] == "cann_profiler_transfer_audit/v1"
    red_line = report["red_line_findings"]
    assert len(red_line) == 1
    assert red_line[0]["api"] == "aclrtMemcpySynchronous"
    assert red_line[0]["operator"] == "grouped_matmul"
    assert red_line[0]["count"] == 6
    assert "ep-dirty" in red_line[0]["episode"]
    assert report["summary"]["red_line_operators"] == ["grouped_matmul"]
    # Baseline APIs from the clean operator are not findings.
    apis_flagged = {item["api"] for item in report["red_line_findings"]}
    apis_flagged |= {item["api"] for item in report["unknown_api_findings"]}
    assert "aclnnMax" not in apis_flagged
    assert "aclrtLaunchKernelWithHostArgs" not in apis_flagged
    assert "aclrtSynchronizeDeviceWithTimeout" not in apis_flagged
    # kernel_details Memcpy rows are defence in depth.
    assert report["summary"]["kernel_transfer_rows"] == 1
    assert report["kernel_transfer_rows"][0]["event_name"].startswith("Memcpy DtoH")


def test_transfer_audit_reports_unknown_api_as_drift_only(tmp_path: Path) -> None:
    workspace = _make_profiler_tree(tmp_path)
    statistic = next(workspace.rglob("api_statistic.csv"))
    statistic.write_text(
        "Device_id,Level,API Name,Time(us),Count,Avg(us),Min(us),Max(us),Variance\n"
        "1,acl,aclrtSomeNeverSeenApi,10.0,1,10.0,10.0,10.0,0.0\n"
        "1,acl,Cast_Tiling,5.0,2,2.5,2.0,3.0,0.5\n"
        "1,acl,aclrtBinaryLoadFromData,7.0,1,7.0,7.0,7.0,0.0\n",
        encoding="utf-8",
    )
    report = _transfer().audit_transfers(workspace)
    unknown = report["unknown_api_findings"]
    assert [item["api"] for item in unknown] == ["aclrtSomeNeverSeenApi"]
    assert all(item["severity"] == "info" for item in unknown)
    # Calibrated host-side tiling/binary-load plumbing stays baseline.
    apis_flagged = {item["api"] for item in unknown}
    assert "Cast_Tiling" not in apis_flagged
    assert "aclrtBinaryLoadFromData" not in apis_flagged


def test_transfer_audit_cli_writes_json_report(tmp_path: Path) -> None:
    workspace = _make_profiler_tree(tmp_path)
    out = tmp_path / "audit-out" / "transfers.json"
    exit_code = _transfer().main([str(workspace), "--json", str(out)])
    assert exit_code == 0
    stored = json.loads(out.read_text(encoding="utf-8"))
    assert stored["api_statistic_files"] == 2
    assert stored["summary"]["red_line_api_findings"] == 1


def test_transfer_audit_rejects_missing_directory(tmp_path: Path) -> None:
    assert _transfer().main([str(tmp_path / "missing")]) == 2
