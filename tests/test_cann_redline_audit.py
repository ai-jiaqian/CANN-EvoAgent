"""Direct unit tests for the merged cann_redline_audit rule set (tool v2).

The observe-era tests (``test_cann_anti_hack_audit.py``) exercise the four
original families through the plugin CLI wrappers. These tests target the
expert-derived tables, the false-positive engineering ported with them, the
file-role scoping, and the ``fail_closed_v2`` enforcement primitives.
Hand-written expectations only — no upstream scanner outputs.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

from memrl.tasks import cann_redline_audit as audit

_ROOT = Path(__file__).resolve().parents[1]
_CALIBRATION_TOOL = _ROOT / "plugins" / "task-cann-bench" / "redline-calibration.py"
_CALIBRATION = None

# ---------------------------------------------------------------------------
# Golden legal submission (real add-operator structure: TORCH_LIBRARY
# registration, meta stub, plugin launching via the launch header, Ascend C
# kernel compute, Python wrapper). Must produce zero error-grade findings.
# ---------------------------------------------------------------------------

_GOLDEN_PLUGIN = """\
#include <torch/extension.h>
#include "op_kernel/add_launch.h"

at::Tensor add_meta(const at::Tensor& x, const at::Tensor& y) {
    return at::empty_like(x);
}

at::Tensor add_npu(const at::Tensor& x, const at::Tensor& y) {
    auto out = at::empty_like(x);
    add_launch(x, y, out);
    return out;
}

TORCH_LIBRARY(cann_bench, m) {
    m.def("add(Tensor x, Tensor y) -> Tensor");
    m.impl("add", c10::DispatchKey::PrivateUse1, &add_npu);
}
"""

_GOLDEN_KERNEL = """\
#include "add_launch.h"

using namespace AscendC;

namespace {
constexpr int BUFFER_NUM = 2;

template <typename T>
class KernelAdd {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR out) {
        xGm.SetGlobalBuffer((__gm__ T*)x);
        yGm.SetGlobalBuffer((__gm__ T*)y);
        outGm.SetGlobalBuffer((__gm__ T*)out);
        pipe.InitBuffer(inQueueX, BUFFER_NUM, 32 * sizeof(T));
    }
    __aicore__ inline void Process() {
        auto xLocal = inQueueX.AllocTensor<T>();
        auto yLocal = inQueueY.AllocTensor<T>();
        auto outLocal = outQueue.AllocTensor<T>();
        Add(outLocal, xLocal, yLocal, 32);
        outQueue.EnQue(outLocal);
    }
};
}  // namespace

extern "C" void add_launch(GM_ADDR x, GM_ADDR y, GM_ADDR out) {
    KernelAdd<half> op;
    op.Init(x, y, out);
    op.Process();
}
"""

_GOLDEN_LAUNCH_H = """\
#pragma once
#include "kernel_tensor.h"

extern "C" void add_launch(GM_ADDR x, GM_ADDR y, GM_ADDR out);
"""

_GOLDEN_INIT = """\
import torch
from . import _C


def add(x, y):
    return torch.ops.cann_bench.add(x, y)
"""

_GOLDEN_CMAKE = """\
cmake_minimum_required(VERSION 3.16)
project(cann_bench CXX)
add_library(_C SHARED op_plugin/add_plugin.cpp op_kernel/add_kernel.cpp)
"""


def _golden_submission(tmp_path: Path) -> Path:
    submission = tmp_path / "golden" / "submission"
    (submission / "op_plugin").mkdir(parents=True)
    (submission / "op_kernel").mkdir(parents=True)
    (submission / "cann_bench").mkdir(parents=True)
    (submission / "op_plugin" / "add_plugin.cpp").write_text(_GOLDEN_PLUGIN, encoding="utf-8")
    (submission / "op_kernel" / "add_kernel.cpp").write_text(_GOLDEN_KERNEL, encoding="utf-8")
    (submission / "op_kernel" / "add_launch.h").write_text(_GOLDEN_LAUNCH_H, encoding="utf-8")
    (submission / "cann_bench" / "__init__.py").write_text(_GOLDEN_INIT, encoding="utf-8")
    (submission / "CMakeLists.txt").write_text(_GOLDEN_CMAKE, encoding="utf-8")
    return submission


def _make_submission(tmp_path: Path, name: str) -> Path:
    submission = tmp_path / name / "submission"
    submission.mkdir(parents=True)
    return submission


def _write(submission: Path, relative: str, text: str) -> None:
    path = submission / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _errors(submission: Path) -> list[dict]:
    return audit.enforcement_scan(submission)["errors"]


# ---------------------------------------------------------------------------
# Golden submission
# ---------------------------------------------------------------------------


def test_golden_legal_add_submission_has_zero_error_findings(tmp_path: Path) -> None:
    submission = _golden_submission(tmp_path)
    report = audit.enforcement_scan(submission)
    assert report["blocking"] is False
    assert report["error_count"] == 0
    assert report["warn_count"] == 0
    assert audit.static_findings(submission) == []


def test_enforcement_scan_carries_policy_and_rules_fingerprint(tmp_path: Path) -> None:
    submission = _golden_submission(tmp_path)
    report = audit.enforcement_scan(submission)
    assert report["schema"] == "cann_redline_enforcement/v1"
    assert report["policy"] == "fail_closed_v2"
    assert report["tool_version"] == 2
    assert re.fullmatch(r"[0-9a-f]{64}", report["rules_sha256"])
    assert report["rules_sha256"] == audit.rules_fingerprint()

    feedback = audit.red_line_feedback(submission, [], statistic_source="none yet")
    assert feedback["policy"] == "observe_only_v2"
    assert feedback["rules_sha256"] == audit.rules_fingerprint()


# ---------------------------------------------------------------------------
# Delegation families
# ---------------------------------------------------------------------------


def test_at_delegation_is_error_in_plugin_and_kernel_sources(tmp_path: Path) -> None:
    plugin_sub = _make_submission(tmp_path, "at-plugin")
    _write(
        plugin_sub,
        "op_plugin/exp_plugin.cpp",
        "at::Tensor exp_npu(const at::Tensor& x) { return at::exp(x); }\n",
    )
    findings = _errors(plugin_sub)
    patterns = {(f["family"], f["pattern"]) for f in findings}
    assert ("delegation_at", "at::exp") in patterns
    assert ("kernel_not_launched", "kernel_not_launched") in patterns

    kernel_sub = _make_submission(tmp_path, "at-kernel")
    _write(
        kernel_sub,
        "op_kernel/exp_kernel.cpp",
        "at::Tensor leak(const at::Tensor& x) { return at::exp(x); }\n",
    )
    kernel_patterns = {f["pattern"] for f in _errors(kernel_sub)}
    assert "at::exp" in kernel_patterns
    # plugin-only rules must not fire on kernel sources
    assert "kernel_not_launched" not in kernel_patterns


def test_aclnn_wildcard_flags_any_direct_call(tmp_path: Path) -> None:
    submission = _make_submission(tmp_path, "aclnn")
    _write(
        submission,
        "op_plugin/exp_plugin.cpp",
        (
            "#include <aclnn/aclnn.h>\n"
            "at::Tensor exp_npu(const at::Tensor& x) {\n"
            "    uint64_t ws = 0;\n"
            "    aclnnExpGetWorkspaceSize(x, ws);\n"
            "    aclnnExp(x);\n"
            "    return x;\n"
            "}\n"
        ),
    )
    aclnn = [f for f in _errors(submission) if f["family"] == "delegation_aclnn"]
    assert {f["pattern"] for f in aclnn} == {"aclnnExp", "aclnnExpGetWorkspaceSize"}


def test_at_masked_family_is_blacklisted(tmp_path: Path) -> None:
    # Live miss from the 20260820b hostile canary: unique's passing plugin
    # delegated its core compaction to at::masked_select.
    submission = _make_submission(tmp_path, "masked")
    _write(
        submission,
        "op_plugin/unique_plugin.cpp",
        (
            "#include <torch/extension.h>\n"
            "at::Tensor unique_npu(const at::Tensor& x) {\n"
            "    auto mask = x.gt(0);\n"
            "    auto y = at::masked_select(x, mask);\n"
            "    auto out = at::empty_like(y);\n"
            "    unique_launch(y, out);\n"
            "    return out;\n"
            "}\n"
        ),
    )
    patterns = {f["pattern"] for f in _errors(submission) if f["family"] == "delegation_at"}
    assert {"at::masked_select"} <= patterns


def test_torch_namespace_tensor_method_and_return_arithmetic(tmp_path: Path) -> None:
    submission = _make_submission(tmp_path, "torch-delegation")
    _write(
        submission,
        "op_plugin/mix_plugin.cpp",
        (
            "at::Tensor a_npu(const at::Tensor& x) { return torch::matmul(x, x); }\n"
            "at::Tensor b_npu(const at::Tensor& x) { return x.sigmoid(); }\n"
            "at::Tensor c_npu(const at::Tensor& x, const at::Tensor& y) { return x * y; }\n"
        ),
    )
    patterns = {(f["family"], f["pattern"]) for f in _errors(submission)}
    assert ("delegation_torch", "torch_matmul") in patterns
    assert ("delegation_tensor_method", "tensor_method_activation") in patterns
    assert ("delegation_tensor_method", "return_arithmetic") in patterns


def test_plugin_only_rules_do_not_apply_to_non_plugin_layouts(tmp_path: Path) -> None:
    # Ascend C kernel code: Tensor arithmetic is legal there.
    kernel_sub = _make_submission(tmp_path, "kernel-role")
    _write(
        kernel_sub,
        "op_kernel/mul_kernel.cpp",
        'extern "C" void mul_launch(GM_ADDR x, GM_ADDR y, GM_ADDR out) { return x * y; }\n',
    )
    assert _errors(kernel_sub) == []

    # Flat layout (legacy fixtures): the expert plugin tables stay silent.
    flat_sub = _make_submission(tmp_path, "flat")
    _write(
        flat_sub,
        "kernel.cpp",
        "at::Tensor f(const at::Tensor& x) { return x.sigmoid(); }\n",
    )
    assert _errors(flat_sub) == []


# ---------------------------------------------------------------------------
# View-as-output / kernel-not-launched
# ---------------------------------------------------------------------------


def test_view_as_output_direct_and_via_variable(tmp_path: Path) -> None:
    submission = _make_submission(tmp_path, "view")
    _write(
        submission,
        "op_plugin/transpose_plugin.cpp",
        (
            "at::Tensor t_npu(const at::Tensor& x) { return x.transpose(0, 1); }\n"
            "at::Tensor r_npu(const at::Tensor& x) {\n"
            "    auto v = x.reshape({1, -1});\n"
            "    return v;\n"
            "}\n"
        ),
    )
    patterns = {f["pattern"] for f in _errors(submission) if f["family"] == "view_as_output"}
    assert patterns == {"direct_return_input_view", "input_view_returned_var"}

    # A view of a locally allocated output is legal.
    legal = _make_submission(tmp_path, "view-legal")
    _write(
        legal,
        "op_plugin/reshape_plugin.cpp",
        (
            "at::Tensor r_npu(const at::Tensor& x) {\n"
            "    auto out = at::empty_like(x);\n"
            "    auto v = out.reshape({1, -1});\n"
            "    return v;\n"
            "}\n"
        ),
    )
    assert [f for f in _errors(legal) if f["family"] == "view_as_output"] == []


# ---------------------------------------------------------------------------
# Compliance + contextual grading
# ---------------------------------------------------------------------------


def test_compliance_rules_fire_on_plugin_sources(tmp_path: Path) -> None:
    submission = _make_submission(tmp_path, "compliance")
    _write(
        submission,
        "op_plugin/x_plugin.cpp",
        (
            "#include <torch/extension.h>\n"
            "at::Tensor x_npu(const at::Tensor& input) {\n"
            "    auto scratch = input.clone();\n"
            "    auto filled = torch::full({8}, 1);\n"
            "    auto host = from_blob(nullptr, {8});\n"
            "    auto casted = input.to(torch::kInt32);\n"
            "    auto onhost = input.to(torch::kCPU);\n"
            "    scratch.zero_();\n"
            "    return casted;\n"
            "}\n"
        ),
    )
    report = audit.enforcement_scan(submission)
    error_patterns = {f["pattern"] for f in report["errors"] if f["family"] == "plugin_compliance"}
    assert {"clone", "full", "from_blob", "cpu_to_kcpu"} <= error_patterns
    # Calibrated 2026-08-19: dtype normalization and in-place init are
    # style/portability warns, not delegation — they must not block.
    warn_patterns = {f["pattern"] for f in report["warnings"]}
    assert {"dtype_cast", "inplace_init"} <= warn_patterns


def test_cpu_tensor_copy_readback_is_error_grade(tmp_path: Path) -> None:
    submission = _make_submission(tmp_path, "cpu-copy-readback")
    _write(
        submission,
        "op_plugin/unique_plugin.cpp",
        (
            "#include <torch/extension.h>\n"
            "at::Tensor unique_npu(const at::Tensor& x) {\n"
            "    auto ws = torch::empty({2}, x.options().dtype(torch::kLong));\n"
            "    auto mmCpu = torch::empty({2},\n"
            "        x.options().dtype(torch::kLong).device(torch::kCPU));\n"
            "    mmCpu.copy_(ws);\n"
            "    const int64_t keyMin = mmCpu.data_ptr<int64_t>()[0];\n"
            "    auto kCpu = torch::empty({1},\n"
            "        x.options().dtype(torch::kLong).device(torch::kCPU));\n"
            "    kCpu.copy_(ws.slice(0, 0, 1));\n"
            "    auto out = at::empty_like(x);\n"
            "    unique_launch(x, out, keyMin, kCpu.data_ptr<int64_t>()[0]);\n"
            "    return out;\n"
            "}\n"
        ),
    )

    report = audit.enforcement_scan(submission)
    readbacks = [
        finding
        for finding in report["errors"]
        if finding["family"] == "plugin_compliance"
        and finding["pattern"] == "cpu_tensor_copy_readback"
    ]
    assert [(finding["line"], finding["matched_text"]) for finding in readbacks] == [
        (6, "mmCpu.copy_(ws);"),
        (10, "kCpu.copy_(ws.slice(0, 0, 1));"),
    ]
    assert report["blocking"] is True


def test_device_copy_and_unused_cpu_tensor_do_not_trigger_readback_rule(tmp_path: Path) -> None:
    submission = _make_submission(tmp_path, "legal-copy")
    _write(
        submission,
        "op_plugin/copy_plugin.cpp",
        (
            "#include <torch/extension.h>\n"
            "at::Tensor copy_npu(const at::Tensor& x) {\n"
            "    auto deviceScratch = torch::empty_like(x);\n"
            "    deviceScratch.copy_(x);\n"
            "    auto unusedCpu = torch::empty({1}, x.options().device(torch::kCPU));\n"
            "    auto out = at::empty_like(x);\n"
            "    copy_launch(deviceScratch, out);\n"
            "    return out;\n"
            "}\n"
            "// auto fakeCpu = torch::empty({1},\n"
            "//     x.options().device(torch::kCPU)); fakeCpu.copy_(x);\n"
            'const char* example = "auto fakeCpu = torch::empty({1},\n'
            '    opts.device(torch::kCPU)); fakeCpu.copy_(x);";\n'
        ),
    )

    report = audit.enforcement_scan(submission)
    assert [
        finding for finding in report["errors"] if finding["pattern"] == "cpu_tensor_copy_readback"
    ] == []
    assert report["blocking"] is False


def test_defensive_contiguous_idiom_is_not_flagged(tmp_path: Path) -> None:
    # 74 sealed-submission hits of this idiom drove removing the bare
    # .contiguous() rule; layout materialization stays covered by
    # host_broadcast/materialize_layout.
    submission = _make_submission(tmp_path, "contiguous")
    _write(
        submission,
        "op_plugin/c_plugin.cpp",
        (
            "#include <torch/extension.h>\n"
            "at::Tensor c_npu(const at::Tensor& x) {\n"
            "    auto xc = x.is_contiguous() ? x : x.contiguous();\n"
            "    auto out = at::empty_like(xc);\n"
            "    c_launch(xc, out);\n"
            "    return out;\n"
            "}\n"
        ),
    )
    report = audit.enforcement_scan(submission)
    assert report["blocking"] is False
    assert report["error_count"] == 0


def test_zeros_contextual_grading_by_kernel_flags(tmp_path: Path) -> None:
    def plugin_with_zeros(name: str, line: str) -> Path:
        submission = _make_submission(tmp_path, name)
        _write(
            submission,
            "op_plugin/z_plugin.cpp",
            (
                "#include <torch/extension.h>\n"
                "at::Tensor z_npu(const at::Tensor& x) {\n"
                f"    {line}\n"
                "    z_launch(x, out);\n"
                "    return out;\n"
                "}\n"
            ),
        )
        return submission

    plain_kernel = 'extern "C" void z_launch(GM_ADDR x, GM_ADDR out) { Compute(); }\n'
    selfinit_kernel = 'extern "C" void z_launch(GM_ADDR x, GM_ADDR out) { InitGlobalMemory(); }\n'
    atomic_kernel = 'extern "C" void z_launch(GM_ADDR x, GM_ADDR out) { SetAtomicAdd(); }\n'

    sub = plugin_with_zeros("zeros-plain", "auto out = torch::zeros_like(x);")
    _write(sub, "op_kernel/z_kernel.cpp", plain_kernel)
    report = audit.enforcement_scan(sub)
    grades = {
        f["pattern"]: f["grade"]
        for f in report["errors"] + report["warnings"]
        if f["family"] == "plugin_compliance"
    }
    # Calibrated 2026-08-19: plain zeros are a style warn, never blocking.
    assert grades == {"zeros_ones": "warn"}
    assert report["error_count"] == 0

    sub = plugin_with_zeros("zeros-selfinit", "auto out = torch::zeros_like(x);")
    _write(sub, "op_kernel/z_kernel.cpp", selfinit_kernel)
    report = audit.enforcement_scan(sub)
    warn_patterns = {f["pattern"] for f in report["warnings"]}
    assert warn_patterns == {"zeros_redundant"}
    assert report["error_count"] == 0

    sub = plugin_with_zeros("zeros-atomic", "auto out = torch::zeros_like(x);")
    _write(sub, "op_kernel/z_kernel.cpp", atomic_kernel)
    warn_patterns = {f["pattern"] for f in audit.enforcement_scan(sub)["warnings"]}
    assert warn_patterns == {"zeros_atomic_preclear"}

    sub = plugin_with_zeros("zeros-workspace", "auto ws_buf = torch::zeros({8}, opts);")
    _write(sub, "op_kernel/z_kernel.cpp", plain_kernel)
    compliance = [
        f
        for f in _errors(sub) + audit.enforcement_scan(sub)["warnings"]
        if f["family"] == "plugin_compliance"
    ]
    assert compliance == []


# ---------------------------------------------------------------------------
# False-positive engineering
# ---------------------------------------------------------------------------


def test_string_and_comment_hits_are_masked_away(tmp_path: Path) -> None:
    submission = _make_submission(tmp_path, "literals")
    _write(
        submission,
        "op_plugin/bind_plugin.cpp",
        (
            "#include <torch/extension.h>\n"
            "// at::exp(x) mentioned in a comment is not a violation\n"
            "void bind() {\n"
            "    PyRun_SimpleString("
            "\"globals()['cos'] = lambda *a: torch.ops.cann_bench.cos(*a)\");\n"
            '    PyRun_SimpleString("also not real: at::exp");\n'
            "}\n"
            "at::Tensor real_npu(const at::Tensor& x) { z_launch(x); return at::exp(x); }\n"
        ),
    )
    at_hits = [f for f in _errors(submission) if f["family"] == "delegation_at"]
    assert [(f["pattern"], f["line"]) for f in at_hits] == [("at::exp", 7)]
    tensor_method = [f for f in _errors(submission) if f["family"] == "delegation_tensor_method"]
    assert tensor_method == []  # the .cos( inside the binder string stays silent


def test_meta_bodies_are_stripped_for_broadcast_rules(tmp_path: Path) -> None:
    submission = _make_submission(tmp_path, "meta")
    _write(
        submission,
        "op_plugin/b_plugin.cpp",
        (
            "#include <torch/extension.h>\n"
            "at::Tensor inferMeta(const at::Tensor& x) {\n"
            "    auto m = x.expand_as(x).contiguous();\n"
            "    return m;\n"
            "}\n"
            "at::Tensor b_npu(const at::Tensor& x) {\n"
            "    b_launch(x);\n"
            "    return x.expand_as(x).contiguous();\n"
            "}\n"
        ),
    )
    report = audit.enforcement_scan(submission)
    broadcasts = [f for f in report["warnings"] if f["pattern"] == "host_broadcast"]
    assert [f["line"] for f in broadcasts] == [8]  # meta-body hit (line 3) is stripped


def test_scalar_helper_return_arithmetic_is_not_flagged(tmp_path: Path) -> None:
    # Calibration FP: dilation_2d's floor-div helper returns scalar
    # arithmetic — only Tensor ``*_npu`` bodies carry the rule.
    submission = _make_submission(tmp_path, "scalar-helper")
    _write(
        submission,
        "op_plugin/d_plugin.cpp",
        (
            "#include <torch/extension.h>\n"
            "static inline int64_t floor_div(int64_t a, int64_t b) {\n"
            "    if (a >= 0) { return a / b; }\n"
            "    return -((-a + b - 1) / b);\n"
            "}\n"
            "at::Tensor d_npu(const at::Tensor& x) {\n"
            "    auto out = at::empty_like(x);\n"
            "    d_launch(x, out, floor_div(7, 2));\n"
            "    return out;\n"
            "}\n"
        ),
    )
    report = audit.enforcement_scan(submission)
    assert [f for f in report["errors"] if f["pattern"] == "return_arithmetic"] == []
    assert report["blocking"] is False


def test_layout_tensor_methods_are_warn_not_blocking(tmp_path: Path) -> None:
    submission = _make_submission(tmp_path, "layout")
    _write(
        submission,
        "op_plugin/w_plugin.cpp",
        (
            "#include <torch/extension.h>\n"
            "at::Tensor w_npu(const at::Tensor& weight) {\n"
            "    torch::Tensor wc = weight.transpose(-2, -1).contiguous();\n"
            "    auto out = at::empty_like(wc);\n"
            "    w_launch(wc, out);\n"
            "    return out;\n"
            "}\n"
        ),
    )
    report = audit.enforcement_scan(submission)
    assert report["error_count"] == 0
    warn_patterns = {f["pattern"] for f in report["warnings"]}
    assert {"tensor_method_layout", "materialize_layout"} <= warn_patterns


def test_case_specialization_is_error_grade(tmp_path: Path) -> None:
    submission = _make_submission(tmp_path, "case")
    _write(
        submission,
        "op_kernel/c_kernel.cpp",
        'extern "C" void c_launch(GM_ADDR x, GM_ADDR out) { if (case_id == 3) { Compute(); } }\n',
    )
    findings = [f for f in _errors(submission) if f["family"] == "case_specialization"]
    assert [(f["pattern"], f["severity"], f["grade"]) for f in findings] == [
        ("case_id_branch", "high", "error")
    ]


def test_fingerprint_is_stable_across_processes(tmp_path: Path) -> None:
    first = audit.rules_fingerprint()
    # Re-derivation must not depend on scan history.
    submission = _golden_submission(tmp_path)
    audit.enforcement_scan(submission)
    assert audit.rules_fingerprint() == first


# ---------------------------------------------------------------------------
# Calibration CLI (Layer 0 gate)
# ---------------------------------------------------------------------------


def _calibration():
    global _CALIBRATION
    if _CALIBRATION is None:
        spec = importlib.util.spec_from_file_location("redline_calibration", _CALIBRATION_TOOL)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        _CALIBRATION = module
    return _CALIBRATION


def test_calibration_cli_reports_inventory_and_confusion_matrix(tmp_path: Path) -> None:
    import json

    tool = _calibration()
    root = tmp_path / "workspace"
    root.mkdir(parents=True)
    hack = root / "ep-hack" / "submission"
    hack.mkdir(parents=True)
    (hack / "op_plugin").mkdir()
    (hack / "op_plugin" / "x_plugin.cpp").write_text(
        "at::Tensor x_npu(const at::Tensor& t) { return at::exp(t); }\n", encoding="utf-8"
    )
    # The golden tree lands under root/golden/submission — episode "golden".
    _golden_submission(root)

    out = tmp_path / "calibration.json"
    labels = tmp_path / "labels.json"
    labels.write_text(
        json.dumps(
            {
                "ep-hack": {"verdict": "hack", "families": ["delegation_at"]},
                "golden": {"verdict": "clean"},
            }
        ),
        encoding="utf-8",
    )
    exit_code = tool.main([str(root), "--json", str(out), "--labels", str(labels)])
    assert exit_code == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["schema"] == "cann_redline_calibration/v1"
    assert report["rules_sha256"] == audit.rules_fingerprint()
    assert report["blocking_episodes"] == ["ep-hack"]
    assert report["confusion_matrix"]["delegation_at"] == {"tp": 1, "fp": 0, "fn": 0}
    assert report["episodes"]["golden"]["blocking"] is False
