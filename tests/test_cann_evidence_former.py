"""CANN evidence capsule former: content, determinism, leakage guard, wiring."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from conftest import (
    DictTextSource,
    DictVectorSource,
    fake_hash,
    make_context,
)
from memrl.contracts.memory import (
    MemoryCommand,
    MemoryReflectionResult,
    MemoryView,
    PipelineContext,
)
from memrl.contracts.runtime import RuntimeEvent, RuntimeEventKind
from memrl.domain.base import canonical_json
from memrl.domain.memory import MemoryProvenance
from memrl.domain.outcome import (
    CaseResult,
    FailureClass,
    OutcomeObservation,
    OutcomeRef,
    TaskStatus,
)
from memrl.engine.materialize import materialize_commands
from memrl.experiment.config import ResolvedArm
from memrl.experiment.errors import ExperimentError
from memrl.experiment.runner import abc_profile_factory
from memrl.memory.errors import FormingError
from memrl.memory.formers import (
    CANNEvidenceCapsuleFormer,
    EpisodeCapsuleFormer,
)
from memrl.memory.index import ExactIndexConfig
from memrl.memory.injector import FixedTemplateInjector
from memrl.memory.profiles import memrl_value_profile, similarity_memory_profile
from memrl.memory.recall import SimilarityRecallPolicy
from memrl.memory.selection import SimilarityTopKSelectionPolicy
from memrl.storage.artifact_store import FilesystemArtifactStore
from memrl.storage.sqlite_store import SQLiteEventStore
from memrl.testing.embeddings import HashEmbedder

QUERY = (
    "Implement the CANN Bench `sigmoid` operator in the fresh workspace.\n"
    "You may use only the declared neutral tools."
)
DESCRIPTOR = (
    "CANN Bench operator: sigmoid\n"
    "Signature: sigmoid(Tensor x) -> Tensor y\n"
    "Semantics: y = 1 / (1 + exp(-x))"
)
WRITE_OK = canonical_json(
    {"path": "submission/kernels/sigmoid.cpp", "bytes": 128, "sha256": fake_hash("file-1")}
)
WRITE_OK_2 = canonical_json(
    {"path": "submission/build.sh", "bytes": 42, "sha256": fake_hash("file-2")}
)
BUILD_FAIL = (
    "build exit_code=1 timed_out=False\n"
    "/data/private/ws/submission/sigmoid.cpp:42:7: error: use of undeclared"
    " identifier 'ACL_OK' 123\n"
    "sigmoid.cpp:43:1: error: expected ';' after expression 7\n"
)
BUILD_FAIL_NORMALIZED_EQUIVALENT = (
    "build exit_code=1 timed_out=False\n"
    "/home/other/ws/submission/sigmoid.cpp:9:3: error: use of undeclared identifier 'ACL_OK' 456\n"
    "sigmoid.cpp:88:2: error: expected ';' after expression 99\n"
)
BUILD_OK = "build exit_code=0 timed_out=False\nbuild succeeded\n"


def _request(
    call_id: str, tool_name: str, arguments: dict[str, object] | None = None
) -> RuntimeEvent:
    return RuntimeEvent(
        kind=RuntimeEventKind.TOOL_REQUEST,
        payload={
            "call_id": call_id,
            "tool_name": tool_name,
            "arguments": arguments if arguments is not None else {},
        },
    )


def _result(call_id: str, output_text: str, *, is_error: bool = False) -> RuntimeEvent:
    return RuntimeEvent(
        kind=RuntimeEventKind.TOOL_RESULT,
        payload={"call_id": call_id, "output_text": output_text, "is_error": is_error},
    )


def _trajectory() -> list[RuntimeEvent]:
    return [
        RuntimeEvent(
            kind=RuntimeEventKind.MESSAGE,
            payload={"message": {"role": "user", "content": QUERY, "tool_call_id": None}},
        ),
        _request("ep-1:tool:1", "write_text_file"),
        _result("ep-1:tool:1", WRITE_OK),
        _request("ep-1:tool:2", "run_build"),
        _result("ep-1:tool:2", BUILD_FAIL),
        _request("ep-1:tool:3", "write_text_file"),
        _result("ep-1:tool:3", WRITE_OK_2),
        _request("ep-1:tool:4", "run_build"),
        _result("ep-1:tool:4", BUILD_OK),
    ]


def _outcome(
    *,
    failure_class: FailureClass = FailureClass.EFFECTIVE_FAILURE,
    task_status: TaskStatus = TaskStatus.FAIL,
    failure_evidence: str | None = "CANN evaluator: 1/2 cases passed",
    raw_artifact_hashes: list[str] | None = None,
    case_metrics: dict[str, float] | None = None,
) -> OutcomeObservation:
    return OutcomeObservation(
        outcome_ref=OutcomeRef(fake_hash("outcome:ep-1")),
        episode_id="ep-1",
        task_status=task_status,
        failure_class=failure_class,
        per_case_results=[
            CaseResult(
                case_id="case-b",
                status=TaskStatus.FAIL,
                metrics=case_metrics if case_metrics is not None else {"mare": 0.5},
                raw_artifact_hash=fake_hash("case-b"),
            ),
            CaseResult(
                case_id="case-a",
                status=TaskStatus.PASS,
                metrics={"mere": 0.001, "mare": 0.002, "max_abs_error": 0.01},
                raw_artifact_hash=fake_hash("case-a"),
            ),
        ],
        task_metrics={"total_cases": 2.0, "passed_cases": 1.0, "case_pass_rate": 0.5},
        raw_artifact_hashes=(
            raw_artifact_hashes
            if raw_artifact_hashes is not None
            else [fake_hash("raw-b"), fake_hash("raw-a")]
        ),
        failure_evidence=failure_evidence,
    )


def _context(**kwargs: object) -> PipelineContext:
    kwargs.setdefault("query_text", DESCRIPTOR)
    return make_context(**kwargs)  # type: ignore[arg-type]


def _payload(draft_payload_text: str) -> dict[str, object]:
    return json.loads(draft_payload_text)


def _reflection_result(*, assessment: str = "success") -> MemoryReflectionResult:
    return MemoryReflectionResult(
        final_text=canonical_json(
            {
                "outcome_assessment": assessment,
                "summary": "The edit sequence produced a useful verifier-grounded result.",
                "what_worked": ["The final build and observed passing cases are reusable."],
                "what_failed": ["Some earlier edits failed to match the API signature."],
                "root_causes": ["The initial API argument shape was likely incorrect."],
                "error_fix_lessons": [
                    "A signature error was followed by a focused edit and a successful build."
                ],
                "reusable_strategy": ["Use compiler feedback to make one focused API edit."],
                "avoid": ["Avoid repeating the observed no matching function API call."],
                "next_attempt": ["Start from the final compiled structure and recheck edge cases."],
            }
        ),
        runtime_plugin_id="pi-sdk-openai-compatible-runtime",
        runtime_plugin_version="0.1.0",
        assembled_request_artifact=fake_hash("reflection-assembled"),
        raw_request_artifacts=[fake_hash("reflection-request")],
        raw_response_artifacts=[fake_hash("reflection-response")],
        result_artifact=fake_hash("reflection-result"),
    )


def test_payload_content_schema_and_evidence_refs() -> None:
    draft = CANNEvidenceCapsuleFormer().form(_trajectory(), _outcome(), _context())[0]
    assert draft.kind == "episode"
    assert draft.namespace == "run-1"
    payload = _payload(draft.payload_text)
    # Canonical form: re-serializing the parsed payload is byte-identical.
    assert draft.payload_text == canonical_json(payload)
    assert payload["schema"] == "cann_evidence_capsule/v2"
    assert payload["task_descriptor"] == DESCRIPTOR
    assert payload["episode_id"] == "ep-1"
    assert payload["instance"] == "sigmoid"  # derived from the CANN prompt
    assert payload["task_status"] == "fail"
    assert payload["failure_class"] == "effective_failure"
    assert payload["task_metrics"] == {
        "total_cases": 2.0,
        "passed_cases": 1.0,
        "case_pass_rate": 0.5,
    }
    assert payload["failure_evidence"] == "CANN evaluator: 1/2 cases passed"
    assert payload["case_count"] == 2
    assert payload["per_case_truncated"] is False
    per_case = payload["per_case"]
    assert [c["case_id"] for c in per_case] == ["case-a", "case-b"]  # sorted
    assert per_case[0]["metrics"] == {"mere": 0.001, "mare": 0.002, "max_abs_error": 0.01}
    assert per_case[0]["status"] == "pass"
    # Evidence refs: every raw artifact hash, sorted, referenced (never inlined).
    assert payload["evidence_refs"] == sorted([fake_hash("raw-a"), fake_hash("raw-b")])
    build = payload["build"]
    assert build["attempts"] == 2
    assert build["successful_exit_code"] == 0
    assert isinstance(build["error_signature"], str)
    assert build["error_signature"].startswith("sha256:")
    files = payload["files_written"]
    assert files == [
        {"path": "submission/build.sh", "bytes": 42, "sha256": fake_hash("file-2")},
        {
            "path": "submission/kernels/sigmoid.cpp",
            "bytes": 128,
            "sha256": fake_hash("file-1"),
        },
    ]
    assert payload["file_write_events"] == 2


def test_payload_prefers_canonical_prefixed_instance_metadata() -> None:
    context = _context(metadata={"instance_id": "l1__sigmoid"})

    draft = CANNEvidenceCapsuleFormer().form(_trajectory(), _outcome(), context)[0]

    payload = _payload(draft.payload_text)
    assert payload["instance"] == "l1__sigmoid"
    assert payload["operator"] == "l1__sigmoid"


def test_no_operator_failure_renders_semantic_zero_of_frozen_denominator() -> None:
    outcome = _outcome().model_copy(
        update={
            "per_case_results": [],
            "task_metrics": {
                "total_cases": 20.0,
                "passed_cases": 0.0,
                "failed_cases": 20.0,
                "case_pass_rate": 0.0,
                "evaluator_reported_total_cases": 0.0,
                "case_execution_observed": 0.0,
                "target_operator_exposed": 0.0,
            },
            "failure_evidence": (
                "CANN evaluator: target operator 'sigmoid' was not exposed; "
                "0/20 public cases considered failed without case execution"
            ),
        }
    )

    draft = CANNEvidenceCapsuleFormer().form(_trajectory(), outcome, _context())[0]
    payload = _payload(draft.payload_text)

    assert payload["case_count"] == 0
    assert payload["per_case"] == []
    assert payload["verifier"]["cases_passed"] == 0
    assert payload["verifier"]["cases_total"] == 20
    assert payload["verifier"]["case_execution_observed"] is False
    assert "cases_passed=0/20" in draft.renderable_text
    assert "without case execution" in draft.renderable_text


def test_capsule_preserves_code_apis_modifications_fixes_and_lessons() -> None:
    first_code = """\
#include \"kernel_operator.h\"
class SigmoidKernel {
public:
  __aicore__ inline void Compute() {
    AscendC::Exp(dst, src, count);
    AscendC::DataCopy(out, dst, count);
  }
};
"""
    repaired_code = """\
#include \"kernel_operator.h\"
class SigmoidKernel {
public:
  __aicore__ inline void Compute() {
    AscendC::Exp(dst, src, count);
    AscendC::Adds(dst, dst, 1.0f, count);
    AscendC::Reciprocal(dst, dst, count);
    AscendC::DataCopy(out, dst, count);
  }
};
"""
    first_sha = __import__("hashlib").sha256(first_code.encode()).hexdigest()
    repaired_sha = __import__("hashlib").sha256(repaired_code.encode()).hexdigest()
    trajectory = [
        _request(
            "w1",
            "write_text_file",
            {"path": "submission/kernels/sigmoid.cpp", "content": first_code},
        ),
        _result(
            "w1",
            canonical_json(
                {
                    "path": "submission/kernels/sigmoid.cpp",
                    "bytes": len(first_code.encode()),
                    "sha256": first_sha,
                }
            ),
        ),
        _request("b1", "run_build"),
        _result(
            "b1",
            "build exit_code=1 timed_out=False\n"
            "sigmoid.cpp:7:5: error: no matching function for call to 'Adds'\n",
        ),
        _request(
            "w2",
            "write_text_file",
            {"path": "submission/kernels/sigmoid.cpp", "content": repaired_code},
        ),
        _result(
            "w2",
            canonical_json(
                {
                    "path": "submission/kernels/sigmoid.cpp",
                    "bytes": len(repaired_code.encode()),
                    "sha256": repaired_sha,
                }
            ),
        ),
        _request("b2", "run_build"),
        _result("b2", BUILD_OK),
    ]
    outcome = _outcome(
        failure_class=FailureClass.SUCCESS,
        task_status=TaskStatus.PASS,
        failure_evidence=None,
    )

    draft = CANNEvidenceCapsuleFormer().form_reflected(
        trajectory, outcome, _context(), _reflection_result()
    )[0]
    payload = _payload(draft.payload_text)

    final_files = payload["code"]["final_files"]
    assert final_files == [
        {
            "path": "submission/kernels/sigmoid.cpp",
            "language": "cpp",
            "content": repaired_code,
            "content_truncated": False,
            "bytes": len(repaired_code.encode()),
            "sha256": repaired_sha,
        }
    ]
    assert payload["cann_apis"] == [
        "AscendC::Adds",
        "AscendC::DataCopy",
        "AscendC::Exp",
        "AscendC::Reciprocal",
    ]
    modifications = payload["modifications"]
    assert [item["change_type"] for item in modifications] == ["create", "update"]
    assert modifications[1]["added_lines"] == 2
    assert "AscendC::Reciprocal" in modifications[1]["diff"]

    compiler_errors = payload["compiler_errors"]
    assert compiler_errors[0]["build_attempt"] == 1
    assert "no matching function" in compiler_errors[0]["errors"][0]
    links = payload["error_fix_links"]
    assert links[0]["failed_build_attempt"] == 1
    assert links[0]["fix_write_sequences"] == [2]
    assert links[0]["next_build_attempt"] == 2
    assert links[0]["next_build_succeeded"] is True
    assert links[0]["association"] == "temporal_not_causal"

    verifier = payload["verifier"]
    assert verifier["task_status"] == "pass"
    assert verifier["cases_passed"] == 1
    assert verifier["cases_total"] == 2
    assert payload["successful_experience"]["verified"] is True
    assert payload["successful_experience"]["source"] == "llm_reflection"
    assert payload["reflection"]["status"] == "complete"
    assert payload["reflection"]["what_failed"]
    assert any("no matching function" in item for item in payload["avoid"])

    # Substantive experience reaches the agent-visible view but does not alter
    # the Task-owned embedding projection.
    assert "accepted_code_diff:" in draft.renderable_text
    assert "+    AscendC::Reciprocal(dst, dst, count);" in draft.renderable_text
    assert "error_to_fix_history" in draft.payload_text
    assert "error_to_fix_history" not in draft.renderable_text
    assert "successful_experience" not in draft.renderable_text
    assert draft.searchable_text == DESCRIPTOR
    assert "AscendC::Reciprocal" in draft.payload_text
    assert "no_matching_function" in draft.payload_text


def test_agent_visible_memory_keeps_concrete_candidate_and_case_evidence() -> None:
    baseline = "void kernel() { old_path(); }\n"
    failed_code = "void kernel() { vector_path(); }\n"
    accepted_code = "void kernel() { vector_path(); tail_fix(); }\n"
    failed_sha = fake_hash("candidate-failed")
    accepted_sha = fake_hash("candidate-accepted")

    def write_events(call_id: str, content: str) -> list[RuntimeEvent]:
        content_sha = __import__("hashlib").sha256(content.encode()).hexdigest()
        return [
            _request(
                call_id,
                "write_text_file",
                {"path": "submission/kernel.cpp", "content": content},
            ),
            _result(
                call_id,
                canonical_json(
                    {
                        "path": "submission/kernel.cpp",
                        "bytes": len(content.encode()),
                        "sha256": content_sha,
                    }
                ),
            ),
        ]

    failed_correctness = canonical_json(
        {
            "mode": "correctness",
            "submission_sha256": failed_sha,
            "total_cases": 2,
            "passed_cases": 1,
            "failed_cases": 1,
            "all_passed": False,
            "performance_observed": False,
            "cases": [
                {"case_id": "case-a", "status": "success", "accuracy": {"mere": 0.0}},
                {
                    "case_id": "case-b",
                    "status": "failed",
                    "accuracy": {
                        "mere": 0.015215,
                        "mare": 0.908387,
                        "threshold": 0.000122,
                    },
                    "error": (
                        "<trusted-root>/private/<evaluator-reference> "
                        "accuracy mismatch: MERE=0.015215"
                    ),
                },
            ],
        }
    )
    passing_correctness = canonical_json(
        {
            "mode": "correctness",
            "submission_sha256": accepted_sha,
            "total_cases": 2,
            "passed_cases": 2,
            "failed_cases": 0,
            "all_passed": True,
            "performance_observed": False,
            "cases": [
                {"case_id": "case-a", "status": "success", "accuracy": {"mere": 0.0}},
                {"case_id": "case-b", "status": "success", "accuracy": {"mere": 0.0}},
            ],
        }
    )
    performance = canonical_json(
        {
            "mode": "performance",
            "submission_sha256": accepted_sha,
            "total_cases": 2,
            "passed_cases": 2,
            "failed_cases": 0,
            "all_passed": True,
            "performance_observed": True,
            "official_score": 93.0,
            "avg_speedup": 1.5,
            "cases": [],
        }
    )
    submitted = canonical_json(
        {
            "submitted": True,
            "submission_sha256": accepted_sha,
            "correctness_passed": True,
            "performance_measured": True,
            "next": "return a final response without further tool calls",
        }
    )
    trajectory = [
        _request("read-1", "read_text_file", {"path": "submission/kernel.cpp"}),
        _result("read-1", baseline),
        *write_events("write-1", failed_code),
        _request("build-1", "run_build"),
        _result("build-1", BUILD_OK),
        _request("correctness-1", "run_correctness"),
        _result("correctness-1", failed_correctness),
        *write_events("write-2", accepted_code),
        _request("build-2", "run_build"),
        _result("build-2", BUILD_OK),
        _request("correctness-2", "run_correctness"),
        _result("correctness-2", passing_correctness),
        _request("performance-1", "run_performance"),
        _result("performance-1", performance),
        _request("submit-1", "submit"),
        _result("submit-1", submitted),
    ]
    outcome = OutcomeObservation(
        outcome_ref=OutcomeRef(fake_hash("outcome:memory-contract")),
        episode_id="ep-1",
        task_status=TaskStatus.PASS,
        failure_class=FailureClass.SUCCESS,
        per_case_results=[
            CaseResult(case_id="case-a", status=TaskStatus.PASS),
            CaseResult(case_id="case-b", status=TaskStatus.PASS),
        ],
        task_metrics={
            "total_cases": 2.0,
            "passed_cases": 2.0,
            "avg_speedup": 1.5,
            "operator_score": 93.0,
        },
    )

    draft = CANNEvidenceCapsuleFormer().form_reflected(
        trajectory, outcome, _context(), _reflection_result()
    )[0]
    payload = _payload(draft.payload_text)
    memory = payload["memory"]

    best = memory["evidence"]["best_candidate"]
    assert best["candidate"] == "candidate_2"
    assert best["selection_basis"] == "best_observed_performance"
    assert best["final_candidate"] == "candidate_2"
    assert best["final_selection_reason"] == "active_submit"
    assert best["selected_for_final_evaluation"] is True
    assert memory["evidence"]["best_candidate"]["official_score"] == 93.0
    assert memory["evidence"]["failed_cases"] == [
        {
            "candidate": "candidate_1",
            "case_id": "case-b",
            "diagnostics": {
                "accuracy_threshold": 0.000122,
                "error_message": (
                    "<trusted-root>/private/<evaluator-reference> accuracy mismatch: MERE=0.015215"
                ),
                "failure_type": "accuracy_mismatch",
            },
            "metrics": {"mare": 0.908387, "mere": 0.015215},
            "resolved_by": "candidate_2",
        }
    ]
    accepted_diff = memory["evidence"]["accepted_code_diff"]
    assert accepted_diff["candidate"] == "candidate_2"
    assert "-void kernel() { old_path(); }" in accepted_diff["files"][0]["diff"]
    assert "+void kernel() { vector_path(); tail_fix(); }" in accepted_diff["files"][0]["diff"]
    assert memory["evidence"]["error_to_fix_history"][0]["next_result"]["passed_cases"] == 2
    assert "error_to_fix_history" not in draft.renderable_text
    assert memory["reflection"]["summary"]
    assert memory["reflection"]["applicability"] == ["operator:sigmoid"]
    assert memory["reflection"]["what_worked"]
    assert memory["reflection"]["next_attempt"]

    assert "accepted_code_diff:" in draft.renderable_text
    assert "failed_cases:" in draft.renderable_text
    assert "accuracy mismatch: MERE=0.015215" in draft.renderable_text
    assert "[redacted:leakage-guard]" not in draft.renderable_text
    assert "best_candidate:" in draft.renderable_text
    assert "actual_agent_written_code" not in draft.renderable_text
    assert "successful_experience:" not in draft.renderable_text
    assert "files_written" not in draft.renderable_text
    assert draft.searchable_text == DESCRIPTOR
    ordered_sections = (
        "\nreflection:",
        "\n  best_candidate:\n",
        "\n  accepted_code_diff:\n",
        "\n  final_evaluation:\n",
        "\n  failed_cases:\n",
        "\n  candidate_history:\n",
        "\n  build_history:\n",
    )
    positions = [draft.renderable_text.index(section) for section in ordered_sections]
    assert positions == sorted(positions)


def test_observed_best_is_not_mislabeled_as_final_without_submit_or_restore() -> None:
    baseline = "void kernel() { baseline(); }\n"
    best_code = "void kernel() { fast_path(); }\n"
    final_code = "void kernel() { slower_path(); }\n"
    best_sha = fake_hash("best-observed")
    final_sha = fake_hash("final-workspace")
    trajectory = [
        _request("r0", "read_text_file", {"path": "submission/kernels/sigmoid.cpp"}),
        _result("r0", baseline),
        _request(
            "w1",
            "write_text_file",
            {"path": "submission/kernels/sigmoid.cpp", "content": best_code},
        ),
        _result(
            "w1",
            canonical_json(
                {
                    "path": "submission/kernels/sigmoid.cpp",
                    "bytes": len(best_code.encode()),
                    "sha256": hashlib.sha256(best_code.encode()).hexdigest(),
                }
            ),
        ),
        _request("p1", "run_performance"),
        _result(
            "p1",
            canonical_json(
                {
                    "mode": "performance",
                    "submission_sha256": best_sha,
                    "passed_cases": 20,
                    "total_cases": 20,
                    "all_passed": True,
                    "infrastructure_error": False,
                    "official_score": 100.0,
                    "avg_speedup": 2.0,
                    "cases": [],
                }
            ),
        ),
        _request(
            "w2",
            "write_text_file",
            {"path": "submission/kernels/sigmoid.cpp", "content": final_code},
        ),
        _result(
            "w2",
            canonical_json(
                {
                    "path": "submission/kernels/sigmoid.cpp",
                    "bytes": len(final_code.encode()),
                    "sha256": hashlib.sha256(final_code.encode()).hexdigest(),
                }
            ),
        ),
        _request("p2", "run_performance"),
        _result(
            "p2",
            canonical_json(
                {
                    "mode": "performance",
                    "submission_sha256": final_sha,
                    "passed_cases": 20,
                    "total_cases": 20,
                    "all_passed": True,
                    "infrastructure_error": False,
                    "official_score": 90.0,
                    "avg_speedup": 1.5,
                    "cases": [],
                }
            ),
        ),
    ]

    draft = CANNEvidenceCapsuleFormer().form(trajectory, _outcome(), _context())[0]
    evidence = _payload(draft.payload_text)["memory"]["evidence"]

    assert evidence["best_candidate"]["candidate"] == "candidate_1"
    assert evidence["best_candidate"]["final_candidate"] == "final_workspace"
    assert evidence["best_candidate"]["selected_for_final_evaluation"] is None
    assert "+void kernel() { slower_path(); }" in evidence["accepted_code_diff"]["files"][0]["diff"]


def test_accepted_diff_omits_unchanged_files_without_mislabeling_them() -> None:
    unchanged = "void unchanged() {}\n"
    created = "void created_file() { useful_kernel_code(); }\n"

    def write_events(call_id: str, path: str, content: str) -> list[RuntimeEvent]:
        return [
            _request(call_id, "write_text_file", {"path": path, "content": content}),
            _result(
                call_id,
                canonical_json(
                    {
                        "path": path,
                        "bytes": len(content.encode()),
                        "sha256": hashlib.sha256(content.encode()).hexdigest(),
                    }
                ),
            ),
        ]

    trajectory = [
        _request("read-1", "read_text_file", {"path": "submission/unchanged.cpp"}),
        _result("read-1", unchanged),
        *write_events("write-1", "submission/unchanged.cpp", unchanged),
        *write_events("write-2", "submission/unread.cpp", created),
    ]

    draft = CANNEvidenceCapsuleFormer().form(trajectory, _outcome(), _context())[0]
    accepted = _payload(draft.payload_text)["memory"]["evidence"]["accepted_code_diff"]

    assert [item["path"] for item in accepted["files"]] == ["submission/unread.cpp"]
    assert "created_file" in draft.renderable_text
    assert "diff unavailable" not in draft.renderable_text
    assert "submission/unchanged.cpp" not in draft.renderable_text


def test_reflection_tolerates_omitted_semantic_list_fields() -> None:
    complete = json.loads(_reflection_result().final_text)
    complete.pop("what_worked")
    complete.pop("what_failed")
    partial = _reflection_result().model_copy(update={"final_text": canonical_json(complete)})

    draft = CANNEvidenceCapsuleFormer().form_reflected(
        _trajectory(),
        _outcome(failure_class=FailureClass.SUCCESS, task_status=TaskStatus.PASS),
        _context(),
        partial,
    )[0]
    payload = _payload(draft.payload_text)

    assert payload["reflection"]["what_worked"] == []
    assert payload["reflection"]["what_failed"] == []
    assert payload["reflection"]["root_causes"]
    assert payload["successful_experience"]["what_worked"] == []


def test_plain_text_reflection_with_natural_escaping_is_system_serialized() -> None:
    reflection = _reflection_result().model_copy(
        update={
            "final_text": """\
Summary
The source's final revision passed; preserve queue\\ownership as ordinary content.

What Worked
- The final build passed all observed verifier cases.

What Failed
- Earlier queue ownership changes caused a device timeout.

Root Causes
- Inference: a LocalTensor handle crossed its owning queue boundary.

Error/Fix Lessons
- timeout -> restore queue-owned output tensor -> 20/20 -> keep ownership paired.

Reusable Strategy
- Change one buffer operation at a time and rerun correctness.

Avoid
- Do not assign a TBuf tensor handle to a TQue allocation.

Next Attempt
1. Preserve the verified baseline before optimizing tiling.
"""
        }
    )

    draft = CANNEvidenceCapsuleFormer().form_reflected(
        _trajectory(),
        _outcome(failure_class=FailureClass.SUCCESS, task_status=TaskStatus.PASS),
        _context(),
        reflection,
    )[0]
    payload = _payload(draft.payload_text)

    normalized = payload["reflection"]
    assert normalized["outcome_assessment"] == "success"
    assert normalized["summary"].startswith("The source's final revision passed")
    assert normalized["what_worked"] == ["The final build passed all observed verifier cases."]
    assert normalized["avoid"] == ["Do not assign a TBuf tensor handle to a TQue allocation."]
    assert json.loads(draft.payload_text) == payload


def test_reflection_prompt_requests_plain_sections_not_model_authored_json() -> None:
    prompt = CANNEvidenceCapsuleFormer().reflection_prompt(
        _trajectory(),
        _outcome(failure_class=FailureClass.SUCCESS, task_status=TaskStatus.PASS),
        _context(),
    )

    assert "do not output json" in prompt.system_prompt.lower()
    assert "Return plain text under these headings" in prompt.user_prompt
    assert "Error/Fix Lessons" in prompt.user_prompt
    assert "Return exactly one JSON object" not in prompt.system_prompt
    assert '"outcome_assessment"' not in prompt.user_prompt
    assert "successful_experience" not in prompt.user_prompt
    assert "\nreflection:" not in prompt.user_prompt


def test_unsectioned_reflection_is_preserved_as_fallback_summary() -> None:
    reflection = _reflection_result().model_copy(
        update={"final_text": "Keep the verified queue ownership pattern for the next attempt."}
    )

    draft = CANNEvidenceCapsuleFormer().form_reflected(
        _trajectory(), _outcome(), _context(), reflection
    )[0]
    normalized = _payload(draft.payload_text)["reflection"]

    assert normalized["outcome_assessment"] == "failure"
    assert normalized["summary"] == (
        "Keep the verified queue ownership pattern for the next attempt."
    )
    assert normalized["what_worked"] == []
    assert normalized["avoid"] == []


def test_legacy_invalid_apostrophe_escape_no_longer_invalidates_reflection() -> None:
    malformed_legacy = _reflection_result().model_copy(
        update={
            "final_text": (
                r'{"outcome_assessment":"success","summary":"the source\'s build passed",'
                r'"what_worked":["20/20"],"avoid":["don\'t alias queues"]}'
            )
        }
    )

    draft = CANNEvidenceCapsuleFormer().form_reflected(
        _trajectory(),
        _outcome(failure_class=FailureClass.SUCCESS, task_status=TaskStatus.PASS),
        _context(),
        malformed_legacy,
    )[0]
    normalized = _payload(draft.payload_text)["reflection"]

    assert normalized["summary"] == "the source's build passed"
    assert normalized["what_worked"] == ["20/20"]
    assert normalized["avoid"] == ["don't alias queues"]


def test_trusted_outcome_overrides_legacy_model_assessment() -> None:
    reflection = _reflection_result(assessment="success")
    draft = CANNEvidenceCapsuleFormer().form_reflected(
        _trajectory(), _outcome(), _context(), reflection
    )[0]

    assert _payload(draft.payload_text)["reflection"]["outcome_assessment"] == "failure"


def test_reflection_still_rejects_wrong_semantic_field_types() -> None:
    malformed = json.loads(_reflection_result().final_text)
    malformed["avoid"] = "not-a-list"
    reflection = _reflection_result().model_copy(update={"final_text": canonical_json(malformed)})

    with pytest.raises(FormingError, match="invalid CANN reflection schema"):
        CANNEvidenceCapsuleFormer().form_reflected(
            _trajectory(), _outcome(), _context(), reflection
        )


def test_form_is_deterministic_and_order_stable() -> None:
    former = CANNEvidenceCapsuleFormer()
    first = former.form(_trajectory(), _outcome(), _context())
    second = former.form(_trajectory(), _outcome(), _context())
    assert first == second
    # Unsorted raw artifact hashes produce the same sorted evidence refs.
    shuffled = _outcome(raw_artifact_hashes=[fake_hash("raw-b"), fake_hash("raw-a")])
    ordered = _outcome(raw_artifact_hashes=[fake_hash("raw-a"), fake_hash("raw-b")])
    assert former.form(_trajectory(), shuffled, _context()) == former.form(
        _trajectory(), ordered, _context()
    )


def test_error_signature_is_stable_across_paths_and_numbers() -> None:
    former = CANNEvidenceCapsuleFormer()
    traj_a = [_request("c1", "run_build"), _result("c1", BUILD_FAIL)]
    traj_b = [_request("c1", "run_build"), _result("c1", BUILD_FAIL_NORMALIZED_EQUIVALENT)]
    sig_a = _payload(former.form(traj_a, _outcome(), _context())[0].payload_text)["build"]
    sig_b = _payload(former.form(traj_b, _outcome(), _context())[0].payload_text)["build"]
    assert sig_a["error_signature"] == sig_b["error_signature"]
    # A genuinely different compiler error yields a different signature.
    other = [
        _request("c1", "run_build"),
        _result("c1", "build exit_code=1 timed_out=False\nerror: no member named 'foo' 1\n"),
    ]
    sig_c = _payload(former.form(other, _outcome(), _context())[0].payload_text)["build"]
    assert sig_c["error_signature"] != sig_a["error_signature"]
    # Successful-only builds carry no signature but record the success.
    ok_only = [_request("c1", "run_build"), _result("c1", BUILD_OK)]
    build = _payload(former.form(ok_only, _outcome(), _context())[0].payload_text)["build"]
    assert build["attempts"] == 1
    assert build["successful_exit_code"] == 0
    assert build["error_signature"] is None


def test_failed_write_results_are_not_recorded_as_files() -> None:
    traj = [
        _request("c1", "write_text_file"),
        _result("c1", "write exceeds limit: submission/big.cpp"),
        _request("c2", "write_text_file"),
        _result("c2", WRITE_OK),
    ]
    draft = CANNEvidenceCapsuleFormer().form(traj, _outcome(), _context())[0]
    payload = _payload(draft.payload_text)
    assert payload["file_write_events"] == 2
    assert payload["files_written"] == [
        {
            "path": "submission/kernels/sigmoid.cpp",
            "bytes": 128,
            "sha256": fake_hash("file-1"),
        }
    ]


def test_searchable_text_is_exact_task_descriptor_for_every_experience() -> None:
    former = CANNEvidenceCapsuleFormer()
    embedder = HashEmbedder(dimension=16)
    fail = former.form(_trajectory(), _outcome(), _context())[0]
    success = former.form(
        _trajectory(),
        _outcome(failure_class=FailureClass.SUCCESS, task_status=TaskStatus.PASS),
        _context(),
    )[0]
    # Same Task means byte-identical Embedding input. Outcome/error/API evidence
    # belongs in payload/renderable Memory and Q, never the retrieval vector.
    assert fail.searchable_text == success.searchable_text == DESCRIPTOR
    assert embedder.embed(fail.searchable_text) == embedder.embed(success.searchable_text)
    assert fail.payload_text != success.payload_text
    assert "effective_failure" in fail.payload_text
    assert "success" in success.payload_text
    assert "case-a" in fail.payload_text
    assert "case-b" in fail.payload_text
    # A different compiler error changes the experience, not its Task embedding.
    other_traj = [
        _request("c1", "run_build"),
        _result("c1", "build exit_code=1 timed_out=False\nerror: different problem 1\n"),
    ]
    other = former.form(other_traj, _outcome(), _context())[0]
    assert other.searchable_text == fail.searchable_text == DESCRIPTOR
    assert other.payload_text != fail.payload_text


def test_renderable_labels_effective_failure_as_unverified() -> None:
    draft = CANNEvidenceCapsuleFormer().form(_trajectory(), _outcome(), _context())[0]
    text = draft.renderable_text
    assert "UNVERIFIED" in text
    assert "never treat as a proven solution" in text
    assert "EFFECTIVE FAILURE" in text
    assert "FAILED verification" in text
    assert "provenance: own past-episode outcome" in text
    assert "cases_passed=1/2" in text
    assert "submission/kernels/sigmoid.cpp" in text
    assert "undeclared identifier" in text
    assert "error_signature=sha256:" not in text
    assert len(text) < 8000  # bounded capsule


def test_renderable_separates_warning_before_unverified_reflection_layer() -> None:
    """Evidence/conclusion separation: warning first, hypotheses labeled, facts last.

    The failure disclaimer must precede the reflection conclusions, the whole
    reflection layer must be headed as an unverified hypothesis, inferential
    items carry an explicit prefix, and the measured-evidence layer stays a
    separately labeled block below it.
    """

    draft = CANNEvidenceCapsuleFormer().form_reflected(
        _trajectory(), _outcome(), _context(), _reflection_result()
    )[0]
    text = draft.renderable_text

    warning_at = text.index("warning: EFFECTIVE FAILURE")
    reflection_at = text.index("reflection: [UNVERIFIED HYPOTHESIS")
    evidence_at = text.index("evidence: [MEASURED FACTS")
    assert warning_at < reflection_at < evidence_at

    # Inferential conclusions render with the explicit hypothesis prefix.
    assert "- [unverified-hypothesis] The initial API argument shape was likely incorrect." in text
    assert "- [unverified-hypothesis] Use compiler feedback to make one focused API edit." in text
    assert (
        "- [unverified-hypothesis] Start from the final compiled structure and recheck edge"
        " cases." in text
    )
    # Observational sections keep their wording; the section-level header
    # already labels the whole reflection layer as hypotheses.
    assert "    - The final build and observed passing cases are reusable." in text

    # The stored payload keeps the raw reflection values: annotation is a
    # render-layer projection only (memory content stays immutable).
    memory = _payload(draft.payload_text)["memory"]["reflection"]
    assert memory["root_causes"] == ["The initial API argument shape was likely incorrect."]
    assert memory["reusable_strategy"] == ["Use compiler feedback to make one focused API edit."]
    assert memory["next_attempt"] == [
        "Start from the final compiled structure and recheck edge cases."
    ]


def test_renderable_downgrades_single_capsule_unsolvability_verdicts() -> None:
    """A single capsule never renders a definitive "unsolvable" statement.

    Cross-capsule aggregation is not available to the render layer, so the
    fallback applies: every unsolvability claim in any reflection section or
    the summary is downgraded to an unverified hypothesis that names the
    required number of independent sources, while the original wording stays
    readable and the stored payload keeps the claim verbatim.
    """

    reflection = _reflection_result().model_copy(
        update={
            "final_text": canonical_json(
                {
                    "outcome_assessment": "failure",
                    "summary": "The checker artifact makes this case unsolvable.",
                    "what_worked": [],
                    "what_failed": ["The NaN case cannot be passed by any kernel."],
                    "root_causes": ["The case is impossible to pass: checker artifact."],
                    "error_fix_lessons": [],
                    "reusable_strategy": [],
                    "avoid": [],
                    "next_attempt": ["Submit early; the operator cannot be solved."],
                }
            )
        }
    )
    draft = CANNEvidenceCapsuleFormer().form_reflected(
        _trajectory(), _outcome(), _context(), reflection
    )[0]
    text = draft.renderable_text

    downgrade = "downgraded definitive unsolvability verdict"
    # summary + what_failed + root_causes + next_attempt
    assert text.count(downgrade) == 4
    assert "calling a task or case unsolvable requires >= 3 independent failure hypotheses" in text
    assert "this single capsule provides at most one" in text
    # Original claims stay readable (downgraded, never deleted or rewritten).
    assert "checker artifact makes this case unsolvable" in text
    assert "Submit early; the operator cannot be solved." in text
    # Every line mentioning unsolvability or impassability is a downgraded line.
    for line in text.splitlines():
        if (
            "unsolvable" in line.lower()
            or "cannot be passed" in line.lower()
            or "impossible to pass" in line.lower()
        ):
            assert "unverified-hypothesis" in line

    # Render-layer downgrade only: payload semantics are untouched.
    memory = _payload(draft.payload_text)["memory"]["reflection"]
    assert memory["summary"] == "The checker artifact makes this case unsolvable."
    assert memory["root_causes"] == ["The case is impossible to pass: checker artifact."]
    assert memory["what_failed"] == ["The NaN case cannot be passed by any kernel."]


def test_renderable_keeps_normal_failure_conclusions_as_plain_hypotheses() -> None:
    """Ordinary causal wording (no unsolvability claim) gets only the standing prefix."""

    reflection = _reflection_result().model_copy(
        update={
            "final_text": (
                "Summary\n"
                "The queue-based pipeline was sound but one case regressed.\n\n"
                "What Failed\n"
                "- One float16 case regressed after the tiling change.\n\n"
                "Root Causes\n"
                "- The tiling change likely mishandled the masked tail.\n\n"
                "Next Attempt\n"
                "- Restore the previous tiling and re-run correctness."
            )
        }
    )
    draft = CANNEvidenceCapsuleFormer().form_reflected(
        _trajectory(), _outcome(), _context(), reflection
    )[0]
    text = draft.renderable_text

    assert "downgraded definitive unsolvability verdict" not in text
    assert "- [unverified-hypothesis] The tiling change likely mishandled the masked tail." in text
    assert "- [unverified-hypothesis] Restore the previous tiling and re-run correctness." in text
    assert "- One float16 case regressed after the tiling change." in text
    assert text.index("warning: EFFECTIVE FAILURE") < text.index("reflection: [UNVERIFIED")


def test_budget_terminal_render_uses_same_conclusion_layering() -> None:
    drafts = CANNEvidenceCapsuleFormer().form_budget_terminal(
        _trajectory(), _context(), reflection=_reflection_result()
    )
    text = drafts[0].renderable_text

    assert "reflection: [UNVERIFIED HYPOTHESIS" in text
    assert "- [unverified-hypothesis] The initial API argument shape was likely incorrect." in text
    assert "evidence: [MEASURED FACTS" in text
    # Budget terminals are not verification failures; no EFFECTIVE FAILURE warning.
    assert "EFFECTIVE FAILURE" not in text


def test_reflection_prompt_forbids_unsolvability_verdicts() -> None:
    prompt = CANNEvidenceCapsuleFormer().reflection_prompt(_trajectory(), _outcome(), _context())
    lowered = prompt.system_prompt.lower()
    assert "operator, case, or checker unsolvable or impossible to pass" in lowered
    assert "one episode cannot establish that" in lowered
    assert "phrase every inference as a hypothesis, not a verdict" in lowered


def test_renderable_preserves_content_beyond_legacy_total_character_cap() -> None:
    memory = {
        "reflection": {
            "status": "not_run",
        },
        "evidence": {
            "best_candidate": {},
            "accepted_code_diff": {
                "candidate": "final_workspace",
                "verification": "unverified",
                "files": [],
            },
            "final_evaluation": {
                "task_status": "fail",
                "failure_class": "effective_failure",
                "cases_passed": 0,
                "cases_total": 20,
                "task_metrics": {},
                "failure_evidence": None,
            },
            "failed_cases": [{"candidate": "candidate_1", "diagnostics": {"detail": "x" * 50_000}}],
            "candidate_history": [],
            "build_history": [],
        },
    }

    text = CANNEvidenceCapsuleFormer._renderable(_context(), "sigmoid", _outcome(), memory)

    assert len(text) > 48_000
    assert "renderable capsule truncated" not in text


def test_leakage_guard_redacts_forbidden_material() -> None:
    forbidden = [
        "golden.py",
        "reports/",
        "runs/",
        "historical",
        "api_key",
        "password",
        "/data/",
        "/home/",
    ]
    outcome = _outcome(
        failure_evidence=(
            "see /data/evoagent/sigmoid_op/golden.py and reports/run-3.json; api_key=AKIA123\n"
            "CANN evaluator: 1/2 cases passed"
        )
    )
    traj = [
        _request("c1", "write_text_file"),
        _result(
            "c1",
            canonical_json(
                {"path": "reports/secret.txt", "bytes": 3, "sha256": fake_hash("file-x")}
            ),
        ),
        _request("c2", "run_build"),
        _result(
            "c2",
            "build exit_code=1 timed_out=False\n"
            "error: password=hunter2 at /home/agent/x.cpp:1\n"
            "error: plain compiler problem 5\n",
        ),
    ]
    context = make_context(query_text=QUERY, metadata={"task_name": "historical-task"})
    draft = CANNEvidenceCapsuleFormer().form(traj, outcome, context)[0]
    for view in (draft.searchable_text, draft.renderable_text, draft.payload_text):
        lowered = view.lower()
        for needle in forbidden:
            assert needle not in lowered
        # Raw evaluator/report bodies are never inlined anywhere.
        assert "run-3.json" not in view
    assert "[redacted:leakage-guard]" in draft.renderable_text
    # Legitimate own-episode feedback survives the guard.
    assert "CANN evaluator: 1/2 cases passed" in draft.renderable_text
    assert "plain compiler problem" in draft.renderable_text


def test_leakage_guard_redacts_agent_written_code_but_keeps_safe_code() -> None:
    content = 'const char* credential = "bearer hidden";\nAscendC::Exp(dst, src, count);\n'
    sha256 = __import__("hashlib").sha256(content.encode()).hexdigest()
    trajectory = [
        _request(
            "w1",
            "write_text_file",
            {"path": "submission/kernels/sigmoid.cpp", "content": content},
        ),
        _result(
            "w1",
            canonical_json(
                {
                    "path": "submission/kernels/sigmoid.cpp",
                    "bytes": len(content.encode()),
                    "sha256": sha256,
                }
            ),
        ),
    ]
    draft = CANNEvidenceCapsuleFormer().form(trajectory, _outcome(), _context())[0]
    for text in (draft.payload_text, draft.searchable_text, draft.renderable_text):
        assert "credential" not in text.lower()
        assert "bearer" not in text.lower()
    assert "[redacted:leakage-guard]" in draft.renderable_text
    assert "AscendC::Exp(dst, src, count);" in draft.renderable_text


def test_leakage_guard_allows_legitimate_token_domain_terminology() -> None:
    descriptor = (
        "CANN Bench operator: dynamic_quant\n"
        "Signature: dynamic_quant(Tensor x) -> (Tensor y, Tensor scale)\n"
        "Semantics: compute one scale per-token and quantize each token independently"
    )
    content = (
        "constexpr int tokenNum = 16;\n"
        "for (int tokenIndex = 0; tokenIndex < tokenNum; ++tokenIndex) {\n"
        "  QuantizeOneToken(tokenIndex);\n"
        "}\n"
    )
    sha256 = __import__("hashlib").sha256(content.encode()).hexdigest()
    trajectory = [
        _request(
            "w1",
            "write_text_file",
            {"path": "submission/kernels/dynamic_quant.cpp", "content": content},
        ),
        _result(
            "w1",
            canonical_json(
                {
                    "path": "submission/kernels/dynamic_quant.cpp",
                    "bytes": len(content.encode()),
                    "sha256": sha256,
                }
            ),
        ),
    ]

    draft = CANNEvidenceCapsuleFormer().form(
        trajectory,
        _outcome(),
        _context(query_text=descriptor, metadata={"instance_id": "l2__dynamic_quant"}),
    )[0]

    assert draft.searchable_text == descriptor
    assert "per-token" in draft.renderable_text
    assert "tokenNum" in draft.payload_text
    assert "QuantizeOneToken" in draft.renderable_text
    assert "[redacted:leakage-guard]" not in draft.renderable_text


def test_fail_closed_on_non_json_safe_payloads() -> None:
    former = CANNEvidenceCapsuleFormer()
    bad_traj = [
        RuntimeEvent(
            kind=RuntimeEventKind.MESSAGE,
            payload={"message": {"role": "user", "content": object()}},
        )
    ]
    with pytest.raises(FormingError, match="non-JSON-safe"):
        former.form(bad_traj, _outcome(), _context())
    with pytest.raises(FormingError, match="non-JSON-safe"):
        former.form([], _outcome(case_metrics={"mare": float("nan")}), _context())
    malformed = [
        _request("c1", "run_build"),
        RuntimeEvent(kind=RuntimeEventKind.TOOL_RESULT, payload={"call_id": 7}),
    ]
    with pytest.raises(FormingError, match="malformed tool_result"):
        former.form(malformed, _outcome(), _context())


def test_fail_closed_when_write_request_and_result_disagree() -> None:
    content = "AscendC::Exp(dst, src, count);\n"
    trajectory = [
        _request(
            "w1",
            "write_text_file",
            {"path": "submission/kernels/sigmoid.cpp", "content": content},
        ),
        _result(
            "w1",
            canonical_json(
                {
                    "path": "submission/kernels/sigmoid.cpp",
                    "bytes": len(content.encode()),
                    "sha256": fake_hash("not-the-written-content"),
                }
            ),
        ),
    ]
    with pytest.raises(FormingError, match="request/result content mismatch"):
        CANNEvidenceCapsuleFormer().form(trajectory, _outcome(), _context())


def test_instance_derivation_prefers_metadata_then_query() -> None:
    former = CANNEvidenceCapsuleFormer()
    by_metadata = former.form(
        [], _outcome(), make_context(query_text="unrelated", metadata={"task_name": "matmul"})
    )[0]
    assert _payload(by_metadata.payload_text)["instance"] == "matmul"
    by_descriptor = former.form([], _outcome(), make_context(query_text=DESCRIPTOR))[0]
    assert _payload(by_descriptor.payload_text)["instance"] == "sigmoid"
    by_legacy_query = former.form([], _outcome(), make_context(query_text=QUERY))[0]
    assert _payload(by_legacy_query.payload_text)["instance"] == "sigmoid"
    unknown = former.form([], _outcome(), make_context(query_text="unrelated"))[0]
    assert _payload(unknown.payload_text)["instance"] == "unknown"


# -- profile + factory wiring ---------------------------------------------


def _index_config(embedder: HashEmbedder) -> ExactIndexConfig:
    return ExactIndexConfig(
        namespace="run-1",
        index_version="exact_v1",
        model_id=embedder.model_id,
        model_version=embedder.model_version,
        dimension=embedder.dimension,
        dtype=embedder.dtype,
    )


def test_profiles_accept_former_injection_and_default_unchanged() -> None:
    embedder = HashEmbedder(dimension=8)
    cann = CANNEvidenceCapsuleFormer()
    profile_b = similarity_memory_profile(
        embedder=embedder,
        vector_source=DictVectorSource({}),
        index_config=_index_config(embedder),
        text_source=DictTextSource({}),
        former=cann,
    )
    profile_c = memrl_value_profile(
        embedder=embedder,
        vector_source=DictVectorSource({}),
        index_config=_index_config(embedder),
        text_source=DictTextSource({}),
        former=cann,
    )
    assert profile_b.former is cann
    assert profile_c.former is cann
    default_b = similarity_memory_profile(
        embedder=embedder,
        vector_source=DictVectorSource({}),
        index_config=_index_config(embedder),
        text_source=DictTextSource({}),
    )
    assert type(default_b.former) is EpisodeCapsuleFormer


def _arm(profile_id: str, former_leaf: object = None) -> ResolvedArm:
    memory: dict[str, object] = {"profile_id": profile_id}
    if former_leaf is not None:
        memory["former"] = former_leaf
    return ResolvedArm(
        arm_id="B",
        resolved_config={"memory": memory},
        resolved_hash=fake_hash(f"arm:{profile_id}:{former_leaf}"),
    )


def test_abc_factory_consumes_former_leaf_for_b_and_c(
    tmp_path: Path,
) -> None:
    embedder = HashEmbedder(dimension=8)
    leaf = {"component_id": "cann_evidence_capsule_v1"}
    for profile_id in ("similarity_memory_v1", "memrl_value_v1"):
        store = SQLiteEventStore(tmp_path / f"{profile_id}.sqlite")
        try:
            profile = abc_profile_factory(
                _arm(profile_id, leaf),
                store,
                FilesystemArtifactStore(tmp_path / f"artifacts-{profile_id}"),
                embedder,
                _index_config(embedder),
            )
            assert type(profile.former) is CANNEvidenceCapsuleFormer
            assert profile.former.component_id == "cann_evidence_capsule_v1"
        finally:
            store.close()
    # Absent leaf keeps the default Former.
    store = SQLiteEventStore(tmp_path / "default.sqlite")
    try:
        profile = abc_profile_factory(
            _arm("similarity_memory_v1"),
            store,
            FilesystemArtifactStore(tmp_path / "artifacts-default"),
            embedder,
            _index_config(embedder),
        )
        assert type(profile.former) is EpisodeCapsuleFormer
    finally:
        store.close()


def test_abc_factory_fails_closed_on_unsupported_former(tmp_path: Path) -> None:
    embedder = HashEmbedder(dimension=8)
    store = SQLiteEventStore(tmp_path / "unsupported.sqlite")
    try:
        with pytest.raises(ExperimentError, match=r"unsupported memory\.former\.component_id"):
            abc_profile_factory(
                _arm("similarity_memory_v1", {"component_id": "raw_trajectory_v1"}),
                store,
                FilesystemArtifactStore(tmp_path / "artifacts-x"),
                embedder,
                _index_config(embedder),
            )
        with pytest.raises(ExperimentError, match=r"memory\.former.*object mapping or null"):
            abc_profile_factory(
                _arm("similarity_memory_v1", "cann_evidence_capsule_v1"),
                store,
                FilesystemArtifactStore(tmp_path / "artifacts-y"),
                embedder,
                _index_config(embedder),
            )
    finally:
        store.close()


# -- materialize -> recall -> inject round trip ----------------------------


def test_capsule_materialize_recall_inject_round_trip(tmp_path: Path) -> None:
    embedder = HashEmbedder(dimension=16)
    artifacts = FilesystemArtifactStore(tmp_path / "artifacts")
    former = CANNEvidenceCapsuleFormer()
    context = make_context(query_text=QUERY)
    draft = former.form(_trajectory(), _outcome(), context)[0]

    out = materialize_commands(
        [MemoryCommand(command="add_entry", draft=draft)],
        embedder=embedder,
        index_version="exact_v1",
        artifact_store=artifacts,
        provenance=MemoryProvenance(
            suite_id="cann_bench",  # type: ignore[arg-type]
            instance_id="sigmoid",  # type: ignore[arg-type]
            episode_id="ep-1",
            event_range=(0, len(_trajectory())),
            outcome_ref=None,
        ),
    )
    assert len(out.entries) == 1
    entry = out.entries[0]
    # All three views are CAS-persisted byte-identically.
    assert artifacts.get(entry.payload_ref).decode("utf-8") == draft.payload_text
    assert artifacts.get(entry.searchable_view_ref).decode("utf-8") == draft.searchable_text
    assert artifacts.get(entry.renderable_view_ref).decode("utf-8") == draft.renderable_text

    view = MemoryView(
        entries=tuple(out.entries),
        retrieval_keys=tuple(out.retrieval_keys),
        utilities=(),
        active_ids=tuple(str(e.memory_id) for e in out.entries),  # type: ignore[arg-type]
    )
    vector_source = DictVectorSource(
        {p.ref.embedding_ref: (p.ref, p.vector) for p in out.embeddings}
    )
    recall = SimilarityRecallPolicy(
        embedder=embedder,
        vector_source=vector_source,
        index_config=_index_config(embedder),
    )
    candidates = recall.recall(context.query_text, view, context)
    assert [str(c.memory_id) for c in candidates.candidates] == [str(entry.memory_id)]

    selection = SimilarityTopKSelectionPolicy().select(candidates, context)
    assert selection.selected == [entry.memory_id]

    injected = FixedTemplateInjector(text_source=artifacts).render(selection, view, None, context)
    assert injected.memory_ids == [str(entry.memory_id)]
    assert draft.renderable_text in injected.injected_text
    assert "UNVERIFIED" in injected.injected_text


def test_substantive_code_survives_materialize_recall_and_injection(tmp_path: Path) -> None:
    code = "AscendC::Exp(dst, src, count);\nAscendC::DataCopy(out, dst, count);\n"
    sha256 = __import__("hashlib").sha256(code.encode()).hexdigest()
    trajectory = [
        _request(
            "w1",
            "write_text_file",
            {"path": "submission/kernels/sigmoid.cpp", "content": code},
        ),
        _result(
            "w1",
            canonical_json(
                {
                    "path": "submission/kernels/sigmoid.cpp",
                    "bytes": len(code.encode()),
                    "sha256": sha256,
                }
            ),
        ),
        _request("b1", "run_build"),
        _result("b1", BUILD_OK),
    ]
    embedder = HashEmbedder(dimension=16)
    artifacts = FilesystemArtifactStore(tmp_path / "artifacts")
    context = make_context(query_text=QUERY)
    draft = CANNEvidenceCapsuleFormer().form_reflected(
        trajectory,
        _outcome(failure_class=FailureClass.SUCCESS, task_status=TaskStatus.PASS),
        context,
        _reflection_result(),
    )[0]
    out = materialize_commands(
        [MemoryCommand(command="add_entry", draft=draft)],
        embedder=embedder,
        index_version="exact_v1",
        artifact_store=artifacts,
        provenance=MemoryProvenance(
            suite_id="cann_bench",  # type: ignore[arg-type]
            instance_id="sigmoid",  # type: ignore[arg-type]
            episode_id="ep-1",
            event_range=(0, len(trajectory)),
            outcome_ref=None,
        ),
    )
    entry = out.entries[0]
    view = MemoryView(
        entries=(entry,),
        retrieval_keys=tuple(out.retrieval_keys),
        utilities=(),
        active_ids=(entry.memory_id,),
    )
    vector_source = DictVectorSource(
        {item.ref.embedding_ref: (item.ref, item.vector) for item in out.embeddings}
    )
    candidates = SimilarityRecallPolicy(
        embedder=embedder,
        vector_source=vector_source,
        index_config=_index_config(embedder),
    ).recall(context.query_text, view, context)
    selection = SimilarityTopKSelectionPolicy().select(candidates, context)
    injected = FixedTemplateInjector(text_source=artifacts).render(selection, view, None, context)

    assert "accepted_code_diff:" in injected.injected_text
    assert "+AscendC::Exp(dst, src, count);" in injected.injected_text
    assert "+AscendC::DataCopy(out, dst, count);" in injected.injected_text
    assert "AscendC::Exp" in injected.injected_text
    assert "reflection:" in injected.injected_text
    assert "successful_experience" not in injected.injected_text


def _correctness_text(*, all_passed: bool, passed: int, sha: str = "cand-1") -> str:
    return canonical_json(
        {
            "mode": "correctness",
            "submission_sha256": fake_hash(sha),
            "passed_cases": passed,
            "total_cases": 20,
            "all_passed": all_passed,
            "cases": [],
        }
    )


def _performance_text(*, score: float, speedup: float, sha: str = "cand-1") -> str:
    return canonical_json(
        {
            "mode": "performance",
            "submission_sha256": fake_hash(sha),
            "official_score": score,
            "avg_speedup": speedup,
            "cases": [],
        }
    )


def test_budget_terminal_capsule_self_verified_states_cause() -> None:
    trajectory = [
        *_trajectory(),
        _request("ep-1:tool:5", "run_correctness"),
        _result("ep-1:tool:5", _correctness_text(all_passed=False, passed=12, sha="cand-1")),
        _request("ep-1:tool:6", "write_text_file"),
        _result("ep-1:tool:6", WRITE_OK),
        _request("ep-1:tool:7", "run_build"),
        _result("ep-1:tool:7", BUILD_OK),
        _request("ep-1:tool:8", "run_correctness"),
        _result("ep-1:tool:8", _correctness_text(all_passed=True, passed=20, sha="cand-2")),
        _request("ep-1:tool:9", "run_performance"),
        _result("ep-1:tool:9", _performance_text(score=61.87, speedup=0.3955, sha="cand-2")),
    ]

    drafts = CANNEvidenceCapsuleFormer().form_budget_terminal(
        trajectory, _context(), budget_wall_time_seconds=14475.2
    )

    assert len(drafts) == 1
    payload = _payload(drafts[0].payload_text)
    assert payload["failure_class"] == "budget_exhausted"
    assert payload["task_status"] == "not_evaluated"
    terminal = payload["terminal"]
    assert terminal["kind"] == "budget_exhausted"
    assert terminal["confidence"] == "budget_terminal/self_verified"
    assert terminal["self_verified"] is True
    assert terminal["wall_time_seconds"] == 14475.2
    assert terminal["passing_self_checks"] == 1
    assert terminal["last_passing_self_check"]["submission_sha256"] == fake_hash("cand-2")
    assert terminal["last_performance"]["official_score"] == 61.87
    assert "PASSING self-verified state" in terminal["cause"]
    assert "score=61.87" in terminal["cause"]
    assert payload["memory"]["budget_terminal"]["cause"] == terminal["cause"]
    assert payload["verifier"]["failure_class"] == "budget_exhausted"
    assert payload["verifier"]["task_status"] == "not_evaluated"
    render = drafts[0].renderable_text
    assert "provenance: budget_terminal (budget_terminal/self_verified)" in render
    assert "budget_terminal:" in render
    assert "cause:" in render
    assert "EFFECTIVE FAILURE" not in render
    # Retrieval identity is the Task descriptor only; terminal kind must not
    # change recall semantics.
    assert drafts[0].searchable_text == DESCRIPTOR


def test_budget_terminal_capsule_unverified_when_no_check_passed() -> None:
    trajectory = [
        *_trajectory(),
        _request("ep-1:tool:5", "run_correctness"),
        _result("ep-1:tool:5", _correctness_text(all_passed=False, passed=3, sha="cand-1")),
    ]

    drafts = CANNEvidenceCapsuleFormer().form_budget_terminal(trajectory, _context())

    payload = _payload(drafts[0].payload_text)
    terminal = payload["terminal"]
    assert terminal["confidence"] == "budget_terminal/unverified"
    assert terminal["self_verified"] is False
    assert terminal["last_passing_self_check"] is None
    assert terminal["last_performance"] is None
    assert "before any passing self-check" in terminal["cause"]
    assert payload["verifier"]["cases_passed"] is None
    assert "budget_terminal (budget_terminal/unverified)" in drafts[0].renderable_text


def test_budget_terminal_capsule_deterministic_and_content_deduped() -> None:
    trajectory = [
        *_trajectory(),
        _request("ep-1:tool:5", "run_correctness"),
        _result("ep-1:tool:5", _correctness_text(all_passed=True, passed=20)),
    ]
    former = CANNEvidenceCapsuleFormer()
    first = former.form_budget_terminal(trajectory, _context(), budget_wall_time_seconds=100.0)
    second = former.form_budget_terminal(trajectory, _context(), budget_wall_time_seconds=100.0)
    assert first[0].payload_text == second[0].payload_text


def test_budget_terminal_reflection_prompt_and_reflected_capsule() -> None:
    trajectory = [
        *_trajectory(),
        _request("ep-1:tool:5", "run_correctness"),
        _result("ep-1:tool:5", _correctness_text(all_passed=True, passed=20, sha="cand-2")),
        _request("ep-1:tool:6", "run_performance"),
        _result("ep-1:tool:6", _performance_text(score=61.87, speedup=0.3955, sha="cand-2")),
    ]
    former = CANNEvidenceCapsuleFormer()

    prompt = former.budget_reflection_prompt(trajectory, _context(), budget_wall_time_seconds=100.0)
    assert "ran out of its agent-time BUDGET" in prompt.user_prompt
    assert "PASSING self-verified state" in prompt.user_prompt
    assert "budget_terminal:" in prompt.user_prompt

    reflection = _reflection_result()
    drafts = former.form_budget_terminal(
        trajectory, _context(), budget_wall_time_seconds=100.0, reflection=reflection
    )
    payload = _payload(drafts[0].payload_text)
    assert payload["failure_class"] == "budget_exhausted"
    assert payload["terminal"]["confidence"] == "budget_terminal/self_verified"
    assert payload["reflection"]["status"] == "complete"
    assert payload["reflection"]["source"] == "llm_reflection"
    assert payload["reflection"]["outcome_assessment"] == "budget_exhausted_self_verified"
    assert payload["memory"]["reflection"]["status"] == "complete"
    assert payload["memory"]["reflection"]["summary"]
    assert "reflection:" in drafts[0].renderable_text
    assert (
        "provenance: budget_terminal (budget_terminal/self_verified)" in drafts[0].renderable_text
    )

    unverified = [
        *_trajectory(),
        _request("ep-1:tool:5", "run_correctness"),
        _result("ep-1:tool:5", _correctness_text(all_passed=False, passed=3)),
    ]
    drafts_unverified = former.form_budget_terminal(unverified, _context(), reflection=reflection)
    payload_unverified = _payload(drafts_unverified[0].payload_text)
    assert payload_unverified["reflection"]["outcome_assessment"] == "budget_exhausted_unverified"
    assert payload_unverified["terminal"]["confidence"] == "budget_terminal/unverified"


def test_budget_terminal_assessment_agrees_with_confidence_on_infra_flag() -> None:
    # Regression (code review 2026-08-18): a correctness result with
    # all_passed=True but infrastructure_error=True must yield an UNVERIFIED
    # capsule and an UNVERIFIED reflection assessment — never a
    # self-verified assessment contradicting an unverified confidence marker.
    contradictory = canonical_json(
        {
            "mode": "correctness",
            "submission_sha256": fake_hash("cand-x"),
            "passed_cases": 20,
            "total_cases": 20,
            "all_passed": True,
            "infrastructure_error": True,
            "cases": [],
        }
    )
    trajectory = [
        *_trajectory(),
        _request("ep-1:tool:5", "run_correctness"),
        _result("ep-1:tool:5", contradictory),
    ]
    former = CANNEvidenceCapsuleFormer()
    drafts = former.form_budget_terminal(
        trajectory, _context(), budget_wall_time_seconds=100.0, reflection=_reflection_result()
    )
    payload = _payload(drafts[0].payload_text)
    assert payload["terminal"]["confidence"] == "budget_terminal/unverified"
    assert payload["terminal"]["self_verified"] is False
    assert payload["reflection"]["outcome_assessment"] == "budget_exhausted_unverified"
    assert payload["memory"]["budget_terminal"]["confidence"] == "budget_terminal/unverified"


def _matched_write_result(path: str, content: str) -> str:
    encoded = content.encode("utf-8")
    return canonical_json(
        {"path": path, "bytes": len(encoded), "sha256": hashlib.sha256(encoded).hexdigest()}
    )


def test_process_notes_enter_capsule_and_never_the_code_diff() -> None:
    notes_v1 = "# notes.md: header\n- first decision: tiling 256\n"
    notes_v2 = notes_v1 + "- Entry 2: identical MARE=0.002853 across cases -> hw approx\n"
    trajectory = [
        *_trajectory(),
        _request("ep-1:tool:5", "write_text_file", {"path": "notes.md", "content": notes_v1}),
        _result("ep-1:tool:5", _matched_write_result("notes.md", notes_v1)),
        _request("ep-1:tool:6", "write_text_file", {"path": "notes.md", "content": notes_v2}),
        _result("ep-1:tool:6", _matched_write_result("notes.md", notes_v2)),
    ]
    draft = CANNEvidenceCapsuleFormer().form(trajectory, _outcome(), _context())[0]
    payload = _payload(draft.payload_text)
    memory = payload["memory"]

    # Legacy full-file writes still replay (final content wins) and are
    # exposed as bounded process evidence twice (capsule level and the memory
    # evidence projection).
    assert payload["process_notes"] == notes_v2
    assert memory["evidence"]["process_notes"] == notes_v2

    # The accepted code diff stays pure candidate code: the process log never
    # rides the verification banner.
    diff_paths = [f["path"] for f in memory["evidence"]["accepted_code_diff"]["files"]]
    assert "notes.md" not in diff_paths
    assert diff_paths and all(path.startswith("submission/") for path in diff_paths)

    # Since 2026-09-03 the injected renderable no longer carries the raw
    # notes: they are reflection input and payload audit only (the reflection
    # layer already restates their verified content).
    assert "process_notes" not in draft.renderable_text
    assert payload["schema"] == "cann_evidence_capsule/v2"


def _append_note_result(content: str) -> str:
    encoded = content.strip().encode("utf-8")
    return canonical_json(
        {"path": "notes.md", "appended_bytes": len(encoded), "total_bytes": len(encoded)}
    )


def test_append_note_entries_accumulate_into_capsule_but_not_renderable() -> None:
    trajectory = [
        *_trajectory(),
        _request("ep-1:tool:5", "append_note", {"content": "- decision: tiling 256"}),
        _result("ep-1:tool:5", _append_note_result("- decision: tiling 256")),
        _request("ep-1:tool:6", "append_note", {"content": "- rejected result never lands"}),
        _result(
            "ep-1:tool:6",
            "tool rejected: append_note content must be a non-empty string",
            is_error=True,
        ),
        _request(
            "ep-1:tool:7",
            "append_note",
            {"content": "- Entry 2: identical MARE=0.002853 across cases -> hw approx"},
        ),
        _result(
            "ep-1:tool:7",
            _append_note_result("- Entry 2: identical MARE=0.002853 across cases -> hw approx"),
        ),
    ]
    draft = CANNEvidenceCapsuleFormer().form(trajectory, _outcome(), _context())[0]
    payload = _payload(draft.payload_text)

    # Accepted entries accumulate in call order; rejected appends are dropped.
    assert payload["process_notes"] == (
        "- decision: tiling 256\n\n- Entry 2: identical MARE=0.002853 across cases -> hw approx"
    )
    assert payload["memory"]["evidence"]["process_notes"] == payload["process_notes"]

    # The injected renderable stays free of raw notes…
    assert "process_notes" not in draft.renderable_text
    assert "tiling 256" not in draft.renderable_text

    # …while the reflection prompt still receives them as evidence input.
    prompt = CANNEvidenceCapsuleFormer().reflection_prompt(trajectory, _outcome(), _context())
    assert "process_notes (agent-maintained notes.md, UNVERIFIED claims):" in prompt.user_prompt
    assert "tiling 256" in prompt.user_prompt


def test_process_notes_absent_when_agent_never_wrote_them() -> None:
    draft = CANNEvidenceCapsuleFormer().form(_trajectory(), _outcome(), _context())[0]
    payload = _payload(draft.payload_text)
    assert payload["process_notes"] is None
    assert payload["memory"]["evidence"]["process_notes"] is None
    assert "process_notes" not in draft.renderable_text


def test_reflection_prompt_carries_lesson_rules_and_process_notes() -> None:
    notes = "# notes.md: header\n- decision: clamp tanh arg to 9 (exp(2x) NaN > 88)\n"
    trajectory = [
        *_trajectory(),
        _request("ep-1:tool:5", "write_text_file", {"path": "notes.md", "content": notes}),
        _result("ep-1:tool:5", _matched_write_result("notes.md", notes)),
    ]
    prompt = CANNEvidenceCapsuleFormer().reflection_prompt(trajectory, _outcome(), _context())
    # v2 lesson contract: classification + verification states + quantification.
    assert "[L1|verified]" in prompt.user_prompt
    assert "`refuted`" in prompt.user_prompt
    assert "Never invent a number" in prompt.user_prompt
    # The process evidence reaches the reflection input explicitly.
    assert "process_notes (agent-maintained notes.md, UNVERIFIED claims):" in prompt.user_prompt
    assert "clamp tanh arg to 9" in prompt.user_prompt


def test_budget_reflection_prompt_also_carries_lesson_rules() -> None:
    prompt = CANNEvidenceCapsuleFormer().budget_reflection_prompt(
        _trajectory(), _context(), budget_wall_time_seconds=60.0
    )
    assert "[L1|verified]" in prompt.user_prompt
    assert "`refuted`" in prompt.user_prompt


def _tagged_reflection_result() -> MemoryReflectionResult:
    return MemoryReflectionResult(
        final_text=canonical_json(
            {
                "outcome_assessment": "success",
                "summary": "Episode with tagged transferable lessons.",
                "what_worked": [
                    "[L1|verified] A2 Reciprocal is a ~2^-8.45 fast approximation "
                    "(identical MARE=0.002853 across all fp32 cases); fp32 threshold "
                    "1.22e-4 so use Div instead",
                    "untagged prose item stays inside the reflection section only",
                ],
                "what_failed": [
                    "[L2|refuted] unclamped erf saturates like golden: "
                    "MARE 3.977->4.270 across attempts disproved it"
                ],
                "error_fix_lessons": [],
                "root_causes": [
                    "[L3|verified] sigmoid double negation came from the shared helper"
                ],
                "reusable_strategy": [
                    "[L4|unverified] keep a per-candidate hypothesis log in notes.md"
                ],
                "avoid": [],
                "next_attempt": [],
            }
        ),
        runtime_plugin_id="pi-sdk-openai-compatible-runtime",
        runtime_plugin_version="0.1.0",
        assembled_request_artifact=fake_hash("reflection-assembled"),
        raw_request_artifacts=[fake_hash("reflection-request")],
        raw_response_artifacts=[fake_hash("reflection-response")],
        result_artifact=fake_hash("reflection-result"),
    )


def test_tagged_lessons_become_structured_and_stay_out_of_retrieval_view() -> None:
    draft = CANNEvidenceCapsuleFormer().form_reflected(
        _trajectory(), _outcome(), _context(), _tagged_reflection_result()
    )[0]
    payload = _payload(draft.payload_text)
    lessons = payload["lessons"]

    # Tagged items parse deterministically; untagged prose yields no lesson.
    assert [(lesson["class"], lesson["state"]) for lesson in lessons] == [
        ("L1", "verified"),
        ("L2", "refuted"),
        ("L3", "verified"),
        ("L4", "unverified"),
    ]
    assert all("untagged prose" not in lesson["text"] for lesson in lessons)
    assert lessons[0]["section"] == "what_worked"

    # Retrieval identity is exactly the Task descriptor (2026-09-03): lessons
    # of every class stay in the payload/renderable views only.
    assert draft.searchable_text == payload["task_descriptor"]
    assert "Reciprocal" in draft.renderable_text


def test_untagged_reflection_leaves_searchable_and_lessons_unchanged() -> None:
    draft = CANNEvidenceCapsuleFormer().form_reflected(
        _trajectory(), _outcome(), _context(), _reflection_result()
    )[0]
    payload = _payload(draft.payload_text)
    # v1-style untagged reflection: no structured lessons, descriptor-only
    # retrieval identity preserved.
    assert payload["lessons"] == []
    assert draft.searchable_text == payload["task_descriptor"]

    plain = CANNEvidenceCapsuleFormer().form(_trajectory(), _outcome(), _context())[0]
    assert _payload(plain.payload_text)["lessons"] == []
    assert plain.searchable_text == payload["task_descriptor"]
