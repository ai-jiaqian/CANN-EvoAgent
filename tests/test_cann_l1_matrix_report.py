"""Read-only CANN L1 matrix reporting contracts."""

from __future__ import annotations

import importlib.util
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "plugins/task-cann-bench/report_l1_matrix.py"


@pytest.fixture(scope="module")
def reporter() -> Any:
    spec = importlib.util.spec_from_file_location("report_l1_matrix_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _event(
    connection: sqlite3.Connection,
    seq: int,
    event_type: str,
    episode_id: str,
    payload: dict[str, Any],
) -> None:
    connection.execute(
        "INSERT INTO events(seq,event_type,episode_id,wall_time,payload_json) VALUES(?,?,?,?,?)",
        (
            seq,
            event_type,
            episode_id,
            f"2026-08-03T00:00:{seq:02d}+00:00",
            json.dumps(payload),
        ),
    )


def _evidence(tmp_path: Path) -> Path:
    evidence = tmp_path / "evidence"
    run = evidence / "engine" / "runs" / "run-1"
    run.mkdir(parents=True)
    connection = sqlite3.connect(run / "events.sqlite")
    connection.executescript(
        """
        CREATE TABLE episodes(
          episode_id TEXT PRIMARY KEY, instance_id TEXT, epoch_index INTEGER,
          episode_index INTEGER, status TEXT
        );
        CREATE TABLE events(
          seq INTEGER PRIMARY KEY, event_type TEXT, episode_id TEXT,
          wall_time TEXT, payload_json TEXT
        );
        CREATE TABLE budget_events(
          seq INTEGER PRIMARY KEY, kind TEXT, amount REAL, payload_json TEXT
        );
        """
    )
    connection.execute("INSERT INTO episodes VALUES(?,?,?,?,?)", ("ep-1", "exp", 0, 0, "complete"))
    connection.execute("INSERT INTO episodes VALUES(?,?,?,?,?)", ("ep-2", "sigmoid", 0, 1, "open"))
    _event(
        connection,
        1,
        "agent_request_raw",
        "ep-1",
        {
            "request_id": "ep-1:provider:1:attempt:1",
            "attempt": 1,
            "purpose": "provider_raw_request",
        },
    )
    _event(
        connection,
        2,
        "agent_request_raw",
        "ep-1",
        {
            "request_id": "ep-1:provider:1:attempt:2",
            "attempt": 2,
            "purpose": "provider_raw_request",
        },
    )
    _event(
        connection,
        3,
        "agent_response_raw",
        "ep-1",
        {
            "request_id": "ep-1:provider:1:attempt:2",
            "attempt": 2,
            "status": 200,
            "final": True,
        },
    )
    _event(
        connection,
        4,
        "tool_call",
        "ep-1",
        {"call_id": "call-1", "tool_name": "run_build", "arguments": {}},
    )
    _event(
        connection,
        5,
        "tool_result_raw",
        "ep-1",
        {
            "call_id": "call-1",
            "is_error": False,
            "output_text": "build exit_code=0\nwheel=ok",
        },
    )
    _event(
        connection,
        6,
        "agent_finished",
        "ep-1",
        {"finish_reason": "submit", "num_turns": 1},
    )
    _event(
        connection,
        7,
        "evaluation_completed",
        "ep-1",
        {
            "outcome": {
                "failure_class": "success",
                "task_metrics": {"avg_speedup": 1.25, "operator_score": 75.0},
                "per_case_results": [
                    {"case_id": f"exp-{index}", "status": "pass"} for index in range(20)
                ],
            }
        },
    )
    _event(
        connection,
        8,
        "outcome_classified",
        "ep-1",
        {"failure_class": "success", "reward": 1.0},
    )
    _event(connection, 9, "log_completeness_validated", "ep-1", {"ok": True})
    _event(
        connection,
        10,
        "memories_committed",
        "ep-1",
        {"entries": [{"memory_id": "m-1"}]},
    )
    _event(
        connection,
        11,
        "memories_selected",
        "ep-1",
        {"record": {"selected": [{"memory_id": "prior"}]}},
    )
    _event(
        connection,
        12,
        "memory_context_rendered",
        "ep-1",
        {"record": {"memory_ids": ["prior"], "token_count": 42}},
    )
    _event(
        connection,
        13,
        "credits_assigned",
        "ep-1",
        {"credits": [{"memory_id": "prior", "credit": 1.0}]},
    )
    _event(
        connection,
        14,
        "memory_reflection_request_raw",
        "ep-1",
        {"purpose": "assembled_memory_reflection_request", "artifact_sha256": "a" * 64},
    )
    _event(
        connection,
        15,
        "memory_reflection_request_raw",
        "ep-1",
        {"purpose": "provider_raw_memory_reflection_request", "attempt": 1},
    )
    _event(
        connection,
        16,
        "memory_reflection_response_raw",
        "ep-1",
        {"attempt": 1, "status": 200, "final": True},
    )
    _event(
        connection,
        17,
        "memory_reflection_message",
        "ep-1",
        {"message": {"role": "assistant", "content": "reflection"}},
    )
    _event(
        connection,
        18,
        "memory_reflection_finished",
        "ep-1",
        {"finish_reason": "stop", "num_turns": 1},
    )
    _event(
        connection,
        19,
        "candidates_recalled",
        "ep-1",
        {"record": {"candidates": [{"memory_id": "prior", "similarity": 0.7}]}},
    )
    for seq, kind, amount in (
        (1, "input_tokens", 100),
        (2, "output_tokens", 20),
        (3, "wall_time_seconds", 3.5),
    ):
        connection.execute(
            "INSERT INTO budget_events VALUES(?,?,?,?)",
            (seq, kind, amount, json.dumps({"episode_id": "ep-1"})),
        )
    connection.commit()
    connection.close()
    return evidence


def test_collect_run_preserves_partial_and_retry_layers(reporter: Any, tmp_path: Path) -> None:
    report = reporter.collect_run("qwen-a", _evidence(tmp_path))
    assert report["planned_episodes"] == 24
    assert report["opened_episodes"] == 2
    assert report["completed_episodes"] == 1
    assert report["valid_evaluator_episodes"] == 1
    assert report["evaluable_episodes"] == 1
    assert report["invalid_evaluator_episodes"] == 0
    assert report["successful_build_episodes"] == 1
    assert report["twenty_of_twenty"] == 1
    assert report["provider_attempts"] == 2
    assert report["provider_responses"] == 1
    assert report["retry_attempts"] == 1
    assert report["recovered_retry_turns"] == 1
    assert report["request_only_attempts"] == 1
    assert report["recovered_request_only_attempts"] == 1
    assert report["response_status_counts"] == {"200": 1}
    assert report["status_counts"] == {"complete": 1, "open": 1}
    assert report["observed_event_span_seconds"] == 18.0
    assert report["input_tokens"] == 100
    first, second = report["episodes"]
    assert first["status"] == "complete"
    assert first["evaluation"] == {
        "report_count": 1,
        "valid_report": True,
        "evaluable": True,
        "expected_cases": 20,
        "case_count_valid": True,
        "invalid_reason": None,
        "passed_cases": 20,
        "total_cases": 20,
        "avg_speedup": 1.25,
        "geometric_mean_speedup": None,
        "speedup_case_count": 0,
        "operator_score": 75.0,
        "failure_class": "success",
    }
    assert first["memory_committed"] == first["memory_selected"] == 1
    assert first["memory_injected"] == first["credits_assigned"] == 1
    assert first["memory_recalled"] == 1
    assert first["memory_recall_max_similarity"] == 0.7
    assert first["memory_injection_tokens"] == 42
    assert first["reflection_provider_attempts"] == 1
    assert first["reflection_responses"] == 1
    assert first["reflection_messages"] == 1
    assert first["reflection_finish_reason"] == "stop"
    assert first["reflection_turns"] == 1
    assert first["reflection_errors"] == 0
    assert first["provider_attempts"] == 2
    assert first["provider_responses"] == 1
    assert first["recovered_retry_turns"] == 1
    assert first["request_only_attempts"] == 1
    assert first["recovered_request_only_attempts"] == 1
    assert first["response_status_counts"] == {"200": 1}
    assert first["observed_event_span_seconds"] == 18.0
    assert first["pending_tools"] == []
    assert first["tool_timing_seconds"]["run_build"] == {
        "completed": 1,
        "total": 1.0,
        "maximum": 1.0,
    }
    assert first["completed_build_attempts"] == 1
    assert second["status"] == "open"
    assert second["evaluation"]["passed_cases"] is None


def test_collect_run_rejects_unexpected_evaluator_case_count(reporter: Any, tmp_path: Path) -> None:
    evidence = _evidence(tmp_path)
    db = next((evidence / "engine" / "runs").glob("*/events.sqlite"))
    connection = sqlite3.connect(db)
    connection.execute("INSERT INTO episodes VALUES(?,?,?,?,?)", ("ep-3", "mish", 0, 2, "complete"))
    _event(
        connection,
        20,
        "evaluation_completed",
        "ep-3",
        {
            "outcome": {
                "failure_class": "effective_failure",
                "task_metrics": {"total_cases": 40.0, "passed_cases": 0.0},
                "per_case_results": [
                    {"case_id": f"duplicate-source-{index}", "status": "fail"}
                    for index in range(40)
                ],
            }
        },
    )
    connection.commit()
    connection.close()

    report = reporter.collect_run("qwen-b", evidence)
    third = report["episodes"][2]
    assert report["completed_episodes"] == 2
    assert report["valid_evaluator_episodes"] == 1
    assert report["evaluable_episodes"] == 1
    assert report["invalid_evaluator_episodes"] == 1
    assert third["evaluation"]["report_count"] == 1
    assert third["evaluation"]["valid_report"] is False
    assert third["evaluation"]["evaluable"] is False
    assert third["evaluation"]["case_count_valid"] is False
    assert third["evaluation"]["invalid_reason"] == "unexpected_case_count"
    assert third["evaluation"]["passed_cases"] == 0
    assert third["evaluation"]["total_cases"] == 40


def test_evaluation_counts_marked_missing_operator_as_zero_of_expected(
    reporter: Any,
) -> None:
    evaluation = reporter._evaluation(
        [
            {
                "outcome": {
                    "failure_class": "effective_failure",
                    "task_metrics": {
                        "total_cases": 20.0,
                        "passed_cases": 0.0,
                        "failed_cases": 20.0,
                        "case_pass_rate": 0.0,
                        "evaluator_reported_total_cases": 0.0,
                        "case_execution_observed": 0.0,
                        "target_operator_exposed": 0.0,
                    },
                    "per_case_results": [],
                }
            }
        ],
        expected_cases=20,
    )

    assert evaluation["valid_report"] is True
    assert evaluation["evaluable"] is True
    assert evaluation["case_count_valid"] is True
    assert evaluation["passed_cases"] == 0
    assert evaluation["total_cases"] == 20
    assert evaluation["failure_class"] == "effective_failure"


def test_evaluation_defaults_to_correctness_qualified_geometric_mean(reporter: Any) -> None:
    evaluation = reporter._evaluation(
        [
            {
                "outcome": {
                    "failure_class": "effective_failure",
                    "task_metrics": {"avg_speedup": 22.75},
                    "per_case_results": [
                        {"case_id": "1", "status": "pass", "metrics": {"speedup": 1.0}},
                        {"case_id": "2", "status": "pass", "metrics": {"speedup": 4.0}},
                        {
                            "case_id": "3",
                            "status": "fail",
                            "metrics": {"speedup": 64.0},
                        },
                        {
                            "case_id": "4",
                            "status": "pass",
                            "metrics": {"speedup": 0.0},
                        },
                    ],
                }
            }
        ],
        expected_cases=4,
    )

    assert evaluation["avg_speedup"] == 22.75
    assert evaluation["geometric_mean_speedup"] == pytest.approx(2.0)
    assert evaluation["speedup_case_count"] == 2


def test_collect_run_uses_frozen_per_task_case_count(reporter: Any, tmp_path: Path) -> None:
    evidence = _evidence(tmp_path)
    (evidence / "provenance.json").write_text(
        json.dumps({"public_case_counts": {"mish": 40}}), encoding="utf-8"
    )
    db = next((evidence / "engine" / "runs").glob("*/events.sqlite"))
    connection = sqlite3.connect(db)
    connection.execute("INSERT INTO episodes VALUES(?,?,?,?,?)", ("ep-3", "mish", 0, 2, "complete"))
    _event(
        connection,
        20,
        "evaluation_completed",
        "ep-3",
        {
            "outcome": {
                "failure_class": "success",
                "task_metrics": {"total_cases": 40.0, "passed_cases": 40.0},
                "per_case_results": [
                    {"case_id": f"mish-{index}", "status": "pass"} for index in range(40)
                ],
            }
        },
    )
    connection.commit()
    connection.close()

    report = reporter.collect_run("qwen-b", evidence)
    third = report["episodes"][2]
    assert report["public_case_counts"] == {"mish": 40}
    assert report["valid_evaluator_episodes"] == 2
    assert report["all_expected_cases_passed"] == 2
    assert third["evaluation"]["expected_cases"] == 40
    assert third["evaluation"]["valid_report"] is True
    assert third["evaluation"]["passed_cases"] == third["evaluation"]["total_cases"] == 40


def test_collect_run_reports_pending_tool_without_calling_it_failed(
    reporter: Any, tmp_path: Path
) -> None:
    evidence = _evidence(tmp_path)
    db = next((evidence / "engine" / "runs").glob("*/events.sqlite"))
    connection = sqlite3.connect(db)
    _event(
        connection,
        20,
        "tool_call",
        "ep-2",
        {"call_id": "pending-build", "tool_name": "run_build", "arguments": {}},
    )
    connection.commit()
    connection.close()

    second = reporter.collect_run("qwen-a", evidence)["episodes"][1]
    assert second["build_attempts"] == 1
    assert second["completed_build_attempts"] == 0
    assert second["build_succeeded"] is False
    assert second["pending_tools"] == [
        {
            "call_id": "pending-build",
            "tool_name": "run_build",
            "started_at": "2026-08-03T00:00:20+00:00",
        }
    ]


def test_collect_run_keeps_interactive_diagnostics_distinct_from_final_evaluator(
    reporter: Any, tmp_path: Path
) -> None:
    evidence = _evidence(tmp_path)
    db = next((evidence / "engine" / "runs").glob("*/events.sqlite"))
    connection = sqlite3.connect(db)
    _event(
        connection,
        20,
        "tool_call",
        "ep-2",
        {"call_id": "correctness", "tool_name": "run_correctness", "arguments": {}},
    )
    _event(
        connection,
        21,
        "tool_result_raw",
        "ep-2",
        {
            "call_id": "correctness",
            "is_error": False,
            "metadata": {"all_passed": True, "infrastructure_error": False},
            "output_text": json.dumps(
                {
                    "passed_cases": 20,
                    "total_cases": 20,
                    "performance_observed": False,
                }
            ),
        },
    )
    connection.commit()
    connection.close()

    second = reporter.collect_run("deepseek-b", evidence)["episodes"][1]
    assert second["status"] == "open"
    assert second["evaluation"]["report_count"] == 0
    assert second["interactive_correctness"] == {
        "attempted": 1,
        "completed": 1,
        "latest": {
            "is_error": False,
            "all_passed": True,
            "infrastructure_error": False,
            "passed_cases": 20,
            "total_cases": 20,
            "performance_observed": False,
        },
    }
    assert second["interactive_performance"] == {
        "attempted": 0,
        "completed": 0,
        "latest": None,
    }


def test_collect_run_requires_one_canonical_database(reporter: Any, tmp_path: Path) -> None:
    with pytest.raises(reporter.ReportError, match="exactly one"):
        reporter.collect_run("missing", tmp_path)
    evidence = _evidence(tmp_path / "multiple")
    extra = evidence / "engine" / "runs" / "run-2"
    extra.mkdir()
    (extra / "events.sqlite").touch()
    with pytest.raises(reporter.ReportError, match="got 2"):
        reporter.collect_run("multiple", evidence)


def test_run_argument_requires_label_and_absolute_path(reporter: Any) -> None:
    assert reporter._run_argument("qwen-a=/tmp/evidence") == ("qwen-a", Path("/tmp/evidence"))
    with pytest.raises(Exception, match="LABEL"):
        reporter._run_argument("/tmp/evidence")
    with pytest.raises(Exception, match="absolute"):
        reporter._run_argument("qwen-a=relative")
