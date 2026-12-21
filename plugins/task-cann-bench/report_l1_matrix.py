#!/usr/bin/env python3
"""Read-only layered collector for sharded CANN L1 experiment evidence.

The collector never opens the framework store adapter because that adapter may
initialize schema state. It uses SQLite ``mode=ro`` and emits one JSON document
to stdout. Partial runs are first-class: an open Episode, a missing evaluator
and a valid zero-pass evaluator remain distinguishable.
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


class ReportError(ValueError):
    """Evidence is absent, ambiguous or structurally invalid."""


def _object(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ReportError(f"{field} must be an object")
    return value


def _payload(raw: str, event_type: str) -> dict[str, Any]:
    try:
        return _object(json.loads(raw), f"{event_type} payload")
    except json.JSONDecodeError as exc:
        raise ReportError(f"{event_type} payload is not valid JSON") from exc


def _duration_seconds(started_at: str, finished_at: str) -> float:
    try:
        start = datetime.fromisoformat(started_at.replace("Z", "+00:00"))
        finish = datetime.fromisoformat(finished_at.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ReportError("tool event wall_time is not valid ISO-8601") from exc
    duration = (finish - start).total_seconds()
    if duration < 0:
        raise ReportError("tool result precedes its call")
    return duration


def _provider_turn(request_id: object, attempt: object) -> tuple[str, int] | None:
    if not isinstance(request_id, str) or not isinstance(attempt, int) or attempt < 1:
        return None
    marker = ":attempt:"
    prefix, separator, raw_attempt = request_id.rpartition(marker)
    if not separator or not prefix or raw_attempt != str(attempt):
        return None
    return prefix, attempt


def _interactive_diagnostic(
    tool_name: str,
    tool_names: dict[str, str],
    tool_results: list[dict[str, Any]],
) -> dict[str, Any]:
    attempted = sum(name == tool_name for name in tool_names.values())
    completed = [
        result for result in tool_results if tool_names.get(str(result.get("call_id"))) == tool_name
    ]
    if not completed:
        return {"attempted": attempted, "completed": 0, "latest": None}
    latest = completed[-1]
    metadata = latest.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    visible: dict[str, Any] = {}
    output_text = latest.get("output_text")
    if isinstance(output_text, str):
        try:
            parsed = json.loads(output_text)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            visible = parsed
    return {
        "attempted": attempted,
        "completed": len(completed),
        "latest": {
            "is_error": bool(latest.get("is_error")),
            "all_passed": metadata.get("all_passed"),
            "infrastructure_error": metadata.get("infrastructure_error"),
            "passed_cases": visible.get("passed_cases"),
            "total_cases": visible.get("total_cases"),
            "performance_observed": visible.get("performance_observed"),
        },
    }


def _run_db(evidence: Path) -> Path:
    candidates = sorted((evidence / "engine" / "runs").glob("*/events.sqlite"))
    if len(candidates) != 1:
        raise ReportError(
            f"{evidence}: expected exactly one canonical events.sqlite, got {len(candidates)}"
        )
    return candidates[0]


def _public_case_counts(evidence: Path) -> dict[str, int]:
    """Read the frozen per-Task denominator when provenance provides it.

    Older evidence did not always persist this projection, so callers retain a
    CLI fallback for those historical runs. A present projection is a Task
    contract, however, and must be structurally valid rather than silently
    replaced with a global default.
    """
    provenance = evidence / "provenance.json"
    if not provenance.is_file():
        return {}
    try:
        document = _object(json.loads(provenance.read_text(encoding="utf-8")), "provenance")
    except json.JSONDecodeError as exc:
        raise ReportError(f"{provenance}: invalid JSON") from exc
    raw = document.get("public_case_counts")
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ReportError(f"{provenance}: public_case_counts must be an object")
    counts: dict[str, int] = {}
    for instance, count in raw.items():
        if not isinstance(instance, str) or not instance:
            raise ReportError(f"{provenance}: public_case_counts key must be non-empty text")
        if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
            raise ReportError(f"{provenance}: public_case_counts[{instance!r}] must be positive")
        counts[instance] = count
    return counts


def _geometric_mean_speedup(cases: list[Any]) -> tuple[float | None, int]:
    """Return the correctness-qualified geometric mean of per-case speedups.

    ``avg_speedup`` is retained verbatim from the evaluator for compatibility,
    but it is an arithmetic mean and therefore is not the default comparison
    metric.  A performance ratio belongs in the headline only when its case
    passed correctness and exposes a finite, strictly positive speedup.
    """
    logs: list[float] = []
    for case in cases:
        if not isinstance(case, dict) or str(case.get("status")) != "pass":
            continue
        raw_metrics = case.get("metrics")
        metrics = raw_metrics if isinstance(raw_metrics, dict) else case
        raw_speedup = metrics.get("speedup")
        if (
            not isinstance(raw_speedup, (int, float))
            or isinstance(raw_speedup, bool)
            or not math.isfinite(float(raw_speedup))
            or float(raw_speedup) <= 0
        ):
            continue
        logs.append(math.log(float(raw_speedup)))
    if not logs:
        return None, 0
    return math.exp(math.fsum(logs) / len(logs)), len(logs)


def _evaluation(payloads: list[dict[str, Any]], *, expected_cases: int) -> dict[str, Any]:
    if not payloads:
        return {
            "report_count": 0,
            "valid_report": False,
            "evaluable": False,
            "expected_cases": expected_cases,
            "case_count_valid": None,
            "invalid_reason": None,
            "passed_cases": None,
            "total_cases": None,
            "avg_speedup": None,
            "geometric_mean_speedup": None,
            "speedup_case_count": 0,
            "operator_score": None,
            "failure_class": None,
        }
    if len(payloads) != 1:
        return {
            "report_count": len(payloads),
            "valid_report": False,
            "evaluable": False,
            "expected_cases": expected_cases,
            "case_count_valid": False,
            "invalid_reason": "multiple_evaluation_events",
            "passed_cases": None,
            "total_cases": None,
            "avg_speedup": None,
            "geometric_mean_speedup": None,
            "speedup_case_count": 0,
            "operator_score": None,
            "failure_class": "invalid_multiple_evaluations",
        }
    outcome = _object(payloads[0].get("outcome"), "evaluation outcome")
    metrics = _object(outcome.get("task_metrics", {}), "evaluation task_metrics")
    cases = outcome.get("per_case_results", [])
    if not isinstance(cases, list):
        raise ReportError("evaluation per_case_results must be a list")
    passed = sum(
        1 for case in cases if isinstance(case, dict) and str(case.get("status")) == "pass"
    )
    total = len(cases)
    legacy_no_operator_report = total == 0 and outcome.get("failure_class") == "effective_failure"
    normalized_no_operator_report = (
        legacy_no_operator_report
        and metrics.get("target_operator_exposed") == 0.0
        and metrics.get("case_execution_observed") == 0.0
        and metrics.get("evaluator_reported_total_cases") == 0.0
        and metrics.get("passed_cases") == 0.0
        and metrics.get("total_cases") == float(expected_cases)
    )
    case_count_valid = total == expected_cases or legacy_no_operator_report
    evaluable = total == expected_cases or normalized_no_operator_report
    geometric_mean_speedup, speedup_case_count = _geometric_mean_speedup(cases)
    return {
        "report_count": 1,
        "valid_report": case_count_valid,
        "evaluable": evaluable,
        "expected_cases": expected_cases,
        "case_count_valid": case_count_valid,
        "invalid_reason": None if case_count_valid else "unexpected_case_count",
        "passed_cases": 0 if normalized_no_operator_report else (passed if total > 0 else None),
        "total_cases": (
            expected_cases if normalized_no_operator_report else (total if total > 0 else None)
        ),
        "avg_speedup": metrics.get("avg_speedup"),
        "geometric_mean_speedup": geometric_mean_speedup,
        "speedup_case_count": speedup_case_count,
        "operator_score": metrics.get("operator_score"),
        "failure_class": outcome.get("failure_class"),
    }


def collect_run(
    label: str,
    evidence: Path,
    *,
    planned_episodes: int = 24,
    expected_cases: int = 20,
) -> dict[str, Any]:
    """Collect one model/arm shard without modifying it."""
    if not label:
        raise ReportError("run label must be non-empty")
    if planned_episodes <= 0:
        raise ReportError("planned_episodes must be positive")
    if expected_cases <= 0:
        raise ReportError("expected_cases must be positive")
    public_case_counts = _public_case_counts(evidence)
    db = _run_db(evidence)
    connection = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=5.0)
    try:
        episode_rows = connection.execute(
            "SELECT episode_id, instance_id, epoch_index, episode_index, status "
            "FROM episodes ORDER BY episode_index"
        ).fetchall()
        events_by_episode: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
            lambda: defaultdict(list)
        )
        event_times_by_episode: dict[str, dict[str, list[str]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for event_type, episode_id, wall_time, raw in connection.execute(
            "SELECT event_type, episode_id, wall_time, payload_json FROM events "
            "WHERE episode_id IS NOT NULL ORDER BY seq"
        ):
            episode_key = str(episode_id)
            event_key = str(event_type)
            events_by_episode[episode_key][event_key].append(_payload(str(raw), event_key))
            event_times_by_episode[episode_key][event_key].append(str(wall_time))
        budget_by_episode: dict[str, defaultdict[str, float]] = defaultdict(
            lambda: defaultdict(float)
        )
        for kind, amount, raw in connection.execute(
            "SELECT kind, amount, payload_json FROM budget_events ORDER BY seq"
        ):
            payload = _payload(str(raw), "budget_consumed")
            episode_id = payload.get("episode_id")
            if isinstance(episode_id, str):
                budget_by_episode[episode_id][str(kind)] += float(amount)
    finally:
        connection.close()

    episodes: list[dict[str, Any]] = []
    for episode_id, instance, epoch, index, status in episode_rows:
        episode_key = str(episode_id)
        event_groups = events_by_episode[episode_key]
        event_times = event_times_by_episode[episode_key]
        tool_calls = event_groups.get("tool_call", [])
        tool_call_times = event_times.get("tool_call", [])
        tool_names = {
            str(payload.get("call_id")): str(payload.get("tool_name")) for payload in tool_calls
        }
        call_started_at = {
            str(payload.get("call_id")): wall_time
            for payload, wall_time in zip(tool_calls, tool_call_times, strict=True)
        }
        tool_results = event_groups.get("tool_result_raw", [])
        tool_result_times = event_times.get("tool_result_raw", [])
        completed_call_ids = {str(result.get("call_id")) for result in tool_results}
        pending_tools = [
            {
                "call_id": str(payload.get("call_id")),
                "tool_name": str(payload.get("tool_name")),
                "started_at": call_started_at[str(payload.get("call_id"))],
            }
            for payload in tool_calls
            if str(payload.get("call_id")) not in completed_call_ids
        ]
        durations_by_tool: dict[str, list[float]] = defaultdict(list)
        for result, finished_at in zip(tool_results, tool_result_times, strict=True):
            call_id = str(result.get("call_id"))
            started_at = call_started_at.get(call_id)
            tool_name = tool_names.get(call_id)
            if started_at is not None and tool_name is not None:
                durations_by_tool[tool_name].append(_duration_seconds(started_at, finished_at))
        tool_timing_seconds = {
            tool_name: {
                "completed": len(durations),
                "total": round(sum(durations), 6),
                "maximum": round(max(durations), 6),
            }
            for tool_name, durations in sorted(durations_by_tool.items())
        }
        interactive_correctness = _interactive_diagnostic(
            "run_correctness", tool_names, tool_results
        )
        interactive_performance = _interactive_diagnostic(
            "run_performance", tool_names, tool_results
        )
        successful_builds = 0
        build_calls = sum(tool_name == "run_build" for tool_name in tool_names.values())
        completed_builds = 0
        for result in tool_results:
            if tool_names.get(str(result.get("call_id"))) != "run_build":
                continue
            completed_builds += 1
            if not bool(result.get("is_error")) and str(result.get("output_text", "")).startswith(
                "build exit_code=0"
            ):
                successful_builds += 1
        requests = event_groups.get("agent_request_raw", [])
        responses = event_groups.get("agent_response_raw", [])
        provider_requests = [
            (payload, parsed)
            for payload in requests
            if (parsed := _provider_turn(payload.get("request_id"), payload.get("attempt")))
            is not None
        ]
        provider_responses = [
            (payload, parsed)
            for payload in responses
            if (parsed := _provider_turn(payload.get("request_id"), payload.get("attempt")))
            is not None
        ]
        retry_attempts = sum(
            1 for _payload_record, (_prefix, attempt) in provider_requests if attempt > 1
        )
        response_ids = {str(payload.get("request_id")) for payload, _parsed in provider_responses}
        successful_responses = [
            (prefix, attempt)
            for payload, (prefix, attempt) in provider_responses
            if isinstance(payload.get("status"), int) and 200 <= int(payload["status"]) < 300
        ]
        request_only = [
            (prefix, attempt)
            for payload, (prefix, attempt) in provider_requests
            if str(payload.get("request_id")) not in response_ids
        ]
        recovered_request_only = sum(
            1
            for prefix, attempt in request_only
            if any(
                response_prefix == prefix and response_attempt > attempt
                for response_prefix, response_attempt in successful_responses
            )
        )
        recovered_retry_turns = len(
            {
                prefix
                for prefix, attempt in successful_responses
                if attempt > 1
                and any(
                    request_prefix == prefix and request_attempt < attempt
                    for _payload_record, (request_prefix, request_attempt) in provider_requests
                )
            }
        )
        response_status_counts: dict[str, int] = {}
        for payload, _parsed in provider_responses:
            http_status = payload.get("status")
            if not isinstance(http_status, int):
                continue
            key = str(http_status)
            response_status_counts[key] = response_status_counts.get(key, 0) + 1
        finish = event_groups.get("agent_finished", [])
        outcomes = event_groups.get("outcome_classified", [])
        validation = event_groups.get("log_completeness_validated", [])
        committed = event_groups.get("memories_committed", [])
        committed_count = sum(
            len(payload.get("entries", []))
            for payload in committed
            if isinstance(payload.get("entries", []), list)
        )
        recalled = event_groups.get("candidates_recalled", [])
        recall_candidates = [
            candidate
            for payload in recalled
            for record in [_object(payload.get("record", {}), "recall record")]
            for candidates in [record.get("candidates", [])]
            if isinstance(candidates, list)
            for candidate in candidates
            if isinstance(candidate, dict)
        ]
        recall_similarities = [
            float(candidate["similarity"])
            for candidate in recall_candidates
            if isinstance(candidate.get("similarity"), (int, float))
        ]
        selected = event_groups.get("memories_selected", [])
        selected_count = sum(
            len(record.get("selected", []))
            for payload in selected
            for record in [_object(payload.get("record", {}), "selection record")]
            if isinstance(record.get("selected", []), list)
        )
        contexts = event_groups.get("memory_context_rendered", [])
        injected_count = sum(
            len(record.get("memory_ids", []))
            for payload in contexts
            for record in [_object(payload.get("record", {}), "memory context record")]
            if isinstance(record.get("memory_ids", []), list)
        )
        injection_tokens = sum(
            int(record.get("token_count", 0))
            for payload in contexts
            for record in [_object(payload.get("record", {}), "memory context record")]
            if isinstance(record.get("token_count", 0), int)
        )
        reflection_requests = [
            payload
            for payload in event_groups.get("memory_reflection_request_raw", [])
            if isinstance(payload.get("attempt"), int)
        ]
        reflection_responses = event_groups.get("memory_reflection_response_raw", [])
        reflection_finished = event_groups.get("memory_reflection_finished", [])
        credits = event_groups.get("credits_assigned", [])
        credit_count = sum(
            len(payload.get("credits", []))
            for payload in credits
            if isinstance(payload.get("credits", []), list)
        )
        instance_id = str(instance)
        instance_expected_cases = public_case_counts.get(instance_id, expected_cases)
        evaluation = _evaluation(
            event_groups.get("evaluation_completed", []), expected_cases=instance_expected_cases
        )
        episode_budget = budget_by_episode[episode_key]
        observed_event_times = [
            wall_time for wall_times in event_times.values() for wall_time in wall_times
        ]
        observed_event_span_seconds = (
            _duration_seconds(min(observed_event_times), max(observed_event_times))
            if observed_event_times
            else 0.0
        )
        episodes.append(
            {
                "episode_id": str(episode_id),
                "instance": instance_id,
                "epoch": int(epoch),
                "episode_index": int(index),
                "status": str(status),
                "agent_requests": len(requests),
                "agent_responses": len(responses),
                "provider_attempts": len(provider_requests),
                "provider_responses": len(provider_responses),
                "retry_attempts": retry_attempts,
                "recovered_retry_turns": recovered_retry_turns,
                "request_only_attempts": len(request_only),
                "recovered_request_only_attempts": recovered_request_only,
                "response_status_counts": response_status_counts,
                "tool_calls": len(tool_calls),
                "pending_tools": pending_tools,
                "tool_timing_seconds": tool_timing_seconds,
                "interactive_correctness": interactive_correctness,
                "interactive_performance": interactive_performance,
                "build_attempts": build_calls,
                "completed_build_attempts": completed_builds,
                "build_succeeded": successful_builds > 0,
                "finish_reason": finish[-1].get("finish_reason") if finish else None,
                "agent_turns": finish[-1].get("num_turns") if finish else None,
                "reward": outcomes[-1].get("reward") if outcomes else None,
                "outcome_failure_class": outcomes[-1].get("failure_class") if outcomes else None,
                "log_valid": validation[-1].get("ok") if validation else None,
                "memory_committed": committed_count,
                "memory_recalled": len(recall_candidates),
                "memory_recall_max_similarity": (
                    max(recall_similarities) if recall_similarities else None
                ),
                "memory_selected": selected_count,
                "memory_injected": injected_count,
                "memory_injection_tokens": injection_tokens,
                "credits_assigned": credit_count,
                "utility_updates": len(event_groups.get("utilities_updated", [])),
                "reflection_provider_attempts": len(reflection_requests),
                "reflection_responses": len(reflection_responses),
                "reflection_messages": len(event_groups.get("memory_reflection_message", [])),
                "reflection_finish_reason": (
                    reflection_finished[-1].get("finish_reason") if reflection_finished else None
                ),
                "reflection_turns": (
                    reflection_finished[-1].get("num_turns") if reflection_finished else None
                ),
                "reflection_errors": len(event_groups.get("memory_reflection_error_raw", [])),
                "input_tokens": int(episode_budget.get("input_tokens", 0)),
                "output_tokens": int(episode_budget.get("output_tokens", 0)),
                "wall_time_seconds": episode_budget.get("wall_time_seconds", 0.0),
                "observed_event_span_seconds": observed_event_span_seconds,
                "runtime_errors": len(event_groups.get("runtime_error_raw", [])),
                "infrastructure_errors": len(
                    event_groups.get("infrastructure_error_classified", [])
                ),
                "evaluation": evaluation,
            }
        )

    completed = [episode for episode in episodes if episode["status"] != "open"]
    evaluable = [episode for episode in episodes if episode["evaluation"]["evaluable"]]
    valid_evaluators = [episode for episode in episodes if episode["evaluation"]["valid_report"]]
    return {
        "label": label,
        "evidence": str(evidence),
        "terminal_files": {
            name: (evidence / name).is_file()
            for name in (
                "summary.json",
                "acceptance.json",
                "schedule.json",
                "result.json",
                "SHA256SUMS.sha256",
            )
        },
        "planned_episodes": planned_episodes,
        "public_case_counts": public_case_counts,
        "opened_episodes": len(episodes),
        "completed_episodes": len(completed),
        "valid_evaluator_episodes": len(valid_evaluators),
        "evaluable_episodes": len(evaluable),
        "invalid_evaluator_episodes": sum(
            episode["evaluation"]["invalid_reason"] is not None for episode in episodes
        ),
        "successful_build_episodes": sum(episode["build_succeeded"] for episode in episodes),
        "all_expected_cases_passed": sum(
            episode["evaluation"]["evaluable"]
            and episode["evaluation"]["passed_cases"] == episode["evaluation"]["expected_cases"]
            and episode["evaluation"]["total_cases"] == episode["evaluation"]["expected_cases"]
            for episode in episodes
        ),
        # Compatibility for existing dashboards. It is a count of full Task
        # passes, not an assertion that every Task has exactly twenty cases.
        "twenty_of_twenty": sum(
            episode["evaluation"]["evaluable"]
            and episode["evaluation"]["passed_cases"] == episode["evaluation"]["expected_cases"]
            and episode["evaluation"]["total_cases"] == episode["evaluation"]["expected_cases"]
            for episode in episodes
        ),
        "retry_attempts": sum(episode["retry_attempts"] for episode in episodes),
        "provider_attempts": sum(episode["provider_attempts"] for episode in episodes),
        "provider_responses": sum(episode["provider_responses"] for episode in episodes),
        "recovered_retry_turns": sum(episode["recovered_retry_turns"] for episode in episodes),
        "request_only_attempts": sum(episode["request_only_attempts"] for episode in episodes),
        "recovered_request_only_attempts": sum(
            episode["recovered_request_only_attempts"] for episode in episodes
        ),
        "response_status_counts": {
            status: sum(episode["response_status_counts"].get(status, 0) for episode in episodes)
            for status in sorted(
                {status for episode in episodes for status in episode["response_status_counts"]}
            )
        },
        "infrastructure_error_episodes": sum(
            episode["status"] == "infra_error" for episode in episodes
        ),
        "input_tokens": sum(episode["input_tokens"] for episode in episodes),
        "output_tokens": sum(episode["output_tokens"] for episode in episodes),
        "wall_time_seconds": sum(episode["wall_time_seconds"] for episode in episodes),
        "observed_event_span_seconds": sum(
            episode["observed_event_span_seconds"] for episode in episodes
        ),
        "status_counts": {
            episode_status: sum(episode["status"] == episode_status for episode in episodes)
            for episode_status in sorted({episode["status"] for episode in episodes})
        },
        "episodes": episodes,
    }


def _run_argument(value: str) -> tuple[str, Path]:
    label, separator, raw_path = value.partition("=")
    if not separator or not label or not raw_path:
        raise argparse.ArgumentTypeError("--run must be LABEL=/absolute/evidence/path")
    path = Path(raw_path)
    if not path.is_absolute():
        raise argparse.ArgumentTypeError("--run evidence path must be absolute")
    return label, path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", type=_run_argument, required=True)
    parser.add_argument("--planned-per-run", type=int, default=24)
    parser.add_argument(
        "--expected-cases",
        type=int,
        default=20,
        help="fallback only when a run's provenance lacks public_case_counts",
    )
    args = parser.parse_args(argv)
    labels = [label for label, _path in args.run]
    if len(set(labels)) != len(labels):
        parser.error("--run labels must be unique")
    document = {
        "schema_version": 1,
        "runs": [
            collect_run(
                label,
                path,
                planned_episodes=args.planned_per_run,
                expected_cases=args.expected_cases,
            )
            for label, path in args.run
        ],
    }
    print(json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
