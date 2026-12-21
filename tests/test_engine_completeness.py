"""Log completeness validator: pass and each INVALID_LOG trigger."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from conftest import fake_hash
from memrl.engine.completeness import EpisodeEvidence, validate_episode_completeness

_REQ = fake_hash("assembled-request")
_RAW_REQ = fake_hash("raw-request-1")
_RAW_RESP_TERMINAL = fake_hash("raw-response-terminal")
_PROVIDER_TIMEOUT = fake_hash("provider-timeout")
_TOOL_RAW = fake_hash("tool-raw-1")
_OUTCOME = fake_hash("outcome-raw")
_MEMORY = fake_hash("memory-context")
_COMPACTION = fake_hash("compaction-summary")


def _complete() -> EpisodeEvidence:
    return EpisodeEvidence(
        episode_id="ep-1",
        assembled_request_artifact=_REQ,
        raw_request_artifacts=[_RAW_REQ],
        terminal_response_artifacts=[_RAW_RESP_TERMINAL],
        finished_results=1,
        compactions_started=1,
        compactions_completed=1,
        compaction_summary_artifacts=[_COMPACTION],
        tool_call_ids=["ep-1:tool:1", "ep-1:tool:2"],
        tool_result_ids=["ep-1:tool:1", "ep-1:tool:2"],
        tool_result_artifacts=[_TOOL_RAW, fake_hash("tool-raw-2")],
        outcome_artifact_hashes=[_OUTCOME],
        memory_context_artifact=_MEMORY,
        require_raw_transport=True,
    )


def _all_hashes() -> set[str]:
    evidence = _complete()
    return {
        _REQ,
        _MEMORY,
        *evidence.raw_request_artifacts,
        *evidence.terminal_response_artifacts,
        *evidence.compaction_summary_artifacts,
        *evidence.tool_result_artifacts,
        *evidence.outcome_artifact_hashes,
    }


def test_complete_evidence_passes() -> None:
    report = validate_episode_completeness(_complete())
    assert report.ok
    assert report.issues == []


def test_artifact_probe_verifies_every_referenced_hash() -> None:
    existing = _all_hashes()
    report = validate_episode_completeness(_complete(), artifact_exists=lambda s: s in existing)
    assert report.ok
    for missing in sorted(existing):
        report = validate_episode_completeness(
            _complete(), artifact_exists=lambda s, m=missing: s != m
        )
        assert not report.ok, f"missing {missing} must be detected"
        assert any(missing in issue for issue in report.issues)


def test_missing_assembled_request_is_invalid() -> None:
    evidence = _complete().model_copy(update={"assembled_request_artifact": None})
    report = validate_episode_completeness(evidence)
    assert not report.ok
    assert any("assembled agent request" in issue for issue in report.issues)


def test_missing_raw_request_artifact_is_invalid_when_required() -> None:
    evidence = _complete().model_copy(update={"raw_request_artifacts": []})
    report = validate_episode_completeness(evidence)
    assert not report.ok
    assert any("raw provider request" in issue for issue in report.issues)


def test_missing_terminal_response_artifact_is_invalid_when_required() -> None:
    evidence = _complete().model_copy(update={"terminal_response_artifacts": []})
    report = validate_episode_completeness(evidence)
    assert not report.ok
    assert any("terminal raw provider response" in issue for issue in report.issues)


def test_provider_timeout_is_valid_terminal_transport_evidence() -> None:
    evidence = _complete().model_copy(
        update={
            "terminal_response_artifacts": [],
            "provider_timeout_artifacts": [_PROVIDER_TIMEOUT],
        }
    )
    existing = _all_hashes() - {_RAW_RESP_TERMINAL} | {_PROVIDER_TIMEOUT}
    assert validate_episode_completeness(
        evidence, artifact_exists=lambda sha256: sha256 in existing
    ).ok


def test_raw_transport_not_required_allows_missing_raw_artifacts() -> None:
    evidence = _complete().model_copy(
        update={
            "raw_request_artifacts": [],
            "terminal_response_artifacts": [],
            "require_raw_transport": False,
        }
    )
    assert validate_episode_completeness(evidence).ok


def test_finished_result_count_must_be_exactly_one() -> None:
    zero = validate_episode_completeness(_complete().model_copy(update={"finished_results": 0}))
    assert not zero.ok
    two = validate_episode_completeness(_complete().model_copy(update={"finished_results": 2}))
    assert not two.ok


def test_compaction_requires_matching_completion_and_summary_artifact() -> None:
    missing_completion = _complete().model_copy(update={"compactions_completed": 0})
    report = validate_episode_completeness(missing_completion)
    assert not report.ok
    assert any("starts/completions" in issue for issue in report.issues)
    missing_summary = _complete().model_copy(update={"compaction_summary_artifacts": []})
    report = validate_episode_completeness(missing_summary)
    assert not report.ok
    assert any("summary artifact" in issue for issue in report.issues)
    failed = _complete().model_copy(update={"compactions_failed": 1})
    assert not validate_episode_completeness(failed).ok


def test_unpaired_tool_events_are_invalid() -> None:
    missing_result = _complete().model_copy(
        update={"tool_result_ids": ["ep-1:tool:1"], "tool_result_artifacts": [_TOOL_RAW]}
    )
    report = validate_episode_completeness(missing_result)
    assert not report.ok
    assert any("without results" in issue for issue in report.issues)

    orphan = _complete().model_copy(
        update={
            "tool_result_ids": ["ep-1:tool:1", "ep-1:tool:2", "ep-1:tool:9"],
            "tool_result_artifacts": [_TOOL_RAW, fake_hash("tool-raw-2"), fake_hash("t9")],
        }
    )
    report2 = validate_episode_completeness(orphan)
    assert not report2.ok
    assert any("without calls" in issue for issue in report2.issues)


def test_tool_result_artifact_per_result_is_required() -> None:
    evidence = _complete().model_copy(update={"tool_result_artifacts": [_TOOL_RAW]})
    report = validate_episode_completeness(evidence)
    assert not report.ok
    assert any("one raw artifact per tool result" in issue for issue in report.issues)


def test_duplicate_tool_ids_are_invalid() -> None:
    dup = _complete().model_copy(update={"tool_call_ids": ["ep-1:tool:1", "ep-1:tool:1"]})
    assert not validate_episode_completeness(dup).ok


def test_missing_outcome_artifacts_are_invalid() -> None:
    evidence = _complete().model_copy(update={"outcome_artifact_hashes": []})
    report = validate_episode_completeness(evidence)
    assert not report.ok
    assert any("outcome raw artifacts" in issue for issue in report.issues)


def test_missing_memory_context_is_invalid() -> None:
    evidence = _complete().model_copy(update={"memory_context_artifact": None})
    report = validate_episode_completeness(evidence)
    assert not report.ok
    assert any("memory context" in issue for issue in report.issues)


def test_multiple_issues_are_all_reported() -> None:
    evidence = EpisodeEvidence(episode_id="ep-1")
    report = validate_episode_completeness(evidence)
    assert not report.ok
    assert len(report.issues) >= 5


def test_artifact_hash_requires_lowercase_hex() -> None:
    with pytest.raises(ValidationError):
        EpisodeEvidence.model_validate(
            _complete().model_dump() | {"assembled_request_artifact": "z" * 64}
        )
