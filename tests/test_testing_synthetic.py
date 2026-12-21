"""Synthetic task suite: snapshot, instances, environment contract."""

from __future__ import annotations

import hashlib

import pytest
from pydantic import ValidationError

from memrl.contracts.task import (
    EpisodeEnvironment,
    FinalizedRawArtifact,
    TaskEvaluation,
    TaskRawArtifact,
    finalize_outcome,
)
from memrl.domain.episode import EpisodeSpec
from memrl.domain.outcome import FailureClass, OutcomeObservation, TaskStatus
from memrl.testing.synthetic import (
    TOOL_EXECUTOR,
    TOOL_NAME,
    SyntheticEnvironment,
    SyntheticInstanceConfig,
    SyntheticTaskConfig,
    SyntheticTaskError,
    SyntheticTaskSuite,
)


def _config() -> SyntheticTaskConfig:
    return SyntheticTaskConfig(
        instances=[
            SyntheticInstanceConfig(
                instance_id="inst-a",
                query_text="compute alpha",
                expected_answer="alpha",
                tool_response="hint: alpha",
            ),
            SyntheticInstanceConfig(
                instance_id="inst-b",
                query_text="compute beta",
                expected_answer="beta",
                mode="effective_failure",
            ),
            SyntheticInstanceConfig(
                instance_id="inst-c",
                query_text="compute gamma",
                expected_answer="gamma",
                mode="infra_error",
            ),
        ]
    )


def _episode(index: int = 0) -> EpisodeSpec:
    return EpisodeSpec(
        run_id="run-1",  # type: ignore[arg-type]
        suite_id="synthetic",  # type: ignore[arg-type]
        instance_id="inst-a",  # type: ignore[arg-type]
        epoch_index=0,
        episode_index=index,
        seed=42,
    )


def _env(instance_id: str = "inst-a", episode_index: int = 0) -> SyntheticEnvironment:
    suite = SyntheticTaskSuite(_config())
    snapshot = suite.snapshot(None)
    instance = next(i for i in suite.list_instances(snapshot) if i.instance_id == instance_id)
    env = suite.create_environment(instance, _episode(episode_index))
    assert isinstance(env, SyntheticEnvironment)
    return env


def test_manifest_declares_determinism() -> None:
    manifest = SyntheticTaskSuite(_config()).manifest
    assert manifest.plugin_id == "synthetic"
    assert manifest.deterministic is True
    assert manifest.replayable is True


def test_snapshot_is_content_addressed_and_stable() -> None:
    suite = SyntheticTaskSuite(_config())
    first = suite.snapshot(None)
    second = SyntheticTaskSuite(_config()).snapshot(None)
    assert first.snapshot_hash == second.snapshot_hash
    assert len(first.snapshot_hash) == 64
    changed = SyntheticTaskSuite(SyntheticTaskConfig(instances=_config().instances[:1])).snapshot(
        None
    )
    assert changed.snapshot_hash != first.snapshot_hash


def test_snapshot_rejects_mismatched_config() -> None:
    suite = SyntheticTaskSuite(_config())
    with pytest.raises(SyntheticTaskError, match="does not match"):
        suite.snapshot({"instances": []})


def test_instances_are_stable_and_ordered() -> None:
    suite = SyntheticTaskSuite(_config())
    instances = suite.list_instances(suite.snapshot(None))
    assert [i.instance_id for i in instances] == ["inst-a", "inst-b", "inst-c"]
    assert [i.ordinal for i in instances] == [0, 1, 2]


def test_empty_expected_answer_rejected() -> None:
    with pytest.raises(ValidationError):
        SyntheticInstanceConfig(instance_id="inst-a", query_text="q", expected_answer="")


def test_duplicate_instance_ids_rejected() -> None:
    dup = SyntheticInstanceConfig(instance_id="inst-a", query_text="q", expected_answer="a")
    with pytest.raises(SyntheticTaskError, match="duplicate instance"):
        SyntheticTaskSuite(SyntheticTaskConfig(instances=[dup, dup]))


def test_prepare_is_idempotent() -> None:
    env = _env()
    first = env.prepare()
    second = env.prepare()
    assert first == second
    assert first.workspace_ref.startswith("synthetic://workspace/")
    assert env.prepared is True


def test_initial_input_contains_query_not_answer() -> None:
    env = _env()
    agent_input = env.initial_agent_input()
    assert len(agent_input.messages) == 1
    message = agent_input.messages[0]
    assert message.role == "user"
    assert message.content == "compute alpha"
    assert "hint" not in message.content


def test_tool_binding_and_idempotent_execution() -> None:
    env = _env()
    bindings = env.tool_bindings()
    assert len(bindings) == 1
    assert bindings[0].spec.name == TOOL_NAME
    assert bindings[0].executor == TOOL_EXECUTOR

    first = env.execute_tool(TOOL_EXECUTOR, {"query": "alpha"}, operation_id="op-1")
    assert first.output_text == "hint: alpha"
    second = env.execute_tool(TOOL_EXECUTOR, {"query": "alpha"}, operation_id="op-1")
    assert second is first  # cached, not re-executed
    assert env.tool_call_count == 1
    with pytest.raises(SyntheticTaskError, match="different arguments"):
        env.execute_tool(TOOL_EXECUTOR, {"query": "changed"}, operation_id="op-1")


def test_unknown_executor_fails_closed() -> None:
    env = _env()
    with pytest.raises(SyntheticTaskError, match="unknown tool executor"):
        env.execute_tool("other.exec", {}, operation_id="op-9")


def test_environment_satisfies_protocol() -> None:
    assert isinstance(_env(), EpisodeEnvironment)


def _result(text: str, instance_id: str = "inst-a", episode_index: int = 0) -> object:
    from memrl.contracts.runtime import AgentResult
    from memrl.experiment.scheduler import stable_id

    return AgentResult(
        episode_id=stable_id("episode", "run-1", 0, instance_id, episode_index),
        final_text=text,
        num_turns=1,
        finish_reason="stop",
    )


def _finalize(evaluation: TaskEvaluation) -> OutcomeObservation:
    """Finalize a draft with content hashes (mirrors the engine's CAS binding)."""
    raws = [
        FinalizedRawArtifact(
            case_id=raw.case_id,
            sha256=hashlib.sha256(raw.body_bytes()).hexdigest(),
        )
        for raw in evaluation.raw_artifacts
    ]
    return finalize_outcome(evaluation.draft, raws)


def _outcome(
    text: str, instance_id: str = "inst-a", episode_index: int = 0, op: str = "op:eval"
) -> OutcomeObservation:
    return _finalize(
        _env(instance_id, episode_index).evaluate(
            _result(text, instance_id, episode_index), operation_id=op
        )
    )  # type: ignore[arg-type]


def test_evaluate_returns_draft_and_raw_artifacts() -> None:
    evaluation = _env().evaluate(_result("the answer is alpha"), operation_id="op:eval")  # type: ignore[arg-type]
    assert isinstance(evaluation, TaskEvaluation)
    assert evaluation.draft.task_status is TaskStatus.PASS
    assert evaluation.draft.failure_class is FailureClass.SUCCESS
    # Raw evidence is mandatory and decodable; one case-bound + one episode-level.
    assert len(evaluation.raw_artifacts) == 2
    case_raw = next(r for r in evaluation.raw_artifacts if r.case_id == "case-1")
    assert b"case-1" in case_raw.body_bytes()
    assert any(r.case_id is None for r in evaluation.raw_artifacts)


def test_task_evaluation_raw_contract_rejects_missing_or_corrupt_evidence() -> None:
    evaluation = _env().evaluate(_result("alpha"), operation_id="op:eval")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        TaskEvaluation(draft=evaluation.draft, raw_artifacts=[])
    with pytest.raises(ValidationError):
        TaskRawArtifact(
            body_base64="not-base64%%",
            artifact_schema="synthetic/raw/v1",
            producer="synthetic",
        )


def test_finalize_outcome_rejects_invalid_case_bindings() -> None:
    evaluation = _env().evaluate(_result("alpha"), operation_id="op:eval")  # type: ignore[arg-type]
    draft = evaluation.draft
    case_raw = FinalizedRawArtifact(case_id="case-1", sha256="1" * 64)

    with pytest.raises(ValueError, match="at least one"):
        finalize_outcome(draft, [])
    with pytest.raises(ValueError, match="multiple raw artifacts"):
        finalize_outcome(
            draft,
            [case_raw, FinalizedRawArtifact(case_id="case-1", sha256="2" * 64)],
        )
    with pytest.raises(ValueError, match="undeclared case"):
        finalize_outcome(draft, [FinalizedRawArtifact(case_id="unknown", sha256="3" * 64)])

    preset_case = draft.per_case_results[0].model_copy(update={"raw_artifact_hash": "4" * 64})
    preset_draft = draft.model_copy(update={"per_case_results": [preset_case]})
    with pytest.raises(ValueError, match="only the finalizer"):
        finalize_outcome(preset_draft, [case_raw])


def test_finalized_outcome_identity_is_deterministic_and_order_sensitive() -> None:
    evaluation = _env().evaluate(_result("alpha"), operation_id="op:eval")  # type: ignore[arg-type]
    raws = [
        FinalizedRawArtifact(
            case_id=raw.case_id,
            sha256=hashlib.sha256(raw.body_bytes()).hexdigest(),
        )
        for raw in evaluation.raw_artifacts
    ]
    first = finalize_outcome(evaluation.draft, raws)
    assert finalize_outcome(evaluation.draft, raws).outcome_ref == first.outcome_ref
    assert finalize_outcome(evaluation.draft, list(reversed(raws))).outcome_ref != first.outcome_ref


def test_evaluate_is_idempotent_by_operation_id() -> None:
    env = _env()
    first = env.evaluate(_result("alpha"), operation_id="op:eval")  # type: ignore[arg-type]
    second = env.evaluate(_result("alpha"), operation_id="op:eval")  # type: ignore[arg-type]
    assert first == second
    with pytest.raises(SyntheticTaskError, match="different result"):
        env.evaluate(_result("DIFFERENT"), operation_id="op:eval")  # type: ignore[arg-type]


def test_evaluate_success() -> None:
    outcome = _outcome("the answer is alpha")
    assert outcome.task_status is TaskStatus.PASS
    assert outcome.failure_class is FailureClass.SUCCESS
    assert outcome.task_metrics["accuracy"] == 1.0
    assert len(outcome.per_case_results) == 1
    # The case-bound raw hash is bound by the finalizer.
    assert outcome.per_case_results[0].raw_artifact_hash is not None
    assert len(outcome.raw_artifact_hashes) == 2


def test_evaluate_effective_failure_on_wrong_answer() -> None:
    outcome = _outcome("wrong")
    assert outcome.task_status is TaskStatus.FAIL
    assert outcome.failure_class is FailureClass.EFFECTIVE_FAILURE
    assert outcome.failure_evidence is not None


def test_effective_failure_mode_fails_even_with_expected_answer() -> None:
    outcome = _outcome("beta", "inst-b")
    assert outcome.failure_class is FailureClass.EFFECTIVE_FAILURE
    assert outcome.task_status is TaskStatus.FAIL


def test_evaluate_infra_mode() -> None:
    outcome = _outcome("gamma", "inst-c")
    assert outcome.failure_class is FailureClass.INFRASTRUCTURE_ERROR
    assert outcome.task_status is TaskStatus.FAIL


def test_outcome_ref_deterministic_and_episode_scoped() -> None:
    first = _outcome("alpha")
    second = _outcome("alpha")
    assert first.outcome_ref == second.outcome_ref
    other_episode = _outcome("alpha", episode_index=1)
    assert other_episode.outcome_ref != first.outcome_ref


def test_result_episode_mismatch_fails_closed() -> None:
    with pytest.raises(SyntheticTaskError, match="episode mismatch"):
        _env().evaluate(_result("alpha", episode_index=1), operation_id="op:eval")  # type: ignore[arg-type]


def test_case_evidence_text_deterministic() -> None:
    env = _env()
    result = _result("alpha")
    assert env.case_evidence_text(result) == env.case_evidence_text(result)  # type: ignore[arg-type]
    assert "inst-a" in env.case_evidence_text(result)  # type: ignore[arg-type]


def test_classify_infrastructure_error() -> None:
    from memrl.contracts.task import RawFailure

    env = _env()
    assert (
        env.classify_infrastructure_error(RawFailure(stage="infra.npu", message="busy"))
        is FailureClass.INFRASTRUCTURE_ERROR
    )
    assert (
        env.classify_infrastructure_error(RawFailure(stage="agent", message="bad code"))
        is FailureClass.EFFECTIVE_FAILURE
    )
    infra_env = _env("inst-c")
    assert (
        infra_env.classify_infrastructure_error(RawFailure(stage="agent", message="x"))
        is FailureClass.INFRASTRUCTURE_ERROR
    )


def test_leakage_policy_declared() -> None:
    policy = _env().leakage_policy()
    assert policy.allow_static_knowledge is False
    assert any("golden" in pattern for pattern in policy.forbidden_path_patterns)


def test_close_is_repeatable() -> None:
    env = _env()
    env.close()
    env.close()
    assert env.closed is True


def test_aggregate_metrics() -> None:
    suite = SyntheticTaskSuite(_config())
    outcomes = [
        _outcome("alpha"),
        _outcome("wrong", "inst-b"),
        _outcome("gamma", "inst-c"),
    ]
    metrics = suite.aggregate(outcomes)
    assert metrics["episodes"] == 3.0
    assert metrics["successes"] == 1.0
    assert metrics["effective_failures"] == 1.0
    assert metrics["infrastructure_errors"] == 1.0
    assert metrics["success_rate"] == 1.0 / 3.0
    assert suite.aggregate([]) == {"episodes": 0.0, "success_rate": 0.0}
