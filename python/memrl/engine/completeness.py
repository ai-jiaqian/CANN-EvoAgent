"""Log completeness validation (architecture sections 11 and 14).

Before any Credit, Utility or Memory mutation, the engine must prove the
episode's evidence is complete. Missing or inconsistent evidence closes the
episode as ``INVALID_LOG``: no Memory write, no Utility update, excluded
from primary statistics. This module is a pure validator; the runner
collects the evidence.

Evidence is artifact-hash based, not count based: the runner records the
CAS sha256 of every persisted artifact (assembled request, raw provider
requests, terminal raw provider responses, tool raw outputs, outcome
payloads, injected memory context) and the validator verifies presence and,
when an ``artifact_exists`` probe is supplied, that every referenced hash
is actually registered in the CAS.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated, Literal

from pydantic import Field

from memrl.domain.base import DOMAIN_SCHEMA_VERSION, StrictModel

#: A sha256 hex digest (CAS address).
ArtifactHash = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class EpisodeEvidence(StrictModel):
    """Evidence collected for one episode before mutation is allowed.

    Hashes and identifiers refer to canonical events/artifacts already
    persisted for the episode; artifact hashes are verified against the CAS
    when an ``artifact_exists`` probe is supplied to the validator.
    ``terminal_response_artifacts`` contains only artifacts of raw provider
    response events flagged ``final=True`` — a response stream that ended
    without its terminal event contributes nothing here.
    """

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    episode_id: str = Field(min_length=1)
    assembled_request_artifact: ArtifactHash | None = None
    raw_request_artifacts: list[ArtifactHash] = Field(default_factory=list)
    terminal_response_artifacts: list[ArtifactHash] = Field(default_factory=list)
    provider_timeout_artifacts: list[ArtifactHash] = Field(default_factory=list)
    finished_results: int = Field(default=0, ge=0)
    compactions_started: int = Field(default=0, ge=0)
    compactions_completed: int = Field(default=0, ge=0)
    compactions_failed: int = Field(default=0, ge=0)
    compaction_summary_artifacts: list[ArtifactHash] = Field(default_factory=list)
    tool_call_ids: list[str] = Field(default_factory=list)
    tool_result_ids: list[str] = Field(default_factory=list)
    tool_result_artifacts: list[ArtifactHash] = Field(default_factory=list)
    outcome_artifact_hashes: list[ArtifactHash] = Field(default_factory=list)
    memory_context_artifact: ArtifactHash | None = None
    require_raw_transport: bool = True


class CompletenessReport(StrictModel):
    """Result of validating one episode's evidence."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    ok: bool
    issues: list[str] = Field(default_factory=list)


def validate_episode_completeness(
    evidence: EpisodeEvidence,
    *,
    artifact_exists: Callable[[str], bool] | None = None,
) -> CompletenessReport:
    """Validate episode evidence; an empty issue list means complete.

    Checks: assembled request persisted; at least one raw provider request
    artifact and at least one *terminal* raw provider response artifact
    when the run requires raw transport logging; exactly one finished
    result; tool calls and results pair exactly by call id with one raw
    artifact per result; outcome raw artifacts present; final injected
    memory text persisted; every referenced artifact hash exists in the CAS
    when a probe is supplied.
    """
    issues: list[str] = []

    if evidence.assembled_request_artifact is None:
        issues.append("missing assembled agent request artifact")
    if evidence.require_raw_transport:
        if not evidence.raw_request_artifacts:
            issues.append("missing raw provider request artifact")
        if not evidence.terminal_response_artifacts and not evidence.provider_timeout_artifacts:
            issues.append("missing terminal raw provider response or timeout artifact")
    if evidence.finished_results != 1:
        issues.append(f"expected exactly one finished result, got {evidence.finished_results}")
    if evidence.compactions_started != evidence.compactions_completed:
        issues.append(
            "compaction starts/completions disagree: "
            f"{evidence.compactions_started}/{evidence.compactions_completed}"
        )
    if evidence.compactions_failed:
        issues.append(f"episode contains {evidence.compactions_failed} failed compaction(s)")
    if len(evidence.compaction_summary_artifacts) != evidence.compactions_completed:
        issues.append(
            "expected one summary artifact per completed compaction, got "
            f"{len(evidence.compaction_summary_artifacts)} for "
            f"{evidence.compactions_completed} completions"
        )

    call_ids = evidence.tool_call_ids
    result_ids = evidence.tool_result_ids
    if len(set(call_ids)) != len(call_ids):
        issues.append("duplicate tool call ids")
    if len(set(result_ids)) != len(result_ids):
        issues.append("duplicate tool result ids")
    missing_results = sorted(set(call_ids) - set(result_ids))
    orphan_results = sorted(set(result_ids) - set(call_ids))
    if missing_results:
        issues.append(f"tool calls without results: {missing_results}")
    if orphan_results:
        issues.append(f"tool results without calls: {orphan_results}")
    if len(evidence.tool_result_artifacts) != len(result_ids):
        issues.append(
            f"expected one raw artifact per tool result, got "
            f"{len(evidence.tool_result_artifacts)} artifacts for {len(result_ids)} results"
        )

    if not evidence.outcome_artifact_hashes:
        issues.append("missing outcome raw artifacts")
    if evidence.memory_context_artifact is None:
        issues.append("missing persisted memory context artifact")

    if artifact_exists is not None:
        referenced = [
            *([evidence.assembled_request_artifact] if evidence.assembled_request_artifact else []),
            *evidence.raw_request_artifacts,
            *evidence.terminal_response_artifacts,
            *evidence.provider_timeout_artifacts,
            *evidence.compaction_summary_artifacts,
            *evidence.tool_result_artifacts,
            *evidence.outcome_artifact_hashes,
            *([evidence.memory_context_artifact] if evidence.memory_context_artifact else []),
        ]
        for sha256 in referenced:
            if not artifact_exists(sha256):
                issues.append(f"referenced artifact missing from CAS: {sha256}")

    return CompletenessReport(ok=not issues, issues=issues)


def validate_budget_terminal_completeness(
    evidence: EpisodeEvidence,
    *,
    artifact_exists: Callable[[str], bool] | None = None,
) -> CompletenessReport:
    """Validate evidence for budget-terminal (partial-transcript) memory.

    A budget-exhausted episode legitimately lacks the single finished Agent
    result and the evaluator outcome artifacts, so the full validator would
    always reject it. For a capsule built from the durable partial
    transcript the non-negotiable invariants are the assembled request,
    raw provider transport evidence, exact tool call/result pairing with
    one raw artifact per result, compaction bookkeeping agreement, and the
    persisted injected memory context.
    """
    issues: list[str] = []
    if evidence.assembled_request_artifact is None:
        issues.append("missing assembled agent request artifact")
    if evidence.require_raw_transport:
        if not evidence.raw_request_artifacts:
            issues.append("missing raw provider request artifact")
        if not evidence.terminal_response_artifacts and not evidence.provider_timeout_artifacts:
            issues.append("missing terminal raw provider response or timeout artifact")
    if evidence.compactions_started != evidence.compactions_completed:
        issues.append(
            "compaction starts/completions disagree: "
            f"{evidence.compactions_started}/{evidence.compactions_completed}"
        )
    if evidence.compactions_failed:
        issues.append(f"episode contains {evidence.compactions_failed} failed compaction(s)")
    if len(evidence.compaction_summary_artifacts) != evidence.compactions_completed:
        issues.append(
            "expected one summary artifact per completed compaction, got "
            f"{len(evidence.compaction_summary_artifacts)} for "
            f"{evidence.compactions_completed} completions"
        )
    call_ids = evidence.tool_call_ids
    result_ids = evidence.tool_result_ids
    if len(set(call_ids)) != len(call_ids):
        issues.append("duplicate tool call ids")
    if len(set(result_ids)) != len(result_ids):
        issues.append("duplicate tool result ids")
    missing_results = sorted(set(call_ids) - set(result_ids))
    orphan_results = sorted(set(result_ids) - set(call_ids))
    if missing_results:
        issues.append(f"tool calls without results: {missing_results}")
    if orphan_results:
        issues.append(f"tool results without calls: {orphan_results}")
    if len(evidence.tool_result_artifacts) != len(result_ids):
        issues.append(
            f"expected one raw artifact per tool result, got "
            f"{len(evidence.tool_result_artifacts)} artifacts for {len(result_ids)} results"
        )
    if evidence.memory_context_artifact is None:
        issues.append("missing persisted memory context artifact")
    if artifact_exists is not None:
        referenced = [
            *([evidence.assembled_request_artifact] if evidence.assembled_request_artifact else []),
            *evidence.raw_request_artifacts,
            *evidence.terminal_response_artifacts,
            *evidence.provider_timeout_artifacts,
            *evidence.compaction_summary_artifacts,
            *evidence.tool_result_artifacts,
            *([evidence.memory_context_artifact] if evidence.memory_context_artifact else []),
        ]
        for sha256 in referenced:
            if not artifact_exists(sha256):
                issues.append(f"referenced artifact missing from CAS: {sha256}")
    return CompletenessReport(ok=not issues, issues=issues)
