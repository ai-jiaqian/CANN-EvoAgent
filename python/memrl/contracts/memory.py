"""Memory pipeline contracts: six research stages (architecture section 9).

A named ``MemoryProfile`` composes six policies (Former, Organizer,
Retriever, Injector, Learner, Maintainer); the engine drives a fixed
lifecycle. Policies read immutable views and return decisions/commands —
they never mutate repositories directly. MemRL is one such profile.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import Field

from memrl.contracts.runtime import MemoryContext, RuntimeEvent
from memrl.domain.base import DOMAIN_SCHEMA_VERSION, StrictModel
from memrl.domain.memory import MemoryEntry, MemoryId, RetrievalKey, UtilityEstimate
from memrl.domain.outcome import OutcomeObservation


class MemoryDraft(StrictModel):
    """Uncommitted memory produced by a Former.

    Views are inline text here; the Organizer/commit path persists them as
    artifacts and fills in content-addressed refs on the final entry.
    """

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    kind: str = Field(min_length=1)
    namespace: str = Field(min_length=1)
    payload_text: str
    searchable_text: str
    renderable_text: str


class MemoryCommand(StrictModel):
    """One organizer/maintainer command. Applied by the engine, in order."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    command: Literal[
        "add_entry",
        "add_relation",
        "supersede",
        "tombstone",
        "add_retrieval_key",
    ]
    draft: MemoryDraft | None = None
    source_id: MemoryId | None = None
    relation: str | None = None
    target_id: MemoryId | None = None
    reason: str = ""


class Candidate(StrictModel):
    """One recalled memory candidate with its recall score."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    memory_id: MemoryId
    similarity: float
    utility: UtilityEstimate | None = None
    rank: int = Field(ge=0)


class CandidateSet(StrictModel):
    """Output of the recall stage, before selection."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    query_text: str
    candidates: list[Candidate] = Field(default_factory=list)


class GroupedCandidate(Candidate):
    """One v2 candidate with its auditable task-instance recall group."""

    recall_group_id: str = Field(min_length=1)


class GroupedCandidateSet(StrictModel):
    """Group-aware recall result without changing the stable v1 contract."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    query_text: str
    candidates: list[GroupedCandidate] = Field(default_factory=list)
    group_scores: dict[str, float] = Field(default_factory=dict)
    selected_group_ids: list[str] = Field(default_factory=list)


class MemorySelection(StrictModel):
    """Final selection of memories to inject, with audit metadata."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    selected: list[MemoryId] = Field(default_factory=list)
    scores: dict[str, float] = Field(default_factory=dict)
    tie_breaks: list[str] = Field(default_factory=list)
    rng_draws: list[float] = Field(default_factory=list)
    null_action: bool = False


class InjectionBudget(StrictModel):
    """Token allowance assigned specifically to rendered episodic memory."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    max_tokens: int = Field(gt=0)


class MemoryCredit(StrictModel):
    """Explicit credit assignment to one injected memory."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    memory_id: MemoryId
    credit_weight: float
    reward_component: float
    reason: str = Field(min_length=1)


class UtilityCommand(StrictModel):
    """One utility mutation command returned by a utility updater."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    memory_id: MemoryId
    learner_id: str = Field(min_length=1)
    learner_version: str = Field(min_length=1)
    context_key: str = "global"
    new_value: float
    increment_visits: int = Field(default=1, ge=0)
    state_json: str = ""


class MemoryView(StrictModel):
    """Immutable read view handed to policies.

    Contains the full projection state at one logical sequence point;
    policies must not hold or mutate it. Collections are tuples (not lists)
    so the frozen model cannot be mutated in place.
    """

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    entries: tuple[MemoryEntry, ...] = ()
    retrieval_keys: tuple[RetrievalKey, ...] = ()
    utilities: tuple[UtilityEstimate, ...] = ()
    active_ids: tuple[MemoryId, ...] = ()


class PipelineContext(StrictModel):
    """Episode-scoped context handed to memory policies."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    run_id: str = Field(min_length=1)
    episode_id: str = Field(min_length=1)
    namespace: str = Field(min_length=1)
    query_text: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class MemoryReflectionPrompt(StrictModel):
    """Grounded no-tool prompt requested by a reflective Former."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    system_prompt: str = Field(min_length=1)
    user_prompt: str = Field(min_length=1)


class MemoryReflectionResult(StrictModel):
    """One logged model reflection returned to a reflective Former.

    The normalized text is convenient for parsing; immutable artifact hashes
    retain the assembled request, raw provider transport and terminal result.
    """

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    final_text: str = Field(min_length=1)
    runtime_plugin_id: str = Field(min_length=1)
    runtime_plugin_version: str = Field(min_length=1)
    assembled_request_artifact: str = Field(min_length=64, max_length=64)
    raw_request_artifacts: list[str] = Field(min_length=1)
    raw_response_artifacts: list[str] = Field(min_length=1)
    result_artifact: str = Field(min_length=64, max_length=64)


@runtime_checkable
class Former(Protocol):
    """Stage 1: decide what to distill from an episode."""

    def form(
        self,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
    ) -> list[MemoryDraft]: ...


@runtime_checkable
class ReflectiveFormer(Former, Protocol):
    """Former that asks the Engine for one grounded post-Verifier reflection."""

    def reflection_prompt(
        self,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
    ) -> MemoryReflectionPrompt: ...

    def form_reflected(
        self,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
        reflection: MemoryReflectionResult,
    ) -> list[MemoryDraft]: ...


@runtime_checkable
class Organizer(Protocol):
    """Stage 2: plan memory mutations. Never writes to the store."""

    def plan(
        self,
        drafts: Sequence[MemoryDraft],
        memory_view: MemoryView,
        context: PipelineContext,
    ) -> list[MemoryCommand]: ...


@runtime_checkable
class RecallPolicy(Protocol):
    """Stage 3a: all memories -> candidate set."""

    def recall(
        self, query_text: str, memory_view: MemoryView, context: PipelineContext
    ) -> CandidateSet | GroupedCandidateSet: ...


@runtime_checkable
class SelectionPolicy(Protocol):
    """Stage 3b: candidate set -> final selection. Must record tie-breaks/RNG."""

    def select(
        self,
        candidates: CandidateSet | GroupedCandidateSet,
        context: PipelineContext,
    ) -> MemorySelection: ...


@runtime_checkable
class Retriever(Protocol):
    """Registered retriever profile combining recall and selection."""

    @property
    def recall(self) -> RecallPolicy: ...

    @property
    def selection(self) -> SelectionPolicy: ...


@runtime_checkable
class Injector(Protocol):
    """Stage 4: render the final memory context the agent actually sees."""

    def render(
        self,
        selection: MemorySelection,
        memory_view: MemoryView,
        budget: InjectionBudget | None,
        context: PipelineContext,
    ) -> MemoryContext:
        """Render injected text within the remaining run ``budget`` (None = unbounded)."""
        ...


@runtime_checkable
class CreditPolicy(Protocol):
    """Stage 5a: assign explicit credit. Only injected memories get credit."""

    def assign(
        self,
        selection: MemorySelection,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
    ) -> list[MemoryCredit]: ...


@runtime_checkable
class UtilityUpdater(Protocol):
    """Stage 5b: turn credits into utility mutation commands."""

    def update(
        self,
        credits: Sequence[MemoryCredit],
        utility_view: Sequence[UtilityEstimate],
        context: PipelineContext,
    ) -> list[UtilityCommand]: ...


@runtime_checkable
class Maintainer(Protocol):
    """Stage 6: long-term consolidation and forgetting. NoOp in v0.1."""

    def maintain(
        self, trigger: str, memory_view: MemoryView, context: PipelineContext
    ) -> list[MemoryCommand]: ...
