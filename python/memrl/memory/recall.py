"""Built-in RecallPolicies: all memories -> candidate set (architecture 9.3).

``SimilarityRecallPolicy`` delegates scoring to the exact reference index
(persisted keys/embeddings, hard filters, deterministic tie-break) and
optionally binds the utility estimate of one declared learner onto each
candidate so value-based selection can consume it.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from memrl.contracts.memory import (
    Candidate,
    CandidateSet,
    GroupedCandidate,
    GroupedCandidateSet,
    MemoryView,
    PipelineContext,
)
from memrl.domain.base import DOMAIN_SCHEMA_VERSION, StrictModel, canonical_json
from memrl.domain.memory import UtilityEstimate
from memrl.memory.embeddings import QueryEmbedder
from memrl.memory.errors import MemoryPipelineError
from memrl.memory.index import ExactIndexConfig, ExactReferenceIndex, VectorSource


class NullRecallPolicy:
    """Recall nothing (profile A)."""

    component_id = "null_recall_v1"

    def recall(
        self, query_text: str, memory_view: MemoryView, context: PipelineContext
    ) -> CandidateSet:
        return CandidateSet(query_text=query_text, candidates=[])


class SimilarityRecallConfig(StrictModel):
    """Threshold + top-k1 recall over the exact index.

    ``min_similarity`` keeps candidates with ``similarity >= threshold``
    (None = no threshold); ``top_k`` bounds the candidate pool (None = all
    eligible). The optional learner binding selects which
    ``UtilityEstimate`` is attached to each candidate for downstream
    value-based selection; None attaches no utility (profile B).
    """

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    min_similarity: float | None = None
    top_k: int | None = Field(default=None, gt=0)
    utility_learner_id: str | None = None
    utility_learner_version: str | None = None
    utility_context_key: str = "global"


class SimilarityRecallPolicy:
    """Cosine threshold + top-k1 recall via the exact reference index."""

    component_id = "similarity_recall_v1"

    def __init__(
        self,
        *,
        embedder: QueryEmbedder,
        vector_source: VectorSource,
        index_config: ExactIndexConfig,
        config: SimilarityRecallConfig | None = None,
    ) -> None:
        self._embedder = embedder
        self._vector_source = vector_source
        self._index_config = index_config
        self._config = config if config is not None else SimilarityRecallConfig()

    @property
    def config(self) -> SimilarityRecallConfig:
        return self._config

    def _bind_utility(self, memory_view: MemoryView, memory_id: str) -> UtilityEstimate | None:
        cfg = self._config
        if cfg.utility_learner_id is None or cfg.utility_learner_version is None:
            return None
        for estimate in memory_view.utilities:
            if (
                estimate.memory_id == memory_id
                and estimate.learner_id == cfg.utility_learner_id
                and estimate.learner_version == cfg.utility_learner_version
                and estimate.context_key == cfg.utility_context_key
            ):
                return estimate
        return None

    def recall(
        self, query_text: str, memory_view: MemoryView, context: PipelineContext
    ) -> CandidateSet:
        query_vector = self._embedder.embed(query_text)
        index = ExactReferenceIndex(
            keys=memory_view.retrieval_keys,
            active_ids=set(memory_view.active_ids),
            vector_source=self._vector_source,
            config=self._index_config,
        )
        hits = index.search(query_vector, k=self._config.top_k or index.num_eligible)
        candidates: list[Candidate] = []
        for hit in hits:
            if self._config.min_similarity is not None and hit.score < self._config.min_similarity:
                continue
            candidates.append(
                Candidate(
                    memory_id=hit.memory_id,  # type: ignore[arg-type]
                    similarity=hit.score,
                    utility=self._bind_utility(memory_view, hit.memory_id),
                    rank=len(candidates),
                )
            )
        return CandidateSet(query_text=query_text, candidates=candidates)


class GroupAwareRecallConfig(StrictModel):
    """Recall task-instance groups by their best member similarity."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    min_similarity: float | None = None
    top_k_groups: int | None = Field(default=None, gt=0)
    utility_learner_id: str | None = None
    utility_learner_version: str | None = None
    utility_context_key: str = "global"


class GroupAwareSimilarityRecallPolicy:
    """Rank provenance groups, then expand every memory in selected groups.

    A group is the collision-safe canonical JSON pair ``[suite_id,
    instance_id]``. Its score is the maximum exact cosine similarity among
    eligible member memories. Every expanded member inherits that score so
    the downstream value policy compares item utility without accidentally
    preferring only the group's representative memory.
    """

    component_id = "group_aware_similarity_recall_v2"

    def __init__(
        self,
        *,
        embedder: QueryEmbedder,
        vector_source: VectorSource,
        index_config: ExactIndexConfig,
        config: GroupAwareRecallConfig | None = None,
    ) -> None:
        self._embedder = embedder
        self._vector_source = vector_source
        self._index_config = index_config
        self._config = config if config is not None else GroupAwareRecallConfig()

    @property
    def config(self) -> GroupAwareRecallConfig:
        return self._config

    @staticmethod
    def _group_id(suite_id: str, instance_id: str) -> str:
        return canonical_json([suite_id, instance_id])

    def _bind_utility(self, memory_view: MemoryView, memory_id: str) -> UtilityEstimate | None:
        cfg = self._config
        if cfg.utility_learner_id is None or cfg.utility_learner_version is None:
            return None
        for estimate in memory_view.utilities:
            if (
                estimate.memory_id == memory_id
                and estimate.learner_id == cfg.utility_learner_id
                and estimate.learner_version == cfg.utility_learner_version
                and estimate.context_key == cfg.utility_context_key
            ):
                return estimate
        return None

    def recall(
        self, query_text: str, memory_view: MemoryView, context: PipelineContext
    ) -> GroupedCandidateSet:
        query_vector = self._embedder.embed(query_text)
        index = ExactReferenceIndex(
            keys=memory_view.retrieval_keys,
            active_ids=set(memory_view.active_ids),
            vector_source=self._vector_source,
            config=self._index_config,
        )
        hits = index.search(query_vector, k=index.num_eligible)
        entries = {str(entry.memory_id): entry for entry in memory_view.entries}
        members: dict[str, list[tuple[str, float]]] = {}
        group_scores: dict[str, float] = {}
        for hit in hits:
            entry = entries.get(hit.memory_id)
            if entry is None:
                raise MemoryPipelineError(
                    f"group-aware recall hit {hit.memory_id!r} has missing MemoryEntry"
                )
            group_id = self._group_id(
                str(entry.provenance.suite_id), str(entry.provenance.instance_id)
            )
            members.setdefault(group_id, []).append((hit.memory_id, hit.score))
            group_scores[group_id] = max(group_scores.get(group_id, hit.score), hit.score)

        eligible_groups = [
            group_id
            for group_id, score in group_scores.items()
            if self._config.min_similarity is None or score >= self._config.min_similarity
        ]
        eligible_groups.sort(key=lambda group_id: (-group_scores[group_id], group_id))
        selected_group_ids = eligible_groups[: self._config.top_k_groups]
        if self._config.top_k_groups is None:
            selected_group_ids = eligible_groups

        candidates: list[GroupedCandidate] = []
        selected_scores = {group_id: group_scores[group_id] for group_id in selected_group_ids}
        for group_id in selected_group_ids:
            for memory_id, _item_score in sorted(members[group_id], key=lambda item: item[0]):
                candidates.append(
                    GroupedCandidate(
                        memory_id=memory_id,  # type: ignore[arg-type]
                        recall_group_id=group_id,
                        similarity=group_scores[group_id],
                        utility=self._bind_utility(memory_view, memory_id),
                        rank=len(candidates),
                    )
                )
        return GroupedCandidateSet(
            query_text=query_text,
            candidates=candidates,
            group_scores=selected_scores,
            selected_group_ids=selected_group_ids,
        )
