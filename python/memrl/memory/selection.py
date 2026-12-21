"""Built-in SelectionPolicies: candidate set -> final selection (9.3).

``MemRLValueSelectionPolicy`` implements the paper profile (architecture
section 10, Equations 5-7):

- Phase A (item level): keep candidates with ``similarity > delta``
  (strict), rank by ``(-similarity, memory_id)``, take top-k1 as the
  candidate pool. An empty pool is a Null Action: inject nothing.
- Phase B: within the pool, z-score similarities and Q values separately
  (population statistics, ddof=0); ``score = (1 - lambda) * sim_z +
  lambda * q_z``; take top-k2 by ``(-score, memory_id)``.
- Degenerate pools are well-defined: a singleton pool or a zero-variance
  statistic maps all its z-scores to 0.0, so ranking falls back to the
  deterministic ``(-score, memory_id)`` tie-break.

Candidates without a utility estimate use ``default_utility`` (declared
initial Q; new-memory utility initialization is an explicit config choice,
never an implicit store default).
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from memrl.contracts.memory import (
    CandidateSet,
    GroupedCandidateSet,
    MemorySelection,
    PipelineContext,
)
from memrl.domain.base import DOMAIN_SCHEMA_VERSION, StrictModel
from memrl.domain.memory import MemoryId
from memrl.memory.defaults import DEFAULT_Q_INIT
from memrl.memory.errors import MemoryPipelineError


def _tie_breaks(ordered_ids: list[str], ordered_scores: list[float]) -> list[str]:
    """Deterministic audit strings for adjacent equal-score pairs."""
    breaks: list[str] = []
    pairs = zip(ordered_ids, ordered_scores, strict=True)
    prev_id, prev_score = next(pairs, (None, None))
    for next_id, next_score in pairs:
        if prev_score == next_score:
            breaks.append(f"score={next_score!r}:ordered-by-memory-id:{prev_id}<{next_id}")
        prev_id, prev_score = next_id, next_score
    return breaks


class NullSelectionPolicy:
    """Select nothing, always Null Action (profile A)."""

    component_id = "null_selection_v1"

    def select(
        self,
        candidates: CandidateSet | GroupedCandidateSet,
        context: PipelineContext,
    ) -> MemorySelection:
        return MemorySelection(selected=[], null_action=True)


class SimilarityTopKSelectionConfig(StrictModel):
    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    top_k: int = Field(gt=0)


class SimilarityTopKSelectionPolicy:
    """Select the top-k2 candidates by ``(-similarity, memory_id)``."""

    component_id = "similarity_topk_selection_v1"

    def __init__(self, config: SimilarityTopKSelectionConfig | None = None) -> None:
        self._config = config if config is not None else SimilarityTopKSelectionConfig(top_k=2)

    @property
    def config(self) -> SimilarityTopKSelectionConfig:
        return self._config

    def select(
        self,
        candidates: CandidateSet | GroupedCandidateSet,
        context: PipelineContext,
    ) -> MemorySelection:
        pool = sorted(candidates.candidates, key=lambda c: (-c.similarity, c.memory_id))
        chosen = pool[: self._config.top_k]
        scores = {str(c.memory_id): c.similarity for c in chosen}
        return MemorySelection(
            selected=[c.memory_id for c in chosen],
            scores=scores,
            tie_breaks=_tie_breaks([str(c.memory_id) for c in pool], [c.similarity for c in pool]),
            null_action=len(chosen) == 0,
        )


class MemRLValueSelectionConfig(StrictModel):
    """Paper MemRL value selection parameters (Equations 5-7)."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    delta: float = 0.0
    top_k1: int = Field(default=4, gt=0)
    top_k2: int = Field(default=2, gt=0)
    lambda_: float = Field(default=0.5, ge=0.0, le=1.0)
    default_utility: float = DEFAULT_Q_INIT


class MemRLValueSelectionPolicy:
    """Two-phase value-driven selection (paper Equations 5-7)."""

    component_id = "memrl_value_selection_v1"

    def __init__(self, config: MemRLValueSelectionConfig | None = None) -> None:
        self._config = config if config is not None else MemRLValueSelectionConfig()

    @property
    def config(self) -> MemRLValueSelectionConfig:
        return self._config

    @staticmethod
    def _z_scores(values: list[float]) -> list[float]:
        """Population z-scores; degenerate pools (n<=1 or zero variance) -> 0.0."""
        n = len(values)
        if n <= 1:
            return [0.0] * n
        mean = sum(values) / n
        variance = sum((v - mean) ** 2 for v in values) / n
        if variance <= 0.0:
            return [0.0] * n
        std = variance**0.5
        return [(v - mean) / std for v in values]

    def select(
        self,
        candidates: CandidateSet | GroupedCandidateSet,
        context: PipelineContext,
    ) -> MemorySelection:
        cfg = self._config
        # Phase A: item-level threshold + top-k1 candidate pool.
        above = [c for c in candidates.candidates if c.similarity > cfg.delta]
        above.sort(key=lambda c: (-c.similarity, c.memory_id))
        pool = above[: cfg.top_k1]
        if not pool:
            return MemorySelection(selected=[], null_action=True)
        # Phase B: candidate-pool z-scored similarity and utility.
        sims = [c.similarity for c in pool]
        qs = [c.utility.value if c.utility is not None else cfg.default_utility for c in pool]
        sim_z = self._z_scores(sims)
        q_z = self._z_scores(qs)
        combined = [
            (1.0 - cfg.lambda_) * sz + cfg.lambda_ * qz for sz, qz in zip(sim_z, q_z, strict=True)
        ]
        order = sorted(
            range(len(pool)),
            key=lambda i: (-combined[i], pool[i].memory_id),
        )
        chosen = order[: cfg.top_k2]
        ranked_ids = [str(pool[i].memory_id) for i in order]
        ranked_scores = [combined[i] for i in order]
        return MemorySelection(
            selected=[MemoryId(str(pool[i].memory_id)) for i in chosen],
            scores={str(pool[i].memory_id): combined[i] for i in chosen},
            tie_breaks=_tie_breaks(ranked_ids, ranked_scores),
            null_action=False,
        )


class GroupAwareMemRLValueSelectionConfig(StrictModel):
    """Group-level Phase A and item-level MemRL Phase B parameters."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    delta: float = 0.0
    top_k1: int = Field(default=4, gt=0)
    top_k2: int = Field(default=2, gt=0)
    lambda_: float = Field(default=0.5, ge=0.0, le=1.0)
    default_utility: float = DEFAULT_Q_INIT


class GroupAwareMemRLValueSelectionPolicy:
    """Select groups by similarity, then memories by similarity and Q.

    Phase A applies the strict ``group_similarity > delta`` threshold and
    ``top_k1`` to groups. Phase B expands all selected-group members, computes
    population z-scores over inherited group similarity and item utility, and
    takes ``top_k2`` memories without a final per-group diversity constraint.
    """

    component_id = "group_aware_memrl_value_selection_v2"

    def __init__(self, config: GroupAwareMemRLValueSelectionConfig | None = None) -> None:
        self._config = config if config is not None else GroupAwareMemRLValueSelectionConfig()

    @property
    def config(self) -> GroupAwareMemRLValueSelectionConfig:
        return self._config

    def select(
        self,
        candidates: CandidateSet | GroupedCandidateSet,
        context: PipelineContext,
    ) -> MemorySelection:
        if not isinstance(candidates, GroupedCandidateSet):
            raise MemoryPipelineError(
                "GroupAwareMemRLValueSelectionPolicy requires GroupedCandidateSet"
            )
        cfg = self._config
        group_scores: dict[str, float] = {}
        for candidate in candidates.candidates:
            group_scores[candidate.recall_group_id] = max(
                group_scores.get(candidate.recall_group_id, candidate.similarity),
                candidate.similarity,
            )
        groups = [group_id for group_id, score in group_scores.items() if score > cfg.delta]
        groups.sort(key=lambda group_id: (-group_scores[group_id], group_id))
        selected_groups = set(groups[: cfg.top_k1])
        pool = [
            candidate
            for candidate in candidates.candidates
            if candidate.recall_group_id in selected_groups
        ]
        pool.sort(key=lambda candidate: (candidate.recall_group_id, candidate.memory_id))
        if not pool:
            return MemorySelection(selected=[], null_action=True)

        sims = [candidate.similarity for candidate in pool]
        qs = [
            candidate.utility.value if candidate.utility is not None else cfg.default_utility
            for candidate in pool
        ]
        sim_z = MemRLValueSelectionPolicy._z_scores(sims)
        q_z = MemRLValueSelectionPolicy._z_scores(qs)
        combined = [
            (1.0 - cfg.lambda_) * similarity_z + cfg.lambda_ * utility_z
            for similarity_z, utility_z in zip(sim_z, q_z, strict=True)
        ]
        order = sorted(
            range(len(pool)), key=lambda index: (-combined[index], pool[index].memory_id)
        )
        chosen = order[: cfg.top_k2]
        ranked_ids = [str(pool[index].memory_id) for index in order]
        ranked_scores = [combined[index] for index in order]
        return MemorySelection(
            selected=[MemoryId(str(pool[index].memory_id)) for index in chosen],
            scores={str(pool[index].memory_id): combined[index] for index in chosen},
            tie_breaks=_tie_breaks(ranked_ids, ranked_scores),
            null_action=False,
        )
