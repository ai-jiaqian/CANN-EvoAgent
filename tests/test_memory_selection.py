"""Selection policies: hand-computed paper Equation 5-7 golden cases.

Phase A (Eq. 5): item-level ``similarity > delta`` (strict), then top-k1
candidate pool ranked by ``(-similarity, memory_id)``.
Phase B (Eq. 6-7): z-score similarity and Q within the pool (population
statistics, ddof=0), ``score = (1 - lambda) * sim_z + lambda * q_z``, take
top-k2 by ``(-score, memory_id)``. All expected values below are computed
by hand from those equations, not from the implementation under test.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from conftest import make_context, make_utility
from memrl.contracts.memory import Candidate, CandidateSet, GroupedCandidate, GroupedCandidateSet
from memrl.domain.memory import MemoryId
from memrl.memory.defaults import DEFAULT_Q_INIT
from memrl.memory.selection import (
    GroupAwareMemRLValueSelectionConfig,
    GroupAwareMemRLValueSelectionPolicy,
    MemRLValueSelectionConfig,
    MemRLValueSelectionPolicy,
    NullSelectionPolicy,
    SimilarityTopKSelectionConfig,
    SimilarityTopKSelectionPolicy,
)

SQRT_3_2 = 1.5**0.5  # sqrt(3/2) = 1.224744871391589


def _candidates(*specs: tuple[str, float, float | None]) -> CandidateSet:
    return CandidateSet(
        query_text="q",
        candidates=[
            Candidate(
                memory_id=MemoryId(memory_id),
                similarity=sim,
                utility=(make_utility(memory_id, value=q_value) if q_value is not None else None),
                rank=i,
            )
            for i, (memory_id, sim, q_value) in enumerate(specs)
        ],
    )


def _policy(**overrides: object) -> MemRLValueSelectionPolicy:
    base: dict[str, object] = {"delta": 0.5, "top_k1": 4, "top_k2": 2, "lambda_": 0.5}
    base.update(overrides)
    return MemRLValueSelectionPolicy(MemRLValueSelectionConfig(**base))  # type: ignore[arg-type]


def _grouped(*specs: tuple[str, str, float, float | None]) -> GroupedCandidateSet:
    group_scores = {group_id: similarity for _, group_id, similarity, _ in specs}
    return GroupedCandidateSet(
        query_text="q",
        candidates=[
            GroupedCandidate(
                memory_id=MemoryId(memory_id),
                recall_group_id=group_id,
                similarity=similarity,
                utility=(make_utility(memory_id, value=q_value) if q_value is not None else None),
                rank=index,
            )
            for index, (memory_id, group_id, similarity, q_value) in enumerate(specs)
        ],
        group_scores=group_scores,
        selected_group_ids=list(dict.fromkeys(group_id for _, group_id, _, _ in specs)),
    )


def test_default_q_init_is_optimistic_and_explicit() -> None:
    config = MemRLValueSelectionConfig()
    assert DEFAULT_Q_INIT == 0.5
    assert config.default_utility == DEFAULT_Q_INIT


def test_null_selection_is_always_null_action() -> None:
    selection = NullSelectionPolicy().select(_candidates(("mem-1", 0.9, None)), make_context())
    assert selection.selected == []
    assert selection.null_action is True


def test_golden_two_phase_value_ranking() -> None:
    # sims [0.9, 0.8, 0.7]: mean 0.8, var 0.02/3 -> sim_z = [+sqrt(3/2), 0, -sqrt(3/2)]
    # qs   [1.0, 0.0, -1.0]: mean 0, var 2/3   -> q_z   = [+sqrt(3/2), 0, -sqrt(3/2)]
    # lambda 0.5 -> scores [+sqrt(3/2), 0, -sqrt(3/2)]
    selection = _policy().select(
        _candidates(("mem-1", 0.9, 1.0), ("mem-2", 0.8, 0.0), ("mem-3", 0.7, -1.0)),
        make_context(),
    )
    assert [str(m) for m in selection.selected] == ["mem-1", "mem-2"]
    assert selection.scores["mem-1"] == pytest.approx(SQRT_3_2)
    assert selection.scores["mem-2"] == pytest.approx(0.0)
    assert selection.null_action is False


def test_phase_a_threshold_is_strict() -> None:
    # similarity == delta must NOT pass (paper: sim > delta).
    selection = _policy(delta=0.8).select(
        _candidates(("mem-1", 0.9, 0.0), ("mem-2", 0.8, 0.0)),
        make_context(),
    )
    assert [str(m) for m in selection.selected] == ["mem-1"]


def test_phase_a_empty_pool_is_null_action() -> None:
    selection = _policy(delta=0.95).select(
        _candidates(("mem-1", 0.9, 1.0), ("mem-2", 0.8, 0.0)),
        make_context(),
    )
    assert selection.selected == []
    assert selection.null_action is True
    assert selection.scores == {}


def test_empty_candidate_set_is_null_action() -> None:
    selection = _policy().select(CandidateSet(query_text="q"), make_context())
    assert selection.selected == []
    assert selection.null_action is True


def test_top_k1_pool_restricts_normalization() -> None:
    # Pool is top-k1 = 2, so z-scores use only sims [0.9, 0.8] (n=2 -> z = +/-1),
    # not the full recalled set. Qs are both the declared default (q_z = 0).
    selection = _policy(top_k1=2).select(
        _candidates(("mem-1", 0.9, None), ("mem-2", 0.8, None), ("mem-3", 0.7, None)),
        make_context(),
    )
    assert [str(m) for m in selection.selected] == ["mem-1", "mem-2"]
    assert selection.scores["mem-1"] == pytest.approx(0.5)  # 0.5 * 1.0
    assert selection.scores["mem-2"] == pytest.approx(-0.5)  # 0.5 * -1.0


def test_lambda_zero_is_pure_similarity() -> None:
    # lambda = 0 -> score = sim_z; the higher-Q memory must lose.
    selection = _policy(lambda_=0.0).select(
        _candidates(("mem-1", 0.9, 0.0), ("mem-2", 0.7, 5.0)),
        make_context(),
    )
    assert [str(m) for m in selection.selected] == ["mem-1", "mem-2"]
    assert selection.scores["mem-1"] == pytest.approx(1.0)


def test_lambda_one_is_pure_utility() -> None:
    # lambda = 1 -> score = q_z; the lower-similarity memory with higher Q wins.
    selection = _policy(lambda_=1.0).select(
        _candidates(("mem-1", 0.9, 0.0), ("mem-2", 0.7, 5.0)),
        make_context(),
    )
    assert [str(m) for m in selection.selected] == ["mem-2", "mem-1"]
    assert selection.scores["mem-2"] == pytest.approx(1.0)


def test_missing_utility_uses_declared_default() -> None:
    # mem-2 has no estimate: it competes with default_utility = 10.0 and,
    # at lambda = 1, beats mem-1 (Q = 0.0) despite lower similarity.
    selection = _policy(lambda_=1.0, default_utility=10.0).select(
        _candidates(("mem-1", 0.9, 0.0), ("mem-2", 0.7, None)),
        make_context(),
    )
    assert [str(m) for m in selection.selected] == ["mem-2", "mem-1"]


def test_singleton_pool_maps_to_zero_score() -> None:
    selection = _policy(top_k1=1).select(
        _candidates(("mem-1", 0.9, 3.0), ("mem-2", 0.8, 0.0)),
        make_context(),
    )
    assert [str(m) for m in selection.selected] == ["mem-1"]
    assert selection.scores["mem-1"] == 0.0  # degenerate pool: z-scores are 0


def test_zero_variance_pool_falls_back_to_memory_id_order() -> None:
    # Identical sims and Qs: std = 0 -> every score is 0.0; ranking is the
    # deterministic memory_id tie-break and the break is recorded.
    candidates = _candidates(("mem-b", 0.8, 1.0), ("mem-a", 0.8, 1.0))
    first = _policy().select(candidates, make_context())
    second = _policy().select(candidates, make_context())
    assert first == second  # deterministic across calls
    assert [str(m) for m in first.selected] == ["mem-a", "mem-b"]
    assert first.scores == {"mem-a": 0.0, "mem-b": 0.0}
    assert first.tie_breaks  # equal-score adjacency recorded for audit


def test_equal_scores_tie_break_by_memory_id() -> None:
    # Distinct sims but lambda = 1 with equal Qs... use identical combined
    # scores via lambda = 1 and equal Q z-scores (n = 2, equal Qs -> q_z = 0).
    selection = _policy(lambda_=1.0).select(
        _candidates(("mem-b", 0.9, 2.0), ("mem-a", 0.7, 2.0)),
        make_context(),
    )
    assert [str(m) for m in selection.selected] == ["mem-a", "mem-b"]
    assert selection.tie_breaks


def test_value_config_rejects_out_of_range_lambda() -> None:
    with pytest.raises(ValidationError):
        MemRLValueSelectionConfig(lambda_=1.5)
    with pytest.raises(ValidationError):
        MemRLValueSelectionConfig(lambda_=-0.1)
    with pytest.raises(ValidationError):
        MemRLValueSelectionConfig(top_k1=0)
    with pytest.raises(ValidationError):
        MemRLValueSelectionConfig(top_k2=0)


def test_similarity_topk_golden_ranking() -> None:
    policy = SimilarityTopKSelectionPolicy(SimilarityTopKSelectionConfig(top_k=2))
    selection = policy.select(
        _candidates(("mem-3", 0.7, None), ("mem-1", 0.9, None), ("mem-2", 0.8, None)),
        make_context(),
    )
    assert [str(m) for m in selection.selected] == ["mem-1", "mem-2"]
    assert selection.scores == {"mem-1": 0.9, "mem-2": 0.8}
    assert selection.null_action is False


def test_similarity_topk_deterministic_ties() -> None:
    policy = SimilarityTopKSelectionPolicy(SimilarityTopKSelectionConfig(top_k=2))
    candidates = _candidates(("mem-b", 0.9, None), ("mem-a", 0.9, None))
    first = policy.select(candidates, make_context())
    second = policy.select(candidates, make_context())
    assert first == second
    assert [str(m) for m in first.selected] == ["mem-a", "mem-b"]
    assert first.tie_breaks


def test_similarity_topk_empty_is_null_action() -> None:
    policy = SimilarityTopKSelectionPolicy(SimilarityTopKSelectionConfig(top_k=2))
    selection = policy.select(CandidateSet(query_text="q"), make_context())
    assert selection.selected == []
    assert selection.null_action is True


def test_group_aware_phase_a_selects_groups_then_phase_b_uses_item_q() -> None:
    policy = GroupAwareMemRLValueSelectionPolicy(
        GroupAwareMemRLValueSelectionConfig(
            delta=0.5, top_k1=1, top_k2=1, lambda_=1.0, default_utility=0.5
        )
    )
    candidates = _grouped(
        ("mem-a-low", "group-a", 0.9, 0.0),
        ("mem-a-high", "group-a", 0.9, 1.0),
        ("mem-b-best-q", "group-b", 0.8, 10.0),
    )

    selection = policy.select(candidates, make_context())

    # group-b is excluded by top_k1 before item Q is considered.
    assert [str(memory_id) for memory_id in selection.selected] == ["mem-a-high"]


def test_group_aware_top_k2_may_select_multiple_items_from_same_group() -> None:
    policy = GroupAwareMemRLValueSelectionPolicy(
        GroupAwareMemRLValueSelectionConfig(delta=0.0, top_k1=1, top_k2=2, lambda_=1.0)
    )
    selection = policy.select(
        _grouped(
            ("mem-a1", "group-a", 0.9, 2.0),
            ("mem-a2", "group-a", 0.9, 1.0),
            ("mem-b", "group-b", 0.8, 100.0),
        ),
        make_context(),
    )

    assert [str(memory_id) for memory_id in selection.selected] == ["mem-a1", "mem-a2"]


def test_v1_candidate_contract_and_ranking_remain_group_free() -> None:
    candidates = _candidates(("mem-b", 0.8, 1.0), ("mem-a", 0.8, 1.0))
    assert "recall_group_id" not in candidates.candidates[0].model_dump()
    selection = _policy(lambda_=1.0).select(candidates, make_context())
    assert [str(memory_id) for memory_id in selection.selected] == ["mem-a", "mem-b"]
