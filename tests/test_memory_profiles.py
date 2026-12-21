"""A/B/C profile composition: validity and invalid-combination rejection.

Profiles B and C may differ only in the declared experimental factors
(selection, credit, utility); former/organizer/recall/injector component
identities must match. ``MemoryProfile.validate()`` must reject every
incompatible composition at construction, never mid-run.
"""

from __future__ import annotations

import pytest

from conftest import DictTextSource, DictVectorSource, FakeEmbedder
from memrl.memory.errors import ProfileValidationError
from memrl.memory.formers import EpisodeCapsuleFormer
from memrl.memory.index import ExactIndexConfig
from memrl.memory.injector import FixedTemplateInjector, NullInjector
from memrl.memory.learner import (
    MonteCarloUtilityConfig,
    MonteCarloUtilityUpdater,
    NoOpCreditPolicy,
    NoOpUtilityUpdater,
    UniformInjectedCreditPolicy,
)
from memrl.memory.maintainer import NoOpMaintainer
from memrl.memory.organizers import AppendOnlyOrganizer, DiscardOrganizer
from memrl.memory.profiles import (
    PROFILE_GROUP_B_ID,
    PROFILE_GROUP_C_ID,
    MemoryProfile,
    group_aware_memrl_value_profile,
    group_aware_similarity_memory_profile,
    memrl_value_profile,
    no_memory_profile,
    similarity_memory_profile,
)
from memrl.memory.recall import (
    GroupAwareRecallConfig,
    GroupAwareSimilarityRecallPolicy,
    NullRecallPolicy,
    SimilarityRecallConfig,
    SimilarityRecallPolicy,
)
from memrl.memory.retrievers import StandardRetriever
from memrl.memory.selection import (
    GroupAwareMemRLValueSelectionConfig,
    GroupAwareMemRLValueSelectionPolicy,
    MemRLValueSelectionConfig,
    MemRLValueSelectionPolicy,
    NullSelectionPolicy,
    SimilarityTopKSelectionPolicy,
)


def _index_config() -> ExactIndexConfig:
    return ExactIndexConfig(
        namespace="run-1",
        index_version="exact_v1",
        model_id="mock-embedder",
        model_version="1.0",
        dimension=2,
        dtype="f4",
    )


def _recall(config: SimilarityRecallConfig | None = None) -> SimilarityRecallPolicy:
    return SimilarityRecallPolicy(
        embedder=FakeEmbedder(),
        vector_source=DictVectorSource({}),
        index_config=_index_config(),
        config=config,
    )


def _injector() -> FixedTemplateInjector:
    return FixedTemplateInjector(text_source=DictTextSource({}))


def _group_recall(
    config: GroupAwareRecallConfig | None = None,
) -> GroupAwareSimilarityRecallPolicy:
    return GroupAwareSimilarityRecallPolicy(
        embedder=FakeEmbedder(),
        vector_source=DictVectorSource({}),
        index_config=_index_config(),
        config=config,
    )


def test_profile_a_composition_and_identity() -> None:
    profile = no_memory_profile()
    profile.validate()  # must not raise
    assert profile.profile_id == "no_memory_v1"
    assert type(profile.former).__name__ == "EpisodeCapsuleFormer"
    assert type(profile.organizer).__name__ == "DiscardOrganizer"
    assert type(profile.retriever.recall).__name__ == "NullRecallPolicy"
    assert type(profile.retriever.selection).__name__ == "NullSelectionPolicy"
    assert type(profile.injector).__name__ == "NullInjector"
    assert type(profile.credit).__name__ == "NoOpCreditPolicy"
    assert type(profile.utility).__name__ == "NoOpUtilityUpdater"
    assert type(profile.maintainer).__name__ == "NoOpMaintainer"


def test_profiles_b_and_c_differ_only_in_declared_factors() -> None:
    profile_b = similarity_memory_profile(
        embedder=FakeEmbedder(),
        vector_source=DictVectorSource({}),
        index_config=_index_config(),
        text_source=DictTextSource({}),
    )
    profile_c = memrl_value_profile(
        embedder=FakeEmbedder(),
        vector_source=DictVectorSource({}),
        index_config=_index_config(),
        text_source=DictTextSource({}),
    )
    profile_b.validate()
    profile_c.validate()
    # Shared factors: identical component identities.
    assert type(profile_b.former) is type(profile_c.former)
    assert type(profile_b.organizer) is type(profile_c.organizer)
    assert type(profile_b.retriever.recall) is type(profile_c.retriever.recall)
    assert type(profile_b.injector) is type(profile_c.injector)
    assert type(profile_b.maintainer) is type(profile_c.maintainer)
    # Experimental factors: the only differences.
    assert type(profile_b.retriever.selection).__name__ == "SimilarityTopKSelectionPolicy"
    assert type(profile_c.retriever.selection).__name__ == "MemRLValueSelectionPolicy"
    assert type(profile_b.credit).__name__ == "NoOpCreditPolicy"
    assert type(profile_c.credit).__name__ == "UniformInjectedCreditPolicy"
    assert type(profile_b.utility).__name__ == "NoOpUtilityUpdater"
    assert type(profile_c.utility).__name__ == "MonteCarloUtilityUpdater"
    # C binds the Monte Carlo learner on recall; B binds nothing.
    assert profile_b.retriever.recall.config.utility_learner_id is None  # type: ignore[union-attr]
    assert profile_c.retriever.recall.config.utility_learner_id == "monte_carlo"  # type: ignore[union-attr]


def test_group_aware_profiles_are_explicit_v2_and_share_group_recall() -> None:
    profile_b = group_aware_similarity_memory_profile(
        embedder=FakeEmbedder(),
        vector_source=DictVectorSource({}),
        index_config=_index_config(),
        text_source=DictTextSource({}),
    )
    profile_c = group_aware_memrl_value_profile(
        embedder=FakeEmbedder(),
        vector_source=DictVectorSource({}),
        index_config=_index_config(),
        text_source=DictTextSource({}),
    )

    assert profile_b.profile_id == PROFILE_GROUP_B_ID
    assert profile_c.profile_id == PROFILE_GROUP_C_ID
    assert isinstance(profile_b.retriever.recall, GroupAwareSimilarityRecallPolicy)
    assert isinstance(profile_c.retriever.recall, GroupAwareSimilarityRecallPolicy)
    assert isinstance(profile_c.retriever.selection, GroupAwareMemRLValueSelectionPolicy)


def test_group_value_selection_requires_group_recall() -> None:
    kwargs = _base_kwargs()
    kwargs.update(
        retriever=StandardRetriever(
            recall=_recall(
                SimilarityRecallConfig(
                    utility_learner_id="monte_carlo", utility_learner_version="v1"
                )
            ),
            selection=GroupAwareMemRLValueSelectionPolicy(),
        ),
        credit=UniformInjectedCreditPolicy(),
        utility=MonteCarloUtilityUpdater(),
    )
    _expect_invalid(kwargs, "requires GroupAwareSimilarityRecallPolicy")


def test_group_profile_rejects_group_top_k_drift() -> None:
    with pytest.raises(ProfileValidationError, match=r"top_k_groups.*top_k1"):
        group_aware_memrl_value_profile(
            embedder=FakeEmbedder(),
            vector_source=DictVectorSource({}),
            index_config=_index_config(),
            text_source=DictTextSource({}),
            recall=GroupAwareRecallConfig(top_k_groups=3),
            value=GroupAwareMemRLValueSelectionConfig(top_k1=2),
        )


def _base_kwargs() -> dict[str, object]:
    return {
        "profile_id": "test_profile",
        "former": EpisodeCapsuleFormer(),
        "organizer": AppendOnlyOrganizer(),
        "retriever": StandardRetriever(recall=_recall(), selection=SimilarityTopKSelectionPolicy()),
        "injector": _injector(),
        "credit": NoOpCreditPolicy(),
        "utility": NoOpUtilityUpdater(),
        "maintainer": NoOpMaintainer(),
    }


def _expect_invalid(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ProfileValidationError, match=match):
        MemoryProfile(**kwargs).validate()  # type: ignore[arg-type]


def test_null_recall_requires_null_selection() -> None:
    kwargs = _base_kwargs()
    kwargs["retriever"] = StandardRetriever(
        recall=NullRecallPolicy(), selection=SimilarityTopKSelectionPolicy()
    )
    _expect_invalid(kwargs, "null recall and null selection must be paired")


def test_null_selection_requires_null_recall_and_injector() -> None:
    kwargs = _base_kwargs()
    kwargs["retriever"] = StandardRetriever(recall=_recall(), selection=NullSelectionPolicy())
    _expect_invalid(kwargs, "null recall and null selection must be paired")


def test_value_selection_requires_similarity_recall() -> None:
    kwargs = _base_kwargs()
    kwargs.update(
        retriever=StandardRetriever(
            recall=NullRecallPolicy(), selection=MemRLValueSelectionPolicy()
        ),
        injector=NullInjector(),
        credit=UniformInjectedCreditPolicy(),
        utility=MonteCarloUtilityUpdater(),
    )
    _expect_invalid(kwargs, "requires SimilarityRecallPolicy")


def test_value_selection_requires_recall_utility_binding() -> None:
    kwargs = _base_kwargs()
    kwargs.update(
        retriever=StandardRetriever(recall=_recall(), selection=MemRLValueSelectionPolicy()),
        credit=UniformInjectedCreditPolicy(),
        utility=MonteCarloUtilityUpdater(),
    )
    _expect_invalid(kwargs, "requires the recall policy to bind a utility learner")


def test_value_selection_rejects_mismatched_learner_binding() -> None:
    bound = SimilarityRecallConfig(
        utility_learner_id="other_learner",
        utility_learner_version="v9",
        utility_context_key="global",
    )
    kwargs = _base_kwargs()
    kwargs.update(
        retriever=StandardRetriever(recall=_recall(bound), selection=MemRLValueSelectionPolicy()),
        credit=UniformInjectedCreditPolicy(),
        utility=MonteCarloUtilityUpdater(MonteCarloUtilityConfig()),
    )
    _expect_invalid(kwargs, "does not match the Monte Carlo updater")


def test_value_selection_requires_mc_learner_pair() -> None:
    bound = SimilarityRecallConfig(
        utility_learner_id="monte_carlo",
        utility_learner_version="v1",
        utility_context_key="global",
    )
    kwargs = _base_kwargs()
    kwargs["retriever"] = StandardRetriever(
        recall=_recall(bound), selection=MemRLValueSelectionPolicy()
    )
    _expect_invalid(kwargs, "uniform-credit")


def test_similarity_selection_rejects_utility_binding() -> None:
    bound = SimilarityRecallConfig(utility_learner_id="monte_carlo", utility_learner_version="v1")
    kwargs = _base_kwargs()
    kwargs["retriever"] = StandardRetriever(
        recall=_recall(bound), selection=SimilarityTopKSelectionPolicy()
    )
    _expect_invalid(kwargs, "must not bind a utility learner")


def test_mixed_learner_pairs_rejected() -> None:
    kwargs = _base_kwargs()
    kwargs["credit"] = UniformInjectedCreditPolicy()  # with NoOpUtilityUpdater
    _expect_invalid(kwargs, "credit policy and utility updater must be paired")
    kwargs2 = _base_kwargs()
    kwargs2["utility"] = MonteCarloUtilityUpdater()  # with NoOpCreditPolicy
    _expect_invalid(kwargs2, "credit policy and utility updater must be paired")


def test_non_null_injector_requires_non_null_selection() -> None:
    kwargs = _base_kwargs()
    kwargs.update(
        retriever=StandardRetriever(recall=NullRecallPolicy(), selection=NullSelectionPolicy()),
        organizer=DiscardOrganizer(),
    )
    _expect_invalid(kwargs, "null injector and null selection must be paired")


def test_profile_c_binds_one_q_init_across_selection_and_learning() -> None:
    profile = memrl_value_profile(
        embedder=FakeEmbedder(),
        vector_source=DictVectorSource({}),
        index_config=_index_config(),
        text_source=DictTextSource({}),
    )
    selection = profile.retriever.selection
    utility = profile.utility
    assert isinstance(selection, MemRLValueSelectionPolicy)
    assert isinstance(utility, MonteCarloUtilityUpdater)
    assert selection.config.default_utility == 0.5
    assert utility.config.initial_value == 0.5


def test_profile_c_rejects_q_init_drift() -> None:
    with pytest.raises(ProfileValidationError, match="Q_init must match"):
        memrl_value_profile(
            embedder=FakeEmbedder(),
            vector_source=DictVectorSource({}),
            index_config=_index_config(),
            text_source=DictTextSource({}),
            value=MemRLValueSelectionConfig(default_utility=0.0),
            utility=MonteCarloUtilityConfig(initial_value=0.5),
        )


def test_profile_c_constructor_derives_binding_from_mc_config() -> None:
    profile = memrl_value_profile(
        embedder=FakeEmbedder(),
        vector_source=DictVectorSource({}),
        index_config=_index_config(),
        text_source=DictTextSource({}),
        utility=MonteCarloUtilityConfig(
            learner_id="mc_x", learner_version="v2", context_key="task", initial_value=0.25
        ),
    )
    recall_config = profile.retriever.recall.config  # type: ignore[union-attr]
    assert recall_config.utility_learner_id == "mc_x"
    assert recall_config.utility_learner_version == "v2"
    assert recall_config.utility_context_key == "task"
    selection = profile.retriever.selection
    assert isinstance(selection, MemRLValueSelectionPolicy)
    assert selection.config.default_utility == 0.25
