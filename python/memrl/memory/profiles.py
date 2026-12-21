"""MemoryProfile composition and validation (architecture sections 9-10).

A ``MemoryProfile`` names one composition of the six pipeline policies plus
credit/utility learning. Profiles A/B/C differ *only* in the declared
experimental factors:

- A ``no_memory_v1``: capsule former (record-only), discard organizer,
  null retriever, null injector, no-op learner, no-op maintainer.
- B ``similarity_memory_v1``: capsule former, append-only organizer,
  cosine threshold + top-k1 recall, similarity top-k2 selection, fixed
  template injector with token budget, no-op learner, no-op maintainer.
- C ``memrl_value_v1``: identical former/organizer/recall/injector to B;
  only selection (candidate-pool z-scored similarity + utility), credit
  (uniform over injected) and utility (terminal Monte Carlo) change.

``MemoryProfile.validate()`` rejects invalid combinations so a
misconfigured arm fails at construction, never mid-run.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from memrl.contracts.memory import (
    CreditPolicy,
    Former,
    Injector,
    Maintainer,
    Organizer,
    Retriever,
    UtilityUpdater,
)
from memrl.memory.embeddings import QueryEmbedder
from memrl.memory.errors import ProfileValidationError
from memrl.memory.formers import EpisodeCapsuleFormer
from memrl.memory.index import ExactIndexConfig, VectorSource
from memrl.memory.injector import (
    ArtifactTextSource,
    FixedTemplateInjector,
    FixedTemplateInjectorConfig,
    NullInjector,
    Tokenizer,
)
from memrl.memory.learner import (
    MonteCarloUtilityConfig,
    MonteCarloUtilityUpdater,
    NoOpCreditPolicy,
    NoOpUtilityUpdater,
    ShapedInjectedCreditPolicy,
    UniformCreditConfig,
    UniformInjectedCreditPolicy,
)

if TYPE_CHECKING:
    # Lazy at runtime: memrl.engine.runner imports this module, so a
    # module-level import of memrl.engine.reward would be circular.
    from memrl.engine.reward import ShapedTerminalRewardConfig
from memrl.memory.maintainer import NoOpMaintainer
from memrl.memory.organizers import AppendOnlyOrganizer, DiscardOrganizer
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
    SimilarityTopKSelectionConfig,
    SimilarityTopKSelectionPolicy,
)

#: Declared experimental factors allowed to differ between arms B and C.
PROFILE_A_ID = "no_memory_v1"
PROFILE_B_ID = "similarity_memory_v1"
PROFILE_C_ID = "memrl_value_v1"
PROFILE_GROUP_B_ID = "group_aware_similarity_memory_v2"
PROFILE_GROUP_C_ID = "group_aware_memrl_value_v2"


@dataclass(frozen=True)
class MemoryProfile:
    """One named composition of memory pipeline policies."""

    profile_id: str
    former: Former
    organizer: Organizer
    retriever: Retriever
    injector: Injector
    credit: CreditPolicy
    utility: UtilityUpdater
    maintainer: Maintainer

    def validate(self) -> None:
        """Reject incompatible policy combinations. Raises on any violation."""
        problems: list[str] = []
        recall = self.retriever.recall
        selection = self.retriever.selection

        null_recall = isinstance(recall, NullRecallPolicy)
        null_selection = isinstance(selection, NullSelectionPolicy)
        if null_recall != null_selection:
            problems.append(
                "null recall and null selection must be paired "
                f"(recall={type(recall).__name__}, selection={type(selection).__name__})"
            )
        value_selection = isinstance(selection, MemRLValueSelectionPolicy)
        group_value_selection = isinstance(selection, GroupAwareMemRLValueSelectionPolicy)
        any_value_selection = value_selection or group_value_selection
        similarity_selection = isinstance(selection, SimilarityTopKSelectionPolicy)
        if value_selection and not isinstance(recall, SimilarityRecallPolicy):
            problems.append(
                f"{type(selection).__name__} requires SimilarityRecallPolicy, "
                f"got {type(recall).__name__}"
            )
        if group_value_selection and not isinstance(recall, GroupAwareSimilarityRecallPolicy):
            problems.append(
                f"{type(selection).__name__} requires GroupAwareSimilarityRecallPolicy, "
                f"got {type(recall).__name__}"
            )
        if similarity_selection and not isinstance(
            recall, (SimilarityRecallPolicy, GroupAwareSimilarityRecallPolicy)
        ):
            problems.append(
                f"{type(selection).__name__} requires a similarity recall policy, "
                f"got {type(recall).__name__}"
            )

        noop_learner = isinstance(self.credit, NoOpCreditPolicy) and isinstance(
            self.utility, NoOpUtilityUpdater
        )
        mc_learner = isinstance(
            self.credit, (UniformInjectedCreditPolicy, ShapedInjectedCreditPolicy)
        ) and isinstance(self.utility, MonteCarloUtilityUpdater)
        if not (noop_learner or mc_learner):
            problems.append(
                "credit policy and utility updater must be paired: "
                "(NoOpCreditPolicy, NoOpUtilityUpdater) or "
                "(UniformInjectedCreditPolicy|ShapedInjectedCreditPolicy, "
                "MonteCarloUtilityUpdater); got "
                f"({type(self.credit).__name__}, {type(self.utility).__name__})"
            )

        null_injector = isinstance(self.injector, NullInjector)
        if null_injector != null_selection:
            problems.append(
                "null injector and null selection must be paired "
                f"(injector={type(self.injector).__name__}, "
                f"selection={type(selection).__name__})"
            )

        if any_value_selection:
            if not isinstance(recall, (SimilarityRecallPolicy, GroupAwareSimilarityRecallPolicy)):
                pass  # already reported above
            else:
                bound_id = recall.config.utility_learner_id
                bound_version = recall.config.utility_learner_version
                if bound_id is None or bound_version is None:
                    problems.append(
                        "MemRLValueSelectionPolicy requires the recall policy to bind "
                        "a utility learner (utility_learner_id/version)"
                    )
                elif isinstance(self.utility, MonteCarloUtilityUpdater):
                    mc = self.utility.config
                    if (
                        bound_id != mc.learner_id
                        or bound_version != mc.learner_version
                        or recall.config.utility_context_key != mc.context_key
                    ):
                        problems.append(
                            "recall utility binding "
                            f"({bound_id}/{bound_version}/"
                            f"{recall.config.utility_context_key}) does not match the "
                            f"Monte Carlo updater ({mc.learner_id}/{mc.learner_version}/"
                            f"{mc.context_key})"
                        )
                    if (
                        isinstance(
                            selection,
                            (MemRLValueSelectionPolicy, GroupAwareMemRLValueSelectionPolicy),
                        )
                        and selection.config.default_utility != mc.initial_value
                    ):
                        problems.append(
                            "Q_init must match between value selection and utility learning "
                            f"({selection.config.default_utility} != {mc.initial_value})"
                        )
            if not mc_learner:
                problems.append(
                    f"{type(selection).__name__} requires the uniform-credit + "
                    "Monte Carlo learner pair"
                )
        if (
            similarity_selection
            and isinstance(recall, (SimilarityRecallPolicy, GroupAwareSimilarityRecallPolicy))
            and recall.config.utility_learner_id is not None
        ):
            problems.append(
                "SimilarityTopKSelectionPolicy must not bind a utility learner "
                "on recall (utility binding is a MemRL-value-only factor)"
            )

        if isinstance(selection, GroupAwareMemRLValueSelectionPolicy) and isinstance(
            recall, GroupAwareSimilarityRecallPolicy
        ):
            recall_top_k = recall.config.top_k_groups
            if recall_top_k is not None and recall_top_k != selection.config.top_k1:
                problems.append(
                    "group-aware recall top_k_groups must match value selection top_k1 "
                    f"({recall_top_k} != {selection.config.top_k1})"
                )

        if problems:
            raise ProfileValidationError(
                f"invalid memory profile {self.profile_id!r}: " + "; ".join(problems)
            )


def _default_former(former: Former | None) -> Former:
    """Default Former for every arm; injectable for experiment-specific formers."""
    return former if former is not None else EpisodeCapsuleFormer()


def no_memory_profile(*, former: Former | None = None) -> MemoryProfile:
    """Arm A: no memory. Capsules are formed for the record and discarded."""
    profile = MemoryProfile(
        profile_id=PROFILE_A_ID,
        former=_default_former(former),
        organizer=DiscardOrganizer(),
        retriever=StandardRetriever(recall=NullRecallPolicy(), selection=NullSelectionPolicy()),
        injector=NullInjector(),
        credit=NoOpCreditPolicy(),
        utility=NoOpUtilityUpdater(),
        maintainer=NoOpMaintainer(),
    )
    profile.validate()
    return profile


def similarity_memory_profile(
    *,
    embedder: QueryEmbedder,
    vector_source: VectorSource,
    index_config: ExactIndexConfig,
    text_source: ArtifactTextSource,
    tokenizer: Tokenizer | None = None,
    recall: SimilarityRecallConfig | None = None,
    selection: SimilarityTopKSelectionConfig | None = None,
    injector: FixedTemplateInjectorConfig | None = None,
    former: Former | None = None,
) -> MemoryProfile:
    """Arm B: similarity memory, no utility learning."""
    recall_config = recall if recall is not None else SimilarityRecallConfig()
    profile = MemoryProfile(
        profile_id=PROFILE_B_ID,
        former=_default_former(former),
        organizer=AppendOnlyOrganizer(),
        retriever=StandardRetriever(
            recall=SimilarityRecallPolicy(
                embedder=embedder,
                vector_source=vector_source,
                index_config=index_config,
                config=recall_config,
            ),
            selection=SimilarityTopKSelectionPolicy(selection),
        ),
        injector=FixedTemplateInjector(
            text_source=text_source, tokenizer=tokenizer, config=injector
        ),
        credit=NoOpCreditPolicy(),
        utility=NoOpUtilityUpdater(),
        maintainer=NoOpMaintainer(),
    )
    profile.validate()
    return profile


def memrl_value_profile(
    *,
    embedder: QueryEmbedder,
    vector_source: VectorSource,
    index_config: ExactIndexConfig,
    text_source: ArtifactTextSource,
    tokenizer: Tokenizer | None = None,
    recall: SimilarityRecallConfig | None = None,
    value: MemRLValueSelectionConfig | None = None,
    injector: FixedTemplateInjectorConfig | None = None,
    credit: UniformCreditConfig | ShapedTerminalRewardConfig | None = None,
    utility: MonteCarloUtilityConfig | None = None,
    former: Former | None = None,
) -> MemoryProfile:
    """Arm C: paper MemRL value profile. Only selection/credit/utility differ from B.

    The recall policy is identical to arm B (same threshold/top-k1); the
    utility learner binding is derived from the Monte Carlo config so the
    two can never drift apart.

    ``credit`` selects the credit reward mapping: ``UniformCreditConfig``
    (or None) binds the binary ``uniform_injected_credit_v1``;
    ``ShapedTerminalRewardConfig`` binds ``shaped_injected_credit_v1``,
    whose reward component is the ``terminal_reward_v2`` mapping of the
    verified task score.
    """
    mc_config = utility if utility is not None else MonteCarloUtilityConfig()
    value_config = (
        value
        if value is not None
        else MemRLValueSelectionConfig(default_utility=mc_config.initial_value)
    )
    base_recall = recall if recall is not None else SimilarityRecallConfig()
    bound_recall = base_recall.model_copy(
        update={
            "utility_learner_id": mc_config.learner_id,
            "utility_learner_version": mc_config.learner_version,
            "utility_context_key": mc_config.context_key,
        }
    )
    credit_policy: CreditPolicy
    if credit is None or isinstance(credit, UniformCreditConfig):
        credit_policy = UniformInjectedCreditPolicy(credit)
    else:
        credit_policy = ShapedInjectedCreditPolicy(credit)
    profile = MemoryProfile(
        profile_id=PROFILE_C_ID,
        former=_default_former(former),
        organizer=AppendOnlyOrganizer(),
        retriever=StandardRetriever(
            recall=SimilarityRecallPolicy(
                embedder=embedder,
                vector_source=vector_source,
                index_config=index_config,
                config=bound_recall,
            ),
            selection=MemRLValueSelectionPolicy(value_config),
        ),
        injector=FixedTemplateInjector(
            text_source=text_source, tokenizer=tokenizer, config=injector
        ),
        credit=credit_policy,
        utility=MonteCarloUtilityUpdater(mc_config),
        maintainer=NoOpMaintainer(),
    )
    profile.validate()
    return profile


def group_aware_similarity_memory_profile(
    *,
    embedder: QueryEmbedder,
    vector_source: VectorSource,
    index_config: ExactIndexConfig,
    text_source: ArtifactTextSource,
    tokenizer: Tokenizer | None = None,
    recall: GroupAwareRecallConfig | None = None,
    selection: SimilarityTopKSelectionConfig | None = None,
    injector: FixedTemplateInjectorConfig | None = None,
    former: Former | None = None,
) -> MemoryProfile:
    """Group-aware arm B: retrieve task groups, select items by similarity."""
    profile = MemoryProfile(
        profile_id=PROFILE_GROUP_B_ID,
        former=_default_former(former),
        organizer=AppendOnlyOrganizer(),
        retriever=StandardRetriever(
            recall=GroupAwareSimilarityRecallPolicy(
                embedder=embedder,
                vector_source=vector_source,
                index_config=index_config,
                config=recall,
            ),
            selection=SimilarityTopKSelectionPolicy(selection),
        ),
        injector=FixedTemplateInjector(
            text_source=text_source, tokenizer=tokenizer, config=injector
        ),
        credit=NoOpCreditPolicy(),
        utility=NoOpUtilityUpdater(),
        maintainer=NoOpMaintainer(),
    )
    profile.validate()
    return profile


def group_aware_memrl_value_profile(
    *,
    embedder: QueryEmbedder,
    vector_source: VectorSource,
    index_config: ExactIndexConfig,
    text_source: ArtifactTextSource,
    tokenizer: Tokenizer | None = None,
    recall: GroupAwareRecallConfig | None = None,
    value: GroupAwareMemRLValueSelectionConfig | None = None,
    injector: FixedTemplateInjectorConfig | None = None,
    credit: UniformCreditConfig | ShapedTerminalRewardConfig | None = None,
    utility: MonteCarloUtilityConfig | None = None,
    former: Former | None = None,
) -> MemoryProfile:
    """Group-aware arm C: group Phase A, item-level similarity/Q Phase B.

    ``credit`` selects the credit reward mapping exactly as in
    ``memrl_value_profile``: ``UniformCreditConfig`` (or None) binds the
    binary uniform policy; ``ShapedTerminalRewardConfig`` binds
    ``shaped_injected_credit_v1``.
    """
    mc_config = utility if utility is not None else MonteCarloUtilityConfig()
    base_recall = recall if recall is not None else GroupAwareRecallConfig()
    if value is None:
        value_updates: dict[str, object] = {"default_utility": mc_config.initial_value}
        if base_recall.top_k_groups is not None:
            value_updates["top_k1"] = base_recall.top_k_groups
        value_config = GroupAwareMemRLValueSelectionConfig(**value_updates)  # type: ignore[arg-type]
    else:
        value_config = value
    bound_recall = base_recall.model_copy(
        update={
            "utility_learner_id": mc_config.learner_id,
            "utility_learner_version": mc_config.learner_version,
            "utility_context_key": mc_config.context_key,
        }
    )
    credit_policy: CreditPolicy
    if credit is None or isinstance(credit, UniformCreditConfig):
        credit_policy = UniformInjectedCreditPolicy(credit)
    else:
        credit_policy = ShapedInjectedCreditPolicy(credit)
    profile = MemoryProfile(
        profile_id=PROFILE_GROUP_C_ID,
        former=_default_former(former),
        organizer=AppendOnlyOrganizer(),
        retriever=StandardRetriever(
            recall=GroupAwareSimilarityRecallPolicy(
                embedder=embedder,
                vector_source=vector_source,
                index_config=index_config,
                config=bound_recall,
            ),
            selection=GroupAwareMemRLValueSelectionPolicy(value_config),
        ),
        injector=FixedTemplateInjector(
            text_source=text_source, tokenizer=tokenizer, config=injector
        ),
        credit=credit_policy,
        utility=MonteCarloUtilityUpdater(mc_config),
        maintainer=NoOpMaintainer(),
    )
    profile.validate()
    return profile
