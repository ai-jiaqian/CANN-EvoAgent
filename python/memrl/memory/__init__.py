"""Built-in memory pipeline components and profiles (architecture 9-10).

Concrete, tested implementations of the six pipeline stages plus the exact
reference vector index, the transactional outbox drainer and the optional
Qdrant server adapter. MemRL is one composable profile here, not the
framework itself.
"""

from memrl.memory.embeddings import QueryEmbedder
from memrl.memory.errors import (
    IndexConfigError,
    MemoryPipelineError,
    ProfileValidationError,
)
from memrl.memory.formers import EpisodeCapsuleFormer, RawTrajectoryFormer
from memrl.memory.index import ExactIndexConfig, ExactReferenceIndex, ScoredKey, VectorSource
from memrl.memory.injector import (
    ArtifactTextSource,
    FixedTemplateInjector,
    FixedTemplateInjectorConfig,
    NullInjector,
    Tokenizer,
    WhitespaceTokenizer,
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
from memrl.memory.maintainer import NoOpMaintainer
from memrl.memory.openai_embeddings import (
    OpenAiEmbeddingProvider,
    OpenAiEmbeddingProviderError,
)
from memrl.memory.organizers import (
    FAILURE_CLASS_METADATA_KEY,
    AppendOnlyOrganizer,
    DiscardOrganizer,
    SuccessOnlyOrganizer,
)
from memrl.memory.outbox import KeyVectorIndex, OutboxIndexDrainer, OutboxStore
from memrl.memory.profiles import (
    PROFILE_A_ID,
    PROFILE_B_ID,
    PROFILE_C_ID,
    PROFILE_GROUP_B_ID,
    PROFILE_GROUP_C_ID,
    MemoryProfile,
    group_aware_memrl_value_profile,
    group_aware_similarity_memory_profile,
    memrl_value_profile,
    no_memory_profile,
    similarity_memory_profile,
)
from memrl.memory.qdrant_adapter import QdrantCollectionConfig, QdrantKeyIndex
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

__all__ = [
    "FAILURE_CLASS_METADATA_KEY",
    "PROFILE_A_ID",
    "PROFILE_B_ID",
    "PROFILE_C_ID",
    "PROFILE_GROUP_B_ID",
    "PROFILE_GROUP_C_ID",
    "AppendOnlyOrganizer",
    "ArtifactTextSource",
    "DiscardOrganizer",
    "EpisodeCapsuleFormer",
    "ExactIndexConfig",
    "ExactReferenceIndex",
    "FixedTemplateInjector",
    "FixedTemplateInjectorConfig",
    "GroupAwareMemRLValueSelectionConfig",
    "GroupAwareMemRLValueSelectionPolicy",
    "GroupAwareRecallConfig",
    "GroupAwareSimilarityRecallPolicy",
    "IndexConfigError",
    "KeyVectorIndex",
    "MemRLValueSelectionConfig",
    "MemRLValueSelectionPolicy",
    "MemoryPipelineError",
    "MemoryProfile",
    "MonteCarloUtilityConfig",
    "MonteCarloUtilityUpdater",
    "NoOpCreditPolicy",
    "NoOpMaintainer",
    "NoOpUtilityUpdater",
    "NullInjector",
    "NullRecallPolicy",
    "NullSelectionPolicy",
    "OpenAiEmbeddingProvider",
    "OpenAiEmbeddingProviderError",
    "OutboxIndexDrainer",
    "OutboxStore",
    "ProfileValidationError",
    "QdrantCollectionConfig",
    "QdrantKeyIndex",
    "QueryEmbedder",
    "RawTrajectoryFormer",
    "ScoredKey",
    "ShapedInjectedCreditPolicy",
    "SimilarityRecallConfig",
    "SimilarityRecallPolicy",
    "SimilarityTopKSelectionConfig",
    "SimilarityTopKSelectionPolicy",
    "StandardRetriever",
    "SuccessOnlyOrganizer",
    "Tokenizer",
    "UniformCreditConfig",
    "UniformInjectedCreditPolicy",
    "VectorSource",
    "WhitespaceTokenizer",
    "group_aware_memrl_value_profile",
    "group_aware_similarity_memory_profile",
    "memrl_value_profile",
    "no_memory_profile",
    "similarity_memory_profile",
]
