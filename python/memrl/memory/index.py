"""Exact reference vector index over persisted RetrievalKeys/embeddings.

This is the canonical, brute-force exact index used by formal small runs
(architecture section 15). It is a *rebuildable projection*: memory content
and utility live in the canonical store; this index only re-scores persisted
retrieval keys against their persisted embeddings.

Hard filters (a key is silently eligible only when all hold):

- ``key.namespace == config.namespace`` (namespace isolation);
- ``key.memory_id`` is active (present in ``active_ids``);
- ``key.index_version == config.index_version``;
- the referenced embedding exists and its ``model_id`` / ``model_version`` /
  ``dimension`` / ``dtype`` match the config (embedding version mismatch).

Filter decisions are counted in ``filtered_counts`` for audit. A key whose
``embedding_ref`` is missing from the vector source is a canonical-store
inconsistency and raises (fail-closed), it is never silently skipped.

Float behavior: persisted vectors are little-endian IEEE-754 in the
configured dtype (``f4`` by default). Cosine similarity accumulates in
float64 over the stored (float32-quantized) values via
``memrl.storage.vectors.cosine_similarity``, so results are bit-exact
reproducible across platforms for a fixed dtype.

Ranking is deterministic: keys sort by ``(-score, memory_id, key_id)``,
then results are deduplicated by ``memory_id`` (best key per memory wins),
then truncated to top-k.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import Literal, Protocol, runtime_checkable

from pydantic import Field

from memrl.domain.base import DOMAIN_SCHEMA_VERSION, StrictModel
from memrl.domain.memory import EmbeddingRef, RetrievalKey
from memrl.memory.errors import MemoryPipelineError
from memrl.storage.vectors import VectorDtype, cosine_similarity, decode_vector, encode_vector


class ExactIndexConfig(StrictModel):
    """Hard-filter and reproducibility contract of the exact index."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    namespace: str = Field(min_length=1)
    index_version: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    model_version: str = Field(min_length=1)
    dimension: int = Field(gt=0)
    dtype: VectorDtype = "f4"


@runtime_checkable
class VectorSource(Protocol):
    """Read access to persisted embeddings (satisfied by SQLiteEventStore)."""

    def get_embedding(self, embedding_ref: str) -> tuple[EmbeddingRef, list[float]] | None: ...


class ScoredKey(StrictModel):
    """One exact-search hit at retrieval-key granularity."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    retrieval_key_id: str = Field(min_length=1)
    memory_id: str = Field(min_length=1)
    score: float


class ExactReferenceIndex:
    """Brute-force exact cosine index built from persisted projections."""

    def __init__(
        self,
        *,
        keys: Sequence[RetrievalKey],
        active_ids: Collection[str],
        vector_source: VectorSource,
        config: ExactIndexConfig,
    ) -> None:
        self._config = config
        self._eligible: list[tuple[RetrievalKey, list[float]]] = []
        self._filtered: dict[str, int] = {}
        for key in keys:
            reason = self._filter_reason(key, active_ids, vector_source)
            if reason is not None:
                self._filtered[reason] = self._filtered.get(reason, 0) + 1
                continue
            assert key.embedding_ref is not None  # guaranteed by _filter_reason
            got = vector_source.get_embedding(key.embedding_ref)
            assert got is not None  # guaranteed by _filter_reason
            # Quantize to the declared storage dtype so scoring always uses
            # the persisted (dtype-quantized) values, regardless of whether
            # the vector source returned raw or already-stored floats. The
            # canonical store decodes stored bytes, so this is idempotent.
            quantized = decode_vector(encode_vector(got[1], config.dtype), config.dtype)
            self._eligible.append((key, quantized))

    def _filter_reason(
        self,
        key: RetrievalKey,
        active_ids: Collection[str],
        vector_source: VectorSource,
    ) -> str | None:
        config = self._config
        if key.namespace != config.namespace:
            return "namespace"
        if key.memory_id not in active_ids:
            return "inactive"
        if key.index_version != config.index_version:
            return "index_version"
        if key.embedding_ref is None:
            return "no_embedding"
        got = vector_source.get_embedding(key.embedding_ref)
        if got is None:
            raise MemoryPipelineError(
                f"retrieval key {key.retrieval_key_id} references missing embedding "
                f"{key.embedding_ref}"
            )
        ref = got[0]
        if (
            ref.model_id != config.model_id
            or ref.model_version != config.model_version
            or ref.dimension != config.dimension
            or ref.dtype != config.dtype
        ):
            return "embedding_mismatch"
        return None

    @property
    def config(self) -> ExactIndexConfig:
        return self._config

    @property
    def filtered_counts(self) -> dict[str, int]:
        """Number of keys excluded per hard-filter reason."""
        return dict(self._filtered)

    @property
    def num_eligible(self) -> int:
        return len(self._eligible)

    def search(self, query_vector: Sequence[float], k: int) -> list[ScoredKey]:
        """Exact top-k cosine search, deduplicated by ``memory_id``.

        Tie-break is the fixed ``(-score, memory_id, retrieval_key_id)`` key;
        dedupe keeps the first occurrence per memory (its best key).
        """
        if k < 0:
            raise ValueError("k must be non-negative")
        if len(query_vector) != self._config.dimension:
            raise MemoryPipelineError(
                f"query dimension {len(query_vector)} does not match index "
                f"dimension {self._config.dimension}"
            )
        scored = [
            ScoredKey(
                retrieval_key_id=key.retrieval_key_id,
                memory_id=key.memory_id,
                score=cosine_similarity(query_vector, vector),
            )
            for key, vector in self._eligible
        ]
        scored.sort(key=lambda p: (-p.score, p.memory_id, p.retrieval_key_id))
        seen: set[str] = set()
        results: list[ScoredKey] = []
        for point in scored:
            if point.memory_id in seen:
                continue
            seen.add(point.memory_id)
            results.append(point)
            if len(results) >= k:
                break
        return results
