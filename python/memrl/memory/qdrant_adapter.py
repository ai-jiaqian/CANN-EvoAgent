"""Qdrant server vector-index adapter (optional dependency).

Qdrant is a *rebuildable index only* — never the source of memory content
or utility (architecture boundary). This adapter talks to a Qdrant server
through ``qdrant-client`` directly (no MemOS). It stores exactly one point
per retrieval key; the payload carries IDs/scope/version only:

``memory_id``, ``retrieval_key_id``, ``namespace``, ``index_version``,
``embedding_ref``.

No memory text, no utility/Q values ever enter the index: status and
utility change over time and are enforced query-side against the canonical
store (the exact reference index is the formal query path).

Collection config versioning: the collection name embeds the declared
``config_version``, the ``index_version`` and a fingerprint of the vector
config, so an incompatible config can never silently reuse a collection.
``ensure_collection`` verifies an existing collection's vector params and
raises on mismatch (fail-closed). Exact search (``SearchParams(exact=True)``)
is the default and only mode: formal small runs require exact top-k.

Install with the optional extra: ``pip install memrl-framework[qdrant]``.
"""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

from pydantic import Field

from memrl.domain.base import DOMAIN_SCHEMA_VERSION, StrictModel, canonical_json
from memrl.domain.memory import EmbeddingRef, RetrievalKey
from memrl.memory.errors import IndexConfigError, MemoryPipelineError
from memrl.memory.index import ScoredKey

if TYPE_CHECKING:  # pragma: no cover - typing only
    from qdrant_client import QdrantClient

try:  # optional dependency: adapter construction fails closed without it
    from qdrant_client import models as _qmodels
except ImportError:  # pragma: no cover - exercised only without the extra
    _qmodels = None  # type: ignore[assignment]

_QDRANT_EXTRA_HINT = "install the optional dependency: pip install memrl-framework[qdrant]"


class QdrantCollectionConfig(StrictModel):
    """Versioned collection contract for one rebuildable index."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    config_version: str = Field(default="qdrant_v1", min_length=1)
    index_version: str = Field(min_length=1)
    dimension: int = Field(gt=0)
    dtype: Literal["f4"] = "f4"
    distance: Literal["cosine"] = "cosine"

    @property
    def fingerprint(self) -> str:
        """Short hash of the vector-relevant config, for name versioning."""
        blob = canonical_json(
            {
                "config_version": self.config_version,
                "index_version": self.index_version,
                "dimension": self.dimension,
                "dtype": self.dtype,
                "distance": self.distance,
            }
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

    @property
    def collection_name(self) -> str:
        """Deterministic, config-versioned collection name (charset-safe)."""

        def clean(part: str) -> str:
            return "".join(c if c.isalnum() or c in "_-" else "-" for c in part)

        return f"memrl-{clean(self.config_version)}-{clean(self.index_version)}-{self.fingerprint}"


class QdrantKeyIndex:
    """One point per retrieval key on a Qdrant server. Rebuildable."""

    def __init__(self, *, client: QdrantClient, config: QdrantCollectionConfig) -> None:
        if _qmodels is None:
            raise MemoryPipelineError(f"qdrant-client is not installed; {_QDRANT_EXTRA_HINT}")
        self._client = client
        self._config = config

    @property
    def index_version(self) -> str:
        return self._config.index_version

    @property
    def collection_name(self) -> str:
        return self._config.collection_name

    def _point_id(self, retrieval_key_id: str) -> str:
        """Deterministic UUID per (collection, key): idempotent upsert/tombstone."""
        return str(
            uuid.uuid5(uuid.NAMESPACE_URL, f"memrl:{self.collection_name}:{retrieval_key_id}")
        )

    # ------------------------------------------------------------------
    # Collection lifecycle
    # ------------------------------------------------------------------

    def ensure_collection(self) -> str:
        """Create the collection if absent; verify config if present."""
        models = _qmodels
        name = self.collection_name
        if self._client.collection_exists(name):
            info = self._client.get_collection(name)
            vectors = info.config.params.vectors
            if not isinstance(vectors, models.VectorParams):
                raise IndexConfigError(
                    f"collection {name!r} uses named/multiple vectors; "
                    "expected a single unnamed vector config"
                )
            if vectors.size != self._config.dimension or (
                vectors.distance != models.Distance.COSINE
            ):
                raise IndexConfigError(
                    f"collection {name!r} vector config "
                    f"(size={vectors.size}, distance={vectors.distance}) does not match "
                    f"the declared config (size={self._config.dimension}, distance=cosine)"
                )
            return name
        self._client.create_collection(
            collection_name=name,
            vectors_config=models.VectorParams(
                size=self._config.dimension, distance=models.Distance.COSINE
            ),
        )
        return name

    def rebuild(self) -> str:
        """Drop and recreate the collection (full re-index from canonical store)."""
        name = self.collection_name
        if self._client.collection_exists(name):
            self._client.delete_collection(name)
        return self.ensure_collection()

    def health(self) -> bool:
        """Server reachable and the versioned collection present."""
        try:
            self._client.get_collections()
            return bool(self._client.collection_exists(self.collection_name))
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Point operations
    # ------------------------------------------------------------------

    def _validate_key(self, key: RetrievalKey, embedding: EmbeddingRef) -> None:
        if key.index_version != self._config.index_version:
            raise IndexConfigError(
                f"retrieval key {key.retrieval_key_id} has index version "
                f"{key.index_version!r}, expected {self._config.index_version!r}"
            )
        if key.embedding_ref != embedding.embedding_ref:
            raise MemoryPipelineError(
                f"retrieval key {key.retrieval_key_id} references embedding "
                f"{key.embedding_ref}, got {embedding.embedding_ref}"
            )
        if embedding.dimension != self._config.dimension or (embedding.dtype != self._config.dtype):
            raise IndexConfigError(
                f"embedding {embedding.embedding_ref} metadata "
                f"(dimension={embedding.dimension}, dtype={embedding.dtype}) does not "
                f"match collection config (dimension={self._config.dimension}, "
                f"dtype={self._config.dtype})"
            )

    def upsert_key(
        self, key: RetrievalKey, embedding: EmbeddingRef, vector: Sequence[float]
    ) -> None:
        """Insert or replace one point. Idempotent by deterministic point ID."""
        models = _qmodels
        self._validate_key(key, embedding)
        if len(vector) != self._config.dimension:
            raise MemoryPipelineError(
                f"vector length {len(vector)} does not match collection dimension "
                f"{self._config.dimension}"
            )
        payload: dict[str, Any] = {
            "memory_id": str(key.memory_id),
            "retrieval_key_id": str(key.retrieval_key_id),
            "namespace": key.namespace,
            "index_version": key.index_version,
            "embedding_ref": embedding.embedding_ref,
        }
        self._client.upsert(
            collection_name=self.collection_name,
            points=[
                models.PointStruct(
                    id=self._point_id(key.retrieval_key_id),
                    vector=list(vector),
                    payload=payload,
                )
            ],
        )

    def tombstone_key(self, retrieval_key_id: str) -> None:
        """Delete one point. Idempotent: deleting an absent point is a no-op."""
        models = _qmodels
        self._client.delete(
            collection_name=self.collection_name,
            points_selector=models.PointIdsList(points=[self._point_id(retrieval_key_id)]),
        )

    def search_keys(
        self,
        vector: Sequence[float],
        k: int,
        *,
        namespace: str | None = None,
    ) -> list[ScoredKey]:
        """Exact top-k cosine search, optionally hard-filtered by namespace."""
        models = _qmodels
        if len(vector) != self._config.dimension:
            raise MemoryPipelineError(
                f"query dimension {len(vector)} does not match collection dimension "
                f"{self._config.dimension}"
            )
        query_filter = None
        if namespace is not None:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(key="namespace", match=models.MatchValue(value=namespace))
                ]
            )
        if k < 0:
            raise ValueError("k must be non-negative")
        if k == 0:
            return []
        # Group in the database so several retrieval keys belonging to one
        # memory cannot consume all top-k slots. Phase A operates on memory
        # items, not key points.
        response = self._client.query_points_groups(
            collection_name=self.collection_name,
            query=list(vector),
            group_by="memory_id",
            group_size=1,
            limit=k,
            query_filter=query_filter,
            search_params=models.SearchParams(exact=True),
            with_payload=True,
        )
        results: list[ScoredKey] = []
        for group in response.groups:
            if not group.hits:
                continue
            point = group.hits[0]
            payload = point.payload or {}
            results.append(
                ScoredKey(
                    retrieval_key_id=str(payload["retrieval_key_id"]),
                    memory_id=str(payload["memory_id"]),
                    score=float(point.score),
                )
            )
        results.sort(key=lambda hit: (-hit.score, hit.memory_id, hit.retrieval_key_id))
        return results[:k]
