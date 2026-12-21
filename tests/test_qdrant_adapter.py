"""Qdrant adapter contract tests with a fake client; no network required."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from qdrant_client import QdrantClient, models

from conftest import make_embedding_payload, make_retrieval_key
from memrl.memory.errors import IndexConfigError, MemoryPipelineError
from memrl.memory.index import ExactIndexConfig, ExactReferenceIndex
from memrl.memory.qdrant_adapter import QdrantCollectionConfig, QdrantKeyIndex


class FakeQdrantClient:
    def __init__(self) -> None:
        self.exists = False
        self.created: list[dict[str, Any]] = []
        self.upserts: list[dict[str, Any]] = []
        self.deletes: list[dict[str, Any]] = []
        self.queries: list[dict[str, Any]] = []
        self.groups: list[Any] = []

    def collection_exists(self, name: str) -> bool:
        return self.exists

    def create_collection(self, **kwargs: Any) -> None:
        self.created.append(kwargs)
        self.exists = True

    def delete_collection(self, name: str) -> None:
        self.exists = False

    def get_collection(self, name: str) -> Any:
        return SimpleNamespace(
            config=SimpleNamespace(
                params=SimpleNamespace(
                    vectors=models.VectorParams(size=3, distance=models.Distance.COSINE)
                )
            )
        )

    def get_collections(self) -> Any:
        return SimpleNamespace(collections=[])

    def upsert(self, **kwargs: Any) -> None:
        self.upserts.append(kwargs)

    def delete(self, **kwargs: Any) -> None:
        self.deletes.append(kwargs)

    def query_points_groups(self, **kwargs: Any) -> Any:
        self.queries.append(kwargs)
        return SimpleNamespace(groups=self.groups)


def _index(client: FakeQdrantClient, dimension: int = 3) -> QdrantKeyIndex:
    return QdrantKeyIndex(
        client=client,  # type: ignore[arg-type]
        config=QdrantCollectionConfig(index_version="exact_v1", dimension=dimension),
    )


def test_collection_name_is_versioned_and_creation_is_idempotent() -> None:
    client = FakeQdrantClient()
    index = _index(client)
    first = index.ensure_collection()
    second = index.ensure_collection()
    assert first == second == index.collection_name
    assert len(client.created) == 1
    assert "exact_v1" in first


def test_upsert_payload_contains_only_index_metadata() -> None:
    client = FakeQdrantClient()
    index = _index(client)
    index.ensure_collection()
    embedding = make_embedding_payload(vector=[1.0, 0.0, 0.0]).ref
    key = make_retrieval_key(embedding_ref=embedding.embedding_ref)
    index.upsert_key(key, embedding, [1.0, 0.0, 0.0])
    point = client.upserts[0]["points"][0]
    assert set(point.payload) == {
        "memory_id",
        "retrieval_key_id",
        "namespace",
        "index_version",
        "embedding_ref",
    }
    assert "q" not in point.payload
    assert "content" not in point.payload


def test_upsert_rejects_version_dimension_and_embedding_mismatch() -> None:
    client = FakeQdrantClient()
    index = _index(client)
    embedding = make_embedding_payload(vector=[1.0, 0.0, 0.0]).ref
    wrong_version = make_retrieval_key(embedding_ref=embedding.embedding_ref).model_copy(
        update={"index_version": "other"}
    )
    with pytest.raises(IndexConfigError):
        index.upsert_key(wrong_version, embedding, [1.0, 0.0, 0.0])
    with pytest.raises(MemoryPipelineError, match="vector length"):
        index.upsert_key(
            make_retrieval_key(embedding_ref=embedding.embedding_ref), embedding, [1.0]
        )


def test_exact_grouped_search_filters_namespace_and_sorts_ties() -> None:
    client = FakeQdrantClient()
    index = _index(client)
    client.groups = [
        SimpleNamespace(
            hits=[
                SimpleNamespace(
                    score=0.9,
                    payload={"retrieval_key_id": "key-b", "memory_id": "mem-b"},
                )
            ]
        ),
        SimpleNamespace(
            hits=[
                SimpleNamespace(
                    score=0.9,
                    payload={"retrieval_key_id": "key-a", "memory_id": "mem-a"},
                )
            ]
        ),
    ]
    hits = index.search_keys([1.0, 0.0, 0.0], 2, namespace="arm-B")
    assert [hit.memory_id for hit in hits] == ["mem-a", "mem-b"]
    query = client.queries[0]
    assert query["group_by"] == "memory_id"
    assert query["group_size"] == 1
    assert query["search_params"].exact is True
    assert query["query_filter"].must[0].key == "namespace"
    assert query["query_filter"].must[0].match.value == "arm-B"


def test_tombstone_is_idempotent_by_deterministic_point_id() -> None:
    client = FakeQdrantClient()
    index = _index(client)
    index.tombstone_key("key-1")
    index.tombstone_key("key-1")
    first = client.deletes[0]["points_selector"].points[0]
    second = client.deletes[1]["points_selector"].points[0]
    assert first == second


# Recent in-process clients announce that exact search is already the default.
@pytest.mark.filterwarnings("ignore:Local mode performs exact .*search_params.*:UserWarning")
def test_local_qdrant_exact_top_k_matches_reference() -> None:
    client = QdrantClient(location=":memory:")
    qdrant = QdrantKeyIndex(
        client=client,
        config=QdrantCollectionConfig(index_version="exact_v1", dimension=3),
    )
    qdrant.ensure_collection()
    keys = []
    stored = {}
    rows = (
        ("emb-1", "key-1", "mem-1", [1.0, 0.0, 0.0]),
        ("emb-2", "key-2", "mem-2", [0.8, 0.2, 0.0]),
        ("emb-3", "key-3", "mem-3", [0.0, 1.0, 0.0]),
        # A second key for mem-1 verifies memory-level grouping parity.
        ("emb-4", "key-4", "mem-1", [0.9, 0.1, 0.0]),
    )
    for embedding_name, key_id, memory_id, vector in rows:
        embedding = make_embedding_payload(embedding_name, vector).ref
        key = make_retrieval_key(
            key_id=key_id, memory_id=memory_id, embedding_ref=embedding.embedding_ref
        )
        keys.append(key)
        stored[embedding.embedding_ref] = (embedding, vector)
        qdrant.upsert_key(key, embedding, vector)

    class VectorSource:
        def get_embedding(self, embedding_ref: str):
            return stored.get(embedding_ref)

    reference = ExactReferenceIndex(
        keys=keys,
        active_ids={"mem-1", "mem-2", "mem-3"},
        vector_source=VectorSource(),
        config=ExactIndexConfig(
            namespace="run-1",
            index_version="exact_v1",
            model_id="mock-embedder",
            model_version="1.0",
            dimension=3,
        ),
    )
    expected = reference.search([1.0, 0.0, 0.0], 3)
    actual = qdrant.search_keys([1.0, 0.0, 0.0], 3, namespace="run-1")
    assert [(hit.memory_id, hit.retrieval_key_id) for hit in actual] == [
        (hit.memory_id, hit.retrieval_key_id) for hit in expected
    ]
    assert [hit.score for hit in actual] == pytest.approx([hit.score for hit in expected], abs=1e-6)


def test_health_and_zero_k() -> None:
    client = FakeQdrantClient()
    index = _index(client)
    assert index.health() is False
    index.ensure_collection()
    assert index.health() is True
    assert index.search_keys([1.0, 0.0, 0.0], 0) == []
