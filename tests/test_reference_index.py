"""Exact reference index: hard filters, dedupe, ties, float32 behavior."""

from __future__ import annotations

import pytest

from conftest import (
    DictVectorSource,
    make_embedding_payload,
    make_retrieval_key,
)
from memrl.memory.errors import MemoryPipelineError
from memrl.memory.index import ExactIndexConfig, ExactReferenceIndex
from memrl.storage.payloads import EmbeddingPayload
from memrl.storage.vectors import cosine_similarity, decode_vector, encode_vector


def _config(**overrides: object) -> ExactIndexConfig:
    base: dict[str, object] = {
        "namespace": "run-1",
        "index_version": "exact_v1",
        "model_id": "mock-embedder",
        "model_version": "1.0",
        "dimension": 2,
        "dtype": "f4",
    }
    base.update(overrides)
    return ExactIndexConfig(**base)  # type: ignore[arg-type]


def _source(*payloads: EmbeddingPayload) -> DictVectorSource:
    return DictVectorSource({p.ref.embedding_ref: (p.ref, p.vector) for p in payloads})


def _key_with_vector(
    key_id: str,
    memory_id: str,
    vector: list[float],
    namespace: str = "run-1",
    index_version: str = "exact_v1",
    dtype: str = "f4",
) -> tuple[object, EmbeddingPayload]:
    payload = make_embedding_payload(f"emb-{key_id}", vector, dtype)
    key = make_retrieval_key(
        key_id,
        memory_id,
        namespace,
        embedding_ref=payload.ref.embedding_ref,
    ).model_copy(update={"index_version": index_version})
    return key, payload


def test_golden_cosine_ranking() -> None:
    k1, p1 = _key_with_vector("key-1", "mem-1", [1.0, 0.0])
    k2, p2 = _key_with_vector("key-2", "mem-2", [1.0, 1.0])
    k3, p3 = _key_with_vector("key-3", "mem-3", [0.0, 1.0])
    index = ExactReferenceIndex(
        keys=[k1, k2, k3],  # type: ignore[list-item]
        active_ids={"mem-1", "mem-2", "mem-3"},
        vector_source=_source(p1, p2, p3),
        config=_config(),
    )
    hits = index.search([1.0, 0.0], k=3)
    assert [h.memory_id for h in hits] == ["mem-1", "mem-2", "mem-3"]
    assert hits[0].score == pytest.approx(1.0)
    assert hits[1].score == pytest.approx(2**-0.5)
    assert hits[2].score == pytest.approx(0.0)


def test_namespace_isolation() -> None:
    k1, p1 = _key_with_vector("key-1", "mem-1", [1.0, 0.0])
    k2, p2 = _key_with_vector("key-2", "mem-2", [1.0, 0.0], namespace="run-2")
    index = ExactReferenceIndex(
        keys=[k1, k2],  # type: ignore[list-item]
        active_ids={"mem-1", "mem-2"},
        vector_source=_source(p1, p2),
        config=_config(),
    )
    hits = index.search([1.0, 0.0], k=10)
    assert [h.memory_id for h in hits] == ["mem-1"]
    assert index.filtered_counts == {"namespace": 1}


def test_inactive_memory_filtered() -> None:
    k1, p1 = _key_with_vector("key-1", "mem-1", [1.0, 0.0])
    k2, p2 = _key_with_vector("key-2", "mem-2", [1.0, 0.0])
    index = ExactReferenceIndex(
        keys=[k1, k2],  # type: ignore[list-item]
        active_ids={"mem-1"},
        vector_source=_source(p1, p2),
        config=_config(),
    )
    hits = index.search([1.0, 0.0], k=10)
    assert [h.memory_id for h in hits] == ["mem-1"]
    assert index.filtered_counts == {"inactive": 1}


def test_index_version_mismatch_filtered() -> None:
    k1, p1 = _key_with_vector("key-1", "mem-1", [1.0, 0.0])
    k2, p2 = _key_with_vector("key-2", "mem-2", [1.0, 0.0], index_version="other_v9")
    index = ExactReferenceIndex(
        keys=[k1, k2],  # type: ignore[list-item]
        active_ids={"mem-1", "mem-2"},
        vector_source=_source(p1, p2),
        config=_config(),
    )
    hits = index.search([1.0, 0.0], k=10)
    assert [h.memory_id for h in hits] == ["mem-1"]
    assert index.filtered_counts == {"index_version": 1}


def test_embedding_metadata_mismatch_filtered() -> None:
    k1, p1 = _key_with_vector("key-1", "mem-1", [1.0, 0.0])
    # f8 embedding against an f4 config: embedding version mismatch.
    k2, p2 = _key_with_vector("key-2", "mem-2", [1.0, 0.0], dtype="f8")
    # Wrong model version.
    k3, p3 = _key_with_vector("key-3", "mem-3", [1.0, 0.0])
    p3 = EmbeddingPayload(
        ref=p3.ref.model_copy(update={"model_version": "9.9"}),
        index_version=p3.index_version,
        vector=p3.vector,
    )
    index = ExactReferenceIndex(
        keys=[k1, k2, k3],  # type: ignore[list-item]
        active_ids={"mem-1", "mem-2", "mem-3"},
        vector_source=_source(p1, p2, p3),
        config=_config(),
    )
    hits = index.search([1.0, 0.0], k=10)
    assert [h.memory_id for h in hits] == ["mem-1"]
    assert index.filtered_counts == {"embedding_mismatch": 2}


def test_multiple_keys_dedupe_by_memory_keeps_best_key() -> None:
    # mem-1 has two keys; the better-scoring key must win the dedupe.
    weak, pw = _key_with_vector("key-a", "mem-1", [1.0, 1.0])
    best, pb = _key_with_vector("key-b", "mem-1", [1.0, 0.0])
    other, po = _key_with_vector("key-c", "mem-2", [0.9, 0.1])
    index = ExactReferenceIndex(
        keys=[weak, best, other],  # type: ignore[list-item]
        active_ids={"mem-1", "mem-2"},
        vector_source=_source(pw, pb, po),
        config=_config(),
    )
    hits = index.search([1.0, 0.0], k=10)
    assert [h.memory_id for h in hits] == ["mem-1", "mem-2"]
    assert hits[0].retrieval_key_id == "key-b"
    assert hits[0].score == pytest.approx(1.0)
    assert hits[1].score == pytest.approx(0.9 / (0.82**0.5))


def test_dedupe_tie_between_keys_uses_key_id() -> None:
    k1, p1 = _key_with_vector("key-b", "mem-1", [1.0, 0.0])
    k2, p2 = _key_with_vector("key-a", "mem-1", [1.0, 0.0])
    index = ExactReferenceIndex(
        keys=[k1, k2],  # type: ignore[list-item]
        active_ids={"mem-1"},
        vector_source=_source(p1, p2),
        config=_config(),
    )
    hits = index.search([1.0, 0.0], k=10)
    assert len(hits) == 1
    assert hits[0].retrieval_key_id == "key-a"


def test_deterministic_ties_ordered_by_memory_id() -> None:
    k1, p1 = _key_with_vector("key-1", "mem-b", [1.0, 0.0])
    k2, p2 = _key_with_vector("key-2", "mem-a", [1.0, 0.0])
    index = ExactReferenceIndex(
        keys=[k1, k2],  # type: ignore[list-item]
        active_ids={"mem-a", "mem-b"},
        vector_source=_source(p1, p2),
        config=_config(),
    )
    first = index.search([1.0, 0.0], k=10)
    second = index.search([1.0, 0.0], k=10)
    assert first == second
    assert [h.memory_id for h in first] == ["mem-a", "mem-b"]


def test_float32_storage_quantization_is_respected() -> None:
    # The index must score against the f4-quantized stored values, not the
    # raw floats. Query [1, 0] vs key [1, 0.1]: quantization measurably
    # changes the score (a parallel query/key pair would not, because both
    # raw and quantized cosines round to 1.0 in float64).
    query = [1.0, 0.0]
    vector = [1.0, 0.1]
    key, payload = _key_with_vector("key-1", "mem-1", vector, dtype="f4")
    index = ExactReferenceIndex(
        keys=[key],  # type: ignore[list-item]
        active_ids={"mem-1"},
        vector_source=_source(payload),
        config=_config(),
    )
    hits = index.search(query, k=1)
    quantized = decode_vector(encode_vector(vector, "f4"), "f4")
    assert quantized[1] != 0.1  # f4 quantization actually happened
    expected = cosine_similarity(query, quantized)
    raw_score = cosine_similarity(query, vector)
    assert expected != raw_score  # this query distinguishes the two
    assert hits[0].score == expected
    assert hits[0].score == pytest.approx(expected)
    assert hits[0].score < 1.0


def test_cosine_similarity_is_clamped_to_unit_range() -> None:
    # float64 accumulation of near-parallel vectors rounds above 1.0; the
    # score must stay within the mathematical [-1, 1] range.
    vector = [1.0, 0.1]
    assert cosine_similarity(vector, vector) == 1.0
    assert cosine_similarity([-1.0, -0.1], vector) == -1.0


def test_missing_embedding_raises_fail_closed() -> None:
    key = make_retrieval_key("key-1", "mem-1", embedding_ref="f" * 64)
    with pytest.raises(MemoryPipelineError, match="missing embedding"):
        ExactReferenceIndex(
            keys=[key],
            active_ids={"mem-1"},
            vector_source=DictVectorSource({}),
            config=_config(),
        )


def test_query_dimension_mismatch_raises() -> None:
    k1, p1 = _key_with_vector("key-1", "mem-1", [1.0, 0.0])
    index = ExactReferenceIndex(
        keys=[k1],  # type: ignore[list-item]
        active_ids={"mem-1"},
        vector_source=_source(p1),
        config=_config(),
    )
    with pytest.raises(MemoryPipelineError, match="dimension"):
        index.search([1.0, 0.0, 0.0], k=1)


def test_zero_norm_vector_scores_zero() -> None:
    k1, p1 = _key_with_vector("key-1", "mem-1", [0.0, 0.0])
    index = ExactReferenceIndex(
        keys=[k1],  # type: ignore[list-item]
        active_ids={"mem-1"},
        vector_source=_source(p1),
        config=_config(),
    )
    assert index.search([1.0, 0.0], k=1)[0].score == 0.0
