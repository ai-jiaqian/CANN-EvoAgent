"""Group-aware recall v2: hand-computed group ranking and full expansion."""

from __future__ import annotations

import pytest

from conftest import (
    DictVectorSource,
    FakeEmbedder,
    make_context,
    make_embedding_payload,
    make_memory_entry,
    make_memory_view,
    make_retrieval_key,
)
from memrl.contracts.memory import GroupedCandidateSet
from memrl.memory.errors import MemoryPipelineError
from memrl.memory.index import ExactIndexConfig
from memrl.memory.recall import GroupAwareRecallConfig, GroupAwareSimilarityRecallPolicy


def _policy(*, top_k_groups: int | None = None) -> tuple[GroupAwareSimilarityRecallPolicy, object]:
    vectors = {
        "mem-a1": [1.0, 0.0],
        "mem-a2": [0.6, 0.8],
        "mem-b1": [0.8, 0.6],
    }
    embeddings = {}
    for memory_id, vector in vectors.items():
        payload = make_embedding_payload(memory_id, vector)
        embeddings[str(payload.ref.embedding_ref)] = (payload.ref, payload.vector)
    policy = GroupAwareSimilarityRecallPolicy(
        embedder=FakeEmbedder(vectors={"query": [1.0, 0.0]}),
        vector_source=DictVectorSource(embeddings),
        index_config=ExactIndexConfig(
            namespace="run-1",
            index_version="exact_v1",
            model_id="mock-embedder",
            model_version="1.0",
            dimension=2,
            dtype="f4",
        ),
        config=GroupAwareRecallConfig(top_k_groups=top_k_groups),
    )
    entries = []
    keys = []
    for memory_id in vectors:
        entry = make_memory_entry(memory_id=memory_id)
        group = (
            ("suite-a", "instance-a")
            if memory_id.startswith("mem-a")
            else (
                "suite-a",
                "instance-b",
            )
        )
        entry = entry.model_copy(
            update={
                "provenance": entry.provenance.model_copy(
                    update={"suite_id": group[0], "instance_id": group[1]}
                )
            }
        )
        payload = make_embedding_payload(memory_id, vectors[memory_id])
        entries.append(entry)
        keys.append(
            make_retrieval_key(
                key_id=f"key-{memory_id}",
                memory_id=memory_id,
                embedding_ref=str(payload.ref.embedding_ref),
            )
        )
    return policy, make_memory_view(entries=tuple(entries), keys=tuple(keys))


def test_top_groups_expand_every_member_with_inherited_group_score() -> None:
    policy, view = _policy(top_k_groups=2)
    recalled = policy.recall("query", view, make_context(query_text="query"))

    assert isinstance(recalled, GroupedCandidateSet)
    assert [str(candidate.memory_id) for candidate in recalled.candidates] == [
        "mem-a1",
        "mem-a2",
        "mem-b1",
    ]
    assert [candidate.similarity for candidate in recalled.candidates] == pytest.approx(
        [1.0, 1.0, 0.8]
    )
    assert recalled.selected_group_ids == [
        '["suite-a","instance-a"]',
        '["suite-a","instance-b"]',
    ]
    assert recalled.group_scores == {
        '["suite-a","instance-a"]': pytest.approx(1.0),
        '["suite-a","instance-b"]': pytest.approx(0.8),
    }


def test_top_one_group_returns_all_memories_not_one_representative() -> None:
    policy, view = _policy(top_k_groups=1)
    recalled = policy.recall("query", view, make_context(query_text="query"))

    assert [str(candidate.memory_id) for candidate in recalled.candidates] == [
        "mem-a1",
        "mem-a2",
    ]
    assert len({candidate.recall_group_id for candidate in recalled.candidates}) == 1


def test_group_recall_fails_closed_when_hit_has_no_memory_entry() -> None:
    policy, view = _policy(top_k_groups=1)
    incomplete = view.model_copy(update={"entries": view.entries[1:]})

    with pytest.raises(MemoryPipelineError, match="missing MemoryEntry"):
        policy.recall("query", incomplete, make_context(query_text="query"))
