#!/usr/bin/env python3
"""Read-only neural-embedding replay over sealed historical CANN Memory.

The replay never mutates or reinterprets the historical store. It loads the
exact searchable Memory text and recorded retrieval queries from SQLite/CAS,
embeds both through one registered provider, computes brute-force cosine, and
reports same-operator retrieval diagnostics. Provider failure is terminal: the
script never falls back to a lexical/hash fixture.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(_ROOT / "python"))

from memrl.experiment.resources import (  # noqa: E402
    load_resource_registry,
    resolve_embedding_deployment,
)
from memrl.memory.embeddings import QueryEmbedder  # noqa: E402
from memrl.memory.openai_embeddings import OpenAiEmbeddingProvider  # noqa: E402
from memrl.runtimes import CredentialBroker  # noqa: E402
from memrl.tasks.cann_bench import cann_retrieval_descriptor  # noqa: E402

_TASK_PATTERN = re.compile(
    r"(?:CANN Bench `(?P<legacy>[a-z0-9_]+)` operator|"
    r"CANN Bench operator:\s*(?P<descriptor>[a-z][a-z0-9_]*))",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class HistoricalMemory:
    memory_id: str
    instance_id: str
    searchable_text: str


@dataclass(frozen=True)
class HistoricalQuery:
    instance_id: str
    query_text: str


def _artifact_bytes(artifact_root: Path, sha256: str) -> bytes:
    if not re.fullmatch(r"[0-9a-f]{64}", sha256):
        raise ValueError("historical Memory has an invalid searchable artifact reference")
    path = artifact_root / "sha256" / sha256[:2] / sha256
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError(f"historical artifact hash mismatch: {sha256}")
    return raw


def load_historical_corpus(run_root: Path) -> tuple[list[HistoricalMemory], list[HistoricalQuery]]:
    """Load active Memory and exact recorded query text without opening a writer."""
    run_root = run_root.resolve()
    stores = sorted((run_root / "engine" / "runs").glob("*/events.sqlite"))
    if len(stores) != 1:
        raise ValueError("historical run must contain exactly one Engine SQLite store")
    store = stores[0]
    artifact_root = store.parent / "artifacts"
    connection = sqlite3.connect(f"file:{store}?mode=ro", uri=True)
    try:
        memory_rows = connection.execute(
            """
            SELECT m.memory_id, m.searchable_view_ref, m.provenance_json
            FROM memory_entries AS m
            JOIN memory_status AS s ON s.memory_id = m.memory_id
            WHERE s.status = 'active'
            ORDER BY m.created_seq, m.memory_id
            """
        ).fetchall()
        decision_rows = connection.execute(
            """
            SELECT record_json
            FROM retrieval_decisions
            WHERE kind = 'candidates_recalled'
            ORDER BY seq, decision_point_id
            """
        ).fetchall()
    finally:
        connection.close()
    memories: list[HistoricalMemory] = []
    for memory_id, text_ref, provenance_json in memory_rows:
        provenance = json.loads(provenance_json)
        instance_id = provenance.get("instance_id")
        if not isinstance(instance_id, str) or not instance_id:
            raise ValueError("historical Memory provenance is missing instance_id")
        searchable_text = _artifact_bytes(artifact_root, text_ref).decode("utf-8")
        if not searchable_text.strip():
            raise ValueError("historical Memory searchable text is empty")
        memories.append(HistoricalMemory(memory_id, instance_id, searchable_text))
    unique_queries: dict[tuple[str, str], HistoricalQuery] = {}
    for (record_json,) in decision_rows:
        record = json.loads(record_json)
        query_text = record.get("query_text")
        if not isinstance(query_text, str) or not query_text.strip():
            raise ValueError("historical retrieval decision has no query_text")
        match = _TASK_PATTERN.search(query_text)
        if match is None:
            raise ValueError("historical CANN query does not expose its instance id")
        instance_id = match.group("legacy") or match.group("descriptor")
        assert instance_id is not None
        unique_queries[(instance_id, query_text)] = HistoricalQuery(instance_id, query_text)
    if not memories or not unique_queries:
        raise ValueError("historical run has no replayable Memory or retrieval query")
    return memories, list(unique_queries.values())


def project_canonical_descriptors(
    memories: list[HistoricalMemory],
    queries: list[HistoricalQuery],
    *,
    public_tasks_root: Path,
) -> tuple[list[HistoricalMemory], list[HistoricalQuery]]:
    """Apply the symmetric descriptor-only representation in memory only.

    This is an analysis projection over sealed historical content: it does not
    write CAS objects, SQLite rows, or Embedding projections. Historical
    experience remains in the sealed payload/renderable artifacts, while both
    query and Memory embedding inputs become the same canonical Task
    descriptor.
    """

    instances = sorted(
        {memory.instance_id for memory in memories} | {query.instance_id for query in queries}
    )
    descriptors = {
        instance: cann_retrieval_descriptor(instance, public_tasks_root / instance / "proto.yaml")
        for instance in instances
    }
    projected_memories = [
        HistoricalMemory(
            memory.memory_id,
            memory.instance_id,
            descriptors[memory.instance_id],
        )
        for memory in memories
    ]
    projected_queries = [
        HistoricalQuery(query.instance_id, descriptors[query.instance_id]) for query in queries
    ]
    return projected_memories, projected_queries


def _embed_batched(provider: QueryEmbedder, texts: list[str]) -> list[list[float]]:
    embed_many = getattr(provider, "embed_many", None)
    if not callable(embed_many):
        return [provider.embed(text) for text in texts]
    max_batch_size = getattr(provider, "max_batch_size", None)
    if not isinstance(max_batch_size, int) or max_batch_size <= 0:
        raise ValueError("batch-capable embedder must declare a positive max_batch_size")
    vectors: list[list[float]] = []
    for start in range(0, len(texts), max_batch_size):
        vectors.extend(embed_many(texts[start : start + max_batch_size]))
    return vectors


def rank_historical_corpus(
    provider: QueryEmbedder,
    memories: list[HistoricalMemory],
    queries: list[HistoricalQuery],
    *,
    top_k: int,
) -> dict[str, object]:
    """Return deterministic same-instance top-k and MRR diagnostics."""
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    memory_vectors = _embed_batched(provider, [memory.searchable_text for memory in memories])
    query_vectors = _embed_batched(provider, [query.query_text for query in queries])
    rows: list[dict[str, object]] = []
    reciprocal_ranks: list[float] = []
    top1_hits = 0
    topk_hits = 0
    for query, query_vector in zip(queries, query_vectors, strict=True):
        scored = sorted(
            (
                (
                    sum(left * right for left, right in zip(query_vector, vector, strict=True)),
                    memory,
                )
                for memory, vector in zip(memories, memory_vectors, strict=True)
            ),
            key=lambda item: (-item[0], item[1].memory_id),
        )
        first_relevant = next(
            (
                rank
                for rank, (_, memory) in enumerate(scored, start=1)
                if memory.instance_id == query.instance_id
            ),
            None,
        )
        reciprocal_rank = 0.0 if first_relevant is None else 1.0 / first_relevant
        reciprocal_ranks.append(reciprocal_rank)
        if scored and scored[0][1].instance_id == query.instance_id:
            top1_hits += 1
        if any(memory.instance_id == query.instance_id for _, memory in scored[:top_k]):
            topk_hits += 1
        rows.append(
            {
                "query_instance_id": query.instance_id,
                "first_same_instance_rank": first_relevant,
                "top": [
                    {
                        "memory_id": memory.memory_id,
                        "memory_instance_id": memory.instance_id,
                        "cosine": score,
                    }
                    for score, memory in scored[:top_k]
                ],
            }
        )
    count = len(queries)
    return {
        "schema_version": 1,
        "model_id": provider.model_id,
        "model_version": provider.model_version,
        "dimension": provider.dimension,
        "memory_count": len(memories),
        "query_count": count,
        "top_k": top_k,
        "top1_same_instance_rate": top1_hits / count,
        "topk_same_instance_rate": topk_hits / count,
        "mean_reciprocal_rank": sum(reciprocal_ranks) / count,
        "queries": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument(
        "--registry",
        type=Path,
        default=_ROOT / "configs" / "experiment-resources.v1.json",
    )
    parser.add_argument(
        "--embedding-deployment-id",
        default="openai_text_embedding_3_large_v1",
    )
    parser.add_argument("--credential-source-dir", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument(
        "--canonical-descriptor-public-tasks-root",
        type=Path,
        help=(
            "Read frozen public-tasks/<task>/proto.yaml and apply the new "
            "descriptor representation in memory for a read-only replay"
        ),
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    loaded = load_resource_registry(args.registry)
    resolved = resolve_embedding_deployment(loaded, args.embedding_deployment_id)
    provider = OpenAiEmbeddingProvider.from_resolved_deployment(
        resolved,
        credential_broker=CredentialBroker(args.credential_source_dir),
    )
    memories, queries = load_historical_corpus(args.run_root)
    if args.canonical_descriptor_public_tasks_root is not None:
        memories, queries = project_canonical_descriptors(
            memories,
            queries,
            public_tasks_root=args.canonical_descriptor_public_tasks_root,
        )
    result = rank_historical_corpus(provider, memories, queries, top_k=args.top_k)
    result["canonical_descriptor_projection"] = (
        args.canonical_descriptor_public_tasks_root is not None
    )
    result["embedding_deployment_id"] = resolved.embedding_deployment_id
    result["embedding_entry_sha256"] = resolved.entry_sha256
    result["registry_sha256"] = resolved.registry_sha256
    encoded = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        sys.stdout.write(encoded)
    else:
        args.output.write_text(encoded, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
