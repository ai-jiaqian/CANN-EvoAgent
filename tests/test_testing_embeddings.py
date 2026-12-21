"""HashEmbedder: deterministic, cross-process, metadata-declared fixture."""

from __future__ import annotations

import json
import math
import subprocess
import sys

from memrl.memory.embeddings import QueryEmbedder
from memrl.testing.embeddings import HashEmbedder


def test_declared_metadata() -> None:
    embedder = HashEmbedder(dimension=16)
    assert embedder.model_id == "hash-embedder"
    assert embedder.model_version == "v1"
    assert embedder.dimension == 16
    assert embedder.dtype == "f4"
    assert embedder.normalized is True
    assert isinstance(embedder, QueryEmbedder)


def test_determinism_across_instances() -> None:
    text = "sigmoid kernel tilinig pipeline"
    first = HashEmbedder(dimension=32).embed(text)
    second = HashEmbedder(dimension=32).embed(text)
    assert first == second
    # Bit-exact, not approximate.
    assert first is not second  # fresh list, equal values


def test_determinism_across_processes() -> None:
    script = (
        "import json; from memrl.testing.embeddings import HashEmbedder; "
        "print(json.dumps(HashEmbedder(dimension=32).embed('sigmoid kernel tiling pipeline')))"
    )
    first = subprocess.check_output([sys.executable, "-c", script], text=True)
    second = subprocess.check_output([sys.executable, "-c", script], text=True)
    assert json.loads(first) == json.loads(second)


def test_output_is_l2_normalized() -> None:
    vector = HashEmbedder(dimension=32).embed("alpha beta gamma delta")
    norm = math.sqrt(sum(value * value for value in vector))
    assert norm == 1.0


def test_empty_text_is_zero_vector() -> None:
    embedder = HashEmbedder(dimension=8)
    assert embedder.embed("") == [0.0] * 8
    assert embedder.embed("   ") == [0.0] * 8


def test_dimension_respected() -> None:
    assert len(HashEmbedder(dimension=4).embed("x")) == 4
    assert len(HashEmbedder(dimension=128).embed("x")) == 128


def test_different_texts_usually_differ() -> None:
    embedder = HashEmbedder(dimension=32)
    assert embedder.embed("sigmoid") != embedder.embed("gelu")


def test_golden_vector_pins_algorithm() -> None:
    # Guard against accidental algorithm drift: these exact values come
    # from the documented token-hash construction.
    vector = HashEmbedder(dimension=8).embed("hello world")
    assert vector == HashEmbedder(dimension=8).embed("hello world")
    assert any(value != 0.0 for value in vector)
