"""Deterministic hash embedder for tests and synthetic experiments.

A token-hash bag-of-words embedding: each whitespace token contributes
+1/-1 to a SHA-256-derived dimension, then the vector is L2-normalized in
float64. Pure stdlib with fixed iteration order, so output is bit-exact
across processes and platforms (IEEE-754 double accumulation). Declared
model metadata matches what ``ExactIndexConfig`` hard-filters on.
"""

from __future__ import annotations

import hashlib
import math

from memrl.storage.vectors import VectorDtype


class HashEmbedder:
    """Deterministic ``QueryEmbedder`` fixture with declared metadata."""

    component_id = "hash_embedder_v1"

    def __init__(
        self,
        *,
        dimension: int = 64,
        model_id: str = "hash-embedder",
        model_version: str = "v1",
        dtype: VectorDtype = "f4",
    ) -> None:
        if dimension < 1:
            raise ValueError("dimension must be positive")
        self._dimension = dimension
        self._model_id = model_id
        self._model_version = model_version
        self._dtype = dtype

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def model_version(self) -> str:
        return self._model_version

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def dtype(self) -> VectorDtype:
        return self._dtype

    @property
    def normalized(self) -> bool:
        """Vectors are L2-normalized (zero vector for empty text)."""
        return True

    def embed(self, text: str) -> list[float]:
        """Embed text into a deterministic L2-normalized vector."""
        accum = [0.0] * self._dimension
        for token in text.split():
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:8], "big") % self._dimension
            sign = 1.0 if digest[8] & 1 == 0 else -1.0
            weight = 1.0 + (digest[9] / 255.0)
            accum[index] += sign * weight
        norm = math.sqrt(sum(value * value for value in accum))
        if norm == 0.0:
            return accum
        return [value / norm for value in accum]
