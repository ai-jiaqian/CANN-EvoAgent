"""Deterministic embedding vector encoding.

Vectors are persisted as raw little-endian IEEE-754 bytes with an explicit
dtype tag (``f4`` / ``f8``). Encoding is pure stdlib so persistence is
bit-exact across platforms and numpy is not required at the storage layer.
"""

from __future__ import annotations

import struct
from collections.abc import Sequence
from typing import Literal, cast

VectorDtype = Literal["f4", "f8"]

_STRUCT_CODE: dict[str, str] = {"f4": "f", "f8": "d"}


def encode_vector(vector: Sequence[float], dtype: VectorDtype = "f4") -> bytes:
    """Encode a float vector to little-endian bytes in the given dtype."""
    if dtype not in _STRUCT_CODE:
        raise ValueError(f"unsupported dtype: {dtype!r}")
    code = _STRUCT_CODE[dtype]
    return struct.pack(f"<{len(vector)}{code}", *vector)


def decode_vector(data: bytes, dtype: VectorDtype = "f4") -> list[float]:
    """Decode little-endian bytes back to a list of floats."""
    if dtype not in _STRUCT_CODE:
        raise ValueError(f"unsupported dtype: {dtype!r}")
    code = _STRUCT_CODE[dtype]
    size = struct.calcsize(code)
    if len(data) % size != 0:
        raise ValueError("vector byte length is not a multiple of dtype size")
    count = len(data) // size
    return cast("list[float]", list(struct.unpack(f"<{count}{code}", data)))


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity in float64. Zero-norm vectors score 0.0."""
    if len(a) != len(b):
        raise ValueError("vector dimension mismatch")
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b, strict=True):
        dot += x * y
        na += x * x
        nb += y * y
    if na == 0.0 or nb == 0.0:
        return 0.0
    value = float(dot / (na**0.5 * nb**0.5))
    # Cosine is mathematically bounded to [-1, 1]; float64 accumulation of
    # near-parallel vectors can round just outside (e.g. 1.0000000000000002).
    return min(1.0, max(-1.0, value))
