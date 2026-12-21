"""Vector encoding and cosine similarity."""

from __future__ import annotations

import pytest

from memrl.storage.vectors import cosine_similarity, decode_vector, encode_vector


def test_f4_roundtrip() -> None:
    vec = [1.5, -2.25, 0.0]
    decoded = decode_vector(encode_vector(vec, "f4"), "f4")
    assert decoded == pytest.approx(vec, abs=1e-6)


def test_f8_roundtrip_exact() -> None:
    vec = [1.5, -2.25, 1e-300]
    assert decode_vector(encode_vector(vec, "f8"), "f8") == vec


def test_cosine_known_values() -> None:
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0)
    assert cosine_similarity([1.0, 1.0], [1.0, 1.0]) == pytest.approx(1.0)


def test_cosine_zero_norm_is_zero() -> None:
    assert cosine_similarity([0.0, 0.0], [1.0, 1.0]) == 0.0


def test_dimension_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        cosine_similarity([1.0], [1.0, 2.0])


def test_decode_bad_length_raises() -> None:
    with pytest.raises(ValueError):
        decode_vector(b"\x00\x00\x00", "f4")
