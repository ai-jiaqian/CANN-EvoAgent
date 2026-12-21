"""Domain model invariants: immutability, strictness, canonical JSON."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from conftest import (
    fake_hash,
    make_memory_entry,
    make_run,
    make_utility,
)
from memrl.domain.base import canonical_json
from memrl.domain.episode import EpisodeStatus
from memrl.domain.memory import MemoryKind


def test_models_are_frozen() -> None:
    entry = make_memory_entry()
    with pytest.raises(ValidationError):
        entry.namespace = "other"  # type: ignore[misc]


def test_extra_fields_forbidden() -> None:
    with pytest.raises(ValidationError):
        make_memory_entry().model_validate(
            {**make_memory_entry().model_dump(mode="json"), "surprise": 1}
        )


def test_strict_types_reject_coercion() -> None:
    run = make_run().model_dump(mode="json")
    run["replicate_index"] = "0"  # string must not coerce to int
    with pytest.raises(ValidationError):
        make_run().model_validate(run)


def test_hash_fields_enforce_length() -> None:
    entry = make_memory_entry().model_dump(mode="json")
    entry["content_hash"] = "tooshort"
    with pytest.raises(ValidationError):
        make_memory_entry().model_validate(entry)


def test_canonical_json_is_deterministic() -> None:
    entry_a = make_memory_entry()
    entry_b = make_memory_entry()
    assert canonical_json(entry_a) == canonical_json(entry_b)
    assert canonical_json(entry_a) == canonical_json(entry_a.model_dump(mode="json"))


def test_canonical_json_key_ordering() -> None:
    assert canonical_json({"b": 1, "a": 2}) == '{"a":2,"b":1}'


def test_memory_kind_and_status_enums() -> None:
    assert MemoryKind.EPISODE.value == "episode"
    assert EpisodeStatus.INVALID_LOG.value == "invalid_log"


def test_utility_defaults_to_global_context() -> None:
    estimate = make_utility()
    assert estimate.context_key == "global"
    assert estimate.visits == 0


def test_provenance_event_range_is_pair() -> None:
    entry = make_memory_entry().model_dump(mode="json")
    entry["provenance"]["event_range"] = [1, 2, 3]
    with pytest.raises(ValidationError):
        make_memory_entry().model_validate(entry)


def test_distinct_content_yields_distinct_hashes() -> None:
    assert fake_hash("a") != fake_hash("b")
