"""Shared domain primitives.

All domain models are strict Pydantic v2 models: immutable, extra fields
forbidden, assignment validated. ``model_extra`` and ``**kwargs`` are never
used for extension; schema evolution happens through explicit
``schema_version`` fields.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict
from pydantic import JsonValue as PydanticJsonValue

#: Version of the domain schema set as a whole. Bumped on any breaking change.
DOMAIN_SCHEMA_VERSION: Literal[1] = 1


class StrictModel(BaseModel):
    """Base for all domain models: frozen, strict, no extra fields."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
        validate_assignment=True,
    )


# ``pydantic.JsonValue`` is a named recursive type that validates and emits a
# JSON-safe tree without relying on ``Any`` or an implicit recursive alias.
JsonValue = PydanticJsonValue


def new_id() -> str:
    """Generate a new random identifier (uuid4 hex)."""
    return uuid4().hex


def utc_aware(value: datetime) -> datetime:
    """Require a timezone-aware datetime and normalize it to UTC.

    Naive datetimes are rejected: canonical events must carry an unambiguous
    wall-clock reading that round-trips through ISO-8601 text storage.
    """
    if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
        raise ValueError("datetime must be timezone-aware")
    return value.astimezone(timezone.utc)


def canonical_json(value: Any) -> str:
    """Serialize a Pydantic model (or plain JSON value) to canonical JSON.

    Canonical form: sorted keys, compact separators, UTF-8, trailing newline
    omitted. Used for content hashing and stable audit exports.
    """
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
