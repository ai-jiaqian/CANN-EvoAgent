"""Task suite domain models.

Terminology is fixed (see docs/architecture.md section 3): a TaskSuite is a
plugin (e.g. ``cann_bench``), a TaskInstance is one immutable sample in the
suite, a TaskSnapshot is a content-addressed dataset snapshot.
"""

from __future__ import annotations

from typing import Literal, NewType

from pydantic import Field

from memrl.domain.base import DOMAIN_SCHEMA_VERSION, JsonValue, StrictModel

#: Unique identifier of a task suite plugin, e.g. ``"cann_bench"``.
SuiteId = NewType("SuiteId", str)
#: Unique identifier of a task instance within a suite, e.g. ``"mish"``.
InstanceId = NewType("InstanceId", str)

__all__ = [
    "InstanceId",
    "JsonValue",
    "SuiteId",
    "TaskInstance",
    "TaskSnapshot",
    "TaskSuiteRef",
]


class TaskSuiteRef(StrictModel):
    """Reference to a task suite plugin at a pinned version."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    suite_id: SuiteId
    plugin_version: str
    interface_version: str


class TaskSnapshot(StrictModel):
    """Immutable, content-addressed snapshot of a suite's task data.

    ``snapshot_hash`` must be stable across machines for the same data; the
    contract test kit enforces this for every task plugin.
    """

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    suite: TaskSuiteRef
    snapshot_hash: str = Field(min_length=64, max_length=64)
    config: JsonValue = None


class TaskInstance(StrictModel):
    """One immutable sample within a task suite snapshot."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    suite: TaskSuiteRef
    instance_id: InstanceId
    ordinal: int = Field(ge=0)
    config: JsonValue = None
