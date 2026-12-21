"""Storage error types. All are fail-closed: callers must abort, not degrade."""

from __future__ import annotations


class StoreError(Exception):
    """Base class for canonical-store failures."""


class DuplicateOperationError(StoreError):
    """Conflicting reuse of an ``operation_id`` with a different event."""


class ArtifactIntegrityError(StoreError):
    """Stored artifact bytes do not match their content address."""
