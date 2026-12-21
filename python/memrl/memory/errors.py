"""Memory pipeline error types. All are fail-closed: callers abort, never degrade."""

from __future__ import annotations


class MemoryPipelineError(Exception):
    """Base class for memory pipeline failures."""


class FormingError(MemoryPipelineError):
    """A Former cannot produce a memory from the given episode evidence.

    Fail-closed for Memory insertion: non-JSON-safe payloads, malformed tool
    evidence, or leakage guard violations produce no Memory draft. The Engine
    records the rejection without rewriting an otherwise valid Task result or
    discarding Credit/Q for previously injected Memories.
    """


class ProfileValidationError(MemoryPipelineError):
    """A ``MemoryProfile`` composes incompatible policies/components."""


class IndexConfigError(MemoryPipelineError):
    """Vector index configuration or version mismatch."""
