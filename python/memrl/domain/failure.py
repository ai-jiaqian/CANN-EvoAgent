"""Trusted infrastructure interruptions; not model-authored task failures."""

from __future__ import annotations

import re


class InfrastructureFailure(RuntimeError):
    def __init__(self, message: str, *, stage: str, retryable: bool) -> None:
        super().__init__(message)
        self.stage = stage
        self.retryable = retryable


def transient_runtime_failure(stage: str, message: str) -> bool:
    """Only known transport signatures, never the worker default stage alone."""
    if stage not in {"provider_transport", "infra.provider"}:
        return False
    lowered = message.lower()
    if any(
        token in lowered
        for token in ("redirect", "abort", "cancel", "schema", "usage", "raw_capture")
    ):
        return False
    return bool(re.search(r"(?:http|gateway)\s+(?:429|5\d\d)\b", lowered)) or any(
        token in lowered
        for token in (
            "fetch failed",
            "connection refused",
            "connection reset",
            "econnreset",
            "econnrefused",
            "network is unreachable",
            "connect timeout",
            "timed out",
            "exceeded the configured",
        )
    )
