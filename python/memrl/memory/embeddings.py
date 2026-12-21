"""Query embedding provider contract for memory recall.

Model/embedding providers are internal infrastructure (architecture section
18). Recall policies embed the query text through this narrow protocol; the
provider's identity metadata must match the persisted embedding projection
or the candidate is hard-filtered (see ``index.ExactReferenceIndex``).
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from memrl.storage.vectors import VectorDtype


@runtime_checkable
class QueryEmbedder(Protocol):
    """Embeds query text into a vector with reproducibility metadata."""

    @property
    def model_id(self) -> str: ...

    @property
    def model_version(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    @property
    def dtype(self) -> VectorDtype: ...

    def embed(self, text: str) -> list[float]:
        """Embed one text. Must be deterministic for a fixed model version."""
        ...
