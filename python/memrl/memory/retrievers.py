"""Retriever profile: a registered recall + selection pair (architecture 9.3).

Recall and selection are independently replaceable policies, but they are
registered as one retriever profile so the wiring never scatters across the
runner. ``StandardRetriever`` is a pure composition container.
"""

from __future__ import annotations

from dataclasses import dataclass

from memrl.contracts.memory import RecallPolicy, SelectionPolicy


@dataclass(frozen=True)
class StandardRetriever:
    """Immutable recall + selection composition."""

    recall: RecallPolicy
    selection: SelectionPolicy
