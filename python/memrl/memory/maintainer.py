"""Built-in Maintainer: long-term consolidation and forgetting (9.6).

v0.1 ships only the NoOp maintainer, but the contract exists from the first
version so long-running experiments never require engine state-machine
changes later.
"""

from __future__ import annotations

from memrl.contracts.memory import MemoryCommand, MemoryView, PipelineContext


class NoOpMaintainer:
    """Keep everything; emit no commands."""

    component_id = "noop_maintainer_v1"

    def maintain(
        self, trigger: str, memory_view: MemoryView, context: PipelineContext
    ) -> list[MemoryCommand]:
        return []
