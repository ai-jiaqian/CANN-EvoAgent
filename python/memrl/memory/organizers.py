"""Built-in Organizers: plan memory mutations (architecture 9.2).

Organizers never write to the store; they return ``MemoryCommand`` lists
that the engine applies in order inside the episode commit transaction.
Retrieval-key generation for added entries is declared by the engine's
commit wiring, not by v0.1 organizers.
"""

from __future__ import annotations

from collections.abc import Sequence

from memrl.contracts.memory import MemoryCommand, MemoryDraft, MemoryView, PipelineContext
from memrl.domain.outcome import FailureClass
from memrl.memory.errors import MemoryPipelineError

#: PipelineContext metadata key carrying the classified episode outcome.
FAILURE_CLASS_METADATA_KEY = "failure_class"


class DiscardOrganizer:
    """Drop every draft (profile A: record-only, nothing enters memory)."""

    component_id = "discard_v1"

    def plan(
        self,
        drafts: Sequence[MemoryDraft],
        memory_view: MemoryView,
        context: PipelineContext,
    ) -> list[MemoryCommand]:
        return []


class AppendOnlyOrganizer:
    """One ``add_entry`` command per draft, in draft order. No gating."""

    component_id = "append_only_v1"

    def plan(
        self,
        drafts: Sequence[MemoryDraft],
        memory_view: MemoryView,
        context: PipelineContext,
    ) -> list[MemoryCommand]:
        return [MemoryCommand(command="add_entry", draft=draft) for draft in drafts]


class SuccessOnlyOrganizer:
    """Gate on the classified outcome: only successful episodes persist.

    The classified ``failure_class`` must be present in
    ``context.metadata[FAILURE_CLASS_METADATA_KEY]`` (a ``FailureClass`` or
    its string value). Missing or unknown metadata raises (fail-closed) so a
    wiring bug can never silently turn into append-only or discard.
    """

    component_id = "success_only_v1"

    def plan(
        self,
        drafts: Sequence[MemoryDraft],
        memory_view: MemoryView,
        context: PipelineContext,
    ) -> list[MemoryCommand]:
        raw = context.metadata.get(FAILURE_CLASS_METADATA_KEY)
        if raw is None:
            raise MemoryPipelineError(
                f"success_only organizer requires context.metadata[{FAILURE_CLASS_METADATA_KEY!r}]"
            )
        try:
            failure_class = raw if isinstance(raw, FailureClass) else FailureClass(str(raw))
        except ValueError as exc:
            raise MemoryPipelineError(f"unknown failure_class metadata: {raw!r}") from exc
        if failure_class is not FailureClass.SUCCESS:
            return []
        return [MemoryCommand(command="add_entry", draft=draft) for draft in drafts]
