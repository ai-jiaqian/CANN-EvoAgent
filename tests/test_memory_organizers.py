"""Append-only, discard and success-only organizers return commands only."""

from __future__ import annotations

import pytest

from conftest import make_context, make_memory_view
from memrl.contracts.memory import MemoryDraft
from memrl.domain.outcome import FailureClass
from memrl.memory.errors import MemoryPipelineError
from memrl.memory.organizers import (
    FAILURE_CLASS_METADATA_KEY,
    AppendOnlyOrganizer,
    DiscardOrganizer,
    SuccessOnlyOrganizer,
)


def _draft(content: str = "capsule") -> MemoryDraft:
    return MemoryDraft(
        kind="episode",
        namespace="run-1",
        payload_text=content,
        searchable_text="intent",
        renderable_text=content,
    )


def test_append_only_emits_add_entry_per_draft() -> None:
    commands = AppendOnlyOrganizer().plan(
        [_draft("a"), _draft("b")], make_memory_view(), make_context()
    )
    assert [c.command for c in commands] == ["add_entry", "add_entry"]
    assert [c.draft.payload_text for c in commands if c.draft is not None] == ["a", "b"]


def test_discard_emits_nothing() -> None:
    assert DiscardOrganizer().plan([_draft()], make_memory_view(), make_context()) == []


def test_success_only_keeps_successful_episode() -> None:
    context = make_context(
        metadata={FAILURE_CLASS_METADATA_KEY: FailureClass.SUCCESS.value},
    )
    commands = SuccessOnlyOrganizer().plan([_draft()], make_memory_view(), context)
    assert len(commands) == 1
    assert commands[0].command == "add_entry"


def test_success_only_drops_effective_failure() -> None:
    context = make_context(
        metadata={FAILURE_CLASS_METADATA_KEY: FailureClass.EFFECTIVE_FAILURE.value},
    )
    assert SuccessOnlyOrganizer().plan([_draft()], make_memory_view(), context) == []


def test_success_only_drops_infra_error() -> None:
    context = make_context(
        metadata={FAILURE_CLASS_METADATA_KEY: FailureClass.INFRASTRUCTURE_ERROR},
    )
    assert SuccessOnlyOrganizer().plan([_draft()], make_memory_view(), context) == []


def test_success_only_missing_outcome_metadata_raises() -> None:
    with pytest.raises(MemoryPipelineError, match="failure_class"):
        SuccessOnlyOrganizer().plan([_draft()], make_memory_view(), make_context())


def test_success_only_unknown_outcome_metadata_raises() -> None:
    context = make_context(metadata={FAILURE_CLASS_METADATA_KEY: "bogus"})
    with pytest.raises(MemoryPipelineError, match="unknown failure_class"):
        SuccessOnlyOrganizer().plan([_draft()], make_memory_view(), context)
