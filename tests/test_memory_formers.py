"""Raw trajectory and episode capsule formers: deterministic output."""

from __future__ import annotations

from conftest import make_context, make_outcome
from memrl.contracts.runtime import RuntimeEvent, RuntimeEventKind
from memrl.domain.outcome import FailureClass, TaskStatus
from memrl.memory.formers import EpisodeCapsuleFormer, RawTrajectoryFormer


def _trajectory() -> list[RuntimeEvent]:
    """Trajectory events use the canonical typed payload shapes."""
    return [
        RuntimeEvent(
            kind=RuntimeEventKind.MESSAGE,
            payload={"message": {"role": "user", "content": "hi", "tool_call_id": None}},
        ),
        RuntimeEvent(
            kind=RuntimeEventKind.TOOL_REQUEST,
            payload={"call_id": "ep-1:tool:1", "tool_name": "read", "arguments": {}},
        ),
    ]


def test_raw_trajectory_former_archives_events() -> None:
    drafts = RawTrajectoryFormer().form(_trajectory(), make_outcome(), make_context())
    assert len(drafts) == 1
    draft = drafts[0]
    assert draft.kind == "episode"
    assert draft.namespace == "run-1"
    assert draft.searchable_text == "intent text"
    assert '"kind":"message"' in draft.payload_text
    assert '"content":"hi"' in draft.payload_text
    assert "tool_request" in draft.payload_text
    assert draft.renderable_text == draft.payload_text


def test_raw_trajectory_former_is_deterministic() -> None:
    former = RawTrajectoryFormer()
    first = former.form(_trajectory(), make_outcome(), make_context())
    second = former.form(_trajectory(), make_outcome(), make_context())
    assert first == second


def test_episode_capsule_former_content() -> None:
    outcome = make_outcome(
        failure_class=FailureClass.EFFECTIVE_FAILURE, task_status=TaskStatus.FAIL
    )
    drafts = EpisodeCapsuleFormer().form(_trajectory(), outcome, make_context())
    assert len(drafts) == 1
    capsule = drafts[0].payload_text
    assert "episode: ep-1" in capsule
    assert "query: intent text" in capsule
    assert "task_status: fail" in capsule
    assert "failure_class: effective_failure" in capsule
    assert "cases_passed: 0/0" in capsule
    assert "runtime_events: 2" in capsule
    assert drafts[0].searchable_text == "intent text"


def test_episode_capsule_former_is_deterministic() -> None:
    former = EpisodeCapsuleFormer()
    outcome = make_outcome()
    first = former.form(_trajectory(), outcome, make_context())
    second = former.form(_trajectory(), outcome, make_context())
    assert first == second
