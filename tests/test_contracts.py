"""Protocol contracts are runtime-checkable and minimal stubs satisfy them."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

from conftest import fake_hash
from memrl.contracts.memory import (
    CreditPolicy,
    Former,
    Injector,
    Maintainer,
    Organizer,
    RecallPolicy,
    SelectionPolicy,
    UtilityUpdater,
)
from memrl.contracts.runtime import AgentRunRequest, AgentRuntime, ToolGateway
from memrl.contracts.storage import ArtifactStore, EventStore, VectorIndex
from memrl.contracts.task import TaskSuitePlugin
from memrl.domain.plugin import PluginManifest, PluginSource


def _manifest() -> PluginManifest:
    return PluginManifest(
        plugin_id="stub",
        version="0.1.0",
        interface_version="1",
        source=PluginSource(distribution="local", source_hash=fake_hash("src")),
        config_schema="stub/v1",
        capabilities=[],
        deterministic=True,
        replayable=True,
    )


class _StubGateway:
    def call(self, name: str, arguments: dict[str, object]) -> str:
        return "ok"


class _StubRuntime:
    @property
    def manifest(self) -> PluginManifest:
        return _manifest()

    def run(self, request: AgentRunRequest, tool_gateway: ToolGateway) -> Iterator[object]:
        yield from ()


class _NotARuntime:
    pass


def test_runtime_protocol_runtime_checkable() -> None:
    assert isinstance(_StubRuntime(), AgentRuntime)
    assert isinstance(_StubGateway(), ToolGateway)
    assert not isinstance(_NotARuntime(), AgentRuntime)


def test_memory_stage_protocols_runtime_checkable() -> None:
    class Stub:
        """Implements every memory-stage method (protocol checks are static)."""

        def form(self, trajectory: object, outcome: object, context: object) -> list[object]:
            return []

        def plan(self, drafts: object, memory_view: object, context: object) -> list[object]:
            return []

        def recall(self, query_text: str, memory_view: object, context: object) -> object:
            return None

        def select(self, candidates: object, context: object) -> object:
            return None

        def render(
            self, selection: object, memory_view: object, budget: object, context: object
        ) -> object:
            return None

        def assign(
            self, selection: object, trajectory: object, outcome: object, context: object
        ) -> list[object]:
            return []

        def update(self, credits: object, utility_view: object, context: object) -> list[object]:
            return []

        def maintain(self, trigger: str, memory_view: object, context: object) -> list[object]:
            return []

    stub = Stub()
    for protocol in (
        Former,
        Organizer,
        RecallPolicy,
        SelectionPolicy,
        Injector,
        CreditPolicy,
        UtilityUpdater,
        Maintainer,
    ):
        assert isinstance(stub, protocol), protocol


def test_incomplete_stub_rejected() -> None:
    class OnlyForm:
        def form(
            self, trajectory: Sequence[object], outcome: object, context: object
        ) -> list[object]:
            return []

    assert isinstance(OnlyForm(), Former)
    assert not isinstance(OnlyForm(), Organizer)


def test_storage_protocols_runtime_checkable(
    store,
    artifacts,
) -> None:
    assert isinstance(store, EventStore)
    assert isinstance(artifacts, ArtifactStore)


def test_vector_index_protocol_minimal() -> None:
    from memrl.contracts.storage import ScoredPoint
    from memrl.domain.memory import EmbeddingRef

    class ExactIndex:
        @property
        def index_version(self) -> str:
            return "exact_v1"

        def upsert(self, embedding: EmbeddingRef, vector: Sequence[float]) -> None:
            pass

        def search(self, vector: Sequence[float], k: int) -> list[ScoredPoint]:
            return []

        def remove(self, embedding_ref: str) -> None:
            pass

    assert isinstance(ExactIndex(), VectorIndex)


def test_task_suite_protocol_rejects_incomplete() -> None:
    class NotAPlugin:
        pass

    assert not isinstance(NotAPlugin(), TaskSuitePlugin)
