"""One-turn ``ModelRuntime`` adapter for no-tool AgentRuntime calls."""

from __future__ import annotations

from collections.abc import Iterator

from memrl.contracts.model_runtime import ModelMessage, ModelRuntime, ModelTurnRequest
from memrl.contracts.runtime import (
    AgentMessage,
    AgentResult,
    AgentRunRequest,
    RuntimeEvent,
    RuntimeEventKind,
    ToolGateway,
)
from memrl.domain.plugin import PluginManifest, PluginSource


def _provider_seed(seed: int) -> int:
    """Map the Episode seed into the provider-legal 32-bit range.

    OpenAI-compatible providers commonly validate ``seed`` as a 32-bit
    integer (bigmodel rejects 64-bit values with HTTP 400), while Episode
    seeds are 64-bit derived streams. The mapping is deterministic, so runs
    stay reproducible; the canonical seed remains the one recorded in the
    durable AgentRunRequest and events.
    """

    return seed % 2_147_483_647


#: One-shot recovery instruction for pure-thinking cap deaths: the model
#: spent the entire output budget on reasoning and emitted no answer text
#: (``finish_reason == "length"`` with empty content — canary f gelu-e5
#: burned 163,840 output tokens with zero content chars).
_CAP_DEATH_RETRY_MESSAGE = (
    "Your previous response was stopped at the output-token limit before any "
    "answer text was produced. Respond again now, leading with the complete "
    "requested deliverable itself. The grader verifies results empirically: "
    "analysis in this response earns nothing and spends the budget the "
    "deliverable needs."
)


class SingleTurnModelAgentRuntime:
    """Expose one no-tool model completion through the AgentRuntime contract.

    The configurable plugin identity lets a benchmark use the same declared
    experiment Runtime for its primary scripted driver and post-case reflection.
    """

    component_id = "single_turn_model_agent_runtime_v1"

    def __init__(
        self,
        model_runtime: ModelRuntime,
        *,
        plugin_id: str | None = None,
        plugin_version: str = "0.1.0",
    ) -> None:
        self._model_runtime = model_runtime
        self._plugin_id = plugin_id or self.component_id
        self._plugin_version = plugin_version

    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id=self._plugin_id,
            version=self._plugin_version,
            interface_version="1",
            source=PluginSource(distribution="memrl-framework", source_hash="in-tree"),
            config_schema="single_turn_model_agent_runtime/v1",
            capabilities=["single_turn", "no_tools", "raw_transport_logging", "usage"],
            deterministic=self._model_runtime.manifest.deterministic,
            replayable=self._model_runtime.manifest.replayable,
        )

    @staticmethod
    def _model_message(message: AgentMessage) -> ModelMessage:
        return ModelMessage(
            role=message.role,
            content=message.content,
            tool_call_id=message.tool_call_id,
        )

    def run(self, request: AgentRunRequest, tool_gateway: ToolGateway) -> Iterator[RuntimeEvent]:
        del tool_gateway
        if request.tools:
            raise ValueError("SingleTurnModelAgentRuntime does not accept tools")
        messages = [self._model_message(message) for message in request.messages]
        if request.memory_context is not None and request.memory_context.injected_text:
            messages.insert(
                0,
                ModelMessage(
                    role="system",
                    content="Prior experience:\n" + request.memory_context.injected_text,
                ),
            )
        try:
            execution = self._model_runtime.complete(
                ModelTurnRequest(
                    request_id=f"{request.episode_id}:model:turn:1",
                    episode_id=request.episode_id,
                    messages=messages,
                    tools=[],
                    seed=_provider_seed(request.seed),
                    max_output_tokens=request.budget.max_output_tokens,
                    timeout_seconds=request.budget.max_wall_time_seconds,
                    tool_choice="none",
                )
            )
        except Exception as exc:
            # Evidence before the raise: raw provider payloads carried by the
            # failure (billed request bytes, provider error body) survive as
            # runtime events; the closing ERROR event then routes engine
            # classification instead of a bare exception.
            for prior_raw_request in getattr(exc, "prior_raw_requests", None) or []:
                yield RuntimeEvent(
                    kind=RuntimeEventKind.PROVIDER_RAW_REQUEST,
                    payload=prior_raw_request.model_dump(mode="json"),
                )
            raw_request = getattr(exc, "raw_request", None)
            if raw_request is not None:
                yield RuntimeEvent(
                    kind=RuntimeEventKind.PROVIDER_RAW_REQUEST,
                    payload=raw_request.model_dump(mode="json"),
                )
            raw_response = getattr(exc, "raw_response", None)
            if raw_response is not None:
                yield RuntimeEvent(
                    kind=RuntimeEventKind.PROVIDER_RAW_RESPONSE,
                    payload=raw_response.model_dump(mode="json"),
                )
            yield RuntimeEvent(
                kind=RuntimeEventKind.ERROR,
                payload={
                    "stage": "model_turn",
                    "message": f"{type(exc).__name__}: {exc}"[:2000],
                },
            )
            raise
        for raw_request in [*execution.prior_raw_requests, execution.raw_request]:
            yield RuntimeEvent(
                kind=RuntimeEventKind.PROVIDER_RAW_REQUEST,
                payload=raw_request.model_dump(mode="json"),
            )
        yield RuntimeEvent(kind=RuntimeEventKind.TURN_START, payload={"turn_index": 1})
        for response in execution.raw_responses:
            yield RuntimeEvent(
                kind=RuntimeEventKind.PROVIDER_RAW_RESPONSE,
                payload=response.model_dump(mode="json"),
            )
        message = execution.result.message
        turns = 1
        if execution.result.finish_reason == "length" and not (message.content or "").strip():
            # Pure-thinking cap death: reasoning consumed the whole output
            # budget and the answer never started. One targeted re-attempt
            # with an explicit deliver-now instruction; the first attempt's
            # raw evidence stays persisted above.
            execution = self._model_runtime.complete(
                ModelTurnRequest(
                    request_id=f"{request.episode_id}:model:turn:1:cap-retry",
                    episode_id=request.episode_id,
                    messages=[
                        *messages,
                        ModelMessage(role="user", content=_CAP_DEATH_RETRY_MESSAGE),
                    ],
                    tools=[],
                    seed=_provider_seed(request.seed + 1),
                    max_output_tokens=request.budget.max_output_tokens,
                    timeout_seconds=request.budget.max_wall_time_seconds,
                    tool_choice="none",
                )
            )
            for raw_request in [*execution.prior_raw_requests, execution.raw_request]:
                yield RuntimeEvent(
                    kind=RuntimeEventKind.PROVIDER_RAW_REQUEST,
                    payload=raw_request.model_dump(mode="json"),
                )
            for response in execution.raw_responses:
                yield RuntimeEvent(
                    kind=RuntimeEventKind.PROVIDER_RAW_RESPONSE,
                    payload=response.model_dump(mode="json"),
                )
            message = execution.result.message
            turns = 2
        if message.tool_calls:
            raise ValueError("SingleTurnModelAgentRuntime model attempted a tool call")
        yield RuntimeEvent(
            kind=RuntimeEventKind.MESSAGE,
            payload={
                "message": AgentMessage(role="assistant", content=message.content).model_dump(
                    mode="json"
                )
            },
        )
        yield RuntimeEvent(
            kind=RuntimeEventKind.USAGE,
            payload=execution.result.usage.model_dump(mode="json"),
        )
        yield RuntimeEvent(
            kind=RuntimeEventKind.FINISHED,
            payload={
                "result": AgentResult(
                    episode_id=request.episode_id,
                    final_text=message.content,
                    num_turns=turns,
                    finish_reason=execution.result.finish_reason,
                ).model_dump(mode="json")
            },
        )
