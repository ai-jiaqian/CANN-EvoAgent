"""A benchmark-owned scripted multi-turn loop.

The driver reveals one benchmark turn at a time.  Within that turn it may
execute any tool calls requested by the model and replay their results before
asking the model to finish the turn.  It deliberately owns no benchmark
scoring or memory policy; those stay in the task plugin and MemRL engine.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Literal, Protocol, runtime_checkable

from pydantic import Field, model_validator

from memrl.contracts.model_runtime import (
    ModelMessage,
    ModelRuntime,
    ModelToolCall,
    ModelTurnExecution,
    ModelTurnRequest,
    ModelTurnTimeoutError,
    ModelTurnTimeoutRecord,
)
from memrl.contracts.runtime import ToolGateway, ToolSpec
from memrl.domain.base import DOMAIN_SCHEMA_VERSION, StrictModel, canonical_json
from memrl.engine.errors import ToolArgumentsRejectedError


class ScriptedInteractionError(RuntimeError):
    """The interaction violated a deterministic driver invariant."""


@runtime_checkable
class BatchToolGateway(Protocol):
    """Optional exact-batch extension for benchmarks with parallel-call semantics."""

    def call_many(self, calls: list[ModelToolCall]) -> list[str]: ...


class ScriptedTurn(StrictModel):
    """Messages and tools revealed together for one benchmark turn.

    Some benchmarks expose a previously missing tool without adding a new user
    message.  Such a turn is valid only when the interaction already has model
    context, which :class:`ScriptedInteractionPlan` validates globally.
    """

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    messages: list[ModelMessage] = Field(default_factory=list)
    tools: list[ToolSpec] = Field(default_factory=list)

    @model_validator(mode="after")
    def _input_shape_valid(self) -> ScriptedTurn:
        invalid_roles = sorted({message.role for message in self.messages} - {"system", "user"})
        if invalid_roles:
            raise ValueError(
                f"scripted turn input messages must use system/user roles; got {invalid_roles}"
            )
        names = [tool.name for tool in self.tools]
        if len(names) != len(set(names)):
            raise ValueError("scripted turn tool names must be unique")
        return self


class ScriptedInteractionPlan(StrictModel):
    """Frozen input for one benchmark-controlled episode interaction."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    episode_id: str = Field(min_length=1)
    initial_messages: list[ModelMessage] = Field(default_factory=list)
    turns: list[ScriptedTurn] = Field(min_length=1)
    seed: int = Field(ge=0)
    max_model_calls: int | None = Field(default=None, gt=0)
    max_output_tokens: int | None = Field(default=None, gt=0)
    max_wall_time_seconds: float | None = Field(default=None, gt=0)
    stagnation_repeat_threshold: int = Field(default=8, ge=2)
    allow_undeclared_tool_calls: bool = True

    @model_validator(mode="after")
    def _initial_shape_valid(self) -> ScriptedInteractionPlan:
        invalid_roles = sorted(
            {message.role for message in self.initial_messages} - {"system", "user"}
        )
        if invalid_roles:
            raise ValueError(f"initial messages must use system/user roles; got {invalid_roles}")
        has_context = bool(self.initial_messages)
        for turn_index, turn in enumerate(self.turns, start=1):
            has_context = has_context or bool(turn.messages)
            if not has_context:
                raise ValueError(
                    f"scripted interaction needs model context before tool-only turn {turn_index}"
                )
        return self


class ScriptedInteractionResult(StrictModel):
    """Replayable transcript and model evidence returned by the driver."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    transcript: list[ModelMessage]
    executions: list[ModelTurnExecution]
    final_text: str
    model_calls: int = Field(ge=1)
    completed_turns: int = Field(ge=0)
    timed_out_model_turn: ModelTurnTimeoutRecord | None = None
    termination_reason: Literal[
        "completed",
        "stagnation",
        "undeclared_tool",
        "invalid_tool_arguments",
        "timeout",
    ] = "completed"


class ScriptedInteractionDriver:
    """Run a scripted episode without exposing future turns to the model."""

    def __init__(self, *, monotonic: Callable[[], float] = time.monotonic) -> None:
        self._monotonic = monotonic

    def run(
        self,
        plan: ScriptedInteractionPlan,
        *,
        runtime: ModelRuntime,
        tool_gateway: ToolGateway,
    ) -> ScriptedInteractionResult:
        transcript = list(plan.initial_messages)
        executions: list[ModelTurnExecution] = []
        seen_tool_call_ids: set[str] = set()
        model_calls = 0
        completed_turns = 0
        final_text = ""
        timed_out_model_turn: ModelTurnTimeoutRecord | None = None
        termination_reason: Literal[
            "completed",
            "stagnation",
            "undeclared_tool",
            "invalid_tool_arguments",
            "timeout",
        ] = "completed"
        deadline = (
            None
            if plan.max_wall_time_seconds is None
            else self._monotonic() + plan.max_wall_time_seconds
        )

        def timed_out() -> bool:
            return deadline is not None and self._monotonic() >= deadline

        for turn_index, turn in enumerate(plan.turns, start=1):
            transcript.extend(turn.messages)
            turn_step = 0
            previous_tool_batch: str | None = None
            identical_tool_batches = 0

            while True:
                if timed_out():
                    termination_reason = "timeout"
                    break
                if plan.max_model_calls is not None and model_calls >= plan.max_model_calls:
                    raise ScriptedInteractionError(
                        "max_model_calls exhausted before scripted interaction completed"
                    )

                model_calls += 1
                turn_step += 1
                request = ModelTurnRequest(
                    request_id=(f"{plan.episode_id}:model:turn:{turn_index}:step:{turn_step}"),
                    episode_id=plan.episode_id,
                    messages=list(transcript),
                    tools=turn.tools,
                    seed=plan.seed + model_calls - 1,
                    max_output_tokens=plan.max_output_tokens,
                    timeout_seconds=(
                        None if deadline is None else max(0.001, deadline - self._monotonic())
                    ),
                    tool_choice="auto",
                    allow_undeclared_tool_calls=plan.allow_undeclared_tool_calls,
                )
                try:
                    execution = runtime.complete(request)
                except ModelTurnTimeoutError as exc:
                    timed_out_model_turn = exc.record
                    termination_reason = "timeout"
                    break
                if execution.result.request_id != request.request_id:
                    raise ScriptedInteractionError(
                        "ModelRuntime request_id mismatch: "
                        f"expected {request.request_id!r}, got "
                        f"{execution.result.request_id!r}"
                    )
                executions.append(execution)
                assistant = execution.result.message
                transcript.append(assistant)

                if timed_out():
                    if assistant.tool_calls:
                        assistant = assistant.model_copy(update={"tool_calls": []})
                        transcript[-1] = assistant
                        executions[-1] = execution.model_copy(
                            update={
                                "result": execution.result.model_copy(update={"message": assistant})
                            }
                        )
                    termination_reason = "timeout"
                    break

                if assistant.tool_calls:
                    declared_tools = {tool.name for tool in turn.tools}
                    if any(call.name not in declared_tools for call in assistant.tool_calls):
                        termination_reason = "undeclared_tool"
                        break
                    assistant_index = len(transcript) - 1
                    executed_calls, results, batch_timed_out, arguments_rejected = (
                        self._execute_tools(
                            assistant.tool_calls,
                            transcript=transcript,
                            seen_tool_call_ids=seen_tool_call_ids,
                            tool_gateway=tool_gateway,
                            deadline=deadline,
                        )
                    )
                    if arguments_rejected:
                        termination_reason = "invalid_tool_arguments"
                        break
                    if batch_timed_out:
                        assistant = assistant.model_copy(update={"tool_calls": executed_calls})
                        transcript[assistant_index] = assistant
                        executions[-1] = execution.model_copy(
                            update={
                                "result": execution.result.model_copy(update={"message": assistant})
                            }
                        )
                        termination_reason = "timeout"
                        break
                    tool_batch = canonical_json(
                        {
                            "calls": [
                                {
                                    "name": call.name,
                                    "arguments": call.arguments,
                                }
                                for call in executed_calls
                            ],
                            "results": results,
                        }
                    )
                    if tool_batch == previous_tool_batch:
                        identical_tool_batches += 1
                    else:
                        previous_tool_batch = tool_batch
                        identical_tool_batches = 1
                    if identical_tool_batches >= plan.stagnation_repeat_threshold:
                        termination_reason = "stagnation"
                        break
                    continue

                final_text = assistant.content
                completed_turns += 1
                break
            if termination_reason != "completed":
                break

        return ScriptedInteractionResult(
            transcript=transcript,
            executions=executions,
            final_text=final_text,
            model_calls=model_calls,
            completed_turns=completed_turns,
            timed_out_model_turn=timed_out_model_turn,
            termination_reason=termination_reason,
        )

    def _execute_tools(
        self,
        tool_calls: list[ModelToolCall],
        *,
        transcript: list[ModelMessage],
        seen_tool_call_ids: set[str],
        tool_gateway: ToolGateway,
        deadline: float | None,
    ) -> tuple[list[ModelToolCall], list[str], bool, bool]:
        for tool_call in tool_calls:
            if tool_call.call_id in seen_tool_call_ids:
                raise ScriptedInteractionError(f"duplicate tool call id: {tool_call.call_id}")
            seen_tool_call_ids.add(tool_call.call_id)

        executed_calls: list[ModelToolCall] = []
        arguments_rejected = False
        if deadline is None and isinstance(tool_gateway, BatchToolGateway):
            try:
                results = tool_gateway.call_many(tool_calls)
            except ToolArgumentsRejectedError as exc:
                completed_by_id = dict(exc.completed_batch_prefix)
                executed_calls = [call for call in tool_calls if call.call_id in completed_by_id]
                results = [completed_by_id[call.call_id] for call in executed_calls]
                arguments_rejected = True
            if len(results) != len(tool_calls):
                if not arguments_rejected:
                    raise ScriptedInteractionError(
                        "batch tool gateway returned a different result count"
                    )
            elif not arguments_rejected:
                executed_calls = list(tool_calls)
        else:
            results = []
            for tool_call in tool_calls:
                if deadline is not None and self._monotonic() >= deadline:
                    break
                try:
                    result = tool_gateway.call(
                        tool_call.name,
                        tool_call.arguments,
                        call_id=tool_call.call_id,
                    )
                except ToolArgumentsRejectedError:
                    arguments_rejected = True
                    break
                results.append(result)
                executed_calls.append(tool_call)

        for tool_call, result in zip(executed_calls, results, strict=True):
            transcript.append(
                ModelMessage(
                    role="tool",
                    content=result,
                    tool_call_id=tool_call.call_id,
                )
            )
        batch_timed_out = not arguments_rejected and len(executed_calls) != len(tool_calls)
        return executed_calls, results, batch_timed_out, arguments_rejected
