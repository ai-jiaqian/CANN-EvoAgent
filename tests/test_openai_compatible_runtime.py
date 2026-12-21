"""P1 offline contracts for the generic OpenAI-compatible/vLLM Runtime.

Covers strict non-secret profile validation, provider-scoped credential
brokering, stable identity, raw request/response/Usage fail-closed checks,
secret-safe error paths and environment sanitization. All workers are fake
Python processes; no network or real credentials are involved.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from memrl.contracts.runtime import (
    AgentMessage,
    AgentRunRequest,
    Budget,
    MemoryContext,
    RuntimeEventKind,
    ToolSpec,
    UsagePayload,
)
from memrl.runtimes.openai_profile import (
    CredentialBroker,
    CredentialBrokerError,
    OpenAiCompatibleProfile,
    OpenAiGenerationProfile,
    OpenAiModelCompat,
    OpenAiModelProfile,
    OpenAiProviderProfile,
    openai_sse_has_embedded_error,
    parse_openai_usage,
    validate_initial_message_assembly,
    validate_openai_request_body,
)
from memrl.runtimes.pi_sdk import (
    PiSdkAgentRuntime,
    PiSdkRuntimeConfig,
    PiSdkRuntimeError,
    sanitized_worker_env,
)

SECRET = "unit-test-credential-token-9f8e7d6c"


def _profile_dict() -> dict[str, object]:
    return {
        "schema_version": 1,
        "profile_id": "vllm-qwen36-27b-v1",
        "provider": {
            "schema_version": 1,
            "id": "vllm-openai",
            "api": "openai-completions",
            "base_url": "http://127.0.0.1:18036/v1",
            "auth_mode": "bearer",
            "credential_id": "qwen-vllm",
            "auth_header": True,
            "allowed_nonsecret_headers": {},
        },
        "model": {
            "schema_version": 1,
            "id": "Qwen3.6-27B",
            "input": ["text"],
            "context_window": 262144,
            "max_tokens": 48000,
            "reasoning": True,
            "thinking_level": "high",
            "compat": {
                "schema_version": 1,
                "supports_developer_role": False,
                "supports_reasoning_effort": False,
                "supports_usage_in_streaming": True,
                "max_tokens_field": "max_tokens",
                "thinking_format": "qwen-chat-template",
                "requires_reasoning_content_on_assistant_messages": True,
                "supports_strict_mode": False,
            },
            "cost": {"schema_version": 1, "input": 0.0, "output": 0.0},
        },
        "transport": {"schema_version": 1},
        "session": {"schema_version": 1},
        "generation": {"schema_version": 1},
    }


def _profile() -> OpenAiCompatibleProfile:
    return OpenAiCompatibleProfile.model_validate(_profile_dict())


def _sse(prompt_tokens: int, completion_tokens: int) -> str:
    chunks = [
        {"id": "c1", "choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"}}]},
        {
            "id": "c1",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        },
    ]
    return (
        "".join(f"data: {json.dumps(chunk)}\r\n\r\n" for chunk in chunks) + "data: [DONE]\r\n\r\n"
    )


# A generic fake Worker driven by a JSON behavior spec passed as argv[1].
_FAKE_WORKER = r"""
import base64, json, os, stat, sys

spec = json.load(open(sys.argv[1], encoding="utf-8"))
start = json.loads(sys.stdin.readline())
episode = start["episode_id"]
req = start["request"]
profile = req.get("runtime_profile")
budget = req["budget"]
turn_index = spec.get("turn_index", 1)

def out(frame):
    print(json.dumps(frame), flush=True)

def end():
    out({"protocol_version": 1, "type": "end_episode", "episode_id": episode,
         "result": {"episode_id": episode, "final_text": "done", "num_turns": turn_index,
                    "finish_reason": "stop"}})

assert profile is not None, "runtime_profile missing from start message"
assert req.get("identity") == {"episode_id": episode,
                               "request_id_prefix": episode + ":provider"}
for name in spec.get("env_absent", []):
    assert name not in os.environ, "environment leak: " + name

secret = None
cred_path = req.get("credential_file")
if spec.get("expect_credential"):
    assert cred_path, "credential_file missing from start message"
    mode = stat.S_IMODE(os.stat(cred_path).st_mode)
    assert mode == 0o600, oct(mode)
    with open(cred_path, encoding="utf-8") as handle:
        secret = handle.read()
    assert secret == spec["expect_credential"]
    assert secret not in json.dumps(req), "secret leaked into resolved profile/request"

if spec.get("worker_error"):
    message = spec["worker_error"]
    if spec.get("leak_secret_in_error") and secret:
        message = message + " token=" + secret
    out({"protocol_version": 1, "type": "worker_error", "episode_id": episode,
         "stage": "provider_auth", "message": message})
    sys.exit(0)

model = profile["model"]
max_tokens = model["max_tokens"]
if budget.get("max_output_tokens"):
    max_tokens = min(budget["max_output_tokens"], model["max_tokens"])
system_parts = [req.get("runtime_instruction") or ""]
system_parts += [m["content"] for m in req["messages"] if m["role"] == "system"]
memory = req.get("memory_context")
if memory and memory.get("injected_text"):
    system_parts.append(memory["injected_text"])
messages = [{"role": "system", "content": "\n".join(p for p in system_parts if p)}]
messages += [{"role": m["role"], "content": m["content"]}
             for m in req["messages"] if m["role"] == "user"]
body = {
    "model": model["id"],
    "messages": messages,
    model["compat"]["max_tokens_field"]: max_tokens,
    "chat_template_kwargs": {"enable_thinking": profile["generation"]["thinking_enabled"]},
    "stream": True,
}
if profile["generation"]["seed_mode"] == "payload-hook":
    body["seed"] = req["seed"]
body.update(spec.get("body_overrides", {}))
prompt_tokens, completion_tokens = spec.get("raw_usage", [11, 7])
if spec.get("json_error_body"):
    raw_body = json.dumps({
        "error": {"message": "Provider returned error", "code": 429,
                  "metadata": {"provider_name": "DeepInfra",
                               "provider_error_code": "engine_overloaded"}}})
elif spec.get("omit_usage_chunk"):
    raw_body = "data: {}\r\n\r\ndata: [DONE]\r\n\r\n".format(
        json.dumps({"id": "c1", "choices": [{"index": 0, "delta": {"content": "ok"}}]}))
elif spec.get("malformed_usage_chunk"):
    raw_body = ("data: "
                + json.dumps({"id": "c1",
                              "choices": [{"index": 0, "delta": {"content": "ok"}}],
                              "usage": {}})
                + "\r\n\r\ndata: [DONE]\r\n\r\n")
else:
    chunks = [
        {"id": "c1", "choices": [{"index": 0, "delta": {"content": "ok"}}]},
        {"id": "c1", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
         "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                   "total_tokens": prompt_tokens + completion_tokens}},
    ]
    if spec.get("sse_error_chunk"):
        chunks.append({"id": "c1", "error": {"message": "upstream switched mid-stream",
                                             "type": "server_error"}})
    raw_body = "".join("data: " + json.dumps(c) + "\r\n\r\n" for c in chunks)
    raw_body += "data: [DONE]\r\n\r\n"
request_id = spec.get("request_id", episode + ":provider:" + str(turn_index) + ":attempt:1")
reported = spec.get("reported_usage", [prompt_tokens, completion_tokens])
status = spec.get("response_status", 200)

if not spec.get("omit_turn_start"):
    out({"protocol_version": 1, "type": "runtime_event", "episode_id": episode,
         "event": {"schema_version": 1, "kind": "turn_start",
                   "payload": {"schema_version": 1, "turn_index": turn_index}}})
out({"protocol_version": 1, "type": "runtime_event", "episode_id": episode,
     "event": {"schema_version": 1, "kind": "provider_raw_request",
               "payload": {"schema_version": 1, "request_id": request_id, "attempt": 1,
                           "call_kind": "agent", "call_index": turn_index,
                           "body_base64": base64.b64encode(
                               json.dumps(body).encode()).decode()}}})
out({"protocol_version": 1, "type": "runtime_event", "episode_id": episode,
     "event": {"schema_version": 1, "kind": "provider_raw_response",
               "payload": {"schema_version": 1, "request_id": request_id, "attempt": 1,
                           "call_kind": "agent", "call_index": turn_index,
                           "body_base64": base64.b64encode(raw_body.encode()).decode(),
                           "status": status, "final": True}}})
usage_payload = {"schema_version": 1, "request_id": request_id,
                 "call_kind": "agent", "call_index": turn_index,
                 "input_tokens": reported[0], "output_tokens": reported[1]}
reconciliation = spec.get("reconciliation")
if reconciliation:
    if reconciliation is True:
        provider_reported = [prompt_tokens, completion_tokens]
    else:
        provider_reported = reconciliation["provider_reported"]
    usage_payload["reconciliation"] = {
        "schema_version": 1, "status": "mismatch",
        "provider_reported": {"schema_version": 1,
                              "input_tokens": provider_reported[0],
                              "output_tokens": provider_reported[1]}}
out({"protocol_version": 1, "type": "runtime_event", "episode_id": episode,
     "event": {"schema_version": 1, "kind": "usage",
               "payload": usage_payload}})
if spec.get("successful_retry_attempt"):
    # The worker's bounded in-place retry after a rejected attempt: a second
    # attempt under the same logical turn, this time with a complete
    # usage-carrying body billed at the provider-reported totals.
    retry_id = episode + ":provider:1:attempt:2"
    retry_usage = spec.get("retry_raw_usage", [prompt_tokens, completion_tokens])
    retry_body = (
        "data: "
        + json.dumps({"id": "c2", "choices": [{"index": 0, "delta": {"content": "retry"}}]})
        + "\r\n\r\ndata: "
        + json.dumps({"id": "c2", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                      "usage": {"prompt_tokens": retry_usage[0],
                                "completion_tokens": retry_usage[1],
                                "total_tokens": sum(retry_usage)}})
        + "\r\n\r\ndata: [DONE]\r\n\r\n"
    )
    out({"protocol_version": 1, "type": "runtime_event", "episode_id": episode,
         "event": {"schema_version": 1, "kind": "provider_raw_request",
                   "payload": {"schema_version": 1, "request_id": retry_id, "attempt": 2,
                               "call_kind": "agent", "call_index": 1,
                               "body_base64": base64.b64encode(
                                   json.dumps(body).encode()).decode()}}})
    out({"protocol_version": 1, "type": "runtime_event", "episode_id": episode,
         "event": {"schema_version": 1, "kind": "provider_raw_response",
                   "payload": {"schema_version": 1, "request_id": retry_id,
                               "attempt": 2, "call_kind": "agent", "call_index": 1,
                               "body_base64": base64.b64encode(
                                   retry_body.encode()).decode(),
                               "status": 200, "final": True}}})
    out({"protocol_version": 1, "type": "runtime_event", "episode_id": episode,
         "event": {"schema_version": 1, "kind": "usage",
                   "payload": {"schema_version": 1, "request_id": retry_id,
                               "call_kind": "agent", "call_index": 1,
                               "input_tokens": retry_usage[0],
                               "output_tokens": retry_usage[1]}}})
if spec.get("emit_compaction"):
    compact_body = dict(body)
    compact_body[model["compat"]["max_tokens_field"]] = 4096
    # One logical compaction may span several summarization streams (Pi
    # split-turn prefix summaries); each stream gets its own request id.
    compaction_streams = spec.get("compaction_streams", 1)
    compaction_index = spec.get("compaction_index", 1)
    out({"protocol_version": 1, "type": "runtime_event", "episode_id": episode,
         "event": {"schema_version": 1, "kind": "compaction_start",
                   "payload": {"schema_version": 1, "compaction_index": compaction_index,
                               "reason": "threshold"}}})
    for stream in range(1, compaction_streams + 1):
        compaction_id = (episode + ":provider:compaction:" + str(compaction_index) + ":stream:"
                         + str(stream) + ":attempt:1")
        out({"protocol_version": 1, "type": "runtime_event", "episode_id": episode,
             "event": {"schema_version": 1, "kind": "provider_raw_request",
                       "payload": {"schema_version": 1, "request_id": compaction_id,
                                   "attempt": 1, "call_kind": "compaction",
                                   "call_index": compaction_index,
                                   "body_base64": base64.b64encode(
                                       json.dumps(compact_body).encode()).decode()}}})
        out({"protocol_version": 1, "type": "runtime_event", "episode_id": episode,
             "event": {"schema_version": 1, "kind": "provider_raw_response",
                       "payload": {"schema_version": 1, "request_id": compaction_id,
                                   "attempt": 1, "call_kind": "compaction",
                                   "call_index": compaction_index,
                                   "body_base64": base64.b64encode(raw_body.encode()).decode(),
                                   "status": 200, "final": True}}})
        out({"protocol_version": 1, "type": "runtime_event", "episode_id": episode,
             "event": {"schema_version": 1, "kind": "usage",
                       "payload": {"schema_version": 1, "request_id": compaction_id,
                                   "call_kind": "compaction", "call_index": compaction_index,
                                   "input_tokens": prompt_tokens,
                                   "output_tokens": completion_tokens}}})
    out({"protocol_version": 1, "type": "runtime_event", "episode_id": episode,
         "event": {"schema_version": 1, "kind": "compaction_end",
                   "payload": {"schema_version": 1, "compaction_index": compaction_index,
                               "reason": "threshold", "successful": True,
                               "aborted": False, "will_retry": False,
                               "summary": "summary", "first_kept_entry_id": "entry-1",
                               "tokens_before": 220000,
                               "estimated_tokens_after": 30000,
                               "error_message": None}}})
if spec.get("abandoned_attempt"):
    # Mirrors the worker's end-of-episode usage sweep: a clean 2xx attempt
    # that pi abandoned (auto-retry with a fresh attempt id, or a failed
    # turn suppressed by an earlier submit) is billed at episode end with
    # the provider-reported totals read from its own body.
    abandoned_id = episode + ":provider:1:attempt:2"
    abandoned_usage = spec.get("abandoned_raw_usage", [13, 4])
    abandoned_body = (
        "data: "
        + json.dumps({"id": "c2", "choices": [{"index": 0, "delta": {"content": "retry"}}]})
        + "\r\n\r\ndata: "
        + json.dumps({"id": "c2", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                      "usage": {"prompt_tokens": abandoned_usage[0],
                                "completion_tokens": abandoned_usage[1],
                                "total_tokens": sum(abandoned_usage)}})
        + "\r\n\r\ndata: [DONE]\r\n\r\n"
    )
    out({"protocol_version": 1, "type": "runtime_event", "episode_id": episode,
         "event": {"schema_version": 1, "kind": "provider_raw_request",
                   "payload": {"schema_version": 1, "request_id": abandoned_id, "attempt": 2,
                               "call_kind": "agent", "call_index": 1,
                               "body_base64": base64.b64encode(
                                   json.dumps(body).encode()).decode()}}})
    out({"protocol_version": 1, "type": "runtime_event", "episode_id": episode,
         "event": {"schema_version": 1, "kind": "provider_raw_response",
                   "payload": {"schema_version": 1, "request_id": abandoned_id, "attempt": 2,
                               "call_kind": "agent", "call_index": 1,
                               "body_base64": base64.b64encode(
                                   abandoned_body.encode()).decode(),
                               "status": 200, "final": True}}})
    if not spec.get("abandon_without_usage"):
        out({"protocol_version": 1, "type": "runtime_event", "episode_id": episode,
             "event": {"schema_version": 1, "kind": "usage",
                       "payload": {"schema_version": 1, "request_id": abandoned_id,
                                   "call_kind": "agent", "call_index": 1,
                                   "input_tokens": abandoned_usage[0],
                                   "output_tokens": abandoned_usage[1]}}})
if spec.get("extra_turn_start"):
    out({"protocol_version": 1, "type": "runtime_event", "episode_id": episode,
         "event": {"schema_version": 1, "kind": "turn_start",
                   "payload": {"schema_version": 1, "turn_index": 2}}})
end()
"""


class Gateway:
    def call(self, name: str, arguments: dict[str, object], *, call_id: str) -> str:
        raise AssertionError("no tool calls expected")


def _secrets_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "provider-secrets"
    directory.mkdir()
    (directory / "qwen-vllm").write_text(SECRET, encoding="utf-8")
    os.chmod(directory / "qwen-vllm", 0o600)
    return directory


def _runtime(
    tmp_path: Path,
    spec: dict[str, object],
    *,
    profile: OpenAiCompatibleProfile | None = None,
    broker: CredentialBroker | None = None,
) -> PiSdkAgentRuntime:
    worker = tmp_path / "fake_openai_worker.py"
    worker.write_text(_FAKE_WORKER, encoding="utf-8")
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    agent_dir = tmp_path / "agent"
    agent_dir.mkdir(exist_ok=True)
    config = PiSdkRuntimeConfig(
        worker_command=[sys.executable, str(worker), str(spec_path)],
        agent_dir=agent_dir,
        cwd=tmp_path,
        system_instruction="RUNTIME-INSTRUCTION",
        openai_profile=profile if profile is not None else _profile(),
    )
    return PiSdkAgentRuntime(
        config,
        credential_broker=broker
        if broker is not None
        else CredentialBroker(_secrets_dir(tmp_path)),
    )


def _request(**overrides: object) -> AgentRunRequest:
    base = AgentRunRequest(
        episode_id="ep-qwen",
        messages=[
            AgentMessage(role="system", content="sys-one"),
            AgentMessage(role="user", content="user-one"),
            AgentMessage(role="user", content="user-two"),
        ],
        memory_context=MemoryContext(injected_text="MEM-INJECTED", memory_ids=["m1"]),
        tools=[ToolSpec(name="write_probe", description="write", input_schema={})],
        budget=Budget(max_agent_turns=4, max_output_tokens=4096),
        seed=17,
    )
    return base.model_copy(update=overrides)


# --- Strict non-secret profile validation ---------------------------------


def test_profile_accepts_pinned_vllm_deployment() -> None:
    profile = _profile()
    assert profile.profile_id == "vllm-qwen36-27b-v1"
    assert profile.provider.api == "openai-completions"
    assert profile.model.compat.thinking_format == "qwen-chat-template"
    assert profile.generation.seed_mode == "payload-hook"
    assert profile.model.cost.input == 0.0
    assert profile.session.compaction == "auto"


def test_profile_accepts_bounded_auto_compaction_and_rejects_unsafe_thresholds() -> None:
    data = _profile_dict()
    data["session"] = {
        "schema_version": 1,
        "compaction": "auto",
        "compaction_reserve_tokens": 49152,
        "compaction_keep_recent_tokens": 20000,
        "max_compactions_per_episode": 2,
    }
    assert OpenAiCompatibleProfile.model_validate(data).session.compaction == "auto"
    unsafe = json.loads(json.dumps(data))
    unsafe["session"]["compaction_reserve_tokens"] = 4095
    with pytest.raises(ValidationError, match="leave at least 4096"):
        OpenAiCompatibleProfile.model_validate(unsafe)
    no_room = json.loads(json.dumps(data))
    no_room["session"]["compaction_keep_recent_tokens"] = 220000
    with pytest.raises(ValidationError, match="fit below"):
        OpenAiCompatibleProfile.model_validate(no_room)


def test_profile_accepts_audited_unlimited_auto_compaction() -> None:
    data = _profile_dict()
    data["session"] = {
        "schema_version": 1,
        "compaction": "auto",
        "compaction_reserve_tokens": 49152,
        "compaction_keep_recent_tokens": 20000,
        "max_compactions_per_episode": None,
    }
    profile = OpenAiCompatibleProfile.model_validate(data)
    assert profile.session.max_compactions_per_episode is None


def test_openai_max_profile_requires_exact_reasoning_effort() -> None:
    data = _profile_dict()
    model = data["model"]
    assert isinstance(model, dict)
    model["thinking_level"] = "max"
    compat = model["compat"]
    assert isinstance(compat, dict)
    compat["supports_reasoning_effort"] = True
    compat["max_tokens_field"] = "max_completion_tokens"
    compat["thinking_format"] = "openai"
    profile = OpenAiCompatibleProfile.model_validate(data)
    request = {
        "model": "Qwen3.6-27B",
        "seed": 17,
        "max_completion_tokens": 4096,
        "reasoning_effort": "max",
        "messages": [{"role": "user", "content": "test"}],
    }
    messages = validate_openai_request_body(
        json.dumps(request).encode(),
        profile=profile,
        seed=17,
        max_output_tokens=4096,
    )
    assert messages == request["messages"]

    request["reasoning_effort"] = "high"
    with pytest.raises(ValueError, match="reasoning_effort"):
        validate_openai_request_body(
            json.dumps(request).encode(),
            profile=profile,
            seed=17,
            max_output_tokens=4096,
        )


def test_python_profile_dump_is_accepted_by_compiled_ts_parser() -> None:
    """Cross-language contract: invoke the compiled Worker parser, not a fixture copy."""
    worker_dir = Path(__file__).parents[1] / "plugins" / "runtime-pi-sdk" / "ts-worker"
    parser = worker_dir / "dist" / "profile.js"
    if shutil.which("node") is None or not parser.is_file():
        pytest.skip("compiled TypeScript worker is unavailable; Node build owns this prerequisite")
    program = (
        'import { readFileSync } from "node:fs"; '
        'import { parseOpenAiCompatibleProfile } from "./dist/profile.js"; '
        'const value = JSON.parse(readFileSync(0, "utf8")); '
        "process.stdout.write(JSON.stringify(parseOpenAiCompatibleProfile(value)));"
    )
    completed = subprocess.run(
        ["node", "--input-type=module", "--eval", program],
        cwd=worker_dir,
        input=json.dumps(_profile().model_dump(mode="json")),
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == _profile().model_dump(mode="json")


@pytest.mark.parametrize(
    ("section", "field"),
    [
        (None, "api_key"),
        (None, "authorization"),
        (None, "token"),
        (None, "secret"),
        ("provider", "api_key"),
        ("provider", "access_token"),
        ("model", "api_key"),
        ("transport", "cookie"),
        ("generation", "bearer_token"),
    ],
)
def test_profile_rejects_secret_fields(section: str | None, field: str) -> None:
    data = _profile_dict()
    target = data if section is None else data[section]
    assert isinstance(target, dict)
    target[field] = "super-secret-value"
    with pytest.raises(ValidationError):
        OpenAiCompatibleProfile.model_validate(data)


def test_profile_rejects_secret_bearing_headers() -> None:
    data = _profile_dict()
    provider = data["provider"]
    assert isinstance(provider, dict)
    provider["allowed_nonsecret_headers"] = {"Authorization": "Bearer x"}
    with pytest.raises(ValidationError, match="forbidden"):
        OpenAiCompatibleProfile.model_validate(data)


@pytest.mark.parametrize("max_retries", [0, 1, 2, 10])
def test_profile_accepts_bounded_max_retries(max_retries: int) -> None:
    data = _profile_dict()
    transport = data["transport"]
    assert isinstance(transport, dict)
    transport["max_retries"] = max_retries
    assert OpenAiCompatibleProfile.model_validate(data).transport.max_retries == max_retries


@pytest.mark.parametrize("max_retries", [-1, 11, 1.5])
def test_profile_rejects_unbounded_or_fractional_max_retries(max_retries: float) -> None:
    data = _profile_dict()
    transport = data["transport"]
    assert isinstance(transport, dict)
    transport["max_retries"] = max_retries
    with pytest.raises(ValidationError):
        OpenAiCompatibleProfile.model_validate(data)


@pytest.mark.parametrize(
    "name",
    [
        "Authorization",
        "Proxy-Authorization",
        "Cookie",
        "Set-Cookie",
        "X-API-Key",
        "X-Auth-Token",
        "X-Access-Token",
        "X-Session-Id",
        "X-Security-Token",
        "X-CSRF-Token",
        "x-service-secret",
        "x-client-key",
    ],
)
def test_profile_rejects_credential_like_header_names(name: str) -> None:
    """Marker-based rejection: auth/cookie/token/key/secret/session/security."""
    data = _profile_dict()
    provider = data["provider"]
    assert isinstance(provider, dict)
    provider["allowed_nonsecret_headers"] = {name: "value"}
    with pytest.raises(ValidationError, match="forbidden"):
        OpenAiCompatibleProfile.model_validate(data)


@pytest.mark.parametrize(
    "name",
    ["x-fake-openai-scenario", "x-contract-test", "x-deployment", "user-agent", "x-request-id"],
)
def test_profile_allows_explicit_nonsecret_headers(name: str) -> None:
    data = _profile_dict()
    provider = data["provider"]
    assert isinstance(provider, dict)
    provider["allowed_nonsecret_headers"] = {name: "value"}
    OpenAiCompatibleProfile.model_validate(data)


def test_profile_accepts_request_body_extension_and_defaults_to_none() -> None:
    data = _profile_dict()
    provider = data["provider"]
    assert isinstance(provider, dict)
    assert OpenAiCompatibleProfile.model_validate(data).provider.request_body_extension is None
    provider["request_body_extension"] = {
        "provider": {"order": ["DeepInfra"], "allow_fallbacks": False},
        "usage": {"include": True},
    }
    parsed = OpenAiCompatibleProfile.model_validate(data)
    assert parsed.provider.request_body_extension == {
        "provider": {"order": ["DeepInfra"], "allow_fallbacks": False},
        "usage": {"include": True},
    }


@pytest.mark.parametrize("name", ["api_key", "access_token", "session_id", "X-Provider", ""])
def test_profile_rejects_unsafe_request_body_extension_keys(name: str) -> None:
    data = _profile_dict()
    provider = data["provider"]
    assert isinstance(provider, dict)
    provider["request_body_extension"] = {name: {}}
    with pytest.raises(ValidationError):
        OpenAiCompatibleProfile.model_validate(data)


@pytest.mark.parametrize("name", ["x bad name", "x-evil\r\nname", ""])
def test_profile_rejects_malformed_header_names(name: str) -> None:
    data = _profile_dict()
    provider = data["provider"]
    assert isinstance(provider, dict)
    provider["allowed_nonsecret_headers"] = {name: "value"}
    with pytest.raises(ValidationError, match="HTTP token"):
        OpenAiCompatibleProfile.model_validate(data)


@pytest.mark.parametrize(
    "base_url",
    [
        "https://user:pw@gateway.example/v1",  # embedded credentials
        "https://gateway.example/v1?token=abc",  # query component
        "http://gateway.example/v1",  # plaintext bearer off loopback
        "ftp://127.0.0.1/v1",  # unsupported scheme
    ],
)
def test_profile_rejects_unsafe_base_url(base_url: str) -> None:
    data = _profile_dict()
    provider = data["provider"]
    assert isinstance(provider, dict)
    provider["base_url"] = base_url
    with pytest.raises(ValidationError):
        OpenAiCompatibleProfile.model_validate(data)


def test_profile_allows_loopback_plaintext_bearer_and_remote_https() -> None:
    for url in ("http://127.0.0.1:18036/v1", "https://approved-gateway.example/v1"):
        data = _profile_dict()
        provider = data["provider"]
        assert isinstance(provider, dict)
        provider["base_url"] = url
        OpenAiCompatibleProfile.model_validate(data)


def test_profile_rejects_inconsistent_capabilities() -> None:
    with pytest.raises(ValidationError, match="credential_id"):
        OpenAiProviderProfile(id="p", base_url="https://gateway.example/v1", auth_mode="bearer")
    with pytest.raises(ValidationError, match="credential_id"):
        OpenAiProviderProfile(
            id="p",
            base_url="https://gateway.example/v1",
            auth_mode="none",
            credential_id="qwen-vllm",
        )
    with pytest.raises(ValidationError, match="context window"):
        OpenAiModelProfile(
            id="m",
            context_window=128,
            max_tokens=256,
            reasoning=True,
            compat=OpenAiModelCompat(
                supports_developer_role=False,
                supports_reasoning_effort=False,
                supports_usage_in_streaming=True,
                max_tokens_field="max_tokens",
                thinking_format="qwen-chat-template",
                requires_reasoning_content_on_assistant_messages=True,
                supports_strict_mode=False,
            ),
        )
    with pytest.raises(ValidationError, match="thinking"):
        OpenAiCompatibleProfile(
            profile_id="p1",
            provider=OpenAiProviderProfile(
                id="p",
                base_url="http://127.0.0.1/v1",
                auth_mode="bearer",
                credential_id="c",
            ),
            model=OpenAiModelProfile(
                id="m",
                context_window=1024,
                max_tokens=128,
                reasoning=False,
                compat=OpenAiModelCompat(
                    supports_developer_role=False,
                    supports_reasoning_effort=False,
                    supports_usage_in_streaming=True,
                    max_tokens_field="max_tokens",
                    thinking_format="qwen-chat-template",
                    requires_reasoning_content_on_assistant_messages=True,
                    supports_strict_mode=False,
                ),
            ),
            generation=OpenAiGenerationProfile(thinking_enabled=True),
        )
    with pytest.raises(ValidationError):
        OpenAiProviderProfile(
            id="p",
            base_url="http://127.0.0.1/v1",
            auth_mode="bearer",
            credential_id="../escape",
        )


# --- Credential broker -----------------------------------------------------


def test_broker_materializes_private_run_scoped_credential(tmp_path: Path) -> None:
    broker = CredentialBroker(_secrets_dir(tmp_path))
    credential = broker.prepare("qwen-vllm")
    try:
        assert credential.file.read_text(encoding="utf-8") == SECRET
        dir_mode = credential.directory.stat().st_mode & 0o777
        file_mode = credential.file.stat().st_mode & 0o777
        assert (dir_mode, file_mode) == (0o700, 0o600)
    finally:
        credential.cleanup()
    assert not credential.directory.exists()


def test_broker_rejects_unknown_and_unsafe_ids(tmp_path: Path) -> None:
    broker = CredentialBroker(_secrets_dir(tmp_path))
    with pytest.raises(CredentialBrokerError, match="unknown credential_id"):
        broker.prepare("missing")
    with pytest.raises(CredentialBrokerError, match="unsafe credential_id"):
        broker.prepare("../qwen-vllm")


def test_broker_rejects_multiline_secret(tmp_path: Path) -> None:
    directory = _secrets_dir(tmp_path)
    (directory / "bad").write_text("first\nsecond", encoding="utf-8")
    with pytest.raises(CredentialBrokerError, match="multi-line"):
        CredentialBroker(directory).prepare("bad")


def test_broker_strips_single_trailing_newline(tmp_path: Path) -> None:
    directory = _secrets_dir(tmp_path)
    (directory / "nl").write_text(SECRET + "\n", encoding="utf-8")
    credential = CredentialBroker(directory).prepare("nl")
    try:
        assert credential.file.read_text(encoding="utf-8") == SECRET
    finally:
        credential.cleanup()


def test_prepared_credential_scrubs_all_encoded_forms(tmp_path: Path) -> None:
    credential = CredentialBroker(_secrets_dir(tmp_path)).prepare("qwen-vllm")
    try:
        encoded = base64.b64encode(SECRET.encode()).decode()
        text = f"raw={SECRET} b64={encoded} other=text"
        scrubbed = credential.scrub(text)
        assert SECRET not in scrubbed and encoded not in scrubbed
        assert scrubbed.count("[redacted-credential:qwen-vllm]") == 2
        assert "other=text" in scrubbed
    finally:
        credential.cleanup()


# --- Raw OpenAI usage parsing ----------------------------------------------


def test_parse_openai_usage_from_sse_and_json() -> None:
    usage = parse_openai_usage(_sse(26, 11).encode())
    assert usage is not None
    assert (usage.prompt_tokens, usage.completion_tokens) == (26, 11)
    document = json.dumps(
        {"id": "c", "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}}
    ).encode()
    usage = parse_openai_usage(document)
    assert usage is not None
    assert (usage.prompt_tokens, usage.completion_tokens) == (5, 3)


def test_initial_message_assembly_accepts_openai_text_content_parts() -> None:
    request = _request()
    validate_initial_message_assembly(
        [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "RUNTIME-INSTRUCTION\n"},
                    {"type": "text", "text": "sys-one\nMEM-INJECTED"},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": '<user_turn index="1">\nuser-one\n</user_turn>'}
                ],
            },
            {"role": "user", "content": '<user_turn index="2">\nuser-two\n</user_turn>'},
        ],
        request=request,
        runtime_instruction="RUNTIME-INSTRUCTION",
    )


@pytest.mark.parametrize(
    "content",
    [
        [],
        [{"type": "image_url", "image_url": {"url": "https://example.invalid"}}],
        [{"type": "text", "text": "user-one", "extra": True}],
        [{"type": "text", "text": 7}],
    ],
)
def test_initial_message_assembly_rejects_non_text_content_parts(content: object) -> None:
    with pytest.raises(ValueError, match="text"):
        validate_initial_message_assembly(
            [
                {"role": "system", "content": "RUNTIME-INSTRUCTION sys-one MEM-INJECTED"},
                {"role": "user", "content": content},
                {"role": "user", "content": "user-two"},
            ],
            request=_request(),
            runtime_instruction="RUNTIME-INSTRUCTION",
        )


def test_parse_openai_usage_missing_or_malformed() -> None:
    assert parse_openai_usage(b"data: {}\r\n\r\ndata: [DONE]\r\n\r\n") is None
    with pytest.raises(ValueError, match="prompt_tokens"):
        parse_openai_usage(
            b'data: {"usage": {"prompt_tokens": "many", "completion_tokens": 1}}\r\n\r\n'
        )


def test_openai_sse_has_embedded_error_covers_plain_json_error_documents() -> None:
    # Plain non-SSE error document (OpenRouter overload shape).
    assert openai_sse_has_embedded_error(
        b'{"error": {"message": "Provider returned error", "code": 429}}'
    )
    # SSE error chunk (compatible relay upstream-switch shape).
    assert openai_sse_has_embedded_error(
        b'data: {"id": "c1", "choices": []}\r\n\r\n'
        b'data: {"id": "c1", "error": {"message": "switched"}}\r\n\r\n'
        b"data: [DONE]\r\n\r\n"
    )
    # A non-streamed successful completion with usage is not an error.
    assert not openai_sse_has_embedded_error(
        b'{"id": "c1", "choices": [{"message": {"role": "assistant", "content": "ok"}}],'
        b' "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}}'
    )
    # A normal SSE stream is not an error.
    assert not openai_sse_has_embedded_error(
        b'data: {"id": "c1", "choices": [{"delta": {"content": "ok"}}],'
        b' "usage": {"prompt_tokens": 3, "completion_tokens": 1}}\r\n\r\n'
        b"data: [DONE]\r\n\r\n"
    )


def test_openai_sse_has_embedded_error_reads_glued_data_events_line_wise() -> None:
    # Production relay shape: content chunk, error chunk, and [DONE] glued
    # with single newlines. Pins the Engine's line-based classification and
    # the worker-side mirror (hasOpenAiSseError) to identical semantics, so
    # a failed attempt is never mislabeled as a clean usage-less stream.
    assert openai_sse_has_embedded_error(
        b'data: {"id": "c1", "choices": [{"delta": {"content": "ok"}}]}\n'
        b'data: {"error": {"code": "upstream_stream_read_error",'
        b' "message": "Upstream response stream was interrupted"}}\n'
        b"data: [DONE]\n"
    )
    # Glued successful events without an error chunk stay clean.
    assert not openai_sse_has_embedded_error(
        b'data: {"id": "c1", "choices": [{"delta": {"content": "ok"}}]}\n'
        b'data: {"id": "c1", "choices": [],'
        b' "usage": {"prompt_tokens": 3, "completion_tokens": 1}}\n'
        b"data: [DONE]\n"
    )


def test_openai_array_shaped_error_routes_to_the_failed_attempt_bucket() -> None:
    # An array-shaped error is not an embedded error (isinstance(dict));
    # with no usage chunk the Engine routes it to error_responses — the
    # same zero-usage retryable bucket the worker's usage_missing path
    # gives it. Pins both detector inputs so neither side regresses into
    # the classification void.
    body = b'data: {"error": []}\r\n\r\ndata: [DONE]\r\n\r\n'
    assert not openai_sse_has_embedded_error(body)
    assert parse_openai_usage(body) is None


# --- Runtime profile mode ---------------------------------------------------


def test_profile_run_happy_path_with_credential_and_env_hygiene(tmp_path: Path) -> None:
    marker = "OPENAI_API_KEY"
    os.environ[marker] = "should-not-propagate"
    try:
        runtime = _runtime(
            tmp_path,
            {"expect_credential": SECRET, "env_absent": [marker, "KIMI_API_KEY"]},
        )
        events = list(runtime.run(_request(), Gateway()))
    finally:
        del os.environ[marker]
    assert [event.kind for event in events] == [
        RuntimeEventKind.TURN_START,
        RuntimeEventKind.PROVIDER_RAW_REQUEST,
        RuntimeEventKind.PROVIDER_RAW_RESPONSE,
        RuntimeEventKind.USAGE,
        RuntimeEventKind.FINISHED,
    ]
    usage = events[3].parse_payload()
    assert usage.input_tokens == 11
    assert usage.output_tokens == 7


def test_profile_run_accepts_audited_compaction_call_namespace(tmp_path: Path) -> None:
    data = _profile_dict()
    data["session"] = {
        "schema_version": 1,
        "compaction": "auto",
        "compaction_reserve_tokens": 49152,
        "compaction_keep_recent_tokens": 20000,
        "max_compactions_per_episode": 2,
    }
    runtime = _runtime(
        tmp_path,
        {"expect_credential": SECRET, "emit_compaction": True},
        profile=OpenAiCompatibleProfile.model_validate(data),
    )
    events = list(runtime.run(_request(), Gateway()))
    assert [event.kind for event in events].count(RuntimeEventKind.TURN_START) == 1
    assert [event.kind for event in events].count(RuntimeEventKind.COMPACTION_START) == 1
    assert [event.kind for event in events].count(RuntimeEventKind.COMPACTION_END) == 1
    compaction_requests = [
        event
        for event in events
        if event.kind is RuntimeEventKind.PROVIDER_RAW_REQUEST
        and event.payload.get("call_kind") == "compaction"
    ]
    assert len(compaction_requests) == 1
    assert (
        compaction_requests[0]
        .payload["request_id"]
        .endswith(":provider:compaction:1:stream:1:attempt:1")
    )


def test_profile_run_accepts_split_turn_compaction_streams(tmp_path: Path) -> None:
    """One logical compaction with two summarization streams (Pi split turn):
    unique per-stream request ids, one budget unit, one compaction_end."""
    data = _profile_dict()
    data["session"] = {
        "schema_version": 1,
        "compaction": "auto",
        "compaction_reserve_tokens": 49152,
        "compaction_keep_recent_tokens": 20000,
        "max_compactions_per_episode": 2,
    }
    runtime = _runtime(
        tmp_path,
        {"expect_credential": SECRET, "emit_compaction": True, "compaction_streams": 2},
        profile=OpenAiCompatibleProfile.model_validate(data),
    )
    events = list(runtime.run(_request(), Gateway()))
    kinds = [event.kind for event in events]
    assert kinds.count(RuntimeEventKind.COMPACTION_START) == 1
    assert kinds.count(RuntimeEventKind.COMPACTION_END) == 1
    compaction_requests = [
        event.payload["request_id"]
        for event in events
        if event.kind is RuntimeEventKind.PROVIDER_RAW_REQUEST
        and event.payload.get("call_kind") == "compaction"
    ]
    assert [request_id.rsplit(":provider:", 1)[1] for request_id in compaction_requests] == [
        "compaction:1:stream:1:attempt:1",
        "compaction:1:stream:2:attempt:1",
    ]
    compaction_usages = [
        event
        for event in events
        if event.kind is RuntimeEventKind.USAGE and event.payload.get("call_kind") == "compaction"
    ]
    assert {usage.payload["request_id"] for usage in compaction_usages} == set(compaction_requests)


def test_profile_run_continues_durable_compaction_namespace(tmp_path: Path) -> None:
    data = _profile_dict()
    data["session"] = {
        "schema_version": 1,
        "compaction": "auto",
        "compaction_reserve_tokens": 49152,
        "compaction_keep_recent_tokens": 20000,
        "max_compactions_per_episode": 2,
    }
    runtime = _runtime(
        tmp_path,
        {
            "expect_credential": SECRET,
            "emit_compaction": True,
            "compaction_index": 2,
            "turn_index": 2,
        },
        profile=OpenAiCompatibleProfile.model_validate(data),
    )
    request = _request().model_copy(update={"resume_turn_offset": 1, "resume_compaction_offset": 1})
    events = list(runtime.run(request, Gateway()))
    start = next(event for event in events if event.kind is RuntimeEventKind.COMPACTION_START)
    assert start.payload["compaction_index"] == 2
    request_ids = [
        event.payload["request_id"]
        for event in events
        if event.kind is RuntimeEventKind.PROVIDER_RAW_REQUEST
        and event.payload.get("call_kind") == "compaction"
    ]
    assert request_ids == [f"{request.episode_id}:provider:compaction:2:stream:1:attempt:1"]


def test_profile_run_removes_credential_directory_after_run(tmp_path: Path) -> None:
    broker = CredentialBroker(_secrets_dir(tmp_path))
    runtime = _runtime(tmp_path, {"expect_credential": SECRET}, broker=broker)
    prepared: list[Path] = []
    original = broker.prepare

    def tracking(credential_id: str):  # type: ignore[no-untyped-def]
        credential = original(credential_id)
        prepared.append(credential.directory)
        return credential

    broker.prepare = tracking  # type: ignore[method-assign]
    list(runtime.run(_request(), Gateway()))
    assert prepared and not prepared[0].exists()


def test_profile_run_requires_broker_for_bearer(tmp_path: Path) -> None:
    config = PiSdkRuntimeConfig(
        worker_command=[sys.executable, "-c", "pass"],
        agent_dir=tmp_path,
        cwd=tmp_path,
        openai_profile=_profile(),
    )
    runtime = PiSdkAgentRuntime(config)
    with pytest.raises(PiSdkRuntimeError, match="credential broker"):
        list(runtime.run(_request(), Gateway()))


def test_profile_run_rejects_initial_assistant_history(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path, {})
    request = _request(
        messages=[AgentMessage(role="assistant", content="prior"), *list(_request().messages)]
    )
    with pytest.raises(PiSdkRuntimeError, match="assistant/tool history"):
        list(runtime.run(request, Gateway()))


def test_profile_run_allows_provider_without_seed_support(tmp_path: Path) -> None:
    """An unsupported seed hook means the provider request omits seed."""
    data = _profile_dict()
    generation = data["generation"]
    assert isinstance(generation, dict)
    generation["seed_mode"] = "unsupported"
    profile = OpenAiCompatibleProfile.model_validate(data)
    runtime = _runtime(tmp_path, {}, profile=profile)
    events = list(runtime.run(_request(), Gateway()))
    assert events[-1].kind.value == "finished"


def test_profile_run_accepts_marked_usage_mismatch(tmp_path: Path) -> None:
    """A relay usage mismatch with an honest audit marker must not kill the run.

    The provider-reported totals disagree with the counted delivery (relay
    upstream switch / cache reset). The worker charges the counted totals,
    attaches the provider's own numbers, and the episode continues; the
    marker must quote the raw response exactly, or the run still fails.
    """
    runtime = _runtime(
        tmp_path, {"raw_usage": [11, 7], "reported_usage": [12, 7], "reconciliation": True}
    )
    events = list(
        runtime.run(_request(budget=Budget(max_agent_turns=1, max_output_tokens=4096)), Gateway())
    )
    usage_events = [event for event in events if event.kind.value == "usage"]
    assert len(usage_events) == 1
    payload = UsagePayload.model_validate(usage_events[0].payload)
    assert (payload.input_tokens, payload.output_tokens) == (12, 7)
    assert payload.reconciliation is not None
    assert payload.reconciliation.provider_reported.input_tokens == 11
    assert payload.reconciliation.provider_reported.output_tokens == 7
    assert events[-1].kind.value == "finished"


def test_profile_run_routes_plain_json_error_bodies_to_zero_usage(tmp_path: Path) -> None:
    """An HTTP 200 plain JSON ``{"error": ...}`` document is a failed attempt.

    OpenRouter can answer 200 with a non-SSE error object during upstream
    provider overload (the canary-20260821e death shape). The worker reports
    explicit zero usage; the Engine must route the response to the error path
    instead of dying on the missing usage chunk.
    """
    runtime = _runtime(tmp_path, {"json_error_body": True, "reported_usage": [0, 0]})
    events = list(
        runtime.run(_request(budget=Budget(max_agent_turns=1, max_output_tokens=4096)), Gateway())
    )
    usage_events = [event for event in events if event.kind.value == "usage"]
    assert len(usage_events) == 1
    payload = UsagePayload.model_validate(usage_events[0].payload)
    assert (payload.input_tokens, payload.output_tokens) == (0, 0)
    assert payload.reconciliation is None
    assert events[-1].kind.value == "finished"


def test_profile_run_routes_embedded_sse_errors_to_zero_usage(tmp_path: Path) -> None:
    """A relay upstream switch inside an HTTP 200 SSE entity is a failed attempt.

    The body carries both a stale segment usage chunk and an error object; the
    worker reports explicit zero usage for the attempt, and the Engine must
    route the response to the error path instead of charging the stale usage
    against the zero report.
    """
    runtime = _runtime(
        tmp_path, {"sse_error_chunk": True, "raw_usage": [11, 7], "reported_usage": [0, 0]}
    )
    events = list(
        runtime.run(_request(budget=Budget(max_agent_turns=1, max_output_tokens=4096)), Gateway())
    )
    usage_events = [event for event in events if event.kind.value == "usage"]
    assert len(usage_events) == 1
    payload = UsagePayload.model_validate(usage_events[0].payload)
    assert (payload.input_tokens, payload.output_tokens) == (0, 0)
    assert payload.reconciliation is None
    assert events[-1].kind.value == "finished"


def test_profile_run_accepts_usage_less_attempt_retried_in_place(tmp_path: Path) -> None:
    """A 2xx SSE stream without its usage chunk is a failed attempt, not a death.

    DeepInfra via OpenRouter intermittently drops the requested usage chunk
    on long streams (the 20260822 formal-run m1 death shape). The worker
    rejects the attempt for a bounded retry under the same logical turn and
    bills the abandoned attempt explicit zero; the Engine must ingest the
    raw response as a failed attempt and let the episode finish on the
    recovered attempt.
    """
    runtime = _runtime(
        tmp_path,
        {
            "omit_usage_chunk": True,
            "reported_usage": [0, 0],
            "successful_retry_attempt": True,
        },
    )
    events = list(
        runtime.run(_request(budget=Budget(max_agent_turns=1, max_output_tokens=4096)), Gateway())
    )
    usage_events = [event for event in events if event.kind.value == "usage"]
    assert len(usage_events) == 2
    failed = UsagePayload.model_validate(usage_events[0].payload)
    assert failed.request_id.endswith(":attempt:1")
    assert (failed.input_tokens, failed.output_tokens) == (0, 0)
    assert failed.reconciliation is None
    recovered = UsagePayload.model_validate(usage_events[1].payload)
    assert recovered.request_id.endswith(":attempt:2")
    assert (recovered.input_tokens, recovered.output_tokens) == (11, 7)
    assert events[-1].kind.value == "finished"


def test_profile_run_fails_closed_on_malformed_usage(tmp_path: Path) -> None:
    """Usage present but malformed stays fatal; only ABSENT usage retries."""
    runtime = _runtime(tmp_path, {"malformed_usage_chunk": True})
    with pytest.raises(PiSdkRuntimeError, match="malformed usage in successful response"):
        list(
            runtime.run(
                _request(budget=Budget(max_agent_turns=1, max_output_tokens=4096)), Gateway()
            )
        )


def test_profile_run_bills_abandoned_attempt_at_episode_end(tmp_path: Path) -> None:
    """An abandoned clean 2xx attempt must be billed before the episode ends.

    Pi can abandon a clean attempt (auto-retry with a fresh attempt id, or a
    failed turn suppressed by an earlier submit). The worker's end-of-episode
    sweep charges the attempt's own provider-reported totals — the same
    numbers the Engine's raw parse reads — so the end_episode
    response/usage invariant holds and the episode finishes instead of dying
    as an unbilled orphan (the 5/23 infra death mode of the 20260821a run).
    """
    runtime = _runtime(tmp_path, {"abandoned_attempt": True})
    events = list(
        runtime.run(_request(budget=Budget(max_agent_turns=1, max_output_tokens=4096)), Gateway())
    )
    usage_events = [event for event in events if event.kind.value == "usage"]
    assert len(usage_events) == 2
    abandoned = UsagePayload.model_validate(usage_events[1].payload)
    assert abandoned.input_tokens == 13
    assert abandoned.output_tokens == 4
    assert abandoned.reconciliation is None
    assert events[-1].kind.value == "finished"


def test_profile_run_fails_closed_on_never_billed_abandoned_response(tmp_path: Path) -> None:
    """A captured clean response that never receives usage stays fatal.

    The sweep is the worker's side of the contract: every captured response
    must be billed exactly once. A response still lacking a usage event at
    end_episode is an accounting hole, and the Engine fails the episode
    closed rather than letting cost evidence disappear.
    """
    runtime = _runtime(tmp_path, {"abandoned_attempt": True, "abandon_without_usage": True})
    with pytest.raises(PiSdkRuntimeError, match="terminal message with missing provider usage"):
        list(
            runtime.run(
                _request(budget=Budget(max_agent_turns=1, max_output_tokens=4096)), Gateway()
            )
        )


@pytest.mark.parametrize(
    ("spec", "match"),
    [
        ({"omit_usage_chunk": True}, "failed provider response must report zero usage"),
        ({"raw_usage": [11, 7], "reported_usage": [12, 7]}, "usage_mismatch"),
        (
            {
                "raw_usage": [11, 7],
                "reported_usage": [12, 7],
                "reconciliation": {"provider_reported": [13, 7]},
            },
            "usage_mismatch: reconciliation marker disagrees",
        ),
        (
            {"sse_error_chunk": True, "raw_usage": [11, 7], "reported_usage": [3, 1]},
            "usage_mismatch: failed provider response must report zero usage",
        ),
        (
            {"json_error_body": True, "reported_usage": [3, 1]},
            "usage_mismatch: failed provider response must report zero usage",
        ),
        ({"body_overrides": {"model": "Other-Model"}}, "provider_schema: request model"),
        ({"body_overrides": {"seed": 18}}, "provider_schema: request seed"),
        ({"body_overrides": {"max_tokens": 5000}}, "provider_schema: request max_tokens"),
        (
            {"body_overrides": {"chat_template_kwargs": {"enable_thinking": False}}},
            "provider_schema: request enable_thinking",
        ),
        ({"request_id": "random-req-1"}, "stable identity namespace"),
        ({"omit_turn_start": True}, "matching turn_start"),
        ({"extra_turn_start": True}, "budget"),
    ],
)
def test_profile_run_fails_closed(spec: dict[str, object], match: str, tmp_path: Path) -> None:
    runtime = _runtime(tmp_path, spec)
    with pytest.raises(PiSdkRuntimeError, match=match):
        list(
            runtime.run(
                _request(budget=Budget(max_agent_turns=1, max_output_tokens=4096)), Gateway()
            )
        )


def test_profile_run_maps_budget_into_request_body(tmp_path: Path) -> None:
    # budget.max_output_tokens (4096) < model.max_tokens (48000): the Worker
    # must push min(budget, model) into the provider request; the adapter
    # rejects anything else. Covered by the happy path with budget set.
    runtime = _runtime(tmp_path, {"expect_credential": SECRET})
    events = list(runtime.run(_request(), Gateway()))
    assert events[-1].kind is RuntimeEventKind.FINISHED


def test_profile_run_accepts_a_smaller_dynamic_output_cap(tmp_path: Path) -> None:
    """A context-aware Worker may lower, but never raise, the pinned cap."""
    runtime = _runtime(tmp_path, {"body_overrides": {"max_tokens": 2048}})
    events = list(runtime.run(_request(), Gateway()))
    assert events[-1].kind is RuntimeEventKind.FINISHED


def test_profile_run_accepts_zero_usage_for_failed_response(tmp_path: Path) -> None:
    runtime = _runtime(
        tmp_path,
        {"response_status": 500, "raw_usage": [0, 0], "reported_usage": [0, 0]},
    )
    events = list(runtime.run(_request(), Gateway()))
    assert events[-1].kind is RuntimeEventKind.FINISHED


def test_profile_run_rejects_nonzero_usage_for_failed_response(tmp_path: Path) -> None:
    runtime = _runtime(
        tmp_path,
        {"response_status": 500, "raw_usage": [0, 0], "reported_usage": [3, 1]},
    )
    with pytest.raises(PiSdkRuntimeError, match="zero usage"):
        list(runtime.run(_request(), Gateway()))


def test_profile_run_scrubs_secret_from_worker_error(tmp_path: Path) -> None:
    runtime = _runtime(
        tmp_path,
        {
            "expect_credential": SECRET,
            "worker_error": "provider rejected auth;",
            "leak_secret_in_error": True,
        },
    )
    with pytest.raises(PiSdkRuntimeError) as captured:
        list(runtime.run(_request(), Gateway()))
    message = str(captured.value)
    assert SECRET not in message
    assert base64.b64encode(SECRET.encode()).decode() not in message
    assert "[redacted-credential:qwen-vllm]" in message


def test_sanitized_worker_env_drops_secrets_and_tls_escape() -> None:
    env = sanitized_worker_env(
        {
            "PATH": "/usr/bin",
            "HOME": "/home/x",
            "OPENAI_API_KEY": "sk-live",
            "ANTHROPIC_AUTH_TOKEN": "tok",
            "AWS_SECRET_ACCESS_KEY": "secret",
            "NODE_TLS_REJECT_UNAUTHORIZED": "0",
            "RANDOM_THING": "x",
        }
    )
    assert env == {"PATH": "/usr/bin", "HOME": "/home/x"}
