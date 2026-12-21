#!/usr/bin/env python3
"""Fail-closed P3 acceptance harness for the pinned local Qwen service.

``--dry-run`` is entirely offline: it plans and verifies local contracts but never
creates a worker, opens a socket, or materializes a credential.
"""

from __future__ import annotations

# ruff: noqa: E402
import argparse
import base64
import contextlib
import hashlib
import http.client
import json
import os
import re
import secrets
import shutil
import stat
import subprocess
import sys
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(_ROOT / "python"))

from jsonschema import Draft202012Validator

from memrl.contracts.runtime import AgentMessage, AgentRunRequest, Budget, RuntimeEvent, ToolSpec
from memrl.engine.budget import BudgetKind, BudgetLedger, ConsumptionRecorder
from memrl.experiment.resources import (
    LoadedResourceRegistry,
    ResolvedDeployment,
    load_resource_registry,
    resolve_deployment,
)
from memrl.runtimes import CredentialBroker, OpenAiCompatibleProfile
from memrl.runtimes.openai_profile import parse_openai_usage
from memrl.runtimes.pi_sdk import PiSdkAgentRuntime, PiSdkRuntimeConfig

DEFAULT_RESOURCE_REGISTRY = _ROOT / "configs/experiment-resources.v1.json"
DEFAULT_DEPLOYMENT_ID = "qwen36_tp8_legacy_v1"
_DEFAULT_LOADED_REGISTRY = load_resource_registry(DEFAULT_RESOURCE_REGISTRY)
_DEFAULT_DEPLOYMENT = resolve_deployment(_DEFAULT_LOADED_REGISTRY, DEFAULT_DEPLOYMENT_ID)
DEPLOYMENT_ENDPOINTS = {
    deployment_id: spec.endpoint
    for deployment_id, spec in _DEFAULT_LOADED_REGISTRY.registry.deployments.items()
}
ENDPOINT = _DEFAULT_DEPLOYMENT.spec.endpoint
MODEL = _DEFAULT_DEPLOYMENT.spec.model_id
CONTEXT = _DEFAULT_DEPLOYMENT.spec.context_length
PROFILE_MAX_TOKENS = 1024
SUITE_LIMITS = {
    "requests": 14,
    "completion_tokens": 3104,
    "input_tokens": 30000,
    "wall_seconds": 2700,
}
SEED_DISTINCTIVE = 170731
SCHEMA_TOOL = {
    "type": "object",
    "properties": {"value": {"type": "string", "enum": ["schema-alpha"], "const": "schema-alpha"}},
    "required": ["value"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class SmokeCase:
    case_id: str
    thinking: bool
    prompt: str
    output_cap: int
    seed: int = 0
    tool_name: str | None = None
    schema: dict[str, Any] | None = None
    disruptive: bool = False


CASES: tuple[SmokeCase, ...] = (
    SmokeCase("thinking-off", False, "Reply with the word OFF.", 64),
    SmokeCase(
        "seed-wire",
        False,
        "Reply with the integer seed supplied by the system.",
        32,
        SEED_DISTINCTIVE,
    ),
    SmokeCase(
        "thinking-on-structured-separation",
        True,
        "Reason briefly about 2+2, then give the final answer exactly as FOUR.",
        1024,
    ),
    SmokeCase(
        "empty-object-nonce-tool-continuation",
        False,
        "Call generate_probe_nonce exactly once with {} and echo its nonce.",
        128,
        tool_name="generate_probe_nonce",
        schema={"type": "object", "additionalProperties": False},
    ),
    SmokeCase(
        "schema-constrained-tool-continuation",
        False,
        "Call echo_schema exactly once with value schema-alpha, then echo the returned marker "
        "verbatim, including every prefix and character.",
        128,
        tool_name="echo_schema",
        schema=SCHEMA_TOOL,
    ),
    SmokeCase(
        "tool-error-string-recovery",
        False,
        "Call recoverable_error exactly once with {}. Then explicitly say RECOVERED and echo "
        "its returned error marker verbatim, including every prefix and character.",
        128,
        tool_name="recoverable_error",
        schema={"type": "object", "additionalProperties": False},
    ),
    SmokeCase("real-usage", False, "Reply with USAGE.", 64),
    SmokeCase("marker-isolation-a", False, "Reply exactly with the supplied marker.", 64),
    SmokeCase("marker-isolation-b", False, "Reply exactly with the supplied marker.", 64),
    SmokeCase(
        "timeout",
        False,
        "Write a detailed 512-token explanation of timeout handling.",
        512,
        disruptive=True,
    ),
    SmokeCase(
        "explicit-cancel",
        False,
        "Write a detailed 512-token explanation of cancellation handling.",
        512,
        disruptive=True,
    ),
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def outside_checkout(path: Path) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(_ROOT.resolve())
    except ValueError:
        return resolved
    raise ValueError("evidence/workspace root must be outside the Git checkout")


def validate_endpoint(endpoint: str, *, loaded: LoadedResourceRegistry | None = None) -> str:
    """Resolve a registered endpoint for internal compatibility callers.

    Formal CLIs accept only ``deployment_id``; this helper exists so profile
    construction remains narrow while the harnesses migrate together.
    """
    registry = loaded or _DEFAULT_LOADED_REGISTRY
    matches = [
        deployment_id
        for deployment_id, spec in registry.registry.deployments.items()
        if spec.endpoint == endpoint
    ]
    if len(matches) != 1:
        raise ValueError("endpoint must resolve to exactly one registered deployment")
    return matches[0]


def resolve_registered_deployment(
    deployment_id: str,
    registry_path: Path = DEFAULT_RESOURCE_REGISTRY,
) -> tuple[LoadedResourceRegistry, ResolvedDeployment]:
    loaded = load_resource_registry(registry_path)
    return loaded, resolve_deployment(loaded, deployment_id)


def add_deployment_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--deployment-id", default=DEFAULT_DEPLOYMENT_ID)


def positive_int_or_unlimited(value: str) -> int | None:
    """Parse a positive integer or the explicit audited ``unlimited`` value."""
    if value == "unlimited":
        return None
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a positive integer or 'unlimited'") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer or 'unlimited'")
    return parsed


def resolve_deployment_arguments(
    args: argparse.Namespace,
) -> tuple[LoadedResourceRegistry, ResolvedDeployment]:
    loaded, deployment = resolve_registered_deployment(args.deployment_id)
    args.endpoint = deployment.spec.endpoint
    args.credential_id = deployment.spec.credential_id
    args.deployment = deployment
    args.loaded_resource_registry = loaded
    if hasattr(args, "max_tokens") and args.max_tokens is None:
        args.max_tokens = deployment.spec.default_max_tokens
    return loaded, deployment


def deployment_provenance(deployment: ResolvedDeployment) -> dict[str, Any]:
    return {
        "deployment_id": deployment.deployment_id,
        "deployment_entry_sha256": deployment.entry_sha256,
        "resource_registry_sha256": deployment.registry_sha256,
        "deployment": deployment.spec.model_dump(mode="json"),
        "endpoint": deployment.spec.endpoint,
    }


def validate_credential_source(source_dir: Path, credential_id: str) -> Path:
    if (
        not credential_id
        or Path(credential_id).name != credential_id
        or credential_id in {".", ".."}
    ):
        raise ValueError("unsafe credential id")
    try:
        source_dir_stat = os.lstat(source_dir)
        directory = source_dir.resolve(strict=True)
        directory_stat = os.stat(directory, follow_symlinks=False)
        source = directory / credential_id
        source_stat = os.lstat(source)
    except OSError as exc:
        raise ValueError("credential source is unavailable") from exc
    if (
        stat.S_ISLNK(source_dir_stat.st_mode)
        or stat.S_ISLNK(directory_stat.st_mode)
        or not stat.S_ISDIR(directory_stat.st_mode)
    ):
        raise ValueError("credential source directory is not a real directory")
    if directory_stat.st_uid != 0 or stat.S_IMODE(directory_stat.st_mode) & 0o077:
        raise ValueError("credential source directory must be root-owned and <=0700")
    if (
        stat.S_ISLNK(source_stat.st_mode)
        or not stat.S_ISREG(source_stat.st_mode)
        or source_stat.st_uid != 0
        or stat.S_IMODE(source_stat.st_mode) != 0o600
    ):
        raise ValueError("credential source must be root-owned mode 0600")
    return source


def canonical_profile(
    credential_id: str,
    *,
    thinking: bool,
    timeout_seconds: float = 180.0,
    max_retries: int = 10,
    endpoint: str = ENDPOINT,
    deployment_id: str | None = None,
    compaction: str = "auto",
    compaction_reserve_tokens: int = 49152,
    compaction_keep_recent_tokens: int = 20000,
    max_compactions_per_episode: int | None = 2,
) -> OpenAiCompatibleProfile:
    if deployment_id is None:
        deployment_id = validate_endpoint(endpoint)
    deployment = resolve_deployment(_DEFAULT_LOADED_REGISTRY, deployment_id)
    if deployment.spec.endpoint != endpoint:
        raise ValueError("deployment_id and endpoint disagree")
    is_deepseek = deployment.spec.reasoning_parser == "deepseek"
    is_openai = deployment.spec.reasoning_parser == "openai"
    if deployment.spec.reasoning_parser not in {"qwen3", "deepseek", "openai"}:
        raise ValueError("unsupported registered reasoning_parser")
    suffix = "" if deployment_id == DEFAULT_DEPLOYMENT_ID else f"-{deployment_id}"
    if is_deepseek:
        profile_name = f"deepseek-v4-flash-{'on' if thinking else 'off'}"
        provider_id = "deepseek-api"
    elif is_openai:
        model_slug = deployment.spec.model_id.lower().replace(".", "-").replace("/", "-")
        profile_name = f"{model_slug}-max-{'on' if thinking else 'off'}"
        provider_id = f"openai-compatible{suffix}"
    else:
        profile_name = f"real-qwen36-27b-{'on' if thinking else 'off'}{suffix}"
        provider_id = f"p3-local-qwen-vllm{suffix}"
    return OpenAiCompatibleProfile.model_validate(
        {
            "schema_version": 1,
            "profile_id": f"p3-{profile_name}",
            "provider": {
                "schema_version": 1,
                "id": provider_id,
                "api": "openai-completions",
                "base_url": endpoint,
                "auth_mode": "bearer",
                "credential_id": credential_id,
                "auth_header": True,
                "allowed_nonsecret_headers": {},
                "request_body_extension": deployment.spec.request_body_extension,
            },
            "model": {
                "schema_version": 1,
                "id": deployment.spec.model_id,
                "input": ["text"],
                "context_window": deployment.spec.context_length,
                "max_tokens": PROFILE_MAX_TOKENS,
                "reasoning": True,
                "thinking_level": "max" if is_openai else "high",
                "compat": {
                    "schema_version": 1,
                    "supports_developer_role": False,
                    "supports_reasoning_effort": is_deepseek or is_openai,
                    "supports_usage_in_streaming": True,
                    "max_tokens_field": ("max_completion_tokens" if is_openai else "max_tokens"),
                    "thinking_format": (
                        "openai"
                        if is_openai
                        else "deepseek"
                        if is_deepseek
                        else "qwen-chat-template"
                    ),
                    "requires_reasoning_content_on_assistant_messages": True,
                    "supports_strict_mode": False,
                },
                "cost": {
                    "schema_version": 1,
                    "input": 1.0 if is_openai else 0.14 if is_deepseek else 0.0,
                    "output": 6.0 if is_openai else 0.28 if is_deepseek else 0.0,
                    "cache_read": 0.1 if is_openai else 0.0028 if is_deepseek else 0.0,
                    "cache_write": 1.25 if is_openai else 0.0,
                },
            },
            "transport": {
                "schema_version": 1,
                "raw_transport_logging": "required",
                "capture_semantics": "decoded_entity",
                "request_timeout_seconds": timeout_seconds,
                "max_retries": max_retries,
                "max_request_bytes": 16777216,
                "max_response_bytes": 67108864,
                "redirect_policy": ("same-origin-only" if is_deepseek or is_openai else "none"),
            },
            "session": {
                "schema_version": 1,
                "fresh_session": "required",
                "compaction": compaction,
                "compaction_reserve_tokens": compaction_reserve_tokens,
                "compaction_keep_recent_tokens": compaction_keep_recent_tokens,
                "max_compactions_per_episode": max_compactions_per_episode,
                "pi_auto_retry": "enabled",
                "builtins": "disabled",
                "extensions": "disabled",
            },
            "generation": {
                "schema_version": 1,
                "temperature": 0.0,
                "seed_mode": "unsupported" if is_deepseek else "payload-hook",
                "thinking_enabled": thinking,
            },
        }
    )


def add_compaction_arguments(parser: argparse.ArgumentParser) -> None:
    """Shared explicit Pi compaction controls; disabled is an explicit override."""
    parser.add_argument("--compaction", choices=("disabled", "auto"), default="auto")
    parser.add_argument("--compaction-reserve-tokens", type=int, default=49152)
    parser.add_argument("--compaction-keep-recent-tokens", type=int, default=20000)
    parser.add_argument(
        "--max-compactions-per-episode",
        type=positive_int_or_unlimited,
        default=2,
        help="positive per-Episode cap, or 'unlimited' for an audited uncapped run",
    )


def profile_hashes(credential_id: str, *, endpoint: str = ENDPOINT) -> dict[str, str]:
    return {
        name: sha256(
            canonical_json(
                canonical_profile(credential_id, thinking=enabled, endpoint=endpoint).model_dump(
                    mode="json"
                )
            )
        )
        for name, enabled in (("thinking-off", False), ("thinking-on", True))
    }


def pinned_pi_versions(lock_path: Path) -> dict[str, str]:
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    packages = lock.get("packages", {})
    found: dict[str, str] = {}
    for path, package in packages.items():
        if (
            path.startswith("node_modules/")
            and isinstance(package, dict)
            and (path.endswith("pi-ai") or path.endswith("pi-coding-agent"))
        ):
            version = package.get("version")
            if isinstance(version, str):
                found[path] = version
    names = {path.rsplit("/", 1)[-1] for path in found}
    if names != {"pi-ai", "pi-coding-agent"} or set(found.values()) != {"0.83.0"}:
        raise ValueError("package-lock lacks consistently pinned Pi SDK 0.83.0 versions")
    return dict(sorted(found.items()))


def preflight(
    worker: Path,
    evidence: Path,
    workspace_root: Path,
    expected_head: str,
    lock_path: Path,
    credential_id: str,
    endpoint: str = ENDPOINT,
    loaded_registry: LoadedResourceRegistry | None = None,
) -> dict[str, Any]:
    registry = loaded_registry or _DEFAULT_LOADED_REGISTRY
    deployment_id = validate_endpoint(endpoint, loaded=registry)
    deployment = resolve_deployment(registry, deployment_id)
    if not re.fullmatch(r"[0-9a-f]{40}", expected_head):
        raise ValueError("--expected-head must be an exact full 40-character SHA")
    if evidence.exists() or workspace_root.exists():
        raise ValueError("evidence/workspace root already exists; refusing overwrite")
    outside_checkout(evidence)
    outside_checkout(workspace_root)
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=_ROOT, text=True, capture_output=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=_ROOT, text=True, capture_output=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError("Git HEAD/clean-tree preflight failed") from exc
    if head != expected_head or dirty:
        raise ValueError("Git HEAD does not equal --expected-head or worktree is not clean")
    if (
        not worker.is_file()
        or worker.is_symlink()
        or not lock_path.is_file()
        or lock_path.is_symlink()
    ):
        raise ValueError("worker/package-lock must be existing regular non-symlink files")
    script = Path(__file__).resolve()
    return {
        "git_head": head,
        "expected_head": expected_head,
        "worker_sha256": sha256(worker.read_bytes()),
        "package_lock_sha256": sha256(lock_path.read_bytes()),
        "smoke_script_sha256": sha256(script.read_bytes()),
        "profile_hashes": profile_hashes(credential_id, endpoint=endpoint),
        "deployment_id": deployment_id,
        "deployment_entry_sha256": deployment.entry_sha256,
        "resource_registry_sha256": registry.registry_sha256,
        "deployment": deployment.spec.model_dump(mode="json"),
        "endpoint": endpoint,
        "pi_versions": pinned_pi_versions(lock_path),
    }


def tool_for(case: SmokeCase) -> ToolSpec | None:
    if case.tool_name is None:
        return None
    return ToolSpec(
        name=case.tool_name, description="P3 case-local tool", input_schema=case.schema or {}
    )


def request_for(case: SmokeCase, *, episode_id: str, marker: str = "") -> AgentRunRequest:
    prompt = case.prompt if not marker else f"{case.prompt} Marker: {marker}"
    tool = tool_for(case)
    return AgentRunRequest(
        episode_id=episode_id,
        messages=[AgentMessage(role="user", content=prompt)],
        tools=[] if tool is None else [tool],
        budget=Budget(
            max_agent_turns=2 if tool else 1,
            max_tool_calls=1 if tool else None,
            max_output_tokens=case.output_cap,
            max_input_tokens=30000,
            max_wall_time_seconds=180.0,
        ),
        seed=case.seed,
    )


class SmokeTools:
    def __init__(self, marker: str) -> None:
        self.nonce = secrets.token_urlsafe(24)
        # Tool results must be unpredictable and absent from the prompt so the
        # continuation can only pass by using the actual returned value.
        self.schema_marker = f"SCHEMA-{secrets.token_urlsafe(24)}"
        self.error_marker = f"RECOVERABLE_TOOL_ERROR-{secrets.token_urlsafe(24)}"
        self.calls: list[dict[str, Any]] = []

    def call(self, name: str, arguments: dict[str, Any], *, call_id: str) -> str:
        if any(call["call_id"] == call_id for call in self.calls):
            raise RuntimeError("duplicate tool call id")
        self.calls.append({"call_id": call_id, "tool_name": name, "arguments": arguments})
        if name == "generate_probe_nonce":
            if arguments or len(self.calls) != 1:
                raise RuntimeError("nonce requires exactly {} once")
            return self.nonce
        if name == "echo_schema":
            Draft202012Validator(SCHEMA_TOOL).validate(arguments)
            return self.schema_marker
        if name == "recoverable_error":
            if arguments:
                raise RuntimeError("error tool requires {}")
            return self.error_marker
        raise RuntimeError("undeclared tool")


def decode_body(payload: dict[str, Any]) -> str | None:
    body = payload.get("body_base64")
    if not isinstance(body, str):
        return None
    try:
        return base64.b64decode(body.encode("ascii"), validate=True).decode("utf-8")
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError("invalid raw transport body") from exc


def sse_chunks(body: str) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for line in body.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            continue
        value = json.loads(data)
        if not isinstance(value, dict):
            raise ValueError("SSE data must be an object")
        chunks.append(value)
    if not chunks:
        raise ValueError("response contains no decoded SSE JSON data lines")
    return chunks


def response_parts(events: list[RuntimeEvent]) -> tuple[str, str]:
    content: list[str] = []
    reasoning: list[str] = []
    for event in events:
        if event.kind.value != "provider_raw_response":
            continue
        body = decode_body(event.payload)
        if body is None:
            raise ValueError("missing raw response body")
        for chunk in sse_chunks(body):
            choices = chunk.get("choices", [])
            if not isinstance(choices, list):
                raise ValueError("SSE choices malformed")
            for choice in choices:
                if not isinstance(choice, dict):
                    raise ValueError("SSE choice malformed")
                delta = choice.get("delta", {})
                if not isinstance(delta, dict):
                    raise ValueError("SSE delta malformed")
                value = delta.get("content")
                if value is not None:
                    if not isinstance(value, str):
                        raise ValueError("SSE content is not string")
                    if value:
                        content.append(value)
                # Pi 0.83 intentionally accepts all three structured OpenAI-
                # compatible reasoning spellings. The target vLLM/qwen3
                # parser emits ``reasoning``; llama.cpp-style servers often
                # emit ``reasoning_content``. If aliases coexist they must
                # agree, otherwise the evidence is ambiguous.
                values: list[str] = []
                for key in ("reasoning_content", "reasoning", "reasoning_text"):
                    candidate = delta.get(key)
                    if candidate is not None:
                        if not isinstance(candidate, str):
                            raise ValueError(f"SSE {key} is not string")
                        if candidate:
                            values.append(candidate)
                if len(set(values)) > 1:
                    raise ValueError("SSE structured reasoning aliases disagree")
                if values:
                    reasoning.append(values[0])
    return "".join(content), "".join(reasoning)


def raw_json(event: RuntimeEvent) -> dict[str, Any]:
    text = decode_body(event.payload)
    if text is None:
        raise ValueError("raw body missing")
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("raw request must be object")
    return value


def verify_correlation(
    events: list[RuntimeEvent], profile: OpenAiCompatibleProfile, request: AgentRunRequest
) -> list[str]:
    failures: list[str] = []
    grouped = {
        kind: [e for e in events if e.kind.value == kind]
        for kind in (
            "provider_raw_request",
            "provider_raw_response",
            "usage",
            "turn_start",
            "finished",
            "error",
        )
    }
    requests, responses, usages = (
        grouped["provider_raw_request"],
        grouped["provider_raw_response"],
        grouped["usage"],
    )
    request_ids = {str(e.payload.get("request_id")) for e in requests}
    response_ids = {str(e.payload.get("request_id")) for e in responses}
    usage_ids = {str(e.payload.get("request_id")) for e in usages}
    if (
        not requests
        or len(request_ids) != len(requests)
        or request_ids != response_ids
        or response_ids != usage_ids
        or len(responses) != len(requests)
        or len(usages) != len(requests)
    ):
        failures.append("request/response/usage sets or cardinality disagree")
    if len(grouped["finished"]) != 1 or grouped["error"]:
        failures.append("success requires exactly one FINISHED and no ERROR")
    agent_requests = [
        event for event in requests if event.payload.get("call_kind", "agent") == "agent"
    ]
    if len(grouped["turn_start"]) != len(agent_requests):
        failures.append("turn/request cardinality disagrees")
    if any(e.payload.get("attempt") != 1 for e in [*requests, *responses]):
        failures.append("retry observed; only attempt 1 is accepted")
    for event in requests:
        try:
            body = raw_json(event)
            if event.payload.get("call_kind", "agent") != "agent":
                continue
            request_cap = body.get("max_tokens")
            configured_cap = request.budget.max_output_tokens
            if (
                body.get("model") != MODEL
                or body.get("seed") != request.seed
                or not isinstance(request_cap, int)
                or isinstance(request_cap, bool)
                or request_cap <= 0
                or configured_cap is None
                or request_cap > configured_cap
            ):
                failures.append("request model/seed/dynamic max_tokens differs from assigned case")
            if (
                body.get("chat_template_kwargs", {}).get("enable_thinking")
                is not profile.generation.thinking_enabled
            ):
                failures.append("request thinking wire field differs from profile")
            if body.get("temperature") not in (None, 0, 0.0):
                failures.append("request temperature is not canonical zero")
        except (ValueError, json.JSONDecodeError):
            failures.append("request body is not decodable JSON")
    raw_usage: dict[str, tuple[int, int]] = {}
    for response in responses:
        if (
            response.payload.get("status") is None
            or not 200 <= int(response.payload["status"]) < 300
            or response.payload.get("final") is not True
        ):
            failures.append("response is not terminal HTTP 2xx")
        try:
            parsed = parse_openai_usage(base64.b64decode(str(response.payload["body_base64"])))
            if parsed is None:
                failures.append("raw response has no Usage")
            else:
                raw_usage[str(response.payload["request_id"])] = (
                    parsed.prompt_tokens,
                    parsed.completion_tokens,
                )
        except (ValueError, UnicodeDecodeError):
            failures.append("raw Usage malformed")
    for usage in usages:
        if raw_usage.get(str(usage.payload.get("request_id"))) != (
            usage.payload.get("input_tokens"),
            usage.payload.get("output_tokens"),
        ):
            failures.append("raw Usage differs from Runtime Usage")
    return failures


def verify_case_semantics(
    case: SmokeCase, events: list[RuntimeEvent], tools: SmokeTools, marker: str
) -> list[str]:
    failures: list[str] = []
    finished = [e for e in events if e.kind.value == "finished"]
    final = str(finished[0].payload["result"].get("final_text", "")) if len(finished) == 1 else ""
    try:
        content, reasoning = response_parts(events)
    except (ValueError, json.JSONDecodeError) as exc:
        return [f"SSE parser failure: {type(exc).__name__}"]
    if case.thinking:
        if (
            not reasoning
            or not content
            or "<think>" in content
            or final != content
            or reasoning in final
        ):
            failures.append("thinking-on structured reasoning/final separation failed")
    elif reasoning or not content:
        failures.append("thinking-off requires no nonempty reasoning_content and nonempty content")
    if case.case_id.startswith("marker-isolation") and (marker not in final):
        failures.append("own isolation marker missing from final")
    if case.tool_name:
        calls = tools.calls
        if len(calls) != 1 or calls[0]["tool_name"] != case.tool_name:
            failures.append("tool was not called exactly once")
        else:
            call = calls[0]
            try:
                Draft202012Validator(case.schema or {}).validate(call["arguments"])
            except Exception:
                failures.append("tool arguments violate declared schema")
            ids_req = [e.payload.get("call_id") for e in events if e.kind.value == "tool_request"]
            ids_res = [e.payload.get("call_id") for e in events if e.kind.value == "tool_result"]
            if ids_req != [call["call_id"]] or ids_res != [call["call_id"]]:
                failures.append("tool/result call IDs are not stable pairs")
        raw_requests = [raw_json(e) for e in events if e.kind.value == "provider_raw_request"]
        if len(raw_requests) != 2:
            failures.append("tool case requires exactly two raw request triples")
        else:
            exposed = raw_requests[0].get("tools", [])
            exact_schema = (
                len(exposed) == 1
                and isinstance(exposed[0], dict)
                and exposed[0].get("function", {}).get("name") == case.tool_name
                and exposed[0].get("function", {}).get("parameters") == case.schema
            )
            if not exact_schema:
                failures.append("first raw request does not expose exactly case tool schema/name")
            provider_ids: list[str] = []
            for response in [e for e in events if e.kind.value == "provider_raw_response"][:1]:
                for chunk in sse_chunks(decode_body(response.payload) or ""):
                    for choice in chunk.get("choices", []):
                        if isinstance(choice, dict) and isinstance(choice.get("delta"), dict):
                            for provider_call in choice["delta"].get("tool_calls", []):
                                if isinstance(provider_call, dict) and isinstance(
                                    provider_call.get("id"), str
                                ):
                                    provider_ids.append(provider_call["id"])
            continuation = json.dumps(raw_requests[1], sort_keys=True)
            if len(provider_ids) != 1 or provider_ids[0] not in continuation:
                failures.append("continuation lacks provider tool call/result identity")
        expected = (
            tools.nonce
            if case.tool_name == "generate_probe_nonce"
            else tools.schema_marker
            if case.tool_name == "echo_schema"
            else tools.error_marker
        )
        if expected not in final:
            failures.append("tool unique marker absent from final")
        if case.tool_name == "recoverable_error" and (
            "RECOVERED" not in final or len(tools.calls) != 1
        ):
            failures.append("error tool recovery/retry invariant failed")
    return failures


class LedgerRecorder(ConsumptionRecorder):
    def __init__(self, path: Path) -> None:
        self.path = path
        self.rows: list[dict[str, Any]] = []

    def record(self, kind: BudgetKind, amount: float, unit: str, operation_key: str) -> None:
        row = {
            "operation_id": sha256(operation_key.encode())[:32],
            "operation_key": operation_key,
            "kind": kind.value,
            "amount": amount,
            "unit": unit,
        }
        self.rows.append(row)
        write_json(self.path, sorted(self.rows, key=lambda r: r["operation_key"]))


def consume_engine_ledger(events: list[RuntimeEvent], budget: Budget, path: Path) -> dict[str, Any]:
    recorder = LedgerRecorder(path)
    ledger = BudgetLedger(budget, recorder=recorder)
    for event in events:
        if event.kind.value == "turn_start":
            ledger.consume(
                BudgetKind.AGENT_TURN, 1, operation_key=f"turn:{event.payload['turn_index']}"
            )
        elif event.kind.value == "tool_request":
            ledger.consume(
                BudgetKind.TOOL_CALL, 1, operation_key=f"tool:{event.payload['call_id']}"
            )
        elif event.kind.value == "usage":
            request_id = str(event.payload["request_id"])
            for kind, field in (
                (BudgetKind.INPUT_TOKENS, "input_tokens"),
                (BudgetKind.OUTPUT_TOKENS, "output_tokens"),
            ):
                amount = int(event.payload[field])
                if amount:
                    ledger.consume(kind, amount, operation_key=f"usage:{request_id}:{kind.value}")
    runtime_in = sum(int(e.payload["input_tokens"]) for e in events if e.kind.value == "usage")
    runtime_out = sum(int(e.payload["output_tokens"]) for e in events if e.kind.value == "usage")
    if (
        ledger.usage(BudgetKind.INPUT_TOKENS) != runtime_in
        or ledger.usage(BudgetKind.OUTPUT_TOKENS) != runtime_out
    ):
        raise ValueError("Engine BudgetLedger totals differ from Runtime Usage")
    return {
        "component": "Engine BudgetLedger (not EpisodeRunner)",
        "engine_evidence": True,
        "totals": ledger.totals,
        "runtime_usage": {"input_tokens": runtime_in, "output_tokens": runtime_out},
        "records": recorder.rows,
    }


def _credential_forms(secret: str) -> set[bytes]:
    if not secret:
        raise ValueError("credential extraction was vacuous")
    raw = secret.encode()
    return {
        raw,
        quote(secret, safe="").encode(),
        base64.b64encode(raw),
        base64.urlsafe_b64encode(raw),
    }


def _nested_decoded_bodies(value: object) -> Iterable[bytes]:
    if isinstance(value, dict):
        for key, child in value.items():
            if key == "body_base64" and isinstance(child, str):
                try:
                    yield base64.b64decode(child.encode(), validate=True)
                except (ValueError, UnicodeEncodeError) as exc:
                    raise ValueError("invalid nested body_base64 during credential scan") from exc
            yield from _nested_decoded_bodies(child)
    elif isinstance(value, list):
        for child in value:
            yield from _nested_decoded_bodies(child)


def scan_evidence(evidence: Path, secret: str) -> None:
    forms = _credential_forms(secret)
    blobs: list[bytes] = []
    for path in evidence.rglob("*"):
        if path.is_file():
            blob = path.read_bytes()
            blobs.append(blob)
            with contextlib.suppress(UnicodeDecodeError, json.JSONDecodeError):
                blobs.extend(_nested_decoded_bodies(json.loads(blob.decode())))
    if any(form in blob for form in forms for blob in blobs):
        raise ValueError("credential scanner found credential material")


def redact_text(text: str, secret: str) -> str:
    for form in _credential_forms(secret):
        text = text.replace(form.decode("utf-8", errors="ignore"), "[redacted]")
    return text


def safe_event(event: RuntimeEvent, secret: str) -> dict[str, Any]:
    return json.loads(redact_text(json.dumps(event.model_dump(mode="json")), secret))


def safe_diagnostic(exc: Exception, secret: str, paths: Iterable[Path]) -> str:
    """Retain actionable failure detail without persisting secrets or private paths."""
    text = redact_text(str(exc), secret)
    for index, path in enumerate(paths, start=1):
        for candidate in {str(path), str(path.resolve())}:
            text = text.replace(candidate, f"[redacted-path-{index}]")
    return " ".join(text.split())[:500]


def write_json(path: Path, value: object) -> None:
    path.write_bytes(canonical_json(value) + b"\n")


def validate_models_response(
    status: int,
    response: bytes,
    *,
    expected_model: str = MODEL,
    require_exact_singleton: bool = True,
    expected_context_length: int | None = None,
) -> None:
    if status != 200:
        raise ValueError("/models must return HTTP 200")
    document = json.loads(response.decode("utf-8"))
    data = document.get("data") if isinstance(document, dict) else None
    entries = data if isinstance(data, list) else []
    model_ids = [entry.get("id") for entry in entries if isinstance(entry, dict)]
    if expected_model not in model_ids or (
        require_exact_singleton and model_ids != [expected_model]
    ):
        raise ValueError("/models does not contain exactly the registered model identity")
    if expected_context_length is not None:
        matching = [
            entry
            for entry in entries
            if isinstance(entry, dict) and entry.get("id") == expected_model
        ]
        served_context_length = matching[0].get("max_model_len") if matching else None
        if served_context_length != expected_context_length:
            raise ValueError(
                "/models max_model_len differs from registered context_length: "
                f"expected {expected_context_length}, got {served_context_length!r}"
            )


def models_preflight(
    source_dir: Path,
    credential_id: str,
    *,
    endpoint: str = ENDPOINT,
    models_path: str = "/v1/models",
    registered_deployment_id: str | None = None,
    expected_model: str = MODEL,
    expected_context_length: int | None = None,
    require_unauthenticated_rejection: bool = True,
    require_exact_singleton: bool = True,
    proxy_url: str | None = None,
    opener: Any | None = None,
) -> dict[str, Any]:
    """Authenticated no-redirect loopback /models preflight; returns no headers/token."""
    deployment_id = registered_deployment_id or validate_endpoint(endpoint)
    parsed = urlsplit(endpoint)
    if parsed.hostname is None:
        raise ValueError("pinned endpoint lacks host")
    proxy = None
    # Loopback endpoints never route through the explicit proxy — this
    # mirrors the worker-side no_proxy contract (127.0.0.1,localhost) that
    # host profiles declare, and admits self-hosted http:// model servers
    # on hosts that otherwise require proxied egress.
    if proxy_url is not None and parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        proxy = urlsplit(proxy_url)
        if (
            proxy.scheme != "http"
            or proxy.hostname is None
            or proxy.port is None
            or proxy.username
            or proxy.password
            or proxy.path not in ("", "/")
            or proxy.query
            or proxy.fragment
        ):
            raise ValueError("proxy must be credential-free http://host:port")
        if parsed.scheme != "https":
            raise ValueError("explicit proxy routing is supported only for HTTPS deployments")
    broker = CredentialBroker(source_dir)
    prepared = broker.prepare(credential_id)
    try:
        secret = prepared.file.read_text(encoding="utf-8")

        def fetch(token: str | None) -> tuple[int, bytes]:
            if opener is not None:
                return opener(token)
            if proxy is not None:
                connection = http.client.HTTPSConnection(proxy.hostname, proxy.port, timeout=10)
                connection.set_tunnel(parsed.hostname, parsed.port or 443)
            else:
                connection_class = (
                    http.client.HTTPSConnection
                    if parsed.scheme == "https"
                    else http.client.HTTPConnection
                )
                connection = connection_class(parsed.hostname, parsed.port, timeout=10)
            try:
                headers = {"Accept": "application/json"}
                if token is not None:
                    headers["Authorization"] = f"Bearer {token}"
                connection.request("GET", models_path, headers=headers)
                reply = connection.getresponse()
                return reply.status, reply.read()
            finally:
                connection.close()

        unauthenticated_status: int | None = None
        # Self-hosted loopback servers sit inside the operator's trust
        # domain and commonly serve without API-key enforcement (the
        # api_key="EMPTY" convention); the unauthenticated-rejection guard
        # protects against misconfigured EXTERNAL endpoints and is relaxed
        # for loopback, mirroring the proxy bypass above.
        loopback = parsed.hostname in {"127.0.0.1", "localhost", "::1"}
        if require_unauthenticated_rejection and not loopback:
            unauthenticated_status, _ = fetch(None)
            if unauthenticated_status not in (401, 403):
                raise ValueError("/models must reject an unauthenticated request")
        status, response = fetch(secret)
        validate_models_response(
            status,
            response,
            expected_model=expected_model,
            require_exact_singleton=require_exact_singleton,
            expected_context_length=expected_context_length,
        )
        return {
            "status": status,
            "unauthenticated_status": unauthenticated_status,
            "deployment_id": deployment_id,
            "endpoint": endpoint,
            "response_sha256": sha256(response),
            "response_bytes_base64": base64.b64encode(response).decode("ascii"),
            "redirect_policy": "none",
            "authenticated_via": "CredentialBroker",
            "network_route": "https_connect_proxy" if proxy is not None else "direct",
        }
    finally:
        prepared.cleanup()


def health_preflight(
    endpoint: str,
    *,
    health_path: str = "/health",
    opener: Any | None = None,
) -> dict[str, Any]:
    """Cheap unauthenticated liveness check; model identity is checked separately."""
    parsed = urlsplit(endpoint)
    if parsed.hostname is None or parsed.port is None:
        raise ValueError("registered endpoint lacks host or port")
    if opener is not None:
        status, response = opener()
    else:
        connection = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=10)
        try:
            connection.request("GET", health_path, headers={"Accept": "application/json"})
            reply = connection.getresponse()
            status, response = reply.status, reply.read()
        finally:
            connection.close()
    if status != 200:
        raise ValueError("/health must return HTTP 200")
    return {
        "status": status,
        "response_sha256": sha256(response),
        "response_bytes_base64": base64.b64encode(response).decode("ascii"),
    }


def deployment_live_preflight(
    source_dir: Path,
    deployment: ResolvedDeployment,
    *,
    credential_id: str,
    proxy_url: str | None = None,
    health_opener: Any | None = None,
    models_opener: Any | None = None,
) -> dict[str, Any]:
    """Only live startup gate: health, auth boundary, and exact served model."""
    external = deployment.spec.preflight_mode == "external_authenticated_models"
    health = None
    if not external:
        if deployment.spec.health_path is None:
            raise ValueError("self-hosted deployment is missing health_path")
        health = health_preflight(
            deployment.spec.endpoint,
            health_path=deployment.spec.health_path,
            opener=health_opener,
        )
    models = models_preflight(
        source_dir,
        credential_id,
        endpoint=deployment.spec.endpoint,
        models_path=deployment.spec.models_path,
        registered_deployment_id=deployment.deployment_id,
        expected_model=deployment.spec.model_id,
        expected_context_length=(None if external else deployment.spec.context_length),
        require_unauthenticated_rejection=not external,
        require_exact_singleton=not external,
        proxy_url=proxy_url,
        opener=models_opener,
    )
    return {**deployment_provenance(deployment), "health": health, "models": models}


def finalize_evidence(evidence: Path) -> dict[str, str]:
    entries = [
        f"{sha256(path.read_bytes())}  {path.relative_to(evidence).as_posix()}"
        for path in sorted(
            (p for p in evidence.rglob("*") if p.is_file() and not p.name.startswith("SHA256SUMS")),
            key=lambda p: p.relative_to(evidence).as_posix(),
        )
    ]
    sums = "\n".join(entries) + "\n"
    (evidence / "SHA256SUMS").write_text(sums)
    digest = sha256(sums.encode())
    (evidence / "SHA256SUMS.sha256").write_text(f"{digest}  SHA256SUMS\n")
    for path in sorted(evidence.rglob("*"), reverse=True):
        os.chmod(path, 0o500 if path.is_dir() else 0o400)
    os.chmod(evidence, 0o500)
    return {"sha256sums_sha256": digest, "evidence_mode": "read-only"}


def marker_scan(case_dir: Path, other_marker: str) -> bool:
    return any(
        other_marker.encode() in path.read_bytes() for path in case_dir.rglob("*") if path.is_file()
    )


def classify_timeout_evidence(events: list[RuntimeEvent], exc: Exception) -> str | None:
    """Return a failure reason unless a real request-only timeout is proven."""
    message = str(exc).lower()
    expected_timeout = type(exc).__name__ == "TimeoutError" or (
        type(exc).__name__ == "PiSdkRuntimeError"
        and ("timeout" in message or "timed out" in message)
    )
    if not expected_timeout:
        return f"runtime:{type(exc).__name__}"
    kinds = [event.kind.value for event in events]
    if kinds.count("provider_raw_request") != 1:
        return "timeout did not preserve exactly one provider_raw_request"
    if any(kind in {"provider_raw_response", "usage", "finished"} for kind in kinds):
        return "timeout fabricated response/usage/FINISHED evidence"
    return None


def run_case(
    case: SmokeCase,
    args: argparse.Namespace,
    evidence: Path,
    secret: str,
    marker: str,
    other_marker: str,
) -> dict[str, Any]:
    started = time.monotonic()
    case_dir = evidence / "cases" / case.case_id
    case_dir.mkdir(parents=True)
    workspace = args.workspace_root / case.case_id
    agent_dir = args.workspace_root / f"{case.case_id}-agent"
    workspace.mkdir()
    agent_dir.mkdir()
    request = request_for(
        case, episode_id=f"p3-qwen-{case.case_id}-{secrets.token_hex(8)}", marker=marker
    )
    profile = canonical_profile(
        args.credential_id,
        thinking=case.thinking,
        timeout_seconds=0.05 if case.case_id == "timeout" else 180.0,
        endpoint=args.endpoint,
    )
    tools = SmokeTools(marker)
    events: list[RuntimeEvent] = []
    failure: str | None = None
    failure_detail: str | None = None
    stage = "runtime"
    try:
        runtime = PiSdkAgentRuntime(
            PiSdkRuntimeConfig(
                worker_command=["node", str(args.worker.resolve())],
                agent_dir=agent_dir,
                cwd=workspace,
                system_instruction="P3 Qwen acceptance; obey only this case.",
                openai_profile=profile,
            ),
            credential_broker=CredentialBroker(args.credential_source_dir),
        )
        generator = runtime.run(request, tools)
        if case.case_id == "explicit-cancel":
            stage = "cancel"
            cancel_start = time.monotonic()
            saw_raw_request = False
            for event in generator:
                events.append(event)
                if event.kind.value == "provider_raw_request":
                    saw_raw_request = True
                    generator.close()
                    break
            if time.monotonic() - cancel_start > 10:
                failure = "generator close exceeded bound"
            elif not saw_raw_request:
                failure = "cancel did not reach PROVIDER_RAW_REQUEST"
            elif any(
                event.kind.value in {"provider_raw_response", "usage", "finished"}
                for event in events
            ):
                failure = "cancel emitted response/usage/FINISHED before cancellation"
        else:
            # Append incrementally so an expected timeout retains every event
            # yielded before the exception (especially the request-only raw
            # attempt); assigning ``list(generator)`` would discard that prefix.
            for event in generator:
                events.append(event)
            if case.case_id == "timeout":
                failure = "timeout case unexpectedly finished"
            stage = "verify"
            problems = verify_correlation(events, profile, request) + verify_case_semantics(
                case, events, tools, marker
            )
            if problems:
                failure = "; ".join(problems)
            ledger = consume_engine_ledger(
                events, request.budget, case_dir / "engine-budget-ledger.json"
            )
            write_json(case_dir / "engine-budget-ledger.json", ledger)
    except Exception as exc:
        failure_detail = safe_diagnostic(
            exc,
            secret,
            (
                _ROOT,
                args.worker,
                args.workspace_root,
                args.credential_source_dir,
                workspace,
                agent_dir,
            ),
        )
        failure = (
            classify_timeout_evidence(events, exc)
            if case.case_id == "timeout"
            else f"{stage}:{type(exc).__name__}"
        )
    finally:
        shutil.rmtree(workspace, ignore_errors=True)
        shutil.rmtree(agent_dir, ignore_errors=True)
    safe_events = [safe_event(event, secret) for event in events]
    write_json(
        case_dir / "request-spec.json",
        {
            "case": asdict(case),
            "request": request.model_dump(mode="json"),
            "profile_sha256": sha256(canonical_json(profile.model_dump(mode="json"))),
            "worker_identity": str(args.worker.resolve()),
        },
    )
    (case_dir / "events.ndjson").write_text(
        "".join(json.dumps(event, sort_keys=True) + "\n" for event in safe_events)
    )
    write_json(
        case_dir / "decoded-bodies.json",
        [
            {"kind": e.kind.value, "body": redact_text(decode_body(e.payload) or "", secret)}
            for e in events
            if e.kind.value.startswith("provider_raw_")
        ],
    )
    write_json(case_dir / "tool-calls.json", tools.calls)
    if case.case_id.startswith("marker-isolation") and marker_scan(case_dir, other_marker):
        failure = (failure + "; " if failure else "") + "other isolation marker leaked"
    cleanup = {
        "workspace_removed": not workspace.exists(),
        "agent_dir_removed": not agent_dir.exists(),
    }
    if not all(cleanup.values()):
        failure = (failure + "; " if failure else "") + "case cleanup incomplete"
    usage = {
        "requests": sum(1 for event in events if event.kind.value == "provider_raw_request"),
        "input_tokens": sum(
            int(event.payload["input_tokens"]) for event in events if event.kind.value == "usage"
        ),
        "output_tokens": sum(
            int(event.payload["output_tokens"]) for event in events if event.kind.value == "usage"
        ),
    }
    report = {
        "case_id": case.case_id,
        "passed": failure is None,
        "failure": failure,
        "failure_detail": failure_detail,
        "stage": stage,
        "timing_seconds": time.monotonic() - started,
        "identity": {
            "worker": str(args.worker.resolve()),
            "workspace": case.case_id,
            "episode": request.episode_id,
        },
        "cleanup": cleanup,
        "usage": usage,
        "cost_projection": {"zero_money_cost": True},
        "timeout_cancel": "expected fail-closed" if case.disruptive else "not-applicable",
    }
    write_json(case_dir / "assertions-timings-cost-cleanup.json", report)
    return report


def expected_requests(case: SmokeCase) -> int:
    return 2 if case.tool_name is not None else 1


def cost_projection(
    reports: list[dict[str, Any]], remaining: tuple[SmokeCase, ...]
) -> dict[str, Any]:
    """Project the still-unrun suite from observed real usage and frozen caps."""
    actual_requests = sum(int(report.get("usage", {}).get("requests", 0)) for report in reports)
    actual_input = sum(int(report.get("usage", {}).get("input_tokens", 0)) for report in reports)
    actual_output = sum(int(report.get("usage", {}).get("output_tokens", 0)) for report in reports)
    actual_wall = sum(float(report.get("timing_seconds", 0.0)) for report in reports)
    observed_inputs = [
        int(report.get("usage", {}).get("input_tokens", 0))
        for report in reports
        if int(report.get("usage", {}).get("requests", 0)) > 0
    ]
    observed_wall_per_request = [
        float(report.get("timing_seconds", 0.0)) / int(report.get("usage", {}).get("requests", 1))
        for report in reports
        if int(report.get("usage", {}).get("requests", 0)) > 0
    ]
    remaining_requests = sum(expected_requests(case) for case in remaining)
    projected_input_per_request = max(
        2_000,
        int((max(observed_inputs, default=0) * 1.25) + 0.999999),
    )
    projected_wall_per_request = min(
        180.0,
        2.0 * max(observed_wall_per_request, default=0.0),
    )
    projection = {
        "actual": {
            "requests": actual_requests,
            "input_tokens": actual_input,
            "output_tokens": actual_output,
            "wall_seconds": actual_wall,
        },
        "remaining_hard_envelope": {
            "requests": remaining_requests,
            "completion_tokens": sum(
                case.output_cap * expected_requests(case) for case in remaining
            ),
        },
        "projected_total": {
            "requests": actual_requests + remaining_requests,
            "input_tokens": actual_input + remaining_requests * projected_input_per_request,
            "completion_tokens": actual_output
            + sum(case.output_cap * expected_requests(case) for case in remaining),
            "wall_seconds": actual_wall + remaining_requests * projected_wall_per_request,
            "zero_money_cost": True,
        },
    }
    projected = projection["projected_total"]
    if (
        projected["requests"] > SUITE_LIMITS["requests"]
        or projected["input_tokens"] > SUITE_LIMITS["input_tokens"]
        or projected["completion_tokens"] > SUITE_LIMITS["completion_tokens"]
        or projected["wall_seconds"] > SUITE_LIMITS["wall_seconds"]
    ):
        raise RuntimeError("actual/projected suite cost exceeds the frozen envelope")
    return projection


def dry_run_plan(case: SmokeCase) -> dict[str, Any]:
    request = request_for(case, episode_id=f"dry-{case.case_id}")
    return {
        "case": case.case_id,
        "network": "not-opened",
        "worker": "not-launched",
        "request_max_output_tokens": request.budget.max_output_tokens,
        "assigned_seed": request.seed,
        "tools": [tool.name for tool in request.tools],
        "fresh_worker_session_workspace": True,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P3 Qwen fail-closed acceptance harness")
    parser.add_argument("--credential-source-dir", type=Path, required=True)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--workspace-root", type=Path, required=True)
    parser.add_argument("--expected-head", required=True)
    parser.add_argument(
        "--package-lock",
        type=Path,
        default=_ROOT / "plugins/runtime-pi-sdk/ts-worker/package-lock.json",
    )
    add_deployment_arguments(parser)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    loaded_registry, deployment = resolve_deployment_arguments(args)
    evidence = outside_checkout(args.evidence_dir)
    args.workspace_root = outside_checkout(args.workspace_root)
    source = validate_credential_source(args.credential_source_dir, args.credential_id)
    provenance = preflight(
        args.worker.resolve(),
        evidence,
        args.workspace_root,
        args.expected_head,
        args.package_lock.resolve(),
        args.credential_id,
        args.endpoint,
        loaded_registry,
    )
    evidence.mkdir(parents=True, mode=0o700)
    args.workspace_root.mkdir(parents=True, mode=0o700)
    secret = ""
    reports: list[dict[str, Any]] = []
    passed = False
    failure: str | None = None
    try:
        write_json(evidence / "provenance.json", provenance)
        write_json(
            evidence / "profiles.json",
            {
                "hashes": profile_hashes(args.credential_id, endpoint=args.endpoint),
                "endpoint": args.endpoint,
                "deployment_id": deployment.deployment_id,
                "deployment_entry_sha256": deployment.entry_sha256,
                "resource_registry_sha256": loaded_registry.registry_sha256,
                "deployment": deployment.spec.model_dump(mode="json"),
                "suite_limits": SUITE_LIMITS,
                "case_caps": {case.case_id: case.output_cap for case in CASES},
            },
        )
        write_json(evidence / "case-order.json", [case.case_id for case in CASES])
        if args.dry_run:
            for case in CASES:
                case_dir = evidence / "cases" / case.case_id
                case_dir.mkdir(parents=True)
                write_json(case_dir / "dry-run-plan.json", dry_run_plan(case))
                reports.append({"case_id": case.case_id, "planned": True})
            passed = True
        else:
            secret = source.read_text(encoding="utf-8").rstrip("\n")
            _credential_forms(secret)
            write_json(
                evidence / "models-preflight.json",
                deployment_live_preflight(
                    args.credential_source_dir,
                    deployment,
                    credential_id=args.credential_id,
                ),
            )
            markers = {
                case.case_id: f"P3-{case.case_id}-{secrets.token_urlsafe(18)}"
                for case in CASES
                if case.case_id.startswith("marker-isolation")
            }
            projections: list[dict[str, Any]] = []
            for index, case in enumerate(CASES):
                report = run_case(
                    case,
                    args,
                    evidence,
                    secret,
                    markers.get(case.case_id, ""),
                    markers.get(
                        "marker-isolation-b"
                        if case.case_id == "marker-isolation-a"
                        else "marker-isolation-a",
                        "",
                    ),
                )
                reports.append(report)
                if not report["passed"]:
                    raise RuntimeError(f"case failed: {case.case_id}")
                projection = cost_projection(reports, CASES[index + 1 :])
                projections.append({"after_case": case.case_id, **projection})
                write_json(evidence / "cost-projections.json", projections)
            passed = True
    except Exception as exc:
        failure = f"{type(exc).__name__}:{str(exc)[:160]}"
    finally:
        # Failure artifacts are finalized too; scanner happens before sealing.
        write_json(
            evidence / "summary.json",
            {"dry_run": args.dry_run, "reports": reports, "passed": passed, "failure": failure},
        )
        try:
            if secret:
                scan_evidence(evidence, secret)
            write_json(
                evidence / "correlation-cleanup.json",
                {
                    "cases": len(reports),
                    "workspace_root_exists": args.workspace_root.exists(),
                    "credential_scan": "passed",
                },
            )
        except Exception as scan_exc:
            if failure is None:
                failure = f"scanner:{type(scan_exc).__name__}"
                write_json(
                    evidence / "summary.json",
                    {
                        "dry_run": args.dry_run,
                        "reports": reports,
                        "passed": False,
                        "failure": failure,
                    },
                )
        shutil.rmtree(args.workspace_root, ignore_errors=True)
        final = finalize_evidence(evidence)
    print(
        json.dumps(
            {"passed": passed and failure is None, "dry_run": args.dry_run, **final}, sort_keys=True
        )
    )
    return 0 if passed and failure is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
