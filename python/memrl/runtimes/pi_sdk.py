"""Fail-closed subprocess adapter for the pinned Pi SDK NDJSON worker."""

from __future__ import annotations

import json
import os
import shutil
import signal
import stat
import subprocess
import tempfile
import threading
from collections.abc import Iterator, Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import Field, field_validator

from memrl.contracts.runtime import (
    AgentRunRequest,
    CompactionEndPayload,
    CompactionStartPayload,
    ProviderRawRequestPayload,
    ProviderRawResponsePayload,
    RuntimeEvent,
    RuntimeEventKind,
    ToolGateway,
    ToolRequestPayload,
    UsagePayload,
)
from memrl.domain.base import DOMAIN_SCHEMA_VERSION, StrictModel
from memrl.domain.plugin import PluginManifest, PluginSource
from memrl.engine.errors import EpisodePaused, RuntimeBudgetExhaustedError
from memrl.runtimes.openai_profile import (
    CredentialBroker,
    CredentialBrokerError,
    OpenAiCompatibleProfile,
    PreparedCredential,
    RawOpenAiUsage,
    compaction_request_id_pattern,
    openai_sse_has_embedded_error,
    parse_openai_usage,
    request_id_pattern,
    validate_initial_message_assembly,
    validate_openai_request_body,
)
from memrl.runtimes.pi_resources import PiResourceError, verify_pi_resource_bundle

PROTOCOL_VERSION = 1

#: Environment names the Worker may inherit; everything else is dropped in
#: OpenAI-compatible profile mode so no API keys, tokens or user credential
#: locations leak into the provider process.
_WORKER_ENV_ALLOWLIST = frozenset(
    {
        "PATH",
        "HOME",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TMPDIR",
        "TEMP",
        "TMP",
        "TERM",
        "SHELL",
        "USER",
        "LOGNAME",
        "SYSTEMROOT",
        "COMSPEC",
        "PATHEXT",
    }
)

#: Markers that disqualify even allowlisted names (defense in depth).
_SECRET_ENV_MARKERS = ("KEY", "TOKEN", "SECRET", "CREDENTIAL", "PASSWORD", "PASSWD", "AUTH")


class PiSdkRuntimeError(RuntimeError):
    """Worker transport, protocol, or terminal-evidence violation."""


class PiSdkRuntimePaused(EpisodePaused):
    """Worker reached a requested PI safe point and persisted its Session."""


@dataclass
class _ProfileEventState:
    """Mutable fail-closed ordering state for one OpenAI-profile Episode."""

    turns_seen: int = 0
    compactions_seen: int = 0
    active_compaction: int | None = None


class PiResourceBundleConfig(StrictModel):
    """One pre-materialized, content-addressed Pi resource snapshot."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    profile_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_]*_v[1-9][0-9]*$")
    resource_ref: str = Field(pattern=r"^cannbot-skill://[A-Za-z0-9._/:-]+$")
    source_path: Path
    tree_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class PiWorkerEnvironmentConfig(StrictModel):
    """Explicit non-secret Worker environment additions for one host profile."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    proxy_url: str = Field(min_length=1)
    no_proxy: str = "127.0.0.1,localhost"
    node_preload_script: Path

    @field_validator("proxy_url")
    @classmethod
    def _proxy_is_credential_free_http(cls, value: str) -> str:
        parsed = urlsplit(value)
        if (
            parsed.scheme != "http"
            or parsed.hostname is None
            or parsed.port is None
            or parsed.username
            or parsed.password
            or parsed.path not in ("", "/")
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("Worker proxy must be credential-free http://host:port")
        return value

    @field_validator("node_preload_script")
    @classmethod
    def _preload_is_absolute(cls, value: Path) -> Path:
        if not value.is_absolute():
            raise ValueError("Worker node preload path must be absolute")
        return value


class PiSdkRuntimeConfig(StrictModel):
    """Local worker launch configuration (credentials are never fields here).

    ``openai_profile`` selects the generic OpenAI-compatible/vLLM profile
    (``pi_openai_compatible_profile/v1``). When it is absent the legacy Kimi
    construction is retained unchanged: the Worker authenticates from the
    isolated ``agent_dir/auth.json`` and no profile validation applies.
    """

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    worker_command: list[str] = Field(min_length=1)
    agent_dir: Path
    cwd: Path
    system_instruction: str | None = None
    shutdown_timeout_seconds: float = Field(default=10.0, gt=0)
    cleanup_agent_dir: bool = False
    # Operator-owned local marker. When it appears, the Worker stops only at a
    # durable Pi turn boundary and leaves the Episode OPEN for resume.
    pause_file: Path | None = None
    openai_profile: OpenAiCompatibleProfile | None = None
    resource_bundle: PiResourceBundleConfig | None = None
    worker_environment: PiWorkerEnvironmentConfig | None = None


def sanitized_worker_env(
    base: Mapping[str, str] | None = None,
    *,
    explicit: PiWorkerEnvironmentConfig | None = None,
) -> dict[str, str]:
    """Allowlisted Worker environment with every credential-like name removed.

    ``NODE_TLS_REJECT_UNAUTHORIZED`` is never forwarded: TLS weakening is not
    an accepted escape hatch.
    """
    source: Mapping[str, str] = os.environ if base is None else base
    env: dict[str, str] = {}
    for name, value in source.items():
        upper = name.upper()
        if upper not in _WORKER_ENV_ALLOWLIST:
            continue
        if upper == "NODE_TLS_REJECT_UNAUTHORIZED":
            continue
        if any(marker in upper for marker in _SECRET_ENV_MARKERS):
            continue
        env[name] = value
    if explicit is not None:
        preload = explicit.node_preload_script
        try:
            preload_stat = os.lstat(preload)
        except OSError as exc:
            raise PiSdkRuntimeError("configured Worker node preload is unavailable") from exc
        if stat.S_ISLNK(preload_stat.st_mode) or not stat.S_ISREG(preload_stat.st_mode):
            raise PiSdkRuntimeError("configured Worker node preload must be a regular file")
        proxy = explicit.proxy_url
        env.update(
            {
                "HTTP_PROXY": proxy,
                "HTTPS_PROXY": proxy,
                "http_proxy": proxy,
                "https_proxy": proxy,
                "NO_PROXY": explicit.no_proxy,
                "no_proxy": explicit.no_proxy,
                "NODE_USE_ENV_PROXY": "1",
                "NODE_OPTIONS": f"--import={preload}",
            }
        )
    return env


def _signal_worker_group(process: subprocess.Popen[str], *, kill: bool) -> None:
    """Signal the Worker's whole process group, falling back to the process."""
    signum = signal.SIGKILL if kill else signal.SIGTERM
    killpg = getattr(os, "killpg", None)
    if killpg is not None:
        try:
            killpg(process.pid, signum)
            return
        except (ProcessLookupError, PermissionError, OSError):
            pass
    if kill:
        process.kill()
    else:
        process.terminate()


def _strict_object(value: object, required: set[str], allowed: set[str]) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) - allowed or required - set(value):
        raise PiSdkRuntimeError("malformed worker message")
    return value


def _write_message(process: subprocess.Popen[str], message: dict[str, Any]) -> None:
    if process.stdin is None:
        raise PiSdkRuntimeError("worker stdin is unavailable")
    process.stdin.write(json.dumps(message, separators=(",", ":")) + "\n")
    process.stdin.flush()


def _logical_provider_attempt(key: tuple[str, int]) -> tuple[str, int] | None:
    """Return the logical turn prefix and validated attempt number.

    OpenAI-compatible request IDs encode the attempt twice, once in the ID and
    once in the typed payload. Legacy single-attempt providers may use an
    opaque ID without the suffix, but retries must use the explicit form so
    request-only recovery cannot accidentally join unrelated turns.
    """

    request_id, attempt = key
    marker = ":attempt:"
    prefix, separator, raw_attempt = request_id.rpartition(marker)
    if separator:
        if not prefix or raw_attempt != str(attempt):
            return None
        return prefix, attempt
    if attempt == 1 and request_id:
        return request_id, attempt
    return None


def _provider_capture_is_complete(
    request_attempts: set[tuple[str, int]],
    response_attempts: set[tuple[str, int]],
    response_statuses: Mapping[tuple[str, int], int | None],
    timeout_attempts: set[tuple[str, int]],
    abort_attempts: set[tuple[str, int]],
) -> bool:
    """Accept request-only evidence after a typed timeout/abort or later 2xx retry."""

    grouped_requests: dict[str, set[int]] = {}
    grouped_responses: dict[str, dict[int, int | None]] = {}
    grouped_timeouts: dict[str, set[int]] = {}
    grouped_aborts: dict[str, set[int]] = {}
    for key in request_attempts:
        logical = _logical_provider_attempt(key)
        if logical is None:
            return False
        prefix, attempt = logical
        grouped_requests.setdefault(prefix, set()).add(attempt)
    for key in response_attempts:
        logical = _logical_provider_attempt(key)
        if logical is None:
            return False
        prefix, attempt = logical
        grouped_responses.setdefault(prefix, {})[attempt] = response_statuses.get(key)

    if (response_attempts & timeout_attempts) or (response_attempts & abort_attempts):
        return False
    if timeout_attempts & abort_attempts:
        return False
    for key in timeout_attempts:
        logical = _logical_provider_attempt(key)
        if logical is None or key not in request_attempts:
            return False
        prefix, attempt = logical
        grouped_timeouts.setdefault(prefix, set()).add(attempt)
    for key in abort_attempts:
        logical = _logical_provider_attempt(key)
        if logical is None or key not in request_attempts:
            return False
        prefix, attempt = logical
        grouped_aborts.setdefault(prefix, set()).add(attempt)

    for prefix, attempts in grouped_requests.items():
        if attempts != set(range(1, max(attempts) + 1)):
            return False
        responses = grouped_responses.get(prefix, {})
        for missing_attempt in attempts - responses.keys():
            if missing_attempt in grouped_timeouts.get(prefix, set()):
                continue
            if missing_attempt in grouped_aborts.get(prefix, set()):
                continue
            if not any(
                later_attempt > missing_attempt and status is not None and 200 <= status < 300
                for later_attempt, status in responses.items()
            ):
                return False
    return set(grouped_responses) <= set(grouped_requests)


def create_isolated_kimi_auth(source_auth: Path, parent_dir: Path) -> Path:
    """Copy only ``kimi-coding`` into a 0700 run directory, never mutate source.

    The caller owns cleanup. This helper intentionally returns a path rather
    than the secret-bearing data, so callers need not retain credentials in
    memory longer than the file write.
    """
    source = json.loads(source_auth.read_text(encoding="utf-8"))
    if not isinstance(source, dict) or "kimi-coding" not in source:
        raise PiSdkRuntimeError("source auth.json has no kimi-coding credential")
    # ``make_isolated_agent_dir`` has already created its directory; direct
    # callers get a new one. Existing nonempty directories are rejected.
    if parent_dir.exists() and any(parent_dir.iterdir()):
        raise PiSdkRuntimeError("isolated agent directory must be empty")
    parent_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(parent_dir, 0o700)
    destination = parent_dir / "auth.json"
    # compact serialization makes secret scanning deterministic; no diagnostics
    # contain this value and this path must be deleted by the smoke finally block.
    destination.write_text(json.dumps({"kimi-coding": source["kimi-coding"]}), encoding="utf-8")
    os.chmod(destination, 0o600)
    return destination


def remove_isolated_agent_dir(agent_dir: Path) -> None:
    """Best-effort secure lifecycle cleanup for temporary isolated auth."""
    if agent_dir.exists():
        shutil.rmtree(agent_dir)


def make_isolated_agent_dir(source_auth: Path, *, prefix: str = "memrl-pi-") -> Path:
    """Create a fresh private agent directory holding only Kimi credentials."""
    directory = Path(tempfile.mkdtemp(prefix=prefix))
    # mkdtemp is private, but set explicit mode to make the contract inspectable.
    os.chmod(directory, 0o700)
    try:
        create_isolated_kimi_auth(source_auth, directory)
    except Exception:
        remove_isolated_agent_dir(directory)
        raise
    return directory


class PiSdkAgentRuntime:
    """One new Node worker/Pi session per ``run`` call; no session reuse."""

    component_id = "pi_sdk_agent_runtime_v1"

    def __init__(
        self,
        config: PiSdkRuntimeConfig,
        *,
        credential_broker: CredentialBroker | None = None,
    ) -> None:
        self._config = config
        self._credential_broker = credential_broker

    @property
    def manifest(self) -> PluginManifest:
        if self._config.openai_profile is not None:
            return PluginManifest(
                plugin_id="pi-sdk-openai-compatible-runtime",
                version="0.1.0",
                interface_version="1",
                source=PluginSource(distribution="memrl-framework", source_hash="in-tree"),
                config_schema="pi_openai_compatible_profile/v1",
                capabilities=[
                    "raw_transport_logging",
                    "tools",
                    "usage",
                    "fresh_session",
                    "openai_completions",
                    "seed_payload_hook",
                    "stable_request_identity",
                    "controlled_compaction",
                ],
                deterministic=False,
                replayable=False,
                required_artifact_schemas=[
                    "provider_request_bytes/v1",
                    "provider_response_bytes/v1",
                ],
            )
        return PluginManifest(
            plugin_id="pi-sdk-runtime",
            version="0.1.0",
            interface_version="1",
            source=PluginSource(distribution="memrl-framework", source_hash="in-tree"),
            config_schema="pi_sdk_runtime_config/v1",
            capabilities=["raw_transport_logging", "tools", "usage", "fresh_session"],
            deterministic=False,
            replayable=False,
            required_artifact_schemas=["provider_request_bytes/v1", "provider_response_bytes/v1"],
        )

    def run(self, request: AgentRunRequest, tool_gateway: ToolGateway) -> Iterator[RuntimeEvent]:
        """Synchronously bridge declared neutral tools and validate every wire frame."""
        config = self._config
        profile = config.openai_profile
        credential: PreparedCredential | None = None
        if profile is not None:
            # The v1 Worker accepts only system/user initial input; assistant
            # or tool history requires a tested Pi message-preload path.
            for message in request.messages:
                if message.role not in ("system", "user"):
                    raise PiSdkRuntimeError(
                        "config: openai-compatible profile rejects initial assistant/tool history"
                    )
            if profile.provider.auth_mode == "bearer":
                if self._credential_broker is None:
                    raise PiSdkRuntimeError(
                        "credential: bearer profile requires a credential broker"
                    )
                credential_id = profile.provider.credential_id
                if credential_id is None:  # profile validation guarantees this
                    raise PiSdkRuntimeError("credential: bearer profile is missing credential_id")
                try:
                    credential = self._credential_broker.prepare(credential_id)
                except CredentialBrokerError as exc:
                    raise PiSdkRuntimeError(f"credential: {exc}") from exc
        try:
            yield from self._run_worker(request, tool_gateway, credential)
        finally:
            # The run-scoped credential directory is always removed, even when
            # the adapter owns no agent directory.
            if credential is not None:
                credential.cleanup()

    def _run_worker(
        self,
        request: AgentRunRequest,
        tool_gateway: ToolGateway,
        credential: PreparedCredential | None,
    ) -> Iterator[RuntimeEvent]:
        config = self._config
        profile = config.openai_profile
        scrub = credential.scrub if credential is not None else (lambda text: text)
        session_cwd = Path(request.workspace_path) if request.workspace_path else config.cwd
        if session_cwd.is_symlink() or not session_cwd.is_dir():
            raise PiSdkRuntimeError(f"runtime workspace is not a real directory: {session_cwd}")
        session_cwd = session_cwd.resolve(strict=True)
        staged_bundle: Path | None = None
        if config.resource_bundle is not None:
            bundle = config.resource_bundle
            if bundle.resource_ref not in request.resource_refs:
                raise PiSdkRuntimeError("config: request is missing the configured resource_ref")
            try:
                source_manifest = verify_pi_resource_bundle(
                    bundle.source_path, expected_tree_sha256=bundle.tree_sha256
                )
                if (
                    source_manifest.profile_id != bundle.profile_id
                    or source_manifest.resource_ref != bundle.resource_ref
                ):
                    raise PiResourceError("resource manifest identity mismatch")
            except PiResourceError as exc:
                raise PiSdkRuntimeError(f"config: invalid Pi resource bundle: {exc}") from exc
            resource_parent = session_cwd / ".pi-resources"
            staged_bundle = resource_parent / bundle.profile_id
            if staged_bundle.exists():
                try:
                    staged_manifest = verify_pi_resource_bundle(
                        staged_bundle, expected_tree_sha256=bundle.tree_sha256
                    )
                    if (
                        staged_manifest.profile_id != bundle.profile_id
                        or staged_manifest.resource_ref != bundle.resource_ref
                    ):
                        raise PiResourceError("resource manifest identity mismatch")
                except PiResourceError as exc:
                    raise PiSdkRuntimeError(
                        f"config: existing staged Pi resource bundle is invalid: {exc}"
                    ) from exc
            else:
                resource_parent.mkdir(mode=0o755, parents=True, exist_ok=True)
                try:
                    shutil.copytree(bundle.source_path, staged_bundle, symlinks=False)
                    staged_manifest = verify_pi_resource_bundle(
                        staged_bundle, expected_tree_sha256=bundle.tree_sha256
                    )
                    if (
                        staged_manifest.profile_id != bundle.profile_id
                        or staged_manifest.resource_ref != bundle.resource_ref
                    ):
                        raise PiResourceError("resource manifest identity mismatch")
                except (OSError, PiResourceError) as exc:
                    if staged_bundle.exists():
                        shutil.rmtree(staged_bundle)
                    raise PiSdkRuntimeError(
                        f"config: failed to stage Pi resource bundle: {exc}"
                    ) from exc
        worker_request: dict[str, Any] = {
            **request.model_dump(mode="json"),
            "agent_dir": str(config.agent_dir),
            "cwd": str(session_cwd),
            "runtime_instruction": config.system_instruction,
            "resume_turn_offset": request.resume_turn_offset,
            **({"pause_file": str(config.pause_file)} if config.pause_file is not None else {}),
        }
        if config.resource_bundle is not None and staged_bundle is not None:
            worker_request["resource_bundle"] = {
                "profile_id": config.resource_bundle.profile_id,
                "resource_ref": config.resource_bundle.resource_ref,
                "root": str(staged_bundle),
                "tree_sha256": config.resource_bundle.tree_sha256,
            }
        if profile is not None:
            # The resolved profile is strictly non-secret; the credential file
            # path (not its content) and Python-owned identity inputs are the
            # only additions.
            worker_request["runtime_profile"] = profile.model_dump(mode="json")
            worker_request["identity"] = {
                "episode_id": request.episode_id,
                "request_id_prefix": f"{request.episode_id}:provider",
            }
            if credential is not None:
                worker_request["credential_file"] = str(credential.file)
        process = subprocess.Popen(
            config.worker_command,
            cwd=config.cwd,
            env=(
                sanitized_worker_env(explicit=config.worker_environment)
                if profile is not None
                else None
            ),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            start_new_session=True,
        )
        stderr_lines: list[str] = []

        def drain_stderr() -> None:
            if process.stderr is not None:
                stderr_lines.extend(process.stderr.readlines())

        stderr_thread = threading.Thread(target=drain_stderr, daemon=True)
        stderr_thread.start()
        started = False
        terminal = False
        pending_tools: set[str] = set()
        declared_tools = {tool.name for tool in request.tools}
        request_attempts: set[tuple[str, int]] = set()
        response_attempts: set[tuple[str, int]] = set()
        timeout_attempts: set[tuple[str, int]] = set()
        abort_attempts: set[tuple[str, int]] = set()
        response_statuses: dict[tuple[str, int], int | None] = {}
        request_calls: dict[tuple[str, int], tuple[str, int | None, str | None, str | None]] = {}
        response_calls: dict[str, tuple[str, int | None, str | None, str | None]] = {}
        usage_request_ids: set[str] = set()
        profile_state = _ProfileEventState(
            turns_seen=request.resume_turn_offset,
            compactions_seen=request.resume_compaction_offset,
        )
        raw_usages: dict[str, RawOpenAiUsage] = {}
        error_responses: set[str] = set()
        active_error: BaseException | None = None
        cancel_sent = False
        try:
            _write_message(
                process,
                {
                    "protocol_version": PROTOCOL_VERSION,
                    "type": "start_episode",
                    "episode_id": request.episode_id,
                    "request": worker_request,
                },
            )
            started = True
            if process.stdout is None:
                raise PiSdkRuntimeError("worker stdout is unavailable")
            for line in process.stdout:
                message = self._parse_line(line)
                if message["episode_id"] != request.episode_id:
                    raise PiSdkRuntimeError("worker episode identity mismatch")
                message_type = message["type"]
                if terminal:
                    raise PiSdkRuntimeError("message after terminal worker frame")
                if message_type == "runtime_event":
                    event_data = message["event"]
                    try:
                        if not isinstance(event_data, dict):
                            raise PiSdkRuntimeError("runtime event must be an object")
                        normalized_event = dict(event_data)
                        normalized_event["kind"] = RuntimeEventKind(
                            str(normalized_event.get("kind"))
                        )
                        event = RuntimeEvent.model_validate(normalized_event)
                        parsed = event.parse_payload()
                    except Exception as exc:
                        raise PiSdkRuntimeError("invalid runtime event from worker") from exc
                    if event.kind is RuntimeEventKind.PROVIDER_RAW_REQUEST:
                        key = (str(event.payload["request_id"]), int(event.payload["attempt"]))
                        if key in request_attempts:
                            raise PiSdkRuntimeError("duplicate provider request attempt")
                        request_attempts.add(key)
                        request_calls[key] = (
                            str(event.payload.get("call_kind", "agent")),
                            event.payload.get("call_index"),
                            event.payload.get("provider_session_id"),
                            event.payload.get("provider_session_kind"),
                        )
                    if event.kind is RuntimeEventKind.PROVIDER_RAW_RESPONSE:
                        key = (str(event.payload["request_id"]), int(event.payload["attempt"]))
                        if key not in request_attempts:
                            raise PiSdkRuntimeError("response without correlated request")
                        if key in timeout_attempts:
                            raise PiSdkRuntimeError("response after terminal provider timeout")
                        if key in abort_attempts:
                            raise PiSdkRuntimeError("response after terminal provider abort")
                        if key in response_attempts:
                            raise PiSdkRuntimeError("duplicate terminal provider response")
                        if event.payload["final"] is not True:
                            raise PiSdkRuntimeError("worker must emit terminal raw response bytes")
                        response_attempts.add(key)
                        response_statuses[key] = event.payload.get("status")
                        response_call = (
                            str(event.payload.get("call_kind", "agent")),
                            event.payload.get("call_index"),
                            event.payload.get("provider_session_id"),
                            event.payload.get("provider_session_kind"),
                        )
                        if response_call != request_calls[key]:
                            raise PiSdkRuntimeError(
                                "protocol: response call classification disagrees with request"
                            )
                        response_calls[key[0]] = response_call
                    if event.kind is RuntimeEventKind.PROVIDER_TIMEOUT:
                        key = (str(event.payload["request_id"]), int(event.payload["attempt"]))
                        if key not in request_attempts:
                            raise PiSdkRuntimeError("timeout without correlated request")
                        if key in response_attempts:
                            raise PiSdkRuntimeError("timeout after completed provider response")
                        if key in abort_attempts:
                            raise PiSdkRuntimeError("timeout after terminal provider abort")
                        if key in timeout_attempts:
                            raise PiSdkRuntimeError("duplicate terminal provider timeout")
                        timeout_attempts.add(key)
                    if event.kind is RuntimeEventKind.PROVIDER_ABORT:
                        key = (str(event.payload["request_id"]), int(event.payload["attempt"]))
                        if key not in request_attempts:
                            raise PiSdkRuntimeError("abort without correlated request")
                        if key in response_attempts:
                            raise PiSdkRuntimeError("abort after completed provider response")
                        if key in timeout_attempts:
                            raise PiSdkRuntimeError("abort after terminal provider timeout")
                        if key in abort_attempts:
                            raise PiSdkRuntimeError("duplicate terminal provider abort")
                        abort_attempts.add(key)
                    if event.kind is RuntimeEventKind.USAGE:
                        request_id = str(event.payload["request_id"])
                        if not any(key[0] == request_id for key in response_attempts):
                            raise PiSdkRuntimeError("usage without completed correlated response")
                        if request_id in usage_request_ids:
                            raise PiSdkRuntimeError("duplicate provider usage event")
                        usage_call = (
                            str(event.payload.get("call_kind", "agent")),
                            event.payload.get("call_index"),
                            event.payload.get("provider_session_id"),
                            event.payload.get("provider_session_kind"),
                        )
                        if usage_call != response_calls.get(request_id):
                            raise PiSdkRuntimeError(
                                "protocol: usage call classification disagrees with response"
                            )
                        usage_request_ids.add(request_id)
                    if profile is not None:
                        self._validate_profile_event(
                            event,
                            parsed,
                            request=request,
                            profile=profile,
                            runtime_instruction=config.system_instruction,
                            state=profile_state,
                            raw_usages=raw_usages,
                            error_responses=error_responses,
                        )
                    yield event
                elif message_type == "tool_request":
                    call_id = str(message["call_id"])
                    tool_name = str(message["tool_name"])
                    arguments = message["arguments"]
                    if call_id in pending_tools or tool_name not in declared_tools:
                        raise PiSdkRuntimeError("duplicate or undeclared tool request")
                    if not isinstance(arguments, dict):
                        raise PiSdkRuntimeError("tool arguments must be an object")
                    pending_tools.add(call_id)
                    tool_event = RuntimeEvent(
                        kind=RuntimeEventKind.TOOL_REQUEST,
                        payload=ToolRequestPayload(
                            call_id=call_id, tool_name=tool_name, arguments=arguments
                        ).model_dump(mode="json"),
                    )
                    yield tool_event
                    output = tool_gateway.call(tool_name, arguments, call_id=call_id)
                    pending_tools.remove(call_id)
                    yield RuntimeEvent(
                        kind=RuntimeEventKind.TOOL_RESULT,
                        payload={"call_id": call_id, "output_text": output},
                    )
                    _write_message(
                        process,
                        {
                            "protocol_version": PROTOCOL_VERSION,
                            "type": "tool_result",
                            "episode_id": request.episode_id,
                            "call_id": call_id,
                            "output_text": output,
                        },
                    )
                elif message_type == "end_episode":
                    if pending_tools:
                        raise PiSdkRuntimeError("terminal message with pending tool calls")
                    if not _provider_capture_is_complete(
                        request_attempts,
                        response_attempts,
                        response_statuses,
                        timeout_attempts,
                        abort_attempts,
                    ):
                        raise PiSdkRuntimeError(
                            "terminal message with incomplete provider response capture"
                        )
                    response_ids = {key[0] for key in response_attempts}
                    if response_ids != usage_request_ids:
                        raise PiSdkRuntimeError("terminal message with missing provider usage")
                    if profile_state.active_compaction is not None:
                        raise PiSdkRuntimeError("terminal message during active compaction")
                    result = message["result"]
                    if (
                        not isinstance(result, dict)
                        or result.get("episode_id") != request.episode_id
                    ):
                        raise PiSdkRuntimeError("invalid terminal result identity")
                    terminal = True
                    finished = RuntimeEvent(
                        kind=RuntimeEventKind.FINISHED, payload={"result": result}
                    )
                    finished.parse_payload()
                    yield finished
                else:  # worker_error is intentionally terminal and fail-closed.
                    terminal = True
                    if message["stage"] == "paused":
                        raise PiSdkRuntimePaused(scrub(f"worker paused: {message['message']}"))
                    if message["stage"] == "budget":
                        raise RuntimeBudgetExhaustedError(
                            scrub(f"worker budget: {message['message']}")
                        )
                    raise PiSdkRuntimeError(
                        scrub(f"worker {message['stage']}: {message['message']}")
                    )
            return_code = process.wait(timeout=config.shutdown_timeout_seconds)
            if return_code != 0:
                raise PiSdkRuntimeError(f"worker exited nonzero: {return_code}")
            if not terminal:
                raise PiSdkRuntimeError("worker exited without terminal message")
        except BaseException as exc:
            active_error = exc
            if started and process.poll() is None:
                # A crashing worker can close stdin before cancellation; the
                # original protocol failure remains the useful error.
                with suppress(PiSdkRuntimeError, OSError):
                    _write_message(
                        process,
                        {
                            "protocol_version": PROTOCOL_VERSION,
                            "type": "cancel",
                            "episode_id": request.episode_id,
                        },
                    )
                    cancel_sent = True
            if isinstance(exc, PiSdkRuntimeError):
                # Secret-safe error path: scrub every encoded form of the run
                # credential before the failure can reach logs or events.
                raise PiSdkRuntimeError(scrub(str(exc))) from None
            raise
        finally:
            if process.poll() is None and cancel_sent:
                # Give a cooperative worker a short bounded window to flush
                # capture/error evidence after the cancel frame.
                with suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=min(config.shutdown_timeout_seconds, 0.5))
            if process.poll() is None:
                _signal_worker_group(process, kill=False)
                try:
                    process.wait(timeout=config.shutdown_timeout_seconds)
                except subprocess.TimeoutExpired:
                    _signal_worker_group(process, kill=True)
                    process.wait()
            stderr_thread.join(timeout=config.shutdown_timeout_seconds)
            # Explicit close avoids ResourceWarnings on fail-closed protocol paths.
            for stream in (process.stdin, process.stdout, process.stderr):
                if stream is not None and not stream.closed:
                    with suppress(OSError):
                        stream.close()
            if config.cleanup_agent_dir:
                try:
                    remove_isolated_agent_dir(config.agent_dir)
                except OSError as cleanup_error:
                    if active_error is None:
                        raise PiSdkRuntimeError(
                            f"failed to remove isolated agent directory: {cleanup_error}"
                        ) from cleanup_error
            if process.returncode not in (0, None) and not terminal and active_error is None:
                diagnostic = scrub("".join(stderr_lines).strip())
                if diagnostic:
                    # Diagnostics stay in the raised exception, never stdout/events.
                    raise PiSdkRuntimeError(
                        f"worker exited {process.returncode}: {diagnostic[:500]}"
                    )

    @staticmethod
    def _validate_profile_event(
        event: RuntimeEvent,
        parsed: StrictModel,
        *,
        request: AgentRunRequest,
        profile: OpenAiCompatibleProfile,
        runtime_instruction: str | None,
        state: _ProfileEventState,
        raw_usages: dict[str, RawOpenAiUsage],
        error_responses: set[str],
    ) -> None:
        """OpenAI-profile checks: stable identity, budgets, raw-body and usage.

        The Engine budget ledger stays canonical; these checks are the
        Runtime's fail-closed ordering and identity backstop.
        """
        if event.kind is RuntimeEventKind.TURN_START:
            turn_index = int(event.payload["turn_index"])
            if state.active_compaction is not None:
                raise PiSdkRuntimeError("protocol: Agent turn started during compaction")
            if turn_index != state.turns_seen + 1:
                raise PiSdkRuntimeError("protocol: turn_start indexes must be sequential from 1")
            if (
                request.budget.max_agent_turns is not None
                and turn_index > request.budget.max_agent_turns
            ):
                raise PiSdkRuntimeError("budget: worker exceeded max_agent_turns")
            state.turns_seen = turn_index
            return
        if event.kind is RuntimeEventKind.COMPACTION_START:
            if not isinstance(parsed, CompactionStartPayload):
                raise PiSdkRuntimeError("protocol: malformed compaction_start payload")
            if profile.session.compaction != "auto":
                raise PiSdkRuntimeError("protocol: compaction started while disabled")
            if state.active_compaction is not None:
                raise PiSdkRuntimeError("protocol: nested compaction is forbidden")
            if parsed.compaction_index != state.compactions_seen + 1:
                raise PiSdkRuntimeError("protocol: compaction indexes must be sequential from 1")
            max_compactions = profile.session.max_compactions_per_episode
            if max_compactions is not None and parsed.compaction_index > max_compactions:
                raise PiSdkRuntimeError("budget: worker exceeded max_compactions_per_episode")
            if state.turns_seen < 1:
                raise PiSdkRuntimeError("protocol: compaction started before an Agent turn")
            state.compactions_seen = parsed.compaction_index
            state.active_compaction = parsed.compaction_index
            return
        if event.kind is RuntimeEventKind.COMPACTION_END:
            if not isinstance(parsed, CompactionEndPayload):
                raise PiSdkRuntimeError("protocol: malformed compaction_end payload")
            if state.active_compaction != parsed.compaction_index:
                raise PiSdkRuntimeError("protocol: compaction_end does not match compaction_start")
            state.active_compaction = None
            return
        if event.kind is RuntimeEventKind.PROVIDER_RAW_REQUEST:
            if not isinstance(parsed, ProviderRawRequestPayload):
                raise PiSdkRuntimeError("protocol: malformed provider raw request payload")
            if "call_kind" not in event.payload or "call_index" not in event.payload:
                raise PiSdkRuntimeError(
                    "protocol: OpenAI raw request is missing call classification"
                )
            pattern = (
                request_id_pattern(request.episode_id)
                if parsed.call_kind == "agent"
                else compaction_request_id_pattern(request.episode_id)
            )
            match = pattern.match(parsed.request_id)
            if match is None:
                raise PiSdkRuntimeError(
                    "protocol: provider request id outside the stable identity "
                    "namespace for its call kind"
                )
            if int(match.group("attempt")) != parsed.attempt:
                raise PiSdkRuntimeError(
                    "protocol: provider request attempt disagrees with request id"
                )
            if parsed.call_kind == "agent":
                call_index = int(match.group("turn"))
                if call_index != state.turns_seen or parsed.call_index != call_index:
                    raise PiSdkRuntimeError(
                        "protocol: provider request without a matching turn_start"
                    )
                if state.active_compaction is not None:
                    raise PiSdkRuntimeError(
                        "protocol: Agent provider request occurred during compaction"
                    )
            else:
                call_index = int(match.group("compaction"))
                if call_index != state.active_compaction or parsed.call_index != call_index:
                    raise PiSdkRuntimeError(
                        "protocol: provider request without matching compaction_start"
                    )
            try:
                body_messages = validate_openai_request_body(
                    parsed.body_bytes(),
                    profile=profile,
                    seed=request.seed,
                    max_output_tokens=request.budget.max_output_tokens,
                    call_kind=parsed.call_kind,
                )
                if (
                    parsed.call_kind == "agent"
                    and call_index == 1
                    and parsed.attempt == 1
                    and request.resume_turn_offset == 0
                ):
                    validate_initial_message_assembly(
                        body_messages,
                        request=request,
                        runtime_instruction=runtime_instruction,
                    )
            except ValueError as exc:
                raise PiSdkRuntimeError(f"provider_schema: {exc}") from exc
        if event.kind is RuntimeEventKind.PROVIDER_RAW_RESPONSE:
            if not isinstance(parsed, ProviderRawResponsePayload):
                raise PiSdkRuntimeError("protocol: malformed provider raw response payload")
            status = parsed.status
            if status is not None and 200 <= status < 300:
                if openai_sse_has_embedded_error(parsed.body_bytes()):
                    # Worker semantics: an upstream failure inside a 200 SSE
                    # entity is a failed attempt with explicit zero usage,
                    # even when the relay kept a stale segment usage chunk.
                    error_responses.add(parsed.request_id)
                else:
                    try:
                        usage = parse_openai_usage(parsed.body_bytes())
                    except ValueError as exc:
                        raise PiSdkRuntimeError(
                            f"usage_missing: malformed usage in successful response: {exc}"
                        ) from exc
                    if usage is None:
                        # Worker semantics: a 2xx SSE stream that ended without
                        # its requested usage chunk (DeepInfra via OpenRouter
                        # drops it intermittently on long streams) is a failed
                        # attempt, exactly like an embedded error chunk. The
                        # worker rejects the attempt for a bounded in-place
                        # retry and reports explicit zero usage; ingesting the
                        # raw response must not kill the Episode before that
                        # retry can happen. Fail-closed is preserved by the
                        # acceptance invariant: a logical turn that never
                        # produces one complete billed 2xx response still
                        # invalidates the Episode. Only usage PRESENT but
                        # malformed (the ValueError path above) stays fatal.
                        error_responses.add(parsed.request_id)
                    else:
                        raw_usages[parsed.request_id] = usage
            else:
                error_responses.add(parsed.request_id)
        if event.kind is RuntimeEventKind.USAGE:
            if not isinstance(parsed, UsagePayload):
                raise PiSdkRuntimeError("protocol: malformed usage payload")
            if parsed.request_id in raw_usages:
                # Conservative Engine billing: charge exactly the raw OpenAI
                # prompt/completion totals (cache tokens stay inside input).
                raw = raw_usages[parsed.request_id]
                reported = (parsed.input_tokens, parsed.output_tokens)
                if reported != (raw.prompt_tokens, raw.completion_tokens):
                    reconciliation = parsed.reconciliation
                    if reconciliation is None:
                        raise PiSdkRuntimeError(
                            "usage_mismatch: reported usage disagrees with raw "
                            f"provider usage: reported={reported[0]}/{reported[1]} "
                            f"raw={raw.prompt_tokens}/{raw.completion_tokens}"
                        )
                    # A relay cache reset can make its declared totals
                    # inconsistent with the delivered content; the worker
                    # charges the counted totals and preserves the provider's
                    # numbers for audit. The unmarked path above stays fatal
                    # so the marker cannot launder arbitrary numbers.
                    declared = reconciliation.provider_reported
                    if (declared.input_tokens, declared.output_tokens) != (
                        raw.prompt_tokens,
                        raw.completion_tokens,
                    ):
                        raise PiSdkRuntimeError(
                            "usage_mismatch: reconciliation marker disagrees "
                            "with raw provider usage"
                        )
            elif parsed.request_id in error_responses and (
                parsed.input_tokens != 0 or parsed.output_tokens != 0
            ):
                raise PiSdkRuntimeError(
                    "usage_mismatch: failed provider response must report zero usage"
                )
        return

    @staticmethod
    def _parse_line(line: str) -> dict[str, Any]:
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise PiSdkRuntimeError("worker emitted malformed JSON on stdout") from exc
        if not isinstance(raw, dict) or raw.get("protocol_version") != PROTOCOL_VERSION:
            raise PiSdkRuntimeError("worker emitted unsupported protocol version")
        message_type = raw.get("type")
        if message_type == "runtime_event":
            return _strict_object(
                raw,
                {"protocol_version", "type", "episode_id", "event"},
                {"protocol_version", "type", "episode_id", "event"},
            )
        if message_type == "tool_request":
            return _strict_object(
                raw,
                {"protocol_version", "type", "episode_id", "call_id", "tool_name", "arguments"},
                {"protocol_version", "type", "episode_id", "call_id", "tool_name", "arguments"},
            )
        if message_type == "end_episode":
            return _strict_object(
                raw,
                {"protocol_version", "type", "episode_id", "result"},
                {"protocol_version", "type", "episode_id", "result"},
            )
        if message_type == "worker_error":
            return _strict_object(
                raw,
                {"protocol_version", "type", "episode_id", "stage", "message"},
                {"protocol_version", "type", "episode_id", "stage", "message"},
            )
        raise PiSdkRuntimeError("unknown worker message type")


def isolated_permissions(agent_dir: Path) -> tuple[int, int]:
    """Small testable permission probe; returns directory and auth modes."""
    return stat.S_IMODE(agent_dir.stat().st_mode), stat.S_IMODE(
        (agent_dir / "auth.json").stat().st_mode
    )
