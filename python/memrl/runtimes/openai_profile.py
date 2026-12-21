"""Strict non-secret OpenAI-compatible runtime profile and credential broker.

Implements the Python side of the accepted generic OpenAI-compatible/vLLM
Runtime design (``context/notes/2026-07-31-openai-compatible-vllm-runtime-design.md``):

- ``OpenAiCompatibleProfile`` (``pi_openai_compatible_profile/v1``) is a
  strict, frozen, fully explicit deployment profile. It carries provider,
  model, compatibility, cost, context/output limits, seed and thinking
  capabilities. It is non-secret by construction: no API key, credential
  value, or Authorization/Cookie material can appear in any field, and
  unknown fields are rejected.
- ``CredentialBroker`` resolves the non-secret ``credential_id`` lookup name
  to a run-scoped ``0700`` directory holding one ``0600`` credential file.
  The secret never enters the resolved profile, runtime events, or artifacts.
- Fail-closed verifiers used by the Python runtime adapter: stable request
  identity, raw request body conformance (model/seed/output limit/thinking),
  initial system/user/Memory assembly, and raw OpenAI SSE Usage extraction
  for conservative Engine billing.
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote, urlsplit

from pydantic import Field, field_validator, model_validator

from memrl.contracts.runtime import AgentRunRequest
from memrl.domain.base import DOMAIN_SCHEMA_VERSION, StrictModel

#: Lookup names (profile ids, credential ids) must be safe, non-secret tokens.
_SAFE_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")

#: Credential-like substrings that disqualify a header name from
#: ``allowed_nonsecret_headers`` (case-insensitive). This is deliberately
#: broader than a fixed denylist: any name suggesting auth, cookie, token,
#: key, secret, session or security material is rejected, while explicitly
#: non-secret scenario/user-agent style names stay allowed. The TypeScript
#: Worker parser enforces the exact same marker list.
_CREDENTIAL_LIKE_HEADER_MARKERS = (
    "auth",
    "cookie",
    "token",
    "key",
    "secret",
    "session",
    "security",
)

#: RFC 9110 token characters; anything else is not a valid header name.
_HEADER_NAME_PATTERN = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")

#: Request-body extension keys are lower-snake JSON object names (for example
#: OpenRouter ``provider``/``usage`` routing fields). The TypeScript Worker
#: parser enforces the exact same pattern and marker list.
_EXTENSION_KEY_PATTERN = re.compile(r"[a-z][a-z0-9_]{0,63}")

#: Loopback hosts allowed to use plaintext HTTP with a bearer credential
#: (the accepted deployment tunnels vLLM to a loopback SSH forward).
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


def _safe_name(value: str) -> str:
    if not _SAFE_NAME_PATTERN.fullmatch(value):
        raise ValueError("name must be a safe non-secret lookup token")
    return value


class CredentialBrokerError(RuntimeError):
    """Credential lookup, hygiene, or lifecycle failure (never secret-bearing)."""


class OpenAiProviderProfile(StrictModel):
    """Provider identity and auth mode. Secrets are never fields here."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    id: str = Field(min_length=1)
    api: Literal["openai-completions"] = "openai-completions"
    base_url: str = Field(min_length=1)
    auth_mode: Literal["bearer", "none"] = "bearer"
    credential_id: str | None = None
    auth_header: bool = True
    allowed_nonsecret_headers: dict[str, str] = Field(default_factory=dict)
    #: Non-secret extension fields merged into every chat-completion request
    #: body (for example OpenRouter provider routing and usage accounting).
    #: The Worker fails closed when a key collides with a Pi-owned payload
    #: field; ``None`` keeps historical payloads byte-identical.
    request_body_extension: dict[str, Any] | None = None

    _id_valid = field_validator("id")(_safe_name)

    @field_validator("credential_id")
    @classmethod
    def _credential_id_valid(cls, value: str | None) -> str | None:
        return None if value is None else _safe_name(value)

    @field_validator("base_url")
    @classmethod
    def _base_url_valid(cls, value: str) -> str:
        parts = urlsplit(value)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError("base_url must be an absolute http(s) URL")
        if parts.username or parts.password:
            raise ValueError("base_url must not embed credentials")
        if parts.query or parts.fragment:
            raise ValueError("base_url must not carry query or fragment components")
        return value

    @field_validator("allowed_nonsecret_headers")
    @classmethod
    def _headers_valid(cls, value: dict[str, str]) -> dict[str, str]:
        for name in value:
            if not _HEADER_NAME_PATTERN.fullmatch(name):
                raise ValueError(f"header name {name!r} is not a valid HTTP token")
            lowered = name.lower()
            if any(marker in lowered for marker in _CREDENTIAL_LIKE_HEADER_MARKERS):
                raise ValueError(f"header {name!r} may carry credentials and is forbidden")
        return value

    @field_validator("request_body_extension")
    @classmethod
    def _extension_keys_valid(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is None:
            return None
        for name in value:
            if not _EXTENSION_KEY_PATTERN.fullmatch(name):
                raise ValueError(f"request body extension key {name!r} is not a safe name")
            lowered = name.lower()
            if any(marker in lowered for marker in _CREDENTIAL_LIKE_HEADER_MARKERS):
                raise ValueError(f"extension key {name!r} may carry credentials and is forbidden")
        return value

    @model_validator(mode="after")
    def _auth_consistent(self) -> OpenAiProviderProfile:
        if self.auth_mode == "bearer":
            if self.credential_id is None:
                raise ValueError("bearer auth requires a non-secret credential_id")
            parts = urlsplit(self.base_url)
            if parts.scheme == "http" and (parts.hostname or "").lower() not in _LOOPBACK_HOSTS:
                raise ValueError(
                    "bearer credentials over plaintext HTTP are only allowed on loopback"
                )
        elif self.credential_id is not None:
            raise ValueError("credential_id is only meaningful with bearer auth")
        if self.auth_mode == "bearer" and not self.auth_header:
            raise ValueError("bearer auth requires auth_header")
        if self.auth_mode == "none" and self.auth_header:
            raise ValueError("none auth requires auth_header=false")
        return self


class OpenAiModelCompat(StrictModel):
    """Explicit Pi/provider compatibility metadata; every field is required."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    supports_developer_role: bool
    supports_reasoning_effort: bool
    supports_usage_in_streaming: bool
    max_tokens_field: Literal["max_tokens", "max_completion_tokens"]
    thinking_format: Literal["openai", "qwen-chat-template", "qwen", "deepseek"]
    requires_reasoning_content_on_assistant_messages: bool
    supports_strict_mode: bool


class OpenAiModelCost(StrictModel):
    """Per-million-token cost; zero-valued for project-operated local vLLM."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    input: float = Field(default=0.0, ge=0)
    output: float = Field(default=0.0, ge=0)
    cache_read: float = Field(default=0.0, ge=0)
    cache_write: float = Field(default=0.0, ge=0)


class OpenAiModelProfile(StrictModel):
    """Pinned model identity, limits, cost and compatibility."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    id: str = Field(min_length=1)
    input: list[Literal["text"]] = Field(default=["text"], min_length=1)
    context_window: int = Field(gt=0)
    max_tokens: int = Field(gt=0)
    reasoning: bool
    thinking_level: Literal["minimal", "low", "medium", "high", "xhigh", "max"] = "high"
    compat: OpenAiModelCompat
    cost: OpenAiModelCost = Field(default_factory=OpenAiModelCost)

    @model_validator(mode="after")
    def _limits_consistent(self) -> OpenAiModelProfile:
        if self.max_tokens > self.context_window:
            raise ValueError("max_tokens must not exceed the context window")
        return self


class OpenAiTransportProfile(StrictModel):
    """Raw transport capture requirements and byte limits."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    raw_transport_logging: Literal["required"] = "required"
    capture_semantics: Literal["decoded_entity"] = "decoded_entity"
    request_timeout_seconds: float = Field(default=1800.0, gt=0)
    # One bounded transport retry budget per logical provider request. Both the
    # Pi Worker and direct ModelRuntime keep the same turn; neither restarts the
    # Episode.
    max_retries: int = Field(default=10, ge=0, le=10)
    max_request_bytes: int = Field(default=16777216, gt=0)
    max_response_bytes: int = Field(default=67108864, gt=0)
    redirect_policy: Literal["same-origin-only", "none"] = "same-origin-only"


class OpenAiSessionProfile(StrictModel):
    """Session isolation and explicit Pi context-compaction policy.

    ``disabled`` preserves an explicitly frozen historical one-trajectory
    behavior. ``auto`` is the default for new profiles and permits Pi's
    threshold/overflow compaction with an explicit context reserve and
    recent-history target. ``None`` records an audited but uncapped number of
    compactions for score-first runs; finite historical values retain their
    exact behavior.
    """

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    fresh_session: Literal["required"] = "required"
    compaction: Literal["disabled", "auto"] = "auto"
    compaction_reserve_tokens: int = Field(default=49152, gt=0)
    compaction_keep_recent_tokens: int = Field(default=20000, gt=0)
    max_compactions_per_episode: int | None = Field(default=2, gt=0, le=8)
    # Explicit so frozen historical profiles may retain disabled behavior while
    # new profiles opt into the bounded Session-level recovery path.
    pi_auto_retry: Literal["disabled", "enabled"] = "enabled"
    builtins: Literal["disabled"] = "disabled"
    extensions: Literal["disabled"] = "disabled"


# A profile knows the deployment's maximum, but the actual per-request output
# cap is resolved only after the episode budget and current context are known.
# This floor prevents an auto-compacting profile with no useful response room
# while still allowing providers such as DeepSeek to advertise a much larger
# maximum than a particular experiment's 16K/32K request cap.
_MIN_AUTO_COMPACTION_RESERVE_TOKENS = 4096


class OpenAiGenerationProfile(StrictModel):
    """Generation controls, including the seed payload hook and thinking."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    temperature: float = Field(default=0.0, ge=0, le=2)
    seed_mode: Literal["payload-hook", "unsupported"] = "payload-hook"
    thinking_enabled: bool = True
    # deepseek-format providers whose thinking intensity is addressable as a
    # level (bigmodel GLM: {"type":"enabled","level":low|high|max}). Emitted
    # only when declared so historical level-less wires stay byte-identical;
    # meaningless for qwen/openai thinking formats.
    thinking_level: Literal["low", "high", "max"] | None = Field(default=None)


class OpenAiCompatibleProfile(StrictModel):
    """Strict non-secret OpenAI-compatible deployment profile.

    ``extra="forbid"`` (inherited from ``StrictModel``) makes any secret
    field such as ``api_key``, ``token`` or ``authorization`` a hard
    validation error at every nesting level.
    """

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    profile_id: str = Field(min_length=1)
    provider: OpenAiProviderProfile
    model: OpenAiModelProfile
    transport: OpenAiTransportProfile = Field(default_factory=OpenAiTransportProfile)
    session: OpenAiSessionProfile = Field(default_factory=OpenAiSessionProfile)
    generation: OpenAiGenerationProfile = Field(default_factory=OpenAiGenerationProfile)

    _profile_id_valid = field_validator("profile_id")(_safe_name)

    @model_validator(mode="after")
    def _generation_consistent(self) -> OpenAiCompatibleProfile:
        if self.generation.thinking_enabled and not self.model.reasoning:
            raise ValueError("thinking_enabled requires a reasoning-capable model profile")
        if self.generation.thinking_level is not None:
            if not self.generation.thinking_enabled:
                raise ValueError("generation.thinking_level requires thinking_enabled")
            if str(self.model.compat.thinking_format) != "deepseek":
                raise ValueError(
                    "generation.thinking_level is only defined for deepseek-format providers"
                )
        if self.session.compaction == "auto":
            reserve = self.session.compaction_reserve_tokens
            keep_recent = self.session.compaction_keep_recent_tokens
            minimum_reserve = min(self.model.max_tokens, _MIN_AUTO_COMPACTION_RESERVE_TOKENS)
            if reserve < minimum_reserve:
                raise ValueError(
                    "auto compaction reserve must leave at least 4096 useful output tokens"
                )
            if reserve >= self.model.context_window:
                raise ValueError("auto compaction reserve must be smaller than the context window")
            if keep_recent >= self.model.context_window - reserve:
                raise ValueError(
                    "auto compaction keep_recent must fit below the compaction threshold"
                )
        return self


class PreparedCredential:
    """Run-scoped credential materialization owned by ``CredentialBroker``.

    The secret is held only in memory for redaction of error paths; it is
    never serialized into profiles, events or artifacts. ``cleanup`` removes
    the whole run directory and is idempotent.
    """

    def __init__(self, credential_id: str, directory: Path, secret: str) -> None:
        self.credential_id = credential_id
        self.directory = directory
        self.file = directory / "credential"
        self._secret = secret

    def scrub(self, text: str) -> str:
        """Replace every encoded form of the secret in ``text`` with a marker."""
        marker = f"[redacted-credential:{self.credential_id}]"
        forms = {
            self._secret,
            base64.b64encode(self._secret.encode("utf-8")).decode("ascii"),
            quote(self._secret, safe=""),
        }
        for form in forms:
            if form:
                text = text.replace(form, marker)
        return text

    def cleanup(self) -> None:
        """Best-effort removal of the run-scoped credential directory."""
        if self.directory.exists():
            shutil.rmtree(self.directory)


class CredentialBroker:
    """Provider-scoped lookup from non-secret ``credential_id`` to secret file.

    ``secrets_dir`` holds one file per credential id (outside the repository,
    e.g. root-only ``0600`` deployment configuration). ``prepare`` copies the
    selected secret into a fresh run-scoped ``0700`` directory as one ``0600``
    file so the Worker can read it without inheriting any user credential
    locations.
    """

    def __init__(self, secrets_dir: Path) -> None:
        self._secrets_dir = Path(secrets_dir)

    @property
    def secrets_dir(self) -> Path:
        return self._secrets_dir

    def prepare(self, credential_id: str) -> PreparedCredential:
        """Materialize one run-scoped credential file for ``credential_id``."""
        try:
            _safe_name(credential_id)
        except ValueError as exc:
            raise CredentialBrokerError(f"unsafe credential_id: {credential_id!r}") from exc
        source = self._secrets_dir / credential_id
        if source.is_symlink() or not source.is_file():
            raise CredentialBrokerError(f"unknown credential_id: {credential_id!r}")
        secret = source.read_text(encoding="utf-8")
        if secret.endswith("\n"):
            secret = secret[:-1]
        if not secret or "\n" in secret or "\r" in secret:
            raise CredentialBrokerError(f"credential {credential_id!r} is empty or multi-line")
        directory = Path(tempfile.mkdtemp(prefix="memrl-cred-"))
        os.chmod(directory, 0o700)
        try:
            credential = PreparedCredential(credential_id, directory, secret)
            credential.file.write_text(secret, encoding="utf-8")
            os.chmod(credential.file, 0o600)
        except Exception:
            shutil.rmtree(directory, ignore_errors=True)
            raise
        return credential


def request_id_pattern(episode_id: str) -> re.Pattern[str]:
    """Stable Python-owned request identity: ``<episode>:provider:<turn>:attempt:<n>``."""
    return re.compile(
        rf"^{re.escape(episode_id)}:provider:(?P<turn>[1-9][0-9]*):attempt:(?P<attempt>[1-9][0-9]*)$"
    )


def compaction_request_id_pattern(episode_id: str) -> re.Pattern[str]:
    """Stable compaction identity, separate from Agent turn numbering.

    One logical compaction may span several summarization streams (Pi
    split-turn prefix summaries, in-call retries); ``stream`` numbers them
    deterministically within the compaction so every wire request id stays
    unique while ``compaction`` remains the logical budget/audit unit.
    """
    return re.compile(
        rf"^{re.escape(episode_id)}:provider:compaction:"
        rf"(?P<compaction>[1-9][0-9]*):stream:(?P<stream>[1-9][0-9]*)"
        rf":attempt:(?P<attempt>[1-9][0-9]*)$"
    )


class RawOpenAiUsage(StrictModel):
    """Usage parsed from raw provider bytes; the conservative billing basis."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)


def parse_openai_usage(body: bytes) -> RawOpenAiUsage | None:
    """Extract prompt/completion usage from raw OpenAI response bytes.

    Handles SSE streams (CRLF or LF, ``data:`` lines, ``[DONE]``, final usage
    chunk) and non-streamed JSON bodies. Returns ``None`` when no usage is
    present; raises ``ValueError`` when usage is present but malformed, so a
    successful generation can never silently lose its usage evidence.
    """
    text = body.decode("utf-8")
    usage: Any = None
    saw_data = False
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("data:"):
            continue
        saw_data = True
        data = stripped[len("data:") :].strip()
        if data == "[DONE]":
            continue
        chunk = json.loads(data)
        if isinstance(chunk, dict) and chunk.get("usage") is not None:
            usage = chunk["usage"]
    if not saw_data:
        document = json.loads(text)
        if isinstance(document, dict) and document.get("usage") is not None:
            usage = document["usage"]
    if usage is None:
        return None
    if not isinstance(usage, dict):
        raise ValueError("usage must be an object")

    def field_int(name: str) -> int:
        value = usage.get(name)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"usage {name} must be a non-negative integer")
        return value

    return RawOpenAiUsage(
        prompt_tokens=field_int("prompt_tokens"), completion_tokens=field_int("completion_tokens")
    )


def openai_sse_has_embedded_error(body: bytes) -> bool:
    """Mirror the worker's ``hasOpenAiSseError``: an upstream failure chunk
    inside a completed HTTP 200 SSE entity.

    OpenAI-compatible relays that switch upstream mid-stream can finish the
    HTTP layer with 200 while the SSE body carries an ``error`` object from
    the aborted segment (possibly beside a partial-segment usage chunk). The
    worker classifies such attempts as failed and reports explicit zero
    usage; the Engine must route them the same way instead of charging the
    stale segment usage.

    Also covers non-SSE error entities: a gateway answering HTTP 200 with a
    plain JSON ``{"error": ...}`` document (observed on OpenRouter during
    upstream provider overload) carries no SSE records at all and would
    otherwise be misread as a usage-less successful response.
    """
    text = body.decode("utf-8", "replace")
    stripped_text = text.strip()
    if stripped_text.startswith("{"):
        try:
            document = json.loads(stripped_text)
        except json.JSONDecodeError:
            document = None
        if isinstance(document, dict) and isinstance(document.get("error"), dict):
            return True
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("data:"):
            continue
        data = stripped[len("data:") :].strip()
        if not data or data == "[DONE]":
            continue
        try:
            chunk = json.loads(data)
        except json.JSONDecodeError:
            continue
        if isinstance(chunk, dict) and isinstance(chunk.get("error"), dict):
            return True
    return False


def validate_openai_request_body(
    body: bytes,
    *,
    profile: OpenAiCompatibleProfile,
    seed: int,
    max_output_tokens: int | None,
    call_kind: Literal["agent", "compaction"] = "agent",
) -> list[dict[str, Any]]:
    """Fail-closed check of the exact outgoing request against the pinned profile.

    Returns the request message list for assembly checks. Raises
    ``ValueError`` (mapped to a ``provider_schema`` stage failure by the
    caller) on any deviation: wrong model, missing/wrong seed, wrong output
    token limit, wrong thinking control, or malformed messages.
    """
    document = json.loads(body.decode("utf-8"))
    if not isinstance(document, dict):
        raise ValueError("request body must be a JSON object")
    if document.get("model") != profile.model.id:
        raise ValueError("request model does not match the pinned profile model")
    if profile.generation.seed_mode == "payload-hook":
        request_seed = document.get("seed")
        if not isinstance(request_seed, int) or isinstance(request_seed, bool):
            raise ValueError("request is missing the integer seed payload hook")
        if request_seed != seed:
            raise ValueError("request seed does not match the AgentRunRequest seed")
    token_field = profile.model.compat.max_tokens_field
    request_tokens = document.get(token_field)
    if call_kind == "agent":
        configured_tokens = profile.model.max_tokens
        if max_output_tokens is not None:
            configured_tokens = min(max_output_tokens, profile.model.max_tokens)
        if (
            not isinstance(request_tokens, int)
            or isinstance(request_tokens, bool)
            or request_tokens <= 0
            or request_tokens > configured_tokens
        ):
            raise ValueError(
                f"request {token_field} must be a positive dynamic cap no greater than "
                "min(budget.max_output_tokens, model.max_tokens)"
            )
    elif (
        not isinstance(request_tokens, int)
        or isinstance(request_tokens, bool)
        or request_tokens <= 0
        or request_tokens
        > min(
            profile.model.max_tokens,
            profile.session.compaction_reserve_tokens,
        )
    ):
        raise ValueError(f"compaction request {token_field} must fit model and compaction reserve")
    if profile.model.compat.thinking_format == "qwen-chat-template":
        kwargs = document.get("chat_template_kwargs")
        if not isinstance(kwargs, dict) or not isinstance(kwargs.get("enable_thinking"), bool):
            raise ValueError("request is missing boolean chat_template_kwargs.enable_thinking")
        if kwargs["enable_thinking"] is not profile.generation.thinking_enabled:
            raise ValueError("request enable_thinking does not match generation.thinking_enabled")
    elif profile.model.compat.thinking_format == "deepseek":
        thinking = document.get("thinking")
        expected = "enabled" if profile.generation.thinking_enabled else "disabled"
        if not isinstance(thinking, dict) or thinking.get("type") != expected:
            raise ValueError("request thinking.type does not match generation.thinking_enabled")
        expected_level = (
            profile.generation.thinking_level if profile.generation.thinking_enabled else None
        )
        if thinking.get("level") != expected_level:
            raise ValueError("request thinking.level does not match generation.thinking_level")
    elif profile.model.compat.thinking_format == "openai":
        effort = document.get("reasoning_effort")
        if profile.generation.thinking_enabled:
            if effort != profile.model.thinking_level:
                raise ValueError("request reasoning_effort does not match model.thinking_level")
        elif effort is not None:
            raise ValueError("thinking-off request must omit reasoning_effort")
    messages = document.get("messages")
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        raise ValueError("request messages must be a list of objects")
    return messages


def validate_initial_message_assembly(
    body_messages: list[dict[str, Any]],
    *,
    request: AgentRunRequest,
    runtime_instruction: str | None,
) -> None:
    """Verify the first-turn request preserves roles, order, and Memory text.

    The Worker must merge the Runtime instruction, system messages and the
    explicitly delimited ``memory_context.injected_text`` into the system
    prompt, preserve user message order, and must not inject initial
    assistant/tool history (rejected earlier by the adapter).
    """

    def text_content(content: object) -> str:
        # Pi/OpenAI may serialize text either as the legacy string form or as
        # Chat Completions content parts. The latter is still text-only and
        # must be validated structurally; accepting arbitrary parts would
        # weaken the initial-context audit.
        if isinstance(content, str):
            return content
        if isinstance(content, list) and content:
            parts: list[str] = []
            for part in content:
                if (
                    not isinstance(part, dict)
                    or set(part) != {"type", "text"}
                    or part.get("type") != "text"
                    or not isinstance(part.get("text"), str)
                ):
                    raise ValueError("first-turn request content parts must be text-only")
                parts.append(part["text"])
            return "".join(parts)
        raise ValueError("first-turn request message content must be text")

    allowed_roles = {"system", "user"}
    system_texts: list[str] = []
    user_texts: list[str] = []
    for message in body_messages:
        role = message.get("role")
        if role not in allowed_roles:
            raise ValueError(f"first-turn request contains forbidden role {role!r}")
        content = text_content(message.get("content"))
        if role == "system":
            system_texts.append(content)
        else:
            user_texts.append(content)
    joined_system = "\n".join(system_texts)
    if runtime_instruction and runtime_instruction not in joined_system:
        raise ValueError("runtime instruction missing from the assembled system prompt")
    for request_message in request.messages:
        if request_message.role == "system" and request_message.content not in joined_system:
            raise ValueError("system message missing from the assembled system prompt")
    if (
        request.memory_context is not None
        and request.memory_context.injected_text
        and request.memory_context.injected_text not in joined_system
    ):
        raise ValueError("injected memory text missing from the assembled system prompt")
    expected_users = [m.content for m in request.messages if m.role == "user"]
    # The isolated Worker deliberately delimits user turns before handing the
    # prompt to Pi. Pi then serializes those delimited strings as OpenAI text
    # parts. Accept either the direct form used by protocol fixtures or this
    # exact versioned wrapper—never arbitrary extra user text.
    wrapped_users = [
        f'<user_turn index="{index}">\n{content}\n</user_turn>'
        for index, content in enumerate(expected_users, start=1)
    ]
    if user_texts not in (expected_users, wrapped_users):
        raise ValueError("user messages are not preserved in order")
