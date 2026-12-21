"""Offline contracts for the P3 real-Qwen acceptance harness."""

from __future__ import annotations

import base64
import importlib.util
import json
import os
import stat
import sys
from pathlib import Path

import pytest

from memrl.contracts.runtime import RuntimeEvent, RuntimeEventKind


@pytest.fixture(scope="module")
def smoke():  # type: ignore[no-untyped-def]
    path = Path(__file__).parents[1] / "plugins/runtime-pi-sdk/scripts/real_qwen_smoke.py"
    spec = importlib.util.spec_from_file_location("real_qwen_smoke_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _source(tmp_path: Path) -> tuple[Path, Path]:
    directory = tmp_path / "credentials"
    directory.mkdir(mode=0o700)
    source = directory / "qwen-vllm.key"
    source.write_text("not-a-real-token", encoding="utf-8")
    os.chmod(source, 0o600)
    return directory, source


def _event(kind: RuntimeEventKind, payload: dict[str, object]) -> RuntimeEvent:
    return RuntimeEvent(kind=kind, payload={"schema_version": 1, **payload})


def _wire_events(smoke: object, *, cap: int = 64, seed: int = 0) -> list[RuntimeEvent]:
    body = {
        "model": smoke.MODEL,
        "seed": seed,
        "max_tokens": cap,
        "chat_template_kwargs": {"enable_thinking": False},
        "temperature": 0,
    }
    request = base64.b64encode(json.dumps(body).encode()).decode()
    response = (
        b'data: {"choices":[{"delta":{"content":"OFF"}}]}\n\n'
        b'data: {"usage":{"prompt_tokens":1,"completion_tokens":2}}\n\n'
        b"data: [DONE]\n"
    )
    response64 = base64.b64encode(response).decode()
    request_id = "case:provider:1:attempt:1"
    return [
        _event(RuntimeEventKind.TURN_START, {"turn_index": 1}),
        _event(
            RuntimeEventKind.PROVIDER_RAW_REQUEST,
            {"request_id": request_id, "attempt": 1, "body_base64": request},
        ),
        _event(
            RuntimeEventKind.PROVIDER_RAW_RESPONSE,
            {
                "request_id": request_id,
                "attempt": 1,
                "body_base64": response64,
                "status": 200,
                "final": True,
            },
        ),
        _event(
            RuntimeEventKind.USAGE,
            {"request_id": request_id, "input_tokens": 1, "output_tokens": 2},
        ),
        _event(
            RuntimeEventKind.FINISHED,
            {
                "result": {
                    "schema_version": 1,
                    "episode_id": "case",
                    "final_text": "OFF",
                    "num_turns": 1,
                    "finish_reason": "stop",
                }
            },
        ),
    ]


def test_dry_run_is_offline_and_seals_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, smoke: object
) -> None:
    source_dir, source = _source(tmp_path)
    worker = tmp_path / "worker.mjs"
    worker.write_text("not launched", encoding="utf-8")
    evidence, workspace = tmp_path / "evidence", tmp_path / "workspace"
    monkeypatch.setattr(smoke, "validate_credential_source", lambda _directory, _id: source)
    monkeypatch.setattr(smoke, "preflight", lambda *_args: {"git_head": "a" * 40})
    assert (
        smoke.main(
            [
                "--credential-source-dir",
                str(source_dir),
                "--worker",
                str(worker),
                "--evidence-dir",
                str(evidence),
                "--workspace-root",
                str(workspace),
                "--expected-head",
                "a" * 40,
                "--dry-run",
            ]
        )
        == 0
    )
    summary = json.loads((evidence / "summary.json").read_text())
    assert summary["dry_run"] and len(summary["reports"]) == len(smoke.CASES)
    assert not workspace.exists() and (evidence / "SHA256SUMS").is_file()
    assert stat.S_IMODE((evidence / "summary.json").stat().st_mode) == 0o400


def test_models_validation_and_no_network_injected_opener(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, smoke: object
) -> None:
    payload = json.dumps({"data": [{"id": smoke.MODEL}]}).encode()
    smoke.validate_models_response(200, payload)
    with pytest.raises(ValueError, match="exactly"):
        smoke.validate_models_response(
            200, json.dumps({"data": [{"id": smoke.MODEL}, {"id": "other"}]}).encode()
        )
    prepared = type(
        "Prepared", (), {"file": tmp_path / "credential", "cleanup": lambda self: None}
    )()
    prepared.file.write_text("secret")
    monkeypatch.setattr(smoke.CredentialBroker, "prepare", lambda *_args: prepared)
    result = smoke.models_preflight(
        tmp_path,
        "qwen",
        opener=lambda token: (
            (401, b'{"error":"unauthorized"}') if token is None else (200, payload)
        ),
    )
    # The module-default endpoint is a self-hosted loopback deployment, so
    # no anonymous probe is sent (see test_models_preflight_loopback...).
    assert result["status"] == 200 and result["unauthenticated_status"] is None
    assert "secret" not in json.dumps(result)


def test_models_preflight_uses_explicit_https_connect_proxy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, smoke: object
) -> None:
    payload = json.dumps({"data": [{"id": smoke.MODEL}]}).encode()
    prepared = type(
        "Prepared", (), {"file": tmp_path / "credential", "cleanup": lambda self: None}
    )()
    prepared.file.write_text("secret")
    monkeypatch.setattr(smoke.CredentialBroker, "prepare", lambda *_args: prepared)
    connections: list[object] = []

    class Reply:
        def __init__(self, status: int, body: bytes) -> None:
            self.status = status
            self._body = body

        def read(self) -> bytes:
            return self._body

    class Connection:
        def __init__(self, host: str, port: int, *, timeout: int) -> None:
            self.host = host
            self.port = port
            self.timeout = timeout
            self.tunnel: tuple[str, int] | None = None
            self.authenticated = False
            connections.append(self)

        def set_tunnel(self, host: str, port: int) -> None:
            self.tunnel = (host, port)

        def request(self, _method: str, _path: str, *, headers: dict[str, str]) -> None:
            self.authenticated = "Authorization" in headers

        def getresponse(self) -> Reply:
            return Reply(200, payload) if self.authenticated else Reply(401, b"unauthorized")

        def close(self) -> None:
            return None

    monkeypatch.setattr(smoke.http.client, "HTTPSConnection", Connection)
    result = smoke.models_preflight(
        tmp_path,
        "qwen",
        endpoint="https://provider.example/v1",
        registered_deployment_id="fixture_v1",
        proxy_url="http://proxy.example:80",
    )
    assert result["network_route"] == "https_connect_proxy"
    assert [(connection.host, connection.port) for connection in connections] == [
        ("proxy.example", 80),
        ("proxy.example", 80),
    ]
    assert all(connection.tunnel == ("provider.example", 443) for connection in connections)


def test_registered_deployment_live_preflight_is_the_only_live_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, smoke: object
) -> None:
    _, deployment = smoke.resolve_registered_deployment(smoke.DEFAULT_DEPLOYMENT_ID)
    prepared = type(
        "Prepared", (), {"file": tmp_path / "credential", "cleanup": lambda self: None}
    )()
    prepared.file.write_text("secret")
    monkeypatch.setattr(smoke.CredentialBroker, "prepare", lambda *_args: prepared)
    payload = json.dumps(
        {
            "data": [
                {
                    "id": deployment.spec.model_id,
                    "max_model_len": deployment.spec.context_length,
                }
            ]
        }
    ).encode()

    result = smoke.deployment_live_preflight(
        tmp_path,
        deployment,
        credential_id="qwen",
        health_opener=lambda: (200, b"ok"),
        models_opener=lambda token: (
            (401, b'{"error":"unauthorized"}') if token is None else (200, payload)
        ),
    )
    assert result["deployment_id"] == smoke.DEFAULT_DEPLOYMENT_ID
    assert result["health"]["status"] == 200
    assert result["models"]["status"] == 200
    assert len(result["deployment_entry_sha256"]) == 64
    assert len(result["resource_registry_sha256"]) == 64
    assert "secret" not in json.dumps(result)

    mismatched_context = json.dumps(
        {
            "data": [
                {
                    "id": deployment.spec.model_id,
                    "max_model_len": deployment.spec.context_length - 1,
                }
            ]
        }
    ).encode()
    with pytest.raises(ValueError, match="max_model_len differs"):
        smoke.deployment_live_preflight(
            tmp_path,
            deployment,
            credential_id="qwen",
            health_opener=lambda: (200, b"ok"),
            models_opener=lambda token: (
                (401, b'{"error":"unauthorized"}') if token is None else (200, mismatched_context)
            ),
        )

    with pytest.raises(ValueError, match="health"):
        smoke.deployment_live_preflight(
            tmp_path,
            deployment,
            credential_id="qwen",
            health_opener=lambda: (503, b"down"),
            models_opener=lambda _token: (200, payload),
        )
    with pytest.raises(ValueError, match="exactly"):
        smoke.deployment_live_preflight(
            tmp_path,
            deployment,
            credential_id="qwen",
            health_opener=lambda: (200, b"ok"),
            models_opener=lambda token: (
                (401, b'{"error":"unauthorized"}')
                if token is None
                else (200, b'{"data":[{"id":"wrong-model"}]}')
            ),
        )


def test_deployment_resolution_sets_endpoint_and_credential_lookup(smoke: object) -> None:
    args = type(
        "Args",
        (),
        {
            "deployment_id": "qwen38_tp4_a_v1",
            "max_tokens": None,
        },
    )()
    _, deployment = smoke.resolve_deployment_arguments(args)
    assert args.endpoint == deployment.spec.endpoint
    assert args.credential_id == deployment.spec.credential_id
    assert args.deployment is deployment
    assert args.max_tokens == 16_384

    deepseek_args = type(
        "Args",
        (),
        {"deployment_id": "deepseek_v4_flash_v1", "max_tokens": None},
    )()
    _, deepseek = smoke.resolve_deployment_arguments(deepseek_args)
    assert deepseek_args.max_tokens == deepseek.spec.default_max_tokens == 16_384

    explicit_args = type(
        "Args",
        (),
        {"deployment_id": "deepseek_v4_flash_v1", "max_tokens": 32_000},
    )()
    smoke.resolve_deployment_arguments(explicit_args)
    assert explicit_args.max_tokens == 32_000


def test_pinned_deployment_endpoints_profiles_and_preflight_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, smoke: object
) -> None:
    loaded = smoke.load_resource_registry(smoke.DEFAULT_RESOURCE_REGISTRY)
    assert {
        deployment_id: spec.endpoint for deployment_id, spec in loaded.registry.deployments.items()
    } == smoke.DEPLOYMENT_ENDPOINTS
    assert smoke.validate_endpoint(smoke.ENDPOINT) == "qwen36_tp8_legacy_v1"
    with pytest.raises(ValueError, match="registered deployment"):
        smoke.validate_endpoint("http://127.0.0.1:19040/v1")

    legacy = smoke.canonical_profile("qwen", thinking=True)
    assert legacy.profile_id == "p3-real-qwen36-27b-on"
    assert legacy.provider.id == "p3-local-qwen-vllm"
    for deployment_id in ("qwen38_tp4_a_v1", "qwen38_tp4_b_v1"):
        endpoint = smoke.DEPLOYMENT_ENDPOINTS[deployment_id]
        profile = smoke.canonical_profile("qwen", thinking=True, endpoint=endpoint)
        assert profile.profile_id == f"p3-real-qwen36-27b-on-{deployment_id}"
        assert profile.provider.id == f"p3-local-qwen-vllm-{deployment_id}"
        assert profile.provider.base_url == endpoint

    payload = json.dumps({"data": [{"id": smoke.MODEL}]}).encode()
    prepared = type(
        "Prepared", (), {"file": tmp_path / "credential", "cleanup": lambda self: None}
    )()
    prepared.file.write_text("secret")
    monkeypatch.setattr(smoke.CredentialBroker, "prepare", lambda *_args: prepared)
    result = smoke.models_preflight(
        tmp_path,
        "qwen",
        endpoint=smoke.DEPLOYMENT_ENDPOINTS["qwen38_tp4_a_v1"],
        opener=lambda token: (
            (401, b'{"error":"unauthorized"}') if token is None else (200, payload)
        ),
    )
    assert result["deployment_id"] == "qwen38_tp4_a_v1"
    assert result["endpoint"] == smoke.DEPLOYMENT_ENDPOINTS["qwen38_tp4_a_v1"]


def test_deepseek_flash_profile_and_external_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, smoke: object
) -> None:
    loaded, deployment = smoke.resolve_registered_deployment("deepseek_v4_flash_v1")
    profile = smoke.canonical_profile(
        "deepseek-api.key",
        thinking=True,
        endpoint=deployment.spec.endpoint,
    )
    assert profile.profile_id == "p3-deepseek-v4-flash-on"
    assert profile.provider.id == "deepseek-api"
    assert profile.model.id == "deepseek-v4-flash"
    assert profile.model.context_window == 1_048_576
    assert not profile.model.compat.supports_developer_role
    assert profile.model.compat.thinking_format == "deepseek"
    assert profile.model.compat.requires_reasoning_content_on_assistant_messages
    assert profile.generation.seed_mode == "unsupported"
    assert profile.transport.redirect_policy == "same-origin-only"

    prepared = type(
        "Prepared", (), {"file": tmp_path / "credential", "cleanup": lambda self: None}
    )()
    prepared.file.write_text("secret")
    monkeypatch.setattr(smoke.CredentialBroker, "prepare", lambda *_args: prepared)
    observed_tokens: list[str | None] = []

    def models(token: str | None) -> tuple[int, bytes]:
        observed_tokens.append(token)
        return 200, json.dumps(
            {"data": [{"id": "deepseek-v4-flash"}, {"id": "deepseek-v4-pro"}]}
        ).encode()

    result = smoke.deployment_live_preflight(
        tmp_path,
        deployment,
        credential_id="deepseek-api.key",
        health_opener=lambda: (_ for _ in ()).throw(AssertionError("health must be skipped")),
        models_opener=models,
    )
    assert result["health"] is None
    assert result["models"]["status"] == 200
    assert observed_tokens == ["secret"]
    assert result["resource_registry_sha256"] == loaded.registry_sha256


def test_case_envelopes_seeds_and_single_declared_tool(smoke: object) -> None:
    assert sum(case.output_cap for case in smoke.CASES) <= smoke.SUITE_LIMITS["completion_tokens"]
    assert smoke.canonical_profile("qwen", thinking=True).model.max_tokens >= max(
        case.output_cap for case in smoke.CASES
    )
    seed_case = next(case for case in smoke.CASES if case.case_id == "seed-wire")
    assert seed_case.seed == 170731
    for case in smoke.CASES:
        request = smoke.request_for(case, episode_id="case")
        assert request.budget.max_output_tokens == case.output_cap
        assert request.seed == case.seed
        assert len(request.tools) == (1 if case.tool_name else 0)
    schema_case = next(case for case in smoke.CASES if case.tool_name == "echo_schema")
    assert schema_case.schema["additionalProperties"] is False
    assert schema_case.schema["required"] == ["value"]
    tools = smoke.SmokeTools("")
    assert tools.schema_marker.startswith("SCHEMA-") and len(tools.schema_marker) > 32
    assert tools.error_marker.startswith("RECOVERABLE_TOOL_ERROR-")
    assert tools.schema_marker not in schema_case.prompt


def test_sse_thinking_parser_separates_structured_fields(smoke: object) -> None:
    def response(parts: list[dict[str, str]]) -> RuntimeEvent:
        lines = "\n".join("data: " + json.dumps({"choices": [{"delta": part}]}) for part in parts)
        return _event(
            RuntimeEventKind.PROVIDER_RAW_RESPONSE,
            {
                "request_id": "x",
                "attempt": 1,
                "body_base64": base64.b64encode(lines.encode()).decode(),
                "status": 200,
                "final": True,
            },
        )

    content, reasoning = smoke.response_parts(
        [response([{"reasoning": "reason"}, {"content": "answer"}])]
    )
    assert (content, reasoning) == ("answer", "reason")
    content, reasoning = smoke.response_parts(
        [response([{"reasoning_content": "same", "reasoning": "same"}])]
    )
    assert (content, reasoning) == ("", "same")
    with pytest.raises(ValueError, match="no decoded SSE"):
        smoke.sse_chunks('{"choices": []}')


def test_correlation_wire_caps_raw_usage_and_engine_ledger(tmp_path: Path, smoke: object) -> None:
    case = smoke.CASES[0]
    request = smoke.request_for(case, episode_id="case")
    events = _wire_events(smoke)
    assert (
        smoke.verify_correlation(events, smoke.canonical_profile("qwen", thinking=False), request)
        == []
    )
    ledger = smoke.consume_engine_ledger(events, request.budget, tmp_path / "ledger.json")
    assert ledger["engine_evidence"] is True
    assert ledger["totals"]["input_tokens"] == 1.0
    retry = events[1].model_copy(update={"payload": {**events[1].payload, "attempt": 2}})
    assert "retry observed; only attempt 1 is accepted" in smoke.verify_correlation(
        [events[0], retry, *events[2:]], smoke.canonical_profile("qwen", thinking=False), request
    )


def test_preflight_requires_full_head_fresh_external_roots_and_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, smoke: object
) -> None:
    worker = tmp_path / "worker"
    worker.write_text("x")
    lock = tmp_path / "package-lock.json"
    lock.write_text(
        json.dumps(
            {
                "packages": {
                    "node_modules/pi-ai": {"version": "1"},
                    "node_modules/pi-coding-agent": {"version": "1"},
                }
            }
        )
    )
    monkeypatch.setattr(smoke, "_ROOT", tmp_path / "checkout")
    smoke._ROOT.mkdir()
    monkeypatch.setattr(
        smoke.subprocess,
        "run",
        lambda *args, **kwargs: type(
            "R", (), {"stdout": "a" * 40 if "rev-parse" in args[0] else ""}
        )(),
    )
    lock.write_text(
        json.dumps(
            {
                "packages": {
                    "node_modules/pi-ai": {"version": "0.83.0"},
                    "node_modules/pi-coding-agent": {"version": "0.83.0"},
                    "node_modules/pi-coding-agent/node_modules/pi-ai": {"version": "0.83.0"},
                }
            }
        )
    )
    proof = smoke.preflight(
        worker, tmp_path / "evidence", tmp_path / "workspace", "a" * 40, lock, "qwen"
    )
    assert set(proof["pi_versions"].values()) == {"0.83.0"}
    assert len(proof["pi_versions"]) == 3
    assert proof["profile_hashes"] == smoke.profile_hashes("qwen")
    with pytest.raises(ValueError, match="40-character"):
        smoke.preflight(worker, tmp_path / "e2", tmp_path / "w2", "short", lock, "qwen")


def test_failure_diagnostic_redacts_secret_and_private_paths(tmp_path: Path, smoke: object) -> None:
    secret = "diagnostic-secret"
    private = tmp_path / "private"
    detail = smoke.safe_diagnostic(
        RuntimeError(f"failed at {private} with {secret}"), secret, [private]
    )
    assert secret not in detail and str(private) not in detail
    assert "[redacted]" in detail and "[redacted-path-1]" in detail


def test_marker_and_credential_scanners_cover_bilateral_and_urlsafe(
    tmp_path: Path, smoke: object
) -> None:
    case = tmp_path / "case"
    case.mkdir()
    (case / "event.json").write_text("other-marker")
    assert smoke.marker_scan(case, "other-marker")
    secret = "token-with-nonaligned-bytes"
    encoded = base64.urlsafe_b64encode(secret.encode()).decode()
    (tmp_path / "encoded.txt").write_text(encoded)
    with pytest.raises(ValueError, match="credential scanner"):
        smoke.scan_evidence(tmp_path, secret)


def test_cost_projection_uses_request_cardinality_and_frozen_envelope(smoke: object) -> None:
    reports = [
        {
            "case_id": "thinking-off",
            "timing_seconds": 2.0,
            "usage": {"requests": 1, "input_tokens": 100, "output_tokens": 4},
        },
        {
            "case_id": "seed-wire",
            "timing_seconds": 2.0,
            "usage": {"requests": 1, "input_tokens": 100, "output_tokens": 4},
        },
    ]
    projection = smoke.cost_projection(reports, tuple(smoke.CASES[2:]))
    assert projection["actual"]["requests"] == 2
    assert projection["projected_total"]["requests"] == 14
    assert (
        projection["projected_total"]["completion_tokens"]
        <= smoke.SUITE_LIMITS["completion_tokens"]
    )
    tool_case = next(case for case in smoke.CASES if case.tool_name is not None)
    assert smoke.expected_requests(tool_case) == 2


def test_timeout_requires_real_request_only_evidence(smoke: object) -> None:
    timeout_error = type("PiSdkRuntimeError", (Exception,), {})(
        "worker provider_transport: Request timed out."
    )
    events = _wire_events(smoke)
    raw_request_only = [events[0], events[1]]
    assert smoke.classify_timeout_evidence(raw_request_only, timeout_error) is None
    assert "exactly one provider_raw_request" in smoke.classify_timeout_evidence(
        [events[0]], timeout_error
    )
    assert "fabricated response" in smoke.classify_timeout_evidence(
        [events[0], events[1], events[2]], timeout_error
    )


def test_expected_timeout_and_cancel_are_non_success_paths(smoke: object) -> None:
    timeout = next(case for case in smoke.CASES if case.case_id == "timeout")
    cancel = next(case for case in smoke.CASES if case.case_id == "explicit-cancel")
    assert (
        timeout.disruptive and cancel.disruptive and timeout.output_cap == cancel.output_cap == 512
    )
    assert timeout.case_id == smoke.CASES[-2].case_id and cancel.case_id == smoke.CASES[-1].case_id


def test_models_preflight_loopback_endpoint_bypasses_explicit_proxy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, smoke: object
) -> None:
    """A self-hosted http:// loopback deployment must not be proxy-gated.

    Host profiles with explicit proxy routing used to reject http
    endpoints outright; loopback model servers (127.0.0.1:18000) must
    connect directly, mirroring the worker no_proxy contract.
    """
    payload = json.dumps({"data": [{"id": "GLM-5.3-W4A8"}]}).encode()
    prepared = type(
        "Prepared", (), {"file": tmp_path / "credential", "cleanup": lambda self: None}
    )()
    prepared.file.write_text("secret")
    monkeypatch.setattr(smoke.CredentialBroker, "prepare", lambda *_args: prepared)
    result = smoke.models_preflight(
        tmp_path,
        "qwen",
        endpoint="http://127.0.0.1:18000/v1",
        expected_model="GLM-5.3-W4A8",
        registered_deployment_id="glm_53_w4a8_gpu_v1",
        proxy_url="http://proxy.example:80",
        opener=lambda token: (
            (401, b'{"error":"unauthorized"}') if token is None else (200, payload)
        ),
    )
    assert result["status"] == 200
    # Loopback: no anonymous probe, direct connection, no proxy.
    assert result["unauthenticated_status"] is None
    assert result["network_route"] == "direct"


def test_models_preflight_loopback_allows_unauthenticated_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, smoke: object
) -> None:
    """Self-hosted loopback vLLM (api_key=EMPTY convention) serves /models
    without rejecting anonymous requests; the guard must not fire there."""
    payload = json.dumps({"data": [{"id": "GLM-5.3-W4A8"}]}).encode()
    prepared = type(
        "Prepared", (), {"file": tmp_path / "credential", "cleanup": lambda self: None}
    )()
    prepared.file.write_text("EMPTY")
    monkeypatch.setattr(smoke.CredentialBroker, "prepare", lambda *_args: prepared)
    calls: list[str | None] = []

    def opener(token: str | None) -> tuple[int, bytes]:
        calls.append(token)
        return 200, payload

    result = smoke.models_preflight(
        tmp_path,
        "qwen",
        endpoint="http://127.0.0.1:18000/v1",
        expected_model="GLM-5.3-W4A8",
        registered_deployment_id="glm_53_w4a8_gpu_v1",
        opener=opener,
    )
    # No anonymous probe is sent for loopback; only the authenticated call.
    assert calls == ["EMPTY"]
    assert result["status"] == 200
    assert result["unauthenticated_status"] is None

    # A non-loopback endpoint keeps the guard.
    with pytest.raises(ValueError, match="unauthenticated"):
        smoke.models_preflight(
            tmp_path,
            "qwen",
            endpoint="https://provider.example/v1",
            registered_deployment_id="fixture_v1",
            opener=opener,
        )
