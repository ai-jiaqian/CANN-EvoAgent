"""Strict OpenAI-compatible neural Embedding Provider contracts."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from memrl.experiment.resources import (
    EmbeddingDeploymentSpec,
    ResolvedEmbeddingDeployment,
)
from memrl.memory.openai_embeddings import (
    OpenAiEmbeddingProvider,
    OpenAiEmbeddingProviderError,
)
from memrl.runtimes import CredentialBroker, OpenAiHttpResponse


class FakeTransport:
    def __init__(self, response: OpenAiHttpResponse | Exception) -> None:
        self.response = response
        self.calls: list[dict[str, object]] = []

    def post(
        self, *, url: str, headers: dict[str, str], body: bytes, timeout_seconds: float
    ) -> OpenAiHttpResponse:
        self.calls.append(
            {"url": url, "headers": headers, "body": body, "timeout": timeout_seconds}
        )
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def _broker(tmp_path: Path, secret: str = "secret-value") -> CredentialBroker:
    root = tmp_path / "credentials"
    root.mkdir(mode=0o700)
    path = root / "embed.key"
    path.write_text(secret, encoding="utf-8")
    path.chmod(0o600)
    return CredentialBroker(root)


def _response(
    vectors: list[list[float]], *, model: str = "qwen3-embedding-8b"
) -> OpenAiHttpResponse:
    return OpenAiHttpResponse(
        status=200,
        body=json.dumps(
            {
                "object": "list",
                "model": model,
                "data": [
                    {"object": "embedding", "index": index, "embedding": vector}
                    for index, vector in enumerate(vectors)
                ],
                "usage": {"prompt_tokens": 7, "total_tokens": 7},
            }
        ).encode(),
    )


def _provider(
    tmp_path: Path,
    response: OpenAiHttpResponse | Exception,
    *,
    dimension: int = 3,
    secret: str = "secret-value",
) -> tuple[OpenAiEmbeddingProvider, FakeTransport]:
    transport = FakeTransport(response)
    provider = OpenAiEmbeddingProvider(
        base_url="https://embeddings.example/v1",
        model_id="qwen3-embedding-8b",
        model_version="registry-entry-test",
        credential_id="embed.key",
        dimension=dimension,
        credential_broker=_broker(tmp_path, secret),
        transport=transport,
        max_batch_size=4,
        timeout_seconds=12.5,
        transport_sleeper=lambda _seconds: None,
    )
    return provider, transport


class ScriptedTransport:
    def __init__(self, script: list[OpenAiHttpResponse | Exception]) -> None:
        self.script = list(script)
        self.calls: list[dict[str, object]] = []

    def post(
        self, *, url: str, headers: dict[str, str], body: bytes, timeout_seconds: float
    ) -> OpenAiHttpResponse:
        self.calls.append({"url": url, "body": body})
        outcome = self.script.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _scripted_provider(
    tmp_path: Path,
    script: list[OpenAiHttpResponse | Exception],
    *,
    max_attempts: int = 5,
) -> tuple[OpenAiEmbeddingProvider, ScriptedTransport, list[float]]:
    transport = ScriptedTransport(script)
    sleeps: list[float] = []
    provider = OpenAiEmbeddingProvider(
        base_url="https://embeddings.example/v1",
        model_id="qwen3-embedding-8b",
        model_version="registry-entry-test",
        credential_id="embed.key",
        dimension=3,
        credential_broker=_broker(tmp_path),
        transport=transport,
        transport_max_attempts=max_attempts,
        transport_sleeper=sleeps.append,
    )
    return provider, transport, sleeps


def test_valid_batch_is_ordered_l2_normalized_and_secret_is_not_in_body(tmp_path: Path) -> None:
    provider, transport = _provider(tmp_path, _response([[3.0, 4.0, 0.0], [0.0, 0.0, 2.0]]))

    vectors = provider.embed_many(["CANN exp overflow", "Cast intermediate to FP32"])

    assert vectors == [[0.6, 0.8, 0.0], [0.0, 0.0, 1.0]]
    assert provider.model_id == "qwen3-embedding-8b"
    assert provider.model_version == "registry-entry-test"
    assert provider.dimension == 3
    assert provider.dtype == "f4"
    assert provider.normalized is True
    first = transport.calls[0]
    assert first["url"] == "https://embeddings.example/v1/embeddings"
    assert first["timeout"] == 12.5
    body = json.loads(bytes(first["body"]).decode())
    assert body == {
        "encoding_format": "float",
        "input": ["CANN exp overflow", "Cast intermediate to FP32"],
        "model": "qwen3-embedding-8b",
    }
    assert b"secret-value" not in bytes(first["body"])
    assert first["headers"] == {
        "Accept": "application/json",
        "Authorization": "Bearer secret-value",
        "Content-Type": "application/json",
    }


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (_response([[1.0, 2.0]]), "dimension"),
        (_response([[0.0, 0.0, 0.0]]), "zero norm"),
        (_response([[1.0, math.inf, 0.0]]), "finite"),
        (_response([[1.0, 0.0, 0.0]], model="wrong-model"), "model"),
        (OpenAiHttpResponse(status=503, body=b'{"error":{"message":"unavailable"}}'), "HTTP 503"),
    ],
)
def test_provider_rejects_invalid_or_unavailable_responses(
    tmp_path: Path, response: OpenAiHttpResponse, message: str
) -> None:
    provider, _ = _provider(tmp_path, response)
    with pytest.raises(OpenAiEmbeddingProviderError, match=message):
        provider.embed("query")


def test_provider_rejects_empty_input_and_batch_before_transport(tmp_path: Path) -> None:
    provider, transport = _provider(tmp_path, _response([[1.0, 0.0, 0.0]]))
    with pytest.raises(OpenAiEmbeddingProviderError, match="non-empty"):
        provider.embed("   ")
    with pytest.raises(OpenAiEmbeddingProviderError, match="non-empty"):
        provider.embed_many([])
    with pytest.raises(OpenAiEmbeddingProviderError, match="batch size"):
        provider.embed_many(["x"] * 5)
    assert transport.calls == []


def test_transport_error_is_credential_scrubbed(tmp_path: Path) -> None:
    secret = "credential-must-not-leak"
    provider, _ = _provider(tmp_path, OSError(f"failed with {secret}"), secret=secret)
    with pytest.raises(OpenAiEmbeddingProviderError) as captured:
        provider.embed("query")
    assert secret not in str(captured.value)
    assert "[redacted-credential:embed.key]" in str(captured.value)


def test_transport_failures_retry_then_succeed_with_backoff(tmp_path: Path) -> None:
    provider, transport, sleeps = _scripted_provider(
        tmp_path,
        [OSError("connection reset"), TimeoutError("timed out"), _response([[3.0, 4.0, 0.0]])],
    )

    vectors = provider.embed("query")

    assert vectors == [0.6, 0.8, 0.0]
    assert len(transport.calls) == 3
    assert sleeps == [15.0, 30.0]


def test_retryable_statuses_retry_then_succeed(tmp_path: Path) -> None:
    for status in (429, 500, 503):
        (tmp_path / str(status)).mkdir()
        provider, transport, sleeps = _scripted_provider(
            tmp_path / str(status),
            [
                OpenAiHttpResponse(status=status, body=b'{"error":{"message":"busy"}}'),
                _response([[0.0, 0.0, 2.0]]),
            ],
        )
        assert provider.embed("query") == [0.0, 0.0, 1.0]
        assert len(transport.calls) == 2
        assert sleeps == [15.0]


def test_transport_retries_exhausted_stay_fail_closed(tmp_path: Path) -> None:
    provider, transport, sleeps = _scripted_provider(
        tmp_path,
        [OSError("fetch failed")] * 5,
    )
    with pytest.raises(OpenAiEmbeddingProviderError, match="embedding_transport"):
        provider.embed("query")
    assert len(transport.calls) == 5
    assert sleeps == [15.0, 30.0, 60.0, 120.0]


def test_retryable_status_exhausted_reports_last_status(tmp_path: Path) -> None:
    provider, transport, _ = _scripted_provider(
        tmp_path,
        [OpenAiHttpResponse(status=503, body=b"{}")] * 5,
    )
    with pytest.raises(OpenAiEmbeddingProviderError, match="HTTP 503"):
        provider.embed("query")
    assert len(transport.calls) == 5


def test_contract_violations_never_retry(tmp_path: Path) -> None:
    provider, transport, sleeps = _scripted_provider(
        tmp_path,
        [
            OpenAiHttpResponse(status=400, body=b'{"error":{"message":"context length"}}'),
            _response([[1.0, 0.0, 0.0]]),
        ],
    )
    with pytest.raises(OpenAiEmbeddingProviderError, match="HTTP 400"):
        provider.embed("query")
    assert len(transport.calls) == 1
    assert sleeps == []


def test_schema_errors_never_retry(tmp_path: Path) -> None:
    provider, transport, _ = _scripted_provider(
        tmp_path,
        [OpenAiHttpResponse(status=200, body=b"not-json"), _response([[1.0, 0.0, 0.0]])],
    )
    with pytest.raises(OpenAiEmbeddingProviderError, match="embedding_schema"):
        provider.embed("query")
    assert len(transport.calls) == 1


def test_retry_configuration_is_validated(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="transport_max_attempts"):
        _scripted_provider(tmp_path, [], max_attempts=0)


def test_resolved_registry_factory_and_probe_emit_only_safe_metadata(tmp_path: Path) -> None:
    resolved = ResolvedEmbeddingDeployment(
        embedding_deployment_id="qwen3_embedding_8b_test_v1",
        spec=EmbeddingDeploymentSpec(
            endpoint="https://embeddings.example/v1",
            model_id="qwen3-embedding-8b",
            credential_id="embed.key",
            context_length=32768,
            dimension=3,
            max_batch_size=4,
            request_timeout_seconds=12.5,
            models_path="/models",
        ),
        entry_sha256="a" * 64,
        registry_sha256="b" * 64,
    )
    transport = FakeTransport(_response([[3.0, 4.0, 0.0]]))
    provider = OpenAiEmbeddingProvider.from_resolved_deployment(
        resolved,
        credential_broker=_broker(tmp_path),
        transport=transport,
    )

    evidence = provider.probe("CANN Bench exp operator")

    assert evidence == {
        "component_id": "openai_embedding_provider_v1",
        "model_id": "qwen3-embedding-8b",
        "model_version": "a" * 64,
        "dimension": 3,
        "dtype": "f4",
        "normalized": True,
        "observed_norm": 1.0,
    }
    assert "secret-value" not in json.dumps(evidence)
