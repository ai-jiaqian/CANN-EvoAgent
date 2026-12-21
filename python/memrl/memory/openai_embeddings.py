"""Strict OpenAI-compatible neural Embedding Provider.

The provider is infrastructure behind ``QueryEmbedder``. It owns no Memory,
retrieval or Task policy: it converts text to a pinned vector representation,
validates the external protocol fail-closed, and returns client-normalized
float vectors. Credential bytes remain in ``CredentialBroker``-owned temporary
files and are scrubbed from every raised transport error.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Sequence
from http.client import IncompleteRead
from typing import TYPE_CHECKING

from memrl.domain.base import canonical_json
from memrl.domain.failure import InfrastructureFailure
from memrl.runtimes.openai_model import (
    OpenAiHttpResponse,
    OpenAiHttpTransport,
    UrllibOpenAiTransport,
)
from memrl.runtimes.openai_profile import (
    CredentialBroker,
    CredentialBrokerError,
    PreparedCredential,
)
from memrl.storage.vectors import VectorDtype

if TYPE_CHECKING:
    from memrl.experiment.resources import ResolvedEmbeddingDeployment


class OpenAiEmbeddingProviderError(RuntimeError):
    """The embedding transport or response violated the pinned contract."""


class EmbeddingTransportExhausted(OpenAiEmbeddingProviderError, InfrastructureFailure):
    def __init__(self, message: str) -> None:
        InfrastructureFailure.__init__(self, message, stage="embedding_transport", retryable=True)


class OpenAiEmbeddingProvider:
    """Synchronous OpenAI ``/embeddings`` implementation of ``QueryEmbedder``."""

    component_id = "openai_embedding_provider_v1"

    def __init__(
        self,
        *,
        base_url: str,
        model_id: str,
        model_version: str,
        credential_id: str,
        dimension: int,
        credential_broker: CredentialBroker,
        transport: OpenAiHttpTransport | None = None,
        dtype: VectorDtype = "f4",
        normalized: bool = True,
        max_batch_size: int = 32,
        timeout_seconds: float = 120.0,
        embeddings_path: str = "/embeddings",
        max_request_bytes: int = 4 * 1024 * 1024,
        max_response_bytes: int = 32 * 1024 * 1024,
        transport_max_attempts: int = 5,
        transport_initial_backoff_seconds: float = 15.0,
        transport_max_backoff_seconds: float = 120.0,
        transport_sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if not base_url.startswith(("http://", "https://")):
            raise ValueError("base_url must be an absolute HTTP(S) URL")
        if not model_id or not model_version or not credential_id:
            raise ValueError("model and credential identities are required")
        if dimension <= 0 or max_batch_size <= 0 or timeout_seconds <= 0:
            raise ValueError("dimension, max_batch_size and timeout must be positive")
        if dtype not in ("f4", "f8"):
            raise ValueError("unsupported vector dtype")
        if not normalized:
            raise ValueError("v1 requires client-side L2 normalization")
        if not embeddings_path.startswith("/") or "?" in embeddings_path:
            raise ValueError("embeddings_path must be an absolute path without a query")
        if max_request_bytes <= 0 or max_response_bytes <= 0:
            raise ValueError("transport byte limits must be positive")
        if transport_max_attempts < 1:
            raise ValueError("transport_max_attempts must be positive")
        if transport_initial_backoff_seconds < 0 or transport_max_backoff_seconds < 0:
            raise ValueError("transport backoff seconds must be non-negative")
        self._base_url = base_url.rstrip("/")
        self._model_id = model_id
        self._model_version = model_version
        self._credential_id = credential_id
        self._dimension = dimension
        self._broker = credential_broker
        self._transport = transport if transport is not None else UrllibOpenAiTransport()
        self._dtype = dtype
        self._normalized = normalized
        self._max_batch_size = max_batch_size
        self._timeout_seconds = timeout_seconds
        self._embeddings_path = embeddings_path
        self._max_request_bytes = max_request_bytes
        self._max_response_bytes = max_response_bytes
        self._transport_max_attempts = transport_max_attempts
        self._transport_initial_backoff = transport_initial_backoff_seconds
        self._transport_max_backoff = transport_max_backoff_seconds
        self._transport_sleeper = transport_sleeper

    @classmethod
    def from_resolved_deployment(
        cls,
        resolved: ResolvedEmbeddingDeployment,
        *,
        credential_broker: CredentialBroker,
        transport: OpenAiHttpTransport | None = None,
    ) -> OpenAiEmbeddingProvider:
        """Build the provider from one exact Registry resolution.

        The Registry entry hash becomes ``model_version`` so stored Embedding
        projections cannot silently mix vectors produced under different
        endpoint/model/dimension contracts.
        """
        spec = resolved.spec
        return cls(
            base_url=spec.endpoint,
            model_id=spec.model_id,
            model_version=resolved.entry_sha256,
            credential_id=spec.credential_id,
            dimension=spec.dimension,
            credential_broker=credential_broker,
            transport=transport,
            dtype=spec.dtype,
            normalized=spec.normalized,
            max_batch_size=spec.max_batch_size,
            timeout_seconds=spec.request_timeout_seconds,
            embeddings_path=spec.embeddings_path,
        )

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def model_version(self) -> str:
        return self._model_version

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def dtype(self) -> VectorDtype:
        return self._dtype

    @property
    def normalized(self) -> bool:
        return self._normalized

    @property
    def max_batch_size(self) -> int:
        return self._max_batch_size

    def _credential(self) -> PreparedCredential:
        try:
            return self._broker.prepare(self._credential_id)
        except CredentialBrokerError as exc:
            raise OpenAiEmbeddingProviderError(f"credential: {exc}") from exc

    @staticmethod
    def _headers(credential: PreparedCredential) -> dict[str, str]:
        secret = credential.file.read_text(encoding="utf-8")
        return {
            "Accept": "application/json",
            "Authorization": f"Bearer {secret}",
            "Content-Type": "application/json",
        }

    def _body(self, texts: Sequence[str]) -> bytes:
        if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
            raise OpenAiEmbeddingProviderError("embedding input must be non-empty text")
        if len(texts) > self._max_batch_size:
            raise OpenAiEmbeddingProviderError(
                f"embedding batch size {len(texts)} exceeds maximum {self._max_batch_size}"
            )
        body = canonical_json(
            {
                "encoding_format": "float",
                "input": list(texts),
                "model": self._model_id,
            }
        ).encode("utf-8")
        if len(body) > self._max_request_bytes:
            raise OpenAiEmbeddingProviderError("embedding request exceeds byte limit")
        return body

    def _normalize_vector(self, raw: object) -> list[float]:
        if not isinstance(raw, list) or len(raw) != self._dimension:
            length = len(raw) if isinstance(raw, list) else 0
            raise ValueError(
                f"embedding dimension {length} does not match expected {self._dimension}"
            )
        vector: list[float] = []
        for value in raw:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("embedding values must be numbers")
            converted = float(value)
            if not math.isfinite(converted):
                raise ValueError("embedding values must be finite")
            vector.append(converted)
        norm = math.sqrt(sum(value * value for value in vector))
        if not math.isfinite(norm) or norm == 0.0:
            raise ValueError("embedding vector has zero norm")
        return [value / norm for value in vector]

    def _vectors(self, body: bytes, *, expected_count: int) -> list[list[float]]:
        document = json.loads(body.decode("utf-8"))
        if not isinstance(document, dict) or document.get("object") != "list":
            raise ValueError("embedding response must be an object='list' document")
        if document.get("model") != self._model_id:
            raise ValueError("embedding response model does not match the pinned model")
        data = document.get("data")
        if not isinstance(data, list) or len(data) != expected_count:
            raise ValueError("embedding response count does not match request count")
        ordered: list[list[float] | None] = [None] * expected_count
        for item in data:
            if not isinstance(item, dict) or item.get("object") != "embedding":
                raise ValueError("embedding data item is malformed")
            index = item.get("index")
            if (
                not isinstance(index, int)
                or isinstance(index, bool)
                or not 0 <= index < expected_count
                or ordered[index] is not None
            ):
                raise ValueError("embedding response indices are invalid or duplicated")
            ordered[index] = self._normalize_vector(item.get("embedding"))
        if any(vector is None for vector in ordered):
            raise ValueError("embedding response indices are incomplete")
        usage = document.get("usage")
        if usage is not None:
            if not isinstance(usage, dict):
                raise ValueError("embedding usage must be an object")
            for name in ("prompt_tokens", "total_tokens"):
                value = usage.get(name)
                if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                    raise ValueError(f"embedding usage {name} must be a non-negative integer")
        return [vector for vector in ordered if vector is not None]

    def embed_many(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed one bounded batch and return vectors in exact input order."""
        body = self._body(texts)
        credential = self._credential()
        try:
            response = self._post_with_retry(body, credential)
            if len(response.body) > self._max_response_bytes:
                raise OpenAiEmbeddingProviderError("embedding response exceeds byte limit")
            try:
                return self._vectors(response.body, expected_count=len(texts))
            except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
                raise OpenAiEmbeddingProviderError(f"embedding_schema: {exc}") from exc
        finally:
            credential.cleanup()

    def _post_with_retry(self, body: bytes, credential: PreparedCredential) -> OpenAiHttpResponse:
        """POST with bounded backoff on transient transport failures.

        Retries cover connection-stage errors (nothing received, so no
        response evidence can be spliced) and 429/5xx statuses. 4xx contract
        violations and oversized or malformed payloads stay fail-closed.
        """
        backoff = self._transport_initial_backoff
        for attempt in range(1, self._transport_max_attempts + 1):
            try:
                response = self._transport.post(
                    url=self._base_url + self._embeddings_path,
                    headers=self._headers(credential),
                    body=body,
                    timeout_seconds=self._timeout_seconds,
                )
            except Exception as exc:
                if attempt >= self._transport_max_attempts:
                    failure_type = (
                        EmbeddingTransportExhausted
                        if isinstance(exc, (OSError, IncompleteRead))
                        else OpenAiEmbeddingProviderError
                    )
                    raise failure_type(credential.scrub(f"embedding_transport: {exc}")) from exc
            else:
                if len(response.body) > self._max_response_bytes:
                    raise OpenAiEmbeddingProviderError("embedding response exceeds byte limit")
                if 200 <= response.status < 300:
                    return response
                if response.status != 429 and response.status < 500:
                    raise OpenAiEmbeddingProviderError(
                        f"embedding_transport: HTTP {response.status}"
                    )
                if attempt >= self._transport_max_attempts:
                    raise EmbeddingTransportExhausted(
                        f"embedding_transport: HTTP {response.status}"
                    )
            self._transport_sleeper(backoff)
            backoff = min(backoff * 2, self._transport_max_backoff)
        raise OpenAiEmbeddingProviderError("embedding_transport: attempts exhausted")

    def embed(self, text: str) -> list[float]:
        """Embed one text through the same strict batch contract."""
        return self.embed_many([text])[0]

    def probe(
        self, text: str = "CANN Bench neural embedding service preflight"
    ) -> dict[str, object]:
        """Execute one real request and return only non-secret capability evidence."""
        vector = self.embed(text)
        norm = math.sqrt(sum(value * value for value in vector))
        return {
            "component_id": self.component_id,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "dimension": self.dimension,
            "dtype": self.dtype,
            "normalized": self.normalized,
            "observed_norm": norm,
        }
