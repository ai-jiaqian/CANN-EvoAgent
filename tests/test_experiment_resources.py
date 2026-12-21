"""Versioned deployment/budget registry resolution contracts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from memrl.experiment.resources import (
    ResourceRegistryError,
    load_resource_registry,
    resolve_budget_profile,
    resolve_deployment,
    resolve_embedding_deployment,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REGISTRY = ROOT / "configs/experiment-resources.v1.json"


def test_bundled_model_and_embedding_contracts() -> None:
    loaded = load_resource_registry(DEFAULT_REGISTRY)
    local = resolve_deployment(loaded, "deepseek_v41_flash_gpu_v1")
    assert local.spec.endpoint == "http://127.0.0.1:8000/v1"
    assert local.spec.model_id == "DeepSeek-V4.1-Flash"
    assert local.spec.credential_id == "deepseek-v41flash-vllm.key"
    assert local.spec.context_length == 512_000
    assert local.spec.default_max_tokens == 131_072
    assert local.spec.reasoning_parser == local.spec.tool_call_parser == "deepseek"
    assert local.spec.preflight_mode == "self_hosted_strict"
    assert local.spec.health_path == "/health"
    assert local.spec.models_path == "/v1/models"
    assert local.spec.request_body_extension == {
        "chat_template_kwargs": {"reasoning_effort": "high"}
    }

    remote = resolve_deployment(loaded, "deepseek_v4_flash_v1")
    assert remote.spec.endpoint == "https://api.deepseek.com"
    assert remote.spec.model_id == "deepseek-v4-flash"
    assert remote.spec.credential_id == "deepseek-api.key"
    assert remote.spec.context_length == 1_048_576
    assert remote.spec.default_max_tokens == 16_384
    assert remote.spec.preflight_mode == "external_authenticated_models"
    assert remote.spec.health_path is None
    assert remote.spec.models_path == "/models"
    assert remote.entry_sha256 != local.entry_sha256

    embedding = resolve_embedding_deployment(loaded, "openai_text_embedding_3_large_v1")
    assert embedding.spec.endpoint + embedding.spec.embeddings_path == (
        "https://api.openai.com/v1/embeddings"
    )
    assert embedding.spec.model_id == "text-embedding-3-large"
    assert embedding.spec.credential_id == "openai-embedding.key"
    assert embedding.spec.context_length == 8_191
    assert embedding.spec.dimension == 3_072
    assert embedding.spec.dtype == "f4"
    assert embedding.spec.normalized is True
    assert embedding.spec.max_batch_size == 32
    assert len(embedding.entry_sha256) == 64


def test_default_registry_is_the_single_source_for_qwen_and_full_l1_budget() -> None:
    loaded = load_resource_registry(DEFAULT_REGISTRY)
    legacy = resolve_deployment(loaded, "qwen36_tp8_legacy_v1")
    tp4_a = resolve_deployment(loaded, "qwen38_tp4_a_v1")
    tp4_b = resolve_deployment(loaded, "qwen38_tp4_b_v1")
    assert legacy.spec.endpoint == "http://127.0.0.1:18036/v1"
    assert tp4_a.spec.endpoint == "http://127.0.0.1:18040/v1"
    assert tp4_b.spec.endpoint == "http://127.0.0.1:18041/v1"
    assert legacy.spec.model_id == "Qwen3.6-27B"
    assert {item.spec.model_id for item in (tp4_a, tp4_b)} == {"Qwen3.8-27B"}
    assert [item.spec.tensor_parallel_size for item in (legacy, tp4_a, tp4_b)] == [8, 4, 4]
    assert all(item.spec.context_length == 262_144 for item in (legacy, tp4_a, tp4_b))
    assert all(item.spec.default_max_tokens == 16_384 for item in (legacy, tp4_a, tp4_b))

    budget = resolve_budget_profile(loaded, "full_l1_calibration_v1")
    assert budget.values == {
        "max_agent_turns": 96,
        "max_input_tokens": 12_000_000,
        "max_output_tokens": 192_000,
        "max_tool_calls": 240,
        "max_wall_time_seconds": 3600.0,
    }
    extended_wall_budget = resolve_budget_profile(loaded, "full_l1_calibration_v2")
    assert extended_wall_budget.values == {
        "max_agent_turns": 96,
        "max_input_tokens": 12_000_000,
        "max_output_tokens": 192_000,
        "max_tool_calls": 240,
        "max_wall_time_seconds": 5400.0,
    }
    convergence_budget = resolve_budget_profile(loaded, "full_l1_calibration_v3")
    assert convergence_budget.values == {
        "max_agent_turns": 48,
        "max_input_tokens": 12_000_000,
        "max_output_tokens": 192_000,
        "max_tool_calls": 240,
        "max_wall_time_seconds": 5400.0,
    }
    cannbot_budget = resolve_budget_profile(loaded, "cannbot_ops_direct_calibration_v1")
    assert cannbot_budget.values == {
        "max_agent_turns": 128,
        "max_input_tokens": 24_000_000,
        "max_output_tokens": 384_000,
        "max_tool_calls": 384,
        "max_wall_time_seconds": 7200.0,
    }
    recovery_budget = resolve_budget_profile(loaded, "cannbot_ops_direct_leaderboard_recovery_v1")
    assert recovery_budget.values == {
        "max_agent_turns": 256,
        "max_input_tokens": 48_000_000,
        "max_output_tokens": 768_000,
        "max_tool_calls": 768,
        "max_wall_time_seconds": 14_400.0,
    }
    cann_leaderboard_unlimited = resolve_budget_profile(loaded, "cann_leaderboard_unlimited_v1")
    assert cann_leaderboard_unlimited.values == {
        "max_agent_turns": None,
        "max_input_tokens": None,
        "max_output_tokens": None,
        "max_tool_calls": None,
        "max_wall_time_seconds": None,
    }
    agenttime_4h = resolve_budget_profile(loaded, "cann_leaderboard_agenttime_4h_v1")
    assert agenttime_4h.values == {
        "max_agent_turns": None,
        "max_input_tokens": None,
        "max_output_tokens": None,
        "max_tool_calls": None,
        "max_wall_time_seconds": 14_400.0,
    }
    agenttime_8h = resolve_budget_profile(loaded, "cann_leaderboard_agenttime_8h_v1")
    assert agenttime_8h.values == {**agenttime_4h.values, "max_wall_time_seconds": 28_800.0}
    unified_16k_budget = resolve_budget_profile(loaded, "full_l1_16k_v1")
    assert unified_16k_budget.values == {
        "max_agent_turns": 48,
        "max_input_tokens": 12_000_000,
        "max_output_tokens": 192_000,
        "max_tool_calls": 240,
        "max_wall_time_seconds": 5400.0,
    }
    unified_32k_budget = resolve_budget_profile(loaded, "full_l1_32k_v1")
    assert unified_32k_budget.values == unified_16k_budget.values
    qwen_max_budget = resolve_budget_profile(loaded, "qwen36_full_l1_max_v1")
    assert qwen_max_budget.values == {
        "max_agent_turns": 48,
        "max_input_tokens": 12_000_000,
        "max_output_tokens": 48 * 81_920,
        "max_tool_calls": 240,
        "max_wall_time_seconds": 5400.0,
    }
    deepseek_max_budget = resolve_budget_profile(loaded, "deepseek_v4_flash_max_v1")
    assert deepseek_max_budget.values == {
        "max_agent_turns": 48,
        "max_input_tokens": 12_000_000,
        "max_output_tokens": 18_432_000,
        "max_tool_calls": 240,
        "max_wall_time_seconds": 5400.0,
    }
    turn_limit_canary = resolve_budget_profile(loaded, "runtime_turn_limit_canary_v1")
    assert turn_limit_canary.values == {
        "max_agent_turns": 2,
        "max_input_tokens": 1_000_000,
        "max_output_tokens": 8_192,
        "max_tool_calls": 16,
        "max_wall_time_seconds": 900.0,
    }
    assert len(loaded.registry_sha256) == len(legacy.entry_sha256) == len(budget.entry_sha256) == 64


def test_registry_resolution_is_deterministic_and_unknown_ids_fail() -> None:
    first = load_resource_registry(DEFAULT_REGISTRY)
    second = load_resource_registry(DEFAULT_REGISTRY)
    assert first.registry_sha256 == second.registry_sha256
    assert (
        resolve_deployment(first, "qwen38_tp4_a_v1").entry_sha256
        == resolve_deployment(second, "qwen38_tp4_a_v1").entry_sha256
    )

    with pytest.raises(ResourceRegistryError, match="unknown deployment_id"):
        resolve_deployment(first, "missing_v1")
    with pytest.raises(ResourceRegistryError, match="unknown embedding_deployment_id"):
        resolve_embedding_deployment(first, "missing_v1")
    with pytest.raises(ResourceRegistryError, match="unknown budget_profile_id"):
        resolve_budget_profile(first, "missing_v1")


def test_registry_rejects_duplicates_unversioned_ids_and_nonloopback_bearer_url(
    tmp_path: Path,
) -> None:
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text('{"schema_version":1,"deployments":{},"deployments":{},"budgets":{}}')
    with pytest.raises(ResourceRegistryError, match="duplicate JSON key"):
        load_resource_registry(duplicate)

    invalid = {
        "schema_version": 1,
        "deployments": {
            "qwen": {
                "schema_version": 1,
                "endpoint": "http://model.example/v1",
                "model_id": "Qwen3.6-27B",
                "credential_id": "qwen-vllm",
                "tensor_parallel_size": 4,
                "context_length": 262144,
                "default_max_tokens": 8192,
                "reasoning_parser": "qwen3",
                "tool_call_parser": "qwen3_coder",
            }
        },
        "budgets": {},
    }
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(invalid), encoding="utf-8")
    with pytest.raises(ResourceRegistryError, match=r"versioned|loopback"):
        load_resource_registry(path)


def test_registry_allows_distinct_deployment_ids_to_share_an_endpoint(tmp_path: Path) -> None:
    raw = json.loads(DEFAULT_REGISTRY.read_text(encoding="utf-8"))
    raw["deployments"]["qwen38_tp4_b_v1"]["endpoint"] = raw["deployments"]["qwen38_tp4_a_v1"][
        "endpoint"
    ]
    path = tmp_path / "duplicate-endpoint.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    loaded = load_resource_registry(path)
    assert (
        resolve_deployment(loaded, "qwen38_tp4_a_v1").spec.endpoint
        == resolve_deployment(loaded, "qwen38_tp4_b_v1").spec.endpoint
    )
