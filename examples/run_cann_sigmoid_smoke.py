#!/usr/bin/env python3
"""Run one real frozen CANN Bench sigmoid Episode through M3+M4+M5.

This is a mechanism smoke, not evidence that Memory improves CANN. The Agent
gets a Fresh Pi Session, an empty Static Knowledge snapshot and only the public
sigmoid bundle plus the generic direct-launch template.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import time
from pathlib import Path
from typing import Any

from memrl.contracts.runtime import AgentRuntime
from memrl.domain.base import JsonValue, canonical_json
from memrl.domain.task import TaskInstance
from memrl.experiment.config import ArmSpec, ExperimentPlan, resolve_experiment
from memrl.experiment.runner import ExperimentDeps, ExperimentRunner, abc_profile_factory
from memrl.experiment.scheduler import ScheduledEpisode
from memrl.memory.profiles import PROFILE_A_ID
from memrl.runtimes.pi_sdk import (
    PiSdkAgentRuntime,
    PiSdkRuntimeConfig,
    make_isolated_agent_dir,
    remove_isolated_agent_dir,
)
from memrl.tasks.cann_bench import CANNBenchConfig, CANNBenchSuite
from memrl.testing.embeddings import HashEmbedder

SOURCE_LEDGER = "d0ddfb77bebc710f79ce6215bb16cff9cdd4534107941fa8de000a3b475c3f1e"
PUBLIC_LEDGER = "acd75b4ccfd8f8e1a4d4b1e73bdffbf820baf6264c041b622b37317be0e60784"
TEMPLATE_LEDGER = "b920eccfaacc700c99c5a9d975875d9984ee13720d6319f127be4cb35f6919c7"
AUDITED_SANDBOX_SHA256 = "ff3f6900e0a892ee563cfe595ca423209ea3bf213112270d2fad1c94a7c61554"
AUDITED_EVALUATOR_SHA256 = "deef9e958f6a8d07663ce8cdb9908d0b1b154434f8dc2b4cecbb87f0baa37915"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _secret_values(value: object, path: tuple[str, ...] = ()) -> list[str]:
    values: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            values.extend(_secret_values(child, (*path, str(key).lower())))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            values.extend(_secret_values(child, (*path, str(index))))
    elif isinstance(value, str):
        key = ".".join(path)
        if len(value) >= 64 or any(
            marker in key
            for marker in (
                "access",
                "authorization",
                "cookie",
                "key",
                "password",
                "refresh",
                "secret",
                "token",
            )
        ):
            values.append(value)
    return values


def _scan_secrets(auth_source: Path, roots: list[Path]) -> None:
    credential = json.loads(auth_source.read_text(encoding="utf-8"))["kimi-coding"]
    secrets = _secret_values(credential)
    if not secrets:
        raise RuntimeError("credential scan would be vacuous")
    files = [path for root in roots for path in root.rglob("*") if path.is_file()]
    for path in files:
        data = path.read_bytes()
        for secret in secrets:
            raw = secret.encode("utf-8")
            encoded = base64.b64encode(raw)
            if raw in data or encoded in data:
                raise RuntimeError(f"credential material persisted in {path}")


def _scan_workspace(workspace_root: Path) -> None:
    for path in workspace_root.rglob("*"):
        if path.is_symlink():
            raise RuntimeError(f"workspace contains a symlink: {path}")
        if path.is_file() and path.name.lower() in {"auth.json", "golden.py", ".env"}:
            raise RuntimeError(f"forbidden file in workspace: {path}")


def _config(args: argparse.Namespace, sandbox_hash: str, evaluator_hash: str) -> CANNBenchConfig:
    preflight = (
        "set +u; "
        "source /data/cann_bench/ascend/cann-9.0.0/set_env.sh >/dev/null; "
        "source /data/evoagent/venvs/cann-bench-dev/bin/activate; "
        'python -c "import torch,torch_npu; assert torch.npu.is_available()"; '
        "npu-smi info"
    )
    return CANNBenchConfig(
        snapshot_root=args.snapshot_root,
        workspace_root=args.workspace_root,
        static_knowledge_root=args.static_knowledge_root,
        expected_source_ledger_sha256=SOURCE_LEDGER,
        expected_public_ledger_sha256=PUBLIC_LEDGER,
        expected_template_ledger_sha256=TEMPLATE_LEDGER,
        build_command=[str(args.sandbox_build), "{submission}"],
        build_sandbox_sha256=sandbox_hash,
        evaluation_command=[
            str(args.evaluator_launcher),
            "{snapshot}",
            "{submission}",
            "{report_dir}",
            "{task}",
            str(args.device_id),
        ],
        evaluation_launcher_sha256=evaluator_hash,
        preflight_command=["bash", "-lc", preflight],
        postflight_command=["npu-smi", "info"],
        build_timeout_seconds=900,
        evaluation_timeout_seconds=1800,
        evidence_file_limit=5000,
        max_read_bytes=500_000,
        max_write_bytes=1_500_000,
        max_agent_output_chars=60_000,
    )


def _runner(
    args: argparse.Namespace,
    config: CANNBenchConfig,
    auth_dirs: list[Path],
) -> ExperimentRunner:
    suite = CANNBenchSuite()
    snapshot = suite.snapshot(config.model_dump(mode="json"))
    base: dict[str, JsonValue] = {
        "model": {"provider": "kimi-coding", "id": "k3"},
        "runtime": {
            "plugin_id": "pi-sdk-runtime",
            "version": "0.1.0",
            "pi_version": "0.83.0",
            "api": "anthropic-messages",
            "session_policy": {"fresh_session": True, "raw_transport_logging": True},
        },
        "task": {"suite_id": "cann_bench", "snapshot_hash": snapshot.snapshot_hash},
        "static_knowledge": {"snapshot": "empty", "mode": "read_only"},
        "tools": {"schema_hash": _sha256(args.sandbox_build)},
        "prompt": {"template_hash": "cann-sigmoid-mechanism-smoke-v1"},
        "budget": {
            "max_agent_turns": 64,
            "max_input_tokens": 750_000,
            "max_output_tokens": 150_000,
            "max_tool_calls": 160,
            "max_wall_time_seconds": 3600.0,
        },
        "memory": {"profile_id": PROFILE_A_ID},
    }
    resolved = resolve_experiment(
        ExperimentPlan(
            experiment_id=args.experiment_id,
            seed=args.seed,
            epochs=1,
            replicates=1,
            instance_ids=["sigmoid"],
            base_config=base,
            arms=[ArmSpec(arm_id="A")],
            allowed_arm_differences=[],
        )
    )

    def runtime_factory(_scheduled: ScheduledEpisode, _instance: TaskInstance) -> AgentRuntime:
        agent_dir = make_isolated_agent_dir(args.auth_source, prefix="memrl-pi-m5-")
        auth_dirs.append(agent_dir)
        return PiSdkAgentRuntime(
            PiSdkRuntimeConfig(
                worker_command=["node", str(args.worker)],
                agent_dir=agent_dir,
                cwd=args.framework_root,
                system_instruction=(
                    "Implement the requested CANN operator using only the declared neutral tools. "
                    "Never access external resources or paths outside the Fresh workspace."
                ),
                shutdown_timeout_seconds=15.0,
                cleanup_agent_dir=True,
            )
        )

    return ExperimentRunner(
        ExperimentDeps(
            root=args.evidence_root / "engine",
            embedder_factory=lambda run: HashEmbedder(dimension=16),
            profile_factory=abc_profile_factory,
            runtime_factory=runtime_factory,
        ),
        resolved=resolved,
        suite=suite,
        snapshot_config=config.model_dump(mode="json"),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--evidence-root", type=Path, required=True)
    parser.add_argument("--workspace-root", type=Path, required=True)
    parser.add_argument("--auth-source", type=Path, required=True)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--sandbox-build", type=Path, required=True)
    parser.add_argument("--evaluator-launcher", type=Path, required=True)
    parser.add_argument("--framework-root", type=Path, required=True)
    parser.add_argument(
        "--snapshot-root",
        type=Path,
        default=Path("/data/evoagent/memrl-services/cann-bench-04a1e8a"),
    )
    parser.add_argument(
        "--static-knowledge-root",
        type=Path,
        default=Path("/data/evoagent/cann-static-knowledge/v1"),
    )
    parser.add_argument("--device-id", type=int, required=True)
    parser.add_argument("--seed", type=int, default=20260730)
    args = parser.parse_args()
    if args.evidence_root.exists() or args.workspace_root.exists():
        raise SystemExit("evidence/workspace roots must be fresh and absent")
    args.evidence_root.mkdir(parents=True)
    sandbox_hash = _sha256(args.sandbox_build)
    if sandbox_hash != AUDITED_SANDBOX_SHA256:
        raise SystemExit(
            f"sandbox build hash mismatch: expected {AUDITED_SANDBOX_SHA256}, got {sandbox_hash}"
        )
    evaluator_hash = _sha256(args.evaluator_launcher)
    if evaluator_hash != AUDITED_EVALUATOR_SHA256:
        raise SystemExit(
            f"evaluator launcher hash mismatch: expected {AUDITED_EVALUATOR_SHA256}, "
            f"got {evaluator_hash}"
        )
    config = _config(args, sandbox_hash, evaluator_hash)
    auth_dirs: list[Path] = []
    started = time.monotonic()
    payload: dict[str, Any] | None = None
    active_error: BaseException | None = None
    try:
        result = _runner(args, config, auth_dirs).run()
        payload = {
            "experiment_id": args.experiment_id,
            "elapsed_seconds": time.monotonic() - started,
            "snapshot_commit": config.expected_commit,
            "static_knowledge": "empty",
            "sandbox_build_sha256": sandbox_hash,
            "evaluator_launcher_sha256": evaluator_hash,
            "result": result.model_dump(mode="json"),
        }
        (args.evidence_root / "result.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
    except BaseException as exc:
        active_error = exc
    finally:
        for agent_dir in auth_dirs:
            remove_isolated_agent_dir(agent_dir)
    remaining = [path for path in auth_dirs if path.exists()]
    if remaining:
        raise RuntimeError(f"isolated credential directories remain: {remaining}")
    _scan_workspace(args.workspace_root)
    _scan_secrets(args.auth_source, [args.evidence_root, args.workspace_root])
    (args.evidence_root / "secret-scan.txt").write_text("clean\n", encoding="utf-8")
    if active_error is not None:
        raise active_error
    if payload is None:  # pragma: no cover - guarded by active_error
        raise RuntimeError("CANN smoke ended without a result")
    print(canonical_json(payload))


if __name__ == "__main__":
    main()
