"""Offline backfill of budget-terminal capsules into a run's memory Bank.

Episodes that terminated ``budget_exhausted`` before the 2026-08-18
budget-terminal memory mechanism skipped memory formation entirely. This
maintenance tool rebuilds the deterministic
``cann_evidence_capsule/v2`` capsule for each such episode from the
pilot-persisted Runtime trajectory and commits it into the run's Bank
with an explicit ``budget_exhausted`` cause and a
``budget_terminal/self_verified`` or ``budget_terminal/unverified``
confidence marker.

The backfill is idempotent: capsules are content-addressed (identical
content dedupes inside the store), and episodes that already own a memory
entry are skipped. It performs no reward, credit or utility mutation and
never re-closes the episode.

Run it on the server against a STOPPED campaign with the same credential
source used for the run:

    python plugins/task-cann-bench/budget-memory-backfill.py \
        --events  <engine/runs/<run_id>/events.sqlite> \
        --evidence-dir <run evidence dir> \
        --credential-source-dir /root/.config/memrl \
        --embedding-deployment-id openai_text_embedding_3_large_v1
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _wall_time() -> datetime:
    return datetime.now(timezone.utc)


def _episode_specs(store: Any) -> dict[str, dict[str, Any]]:
    """Map episode_id -> spec payload from persisted episode_prepared events."""
    from memrl.domain.events import EventType

    specs: dict[str, dict[str, Any]] = {}
    for envelope in store.iter_events():
        if envelope.event.event_type is not EventType.EPISODE_PREPARED:
            continue
        spec = envelope.event.payload.get("episode", {}).get("spec")
        if isinstance(spec, dict):
            specs[envelope.event.episode_id or ""] = spec
    return specs


def _query_text(store: Any, episode_id: str) -> str | None:
    from memrl.domain.events import EventType

    for envelope in store.iter_episode_events(episode_id):
        if envelope.event.event_type is EventType.MEMORY_QUERY_BUILT:
            value = envelope.event.payload.get("query_text")
            if isinstance(value, str):
                return value
    return None


def _episode_wall_seconds(store: Any, episode_id: str) -> float | None:
    """Wall seconds between episode_prepared and the terminal reason event."""
    from memrl.domain.events import EventType

    prepared: str | None = None
    terminal: str | None = None
    for envelope in store.iter_episode_events(episode_id):
        if envelope.event.event_type is EventType.EPISODE_PREPARED and prepared is None:
            prepared = envelope.event.wall_time.isoformat()
        if envelope.event.event_type is EventType.EPISODE_TERMINAL_REASON:
            terminal = envelope.event.wall_time.isoformat()
    if prepared is None or terminal is None:
        return None
    try:
        start = datetime.fromisoformat(prepared)
        end = datetime.fromisoformat(terminal)
    except ValueError:
        return None
    return (end - start).total_seconds()


def _read_trajectory(path: Path) -> list[Any]:
    """Load the pilot-persisted redacted Runtime trajectory (NDJSON)."""
    from memrl.contracts.runtime import RuntimeEvent

    events: list[Any] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        # NDJSON is a JSON wire format: validate in JSON mode to restore
        # strict Enum values from their serialized strings (pilot parity).
        events.append(RuntimeEvent.model_validate_json(line))
    return events


def run_backfill(
    *,
    events_path: Path,
    evidence_dir: Path,
    registry_path: Path | None = None,
    credential_source_dir: Path | None = None,
    embedding_deployment_id: str | None = None,
    arm_id: str = "C",
    index_version: str = "exact_v1",
    dry_run: bool = False,
    embedder: Any | None = None,
    reflection_runtime_factory: Any | None = None,
    workspace_root: Path | None = None,
    seed: int = 20260818,
) -> dict[str, Any]:
    from memrl.contracts.memory import PipelineContext
    from memrl.domain.base import new_id
    from memrl.domain.episode import EpisodeStatus
    from memrl.domain.events import Event, EventId, EventType, OperationId
    from memrl.domain.memory import MemoryProvenance
    from memrl.domain.task import InstanceId, SuiteId
    from memrl.engine.materialize import materialize_commands
    from memrl.engine.runner import build_memory_view
    from memrl.memory.formers import CANNEvidenceCapsuleFormer
    from memrl.memory.organizers import AppendOnlyOrganizer
    from memrl.storage.artifact_store import FilesystemArtifactStore
    from memrl.storage.sqlite_store import SQLiteEventStore

    store = SQLiteEventStore(events_path)
    artifacts = FilesystemArtifactStore(events_path.parent / "artifacts")
    provider = embedder
    if provider is None and registry_path is not None and credential_source_dir is not None:
        if embedding_deployment_id is None:
            raise SystemExit("--embedding-deployment-id required with registry backfill")
        provider = _resolve_embedder(registry_path, credential_source_dir, embedding_deployment_id)

    specs = _episode_specs(store)
    run_id = ""
    for spec in specs.values():
        run_id = str(spec.get("run_id", ""))
        if run_id:
            break
    if not run_id:
        raise SystemExit("no episode_prepared spec found; wrong events file?")

    existing_episode_ids = {
        str(entry.provenance.episode_id) for entry in store.list_memory_entries(namespace=run_id)
    }

    report: dict[str, Any] = {
        "run_id": run_id,
        "namespace": run_id,
        "dry_run": dry_run,
        "episodes": [],
    }
    # Distinct per invocation: the event store rejects an operation id
    # re-committed with different content, so a rollback-and-retry must
    # never reuse the first attempt's operation ids.
    nonce = f"{int(_wall_time().timestamp())}"
    former = CANNEvidenceCapsuleFormer()
    organizer = AppendOnlyOrganizer()
    for episode_id, spec in sorted(specs.items()):
        if not episode_id:
            continue
        episode = store.get_episode(episode_id)
        if episode is None or episode.status is not EpisodeStatus.BUDGET_EXHAUSTED:
            continue
        instance_id = str(spec.get("instance_id", ""))
        entry: dict[str, Any] = {
            "episode_id": episode_id,
            "instance_id": instance_id,
            "epoch_index": spec.get("epoch_index"),
        }
        report["episodes"].append(entry)
        if episode_id in existing_episode_ids:
            entry["status"] = "already_has_memory"
            continue
        trajectory_path = evidence_dir / (
            f"trajectory-{int(spec.get('episode_index', 0)):02d}"
            f"-e{int(spec.get('epoch_index', 0))}-{arm_id}-{instance_id}.ndjson"
        )
        if not trajectory_path.is_file():
            entry["status"] = "missing_trajectory"
            entry["path"] = str(trajectory_path.name)
            continue
        query_text = _query_text(store, episode_id)
        if query_text is None:
            entry["status"] = "missing_query_text"
            continue
        if provider is None:
            entry["status"] = "missing_embedder"
            continue
        trajectory = _read_trajectory(trajectory_path)
        wall_seconds = _episode_wall_seconds(store, episode_id)
        context = PipelineContext(
            run_id=run_id,
            episode_id=episode_id,
            namespace=run_id,
            query_text=query_text,
            metadata={"instance_id": instance_id},
        )
        reflection = None
        if reflection_runtime_factory is not None:
            try:
                prompt = former.budget_reflection_prompt(
                    trajectory, context, budget_wall_time_seconds=wall_seconds
                )
                reflection = _run_backfill_reflection(
                    runtime=reflection_runtime_factory(),
                    prompt=prompt,
                    store=store,
                    artifacts=artifacts,
                    run_id=run_id,
                    episode_id=episode_id,
                    workspace_root=workspace_root,
                    seed=seed + int(spec.get("episode_index", 0)),
                    nonce=nonce,
                )
                entry["reflection"] = "complete"
            except Exception as error:
                reflection = None
                entry["reflection"] = f"error:{type(error).__name__}"
        else:
            entry["reflection"] = "not_run"
        drafts = former.form_budget_terminal(
            trajectory,
            context,
            budget_wall_time_seconds=wall_seconds,
            reflection=reflection,
        )
        if not drafts:
            entry["status"] = "no_drafts"
            continue
        view = build_memory_view(store, run_id)
        commands = organizer.plan(drafts, view, context)
        if not commands:
            entry["status"] = "organizer_discarded"
            continue
        seqs = [envelope.seq for envelope in store.iter_episode_events(episode_id)]
        provenance = MemoryProvenance(
            suite_id=SuiteId(str(spec.get("suite_id", "cann_bench"))),
            instance_id=InstanceId(instance_id),
            episode_id=episode_id,
            event_range=(min(seqs), max(seqs)) if seqs else (0, 0),
            outcome_ref=None,
        )
        materialization = materialize_commands(
            commands,
            embedder=provider,
            index_version=index_version,
            artifact_store=artifacts,
            provenance=provenance,
            existing_memory_ids={str(item.memory_id) for item in view.entries},
        )
        terminal = json.loads(drafts[0].payload_text).get("terminal", {})
        entry.update(
            {
                "status": "backfilled" if not dry_run else "would_backfill",
                "confidence": terminal.get("confidence"),
                "cause": terminal.get("cause"),
                "memory_ids": [str(item.memory_id) for item in materialization.entries],
            }
        )
        if dry_run:
            continue
        with store.transaction("budget_backfill") as txn:
            txn.append_event(
                Event(
                    event_id=EventId(new_id()),
                    operation_id=OperationId(
                        f"backfill:budget-terminal:{episode_id}:drafted:{nonce}"
                    ),
                    event_type=EventType.MEMORY_DRAFTED,
                    run_id=run_id,
                    episode_id=episode_id,
                    wall_time=_wall_time(),
                    payload={
                        "budget_backfill": True,
                        "drafts": [draft.model_dump(mode="json") for draft in drafts],
                    },
                )
            )
            txn.append_event(
                Event(
                    event_id=EventId(new_id()),
                    operation_id=OperationId(
                        f"backfill:budget-terminal:{episode_id}:planned:{nonce}"
                    ),
                    event_type=EventType.ORGANIZATION_PLANNED,
                    run_id=run_id,
                    episode_id=episode_id,
                    wall_time=_wall_time(),
                    payload={
                        "budget_backfill": True,
                        "commands": [cmd.model_dump(mode="json") for cmd in commands],
                    },
                )
            )
            for ref in materialization.artifacts:
                txn.register_artifact(ref)
            txn.commit_memories(
                run_id=run_id,
                episode_id=episode_id,
                operation_id=OperationId(f"backfill:budget-terminal:{episode_id}:commit:{nonce}"),
                wall_time=_wall_time(),
                entries=materialization.entries,
                retrieval_keys=materialization.retrieval_keys,
                embeddings=materialization.embeddings,
                relations=materialization.relations,
                status_changes=materialization.status_changes,
            )
        existing_episode_ids.add(episode_id)
    report["backfilled"] = sum(
        1 for item in report["episodes"] if item.get("status") == "backfilled"
    )
    store.close()
    return report


class _BackfillNoToolGateway:
    """No-tool boundary for backfill reflection calls (engine parity)."""

    def call(self, name: str, arguments: dict[str, Any], *, call_id: str) -> str:
        raise RuntimeError(f"backfill reflection attempted undeclared tool {name!r}")


def _append_reflection_event(
    store: Any,
    *,
    event_type: Any,
    op_suffix: str,
    nonce: str,
    run_id: str,
    episode_id: str,
    payload: dict[str, Any],
) -> None:
    from memrl.domain.base import new_id
    from memrl.domain.events import Event, EventId, OperationId

    with store.transaction("budget_backfill_reflection") as txn:
        txn.append_event(
            Event(
                event_id=EventId(new_id()),
                operation_id=OperationId(
                    f"backfill:budget-reflection:{episode_id}:{op_suffix}:{nonce}"
                ),
                event_type=event_type,
                run_id=run_id,
                episode_id=episode_id,
                wall_time=_wall_time(),
                payload={"budget_backfill": True, **payload},
            )
        )


def _run_backfill_reflection(
    *,
    runtime: Any,
    prompt: Any,
    store: Any,
    artifacts: Any,
    run_id: str,
    episode_id: str,
    workspace_root: Path | None,
    seed: int,
    nonce: str,
) -> Any:
    """One no-tool budget reflection call with engine-parity raw evidence.

    Mirrors ``EpisodeRunner._run_memory_reflection``: assembled-request
    artifact, per-attempt raw provider request/response artifacts, one
    FINISHED result artifact — all registered in the run's CAS and event
    store with ``budget_backfill`` markers, so backfilled capsules carry
    the same auditable reflection evidence as live ones.
    """
    from memrl.contracts.memory import MemoryReflectionResult
    from memrl.contracts.runtime import (
        AgentMessage,
        AgentRunRequest,
        Budget,
        FinishedPayload,
        ProviderRawRequestPayload,
        ProviderRawResponsePayload,
        RuntimeEventKind,
    )
    from memrl.domain.base import canonical_json
    from memrl.domain.events import EventType
    from memrl.engine.runner import (
        MEMORY_REFLECTION_REQUEST_SCHEMA,
        MEMORY_REFLECTION_RESULT_SCHEMA,
        PROVIDER_RAW_REQUEST_SCHEMA,
        PROVIDER_RAW_RESPONSE_SCHEMA,
    )

    # The worker must run from a WRITABLE directory: a sealed run workspace
    # (0400/0500 after a stop) kills the session on startup (BrokenPipe).
    workspace = str(workspace_root) if workspace_root is not None else "."
    request = AgentRunRequest(
        episode_id=f"{episode_id}:backfill-reflection",
        messages=[
            AgentMessage(role="system", content=prompt.system_prompt),
            AgentMessage(role="user", content=prompt.user_prompt),
        ],
        resource_refs=[],
        workspace_path=workspace,
        memory_context=None,
        tools=[],
        budget=Budget(),
        seed=seed,
    )
    assembled_ref = artifacts.put_text(
        canonical_json(request),
        mime="application/json",
        producer="budget_backfill",
        schema=MEMORY_REFLECTION_REQUEST_SCHEMA,
    )
    with store.transaction("budget_backfill_reflection") as txn:
        txn.register_artifact(assembled_ref)
    _append_reflection_event(
        store,
        event_type=EventType.MEMORY_REFLECTION_REQUEST_RAW,
        op_suffix="request",
        run_id=run_id,
        episode_id=episode_id,
        nonce=nonce,
        payload={
            "purpose": "assembled_memory_reflection_request",
            "artifact_sha256": assembled_ref.sha256,
        },
    )

    raw_request_hashes: list[str] = []
    raw_response_hashes: list[str] = []
    response_counters: dict[str, int] = {}
    result: Any = None
    result_ref: Any = None
    finished_count = 0
    message_count = 0
    for event in runtime.run(request, _BackfillNoToolGateway()):
        kind = event.kind
        if kind is RuntimeEventKind.PROVIDER_RAW_REQUEST:
            raw_request = ProviderRawRequestPayload.model_validate(event.payload)
            ref = artifacts.put(
                raw_request.body_bytes(),
                mime="application/json",
                producer="budget_backfill",
                schema=PROVIDER_RAW_REQUEST_SCHEMA,
            )
            with store.transaction("budget_backfill_reflection") as txn:
                txn.register_artifact(ref)
            raw_request_hashes.append(ref.sha256)
            _append_reflection_event(
                store,
                event_type=EventType.MEMORY_REFLECTION_REQUEST_RAW,
                op_suffix=f"raw-request:{raw_request.request_id}:{raw_request.attempt}",
                run_id=run_id,
                episode_id=episode_id,
                nonce=nonce,
                payload={
                    "purpose": "provider_raw_memory_reflection_request",
                    "request_id": raw_request.request_id,
                    "attempt": raw_request.attempt,
                    "artifact_sha256": ref.sha256,
                },
            )
        elif kind is RuntimeEventKind.PROVIDER_RAW_RESPONSE:
            raw_response = ProviderRawResponsePayload.model_validate(event.payload)
            chunk_index = response_counters.get(raw_response.request_id, 0)
            response_counters[raw_response.request_id] = chunk_index + 1
            ref = artifacts.put(
                raw_response.body_bytes(),
                mime="application/json",
                producer="budget_backfill",
                schema=PROVIDER_RAW_RESPONSE_SCHEMA,
            )
            with store.transaction("budget_backfill_reflection") as txn:
                txn.register_artifact(ref)
            raw_response_hashes.append(ref.sha256)
            _append_reflection_event(
                store,
                event_type=EventType.MEMORY_REFLECTION_RESPONSE_RAW,
                op_suffix=(
                    f"raw-response:{raw_response.request_id}:{raw_response.attempt}:{chunk_index}"
                ),
                run_id=run_id,
                episode_id=episode_id,
                nonce=nonce,
                payload={
                    "request_id": raw_response.request_id,
                    "attempt": raw_response.attempt,
                    "status": raw_response.status,
                    "final": raw_response.final,
                    "artifact_sha256": ref.sha256,
                },
            )
        elif kind is RuntimeEventKind.MESSAGE:
            message_count += 1
            _append_reflection_event(
                store,
                event_type=EventType.MEMORY_REFLECTION_MESSAGE,
                op_suffix=f"message:{message_count}",
                run_id=run_id,
                episode_id=episode_id,
                nonce=nonce,
                payload={"message": event.payload.get("message")},
            )
        elif kind is RuntimeEventKind.FINISHED:
            finished = FinishedPayload.model_validate(event.payload)
            finished_count += 1
            result = finished.result
            result_ref = artifacts.put_text(
                canonical_json(result),
                mime="application/json",
                producer="budget_backfill",
                schema=MEMORY_REFLECTION_RESULT_SCHEMA,
            )
            with store.transaction("budget_backfill_reflection") as txn:
                txn.register_artifact(result_ref)
            _append_reflection_event(
                store,
                event_type=EventType.MEMORY_REFLECTION_FINISHED,
                op_suffix="finished",
                run_id=run_id,
                episode_id=episode_id,
                nonce=nonce,
                payload={
                    "finish_reason": result.finish_reason,
                    "num_turns": result.num_turns,
                    "artifact_sha256": result_ref.sha256,
                },
            )
        elif kind in (RuntimeEventKind.TOOL_REQUEST, RuntimeEventKind.TOOL_RESULT):
            raise RuntimeError("backfill reflection attempted a tool call")
        elif kind is RuntimeEventKind.ERROR:
            raise RuntimeError(f"backfill reflection runtime error: {event.payload.get('message')}")
    if result is None or result_ref is None or finished_count != 1:
        raise RuntimeError(f"backfill reflection expected one FINISHED event, got {finished_count}")
    if not raw_request_hashes or not raw_response_hashes:
        raise RuntimeError("backfill reflection is missing raw provider transport")
    manifest = runtime.manifest
    return MemoryReflectionResult(
        final_text=result.final_text,
        runtime_plugin_id=manifest.plugin_id,
        runtime_plugin_version=manifest.version,
        assembled_request_artifact=assembled_ref.sha256,
        raw_request_artifacts=raw_request_hashes,
        raw_response_artifacts=raw_response_hashes,
        result_artifact=result_ref.sha256,
    )


def _resolve_embedder(registry_path: Path, credential_source_dir: Path, deployment_id: str) -> Any:
    """Build the campaign's OpenAI relay embedder from the resource registry.

    The registry entry hash becomes the embedder ``model_version``, so
    backfilled embeddings stay index-compatible with the run's existing
    vectors.
    """
    from memrl.experiment.resources import load_resource_registry, resolve_embedding_deployment
    from memrl.memory.openai_embeddings import OpenAiEmbeddingProvider
    from memrl.runtimes import CredentialBroker

    loaded = load_resource_registry(registry_path)
    resolved = resolve_embedding_deployment(loaded, deployment_id)
    return OpenAiEmbeddingProvider.from_resolved_deployment(
        resolved, credential_broker=CredentialBroker(credential_source_dir)
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", required=True, type=Path, help="events.sqlite path")
    parser.add_argument(
        "--evidence-dir", required=True, type=Path, help="run evidence dir (trajectories)"
    )
    parser.add_argument(
        "--credential-source-dir", type=Path, default=None, help="credential directory"
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=None,
        help="experiment resource registry (configs/experiment-resources.v1.json)",
    )
    parser.add_argument("--embedding-deployment-id", default=None)
    parser.add_argument("--arm-id", default="C")
    parser.add_argument("--index-version", default="exact_v1")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--reflection-runtime",
        default=None,
        choices=[None, "pilot"],
        help="build the campaign reflection runtime via the pilot module "
        "(requires --worker, --reflection-deployment-id, "
        "--reflection-credential-id, --workspace-root)",
    )
    parser.add_argument("--worker", type=Path, default=None, help="ts-worker dist/worker.js")
    parser.add_argument("--reflection-deployment-id", default=None)
    parser.add_argument("--reflection-thinking", default="on", choices=["on", "off"])
    parser.add_argument("--reflection-max-tokens", type=int, default=131072)
    parser.add_argument("--workspace-root", type=Path, default=None)
    parser.add_argument("--agent-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=20260818)
    args = parser.parse_args(argv)
    reflection_runtime_factory = None
    if args.reflection_runtime == "pilot":

        def reflection_runtime_factory() -> Any:
            return _build_pilot_reflection_runtime(args)

    report = run_backfill(
        events_path=args.events,
        evidence_dir=args.evidence_dir,
        registry_path=args.registry,
        credential_source_dir=args.credential_source_dir,
        embedding_deployment_id=args.embedding_deployment_id,
        arm_id=args.arm_id,
        index_version=args.index_version,
        dry_run=args.dry_run,
        reflection_runtime_factory=reflection_runtime_factory,
        workspace_root=args.workspace_root,
        seed=args.seed,
    )
    json.dump(report, sys.stdout, ensure_ascii=False, indent=1)
    print()
    return 0


def _build_pilot_reflection_runtime(args: Any) -> Any:
    """Build the campaign's Pi reflection runtime via the pilot module.

    Requires the CLI wrapper's directory (plugins/task-cann-bench) on
    sys.path so the pilot module resolves; the wrapper does this before
    importing us.
    """
    for name, value in (
        ("--worker", args.worker),
        ("--registry", args.registry),
        ("--reflection-deployment-id", args.reflection_deployment_id),
        ("--credential-source-dir", args.credential_source_dir),
        ("--workspace-root", args.workspace_root),
    ):
        if value is None:
            raise SystemExit(f"{name} is required with --reflection-runtime pilot")
    import tempfile

    pilot = __import__("run_qwen_cann_abc_pilot")
    from memrl.experiment.resources import load_resource_registry, resolve_deployment
    from memrl.runtimes import CredentialBroker
    from memrl.runtimes.pi_sdk import PiSdkAgentRuntime, PiSdkRuntimeConfig

    # The registry spec owns endpoint and credential identity; resolving it
    # here also fails fast on an unknown deployment id.
    resolved = resolve_deployment(
        load_resource_registry(args.registry), args.reflection_deployment_id
    )
    profile = pilot.pilot_profile(
        resolved.spec.credential_id,
        thinking=args.reflection_thinking == "on",
        max_tokens=args.reflection_max_tokens,
        endpoint=resolved.spec.endpoint,
        deployment_id=args.reflection_deployment_id,
    )
    # A fresh agent directory per runtime: PiSdkAgentRuntime removes its
    # agent_dir at close, so a shared dir breaks every call after the first.
    base = args.agent_dir if args.agent_dir is not None else Path(tempfile.gettempdir())
    agent_dir = Path(tempfile.mkdtemp(prefix="budget-reflection-", dir=str(base)))
    return PiSdkAgentRuntime(
        PiSdkRuntimeConfig(
            worker_command=["node", str(Path(args.worker).resolve())],
            agent_dir=Path(agent_dir),
            cwd=Path(args.agent_dir).resolve()
            if args.agent_dir
            else Path(args.workspace_root).resolve(),
            system_instruction=pilot.REFLECTION_RUNTIME_INSTRUCTION,
            openai_profile=profile,
        ),
        credential_broker=CredentialBroker(Path(args.credential_source_dir)),
    )


if __name__ == "__main__":
    raise SystemExit(main())
