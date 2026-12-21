"""Checksum-verified initialization of an independent recovery Memory bank."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from memrl.contracts.memory import MemoryCredit
from memrl.domain.base import DOMAIN_SCHEMA_VERSION, canonical_json
from memrl.domain.episode import EpisodeStatus
from memrl.domain.events import EventEnvelope, EventType, OperationId
from memrl.domain.memory import (
    ContentHash,
    EmbeddingRef,
    Lineage,
    MemoryEntry,
    MemoryId,
    MemoryRelation,
    MemoryStatusProjection,
    RetrievalKey,
    RetrievalKeyId,
    UtilityEstimate,
)
from memrl.memory.index import ExactIndexConfig
from memrl.storage.artifact_store import FilesystemArtifactStore
from memrl.storage.export import EVENTS_FILE, MANIFEST_FILE, replay_export
from memrl.storage.payloads import (
    EmbeddingPayload,
    MemoriesCommittedPayload,
    MemoryBankSeededPayload,
    RecoveryCheckpointDeltaPayload,
    UtilitiesUpdatedPayload,
)
from memrl.storage.projection import ProjectionSnapshot
from memrl.storage.sqlite_store import SQLiteEventStore


class MemorySeedError(ValueError):
    """A checkpoint cannot safely initialize the requested recovery bank."""


@dataclass(frozen=True)
class RecoveryDeltaAcceptance:
    """Hash-pinned acceptance authority for one immutable recovery Run."""

    evidence_root: Path
    expected_evidence_ledger_hash: str
    attestation_path: Path
    expected_attestation_hash: str

    def __post_init__(self) -> None:
        for label, value in (
            ("evidence ledger", self.expected_evidence_ledger_hash),
            ("acceptance attestation", self.expected_attestation_hash),
        ):
            if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
                raise MemorySeedError(f"{label} hash must be lowercase sha256")


@dataclass(frozen=True)
class CheckpointMemoryDelta:
    """One accepted recovery checkpoint whose learning delta is replayed."""

    checkpoint_dir: Path
    source_artifact_root: Path
    expected_manifest_hash: str
    acceptance: RecoveryDeltaAcceptance


@dataclass(frozen=True)
class MemoryUtilityRebaseConfig:
    """Utility rule required to replay Recovery Credit on a newer formal Q."""

    alpha: float
    initial_value: float
    learner_id: str = "monte_carlo"
    learner_version: str = "v1"
    context_key: str = "global"

    def __post_init__(self) -> None:
        if not 0.0 <= self.alpha <= 1.0 or not math.isfinite(self.initial_value):
            raise MemorySeedError("invalid recovery Utility rebase configuration")
        if not self.learner_id or not self.learner_version or not self.context_key:
            raise MemorySeedError("recovery Utility identity must be non-empty")


@dataclass(frozen=True)
class CheckpointMemorySeed:
    """Immutable formal base plus ordered accepted recovery deltas."""

    checkpoint_dir: Path
    source_artifact_root: Path
    expected_manifest_hash: str
    recovery_deltas: tuple[CheckpointMemoryDelta, ...] = ()
    utility_rebase: MemoryUtilityRebaseConfig | None = None

    def __post_init__(self) -> None:
        if self.recovery_deltas and self.utility_rebase is None:
            raise MemorySeedError("recovery deltas require a Utility rebase configuration")

    @property
    def contract_hash(self) -> str:
        """Bind resume/provenance to the ordered multi-parent rebase contract."""
        if not self.recovery_deltas:
            return self.expected_manifest_hash
        assert self.utility_rebase is not None
        return _sha256(
            canonical_json(
                {
                    "component_id": "checkpoint_memory_rebase_v3",
                    "formal_manifest_hash": self.expected_manifest_hash,
                    "recovery_manifest_hashes": [
                        item.expected_manifest_hash for item in self.recovery_deltas
                    ],
                    "recovery_acceptance_hashes": [
                        {
                            "evidence_ledger": item.acceptance.expected_evidence_ledger_hash,
                            "attestation": item.acceptance.expected_attestation_hash,
                        }
                        for item in self.recovery_deltas
                    ],
                    "utility": {
                        "alpha": self.utility_rebase.alpha,
                        "initial_value": self.utility_rebase.initial_value,
                        "learner_id": self.utility_rebase.learner_id,
                        "learner_version": self.utility_rebase.learner_version,
                        "context_key": self.utility_rebase.context_key,
                    },
                }
            ).encode("utf-8")
        )


@dataclass(frozen=True)
class MemorySeedResult:
    """Auditable result of one idempotent Memory-bank initialization."""

    source_run_id: str
    source_checkpoint_id: str
    source_checkpoint_manifest_hash: str
    source_up_to_seq: int
    target_run_id: str
    memory_count: int
    retrieval_key_count: int
    utility_count: int
    seed_contract_hash: str
    recovery_checkpoint_manifest_hashes: tuple[str, ...] = ()


def _existing_seed_result(
    *, store: SQLiteEventStore, run_id: str, seed: CheckpointMemorySeed
) -> MemorySeedResult | None:
    """Return an existing identical seed, and fail closed on contract drift."""
    operation_id = OperationId(f"run:{run_id}:memory-seed")
    if not store.has_operation(operation_id):
        return None
    seed_envelopes = [
        envelope
        for envelope in store.iter_events()
        if envelope.event.run_id == run_id
        and envelope.event.operation_id == operation_id
        and envelope.event_type is EventType.MEMORY_BANK_SEEDED
    ]
    if len(seed_envelopes) != 1:
        raise MemorySeedError("existing Memory seed operation has no unique canonical event")
    payload = MemoryBankSeededPayload.model_validate_json(
        canonical_json(seed_envelopes[0].event.payload)
    )
    existing_contract_hash = payload.seed_contract_hash or payload.source_checkpoint_manifest_hash
    if existing_contract_hash != seed.contract_hash:
        raise MemorySeedError(
            "existing Memory seed contract differs from the requested rebase contract"
        )
    if payload.target_namespace != run_id:
        raise MemorySeedError("existing Memory seed target differs from the requested Run")
    return MemorySeedResult(
        source_run_id=payload.source_run_id,
        source_checkpoint_id=payload.source_checkpoint_id,
        source_checkpoint_manifest_hash=payload.source_checkpoint_manifest_hash,
        source_up_to_seq=payload.source_up_to_seq,
        target_run_id=run_id,
        memory_count=len(payload.entries),
        retrieval_key_count=len(payload.retrieval_keys),
        utility_count=len(payload.utilities),
        seed_contract_hash=existing_contract_hash,
        recovery_checkpoint_manifest_hashes=tuple(
            item.source_checkpoint_manifest_hash for item in payload.recovery_deltas
        ),
    )


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _remapped_memory_id(entry: MemoryEntry, target_namespace: str) -> MemoryId:
    content_hash = _sha256(
        canonical_json(
            {
                "schema_version": DOMAIN_SCHEMA_VERSION,
                "kind": entry.kind.value,
                "namespace": target_namespace,
                "payload_ref": entry.payload_ref,
                "searchable_view_ref": entry.searchable_view_ref,
                "renderable_view_ref": entry.renderable_view_ref,
            }
        ).encode("utf-8")
    )
    return MemoryId(content_hash)


def _remapped_key_id(
    *, memory_id: MemoryId, key_type: str, index_version: str, embedding_ref: str | None
) -> RetrievalKeyId:
    return RetrievalKeyId(
        _sha256(
            canonical_json(
                ["retrieval-key", str(memory_id), key_type, index_version, embedding_ref]
            ).encode("utf-8")
        )
    )


def _mapped_ids(values: list[MemoryId], id_map: dict[str, MemoryId]) -> list[MemoryId]:
    missing = sorted(str(value) for value in values if str(value) not in id_map)
    if missing:
        raise MemorySeedError(f"seed lineage references excluded memories: {missing}")
    return [id_map[str(value)] for value in values]


@dataclass(frozen=True)
class _VerifiedCheckpoint:
    checkpoint_dir: Path
    artifacts: FilesystemArtifactStore
    manifest_hash: str
    source_run_id: str
    checkpoint_id: str
    up_to_seq: int
    snapshot: ProjectionSnapshot
    envelopes: tuple[EventEnvelope, ...]


def _verify_checkpoint(
    *, checkpoint_dir: Path, source_artifact_root: Path, expected_manifest_hash: str
) -> _VerifiedCheckpoint:
    resolved_checkpoint = checkpoint_dir.resolve(strict=True)
    resolved_artifacts = source_artifact_root.resolve(strict=True)
    if not resolved_checkpoint.is_dir() or not resolved_artifacts.is_dir():
        raise MemorySeedError("checkpoint and source Artifact root must be directories")
    manifest_bytes = (resolved_checkpoint / MANIFEST_FILE).read_bytes()
    manifest_hash = _sha256(manifest_bytes)
    if manifest_hash != expected_manifest_hash:
        raise MemorySeedError(
            f"memory seed manifest hash mismatch: {manifest_hash} != {expected_manifest_hash}"
        )
    manifest = json.loads(manifest_bytes)
    source_run_id = str(manifest.get("run_id", ""))
    checkpoint_id = str(manifest.get("checkpoint_id", ""))
    up_to_seq = int(manifest.get("up_to_seq", -1))
    if not source_run_id or not checkpoint_id or up_to_seq < 0:
        raise MemorySeedError("memory seed manifest is missing its canonical source identity")
    snapshot = replay_export(resolved_checkpoint)
    envelopes = tuple(
        EventEnvelope.model_validate_json(line)
        for line in (resolved_checkpoint / EVENTS_FILE).read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    if envelopes and envelopes[-1].seq != up_to_seq:
        raise MemorySeedError("checkpoint event range differs from its manifest")
    return _VerifiedCheckpoint(
        checkpoint_dir=resolved_checkpoint,
        artifacts=FilesystemArtifactStore(resolved_artifacts),
        manifest_hash=manifest_hash,
        source_run_id=source_run_id,
        checkpoint_id=checkpoint_id,
        up_to_seq=up_to_seq,
        snapshot=snapshot,
        envelopes=envelopes,
    )


def _verify_sealed_evidence(root: Path, expected_ledger_hash: str) -> Path:
    resolved = root.resolve(strict=True)
    if not resolved.is_dir() or root.is_symlink():
        raise MemorySeedError("recovery evidence root must be a real directory")
    ledger_path = resolved / "SHA256SUMS"
    self_digest_path = resolved / "SHA256SUMS.sha256"
    if (
        ledger_path.is_symlink()
        or self_digest_path.is_symlink()
        or not ledger_path.is_file()
        or not self_digest_path.is_file()
    ):
        raise MemorySeedError("recovery evidence is missing its immutable seal")
    ledger_bytes = ledger_path.read_bytes()
    actual_ledger_hash = _sha256(ledger_bytes)
    if actual_ledger_hash != expected_ledger_hash:
        raise MemorySeedError(
            "recovery evidence ledger hash mismatch: "
            f"{actual_ledger_hash} != {expected_ledger_hash}"
        )
    if self_digest_path.read_text(encoding="utf-8") != (f"{expected_ledger_hash}  SHA256SUMS\n"):
        raise MemorySeedError("recovery evidence self-digest mismatch")

    listed: dict[str, str] = {}
    for line in ledger_bytes.decode("utf-8").splitlines():
        if not line:
            continue
        try:
            expected, relative = line.split("  ", 1)
        except ValueError as exc:
            raise MemorySeedError("malformed recovery evidence ledger") from exc
        if (
            len(expected) != 64
            or any(character not in "0123456789abcdef" for character in expected)
            or not relative
            or relative in listed
        ):
            raise MemorySeedError("invalid recovery evidence ledger entry")
        listed[relative] = expected

    actual: set[str] = set()
    for path in resolved.rglob("*"):
        if path.is_symlink():
            raise MemorySeedError("recovery evidence contains a symlink")
        if path.is_file() and path.name not in {"SHA256SUMS", "SHA256SUMS.sha256"}:
            actual.add(path.relative_to(resolved).as_posix())
    if set(listed) != actual:
        raise MemorySeedError("recovery evidence file set differs from its ledger")
    for relative, expected in listed.items():
        if _sha256((resolved / relative).read_bytes()) != expected:
            raise MemorySeedError(f"recovery evidence file hash mismatch: {relative}")
    return resolved


def _verify_recovery_acceptance(
    *, delta: CheckpointMemoryDelta, checkpoint: _VerifiedCheckpoint
) -> None:
    authority = delta.acceptance
    evidence_root = _verify_sealed_evidence(
        authority.evidence_root, authority.expected_evidence_ledger_hash
    )
    for label, path in (
        ("checkpoint", checkpoint.checkpoint_dir),
        ("Artifact root", checkpoint.artifacts.root),
    ):
        if not path.is_relative_to(evidence_root):
            raise MemorySeedError(f"recovery {label} is outside its sealed evidence root")

    acceptance_path = evidence_root / "acceptance.json"
    summary_path = evidence_root / "summary.json"
    if not acceptance_path.is_file() or not summary_path.is_file():
        raise MemorySeedError("recovery evidence is missing acceptance.json or summary.json")
    acceptance = json.loads(acceptance_path.read_bytes())
    summary = json.loads(summary_path.read_bytes())
    if acceptance.get("mechanism_accepted") is not True or acceptance.get("failures") not in (
        [],
        None,
    ):
        raise MemorySeedError("recovery mechanism was not accepted")
    summary_mechanism = summary.get("acceptance", {}).get("mechanism_accepted")
    if summary_mechanism is not True:
        raise MemorySeedError("recovery summary does not preserve mechanism acceptance")

    attestation_path = authority.attestation_path.resolve(strict=True)
    if authority.attestation_path.is_symlink() or not attestation_path.is_file():
        raise MemorySeedError("recovery acceptance attestation must be a regular file")
    attestation_bytes = attestation_path.read_bytes()
    actual_attestation_hash = _sha256(attestation_bytes)
    if actual_attestation_hash != authority.expected_attestation_hash:
        raise MemorySeedError(
            "recovery acceptance attestation hash mismatch: "
            f"{actual_attestation_hash} != {authority.expected_attestation_hash}"
        )
    attestation = json.loads(attestation_bytes)

    source_episodes = sorted(
        (
            episode
            for episode in checkpoint.snapshot.episodes.values()
            if episode.spec.run_id == checkpoint.source_run_id
        ),
        key=lambda episode: str(episode.episode_id),
    )
    if not source_episodes:
        raise MemorySeedError("recovery checkpoint has no source-Run Episodes")
    permitted_statuses = {EpisodeStatus.COMPLETE, EpisodeStatus.EFFECTIVE_FAILURE}
    if any(episode.status not in permitted_statuses for episode in source_episodes):
        raise MemorySeedError("recovery checkpoint contains an unaccepted Episode terminal state")
    complete_log_episodes = {
        str(envelope.event.episode_id)
        for envelope in checkpoint.envelopes
        if envelope.event_type is EventType.LOG_COMPLETENESS_VALIDATED
        and envelope.event.payload.get("ok") is True
        and envelope.event.episode_id is not None
    }
    expected_episode_ids = {str(episode.episode_id) for episode in source_episodes}
    if not expected_episode_ids.issubset(complete_log_episodes):
        raise MemorySeedError("recovery checkpoint contains an Episode without complete logs")
    terminal_statuses = sorted({episode.status.value for episode in source_episodes})

    expected_attestation = {
        "schema_version": 1,
        "accepted": True,
        "source_run_id": checkpoint.source_run_id,
        "source_checkpoint_manifest_hash": checkpoint.manifest_hash,
        "source_evidence_ledger_hash": authority.expected_evidence_ledger_hash,
        "mechanism_accepted": True,
        "task_terminal_statuses": terminal_statuses,
        "replay_valid": True,
        "checksum_valid": True,
        "scanner_blocking": False,
        "no_process_leak": True,
    }
    for key, expected in expected_attestation.items():
        if attestation.get(key) != expected:
            raise MemorySeedError(f"recovery acceptance attestation mismatch: {key}")
    basis = attestation.get("acceptance_basis")
    if basis == "sealed_run":
        if summary.get("passed") is not True or summary.get("failure") is not None:
            raise MemorySeedError("sealed recovery Run did not pass")
    elif basis == "observe_only_revalidation":
        failure = summary.get("failure")
        scanner_only = isinstance(failure, str) and failure.startswith("scanner:")
        if summary.get("passed") is not False or not scanner_only:
            raise MemorySeedError("observe-only revalidation is not limited to scanner rejection")
    else:
        raise MemorySeedError("unknown recovery acceptance basis")


def _entry_identity(entry: MemoryEntry) -> str:
    """Namespace-independent immutable content identity used across rebases."""
    return _sha256(
        canonical_json(
            {
                "kind": entry.kind.value,
                "payload_ref": entry.payload_ref,
                "searchable_view_ref": entry.searchable_view_ref,
                "renderable_view_ref": entry.renderable_view_ref,
            }
        ).encode("utf-8")
    )


def _utility_key(estimate: UtilityEstimate, memory_id: MemoryId | None = None) -> tuple[str, ...]:
    return (
        str(memory_id if memory_id is not None else estimate.memory_id),
        estimate.learner_id,
        estimate.learner_version,
        estimate.context_key,
    )


def _record_entry_artifacts(
    owners: dict[str, FilesystemArtifactStore],
    entry: MemoryEntry,
    source: FilesystemArtifactStore,
) -> None:
    for digest in (entry.payload_ref, entry.searchable_view_ref, entry.renderable_view_ref):
        owners.setdefault(digest, source)


def _validate_and_add_embedding(
    *,
    embeddings: dict[str, EmbeddingPayload],
    persisted: tuple[EmbeddingRef, list[float]] | None,
    embedding_ref: str,
    index_version: str,
    index_config: ExactIndexConfig,
) -> None:
    if persisted is None:
        raise MemorySeedError(f"seed key has missing embedding: {embedding_ref}")
    embedding_ref_model, vector = persisted
    expected_identity = (
        index_config.model_id,
        index_config.model_version,
        index_config.dimension,
        index_config.dtype,
    )
    actual_identity = (
        embedding_ref_model.model_id,
        embedding_ref_model.model_version,
        embedding_ref_model.dimension,
        embedding_ref_model.dtype,
    )
    if actual_identity != expected_identity:
        raise MemorySeedError(
            f"seed embedding identity mismatch: {actual_identity} != {expected_identity}"
        )
    candidate = EmbeddingPayload(
        ref=embedding_ref_model.model_copy(update={"created_seq": 0}),
        index_version=index_version,
        vector=vector,
    )
    previous = embeddings.get(embedding_ref)
    if previous is not None and previous != candidate:
        raise MemorySeedError(f"conflicting rebased embedding: {embedding_ref}")
    embeddings[embedding_ref] = candidate


def _apply_rebased_checkpoint_memory_seed(
    *,
    store: SQLiteEventStore,
    artifacts: FilesystemArtifactStore,
    run_id: str,
    index_config: ExactIndexConfig,
    seed: CheckpointMemorySeed,
    wall_time: datetime,
) -> MemorySeedResult:
    """Seed latest formal state and replay ordered recovery learning exactly once."""
    assert seed.utility_rebase is not None
    utility_cfg = seed.utility_rebase
    formal = _verify_checkpoint(
        checkpoint_dir=seed.checkpoint_dir,
        source_artifact_root=seed.source_artifact_root,
        expected_manifest_hash=seed.expected_manifest_hash,
    )
    overlays: list[_VerifiedCheckpoint] = []
    for item in seed.recovery_deltas:
        overlay = _verify_checkpoint(
            checkpoint_dir=item.checkpoint_dir,
            source_artifact_root=item.source_artifact_root,
            expected_manifest_hash=item.expected_manifest_hash,
        )
        _verify_recovery_acceptance(delta=item, checkpoint=overlay)
        overlays.append(overlay)
    source_entries = sorted(
        (
            entry
            for entry in formal.snapshot.memory_entries.values()
            if entry.namespace == formal.source_run_id
        ),
        key=lambda item: str(item.memory_id),
    )
    if not source_entries:
        raise MemorySeedError("formal rebase checkpoint has no source-Run Memory projection")

    entries_by_identity: dict[str, MemoryEntry] = {}
    id_map = {str(entry.memory_id): _remapped_memory_id(entry, run_id) for entry in source_entries}
    artifact_owners: dict[str, FilesystemArtifactStore] = {}
    for entry in source_entries:
        mapped_entry = entry.model_copy(
            update={
                "memory_id": id_map[str(entry.memory_id)],
                "namespace": run_id,
                "lineage": Lineage(
                    derived_from=_mapped_ids(entry.lineage.derived_from, id_map),
                    supersedes=_mapped_ids(entry.lineage.supersedes, id_map),
                    merged_from=_mapped_ids(entry.lineage.merged_from, id_map),
                ),
                "created_seq": 0,
                "content_hash": ContentHash(str(id_map[str(entry.memory_id)])),
            }
        )
        entries_by_identity[_entry_identity(entry)] = mapped_entry
        _record_entry_artifacts(artifact_owners, entry, formal.artifacts)

    embeddings: dict[str, EmbeddingPayload] = {}
    keys: dict[str, RetrievalKey] = {}
    for key in sorted(
        formal.snapshot.retrieval_keys.values(), key=lambda item: str(item.retrieval_key_id)
    ):
        if str(key.memory_id) not in id_map or key.namespace != formal.source_run_id:
            continue
        if key.index_version != index_config.index_version:
            raise MemorySeedError(
                f"seed retrieval index version mismatch: {key.index_version} != "
                f"{index_config.index_version}"
            )
        if key.embedding_ref is not None:
            _validate_and_add_embedding(
                embeddings=embeddings,
                persisted=formal.snapshot.embeddings.get(key.embedding_ref),
                embedding_ref=key.embedding_ref,
                index_version=key.index_version,
                index_config=index_config,
            )
        key_memory_id = id_map[str(key.memory_id)]
        mapped_key = key.model_copy(
            update={
                "retrieval_key_id": _remapped_key_id(
                    memory_id=key_memory_id,
                    key_type=key.key_type,
                    index_version=key.index_version,
                    embedding_ref=key.embedding_ref,
                ),
                "memory_id": key_memory_id,
                "namespace": run_id,
                "created_seq": 0,
            }
        )
        keys[str(mapped_key.retrieval_key_id)] = mapped_key
        if key.text_ref is not None:
            artifact_owners.setdefault(key.text_ref, formal.artifacts)

    relations: dict[tuple[str, str, str], MemoryRelation] = {}
    for relation in formal.snapshot.relations:
        if str(relation.source_id) not in id_map or str(relation.target_id) not in id_map:
            continue
        mapped_relation = relation.model_copy(
            update={
                "source_id": id_map[str(relation.source_id)],
                "target_id": id_map[str(relation.target_id)],
                "created_seq": 0,
            }
        )
        relations[
            (
                str(mapped_relation.source_id),
                mapped_relation.relation,
                str(mapped_relation.target_id),
            )
        ] = mapped_relation

    statuses: dict[str, MemoryStatusProjection] = {}
    for source_id, status_memory_id in sorted(id_map.items()):
        status = formal.snapshot.statuses.get(source_id)
        if status is None:
            raise MemorySeedError(f"formal rebase memory has no lifecycle status: {source_id}")
        statuses[str(status_memory_id)] = status.model_copy(
            update={
                "memory_id": status_memory_id,
                "event_id": "pending-seed-event",
                "updated_seq": 0,
            }
        )

    utilities: dict[tuple[str, ...], UtilityEstimate] = {}
    for utility in formal.snapshot.utilities.values():
        utility_memory_id = id_map.get(str(utility.memory_id))
        if utility_memory_id is None:
            continue
        mapped_utility = utility.model_copy(
            update={"memory_id": utility_memory_id, "updated_seq": 0}
        )
        utilities[_utility_key(mapped_utility)] = mapped_utility

    delta_records: list[RecoveryCheckpointDeltaPayload] = []
    for overlay in overlays:
        seed_events = [
            envelope
            for envelope in overlay.envelopes
            if envelope.event_type is EventType.MEMORY_BANK_SEEDED
        ]
        if len(seed_events) != 1:
            raise MemorySeedError(
                f"recovery checkpoint {overlay.manifest_hash} must contain exactly one seed event"
            )
        seed_event = seed_events[0]
        seed_payload = MemoryBankSeededPayload.model_validate_json(
            canonical_json(seed_event.event.payload)
        )
        if (
            seed_event.event.run_id != overlay.source_run_id
            or seed_payload.target_namespace != overlay.source_run_id
        ):
            raise MemorySeedError("recovery seed target differs from checkpoint source Run")

        overlay_entries = {
            str(entry.memory_id): entry
            for entry in overlay.snapshot.memory_entries.values()
            if entry.namespace == overlay.source_run_id
        }
        seeded_ids = {str(entry.memory_id) for entry in seed_payload.entries}
        if not seeded_ids or not seeded_ids.issubset(overlay_entries):
            raise MemorySeedError("recovery seed event does not match its final Memory projection")
        overlay_id_map: dict[str, MemoryId] = {}
        for source_id in sorted(seeded_ids):
            identity = _entry_identity(overlay_entries[source_id])
            target_entry = entries_by_identity.get(identity)
            if target_entry is None:
                raise MemorySeedError(
                    "latest formal/recovery base is missing an entry required by a recovery delta"
                )
            overlay_id_map[source_id] = target_entry.memory_id

        delta_ids = sorted(set(overlay_entries) - seeded_ids)
        for source_id in delta_ids:
            entry = overlay_entries[source_id]
            identity = _entry_identity(entry)
            target_entry = entries_by_identity.get(identity)
            if target_entry is None:
                target_id = _remapped_memory_id(entry, run_id)
                overlay_id_map[source_id] = target_id
            else:
                overlay_id_map[source_id] = target_entry.memory_id
        for source_id in delta_ids:
            entry = overlay_entries[source_id]
            identity = _entry_identity(entry)
            if identity not in entries_by_identity:
                mapped_delta_entry = entry.model_copy(
                    update={
                        "memory_id": overlay_id_map[source_id],
                        "namespace": run_id,
                        "lineage": Lineage(
                            derived_from=_mapped_ids(entry.lineage.derived_from, overlay_id_map),
                            supersedes=_mapped_ids(entry.lineage.supersedes, overlay_id_map),
                            merged_from=_mapped_ids(entry.lineage.merged_from, overlay_id_map),
                        ),
                        "created_seq": 0,
                        "content_hash": ContentHash(str(overlay_id_map[source_id])),
                    }
                )
                entries_by_identity[identity] = mapped_delta_entry
            _record_entry_artifacts(artifact_owners, entry, overlay.artifacts)

        for key in sorted(
            overlay.snapshot.retrieval_keys.values(), key=lambda item: str(item.retrieval_key_id)
        ):
            source_id = str(key.memory_id)
            if source_id not in delta_ids or key.namespace != overlay.source_run_id:
                continue
            if key.index_version != index_config.index_version:
                raise MemorySeedError(
                    f"recovery retrieval index version mismatch: {key.index_version} != "
                    f"{index_config.index_version}"
                )
            if key.embedding_ref is not None:
                _validate_and_add_embedding(
                    embeddings=embeddings,
                    persisted=overlay.snapshot.embeddings.get(key.embedding_ref),
                    embedding_ref=key.embedding_ref,
                    index_version=key.index_version,
                    index_config=index_config,
                )
            delta_memory_id = overlay_id_map[source_id]
            mapped_key = key.model_copy(
                update={
                    "retrieval_key_id": _remapped_key_id(
                        memory_id=delta_memory_id,
                        key_type=key.key_type,
                        index_version=key.index_version,
                        embedding_ref=key.embedding_ref,
                    ),
                    "memory_id": delta_memory_id,
                    "namespace": run_id,
                    "created_seq": 0,
                }
            )
            previous = keys.get(str(mapped_key.retrieval_key_id))
            if previous is not None and previous != mapped_key:
                raise MemorySeedError(
                    f"conflicting rebased retrieval key: {mapped_key.retrieval_key_id}"
                )
            keys[str(mapped_key.retrieval_key_id)] = mapped_key
            if key.text_ref is not None:
                artifact_owners.setdefault(key.text_ref, overlay.artifacts)

        changed_status_ids: set[str] = set(delta_ids)
        changed_relations: list[MemoryRelation] = []
        pending_credits: dict[str, list[MemoryCredit]] = {}
        source_utilities = {
            _utility_key(item): item.model_copy(update={"updated_seq": 0})
            for item in seed_payload.utilities
        }
        for envelope in overlay.envelopes:
            if envelope.seq <= seed_event.seq:
                continue
            if envelope.event_type is EventType.CREDITS_ASSIGNED:
                episode_id = envelope.event.episode_id
                if episode_id is None or episode_id in pending_credits:
                    raise MemorySeedError("recovery checkpoint has ambiguous Credit ordering")
                pending_credits[episode_id] = [
                    MemoryCredit.model_validate(item)
                    for item in envelope.event.payload.get("credits", [])
                ]
            elif envelope.event_type is EventType.UTILITIES_UPDATED:
                episode_id = envelope.event.episode_id
                credits = pending_credits.pop(str(episode_id), None)
                if credits is None:
                    raise MemorySeedError("recovery Utility update has no preceding Credit event")
                utility_payload = UtilitiesUpdatedPayload.model_validate_json(
                    canonical_json(envelope.event.payload)
                )
                credit_by_id = {str(item.memory_id): item for item in credits}
                if len(credit_by_id) != len(credits) or set(credit_by_id) != {
                    str(item.memory_id) for item in utility_payload.estimates
                }:
                    raise MemorySeedError("recovery Credit and Utility update identities differ")
                for estimate in utility_payload.estimates:
                    source_id = str(estimate.memory_id)
                    target_memory_id = overlay_id_map.get(source_id)
                    if target_memory_id is None:
                        raise MemorySeedError("recovery Utility references an unknown Memory")
                    if (
                        estimate.learner_id != utility_cfg.learner_id
                        or estimate.learner_version != utility_cfg.learner_version
                        or estimate.context_key != utility_cfg.context_key
                    ):
                        raise MemorySeedError(
                            "recovery Utility identity differs from rebase config"
                        )
                    source_key = _utility_key(estimate)
                    source_old = source_utilities.get(source_key)
                    old_value = (
                        utility_cfg.initial_value if source_old is None else source_old.value
                    )
                    old_visits = 0 if source_old is None else source_old.visits
                    credit = credit_by_id[source_id]
                    reward = credit.credit_weight * credit.reward_component
                    expected_value = old_value + utility_cfg.alpha * (reward - old_value)
                    if not math.isclose(estimate.value, expected_value, rel_tol=0.0, abs_tol=1e-12):
                        raise MemorySeedError(
                            "recovery Utility value is not a replayable MC update"
                        )
                    if estimate.visits != old_visits + 1:
                        raise MemorySeedError("recovery Utility visits are not an exact increment")
                    source_utilities[source_key] = estimate.model_copy(update={"updated_seq": 0})

                    target_key = _utility_key(estimate, target_memory_id)
                    target_old = utilities.get(target_key)
                    target_old_value = (
                        utility_cfg.initial_value if target_old is None else target_old.value
                    )
                    target_old_visits = 0 if target_old is None else target_old.visits
                    utilities[target_key] = estimate.model_copy(
                        update={
                            "memory_id": target_memory_id,
                            "value": target_old_value
                            + utility_cfg.alpha * (reward - target_old_value),
                            "visits": target_old_visits + 1,
                            "updated_seq": 0,
                        }
                    )
            elif envelope.event_type is EventType.MEMORIES_COMMITTED:
                memory_payload = MemoriesCommittedPayload.model_validate_json(
                    canonical_json(envelope.event.payload)
                )
                committed_ids = {str(item.memory_id) for item in memory_payload.entries}
                if not committed_ids.issubset(delta_ids):
                    raise MemorySeedError("recovery delta redefines a seeded Memory entry")
                changed_status_ids.update(
                    str(item.memory_id) for item in memory_payload.status_changes
                )
                changed_relations.extend(memory_payload.relations)

        if pending_credits:
            raise MemorySeedError("recovery Credit has no matching Utility update")

        final_source_utilities = {
            _utility_key(item): item.model_copy(update={"updated_seq": 0})
            for item in overlay.snapshot.utilities.values()
            if str(item.memory_id) in overlay_entries
        }
        if source_utilities != final_source_utilities:
            raise MemorySeedError("recovery Utility projection is not explained by replayed Credit")

        for source_id in sorted(changed_status_ids):
            delta_status_memory_id = overlay_id_map.get(source_id)
            status = overlay.snapshot.statuses.get(source_id)
            if delta_status_memory_id is None or status is None:
                raise MemorySeedError("recovery lifecycle delta references an unknown Memory")
            statuses[str(delta_status_memory_id)] = status.model_copy(
                update={
                    "memory_id": delta_status_memory_id,
                    "event_id": "pending-seed-event",
                    "updated_seq": 0,
                }
            )
        for relation in changed_relations:
            if (
                str(relation.source_id) not in overlay_id_map
                or str(relation.target_id) not in overlay_id_map
            ):
                raise MemorySeedError("recovery relation delta references an unknown Memory")
            mapped_delta_relation = relation.model_copy(
                update={
                    "source_id": overlay_id_map[str(relation.source_id)],
                    "target_id": overlay_id_map[str(relation.target_id)],
                    "created_seq": 0,
                }
            )
            relations[
                (
                    str(mapped_delta_relation.source_id),
                    mapped_delta_relation.relation,
                    str(mapped_delta_relation.target_id),
                )
            ] = mapped_delta_relation

        delta_records.append(
            RecoveryCheckpointDeltaPayload(
                source_run_id=overlay.source_run_id,
                source_checkpoint_id=overlay.checkpoint_id,
                source_checkpoint_manifest_hash=overlay.manifest_hash,
                source_up_to_seq=overlay.up_to_seq,
            )
        )

    artifact_blobs: dict[str, bytes] = {}
    for digest, source in sorted(artifact_owners.items()):
        data = source.get(digest)
        source.verify(digest)
        artifact_blobs[digest] = data

    operation_id = f"run:{run_id}:memory-seed"
    if store.list_memory_entries() and not store.has_operation(OperationId(operation_id)):
        raise MemorySeedError("destination Run already contains non-seed Memory")
    artifact_refs = []
    for digest, data in sorted(artifact_blobs.items()):
        ref = artifacts.put(
            data,
            mime="text/plain",
            producer="checkpoint_memory_rebase_v2",
            schema="rebased_memory_view/v2",
        )
        if ref.sha256 != digest:
            raise MemorySeedError(f"copied rebased artifact changed digest: {digest}")
        artifact_refs.append(ref)

    final_entries = sorted(entries_by_identity.values(), key=lambda item: str(item.memory_id))
    final_keys = [keys[key] for key in sorted(keys)]
    final_utilities = [utilities[key] for key in sorted(utilities)]
    with store.transaction("rebase-memory-bank") as txn:
        for ref in artifact_refs:
            txn.register_artifact(ref)
        txn.seed_memory_bank(
            run_id=run_id,
            operation_id=operation_id,
            wall_time=wall_time,
            source_run_id=formal.source_run_id,
            source_checkpoint_id=formal.checkpoint_id,
            source_checkpoint_manifest_hash=formal.manifest_hash,
            source_up_to_seq=formal.up_to_seq,
            source_namespace=formal.source_run_id,
            target_namespace=run_id,
            entries=final_entries,
            retrieval_keys=final_keys,
            embeddings=[embeddings[key] for key in sorted(embeddings)],
            relations=[relations[key] for key in sorted(relations)],
            status_changes=[statuses[key] for key in sorted(statuses)],
            utilities=final_utilities,
            seed_contract_hash=seed.contract_hash,
            recovery_deltas=delta_records,
        )

    return MemorySeedResult(
        source_run_id=formal.source_run_id,
        source_checkpoint_id=formal.checkpoint_id,
        source_checkpoint_manifest_hash=formal.manifest_hash,
        source_up_to_seq=formal.up_to_seq,
        target_run_id=run_id,
        memory_count=len(final_entries),
        retrieval_key_count=len(final_keys),
        utility_count=len(final_utilities),
        seed_contract_hash=seed.contract_hash,
        recovery_checkpoint_manifest_hashes=tuple(
            item.source_checkpoint_manifest_hash for item in delta_records
        ),
    )


def apply_checkpoint_memory_seed(
    *,
    store: SQLiteEventStore,
    artifacts: FilesystemArtifactStore,
    run_id: str,
    index_config: ExactIndexConfig,
    seed: CheckpointMemorySeed,
    wall_time: datetime,
) -> MemorySeedResult:
    """Verify, namespace-remap and canonically commit a checkpoint Memory view."""

    existing = _existing_seed_result(store=store, run_id=run_id, seed=seed)
    if existing is not None:
        return existing

    if seed.recovery_deltas:
        return _apply_rebased_checkpoint_memory_seed(
            store=store,
            artifacts=artifacts,
            run_id=run_id,
            index_config=index_config,
            seed=seed,
            wall_time=wall_time,
        )

    checkpoint_dir = seed.checkpoint_dir.resolve(strict=True)
    manifest_bytes = (checkpoint_dir / MANIFEST_FILE).read_bytes()
    manifest_hash = _sha256(manifest_bytes)
    if manifest_hash != seed.expected_manifest_hash:
        raise MemorySeedError(
            f"memory seed manifest hash mismatch: {manifest_hash} != {seed.expected_manifest_hash}"
        )
    manifest = json.loads(manifest_bytes)
    source_run_id = str(manifest.get("run_id", ""))
    source_checkpoint_id = str(manifest.get("checkpoint_id", ""))
    source_up_to_seq = int(manifest.get("up_to_seq", -1))
    if not source_run_id or not source_checkpoint_id or source_up_to_seq < 0:
        raise MemorySeedError("memory seed manifest is missing its canonical source identity")

    snapshot = replay_export(checkpoint_dir)
    source_entries = sorted(
        (entry for entry in snapshot.memory_entries.values() if entry.namespace == source_run_id),
        key=lambda item: str(item.memory_id),
    )
    if not source_entries:
        raise MemorySeedError("memory seed checkpoint has no entries in its source Run namespace")

    operation_id = f"run:{run_id}:memory-seed"
    if store.list_memory_entries() and not store.has_operation(OperationId(operation_id)):
        raise MemorySeedError("destination Run already contains non-seed Memory")

    source_artifacts = FilesystemArtifactStore(seed.source_artifact_root)
    artifact_hashes = {
        ref
        for entry in source_entries
        for ref in (
            entry.payload_ref,
            entry.searchable_view_ref,
            entry.renderable_view_ref,
        )
    }
    source_ids = {str(entry.memory_id) for entry in source_entries}
    source_keys = sorted(
        (
            key
            for key in snapshot.retrieval_keys.values()
            if str(key.memory_id) in source_ids and key.namespace == source_run_id
        ),
        key=lambda item: str(item.retrieval_key_id),
    )
    artifact_hashes.update(key.text_ref for key in source_keys if key.text_ref is not None)
    artifact_refs = []
    for digest in sorted(artifact_hashes):
        data = source_artifacts.get(digest)
        source_artifacts.verify(digest)
        artifact_ref = artifacts.put(
            data,
            mime="text/plain",
            producer="checkpoint_memory_seed_v1",
            schema="seeded_memory_view/v1",
        )
        if artifact_ref.sha256 != digest:
            raise MemorySeedError(f"copied seed artifact changed digest: {digest}")
        artifact_refs.append(artifact_ref)

    id_map = {str(entry.memory_id): _remapped_memory_id(entry, run_id) for entry in source_entries}
    entries = [
        entry.model_copy(
            update={
                "memory_id": id_map[str(entry.memory_id)],
                "namespace": run_id,
                "lineage": Lineage(
                    derived_from=_mapped_ids(entry.lineage.derived_from, id_map),
                    supersedes=_mapped_ids(entry.lineage.supersedes, id_map),
                    merged_from=_mapped_ids(entry.lineage.merged_from, id_map),
                ),
                "created_seq": 0,
                "content_hash": ContentHash(str(id_map[str(entry.memory_id)])),
            }
        )
        for entry in source_entries
    ]

    embeddings_by_ref: dict[str, EmbeddingPayload] = {}
    keys: list[RetrievalKey] = []
    for key in source_keys:
        if key.index_version != index_config.index_version:
            raise MemorySeedError(
                f"seed retrieval index version mismatch: {key.index_version} != "
                f"{index_config.index_version}"
            )
        if key.embedding_ref is not None:
            persisted = snapshot.embeddings.get(key.embedding_ref)
            if persisted is None:
                raise MemorySeedError(f"seed key has missing embedding: {key.embedding_ref}")
            embedding_ref_model, vector = persisted
            expected_identity = (
                index_config.model_id,
                index_config.model_version,
                index_config.dimension,
                index_config.dtype,
            )
            actual_identity = (
                embedding_ref_model.model_id,
                embedding_ref_model.model_version,
                embedding_ref_model.dimension,
                embedding_ref_model.dtype,
            )
            if actual_identity != expected_identity:
                raise MemorySeedError(
                    f"seed embedding identity mismatch: {actual_identity} != {expected_identity}"
                )
            embeddings_by_ref[key.embedding_ref] = EmbeddingPayload(
                ref=embedding_ref_model.model_copy(update={"created_seq": 0}),
                index_version=key.index_version,
                vector=vector,
            )
        memory_id = id_map[str(key.memory_id)]
        keys.append(
            key.model_copy(
                update={
                    "retrieval_key_id": _remapped_key_id(
                        memory_id=memory_id,
                        key_type=key.key_type,
                        index_version=key.index_version,
                        embedding_ref=key.embedding_ref,
                    ),
                    "memory_id": memory_id,
                    "namespace": run_id,
                    "created_seq": 0,
                }
            )
        )

    relations = [
        relation.model_copy(
            update={
                "source_id": id_map[str(relation.source_id)],
                "target_id": id_map[str(relation.target_id)],
                "created_seq": 0,
            }
        )
        for relation in snapshot.relations
        if str(relation.source_id) in id_map and str(relation.target_id) in id_map
    ]
    statuses: list[MemoryStatusProjection] = []
    for source_id in sorted(id_map):
        status = snapshot.statuses.get(source_id)
        if status is None:
            raise MemorySeedError(f"seed memory has no lifecycle status: {source_id}")
        statuses.append(
            status.model_copy(
                update={
                    "memory_id": id_map[source_id],
                    "event_id": "pending-seed-event",
                    "updated_seq": 0,
                }
            )
        )
    utilities = [
        utility.model_copy(update={"memory_id": id_map[str(utility.memory_id)], "updated_seq": 0})
        for utility in snapshot.utilities.values()
        if str(utility.memory_id) in id_map
    ]

    with store.transaction("seed-memory-bank") as txn:
        for ref in artifact_refs:
            txn.register_artifact(ref)
        txn.seed_memory_bank(
            run_id=run_id,
            operation_id=operation_id,
            wall_time=wall_time,
            source_run_id=source_run_id,
            source_checkpoint_id=source_checkpoint_id,
            source_checkpoint_manifest_hash=manifest_hash,
            source_up_to_seq=source_up_to_seq,
            source_namespace=source_run_id,
            target_namespace=run_id,
            entries=entries,
            retrieval_keys=keys,
            embeddings=[embeddings_by_ref[key] for key in sorted(embeddings_by_ref)],
            relations=relations,
            status_changes=statuses,
            utilities=utilities,
            seed_contract_hash=seed.contract_hash,
        )

    return MemorySeedResult(
        source_run_id=source_run_id,
        source_checkpoint_id=source_checkpoint_id,
        source_checkpoint_manifest_hash=manifest_hash,
        source_up_to_seq=source_up_to_seq,
        target_run_id=run_id,
        memory_count=len(entries),
        retrieval_key_count=len(keys),
        utility_count=len(utilities),
        seed_contract_hash=seed.contract_hash,
    )
