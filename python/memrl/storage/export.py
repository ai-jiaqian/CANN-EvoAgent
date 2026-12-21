"""Checkpoint audit export (architecture section 14.1).

Each checkpoint exports the canonical stream and projections as stable,
checksummed files:

- ``events.jsonl``   one canonical EventEnvelope per line, ordered by seq
- ``memory.jsonl``   memory entry projections
- ``utility.jsonl``  utility estimate projections
- ``manifest.json``  schema versions, seq range, counts, checksums
- ``checksums.sha256``  sha256 of every exported file

JSONL is a stable audit/analysis export, never a second runtime truth
source. All writes are temp-file + fsync + atomic rename.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from memrl.domain.base import DOMAIN_SCHEMA_VERSION, canonical_json, new_id
from memrl.storage.projection import ProjectionSnapshot, replay_events
from memrl.storage.schema import SCHEMA_VERSION
from memrl.storage.sqlite_store import SQLiteEventStore

EVENTS_FILE = "events.jsonl"
MEMORY_FILE = "memory.jsonl"
UTILITY_FILE = "utility.jsonl"
MANIFEST_FILE = "manifest.json"
CHECKSUMS_FILE = "checksums.sha256"


@dataclass
class CheckpointExport:
    """Result of one checkpoint export."""

    checkpoint_id: str
    export_dir: Path
    up_to_seq: int
    event_count: int
    manifest_hash: str


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd, "wb") as tmp:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fsync_dir(path: Path) -> None:
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def export_checkpoint(
    store: SQLiteEventStore,
    *,
    run_id: str,
    export_dir: Path | str,
    wall_time: datetime,
    checkpoint_id: str | None = None,
) -> CheckpointExport:
    """Export the canonical stream and projections, then record the checkpoint.

    The ``CHECKPOINT_WRITTEN`` event is appended in its own transaction after
    the files are durable, so a checkpoint event never references a missing
    export. Its ``up_to_seq`` covers all previously committed events — the
    same range as the exported manifest; the checkpoint event itself is not
    part of its own export.
    """
    out = Path(export_dir)
    checkpoint_id = checkpoint_id or new_id()
    envelopes = list(store.iter_events())
    up_to_seq = envelopes[-1].seq if envelopes else 0

    events_bytes = "".join(canonical_json(e) + "\n" for e in envelopes).encode("utf-8")
    memory_lines = "".join(canonical_json(e) + "\n" for e in store.list_memory_entries()).encode(
        "utf-8"
    )
    utility_lines = "".join(canonical_json(u) + "\n" for u in store.list_utilities()).encode(
        "utf-8"
    )

    checksums = {
        EVENTS_FILE: _sha256(events_bytes),
        MEMORY_FILE: _sha256(memory_lines),
        UTILITY_FILE: _sha256(utility_lines),
    }
    manifest = {
        "schema_version": DOMAIN_SCHEMA_VERSION,
        "store_schema_version": SCHEMA_VERSION,
        "checkpoint_id": checkpoint_id,
        "run_id": run_id,
        "up_to_seq": up_to_seq,
        "event_count": len(envelopes),
        "memory_count": len(store.list_memory_entries()),
        "utility_count": len(store.list_utilities()),
        "exported_at": wall_time.isoformat(),
        "checksums": checksums,
    }
    manifest_bytes = (canonical_json(manifest) + "\n").encode("utf-8")
    manifest_hash = _sha256(manifest_bytes)
    checksum_lines = "".join(f"{digest}  {name}\n" for name, digest in sorted(checksums.items()))
    checksum_lines += f"{manifest_hash}  {MANIFEST_FILE}\n"

    _write_atomic(out / EVENTS_FILE, events_bytes)
    _write_atomic(out / MEMORY_FILE, memory_lines)
    _write_atomic(out / UTILITY_FILE, utility_lines)
    _write_atomic(out / MANIFEST_FILE, manifest_bytes)
    _write_atomic(out / CHECKSUMS_FILE, checksum_lines.encode("utf-8"))
    # File fsync alone does not make the renames durable: fsync the export
    # directory (and its parent, for the directory entry of ``out`` itself).
    _fsync_dir(out)
    if out.parent != out:
        _fsync_dir(out.parent)

    with store.transaction("checkpoint") as txn:
        txn.write_checkpoint(
            checkpoint_id=checkpoint_id,
            run_id=run_id,
            manifest_hash=manifest_hash,
            export_path=str(out),
            operation_id=f"checkpoint:{checkpoint_id}",
            wall_time=wall_time,
        )

    return CheckpointExport(
        checkpoint_id=checkpoint_id,
        export_dir=out,
        up_to_seq=up_to_seq,
        event_count=len(envelopes),
        manifest_hash=manifest_hash,
    )


def verify_export_checksums(export_dir: Path | str) -> bool:
    """Re-hash every file listed in ``checksums.sha256``. Fail-closed."""
    out = Path(export_dir)
    checksum_path = out / CHECKSUMS_FILE
    if not checksum_path.is_file():
        raise FileNotFoundError(f"missing {CHECKSUMS_FILE} in {out}")
    for line in checksum_path.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        data = (out / name).read_bytes()
        if _sha256(data) != digest:
            raise ValueError(f"checksum mismatch: {name}")
    return True


def replay_export(export_dir: Path | str) -> ProjectionSnapshot:
    """Rebuild projections from an exported ``events.jsonl``.

    Checksums are verified first; any mismatch raises (fail-closed).
    """
    from memrl.domain.events import EventEnvelope

    out = Path(export_dir)
    verify_export_checksums(out)
    envelopes = [
        EventEnvelope.model_validate_json(line)
        for line in (out / EVENTS_FILE).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return replay_events(envelopes)
