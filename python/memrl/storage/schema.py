"""SQLite schema and migrations for the canonical event store.

Schema version 1. Migrations are ordered DDL batches keyed by the version
they upgrade *to*; ``meta.schema_version`` records the applied version.
"""

from __future__ import annotations

SCHEMA_VERSION = 1

MIGRATIONS: dict[int, tuple[str, ...]] = {
    1: (
        """
        CREATE TABLE meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """,
        """
        CREATE TABLE runs (
            run_id TEXT PRIMARY KEY,
            experiment_id TEXT NOT NULL,
            arm_id TEXT NOT NULL,
            replicate_index INTEGER NOT NULL,
            config_resolved_hash TEXT NOT NULL,
            created_seq INTEGER NOT NULL
        )
        """,
        """
        CREATE TABLE episodes (
            episode_id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL REFERENCES runs(run_id),
            suite_id TEXT NOT NULL,
            instance_id TEXT NOT NULL,
            epoch_index INTEGER NOT NULL,
            episode_index INTEGER NOT NULL,
            seed INTEGER NOT NULL,
            status TEXT NOT NULL,
            opened_seq INTEGER NOT NULL,
            closed_seq INTEGER
        )
        """,
        """
        CREATE TABLE decision_points (
            decision_point_id TEXT PRIMARY KEY,
            episode_id TEXT NOT NULL REFERENCES episodes(episode_id),
            kind TEXT NOT NULL,
            ordinal INTEGER NOT NULL,
            opened_seq INTEGER NOT NULL,
            closed_seq INTEGER
        )
        """,
        """
        CREATE TABLE events (
            seq INTEGER PRIMARY KEY CHECK (seq > 0),
            event_id TEXT NOT NULL UNIQUE,
            operation_id TEXT NOT NULL UNIQUE,
            event_type TEXT NOT NULL,
            run_id TEXT NOT NULL,
            episode_id TEXT,
            wall_time TEXT NOT NULL,
            payload_json TEXT NOT NULL
        )
        """,
        "CREATE INDEX idx_events_run ON events(run_id, seq)",
        "CREATE INDEX idx_events_episode ON events(episode_id, seq)",
        """
        CREATE TABLE artifacts (
            sha256 TEXT PRIMARY KEY,
            size INTEGER NOT NULL,
            mime TEXT NOT NULL,
            compression TEXT NOT NULL,
            producer TEXT NOT NULL,
            artifact_schema TEXT NOT NULL,
            created_seq INTEGER NOT NULL
        )
        """,
        """
        CREATE TABLE memory_entries (
            memory_id TEXT PRIMARY KEY,
            kind TEXT NOT NULL,
            namespace TEXT NOT NULL,
            payload_ref TEXT NOT NULL,
            searchable_view_ref TEXT NOT NULL,
            renderable_view_ref TEXT NOT NULL,
            provenance_json TEXT NOT NULL,
            lineage_json TEXT NOT NULL,
            created_seq INTEGER NOT NULL,
            content_hash TEXT NOT NULL UNIQUE
        )
        """,
        "CREATE INDEX idx_memory_namespace ON memory_entries(namespace)",
        """
        CREATE TABLE memory_relations (
            source_id TEXT NOT NULL,
            relation TEXT NOT NULL,
            target_id TEXT NOT NULL,
            created_seq INTEGER NOT NULL,
            PRIMARY KEY (source_id, relation, target_id)
        )
        """,
        """
        CREATE TABLE memory_status (
            memory_id TEXT PRIMARY KEY,
            status TEXT NOT NULL,
            reason TEXT NOT NULL,
            event_id TEXT NOT NULL,
            updated_seq INTEGER NOT NULL
        )
        """,
        """
        CREATE TABLE retrieval_keys (
            retrieval_key_id TEXT PRIMARY KEY,
            memory_id TEXT NOT NULL REFERENCES memory_entries(memory_id),
            namespace TEXT NOT NULL,
            key_type TEXT NOT NULL,
            text_ref TEXT,
            embedding_ref TEXT,
            index_version TEXT NOT NULL,
            created_seq INTEGER NOT NULL
        )
        """,
        "CREATE INDEX idx_retrieval_keys_memory ON retrieval_keys(memory_id)",
        """
        CREATE TABLE embeddings (
            embedding_ref TEXT PRIMARY KEY,
            model_id TEXT NOT NULL,
            model_version TEXT NOT NULL,
            dimension INTEGER NOT NULL,
            dtype TEXT NOT NULL,
            normalized INTEGER NOT NULL,
            vector_hash TEXT NOT NULL,
            vector BLOB NOT NULL,
            created_seq INTEGER NOT NULL
        )
        """,
        """
        CREATE TABLE utility_estimates (
            memory_id TEXT NOT NULL,
            learner_id TEXT NOT NULL,
            learner_version TEXT NOT NULL,
            context_key TEXT NOT NULL,
            value REAL NOT NULL,
            visits INTEGER NOT NULL,
            state_json TEXT NOT NULL,
            updated_seq INTEGER NOT NULL,
            PRIMARY KEY (memory_id, learner_id, learner_version, context_key)
        )
        """,
        """
        CREATE TABLE retrieval_decisions (
            decision_point_id TEXT NOT NULL,
            seq INTEGER NOT NULL,
            kind TEXT NOT NULL,
            record_json TEXT NOT NULL,
            PRIMARY KEY (decision_point_id, seq)
        )
        """,
        """
        CREATE TABLE budget_events (
            seq INTEGER PRIMARY KEY CHECK (seq > 0),
            run_id TEXT NOT NULL,
            kind TEXT NOT NULL,
            amount REAL NOT NULL,
            unit TEXT NOT NULL,
            payload_json TEXT NOT NULL
        )
        """,
        """
        CREATE TABLE index_outbox (
            outbox_id INTEGER PRIMARY KEY AUTOINCREMENT,
            operation TEXT NOT NULL CHECK (operation IN ('upsert', 'delete')),
            retrieval_key_id TEXT NOT NULL,
            embedding_ref TEXT,
            index_version TEXT NOT NULL,
            created_seq INTEGER NOT NULL,
            drained_seq INTEGER
        )
        """,
        """
        CREATE TABLE checkpoints (
            checkpoint_id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL,
            up_to_seq INTEGER NOT NULL,
            manifest_hash TEXT NOT NULL,
            export_path TEXT NOT NULL,
            exported_at TEXT NOT NULL
        )
        """,
    ),
}
