#!/usr/bin/env python3
"""Abandon OPEN episodes of a paused run so a resumed run skips them.

Without ``--apply`` this is a read-only dry run: it prints the episode ids
that would be abandoned and exits 0.  With ``--apply`` each OPEN episode is
closed as ``CANCELLED`` with an audit event (see
``memrl.engine.recovery.abandon_open_episodes``).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from memrl.domain.base import canonical_json
from memrl.engine.recovery import (
    AbandonmentError,
    abandon_open_episodes,
    find_run_episode_ids,
)
from memrl.storage.errors import StoreError
from memrl.storage.sqlite_store import SQLiteEventStore


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True, help="SQLite event store path")
    parser.add_argument("--run-id", required=True, help="run whose OPEN episodes are abandoned")
    parser.add_argument("--reason", required=True, help="attested owner reason for abandonment")
    parser.add_argument(
        "--apply",
        action="store_true",
        help="write the CANCELLED closes; without it only plan read-only",
    )
    args = parser.parse_args(argv)
    if not args.reason.strip():
        parser.error("--reason must be non-empty")
    if not args.store.is_file():
        parser.error(f"--store does not exist: {args.store}")
    try:
        if args.apply:
            payload = abandon_open_episodes(
                args.store, run_id=args.run_id, reason=args.reason
            ).model_dump(mode="json")
        else:
            store = SQLiteEventStore(args.store)
            try:
                open_ids, terminal_ids = find_run_episode_ids(store, run_id=args.run_id)
            finally:
                store.close()
            payload = {
                "apply": False,
                "run_id": args.run_id,
                "reason": args.reason,
                "planned": open_ids,
                "already_terminal": terminal_ids,
            }
    except (AbandonmentError, StoreError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    sys.stdout.write(canonical_json(payload) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
