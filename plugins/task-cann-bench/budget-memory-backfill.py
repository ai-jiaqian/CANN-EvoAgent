#!/usr/bin/env python3
"""CLI wrapper: backfill budget-terminal capsules into a run's memory Bank.

Thin shell around ``memrl.tasks.cann_budget_backfill`` (same bootstrap
pattern as submission-static-audit.py / profiler-transfer-audit.py).
"""

from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
for _path in (str(_ROOT / "python"), str(_HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from memrl.tasks.cann_budget_backfill import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
