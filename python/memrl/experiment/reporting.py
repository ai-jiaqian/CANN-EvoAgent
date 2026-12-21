"""Process-exit policy for completed experiment reports.

Report acceptance and process completion are separate facts.  A collection
supervisor may continue after a sealed but rejected stage while still stopping
on an exception, signal, or other process failure.
"""

from __future__ import annotations

from typing import Literal

ReportExitPolicy = Literal["fail-on-rejected", "collect-all"]


def completed_report_exit_code(*, accepted: bool, policy: ReportExitPolicy) -> int:
    """Return the exit code only after a report completed and was sealed."""
    if policy == "collect-all":
        return 0
    return 0 if accepted else 1
