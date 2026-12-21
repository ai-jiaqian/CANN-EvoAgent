"""Experiment-level error types. All are fail-closed."""

from __future__ import annotations


class ExperimentError(Exception):
    """Base class for experiment planning/scheduling failures."""


class ConfigGateError(ExperimentError):
    """Resolved arm configs differ outside the declared allowed paths."""

    def __init__(self, violations: dict[str, list[str]]) -> None:
        self.violations = violations
        details = "; ".join(
            f"arm {arm}: {', '.join(paths)}" for arm, paths in sorted(violations.items())
        )
        super().__init__(f"arm configs differ outside allowed paths: {details}")
