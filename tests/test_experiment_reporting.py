"""Completed-report exit policy keeps acceptance separate from collection."""

from memrl.experiment.reporting import completed_report_exit_code


def test_fail_on_rejected_preserves_strict_cli_behavior() -> None:
    assert completed_report_exit_code(accepted=True, policy="fail-on-rejected") == 0
    assert completed_report_exit_code(accepted=False, policy="fail-on-rejected") == 1


def test_collect_all_continues_after_completed_rejected_report() -> None:
    assert completed_report_exit_code(accepted=True, policy="collect-all") == 0
    assert completed_report_exit_code(accepted=False, policy="collect-all") == 0
