"""Generic immutable experiment evidence/resume contracts."""

from __future__ import annotations

from pathlib import Path

import pytest

from memrl.experiment.resume import prepare_evidence_dir, seal_report


def test_resume_requires_exact_frozen_plan_and_never_overwrites_seal(tmp_path: Path) -> None:
    evidence = tmp_path / "evidence"
    plan = {"resolved_experiment": {"experiment_id": "resume", "epochs": 12}}
    prepare_evidence_dir(evidence, plan=plan, resume=False)

    prepare_evidence_dir(evidence, plan=plan, resume=True)
    with pytest.raises(ValueError, match="Epoch count"):
        prepare_evidence_dir(
            evidence,
            plan={"resolved_experiment": {"experiment_id": "resume", "epochs": 13}},
            resume=True,
        )
    with pytest.raises(ValueError, match="already exists"):
        prepare_evidence_dir(evidence, plan=plan, resume=False)

    report = {"accepted": True, "experiment_id": "resume"}
    digest = seal_report(evidence, report, resume=False)
    assert len(digest) == 64
    assert seal_report(evidence, report, resume=True) == digest
    with pytest.raises(ValueError, match="differs"):
        seal_report(
            evidence,
            {"accepted": False, "experiment_id": "resume"},
            resume=True,
        )
