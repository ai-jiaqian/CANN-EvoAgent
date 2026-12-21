from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugins" / "task-cann-bench"))

from build_cann_okf_corpus import INCLUDED_SUBTREES, PROFILE_ID, main

from memrl.static_knowledge.profile import resolve_filesystem_profile


def _synthetic_source(root: Path) -> Path:
    ascendc = root / "knowledge" / "ops" / "ascendc"
    for subtree in INCLUDED_SUBTREES:
        target = ascendc / Path(subtree).relative_to("knowledge/ops/ascendc")
        target.mkdir(parents=True, exist_ok=True)
        (target / "index.md").write_text("# index\n", encoding="utf-8")
    (ascendc / "operators" / "aclnn").mkdir(parents=True, exist_ok=True)
    (ascendc / "operators" / "aclnn" / "sigmoid.md").write_text("a2 card\n", encoding="utf-8")
    # Excluded routes and out-of-scope domains must never enter the corpus.
    (ascendc / "apis" / "simt_api").mkdir(parents=True)
    (ascendc / "apis" / "simt_api" / "index.md").write_text("simt\n", encoding="utf-8")
    (root / "knowledge" / "model" / "training").mkdir(parents=True)
    (root / "knowledge" / "model" / "training" / "card.md").write_text(
        "off-topic\n", encoding="utf-8"
    )
    return root


def test_corpus_builder_shapes_profile_and_excludes_off_route_subtrees(
    tmp_path: Path,
) -> None:
    source = _synthetic_source(tmp_path / "source")
    output = tmp_path / "corpus"
    assert (
        main(["--source", str(source), "--output", str(output), "--source-commit", "deadbee"]) == 0
    )

    content = output / "content"
    readme_text = (content / "README.md").read_text(encoding="utf-8")
    assert readme_text.startswith("# CANN 算子开发知识库")
    assert "deadbee" in readme_text
    assert (content / "apis" / "simd_api" / "index.md").is_file()
    assert not (content / "apis" / "simt_api").exists()
    assert not (content / "model").exists()

    root, snapshot = resolve_filesystem_profile(output / "profile.json")
    assert root == (output / "content").resolve()
    assert snapshot.spec.profile_id == PROFILE_ID
    assert snapshot.spec.source_version == "deadbee"
    # Operator implementation cards are benchmark answers and are excluded
    # even though the synthetic source tree contains them.
    assert not (content / "operators").exists()
    assert not any("operators/" in item.relative_path for item in snapshot.files)
    assert not any("simt_api" in item.relative_path for item in snapshot.files)


def test_corpus_builder_is_deterministic_and_requires_fresh_output(tmp_path: Path) -> None:
    source = _synthetic_source(tmp_path / "source")
    first = tmp_path / "corpus-a"
    second = tmp_path / "corpus-b"
    assert main(["--source", str(source), "--output", str(first), "--source-commit", "c1"]) == 0
    assert main(["--source", str(source), "--output", str(second), "--source-commit", "c1"]) == 0
    _, snap_a = resolve_filesystem_profile(first / "profile.json")
    _, snap_b = resolve_filesystem_profile(second / "profile.json")
    assert snap_a.snapshot_hash == snap_b.snapshot_hash
    assert snap_a.files == snap_b.files

    dirty = tmp_path / "corpus-dirty"
    dirty.mkdir()
    (dirty / "stale.txt").write_text("x", encoding="utf-8")
    try:
        main(["--source", str(source), "--output", str(dirty), "--source-commit", "c1"])
    except SystemExit as exc:
        assert "fresh" in str(exc)
    else:
        raise AssertionError("dirty output directory must be rejected")
