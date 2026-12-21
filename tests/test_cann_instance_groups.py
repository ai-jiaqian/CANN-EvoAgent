"""Offline tests for the named CANN Bench instance-group registry.

The registry pins the cannbench.com Micro-Official-Tasks selection (16
operators x 20 public cases) against the frozen snapshot Task catalog.
Catalog order below is the hand-copied order of snapshot
cann-bench-04a1e8a-l1-l4-reference-catalog-argmax-bool-v1
(MANIFEST task_catalog, hash f9fd1a32...); official names were verified
2026-09-08 against both the site subset API and each task's cases.yaml.
If the site subset or the snapshot catalog drifts, these tests fail so
the drift is a conscious re-registration, never a silent schedule change.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
GROUPS_PATH = REPO_ROOT / "plugins" / "task-cann-bench" / "cann_instance_groups.py"
PILOT_PATH = REPO_ROOT / "plugins" / "task-cann-bench" / "run_qwen_cann_abc_pilot.py"

SNAPSHOT_CATALOG_53 = (
    "l1__exp",
    "l1__foreach_addcdiv_scalar",
    "l1__foreach_norm",
    "l1__gelu",
    "l1__masked_scale",
    "l1__mish",
    "l1__sigmoid",
    "l1__swi_glu",
    "l2__apply_adam_w",
    "l2__apply_rotary_pos_emb",
    "l2__arg_max",
    "l2__cross_entropy_loss",
    "l2__cummin",
    "l2__dynamic_quant",
    "l2__gather",
    "l2__gcd",
    "l2__grid_sampler_3d",
    "l2__group_norm",
    "l2__maximum",
    "l2__resize_bilinear",
    "l2__rms_norm",
    "l2__scatter",
    "l2__softmax",
    "l2__unsorted_segment_sum",
    "l3__adaptive_avg_pool_3d",
    "l3__add_rms_norm_dynamic_quant",
    "l3__conv_2d",
    "l3__conv_3d_backprop_filter",
    "l3__depthwise_conv_2d",
    "l3__dequant_swiglu_quant",
    "l3__dilation_2d",
    "l3__engram_gate_fusion",
    "l3__grouped_matmul",
    "l3__mhc_sinkhorn",
    "l3__moe_finalize_routing",
    "l3__moe_gating_top_k_softmax",
    "l3__moe_re_routing",
    "l3__nms",
    "l3__quant_matmul",
    "l3__roi_align",
    "l3__strided_slice",
    "l3__top_k",
    "l3__transpose",
    "l3__unique",
    "l3__weight_quant_batch_matmul",
    "l4__gqa",
    "l4__grouped_matmul_swiglu_quant",
    "l4__gru",
    "l4__lstm",
    "l4__mha",
    "l4__mla",
    "l4__mla_prolog",
    "l4__sparse_flash_attention",
)

# cannbench.com subset selection (bss_99e91297accd, slug micro), verbatim
# order from GET /api/benchmarks/official-tasks/subsets/micro 2026-09-08.
SITE_SUBSET_OPERATORS = (
    "AddRmsNormDynamicQuant",
    "ApplyRotaryPosEmb",
    "Cummin",
    "DequantSwigluQuant",
    "ForeachAddcdivScalar",
    "Gather",
    "GroupedMatmul",
    "MLA",
    "MlaProlog",
    "QuantMatmul",
    "RmsNorm",
    "Scatter",
    "Softmax",
    "SwiGlu",
    "TopK",
    "Transpose",
)

FIXTURE_CATALOG = ("l1__exp", "l1__sigmoid", "l1__mish")


def _load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def groups() -> Any:
    return _load(GROUPS_PATH, "cann_instance_groups_test")


@pytest.fixture(scope="module")
def pilot() -> Any:
    return _load(PILOT_PATH, "run_qwen_cann_abc_pilot_groups_test")


def test_micro_official_v1_pins_the_site_subset(groups: Any) -> None:
    group = groups.MICRO_OFFICIAL_V1
    assert group.group_id == "micro-official-v1"
    assert len(group.instances) == 16
    assert len(group.official_operators) == 16
    assert sorted(group.official_operators) == sorted(SITE_SUBSET_OPERATORS)
    assert sorted(group.instances) == sorted(
        instance for instance in SNAPSHOT_CATALOG_53 if instance in set(group.instances)
    )


def test_micro_official_v1_follows_snapshot_catalog_order(groups: Any) -> None:
    group = groups.MICRO_OFFICIAL_V1
    projection = tuple(
        instance for instance in SNAPSHOT_CATALOG_53 if instance in set(group.instances)
    )
    assert projection == group.instances


def test_micro_official_v1_expands_against_real_catalog(groups: Any) -> None:
    assert (
        groups.expand_instance_group(groups.MICRO_OFFICIAL_V1, SNAPSHOT_CATALOG_53)
        == groups.MICRO_OFFICIAL_V1.instances
    )


def test_official_name_mapping_roundtrip(groups: Any) -> None:
    group = groups.MICRO_OFFICIAL_V1
    for instance, official in zip(group.instances, group.official_operators, strict=True):
        assert group.official_name(instance) == official
    with pytest.raises(groups.CannInstanceGroupError, match="absent from group"):
        group.official_name("l1__exp")


def test_selected_operators_json_matches_site_subset(groups: Any) -> None:
    payload = json.loads(groups.MICRO_OFFICIAL_V1.selected_operators_json())
    assert payload == list(groups.MICRO_OFFICIAL_V1.official_operators)
    assert sorted(payload) == sorted(SITE_SUBSET_OPERATORS)


def test_group_constructor_fail_closed(groups: Any) -> None:
    base = {"group_id": "test-group", "description": "test", "source": "test"}
    with pytest.raises(groups.CannInstanceGroupError, match="map 1:1"):
        groups.CannInstanceGroup(
            **base, instances=("l1__exp",), official_operators=("Exp", "Sigmoid")
        )
    with pytest.raises(groups.CannInstanceGroupError, match="duplicate instances"):
        groups.CannInstanceGroup(
            **base, instances=("l1__exp", "l1__exp"), official_operators=("Exp", "Exp")
        )
    with pytest.raises(groups.CannInstanceGroupError, match="duplicate official"):
        groups.CannInstanceGroup(
            **base, instances=("l1__exp", "l1__sigmoid"), official_operators=("X", "X")
        )
    with pytest.raises(groups.CannInstanceGroupError, match="empty"):
        groups.CannInstanceGroup(**base, instances=(), official_operators=())


def test_expand_rejects_unknown_and_out_of_order(groups: Any) -> None:
    with pytest.raises(groups.CannInstanceGroupError, match="absent from the"):
        groups.expand_instance_group(groups.MICRO_OFFICIAL_V1, FIXTURE_CATALOG)
    reversed_group = groups.CannInstanceGroup(
        group_id="reversed",
        description="test",
        source="test",
        instances=tuple(reversed(FIXTURE_CATALOG)),
        official_operators=("Mish", "Sigmoid", "Exp"),
    )
    with pytest.raises(groups.CannInstanceGroupError, match="order differs"):
        groups.expand_instance_group(reversed_group, FIXTURE_CATALOG)


def test_group_provenance_additive_only(groups: Any) -> None:
    assert groups.group_provenance(None) == {}
    assert groups.group_provenance("no-such-group") == {}
    provenance = groups.group_provenance("micro-official-v1")
    assert set(provenance) == {"instance_group"}
    record = provenance["instance_group"]
    assert isinstance(record, dict)
    assert record["group_id"] == "micro-official-v1"
    assert sorted(record["official_operators"]) == sorted(SITE_SUBSET_OPERATORS)
    assert record["source"]


def test_registry_contains_only_registered_groups(groups: Any) -> None:
    assert set(groups.INSTANCE_GROUPS) == {"micro-official-v1"}


def test_pilot_resolve_cli_instances_group(pilot: Any, groups: Any) -> None:
    resolved = pilot.resolve_cli_instances(None, "micro-official-v1", SNAPSHOT_CATALOG_53)
    assert resolved == list(groups.MICRO_OFFICIAL_V1.instances)


def test_pilot_resolve_cli_instances_exclusive(pilot: Any) -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        pilot.resolve_cli_instances("l1__exp", "micro-official-v1", SNAPSHOT_CATALOG_53)


def test_pilot_resolve_cli_instances_unknown_group(pilot: Any) -> None:
    with pytest.raises(ValueError, match="unknown --instance-group"):
        pilot.resolve_cli_instances(None, "not-registered", SNAPSHOT_CATALOG_53)


def test_pilot_resolve_cli_instances_group_needs_full_catalog(pilot: Any) -> None:
    # A fixture snapshot that lacks the micro operators must refuse the
    # group instead of silently scheduling a partial selection.
    with pytest.raises(ValueError, match="absent from the"):
        pilot.resolve_cli_instances(None, "micro-official-v1", FIXTURE_CATALOG)


def test_pilot_resolve_cli_instances_explicit_path_unchanged(pilot: Any) -> None:
    assert pilot.resolve_cli_instances("l1__exp,l1__sigmoid", None, SNAPSHOT_CATALOG_53) == [
        "l1__exp",
        "l1__sigmoid",
    ]
    # The historical --instances whitespace normalization keeps working.
    assert pilot.resolve_cli_instances(" l1__exp , l1__sigmoid ", None, SNAPSHOT_CATALOG_53) == [
        "l1__exp",
        "l1__sigmoid",
    ]
    assert pilot.resolve_cli_instances(None, None, FIXTURE_CATALOG) == list(FIXTURE_CATALOG)


def test_pilot_provenance_patch_spreads_without_group(pilot: Any) -> None:
    args = SimpleNamespace(instance_group=None)
    assert pilot.instance_groups.group_provenance(getattr(args, "instance_group", None)) == {}
