"""Named, versioned CANN Bench Task instance groups.

``--instances`` spells an explicit ordered catalog subset; a named group
pins one curated multi-level selection so experiments, run provenance and
submission packaging quote a stable identifier instead of re-typing
operator lists. Entries are immutable and fail closed: the constructor
validates the parallel official-name mapping, and expansion against a
snapshot Task catalog rejects unknown ids and any deviation from catalog
order (the same contract as ``run_qwen_cann_l1_arm_a.parse_instances``).

Official operator names are the cannbench.com CamelCase submission names
(the ``operator:`` field of each task's ``cases.yaml``); they back the
mandatory ``selected_operators`` field of an official-site submission.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass


class CannInstanceGroupError(ValueError):
    """Malformed group entry or a group that does not fit a snapshot catalog."""


@dataclass(frozen=True)
class CannInstanceGroup:
    """One immutable named Task selection plus its official-site mapping."""

    group_id: str
    description: str
    source: str
    instances: tuple[str, ...]
    official_operators: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.group_id:
            raise CannInstanceGroupError("instance group id must be nonempty")
        if not self.instances:
            raise CannInstanceGroupError(f"instance group {self.group_id!r} is empty")
        if len(self.instances) != len(self.official_operators):
            raise CannInstanceGroupError(
                f"instance group {self.group_id!r} official names must map 1:1 to instances"
            )
        if len(set(self.instances)) != len(self.instances):
            raise CannInstanceGroupError(
                f"instance group {self.group_id!r} has duplicate instances"
            )
        if len(set(self.official_operators)) != len(self.official_operators):
            raise CannInstanceGroupError(
                f"instance group {self.group_id!r} has duplicate official operator names"
            )

    def official_name(self, instance_id: str) -> str:
        """Official-site operator name for a catalog instance id."""
        try:
            return self.official_operators[self.instances.index(instance_id)]
        except ValueError as exc:
            raise CannInstanceGroupError(
                f"instance {instance_id!r} is absent from group {self.group_id!r}"
            ) from exc

    def selected_operators_json(self) -> str:
        """Official names as the submission ``selected_operators`` JSON list."""
        return json.dumps(list(self.official_operators))


# cannbench.com promoted subset `micro` of benchmark `official-tasks`
# (subset id bss_99e91297accd, benchmark v1.1.1, 16 operators x 20 public
# cases = 320). Instances follow the snapshot Task catalog order; official
# names verified 2026-09-08 against both the site API subset selection and
# each task's cases.yaml operator field in snapshot
# cann-bench-04a1e8a-l1-l4-reference-catalog-argmax-bool-v1 (f9fd1a32...).
MICRO_OFFICIAL_V1 = CannInstanceGroup(
    group_id="micro-official-v1",
    description=(
        "cannbench.com Micro-Official-Tasks: the promoted `micro` subset of "
        "official-tasks, 16 operators across L1-L4 x 20 public cases each"
    ),
    source=(
        "site=cannbench.com subset=bss_99e91297accd (slug micro) "
        "benchmark=official-tasks v1.1.1 fetched=2026-09-08 read-only API; "
        "snapshot=cann-bench-04a1e8a-l1-l4-reference-catalog-argmax-bool-v1"
    ),
    instances=(
        "l1__foreach_addcdiv_scalar",
        "l1__swi_glu",
        "l2__apply_rotary_pos_emb",
        "l2__cummin",
        "l2__gather",
        "l2__rms_norm",
        "l2__scatter",
        "l2__softmax",
        "l3__add_rms_norm_dynamic_quant",
        "l3__dequant_swiglu_quant",
        "l3__grouped_matmul",
        "l3__quant_matmul",
        "l3__top_k",
        "l3__transpose",
        "l4__mla",
        "l4__mla_prolog",
    ),
    official_operators=(
        "ForeachAddcdivScalar",
        "SwiGlu",
        "ApplyRotaryPosEmb",
        "Cummin",
        "Gather",
        "RmsNorm",
        "Scatter",
        "Softmax",
        "AddRmsNormDynamicQuant",
        "DequantSwigluQuant",
        "GroupedMatmul",
        "QuantMatmul",
        "TopK",
        "Transpose",
        "MLA",
        "MlaProlog",
    ),
)

INSTANCE_GROUPS: dict[str, CannInstanceGroup] = {
    group.group_id: group for group in (MICRO_OFFICIAL_V1,)
}


def expand_instance_group(
    group: CannInstanceGroup, declared_catalog: Sequence[str]
) -> tuple[str, ...]:
    """Expand a group against a snapshot Task catalog, preserving its order.

    Fail closed on any group instance absent from the catalog; the return
    value is the catalog-order projection, which must equal the pinned
    group order (a mismatch means the snapshot catalog drifted).
    """
    catalog = tuple(declared_catalog)
    catalog_set = set(catalog)
    unknown = [instance for instance in group.instances if instance not in catalog_set]
    if unknown:
        raise CannInstanceGroupError(
            f"instance group {group.group_id!r} names instances absent from the "
            f"snapshot Task catalog: {unknown}"
        )
    ordered = tuple(instance for instance in catalog if instance in set(group.instances))
    if ordered != group.instances:
        raise CannInstanceGroupError(
            f"instance group {group.group_id!r} order differs from the snapshot Task catalog order"
        )
    return ordered


def group_provenance(group_id: str | None) -> dict[str, object]:
    """Provenance patch for a run's provenance record; empty when unset.

    Unset groups contribute no keys so existing provenance payloads stay
    byte-identical (additive-change discipline shared with the single-shot
    launcher additions).
    """
    if group_id is None:
        return {}
    group = INSTANCE_GROUPS.get(group_id)
    if group is None:
        return {}
    return {
        "instance_group": {
            "group_id": group.group_id,
            "source": group.source,
            "official_operators": list(group.official_operators),
        }
    }
