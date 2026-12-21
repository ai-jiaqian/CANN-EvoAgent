"""Frozen, allowlisted Pi resource bundles for reproducible agent runs.

CANNBot's installer is intentionally not executed by formal runs: it follows
moving branches, downloads repositories, and installs harness-specific hooks.
This module instead materializes a reviewed profile from already checked-out,
exact Git commits and emits a content-addressed manifest.
"""

from __future__ import annotations

import contextlib
import fnmatch
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
import unicodedata
from collections.abc import Collection, Iterable, Mapping
from pathlib import Path, PurePosixPath
from typing import Literal, TypeAlias

from pydantic import Field, field_validator, model_validator

from memrl.domain.base import DOMAIN_SCHEMA_VERSION, StrictModel, canonical_json


class PiResourceError(ValueError):
    """A resource profile or source checkout failed closed."""


ResourceSource: TypeAlias = Literal["cannbot", "asc_devkit", "generated"]


class GitSourceSpec(StrictModel):
    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    repository: str = Field(min_length=1)
    commit: str = Field(pattern=r"^[0-9a-f]{40}$")


class PiResourceTarget(StrictModel):
    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    hardware: str = Field(min_length=1)
    npu_arch: str = Field(min_length=1)
    forbidden_families: list[str] = Field(default_factory=list)


class PiResourceSources(StrictModel):
    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    cannbot: GitSourceSpec
    asc_devkit: GitSourceSpec


class PiResourceRole(StrictModel):
    """One manifest-declared fresh Pi child Session role."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    name: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    prompt_path: str = Field(min_length=1)
    native_file_access: Literal["read_only", "read_write"]
    task_tools: list[str] = Field(min_length=1)
    repeatable: bool = False

    @field_validator("prompt_path")
    @classmethod
    def _prompt_path_is_relative(cls, value: str) -> str:
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError("role prompt path must be a confined relative path")
        return value

    @field_validator("task_tools")
    @classmethod
    def _task_tools_are_unique_names(cls, values: list[str]) -> list[str]:
        if len(values) != len(set(values)):
            raise ValueError("role task tools must be unique")
        if any(not value or not value.replace("_", "a").isalnum() for value in values):
            raise ValueError("role task tools must use simple names")
        return values


class PiResourceRuntimeSpec(StrictModel):
    """Harness-facing resource layout and orchestration contract."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    orchestration_mode: Literal["ordered_delegation", "primary_with_review"]
    plugin_root: str = Field(min_length=1)
    root_prompt_path: str = Field(min_length=1)
    entry_skill_path: str | None = None
    skill_roots: list[str] = Field(min_length=1)
    main_native_file_access: Literal["read_only", "read_write"]
    main_task_tools: list[str] = Field(min_length=1)
    roles: list[PiResourceRole] = Field(min_length=1)
    required_role_sequence: list[str] = Field(min_length=1)

    @field_validator("plugin_root", "root_prompt_path")
    @classmethod
    def _runtime_path_is_relative(cls, value: str) -> str:
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError("runtime paths must be confined relative paths")
        return value

    @field_validator("entry_skill_path")
    @classmethod
    def _entry_skill_path_is_relative(cls, value: str | None) -> str | None:
        if value is None:
            return None
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError("entry Skill path must be a confined relative path")
        return value

    @field_validator("skill_roots")
    @classmethod
    def _skill_roots_are_relative_and_unique(cls, values: list[str]) -> list[str]:
        if len(values) != len(set(values)):
            raise ValueError("skill roots must be unique")
        for value in values:
            path = PurePosixPath(value)
            if path.is_absolute() or ".." in path.parts or not path.parts:
                raise ValueError("skill roots must be confined relative paths")
        return values

    @field_validator("main_task_tools")
    @classmethod
    def _main_task_tools_are_unique(cls, values: list[str]) -> list[str]:
        if len(values) != len(set(values)):
            raise ValueError("main task tools must be unique")
        return values

    @model_validator(mode="after")
    def _roles_and_sequence_are_consistent(self) -> PiResourceRuntimeSpec:
        names = [role.name for role in self.roles]
        if len(names) != len(set(names)):
            raise ValueError("runtime role names must be unique")
        unknown = [name for name in self.required_role_sequence if name not in set(names)]
        if unknown:
            raise ValueError(f"required role sequence contains unknown roles: {unknown}")
        if len(self.required_role_sequence) != len(set(self.required_role_sequence)):
            raise ValueError("required role sequence must not contain duplicates")
        if self.orchestration_mode == "ordered_delegation":
            # A repeatable role may only be delegated again after the whole
            # required sequence has completed (the worker role ledger enforces
            # this), so it must itself be part of that sequence.
            sequence = set(self.required_role_sequence)
            orphaned = [
                role.name for role in self.roles if role.repeatable and role.name not in sequence
            ]
            if orphaned:
                raise ValueError(
                    "repeatable ordered-delegation roles must appear in the required "
                    f"sequence: {orphaned}"
                )
        return self


class PiResourceProfile(StrictModel):
    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    profile_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_]*_v[1-9][0-9]*$")
    resource_ref: str = Field(pattern=r"^cannbot-skill://[A-Za-z0-9._/:-]+$")
    target: PiResourceTarget
    sources: PiResourceSources
    plugin_files: list[str] = Field(min_length=1)
    skills: list[str] = Field(default_factory=list)
    asc_devkit_files: list[str] = Field(default_factory=list)
    excluded_globs: list[str] = Field(default_factory=list)
    forbidden_path_tokens: list[str] = Field(default_factory=list)
    frontmatter_excluded_skills: list[str] = Field(default_factory=list)
    # Audited exceptions for the fail-closed markdown reference check: exact
    # reference strings (normalized, anchor-stripped) that deliberately do not
    # resolve inside the bundle, for example host-install or runtime-artifact
    # paths quoted by upstream Skill text.
    reference_allowlist: list[str] = Field(default_factory=list)
    runtime: PiResourceRuntimeSpec | None = None

    @field_validator("plugin_files", "asc_devkit_files")
    @classmethod
    def _safe_relative_paths(cls, values: list[str]) -> list[str]:
        for value in values:
            path = PurePosixPath(value)
            if path.is_absolute() or ".." in path.parts or not path.parts:
                raise ValueError(f"unsafe profile path: {value!r}")
        return values


class PiResourceFile(StrictModel):
    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    path: str = Field(min_length=1)
    source: ResourceSource
    source_path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size: int = Field(ge=0)
    executable: bool = False

    @field_validator("path", "source_path")
    @classmethod
    def _file_paths_are_relative(cls, value: str) -> str:
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError("resource file paths must be confined relative paths")
        return value


class PiResourceManifest(StrictModel):
    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    profile_id: str = Field(min_length=1)
    resource_ref: str = Field(min_length=1)
    target: PiResourceTarget
    sources: PiResourceSources
    files: list[PiResourceFile]
    tree_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    runtime: PiResourceRuntimeSpec | None = None


def load_pi_resource_profile(path: Path) -> PiResourceProfile:
    """Load a strict profile and reject duplicate JSON keys."""

    def no_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise PiResourceError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    try:
        parsed = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=no_duplicates)
        return PiResourceProfile.model_validate(parsed)
    except PiResourceError:
        raise
    except Exception as exc:
        raise PiResourceError(f"invalid Pi resource profile: {exc}") from exc


def _git(checkout: Path, *args: str) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(checkout), *args],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise PiResourceError(f"invalid Git source checkout: {checkout}") from exc
    return result.stdout.strip()


def _verify_checkout(path: Path, spec: GitSourceSpec) -> None:
    if path.is_symlink() or not path.is_dir():
        raise PiResourceError(f"source is not a real directory: {path}")
    if _git(path, "rev-parse", "HEAD") != spec.commit:
        raise PiResourceError(f"source commit mismatch: {path}")
    if _git(path, "status", "--porcelain", "--untracked-files=no"):
        raise PiResourceError(f"source checkout is dirty: {path}")
    remotes = {_git(path, "remote", "get-url", name) for name in _git(path, "remote").splitlines()}
    normalized = spec.repository.removesuffix(".git")
    if not any(remote.removesuffix(".git") == normalized for remote in remotes):
        raise PiResourceError(f"source repository mismatch: {path}")


def _excluded(path: str, globs: Iterable[str]) -> bool:
    candidate = PurePosixPath(path)
    return any(candidate.match(pattern) or fnmatch.fnmatchcase(path, pattern) for pattern in globs)


def _walk_files(root: Path, relative: str) -> list[Path]:
    source = root / relative
    if source.is_symlink() or not source.exists():
        raise PiResourceError(f"missing or symlinked allowlist entry: {relative}")
    candidates = [source] if source.is_file() else sorted(source.rglob("*"))
    files: list[Path] = []
    for path in candidates:
        if path.is_symlink():
            raise PiResourceError(f"symlink forbidden in resource source: {path}")
        if path.is_file():
            files.append(path)
    return files


_A2_GUARD = """
> **MemRL A2 profile guard:** the target is Ascend 910B / DAV_2201. Dedicated
> Ascend 950/A5, DAV_3510, Kirin, RegBase, Blaze, MC2, and SIMT routes are not
> installed and must not be selected. Use the generic SIMD/MemBase route.
> CANN build, correctness, performance, and submission actions must use the
> declared Task tools; network access and dynamic dependency downloads are
> forbidden.
""".strip()

_FLASH_PLUGIN = "ops-direct-invoke-flash"
_FLASH_OVERLAY_DIR = Path(__file__).resolve().parent / "overlays" / "ops-direct-invoke-flash"


def _flash_harness_overlay(path: str, profile_id: str) -> bytes | None:
    """Replace Flash workflow prompts with the Harness-mapped overlay."""

    normalized = path.replace("\\", "/")
    marker = f"/{_FLASH_PLUGIN}/"
    if marker not in f"/{normalized}":
        return None
    rest = normalized.split(marker, 1)[1]
    overlay_name: str | None = None
    if rest.endswith("SKILL.md") and rest.startswith("skills/"):
        overlay_name = "SKILL.md"
    elif rest == "AGENTS.md":
        overlay_name = "AGENTS.md"
    elif rest.startswith("agents/"):
        overlay_name = "reviewer.md"
    if overlay_name is None:
        return None
    overlay_dir = (
        _FLASH_OVERLAY_DIR.with_name("ops-direct-invoke-flash-v2")
        if profile_id == "cannbot_ops_direct_flash_a2_v2"
        else _FLASH_OVERLAY_DIR
    )
    overlay = overlay_dir / overlay_name
    if not overlay.is_file():
        raise PiResourceError(f"missing Flash harness overlay: {overlay}")
    return overlay.read_bytes()


_FULL_PLUGIN = "ops-direct-invoke"
_FULL_OVERLAY_DIR = Path(__file__).resolve().parent / "overlays" / "ops-direct-invoke"

# Manifest-driven Full bundles (a runtime block is present) replace these
# upstream workflow files with harness versions. Every other file under the
# Full plugin root must appear in _FULL_PASSTHROUGH_FILES or materialization
# fails closed: upstream bytes are written for bare-Pi execution (Bash, Git,
# operators/{op} directories) and must never leak into a v2-class bundle by
# accident.
_FULL_OVERLAY_FILES = {
    "AGENTS.md": "AGENTS.md",
    "workflows/task-prompts.md": "task-prompts.md",
    "agents/ascendc-kernel-architect.md": "architect.md",
    "agents/ascendc-kernel-design-reviewer.md": "design-reviewer.md",
    "agents/ascendc-kernel-developer.md": "developer.md",
    "agents/ascendc-kernel-reviewer.md": "reviewer.md",
}
_FULL_PASSTHROUGH_FILES = frozenset(
    {
        "workflows/development-guide.md",
        "workflows/references/review-checklist.md",
        "workflows/references/review-final-round.md",
        "workflows/templates/design-template.md",
        "workflows/templates/plan-template.md",
    }
)


def _full_plugin_relative(path: str) -> str | None:
    """Return the path relative to the Full plugin root, or None."""

    normalized = path.replace("\\", "/")
    marker = f"/{_FULL_PLUGIN}/"
    if marker not in f"/{normalized}":
        return None
    return normalized.split(marker, 1)[1]


def _full_harness_overlay(path: str) -> bytes | None:
    """Replace Full workflow prompts with the Harness-mapped overlay."""

    relative = _full_plugin_relative(path)
    if relative is None:
        return None
    overlay_name = _FULL_OVERLAY_FILES.get(relative)
    if overlay_name is None:
        return None
    overlay = _FULL_OVERLAY_DIR / overlay_name
    if not overlay.is_file():
        raise PiResourceError(f"missing Full harness overlay: {overlay}")
    return overlay.read_bytes()


_SKILL_OVERLAY_DIR = Path(__file__).resolve().parent / "overlays" / "skills"

# Manifest-driven bundles replace upstream CANNBot Skill files whose core
# instructions assume the bare-Pi environment (shell find/grep, online search,
# installer-provided $ASC_DEVKIT_DIR). Keys are bundle paths, values are
# overlay file names inside _SKILL_OVERLAY_DIR.
_SKILL_OVERLAY_FILES = {
    "skills/ascendc-docs-search/SKILL.md": "ascendc-docs-search.md",
}


def _skill_harness_overlay(path: str) -> bytes | None:
    """Replace upstream Skill entry files with Harness-mapped overlays."""

    overlay_name = _SKILL_OVERLAY_FILES.get(path)
    if overlay_name is None:
        return None
    overlay = _SKILL_OVERLAY_DIR / overlay_name
    if not overlay.is_file():
        raise PiResourceError(f"missing Skill harness overlay: {overlay}")
    return overlay.read_bytes()


def _apply_a2_overlay(data: bytes, path: str, profile: PiResourceProfile) -> bytes:
    flash_overlay = _flash_harness_overlay(path, profile.profile_id)
    if flash_overlay is not None:
        return flash_overlay
    if profile.runtime is not None:
        # Only manifest-driven Full bundles (v2-class profiles carry a runtime
        # block) get the Full overlay, so a legacy v1 profile without one
        # re-materializes byte-identically.
        full_overlay = _full_harness_overlay(path)
        if full_overlay is not None:
            return full_overlay
        skill_overlay = _skill_harness_overlay(path)
        if skill_overlay is not None:
            return skill_overlay
        relative = _full_plugin_relative(path)
        if relative is not None and relative not in _FULL_PASSTHROUGH_FILES:
            raise PiResourceError(
                "Full plugin file is neither overlaid nor passthrough-allowlisted "
                f"for a manifest-driven bundle: {path}"
            )
    if not path.endswith(("SKILL.md", "AGENTS.md")) and "/agents/" not in f"/{path}":
        return data
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PiResourceError(f"overlay target is not UTF-8: {path}") from exc
    excluded = set(profile.frontmatter_excluded_skills)
    lines = [line for line in text.splitlines() if line.strip().removeprefix("- ") not in excluded]
    text = "\n".join(lines)
    if text.startswith("---\n"):
        closing = text.find("\n---\n", 4)
        if closing >= 0:
            insert = closing + len("\n---\n")
            text = text[:insert] + "\n" + _A2_GUARD + "\n" + text[insert:]
        else:
            raise PiResourceError(f"unterminated frontmatter: {path}")
    else:
        text = _A2_GUARD + "\n\n" + text
    return (text.rstrip() + "\n").encode("utf-8")


def _tree_hash(files: list[PiResourceFile], runtime: PiResourceRuntimeSpec | None = None) -> str:
    identity = [
        {"path": item.path, "sha256": item.sha256, "size": item.size, "executable": item.executable}
        for item in files
    ]
    # Preserve the historical Full-bundle hash byte-for-byte when runtime is
    # absent. New manifest-driven bundles bind orchestration paths, tools and
    # role policy into the same experiment identity as their files.
    payload: object = (
        identity
        if runtime is None
        else {"files": identity, "runtime": runtime.model_dump(mode="json")}
    )
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


#: Markdown reference extraction patterns. Only markdown-link targets and
#: backtick spans are validated; prose-embedded paths are too ambiguous.
_MD_LINK_TARGET_RE = re.compile(r"\[[^\]\n]*\]\(\s*<?([^)\s<>]+)>?[^)]*\)")
_BACKTICK_SPAN_RE = re.compile(r"`([^`\n]+)`")
_SLASHED_TOKEN_RE = re.compile(
    r"(?<![\w./\\-])(?:[\w.\u3400-\u9fff()+\-]+/)+[\w.\u3400-\u9fff()+\-]+(?!\w)"
)

#: File suffixes that describe binary assets or runtime artifacts rather than
#: bundle text content; references ending in these are not validated.
_REFERENCE_IGNORED_SUFFIXES = frozenset(
    {"png", "jpg", "jpeg", "gif", "svg", "webp", "bmp", "bin", "db", "log", "so", "a", "o"}
)

#: Substrings marking a template/placeholder rather than a concrete path.
_REFERENCE_PLACEHOLDER_MARKERS = (
    "$",
    "{",
    "}",
    "*",
    "<",
    ">",
    "|",
    "...",
    "xxx",
    "XXX",
    "NNN",
    "APIName",
    "your_operator",
)

#: Only references anchored at a known bundle or checkout root are validated.
#: Unanchored slash spans are overwhelmingly prose shorthand (for example
#: "dtype/layout" or CJK compound abbreviations), so they are skipped instead
#: of allowlisted.
_REFERENCE_ANCHOR_ROOTS = frozenset(
    {
        ".pi-resources",  # workspace mount-space (prefix-stripped before checks)
        "asc-devkit",  # bundle-space devkit root
        "plugin",  # bundle-space plugin root
        "skills",  # bundle-space Skill root
        "docs",  # asc-devkit checkout root
        "include",  # asc-devkit checkout root
        "examples",  # asc-devkit checkout root
        "impl",  # asc-devkit checkout root
        "workflows",  # cannbot plugin-relative root
        "references",  # cannbot Skill-relative root
        "scripts",  # cannbot Skill/plugin-relative root
        "steps",  # cannbot Skill-relative root
        "core",  # cannbot Skill-relative root
        "operators",  # cannbot plugin operator root
        "..",  # explicit relative reference
    }
)


def _normalize_reference(raw: str) -> str:
    text = unicodedata.normalize("NFC", raw.strip().strip("\"'").rstrip(".,;:)】」》"))
    text = text.split("#", 1)[0]
    if text.startswith("./"):
        text = text[2:]
    return text.rstrip("/")


def _reference_is_validatable(ref: str) -> bool:
    if not ref or "\\" in ref or " " in ref:
        return False
    if any(marker in ref for marker in _REFERENCE_PLACEHOLDER_MARKERS):
        return False
    parts = PurePosixPath(ref).parts
    if not parts or parts[0] in {"task", "submission", "knowledge"}:
        # Workspace-resolved files, not bundle content.
        return False
    if re.fullmatch(r"[A-Z][A-Z0-9_]*", parts[0]):
        # Environment-variable rooted host path (for example an upstream
        # ASCEND_HOME_PATH/... reference).
        return False
    if any(part in {"", "."} for part in parts):
        return False
    if parts[0] not in _REFERENCE_ANCHOR_ROOTS:
        return False
    final = parts[-1]
    suffix = final.rsplit(".", 1)[-1].lower() if "." in final else ""
    return suffix not in _REFERENCE_IGNORED_SUFFIXES


def _join_posix(base: str, ref: str) -> str | None:
    merged: list[str] = []
    for part in (*PurePosixPath(base).parts, *PurePosixPath(ref).parts):
        if part in {"", "."}:
            continue
        if part == "..":
            if merged:
                merged.pop()
            else:
                return None  # escapes the bundle root; not a bundle path
        else:
            merged.append(part)
    return "/".join(merged) if merged else None


def _bundle_reference_candidates(bundle_path: str, ref: str) -> list[str]:
    """Deterministic resolution ladder for one reference inside the bundle."""
    parts = PurePosixPath(bundle_path).parts
    bases: list[str] = []
    if len(parts) >= 2 and parts[0] == "skills":
        bases.append("/".join(parts[:2]))  # the owning Skill's root
    if parts[0] == "plugin" and len(parts) >= 3:
        bases.append("/".join(parts[:3]))  # the owning plugin's root
    parent = "/".join(parts[:-1])
    if parent:
        bases.append(parent)
    candidates = [
        ref,
        f"asc-devkit/{ref}",
        f"plugin/{ref}",
        f"skills/{ref}",
        # Skill text may reference Full/Flash plugin workflow files across
        # the layer boundary by their plugin-relative paths.
        f"plugin/plugins-official/ops-direct-invoke/{ref}",
        f"plugin/plugins-official/ops-direct-invoke-flash/{ref}",
    ]
    for base in bases:
        merged = _join_posix(base, ref)
        if merged is not None:
            candidates.append(merged)
    return candidates


#: Only the instruction layer is validated: Skill and plugin text curates
#: agent behavior, so its references must resolve inside the bundle. The
#: upstream asc-devkit reference tree is data; its thousands of internal
#: links (contributing guides, tutorial sample projects) are upstream
#: quality issues outside this guard's failure class.
_REFERENCE_VALIDATED_PREFIXES = ("skills/", "plugin/")


def bundle_reference_violations(
    md_texts: Mapping[str, str],
    bundle_paths: Collection[str],
    *,
    profile_id: str,
    allowlist: Collection[str] = (),
) -> list[str]:
    """Return sorted ``"file: ref"`` entries that fail in-bundle resolution.

    Fail-closed materialization guard: Skill or plugin text that points at a
    path absent from the bundle is upstream/layout drift, not a runtime
    condition, so it must stop bundle creation instead of shipping silently
    broken guidance to agents. Only ``skills/`` and ``plugin/`` markdown is
    validated (the instruction layer); asc-devkit reference pages are data
    and excluded. Workspace-visible ``.pi-resources/<profile>/`` prefixes are
    stripped before resolution.
    """
    paths = set(bundle_paths)
    for path in bundle_paths:
        # Directory references are consumable via list_workspace, so every
        # parent prefix of a materialized file resolves too.
        parent = PurePosixPath(path).parent
        while parent.as_posix() not in {"", "."}:
            paths.add(parent.as_posix())
            parent = parent.parent
    allow = {_normalize_reference(item) for item in allowlist}
    prefix = f".pi-resources/{profile_id}/"
    violations: set[str] = set()
    for bundle_path in sorted(md_texts):
        if not bundle_path.startswith(_REFERENCE_VALIDATED_PREFIXES):
            continue
        text = md_texts[bundle_path]
        covered: list[tuple[int, int]] = []
        raw_refs: list[str] = []
        for match in _MD_LINK_TARGET_RE.finditer(text):
            raw_refs.append(match.group(1))
            covered.append(match.span())
        for match in _BACKTICK_SPAN_RE.finditer(text):
            for token in _SLASHED_TOKEN_RE.finditer(match.group(1)):
                raw_refs.append(token.group(0))
            covered.append(match.span())
        for match in _SLASHED_TOKEN_RE.finditer(text):
            if any(start <= match.start() < end for start, end in covered):
                continue
            raw_refs.append(match.group(0))
        seen_refs: set[str] = set()
        for raw in raw_refs:
            ref = _normalize_reference(raw)
            if ref.startswith(prefix):
                ref = _normalize_reference(ref[len(prefix) :])
            elif ref == ".pi-resources" or ref.startswith(".pi-resources/"):
                # A bare mount-root mention or another profile's mount name;
                # only this bundle's own mount space is validated.
                continue
            if ref in seen_refs or not _reference_is_validatable(ref) or ref in allow:
                continue
            seen_refs.add(ref)
            if not any(
                candidate in paths for candidate in _bundle_reference_candidates(bundle_path, ref)
            ):
                violations.add(f"{bundle_path}: {ref}")
    return sorted(violations)


def materialize_pi_resource_bundle(
    profile: PiResourceProfile,
    *,
    cannbot_checkout: Path,
    asc_devkit_checkout: Path,
    destination: Path,
) -> PiResourceManifest:
    """Create one immutable bundle from exact clean checkouts.

    The destination must not already exist. The tree is assembled in a private
    sibling directory and atomically renamed only after its manifest validates.
    """
    _verify_checkout(cannbot_checkout, profile.sources.cannbot)
    _verify_checkout(asc_devkit_checkout, profile.sources.asc_devkit)
    if destination.exists() or destination.is_symlink():
        raise PiResourceError(f"destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent))
    entries: list[PiResourceFile] = []
    seen: set[str] = set()
    md_texts: dict[str, str] = {}
    try:
        selections: list[tuple[ResourceSource, Path, str, str]] = []
        for relative in profile.plugin_files:
            selections.extend(
                (
                    "cannbot",
                    source,
                    relative,
                    "plugin/" + source.relative_to(cannbot_checkout).as_posix(),
                )
                for source in _walk_files(cannbot_checkout, relative)
            )
        for skill in profile.skills:
            relative = f"ops/{skill}"
            selections.extend(
                (
                    "cannbot",
                    source,
                    relative,
                    "skills/" + source.relative_to(cannbot_checkout / "ops").as_posix(),
                )
                for source in _walk_files(cannbot_checkout, relative)
            )
        for relative in profile.asc_devkit_files:
            selections.extend(
                (
                    "asc_devkit",
                    source,
                    relative,
                    "asc-devkit/" + source.relative_to(asc_devkit_checkout).as_posix(),
                )
                for source in _walk_files(asc_devkit_checkout, relative)
            )
        for source_name, source, _root, output in sorted(selections, key=lambda item: item[3]):
            if _excluded(output, profile.excluded_globs):
                continue
            if output in seen:
                raise PiResourceError(f"duplicate output path: {output}")
            seen.add(output)
            normalized = f"/{output.lower()}"
            if any(token.lower() in normalized for token in profile.forbidden_path_tokens):
                raise PiResourceError(f"forbidden path survived allowlist: {output}")
            data = _apply_a2_overlay(source.read_bytes(), output, profile)
            if output.endswith(".md"):
                with contextlib.suppress(UnicodeDecodeError):
                    # Non-UTF-8 markdown cannot carry validated references.
                    md_texts[output] = data.decode("utf-8")
            target = temp / output
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            executable = bool(source.stat().st_mode & stat.S_IXUSR)
            os.chmod(target, 0o555 if executable else 0o444)
            entries.append(
                PiResourceFile(
                    path=output,
                    source=source_name,
                    source_path=source.relative_to(
                        cannbot_checkout if source_name == "cannbot" else asc_devkit_checkout
                    ).as_posix(),
                    sha256=hashlib.sha256(data).hexdigest(),
                    size=len(data),
                    executable=executable,
                )
            )
        if profile.runtime is not None:
            if profile.runtime.root_prompt_path not in seen:
                raise PiResourceError("runtime root prompt is absent from the materialized bundle")
            if (
                profile.runtime.entry_skill_path is not None
                and profile.runtime.entry_skill_path not in seen
            ):
                raise PiResourceError("runtime entry Skill is absent from the materialized bundle")
            for role in profile.runtime.roles:
                if role.prompt_path not in seen:
                    raise PiResourceError(
                        f"runtime role prompt is absent from the materialized bundle: {role.name}"
                    )
            for skill_root in profile.runtime.skill_roots:
                prefix = skill_root.rstrip("/") + "/"
                if not any(path.startswith(prefix) and path.endswith("/SKILL.md") for path in seen):
                    raise PiResourceError(
                        f"runtime skill root has no materialized Skill: {skill_root}"
                    )
            violations = bundle_reference_violations(
                md_texts,
                seen,
                profile_id=profile.profile_id,
                allowlist=profile.reference_allowlist,
            )
            if violations:
                preview = "; ".join(violations[:8])
                raise PiResourceError(
                    f"bundle markdown references failed validation "
                    f"({len(violations)} unique): {preview}. Fix the content or "
                    "record the audited exception in reference_allowlist."
                )
        manifest = PiResourceManifest(
            profile_id=profile.profile_id,
            resource_ref=profile.resource_ref,
            target=profile.target,
            sources=profile.sources,
            files=entries,
            tree_sha256=_tree_hash(entries, profile.runtime),
            runtime=profile.runtime,
        )
        manifest_path = temp / "manifest.json"
        manifest_payload = manifest.model_dump(mode="json")
        if manifest_payload["runtime"] is None:
            # The worker selects its legacy fallback only when the field is
            # absent; a literal null would fail its object validation, so a
            # runtime-less (legacy v1) manifest must omit the key entirely.
            del manifest_payload["runtime"]
        manifest_path.write_text(canonical_json(manifest_payload) + "\n", encoding="utf-8")
        os.chmod(manifest_path, 0o444)
        for directory in sorted((path for path in temp.rglob("*") if path.is_dir()), reverse=True):
            os.chmod(directory, 0o555)
        temp.rename(destination)
        os.chmod(destination, 0o555)
        return manifest
    except BaseException:
        if temp.exists():
            for path in temp.rglob("*"):
                if path.is_dir():
                    os.chmod(path, 0o755)
                elif path.exists():
                    os.chmod(path, 0o644)
            os.chmod(temp, 0o755)
            shutil.rmtree(temp)
        raise


def verify_pi_resource_bundle(
    path: Path, *, expected_tree_sha256: str | None = None
) -> PiResourceManifest:
    """Re-hash every declared file and reject extras, symlinks, or tampering."""
    if path.is_symlink() or not path.is_dir():
        raise PiResourceError(f"bundle is not a real directory: {path}")
    manifest_path = path / "manifest.json"
    try:
        manifest = PiResourceManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise PiResourceError(f"invalid resource manifest: {exc}") from exc
    actual_paths: set[str] = set()
    for item in manifest.files:
        target = path / item.path
        try:
            target.resolve(strict=True).relative_to(path.resolve(strict=True))
        except (OSError, ValueError) as exc:
            raise PiResourceError(f"resource file escapes bundle: {item.path}") from exc
        if target.is_symlink() or not target.is_file():
            raise PiResourceError(f"missing or invalid resource file: {item.path}")
        data = target.read_bytes()
        if len(data) != item.size or hashlib.sha256(data).hexdigest() != item.sha256:
            raise PiResourceError(f"resource file hash mismatch: {item.path}")
        actual_paths.add(item.path)
    discovered = {
        candidate.relative_to(path).as_posix()
        for candidate in path.rglob("*")
        if candidate.is_file() and candidate != manifest_path
    }
    if discovered != actual_paths:
        raise PiResourceError("resource bundle contains missing or extra files")
    computed = _tree_hash(manifest.files, manifest.runtime)
    if computed != manifest.tree_sha256:
        raise PiResourceError("resource tree hash mismatch")
    if expected_tree_sha256 is not None and computed != expected_tree_sha256:
        raise PiResourceError("resource tree does not match configured identity")
    return manifest
