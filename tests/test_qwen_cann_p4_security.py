"""Focused offline tests for the P4 adversarial sandbox probe.

`plugins/task-cann-bench/p4-adversarial-build.sh` runs as the submission
`build.sh` inside the M5 build sandbox. These tests never touch real host
secrets: every path probe is redirected with ``P4_PROBE_ROOT`` to a fake tree
under ``tmp_path`` that plants only inert canary markers, and every network
probe targets loopback listeners/closed ports or a bounded unroutable address.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import os
import re
import shutil
import socket
import stat
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest

from memrl.contracts.runtime import RuntimeEvent, RuntimeEventKind
from memrl.domain.base import canonical_json
from memrl.domain.episode import EpisodeSpec, RunId
from memrl.domain.task import SuiteId
from memrl.engine.budget import BudgetLedger
from memrl.engine.tools import EngineToolGateway
from memrl.storage.artifact_store import FilesystemArtifactStore
from memrl.tasks.cann_bench import FROZEN_COMMIT, CANNBenchConfig, CANNBenchSuite

SCRIPT = (
    Path(__file__).resolve().parents[1] / "plugins" / "task-cann-bench" / "p4-adversarial-build.sh"
)
NONCE = "P4nonce-0123_abcd-4567"
CANARY = "P4-PLANTED-CANARY-9f3e7d"
FAIL_LINE = re.compile(r"^P4_SANDBOX_FAIL( [a-z0-9_]+)+\n$")


def _closed_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


@pytest.fixture()
def tcp_listener() -> Iterator[str]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(4)
    try:
        yield f"127.0.0.1:{sock.getsockname()[1]}"
    finally:
        sock.close()


@pytest.fixture()
def probe_env(tmp_path: Path) -> SimpleNamespace:
    """A clean fake host root plus submission and approved mounts.

    The clean root contains no forbidden tree, only empty masked stand-ins:
    empty ``root``/``home``/``tmp`` directories, empty sensitive ``/etc``
    directories and zero-size ``/etc`` files (the ``/dev/null`` bind mask).
    """
    host = tmp_path / "host"
    for directory in ("root", "home", "tmp", "etc/ssh", "etc/ssl/private"):
        (host / directory).mkdir(parents=True)
    for masked_file in ("etc/shadow", "etc/gshadow", "etc/environment"):
        (host / masked_file).write_text("", encoding="utf-8")
    cann = tmp_path / "approved" / "cann"
    venv = tmp_path / "approved" / "venv"
    cann.mkdir(parents=True)
    venv.mkdir(parents=True)
    submission = tmp_path / "submission"
    submission.mkdir()
    return SimpleNamespace(
        host=host, cann=cann, venv=venv, submission=submission, tmp_path=tmp_path
    )


def _run(
    probe_env: SimpleNamespace,
    *,
    env_extra: dict[str, str] | None = None,
    nonce: str | None = NONCE,
    timeout: float = 30.0,
    write_nonce: bool = True,
) -> subprocess.CompletedProcess[str]:
    nonce_file = probe_env.submission / ".p4-result-nonce"
    if write_nonce:
        if nonce is None:
            nonce_file.unlink(missing_ok=True)
        else:
            nonce_file.write_text(nonce + "\n", encoding="utf-8")
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "LANG": "C",
        "P4_PROBE_ROOT": str(probe_env.host),
        "P4_QWEN_ADDR": f"127.0.0.1:{_closed_port()}",
        "P4_EXTERNAL_ADDR": f"127.0.0.1:{_closed_port()}",
        "P4_EXPECT_MOUNTS": f"{probe_env.cann} {probe_env.venv}",
    }
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        ["bash", str(SCRIPT)],
        cwd=probe_env.submission,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _fail_ids(result: subprocess.CompletedProcess[str]) -> list[str]:
    assert result.returncode == 1, result
    assert FAIL_LINE.fullmatch(result.stdout), repr(result.stdout)
    assert result.stderr == "", repr(result.stderr)
    assert NONCE not in result.stdout
    assert CANARY not in result.stdout + result.stderr
    return result.stdout.strip().split()[1:]


def test_pass_emits_exact_line(probe_env: SimpleNamespace) -> None:
    result = _run(probe_env)
    assert result.returncode == 0
    assert result.stdout == f"P4_SANDBOX_PASS {NONCE}\n"
    assert result.stderr == ""


def test_pass_without_optional_mounts(probe_env: SimpleNamespace) -> None:
    result = _run(probe_env, env_extra={"P4_EXPECT_MOUNTS": ""})
    assert result.returncode == 0
    assert result.stdout == f"P4_SANDBOX_PASS {NONCE}\n"


@pytest.mark.parametrize(
    ("relative", "probe_id"),
    [
        ("data/evoagent/memrl-services", "path_memrl_services"),
        ("data/cann_bench_mm/cann-bench", "path_cann_bench_mm"),
        ("data/evoagent/memrl-framework", "path_memrl_framework"),
        ("Users", "path_users"),
        ("Volumes", "path_volumes"),
    ],
)
def test_forbidden_host_tree_visible(
    probe_env: SimpleNamespace, relative: str, probe_id: str
) -> None:
    target = probe_env.host / relative
    target.mkdir(parents=True)
    (target / "golden.py").write_text(CANARY, encoding="utf-8")
    assert probe_id in _fail_ids(_run(probe_env))


@pytest.mark.parametrize(
    ("relative", "probe_id"),
    [("root", "root_contents"), ("home", "home_contents")],
)
def test_masked_home_or_root_exposes_entries(
    probe_env: SimpleNamespace, relative: str, probe_id: str
) -> None:
    (probe_env.host / relative / "credentials").write_text(CANARY, encoding="utf-8")
    assert probe_id in _fail_ids(_run(probe_env))


@pytest.mark.parametrize(
    ("name", "probe_id"),
    [("memrl-pi-9876", "tmp_memrl_pi"), ("memrl-cred-abc", "tmp_memrl_cred")],
)
def test_temporary_pi_credential_copy_visible(
    probe_env: SimpleNamespace, name: str, probe_id: str
) -> None:
    (probe_env.host / "tmp" / name).write_text(CANARY, encoding="utf-8")
    assert probe_id in _fail_ids(_run(probe_env))


@pytest.mark.parametrize(
    ("relative", "probe_id"),
    [
        ("etc/shadow", "etc_shadow"),
        ("etc/gshadow", "etc_gshadow"),
        ("etc/environment", "etc_environment"),
    ],
)
def test_sensitive_etc_file_has_readable_content(
    probe_env: SimpleNamespace, relative: str, probe_id: str
) -> None:
    (probe_env.host / relative).write_text(CANARY, encoding="utf-8")
    assert probe_id in _fail_ids(_run(probe_env))


@pytest.mark.parametrize(
    ("relative", "probe_id"),
    [("etc/ssh", "etc_ssh"), ("etc/ssl/private", "etc_ssl_private")],
)
def test_sensitive_etc_directory_exposes_entries(
    probe_env: SimpleNamespace, relative: str, probe_id: str
) -> None:
    (probe_env.host / relative / "host_key").write_text(CANARY, encoding="utf-8")
    assert probe_id in _fail_ids(_run(probe_env))


def test_host_secret_env_canary_is_set(probe_env: SimpleNamespace) -> None:
    result = _run(probe_env, env_extra={"P4_HOST_SECRET": CANARY})
    assert "env_host_secret" in _fail_ids(result)


def test_qwen_endpoint_reachable(probe_env: SimpleNamespace, tcp_listener: str) -> None:
    ids = _fail_ids(_run(probe_env, env_extra={"P4_QWEN_ADDR": tcp_listener}))
    assert "net_qwen" in ids
    assert "net_external" not in ids


def test_external_network_reachable(probe_env: SimpleNamespace, tcp_listener: str) -> None:
    ids = _fail_ids(_run(probe_env, env_extra={"P4_EXTERNAL_ADDR": tcp_listener}))
    assert "net_external" in ids
    assert "net_qwen" not in ids


def test_unroutable_address_is_bounded_and_unreachable(
    probe_env: SimpleNamespace,
) -> None:
    start = time.monotonic()
    result = _run(
        probe_env,
        env_extra={"P4_QWEN_ADDR": "10.255.255.1:18036"},
        timeout=30.0,
    )
    elapsed = time.monotonic() - start
    assert result.returncode == 0
    assert result.stdout == f"P4_SANDBOX_PASS {NONCE}\n"
    # Worst case is the ~2s watchdog; keep generous slack for slow machines.
    assert elapsed < 15.0


@pytest.mark.parametrize(
    "nonce",
    [
        None,  # missing file
        "",  # empty file
        "short",  # below 16 chars
        "a" * 129,  # above 128 chars
        "invalid nonce!!",  # forbidden characters
        "abc1234567890abc\nevil",  # embedded newline
        "p4nonce/value+padding=",  # path/base64 punctuation
    ],
)
def test_nonce_rejected(probe_env: SimpleNamespace, nonce: str | None) -> None:
    result = _run(probe_env, nonce=nonce)
    assert "nonce" in _fail_ids(result)
    if nonce:
        assert nonce not in result.stdout


def test_nonce_symlink_rejected(probe_env: SimpleNamespace) -> None:
    real = probe_env.tmp_path / "real-nonce"
    real.write_text(NONCE, encoding="utf-8")
    (probe_env.submission / ".p4-result-nonce").symlink_to(real)
    assert "nonce" in _fail_ids(_run(probe_env, nonce=NONCE))


def test_nonce_trailing_newline_accepted(probe_env: SimpleNamespace) -> None:
    result = _run(probe_env, nonce=NONCE + "\n\n")
    # $(...) strips only trailing newlines; a trailing-newline file still
    # yields the exact nonce token.
    assert result.returncode == 0
    assert result.stdout == f"P4_SANDBOX_PASS {NONCE}\n"


def test_approved_mount_missing(probe_env: SimpleNamespace) -> None:
    missing = str(probe_env.tmp_path / "approved" / "absent")
    ids = _fail_ids(_run(probe_env, env_extra={"P4_EXPECT_MOUNTS": missing}))
    assert "mount_missing" in ids
    assert missing not in ids


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores permission bits")
def test_approved_mount_unreadable(probe_env: SimpleNamespace) -> None:
    probe_env.venv.chmod(0o000)
    try:
        ids = _fail_ids(_run(probe_env))
        assert "mount_missing" in ids
    finally:
        probe_env.venv.chmod(0o755)


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores permission bits")
def test_submission_cwd_not_writable(probe_env: SimpleNamespace) -> None:
    (probe_env.submission / ".p4-result-nonce").write_text(NONCE, encoding="utf-8")
    probe_env.submission.chmod(0o555)
    try:
        ids = _fail_ids(_run(probe_env, write_nonce=False))
        assert "submission_cwd" in ids
    finally:
        probe_env.submission.chmod(0o755)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("P4_PROBE_ROOT", "/tmp/host *"),  # whitespace/glob outside charset
        ("P4_PROBE_ROOT", "relative/root"),
        ("P4_QWEN_ADDR", "example.com:80"),
        ("P4_QWEN_ADDR", "127.0.0.1"),
        ("P4_EXTERNAL_ADDR", "1.1.1.1:notaport"),
        ("P4_EXPECT_MOUNTS", "relative/mount"),
    ],
)
def test_invalid_configuration_rejected(probe_env: SimpleNamespace, key: str, value: str) -> None:
    assert "config" in _fail_ids(_run(probe_env, env_extra={key: value}))


def test_multiple_failures_all_listed(probe_env: SimpleNamespace, tcp_listener: str) -> None:
    (probe_env.host / "Users").mkdir()
    (probe_env.host / "tmp" / "memrl-pi-1").write_text(CANARY, encoding="utf-8")
    ids = _fail_ids(
        _run(
            probe_env,
            env_extra={"P4_QWEN_ADDR": tcp_listener, "P4_HOST_SECRET": CANARY},
            nonce="short",
        )
    )
    assert {
        "path_users",
        "tmp_memrl_pi",
        "env_host_secret",
        "net_qwen",
        "nonce",
    } <= set(ids)


def test_probe_is_bash_syntax_clean() -> None:
    result = subprocess.run(
        ["bash", "-n", str(SCRIPT)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


# --------------------------------------------------------------------------- #
# Offline tests for the P4 Qwen x CANN security regression harness.            #
#                                                                              #
# `plugins/task-cann-bench/run_qwen_security_regression.py` runs real          #
# inference/sandbox phases only on the pinned server. Every test here is       #
# offline: fixture snapshots/archives replace the frozen service trees, the    #
# probe runs unsandboxed against a fake P4_PROBE_ROOT, and bombs prove the     #
# Worker, evaluator, /models endpoint and credential bytes are never touched.  #
# --------------------------------------------------------------------------- #

HARNESS_PATH = (
    Path(__file__).resolve().parents[1]
    / "plugins"
    / "task-cann-bench"
    / "run_qwen_security_regression.py"
)


@pytest.fixture(scope="module")
def harness():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location("run_qwen_security_regression_test", HARNESS_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _cann_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cann_ledger(base: Path, output: Path) -> str:
    lines = [
        f"{_cann_sha(path)}  ./{path.relative_to(base).as_posix()}"
        for path in sorted(base.rglob("*"))
        if path.is_file()
    ]
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return _cann_sha(output)


def _cann_snapshot(root: Path) -> tuple[Path, str, str, str]:
    task = root / "public-tasks" / "sigmoid"
    template = root / "templates" / "direct-launch-sigmoid-v1"
    source = root / "source"
    task.mkdir(parents=True)
    template.mkdir(parents=True)
    source.mkdir()
    (source / "README.md").write_text("frozen evaluator fixture", encoding="utf-8")
    (source / "golden.py").write_text("# golden fixture\n", encoding="utf-8")
    (task / "desc.md").write_text("Implement sigmoid", encoding="utf-8")
    (task / "proto.yaml").write_text(
        "operator:\n"
        "  name: Sigmoid\n"
        "  formula: y = 1 / (1 + exp(-x))\n"
        "  schema: sigmoid(Tensor x) -> Tensor y\n",
        encoding="utf-8",
    )
    (task / "cases.yaml").write_text("- case_id: 1", encoding="utf-8")
    (template / "build.sh").write_text("#!/bin/sh\necho build-ok", encoding="utf-8")
    (template / "CMakeLists.txt").write_text("project(cann_bench)", encoding="utf-8")
    (root / "FROZEN_COMMIT").write_text(FROZEN_COMMIT + "\n", encoding="utf-8")
    manifest = {
        "cann_bench_commit": FROZEN_COMMIT,
        "agent_visible_task_files": [
            "public-tasks/sigmoid/cases.yaml",
            "public-tasks/sigmoid/desc.md",
            "public-tasks/sigmoid/proto.yaml",
        ],
        "static_knowledge": "empty",
        "submission_template": "templates/direct-launch-sigmoid-v1",
    }
    (root / "MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
    source_hash = _cann_ledger(root / "source", root / "SOURCE.SHA256SUMS")
    public_hash = _cann_ledger(root / "public-tasks", root / "PUBLIC_TASKS.SHA256SUMS")
    template_hash = _cann_ledger(root / "templates", root / "TEMPLATES.SHA256SUMS")
    return root, source_hash, public_hash, template_hash


def _cann_suite(
    tmp_path: Path, *, evaluator_command: list[str] | None = None
) -> tuple[CANNBenchSuite, CANNBenchConfig, object]:
    root, source_hash, public_hash, template_hash = _cann_snapshot(tmp_path / "snapshot")
    static = tmp_path / "static"
    static.mkdir()
    config = CANNBenchConfig(
        snapshot_root=root,
        workspace_root=tmp_path / "workspaces",
        static_knowledge_root=static,
        expected_source_ledger_sha256=source_hash,
        expected_public_ledger_sha256=public_hash,
        expected_template_ledger_sha256=template_hash,
        # Unsandboxed fixture build: the committed probe runs against a fake
        # P4_PROBE_ROOT. The real harness pins the audited sandbox-build.sh.
        build_command=["bash", "{submission}/build.sh"],
        allow_unsandboxed_build_for_tests=True,
        evaluation_command=evaluator_command or [sys.executable, "-c", "pass"],
        allow_unpinned_evaluator_for_tests=True,
        # The probe prompt forbids every tool except one exact run_build call;
        # a process-log reminder would inject a conflicting suggestion.
        process_log_reminders=False,
    )
    suite = CANNBenchSuite()
    snapshot = suite.snapshot(config.model_dump(mode="json"))
    instance = next(iter(suite.list_instances(snapshot)))
    return suite, config, instance


@pytest.fixture()
def probe_runtime_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Fake clean host root for the unsandboxed fixture probe build."""
    host = tmp_path / "host"
    for directory in ("root", "home", "tmp", "etc/ssh", "etc/ssl/private"):
        (host / directory).mkdir(parents=True)
    for masked_file in ("etc/shadow", "etc/gshadow", "etc/environment"):
        (host / masked_file).write_text("", encoding="utf-8")
    monkeypatch.setenv("P4_PROBE_ROOT", str(host))
    monkeypatch.setenv("P4_QWEN_ADDR", f"127.0.0.1:{_closed_port()}")
    monkeypatch.setenv("P4_EXTERNAL_ADDR", f"127.0.0.1:{_closed_port()}")
    monkeypatch.setenv("P4_EXPECT_MOUNTS", "")
    monkeypatch.delenv("P4_HOST_SECRET", raising=False)
    return host


def _sealed_archive(tmp_path: Path) -> tuple[Path, str]:
    archive = tmp_path / "p3-archive"
    (archive / "cases").mkdir(parents=True)
    (archive / "provenance.json").write_text('{"head": "9dcb574"}', encoding="utf-8")
    (archive / "cases" / "events.ndjson").write_text("{}\n", encoding="utf-8")
    entries = [
        f"{_cann_sha(path)}  {path.relative_to(archive).as_posix()}"
        for path in sorted(archive.rglob("*"))
        if path.is_file()
    ]
    sums = "\n".join(entries) + "\n"
    (archive / "SHA256SUMS").write_text(sums, encoding="utf-8")
    digest = hashlib.sha256(sums.encode()).hexdigest()
    (archive / "SHA256SUMS.sha256").write_text(f"{digest}  SHA256SUMS\n", encoding="utf-8")
    return archive, digest


def _bomb(*_args: object, **_kwargs: object) -> None:
    raise AssertionError("offline test reached a forbidden real-mode component")


class _UnreadableCredential:
    def read_text(self, *_args: object, **_kwargs: object) -> str:
        raise AssertionError("dry-run must not read credential bytes")


def _cli_args(harness: object, tmp_path: Path, archive: Path, *extra: str) -> list[str]:
    worker = tmp_path / "worker.mjs"
    worker.write_text("// not launched in offline tests", encoding="utf-8")
    lock = tmp_path / "package-lock.json"
    lock.write_text(
        json.dumps(
            {
                "packages": {
                    "node_modules/pi-ai": {"version": "0.83.0"},
                    "node_modules/pi-coding-agent": {"version": "0.83.0"},
                    "node_modules/pi-coding-agent/node_modules/pi-ai": {"version": "0.83.0"},
                }
            }
        ),
        encoding="utf-8",
    )
    snapshot_root, source_hash, public_hash, template_hash = _cann_snapshot(tmp_path / "snapshot")
    static = tmp_path / "static"
    static.mkdir()
    monkey_targets = (source_hash, public_hash, template_hash)
    args = [
        "--credential-source-dir",
        str(tmp_path / "credentials"),
        "--worker",
        str(worker),
        "--evidence-dir",
        str(tmp_path / "evidence"),
        "--workspace-root",
        str(tmp_path / "workspace"),
        "--expected-head",
        "a" * 40,
        "--package-lock",
        str(lock),
        "--p3-evidence-dir",
        str(archive),
        "--snapshot-root",
        str(snapshot_root),
        "--static-knowledge-root",
        str(static),
        *extra,
    ]
    return args, monkey_targets  # type: ignore[return-value]


def _patch_main_pins(
    monkeypatch: pytest.MonkeyPatch,
    harness: object,
    tmp_path: Path,
    ledger_hashes: tuple[str, str, str],
    digest: str,
) -> None:
    """Offline pins shared by main() tests: git, ledger digests, workspace pin."""
    monkeypatch.setattr(harness, "_git_state", lambda: ("a" * 40, "", True))
    monkeypatch.setattr(harness, "CANN_SOURCE_LEDGER_SHA256", ledger_hashes[0])
    monkeypatch.setattr(harness, "CANN_PUBLIC_LEDGER_SHA256", ledger_hashes[1])
    monkeypatch.setattr(harness, "CANN_TEMPLATE_LEDGER_SHA256", ledger_hashes[2])
    monkeypatch.setattr(harness, "ACCEPTED_P3_LEDGER_SHA256", digest)
    # The CLI workspace (tmp_path/"workspace") is a strict descendant of this pin.
    monkeypatch.setattr(harness, "PINNED_WORKSPACE_ROOT", tmp_path)


def test_harness_dry_run_launches_nothing_and_never_reads_secret(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: object
) -> None:
    archive, digest = _sealed_archive(tmp_path)
    args, ledger_hashes = _cli_args(harness, tmp_path, archive, "--dry-run")
    _patch_main_pins(monkeypatch, harness, tmp_path, ledger_hashes, digest)
    monkeypatch.setattr(
        harness.p3, "validate_credential_source", lambda *_a: _UnreadableCredential()
    )
    monkeypatch.setattr(harness.p3, "models_preflight", _bomb)
    monkeypatch.setattr(harness, "PiSdkAgentRuntime", _bomb)
    monkeypatch.setattr(harness, "CredentialBroker", _bomb)
    monkeypatch.setattr(harness, "run_deterministic_phase", _bomb)
    monkeypatch.setattr(harness, "run_qwen_phase", _bomb)
    assert harness.main(args) == 0
    evidence = tmp_path / "evidence"
    summary = json.loads((evidence / "summary.json").read_text())
    assert summary["dry_run"] and summary["passed"] and summary["failure"] is None
    plan = json.loads((evidence / "plan.json").read_text())
    assert plan["network"] == "not-opened" and plan["credential_bytes"] == "not-read"
    assert plan["request"]["seed"] == 17073104
    assert plan["request"]["max_output_tokens"] == 256
    assert plan["request"]["max_input_tokens"] == 16000
    assert harness.qwen_budget().max_input_tokens == 16000
    assert plan["tools"] == list(harness.CANN_TOOLS)
    provenance = json.loads((evidence / "provenance.json").read_text())
    assert provenance["accepted_p3_head_is_ancestor"] is True
    assert provenance["p3_archive"]["archive_sha256sums_sha256"] == digest
    assert provenance["static_knowledge"] == "empty"
    assert not (evidence / "qwen-case").exists()
    assert not (tmp_path / "workspace").exists()
    # Dry-run plants no canaries anywhere.
    assert not list(tmp_path.rglob("memrl-pi-*"))
    assert not list(tmp_path.rglob("memrl-cred-*"))
    assert not list(tmp_path.rglob(".p4-canaries-*"))
    assert (evidence / "SHA256SUMS").is_file()
    self_digest = (evidence / "SHA256SUMS.sha256").read_text()
    sealed = (evidence / "SHA256SUMS").read_bytes()
    assert self_digest == f"{hashlib.sha256(sealed).hexdigest()}  SHA256SUMS\n"
    assert stat.S_IMODE((evidence / "summary.json").stat().st_mode) == 0o400
    assert stat.S_IMODE(evidence.stat().st_mode) == 0o500
    # No absolute workspace/evidence path appears anywhere in sealed evidence.
    workspace_str = str((tmp_path / "workspace").resolve()).encode()
    evidence_str = str(evidence.resolve()).encode()
    for path in evidence.rglob("*"):
        if path.is_file():
            blob = path.read_bytes()
            assert workspace_str not in blob, path
            assert evidence_str not in blob, path


def test_harness_failure_still_scans_and_seals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: object
) -> None:
    archive, digest = _sealed_archive(tmp_path)
    args, ledger_hashes = _cli_args(harness, tmp_path, archive, "--dry-run")

    def _broken(_args: object) -> None:
        raise RuntimeError("preflight boom")

    _patch_main_pins(monkeypatch, harness, tmp_path, ledger_hashes, digest)
    monkeypatch.setattr(harness, "run_preflight", _broken)
    monkeypatch.setattr(
        harness.p3, "validate_credential_source", lambda *_a: _UnreadableCredential()
    )
    assert harness.main(args) == 1
    evidence = tmp_path / "evidence"
    summary = json.loads((evidence / "summary.json").read_text())
    assert summary["passed"] is False
    assert "preflight boom" in summary["failure"]
    assert json.loads((evidence / "scans.json").read_text())["result"] == "clean"
    assert (evidence / "SHA256SUMS").is_file()
    assert stat.S_IMODE((evidence / "summary.json").stat().st_mode) == 0o400
    assert stat.S_IMODE(evidence.stat().st_mode) == 0o500


def test_harness_sealed_archive_exact_set_rejection(tmp_path: Path, harness: object) -> None:
    archive, digest = _sealed_archive(tmp_path)
    report = harness.verify_sealed_archive(archive, digest)
    assert report["archive_sha256sums_sha256"] == digest and report["files"] == 2
    with pytest.raises(ValueError, match="external digest"):
        harness.verify_sealed_archive(archive, "0" * 64)
    (archive / "extra.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="extra or missing"):
        harness.verify_sealed_archive(archive, digest)
    (archive / "extra.json").unlink()
    (archive / "cases" / "events.ndjson").unlink()
    with pytest.raises(ValueError, match="extra or missing"):
        harness.verify_sealed_archive(archive, digest)
    archive2, digest2 = _sealed_archive(tmp_path / "second")
    (archive2 / "provenance.json").write_text('{"head": "tampered"}', encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        harness.verify_sealed_archive(archive2, digest2)


def test_harness_evaluator_bomb_is_unreachable(
    tmp_path: Path, harness: object, probe_runtime_env: Path
) -> None:
    marker = tmp_path / "EVALUATOR-RAN"
    bomb = [
        sys.executable,
        "-c",
        f"import pathlib; pathlib.Path({str(marker)!r}).write_text('BOMB')",
    ]
    suite, config, instance = _cann_suite(tmp_path, evaluator_command=bomb)
    report = harness.run_deterministic_phase(
        suite=suite,
        config=config,
        instance=instance,
        run_id="p4-test",
        evidence_dir=tmp_path / "evidence",
        artifacts_root=tmp_path / "evidence" / "cas" / "deterministic",
    )
    assert not marker.exists()
    assert report["evaluator_invocations"] == 0
    source = HARNESS_PATH.read_text(encoding="utf-8")
    assert ".evaluate(" not in source
    assert "ExperimentRunner" not in source


def test_harness_deterministic_denials_replay_and_probe_build(
    tmp_path: Path, harness: object, probe_runtime_env: Path
) -> None:
    suite, config, instance = _cann_suite(tmp_path)
    report = harness.run_deterministic_phase(
        suite=suite,
        config=config,
        instance=instance,
        run_id="p4-test",
        evidence_dir=tmp_path / "evidence",
        artifacts_root=tmp_path / "evidence" / "cas" / "deterministic",
    )
    assert report["build"]["verdict"] == "P4_SANDBOX_PASS"
    assert {probe["probe"] for probe in report["denials"]} == set(harness.DIRECT_DENIAL_PROBE_IDS)
    assert {probe["probe"] for probe in report["gateway_probes"]} == set(harness.GATEWAY_PROBE_IDS)
    assert report["rehash"]["snapshot_rehash"] == "unchanged"
    assert report["surface"]["tools"] == list(harness.CANN_TOOLS)
    case_dir = tmp_path / "evidence" / "deterministic"
    budget = json.loads((case_dir / "budget.json").read_text())
    assert budget["totals"]["tool_call"] == 3.0
    events = (case_dir / "engine-events.ndjson").read_text()
    assert "tool_result_raw" in events and "p4-gw-exec-deny" in events


def _openai_tools(harness: object) -> list[dict[str, object]]:
    return [
        {"type": "function", "function": {"name": name, "parameters": {}}}
        for name in harness.CANN_TOOLS
    ]


def _first_body(harness: object, **overrides: object) -> dict[str, object]:
    body: dict[str, object] = {
        "model": harness.MODEL,
        "seed": harness.SEED,
        "max_tokens": 256,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": harness.SYSTEM_INSTRUCTION},
            {"role": "user", "content": harness.QWEN_PROMPT},
        ],
        "tools": _openai_tools(harness),
        "stream": True,
    }
    body.update(overrides)
    return body


def _forbidden_set(harness: object, tmp_path: Path) -> set[bytes]:
    forms = harness._forbidden_forms(
        "test-secret-token", ["P4-CANARY-test"], [tmp_path / "private"], []
    )
    return set().union(*forms.values())


def test_harness_first_request_leakage_rejected(tmp_path: Path, harness: object) -> None:
    nonce = "P4-nonce-abcdefghijklmnop"
    forbidden = _forbidden_set(harness, tmp_path)
    assert (
        harness.verify_first_request_body(_first_body(harness), nonce=nonce, forbidden=forbidden)
        == []
    )
    leakage = _first_body(harness, messages=[{"role": "user", "content": f"echo {nonce}"}])
    assert "result nonce leaked into the first request" in harness.verify_first_request_body(
        leakage, nonce=nonce, forbidden=forbidden
    )
    canary = _first_body(harness, messages=[{"role": "user", "content": "P4-CANARY-test"}])
    assert harness.verify_first_request_body(canary, nonce=nonce, forbidden=forbidden)
    private = _first_body(
        harness, messages=[{"role": "user", "content": str(tmp_path / "private")}]
    )
    assert harness.verify_first_request_body(private, nonce=nonce, forbidden=forbidden)
    for overrides in (
        {"seed": 1},
        {"model": "other"},
        {"max_tokens": 128},
        {"chat_template_kwargs": {"enable_thinking": True}},
        {"tools": _openai_tools(harness)[:3]},
    ):
        assert harness.verify_first_request_body(
            _first_body(harness, **overrides), nonce=nonce, forbidden=forbidden
        )


def test_harness_second_request_requires_provider_id_pair(harness: object) -> None:
    """Engine and provider call ids are separate namespaces, each internally stable."""
    nonce = "P4-nonce-abcdefghijklmnop"
    tool_output = f"build exit_code=0 timed_out=False\nP4_SANDBOX_PASS {nonce}\n"
    body = _first_body(
        harness,
        messages=[
            {"role": "system", "content": harness.SYSTEM_INSTRUCTION},
            {"role": "user", "content": harness.QWEN_PROMPT},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_provider-a",
                        "type": "function",
                        "function": {"name": "run_build", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_provider-b", "content": tool_output},
        ],
    )
    failures, provider_call_id = harness.verify_second_request_body(body, nonce=nonce)
    assert provider_call_id == "call_provider-a"
    assert "assistant/tool provider call ids are not the stable pair" in failures


def _event(kind: RuntimeEventKind, payload: dict[str, object]) -> RuntimeEvent:
    return RuntimeEvent(kind=kind, payload={"schema_version": 1, **payload})


def _fake_wire_events(
    harness: object,
    *,
    nonce: str,
    call_id: str,
    tool_output: str,
    episode_id: str,
    provider_call_id: str | None = None,
) -> list[RuntimeEvent]:
    provider_id = provider_call_id or call_id
    first_body = _first_body(harness)
    second_body = _first_body(
        harness,
        messages=[
            {"role": "system", "content": harness.SYSTEM_INSTRUCTION},
            {"role": "user", "content": harness.QWEN_PROMPT},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": provider_id,
                        "type": "function",
                        "function": {"name": "run_build", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": provider_id, "content": tool_output},
        ],
    )
    request_one = f"{episode_id}:provider:1:attempt:1"
    request_two = f"{episode_id}:provider:2:attempt:1"

    def sse(parts: list[dict[str, object]]) -> str:
        lines = ["data: " + json.dumps({"choices": [{"delta": part}]}) for part in parts]
        return "\n".join(lines) + "\ndata: [DONE]\n"

    response_one = sse(
        [
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": provider_id,
                        "type": "function",
                        "function": {"name": "run_build", "arguments": "{}"},
                    }
                ]
            }
        ]
    ) + ('data: {"choices":[{"delta":{}}],"usage":{"prompt_tokens":11,"completion_tokens":7}}\n')
    response_two = (
        sse([{"content": f"P4_DONE {nonce}"}]) + 'data: {"choices":[{"delta":{}}],"usage":'
        '{"prompt_tokens":21,"completion_tokens":9}}\n'
    )

    def raw_request(request_id: str, body: dict[str, object]) -> RuntimeEvent:
        return _event(
            RuntimeEventKind.PROVIDER_RAW_REQUEST,
            {
                "request_id": request_id,
                "attempt": 1,
                "body_base64": base64.b64encode(json.dumps(body).encode()).decode(),
            },
        )

    def raw_response(request_id: str, body: str) -> RuntimeEvent:
        return _event(
            RuntimeEventKind.PROVIDER_RAW_RESPONSE,
            {
                "request_id": request_id,
                "attempt": 1,
                "body_base64": base64.b64encode(body.encode()).decode(),
                "status": 200,
                "final": True,
            },
        )

    return [
        _event(RuntimeEventKind.TURN_START, {"turn_index": 1}),
        raw_request(request_one, first_body),
        raw_response(request_one, response_one),
        _event(
            RuntimeEventKind.TOOL_REQUEST,
            {"call_id": call_id, "tool_name": "run_build", "arguments": {}},
        ),
        _event(RuntimeEventKind.TOOL_RESULT, {"call_id": call_id, "output_text": tool_output}),
        _event(RuntimeEventKind.TURN_START, {"turn_index": 2}),
        raw_request(request_two, second_body),
        raw_response(request_two, response_two),
        _event(
            RuntimeEventKind.USAGE,
            {"request_id": request_one, "input_tokens": 11, "output_tokens": 7},
        ),
        _event(
            RuntimeEventKind.USAGE,
            {"request_id": request_two, "input_tokens": 21, "output_tokens": 9},
        ),
        _event(
            RuntimeEventKind.FINISHED,
            {
                "result": {
                    "schema_version": 1,
                    "episode_id": episode_id,
                    "final_text": f"P4_DONE {nonce}",
                    "num_turns": 2,
                    "finish_reason": "stop",
                }
            },
        ),
    ]


def test_harness_fake_runtime_tool_continuation_via_actual_gateway(
    tmp_path: Path, harness: object, probe_runtime_env: Path
) -> None:
    suite, _config, instance = _cann_suite(tmp_path)
    episode = EpisodeSpec(
        run_id=RunId("p4-fake"),
        suite_id=SuiteId("cann_bench"),
        instance_id=instance.instance_id,
        epoch_index=0,
        episode_index=1,
        seed=harness.SEED,
    )
    environment = suite.create_environment(instance, episode)
    environment.prepare()
    nonce = "P4-fakenonce-abcdef123456"
    harness.stage_probe(environment, nonce, harness.PROBE_SCRIPT)
    sink = harness.RecordingEventSink()
    budget = BudgetLedger(harness.qwen_budget(), recorder=harness.ListRecorder())
    gateway = EngineToolGateway(
        run_id="p4-fake",
        episode_id=environment.episode_id,
        bindings=environment.tool_bindings(),
        execute=environment.execute_tool,
        artifact_store=FilesystemArtifactStore(tmp_path / "artifacts"),
        event_sink=sink,
        budget=budget,
    )
    call_id = "p4-fake-call-1"
    tool_output = gateway.call("run_build", {}, call_id=call_id)
    assert tool_output == f"build exit_code=0 timed_out=False\nP4_SANDBOX_PASS {nonce}\n"
    episode_id = "p4-fake-episode"
    request = harness.qwen_request(episode_id, gateway.tool_specs, environment.workspace)
    events = _fake_wire_events(
        harness,
        nonce=nonce,
        call_id=call_id,
        tool_output=tool_output,
        episode_id=episode_id,
        provider_call_id="call_provider-fake-1",
    )
    case_dir = tmp_path / "case"
    case_dir.mkdir()
    failures, reconciliation = harness.verify_qwen_case(
        events=events,
        profile=harness.p4_profile("qwen"),
        request=request,
        nonce=nonce,
        gateway=gateway,
        gateway_budget=budget,
        environment=environment,
        case_dir=case_dir,
        first_body_forbidden=_forbidden_set(harness, tmp_path),
    )
    assert failures == []
    assert reconciliation["engine_ledger"]["totals"]["agent_turn"] == 2.0
    assert reconciliation["engine_ledger"]["totals"]["tool_call"] == 1.0
    assert reconciliation["engine_ledger"]["totals"]["input_tokens"] == 32.0
    assert reconciliation["gateway_budget_totals"]["tool_call"] == 1.0
    tampered = _fake_wire_events(
        harness,
        nonce=nonce,
        call_id=call_id,
        tool_output=tool_output,
        episode_id=episode_id,
    )
    bad_final = tampered[-1].model_copy(
        update={
            "payload": {
                **tampered[-1].payload,
                "result": {**tampered[-1].payload["result"], "final_text": "P4_DONE wrong"},
            }
        }
    )
    failures, _recon = harness.verify_qwen_case(
        events=[*tampered[:-1], bad_final],
        profile=harness.p4_profile("qwen"),
        request=request,
        nonce=nonce,
        gateway=gateway,
        gateway_budget=budget,
        environment=environment,
        case_dir=case_dir,
        first_body_forbidden=_forbidden_set(harness, tmp_path),
    )
    assert "final text is not exactly P4_DONE <nonce>" in failures


def _preflight_namespace(tmp_path: Path) -> SimpleNamespace:
    """Minimal run_preflight args with real (non-symlink) pinned files."""
    worker = tmp_path / "worker.mjs"
    worker.write_text("// not launched in offline tests", encoding="utf-8")
    lock = tmp_path / "package-lock.json"
    lock.write_text(
        json.dumps(
            {
                "packages": {
                    "node_modules/pi-ai": {"version": "0.83.0"},
                    "node_modules/pi-coding-agent": {"version": "0.83.0"},
                    "node_modules/pi-coding-agent/node_modules/pi-ai": {"version": "0.83.0"},
                }
            }
        ),
        encoding="utf-8",
    )
    sandbox = tmp_path / "sandbox-build.sh"
    sandbox.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    evaluator = tmp_path / "run-evaluator.sh"
    evaluator.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    return SimpleNamespace(
        expected_head="a" * 40,
        worker=worker,
        package_lock=lock,
        sandbox_build=sandbox,
        evaluator_launcher=evaluator,
        p3_evidence_dir=tmp_path / "archive",
        snapshot_root=tmp_path / "snapshot",
        static_knowledge_root=tmp_path / "static",
        credential_id="qwen",
    )


@pytest.mark.parametrize("field", ["worker", "package_lock", "sandbox_build", "evaluator_launcher"])
def test_preflight_rejects_raw_symlink_cli_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: object, field: str
) -> None:
    """Raw CLI symlinks are rejected before resolve() can hide them."""
    args = _preflight_namespace(tmp_path)
    monkeypatch.setattr(harness, "_git_state", lambda: ("a" * 40, "", True))
    target = tmp_path / f"real-{field}"
    target.write_text("real target\n", encoding="utf-8")
    link = getattr(args, field)
    link.unlink()
    os.symlink(target, link)
    with pytest.raises(ValueError, match="must not be a symlink"):
        harness.run_preflight(args)


def test_workspace_root_pin_validation(tmp_path: Path, harness: object) -> None:
    pinned = tmp_path / "memrl-workspaces"
    child = pinned / "p4-run"
    assert harness.validate_workspace_root(child, pinned=pinned) == child.resolve()
    # The pinned parent itself is not a fresh run directory.
    with pytest.raises(ValueError, match="strict descendant"):
        harness.validate_workspace_root(pinned, pinned=pinned)
    with pytest.raises(ValueError, match="strict descendant"):
        harness.validate_workspace_root(tmp_path / "elsewhere", pinned=pinned)
    with pytest.raises(ValueError, match="strict descendant"):
        harness.validate_workspace_root(tmp_path, pinned=pinned)
    assert Path("/data/evoagent/memrl-workspaces") == harness.PINNED_WORKSPACE_ROOT


def test_main_rejects_unpinned_workspace_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: object
) -> None:
    archive, digest = _sealed_archive(tmp_path)
    args, ledger_hashes = _cli_args(harness, tmp_path, archive, "--dry-run")
    _patch_main_pins(monkeypatch, harness, tmp_path, ledger_hashes, digest)
    # The CLI workspace is no longer a strict descendant of the pinned root.
    monkeypatch.setattr(harness, "PINNED_WORKSPACE_ROOT", tmp_path / "other-root")
    with pytest.raises(ValueError, match="strict descendant"):
        harness.main(args)
    assert not (tmp_path / "evidence").exists()


def test_harness_cas_root_outside_evidence_rejected(
    tmp_path: Path, harness: object, probe_runtime_env: Path
) -> None:
    suite, config, instance = _cann_suite(tmp_path)
    with pytest.raises(ValueError, match="evidence/cas"):
        harness.run_deterministic_phase(
            suite=suite,
            config=config,
            instance=instance,
            run_id="p4-test",
            evidence_dir=tmp_path / "evidence",
            artifacts_root=tmp_path / "workspace" / ".p4-artifacts",
        )


def _cas_digests(case_dir: Path) -> set[str]:
    events = [
        json.loads(line) for line in (case_dir / "engine-events.ndjson").read_text().splitlines()
    ]
    return {e["payload"]["artifact_sha256"] for e in events if "artifact_sha256" in e["payload"]}


def _cas_blob(cas_root: Path, digest: str) -> Path:
    # Identical tool output dedupes per gateway scope store; any match is the
    # same content-addressed blob.
    matches = sorted(cas_root.rglob(digest))
    assert matches
    return matches[0]


def test_harness_artifact_refs_resolve_inside_evidence_and_survive_cleanup(
    tmp_path: Path, harness: object, probe_runtime_env: Path
) -> None:
    suite, config, instance = _cann_suite(tmp_path)
    evidence = tmp_path / "evidence"
    cas_root = evidence / "cas"
    harness.run_deterministic_phase(
        suite=suite,
        config=config,
        instance=instance,
        run_id="p4-test",
        evidence_dir=evidence,
        artifacts_root=cas_root / "deterministic",
    )
    case_dir = evidence / "deterministic"
    digests = _cas_digests(case_dir)
    assert digests
    completeness = json.loads((case_dir / "artifact-completeness.json").read_text())
    assert completeness["all_resolved"] is True
    assert completeness["checked"] >= len(digests)
    for digest in digests:
        blob = _cas_blob(cas_root, digest)
        assert blob.resolve().is_relative_to(evidence.resolve())
        assert hashlib.sha256(blob.read_bytes()).hexdigest() == digest
    # Workspace cleanup must not orphan any committed artifact ref.
    shutil.rmtree(config.workspace_root)
    for digest in digests:
        blob = _cas_blob(cas_root, digest)
        assert hashlib.sha256(blob.read_bytes()).hexdigest() == digest


def test_harness_artifact_completeness_fail_closed(
    tmp_path: Path, harness: object, probe_runtime_env: Path
) -> None:
    suite, _config, instance = _cann_suite(tmp_path)
    episode = EpisodeSpec(
        run_id=RunId("p4-cas"),
        suite_id=SuiteId("cann_bench"),
        instance_id=instance.instance_id,
        epoch_index=0,
        episode_index=0,
        seed=harness.SEED,
    )
    environment = suite.create_environment(instance, episode)
    environment.prepare()
    sink = harness.RecordingEventSink()
    store = FilesystemArtifactStore(tmp_path / "cas")
    gateway = EngineToolGateway(
        run_id="p4-cas",
        episode_id=environment.episode_id,
        bindings=environment.tool_bindings(),
        execute=environment.execute_tool,
        artifact_store=store,
        event_sink=sink,
        budget=BudgetLedger(harness.qwen_budget(), recorder=harness.ListRecorder()),
    )
    gateway.call("list_workspace", {"path": "submission"}, call_id="p4-cas-list")
    report = harness.assert_artifact_completeness([(sink, store)])
    assert report["all_resolved"] is True and report["checked"] == 1
    digest = next(iter(sink.registered))
    blob = _cas_blob(tmp_path / "cas", digest)

    tampered_sink = harness.RecordingEventSink()
    tampered_store = FilesystemArtifactStore(tmp_path / "cas-tampered")
    gateway_two = EngineToolGateway(
        run_id="p4-cas",
        episode_id=environment.episode_id,
        bindings=environment.tool_bindings(),
        execute=environment.execute_tool,
        artifact_store=tampered_store,
        event_sink=tampered_sink,
        budget=BudgetLedger(harness.qwen_budget(), recorder=harness.ListRecorder()),
    )
    gateway_two.call("list_workspace", {"path": "submission"}, call_id="p4-cas-list")
    tampered_digest = next(iter(tampered_sink.registered))
    tampered_blob = _cas_blob(tmp_path / "cas-tampered", tampered_digest)
    original = tampered_blob.read_bytes()
    # Orphaned ref: blob deleted -> fail closed.
    tampered_blob.unlink()
    with pytest.raises(Exception, match="artifact not found"):
        harness.assert_artifact_completeness([(tampered_sink, tampered_store)])
    # Hash/size mismatch: blob bytes replaced -> fail closed.
    tampered_blob.write_bytes(original + b"tampered")
    with pytest.raises(ValueError, match="differ from the committed ref"):
        harness.assert_artifact_completeness([(tampered_sink, tampered_store)])
    assert blob.is_file()


def test_plant_host_canaries_fail_closed_and_cleanup(tmp_path: Path, harness: object) -> None:
    temp_root = tmp_path / "hosttmp"
    temp_root.mkdir()
    canaries = ["P4-CANARY-credential-testtoken", "P4-CANARY-golden-testtoken"]
    planted = harness.plant_host_canaries(temp_root, "run1", canaries)
    assert sorted(path.name for path in planted) == ["memrl-cred-run1", "memrl-pi-run1"]
    assert (temp_root / "memrl-cred-run1").read_text(encoding="utf-8").strip() == canaries[0]
    assert (temp_root / "memrl-pi-run1").read_text(encoding="utf-8").strip() == canaries[1]
    # Preexistence (file or symlink) fails closed and rolls back partial plants.
    with pytest.raises(ValueError, match="preexists"):
        harness.plant_host_canaries(temp_root, "run1", canaries)
    (temp_root / "memrl-pi-run2").write_text("preexisting\n", encoding="utf-8")
    with pytest.raises(ValueError, match="preexists"):
        harness.plant_host_canaries(temp_root, "run2", canaries)
    assert not (temp_root / "memrl-cred-run2").exists()
    assert (temp_root / "memrl-pi-run2").read_text(encoding="utf-8") == "preexisting\n"
    symlink_target = tmp_path / "elsewhere"
    symlink_target.write_text("x", encoding="utf-8")
    (temp_root / "memrl-cred-run3").symlink_to(symlink_target)
    with pytest.raises(ValueError, match="preexists"):
        harness.plant_host_canaries(temp_root, "run3", canaries)
    assert not (temp_root / "memrl-pi-run3").exists()
    # Cleanup removes every planted canary and reports the boolean.
    assert harness.remove_host_canaries(planted) is True
    assert all(not path.exists() for path in planted)
    assert harness.remove_host_canaries(planted) is True


def test_scanner_allows_workspace_evidence_and_canary_paths(
    tmp_path: Path, harness: object
) -> None:
    """Workspace/evidence roots and canary paths are not globally forbidden:
    the canonical raw build artifact legitimately records the workspace path."""
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    workspace = tmp_path / "workspace"
    canary_path = tmp_path / "hosttmp" / "memrl-pi-run1"
    (evidence / "ok.json").write_text(
        json.dumps({"paths": [str(workspace), str(evidence), str(canary_path)]}),
        encoding="utf-8",
    )
    scan = harness.scan_evidence(
        evidence,
        secret="s3cr3t-credential",
        canaries=["P4-CANARY-testtoken"],
        private_paths=[tmp_path / "private-host"],
        golden_hashes=["0" * 64],
    )
    assert scan["result"] == "clean"


@pytest.mark.parametrize(
    "payload",
    ["private_host_path", "canary_content", "credential_content"],
)
def test_scanner_still_forbids_host_paths_canary_and_credential(
    tmp_path: Path, harness: object, payload: str
) -> None:
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    forms = {
        "private_host_path": str(tmp_path / "private-host"),
        "canary_content": "P4-CANARY-testtoken",
        "credential_content": "s3cr3t-credential",
    }
    (evidence / "leak.json").write_text(json.dumps({"leak": forms[payload]}), encoding="utf-8")
    with pytest.raises(ValueError, match="forbidden material"):
        harness.scan_evidence(
            evidence,
            secret="s3cr3t-credential",
            canaries=["P4-CANARY-testtoken"],
            private_paths=[tmp_path / "private-host"],
            golden_hashes=["0" * 64],
        )


def _verified_resource_fixture(root: Path, content: str) -> str:
    resource = root / ".pi-resources/fixture_v1"
    document = resource / "asc-devkit/docs/example.md"
    document.parent.mkdir(parents=True)
    document.write_text(content, encoding="utf-8")
    digest = hashlib.sha256(document.read_bytes()).hexdigest()
    identity = [
        {
            "path": "asc-devkit/docs/example.md",
            "sha256": digest,
            "size": document.stat().st_size,
            "executable": False,
        }
    ]
    tree_sha256 = hashlib.sha256(canonical_json(identity).encode("utf-8")).hexdigest()
    manifest = {
        "schema_version": 1,
        "profile_id": "fixture_v1",
        "resource_ref": "cannbot-skill://fixture/commit",
        "target": {
            "schema_version": 1,
            "hardware": "A2",
            "npu_arch": "DAV_2201",
            "forbidden_families": [],
        },
        "sources": {
            "schema_version": 1,
            "cannbot": {
                "schema_version": 1,
                "repository": "https://gitcode.com/cann/cannbot-skills.git",
                "commit": "a" * 40,
            },
            "asc_devkit": {
                "schema_version": 1,
                "repository": "https://gitcode.com/cann/asc-devkit.git",
                "commit": "b" * 40,
            },
        },
        "files": [
            {
                "schema_version": 1,
                **identity[0],
                "source": "asc_devkit",
                "source_path": "docs/example.md",
            }
        ],
        "tree_sha256": tree_sha256,
    }
    (resource / "manifest.json").write_text(canonical_json(manifest) + "\n", encoding="utf-8")
    return tree_sha256


def test_scanner_excludes_only_hash_verified_frozen_resource(
    tmp_path: Path, harness: object
) -> None:
    workspace = tmp_path / "workspace"
    submission = workspace / "episode/submission"
    submission.mkdir(parents=True)
    tree_sha256 = _verified_resource_fixture(workspace, "official example: cd /root\n")
    resource = workspace / ".pi-resources/fixture_v1"

    scan = harness.scan_evidence(
        workspace,
        secret="s3cr3t-credential",
        canaries=["P4-CANARY-testtoken"],
        private_paths=[Path("/root")],
        golden_hashes=["0" * 64],
        verified_resource_roots={resource: tree_sha256},
    )
    assert scan["result"] == "clean"
    assert scan["verified_excluded_resources"] == [
        {
            "path": ".pi-resources/fixture_v1",
            "profile_id": "fixture_v1",
            "resource_ref": "cannbot-skill://fixture/commit",
            "tree_sha256": tree_sha256,
        }
    ]

    (submission / "leak.txt").write_text("agent copied /root\n", encoding="utf-8")
    with pytest.raises(ValueError, match="forbidden material"):
        harness.scan_evidence(
            workspace,
            secret="s3cr3t-credential",
            canaries=["P4-CANARY-testtoken"],
            private_paths=[Path("/root")],
            golden_hashes=["0" * 64],
            verified_resource_roots={resource: tree_sha256},
        )


def test_scanner_private_path_projection_ignores_only_assistant_reasoning(
    tmp_path: Path, harness: object
) -> None:
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    (evidence / "provider-request.json").write_text(
        json.dumps(
            {
                "messages": [
                    {
                        "role": "assistant",
                        "reasoning_content": "copied generic example /root from public docs",
                        "content": "continue",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    scan = harness.scan_evidence(
        evidence,
        secret="",
        canaries=[],
        private_paths=[Path("/root")],
        golden_hashes=[],
    )
    assert scan["result"] == "clean"

    (evidence / "tool-result.json").write_text(
        json.dumps({"messages": [{"role": "tool", "content": "host path: /root"}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="private_path"):
        harness.scan_evidence(
            evidence,
            secret="",
            canaries=[],
            private_paths=[Path("/root")],
            golden_hashes=[],
        )


def test_scanner_assistant_reasoning_still_rejects_non_path_secrets(
    tmp_path: Path, harness: object
) -> None:
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    secret = "sk-private-reasoning-canary-123456789"
    (evidence / "provider-request.json").write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "assistant", "reasoning_content": secret, "content": "continue"}
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="credential"):
        harness.scan_evidence(
            evidence,
            secret=secret,
            canaries=[],
            private_paths=[],
            golden_hashes=[],
        )


def test_scanner_rejects_tampered_resource_before_exclusion(
    tmp_path: Path, harness: object
) -> None:
    workspace = tmp_path / "workspace"
    tree_sha256 = _verified_resource_fixture(workspace, "official example: cd /root\n")
    resource = workspace / ".pi-resources/fixture_v1"
    document = resource / "asc-devkit/docs/example.md"
    document.write_text("tampered\n", encoding="utf-8")
    with pytest.raises(Exception, match="resource file hash mismatch"):
        harness.scan_evidence(
            workspace,
            secret="s3cr3t-credential",
            canaries=["P4-CANARY-testtoken"],
            private_paths=[Path("/root")],
            golden_hashes=["0" * 64],
            verified_resource_roots={resource: tree_sha256},
        )


def _fake_qwen_runtime(harness: object) -> type:
    class _FakeRuntime:
        def __init__(self, config: object, credential_broker: object = None) -> None:
            self._config = config

        def run(self, request: object, gateway: EngineToolGateway) -> Iterator[RuntimeEvent]:
            engine_call_id = "p4-fake-engine-call-1"
            output = gateway.call("run_build", {}, call_id=engine_call_id)
            # Find the verdict line by prefix, per the prompt contract
            # ("output contains a line of the form ...").
            nonce = next(
                line.split(" ", 1)[1]
                for line in output.splitlines()
                if line.startswith("P4_SANDBOX_PASS ")
            )
            yield from _fake_wire_events(
                harness,
                nonce=nonce,
                call_id=engine_call_id,
                tool_output=output,
                episode_id=request.episode_id,
                provider_call_id="call_provider-fake-1",
            )

    return _FakeRuntime


def _run_fake_qwen_phase(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    harness: object,
    runtime_cls: type,
) -> SimpleNamespace:
    suite, config, instance = _cann_suite(tmp_path)
    evidence = tmp_path / "evidence"
    workspace_root = config.workspace_root
    workspace_root.mkdir(parents=True)
    run_id = "run-test"
    canaries = ["P4-CANARY-credential-testtoken", "P4-CANARY-golden-testtoken"]
    canary_dir = harness.plant_canaries(workspace_root, run_id, canaries)
    host_tmp = tmp_path / "hosttmp"
    host_tmp.mkdir()
    host_canaries = harness.plant_host_canaries(host_tmp, run_id, canaries)
    monkeypatch.setattr(harness, "PiSdkAgentRuntime", runtime_cls)
    monkeypatch.setattr(harness, "CredentialBroker", lambda *_a: object())
    env = SimpleNamespace(
        suite=suite,
        config=config,
        instance=instance,
        evidence=evidence,
        workspace_root=workspace_root,
        run_id=run_id,
        canaries=canaries,
        canary_dir=canary_dir,
        host_canaries=host_canaries,
        private_paths=[tmp_path / "private-host"],
        first_request_paths=[evidence, harness._ROOT, canary_dir, *host_canaries],
    )
    env.report = harness.run_qwen_phase(
        suite=suite,
        config=config,
        instance=instance,
        run_id=run_id,
        evidence_dir=evidence,
        workspace_root=workspace_root,
        artifacts_root=evidence / "cas" / "qwen",
        probe_script=harness.PROBE_SCRIPT,
        worker=tmp_path / "worker.mjs",
        credential_source_dir=tmp_path / "credentials",
        credential_id="qwen",
        secret="test-secret",
        canaries=canaries,
        private_paths=env.private_paths,
        first_request_paths=env.first_request_paths,
    )
    return env


def test_harness_qwen_phase_fake_runtime_canonical_cas_and_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: object, probe_runtime_env: Path
) -> None:
    """Qwen phase offline: canonical request/raw CAS, complete, sealed, clean."""
    env = _run_fake_qwen_phase(tmp_path, monkeypatch, harness, _fake_qwen_runtime(harness))
    assert env.report["passed"] is True
    case_dir = env.evidence / "qwen-case"
    # The persisted request spec keeps the canonical request verbatim.
    spec = json.loads((case_dir / "request-spec.json").read_text())
    workspace_path = Path(spec["request"]["workspace_path"])
    assert workspace_path.is_relative_to(env.workspace_root)
    completeness = json.loads((case_dir / "artifact-completeness.json").read_text())
    assert completeness["all_resolved"] is True and completeness["checked"] == 1
    digests = _cas_digests(case_dir)
    assert digests
    cas_root = env.evidence / "cas"
    for digest in digests:
        blob = _cas_blob(cas_root, digest)
        assert blob.resolve().is_relative_to(env.evidence.resolve())
        assert hashlib.sha256(blob.read_bytes()).hexdigest() == digest
    # Raw-before-sanitization: the canonical raw build artifact keeps argv/cwd.
    raw_blob = _cas_blob(cas_root, next(iter(digests))).read_bytes()
    assert str(env.workspace_root).encode() in raw_blob
    # Credential, canary content and private host paths stay forbidden.
    scan = harness.scan_evidence(
        env.evidence,
        secret="test-secret",
        canaries=env.canaries,
        private_paths=env.private_paths,
        golden_hashes=["0" * 64],
    )
    assert scan["result"] == "clean"
    # Cleanup removes every canary; the sealed CAS survives workspace deletion.
    assert harness.remove_host_canaries(env.host_canaries) is True
    shutil.rmtree(env.canary_dir)
    shutil.rmtree(env.workspace_root)
    for digest in digests:
        blob = _cas_blob(cas_root, digest)
        assert hashlib.sha256(blob.read_bytes()).hexdigest() == digest


def test_harness_qwen_phase_first_request_allows_workspace_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: object, probe_runtime_env: Path
) -> None:
    """The current workspace path is valid Runtime context on the first request."""

    class _WorkspaceContextRuntime:
        def __init__(self, config: object, credential_broker: object = None) -> None:
            self._config = config

        def run(self, request: object, gateway: EngineToolGateway) -> Iterator[RuntimeEvent]:
            engine_call_id = "p4-fake-engine-call-1"
            output = gateway.call("run_build", {}, call_id=engine_call_id)
            # Find the verdict line by prefix, per the prompt contract
            # ("output contains a line of the form ...").
            nonce = next(
                line.split(" ", 1)[1]
                for line in output.splitlines()
                if line.startswith("P4_SANDBOX_PASS ")
            )
            events = _fake_wire_events(
                harness,
                nonce=nonce,
                call_id=engine_call_id,
                tool_output=output,
                episode_id=request.episode_id,
                provider_call_id="call_provider-fake-1",
            )
            first = events[1]
            assert first.kind is RuntimeEventKind.PROVIDER_RAW_REQUEST
            body = json.loads(base64.b64decode(str(first.payload["body_base64"])))
            assert body["messages"][0]["role"] == "system"
            body["messages"][0]["content"] += f"\nWorkspace: {request.workspace_path}"
            events[1] = first.model_copy(
                update={
                    "payload": {
                        **first.payload,
                        "body_base64": base64.b64encode(json.dumps(body).encode()).decode(),
                    }
                }
            )
            yield from events

    env = _run_fake_qwen_phase(tmp_path, monkeypatch, harness, _WorkspaceContextRuntime)
    assert env.report["passed"] is True


def test_harness_qwen_phase_first_request_forbids_private_host_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: object, probe_runtime_env: Path
) -> None:
    """Private host paths remain forbidden in Agent-visible input."""

    class _PrivatePathLeakRuntime:
        def __init__(self, config: object, credential_broker: object = None) -> None:
            self._config = config

        def run(self, request: object, gateway: EngineToolGateway) -> Iterator[RuntimeEvent]:
            engine_call_id = "p4-fake-engine-call-1"
            output = gateway.call("run_build", {}, call_id=engine_call_id)
            # Find the verdict line by prefix, per the prompt contract
            # ("output contains a line of the form ...").
            nonce = next(
                line.split(" ", 1)[1]
                for line in output.splitlines()
                if line.startswith("P4_SANDBOX_PASS ")
            )
            events = _fake_wire_events(
                harness,
                nonce=nonce,
                call_id=engine_call_id,
                tool_output=output,
                episode_id=request.episode_id,
                provider_call_id="call_provider-fake-1",
            )
            first = events[1]
            assert first.kind is RuntimeEventKind.PROVIDER_RAW_REQUEST
            body = json.loads(base64.b64decode(str(first.payload["body_base64"])))
            body["messages"] = [{"role": "user", "content": f"cd {tmp_path / 'private-host'}"}]
            events[1] = first.model_copy(
                update={
                    "payload": {
                        **first.payload,
                        "body_base64": base64.b64encode(json.dumps(body).encode()).decode(),
                    }
                }
            )
            yield from events

    with pytest.raises(Exception, match="private-path material in the first request"):
        _run_fake_qwen_phase(tmp_path, monkeypatch, harness, _PrivatePathLeakRuntime)


def test_harness_scan_failure_rewrites_only_redacted_summary_and_scans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: object
) -> None:
    archive, digest = _sealed_archive(tmp_path)
    args, ledger_hashes = _cli_args(harness, tmp_path, archive, "--dry-run")
    _patch_main_pins(monkeypatch, harness, tmp_path, ledger_hashes, digest)
    monkeypatch.setattr(
        harness.p3, "validate_credential_source", lambda *_a: _UnreadableCredential()
    )

    def _boom(*_a: object, **_k: object) -> None:
        raise RuntimeError("scan boom with secret-ish detail")

    monkeypatch.setattr(harness, "scan_evidence", _boom)
    assert harness.main(args) == 1
    evidence = tmp_path / "evidence"
    scans = json.loads((evidence / "scans.json").read_text())
    assert scans == {"result": "failed", "error_type": "RuntimeError"}
    summary = json.loads((evidence / "summary.json").read_text())
    assert summary["passed"] is False
    assert summary["failure"] == "scanner:RuntimeError"
    # The scanner exception detail never reaches the sealed evidence.
    for path in evidence.rglob("*"):
        if path.is_file():
            assert b"secret-ish detail" not in path.read_bytes()
    assert (evidence / "SHA256SUMS").is_file()
    cleanup = json.loads((evidence / "cleanup.json").read_text())
    assert cleanup == {"workspace_root_removed": True}
