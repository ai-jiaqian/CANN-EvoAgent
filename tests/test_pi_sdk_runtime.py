"""Pi subprocess adapter contract tests; no credentials or model calls."""

from __future__ import annotations

import base64
import hashlib
import json
import runpy
import sys
from pathlib import Path

import pytest

from memrl.contracts.runtime import (
    AgentMessage,
    AgentRunRequest,
    Budget,
    MemoryContext,
    RuntimeEventKind,
    ToolSpec,
)
from memrl.domain.base import canonical_json
from memrl.engine.errors import RuntimeBudgetExhaustedError
from memrl.runtimes.pi_sdk import (
    PiResourceBundleConfig,
    PiSdkAgentRuntime,
    PiSdkRuntimeConfig,
    PiSdkRuntimeError,
    PiSdkRuntimePaused,
    PiWorkerEnvironmentConfig,
    isolated_permissions,
    make_isolated_agent_dir,
    remove_isolated_agent_dir,
    sanitized_worker_env,
)


class Gateway:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, object], str]] = []

    def call(self, name: str, arguments: dict[str, object], *, call_id: str) -> str:
        self.calls.append((name, arguments, call_id))
        return "tool-output"


def test_worker_environment_is_default_deny_and_profile_proxy_is_explicit(
    tmp_path: Path,
) -> None:
    preload = tmp_path / "proxy-preload.mjs"
    preload.write_text("export {};\n")
    base = {
        "PATH": "/bin",
        "HTTPS_PROXY": "http://ambient.invalid:80",
        "API_TOKEN": "secret",
    }
    assert sanitized_worker_env(base) == {"PATH": "/bin"}

    explicit = PiWorkerEnvironmentConfig(
        proxy_url="http://proxy.example:80",
        node_preload_script=preload.resolve(),
    )
    env = sanitized_worker_env(base, explicit=explicit)
    assert env["HTTPS_PROXY"] == "http://proxy.example:80"
    assert env["https_proxy"] == "http://proxy.example:80"
    assert env["NODE_USE_ENV_PROXY"] == "1"
    assert env["NODE_OPTIONS"] == f"--import={preload.resolve()}"
    assert "API_TOKEN" not in env


def _request() -> AgentRunRequest:
    return AgentRunRequest(
        episode_id="ep-pi",
        budget=Budget(max_agent_turns=2),
        seed=3,
        tools=[ToolSpec(name="write_probe", description="write", input_schema={})],
    )


def _worker(tmp_path: Path, body: str) -> list[str]:
    path = tmp_path / "fake_worker.py"
    path.write_text(body, encoding="utf-8")
    return [sys.executable, str(path)]


def _runtime(tmp_path: Path, body: str) -> PiSdkAgentRuntime:
    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    (agent_dir / "auth.json").write_text("{}")
    return PiSdkAgentRuntime(
        PiSdkRuntimeConfig(
            worker_command=_worker(tmp_path, body), agent_dir=agent_dir, cwd=tmp_path
        )
    )


def _resource_bundle(tmp_path: Path) -> PiResourceBundleConfig:
    source = tmp_path / "resource-source"
    skill = source / "skills/fixture/SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("# fixture\n", encoding="utf-8")
    digest = hashlib.sha256(skill.read_bytes()).hexdigest()
    identity = [
        {
            "path": "skills/fixture/SKILL.md",
            "sha256": digest,
            "size": skill.stat().st_size,
            "executable": False,
        }
    ]
    tree_sha256 = hashlib.sha256(canonical_json(identity).encode()).hexdigest()
    resource_ref = "cannbot-skill://fixture/commit"
    (source / "manifest.json").write_text(
        canonical_json(
            {
                "schema_version": 1,
                "profile_id": "fixture_v1",
                "resource_ref": resource_ref,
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
                        "path": "skills/fixture/SKILL.md",
                        "source": "cannbot",
                        "source_path": "ops/fixture/SKILL.md",
                        "sha256": digest,
                        "size": skill.stat().st_size,
                        "executable": False,
                    }
                ],
                "tree_sha256": tree_sha256,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return PiResourceBundleConfig(
        profile_id="fixture_v1",
        resource_ref=resource_ref,
        source_path=source,
        tree_sha256=tree_sha256,
    )


def test_adapter_bridges_declared_tool_and_typed_events(tmp_path: Path) -> None:
    runtime = _runtime(
        tmp_path,
        """
import json, sys
start=json.loads(sys.stdin.readline()); e=start["episode_id"]
def out(x): print(json.dumps(x), flush=True)
out({"protocol_version":1,"type":"runtime_event","episode_id":e,"event":{"schema_version":1,"kind":"provider_raw_request","payload":{"schema_version":1,"request_id":"r","attempt":1,"body_base64":"e30="}}})
out({"protocol_version":1,"type":"tool_request","episode_id":e,"call_id":"c","tool_name":"write_probe","arguments":{"path":"p"}})
assert json.loads(sys.stdin.readline())["output_text"] == "tool-output"
out({"protocol_version":1,"type":"runtime_event","episode_id":e,"event":{"schema_version":1,"kind":"provider_raw_response","payload":{"schema_version":1,"request_id":"r","attempt":1,"body_base64":"b2s=","status":200,"final":True}}})
out({"protocol_version":1,"type":"runtime_event","episode_id":e,"event":{"schema_version":1,"kind":"usage","payload":{"schema_version":1,"request_id":"r","input_tokens":1,"output_tokens":2}}})
out({"protocol_version":1,"type":"end_episode","episode_id":e,"result":{"episode_id":e,"final_text":"done","num_turns":1,"finish_reason":"stop"}})
""",
    )
    gateway = Gateway()
    events = list(runtime.run(_request(), gateway))
    assert [event.kind for event in events] == [
        RuntimeEventKind.PROVIDER_RAW_REQUEST,
        RuntimeEventKind.TOOL_REQUEST,
        RuntimeEventKind.TOOL_RESULT,
        RuntimeEventKind.PROVIDER_RAW_RESPONSE,
        RuntimeEventKind.USAGE,
        RuntimeEventKind.FINISHED,
    ]
    assert gateway.calls == [("write_probe", {"path": "p"}, "c")]


@pytest.mark.parametrize(
    "frame",
    [
        '{"protocol_version":1,"type":"tool_request","episode_id":"ep-pi","call_id":"c","tool_name":"undeclared","arguments":{}}',
        '{"protocol_version":1,"type":"runtime_event","episode_id":"wrong","event":{}}',
        "this is stdout noise",
    ],
)
def test_adapter_fails_closed_on_wire_or_tool_violation(tmp_path: Path, frame: str) -> None:
    runtime = _runtime(tmp_path, f"import sys\nprint({frame!r}, flush=True)\n")
    with pytest.raises(PiSdkRuntimeError):
        list(runtime.run(_request(), Gateway()))


def test_adapter_surfaces_worker_safe_point_pause_without_reclassifying_it_as_infra(
    tmp_path: Path,
) -> None:
    runtime = _runtime(
        tmp_path,
        """
import json,sys
s=json.loads(sys.stdin.readline()); e=s["episode_id"]
out={"protocol_version":1,"type":"worker_error","episode_id":e,
     "stage":"paused","message":"operator requested safe-point pause"}
print(json.dumps(out),flush=True)
""",
    )

    with pytest.raises(PiSdkRuntimePaused, match="safe-point pause"):
        list(runtime.run(_request(), Gateway()))


def test_adapter_surfaces_worker_wall_budget_as_budget_exhaustion(tmp_path: Path) -> None:
    runtime = _runtime(
        tmp_path,
        """
import json,sys
s=json.loads(sys.stdin.readline()); e=s["episode_id"]
out={"protocol_version":1,"type":"worker_error","episode_id":e,
     "stage":"budget","message":"budget: max_wall_time_seconds=1 exceeded"}
print(json.dumps(out),flush=True)
""",
    )

    with pytest.raises(
        RuntimeBudgetExhaustedError,
        match="max_wall_time_seconds=1 exceeded",
    ):
        list(runtime.run(_request(), Gateway()))


def test_adapter_requires_correlated_terminal_response(tmp_path: Path) -> None:
    runtime = _runtime(
        tmp_path,
        """
import json,sys
s=json.loads(sys.stdin.readline()); e=s["episode_id"]
print(json.dumps({"protocol_version":1,"type":"runtime_event","episode_id":e,"event":{"schema_version":1,"kind":"provider_raw_response","payload":{"schema_version":1,"request_id":"missing","attempt":1,"body_base64":"eA==","final":True}}}),flush=True)
""",
    )
    with pytest.raises(PiSdkRuntimeError, match="correlated"):
        list(runtime.run(_request(), Gateway()))


def test_adapter_rejects_provider_session_classification_drift(tmp_path: Path) -> None:
    runtime = _runtime(
        tmp_path,
        """
import json,sys
s=json.loads(sys.stdin.readline()); e=s["episode_id"]
def out(x): print(json.dumps(x), flush=True)
session=e+":provider-session:main"
out({"protocol_version":1,"type":"runtime_event","episode_id":e,"event":{"schema_version":1,"kind":"provider_raw_request","payload":{"schema_version":1,"request_id":"r","attempt":1,"call_kind":"agent","call_index":1,"provider_session_id":session,"provider_session_kind":"main","body_base64":"e30="}}})
out({"protocol_version":1,"type":"runtime_event","episode_id":e,"event":{"schema_version":1,"kind":"provider_raw_response","payload":{"schema_version":1,"request_id":"r","attempt":1,"call_kind":"agent","call_index":1,"provider_session_id":session+":drift","provider_session_kind":"subagent","body_base64":"b2s=","status":200,"final":True}}})
""",
    )
    with pytest.raises(PiSdkRuntimeError, match="classification disagrees"):
        list(runtime.run(_request(), Gateway()))


def test_adapter_accepts_request_only_attempt_after_same_turn_2xx_recovery(
    tmp_path: Path,
) -> None:
    runtime = _runtime(
        tmp_path,
        """
import json,sys
s=json.loads(sys.stdin.readline()); e=s["episode_id"]
def out(x): print(json.dumps(x), flush=True)
prefix=e+":provider:1"
out({"protocol_version":1,"type":"runtime_event","episode_id":e,"event":{"schema_version":1,"kind":"provider_raw_request","payload":{"schema_version":1,"request_id":prefix+":attempt:1","attempt":1,"body_base64":"e30="}}})
out({"protocol_version":1,"type":"runtime_event","episode_id":e,"event":{"schema_version":1,"kind":"provider_raw_request","payload":{"schema_version":1,"request_id":prefix+":attempt:2","attempt":2,"body_base64":"e30="}}})
out({"protocol_version":1,"type":"runtime_event","episode_id":e,"event":{"schema_version":1,"kind":"provider_raw_response","payload":{"schema_version":1,"request_id":prefix+":attempt:2","attempt":2,"body_base64":"b2s=","status":200,"final":True}}})
out({"protocol_version":1,"type":"runtime_event","episode_id":e,"event":{"schema_version":1,"kind":"usage","payload":{"schema_version":1,"request_id":prefix+":attempt:2","input_tokens":1,"output_tokens":2}}})
out({"protocol_version":1,"type":"end_episode","episode_id":e,"result":{"episode_id":e,"final_text":"done","num_turns":1,"finish_reason":"stop"}})
""",
    )

    events = list(runtime.run(_request(), Gateway()))

    assert events[-1].kind is RuntimeEventKind.FINISHED


def test_adapter_accepts_correlated_provider_request_deadline(
    tmp_path: Path,
) -> None:
    runtime = _runtime(
        tmp_path,
        """
import json,sys
s=json.loads(sys.stdin.readline()); e=s["episode_id"]
def out(x): print(json.dumps(x), flush=True)
request_id=e+":provider:1:attempt:1"
out({"protocol_version":1,"type":"runtime_event","episode_id":e,"event":{"schema_version":1,"kind":"provider_raw_request","payload":{"schema_version":1,"request_id":request_id,"attempt":1,"body_base64":"e30="}}})
out({"protocol_version":1,"type":"runtime_event","episode_id":e,"event":{"schema_version":1,"kind":"provider_timeout","payload":{"schema_version":1,"request_id":request_id,"attempt":1,"timeout_seconds":600.0,"reason":"request_deadline"}}})
out({
 "protocol_version":1,
 "type":"end_episode",
 "episode_id":e,
 "result":{
  "episode_id":e,
  "final_text":"continued after child timeout",
  "num_turns":2,
  "finish_reason":"submit"
 }
})
""",
    )

    events = list(runtime.run(_request(), Gateway()))

    assert [event.kind for event in events[-2:]] == [
        RuntimeEventKind.PROVIDER_TIMEOUT,
        RuntimeEventKind.FINISHED,
    ]


def test_adapter_rejects_provider_timeout_without_correlated_request(
    tmp_path: Path,
) -> None:
    runtime = _runtime(
        tmp_path,
        """
import json,sys
s=json.loads(sys.stdin.readline()); e=s["episode_id"]
timeout={
 "protocol_version":1,
 "type":"runtime_event",
 "episode_id":e,
 "event":{
  "schema_version":1,
  "kind":"provider_timeout",
  "payload":{
   "schema_version":1,
   "request_id":e+":provider:1:attempt:1",
   "attempt":1,
   "timeout_seconds":600.0,
   "reason":"request_deadline"
  }
 }
}
print(json.dumps(timeout), flush=True)
""",
    )

    with pytest.raises(PiSdkRuntimeError, match="timeout without correlated request"):
        list(runtime.run(_request(), Gateway()))


def test_adapter_accepts_correlated_provider_abort(
    tmp_path: Path,
) -> None:
    """A caller-aborted attempt is terminal evidence; no retroactive failure.

    Mirrors the conv_2d infra_error: a delegated provider call was cancelled
    mid-flight while a later concurrent call completed normally. The episode
    must close without an incomplete-capture violation.
    """
    runtime = _runtime(
        tmp_path,
        """
import json,sys
s=json.loads(sys.stdin.readline()); e=s["episode_id"]
def out(x): print(json.dumps(x), flush=True)
aborted=e+":provider:1:attempt:1"
completed=e+":provider:2:attempt:1"
out({"protocol_version":1,"type":"runtime_event","episode_id":e,"event":{"schema_version":1,"kind":"provider_raw_request","payload":{"schema_version":1,"request_id":aborted,"attempt":1,"body_base64":"e30="}}})
out({"protocol_version":1,"type":"runtime_event","episode_id":e,"event":{"schema_version":1,"kind":"provider_raw_request","payload":{"schema_version":1,"request_id":completed,"attempt":1,"body_base64":"e30="}}})
out({"protocol_version":1,"type":"runtime_event","episode_id":e,"event":{"schema_version":1,"kind":"provider_abort","payload":{"schema_version":1,"request_id":aborted,"attempt":1,"reason":"caller_abort"}}})
out({"protocol_version":1,"type":"runtime_event","episode_id":e,"event":{"schema_version":1,"kind":"provider_raw_response","payload":{"schema_version":1,"request_id":completed,"attempt":1,"body_base64":"b2s=","status":200,"final":True}}})
out({"protocol_version":1,"type":"runtime_event","episode_id":e,"event":{"schema_version":1,"kind":"usage","payload":{"schema_version":1,"request_id":completed,"input_tokens":1,"output_tokens":2}}})
out({
 "protocol_version":1,
 "type":"end_episode",
 "episode_id":e,
 "result":{
  "episode_id":e,
  "final_text":"delegated call superseded",
  "num_turns":2,
  "finish_reason":"submit"
 }
})
""",
    )

    events = list(runtime.run(_request(), Gateway()))

    assert RuntimeEventKind.PROVIDER_ABORT in [event.kind for event in events]
    assert events[-1].kind is RuntimeEventKind.FINISHED


def test_adapter_rejects_provider_abort_without_correlated_request(
    tmp_path: Path,
) -> None:
    runtime = _runtime(
        tmp_path,
        """
import json,sys
s=json.loads(sys.stdin.readline()); e=s["episode_id"]
abort={"protocol_version":1,"type":"runtime_event","episode_id":e,
 "event":{"schema_version":1,"kind":"provider_abort","payload":{"schema_version":1,"request_id":e+":provider:1:attempt:1","attempt":1,"reason":"caller_abort"}}}
print(json.dumps(abort), flush=True)
""",
    )

    with pytest.raises(PiSdkRuntimeError, match="abort without correlated request"):
        list(runtime.run(_request(), Gateway()))


def test_adapter_rejects_provider_abort_after_completed_response(
    tmp_path: Path,
) -> None:
    runtime = _runtime(
        tmp_path,
        """
import json,sys
s=json.loads(sys.stdin.readline()); e=s["episode_id"]
def out(x): print(json.dumps(x), flush=True)
request_id=e+":provider:1:attempt:1"
out({"protocol_version":1,"type":"runtime_event","episode_id":e,"event":{"schema_version":1,"kind":"provider_raw_request","payload":{"schema_version":1,"request_id":request_id,"attempt":1,"body_base64":"e30="}}})
out({"protocol_version":1,"type":"runtime_event","episode_id":e,"event":{"schema_version":1,"kind":"provider_raw_response","payload":{"schema_version":1,"request_id":request_id,"attempt":1,"body_base64":"b2s=","status":200,"final":True}}})
out({"protocol_version":1,"type":"runtime_event","episode_id":e,"event":{"schema_version":1,"kind":"provider_abort","payload":{"schema_version":1,"request_id":request_id,"attempt":1,"reason":"caller_abort"}}})
""",
    )

    with pytest.raises(PiSdkRuntimeError, match="abort after completed provider response"):
        list(runtime.run(_request(), Gateway()))


def test_adapter_rejects_response_after_terminal_provider_abort(
    tmp_path: Path,
) -> None:
    runtime = _runtime(
        tmp_path,
        """
import json,sys
s=json.loads(sys.stdin.readline()); e=s["episode_id"]
def out(x): print(json.dumps(x), flush=True)
request_id=e+":provider:1:attempt:1"
out({"protocol_version":1,"type":"runtime_event","episode_id":e,"event":{"schema_version":1,"kind":"provider_raw_request","payload":{"schema_version":1,"request_id":request_id,"attempt":1,"body_base64":"e30="}}})
out({"protocol_version":1,"type":"runtime_event","episode_id":e,"event":{"schema_version":1,"kind":"provider_abort","payload":{"schema_version":1,"request_id":request_id,"attempt":1,"reason":"caller_abort"}}})
out({"protocol_version":1,"type":"runtime_event","episode_id":e,"event":{"schema_version":1,"kind":"provider_raw_response","payload":{"schema_version":1,"request_id":request_id,"attempt":1,"body_base64":"b2s=","status":200,"final":True}}})
""",
    )

    with pytest.raises(PiSdkRuntimeError, match="response after terminal provider abort"):
        list(runtime.run(_request(), Gateway()))


def test_adapter_accepts_complete_sse_error_response_before_same_turn_recovery(
    tmp_path: Path,
) -> None:
    """A 200 SSE error is complete evidence and has explicit zero Usage."""
    runtime = _runtime(
        tmp_path,
        """
import json,sys
s=json.loads(sys.stdin.readline()); e=s["episode_id"]
def out(x): print(json.dumps(x), flush=True)
prefix=e+":provider:1"
for attempt in (1,2):
 out({"protocol_version":1,"type":"runtime_event","episode_id":e,"event":{"schema_version":1,"kind":"provider_raw_request","payload":{"schema_version":1,"request_id":prefix+f":attempt:{attempt}","attempt":attempt,"body_base64":"e30="}}})
out({"protocol_version":1,"type":"runtime_event","episode_id":e,"event":{"schema_version":1,"kind":"provider_raw_response","payload":{"schema_version":1,"request_id":prefix+":attempt:1","attempt":1,"body_base64":"c3NlLWVycm9y","status":200,"final":True}}})
out({"protocol_version":1,"type":"runtime_event","episode_id":e,"event":{"schema_version":1,"kind":"usage","payload":{"schema_version":1,"request_id":prefix+":attempt:1","input_tokens":0,"output_tokens":0}}})
out({"protocol_version":1,"type":"runtime_event","episode_id":e,"event":{"schema_version":1,"kind":"provider_raw_response","payload":{"schema_version":1,"request_id":prefix+":attempt:2","attempt":2,"body_base64":"b2s=","status":200,"final":True}}})
out({"protocol_version":1,"type":"runtime_event","episode_id":e,"event":{"schema_version":1,"kind":"usage","payload":{"schema_version":1,"request_id":prefix+":attempt:2","input_tokens":1,"output_tokens":2}}})
out({"protocol_version":1,"type":"end_episode","episode_id":e,"result":{"episode_id":e,"final_text":"done","num_turns":1,"finish_reason":"stop"}})
""",
    )

    events = list(runtime.run(_request(), Gateway()))

    assert events[-1].kind is RuntimeEventKind.FINISHED


@pytest.mark.parametrize(
    ("later_attempt", "later_status"),
    [(2, 500), (3, 200)],
)
def test_adapter_rejects_request_only_attempt_without_contiguous_2xx_recovery(
    tmp_path: Path, later_attempt: int, later_status: int
) -> None:
    runtime = _runtime(
        tmp_path,
        f"""
import json,sys
s=json.loads(sys.stdin.readline()); e=s["episode_id"]
def out(x): print(json.dumps(x), flush=True)
prefix=e+":provider:1"
out({{"protocol_version":1,"type":"runtime_event","episode_id":e,"event":{{"schema_version":1,"kind":"provider_raw_request","payload":{{"schema_version":1,"request_id":prefix+":attempt:1","attempt":1,"body_base64":"e30="}}}}}})
out({{"protocol_version":1,"type":"runtime_event","episode_id":e,"event":{{"schema_version":1,"kind":"provider_raw_request","payload":{{"schema_version":1,"request_id":prefix+":attempt:{later_attempt}","attempt":{later_attempt},"body_base64":"e30="}}}}}})
out({{"protocol_version":1,"type":"runtime_event","episode_id":e,"event":{{"schema_version":1,"kind":"provider_raw_response","payload":{{"schema_version":1,"request_id":prefix+":attempt:{later_attempt}","attempt":{later_attempt},"body_base64":"b2s=","status":{later_status},"final":True}}}}}})
out({{"protocol_version":1,"type":"runtime_event","episode_id":e,"event":{{"schema_version":1,"kind":"usage","payload":{{"schema_version":1,"request_id":prefix+":attempt:{later_attempt}","input_tokens":0,"output_tokens":0}}}}}})
out({{"protocol_version":1,"type":"end_episode","episode_id":e,"result":{{"episode_id":e,"final_text":"done","num_turns":1,"finish_reason":"stop"}}}})
""",
    )

    with pytest.raises(PiSdkRuntimeError, match="incomplete provider response capture"):
        list(runtime.run(_request(), Gateway()))


def test_adapter_surfaces_worker_nonzero_exit(tmp_path: Path) -> None:
    runtime = _runtime(
        tmp_path,
        "import sys\nsys.stdin.readline()\nsys.stderr.write('worker-boom\\n')\nsys.exit(7)\n",
    )
    with pytest.raises(PiSdkRuntimeError, match="nonzero: 7"):
        list(runtime.run(_request(), Gateway()))


def test_adapter_rejects_message_after_terminal(tmp_path: Path) -> None:
    runtime = _runtime(
        tmp_path,
        """
import json,sys
s=json.loads(sys.stdin.readline()); e=s["episode_id"]
def out(x): print(json.dumps(x), flush=True)
out({"protocol_version":1,"type":"end_episode","episode_id":e,"result":{"episode_id":e,"final_text":"done","num_turns":1,"finish_reason":"stop"}})
out({"protocol_version":1,"type":"end_episode","episode_id":e,"result":{"episode_id":e,"final_text":"duplicate","num_turns":1,"finish_reason":"stop"}})
""",
    )
    with pytest.raises(PiSdkRuntimeError, match="after terminal"):
        list(runtime.run(_request(), Gateway()))


def test_adapter_passes_request_workspace_to_worker_session(tmp_path: Path) -> None:
    workspace = tmp_path / "episode-workspace"
    workspace.mkdir()
    runtime = _runtime(
        tmp_path,
        f"""
import json,sys
s=json.loads(sys.stdin.readline()); e=s["episode_id"]
assert s["request"]["cwd"] == {str(workspace)!r}
print(json.dumps({{"protocol_version":1,"type":"end_episode","episode_id":e,"result":{{"episode_id":e,"final_text":"done","num_turns":0,"finish_reason":"stop"}}}}),flush=True)
""",
    )
    request = _request().model_copy(update={"workspace_path": str(workspace)})
    assert list(runtime.run(request, Gateway()))[-1].kind is RuntimeEventKind.FINISHED


def test_adapter_verifies_and_stages_exact_resource_identity(tmp_path: Path) -> None:
    workspace = tmp_path / "episode-workspace"
    workspace.mkdir()
    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    (agent_dir / "auth.json").write_text("{}")
    bundle = _resource_bundle(tmp_path)
    runtime = PiSdkAgentRuntime(
        PiSdkRuntimeConfig(
            worker_command=_worker(
                tmp_path,
                f"""
import json,sys
s=json.loads(sys.stdin.readline()); e=s["episode_id"]; r=s["request"]
b=r["resource_bundle"]
assert b["profile_id"] == "fixture_v1"
assert b["resource_ref"] == "cannbot-skill://fixture/commit"
assert b["tree_sha256"] == {bundle.tree_sha256!r}
assert b["root"] == {str(workspace / ".pi-resources/fixture_v1")!r}
print(json.dumps({{"protocol_version":1,"type":"end_episode","episode_id":e,"result":{{"episode_id":e,"final_text":"done","num_turns":0,"finish_reason":"stop"}}}}),flush=True)
""",
            ),
            agent_dir=agent_dir,
            cwd=tmp_path,
            resource_bundle=bundle,
        )
    )
    request = _request().model_copy(
        update={
            "workspace_path": str(workspace),
            "resource_refs": [bundle.resource_ref],
        }
    )
    assert list(runtime.run(request, Gateway()))[-1].kind is RuntimeEventKind.FINISHED
    assert (workspace / ".pi-resources/fixture_v1/skills/fixture/SKILL.md").read_text() == (
        "# fixture\n"
    )


def test_adapter_rejects_resource_ref_not_matching_manifest(tmp_path: Path) -> None:
    workspace = tmp_path / "episode-workspace"
    workspace.mkdir()
    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    (agent_dir / "auth.json").write_text("{}")
    bundle = _resource_bundle(tmp_path).model_copy(
        update={"resource_ref": "cannbot-skill://fixture/wrong"}
    )
    runtime = PiSdkAgentRuntime(
        PiSdkRuntimeConfig(
            worker_command=[sys.executable, "-c", "raise SystemExit('must not run')"],
            agent_dir=agent_dir,
            cwd=tmp_path,
            resource_bundle=bundle,
        )
    )
    request = _request().model_copy(
        update={
            "workspace_path": str(workspace),
            "resource_refs": [bundle.resource_ref],
        }
    )
    with pytest.raises(PiSdkRuntimeError, match="manifest identity mismatch"):
        list(runtime.run(request, Gateway()))


def test_adapter_can_own_and_remove_isolated_agent_directory(tmp_path: Path) -> None:
    agent_dir = tmp_path / "owned-agent"
    agent_dir.mkdir()
    (agent_dir / "auth.json").write_text("{}")
    runtime = PiSdkAgentRuntime(
        PiSdkRuntimeConfig(
            worker_command=_worker(
                tmp_path,
                """
import json,sys
s=json.loads(sys.stdin.readline()); e=s["episode_id"]
print(json.dumps({"protocol_version":1,"type":"end_episode","episode_id":e,"result":{"episode_id":e,"final_text":"done","num_turns":0,"finish_reason":"stop"}}),flush=True)
""",
            ),
            agent_dir=agent_dir,
            cwd=tmp_path,
            cleanup_agent_dir=True,
        )
    )
    events = list(runtime.run(_request(), Gateway()))
    assert events[-1].kind is RuntimeEventKind.FINISHED
    assert not agent_dir.exists()


def test_adapter_cancel_frame_is_flushed_before_bounded_shutdown(tmp_path: Path) -> None:
    marker = tmp_path / "cancel.json"
    runtime = _runtime(
        tmp_path,
        f"""
import json,sys
s=json.loads(sys.stdin.readline()); e=s["episode_id"]
print(json.dumps({{"protocol_version":1,"type":"runtime_event","episode_id":e,"event":{{"schema_version":1,"kind":"provider_raw_request","payload":{{"schema_version":1,"request_id":"r","attempt":1,"body_base64":"e30="}}}}}}),flush=True)
cancel=json.loads(sys.stdin.readline())
open({str(marker)!r},"w").write(json.dumps(cancel))
""",
    )
    events = runtime.run(_request(), Gateway())
    assert next(events).kind is RuntimeEventKind.PROVIDER_RAW_REQUEST
    events.close()
    cancel = json.loads(marker.read_text(encoding="utf-8"))
    assert cancel == {
        "protocol_version": 1,
        "type": "cancel",
        "episode_id": "ep-pi",
    }


def test_adapter_forwards_complete_neutral_request_unchanged(tmp_path: Path) -> None:
    """Kimi legacy regression: the full neutral request crosses the wire.

    Locks role-preserving messages, exact Memory injection, exact Tool
    input_schema, workspace and request budgets as the Worker receives them.
    """
    workspace = tmp_path / "episode-workspace"
    workspace.mkdir()
    schema = {
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
        "additionalProperties": False,
    }
    request = AgentRunRequest(
        episode_id="ep-pi",
        messages=[
            AgentMessage(role="system", content="sys-one"),
            AgentMessage(role="user", content="user-one"),
            AgentMessage(role="assistant", content="prior-answer"),
            AgentMessage(role="user", content="user-two"),
        ],
        workspace_path=str(workspace),
        memory_context=MemoryContext(
            injected_text="MEM-INJECTED-TEXT", memory_ids=["m1"], token_count=7
        ),
        tools=[ToolSpec(name="write_probe", description="write", input_schema=schema)],
        budget=Budget(max_agent_turns=2, max_output_tokens=4096, max_tool_calls=5),
        seed=42,
    )
    runtime = _runtime(
        tmp_path,
        f"""
import json,sys
s=json.loads(sys.stdin.readline()); e=s["episode_id"]; r=s["request"]
assert [m["role"] for m in r["messages"]] == ["system","user","assistant","user"]
assert [m["content"] for m in r["messages"]] == ["sys-one","user-one","prior-answer","user-two"]
assert r["memory_context"]["injected_text"] == "MEM-INJECTED-TEXT"
assert r["memory_context"]["memory_ids"] == ["m1"]
assert r["tools"][0]["input_schema"] == {schema!r}
assert r["workspace_path"] == {str(workspace)!r}
assert r["cwd"] == {str(workspace)!r}
assert r["budget"]["max_agent_turns"] == 2
assert r["budget"]["max_output_tokens"] == 4096
assert r["budget"]["max_tool_calls"] == 5
assert r["seed"] == 42
assert "runtime_profile" not in r and "credential_file" not in r and "identity" not in r
print(json.dumps({{"protocol_version":1,"type":"end_episode","episode_id":e,"result":{{"episode_id":e,"final_text":"done","num_turns":0,"finish_reason":"stop"}}}}),flush=True)
""",
    )
    events = list(runtime.run(request, Gateway()))
    assert events[-1].kind is RuntimeEventKind.FINISHED


def test_smoke_secret_scan_recurses_and_decodes_transport_bodies(tmp_path: Path) -> None:
    script = (
        Path(__file__).parents[1] / "plugins" / "runtime-pi-sdk" / "scripts" / "real_k3_smoke.py"
    )
    scan = runpy.run_path(str(script))["scan_secrets"]
    secret = "nested-oauth-secret-" + "x" * 80
    auth = tmp_path / "auth.json"
    auth.write_text(
        json.dumps({"kimi-coding": {"oauth": {"access_token": secret}}}),
        encoding="utf-8",
    )
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    body = base64.b64encode(f"prefix:{secret}:suffix".encode()).decode()
    (evidence / "events.json").write_text(
        json.dumps({"event": {"body_base64": body}}), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="credential material"):
        scan(evidence, auth)

    (evidence / "events.json").write_text(
        json.dumps({"event": {"body_base64": base64.b64encode(b"clean").decode()}}),
        encoding="utf-8",
    )
    scan(evidence, auth)


def test_isolated_auth_contains_only_kimi_and_is_private(tmp_path: Path) -> None:
    source = tmp_path / "live-auth.json"
    source.write_text(json.dumps({"kimi-coding": {"access": "secret"}, "other": {"key": "no"}}))
    agent_dir = make_isolated_agent_dir(source)
    try:
        assert isolated_permissions(agent_dir) == (0o700, 0o600)
        assert json.loads((agent_dir / "auth.json").read_text()) == {
            "kimi-coding": {"access": "secret"}
        }
        assert json.loads(source.read_text())["other"] == {"key": "no"}
    finally:
        remove_isolated_agent_dir(agent_dir)
    assert not agent_dir.exists()
