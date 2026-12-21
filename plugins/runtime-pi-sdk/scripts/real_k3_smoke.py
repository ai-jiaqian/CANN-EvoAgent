#!/usr/bin/env python3
"""Bounded mandatory K3 M4 smoke; all evidence remains outside Git."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from memrl.contracts.runtime import AgentMessage, AgentRunRequest, Budget, RuntimeEvent, ToolSpec
from memrl.runtimes.pi_sdk import (
    PiSdkAgentRuntime,
    PiSdkRuntimeConfig,
    make_isolated_agent_dir,
    remove_isolated_agent_dir,
)

SYSTEM_INSTRUCTION = (
    "There is exactly one declared neutral tool, generate_probe_nonce. "
    "You MUST call it exactly once with an empty object before answering. "
    "Its result contains an unpredictable nonce. Your final answer MUST echo "
    "that exact nonce and contain no invented nonce. Do not use any other tool."
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass
class ProbeGateway:
    """Strict engine-side implementation of the sole declared neutral tool."""

    workspace: Path
    nonce: str
    probe_path: Path
    calls: list[dict[str, Any]]

    @classmethod
    def create(cls, workspace: Path) -> ProbeGateway:
        nonce = secrets.token_urlsafe(32)
        return cls(workspace, nonce, workspace / f"probe-{secrets.token_hex(12)}.txt", [])

    def call(self, name: str, arguments: dict[str, Any], *, call_id: str) -> str:
        if name != "generate_probe_nonce" or arguments or self.calls:
            raise RuntimeError(
                "strict smoke tool accepts exactly one empty-object generate_probe_nonce call"
            )
        self.probe_path.write_text(self.nonce, encoding="utf-8")
        self.calls.append(
            {
                "call_id": call_id,
                "tool_name": name,
                "arguments": arguments,
                "path": str(self.probe_path),
                "nonce_sha256": sha(self.nonce.encode()),
            }
        )
        return f"nonce={self.nonce}; probe_file={self.probe_path.name}"


def request_for(episode_id: str, marker: str) -> AgentRunRequest:
    return AgentRunRequest(
        episode_id=episode_id,
        messages=[
            AgentMessage(
                role="user",
                content=(
                    "Follow the system instruction exactly. This fresh-session marker is "
                    f"{marker}. Do not repeat an earlier session marker."
                ),
            )
        ],
        tools=[
            ToolSpec(
                name="generate_probe_nonce",
                description=(
                    "Strict no-argument tool. Call exactly once to generate and "
                    "write an unpredictable probe nonce; echo it in the final answer."
                ),
                input_schema={"type": "object", "additionalProperties": False},
            )
        ],
        budget=Budget(max_agent_turns=4, max_tool_calls=1),
        seed=0,
    )


def events_for(
    runtime: PiSdkAgentRuntime, episode_id: str, marker: str, gateway: ProbeGateway
) -> list[RuntimeEvent]:
    return list(runtime.run(request_for(episode_id, marker), gateway))


def final_text(events: list[RuntimeEvent]) -> str:
    terminal = [event for event in events if event.kind.value == "finished"]
    if len(terminal) != 1:
        return ""
    result = terminal[0].payload.get("result")
    return str(result.get("final_text", "")) if isinstance(result, dict) else ""


def validate_episode(events: list[RuntimeEvent], gateway: ProbeGateway) -> list[str]:
    failures: list[str] = []
    requests = [event for event in events if event.kind.value == "provider_raw_request"]
    responses = [event for event in events if event.kind.value == "provider_raw_response"]
    usages = [event for event in events if event.kind.value == "usage"]
    request_ids = [str(event.payload.get("request_id")) for event in requests]
    response_ids = [str(event.payload.get("request_id")) for event in responses]
    usage_ids = [str(event.payload.get("request_id")) for event in usages]
    if not requests or request_ids != response_ids or response_ids != usage_ids:
        failures.append("raw request/response/usage correlation is incomplete or out of order")
    if any(
        event.payload.get("status") not in (200, 201) or event.payload.get("final") is not True
        for event in responses
    ):
        failures.append("raw response is not terminal HTTP 2xx")
    if len(gateway.calls) != 1 or not gateway.probe_path.is_file():
        failures.append("strict neutral tool was not called exactly once with a probe file effect")
    elif gateway.probe_path.read_text(encoding="utf-8") != gateway.nonce:
        failures.append("probe file does not contain generated nonce")
    if gateway.nonce not in final_text(events):
        failures.append("final message does not echo the returned nonce")
    return failures


def write_attempt(
    attempt_dir: Path,
    first: list[RuntimeEvent] | None,
    second: list[RuntimeEvent] | None,
    first_gateway: ProbeGateway | None,
    second_gateway: ProbeGateway | None,
    failures: list[str],
) -> None:
    attempt_dir.mkdir(parents=True, exist_ok=False)
    payload = {
        "first": [event.model_dump(mode="json") for event in first or []],
        "second": [event.model_dump(mode="json") for event in second or []],
        "tools": (first_gateway.calls if first_gateway else [])
        + (second_gateway.calls if second_gateway else []),
        "failures": failures,
    }
    (attempt_dir / "events.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


_SECRET_PATH_TERMS = (
    "access",
    "authorization",
    "cookie",
    "key",
    "password",
    "refresh",
    "secret",
    "token",
)


def _credential_strings(value: object, path: tuple[str, ...] = ()) -> list[str]:
    """Recursively select secret-looking credential leaves, including nested OAuth."""
    if isinstance(value, dict):
        found: list[str] = []
        for key, child in value.items():
            found.extend(_credential_strings(child, (*path, str(key))))
        return found
    if isinstance(value, list):
        found = []
        for index, child in enumerate(value):
            found.extend(_credential_strings(child, (*path, str(index))))
        return found
    if not isinstance(value, str):
        return []
    normalized_path = ".".join(path).lower()
    if len(value) >= 64 or any(term in normalized_path for term in _SECRET_PATH_TERMS):
        return [value]
    return []


def _body_bytes(value: object) -> list[bytes]:
    """Decode every persisted transport body so embedded secrets are visible."""
    if isinstance(value, dict):
        found: list[bytes] = []
        for key, child in value.items():
            if key == "body_base64" and isinstance(child, str):
                try:
                    found.append(base64.b64decode(child.encode("ascii"), validate=True))
                except (ValueError, UnicodeEncodeError) as exc:
                    raise RuntimeError("secret scan found invalid body_base64 evidence") from exc
            else:
                found.extend(_body_bytes(child))
        return found
    if isinstance(value, list):
        found = []
        for child in value:
            found.extend(_body_bytes(child))
        return found
    return []


def scan_secrets(evidence: Path, auth_source: Path) -> None:
    credential = json.loads(auth_source.read_text(encoding="utf-8"))["kimi-coding"]
    candidates = _credential_strings(credential)
    if not candidates:
        raise RuntimeError("secret scan found no credential candidates (vacuous scan)")
    files = [path for path in evidence.rglob("*") if path.is_file()]
    persisted = b"".join(path.read_bytes() for path in files)
    decoded_bodies: list[bytes] = []
    for path in files:
        if path.suffix != ".json":
            continue
        try:
            decoded_bodies.extend(_body_bytes(json.loads(path.read_text(encoding="utf-8"))))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
    decoded = b"".join(decoded_bodies)
    if any(
        value.encode() in persisted
        or value.encode() in decoded
        or base64.b64encode(value.encode()) in persisted
        for value in candidates
    ):
        raise RuntimeError("secret scan found exact credential material or base64 form")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--auth-source", type=Path, required=True)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--attempts", type=int, default=3, choices=range(1, 4))
    args = parser.parse_args()
    evidence = args.evidence_dir.resolve()
    if "memrl-framework" in evidence.parts:
        raise SystemExit("evidence must live outside the Git worktree")
    evidence.mkdir(parents=True, exist_ok=False)
    attempt_summaries: list[dict[str, Any]] = []
    passed = False
    for number in range(1, args.attempts + 1):
        attempt = evidence / f"attempt-{number:02d}"
        workspace = evidence / f"workspace-{number:02d}"
        workspace.mkdir()
        marker_one = f"FIRST_SESSION_MARKER_{secrets.token_urlsafe(18)}"
        marker_two = f"SECOND_SESSION_MARKER_{secrets.token_urlsafe(18)}"
        agent_dir = make_isolated_agent_dir(args.auth_source.resolve())
        first: list[RuntimeEvent] | None = None
        second: list[RuntimeEvent] | None = None
        first_gateway = ProbeGateway.create(workspace)
        second_gateway = ProbeGateway.create(workspace)
        failures: list[str] = []
        try:
            runtime = PiSdkAgentRuntime(
                PiSdkRuntimeConfig(
                    worker_command=["node", str(args.worker.resolve())],
                    agent_dir=agent_dir,
                    cwd=workspace,
                    system_instruction=SYSTEM_INSTRUCTION,
                )
            )
            first = events_for(runtime, f"m4-smoke-{number}-one", marker_one, first_gateway)
            second = events_for(runtime, f"m4-smoke-{number}-two", marker_two, second_gateway)
            failures.extend(validate_episode(first, first_gateway))
            failures.extend(validate_episode(second, second_gateway))
            if second is not None and marker_one in json.dumps(
                [event.model_dump(mode="json") for event in second]
            ):
                failures.append("first-session marker leaked into second-session evidence")
        except Exception as exc:
            failures.append(f"runtime failure: {type(exc).__name__}: {exc}")
        finally:
            remove_isolated_agent_dir(agent_dir)
        write_attempt(attempt, first, second, first_gateway, second_gateway, failures)
        attempt_summaries.append(
            {
                "attempt": number,
                "events_sha256": sha((attempt / "events.json").read_bytes()),
                "passed": not failures,
                "failures": failures,
            }
        )
        if not failures:
            passed = True
            break
    scan_secrets(evidence, args.auth_source)
    summary = {"attempts": attempt_summaries, "secret_scan": "clean", "passed": passed}
    (evidence / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))
    if not passed:
        raise SystemExit("no corrected-parser strict tool smoke passed within attempt bound")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
