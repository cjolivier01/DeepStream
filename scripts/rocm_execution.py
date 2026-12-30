#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any, Iterable


def canonical_digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def file_digest(path: Path) -> str:
    if not path.is_file():
        raise ValueError(f"missing execution evidence {path}")
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: dict[str, Any]) -> str:
    payload = dict(value)
    payload.pop("record_digest", None)
    payload["record_digest"] = canonical_digest(payload)
    path.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n")
    return file_digest(path)


def execute(
    argv: Iterable[str],
    *,
    cwd: Path,
    evidence_root: Path,
    execution_id: str,
    acceptance_run_id: str,
    environment: dict[str, str],
    parent_execution_id: str | None = None,
    execution_backend: str = "host",
    image_manifest_digest: str | None = None,
    image_config_digest: str | None = None,
) -> dict[str, Any]:
    arguments = [str(argument) for argument in argv]
    if not arguments or not execution_id or not acceptance_run_id:
        raise ValueError("execution identity and nonempty argv are required")
    if any(not isinstance(value, str) for value in environment.values()):
        raise ValueError("execution environment values must be strings")
    if execution_backend not in {"host", "oci"}:
        raise ValueError("execution_backend must be host or oci")
    if execution_backend == "oci" and (not image_manifest_digest or not image_config_digest):
        raise ValueError("OCI execution requires manifest and config digests")
    if execution_backend == "host" and (image_manifest_digest is not None or image_config_digest is not None):
        raise ValueError("host execution cannot carry OCI identities")
    evidence_root.mkdir(parents=True, exist_ok=True)
    command = shlex.join(arguments)
    started_wall_ns = time.time_ns()
    started_monotonic_ns = time.monotonic_ns()
    completed = subprocess.run(
        arguments,
        cwd=cwd,
        env=environment,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    ended_monotonic_ns = time.monotonic_ns()
    ended_wall_ns = time.time_ns()
    file_identity = hashlib.sha256(execution_id.encode()).hexdigest()[:24]
    stdout_path = evidence_root / f"{file_identity}.stdout"
    stderr_path = evidence_root / f"{file_identity}.stderr"
    stdout_path.write_bytes(completed.stdout)
    stderr_path.write_bytes(completed.stderr)
    common = {
        "schema_version": 1,
        "execution_id": execution_id,
        "acceptance_run_id": acceptance_run_id,
        "parent_execution_id": parent_execution_id,
        "execution_backend": execution_backend,
        "image_manifest_digest": image_manifest_digest,
        "image_config_digest": image_config_digest,
        "runner_path": str(Path(__file__).resolve()),
        "runner_digest": file_digest(Path(__file__).resolve()),
        "argv": arguments,
        "command": command,
        "cwd": str(cwd.resolve()),
        "environment": dict(sorted(environment.items())),
        "environment_digest": canonical_digest(dict(sorted(environment.items()))),
        "stdout_path": str(stdout_path),
        "stdout_digest": file_digest(stdout_path),
        "stderr_path": str(stderr_path),
        "stderr_digest": file_digest(stderr_path),
    }
    invocation = {
        **common,
        "record_type": "invocation",
        "started_wall_ns": started_wall_ns,
        "started_monotonic_ns": started_monotonic_ns,
    }
    terminal = {
        **common,
        "record_type": "terminal",
        "ended_wall_ns": ended_wall_ns,
        "ended_monotonic_ns": ended_monotonic_ns,
        "exit_code": completed.returncode,
        "signal": -completed.returncode if completed.returncode < 0 else None,
    }
    invocation_path = evidence_root / f"{file_identity}.invocation.json"
    terminal_path = evidence_root / f"{file_identity}.terminal.json"
    return {
        "execution_id": execution_id,
        "acceptance_run_id": acceptance_run_id,
        "parent_execution_id": parent_execution_id,
        "invocation_path": str(invocation_path),
        "invocation_digest": _write_json(invocation_path, invocation),
        "terminal_path": str(terminal_path),
        "terminal_digest": _write_json(terminal_path, terminal),
        "exit_code": completed.returncode,
    }


def _load_json(path: Path, expected_digest: str, label: str) -> dict[str, Any]:
    if file_digest(path) != expected_digest:
        raise ValueError(f"{label} digest mismatch")
    try:
        value = json.loads(path.read_text())
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid {label}") from error
    if not isinstance(value, dict):
        raise ValueError(f"invalid {label} type")
    if value.get("record_digest") != canonical_digest({key: item for key, item in value.items() if key != "record_digest"}):
        raise ValueError(f"{label} content digest mismatch")
    return value


def validate_execution_record(
    record: dict[str, Any],
    *,
    acceptance_run_id: str,
    expected_execution_id: str | None = None,
    parent_execution_id: str | None = None,
    require_success: bool = True,
) -> dict[str, Any]:
    execution_id = record["execution_id"]
    if expected_execution_id is not None and execution_id != expected_execution_id:
        raise ValueError(f"unexpected execution identity {execution_id}")
    if record["acceptance_run_id"] != acceptance_run_id:
        raise ValueError(f"execution acceptance identity mismatch for {execution_id}")
    if record["parent_execution_id"] != parent_execution_id:
        raise ValueError(f"execution parent mismatch for {execution_id}")
    invocation = _load_json(Path(record["invocation_path"]), record["invocation_digest"], "execution invocation")
    terminal = _load_json(Path(record["terminal_path"]), record["terminal_digest"], "execution terminal")
    common_fields = (
        "schema_version", "execution_id", "acceptance_run_id", "parent_execution_id",
        "execution_backend", "image_manifest_digest", "image_config_digest",
        "runner_path", "runner_digest", "argv", "command", "cwd", "environment",
        "environment_digest", "stdout_path", "stdout_digest", "stderr_path", "stderr_digest",
    )
    if any(invocation.get(field) != terminal.get(field) for field in common_fields):
        raise ValueError(f"invocation/terminal identity mismatch for {execution_id}")
    if invocation["schema_version"] != 1 or invocation["record_type"] != "invocation" or terminal["record_type"] != "terminal":
        raise ValueError(f"invalid execution record types for {execution_id}")
    if invocation["execution_id"] != execution_id or invocation["acceptance_run_id"] != acceptance_run_id:
        raise ValueError(f"physical execution identity mismatch for {execution_id}")
    runner_path = Path(invocation["runner_path"])
    if file_digest(runner_path) != invocation["runner_digest"]:
        raise ValueError(f"execution runner digest mismatch for {execution_id}")
    if not invocation["argv"] or invocation["command"] != shlex.join(invocation["argv"]):
        raise ValueError(f"execution argv mismatch for {execution_id}")
    if invocation["environment_digest"] != canonical_digest(invocation["environment"]):
        raise ValueError(f"execution environment digest mismatch for {execution_id}")
    if file_digest(Path(invocation["stdout_path"])) != invocation["stdout_digest"]:
        raise ValueError(f"execution stdout digest mismatch for {execution_id}")
    if file_digest(Path(invocation["stderr_path"])) != invocation["stderr_digest"]:
        raise ValueError(f"execution stderr digest mismatch for {execution_id}")
    if invocation["started_wall_ns"] > terminal["ended_wall_ns"] or invocation["started_monotonic_ns"] > terminal["ended_monotonic_ns"]:
        raise ValueError(f"execution time ordering mismatch for {execution_id}")
    if record["exit_code"] != terminal["exit_code"]:
        raise ValueError(f"execution terminal status mismatch for {execution_id}")
    if require_success and terminal["exit_code"] != 0:
        raise ValueError(f"unsuccessful execution for {execution_id}")
    if terminal["exit_code"] < 0 and terminal["signal"] != -terminal["exit_code"]:
        raise ValueError(f"execution signal mismatch for {execution_id}")
    if terminal["exit_code"] >= 0 and terminal["signal"] is not None:
        raise ValueError(f"unexpected execution signal for {execution_id}")
    return {"invocation": invocation, "terminal": terminal}
