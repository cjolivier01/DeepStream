#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import errno
import hashlib
import json
import os
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Iterable

EXECUTION_SCHEMA_VERSION = 2


def canonical_digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def file_digest(path: Path) -> str:
    if not path.is_file():
        raise ValueError(f"missing execution evidence {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def _write_json(path: Path, value: dict[str, Any]) -> str:
    payload = dict(value)
    payload.pop("record_digest", None)
    payload["record_digest"] = canonical_digest(payload)
    path.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n")
    return file_digest(path)


def resolve_executable(executable: str, cwd: Path, environment: dict[str, str]) -> Path:
    """Resolve an executable as execvp does after changing to cwd."""
    if not executable or "\0" in executable:
        raise ValueError("executable must be nonempty and contain no NUL")
    working_directory = Path(cwd).resolve(strict=True)
    if not working_directory.is_dir():
        raise NotADirectoryError(str(working_directory))
    if "/" in executable:
        candidates = [Path(executable)]
    else:
        candidates = [Path(directory or ".") / executable for directory in environment.get("PATH", os.defpath).split(os.pathsep)]
    permission_denied = False
    for candidate in candidates:
        if not candidate.is_absolute():
            candidate = working_directory / candidate
        try:
            resolved = candidate.resolve(strict=True)
        except FileNotFoundError:
            continue
        if not resolved.is_file() or not os.access(resolved, os.X_OK):
            permission_denied = True
            continue
        return resolved
    if permission_denied:
        raise PermissionError(errno.EACCES, "executable is not a regular executable file", executable)
    raise FileNotFoundError(errno.ENOENT, "executable not found using execvp PATH semantics", executable)


def _container_command(value: Iterable[str] | str | None) -> tuple[str | None, list[str] | None]:
    if value is None:
        return None, None
    if isinstance(value, str):
        if not value:
            raise ValueError("container_command must not be empty")
        return value, None
    arguments = [str(argument) for argument in value]
    if not arguments:
        raise ValueError("container_command argv must not be empty")
    return shlex.join(arguments), arguments


def _namespace_identities(pid: int | str) -> dict[str, str]:
    result = {}
    for name in ("uts", "mnt"):
        try:
            result[name] = os.readlink(f"/proc/{pid}/ns/{name}")
        except OSError:
            continue
    return result


def _terminate_observed_process(process: subprocess.Popen) -> None:
    try:
        process.terminate()
    except ProcessLookupError:
        pass
    except Exception:
        try:
            process.kill()
        except ProcessLookupError:
            pass
    try:
        process.wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        try:
            process.kill()
        except ProcessLookupError:
            pass
        process.wait()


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
    source_commit: str | None = None,
    source_tree_digest: str | None = None,
    container_command: Iterable[str] | str | None = None,
    runtime_identity: dict[str, Any] | None = None,
    namespace_evidence: dict[str, Any] | None = None,
    mounts: list[dict[str, Any]] | None = None,
    devices: list[dict[str, Any]] | None = None,
    container_environment: dict[str, str] | None = None,
    container_working_dir: str | None = None,
    container_user: str | None = None,
    on_spawn: Callable[[subprocess.Popen], None] | None = None,
    on_complete: Callable[[subprocess.Popen], None] | None = None,
) -> dict[str, Any]:
    arguments = [str(argument) for argument in argv]
    if not arguments or not execution_id or not acceptance_run_id:
        raise ValueError("execution identity and nonempty argv are required")
    if any(not isinstance(key, str) or not key or "=" in key or "\0" in key for key in environment):
        raise ValueError("execution environment keys must be nonempty strings without '=' or NUL")
    if any(not isinstance(value, str) or "\0" in value for value in environment.values()):
        raise ValueError("execution environment values must be strings without NUL")
    if any("\0" in argument for argument in arguments):
        raise ValueError("execution argv entries must contain no NUL")
    if execution_backend not in {"host", "oci"}:
        raise ValueError("execution_backend must be host or oci")
    if execution_backend == "oci" and (not image_manifest_digest or not image_config_digest):
        raise ValueError("OCI execution requires manifest and config digests")
    if execution_backend == "host" and (image_manifest_digest is not None or image_config_digest is not None):
        raise ValueError("host execution cannot carry OCI identities")
    if container_environment is not None and any(not isinstance(value, str) for value in container_environment.values()):
        raise ValueError("container environment values must be strings")

    cwd = Path(cwd).resolve(strict=True)
    executable_path = resolve_executable(arguments[0], cwd, environment)
    executable_digest = file_digest(executable_path)
    resolved_container_command, container_argv = _container_command(container_command)
    evidence_root = Path(evidence_root).resolve(strict=False)
    evidence_root.mkdir(parents=True, exist_ok=True)
    file_identity = hashlib.sha256(execution_id.encode()).hexdigest()[:24]
    stdout_path = evidence_root / f"{file_identity}.stdout"
    stderr_path = evidence_root / f"{file_identity}.stderr"
    invocation_path = evidence_root / f"{file_identity}.invocation.json"
    terminal_path = evidence_root / f"{file_identity}.terminal.json"

    common = {
        "schema_version": EXECUTION_SCHEMA_VERSION,
        "execution_id": execution_id,
        "acceptance_run_id": acceptance_run_id,
        "parent_execution_id": parent_execution_id,
        "execution_backend": execution_backend,
        "image_manifest_digest": image_manifest_digest,
        "image_config_digest": image_config_digest,
        "source_commit": source_commit,
        "source_tree_digest": source_tree_digest,
        "runner_path": str(Path(__file__).resolve()),
        "runner_digest": file_digest(Path(__file__).resolve()),
        "argv": arguments,
        "command": shlex.join(arguments),
        "executable_path": str(executable_path),
        "executable_digest": executable_digest,
        "cwd": str(cwd),
        "environment": dict(sorted(environment.items())),
        "environment_digest": canonical_digest(dict(sorted(environment.items()))),
        "container_command": resolved_container_command,
        "container_argv": container_argv,
        "container_environment": dict(sorted(container_environment.items())) if container_environment is not None else None,
        "container_working_dir": container_working_dir,
        "container_user": container_user,
        "runtime_identity": runtime_identity,
        "namespace_evidence": namespace_evidence,
        "mounts": mounts,
        "devices": devices,
        "stdout_path": str(stdout_path),
        "stderr_path": str(stderr_path),
    }
    started_wall_ns = time.time_ns()
    started_monotonic_ns = time.monotonic_ns()
    invocation = {
        **common,
        "record_type": "invocation",
        "started_wall_ns": started_wall_ns,
        "started_monotonic_ns": started_monotonic_ns,
        "recorded_before_spawn": True,
        "stdout_digest": None,
        "stderr_digest": None,
    }

    with stdout_path.open("wb") as stdout_stream, stderr_path.open("wb") as stderr_stream:
        invocation_digest = _write_json(invocation_path, invocation)
        process = None
        process_namespaces = {}
        process_exit_monotonic_ns = None
        process_exit_wall_ns = None
        observer_error = None
        spawn_error = None
        try:
            process = subprocess.Popen(
                arguments,
                executable=str(executable_path),
                cwd=cwd,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=stdout_stream,
                stderr=stderr_stream,
            )
            if on_spawn is not None:
                try:
                    on_spawn(process)
                except Exception as error:
                    observer_error = f"{type(error).__name__}: {error}"
                    _terminate_observed_process(process)
            process_namespaces = _namespace_identities(process.pid)
            returncode = process.wait()
            process_exit_monotonic_ns = time.monotonic_ns()
            process_exit_wall_ns = time.time_ns()
            if observer_error is not None and returncode == 0:
                returncode = 1
            if on_complete is not None:
                try:
                    on_complete(process)
                except Exception as error:
                    observer_error = f"{type(error).__name__}: {error}"
                    if returncode == 0:
                        returncode = 1
        except Exception as error:
            spawn_error = f"{type(error).__name__}: {error}"
            returncode = None
        ended_monotonic_ns = time.monotonic_ns()
        ended_wall_ns = time.time_ns()
        terminal = {
            **common,
            "record_type": "terminal",
            "started_wall_ns": started_wall_ns,
            "started_monotonic_ns": started_monotonic_ns,
            "ended_wall_ns": ended_wall_ns,
            "ended_monotonic_ns": ended_monotonic_ns,
            "wall_duration_ns": ended_wall_ns - started_wall_ns,
            "monotonic_duration_ns": ended_monotonic_ns - started_monotonic_ns,
            "spawned": process is not None,
            "process_id": process.pid if process is not None else None,
            "process_namespaces": process_namespaces,
            "process_exit_monotonic_ns": process_exit_monotonic_ns,
            "process_exit_wall_ns": process_exit_wall_ns,
            "runner_namespaces": _namespace_identities("self"),
            "spawn_error": spawn_error,
            "observer_error": observer_error,
            "exit_code": returncode,
            "signal": -returncode if returncode is not None and returncode < 0 else None,
            "stdout_digest": file_digest(stdout_path),
            "stderr_digest": file_digest(stderr_path),
        }
        terminal_digest = _write_json(terminal_path, terminal)
        if spawn_error is not None:
            raise RuntimeError(f"execution {execution_id} could not spawn; terminal evidence is {terminal_path}: {spawn_error}")

    return {
        "execution_id": execution_id,
        "acceptance_run_id": acceptance_run_id,
        "parent_execution_id": parent_execution_id,
        "invocation_path": str(invocation_path),
        "invocation_digest": invocation_digest,
        "terminal_path": str(terminal_path),
        "terminal_digest": terminal_digest,
        "exit_code": returncode,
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
    path_mappings: dict[str, str] | None = None,
) -> dict[str, Any]:
    execution_id = record["execution_id"]
    for key in ("invocation_path", "terminal_path"):
        if not Path(record[key]).is_absolute():
            raise ValueError(f"relative execution {key} for {execution_id}")
    if not isinstance(acceptance_run_id, str) or not acceptance_run_id:
        raise ValueError("expected acceptance_run_id must be a nonempty string")
    if expected_execution_id is not None and execution_id != expected_execution_id:
        raise ValueError(f"unexpected execution identity {execution_id}")
    if record["acceptance_run_id"] != acceptance_run_id:
        raise ValueError(f"execution acceptance identity mismatch for {execution_id}")
    if record["parent_execution_id"] != parent_execution_id:
        raise ValueError(f"execution parent mismatch for {execution_id}")
    for prefix, target in (path_mappings or {}).items():
        for value in (prefix, target):
            if not isinstance(value, str) or not value:
                raise ValueError(f"invalid execution path mapping: {prefix!r} -> {target!r}")
            path = Path(value)
            if path.as_posix() != value or not path.is_absolute() or value == "/" or ".." in path.parts:
                raise ValueError(f"invalid execution path mapping: {prefix!r} -> {target!r}")

    def mapped_path(value: str) -> Path:
        for prefix, target in sorted((path_mappings or {}).items(), key=lambda item: len(item[0]), reverse=True):
            if value == prefix or value.startswith(prefix.rstrip("/") + "/"):
                return Path(target) / value.removeprefix(prefix).lstrip("/")
        return Path(value)

    invocation = _load_json(mapped_path(record["invocation_path"]), record["invocation_digest"], "execution invocation")
    terminal = _load_json(mapped_path(record["terminal_path"]), record["terminal_digest"], "execution terminal")
    common_fields = (
        "schema_version", "execution_id", "acceptance_run_id", "parent_execution_id",
        "execution_backend", "image_manifest_digest", "image_config_digest",
        "source_commit", "source_tree_digest", "runner_path", "runner_digest",
        "argv", "command", "executable_path", "executable_digest", "cwd",
        "environment", "environment_digest", "container_command", "container_argv",
        "container_environment", "container_working_dir", "container_user",
        "runtime_identity", "namespace_evidence", "mounts", "devices",
        "stdout_path", "stderr_path", "started_wall_ns", "started_monotonic_ns",
    )
    if any(invocation.get(field) != terminal.get(field) for field in common_fields):
        raise ValueError(f"invocation/terminal identity mismatch for {execution_id}")
    if invocation["schema_version"] != EXECUTION_SCHEMA_VERSION:
        raise ValueError(f"unsupported execution schema version for {execution_id}: {invocation['schema_version']!r}")
    if invocation["record_type"] != "invocation" or terminal["record_type"] != "terminal":
        raise ValueError(f"invalid execution record types for {execution_id}")
    if invocation.get("recorded_before_spawn") is not True:
        raise ValueError(f"invocation was not captured before spawn for {execution_id}")
    for label, envelope in (("invocation", invocation), ("terminal", terminal)):
        if envelope["execution_id"] != execution_id:
            raise ValueError(f"physical {label} execution identity mismatch for {execution_id}")
        if expected_execution_id is not None and envelope["execution_id"] != expected_execution_id:
            raise ValueError(f"physical {label} expected execution identity mismatch for {execution_id}")
        if envelope["acceptance_run_id"] != acceptance_run_id:
            raise ValueError(f"physical {label} acceptance identity mismatch for {execution_id}")
        if envelope["parent_execution_id"] != record["parent_execution_id"] or envelope["parent_execution_id"] != parent_execution_id:
            raise ValueError(f"physical {label} parent mismatch for {execution_id}")
    for key in ("cwd", "stdout_path", "stderr_path"):
        if not Path(invocation[key]).is_absolute():
            raise ValueError(f"relative execution {key} for {execution_id}")
    if invocation["execution_backend"] not in {"host", "oci"}:
        raise ValueError(f"invalid execution backend for {execution_id}")
    if invocation["execution_backend"] == "oci" and (not invocation["image_manifest_digest"] or not invocation["image_config_digest"]):
        raise ValueError(f"missing OCI execution identities for {execution_id}")
    if invocation["execution_backend"] == "host" and (invocation["image_manifest_digest"] is not None or invocation["image_config_digest"] is not None):
        raise ValueError(f"host execution carries OCI identities for {execution_id}")
    runner_path = mapped_path(invocation["runner_path"])
    if file_digest(runner_path) != invocation["runner_digest"]:
        raise ValueError(f"execution runner digest mismatch for {execution_id}")
    if not invocation["argv"] or invocation["command"] != shlex.join(invocation["argv"]):
        raise ValueError(f"execution argv mismatch for {execution_id}")
    executable = invocation["argv"][0]
    if "/" in executable:
        executable = str(mapped_path(executable))
    resolved = resolve_executable(executable, mapped_path(invocation["cwd"]), invocation["environment"])
    captured = mapped_path(invocation["executable_path"])
    if resolved != captured and not resolved.samefile(captured):
        raise ValueError(f"resolved executable path mismatch for {execution_id}: {resolved} != {captured}")
    if file_digest(resolved) != invocation["executable_digest"]:
        raise ValueError(f"resolved executable identity mismatch for {execution_id}")
    if not Path(invocation["executable_path"]).is_absolute():
        raise ValueError(f"resolved executable path mismatch for {execution_id}")
    if invocation["environment_digest"] != canonical_digest(invocation["environment"]):
        raise ValueError(f"execution environment digest mismatch for {execution_id}")
    if invocation["container_argv"] is not None and invocation["container_command"] != shlex.join(invocation["container_argv"]):
        raise ValueError(f"container argv mismatch for {execution_id}")
    if invocation["source_commit"] is not None and (not isinstance(invocation["source_commit"], str) or not invocation["source_commit"]):
        raise ValueError(f"invalid source commit for {execution_id}")
    if invocation["source_tree_digest"] is not None and (
        not isinstance(invocation["source_tree_digest"], str) or not invocation["source_tree_digest"].startswith("sha256:")
    ):
        raise ValueError(f"invalid source tree digest for {execution_id}")
    if invocation["stdout_digest"] is not None or invocation["stderr_digest"] is not None:
        raise ValueError(f"pre-spawn invocation unexpectedly contains output digests for {execution_id}")
    if file_digest(mapped_path(terminal["stdout_path"])) != terminal["stdout_digest"]:
        raise ValueError(f"execution stdout digest mismatch for {execution_id}")
    if file_digest(mapped_path(terminal["stderr_path"])) != terminal["stderr_digest"]:
        raise ValueError(f"execution stderr digest mismatch for {execution_id}")
    if invocation["started_wall_ns"] > terminal["ended_wall_ns"] or invocation["started_monotonic_ns"] > terminal["ended_monotonic_ns"]:
        raise ValueError(f"execution time ordering mismatch for {execution_id}")
    if terminal.get("process_exit_monotonic_ns") is not None and not invocation["started_monotonic_ns"] <= terminal["process_exit_monotonic_ns"] <= terminal["ended_monotonic_ns"]:
        raise ValueError(f"execution process-exit interval mismatch for {execution_id}")
    if terminal["wall_duration_ns"] != terminal["ended_wall_ns"] - invocation["started_wall_ns"]:
        raise ValueError(f"execution wall interval mismatch for {execution_id}")
    if terminal["monotonic_duration_ns"] != terminal["ended_monotonic_ns"] - invocation["started_monotonic_ns"]:
        raise ValueError(f"execution monotonic interval mismatch for {execution_id}")
    if not isinstance(terminal["exit_code"], int) or isinstance(terminal["exit_code"], bool):
        raise ValueError(f"invalid execution exit status for {execution_id}")
    if not isinstance(record["exit_code"], int) or isinstance(record["exit_code"], bool):
        raise ValueError(f"invalid outer execution exit status for {execution_id}")
    if terminal["spawned"] is True and (not isinstance(terminal.get("process_id"), int) or isinstance(terminal["process_id"], bool) or terminal["process_id"] <= 0):
        raise ValueError(f"invalid execution process identity for {execution_id}")
    if record["exit_code"] != terminal["exit_code"] or terminal["spawn_error"] is not None or terminal["spawned"] is not True:
        raise ValueError(f"execution terminal status mismatch for {execution_id}")
    if terminal.get("observer_error") is not None:
        raise ValueError(f"execution observer failure for {execution_id}: {terminal['observer_error']}")
    if require_success and terminal["exit_code"] != 0:
        detail = f": {terminal['observer_error']}" if terminal.get("observer_error") else ""
        raise ValueError(f"unsuccessful execution for {execution_id}{detail}")
    if terminal["exit_code"] < 0 and terminal["signal"] != -terminal["exit_code"]:
        raise ValueError(f"execution signal mismatch for {execution_id}")
    if terminal["exit_code"] >= 0 and terminal["signal"] is not None:
        raise ValueError(f"unexpected execution signal for {execution_id}")
    return {"invocation": invocation, "terminal": terminal}
