# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
from pathlib import Path
from typing import Any, Iterable

from scripts.rocm_execution import execute

MEMORY_PROFILER_FORMAT = "deepstream-memory-profiler-json-v1"
MEMORY_PROFILER_PROTOCOL = {
    "clock": "monotonic",
    "aggregation": "independent-peaks-v1",
    "max_sampling_interval_ns": 1_000_000_000,
}


def file_digest(path: str | Path) -> str:
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()


def workload_output_path(identity: dict[str, Any], configured_output: str) -> str:
    if identity["format"] == "rocprofiler-sdk-json-v1":
        return configured_output + "_results.json"
    return configured_output


def workload_profiler_argv(
    identity: dict[str, Any],
    configured_output: str,
    *,
    workload_argv: Iterable[str] | None = None,
    process_id: int | None = None,
) -> list[str]:
    if (workload_argv is None) == (process_id is None):
        raise ValueError("exactly one workload argv or attach PID is required")
    if identity["format"] == "rocprofiler-sdk-json-v1":
        if workload_argv is None:
            raise ValueError("rocprofv3 production evidence requires direct profiling")
        return [
            identity["path"], "--runtime-trace", "--output-format", "json",
            "--output-file", configured_output, "--", *workload_argv,
        ]
    if identity["format"] != "cupti-activity-json-v1":
        raise ValueError("unsupported workload profiler format")
    argv = [identity["path"], "--trace=cuda", "--output-file", configured_output]
    if workload_argv is not None:
        return [*argv, "--", *workload_argv]
    return [*argv, "--pid", str(process_id)]


def memory_profiler_argv(identity: dict[str, Any], production: dict[str, Any]) -> list[str]:
    return [
        identity["path"],
        "--pid", str(production["process_id"]),
        "--process-start-ticks", str(production["process_start_ticks"]),
        "--device", production["device_id"],
        "--interval-ns", str(production["sampling_interval_ns"]),
        "--output-file", production["output_path"],
        "--workload-execution-id", production["execution_id"],
        "--producer-execution-id", production["producer_execution_id"],
        "--version-execution-id", production["version_execution_id"],
        "--capture-execution-id", production["capture_execution_id"],
    ]


def execute_profiler_version(
    identity: dict[str, Any],
    *,
    cwd: Path,
    evidence_root: Path,
    execution_id: str,
    acceptance_run_id: str,
    parent_execution_id: str | None,
    environment: dict[str, str],
    **execution_options: Any,
) -> dict[str, Any]:
    return execute(
        [identity["path"], "--version"],
        cwd=cwd,
        evidence_root=evidence_root,
        execution_id=execution_id,
        acceptance_run_id=acceptance_run_id,
        parent_execution_id=parent_execution_id,
        environment=environment,
        **execution_options,
    )


def execute_post_profile_capture(
    output_path: str | Path,
    *,
    cwd: Path,
    evidence_root: Path,
    execution_id: str,
    acceptance_run_id: str,
    parent_execution_id: str,
    environment: dict[str, str],
    **execution_options: Any,
) -> dict[str, Any]:
    return execute(
        ["/usr/bin/sha256sum", "--", str(output_path)],
        cwd=cwd,
        evidence_root=evidence_root,
        execution_id=execution_id,
        acceptance_run_id=acceptance_run_id,
        parent_execution_id=parent_execution_id,
        environment=environment,
        **execution_options,
    )


def execute_workload_profiler(
    argv: Iterable[str],
    output_path: str | Path,
    *,
    cwd: Path,
    evidence_root: Path,
    execution_id: str,
    capture_execution_id: str,
    acceptance_run_id: str,
    parent_execution_id: str | None,
    environment: dict[str, str],
    **execution_options: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    arguments = [str(argument) for argument in argv]
    wrapped_argv = None
    if "--" in arguments:
        wrapped_argv = arguments[arguments.index("--") + 1:]
        if not wrapped_argv:
            raise ValueError("direct workload profiler target is empty")
    profile = execute(
        arguments,
        wrapped_argv=wrapped_argv,
        cwd=cwd,
        evidence_root=evidence_root,
        execution_id=execution_id,
        acceptance_run_id=acceptance_run_id,
        parent_execution_id=parent_execution_id,
        environment=environment,
        **execution_options,
    )
    if profile["exit_code"] != 0:
        raise RuntimeError(f"workload profiler {execution_id} exited {profile['exit_code']}")
    capture = execute_post_profile_capture(
        output_path,
        cwd=cwd,
        evidence_root=evidence_root,
        execution_id=capture_execution_id,
        acceptance_run_id=acceptance_run_id,
        parent_execution_id=execution_id,
        environment=environment,
        **{key: value for key, value in execution_options.items() if key in {"source_commit", "source_tree_digest"}},
    )
    if capture["exit_code"] != 0:
        raise RuntimeError(f"profiler output capture {capture_execution_id} exited {capture['exit_code']}")
    return profile, capture


def execute_memory_profiler(
    identity: dict[str, Any],
    production: dict[str, Any],
    *,
    cwd: Path,
    evidence_root: Path,
    execution_id: str,
    capture_execution_id: str,
    acceptance_run_id: str,
    parent_execution_id: str,
    environment: dict[str, str],
    **execution_options: Any,
) -> dict[str, Any]:
    bound_production = {
        **production,
        "producer_execution_id": execution_id,
        "capture_execution_id": capture_execution_id,
    }
    profile = execute(
        memory_profiler_argv(identity, bound_production),
        cwd=cwd,
        evidence_root=evidence_root,
        execution_id=execution_id,
        acceptance_run_id=acceptance_run_id,
        parent_execution_id=parent_execution_id,
        environment=environment,
        **execution_options,
    )
    if profile["exit_code"] != 0:
        raise RuntimeError(f"memory profiler {execution_id} exited {profile['exit_code']}")
    capture = execute_post_profile_capture(
        production["output_path"],
        cwd=cwd,
        evidence_root=evidence_root,
        execution_id=capture_execution_id,
        acceptance_run_id=acceptance_run_id,
        parent_execution_id=execution_id,
        environment=environment,
        **{key: value for key, value in execution_options.items() if key in {"source_commit", "source_tree_digest"}},
    )
    if capture["exit_code"] != 0:
        raise RuntimeError(f"memory profiler capture {capture_execution_id} exited {capture['exit_code']}")
    return {
        "producer_execution": profile,
        "output_capture": capture,
        "output_path": production["output_path"],
        "output_digest": file_digest(production["output_path"]),
    }
