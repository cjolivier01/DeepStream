#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import ast as python_ast
import base64
import builtins
import csv
import hashlib
import io
import json
import math
import os
import posixpath
import re
import shlex
import shutil
import subprocess
import stat
import sys
import tarfile
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from email.parser import Parser
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Iterator
from urllib.parse import quote, unquote, urlsplit

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx
import requests
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError
from packaging.requirements import Requirement
from packaging.tags import sys_tags
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version
import packaging

from scripts.rocm_binary_evidence import debian_ar_members, inspect_archive, inspect_elf_bytes, inspect_wheel, snapshot_tree, source_input_digest
from scripts.rocm_config import canonicalize_configuration, canonicalize_pair, canonicalizer_digest
from scripts.rocm_execution import canonical_digest, ACTIVITY_DEVICE_SEARCH_PATHS, PROCESS_START_TIME_TOLERANCE_NS, activity_behavior_metadata_inputs, activity_search_paths, auxiliary_shell_commands, compiler_argument_inputs, read_activity_trace, script_activity_search_paths, validate_activity_executions, validate_execution_record
from scripts.rocm_numerical import compute_metric, normalized_elementwise_error, validate_tensor_datatype
from scripts.rocm_loader import DEFAULT_LIBRARY_PATHS, loader_dependencies, resolve_library
from scripts.rocm_oci_evidence import _canonical_container_working_dir, _logical_layer_path, inspect_oci_layout
from scripts.rocm_oci_runtime import _denial_observed, _docker_base_inspection_matches, _docker_container_not_found, _docker_digest_reference, _docker_entry_build_reference, _docker_import_changes, _docker_import_platform, _docker_onbuild_external_references, _docker_userns_remapping, _materialize_oci_rootfs, _original_directory_mount_entries_match, _prepare_oci_archive_layout, _probe_events, _rebuild_mount_delivery_entries, _sealed_context_tar_filter, _tree_identity, _validate_docker_oci_equivalence, _validate_directory_snapshot_independence, _validate_file_snapshot_independence, _validate_sealed_mount_provenance, _verify_userns_confinement, _write_mount_config_image_archive, _write_mount_image_archive, docker_external_image_references, docker_logical_instructions, docker_pin_build_definition, docker_stages, docker_syntax_references, docker_target_stage
from scripts.rocm_results import validate_class_scopes, validate_coverage, validate_result_manifest
from scripts.rocm_profiler import MEMORY_PROFILER_FORMAT, MEMORY_PROFILER_PROTOCOL, memory_profiler_argv

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "docs/design/rocm-parity.schema.json"
STRESS_DURATION_SECONDS = 2
CATALOG_RELPATH = "docs/design/rocm-baseline.catalog.json"
SOURCE4_CONFIG_PATH = "samples/configs/deepstream-app/source4_1080p_dec_infer-resnet_tracker_sgie_tiled_display.txt"
SOURCE4_COMMAND = f"deepstream-app -c {SOURCE4_CONFIG_PATH}"
GENERATED_LEDGER_PATHS = {CATALOG_RELPATH}
NVIDIA_ONLY_CRITERIA = {"dla", "jetson-nvrm", "jetson-nvsci", "nvlink", "rivermax", "cuda-binary", "tensorrt-binary"}
INVENTORY_CATEGORIES = {"target", "gitlink", "release", "symbol", "factory", "api", "sample", "workflow", "url", "container-definition", "container-base", "container-image", "dynamic", "dependency"}
PR_ORDER = {name: index for index, name in enumerate(("0", "0A", "1", "2A", "2B", "2C", "2D", "3", "4", "5", "6", "7", "8", "9", "9A", "10", "11", "12", "13"))}
PR_DEPENDENCIES = {
    "0": [],
    **{
        name: [previous]
        for previous, name in zip(PR_ORDER, list(PR_ORDER)[1:])
    },
    "9A": ["8", "9"],
}
RESOURCE_METRICS = ("host_bytes", "device_bytes", "live_pools", "mappings")
MUTABLE_REVISIONS = {"main", "master", "latest", "head", "develop", "none", "unknown", "n/a"}
AMD_FORBIDDEN_LIBRARIES = tuple(token.lower() for token in (
    "libcuda.so", "libcudart", "libcublas", "libcufft", "libcudnn", "libnpp",
    "libnvinfer", "libnvonnxparser", "libnvparsers", "libnvvpi", "libnvml",
    "libnvidia-", "libglx_nvidia", "libegl_nvidia", "libgles_nvidia", "libnvcuvid",
    "libtorch_cuda", "libcuvid", "libnvjpeg", "libnvencode",
    "libnvdec", "libnvrtc", "libcurand", "libcusparse", "libcusolver", "libcublaslt",
    "libcupti", "libcufile", "libnvjitlink", "libcudadevrt",
    "libcudacxx", "libnvToolsExt", "opt/nvidia", "/nvidia/",
))


class ParityError(ValueError):
    pass


def _reject_constant(value: str) -> None:
    raise ParityError(f"nonstandard numeric constant {value}")


def _fail(condition: bool, message: str) -> None:
    if not condition:
        raise ParityError(message)


def _digest(value: Any) -> str:
    return canonical_digest(value)


def _hardware_digest(platform: dict[str, Any]) -> str:
    return _digest({**{key: platform[key] for key in ("architecture", "gpu", "os", "driver", "host", "host_id")}, "device": platform.get("device")})


def _device_digest(platform: dict[str, Any]) -> str:
    return _digest({key: platform[key] for key in ("architecture", "gpu", "os", "driver")})


def _components(nodes: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    for node in nodes:
        yield node
        yield from _components(node["children"])


def _unique(items: list[str], label: str) -> None:
    _fail(len(items) == len(set(items)), f"duplicate {label}")


def _execution_census(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    census = []
    seen = {}
    for record in records:
        execution = record["execution"]
        execution_id = execution["execution_id"]
        if execution_id in seen and seen[execution_id] == execution:
            continue
        seen[execution_id] = execution
        census.append(record)
    return census


def _leaves(data: dict[str, Any]) -> list[dict[str, Any]]:
    return [node for node in _components(data["components"]) if node["node_type"] == "leaf"]


def _artifacts(component: dict[str, Any], backend: str) -> list[str]:
    return component["installed_artifacts"][backend]


def _relative_path(path: str, label: str) -> None:
    parsed = PurePosixPath(path)
    _fail(not parsed.is_absolute() and path == parsed.as_posix(), f"noncanonical path for {label}")
    _fail(all(part not in {"", ".", ".."} for part in parsed.parts), f"escaping path for {label}")
    _fail("\\" not in path, f"nonportable path for {label}")


def _resolved_dependency_path(path: str, label: str, allow_absolute: bool) -> None:
    parsed = PurePosixPath(path)
    if allow_absolute and parsed.is_absolute():
        _fail(path == parsed.as_posix() and all(part not in {"", ".", ".."} for part in parsed.parts) and "\\" not in path, f"noncanonical absolute path for {label}")
        return
    _relative_path(path, label)


def _resolve_symlink(path: str, target: str) -> str:
    _relative_path(path, "symlink")
    _fail(not PurePosixPath(target).is_absolute(), f"absolute symlink target for {path}")
    resolved = posixpath.normpath(posixpath.join(posixpath.dirname(path), target))
    _fail(resolved not in {"", ".", ".."} and not resolved.startswith("../"), f"escaping symlink target for {path}")
    return resolved


def _check_finite(value: Any, path: str = "ledger") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            _check_finite(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _check_finite(item, f"{path}[{index}]")
    elif isinstance(value, float):
        _fail(math.isfinite(value), f"nonfinite number at {path}")


def _required_backends(component: dict[str, Any], baseline_backends: dict[str, set[str]]) -> set[str]:
    required = set(baseline_backends.get(component["id"], component["required_backends"]))
    if component["portability"] == "portable" and component["applicability"] == "applicable":
        required.add("amd")
    return required


def _positive_backends(component: dict[str, Any], baseline_backends: dict[str, set[str]]) -> set[str]:
    if component["node_type"] == "leaf":
        return _required_backends(component, baseline_backends)
    return set().union(*(_positive_backends(child, baseline_backends) for child in component["children"]))


def _all_validation_runs(component: dict[str, Any]) -> list[dict[str, Any]]:
    if component["node_type"] == "leaf":
        return component["validation_runs"]
    return [run for child in component["children"] for run in _all_validation_runs(child)]


def _behavior_ids(component: dict[str, Any]) -> set[str]:
    if component["node_type"] == "leaf":
        return {behavior["id"] for behavior in component["behaviors"]}
    return set().union(*(_behavior_ids(child) for child in component["children"]))


def _passing_test_ids(
    runs: list[dict[str, Any]], backend: str, behavior_id: str | None = None,
    kind: str | None = None, evidence_role: str = "positive",
) -> set[str]:
    result = set()
    for run in runs:
        if run["backend"] != backend or (kind is not None and run["kind"] != kind):
            continue
        for test in run["test_results"]:
            if test["evidence_role"] != evidence_role:
                continue
            if behavior_id is not None and behavior_id not in test["behavior_ids"]:
                continue
            if test["outcome"] == "passed" and test["expected"] == test["passed"] and test["failed"] == 0 and test["unverified"] == 0:
                result.add(test["test_id"])
    return result


def _contained_dependencies(index: dict[str, dict[str, Any]], component_id: str) -> list[str]:
    component = index[component_id]
    return [*component["depends_on"], *(child["id"] for child in component["children"])]


def _effective_owner_pr(index: dict[str, dict[str, Any]], component_id: str) -> str:
    component = index[component_id]
    owners = [component["owner_pr"], *(_effective_owner_pr(index, child["id"]) for child in component["children"])]
    return max(owners, key=lambda owner: PR_ORDER[owner])


def _pr_reachable(prs: dict[str, Any], start: str, target: str, seen: set[str] | None = None) -> bool:
    if start == target:
        return True
    seen = set() if seen is None else seen
    if start in seen:
        return False
    seen.add(start)
    return any(_pr_reachable(prs, dependency, target, seen) for dependency in prs[start]["depends_on"])


def _dependency_graph(index: dict[str, dict[str, Any]], prs: dict[str, Any]) -> None:
    for node in index.values():
        _fail(node["owner_pr"] in prs, f"unknown owner PR {node['owner_pr']}")
        _fail(set(node.get("dependency_kinds", {})).issubset(node["depends_on"]), f"unknown dependency detail for {node['id']}")
        for dependency_id in _contained_dependencies(index, node["id"]):
            _fail(dependency_id in index, f"unknown dependency {dependency_id}")
            _fail(PR_ORDER[_effective_owner_pr(index, dependency_id)] <= PR_ORDER[_effective_owner_pr(index, node["id"])], f"later-PR dependency {dependency_id} for {node['id']}")
            dependency_owner = _effective_owner_pr(index, dependency_id)
            consumer_owner = _effective_owner_pr(index, node["id"])
            if dependency_owner != consumer_owner:
                _fail(_pr_reachable(prs, consumer_owner, dependency_owner), f"component dependency outside PR closure for {node['id']}->{dependency_id}")
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(component_id: str) -> None:
        _fail(component_id not in visiting, f"dependency cycle at {component_id}")
        if component_id in visited:
            return
        visiting.add(component_id)
        for dependency_id in _contained_dependencies(index, component_id):
            visit(dependency_id)
        visiting.remove(component_id)
        visited.add(component_id)

    for component_id in index:
        visit(component_id)


def _canonical_schedule(index: dict[str, dict[str, Any]], prs: dict[str, Any]) -> list[str]:
    remaining = set(index)
    schedule = []
    while remaining:
        candidates = [component_id for component_id in remaining if all(dependency not in remaining for dependency in _contained_dependencies(index, component_id))]
        _fail(bool(candidates), "component schedule is not acyclic")
        candidates.sort(key=lambda component_id: (prs[index[component_id]["owner_pr"]]["order"], component_id))
        selected = candidates[0]
        schedule.append(selected)
        remaining.remove(selected)
    return schedule


def _check_catalog(data: dict[str, Any], index: dict[str, dict[str, Any]]) -> tuple[dict[str, set[str]], dict[tuple[str, str], Any]]:
    catalog = data["baseline_catalog"]
    _fail(catalog["evaluation_commit"] == data["evaluation_commit"], "catalog commit mismatch")
    canonical = {key: value for key, value in catalog.items() if key != "catalog_digest"}
    _fail(catalog["catalog_digest"] == _digest(canonical), "baseline catalog digest mismatch")
    _fail(catalog["canonical_acceptance"]["configuration_canonicalizer_digest"] == canonicalizer_digest(), "catalog configuration canonicalizer mismatch")
    _fail(catalog["canonical_acceptance"]["configuration_mappings_digest"] == _digest(catalog["configuration_mappings"]), "catalog configuration mapping digest mismatch")
    for mapping in catalog["configuration_mappings"]:
        _fail(len(mapping.get("reviewers", [])) == 2 and len(set(mapping["reviewers"])) == 2, "configuration mapping requires two distinct reviewers")
    records = catalog["records"]
    _unique([record["id"] for record in records], "inventory IDs")
    inventory = {record["id"]: record for record in records}
    baseline_ids = [item["id"] for item in data["baseline_items"]]
    _unique(baseline_ids, "baseline IDs")
    inventory_ids = [item["inventory_id"] for item in data["baseline_items"]]
    _unique(inventory_ids, "baseline inventory dispositions")
    _fail(set(inventory_ids) == set(inventory), "repository inventory/baseline coverage mismatch")
    baseline_backends: dict[str, set[str]] = {}
    for item in data["baseline_items"]:
        component = index.get(item["component_id"])
        _fail(component is not None and component["node_type"] == "leaf", f"baseline references unknown/non-leaf {item['component_id']}")
        record = inventory[item["inventory_id"]]
        _fail(item["component_id"] == record["component_id"] and item["behavior_id"] == record["behavior_id"], f"inventory ownership mismatch for {item['id']}")
        _fail(item["origin"] == record["origin"] and item["digest"] == record["digest"], f"inventory provenance mismatch for {item['id']}")
        baseline_backends.setdefault(component["id"], set()).update(item["backend_scope"])
        _fail(component["applicability_evidence"]["platform_scope"] == item["platform_scope"], f"baseline platform mismatch for {component['id']}")
        expected = {"in-scope": ("portable", "applicable"), "out-of-scope": ("portable", "not-applicable"), "nvidia-only": ("nvidia-only", "applicable")}[item["evaluation_applicability"]]
        _fail((component["portability"], component["applicability"]) == expected, f"baseline applicability mismatch for {component['id']}")
        _fail(set(component["required_backends"]) == set(item["backend_scope"]), f"declared backend scope mismatch for {component['id']}")
        if item["evaluation_applicability"] == "in-scope":
            _fail(set(item["backend_scope"]) == {"amd", "nvidia"}, f"portable baseline lacks CUDA regression scope for {component['id']}")
    target_paths = {record["origin"].removeprefix("git:") for record in records if record["category"] == "target" and record["origin"].startswith("git:")}
    for component in _leaves(data):
        if component["id"] not in baseline_backends:
            _fail("reviewed_addition" in component, f"unreviewed AMD addition {component['id']}")
        for source in component["source_targets"]:
            _fail(source in target_paths, f"unresolved source target {source} for {component['id']}")
        for baseline_item in data["baseline_items"]:
            if baseline_item["component_id"] == component["id"]:
                _fail(any(behavior["id"] == baseline_item["behavior_id"] for behavior in component["behaviors"]), f"baseline behavior missing for {component['id']}:{baseline_item['behavior_id']}")
    behavior_records = catalog["behaviors"]
    keys = [(record["component_id"], record["behavior_id"]) for record in behavior_records]
    _fail(len(keys) == len(set(keys)), "duplicate catalog behavior")
    behavior_map = dict(zip(keys, behavior_records))
    for record in behavior_records:
        specialized = record.get("specialized_oracles", [])
        identities = [(oracle["metric"], oracle["scope"]) for oracle in specialized]
        _fail(len(identities) == len(set(identities)), f"duplicate specialized oracle policy for {record['behavior_id']}")
    for component in _leaves(data):
        expected_keys = {key for key in behavior_map if key[0] == component["id"]}
        actual_keys = {(component["id"], behavior["id"]) for behavior in component["behaviors"]}
        _fail(actual_keys == expected_keys, f"behavior catalog coverage mismatch for {component['id']}")
        for behavior in component["behaviors"]:
            record = behavior_map[(component["id"], behavior["id"])]
            for field in ("kind", "numerical_profile", "required_asset_ids"):
                _fail(behavior[field] == record[field], f"catalog {field} mismatch for {component['id']}:{behavior['id']}")
            _fail(behavior.get("two_host_required", False) == record.get("two_host_required", False), f"catalog two-host requirement mismatch for {behavior['id']}")
            _fail(behavior.get("two_host_test_ids", []) == record.get("two_host_test_ids", []), f"catalog two-host test identity mismatch for {behavior['id']}")
            _fail(component["validation_profile"]["required_run_kinds"] == record["required_run_kinds"], f"catalog run-kind mismatch for {component['id']}")
            _fail(behavior.get("performance_required", False) == record["performance_required"], f"catalog performance requirement mismatch for {behavior['id']}")
            _fail(behavior.get("stress_required", False) == record["stress_required"], f"catalog stress requirement mismatch for {behavior['id']}")
            _fail(behavior.get("numerical_classes", []) == record["numerical_classes"], f"catalog class mismatch for {behavior['id']}")
            _fail(behavior.get("comparison_protocol", {}) == record.get("comparison_protocol", {}), f"catalog comparison protocol mismatch for {behavior['id']}")
            _fail(behavior["semantic_input_keys"] == record["semantic_input_keys"], f"catalog semantic input mismatch for {behavior['id']}")
            _fail((component["portability"], component["applicability"]) == (record["portability"], record["applicability"]), f"catalog portability mismatch for {component['id']}")
            if component["portability"] == "nvidia-only":
                _fail(record.get("nvidia_only_criterion") in NVIDIA_ONLY_CRITERIA, f"invalid NVIDIA-only catalog criterion for {component['id']}")
                _fail(component["applicability_evidence"].get("criterion") == record["nvidia_only_criterion"], f"NVIDIA-only criterion mismatch for {component['id']}")
            for field in ("image_operation", "pixel_format", "significant_bits", "container_bits", "significant_shift", "packed_format", "planes", "plane_roles", "field_datatypes"):
                if field in record or field in behavior:
                    _fail(behavior.get(field) == record.get(field), f"catalog {field} mismatch for {behavior['id']}")
    prs = {}
    _unique([record["id"] for record in catalog["prs"]], "catalog PR IDs")
    for record in catalog["prs"]:
        _fail(record["id"] in PR_ORDER, f"unknown catalog PR {record['id']}")
        prs[record["id"]] = {"order": PR_ORDER[record["id"]], "depends_on": record["depends_on"]}
    _fail(set(prs) == set(PR_ORDER), "incomplete normative PR inventory")
    for pr_id, required_dependencies in PR_DEPENDENCIES.items():
        _fail(set(required_dependencies).issubset(prs[pr_id]["depends_on"]), f"PR{pr_id} lacks a normative prerequisite")
    for pr_id, record in prs.items():
        for dependency in record["depends_on"]:
            _fail(dependency in prs and prs[dependency]["order"] < record["order"], f"invalid PR dependency {pr_id}->{dependency}")
    _dependency_graph(index, prs)
    return baseline_backends, behavior_map


def _resolve_raw_document(registry: dict[str, Any], digest: str, evidence_root: str, label: str) -> dict[str, Any]:
    evidence = registry.get(digest)
    _fail(evidence is not None and _digest(evidence) == digest, f"unresolved raw evidence for {label}")
    _relative_path(evidence["evidence_path"], f"raw evidence for {label}")
    path = Path(evidence_root) / evidence["evidence_path"]
    _fail(_file_digest(path) == digest, f"raw evidence file digest mismatch for {label}")
    _fail(path.read_bytes() == json.dumps(evidence, sort_keys=True, separators=(",", ":")).encode(), f"noncanonical raw evidence for {label}")
    return evidence


def _profiler_consumers(profiler: dict[str, Any], label: str) -> list[dict[str, Any]]:
    groups = {}
    for observation in profiler["observations"]:
        key = (observation["process_id"], observation["device_id"])
        groups.setdefault(key, []).append(observation)
    activities = {(activity["process_id"], activity["device_id"], activity["kind"]) for activity in profiler["activities"]}
    _fail(len(activities) == len(profiler["activities"]), f"duplicate profiler activity for {label}")
    _fail({(process_id, device_id) for process_id, device_id, _ in activities} == set(groups), f"profiler process/device coverage mismatch for {label}")
    consumers = []
    for (process_id, device_id), observations in sorted(groups.items()):
        observations.sort(key=lambda observation: observation["timestamp_ns"])
        _fail(len({observation["timestamp_ns"] for observation in observations}) == len(observations), f"duplicate profiler timestamp for {label}")
        retained = observations[-1]
        consumers.append({
            "process_id": process_id,
            "device_id": device_id,
            "peak_host_bytes": max(observation["peak_host_bytes"] for observation in observations),
            "peak_device_bytes": max(observation["peak_device_bytes"] for observation in observations),
            "retained_host_bytes": retained["retained_host_bytes"],
            "retained_device_bytes": retained["retained_device_bytes"],
        })
    _fail(bool(consumers), f"empty profiler consumers for {label}")
    return consumers


def _profiler_identity(evidence: dict[str, Any]) -> dict[str, Any]:
    return {key: evidence[key] for key in ("name", "version", "format", "path", "digest", "producer_kind", "approved_by")}


def _check_approved_profiler(identity: dict[str, Any], backend: str, purpose: str, evidence_mode: str, label: str) -> None:
    expected_format = MEMORY_PROFILER_FORMAT if purpose == "memory" else "rocprofiler-sdk-json-v1" if backend == "amd" else "cupti-activity-json-v1"
    expected_kind = ("rocm-memory" if backend == "amd" else "cupti-memory") if purpose == "memory" else "rocprofv3" if backend == "amd" else "cupti"
    _fail(identity.get("format") == expected_format, f"{label} format mismatch")
    _fail(identity.get("producer_kind") == expected_kind or evidence_mode != "production" and identity.get("producer_kind") == "validator-fixture", f"unapproved {label} producer")
    _fail(backend != "amd" or purpose != "workload" or evidence_mode != "production" or identity.get("name") == "rocprofv3" and Path(identity.get("path", "")).name == "rocprofv3", f"production AMD {label} requires direct rocprofv3")
    reviewers = identity.get("approved_by")
    _fail(isinstance(reviewers, list) and len(reviewers) == 2 and len(set(reviewers)) == 2 and all(isinstance(reviewer, str) and reviewer for reviewer in reviewers), f"{label} requires two producer approvers")
    path = Path(identity["path"])
    _fail(path.is_absolute() and path.is_file() and _file_digest(path) == identity["digest"], f"{label} executable identity mismatch")


def _check_profiler_version(
    authenticated: dict[str, Any],
    identity: dict[str, Any],
    parent_execution_id: str | None,
    acceptance_run_id: str,
    label: str,
) -> dict[str, Any]:
    _fail(_profiler_identity(authenticated) == identity, f"{label} platform identity mismatch")
    record = authenticated["version_execution"]
    execution = _check_execution(
        {"execution": record}, parent_execution_id, acceptance_run_id=acceptance_run_id, check_command=False,
    )
    invocation = execution["invocation"]
    _fail(invocation["argv"] == [identity["path"], "--version"], f"{label} version argv mismatch")
    _fail(Path(invocation["executable_path"]).resolve() == Path(identity["path"]).resolve() and invocation["executable_digest"] == identity["digest"], f"{label} version executable mismatch")
    output = Path(execution["terminal"]["stdout_path"]).read_text()
    if identity["producer_kind"] == "rocprofv3":
        versions = re.findall(r"(?m)^\s*version:\s*(\S+)\s*$", output)
        _fail(versions == [identity["version"]], f"{label} authenticated version mismatch")
    else:
        _fail(output == f"{identity['name']} {identity['version']}\n", f"{label} authenticated version mismatch")
    return execution


def _check_profiler_output_capture(
    record: dict[str, Any],
    producer_execution: dict[str, Any],
    output_path: str,
    expected_digest: str,
    acceptance_run_id: str,
    label: str,
) -> dict[str, Any]:
    _fail("\n" not in output_path and "\r" not in output_path and "\\" not in output_path, f"{label} output path is not capture-safe")
    capture = _check_execution(
        {"execution": record}, producer_execution["invocation"]["execution_id"], acceptance_run_id=acceptance_run_id, check_command=False,
    )
    invocation = capture["invocation"]
    terminal = capture["terminal"]
    _fail(invocation["argv"] == ["/usr/bin/sha256sum", "--", output_path], f"{label} capture argv mismatch")
    _fail(Path(invocation["executable_path"]).resolve() == Path("/usr/bin/sha256sum").resolve(), f"{label} capture executable mismatch")
    _fail(producer_execution["terminal"]["ended_monotonic_ns"] <= invocation["started_monotonic_ns"], f"{label} capture ordering mismatch")
    _fail(producer_execution["invocation"]["started_wall_ns"] <= Path(output_path).stat().st_mtime_ns <= producer_execution["terminal"]["ended_wall_ns"], f"{label} raw output freshness mismatch")
    expected_stdout = f"{expected_digest.removeprefix('sha256:')}  {output_path}\n"
    _fail(Path(terminal["stdout_path"]).read_text() == expected_stdout, f"{label} capture stdout mismatch")
    _fail(_file_digest(Path(output_path)) == expected_digest, f"{label} current raw output digest mismatch")
    return capture


def _check_memory_production(
    profiler: dict[str, Any],
    consumers: list[dict[str, Any]],
    run: dict[str, Any],
    execution: dict[str, Any],
    platform: dict[str, Any],
) -> None:
    run_id = run["run_id"]
    acceptance_run_id = run.get("acceptance_run_id", run["execution"]["acceptance_run_id"])
    label = f"memory profiler for {run_id}"
    production = profiler.get("production")
    _fail(isinstance(production, dict), f"memory profiler production identity missing for {run_id}")
    authenticated = platform.get("memory_profiler")
    _fail(isinstance(authenticated, dict), f"memory profiler platform evidence missing for {run_id}")
    identity = _profiler_identity(authenticated)
    _fail(profiler.get("tool") == identity["name"] and profiler.get("version") == identity["version"] and profiler.get("format") == identity["format"], f"memory profiler tool identity mismatch for {run_id}")
    _fail(profiler.get("protocol") == MEMORY_PROFILER_PROTOCOL, f"memory profiler protocol mismatch for {run_id}")
    version = authenticated["version_execution"]
    binding = run["performance"].get("memory_profiler")
    _fail(isinstance(binding, dict), f"memory profiler execution evidence missing for {run_id}")
    producer_record = binding.get("producer_execution")
    capture_record = binding.get("output_capture")
    _fail(isinstance(producer_record, dict), f"memory profiler producer execution missing for {run_id}")
    _fail(isinstance(capture_record, dict), f"memory profiler output capture missing for {run_id}")
    _fail(
        production.get("producer_execution_id") == producer_record["execution_id"]
        and production.get("version_execution_id") == version["execution_id"]
        and production.get("capture_execution_id") == capture_record["execution_id"],
        f"memory profiler producer execution IDs mismatch for {run_id}",
    )
    activity = run.get("workload_gpu_activity")
    supervision = execution["terminal"].get("execution_supervision_observation") or {}
    traced = execution["invocation"].get("activity_trace") is not None or execution["invocation"].get("execution_supervisor") is not None
    wrapped = execution["invocation"].get("workload_execution_image") is not None
    expected_device = (activity or {}).get("device", {}).get("uuid") or platform.get("device", {}).get("uuid")
    _fail(expected_device is not None, f"memory profiler target device missing for {run_id}")
    if activity is not None:
        target = activity.get("workload_process") or {}
        expected_process = str(activity["process_id"])
        expected_start_ticks = target.get("process_start_ticks")
        target_started = target.get("started_monotonic_ns")
        target_exit = target.get("exit_observed_monotonic_ns")
    elif traced and not wrapped:
        target = execution["terminal"].get("target_process_observation")
        _fail(isinstance(target, dict), f"memory profiler traced target lifecycle missing for {run_id}")
        expected_process = str(target.get("pid"))
        expected_start_ticks = target.get("process_start_ticks")
        target_started = target.get("started_monotonic_ns")
        target_exit = target.get("exit_observed_monotonic_ns")
    elif supervision.get("workload_pid") is not None:
        expected_process = str(supervision["workload_pid"])
        expected_start_ticks = supervision.get("workload_process_start_ticks")
        target_started = supervision.get("workload_started_monotonic_ns")
        target_exit = supervision.get("workload_exit_observed_monotonic_ns")
    else:
        _fail(not traced, f"memory profiler traced target lifecycle missing for {run_id}")
        expected_process = str(execution["terminal"]["process_id"])
        expected_start_ticks = execution["terminal"].get("process_start_ticks")
        target_started = execution["terminal"].get("process_started_monotonic_ns")
        target_exit = execution["terminal"].get("process_exit_monotonic_ns")
    _fail(isinstance(expected_start_ticks, int) and not isinstance(expected_start_ticks, bool) and expected_start_ticks > 0, f"memory profiler target process generation missing for {run_id}")
    _fail(isinstance(target_started, int) and not isinstance(target_started, bool), f"memory profiler target start missing for {run_id}")
    _fail(isinstance(target_exit, int) and not isinstance(target_exit, bool) and target_started <= target_exit + PROCESS_START_TIME_TOLERANCE_NS, f"memory profiler target exit observation missing for {run_id}")
    _fail(
        production.get("execution_id") == run["execution"]["execution_id"]
        and production.get("process_id") == expected_process
        and production.get("process_start_ticks") == expected_start_ticks
        and production.get("device_id") == expected_device,
        f"memory profiler production identity mismatch for {run_id}",
    )
    pair = (production["process_id"], production["device_id"])
    _fail(pair in {(record["process_id"], record["device_id"]) for record in consumers}, f"memory profiler workload consumer missing for {run_id}")
    if activity is not None:
        _fail(pair == (str(activity["process_id"]), activity["device"]["uuid"]), f"memory profiler workload activity identity mismatch for {run_id}")
    output_path = str(Path(run["evidence_root"]) / profiler["evidence_path"])
    _fail(production.get("output_path") == output_path and binding.get("output_path") == output_path, f"memory profiler output path mismatch for {run_id}")
    _fail(binding.get("output_digest") == run["performance"]["profiler_digest"], f"memory profiler output digest mismatch for {run_id}")
    interval = production.get("sampling_interval_ns")
    _fail(isinstance(interval, int) and not isinstance(interval, bool) and 0 < interval <= MEMORY_PROFILER_PROTOCOL["max_sampling_interval_ns"], f"memory profiler sampling interval mismatch for {run_id}")
    producer = _check_execution(
        {"execution": producer_record}, run["execution"]["execution_id"], acceptance_run_id=acceptance_run_id, check_command=False,
    )
    _fail(Path(producer["invocation"]["executable_path"]).resolve() == Path(identity["path"]).resolve() and producer["invocation"]["executable_digest"] == identity["digest"], f"memory profiler executable mismatch for {run_id}")
    _fail(producer["invocation"]["argv"] == memory_profiler_argv(identity, production), f"memory profiler argv mismatch for {run_id}")
    _fail(execution["invocation"]["started_monotonic_ns"] <= producer["invocation"]["started_monotonic_ns"] and producer["terminal"]["ended_monotonic_ns"] <= execution["terminal"]["ended_monotonic_ns"], f"memory profiler execution outside workload interval for {run_id}")
    _fail(target_started - PROCESS_START_TIME_TOLERANCE_NS <= producer["invocation"]["started_monotonic_ns"] <= target_exit, f"memory profiler producer outside target lifetime for {run_id}")
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for observation in profiler["observations"]:
        timestamp = observation["timestamp_ns"]
        _fail(producer["invocation"]["started_monotonic_ns"] <= timestamp <= producer["terminal"]["ended_monotonic_ns"], f"memory profiler observation outside producer interval for {run_id}")
        _fail(target_started - PROCESS_START_TIME_TOLERANCE_NS <= timestamp <= target_exit, f"memory profiler observation outside target lifetime for {run_id}: timestamp={timestamp} started={target_started} exit={target_exit}")
        grouped.setdefault((observation["process_id"], observation["device_id"]), []).append(observation)
    for observations in grouped.values():
        observations.sort(key=lambda observation: observation["timestamp_ns"])
        for previous, current in zip(observations, observations[1:]):
            _fail(0 < current["timestamp_ns"] - previous["timestamp_ns"] <= interval, f"memory profiler sampling interval exceeded for {run_id}")
    _check_profiler_output_capture(capture_record, producer, output_path, run["performance"]["profiler_digest"], acceptance_run_id, label)
    _check_profiler_version(authenticated, identity, version["parent_execution_id"], version["acceptance_run_id"], label)


def _check_platform_profilers(data: dict[str, Any]) -> None:
    acceptance = data["acceptance_run"]
    manifests = {manifest["backend"]: manifest for manifest in data["install_manifests"]}
    for platform in data["evaluation_platforms"]:
        backend = platform["backend"]
        for purpose in ("workload", "memory"):
            key = f"{purpose}_profiler"
            label = f"{purpose} profiler for platform {platform['id']}"
            authenticated = platform.get(key)
            _fail(isinstance(authenticated, dict), f"{label} platform evidence missing")
            identity = _profiler_identity(authenticated)
            _check_approved_profiler(identity, backend, purpose, acceptance["evidence_mode"], label)
            _fail(manifests[backend]["toolchain"].get(key) == identity, f"{label} install toolchain identity mismatch")
            _check_profiler_version(authenticated, identity, acceptance["driver_execution"]["execution_id"], acceptance["id"], label)


def _check_raw_latency_interval(
    samples: list[dict[str, Any]],
    performance: dict[str, Any],
    source_ids: set[str],
    label: str,
    execution: dict[str, Any] | None = None,
    evidence_path: Path | None = None,
) -> None:
    _fail(bool(samples), f"empty raw latency evidence for {label}")
    _fail(performance["clock_id"] == "monotonic", f"performance clock mismatch for {label}")
    previous_frames = {}
    for sample in samples:
        _fail(sample["clock_id"] == performance["clock_id"], f"raw sample clock mismatch for {label}")
        _fail(sample["end_ns"] > sample["start_ns"], f"raw sample interval mismatch for {label}")
        expected_latency = (sample["end_ns"] - sample["start_ns"]) / 1_000_000_000
        _fail(math.isclose(sample["latency_seconds"], expected_latency, rel_tol=1e-9, abs_tol=1e-12), f"raw sample latency mismatch for {label}")
        if execution is not None:
            started = execution["invocation"]["started_monotonic_ns"]
            ended = execution["terminal"]["ended_monotonic_ns"]
            _fail(started <= sample["start_ns"] <= sample["end_ns"] <= ended, f"latency sample outside producer interval for {label}")
            if evidence_path is not None:
                wall_started = execution["invocation"]["started_wall_ns"]
                wall_ended = execution["terminal"]["ended_wall_ns"]
                _fail(wall_started <= evidence_path.stat().st_mtime_ns <= wall_ended, f"latency evidence creation outside producer interval for {label}: mtime={evidence_path.stat().st_mtime_ns} started={wall_started} ended={wall_ended}")
        previous = previous_frames.get(sample["source_id"])
        if previous is not None:
            _fail(previous["end_ns"] <= sample["start_ns"], f"overlapping latency frames for {label}:{sample['source_id']}")
        previous_frames[sample["source_id"]] = sample
    measured_seconds = (max(sample["end_ns"] for sample in samples) - min(sample["start_ns"] for sample in samples)) / 1_000_000_000
    _fail(measured_seconds > 0 and math.isclose(measured_seconds, performance["measured_seconds"], rel_tol=1e-9, abs_tol=1e-12), f"measured interval mismatch for {label}")
    _fail(len(samples) == performance["measured_frames"], f"measured frame count mismatch for {label}")
    _fail({sample["source_id"] for sample in samples} == source_ids, f"raw latency source mismatch for {label}")


def _execution_input_path(binding: dict[str, Any], configured_value: str) -> str:
    if configured_value.startswith("file://"):
        configured_path = configured_value.removeprefix("file://")
    elif configured_value.startswith("file:/"):
        configured_path = configured_value.removeprefix("file:")
    else:
        configured_path = configured_value
    if configured_path.startswith("/"):
        return posixpath.normpath(configured_path).lstrip("/")
    return posixpath.normpath(posixpath.join(posixpath.dirname(binding["source"]), configured_path))


def _check_configuration(record: dict[str, Any], mappings: list[dict[str, Any]], label: str) -> None:
    files = {}
    raw_identities = {}
    for logical_path, evidence in record["configuration_files"].items():
        _relative_path(logical_path, f"configuration for {label}")
        physical_path = Path(evidence["path"])
        _fail(physical_path.is_absolute(), f"non-absolute configuration evidence for {label}:{logical_path}")
        _fail(_file_digest(physical_path) == evidence["digest"], f"configuration raw digest mismatch for {label}:{logical_path}")
        files[logical_path] = physical_path.read_bytes()
        raw_identities[logical_path] = evidence["digest"]
    _fail(record["configuration_path"] in files, f"missing root configuration for {label}")
    _fail(record["configuration_bytes_digest"] == raw_identities[record["configuration_path"]], f"root configuration digest mismatch for {label}")
    _fail(record["configuration_canonicalizer_digest"] == canonicalizer_digest(), f"configuration canonicalizer mismatch for {label}")
    _fail(record["configuration_mappings_digest"] == _digest(mappings), f"configuration mapping identity mismatch for {label}")
    try:
        result = canonicalize_configuration(record["configuration_path"], files, record["backend"], mappings, record["configuration_include_roots"])
    except ValueError as error:
        raise ParityError(f"invalid configuration for {label}: {error}") from error
    _fail(result["source_files"] == raw_identities, f"configuration include/source coverage mismatch for {label}")
    _fail(result["digest"] == record["configuration_digest"], f"semantic configuration mismatch for {label}")
    for binding in result["execution_bindings"]:
        for field, configured_value in (("backend_input_key", binding["value"]), ("backend_sidecar_key", f"{binding['value']}.sidecar")):
            key = binding[field]
            if not key:
                continue
            evidence = record["backend_input_evidence"].get(key)
            _fail(evidence is not None and evidence["configuration_value"] == configured_value, f"execution input configuration mismatch for {label}:{key}")
            resolved_path = _execution_input_path(binding, configured_value)
            _fail(resolved_path not in {"", ".", ".."} and not resolved_path.startswith("../"), f"execution input escapes the evidence root for {label}:{key}")
            evidence_root = (Path(record["evidence_root"]) / record["run_id"] / "inputs").resolve()
            physical_path = Path(evidence["path"]).resolve()
            _fail(
                evidence.get("resolved_path") == resolved_path
                and physical_path.is_relative_to(evidence_root)
                and physical_path.relative_to(evidence_root).as_posix() == resolved_path,
                f"execution input path mismatch for {label}:{key}",
            )
            _fail(_file_digest(physical_path) == evidence["digest"] == record["backend_input_digests"].get(key), f"execution input digest mismatch for {label}:{key}")


def _check_baseline_runs(data: dict[str, Any], platforms: dict[str, Any]) -> dict[str, Any]:
    acceptance = data["acceptance_run"]
    registry = _json_evidence(acceptance["baseline_registry_path"], acceptance["baseline_registry_digest"], "baseline registry")
    expected_registry = {
        "registry_id": "baseline-registry",
        "runs": {run["run_id"]: run["record_digest"] for run in data["baseline_runs"]},
    }
    _fail(registry == expected_registry, "baseline registry coverage or digest mismatch")
    runs = data["baseline_runs"]
    _unique([run["run_id"] for run in runs], "baseline run IDs")
    result = {}
    for run in runs:
        _fail(run["source_commit"] == data["evaluation_commit"], f"stale baseline {run['run_id']}")
        _fail(run["expected"] == run["passed"] + run["failed"] + run["unverified"], f"baseline count mismatch for {run['run_id']}")
        _fail(run["outcome"] == "passed" and run["failed"] == 0 and run["unverified"] == 0, f"unpassed baseline {run['run_id']}")
        _check_junit(run["evidence_root"], {"junit_path": run["junit_path"], "junit_digest": run["junit_digest"], "test_id": run["run_id"], "testcase_ids": run["testcase_ids"], "expected": run["expected"], "failed": run["failed"], "unverified": run["unverified"], "passed": run["passed"], "outcome": run["outcome"]}, run["run_id"], run["backend"])
        execution = _check_execution(run, acceptance_run_id="baseline-registry")
        _check_configuration(run, data["baseline_catalog"]["configuration_mappings"], run["run_id"])
        _fail(_file_digest(Path(execution["invocation"]["stdout_path"])) == run["output_digest"], f"baseline output digest mismatch for {run['run_id']}")
        _fail(run["record_digest"] == _digest({key: value for key, value in run.items() if key != "record_digest"}), f"baseline record digest mismatch for {run['run_id']}")
        _fail(run["performance_digest"] == _digest(run["performance"]), f"baseline performance digest mismatch for {run['run_id']}")
        _fail(run["platform_id"] in platforms and platforms[run["platform_id"]]["backend"] == run["backend"], f"baseline platform mismatch for {run['run_id']}")
        platform = platforms[run["platform_id"]]
        _fail(platform["hardware_config_digest"] == run["hardware_config_digest"] == _hardware_digest(platform), f"baseline hardware identity mismatch for {run['run_id']}")
        _fail(platform["device_config_digest"] == run["device_config_digest"] == _device_digest(platform), f"baseline device identity mismatch for {run['run_id']}")
        _fail(platform["toolchain_digest"] == run["toolchain_digest"], f"baseline toolchain identity mismatch for {run['run_id']}")
        perf = run["performance"]
        samples = _resolve_raw_document(data["performance_samples"], perf["sample_digest"], run["evidence_root"], run["run_id"])["samples"]
        profiler = _resolve_raw_document(data["memory_evidence"], perf["profiler_digest"], run["evidence_root"], run["run_id"])
        _fail(perf["profiler_protocol_digest"] == _digest({key: profiler[key] for key in ("tool", "version", "protocol")}), f"baseline profiler protocol mismatch for {run['run_id']}")
        consumers = _profiler_consumers(profiler, run["run_id"])
        _check_memory_production(profiler, consumers, run, execution, platform)
        for field in ("peak_host_bytes", "peak_device_bytes", "retained_host_bytes", "retained_device_bytes"):
            _fail(perf[field] == sum(consumer[field] for consumer in consumers), f"baseline memory aggregate mismatch for {run['run_id']}:{field}")
        _check_raw_latency_interval(samples, perf, set(perf["source_ids"]), run["run_id"])
        _fail(math.isclose(perf["throughput"], perf["measured_frames"] / perf["measured_seconds"], rel_tol=1e-6), f"baseline throughput mismatch for {run['run_id']}")
        result[run["run_id"]] = run
    return result


def _file_digest(path: Path) -> str:
    _fail(path.is_file(), f"missing evidence file {path}")
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _check_junit(evidence_root: str, test: dict[str, Any], component_id: str, backend: str) -> None:
    _relative_path(test["junit_path"], "JUnit evidence")
    path = Path(evidence_root) / test["junit_path"]
    _fail(_file_digest(path) == test["junit_digest"], f"JUnit digest mismatch for {test['test_id']}")
    try:
        suite = ET.parse(path).getroot()
    except ET.ParseError as error:
        raise ParityError(f"invalid JUnit XML for {test['test_id']}") from error
    _fail(suite.get("name") == test["test_id"], f"JUnit test identity mismatch for {test['test_id']}")
    _fail(suite.get("component") == component_id and suite.get("backend") == backend, f"JUnit owner/backend mismatch for {test['test_id']}")
    try:
        expected = int(suite.get("tests", "0"))
        failed = int(suite.get("failures", "0")) + int(suite.get("errors", "0"))
        unverified = int(suite.get("skipped", "0"))
        disabled = int(suite.get("disabled", "0"))
    except ValueError as error:
        raise ParityError(f"invalid JUnit counts for {test['test_id']}") from error
    _fail(expected > 0 and failed >= 0 and unverified >= 0 and disabled >= 0, f"invalid JUnit counts for {test['test_id']}")
    cases = list(suite.iter("testcase"))
    _fail(len(cases) == expected, f"JUnit testcase count mismatch for {test['test_id']}")
    expected_identities = test["testcase_ids"]
    _fail(isinstance(expected_identities, list) and len(expected_identities) == expected and all(isinstance(identity, str) and identity.strip() for identity in expected_identities), f"JUnit expected testcase identities mismatch for {test['test_id']}")
    _fail(len(set(expected_identities)) == len(expected_identities), f"duplicate expected JUnit testcase for {test['test_id']}")
    derived_failed = 0
    derived_unverified = 0
    identities = set()
    for case in cases:
        identity = case.get("id") or f"{case.get('classname', '')}:{case.get('name', '')}"
        _fail(identity.strip() and identity != ":" and identity not in identities, f"invalid or duplicate JUnit testcase for {test['test_id']}")
        identities.add(identity)
        statuses = [(case.get(attribute) or "").lower() for attribute in ("result", "status")]
        outcomes = set()
        for result in statuses:
            if result in {"failed", "failure", "error", "fatal", "broken"}:
                outcomes.add("failed")
            elif result in {"skipped", "xfail", "xpass", "expected-failure", "unexpected-pass"}:
                outcomes.add("unverified")
            elif result in {"passed", "pass", "success", "ok", "completed"}:
                outcomes.add("passed")
            elif result:
                _fail(False, f"unknown JUnit testcase status {result!r} for {test['test_id']}")
        if case.find("failure") is not None or case.find("error") is not None:
            outcomes.add("failed")
        if case.find("skipped") is not None:
            outcomes.add("unverified")
        if (case.get("disabled") or "").lower() not in {"", "0", "false", "no", "off"}:
            outcomes.add("unverified")
        _fail(len(outcomes) <= 1, f"conflicting JUnit testcase status for {test['test_id']}")
        if outcomes == {"failed"}:
            derived_failed += 1
        elif outcomes == {"unverified"}:
            derived_unverified += 1
    _fail(identities == set(expected_identities), f"JUnit testcase identity coverage mismatch for {test['test_id']}")
    _fail((derived_failed, derived_unverified) == (failed, unverified + disabled), f"JUnit count mismatch for {test['test_id']}: nested outcomes")
    outcome = "failed" if failed else "unverified" if unverified + disabled else "passed"
    _fail(outcome == test["outcome"], f"JUnit outcome mismatch for {test['test_id']}")
    _fail(expected - failed - unverified - disabled == test["passed"], f"JUnit passed count mismatch for {test['test_id']}")


def _acceptance_execution_mounts(acceptance: dict[str, Any]) -> list[dict[str, Any]] | None:
    if "driver_confinement" not in acceptance or "driver_image" not in acceptance:
        return None
    build = acceptance["driver_image"]
    context = Path(build["sealed_context_path"])
    context_digest, context_entries = _tree_identity(context)
    _fail(context_digest == build["sealed_context_digest"] and context_entries == build["sealed_context_entries"], "driver image sealed context identity mismatch")
    runtime = acceptance.get("runtime_probe_result")
    if runtime is not None:
        _check_oci_mount_identities(runtime)
    mounts = []
    for mount in (runtime or {}).get("requested_mounts", []):
        if mount.get("sealed") is not True or mount.get("read_only") is not True:
            continue
        candidate = context / mount["target"].lstrip("/")
        if not candidate.exists():
            continue
        identity = _file_digest(candidate) if mount["source_type"] == "file" else _tree_identity(candidate)[0]
        _fail(identity == mount["source_digest"], f"driver image/runtime mount identity mismatch for {mount['target']}")
        mounts.append(dict(mount))
    mounts.append({
        "source": str(context), "target": "/", "read_only": True,
        "source_type": "directory", "source_digest": context_digest, "sealed": True,
        "original_source": build["context_path"], "original_source_digest": build["context_digest"],
    })
    return mounts


def _check_execution(record: dict[str, Any], parent_execution_id: str | None = None, require_success: bool = True, acceptance_run_id: str | None = None, check_command: bool = True, path_mappings: dict[str, str] | None = None, mounts: list[dict[str, Any]] | None = None, mount_copy_relocation: bool = False) -> dict[str, Any]:
    _fail(acceptance_run_id is not None, "missing expected execution acceptance identity")
    execution = record["execution"]
    try:
        evidence = validate_execution_record(
            execution,
            acceptance_run_id=acceptance_run_id,
            expected_execution_id=execution["execution_id"],
            parent_execution_id=parent_execution_id,
            require_success=require_success,
            path_mappings=path_mappings,
            mounts=mounts,
            mount_copy_relocation=mount_copy_relocation,
        )
    except (KeyError, OSError, ValueError) as error:
        raise ParityError(f"invalid execution evidence for {execution.get('execution_id', 'unknown')}: {error}") from error
    if check_command:
        expected_command = evidence["invocation"]["container_command"] if evidence["invocation"]["execution_backend"] == "oci" else evidence["invocation"]["command"]
        _fail(expected_command == record["command"], "execution command mismatch")
    return evidence


def _host_observation_code() -> str:
    return (
        "import json,os,socket\n"
        "from pathlib import Path\n"
        "namespaces={name:os.readlink(f'/proc/self/ns/{name}') for name in ('uts','mnt','time')}\n"
        "print(json.dumps({'host':socket.gethostname(),'host_id':Path('/etc/machine-id').read_text().strip(),'namespaces':namespaces,'process_id':os.getpid()},sort_keys=True,separators=(',',':')))\n"
    )


def _host_bound_execution_code(argv: list[str], output_path: str) -> str:
    return (
        "import json,os,socket,time\n"
        "from pathlib import Path\n"
        f"argv={argv!r}\n"
        "started=time.monotonic_ns()\n"
        "namespaces={name:os.readlink(f'/proc/self/ns/{name}') for name in ('uts','mnt','time')}\n"
        "observation={'host':socket.gethostname(),'host_id':Path('/etc/machine-id').read_text().strip(),'namespaces':namespaces,'process_id':os.getpid(),'target_argv':argv,'started_monotonic_ns':started,'pre_exec_monotonic_ns':time.monotonic_ns()}\n"
        f"Path({output_path!r}).write_text(json.dumps(observation,sort_keys=True,separators=(',',':')))\n"
        "os.execvpe(argv[0],argv,dict(os.environ))\n"
    )


def _check_host_session(execution: dict[str, Any], expected_namespaces: dict[str, str] | None, label: str) -> None:
    _fail(execution["invocation"]["execution_backend"] == "host", f"{label} must execute on the host")
    terminal = execution["terminal"]
    _fail(terminal.get("process_namespaces") == terminal.get("runner_namespaces"), f"{label} process/runner namespace mismatch")
    if expected_namespaces is not None:
        _fail(terminal.get("process_namespaces") == expected_namespaces, f"{label} host-session namespace mismatch")


def _check_host_bound_execution(
    execution: dict[str, Any],
    observation: dict[str, Any],
    target_argv: list[str],
    environment: dict[str, str],
    platform: dict[str, Any],
    label: str,
    require_physical_host: bool = True,
) -> dict[str, Any]:
    output_path = observation["path"]
    document = _json_evidence(output_path, observation["digest"], label)
    _fail(execution["invocation"]["argv"] == ["/usr/bin/python3", "-I", "-S", "-B", "-c", _host_bound_execution_code(target_argv, output_path)], f"{label} argv mismatch")
    _fail(execution["invocation"]["environment"] == environment, f"{label} environment mismatch")
    expected = {
        "host": platform["host"] if require_physical_host else document.get("host"),
        "host_id": platform["host_id"] if require_physical_host else document.get("host_id"),
        "namespaces": execution["terminal"]["runner_namespaces"],
        "process_id": execution["terminal"]["process_id"],
        "target_argv": target_argv,
        "started_monotonic_ns": document.get("started_monotonic_ns"),
        "pre_exec_monotonic_ns": document.get("pre_exec_monotonic_ns"),
    }
    _fail(document == expected, f"{label} host/PID/target observation mismatch")
    _check_host_session(execution, document["namespaces"], label)
    _fail(execution["invocation"]["started_monotonic_ns"] <= document["started_monotonic_ns"] <= document["pre_exec_monotonic_ns"] <= execution["terminal"]["process_exit_monotonic_ns"], f"{label} pre-exec interval mismatch")
    _fail(execution["invocation"]["started_wall_ns"] <= Path(output_path).stat().st_mtime_ns <= execution["terminal"]["ended_wall_ns"], f"{label} observation freshness mismatch")
    return document


def _check_completed_before(executions: list[dict[str, Any]], observer: dict[str, Any], label: str) -> None:
    started = observer["invocation"]["started_monotonic_ns"]
    for execution in executions:
        _fail(execution["terminal"]["ended_monotonic_ns"] <= started, f"{label} completion ordering mismatch")


def _gpu_environment(backend: str) -> dict[str, str]:
    environment = {"PATH": "/usr/bin:/bin"}
    if backend == "nvidia":
        environment["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    return environment


def _platform_tool_queries(backend: str, tool_path: str, device_tool_path: str) -> dict[str, list[str]]:
    if backend == "amd":
        return {"gpu": [tool_path], "device": [device_tool_path, "static", "--json"]}
    return {
        "gpu": [tool_path, "--query-gpu=name,compute_cap", "--format=csv,noheader"],
        "device": [tool_path, "--query-gpu=name,uuid,pci.bus_id,driver_version,compute_cap", "--format=csv,noheader"],
    }


def _platform_probe_code(backend: str, gpu_output_path: str, device_output_path: str) -> str:
    return (
        "import json,os,socket\n"
        "from pathlib import Path\n"
        f"gpu_info=Path({gpu_output_path!r}).read_text()\n"
        f"device_info=Path({device_output_path!r}).read_text()\n"
        "print(json.dumps({'host':socket.gethostname(),'host_id':Path('/etc/machine-id').read_text().strip(),'process_id':os.getpid(),'gpu_info':gpu_info,'device_info':device_info},sort_keys=True,separators=(',',':')))\n"
    )


def _canonical_pci_bdf(value: str) -> str:
    domain, bus, device_function = value.split(":")
    device, function = device_function.split(".")
    return f"{int(domain, 16):04x}:{int(bus, 16):02x}:{int(device, 16):02x}.{int(function, 16):x}"


def _rdma_endpoint_observation_code(
    backend: str,
    gpu_output_path: str,
    device_output_path: str,
    command_execution_id: str,
    command_stdout_path: str,
    command_stderr_path: str,
    command_exit_code: int,
    device_uuid: str,
    interface: str,
    output_path: str,
    require_rdma: bool,
) -> str:
    return (
        "import hashlib,json,os,socket,sys,time\n"
        "from pathlib import Path\n"
        f"interface={interface!r}\n"
        f"required={require_rdma!r}\n"
        "started=time.monotonic_ns()\n"
        "interface_index=socket.if_nametoindex(interface) if required else None\n"
        "rdma_devices=[]\n"
        "verbs=Path('/sys/class/infiniband')/interface\n"
        "network=Path('/sys/class/net')/interface/'device'/'infiniband'\n"
        "if verbs.is_dir(): rdma_devices=[verbs.name]\n"
        "elif network.is_dir(): rdma_devices=sorted(path.name for path in network.iterdir())\n"
        "assert not required or rdma_devices\n"
        f"gpu_info=Path({gpu_output_path!r}).read_text()\n"
        f"device_info=Path({device_output_path!r}).read_text()\n"
        "device_probe={'host':socket.gethostname(),'host_id':Path('/etc/machine-id').read_text().strip(),'gpu_info':gpu_info,'device_info':device_info}\n"
        f"assert {device_uuid.removeprefix('AMD-')!r} in device_info\n"
        f"stdout=Path({command_stdout_path!r}).read_bytes()\n"
        f"stderr=Path({command_stderr_path!r}).read_bytes()\n"
        "sys.stdout.buffer.write(stdout)\n"
        "sys.stderr.buffer.write(stderr)\n"
        "observation={\n"
        " 'host':socket.gethostname(),\n"
        " 'host_id':Path('/etc/machine-id').read_text().strip(),\n"
        " 'process_id':os.getpid(),\n"
        f" 'device_uuid':{device_uuid!r},\n"
        " 'device_probe':device_probe,\n"
        " 'interface':interface,\n"
        " 'interface_index':interface_index,\n"
        " 'rdma_devices':rdma_devices,\n"
        " 'required_rdma':required,\n"
        " 'started_monotonic_ns':started,\n"
        " 'ended_monotonic_ns':time.monotonic_ns(),\n"
        " 'stdout_digest':'sha256:'+hashlib.sha256(stdout).hexdigest(),\n"
        " 'stderr_digest':'sha256:'+hashlib.sha256(stderr).hexdigest(),\n"
        f" 'exit_code':{command_exit_code},\n"
        f" 'command_execution_id':{command_execution_id!r},\n"
        " 'rdma_result':json.loads(stdout) if required else None,\n"
        "}\n"
        f"Path({output_path!r}).write_text(json.dumps(observation,sort_keys=True,separators=(',',':')))\n"
        f"raise SystemExit({command_exit_code})\n"
    )


def _platform_device_candidates(backend: str, probe: dict[str, Any]) -> list[tuple[dict[str, Any], str]]:
    candidates = []
    if backend == "amd":
        for record in json.loads(probe["device_info"])["gpu_data"]:
            asic = record["asic"]
            device = {
                "uuid": f"AMD-{asic['asic_serial']}",
                "pci_bdf": _canonical_pci_bdf(record["bus"]["bdf"]),
                "ordinal": record["gpu"],
                "architecture": asic["target_graphics_version"],
                "marketing_name": asic["market_name"],
            }
            candidates.append((device, record["driver"]["version"]))
    else:
        for ordinal, row in enumerate(csv.reader(io.StringIO(probe["device_info"]))):
            _fail(len(row) == 5, "invalid NVIDIA physical device query")
            marketing_name, uuid, pci_bdf, driver, compute_capability = [value.strip() for value in row]
            device = {
                "uuid": uuid,
                "pci_bdf": _canonical_pci_bdf(pci_bdf),
                "ordinal": ordinal,
                "architecture": f"sm_{compute_capability.replace('.', '')}",
                "marketing_name": marketing_name,
            }
            candidates.append((device, driver))
    _fail(bool(candidates), f"no physical {backend} GPU found")
    return candidates


def _gpu_smoke_code(backend: str, library_path: str, device: dict[str, Any]) -> str:
    ordinal = device["ordinal"]
    if backend == "amd":
        body = (
            "assert lib.hipInit(0)==0\n"
            "count=ctypes.c_int()\n"
            "assert lib.hipGetDeviceCount(ctypes.byref(count))==0 and count.value>0\n"
            f"assert lib.hipSetDevice({ordinal})==0\n"
            "bus=ctypes.create_string_buffer(64)\n"
            f"assert lib.hipDeviceGetPCIBusId(bus,64,{ordinal})==0\n"
            "ptr=ctypes.c_void_p()\n"
            "assert lib.hipMalloc(ctypes.byref(ptr),16)==0\n"
            "assert lib.hipMemset(ptr,165,16)==0\n"
            "host=(ctypes.c_ubyte*16)()\n"
            "assert lib.hipMemcpy(host,ptr,16,2)==0\n"
            "assert lib.hipFree(ptr)==0\n"
        )
    else:
        body = (
            "assert lib.cuInit(0)==0\n"
            "count=ctypes.c_int()\n"
            "assert lib.cuDeviceGetCount(ctypes.byref(count))==0 and count.value>0\n"
            "device=ctypes.c_int()\n"
            f"assert lib.cuDeviceGet(ctypes.byref(device),{ordinal})==0\n"
            "bus=ctypes.create_string_buffer(64)\n"
            f"assert lib.cuDeviceGetPCIBusId(bus,64,device)==0\n"
            "context=ctypes.c_void_p()\n"
            "assert lib.cuCtxCreate(ctypes.byref(context),0,device)==0\n"
            "ptr=ctypes.c_ulonglong()\n"
            "assert lib.cuMemAlloc(ctypes.byref(ptr),16)==0\n"
            "assert lib.cuMemsetD8(ptr,165,16)==0\n"
            "host=(ctypes.c_ubyte*16)()\n"
            "assert lib.cuMemcpyDtoH(host,ptr,16)==0\n"
            "assert lib.cuMemFree(ptr)==0\n"
            "assert lib.cuCtxDestroy(context)==0\n"
        )
    return (
        "import ctypes,hashlib,json\n"
        "from pathlib import Path\n"
        f"lib=ctypes.CDLL({library_path!r})\n"
        f"{body}"
        "payload=bytes(host)\n"
        "assert payload==b'\\xa5'*16\n"
        f"print(json.dumps({{'backend':{backend!r},'device_count':count.value,'smoke_digest':'sha256:'+hashlib.sha256(payload).hexdigest(),'library_path':{library_path!r},'library_digest':'sha256:'+hashlib.sha256(Path({library_path!r}).read_bytes()).hexdigest(),'pci_bdf':bus.value.decode()}},sort_keys=True,separators=(',',':')))\n"
    )


def _activity_process_id(value: Any, label: str) -> int:
    _fail(isinstance(value, int) and not isinstance(value, bool) and value > 0, f"{label} PID/TID missing")
    return value


def _activity_ordinal(value: Any, label: str, *, positive: bool = False) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        ordinal = value
    elif isinstance(value, str) and re.fullmatch(r"(?:0|[1-9][0-9]*)", value):
        ordinal = int(value)
    else:
        raise ParityError(f"invalid {label}")
    _fail(ordinal >= 0 and (not positive or ordinal > 0), f"invalid {label}")
    return ordinal


def _activity_correlation_id(record: dict[str, Any], label: str) -> int:
    correlation = record.get("correlation_id")
    _fail(isinstance(correlation, dict), f"invalid {label} correlation ID")
    return _activity_ordinal(correlation.get("internal"), f"{label} correlation ID", positive=True)


def _agent_handle(value: Any) -> Any:
    return value.get("handle") if isinstance(value, dict) else value


def _parse_rocprof_activity(document: dict[str, Any], device: dict[str, Any], host: str, host_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    tools = document.get("rocprofiler-sdk-tool")
    _fail(isinstance(tools, list) and len(tools) == 1, "rocprofiler document must contain one tool")
    tool = tools[0]
    metadata = tool["metadata"]
    node = metadata["node"]
    _fail(node["hostname"] == host and node["machine_id"] == host_id, "rocprofiler host identity mismatch")
    process_id = _activity_process_id(metadata.get("pid"), "rocprofiler workload")
    matching_agents = []
    gpu_agents = {}
    host_agents = {_agent_handle(candidate["id"]) for candidate in tool["agents"] if candidate.get("type") == 1}
    for agent in tool["agents"]:
        if agent.get("type") != 2:
            continue
        values = [agent["uuid"]["bytes"][f"value{index}"] for index in range(16)]
        uuid = f"AMD-0x{int.from_bytes(bytes(values), 'little'):x}"
        gpu_agents[_agent_handle(agent["id"])] = agent
        ordinal = agent.get("gpu_index", agent.get("logical_node_id"))
        _fail(isinstance(ordinal, int) and not isinstance(ordinal, bool) and ordinal >= 0, "rocprofiler GPU ordinal missing")
        if uuid.lower() == device["uuid"].lower():
            matching_agents.append(agent)
    _fail(len(matching_agents) == 1, "rocprofiler GPU identity mismatch")
    agent = matching_agents[0]
    _fail(agent["name"] == device["architecture"] and agent["product_name"] == device["marketing_name"], "rocprofiler GPU architecture mismatch")
    selected_handle = _agent_handle(agent["id"])
    operation_names = next((entry["operations"] for entry in tool["strings"]["buffer_records"] if entry["kind"] == "HIP_RUNTIME_API"), [])
    copy_operations = {"hipMemcpy", "hipMemset", "hipMemcpyAsync", "hipMemsetAsync"}
    api_records = list(tool["buffer_records"]["hip_api"])
    sort_correlations = {}
    api_correlations = {}
    for candidate in api_records:
        correlation = candidate.get("correlation_id")
        _fail(isinstance(correlation, dict), "invalid rocprofiler HIP API correlation ID")
        normalized = _activity_ordinal(correlation.get("internal"), "rocprofiler HIP API correlation ID")
        sort_correlations[id(candidate)] = normalized
        operation_index = candidate["operation"]
        if not isinstance(operation_index, int) or not 0 <= operation_index < len(operation_names):
            continue
        operation = operation_names[operation_index]
        if operation not in copy_operations:
            continue
        arguments = {argument.get("name"): argument.get("value") for argument in candidate.get("args", [])}
        copy_kind = "Device" if operation in {"hipMemset", "hipMemsetAsync"} else str(arguments.get("kind", ""))
        if copy_kind not in {"HostToHost", "hipMemcpyHostToHost", "0"}:
            _fail(normalized > 0, "invalid rocprofiler HIP API correlation ID")
            api_correlations[id(candidate)] = normalized
    activity_correlations = {
        id(activity): _activity_correlation_id(activity, f"rocprofiler {kind}")
        for kind in ("memory_copy", "kernel_dispatch")
        for activity in tool["buffer_records"].get(kind, [])
    }
    records = []
    thread_devices: dict[int, int] = {}
    api_correlation_claims = set()
    for record in sorted(api_records, key=lambda item: (item["start_timestamp"], sort_correlations[id(item)])):
        operation_index = record["operation"]
        _fail(isinstance(operation_index, int) and 0 <= operation_index < len(operation_names), "invalid rocprofiler HIP operation")
        operation = operation_names[operation_index]
        retval = record.get("retval")
        if isinstance(retval, dict) and set(retval) == {"uint64_t_retval"}:
            retval = retval["uint64_t_retval"]
        _fail(isinstance(retval, (int, str)) and not isinstance(retval, bool) and retval in {0, "0", "hipSuccess", "SUCCESS"}, f"rocprofiler HIP operation failed: {operation}")
        thread_id = _activity_process_id(record.get("thread_id"), "rocprofiler operation")
        arguments = {argument.get("name"): argument.get("value") for argument in record.get("args", [])}
        if operation == "hipSetDevice":
            device_ordinal = arguments.get("deviceId", arguments.get("device"))
            _fail(device_ordinal is not None, "rocprofiler hipSetDevice ordinal missing")
            ordinal = _activity_ordinal(device_ordinal, "rocprofiler hipSetDevice ordinal")
            thread_devices[thread_id] = ordinal
            continue
        if operation not in copy_operations:
            continue
        memset = operation in {"hipMemset", "hipMemsetAsync"}
        copy_kind = "Device" if memset else str(arguments.get("kind", ""))
        if copy_kind in {"HostToHost", "hipMemcpyHostToHost", "0"}:
            continue
        device_to_device = copy_kind in {"DeviceToDevice", "hipMemcpyDeviceToDevice", "3"}
        memcpy_directions = {"HostToDevice", "DeviceToHost", "DeviceToDevice", "hipMemcpyHostToDevice", "hipMemcpyDeviceToHost", "hipMemcpyDeviceToDevice", "1", "2", "3"}
        _fail(copy_kind == "Device" if memset else copy_kind in memcpy_directions, "rocprofiler copy lacks a GPU direction or explicit device association")
        _fail(thread_id in thread_devices, "rocprofiler copy device association missing")
        ordinal = thread_devices[thread_id]
        current_agents = [candidate for candidate in gpu_agents.values() if candidate.get("gpu_index", candidate.get("logical_node_id")) == ordinal]
        _fail(len(current_agents) == 1 and _agent_handle(current_agents[0]["id"]) == selected_handle, "rocprofiler copy device mismatch")
        if device_to_device:
            raw_ordinals = [
                next((arguments[key] for key in names if key in arguments), None)
                for names in (
                    ("srcDevice", "sourceDevice", "srcDeviceId", "sourceDeviceId", "src_device", "source_device"),
                    ("dstDevice", "destinationDevice", "dstDeviceId", "destinationDeviceId", "dst_device", "destination_device"),
                )
            ]
            _fail(all(raw_ordinal is None for raw_ordinal in raw_ordinals) or all(raw_ordinal is not None for raw_ordinal in raw_ordinals), "rocprofiler D2D endpoint ordinal missing")
            for raw_ordinal in raw_ordinals:
                if raw_ordinal is None:
                    continue
                copy_ordinal = _activity_ordinal(raw_ordinal, "rocprofiler D2D device ordinal")
                copy_agents = [candidate for candidate in gpu_agents.values() if candidate.get("gpu_index", candidate.get("logical_node_id")) == copy_ordinal]
                _fail(len(copy_agents) == 1 and _agent_handle(copy_agents[0]["id"]) == selected_handle, "rocprofiler D2D source/destination device mismatch")
        ended = record["end_timestamp"]
        correlation = api_correlations[id(record)]
        _fail(correlation not in api_correlation_claims, f"rocprofiler duplicate HIP API correlation: {operation}:{correlation}")
        api_correlation_claims.add(correlation)
        requires_completion = operation in {"hipMemcpyAsync", "hipMemsetAsync"} or operation == "hipMemcpy" and device_to_device
        if requires_completion:
            activities = [
                (kind, activity)
                for kind in ("memory_copy", "kernel_dispatch")
                for activity in tool["buffer_records"].get(kind, [])
                if activity_correlations[id(activity)] == correlation
            ]
            _fail(bool(activities), f"rocprofiler async activity completion missing for {operation}:{correlation}")
            _fail(len(activities) == 1, f"rocprofiler async activity completion ambiguous for {operation}:{correlation}")
            activity_kind, activity = activities[0]
            activity_thread = _activity_process_id(activity.get("thread_id"), "rocprofiler async activity")
            _fail(activity_thread == thread_id, f"rocprofiler async activity thread mismatch for {operation}:{correlation}")
            if activity_kind == "memory_copy":
                source = _agent_handle(activity.get("src_agent_id"))
                destination = _agent_handle(activity.get("dst_agent_id"))
                _fail(source is not None and destination is not None, f"rocprofiler async activity agent mismatch for {operation}:{correlation}")
                if copy_kind in {"HostToDevice", "hipMemcpyHostToDevice", "1"}:
                    agent_matches = destination == selected_handle and source in host_agents
                elif copy_kind in {"DeviceToHost", "hipMemcpyDeviceToHost", "2"}:
                    agent_matches = source == selected_handle and destination in host_agents
                elif copy_kind == "Device":
                    agent_matches = destination == selected_handle
                else:
                    agent_matches = source == selected_handle and destination == selected_handle
                _fail(agent_matches, f"rocprofiler async activity agent mismatch for {operation}:{correlation}")
            else:
                dispatch_info = activity.get("dispatch_info")
                _fail(isinstance(dispatch_info, dict) and dispatch_info.get("agent_id") == agent["id"], f"rocprofiler async activity agent mismatch for {operation}:{correlation}")
            for status_key in ("status", "retval"):
                if status_key not in activity:
                    continue
                status = activity[status_key]
                _fail(isinstance(status, (int, str)) and not isinstance(status, bool) and status in {0, "0", "hipSuccess", "SUCCESS", "COMPLETE", "completed"}, f"rocprofiler async activity failed for {operation}:{correlation}")
            started = activity.get("start_timestamp")
            activity_ended = activity.get("end_timestamp")
            _fail(
                isinstance(started, int) and not isinstance(started, bool)
                and isinstance(activity_ended, int) and not isinstance(activity_ended, bool)
                and record["start_timestamp"] <= started <= activity_ended,
                f"rocprofiler async activity incomplete for {operation}:{correlation}",
            )
            ended = activity_ended
        records.append({
            "kind": "copy",
            "operation": operation,
            "copy_kind": copy_kind,
            "process_id": process_id,
            "thread_id": thread_id,
            "correlation_id": correlation,
            "started_monotonic_ns": record["start_timestamp"],
            "ended_monotonic_ns": ended,
            "device_uuid": device["uuid"],
        })
    kernel_names = {symbol["kernel_id"]: symbol["kernel_name"] for symbol in tool.get("kernel_symbols", [])}
    for record in tool["buffer_records"].get("kernel_dispatch", []):
        kernel_id = record["dispatch_info"]["kernel_id"]
        _fail(record["dispatch_info"]["agent_id"] == agent["id"], "rocprofiler kernel agent mismatch")
        thread_id = _activity_process_id(record.get("thread_id"), "rocprofiler operation")
        records.append({
            "kind": "kernel",
            "operation": kernel_names.get(kernel_id, f"kernel:{kernel_id}"),
            "process_id": process_id,
            "thread_id": thread_id,
            "correlation_id": activity_correlations[id(record)],
            "started_monotonic_ns": record["start_timestamp"],
            "ended_monotonic_ns": record["end_timestamp"],
            "device_uuid": device["uuid"],
        })
    _fail(bool(records), "rocprofiler trace has no workload GPU operations")
    records.sort(key=lambda record: (record["started_monotonic_ns"], record["correlation_id"], record["kind"]))
    for record in records:
        _fail(metadata["init_time"] <= record["started_monotonic_ns"] <= record["ended_monotonic_ns"] <= metadata["fini_time"], "rocprofiler operation outside profiler interval")
    return metadata, records


def _parse_cupti_activity(document: dict[str, Any], device: dict[str, Any], host: str, host_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    _fail(document.get("format") == "cupti-activity-json-v1", "unsupported CUPTI activity document")
    metadata = document.get("metadata") or {}
    _fail(metadata.get("hostname") == host and metadata.get("machine_id") == host_id, "CUPTI host identity mismatch")
    process_id = _activity_process_id(metadata.get("pid"), "CUPTI workload")
    matching_devices = [candidate for candidate in document.get("devices", []) if candidate.get("uuid") == device["uuid"]]
    _fail(len(matching_devices) == 1, "CUPTI GPU identity mismatch")
    _fail(matching_devices[0].get("architecture") == device["architecture"] and matching_devices[0].get("marketing_name") == device["marketing_name"] and matching_devices[0].get("pci_bdf") == device["pci_bdf"], "CUPTI GPU architecture mismatch")
    records = []
    for raw in document.get("records", []):
        kind = raw.get("kind")
        _fail(kind in {"kernel", "copy"}, "unsupported CUPTI activity kind")
        thread_id = _activity_process_id(raw.get("thread_id"), "CUPTI operation")
        _fail(_activity_process_id(raw.get("process_id"), "CUPTI operation") == process_id, "CUPTI operation process mismatch")
        copy_kind = raw.get("copy_kind")
        if kind == "copy":
            if copy_kind in {"HostToHost", "H2H"}:
                continue
            _fail(copy_kind in {"HostToDevice", "DeviceToHost", "DeviceToDevice", "H2D", "D2H", "D2D"}, "CUPTI copy lacks a GPU direction")
            source = raw.get("source_device_uuid")
            destination = raw.get("destination_device_uuid")
            if copy_kind in {"HostToDevice", "H2D"}:
                _fail(destination == device["uuid"], "CUPTI copy device mismatch")
            elif copy_kind in {"DeviceToHost", "D2H"}:
                _fail(source == device["uuid"], "CUPTI copy device mismatch")
            else:
                _fail(source == device["uuid"] and destination == device["uuid"], "CUPTI D2D source/destination device mismatch")
        else:
            _fail(raw.get("device_uuid") == device["uuid"], "CUPTI kernel device mismatch")
        record = {
            "kind": kind,
            "operation": raw.get("operation"),
            "process_id": process_id,
            "thread_id": thread_id,
            "correlation_id": raw.get("correlation_id"),
            "started_monotonic_ns": raw.get("start_timestamp"),
            "ended_monotonic_ns": raw.get("end_timestamp"),
            "device_uuid": device["uuid"],
        }
        if kind == "copy":
            record["copy_kind"] = copy_kind
        _fail(isinstance(record["operation"], str) and bool(record["operation"]) and isinstance(record["correlation_id"], int) and not isinstance(record["correlation_id"], bool), "invalid CUPTI operation identity")
        records.append(record)
    _fail(bool(records), "CUPTI trace has no workload GPU operations")
    records.sort(key=lambda record: (record["started_monotonic_ns"], record["correlation_id"], record["kind"]))
    for record in records:
        _fail(metadata["init_time"] <= record["started_monotonic_ns"] <= record["ended_monotonic_ns"] <= metadata["fini_time"], "CUPTI operation outside profiler interval")
    return metadata, records


def _workload_process_observation_code(execution_id: str, process_id: int, runner_process_id: int, result_digest: str, terminal_path: str) -> str:
    return (
        "import json,os,socket,time\n"
        "from pathlib import Path\n"
        f"execution_id={execution_id!r}\n"
        f"target_pid={process_id}\n"
        f"runner_pid={runner_process_id}\n"
        f"result_digest={result_digest!r}\n"
        f"terminal_path={terminal_path!r}\n"
        "def ppid(pid):\n"
        "    for line in Path(f'/proc/{pid}/status').read_text().splitlines():\n"
        "        if line.startswith('PPid:'):\n"
        "            return int(line.split()[1])\n"
        "    raise RuntimeError('missing parent process identity')\n"
        "stat=Path(f'/proc/{target_pid}/stat').read_text()\n"
        "fields=stat[stat.rfind(') ')+2:].split()\n"
        "start_ticks=int(fields[19])\n"
        "observed=time.monotonic_ns()\n"
        "uptime=float(Path('/proc/uptime').read_text().split()[0])\n"
        "started=time.monotonic_ns()-round(uptime*1_000_000_000)+round(start_ticks*1_000_000_000/os.sysconf('SC_CLK_TCK'))\n"
        "argv=[os.fsdecode(value) for value in Path(f'/proc/{target_pid}/cmdline').read_bytes().split(b'\\0') if value]\n"
        "ancestors=[]\n"
        "if target_pid!=runner_pid:\n"
        "    current=ppid(target_pid)\n"
        "    for _ in range(64):\n"
        "        if current<=1:\n"
        "            break\n"
        "        ancestors.append(current)\n"
        "        if current==runner_pid:\n"
        "            break\n"
        "        current=ppid(current)\n"
        "parent_process_id=ancestors[0] if ancestors else ppid(target_pid)\n"
        "for _ in range(360000):\n"
        "    try:\n"
        "        stat=Path(f'/proc/{target_pid}/stat').read_text()\n"
        "        fields=stat[stat.rfind(') ')+2:].split()\n"
        "        if int(fields[19])!=start_ticks:\n"
        "            raise RuntimeError('stale workload PID')\n"
        "        if fields[0]=='Z':\n"
        "            exit_observed=time.monotonic_ns()\n"
        "            break\n"
        "    except (FileNotFoundError,ProcessLookupError):\n"
        "        exit_observed=time.monotonic_ns()\n"
        "        break\n"
        "    time.sleep(0.01)\n"
        "else:\n"
        "    raise RuntimeError('workload process did not exit')\n"
        "for _ in range(360000):\n"
        "    try:\n"
        "        terminal=json.loads(Path(terminal_path).read_text())\n"
        "        break\n"
        "    except (FileNotFoundError,ProcessLookupError):\n"
        "        time.sleep(0.01)\n"
        "else:\n"
        "    raise RuntimeError('missing worker terminal evidence')\n"
        "ended=terminal['process_exit_monotonic_ns']\n"
        "started=max(started,terminal['started_monotonic_ns'])\n"
        "process={'execution_id':execution_id,'process_id':target_pid,'parent_process_id':parent_process_id,'ancestor_process_ids':ancestors,'argv':argv,'host':socket.gethostname(),'host_id':Path('/etc/machine-id').read_text().strip(),'observation_kind':'runner-descendant','process_start_ticks':start_ticks,'observed_monotonic_ns':observed,'exit_observed_monotonic_ns':exit_observed,'started_monotonic_ns':started,'ended_monotonic_ns':ended,'result_digest':result_digest}\n"
        "print(json.dumps(process,sort_keys=True,separators=(',',':')))\n"
    )


def _direct_workload_process_observation_code(execution_id: str, workload_argv: list[str], actual_workload_argv: list[str], workload_exec_observation_path: str, trace_path: str, result_digest: str, terminal_path: str, profiler_format: str = "rocprofiler-sdk-json-v1") -> str:
    if profiler_format == "rocprofiler-sdk-json-v1":
        metadata_code = "metadata=document['rocprofiler-sdk-tool'][0]['metadata']"
    elif profiler_format == "cupti-activity-json-v1":
        metadata_code = "metadata=document['metadata']"
    else:
        raise ValueError(f"unsupported direct profiler format: {profiler_format}")
    return (
        "import json,os,socket,time\n"
        "from pathlib import Path\n"
        f"execution_id={execution_id!r}\n"
        f"expected_logical_argv={workload_argv!r}\n"
        f"expected_argv={actual_workload_argv!r}\n"
        f"workload_exec_observation_path={workload_exec_observation_path!r}\n"
        f"trace_path={trace_path!r}\n"
        f"result_digest={result_digest!r}\n"
        f"terminal_path={terminal_path!r}\n"
        "target_pid=None\n"
        "for _ in range(360000):\n"
        "    try:\n"
        "        exec_record=json.loads(Path(workload_exec_observation_path).read_text())\n"
        "    except (FileNotFoundError,json.JSONDecodeError):\n"
        "        exec_record=None\n"
        "    if exec_record is not None:\n"
        "        if exec_record.get('schema')!='deepstream-rocm-workload-exec-observation-v1' or exec_record.get('logical_argv')!=expected_logical_argv or exec_record.get('actual_argv')!=expected_argv:\n"
        "            raise RuntimeError('authenticated workload exec argv mismatch')\n"
        "        target_pid=exec_record['pid']\n"
        "        start_ticks=exec_record['process_start_ticks']\n"
        "        candidate=Path(f'/proc/{target_pid}')\n"
        "        try:\n"
        "            argv=[os.fsdecode(value) for value in (candidate/'cmdline').read_bytes().split(b'\\0') if value]\n"
        "            if argv != expected_argv:\n"
        "                raise RuntimeError('live workload actual argv mismatch')\n"
        "            status=(candidate/'status').read_text()\n"
        "            stat=(candidate/'stat').read_text()\n"
        "            fields=stat[stat.rfind(') ')+2:].split()\n"
        "            if int(fields[19])!=start_ticks:\n"
        "                raise RuntimeError('stale authenticated workload PID')\n"
        "            exe=(candidate/'exe').stat()\n"
        "            observed_image=exec_record['process_image']['observed']\n"
        "            if (exe.st_dev,exe.st_ino)!=(observed_image['device'],observed_image['inode']):\n"
        "                raise RuntimeError('live workload sealed image mismatch')\n"
        "            break\n"
        "        except (FileNotFoundError,ProcessLookupError):\n"
        "            target_pid=None\n"
        "    if Path(terminal_path).exists():\n"
        "        raise RuntimeError('workload exited before live process observation')\n"
        "    time.sleep(0.01)\n"
        "else:\n"
        "    raise RuntimeError('workload process observation timed out')\n"
        "parent_process_id=int(next(line.split()[1] for line in status.splitlines() if line.startswith('PPid:')))\n"
        "observed=time.monotonic_ns()\n"
        "ancestors=[]\n"
        "seen={target_pid}\n"
        "current=parent_process_id\n"
        "for _ in range(64):\n"
        "    if current<=1:\n"
        "        break\n"
        "    if current in seen:\n"
        "        raise RuntimeError('cyclic live workload ancestry')\n"
        "    ancestors.append(current)\n"
        "    seen.add(current)\n"
        "    current=int(next(line.split()[1] for line in Path(f'/proc/{current}/status').read_text().splitlines() if line.startswith('PPid:')))\n"
        "else:\n"
        "    raise RuntimeError('live workload ancestry is too deep')\n"
        "uptime=float(Path('/proc/uptime').read_text().split()[0])\n"
        "started=time.monotonic_ns()-round(uptime*1_000_000_000)+round(start_ticks*1_000_000_000/os.sysconf('SC_CLK_TCK'))\n"
        "for _ in range(360000):\n"
        "    try:\n"
        "        current=Path(f'/proc/{target_pid}/stat').read_text()\n"
        "        current_fields=current[current.rfind(') ')+2:].split()\n"
        "        if int(current_fields[19])!=start_ticks:\n"
        "            raise RuntimeError('stale live workload PID')\n"
        "        if current_fields[0]=='Z':\n"
        "            exit_observed=time.monotonic_ns()\n"
        "            break\n"
        "    except (FileNotFoundError,ProcessLookupError):\n"
        "        exit_observed=time.monotonic_ns()\n"
        "        break\n"
        "    time.sleep(0.005)\n"
        "else:\n"
        "    raise RuntimeError('workload process did not exit')\n"
        "for _ in range(360000):\n"
        "    try:\n"
        "        document=json.loads(Path(trace_path).read_text())\n"
        f"        {metadata_code}\n"
        "        break\n"
        "    except (FileNotFoundError,KeyError,ValueError,json.JSONDecodeError):\n"
        "        time.sleep(0.01)\n"
        "else:\n"
        "    raise RuntimeError('missing profiler output for process observation')\n"
        "if int(metadata['pid']) != target_pid:\n"
        "    raise RuntimeError('live workload and profiler PID mismatch')\n"
        "process={'execution_id':execution_id,'process_id':target_pid,'parent_process_id':parent_process_id,'ancestor_process_ids':ancestors,'process_start_ticks':start_ticks,'observed_monotonic_ns':observed,'argv':argv,'host':socket.gethostname(),'host_id':Path('/etc/machine-id').read_text().strip(),'observation_kind':'direct-profiler-child','started_monotonic_ns':started,'exit_observed_monotonic_ns':exit_observed,'ended_monotonic_ns':metadata['fini_time'],'result_digest':result_digest}\n"
        "print(json.dumps(process,sort_keys=True,separators=(',',':')))\n"
    )


def _oci_workload_process_observation_code(execution_id: str, inspection_path: str, inspection_digest: str, result_digest: str, terminal_path: str, ready_path: str) -> str:
    return (
        "import hashlib,json,os,socket,time\n"
        "from pathlib import Path\n"
        f"execution_id={execution_id!r}\n"
        f"inspection_path={inspection_path!r}\n"
        f"inspection_digest={inspection_digest!r}\n"
        f"result_digest={result_digest!r}\n"
        f"terminal_path={terminal_path!r}\n"
        f"ready_path={ready_path!r}\n"
        "inspection_bytes=Path(inspection_path).read_bytes()\n"
        "if 'sha256:'+hashlib.sha256(inspection_bytes).hexdigest()!=inspection_digest:\n"
        "    raise RuntimeError('container inspection digest mismatch')\n"
        "inspection_record=json.loads(inspection_bytes)\n"
        "if inspection_record.get('record_type')!='oci_container_inspection' or inspection_record.get('execution_id')!=execution_id:\n"
        "    raise RuntimeError('container inspection execution mismatch')\n"
        "inspection=inspection_record['inspection']\n"
        "container_id=inspection_record['container_id']\n"
        "if not container_id or inspection.get('Id')!=container_id:\n"
        "    raise RuntimeError('container identity mismatch')\n"
        "target_pid=inspection['State']['Pid']\n"
        "if not isinstance(target_pid,int) or isinstance(target_pid,bool) or target_pid<=0:\n"
        "    raise RuntimeError('container process is not running')\n"
        "def fields(pid):\n"
        "    stat=Path(f'/proc/{pid}/stat').read_text()\n"
        "    return stat[stat.rfind(') ')+2:].split()\n"
        "def ticks(pid):\n"
        "    return int(fields(pid)[19])\n"
        "def ppid(pid):\n"
        "    for line in Path(f'/proc/{pid}/status').read_text().splitlines():\n"
        "        if line.startswith('PPid:'):\n"
        "            return int(line.split()[1])\n"
        "    raise RuntimeError('missing parent process identity')\n"
        "observed=time.monotonic_ns()\n"
        "initial_ticks=ticks(target_pid)\n"
        "stat=Path(f'/proc/{target_pid}/stat').read_text()\n"
        "stat_fields=stat[stat.rfind(') ')+2:].split()\n"
        "start_ticks=int(stat_fields[19])\n"
        "uptime=float(Path('/proc/uptime').read_text().split()[0])\n"
        "started=time.monotonic_ns()-round(uptime*1_000_000_000)+round(start_ticks*1_000_000_000/os.sysconf('SC_CLK_TCK'))\n"
        "argv=[os.fsdecode(value) for value in Path(f'/proc/{target_pid}/cmdline').read_bytes().split(b'\\0') if value]\n"
        "if not argv:\n"
        "    raise RuntimeError('container argv is unavailable')\n"
        "parent_process_id=ppid(target_pid)\n"
        "ancestors=[]\n"
        "seen={target_pid}\n"
        "current=parent_process_id\n"
        "for _ in range(64):\n"
        "    if current<=1:\n"
        "        break\n"
        "    if current in seen:\n"
        "        raise RuntimeError('cyclic container ancestry')\n"
        "    ancestors.append(current)\n"
        "    seen.add(current)\n"
        "    current=ppid(current)\n"
        "else:\n"
        "    raise RuntimeError('container ancestry is too deep')\n"
        "if ticks(target_pid)!=initial_ticks:\n"
        "    raise RuntimeError('stale workload PID')\n"
        "Path(ready_path).write_text('ready\\n')\n"
        "for _ in range(360000):\n"
        "    try:\n"
        "        current_fields=fields(target_pid)\n"
        "        if int(current_fields[19])!=initial_ticks:\n"
        "            raise RuntimeError('stale workload PID')\n"
        "        if current_fields[0]=='Z':\n"
        "            exit_observed=time.monotonic_ns()\n"
        "            break\n"
        "    except (FileNotFoundError,ProcessLookupError):\n"
        "        exit_observed=time.monotonic_ns()\n"
        "        break\n"
        "    time.sleep(0.005)\n"
        "else:\n"
        "    raise RuntimeError('workload process did not exit')\n"
        "for _ in range(360000):\n"
        "    try:\n"
        "        terminal=json.loads(Path(terminal_path).read_text())\n"
        "        break\n"
        "    except (FileNotFoundError,json.JSONDecodeError):\n"
        "        time.sleep(0.01)\n"
        "else:\n"
        "    raise RuntimeError('missing worker terminal evidence')\n"
        "if terminal.get('execution_id')!=execution_id or terminal.get('process_exit_monotonic_ns') is None:\n"
        "    raise RuntimeError('worker terminal identity mismatch')\n"
        "started=max(started,terminal['started_monotonic_ns'])\n"
        "ended=min(exit_observed,terminal['process_exit_monotonic_ns'])\n"
        "process={'execution_id':execution_id,'container_id':container_id,'process_id':target_pid,'process_start_ticks':initial_ticks,'parent_process_id':parent_process_id,'ancestor_process_ids':ancestors,'argv':argv,'host':socket.gethostname(),'host_id':Path('/etc/machine-id').read_text().strip(),'observation_kind':'oci-container','observed_monotonic_ns':observed,'started_monotonic_ns':started,'exit_observed_monotonic_ns':exit_observed,'ended_monotonic_ns':ended,'result_digest':result_digest}\n"
        "print(json.dumps(process,sort_keys=True,separators=(',',':')))\n"
    )


def _check_workload_process_observation(run: dict[str, Any], activity: dict[str, Any], execution: dict[str, Any], process: dict[str, Any]) -> None:
    run_id = run["run_id"]
    record = activity.get("workload_process_observation_execution")
    _fail(isinstance(record, dict), f"missing workload process observation execution for {run_id}")
    observation_execution = _check_execution(
        {"execution": record}, run["execution"]["execution_id"], acceptance_run_id=run["acceptance_run_id"], check_command=False,
    )
    result_digest = activity["result_digest"]
    expected_code = _workload_process_observation_code(run["execution"]["execution_id"], process["process_id"], execution["terminal"]["process_id"], result_digest, run["execution"]["terminal_path"])
    invocation = observation_execution["invocation"]
    terminal = observation_execution["terminal"]
    _fail(invocation["argv"] == ["/usr/bin/python3", "-I", "-S", "-B", "-c", expected_code], f"workload process observation argv mismatch for {run_id}")
    _fail(invocation["environment"] == _runtime_probe_environment(), f"workload process observation environment mismatch for {run_id}")
    _fail(invocation.get("source_commit") == execution["invocation"].get("source_commit") and invocation.get("source_tree_digest") == execution["invocation"].get("source_tree_digest"), f"workload process observation source identity mismatch for {run_id}")
    observation = activity["workload_process_observation"]
    _fail(Path(terminal["stdout_path"]) == Path(observation["path"]) and terminal["stdout_digest"] == observation["digest"], f"workload process observation output binding mismatch for {run_id}")
    _fail(invocation["started_wall_ns"] <= Path(observation["path"]).stat().st_mtime_ns <= terminal["ended_wall_ns"], f"workload process observation output freshness mismatch for {run_id}")
    _fail(execution["invocation"]["started_monotonic_ns"] <= invocation["started_monotonic_ns"] <= execution["terminal"]["process_exit_monotonic_ns"], f"workload process observation execution interval mismatch for {run_id}")
    observed = process.get("observed_monotonic_ns")
    exit_observed = process.get("exit_observed_monotonic_ns")
    _fail(isinstance(process.get("process_start_ticks"), int) and not isinstance(process["process_start_ticks"], bool) and process["process_start_ticks"] > 0, f"workload process start-tick evidence mismatch for {run_id}")
    _fail(isinstance(observed, int) and not isinstance(observed, bool) and invocation["started_monotonic_ns"] <= observed, f"workload process observation predates its execution for {run_id}")
    _fail(isinstance(exit_observed, int) and not isinstance(exit_observed, bool) and observed < exit_observed <= terminal["ended_monotonic_ns"], f"workload process observed live lifetime mismatch for {run_id}")


def _check_direct_workload_process_observation(run: dict[str, Any], activity: dict[str, Any], execution: dict[str, Any], process: dict[str, Any]) -> None:
    run_id = run["run_id"]
    record = activity.get("workload_process_observation_execution")
    _fail(isinstance(record, dict), f"missing workload process observation execution for {run_id}")
    observation_execution = _check_execution(
        {"execution": record}, run["execution"]["execution_id"], acceptance_run_id=run["acceptance_run_id"], check_command=False,
    )
    workload_image = execution["invocation"].get("workload_execution_image")
    _fail(isinstance(workload_image, dict), f"missing sealed workload execution image for {run_id}")
    expected_code = _direct_workload_process_observation_code(
        run["execution"]["execution_id"], activity["workload_argv"], workload_image["actual_argv"],
        execution["invocation"]["workload_exec_observation_path"], activity["path"], activity["result_digest"], run["execution"]["terminal_path"],
        activity["profiler"]["format"],
    )
    invocation = observation_execution["invocation"]
    terminal = observation_execution["terminal"]
    _fail(invocation["argv"] == ["/usr/bin/python3", "-I", "-S", "-B", "-c", expected_code], f"direct workload process observation argv mismatch for {run_id}")
    _fail(invocation["environment"] == _runtime_probe_environment(), f"direct workload process observation environment mismatch for {run_id}")
    _fail(invocation.get("source_commit") == execution["invocation"].get("source_commit") and invocation.get("source_tree_digest") == execution["invocation"].get("source_tree_digest"), f"direct workload process observation source identity mismatch for {run_id}")
    observation = activity["workload_process_observation"]
    _fail(Path(terminal["stdout_path"]) == Path(observation["path"]) and terminal["stdout_digest"] == observation["digest"], f"direct workload process observation output binding mismatch for {run_id}")
    _fail(invocation["started_wall_ns"] <= Path(observation["path"]).stat().st_mtime_ns <= terminal["ended_wall_ns"], f"direct workload process observation output freshness mismatch for {run_id}")
    _fail(execution["invocation"]["started_monotonic_ns"] <= invocation["started_monotonic_ns"] <= execution["terminal"]["process_exit_monotonic_ns"], f"direct workload process observation execution interval mismatch for {run_id}")
    observed = process.get("observed_monotonic_ns")
    exit_observed = process.get("exit_observed_monotonic_ns")
    _fail(isinstance(observed, int) and not isinstance(observed, bool) and observed >= invocation["started_monotonic_ns"], f"direct workload process observation predates its execution for {run_id}")
    _fail(isinstance(exit_observed, int) and not isinstance(exit_observed, bool) and observed < exit_observed <= terminal["ended_monotonic_ns"], f"direct workload process observed live lifetime mismatch for {run_id}")
    _fail(observed <= execution["terminal"]["process_exit_monotonic_ns"], f"direct workload process observation was fabricated after profiler exit for {run_id}")
    _fail(isinstance(process.get("process_start_ticks"), int) and not isinstance(process["process_start_ticks"], bool) and process["process_start_ticks"] > 0, f"direct workload process start-tick evidence mismatch for {run_id}")


def _check_oci_workload_process_observation(run: dict[str, Any], activity: dict[str, Any], execution: dict[str, Any], process: dict[str, Any], metadata: dict[str, Any]) -> None:
    run_id = run["run_id"]
    runtime = run["oci_runtime"]
    inspection_record = _json_evidence(runtime["container_inspection_path"], runtime["container_inspection_digest"], f"OCI workload inspection for {run_id}")
    inspection = inspection_record["inspection"]
    expected_process_id = _activity_process_id(metadata.get("pid"), "workload")
    inspected_process_id = _activity_process_id(inspection["State"]["Pid"], "OCI inspection")
    _fail(inspected_process_id == expected_process_id, f"OCI workload container process mismatch for {run_id}")
    _fail(inspection_record.get("record_type") == "oci_container_inspection" and inspection_record.get("execution_id") == run["execution"]["execution_id"], f"OCI workload inspection execution mismatch for {run_id}")
    _fail(inspection_record.get("acceptance_run_id") == run["acceptance_run_id"], f"OCI workload inspection acceptance mismatch for {run_id}")
    container_id = inspection_record.get("container_id")
    _fail(isinstance(container_id, str) and bool(container_id) and inspection.get("Id") == container_id == runtime.get("container_id"), f"OCI workload container identity mismatch for {run_id}")
    _fail(process.get("container_id") == container_id and process.get("process_id") == expected_process_id == inspection["State"]["Pid"], f"OCI workload process identity mismatch for {run_id}")
    _fail(process.get("observation_kind") == "oci-container", f"OCI workload observation kind mismatch for {run_id}")
    namespace_evidence = inspection_record.get("namespace_evidence") or {}
    _fail(runtime.get("namespace_evidence") == namespace_evidence, f"OCI workload inspection namespace mismatch for {run_id}")
    _fail(isinstance(process.get("process_start_ticks"), int) and not isinstance(process["process_start_ticks"], bool) and process["process_start_ticks"] > 0 and process["process_start_ticks"] == namespace_evidence.get("process_start_ticks"), f"OCI workload stale process identity for {run_id}")
    _fail(process.get("argv") == namespace_evidence.get("process_argv"), f"OCI workload inspection argv mismatch for {run_id}")
    ancestors = process.get("ancestor_process_ids")
    _fail(isinstance(ancestors, list) and bool(ancestors) and ancestors[0] == process.get("parent_process_id") and process["process_id"] not in ancestors and all(isinstance(pid, int) and not isinstance(pid, bool) and pid > 0 for pid in ancestors) and len(set(ancestors)) == len(ancestors), f"OCI workload process ancestry mismatch for {run_id}")
    observed = process.get("observed_monotonic_ns")
    exit_observed = process.get("exit_observed_monotonic_ns")
    _fail(isinstance(observed, int) and not isinstance(observed, bool) and observed >= 0 and observed <= metadata["init_time"], f"OCI workload observation starts after profiling for {run_id}")
    _fail(isinstance(exit_observed, int) and not isinstance(exit_observed, bool) and exit_observed >= metadata["fini_time"], f"OCI workload process exit observation mismatch for {run_id}")
    record = activity.get("workload_process_observation_execution")
    _fail(isinstance(record, dict), f"missing workload process observation execution for {run_id}")
    observation_execution = _check_execution(
        {"execution": record}, run["execution"]["execution_id"], acceptance_run_id=run["acceptance_run_id"], check_command=False,
    )
    inspection_execution_record = runtime.get("container_inspect_execution")
    _fail(isinstance(inspection_execution_record, dict), f"missing OCI workload inspection execution for {run_id}")
    inspection_execution = _check_execution(
        {"execution": inspection_execution_record}, run["execution"]["execution_id"], acceptance_run_id=run["acceptance_run_id"], check_command=False,
    )
    _fail(json.loads(Path(inspection_execution["terminal"]["stdout_path"]).read_text()) == [inspection], f"OCI workload inspection output mismatch for {run_id}")
    observation = activity["workload_process_observation"]
    ready_path = observation["path"] + ".ready"
    expected_code = _oci_workload_process_observation_code(
        run["execution"]["execution_id"], runtime["container_inspection_path"], runtime["container_inspection_digest"], activity["result_digest"], run["execution"]["terminal_path"], ready_path,
    )
    invocation = observation_execution["invocation"]
    terminal = observation_execution["terminal"]
    _fail(invocation["execution_backend"] == "host", f"OCI workload observation must execute on the host for {run_id}")
    _fail(invocation["argv"] == ["/usr/bin/python3", "-I", "-S", "-B", "-c", expected_code], f"OCI workload observation argv mismatch for {run_id}")
    _fail(invocation["environment"] == _runtime_probe_environment(), f"OCI workload observation environment mismatch for {run_id}")
    _fail(invocation.get("source_commit") == execution["invocation"].get("source_commit") and invocation.get("source_tree_digest") == execution["invocation"].get("source_tree_digest"), f"OCI workload observation source identity mismatch for {run_id}")
    _fail(Path(ready_path).read_bytes() == b"ready\n", f"OCI workload observation readiness mismatch for {run_id}")
    _fail(invocation["started_wall_ns"] <= Path(ready_path).stat().st_mtime_ns <= terminal["ended_wall_ns"], f"OCI workload observation readiness freshness mismatch for {run_id}")
    _fail(Path(terminal["stdout_path"]) == Path(observation["path"]) and terminal["stdout_digest"] == observation["digest"], f"OCI workload observation output binding mismatch for {run_id}")
    _fail(invocation["started_wall_ns"] <= Path(observation["path"]).stat().st_mtime_ns <= terminal["ended_wall_ns"], f"OCI workload observation output freshness mismatch for {run_id}")
    _fail(inspection_execution["terminal"]["ended_monotonic_ns"] <= invocation["started_monotonic_ns"] <= execution["terminal"]["process_exit_monotonic_ns"], f"OCI workload observation execution interval mismatch for {run_id}")
    _fail(execution["terminal"]["ended_monotonic_ns"] <= terminal["ended_monotonic_ns"], f"OCI workload observation terminal ordering mismatch for {run_id}")
    _fail(invocation["started_monotonic_ns"] <= observed, f"OCI workload observation predates its execution for {run_id}")
    _fail(process["ended_monotonic_ns"] <= exit_observed <= terminal["ended_monotonic_ns"], f"OCI workload process exit freshness mismatch for {run_id}")


def _uses_direct_workload_profiler(run: dict[str, Any]) -> bool:
    activity = run.get("workload_gpu_activity") or {}
    profiler_execution = activity.get("profiler_execution") or {}
    return profiler_execution.get("execution_id") == (run.get("execution") or {}).get("execution_id")


def _check_attach_ancestry(process: dict[str, Any], workload_pid: int, run_id: str) -> None:
    ancestors = process.get("ancestor_process_ids")
    _fail(process.get("observation_kind") == "runner-descendant" and isinstance(ancestors, list), f"workload process ancestry missing for {run_id}")
    if process["process_id"] == workload_pid:
        _fail(not ancestors, f"workload process ancestry mismatch for {run_id}")
        return
    _fail(bool(ancestors) and ancestors[-1] == workload_pid and ancestors[0] == process.get("parent_process_id") and all(isinstance(pid, int) and not isinstance(pid, bool) and pid > 0 for pid in ancestors), f"workload process ancestry mismatch for {run_id}")


def _check_workload_process(
    run: dict[str, Any],
    activity: dict[str, Any],
    execution: dict[str, Any],
    profiler_execution: dict[str, Any],
    metadata: dict[str, Any],
    platform: dict[str, Any],
) -> None:
    run_id = run["run_id"]
    direct = _uses_direct_workload_profiler(run)
    process = activity["workload_process"]
    _fail(_json_evidence(Path(activity["workload_process_observation"]["path"]), activity["workload_process_observation"]["digest"], f"workload process observation for {run_id}") == process, f"workload process observation content mismatch for {run_id}")
    expected_process_id = _activity_process_id(metadata.get("pid"), "workload")
    _fail(activity["execution_id"] == run["execution"]["execution_id"] and activity["process_id"] == expected_process_id, f"workload GPU process mismatch for {run_id}")
    _fail(process.get("execution_id") == run["execution"]["execution_id"] and process.get("process_id") == expected_process_id, f"workload process observation mismatch for {run_id}")
    _fail(process.get("host") == platform["host"] and process.get("host_id") == platform["host_id"], f"workload process host mismatch for {run_id}")
    workload_argv = activity["workload_argv"]
    _fail(isinstance(workload_argv, list) and bool(workload_argv) and all(isinstance(argument, str) and argument for argument in workload_argv), f"workload argv missing for {run_id}")
    _fail(run["command"] == shlex.join(workload_argv), f"workload command/profiler target mismatch for {run_id}")
    actual_workload_argv = workload_argv
    if direct:
        workload_image = profiler_execution["invocation"].get("workload_execution_image")
        _fail(isinstance(workload_image, dict), f"missing sealed workload execution image for {run_id}")
        actual_workload_argv = workload_image.get("actual_argv")
    _fail(process.get("argv") == actual_workload_argv, f"workload actual process argv mismatch for {run_id}")
    _fail(process.get("result_digest") == activity["result_digest"] == _digest(run["result_digests"]), f"workload GPU result binding mismatch for {run_id}")
    argv = profiler_execution["invocation"]["argv"]
    execution_backend = execution["invocation"]["execution_backend"]
    if direct:
        _fail(execution_backend == "host", f"OCI workload profiler must attach from the host for {run_id}")
        _fail("--" in argv, f"direct workload profiler must wrap its target for {run_id}")
        target = argv[argv.index("--") + 1:]
        _fail(target == workload_argv, f"workload GPU profiler target mismatch for {run_id}")
        _fail(expected_process_id != profiler_execution["terminal"]["process_id"], f"direct profiler target/tracer PID confusion for {run_id}")
        supervision = profiler_execution["terminal"].get("execution_supervision_observation")
        _fail(isinstance(supervision, dict), f"missing direct profiler workload identity for {run_id}")
        profiler_workload_pid = supervision.get("workload_pid")
        _fail(isinstance(profiler_workload_pid, int) and not isinstance(profiler_workload_pid, bool) and profiler_workload_pid > 0 and profiler_workload_pid != profiler_execution["terminal"]["process_id"], f"direct profiler workload/tracer identity mismatch for {run_id}")
        _check_direct_workload_process_observation(run, activity, execution, process)
        exec_observation = profiler_execution["terminal"].get("workload_exec_observation")
        _fail(isinstance(exec_observation, dict), f"missing sealed workload exec observation for {run_id}")
        _fail(process.get("observation_kind") == "direct-profiler-child" and process.get("process_id") == exec_observation.get("pid") == profiler_workload_pid == expected_process_id, f"workload sealed-exec identity mismatch for {run_id}")
        _fail(process.get("process_start_ticks") == exec_observation.get("process_start_ticks") == supervision.get("workload_process_start_ticks"), f"workload sealed-exec start-tick mismatch for {run_id}")
        parent_process_id = process.get("parent_process_id")
        _fail(isinstance(parent_process_id, int) and not isinstance(parent_process_id, bool) and parent_process_id > 0, f"workload direct-child ancestry missing for {run_id}")
        ancestors = process.get("ancestor_process_ids")
        _fail(isinstance(ancestors, list) and all(isinstance(pid, int) and not isinstance(pid, bool) and pid > 0 for pid in ancestors), f"workload direct-child ancestry mismatch for {run_id}")
        if ancestors:
            _fail(ancestors[0] == parent_process_id, f"workload direct-child ancestry mismatch for {run_id}")
        else:
            _fail(parent_process_id == 1, f"workload direct-child ancestry mismatch for {run_id}")
        if activity["profiler"]["format"] == "cupti-activity-json-v1":
            root_profiler_pid = supervision.get("root_profiler_pid")
            _fail(isinstance(root_profiler_pid, int) and not isinstance(root_profiler_pid, bool) and root_profiler_pid > 0 and (parent_process_id == root_profiler_pid or root_profiler_pid in ancestors), f"workload direct-child ancestry mismatch for {run_id}")
    else:
        _fail("--" not in argv and "--pid" in argv and argv[argv.index("--pid") + 1] == str(expected_process_id), f"separate profiler must attach to the workload PID for {run_id}")
        if execution_backend != "oci":
            _check_workload_process_observation(run, activity, execution, process)
        if execution_backend == "oci":
            _fail(profiler_execution["invocation"]["execution_backend"] == "host", f"OCI workload profiler must execute on the host for {run_id}")
        else:
            _check_attach_ancestry(process, execution["terminal"]["process_id"], run_id)
    started = process.get("started_monotonic_ns")
    ended = process.get("ended_monotonic_ns")
    _fail(isinstance(started, int) and isinstance(ended, int) and execution["invocation"]["started_monotonic_ns"] <= started <= metadata["init_time"] <= metadata["fini_time"] <= ended <= execution["terminal"]["process_exit_monotonic_ns"], f"workload process interval mismatch for {run_id}")
    if execution["invocation"]["execution_backend"] == "oci":
        _check_oci_workload_process_observation(run, activity, execution, process, metadata)


def _check_workload_gpu_activity(data: dict[str, Any], evidence_mode: str = "validator-fixture") -> None:
    platforms = {platform["id"]: platform for platform in data["evaluation_platforms"]}
    for component in _leaves(data):
        for run in component["validation_runs"]:
            activity = run.get("workload_gpu_activity")
            _fail(isinstance(activity, dict), f"missing workload GPU activity for {run['run_id']}")
            document = _json_evidence(activity["path"], activity["digest"], f"workload GPU activity for {run['run_id']}")
            profiler = activity["profiler"]
            platform = platforms[run["platform_id"]]
            authenticated = platform.get("workload_profiler")
            _fail(isinstance(authenticated, dict), f"workload GPU profiler platform evidence missing for {run['run_id']}")
            identity = _profiler_identity(authenticated)
            _fail(profiler == identity, f"workload GPU profiler approved identity mismatch for {run['run_id']}")
            _check_approved_profiler(identity, run["backend"], "workload", evidence_mode, f"workload GPU profiler for {run['run_id']}")
            _fail(activity.get("profiler_version_execution_id") == authenticated["version_execution"]["execution_id"], f"workload GPU profiler version execution mismatch for {run['run_id']}")
            device = platform.get("device")
            _fail(device is not None and activity["device"] == device, f"workload GPU device mismatch for {run['run_id']}")
            if run["backend"] == "amd":
                _fail(profiler["format"] == "rocprofiler-sdk-json-v1", f"unsupported AMD workload GPU profiler format for {run['run_id']}")
                metadata, records = _parse_rocprof_activity(document, device, platform["host"], platform["host_id"])
            else:
                _fail(run["backend"] == "nvidia" and profiler["format"] == "cupti-activity-json-v1", f"unsupported NVIDIA workload GPU profiler format for {run['run_id']}")
                metadata, records = _parse_cupti_activity(document, device, platform["host"], platform["host_id"])
            _fail(activity["records"] == records, f"workload GPU operation evidence mismatch for {run['run_id']}")
            execution = _check_execution(run, run["execution"]["parent_execution_id"], acceptance_run_id=run["acceptance_run_id"], check_command=False)
            if _uses_direct_workload_profiler(run):
                _fail(activity["profiler_execution"] == run["execution"], f"workload GPU profiler execution mismatch for {run['run_id']}")
                profiler_execution = execution
            else:
                profiler_execution = _check_execution(
                    {"execution": activity["profiler_execution"]}, run["execution"]["execution_id"], acceptance_run_id=run["acceptance_run_id"], check_command=False,
                )
            _fail(Path(profiler_execution["invocation"]["executable_path"]).resolve() == Path(profiler["path"]).resolve() and profiler_execution["invocation"]["executable_digest"] == profiler["digest"], f"workload GPU profiler execution identity mismatch for {run['run_id']}")
            argv = profiler_execution["invocation"]["argv"]
            if run["backend"] == "amd":
                _fail("--runtime-trace" in argv and "--output-format" in argv and argv[argv.index("--output-format") + 1] == "json" and "--output-file" in argv, f"workload GPU profiler command mismatch for {run['run_id']}")
                output_prefix = argv[argv.index("--output-file") + 1]
                _fail(activity["path"] == output_prefix + "_results.json", f"workload GPU profiler output path mismatch for {run['run_id']}")
            else:
                _fail("--trace=cuda" in argv and "--output-file" in argv and argv[argv.index("--output-file") + 1] == activity["path"], f"NVIDIA workload GPU profiler command mismatch for {run['run_id']}")
            _fail(execution["invocation"]["started_monotonic_ns"] <= profiler_execution["invocation"]["started_monotonic_ns"] and profiler_execution["terminal"]["ended_monotonic_ns"] <= execution["terminal"]["ended_monotonic_ns"], f"workload GPU profiler outside execution interval for {run['run_id']}")
            _fail(evidence_mode != "production" or run["backend"] != "amd" or _uses_direct_workload_profiler(run), f"production AMD workload profiler must be direct for {run['run_id']}")
            _fail(isinstance(activity.get("profiler_output_capture"), dict), f"workload GPU profiler output capture missing for {run['run_id']}")
            _check_profiler_output_capture(activity["profiler_output_capture"], profiler_execution, activity["path"], activity["digest"], run["acceptance_run_id"], f"workload GPU profiler for {run['run_id']}")
            _check_profiler_version(authenticated, identity, authenticated["version_execution"]["parent_execution_id"], authenticated["version_execution"]["acceptance_run_id"], f"workload GPU profiler for {run['run_id']}")
            _check_workload_process(run, activity, execution, profiler_execution, metadata, platform)
            _fail(Path(profiler["path"]).is_file() and _file_digest(Path(profiler["path"])) == profiler["digest"], f"workload GPU profiler identity mismatch for {run['run_id']}")


def _runtime_probe_environment() -> dict[str, str]:
    return {"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"}


def _runtime_probe_flags() -> dict[str, Any]:
    return {"isolated": 1, "no_site": 1, "no_user_site": 1, "safe_path": True}


def _runtime_plugin_probe_code(target: str, dependencies=()) -> str:
    return (
        "import ctypes,json,sys\n"
        "from pathlib import Path\n"
        f"target={target!r}\n"
        f"dependencies={list(dependencies)!r}\n"
        "for dependency in dependencies:\n"
        "    ctypes.CDLL(dependency)\n"
        "ctypes.CDLL(target)\n"
        "mapped=sorted({fields[-1] for line in Path('/proc/self/maps').read_text().splitlines() if len(fields:=line.split())>=6 and fields[-1].startswith('/')})\n"
        "assert str(Path(target).resolve()) in mapped\n"
        "assert all(str(Path(dependency).resolve()) in mapped for dependency in dependencies)\n"
        f"print(json.dumps({{'loaded':target,'path':target,'mapped':mapped,'flags':{_runtime_probe_flags()!r}}},sort_keys=True,separators=(',',':')))\n"
    )


def _runtime_python_probe_code(module: str, import_root: str, target: str, namespace: bool, dependency_roots=()) -> str:
    return (
        "import importlib,json,sys\n"
        "from pathlib import Path\n"
        "before=set(sys.modules)\n"
        f"sys.path[:0]={[import_root, *dependency_roots]!r}\n"
        f"imported=importlib.import_module({module!r})\n"
        + (f"assert list(imported.__path__)==[{target!r}]\n" if namespace else f"assert Path(imported.__file__).resolve()==Path({target!r}).resolve()\n")
        + "imports={name:{'file':getattr(value,'__file__',None),'path':list(getattr(value,'__path__',[]))} for name,value in sys.modules.items() if name not in before}\n"
        + "mapped=sorted({fields[-1] for line in Path('/proc/self/maps').read_text().splitlines() if len(fields:=line.split())>=6 and fields[-1].startswith('/')})\n"
        + f"print(json.dumps({{'module':{module!r},'path':{target!r},'flags':{_runtime_probe_flags()!r},'imports':imports,'mapped':mapped}},sort_keys=True,separators=(',',':')))\n"
    )


def _check_wheel_installation(wheel_path: Path, wheel_root: Path, artifact_path: str) -> None:
    _fail(wheel_root.is_dir() and not wheel_root.is_symlink(), f"wheel installation root is not a physical directory for {artifact_path}")
    with zipfile.ZipFile(wheel_path) as wheel:
        infos = wheel.infolist()
        names = [info.filename for info in infos if not info.is_dir()]
        _fail(len(names) == len(set(names)), f"duplicate wheel member for {artifact_path}")
        record_names = [name for name in names if name.endswith(".dist-info/RECORD")]
        _fail(len(record_names) == 1, f"wheel RECORD is missing or ambiguous for {artifact_path}")
        record_name = record_names[0]
        rows = [row for row in csv.reader(io.StringIO(wheel.read(record_name).decode())) if row]
        recorded = {}
        for row in rows:
            _fail(1 <= len(row) <= 3 and bool(row[0]), f"invalid wheel RECORD row for {artifact_path}")
            _relative_path(row[0], f"wheel installation member for {artifact_path}")
            _fail(row[0] not in recorded, f"duplicate wheel RECORD member for {artifact_path}:{row[0]}")
            recorded[row[0]] = row
        _fail(set(recorded) | {record_name} == set(names), f"wheel RECORD coverage mismatch for {artifact_path}")
        snapshot = snapshot_tree(wheel_root)
        actual_files = {entry["path"]: entry for entry in snapshot["entries"] if entry["type"] == "file"}
        actual_directories = {entry["path"] for entry in snapshot["entries"] if entry["type"] == "directory"}
        _fail(len(actual_files) == len(snapshot["entries"]) - len(actual_directories), f"wheel installation links or special files are not permitted for {artifact_path}")
        _fail(set(actual_files) == set(names), f"wheel installation file coverage mismatch for {artifact_path}: missing={sorted(set(names) - set(actual_files))}, unexpected={sorted(set(actual_files) - set(names))}")
        expected_directories = _parent_directories(names) | {info.filename.rstrip("/") for info in infos if info.is_dir()}
        _fail(actual_directories == expected_directories, f"wheel installation directory coverage mismatch for {artifact_path}")
        for info in infos:
            mode = (info.external_attr >> 16) & 0o170000
            _fail(mode != 0o120000, f"wheel symlink member is not permitted for {artifact_path}:{info.filename}")
        for name in names:
            member = wheel_root / name
            content = member.read_bytes()
            _fail(content == wheel.read(name), f"wheel installation content differs from archive member for {artifact_path}:{name}")
            row = recorded.get(name)
            if name == record_name and (row is None or len(row) < 2 or not row[1]):
                continue
            _fail(row is not None and len(row) >= 2 and row[1].startswith("sha256="), f"wheel installation digest is missing for {artifact_path}:{name}")
            digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).rstrip(b"=").decode()
            _fail(digest == row[1].removeprefix("sha256="), f"wheel installation digest mismatch for {artifact_path}:{name}")
            if len(row) == 3 and row[2]:
                _fail(row[2].isdigit() and int(row[2]) == len(content), f"wheel installation size mismatch for {artifact_path}:{name}")


def _python_import_targets(wheel_path: Path, artifact_path: str) -> dict[str, dict[str, Any]]:
    candidates = {}
    with zipfile.ZipFile(wheel_path) as wheel:
        record_name = next((name for name in wheel.namelist() if name.endswith(".dist-info/RECORD")), None)
        _fail(record_name is not None, f"wheel RECORD is missing for {artifact_path}")
        rows = list(csv.reader(io.StringIO(wheel.read(record_name).decode())))
        names = [row[0] for row in rows if row]
        _fail(set(names) | {record_name} == {name for name in wheel.namelist() if not name.endswith("/")}, f"wheel RECORD coverage mismatch for {artifact_path}")
        for name in names:
            parts = PurePosixPath(name).parts
            if not parts or parts[0].endswith(".dist-info"):
                continue
            install_prefix = ""
            if parts[0].endswith(".data"):
                if len(parts) < 3 or parts[1] not in {"purelib", "platlib"}:
                    continue
                install_prefix = "/".join(parts[:2])
                parts = parts[2:]
            top = parts[0]
            if len(parts) == 1 and top.endswith(".py"):
                candidates[top[:-3]] = {"member": name, "namespace": False, "install_prefix": install_prefix}
            elif len(parts) == 1 and top.endswith(".so"):
                candidates[top.split(".", 1)[0]] = {"member": name, "namespace": False, "install_prefix": install_prefix}
            elif len(parts) > 1 and (name.endswith(".py") or name.endswith(".so")):
                candidate = candidates.setdefault(top, {"member": "/".join([install_prefix, top]) if install_prefix else top, "namespace": True, "install_prefix": install_prefix})
                _fail(candidate["install_prefix"] == install_prefix, f"conflicting wheel import providers for {artifact_path}:{top}")
                if parts[1] == "__init__.py" or (parts[1].startswith("__init__.") and name.endswith(".so")):
                    candidate["member"] = name
                    candidate["namespace"] = False
        declared = set()
        for name in names:
            if name.endswith(".dist-info/top_level.txt"):
                declared.update(line.strip() for line in wheel.read(name).decode().splitlines() if line.strip() and not line.startswith("#"))
    for module, candidate in candidates.items():
        _fail(module.isidentifier(), f"invalid wheel top-level import {module} for {artifact_path}")
        if not candidate["namespace"]:
            _fail(candidate["member"] in names, f"missing wheel import member for {artifact_path}:{module}")
        candidate["module"] = module
    _fail(declared.issubset(candidates), f"wheel top_level.txt has missing import targets for {artifact_path}: {sorted(declared - set(candidates))}")
    return {f"{artifact_path}:{module}": candidate for module, candidate in sorted(candidates.items())}


def _check_physical_gpu_evidence(data: dict[str, Any]) -> None:
    expected_smoke_digest = "sha256:" + hashlib.sha256(b"\xa5" * 16).hexdigest()
    observation = data["acceptance_run"].get("host_observation")
    _fail(isinstance(observation, dict), "missing physical host observation")
    observation_execution = _check_execution({"execution": observation["execution"]}, data["acceptance_run"]["driver_execution"]["execution_id"], acceptance_run_id=data["acceptance_run"]["id"], check_command=False)
    _fail(observation_execution["invocation"]["argv"] == ["/usr/bin/python3", "-I", "-S", "-B", "-c", _host_observation_code()], "host observation argv mismatch")
    _fail(observation_execution["invocation"]["environment"] == {"PATH": "/usr/bin:/bin"}, "host observation environment mismatch")
    observation_document = json.loads(Path(observation_execution["terminal"]["stdout_path"]).read_text())
    _check_host_session(observation_execution, observation["namespaces"], "host observation")
    _fail(observation_document == {key: observation[key] for key in ("host", "host_id", "namespaces", "process_id")} and observation_document["process_id"] == observation_execution["terminal"]["process_id"], "host observation content mismatch")
    _fail(observation["output_path"] == observation_execution["terminal"]["stdout_path"] and _file_digest(Path(observation["output_path"])) == observation["output_digest"], "host observation output mismatch")
    for platform in data["evaluation_platforms"]:
        backend = platform["backend"]
        _fail("physical_evidence" in platform, f"missing physical platform evidence for {platform['id']}")
        _fail(platform["hardware_config_digest"] == _hardware_digest(platform) and platform["device_config_digest"] == _device_digest(platform), f"physical platform configuration digest mismatch for {platform['id']}")
        evidence = platform["physical_evidence"]
        info = evidence["info"]
        info_execution = _check_execution({"execution": info["execution"]}, data["acceptance_run"]["driver_execution"]["execution_id"], acceptance_run_id=data["acceptance_run"]["id"], check_command=False)
        invocation = info_execution["invocation"]
        _check_host_session(info_execution, None, f"physical platform probe for {platform['id']}")
        _fail(invocation["environment"] == _gpu_environment(backend), f"physical platform probe environment mismatch for {platform['id']}")
        query_evidence = {}
        query_observations = {}
        for name, argv in _platform_tool_queries(backend, info["tool_path"], info["device_tool_path"]).items():
            query_evidence[name] = _check_execution(
                {"execution": info[f"{name}_execution"]}, data["acceptance_run"]["driver_execution"]["execution_id"], acceptance_run_id=data["acceptance_run"]["id"], check_command=False,
            )
            query_observations[name] = _check_host_bound_execution(query_evidence[name], info[f"{name}_host_observation"], argv, _gpu_environment(backend), platform, f"physical platform query for {platform['id']}:{name}")
        platform_namespaces = query_observations["gpu"]["namespaces"]
        _fail(query_observations["device"]["namespaces"] == platform_namespaces, f"physical platform query session mismatch for {platform['id']}")
        _check_host_session(info_execution, platform_namespaces, f"physical platform probe for {platform['id']}")
        _fail(all(query_evidence[name]["terminal"]["ended_monotonic_ns"] <= invocation["started_monotonic_ns"] for name in query_evidence), f"physical platform query/probe ordering mismatch for {platform['id']}")
        expected_code = _platform_probe_code(backend, query_evidence["gpu"]["terminal"]["stdout_path"], query_evidence["device"]["terminal"]["stdout_path"])
        _fail(invocation["argv"] == ["/usr/bin/python3", "-I", "-S", "-c", expected_code], f"physical platform probe argv mismatch for {platform['id']}")
        info_path = Path(info_execution["terminal"]["stdout_path"])
        _fail(str(info_path) == info["output_path"] and _file_digest(info_path) == info["output_digest"], f"physical platform output mismatch for {platform['id']}")
        probe = json.loads(info_path.read_text())
        _fail(probe["process_id"] == info_execution["terminal"]["process_id"], f"physical platform probe process mismatch for {platform['id']}")
        _fail(probe["gpu_info"] == Path(query_evidence["gpu"]["terminal"]["stdout_path"]).read_text() and probe["device_info"] == Path(query_evidence["device"]["terminal"]["stdout_path"]).read_text(), f"physical platform query output mismatch for {platform['id']}")
        _fail(probe["host"] == platform["host"] and probe["host_id"] == platform["host_id"], f"physical platform host identity mismatch for {platform['id']}")
        _fail(evidence["host"] == platform["host"] and evidence["host_id"] == platform["host_id"], f"physical platform host declaration mismatch for {platform['id']}")
        candidates = _platform_device_candidates(backend, probe)
        matching = [(device, driver) for device, driver in candidates if device == platform.get("device")]
        _fail(len(matching) == 1, f"physical platform device identity mismatch for {platform['id']}")
        device, driver_version = matching[0]
        _fail(evidence.get("device") == device and evidence["marketing_name"] == device["marketing_name"], f"physical platform device declaration mismatch for {platform['id']}")
        _fail(platform["gpu"] == device["architecture"], f"physical platform architecture mismatch for {platform['id']}")
        _fail(platform["driver"] == evidence["driver_version"] == driver_version, f"physical platform driver identity mismatch for {platform['id']}")
        _fail(device["marketing_name"] in probe["gpu_info"], f"physical platform GPU query mismatch for {platform['id']}")
        if backend == "amd":
            _fail(platform["gpu"] in probe["gpu_info"] and "ROCk module version" in probe["gpu_info"], f"physical AMD platform probe mismatch for {platform['id']}")
        library = evidence["runtime_library"]
        library_path = Path(library["path"])
        _fail(_file_digest(library_path) == library["digest"], f"physical runtime library mismatch for {platform['id']}")
        smoke = evidence["smoke"]
        smoke_execution = _check_execution({"execution": smoke["execution"]}, data["acceptance_run"]["driver_execution"]["execution_id"], acceptance_run_id=data["acceptance_run"]["id"], check_command=False)
        smoke_argv = ["/usr/bin/python3", "-I", "-S", "-c", _gpu_smoke_code(backend, library["path"], device)]
        smoke_observation = _check_host_bound_execution(smoke_execution, smoke["host_observation"], smoke_argv, _gpu_environment(backend), platform, f"physical GPU smoke for {platform['id']}")
        _fail(smoke_observation["namespaces"] == platform_namespaces, f"physical GPU smoke host-session mismatch for {platform['id']}")
        smoke_path = Path(smoke_execution["terminal"]["stdout_path"])
        _fail(str(smoke_path) == smoke["output_path"] and _file_digest(smoke_path) == smoke["output_digest"], f"physical GPU smoke output mismatch for {platform['id']}")
        result = json.loads(smoke_path.read_text())
        _fail(isinstance(result.get("device_count"), int) and not isinstance(result["device_count"], bool) and result["device_count"] > 0, f"physical GPU smoke device count mismatch for {platform['id']}")
        expected = {
            "backend": backend,
            "device_count": result["device_count"],
            "smoke_digest": expected_smoke_digest,
            "library_path": library["path"],
            "library_digest": library["digest"],
            "pci_bdf": device["pci_bdf"],
        }
        _fail(result == expected, f"physical GPU smoke result mismatch for {platform['id']}")


def _check_allowed_executable(execution: dict[str, Any], allowed_paths: set[str]) -> None:
    invocation = execution["invocation"]
    candidate = Path(invocation["executable_path"])
    _fail(candidate.is_absolute() and candidate.is_file() and os.access(candidate, os.X_OK), f"captured executable is not a regular executable: {candidate}")
    _fail(str(candidate) in allowed_paths, f"executable is not allowlisted: {candidate}")
    _fail(_file_digest(candidate) == invocation["executable_digest"], f"executable identity mismatch: {candidate}")

    def check_sealed(image: dict[str, Any], label: str) -> None:
        source = image["source"]
        sealed = image["memfd"]
        path = Path(source["path"])
        _fail(path.is_absolute() and path.is_file() and os.access(path, os.X_OK), f"{label} is not a regular executable: {path}")
        _fail(str(path) in allowed_paths or str(path.resolve()) in allowed_paths, f"{label} is not allowlisted: {path}")
        _fail(_file_digest(path) == source["digest"] == sealed["digest"], f"{label} sealed identity mismatch: {path}")

    for image in invocation["execution_image"]["images"]:
        check_sealed(image, "sealed executable/interpreter")
    trace = invocation.get("activity_trace")
    if trace is not None:
        tracer = Path(trace["tool_path"])
        _fail(str(tracer) in allowed_paths or str(tracer.resolve()) in allowed_paths, f"activity tracer is not allowlisted: {tracer}")
        _fail(_file_digest(tracer) == trace["tool_digest"], f"activity tracer identity mismatch: {tracer}")
        check_sealed(trace["tool_sealed_image"], "activity tracer sealed image")


def _check_container_cleanup(run: dict[str, Any], acceptance_run_id: str, allowed_paths: set[str]) -> None:
    cleanup = run.get("cleanup_execution")
    _fail(cleanup is not None, f"missing container cleanup evidence for {run['execution']['execution_id']}")
    execution = _check_execution(
        {"execution": cleanup},
        run["execution"]["execution_id"],
        acceptance_run_id=acceptance_run_id,
        check_command=False,
    )
    launch = _check_execution(run, run["execution"]["parent_execution_id"], require_success=False, acceptance_run_id=acceptance_run_id, check_command=False)
    container_id = run.get("container_id")
    _fail(isinstance(container_id, str) and bool(container_id), f"missing cleanup container identity for {run['execution']['execution_id']}")
    _fail(execution["invocation"]["argv"][0] == launch["invocation"]["argv"][0], f"cleanup runtime identity mismatch for {container_id}")
    _fail(execution["invocation"]["argv"][1:] == ["rm", "--force", container_id], f"cleanup argv mismatch for {container_id}")
    absence = run.get("absence_execution")
    _fail(absence is not None, f"missing post-cleanup absence evidence for {container_id}")
    absent_evidence = _check_execution(
        {"execution": absence},
        cleanup["execution_id"],
        require_success=False,
        acceptance_run_id=acceptance_run_id,
        check_command=False,
    )
    _fail(absent_evidence["invocation"]["argv"][1:] == ["container", "inspect", container_id], f"post-cleanup inspect argv mismatch for {container_id}")
    runtime_identity = run.get("runtime_identity") or {}
    docker_path = runtime_identity.get("docker_cli_path")
    _fail(isinstance(docker_path, str) and bool(docker_path), f"missing Docker runtime identity for {container_id}")
    _fail(Path(absent_evidence["invocation"]["executable_path"]).resolve() == Path(docker_path).resolve() and absent_evidence["invocation"]["executable_digest"] == runtime_identity.get("docker_cli_digest"), f"post-cleanup inspect executable identity mismatch for {container_id}")
    _fail(absent_evidence["invocation"]["argv"][0] == docker_path, f"post-cleanup inspect argv executable mismatch for {container_id}")
    absence_stderr = Path(absent_evidence["terminal"]["stderr_path"]).read_bytes()
    _fail(_docker_container_not_found(absent_evidence["terminal"]["exit_code"], absence_stderr, container_id), f"container absence was not established for {container_id}")
    _check_allowed_executable(execution, allowed_paths)
    _check_allowed_executable(absent_evidence, allowed_paths)


def _oci_nested_executions(runtime: dict[str, Any]) -> list[dict[str, Any]]:
    records = []
    seen = {}

    def append(record: dict[str, Any]) -> None:
        execution_id = record["execution_id"]
        if execution_id in seen and seen[execution_id] == record:
            return
        seen[execution_id] = record
        records.append(record)

    for record in runtime.get("runtime_executions", {}).values():
        append(record)
    for key in ("image_load_execution", "native_oci_load_execution", "image_export_execution", "image_inspect_execution", "container_inspect_execution", "absence_execution"):
        record = runtime.get(key)
        if isinstance(record, dict):
            append(record)
    archive = runtime.get("archive_inspection")
    if isinstance(archive, dict):
        cache = archive["inspection"].get("loader_cache")
        if cache:
            append(cache["execution"])
    conversion = runtime.get("docker_load_conversion")
    if isinstance(conversion, dict):
        inspection = _json_evidence(conversion["oci_inspection_path"], conversion["oci_inspection_digest"], "OCI load conversion inspection")
        cache = inspection["inspection"].get("loader_cache")
        if cache:
            append(cache["execution"])
    delivery = runtime.get("mount_delivery")
    if isinstance(delivery, dict):
        for record in delivery.get("executions", {}).values():
            append(record)
        archive = delivery.get("archive_inspection") or {}
        cache = (archive.get("inspection") or {}).get("loader_cache")
        if cache:
            append(cache["execution"])
    return records


def _check_oci_launch_state(runtime: dict[str, Any], invocation: dict[str, Any], inspection: dict[str, Any]) -> None:
    inspected_config = inspection.get("Config") or {}
    try:
        _canonical_container_working_dir(inspected_config.get("WorkingDir"))
    except ValueError as error:
        raise ParityError(str(error)) from error
    inspected_command = [inspection.get("Path"), *(inspection.get("Args") or [])]
    expected_command = runtime.get("container_argv")
    _fail(invocation.get("container_argv") == expected_command == inspected_command, "OCI launch/outer/daemon command mismatch")
    _fail(invocation.get("container_command") == runtime.get("container_command") == shlex.join(inspected_command), "OCI launch/outer/daemon command string mismatch")
    environment = {}
    for item in inspected_config.get("Env") or []:
        key, value = item.split("=", 1)
        environment[key] = value
    _fail(invocation.get("container_environment") == runtime.get("container_environment") == environment, "OCI launch/outer/daemon environment mismatch")
    _fail(invocation.get("container_working_dir") == runtime.get("container_working_dir") == (inspected_config.get("WorkingDir") or "/"), "OCI launch/outer/daemon working directory mismatch")
    _fail(invocation.get("container_user") == runtime.get("container_user") == (inspected_config.get("User") or ""), "OCI launch/outer/daemon user mismatch")
    _fail(runtime.get("container_stop_timeout") == inspected_config.get("StopTimeout"), "OCI outer/daemon stop timeout mismatch")
    _fail(invocation.get("mounts") == runtime.get("requested_mounts"), "OCI launch/outer requested mount mismatch")
    _fail(invocation.get("devices") == runtime.get("devices"), "OCI launch/outer requested device mismatch")


def _check_oci_mount_identities(runtime: dict[str, Any]) -> None:
    for mount in runtime.get("requested_mounts", []):
        try:
            _validate_sealed_mount_provenance(mount)
        except ValueError as error:
            raise ParityError(str(error)) from error
        source = Path(mount["source"])
        source_entries = None
        if mount["source_type"] == "file" and mount.get("sealed") is True and mount.get("original_source") is not None:
            try:
                _validate_file_snapshot_independence(source, Path(mount["original_source"]))
            except ValueError as error:
                raise ParityError(str(error)) from error
        if mount["source_type"] == "file":
            identity = _file_digest(source)
        else:
            identity, source_entries = _tree_identity(source)
            if mount.get("sealed") is True and mount.get("original_source") is not None:
                try:
                    _validate_directory_snapshot_independence(source, Path(mount["original_source"]), source_entries)
                except ValueError as error:
                    raise ParityError(str(error)) from error
        if mount["read_only"]:
            _fail(identity == mount["source_digest"], f"OCI sealed mount identity mismatch for {source}")
        original = mount.get("original_source")
        if original is not None:
            original_path = Path(original)
            if mount["source_type"] == "file":
                unchanged = _file_digest(original_path) == mount["original_source_digest"]
            elif mount["read_only"]:
                _, original_entries = _tree_identity(original_path)
                unchanged = mount["original_source_digest"] == identity and _original_directory_mount_entries_match(original_entries, source_entries, original_root=original_path, sealed_root=source)
            else:
                original_identity, _ = _tree_identity(original_path)
                unchanged = original_identity == mount["original_source_digest"]
            _fail(unchanged, f"OCI original mount identity mismatch for {original_path}")


_MOUNT_PLATFORM_FIELDS = {
    "Architecture": "architecture",
    "Os": "os",
    "Variant": "variant",
    "OsVersion": "os.version",
}


def _mount_image_platform(inspection: dict[str, Any], saved_oci_config: dict[str, Any] | None = None) -> dict[str, Any]:
    platform = {
        target: inspection[source]
        for source, target in _MOUNT_PLATFORM_FIELDS.items()
        if source in inspection
    }
    for key in ("architecture", "os", "variant", "os.version", "os.features"):
        if key in inspection:
            platform[key] = inspection[key]
        elif key in {"os.version", "os.features"} and saved_oci_config is not None and key in saved_oci_config:
            platform[key] = saved_oci_config[key]
    return platform


def _check_mount_import_platform(original_inspection: dict[str, Any], imported_inspection: dict[str, Any], original_oci_config: dict[str, Any] | None = None) -> None:
    original = _mount_image_platform(original_oci_config or original_inspection)
    imported = _mount_image_platform(imported_inspection)
    for key in ("architecture", "os", "variant"):
        _fail(imported.get(key) == original.get(key), f"mount delivery imported platform mismatch: {key} {original.get(key)!r} != {imported.get(key)!r}")
    if original_oci_config is not None:
        inspected_original = _mount_image_platform(original_inspection)
        for key in ("architecture", "os", "variant"):
            _fail(inspected_original.get(key) == original.get(key), f"original mount image platform mismatch: {key} {original.get(key)!r} != {inspected_original.get(key)!r}")


def _check_mount_roundtrip_platform(original_oci_config: dict[str, Any], derived_inspection: dict[str, Any], saved_oci_config: dict[str, Any]) -> None:
    original = _mount_image_platform(original_oci_config)
    derived = _mount_image_platform(derived_inspection, saved_oci_config)
    for key in ("os.version", "os.features"):
        _fail(key not in original or saved_oci_config.get(key) == original[key], f"mount delivery saved platform mismatch: {key} {original.get(key)!r} != {saved_oci_config.get(key)!r}")
    _fail("os.version" not in original or derived_inspection.get("OsVersion") == original["os.version"], f"mount delivery loaded os.version mismatch: {original.get('os.version')!r} != {derived_inspection.get('OsVersion')!r}")
    _fail(derived == original, "mount delivery final platform mismatch")


def _mount_pax_mtime(mtime_ns: int) -> tuple[int, str | None]:
    seconds, nanoseconds = divmod(abs(mtime_ns), 1_000_000_000)
    member_seconds = -seconds if mtime_ns < 0 else seconds
    if not nanoseconds:
        return member_seconds, str(member_seconds) if mtime_ns < 0 else None
    sign = "-" if mtime_ns < 0 else ""
    return member_seconds, f"{sign}{seconds}.{nanoseconds:09d}"


def _mount_image_config_matches(original_config: dict[str, Any], derived_config: dict[str, Any]) -> bool:
    expected = dict(original_config)
    stop_timeout = expected.pop("StopTimeout", None)
    if stop_timeout is not None and (not isinstance(stop_timeout, int) or isinstance(stop_timeout, bool) or stop_timeout < 0):
        return False
    return derived_config == expected


def _check_mount_construction_entries(sealed: list[dict[str, Any]]) -> None:
    for mount in sealed:
        rebuilt = _rebuild_mount_delivery_entries(mount)
        _fail(rebuilt == mount.get("delivery_entries"), f"sealed-source/construction-metadata mismatch for {mount['target']}")


def _check_mount_delivery_timestamps(derived_path: Path, sealed: list[dict[str, Any]], archive_inspection: dict[str, Any]) -> None:
    rootfs = {entry["path"]: entry for entry in archive_inspection["rootfs_entries"]}
    targets = {
        mount["target"]: _logical_layer_path(rootfs, mount["target"].lstrip("/"), follow_final=True)
        for mount in sealed
    }
    expected_entries = {}
    for mount in sealed:
        entries = mount.get("delivery_entries")
        _fail(isinstance(entries, list), f"missing construction-time mount metadata for {mount['target']}")
        target = targets[mount["target"]]
        for path in list(expected_entries):
            if path == target or path.startswith(target + "/"):
                del expected_entries[path]
        for entry in entries:
            path = target if not entry["path"] else target + "/" + entry["path"]
            expected_entries[path] = entry
    with tarfile.open(derived_path, "r:*") as archive:
        members = {member.name: member for member in archive.getmembers()}
    for path, entry in expected_entries.items():
        member = members.get(path)
        _fail(member is not None, f"missing mounted archive member {path}")
        mtime_ns = entry.get("mtime_ns")
        _fail(isinstance(mtime_ns, int) and not isinstance(mtime_ns, bool), f"invalid mounted mtime_ns for {path}")
        seconds, expected = _mount_pax_mtime(mtime_ns)
        if expected is not None:
            _fail(member.pax_headers.get("mtime") == expected, f"mounted PAX mtime mismatch for {path}")
        else:
            _fail("mtime" not in member.pax_headers and member.mtime == seconds, f"mounted integral mtime mismatch for {path}")


def _check_mount_delivery(runtime: dict[str, Any], acceptance_run_id: str, backend: str = "amd") -> None:
    sealed = [mount for mount in runtime.get("requested_mounts", []) if mount.get("sealed") is True and mount["read_only"] is True]
    delivery = runtime.get("mount_delivery")
    if not sealed:
        _fail(delivery is None, "unexpected derived mount image delivery")
        return
    _fail(isinstance(delivery, dict), "missing immutable mount image delivery")
    original_config = runtime["image_inspection"].get("Config") or {}
    original_oci_config = runtime["archive_inspection"]["inspection"]["config"]
    expected_parent = runtime.get("parent_execution_id") or runtime["execution"]["parent_execution_id"]
    docker = runtime["runtime_identity"]["docker_cli_path"]
    executions = delivery.get("executions") or {}
    execution_names = {"create", "export", "export-remove", "import", "import-inspect", "load", "inspect", "save"}
    _fail(set(executions) == execution_names, "mount delivery execution census mismatch")
    for record in executions.values():
        _check_execution({"execution": record}, expected_parent, acceptance_run_id=acceptance_run_id, check_command=False)
    create = executions["create"]["invocation_path"]
    create_invocation = json.loads(Path(create).read_text())
    helper = create_invocation["argv"][3]
    _fail(create_invocation["argv"] == [docker, "create", "--name", helper, runtime["image_config_digest"], "/bin/true"], "mount delivery create argv mismatch")
    _check_mount_construction_entries(sealed)
    export_path = Path(delivery["rootfs_export_path"])
    derived_path = Path(delivery["derived_rootfs_path"])
    _fail(_file_digest(export_path) == delivery["rootfs_export_digest"], "mount delivery rootfs export identity mismatch")
    _fail(_file_digest(derived_path) == delivery["derived_rootfs_digest"], "mount delivery derived rootfs identity mismatch")
    _check_mount_delivery_timestamps(derived_path, sealed, runtime["archive_inspection"]["inspection"])
    with tempfile.TemporaryDirectory(prefix="rocm-mount-delivery-") as temporary:
        recomputed = Path(temporary) / "rootfs.tar"
        digest = _write_mount_image_archive(export_path, sealed, runtime["archive_inspection"]["inspection"], recomputed)
        _fail(digest == delivery["derived_rootfs_digest"] and _file_digest(recomputed) == digest, "mount delivery archive recomputation mismatch")
    imported_config_digest = delivery.get("imported_image_config_digest")
    config_archive = delivery.get("config_image_archive")
    _fail(isinstance(config_archive, dict), "missing mount config image archive")
    _fail("healthcheck_image_archive" not in delivery, "legacy mount healthcheck image archive field")
    expected = {
        "export": [docker, "export", "--output", str(export_path), helper],
        "export-remove": [docker, "rm", "--force", helper],
        "import": [docker, "import", *_docker_import_platform(runtime["image_inspection"], original_oci_config), *_docker_import_changes(original_config), str(derived_path), delivery["derived_reference"]],
        "import-inspect": [docker, "image", "inspect", "--format", "{{json .}}", imported_config_digest],
        "load": [docker, "load", "--input", config_archive["path"]],
        "inspect": [docker, "image", "inspect", "--format", "{{json .}}", delivery["image_config_digest"]],
        "save": [docker, "image", "save", "--output", delivery["image_archive"]["path"], delivery["image_config_digest"]],
    }
    for key, argv in expected.items():
        invocation = json.loads(Path(executions[key]["invocation_path"]).read_text())
        _fail(invocation["argv"] == argv, f"mount delivery {key} argv mismatch")
    import_terminal = json.loads(Path(executions["import"]["terminal_path"]).read_text())
    import_stdout = Path(import_terminal["stdout_path"]).read_text()
    _fail(import_stdout.strip().splitlines()[-1] == imported_config_digest, "mount delivery import identity mismatch")
    imported_inspection = delivery.get("imported_image_inspection")
    _fail(isinstance(imported_inspection, dict), "missing imported mount image inspection")
    imported_stdout = Path(delivery["imported_image_inspection_stdout_path"])
    _fail(_file_digest(imported_stdout) == delivery["imported_image_inspection_stdout_digest"], "mount delivery imported inspection output identity mismatch")
    _fail(json.loads(imported_stdout.read_text()) == imported_inspection, "mount delivery imported inspection content mismatch")
    _fail(imported_inspection.get("Id") == imported_config_digest, "mount delivery imported config identity mismatch")
    _fail(imported_inspection.get("RootFS", {}).get("Layers") == [delivery["derived_rootfs_digest"]], "mount delivery imported rootfs mismatch")
    _fail((imported_inspection.get("Config") or {}).get("Healthcheck") is None, "mount delivery import retained a healthcheck")
    _check_mount_import_platform(runtime["image_inspection"], imported_inspection, original_oci_config)
    with tempfile.TemporaryDirectory(prefix="rocm-mount-config-") as temporary:
        recomputed = _write_mount_config_image_archive(
            derived_path, delivery["derived_reference"], imported_inspection, runtime["image_inspection"], original_oci_config, original_config, Path(temporary) / "image.tar",
        )
    _fail(recomputed["digest"] == config_archive.get("digest") == _file_digest(Path(config_archive["path"])), "mount config archive recomputation mismatch")
    _fail(recomputed["config_digest"] == config_archive.get("config_digest") == delivery["image_config_digest"], "mount config identity mismatch")
    inspect_stdout = Path(delivery["image_inspection_stdout_path"])
    _fail(_file_digest(inspect_stdout) == delivery["image_inspection_stdout_digest"], "mount delivery inspection output identity mismatch")
    _fail(json.loads(inspect_stdout.read_text()) == delivery["image_inspection"], "mount delivery inspection content mismatch")
    _fail(delivery["image_inspection"].get("Id") == delivery["image_config_digest"] == runtime["execution_image_config_digest"], "mount delivery config identity mismatch")
    _check_mount_roundtrip_platform(original_oci_config, delivery["image_inspection"], delivery["archive_inspection"]["inspection"]["config"])
    derived_config = delivery["image_inspection"].get("Config") or {}
    _fail(_mount_image_config_matches(original_config, derived_config), "mount delivery complete image config mismatch, with only container-scoped StopTimeout omitted by Docker load")
    _fail(delivery["image_inspection"].get("RootFS", {}).get("Layers") == delivery["diff_ids"] == [delivery["derived_rootfs_digest"]], "mount delivery flattened rootfs mismatch")
    _fail(delivery["image_manifest_digest"] == runtime["execution_image_manifest_digest"] and delivery["layer_digests"] == runtime["execution_layer_digests"] and delivery["diff_ids"] == runtime["execution_diff_ids"], "mount delivery execution layer identity mismatch")
    archive = delivery["archive_inspection"]
    _fail(_file_digest(Path(delivery["image_archive"]["path"])) == delivery["image_archive"]["digest"], "mount delivery saved archive identity mismatch")
    cache = archive["inspection"].get("loader_cache")
    inspection = inspect_oci_layout(
        Path(archive["oci_layout_path"]),
        expected_manifest_digest=delivery["image_manifest_digest"],
        execution_context={"execution": cache["execution"]} if cache else None,
    )
    _fail(inspection == archive["inspection"] and inspection["config_digest"] == delivery["image_config_digest"] and inspection["diff_ids"] == delivery["diff_ids"], "mount delivery saved OCI inspection mismatch")
    _check_oci_native_closure(inspection, (), backend)


def _authenticated_docker_info(runtime: dict[str, Any], acceptance_run_id: str) -> dict[str, Any]:
    identity = runtime.get("runtime_identity") or {}
    execution = (runtime.get("runtime_executions") or {}).get("info")
    _fail(isinstance(execution, dict), "missing captured Docker info execution")
    expected_parent = runtime["parent_execution_id"] if "parent_execution_id" in runtime else runtime["execution"]["parent_execution_id"]
    launch = _check_execution(
        runtime, expected_parent, require_success=False,
        acceptance_run_id=acceptance_run_id, check_command=False,
    )
    evidence = _check_execution(
        {"execution": execution}, expected_parent,
        acceptance_run_id=acceptance_run_id, check_command=False,
    )
    invocation = evidence["invocation"]
    launch_invocation = launch["invocation"]
    _fail(launch_invocation["executable_path"] == identity.get("docker_cli_path") and launch_invocation["executable_digest"] == identity.get("docker_cli_digest"), "Docker launch/info executable identity mismatch")
    _fail(invocation["executable_path"] == launch_invocation["executable_path"] and invocation["executable_digest"] == launch_invocation["executable_digest"], "Docker info executable identity mismatch")
    _fail(invocation["argv"] and invocation["argv"][0] == launch_invocation["argv"][0], "Docker info argv executable mismatch")
    _fail(invocation["environment"] == launch_invocation["environment"], "Docker info environment mismatch")
    _fail(invocation["cwd"] == launch_invocation["cwd"], "Docker info cwd mismatch")
    _fail(evidence["terminal"]["ended_monotonic_ns"] <= launch_invocation["started_monotonic_ns"], "Docker info proof is not pre-launch")
    _fail(invocation["argv"][1:] == ["info", "--format", "{{json .}}"], "Docker info invocation mismatch")
    observed = json.loads(Path(evidence["terminal"]["stdout_path"]).read_text())
    _fail(isinstance(observed, dict) and observed == identity.get("docker_info"), "Docker info identity/output mismatch")
    return observed


def _check_oci_namespace_policy(host: dict[str, Any], namespace_evidence: dict[str, Any] | None = None, daemon_remapping: bool = False, container_user: str = "") -> None:
    for field in ("PidMode", "IpcMode", "UTSMode", "UsernsMode", "CgroupnsMode"):
        value = str(host.get(field) or "").strip().lower()
        _fail(value != "host" and value != "shared" and not value.startswith(("container:", "ns:")), f"host/shared OCI namespace mode for {field}: {host.get(field)}")
    try:
        _verify_userns_confinement(host, namespace_evidence, daemon_remapping, container_user)
    except ValueError as error:
        raise ParityError(str(error)) from error
    security_options = host.get("SecurityOpt") or []
    _fail(not any(str(option).lower().replace(":", "=") == "seccomp=unconfined" for option in security_options), "OCI seccomp=unconfined is not permitted")


def _check_oci_device_policy(backend: str, inspected_devices: set[str]) -> None:
    if backend == "amd":
        _fail({"/dev/kfd", "/dev/dri"}.issubset(inspected_devices), "inspected AMD device exposure missing")
        _fail(inspected_devices <= {"/dev/kfd", "/dev/dri"}, "unexpected inspected AMD device exposure")
        return
    _fail(backend == "nvidia", f"unsupported OCI worker backend: {backend}")
    _fail({"/dev/nvidiactl", "/dev/nvidia-uvm"}.issubset(inspected_devices) and any(re.fullmatch(r"/dev/nvidia[0-9]+", path) for path in inspected_devices), "inspected NVIDIA device exposure missing")
    permitted = {"/dev/nvidiactl", "/dev/nvidia-uvm", *(path for path in inspected_devices if re.fullmatch(r"/dev/nvidia[0-9]+", path))}
    _fail(inspected_devices <= permitted, "unexpected inspected NVIDIA device exposure")


def _check_oci_runtime_evidence(runtime: dict[str, Any], acceptance_run_id: str, allowed_paths: set[str], native_mounts=None, backend: str = "amd") -> None:
    _fail(backend in {"amd", "nvidia"}, f"unsupported OCI worker backend: {backend}")
    record = _json_evidence(runtime["record_path"], _file_digest(Path(runtime["record_path"])), "OCI runtime record")
    _fail(record.get("record_digest") == _digest({key: value for key, value in record.items() if key != "record_digest"}), "OCI runtime record digest mismatch")
    changed = sorted(key for key in set(record) | set(runtime) if record.get(key) != runtime.get(key))
    _fail(record == runtime, f"OCI runtime record content mismatch: {changed}")
    launch = _check_execution(runtime, runtime["execution"]["parent_execution_id"], require_success=False, acceptance_run_id=acceptance_run_id, check_command=False)
    execution_manifest = runtime.get("execution_image_manifest_digest") or runtime["image_manifest_digest"]
    execution_config = runtime.get("execution_image_config_digest") or runtime["image_config_digest"]
    _fail(launch["invocation"]["execution_backend"] == "oci" and launch["invocation"]["image_manifest_digest"] == execution_manifest and launch["invocation"]["image_config_digest"] == execution_config, "OCI launch/archive image identity mismatch")
    inspection_path = Path(runtime["container_inspection_path"])
    inspection_record = _json_evidence(inspection_path, runtime["container_inspection_digest"], "OCI daemon inspection")
    _fail(inspection_record.get("record_digest") == _digest({key: value for key, value in inspection_record.items() if key != "record_digest"}), "OCI inspection record digest mismatch")
    _fail(inspection_record.get("execution_id") == runtime["execution"]["execution_id"] and inspection_record.get("acceptance_run_id") == acceptance_run_id, "OCI inspection execution identity mismatch")
    _fail(inspection_record.get("container_id") == runtime.get("container_id"), "OCI inspection container identity mismatch")
    inspection = inspection_record["inspection"]
    inspected_config = inspection.get("Config") or {}
    _fail(runtime.get("resolved_image_id") == execution_config, "OCI resolved/config image identity mismatch")
    _fail(inspection.get("Image") == execution_config, "OCI daemon inspection image identity mismatch")
    host = inspection.get("HostConfig") or {}
    state = inspection.get("State") or {}
    namespace_evidence = runtime.get("namespace_evidence") or {}
    _fail(namespace_evidence == inspection_record.get("namespace_evidence"), "OCI namespace evidence snapshot mismatch")
    _fail(namespace_evidence.get("pid") == state.get("Pid"), "OCI namespace PID mismatch")
    expected_namespace = {
        "network_mode": host.get("NetworkMode"), "pid_mode": host.get("PidMode"), "ipc_mode": host.get("IpcMode"),
        "uts_mode": host.get("UTSMode"), "userns_mode": host.get("UsernsMode"), "cgroupns_mode": host.get("CgroupnsMode"),
        "runtime": host.get("Runtime"), "readonly_rootfs": host.get("ReadonlyRootfs"),
        "cap_drop": host.get("CapDrop"), "security_opt": host.get("SecurityOpt"),
    }
    for key, value in expected_namespace.items():
        _fail(namespace_evidence.get(key) == value and (inspection_record.get("namespace_evidence") or {}).get(key) == value, "OCI namespace evidence mismatch")
    inspect_execution = runtime.get("container_inspect_execution")
    _fail(isinstance(inspect_execution, dict), "missing OCI inspect execution")
    inspect_evidence = _check_execution(
        {"execution": inspect_execution},
        runtime["execution"]["execution_id"],
        acceptance_run_id=acceptance_run_id,
        check_command=False,
    )
    inspected_output = json.loads(Path(inspect_evidence["terminal"]["stdout_path"]).read_text())
    _fail(inspected_output == [inspection], "OCI inspect stdout/content mismatch")
    container_id = runtime.get("container_id")
    _fail(isinstance(container_id, str) and bool(container_id), "missing OCI container identity")
    _fail(inspection.get("Id") == container_id, "OCI daemon inspection container identity mismatch")
    _fail(inspect_evidence["invocation"]["argv"][1:] == ["container", "inspect", container_id], "OCI inspect argv mismatch")
    launch_argv = launch["invocation"]["argv"]
    selected_image = execution_config
    _fail(launch_argv.count(selected_image) == 1, "OCI launch image argument mismatch")
    image_index = launch_argv.index(selected_image)
    _fail(image_index > 2 and launch_argv[1] == "run", "OCI launch is not a container run")
    stop_timeout = runtime.get("container_stop_timeout")
    _fail(stop_timeout is None or isinstance(stop_timeout, int) and not isinstance(stop_timeout, bool) and stop_timeout >= 0, "OCI invalid container stop timeout")
    stop_timeout_arguments = []
    for index, argument in enumerate(launch_argv[:image_index]):
        if argument == "--stop-timeout" and index + 1 < image_index:
            stop_timeout_arguments.extend([argument, launch_argv[index + 1]])
        elif argument.startswith("--stop-timeout=") or argument == "--stop-timeout":
            stop_timeout_arguments.append(argument)
    expected_stop_timeout_arguments = [] if stop_timeout is None else ["--stop-timeout", str(stop_timeout)]
    _fail(stop_timeout_arguments == expected_stop_timeout_arguments, "OCI launch stop-timeout argv mismatch")
    _fail(inspected_config.get("StopTimeout") == stop_timeout, "OCI inspected container stop timeout mismatch")
    launch_arguments = launch_argv[image_index + 1:]
    inspected_command = [inspection.get("Path"), *(inspection.get("Args") or [])]
    _fail(not launch_arguments or launch_arguments == inspected_command or launch_arguments == (inspection.get("Args") or []), "OCI launch command/image binding mismatch")
    cidfile = Path(runtime.get("cidfile_path", ""))
    _fail(cidfile.is_absolute() and cidfile.is_file() and cidfile.read_text().strip() == container_id, "OCI cidfile container identity mismatch")
    _fail("--cidfile" in launch_argv[:image_index] and launch_argv[launch_argv.index("--cidfile") + 1] == str(cidfile), "OCI launch cidfile binding mismatch")
    group_add = [launch_argv[index + 1] for index, argument in enumerate(launch_argv[:image_index]) if argument == "--group-add" and index + 1 < image_index]
    host = inspection.get("HostConfig") or {}
    _fail(not host.get("DeviceRequests"), "OCI CDI/device requests are not permitted")
    _fail(not host.get("Tmpfs"), "OCI tmpfs mounts are not permitted")
    launch_device_arguments = []
    for index, argument in enumerate(launch_argv[:image_index]):
        if argument == "--device":
            launch_device_arguments.append(argument)
            if index + 1 < image_index:
                launch_device_arguments.append(launch_argv[index + 1])
        elif argument.startswith("--device="):
            launch_device_arguments.append(argument)
    expected_device_arguments = [
        value
        for device in runtime.get("devices", [])
        for value in ("--device", f"{device['source']}:{device['target']}")
    ]
    _fail(launch_device_arguments == expected_device_arguments, "OCI launch device evidence mismatch")
    _fail(group_add == runtime.get("container_groups") == (host.get("GroupAdd") or []), "OCI supplementary group evidence mismatch")
    docker_info = _authenticated_docker_info(runtime, acceptance_run_id)
    _check_oci_namespace_policy(host, runtime.get("namespace_evidence"), _docker_userns_remapping(docker_info), str(inspected_config.get("User") or ""))
    _fail(host.get("NetworkMode") == "none" and host.get("ReadonlyRootfs") is True, "OCI network/rootfs confinement mismatch")
    _fail(host.get("Privileged") is False and not host.get("CapAdd"), "OCI unexpected privilege/capability")
    _fail("ALL" in (host.get("CapDrop") or []), "OCI capability confinement mismatch")
    _fail("no-new-privileges" in (host.get("SecurityOpt") or []), "OCI privilege confinement mismatch")
    _fail(runtime.get("actual_mounts") == (inspection.get("Mounts") or []), "OCI mount evidence mismatch")
    requested_mounts = {
        mount["target"]: mount
        for mount in runtime.get("requested_mounts", [])
        if mount.get("sealed") is not True or mount["read_only"] is not True
    }
    for mount in inspection.get("Mounts") or []:
        requested = requested_mounts.get(mount.get("Destination"))
        _fail(requested is not None and requested["source"] == mount.get("Source") and requested["read_only"] != mount.get("RW"), "OCI inspected mount mismatch")
    _fail(len(requested_mounts) == len(inspection.get("Mounts") or []), "OCI unexpected mount entries")
    _check_oci_mount_identities(runtime)
    _check_mount_delivery(runtime, acceptance_run_id, backend)
    actual_devices = host.get("Devices") or []
    _fail(runtime.get("actual_devices") == actual_devices, "OCI device evidence mismatch")
    requested_devices = {device["source"]: device["target"] for device in runtime.get("devices", [])}
    inspected_devices = {device.get("PathOnHost"): device.get("PathInContainer") for device in actual_devices if isinstance(device, dict)}
    _fail(inspected_devices == requested_devices, "OCI device target mismatch")
    _check_oci_device_policy(backend, set(inspected_devices))
    actual_environment = {}
    for item in inspected_config.get("Env") or []:
        key, value = item.split("=", 1)
        actual_environment[key] = value
    _fail(actual_environment == runtime.get("container_environment"), "OCI environment mismatch")
    _fail(not any(key in actual_environment for key in ("LD_PRELOAD", "LD_AUDIT")), "OCI inherited loader hook")
    _fail((inspected_config.get("WorkingDir") or "/") == runtime.get("container_working_dir") and (inspected_config.get("User") or "") == runtime.get("container_user"), "OCI working directory/user mismatch")
    _fail(inspected_command == runtime.get("container_argv"), "OCI command mismatch")
    _check_oci_launch_state(runtime, launch["invocation"], inspection)
    expected_failures = {
        (runtime.get("absence_execution") or {}).get("execution_id"),
        (runtime.get("native_oci_load_execution") or {}).get("execution_id"),
    }
    for nested in _oci_nested_executions(runtime):
        execution = _check_execution(
            {"execution": nested},
            nested["parent_execution_id"],
            require_success=nested.get("execution_id") not in expected_failures,
            acceptance_run_id=acceptance_run_id,
            check_command=False,
        )
        if nested.get("execution_id") == (runtime.get("native_oci_load_execution") or {}).get("execution_id"):
            _fail(execution["terminal"]["exit_code"] != 0 and b"does not contain a manifest.json" in Path(execution["terminal"]["stderr_path"]).read_bytes(), "native OCI load rejection missing")
        _check_allowed_executable(execution, allowed_paths)
    _check_oci_archive_evidence(runtime, native_mounts, backend)
    _check_native_oci_load_evidence(runtime, acceptance_run_id, allowed_paths)


def _check_oci_archive_evidence(runtime: dict[str, Any], mounts=None, backend: str = "amd") -> None:
    native_mounts = runtime.get("requested_mounts", []) if mounts is None else mounts
    archive = runtime.get("archive_inspection")
    archive_identity = runtime.get("image_archive")
    _fail(isinstance(archive_identity, dict), "missing physical OCI image archive/layout for native closure")
    _fail(isinstance(archive, dict), "missing OCI archive inspection")
    document = _json_evidence(archive["oci_inspection_path"], archive["oci_inspection_digest"], "OCI archive inspection")
    _fail(document.get("record_digest") == _digest({key: value for key, value in document.items() if key != "record_digest"}), "OCI archive inspection content mismatch")
    _fail(document.get("record_type") == "oci_load_inspection" and document.get("execution_id") == runtime["execution"]["execution_id"] and document.get("acceptance_run_id") == runtime["execution"]["acceptance_run_id"], "OCI archive inspection execution identity mismatch")
    inspection = document["inspection"]
    _fail(archive.get("inspection") == inspection, "OCI archive embedded/detached inspection mismatch")
    _fail(archive.get("image_manifest_digest") == inspection["manifest_digest"] == runtime["image_manifest_digest"] and archive.get("image_config_digest") == inspection["config_digest"] == runtime["image_config_digest"], "OCI archive image identity mismatch")
    _fail(archive.get("layer_digests") == inspection["layer_digests"] == runtime["layer_digests"] and archive.get("diff_ids") == inspection["diff_ids"] == runtime["diff_ids"], "OCI archive layer identity mismatch")
    _fail(_file_digest(Path(archive_identity["path"])) == archive_identity["digest"], "OCI input archive digest mismatch")
    cache = inspection.get("loader_cache")
    _fail(not inspection.get("loader_cache_present") or cache is not None, "missing OCI archive loader-cache execution")
    try:
        image = inspect_oci_layout(
            Path(archive["oci_layout_path"]),
            expected_image_id=inspection["image_id"],
            expected_manifest_digest=inspection["manifest_digest"],
            execution_context={"execution": cache["execution"]} if cache else None,
        )
    except (OSError, ValueError, KeyError) as error:
        raise ParityError(f"invalid physical OCI archive inspection: {error}") from error
    _fail(image == inspection, "OCI archive physical/recorded inspection mismatch")
    with tempfile.TemporaryDirectory(prefix="rocm-archive-revalidation-") as temporary:
        normalized = Path(temporary) / "layout"
        docker = _prepare_oci_archive_layout(
            Path(archive_identity["path"]), runtime["image_reference"], normalized,
            selection_image=runtime["image_config_digest"], image_id=inspection.get("image_id"),
        )
        try:
            normalized_inspection = inspect_oci_layout(
                normalized,
                expected_image_id=inspection["image_id"],
                expected_manifest_digest=inspection["manifest_digest"],
                execution_context={"execution": cache["execution"]} if cache else None,
            )
        except (OSError, ValueError, KeyError) as error:
            raise ParityError(f"invalid normalized OCI archive inspection: {error}") from error
        _fail(normalized_inspection == inspection, "normalized OCI archive/recorded inspection mismatch")
        _check_oci_native_closure(normalized_inspection, native_mounts, backend)
        _validate_docker_oci_equivalence(inspection, docker)
        docker_evidence = None
        if docker is not None:
            docker_evidence = {
                key: value for key, value in docker.items()
                if key not in {"config_bytes", "layer_members"}
            }
        _fail(archive.get("archive_format") == (docker["archive_format"] if docker is not None else "oci"), "OCI archive format evidence mismatch")
        _fail(archive.get("docker_archive") == docker_evidence, "OCI archive Docker metadata evidence mismatch")
        if image["image_reference_annotations"] and runtime["image_reference"] not in image["image_reference_annotations"]:
            _fail(docker is not None and runtime["image_reference"] in docker["entry"]["RepoTags"], "OCI archive selected image reference mismatch")
    _check_oci_native_closure(image, native_mounts, backend)


def _check_native_oci_load_evidence(runtime: dict[str, Any], acceptance_run_id: str, allowed_paths: set[str]) -> None:
    identity = runtime["runtime_identity"]
    native = runtime.get("native_oci_load_execution")
    load = runtime.get("image_load_execution")
    conversion = runtime.get("docker_load_conversion")
    archive_identity = runtime.get("image_archive")
    export = runtime.get("image_export_execution")
    expected_parent = runtime.get("parent_execution_id") or runtime["execution"]["parent_execution_id"]
    if archive_identity is None:
        _fail(native is None and load is None and conversion is None and export is None, "unexpected image load evidence without an input archive")
    elif export is not None:
        _fail(native is None and load is None and conversion is None, "unexpected image load evidence for a daemon-exported archive")
        archive_path = Path(archive_identity["path"])
        _fail(archive_path.is_file() and _file_digest(archive_path) == archive_identity["digest"], "daemon-exported OCI archive identity mismatch")
        export_evidence = _check_execution(
            {"execution": export}, expected_parent, acceptance_run_id=acceptance_run_id, check_command=False,
        )
        _fail(export_evidence["invocation"]["argv"] == [identity["docker_cli_path"], "image", "save", "--output", str(archive_path), runtime["image_reference"]], "daemon image export command mismatch")
        _fail(export_evidence["invocation"]["executable_path"] == identity["docker_cli_path"] and export_evidence["invocation"]["executable_digest"] == identity["docker_cli_digest"], "daemon image export executable identity mismatch")
        _check_allowed_executable(export_evidence, allowed_paths)
    else:
        archive_path = Path(archive_identity["path"])
        _fail(archive_path.is_file() and _file_digest(archive_path) == archive_identity["digest"], "native OCI load archive identity mismatch")
        _fail(isinstance(load, dict) and load["parent_execution_id"] == expected_parent, "missing or unbound image load execution")
        if native is None:
            _fail(conversion is None, "unexpected OCI conversion without native rejection")
            load_path = archive_path
        else:
            _fail(native["parent_execution_id"] == expected_parent and load["execution_id"] != native["execution_id"], "native and converted OCI load executions are not distinct or unbound")
            native_evidence = _check_execution(
                {"execution": native}, expected_parent, require_success=False,
                acceptance_run_id=acceptance_run_id, check_command=False,
            )
            _fail(native_evidence["invocation"]["executable_path"] == identity["docker_cli_path"] and native_evidence["invocation"]["argv"][1:] == ["load", "--input", str(archive_path)] and native_evidence["invocation"]["executable_digest"] == identity["docker_cli_digest"], "native OCI load command mismatch")
            _fail(native_evidence["terminal"]["exit_code"] != 0 and b"does not contain a manifest.json" in Path(native_evidence["terminal"]["stderr_path"]).read_bytes(), "native OCI load rejection missing")
            _check_allowed_executable(native_evidence, allowed_paths)
            _fail(isinstance(conversion, dict), "missing OCI-to-Docker conversion after native load rejection")
            load_path = Path(conversion["docker_archive_path"])
        load_evidence = _check_execution(
            {"execution": load}, expected_parent, acceptance_run_id=acceptance_run_id, check_command=False,
        )
        _fail(load_evidence["invocation"]["executable_path"] == identity["docker_cli_path"] and load_evidence["invocation"]["argv"][1:] == ["load", "--input", str(load_path)] and load_evidence["invocation"]["executable_digest"] == identity["docker_cli_digest"], "native Docker image load command mismatch")
        _check_allowed_executable(load_evidence, allowed_paths)
        if conversion is not None:
            _fail(load_path.is_file() and _file_digest(load_path) == conversion["docker_archive_digest"], "converted Docker archive identity mismatch")
            _fail(conversion["image_manifest_digest"] == runtime["image_manifest_digest"] and conversion["image_config_digest"] == runtime["image_config_digest"], "converted image identity mismatch")
    inspect_record = runtime.get("image_inspect_execution")
    _fail(isinstance(inspect_record, dict) and inspect_record["parent_execution_id"] == expected_parent, "missing or unbound image inspect execution")
    inspect_execution = _check_execution(
        {"execution": inspect_record}, expected_parent, acceptance_run_id=acceptance_run_id, check_command=False,
    )
    _fail(inspect_execution["invocation"]["executable_path"] == identity["docker_cli_path"] and inspect_execution["invocation"]["argv"][1:] == ["image", "inspect", runtime["image_reference"]] and inspect_execution["invocation"]["executable_digest"] == identity["docker_cli_digest"], "native Docker image inspect command mismatch")
    _check_allowed_executable(inspect_execution, allowed_paths)
    inspected_values = json.loads(Path(inspect_execution["terminal"]["stdout_path"]).read_text())
    _fail(isinstance(inspected_values, list) and len(inspected_values) == 1 and inspected_values[0] == runtime["image_inspection"], "native Docker image inspect stdout/content mismatch")
    image_inspection = inspected_values[0]
    _fail(image_inspection.get("Id") == runtime["image_config_digest"], "native inspected image config identity mismatch")
    _fail((image_inspection.get("RootFS") or {}).get("Layers") == runtime["diff_ids"], "native inspected image rootfs mismatch")
    _fail((image_inspection.get("RepoDigests") or []) == runtime["image_repository_digests"], "native inspected repository digest mismatch")
    descriptor = image_inspection.get("Descriptor") or {}
    _fail(not descriptor.get("digest") or descriptor["digest"] == runtime["image_manifest_digest"], "native inspected image manifest mismatch")
    archive = runtime.get("archive_inspection")
    if archive is not None:
        original = archive["inspection"]
        original_config = (original["config"].get("config") or {})
        inspected_config = image_inspection.get("Config") or {}
        for key in ("Entrypoint", "Cmd", "Env"):
            _fail(inspected_config.get(key) == original_config.get(key), f"native inspected/archive config mismatch: {key}")
        _fail((inspected_config.get("WorkingDir") or "") == (original_config.get("WorkingDir") or "") and (inspected_config.get("User") or "") == (original_config.get("User") or ""), "native inspected/archive runtime config mismatch")
    if conversion is None:
        return
    inspection = _json_evidence(conversion["oci_inspection_path"], conversion["oci_inspection_digest"], "OCI conversion inspection")
    _fail(inspection.get("record_digest") == _digest({key: value for key, value in inspection.items() if key != "record_digest"}), "OCI conversion inspection content mismatch")
    original = inspection["inspection"]
    _fail(original == archive["inspection"], "OCI conversion/archive inspection mismatch")
    _fail(original["manifest_digest"] == runtime["image_manifest_digest"] and original["config_digest"] == runtime["image_config_digest"], "OCI conversion image identity mismatch")
    with tarfile.open(load_path, "r:*") as docker_archive:
        manifest = json.loads(docker_archive.extractfile("manifest.json").read())
        _fail(isinstance(manifest, list) and len(manifest) == 1, "converted Docker manifest coverage mismatch")
        entry = manifest[0]
        _fail(entry["RepoTags"] == [runtime["image_reference"]], "converted Docker image reference mismatch")
        config_name = f"{runtime['image_config_digest'].removeprefix('sha256:')}.json"
        _fail(entry["Config"] == config_name, "converted Docker config name mismatch")
        converted_config = docker_archive.extractfile(config_name).read()
        original_config = Path(conversion["oci_layout_path"]) / "blobs" / "sha256" / runtime["image_config_digest"].removeprefix("sha256:")
        _fail(original_config.is_file() and original_config.read_bytes() == converted_config, "converted Docker config bytes mismatch")
        _fail(json.loads(converted_config)["rootfs"]["diff_ids"] == original["diff_ids"], "converted Docker diff-ID coverage mismatch")
        _fail(len(entry["Layers"]) == len(original["layer_descriptors"]) == len(conversion["layers"]), "converted Docker layer coverage mismatch")
        for index, layer_name in enumerate(entry["Layers"]):
            descriptor = original["layer_descriptors"][index]
            evidence = conversion["layers"][index]
            _fail(layer_name == Path(evidence["docker_layer_path"]).name, "converted Docker layer name mismatch")
            _fail(descriptor["digest"] == evidence["source_digest"] and descriptor["mediaType"] == evidence["media_type"], "converted Docker layer source mismatch")
            source = Path(conversion["oci_layout_path"]) / "blobs" / "sha256" / descriptor["digest"].removeprefix("sha256:")
            _fail(source.is_file() and _file_digest(source) == descriptor["digest"], "converted Docker source-layer digest mismatch")
            layer_bytes = docker_archive.extractfile(layer_name).read()
            digest = "sha256:" + hashlib.sha256(layer_bytes).hexdigest()
            _fail(digest == original["diff_ids"][index] == evidence["diff_id"] == evidence["docker_layer_digest"], "converted Docker layer diff-ID mismatch")
            _fail(_file_digest(Path(evidence["docker_layer_path"])) == evidence["docker_layer_digest"], "converted Docker layer evidence mismatch")


def _check_oci_native_closure(image: dict[str, Any], mounts=(), backend: str = "amd") -> None:
    _fail(backend in {"amd", "nvidia"}, f"unsupported OCI native backend: {backend}")
    members = {
        member["path"]: member["inspection"]
        for member in image["native_elf_members"]
        if member["inspection"].get("object_type_id") != 1
    }
    environment = image.get("environment", {})
    _fail(not image.get("loader_cache_present") or image.get("loader_cache") is not None, "missing OCI loader-cache execution")
    _fail(not environment.get("LD_PRELOAD") and not environment.get("LD_AUDIT"), "OCI inherited loader hook")
    _fail(not image.get("ld_preload"), "OCI loader preload file is not permitted")
    with tempfile.TemporaryDirectory(prefix="rocm-oci-rootfs-") as temporary:
        root = Path(temporary)
        entries = {entry["path"]: entry for entry in image["rootfs_entries"]}
        for path in image["file_digests"]:
            entries.setdefault(path, {"path": path, "type": "file"})
        for path, entry in entries.items():
            destination = root.joinpath(*PurePosixPath(path).parts)
            if entry["type"] == "directory":
                destination.mkdir(parents=True, exist_ok=True)
            elif entry["type"] in {"file", "hardlink"}:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(b"")
        for path, entry in entries.items():
            destination = root.joinpath(*PurePosixPath(path).parts)
            if entry["type"] == "hardlink":
                target = root.joinpath(*PurePosixPath(entry["target"]).parts)
                destination.unlink()
                os.link(target, destination)
            elif entry["type"] == "symlink":
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.symlink_to(root.joinpath(*PurePosixPath(entry["target"]).parts))
        for mount in mounts:
            source = Path(mount["source"])
            target = mount["target"]
            _relative_path(target.lstrip("/"), "OCI native mount target")
            target = _logical_layer_path(entries, target.lstrip("/"), follow_final=True)
            destination = root.joinpath(*PurePosixPath(target).parts)
            if mount.get("source_type") == "directory":
                _fail(source.is_dir(), f"OCI native mount directory is missing for {source}")
                identity, mounted_entries = _tree_identity(source)
                _fail(identity == mount["source_digest"], f"OCI native mount identity mismatch for {source}")
                shadowed = {target, target + "/"}
                members = {path: inspection for path, inspection in members.items() if not any(path == prefix or path.startswith(prefix) for prefix in shadowed)}
                if destination.is_dir() and not destination.is_symlink():
                    shutil.rmtree(destination)
                elif destination.exists() or destination.is_symlink():
                    destination.unlink()
                destination.mkdir(parents=True)
                native = False
                links = []
                for entry in mounted_entries:
                    relative = entry["path"]
                    _relative_path(relative, "OCI native mount member")
                    mounted_path = destination.joinpath(*PurePosixPath(relative).parts)
                    if entry["type"] == "directory":
                        mounted_path.mkdir(parents=True, exist_ok=True)
                        continue
                    mounted_path.parent.mkdir(parents=True, exist_ok=True)
                    if entry["type"] in {"symlink", "hardlink"}:
                        links.append((entry, mounted_path))
                        continue
                    content = (source / relative).read_bytes()
                    mounted_path.write_bytes(b"")
                    if not content.startswith(b"\x7fELF"):
                        continue
                    native = True
                    logical = f"{target}/{relative}" if target else relative
                    members[logical] = inspect_elf_bytes(content, str(source / relative))
                for entry, mounted_path in links:
                    if entry["type"] == "symlink":
                        mounted_path.symlink_to(entry["target"])
                    else:
                        link_target = destination.joinpath(*PurePosixPath(entry["target"]).parts)
                        os.link(link_target, mounted_path)
                _fail(not native or mount.get("read_only") is True, f"OCI native mount is not read-only for {source}")
                continue
            _fail(mount.get("source_type") == "file", f"unsupported OCI native mount type for {source}")
            _fail(source.is_file() and _file_digest(source) == mount["source_digest"], f"OCI native mount identity mismatch for {source}")
            content = source.read_bytes()
            if content.startswith(b"\x7fELF"):
                _fail(mount.get("read_only") is True, f"OCI native mount is not read-only for {source}")
                members[target] = inspect_elf_bytes(content, str(source))
            else:
                members.pop(target, None)
            _fail(not destination.is_dir(), f"OCI native mount target is a directory: {mount['target']}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"")
        objects = {}
        for path, inspection in members.items():
            physical = root.joinpath(*PurePosixPath(path).parts).resolve(strict=True)
            _fail(inspection["elf_class"] == "ELF64" and inspection["machine"] == 62, f"unsupported OCI ELF provider for {path}")
            objects.setdefault(physical, (path, inspection))
        objects = {logical: (physical, inspection) for physical, (logical, inspection) in objects.items()}

        def confined(value: str) -> str:
            return str(root / value.lstrip("/")) if value.startswith("/") else value

        library_path = [confined(value) for value in re.split(r"[:;]", environment.get("LD_LIBRARY_PATH", ""))] if environment.get("LD_LIBRARY_PATH") else []
        cache = image.get("loader_cache") or {}
        if cache:
            tool = Path(cache["tool_path"])
            _fail(_file_digest(tool) == cache["tool_digest"], "OCI loader-cache tool identity mismatch")
            cache_execution_record = cache.get("execution")
            _fail(isinstance(cache_execution_record, dict), "missing OCI loader-cache execution")
            cache_execution = _check_execution(
                {"execution": cache_execution_record}, cache_execution_record["parent_execution_id"], acceptance_run_id=cache_execution_record["acceptance_run_id"], check_command=False,
            )
            _fail(cache_execution["invocation"]["argv"][:3] == [cache["tool_path"], "-p", "-C"], "OCI loader-cache command mismatch")
            _fail(cache_execution["invocation"]["executable_digest"] == cache["tool_digest"], "OCI loader-cache executable mismatch")
            cache_path = Path(cache_execution["invocation"]["argv"][3])
            _fail(_file_digest(cache_path) == cache["cache_digest"], "OCI loader-cache content digest mismatch")
            parsed_cache = {}
            for line in Path(cache_execution["terminal"]["stdout_path"]).read_text().splitlines():
                soname = line.partition("(")[0].strip()
                target = line.partition(" => ")[2]
                if target:
                    parsed_cache.setdefault(soname, []).append(target.lstrip("/"))
            _fail(parsed_cache == cache["objects"], "OCI loader-cache output mismatch")
        cache_entries = []
        cached_objects = {
            soname: [str(root.joinpath(*PurePosixPath(path).parts)) for path in paths]
            for soname, paths in cache.get("objects", {}).items()
        }
        default_paths = [str(root / path.lstrip("/")) for path in DEFAULT_LIBRARY_PATHS]
        try:
            configured_working_directory = _canonical_container_working_dir(image.get("config", {}).get("config", {}).get("WorkingDir"))
        except ValueError as error:
            raise ParityError(str(error)) from error
        working_directory = root.joinpath(*PurePosixPath(configured_working_directory.lstrip("/")).parts)
        _fail(working_directory.resolve(strict=False).is_relative_to(root.resolve(strict=True)), "OCI working directory escapes the temporary root")
        working_directory.mkdir(parents=True, exist_ok=True)
        inspections = {
            path: {
                **original,
                "rpath": [confined(value) for value in original.get("rpath", [])],
                "runpath": [confined(value) for value in original.get("runpath", [])],
            }
            for path, original in members.items()
        }
        referenced = set()
        for candidate, inspection in members.items():
            for original in members.values():
                for _, needed in [("needed", value) for value in original["needed"]] + loader_dependencies(original):
                    if needed.startswith("/"):
                        matches = candidate == needed.lstrip("/")
                    else:
                        matches = PurePosixPath(candidate).name == needed or inspection.get("soname") == needed
                    if matches:
                        referenced.add(candidate)
        roots = sorted(set(members) - referenced) or sorted(members)
        completed = set()
        covered = set()
        resolutions = {}
        nvidia_cuda_closure = False
        validations = 0

        def validate_member(path, inherited, active):
            nonlocal validations, nvidia_cuda_closure
            key = (path, tuple(ancestor for ancestor, _ in inherited))
            if key in completed or path in active:
                return
            validations += 1
            _fail(validations <= 10000, "OCI native dependency inheritance validation limit exceeded")
            original = members[path]
            inspection = inspections[path]
            consumer = root.joinpath(*PurePosixPath(path).parts)
            dependencies = [("needed", needed) for needed in original["needed"]] + loader_dependencies(original)
            for via, needed in dependencies:
                identity = " ".join([needed, original.get("soname") or "", *original.get("rpath", []), *original.get("runpath", [])]).lower()
                if backend == "amd":
                    _fail(not any(token in identity for token in AMD_FORBIDDEN_LIBRARIES), f"NVIDIA OCI dependency for {path}:{needed}")
                elif any(token in identity for token in AMD_FORBIDDEN_LIBRARIES):
                    nvidia_cuda_closure = True
                selected_needed = str(root / needed.lstrip("/")) if needed.startswith("/") else needed
                try:
                    resolved = resolve_library(
                        selected_needed,
                        consumer=consumer,
                        inspection=inspection,
                        objects=objects,
                        library_path=library_path,
                        cache_entries=cache_entries,
                        working_directory=working_directory,
                        default_library_paths=default_paths,
                        cached_objects=cached_objects,
                        inherited_rpaths=inherited,
                    )
                except ValueError as error:
                    raise ParityError(f"invalid OCI native dependency for {path}:{needed}: {error}") from error
                provider = objects[resolved][1]
                _fail(provider["elf_class"] == original["elf_class"] and provider["machine"] == original["machine"], f"OCI dependency architecture mismatch for {path}:{needed}")
                if backend == "amd":
                    _fail(not any(token in resolved.lower() for token in AMD_FORBIDDEN_LIBRARIES), f"NVIDIA OCI dependency for {path}:{needed} resolved as {resolved}")
                elif any(token in resolved.lower() for token in AMD_FORBIDDEN_LIBRARIES):
                    nvidia_cuda_closure = True
                resolution_key = (path, needed)
                previous = resolutions.setdefault(resolution_key, resolved)
                _fail(previous == resolved, f"conflicting OCI provider selection for {path}:{needed}: {previous} != {resolved}")
                validate_member(resolved, [(consumer, inspection), *inherited], active | {path})
            completed.add(key)
            covered.add(path)

        for path in roots:
            validate_member(path, (), frozenset())
        for path in sorted(members):
            if path not in covered:
                validate_member(path, (), frozenset())
        if backend == "nvidia" and members:
            _fail(nvidia_cuda_closure, "NVIDIA OCI CUDA closure missing")


def _check_test_results(component: dict[str, Any], run: dict[str, Any], evaluation_commit: str, behavior_ids: set[str]) -> None:
    _fail(run["commit"] == evaluation_commit, f"stale validation run at {run['commit']}")
    ids = [test["test_id"] for test in run["test_results"]]
    _unique(ids, f"test IDs in {run['kind']} run")
    _fail(set(run["result_digests"]) == set(ids), f"result digest coverage mismatch for {run['run_id']}")
    for test in run["test_results"]:
        _fail(set(test["behavior_ids"]).issubset(behavior_ids), f"unknown behavior coverage for {test['test_id']}")
        _fail(set(test["artifact_paths"]).issubset(run["artifact_digests"]), f"unmanifested test artifact for {test['test_id']}")
        _fail(set(test["behavior_ids"]).issubset(run["workload_digests"]), f"missing workload identity for {test['test_id']}")
        if test["evidence_role"] == "positive":
            owned = set(_artifacts(component, run["backend"]))
            _fail(set(test["artifact_paths"]).issubset(owned), f"cross-component test artifact for {test['test_id']}")
            if owned:
                _fail(bool(test["artifact_paths"]), f"artifact-free positive test {test['test_id']}")
            else:
                _fail("no_installed_artifact_disposition" in component and "test-fixture" in run["backend_input_digests"], f"missing fixture identity for {test['test_id']}")
        if test["evidence_role"] == "negative":
            rejection = test["rejection"]
            _fail(rejection["behavior_id"] in behavior_ids and rejection["behavior_id"] in test["behavior_ids"], f"unrelated negative test {test['test_id']}")
        _fail(test["expected"] == test["passed"] + test["failed"] + test["unverified"], f"invalid test count for {test['test_id']}")
        if test["outcome"] == "passed":
            _fail(test["expected"] == test["passed"] and test["failed"] == 0 and test["unverified"] == 0, f"passing outcome with incomplete result for {test['test_id']}")
        elif test["outcome"] == "failed":
            _fail(test["failed"] > 0, f"failed outcome without failure for {test['test_id']}")
        else:
            _fail(test["unverified"] > 0 and "unverified_reason" in test, f"unverified outcome without reason for {test['test_id']}")
        _check_junit(run["evidence_root"], test, component["id"], run["backend"])
        execution = _check_execution(test, run["execution"]["execution_id"], test["outcome"] == "passed" and test["evidence_role"] != "negative", run["acceptance_run_id"], check_command=not test.get("endpoint_platform_ids"))
        if test["evidence_role"] == "negative" or test["outcome"] == "failed":
            _fail(execution["terminal"]["exit_code"] != 0, f"expected child rejection/failure missing for {test['test_id']}")
        if test["evidence_role"] == "negative":
            rejection = test["rejection"]
            _fail(rejection["configuration_digest"] == run["configuration_digest"], f"negative rejection configuration mismatch for {test['test_id']}")
            output = Path(execution["invocation"]["stdout_path"]).read_text()
            _fail(rejection["diagnostic"] in output, f"negative rejection diagnostic mismatch for {test['test_id']}")
        _fail(_file_digest(Path(execution["invocation"]["stdout_path"])) == run["result_digests"][test["test_id"]], f"raw test result digest mismatch for {test['test_id']}")


def _check_unique_leaf_test_ids(component: dict[str, Any]) -> None:
    seen: set[tuple[str, str]] = set()
    for run in component["validation_runs"]:
        for test in run["test_results"]:
            key = (run["backend"], test["test_id"])
            _fail(key not in seen, f"duplicate or contradictory test evidence for {key}")
            seen.add(key)


def numerical_policy(profile: str, metric: str, datatype: str, behavior: dict[str, Any] | None = None) -> dict[str, Any]:
    behavior = behavior or {}
    protocol = behavior.get("comparison_protocol", {})
    if profile == "detector":
        _fail(set(protocol) == {"detector_iou_threshold", "detector_confidence_threshold"}, "missing detector matching protocol")
    if profile == "tracker":
        _fail(set(protocol) == {"tracker_iou_threshold"}, "missing tracker matching protocol")
    common = {"units": "percentage-point", "aggregation": "max-absolute-difference", "comparator": "absolute-difference-v1", "comparator_version": "1", "minimum_samples": 1, "comparison_protocol": protocol}
    if profile == "tensor" and metric == "elementwise-error" and datatype == "INT8":
        threshold = {"max_error": 1}
        common.update(units="codes", aggregation="max-absolute-code-difference", comparator="integer-code-v1")
    elif profile == "tensor" and metric == "elementwise-error":
        tolerances = {"FP32": (1e-5, 1e-4), "FP16": (1e-3, 1e-2)}.get(datatype)
        _fail(tolerances is not None, f"unknown tensor datatype {datatype}")
        atol, rtol = tolerances
        threshold = {"atol": atol, "rtol": rtol, "max_normalized_error": 1}
        common.update(units="normalized-error", aggregation="max-normalized-element-error", comparator="paired-element-v1")
    elif profile == "tensor" and metric in {"scale", "zero-point"}:
        threshold = {"max_error": 0}
        common.update(units="exact-value", aggregation="max-absolute-difference", comparator="exact-scalar-v1")
    elif profile == "tensor" and metric == "calibration-scale":
        threshold = {"atol": 0, "rtol": 1e-3, "max_normalized_error": 1}
        common.update(units="normalized-error", aggregation="max-normalized-element-error", comparator="paired-element-v1")
    elif profile == "image" and metric == "pixel-max-abs-error":
        operation = behavior.get("image_operation")
        significant_bits = behavior.get("significant_bits")
        _fail(operation in {"lossless", "color-conversion", "resize"}, "missing image operation policy")
        _fail(bool(behavior.get("pixel_format")) and significant_bits is not None, "missing image format policy")
        if datatype in {"FP16", "FP32"}:
            _fail(operation == "resize", "floating-point image policy applies only to resize")
            threshold = {"atol": 1e-3, "rtol": 1e-2, "max_normalized_error": 1} if datatype == "FP16" else {"atol": 1e-5, "rtol": 1e-4, "max_normalized_error": 1}
            common.update(units="normalized-error", aggregation="max-normalized-element-error", comparator="paired-element-v1")
        else:
            threshold = {"max_error": 0 if operation == "lossless" else 1 if operation == "color-conversion" else 2 * (2 ** max(0, significant_bits - 8))}
            common.update(units="significant-bit-LSB", aggregation="max-per-plane-per-pixel", comparator="plane-error-v1")
    elif profile == "image" and metric == "psnr":
        _fail(behavior.get("image_operation") == "resize", "PSNR policy applies only to resize")
        threshold = {"min_value": 50}
        common.update(units="dB", aggregation="per-plane", comparator="psnr-v1")
    else:
        threshold = {
            ("detector", "mAP"): {"max_error": 0.5}, ("detector", "recall"): {"max_error": 0.5},
            ("classifier", "top-1"): {"max_error": 0.1}, ("segmentation", "mIoU"): {"max_error": 0.5},
            ("tracker", "MOTA"): {"max_error": 1}, ("tracker", "IDF1"): {"max_error": 1},
            ("tracker", "HOTA"): {"max_error": 1}, ("tracker", "ID-switches-relative-increase"): {"max_error": 0.02},
        }.get((profile, metric))
        _fail(threshold is not None, f"unknown canonical numerical policy for {profile}/{metric}/{datatype}")
        if profile == "tracker" and metric == "ID-switches-relative-increase":
            common.update(units="relative-increase", aggregation="sequence-total", comparator="tracker-id-switches-v1")
    identity = {"profile": profile, "metric": metric, "datatype": datatype, "threshold": threshold, "behavior": {key: behavior.get(key) for key in ("image_operation", "pixel_format", "significant_bits", "container_bits", "significant_shift", "packed_format", "planes", "plane_roles", "field_datatypes")}, "comparison_protocol": protocol}
    return {"name": f"deepstream-rocm-{profile}-{metric}", "version": "1", "digest": _digest(identity), "threshold": threshold, **common}


def _tensor_number(value: Any) -> tuple[float | None, str | None]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value), None
    if value in {"NaN", "Infinity", "-Infinity"}:
        return None, value
    raise ParityError(f"invalid tensor scalar {value!r}")


def _classify_tensor(values: list[Any]) -> dict[str, int]:
    counts = {"nan": 0, "positive_infinity": 0, "negative_infinity": 0}
    for value in values:
        _, classification = _tensor_number(value)
        if classification == "NaN":
            counts["nan"] += 1
        elif classification == "Infinity":
            counts["positive_infinity"] += 1
        elif classification == "-Infinity":
            counts["negative_infinity"] += 1
    return counts


def normalized_tensor_error(sample: dict[str, Any], atol: float, rtol: float, nan_inf_policy: str = "error") -> float:
    records = sample.get("records", [sample])
    errors = []
    for record in records:
        _fail(math.prod(record["shape"]) == len(record["reference"]) == len(record["amd"]), "tensor shape/value count mismatch")
        errors.append(normalized_elementwise_error(record["reference"], record["amd"], atol, rtol, nan_inf_policy))
    return max(errors)


def _nearest_rank(samples: list[float], percentile: float) -> float:
    ordered = sorted(samples)
    return ordered[max(0, math.ceil(percentile * len(ordered)) - 1)]


def _required_oracles(behavior: dict[str, Any], catalog_record: dict[str, Any]) -> set[tuple[str, str]]:
    profile = behavior["numerical_profile"]
    if profile in {"codec", "audio", "other"}:
        specialized = catalog_record.get("specialized_oracles", [])
        required = {(record["metric"], record["scope"]) for record in specialized}
        comparators = {record["comparator"] for record in specialized}
        if comparators.intersection({"reid-rank1-v1", "reid-embedding-v1"}):
            _fail({"reid-rank1-v1", "reid-embedding-v1"}.issubset(comparators), "ReID requires both Rank-1 and embedding comparators")
            _fail(("embedding-error", "per-element") in required, "ReID requires per-element embedding evidence")
            required.add(("embedding-error", "per-element"))
        return required
    if profile == "tensor":
        return {(metric, "per-element") for metric in catalog_record.get("tensor_metrics", ["elementwise-error"])}
    if profile == "image":
        result = {("pixel-max-abs-error", "per-plane-per-pixel")}
        if behavior.get("image_operation") == "resize":
            result.add(("psnr", "per-plane"))
        return result
    if profile == "tracker":
        return {(metric, "overall") for metric in ("MOTA", "IDF1", "HOTA", "ID-switches-relative-increase")}
    metrics = {"detector": ("mAP", "recall"), "classifier": ("top-1",), "segmentation": ("mIoU",)}.get(profile)
    _fail(metrics is not None, f"missing numerical policy for {profile}/{behavior['id']}")
    classes = behavior.get("numerical_classes", [])
    _fail(bool(classes), f"missing numerical classes for {behavior['id']}")
    return {(metric, scope) for metric in metrics for scope in ["overall", *[f"class:{name}" for name in classes]]}


def _requires_relaxation(policy: dict[str, float], actual: dict[str, float]) -> bool:
    for key in ("atol", "rtol", "max_error", "max_normalized_error", "max_value"):
        if key in policy and actual[key] > policy[key]:
            return True
    return "min_value" in policy and actual["min_value"] < policy["min_value"]


def _check_raw_result_binding(record: dict[str, Any], behavior_id: str, profile: str, collection: dict[str, Any], backend: str, test_id: str | None = None) -> dict[str, Any]:
    binding = record.get("raw_result_manifests", {}).get(behavior_id)
    _fail(binding is not None, f"missing {backend} raw result manifest for {behavior_id}")
    evidence_root = Path(record["evidence_root"]).resolve()
    manifest_path = Path(binding["path"])
    _fail(manifest_path.is_absolute() and manifest_path.resolve().is_relative_to(evidence_root), f"escaping {backend} raw result manifest for {behavior_id}")
    _fail(_file_digest(manifest_path) == binding["digest"], f"{backend} raw result manifest digest mismatch for {behavior_id}")
    manifest_bytes = manifest_path.read_bytes()
    try:
        manifest = json.loads(manifest_bytes)
        _fail(isinstance(manifest, dict), f"invalid {backend} raw result manifest for {behavior_id}")
        artifact_path = manifest_path.parent / manifest["raw_result_path"]
        _fail(artifact_path.resolve().is_relative_to(evidence_root), f"escaping {backend} raw result artifact for {behavior_id}")
        artifact_bytes = artifact_path.read_bytes()
        if backend == "reference":
            producer = record
            expected_result_digest = record["output_digest"]
        else:
            producer = next(test for test in record["test_results"] if behavior_id in test["behavior_ids"] and (test_id is None or test["test_id"] == test_id))
            expected_result_digest = record["result_digests"][producer["test_id"]]
        validate_result_manifest(profile, collection, backend, manifest_bytes, artifact_bytes, producer["execution"]["execution_id"], expected_result_digest)
        execution = _check_execution(
            producer,
            producer["execution"]["parent_execution_id"],
            acceptance_run_id=producer["execution"]["acceptance_run_id"],
            check_command=False,
        )
        _fail(manifest.get("producer_execution_id") == producer["execution"]["execution_id"], f"{backend} producer execution identity mismatch for {behavior_id}")
        _fail(manifest.get("producer_result_digest") == expected_result_digest, f"{backend} producer result digest mismatch for {behavior_id}")
        started = execution["invocation"]["started_wall_ns"]
        ended = execution["terminal"]["ended_wall_ns"]
        _fail(started <= artifact_path.stat().st_mtime_ns <= ended and started <= manifest_path.stat().st_mtime_ns <= ended, f"{backend} raw result creation outside producer interval for {behavior_id}: artifact={artifact_path.stat().st_mtime_ns} manifest={manifest_path.stat().st_mtime_ns} started={started} ended={ended}")
    except (KeyError, TypeError, UnicodeError, json.JSONDecodeError, OSError, ValueError) as error:
        raise ParityError(f"invalid {backend} raw result binding for {behavior_id}: {error}") from error
    return manifest


def _check_relaxation_distribution(
    approval: dict[str, Any],
    component: dict[str, Any],
    behavior: dict[str, Any],
    oracle: dict[str, Any],
    reference: dict[str, Any],
    run: dict[str, Any],
    sample: dict[str, Any],
    computed: dict[str, Any],
    registry: dict[str, Any],
) -> None:
    behavior_id = behavior["id"]
    evidence = _resolve_raw_document(registry, approval["distributional_evidence"], run["evidence_root"], f"relaxation distribution for {behavior_id}")
    expected_observations = [{"key": key, "value": computed["scope_values"][key]} for key in sorted(computed["scope_values"])]
    values = [record["value"] for record in expected_observations]
    expected_statistics = {
        "count": len(values),
        "min": min(values),
        "max": max(values),
        "mean": math.fsum(values) / len(values),
        "p95": _nearest_rank(values, 0.95),
    }
    expected_identity = {
        "schema": "deepstream-rocm-distribution-evidence-v1",
        "component_id": component["id"],
        "behavior_id": behavior_id,
        "reference_run_id": reference["run_id"],
        "validation_run_id": run["run_id"],
        "test_id": oracle["measured"]["test_id"],
        "reference_execution_id": reference["execution"]["execution_id"],
        "amd_execution_id": run["execution"]["execution_id"],
        "workload_digest": run["workload_digests"][behavior_id],
        "raw_digest": oracle["measured"]["raw_digest"],
        "reference_result_digest": oracle["reference_raw_result_digest"],
        "amd_result_digest": oracle["measured"]["raw_result_digest"],
        "dataset_digest": sample["dataset_digest"],
        "annotation_digest": sample["annotation_digest"],
        "evaluation_manifest_digest": oracle["coverage"]["manifest_digest"],
        "policy_digest": oracle["policy"]["digest"],
        "metric": oracle["metric"],
        "scope": oracle["scope"],
        "binding_datatype": oracle["binding_datatype"],
        "policy_threshold": oracle["policy_threshold"],
        "threshold": oracle["threshold"],
        "sample_count": computed["sample_count"],
    }
    _fail(all(evidence.get(key) == value for key, value in expected_identity.items()), f"distribution evidence identity mismatch for {behavior_id}")
    _fail(evidence.get("observations") == expected_observations, f"distribution observations mismatch for {behavior_id}")
    statistics = evidence.get("statistics", {})
    _fail(statistics.get("count") == expected_statistics["count"], f"distribution sample count mismatch for {behavior_id}")
    for key in ("min", "max", "mean", "p95"):
        _fail(isinstance(statistics.get(key), (int, float)) and not isinstance(statistics.get(key), bool) and math.isclose(statistics[key], expected_statistics[key], rel_tol=1e-9, abs_tol=1e-12), f"distribution statistic {key} mismatch for {behavior_id}")
    _fail(len(set(approval["reviewers"])) == 2 and evidence.get("reviewers") == approval["reviewers"], f"distribution reviewer mismatch for {behavior_id}")
    for key in ("max_error", "max_normalized_error", "max_value"):
        if key in oracle["threshold"]:
            _fail(expected_statistics["max"] <= oracle["threshold"][key], f"distribution exceeds relaxed {key} for {behavior_id}")
    if "min_value" in oracle["threshold"]:
        _fail(expected_statistics["min"] >= oracle["threshold"]["min_value"], f"distribution falls below relaxed minimum for {behavior_id}")


def _check_numerical(component: dict[str, Any], behavior: dict[str, Any], catalog_record: dict[str, Any], baseline_runs: dict[str, Any], current_runs: dict[str, Any], numerical_samples: dict[str, Any], distribution_evidence: dict[str, Any]) -> None:
    oracles = behavior.get("oracles", [])
    actual = [(oracle["metric"], oracle["scope"]) for oracle in oracles]
    _fail(len(actual) == len(set(actual)), f"duplicate numerical oracle for {behavior['id']}")
    _fail(set(actual) == _required_oracles(behavior, catalog_record), f"incomplete numerical coverage for {behavior['id']}")
    _fail(len({oracle["measured"]["raw_digest"] for oracle in oracles}) == 1, f"numerical metric family uses multiple raw collections for {behavior['id']}")
    _fail(len({oracle["reference_run_id"] for oracle in oracles}) == 1, f"numerical metric family uses multiple CUDA runs for {behavior['id']}")
    _fail(len({oracle["measured"]["validation_run_id"] for oracle in oracles}) == 1, f"numerical metric family uses multiple AMD runs for {behavior['id']}")
    evaluation_entries = catalog_record.get("evaluation_manifests", [])
    evaluation = {(entry["metric"], entry["scope"]): entry for entry in evaluation_entries}
    _fail(len(evaluation) == len(evaluation_entries) and set(evaluation) == set(actual), f"evaluation manifest coverage mismatch for {behavior['id']}")
    specialized = {(record["metric"], record["scope"]): record for record in catalog_record.get("specialized_oracles", [])}
    profile = behavior["numerical_profile"]
    if profile == "classifier":
        for oracle in oracles:
            if not oracle["scope"].startswith("class:"):
                continue
            class_name = oracle["scope"].removeprefix("class:")
            sample = numerical_samples.get(oracle["measured"]["raw_digest"])
            if sample is None:
                continue
            annotation_count = sum(
                isinstance(record.get("annotation"), dict) and record["annotation"].get("class_id") == class_name
                for record in sample.get("records", [])
            )
            _fail(annotation_count > 0, f"undefined classifier accuracy for {class_name} scope with zero annotations")
    for oracle in oracles:
        key = (oracle["metric"], oracle["scope"])
        evaluation_entry = evaluation[key]
        coverage_document = oracle["coverage"]
        _fail(len(set(evaluation_entry["reviewers"])) == 2 and evaluation_entry["document"] == coverage_document, f"unreviewed or unpinned evaluation manifest for {behavior['id']}:{key}")
        if profile in {"codec", "audio", "other"}:
            spec = specialized[key]
            policy = {**spec, "name": "catalog-specialized-numerical-policy", "version": "1", "digest": _digest(spec)}
            for field in ("units", "aggregation", "comparator", "comparator_version", "binding_datatype"):
                _fail(oracle[field] == spec[field], f"specialized policy {field} mismatch for {behavior['id']}")
            quality_comparator = spec["comparator"] in {"psnr-v1", "ssim-v1"}
            upper_bounds = {"max_error", "max_normalized_error", "max_value"}
            _fail(
                ("min_value" in spec["threshold"] and not upper_bounds.intersection(spec["threshold"]))
                if quality_comparator
                else (bool(upper_bounds.intersection(spec["threshold"])) and "min_value" not in spec["threshold"]),
                f"specialized threshold direction mismatch for {behavior['id']}:{spec['comparator']}",
            )
        else:
            policy = numerical_policy(profile, oracle["metric"], oracle["binding_datatype"], behavior)
            for field in ("units", "aggregation", "comparator", "comparator_version"):
                _fail(oracle[field] == policy[field], f"numerical policy {field} mismatch for {behavior['id']}")
        _fail(oracle["policy"] == {key: policy[key] for key in ("name", "version", "digest")}, f"unknown numerical policy for {behavior['id']}")
        _fail(oracle["policy_threshold"] == policy["threshold"], f"policy threshold mismatch for {behavior['id']}")
        _fail(oracle["nan_inf_policy"] == catalog_record.get("nan_inf_policy", "error"), f"nonfinite policy mismatch for {behavior['id']}")
        reference = baseline_runs.get(oracle["reference_run_id"])
        _fail(reference is not None and reference["backend"] == "nvidia", f"missing CUDA reference run for {behavior['id']}")
        _fail(reference["output_digest"] == oracle["reference_digest"], f"reference output digest mismatch for {behavior['id']}")
        measured = oracle["measured"]
        run = current_runs.get(measured["validation_run_id"])
        _fail(run is not None and run["component_id"] == component["id"] and run["backend"] == "amd", f"unbound numerical AMD run for {behavior['id']}")
        test = next((test for test in run["test_results"] if test["test_id"] == measured["test_id"]), None)
        _fail(test is not None and behavior["id"] in test["behavior_ids"] and test["evidence_role"] == "positive" and test["outcome"] == "passed", f"unbound numerical test for {behavior['id']}")
        _fail(run["result_digests"][measured["test_id"]] == measured["result_digest"], f"numerical result digest mismatch for {behavior['id']}")
        _fail(run["workload_digests"][behavior["id"]] == reference["workload_digest"], f"numerical workload mismatch for {behavior['id']}")
        _fail(run["configuration_digest"] == reference["configuration_digest"], f"numerical configuration mismatch for {behavior['id']}")
        _fail(run["input_digests"] == reference["input_digests"], f"numerical input mismatch for {behavior['id']}")
        _fail(set(catalog_record["semantic_input_keys"]).issubset(run["input_digests"]), f"missing semantic inputs for {behavior['id']}")
        threshold = oracle["threshold"]
        _fail(set(threshold) == set(oracle["policy_threshold"]), f"threshold key-set mismatch for {behavior['id']}")
        _fail(any(key in threshold for key in ("max_error", "max_normalized_error", "min_value", "max_value")), f"unenforced numerical threshold for {behavior['id']}")
        if _requires_relaxation(oracle["policy_threshold"], threshold):
            approval = oracle.get("relaxation_approval", {})
            _fail(len(set(approval.get("reviewers", []))) == 2 and bool(approval.get("distributional_evidence")), f"unapproved numerical relaxation for {behavior['id']}")
        sample = numerical_samples.get(measured["raw_digest"])
        _fail(sample is not None and _digest(sample) == measured["raw_digest"], f"unresolved {profile} evidence for {behavior['id']}")
        reference_manifest = _check_raw_result_binding(reference, behavior["id"], profile, sample, "reference")
        amd_manifest = _check_raw_result_binding(run, behavior["id"], profile, sample, "amd", measured["test_id"])
        _fail(sample["reference_result_digest"] == oracle["reference_raw_result_digest"] == reference_manifest["raw_result_digest"], f"{profile} reference artifact binding mismatch for {behavior['id']}")
        _fail(sample["amd_result_digest"] == measured["raw_result_digest"] == amd_manifest["raw_result_digest"], f"{profile} AMD artifact binding mismatch for {behavior['id']}")
        _fail(oracle["binding_datatype"] == reference_manifest["output_binding_datatype"] == amd_manifest["output_binding_datatype"], f"{profile} physical output datatype mismatch for {behavior['id']}")
        _relative_path(sample["evidence_path"], f"raw {profile} evidence")
        raw_path = Path(run["evidence_root"]) / sample["evidence_path"]
        _fail(_file_digest(raw_path) == measured["raw_digest"], f"physical {profile} raw evidence digest mismatch for {behavior['id']}")
        canonical_raw = json.dumps(sample, sort_keys=True, separators=(",", ":")).encode()
        _fail(raw_path.read_bytes() == canonical_raw, f"noncanonical physical {profile} raw evidence for {behavior['id']}")
        _fail(sample["dataset_digest"] == run["input_digests"].get("dataset") == reference["input_digests"].get("dataset"), f"raw dataset identity mismatch for {behavior['id']}")
        _fail(sample["annotation_digest"] == run["input_digests"].get("annotations") == reference["input_digests"].get("annotations"), f"raw annotation identity mismatch for {behavior['id']}")
        comparator_policy = {
            **behavior,
            **policy,
            **policy.get("comparison_protocol", {}),
            "threshold": policy["threshold"],
            "binding_datatype": oracle["binding_datatype"],
            "nan_inf_policy": oracle["nan_inf_policy"],
        }
        try:
            expected = compute_metric(profile, oracle["metric"], oracle["scope"], sample, comparator_policy)
            validate_coverage(sample, coverage_document, profile, oracle["metric"], oracle["scope"], expected)
            if profile in {"detector", "classifier", "segmentation"} or comparator_policy.get("comparator") in {"instance-ap-v1", "instance-pq-v1", "reid-rank1-v1"}:
                validate_class_scopes(coverage_document, expected, threshold, oracle["scope"])
        except ZeroDivisionError as error:
            raise ParityError(f"undefined {profile} scope for {behavior['id']}:{oracle['scope']}: zero annotations") from error
        except (KeyError, ValueError, OverflowError) as error:
            raise ParityError(f"invalid {profile} raw evidence for {behavior['id']}: {error}") from error
        _fail(measured["sample_count"] == oracle["sample_count"] == expected["sample_count"] and expected["sample_count"] >= policy["minimum_samples"], f"oracle sample count mismatch for {behavior['id']}")
        _fail(measured.get("scope_values") == expected["scope_values"], f"{profile} scope-value mismatch for {behavior['id']}")
        _fail(measured.get("classifications") == expected["classifications"], f"{profile} nonfinite classification mismatch for {behavior['id']}")
        value = measured["value"]
        _fail(math.isclose(value, expected["value"], rel_tol=1e-9, abs_tol=1e-12), f"{profile} comparator mismatch for {behavior['id']}")
        if _requires_relaxation(oracle["policy_threshold"], threshold):
            _check_relaxation_distribution(approval, component, behavior, oracle, reference, run, sample, expected, distribution_evidence)
        if oracle["metric"] == "ID-switches-relative-increase":
            counts = oracle.get("tracker_counts")
            _fail(counts is not None and counts == expected["counts"], f"tracker count evidence mismatch for {behavior['id']}")
        if oracle["metric"] != "ID-switches-relative-increase" and any(key in threshold for key in ("max_error", "max_normalized_error")):
            _fail(value >= 0, f"negative error measurement for {behavior['id']}")
        if "max_error" in threshold:
            _fail(value <= threshold["max_error"], f"numerical threshold missed for {behavior['id']}")
        if "max_normalized_error" in threshold:
            _fail(value <= threshold["max_normalized_error"], f"normalized tensor error missed for {behavior['id']}")
        if "min_value" in threshold:
            _fail(value >= threshold["min_value"], f"numerical minimum missed for {behavior['id']}")
        if "max_value" in threshold:
            _fail(value <= threshold["max_value"], f"numerical maximum missed for {behavior['id']}")


def _workload_policy(policies: list[dict[str, Any]], component_id: str, behavior_id: str) -> dict[str, Any]:
    matches = [policy for policy in policies if policy["component_id"] == component_id and policy["behavior_id"] == behavior_id]
    _fail(len(matches) == 1, f"missing workload policy for {component_id}:{behavior_id}")
    return matches[0]


def _check_performance(component: dict[str, Any], behavior: dict[str, Any], run: dict[str, Any], baseline_runs: dict[str, Any], policies: list[dict[str, Any]], performance_samples: dict[str, Any], memory_evidence: dict[str, Any], evaluation_platforms: list[dict[str, Any]]) -> None:
    behavior_id = behavior["id"]
    perf = run["performance"]
    profiler = _resolve_raw_document(memory_evidence, perf["profiler_digest"], run["evidence_root"], behavior_id)
    _fail(perf["profiler_protocol_digest"] == _digest({key: profiler[key] for key in ("tool", "version", "protocol")}), f"profiler protocol mismatch for {behavior_id}")
    profiler_consumers = _profiler_consumers(profiler, behavior_id)
    policy = _workload_policy(policies, component["id"], behavior_id)["performance"]
    execution = _check_execution(run, run["execution"]["parent_execution_id"], acceptance_run_id=run["acceptance_run_id"], check_command=False)
    platform = next(item for item in evaluation_platforms if item["id"] == run["platform_id"])
    _check_memory_production(profiler, profiler_consumers, run, execution, platform)
    _fail(profiler.get("protocol", {}).get("clock") == perf["clock_id"], f"profiler clock mismatch for {behavior_id}")
    for observation in profiler["observations"]:
        _fail(execution["invocation"]["started_monotonic_ns"] <= observation["timestamp_ns"] <= execution["terminal"]["ended_monotonic_ns"], f"profiler observation outside producer interval for {behavior_id}")
    _fail(perf["minimum_latency_samples"] == policy["minimum_latency_samples"], f"performance sample policy mismatch for {behavior_id}")
    _fail(perf["budget"] == policy["budget"], f"performance budget policy mismatch for {behavior_id}")
    baseline = perf["baseline"]
    reference = baseline_runs.get(baseline["run_id"])
    _fail(reference is not None, f"unknown performance baseline for {behavior_id}")
    _fail(policy["baseline_run_ids"].get(run["backend"]) == baseline["run_id"], f"unapproved performance baseline for {behavior_id}")
    _fail(reference["backend"] == run["backend"] == baseline["backend"], f"performance backend mismatch for {behavior_id}")
    _fail(reference["source_commit"] == baseline["commit"], f"performance baseline commit mismatch for {behavior_id}")
    _fail(reference["performance_digest"] == baseline["digest"], f"performance baseline digest mismatch for {behavior_id}")
    _fail(reference["hardware_config_digest"] == baseline["hardware_config_digest"] == run["hardware_config_digest"], f"performance hardware mismatch for {behavior_id}")
    _fail(reference["device_config_digest"] == baseline["device_config_digest"] == run["device_config_digest"], f"performance device mismatch for {behavior_id}")
    _fail(reference["toolchain_digest"] == baseline["toolchain_digest"] == run["toolchain_digest"], f"performance toolchain mismatch for {behavior_id}")
    baseline_perf = reference["performance"]
    reference_execution = _check_execution(reference, acceptance_run_id="baseline-registry", check_command=False)
    baseline_document = _resolve_raw_document(performance_samples, baseline_perf["sample_digest"], reference["evidence_root"], behavior_id)
    baseline_samples = baseline_document["samples"]
    _fail(len(baseline_samples) >= policy["minimum_latency_samples"], f"insufficient baseline latency samples for {behavior_id}")
    baseline_path = Path(reference["evidence_root"]) / baseline_document["evidence_path"]
    _check_raw_latency_interval(baseline_samples, baseline_perf, set(baseline_perf["source_ids"]), f"{behavior_id}:baseline", reference_execution, baseline_path)
    baseline_profiler = _resolve_raw_document(memory_evidence, baseline_perf["profiler_digest"], reference["evidence_root"], behavior_id)
    baseline_consumers = _profiler_consumers(baseline_profiler, f"{behavior_id}:baseline")
    baseline_platform = next(item for item in evaluation_platforms if item["id"] == reference["platform_id"])
    _check_memory_production(baseline_profiler, baseline_consumers, reference, reference_execution, baseline_platform)
    _fail(baseline_perf["profiler_protocol_digest"] == _digest({key: baseline_profiler[key] for key in ("tool", "version", "protocol")}), f"baseline profiler protocol mismatch for {behavior_id}")
    _fail(baseline_profiler.get("protocol", {}).get("clock") == baseline_perf["clock_id"], f"baseline profiler clock mismatch for {behavior_id}")
    for observation in baseline_profiler["observations"]:
        _fail(reference_execution["invocation"]["started_monotonic_ns"] <= observation["timestamp_ns"] <= reference_execution["terminal"]["ended_monotonic_ns"], f"baseline profiler observation outside producer interval for {behavior_id}")
    baseline_profiler_path = Path(reference["evidence_root"]) / baseline_profiler["evidence_path"]
    _fail(reference_execution["invocation"]["started_wall_ns"] <= baseline_profiler_path.stat().st_mtime_ns <= reference_execution["terminal"]["ended_wall_ns"], f"baseline profiler creation outside producer interval for {behavior_id}")
    _fail(baseline_perf["throughput"] == baseline["throughput"], f"baseline throughput identity mismatch for {behavior_id}")
    for field in ("peak_host_bytes", "peak_device_bytes"):
        _fail(baseline[field] == baseline_perf[field], f"baseline memory identity mismatch for {behavior_id}:{field}")
    _fail(reference["workload_digest"] == run["workload_digests"][behavior_id], f"performance workload mismatch for {behavior_id}")
    _fail(reference["configuration_digest"] == run["configuration_digest"] and reference["input_digests"] == run["input_digests"], f"performance input/config mismatch for {behavior_id}")
    _fail(set(baseline_perf["source_ids"]) == set(perf["per_stream"]), f"performance stream mismatch for {behavior_id}")
    _fail(set(run["source_ids"]) == set(perf["per_stream"]), f"run/performance stream mismatch for {behavior_id}")
    for field in ("throughput_unit", "latency_start", "latency_end", "percentile_algorithm", "profiler_protocol_digest", "clock_id"):
        _fail(perf[field] == baseline_perf[field], f"performance protocol mismatch for {behavior_id}:{field}")
    results = perf["results"]
    _fail(results["latency_sample_count"] >= perf["minimum_latency_samples"], f"insufficient latency samples for {behavior_id}")
    _fail(results["p50_seconds"] <= results["p95_seconds"] <= results["p99_seconds"], f"unordered percentiles for {behavior_id}")
    sample_document = _resolve_raw_document(performance_samples, perf["sample_digest"], run["evidence_root"], behavior_id)
    samples = sample_document["samples"]
    execution = _check_execution(run, run["execution"]["parent_execution_id"], acceptance_run_id=run["acceptance_run_id"], check_command=False)
    sample_path = Path(run["evidence_root"]) / sample_document["evidence_path"]
    _check_raw_latency_interval(samples, perf, set(perf["per_stream"]), behavior_id, execution, sample_path)
    profiler_path = Path(run["evidence_root"]) / profiler["evidence_path"]
    _fail(execution["invocation"]["started_wall_ns"] <= profiler_path.stat().st_mtime_ns <= execution["terminal"]["ended_wall_ns"], f"profiler evidence creation outside producer interval for {behavior_id}")
    identities = {(sample["source_id"], sample["frame_id"]) for sample in samples}
    _fail(len(identities) == len(samples), f"duplicate latency sample identity for {behavior_id}")
    _fail(len(samples) == results["latency_sample_count"] == perf["measured_frames"], f"latency sample count mismatch for {behavior_id}")
    _fail({sample["source_id"] for sample in samples} == set(perf["per_stream"]), f"latency source mismatch for {behavior_id}")
    for percentile, field in ((0.50, "p50_seconds"), (0.95, "p95_seconds"), (0.99, "p99_seconds")):
        expected_latency = _nearest_rank([sample["latency_seconds"] for sample in samples], percentile)
        _fail(math.isclose(results[field], expected_latency, rel_tol=1e-9), f"aggregate percentile mismatch for {behavior_id}:{field}")
        for source, stream in perf["per_stream"].items():
            source_samples = [sample["latency_seconds"] for sample in samples if sample["source_id"] == source]
            _fail(len(source_samples) == stream["frames"], f"stream latency count mismatch for {behavior_id}:{source}")
            _fail(math.isclose(stream[field], _nearest_rank(source_samples, percentile), rel_tol=1e-9), f"stream percentile mismatch for {behavior_id}:{source}")
    expected_throughput = perf["measured_frames"] / perf["measured_seconds"]
    _fail(math.isclose(results["throughput"], expected_throughput, rel_tol=1e-6), f"aggregate throughput mismatch for {behavior_id}")
    _fail(sum(stream["frames"] for stream in perf["per_stream"].values()) == perf["measured_frames"], f"per-stream frame count mismatch for {behavior_id}")
    for source, stream in perf["per_stream"].items():
        _fail(math.isclose(stream["throughput"], stream["frames"] / perf["measured_seconds"], rel_tol=1e-6), f"stream throughput mismatch for {behavior_id}:{source}")
        _fail(stream["p50_seconds"] <= stream["p95_seconds"] <= stream["p99_seconds"], f"stream percentile mismatch for {behavior_id}:{source}")
    _fail(math.isclose(sum(stream["throughput"] for stream in perf["per_stream"].values()), expected_throughput, rel_tol=1e-6), f"stream throughput sum mismatch for {behavior_id}")
    _fail(baseline_perf["throughput"] / results["throughput"] <= perf["budget"]["max_regression_ratio"], f"performance regression for {behavior_id}")
    for metric in ("peak_host_bytes", "peak_device_bytes", "retained_host_bytes", "retained_device_bytes"):
        _fail(sum(record[metric] for record in perf["memory_records"]) == results[metric], f"memory observation mismatch for {behavior_id}:{metric}")
    expected_consumers = {(record["process_id"], record["device_id"]) for record in perf["expected_memory_consumers"]}
    actual_consumers = {(record["process_id"], record["device_id"]) for record in perf["memory_records"]}
    _fail(len(expected_consumers) == len(perf["expected_memory_consumers"]), f"duplicate expected memory consumer for {behavior_id}")
    _fail(len(actual_consumers) == len(perf["memory_records"]) and actual_consumers == expected_consumers, f"memory consumer coverage mismatch for {behavior_id}")
    _fail(perf["memory_records"] == profiler_consumers, f"profiler memory observation mismatch for {behavior_id}")
    _fail(expected_consumers == {(record["process_id"], record["device_id"]) for record in profiler_consumers}, f"profiler consumer manifest mismatch for {behavior_id}")
    for record in perf["memory_records"]:
        _fail(record["retained_host_bytes"] <= record["peak_host_bytes"] and record["retained_device_bytes"] <= record["peak_device_bytes"], f"retained memory exceeds peak for {behavior_id}")
    for key, budget in (("retained_host_bytes", "max_host_bytes"), ("retained_device_bytes", "max_device_bytes"), ("peak_host_bytes", "max_peak_host_bytes"), ("peak_device_bytes", "max_peak_device_bytes")):
        _fail(results[key] <= perf["budget"][budget], f"memory budget missed for {behavior_id}:{key}")


def _check_stress(component: dict[str, Any], behavior: dict[str, Any], run: dict[str, Any], policies: list[dict[str, Any]], stress_evidence: dict[str, Any]) -> None:
    behavior_id = behavior["id"]
    stress = run["stress"]
    policy = _workload_policy(policies, component["id"], behavior_id)["stress"]
    _fail(stress["outcome"] == "passed", f"unpassed stress evidence for {behavior_id}")
    _fail(stress["duration_seconds"] >= STRESS_DURATION_SECONDS, f"short stress run for {behavior_id}")
    _fail(stress["dynamic_cycles"] == 100 and stress["restarts"] == 100, f"incomplete stress cycles for {behavior_id}")
    for field in ("restart_frame_deltas", "max_quiescence_seconds", "final_live_object_budget", "final_fd_budget", "plateau_start_restart", "plateau_max_growth", "max_growth_slopes_per_hour", "growth_warmup_restarts", "peak_resource_limits"):
        _fail(stress[field] == policy[field], f"stress policy mismatch for {behavior_id}:{field}")
    sources = set(stress["source_progress"])
    _fail(set(run["source_ids"]) == sources, f"run/stress source mismatch for {behavior_id}")
    _fail(len(sources) == 4 and sources == set(stress["restart_frame_deltas"]), f"stress source mismatch for {behavior_id}")
    cycles, restarts, checkpoints = stress["cycle_records"], stress["restart_records"], stress["checkpoints"]
    _fail([record["cycle"] for record in cycles] == list(range(1, 101)), f"dynamic-cycle identities for {behavior_id}")
    _fail([record["restart"] for record in restarts] == list(range(1, 101)), f"restart identities for {behavior_id}")
    _fail(len(checkpoints) == 101 and [point["restart"] for point in checkpoints] == list(range(101)), f"checkpoint restart identities for {behavior_id}")
    _fail(checkpoints[0]["cycle"] == 0 and checkpoints[-1]["cycle"] == 100, f"checkpoint cycle identities for {behavior_id}")
    _fail(checkpoints[0]["elapsed_seconds"] == 0 and checkpoints[0]["source_progress"] == {source: 0 for source in sources}, f"checkpoint origin for {behavior_id}")
    _fail(math.isclose(checkpoints[-1]["elapsed_seconds"], stress["duration_seconds"]), f"stress duration identity for {behavior_id}")
    for index, point in enumerate(checkpoints):
        _fail(set(point["source_progress"]) == sources, f"checkpoint source mismatch for {behavior_id}")
        _fail(point["quiesced"] and point["quiescence_seconds"] <= stress["max_quiescence_seconds"], f"checkpoint quiescence timeout for {behavior_id}")
        for metric in RESOURCE_METRICS:
            _fail(point[metric] <= policy["peak_resource_limits"][metric], f"peak resource budget for {behavior_id}:{metric}")
        if index:
            previous = checkpoints[index - 1]
            _fail(point["elapsed_seconds"] > previous["elapsed_seconds"] and point["cycle"] > previous["cycle"], f"checkpoint ordering for {behavior_id}")
            declared_interval = point["elapsed_seconds"] - previous["elapsed_seconds"]
            monotonic_interval = (point["monotonic_ns"] - previous["monotonic_ns"]) / 1_000_000_000
            _fail(math.isclose(monotonic_interval, declared_interval, rel_tol=0, abs_tol=max(0.001, declared_interval * 0.5)), f"checkpoint monotonic interval mismatch for {behavior_id}")
            _fail(declared_interval <= policy["max_progress_interval_seconds"], f"stalled stress interval for {behavior_id}")
            _fail(all(point["source_progress"][source] > previous["source_progress"][source] for source in sources), f"stalled source checkpoint for {behavior_id}")
            for metric in RESOURCE_METRICS:
                if index > policy["growth_warmup_restarts"]:
                    slope = (point[metric] - previous[metric]) / ((point["elapsed_seconds"] - previous["elapsed_seconds"]) / 3600)
                    _fail(slope <= stress["max_growth_slopes_per_hour"][metric], f"interval resource growth for {behavior_id}:{metric}")
    for record in cycles:
        point = checkpoints[record["cycle"]]
        previous = checkpoints[record["cycle"] - 1]
        _fail(record["fresh"], f"stale output after re-add for {behavior_id}")
        _fail(set(record["source_progress"]) == sources and all(record["source_progress"][source] > 0 for source in sources), f"cycle source mismatch for {behavior_id}")
        _fail(record["elapsed_seconds"] == point["elapsed_seconds"] and record["cumulative_progress"] == point["source_progress"], f"cycle checkpoint mismatch for {behavior_id}")
        _fail(record.get("monotonic_ns") == point.get("monotonic_ns"), f"cycle timestamp mismatch for {behavior_id}")
        for source in sources:
            _fail(point["source_progress"][source] - previous["source_progress"][source] == record["source_progress"][source], f"cycle delta mismatch for {behavior_id}:{source}")
    for record in restarts:
        point = checkpoints[record["restart"]]
        previous = checkpoints[record["restart"] - 1]
        _fail(record["source_progress"] == stress["restart_frame_deltas"], f"restart frame deltas for {behavior_id}")
        _fail(record["quiescence_seconds"] <= stress["max_quiescence_seconds"], f"quiescence timeout for {behavior_id}")
        _fail(record["quiescence_seconds"] <= point["elapsed_seconds"] - previous["elapsed_seconds"], f"quiescence exceeds restart interval for {behavior_id}")
        _fail(record["quiescence_seconds"] == point["quiescence_seconds"], f"restart quiescence mismatch for {behavior_id}")
        _fail(record["elapsed_seconds"] == point["elapsed_seconds"] and record["cumulative_progress"] == point["source_progress"], f"restart checkpoint mismatch for {behavior_id}")
        _fail(record.get("monotonic_ns") == point.get("monotonic_ns"), f"restart timestamp mismatch for {behavior_id}")
        for source in sources:
            _fail(point["source_progress"][source] - previous["source_progress"][source] == record["source_progress"][source], f"restart delta mismatch for {behavior_id}:{source}")
    _fail(stress["source_progress"] == checkpoints[-1]["source_progress"], f"stress total progress mismatch for {behavior_id}")
    for source in sources:
        _fail(stress["source_progress"][source] >= sum(record["source_progress"][source] for record in restarts), f"stress restart total mismatch for {behavior_id}:{source}")
    elapsed_hours = checkpoints[-1]["elapsed_seconds"] / 3600
    for metric in RESOURCE_METRICS:
        slope = (checkpoints[-1][metric] - checkpoints[0][metric]) / elapsed_hours
        _fail(slope <= stress["max_growth_slopes_per_hour"][metric], f"resource growth for {behavior_id}:{metric}")
        initial = checkpoints[stress["plateau_start_restart"]][metric]
        _fail(all(point[metric] - initial <= stress["plateau_max_growth"][metric] for point in checkpoints[stress["plateau_start_restart"]:]), f"resource plateau for {behavior_id}:{metric}")
    _fail(checkpoints[-1]["live_objects"] <= stress["final_live_object_budget"], f"final live-object budget for {behavior_id}")
    _fail(checkpoints[-1]["fd_count"] <= stress["final_fd_budget"], f"final FD budget for {behavior_id}")
    raw = _resolve_raw_document(stress_evidence, stress["raw_digest"], run["evidence_root"], behavior_id)
    path_mappings = raw.get("execution_path_mappings", {})
    _fail(isinstance(path_mappings, dict), f"stress execution path mappings must be an object for {behavior_id}")
    execution = _check_execution(run, run["execution"]["parent_execution_id"], acceptance_run_id=run["acceptance_run_id"], path_mappings=path_mappings)
    invocation = execution["invocation"]
    terminal = execution["terminal"]
    _fail(raw.get("execution_id") == run["execution"]["execution_id"] and raw.get("run_id") == run["run_id"] and raw.get("acceptance_run_id") == run["acceptance_run_id"], f"stress execution identity mismatch for {behavior_id}")
    started = raw.get("started_monotonic_ns")
    ended = raw.get("ended_monotonic_ns")
    _fail(isinstance(started, int) and isinstance(ended, int) and invocation["started_monotonic_ns"] <= started <= ended <= terminal["ended_monotonic_ns"], f"stress worker interval mismatch for {behavior_id}")
    measured_ns = ended - started
    _fail(measured_ns >= STRESS_DURATION_SECONDS * 1_000_000_000 and stress["duration_seconds"] * 1_000_000_000 <= measured_ns, f"stress measured duration mismatch for {behavior_id}")
    _fail(raw["terminal"] == {"exit_code": 0, "early_exit": False}, f"stress terminal failure for {behavior_id}")
    _fail(not raw["gpu_errors"] and not raw["sanitizer_findings"] and not raw["leak_findings"], f"stress GPU/sanitizer/leak finding for {behavior_id}")
    _fail(raw["run"] == {key: value for key, value in stress.items() if key != "raw_digest"}, f"stress raw execution mismatch for {behavior_id}")
    _relative_path(raw["output_path"], f"stress output for {behavior_id}")
    output_path = (Path(run["evidence_root"]) / raw["output_path"]).resolve()
    _fail(output_path.is_relative_to(Path(run["evidence_root"]).resolve()), f"stress output escapes evidence root for {behavior_id}")
    output = output_path.read_bytes()
    _fail("sha256:" + hashlib.sha256(output).hexdigest() == raw["output_digest"], f"stress output stream digest mismatch for {behavior_id}")
    _fail(invocation["started_wall_ns"] <= output_path.stat().st_mtime_ns <= terminal["ended_wall_ns"], f"stress output freshness interval mismatch for {behavior_id}")
    previous_timestamp = invocation["started_monotonic_ns"]
    for record in raw["output_records"]:
        timestamp = record.get("monotonic_ns")
        _fail(isinstance(timestamp, int) and previous_timestamp <= timestamp <= terminal["ended_monotonic_ns"], f"stress output record timestamp mismatch for {behavior_id}")
        cycle = record["cycle"]
        _fail(timestamp == checkpoints[cycle].get("monotonic_ns"), f"stress output cycle timestamp mismatch for {behavior_id}:cycle{cycle}")
        previous_timestamp = timestamp
    expected_outputs = {(record["cycle"], source) for record in cycles for source in sources}
    actual_outputs = {(record["cycle"], record["source_id"]) for record in raw["output_records"]}
    _fail(actual_outputs == expected_outputs and len(raw["output_records"]) == len(expected_outputs), f"stress output coverage mismatch for {behavior_id}")
    source_digests = {source: set() for source in sources}
    covered_bytes = []
    for record in raw["output_records"]:
        start, length = record["offset"], record["length"]
        _fail(start >= 0 and length > 0 and start + length <= len(output), f"stress output chunk bounds for {behavior_id}")
        content = output[start:start + length]
        _fail("sha256:" + hashlib.sha256(content).hexdigest() == record["digest"], f"stress output chunk digest mismatch for {behavior_id}")
        cycle = next(item for item in cycles if item["cycle"] == record["cycle"])
        _fail(record["frame_id"] == cycle["source_progress"][record["source_id"]], f"stress output frame identity mismatch for {behavior_id}")
        source_digests[record["source_id"]].add(record["digest"])
        covered_bytes.append((start, start + length))
    _fail(all(len(source_digests[source]) == 100 for source in sources), f"stale stress output content for {behavior_id}")
    covered_bytes.sort()
    _fail(covered_bytes[0][0] == 0 and covered_bytes[-1][1] == len(output) and all(covered_bytes[index][1] == covered_bytes[index + 1][0] for index in range(len(covered_bytes) - 1)), f"stress output stream coverage mismatch for {behavior_id}")


def _stress_coordinator_observation_code(kind: str, coordinator_id: str, target_id: str, target_process_id: int) -> str:
    observation = {
        "observation_kind": kind,
        "coordinator_id": coordinator_id,
        "target_id": target_id,
        "target_process_id": target_process_id,
    }
    return (
        "import json,os,socket,time\n"
        "from pathlib import Path\n"
        f"observation={observation!r}\n"
        "observation.update(observed_wall_ns=time.time_ns(),observed_monotonic_ns=time.monotonic_ns(),observer_process_id=os.getpid(),observer_host=socket.gethostname(),observer_host_id=Path('/etc/machine-id').read_text().strip())\n"
        "print(json.dumps(observation,sort_keys=True,separators=(',',':')))\n"
    )


def _stress_session_execution_records(session: dict[str, Any]) -> list[dict[str, Any]]:
    records = []
    release = session.get("barrier", {}).get("release_execution")
    if isinstance(release, dict):
        records.append({"execution": release})
    for worker in session.get("workers", []):
        for field in ("coordinator_ready_execution", "coordinator_spawn_execution", "coordinator_completion_execution"):
            record = worker.get(field)
            if isinstance(record, dict):
                records.append({"execution": record})
    return records


def _check_stress_coordinator_execution(
    record: dict[str, Any],
    parent_execution_id: str,
    kind: str,
    coordinator_id: str,
    target_id: str,
    target_process_id: int,
    clock_domain: dict[str, Any],
) -> dict[str, Any]:
    _fail(isinstance(record, dict) and bool(record), f"stress coordinator {kind} execution missing for {target_id}")
    evidence = _check_execution(
        {"execution": record}, parent_execution_id,
        acceptance_run_id=record["acceptance_run_id"], check_command=False,
    )
    expected_code = _stress_coordinator_observation_code(kind, coordinator_id, target_id, target_process_id)
    invocation = evidence["invocation"]
    terminal = evidence["terminal"]
    _fail(invocation["argv"] == ["/usr/bin/python3", "-I", "-S", "-B", "-c", expected_code], f"stress coordinator {kind} argv mismatch for {target_id}")
    _fail(invocation["environment"] == _runtime_probe_environment(), f"stress coordinator {kind} environment mismatch for {target_id}")
    output_path = Path(terminal["stdout_path"])
    output = json.loads(output_path.read_text())
    expected = {
        "observation_kind": kind,
        "coordinator_id": coordinator_id,
        "target_id": target_id,
        "target_process_id": target_process_id,
    }
    _fail(all(output.get(key) == value for key, value in expected.items()), f"stress coordinator {kind} observation identity mismatch for {target_id}")
    _fail(output.get("observer_host") == clock_domain.get("host") and output.get("observer_host_id") == clock_domain.get("host_id"), f"stress coordinator clock domain mismatch for {target_id}")
    _fail(output.get("observer_process_id") == terminal.get("process_id"), f"stress coordinator {kind} observer process mismatch for {target_id}")
    observed_wall = output.get("observed_wall_ns")
    observed_monotonic = output.get("observed_monotonic_ns")
    _fail(isinstance(observed_wall, int) and not isinstance(observed_wall, bool) and invocation["started_wall_ns"] <= observed_wall <= terminal["ended_wall_ns"], f"stress coordinator {kind} wall observation outside execution for {target_id}")
    _fail(isinstance(observed_monotonic, int) and not isinstance(observed_monotonic, bool) and invocation["started_monotonic_ns"] <= observed_monotonic <= terminal["ended_monotonic_ns"], f"stress coordinator {kind} monotonic observation outside execution for {target_id}")
    return output


def _check_stress_concurrency(
    component: dict[str, Any],
    behavior: dict[str, Any],
    stress_evidence: dict[str, Any],
    stress_sessions: dict[str, Any],
    expected_clock_domain: dict[str, Any] | None = None,
    evaluation_platforms: dict[str, dict[str, Any]] | None = None,
) -> None:
    behavior_id = behavior["id"]
    runs = {
        backend: [
            run for run in component["validation_runs"]
            if run["kind"] == "stress" and run["backend"] == backend and _passing_test_ids([run], backend, behavior_id, "stress")
        ]
        for backend in ("amd", "nvidia")
    }
    for amd in runs["amd"]:
        raw_amd = stress_evidence[amd["stress"]["raw_digest"]]
        matching_sessions = []
        for nvidia in runs["nvidia"]:
            if nvidia["workload_digests"].get(behavior_id) != amd["workload_digests"].get(behavior_id):
                continue
            raw_nvidia = stress_evidence[nvidia["stress"]["raw_digest"]]
            session_id = raw_amd.get("session_id")
            _fail(isinstance(session_id, str) and bool(session_id) and raw_nvidia.get("session_id") == session_id, f"stress workers do not share a session for {behavior_id}")
            session = stress_sessions.get(session_id)
            _fail(isinstance(session, dict), f"missing stress orchestration session for {behavior_id}:{session_id}")
            _fail(session.get("schema") == "deepstream-rocm-stress-session-v1" and session.get("session_id") == session_id and session.get("clock_id") == "coordinator-wall" and isinstance(session.get("coordinator_id"), str) and bool(session["coordinator_id"]), f"stress orchestration identity mismatch for {behavior_id}")
            clock_domain = session.get("clock_domain") or {}
            _fail(isinstance(clock_domain.get("host"), str) and bool(clock_domain["host"]) and isinstance(clock_domain.get("host_id"), str) and bool(clock_domain["host_id"]), f"stress coordinator clock domain missing for {behavior_id}")
            if expected_clock_domain is not None:
                _fail(clock_domain.get("host") == expected_clock_domain.get("host") and clock_domain.get("host_id") == expected_clock_domain.get("host_id"), f"stress coordinator clock domain is not authenticated for {behavior_id}")
            evidence_path = Path(session.get("evidence_path", ""))
            _fail(evidence_path.is_absolute(), f"stress orchestration path is not absolute for {behavior_id}")
            physical = _json_evidence(evidence_path, _file_digest(evidence_path), f"stress orchestration for {behavior_id}")
            _fail(physical == session, f"stress orchestration content mismatch for {behavior_id}")
            _fail(session.get("record_digest") == _digest({key: value for key, value in session.items() if key != "record_digest"}), f"stress orchestration digest mismatch for {behavior_id}")
            workers = session.get("workers")
            _fail(isinstance(workers, list) and len(workers) == 2, f"stress orchestration worker coverage mismatch for {behavior_id}")
            by_run = {worker.get("run_id"): worker for worker in workers if isinstance(worker, dict)}
            _fail(len(by_run) == 2 and set(by_run) == {amd["run_id"], nvidia["run_id"]}, f"stress orchestration participant mismatch for {behavior_id}")
            barrier = session.get("barrier") or {}
            _fail(set(barrier.get("participant_run_ids", [])) == set(by_run) and len(barrier.get("participant_run_ids", [])) == 2, f"stress barrier participant mismatch for {behavior_id}")
            release_execution = barrier.get("release_execution")
            _fail(isinstance(release_execution, dict), f"stress barrier release execution missing for {behavior_id}")
            release_observation = _check_stress_coordinator_execution(
                release_execution, amd["execution"]["parent_execution_id"], "release", session["coordinator_id"], session_id, 0, clock_domain,
            )
            released = release_observation["observed_wall_ns"]
            _fail(barrier.get("released_wall_ns") == released, f"stress barrier release timestamp mismatch for {behavior_id}")
            intervals = []
            time_namespaces = set()
            for run, raw in ((amd, raw_amd), (nvidia, raw_nvidia)):
                worker = by_run[run["run_id"]]
                _fail(worker.get("backend") == run["backend"] and worker.get("raw_digest") == run["stress"]["raw_digest"] and worker.get("execution_id") == raw.get("execution_id"), f"stress orchestration raw binding mismatch for {behavior_id}:{run['run_id']}")
                execution = _check_execution(
                    run,
                    run["execution"]["parent_execution_id"],
                    acceptance_run_id=run["acceptance_run_id"],
                    path_mappings=raw.get("execution_path_mappings", {}),
                )
                expected_started = execution["invocation"]["started_wall_ns"]
                expected_ended = execution["terminal"]["ended_wall_ns"]
                _fail(worker.get("started_wall_ns") == expected_started and worker.get("ended_wall_ns") == expected_ended, f"stress orchestration execution interval mismatch for {behavior_id}:{run['run_id']}")
                ready, started, ended = (worker.get(field) for field in ("ready_wall_ns", "started_wall_ns", "ended_wall_ns"))
                coordinator_ready, coordinator_started, coordinator_ended = (worker.get(field) for field in ("coordinator_ready_wall_ns", "coordinator_started_wall_ns", "coordinator_ended_wall_ns"))
                _fail(all(isinstance(value, int) and not isinstance(value, bool) for value in (ready, started, ended, coordinator_ready, coordinator_started, coordinator_ended)), f"stress orchestration worker timestamp mismatch for {behavior_id}:{run['run_id']}")
                _fail(worker.get("coordinator_process_id") == execution["terminal"].get("process_id"), f"stress coordinator process identity mismatch for {behavior_id}:{run['run_id']}")
                target_process_id = execution["terminal"]["process_id"]
                ready_observation = _check_stress_coordinator_execution(
                    worker.get("coordinator_ready_execution", {}), run["execution"]["parent_execution_id"], "ready", session["coordinator_id"], run["execution"]["execution_id"], 0, clock_domain,
                )
                spawn_observation = _check_stress_coordinator_execution(
                    worker.get("coordinator_spawn_execution", {}), run["execution"]["execution_id"], "spawn", session["coordinator_id"], run["execution"]["execution_id"], target_process_id, clock_domain,
                )
                completion_observation = _check_stress_coordinator_execution(
                    worker.get("coordinator_completion_execution", {}), run["execution"]["execution_id"], "completion", session["coordinator_id"], run["execution"]["execution_id"], target_process_id, clock_domain,
                )
                _fail(worker.get("coordinator_ready_wall_ns") == ready_observation["observed_wall_ns"] and worker.get("coordinator_started_wall_ns") == spawn_observation["observed_wall_ns"] and worker.get("coordinator_ended_wall_ns") == completion_observation["observed_wall_ns"], f"stress coordinator observation timestamp mismatch for {behavior_id}:{run['run_id']}")
                process_exit = execution["terminal"].get("process_exit_wall_ns")
                _fail(isinstance(process_exit, int) and not isinstance(process_exit, bool), f"stress worker process-exit timestamp missing for {behavior_id}:{run['run_id']}")
                _fail(execution["invocation"]["started_wall_ns"] <= spawn_observation["observed_wall_ns"] <= process_exit, f"stress spawn observation outside worker startup interval for {behavior_id}:{run['run_id']}")
                _fail(process_exit <= completion_observation["observed_wall_ns"] <= execution["terminal"]["ended_wall_ns"], f"stress completion observation outside worker exit interval for {behavior_id}:{run['run_id']}")
                _fail(coordinator_ready <= released <= coordinator_started < coordinator_ended, f"stress barrier/worker ordering mismatch for {behavior_id}:{run['run_id']}")
                if evaluation_platforms is not None and expected_clock_domain is not None:
                    platform = evaluation_platforms.get(run["platform_id"])
                    _fail(platform is not None and platform.get("host") == clock_domain["host"] and platform.get("host_id") == clock_domain["host_id"], f"stress worker clock domain mismatch for {behavior_id}:{run['run_id']}")
                process_id = raw.get("process_id")
                _fail(isinstance(process_id, int) and not isinstance(process_id, bool) and process_id > 0 and process_id == target_process_id and worker.get("process_id") == process_id, f"stress worker process identity mismatch for {behavior_id}:{run['run_id']}")
                time_namespace = worker.get("time_namespace")
                _fail(isinstance(time_namespace, str) and bool(time_namespace) and time_namespace == raw.get("time_namespace") == execution["terminal"].get("process_namespaces", {}).get("time"), f"stress worker time namespace evidence mismatch for {behavior_id}:{run['run_id']}")
                time_namespaces.add(time_namespace)
                intervals.append((raw["started_monotonic_ns"], raw["ended_monotonic_ns"]))
            _fail(len(time_namespaces) == 1, f"stress workers do not share a Linux time namespace for {behavior_id}")
            _fail(max(started for started, _ in intervals) < min(ended for _, ended in intervals), f"stress workers did not overlap for {behavior_id}:{amd['run_id']}:{nvidia['run_id']}")
            matching_sessions.append(session_id)
        _fail(bool(matching_sessions), f"missing concurrent AMD/NVIDIA stress session for {behavior_id}:{amd['run_id']}")


def _check_rdma_evidence(run: dict[str, Any], test: dict[str, Any], registry: dict[str, Any], data: dict[str, Any]) -> None:
    test_id = test["test_id"]
    digest = run.get("rdma_evidence_digests", {}).get(test_id)
    _fail(digest is not None, f"missing RDMA raw evidence for {test_id}")
    evidence = _resolve_raw_document(registry, digest, run["evidence_root"], test_id)
    endpoints = run["endpoint_platform_ids"]
    _fail(evidence.get("run_id") == run["run_id"] and evidence.get("test_id") == test_id and evidence.get("execution_id") == test["execution"]["execution_id"], f"RDMA execution identity mismatch for {test_id}")
    _fail(evidence.get("result_digest") == run["result_digests"][test_id], f"RDMA result binding mismatch for {test_id}")
    _fail(evidence.get("endpoint_platform_ids") == endpoints and evidence.get("rdma_interfaces") == run["rdma_interfaces"], f"RDMA endpoint identity mismatch for {test_id}")
    executions = test.get("endpoint_executions", {})
    _fail(set(executions) == set(endpoints), f"RDMA endpoint execution coverage mismatch for {test_id}")
    _fail(executions[endpoints[0]] == test["execution"], f"RDMA primary endpoint execution mismatch for {test_id}")
    expected_execution_ids = {}
    observation_digests = {}
    produced_registrations = {}
    produced_transfers = []
    platforms = {platform["id"]: platform for platform in data["evaluation_platforms"]}
    observations = test.get("endpoint_observations", {})
    _fail(set(observations) == set(endpoints), f"RDMA endpoint observation coverage mismatch for {test_id}")
    production = data["acceptance_run"]["evidence_mode"] == "production"
    for endpoint in endpoints:
        endpoint_execution = _check_execution(
            {"execution": executions[endpoint]},
            run["execution"]["execution_id"],
            acceptance_run_id=run["acceptance_run_id"],
            check_command=False,
        )
        expected_execution_ids[endpoint] = executions[endpoint]["execution_id"]
        platform = platforms[endpoint]
        observation = observations[endpoint]
        document = _json_evidence(observation["path"], observation["digest"], f"RDMA endpoint observation for {test_id}:{endpoint}")
        command_execution = _check_execution(
            {"execution": observation["command_execution"]}, run["execution"]["execution_id"], acceptance_run_id=run["acceptance_run_id"], check_command=False,
        )
        command_environment = {"PATH": f"{run['evidence_root']}/commands:/usr/bin:/bin"}
        command_observation = _check_host_bound_execution(command_execution, observation["command_host_observation"], shlex.split(test["command"]), command_environment, platform, f"RDMA command for {test_id}:{endpoint}", production)
        platform_namespaces = command_observation["namespaces"]
        _fail(document["command_execution_id"] == observation["command_execution"]["execution_id"], f"RDMA command identity mismatch for {test_id}:{endpoint}")
        query_evidence = {}
        for name, argv in _platform_tool_queries(run["backend"], platform["physical_evidence"]["info"]["tool_path"], platform["physical_evidence"]["info"]["device_tool_path"]).items():
            query_evidence[name] = _check_execution(
                {"execution": observation[f"{name}_execution"]}, run["execution"]["execution_id"], acceptance_run_id=run["acceptance_run_id"], check_command=False,
            )
            query_observation = _check_host_bound_execution(query_evidence[name], observation[f"{name}_host_observation"], argv, _gpu_environment(run["backend"]), platform, f"RDMA endpoint query for {test_id}:{endpoint}:{name}", production)
            _fail(query_observation["namespaces"] == platform_namespaces, f"RDMA endpoint host-session mismatch for {test_id}:{endpoint}:{name}")
        _fail(document["device_probe"]["gpu_info"] == Path(query_evidence["gpu"]["terminal"]["stdout_path"]).read_text() and document["device_probe"]["device_info"] == Path(query_evidence["device"]["terminal"]["stdout_path"]).read_text(), f"RDMA endpoint query output mismatch for {test_id}:{endpoint}")
        expected_code = _rdma_endpoint_observation_code(
            run["backend"], query_evidence["gpu"]["terminal"]["stdout_path"], query_evidence["device"]["terminal"]["stdout_path"],
            observation["command_execution"]["execution_id"], command_execution["terminal"]["stdout_path"], command_execution["terminal"]["stderr_path"],
            command_execution["terminal"]["exit_code"], platform["device"]["uuid"], run["rdma_interfaces"][endpoint], observation["path"], production,
        )
        _fail(endpoint_execution["invocation"]["execution_backend"] == "host" and endpoint_execution["invocation"]["argv"] == ["/usr/bin/python3", "-I", "-S", "-B", "-c", expected_code], f"RDMA endpoint probe argv mismatch for {test_id}:{endpoint}")
        _check_host_session(endpoint_execution, platform_namespaces, f"RDMA endpoint observation for {test_id}:{endpoint}")
        _check_completed_before([command_execution, *query_evidence.values()], endpoint_execution, f"RDMA command/query for {test_id}:{endpoint}")
        _fail(endpoint_execution["invocation"]["environment"] == {"PATH": f"{run['evidence_root']}/commands:/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"}, f"RDMA endpoint environment mismatch for {test_id}:{endpoint}")
        _fail(document["process_id"] == endpoint_execution["terminal"]["process_id"], f"RDMA endpoint process mismatch for {test_id}:{endpoint}")
        _fail(document["stdout_digest"] == endpoint_execution["terminal"]["stdout_digest"] and document["stderr_digest"] == endpoint_execution["terminal"]["stderr_digest"] and document["exit_code"] == endpoint_execution["terminal"]["exit_code"], f"RDMA endpoint result evidence mismatch for {test_id}:{endpoint}")
        _fail(endpoint_execution["invocation"]["started_monotonic_ns"] <= document["started_monotonic_ns"] <= document["ended_monotonic_ns"] <= endpoint_execution["terminal"]["ended_monotonic_ns"], f"RDMA endpoint observation interval mismatch for {test_id}:{endpoint}")
        _fail(document["required_rdma"] is production, f"RDMA endpoint mode mismatch for {test_id}:{endpoint}")
        if production:
            _fail(document["host"] == platform["host"] and document["host_id"] == platform["host_id"], f"RDMA endpoint host mismatch for {test_id}:{endpoint}")
            _fail(document["device_uuid"] == platform["device"]["uuid"], f"RDMA endpoint GPU mismatch for {test_id}:{endpoint}")
            _fail(isinstance(document["interface_index"], int) and document["interface_index"] > 0 and bool(document["rdma_devices"]), f"RDMA interface missing for {test_id}:{endpoint}")
            result = document["rdma_result"]
            _fail(result == json.loads(Path(command_execution["terminal"]["stdout_path"]).read_text()), f"RDMA command result document mismatch for {test_id}:{endpoint}")
            _fail(result.get("endpoint") == endpoint, f"RDMA command endpoint mismatch for {test_id}:{endpoint}")
            produced_registrations[endpoint] = result["registered_memory"]
            produced_transfers.extend(result["transfers"])
        candidates = _platform_device_candidates(run["backend"], document["device_probe"])
        _fail(any(device == platform["device"] for device, _ in candidates), f"RDMA endpoint device probe mismatch for {test_id}:{endpoint}")
        observation_digests[endpoint] = observation["digest"]
        _fail(_file_digest(Path(endpoint_execution["invocation"]["stdout_path"])) == observation["result_digest"], f"RDMA endpoint result mismatch for {test_id}:{endpoint}")
        _fail(evidence.get("endpoint_result_digests", {}).get(endpoint) == observation["result_digest"], f"RDMA endpoint result digest binding mismatch for {test_id}:{endpoint}")
        if endpoint == endpoints[0]:
            _fail(observation["result_digest"] == run["result_digests"][test_id], f"RDMA primary result mismatch for {test_id}")
    _fail(evidence.get("endpoint_observation_digests") == observation_digests, f"RDMA endpoint observation binding mismatch for {test_id}")
    _fail(evidence.get("endpoint_execution_ids") == expected_execution_ids, f"RDMA endpoint execution identity mismatch for {test_id}")
    if production:
        _fail(produced_registrations == evidence.get("registered_memory", {}), f"RDMA produced registration mismatch for {test_id}")
        _fail(sorted(produced_transfers, key=lambda transfer: transfer["direction"]) == sorted(evidence.get("transfers", []), key=lambda transfer: transfer["direction"]), f"RDMA produced transfer mismatch for {test_id}")
    registrations = evidence.get("registered_memory", {})
    _fail(set(registrations) == set(endpoints), f"RDMA registered-memory coverage mismatch for {test_id}")
    for endpoint in endpoints:
        registration = registrations[endpoint]
        _fail(registration.get("registered") is True and registration.get("memory_type") == "rocm-device" and registration.get("bytes", 0) > 0 and bool(registration.get("allocation_id")), f"RDMA HIP registration missing for {test_id}:{endpoint}")
        _fail(isinstance(registration.get("generation"), int) and registration["generation"] > 0, f"RDMA allocation generation missing for {test_id}:{endpoint}")
    transfers = evidence.get("transfers", [])
    by_direction = {}
    for transfer in transfers:
        direction = transfer.get("direction")
        _fail(direction not in by_direction, f"duplicate RDMA transfer direction for {test_id}:{direction}")
        by_direction[direction] = transfer
        _fail(transfer.get("registered_allocations") == {endpoint: registrations[endpoint]["allocation_id"] for endpoint in endpoints}, f"RDMA transfer registration mismatch for {test_id}:{direction}")
        _fail(transfer.get("allocation_generations") == {endpoint: registrations[endpoint]["generation"] for endpoint in endpoints}, f"RDMA allocation generation mismatch for {test_id}:{direction}")
        _fail(isinstance(transfer.get("session_id"), str) and bool(transfer["session_id"]), f"RDMA session identity missing for {test_id}:{direction}")
        payload = transfer.get("payload")
        _fail(isinstance(payload, str) and transfer.get("payload_digest") == "sha256:" + hashlib.sha256(payload.encode()).hexdigest(), f"RDMA payload integrity mismatch for {test_id}:{direction}")
        _fail(transfer.get("bytes") == len(payload.encode()), f"RDMA payload byte-count mismatch for {test_id}:{direction}")
        close_sequence = transfer.get("close_sequence")
        _fail(isinstance(close_sequence, list) and close_sequence == sorted(set(close_sequence)) and bool(close_sequence), f"RDMA close ordering mismatch for {test_id}:{direction}")
        _fail(close_sequence[0] > max(transfer["data_acknowledged"]), f"RDMA close preceded data acknowledgement for {test_id}:{direction}")
        close_results = transfer.get("close_results", {})
        _fail(close_results.get("hipIpcCloseMemHandle") == 0 and close_results.get("mapped_close") == 0 and close_results.get("pool_reuse_authorized") is True, f"RDMA close/reuse settlement missing for {test_id}:{direction}")
        _fail(transfer.get("bytes", 0) > 0 and isinstance(transfer.get("transfer_id"), str) and transfer["transfer_id"], f"invalid RDMA transfer identity for {test_id}:{direction}")
        for field in ("submitted", "completed", "data_acknowledged"):
            sequence = transfer.get(field)
            _fail(isinstance(sequence, list) and bool(sequence) and sequence == sorted(sequence) and len(set(sequence)) == len(sequence), f"RDMA ordering mismatch for {test_id}:{direction}:{field}")
        _fail(transfer["submitted"] == transfer["completed"] == transfer["data_acknowledged"], f"RDMA completion order mismatch for {test_id}:{direction}")
        _fail(transfer.get("close_acknowledged") is True, f"RDMA close acknowledgement missing for {test_id}:{direction}")
    forward, reverse = f"{endpoints[0]}->{endpoints[1]}", f"{endpoints[1]}->{endpoints[0]}"
    if test_id == "rdma-a-b":
        _fail(forward in by_direction, f"missing forward RDMA transfer for {test_id}")
    elif test_id == "rdma-b-a":
        _fail(reverse in by_direction, f"missing reverse RDMA transfer for {test_id}")
    else:
        _fail(test_id in {"rdma-register", "rdma-ordering"}, f"unknown required RDMA test {test_id}")
    _fail({forward, reverse}.issubset(by_direction), f"missing bidirectional RDMA transfer for {test_id}")


def _check_behavior(component: dict[str, Any], behavior: dict[str, Any], assets: dict[str, Any], baseline_backends: dict[str, set[str]], baseline_runs: dict[str, Any], current_runs: dict[str, Any], catalog_record: dict[str, Any], policies: list[dict[str, Any]], numerical_samples: dict[str, Any], distribution_evidence: dict[str, Any], performance_samples: dict[str, Any], memory_evidence: dict[str, Any], stress_evidence: dict[str, Any], rdma_evidence: dict[str, Any], inventory_records: list[dict[str, Any]], evaluation_data: dict[str, Any]) -> None:
    behavior_id = f"{component['id']}:{behavior['id']}"
    for asset_id in behavior["required_asset_ids"]:
        _fail(asset_id in assets, f"unknown asset {asset_id} for {behavior_id}")
        if not assets[asset_id]["amd_use"]["allowed"]:
            _fail(behavior["validation_status"] == "blocked-external" and behavior["blocker"] is not None, f"unlicensed AMD asset {asset_id} is not blocked for {behavior_id}")
    if behavior["validation_status"] != "passed":
        return
    _fail(behavior["implementation_status"] == "implemented", f"unimplemented pass for {behavior_id}")
    _fail(behavior["baseline"] not in {"", "unverified", "unknown", "placeholder"}, f"placeholder baseline for {behavior_id}")
    _fail(bool(component["source_targets"]) or "source_less_disposition" in component, f"missing source/build input for {behavior_id}")
    _fail(behavior["blocker"] is None, f"blocker attached to passing behavior {behavior_id}")
    assigned_records = [
        record for record in inventory_records
        if record["component_id"] == component["id"] and record["behavior_id"] == behavior["id"]
    ]
    assigned_ids = {record["id"] for record in assigned_records}
    _fail(set(behavior.get("inventory_ids", [])) == assigned_ids == set(catalog_record.get("inventory_ids", [])), f"inventory behavior coverage mismatch for {behavior_id}")
    category_run_kinds = {
        "dynamic": "integration", "factory": "integration",
        "container-image": "end-to-end", "workflow": "end-to-end", "sample": "end-to-end",
    }
    for record in assigned_records:
        required_kind = category_run_kinds.get(record["category"], "unit")
        for backend in sorted(_required_backends(component, baseline_backends)):
            _fail(bool(_passing_test_ids(component["validation_runs"], backend, behavior["id"], required_kind)), f"missing {backend} {required_kind} evidence for inventory {record['id']}")
    kinds = set(catalog_record["required_run_kinds"])
    if behavior["kind"] == "workflow":
        kinds.update({"integration", "end-to-end", "performance"})
    if "end-to-end" in kinds:
        kinds.add("performance")
    if behavior.get("performance_required"):
        kinds.add("performance")
    if behavior.get("stress_required"):
        kinds.add("stress")
    for backend in sorted(_required_backends(component, baseline_backends)):
        _fail(set(behavior["expected_test_ids"]).issubset(_passing_test_ids(component["validation_runs"], backend, behavior["id"])), f"missing expected {backend} passing evidence for {behavior_id}")
        for kind in sorted(kinds):
            _fail(bool(_passing_test_ids(component["validation_runs"], backend, behavior["id"], kind)), f"missing {backend} {kind} evidence for {behavior_id}")
    if behavior.get("two_host_required", False):
        two_host_runs = [
            run for run in component["validation_runs"]
            if run["backend"] == "amd" and run["kind"] in {"integration", "end-to-end"}
            and len(run.get("endpoint_platform_ids", [])) >= 2
            and bool(_passing_test_ids([run], "amd", behavior["id"], run["kind"]))
        ]
        _fail(bool(two_host_runs), f"missing two-host AMD evidence for {behavior_id}")
        required_ids = set(behavior.get("two_host_test_ids", []))
        _fail(bool(required_ids), f"missing two-host test ID policy for {behavior_id}")
        for test_id in required_ids:
            matching = [
                (run, test) for run in two_host_runs for test in run["test_results"]
                if test["test_id"] == test_id and test["outcome"] == "passed"
                and test.get("endpoint_platform_ids") == run["endpoint_platform_ids"]
                and test.get("rdma_interfaces") == run["rdma_interfaces"]
            ]
            _fail(bool(matching), f"missing two-host test {test_id} for {behavior_id}")
            for run, test in matching:
                _check_rdma_evidence(run, test, rdma_evidence, evaluation_data)
    for run in component["validation_runs"]:
        if any(behavior["id"] in test["behavior_ids"] for test in run["test_results"]):
            for asset_id in behavior["required_asset_ids"]:
                _fail(run["input_digests"].get(asset_id) == assets[asset_id]["digest"], f"validation input asset mismatch for {behavior_id}:{asset_id}")
    if behavior["numerical_profile"] != "non-numerical":
        _check_numerical(component, behavior, catalog_record, baseline_runs, current_runs, numerical_samples, distribution_evidence)
    for run in component["validation_runs"]:
        if not any(behavior["id"] in test["behavior_ids"] for test in run["test_results"]):
            continue
        if run["kind"] == "performance":
            _check_performance(component, behavior, run, baseline_runs, policies, performance_samples, memory_evidence, evaluation_data["evaluation_platforms"])
        elif run["kind"] == "stress":
            _check_stress(component, behavior, run, policies, stress_evidence)
    if behavior.get("stress_required"):
        _check_stress_concurrency(
            component, behavior, stress_evidence, evaluation_data.get("stress_sessions", {}),
            evaluation_data["acceptance_run"].get("host_observation"),
            {platform["id"]: platform for platform in evaluation_data["evaluation_platforms"]},
        )


def _combine_status(statuses: set[str], implementation: bool) -> str:
    if not implementation and "failed" in statuses:
        return "failed"
    if "blocked-external" in statuses:
        return "blocked-external"
    if not implementation and "unverified" in statuses:
        return "unverified"
    if implementation and statuses == {"implemented"}:
        return "implemented"
    if implementation and "in-progress" in statuses:
        return "in-progress"
    if implementation:
        return "not-started"
    return "passed"


def _derive_validation(component: dict[str, Any]) -> str:
    statuses = {behavior["validation_status"] for behavior in component["behaviors"]} if component["node_type"] == "leaf" else {_derive_validation(child) for child in component["children"]}
    return _combine_status(statuses, False)


def _derive_implementation(component: dict[str, Any]) -> str:
    statuses = {behavior["implementation_status"] for behavior in component["behaviors"]} if component["node_type"] == "leaf" else {_derive_implementation(child) for child in component["children"]}
    return _combine_status(statuses, True)


def _effective_validation(component: dict[str, Any]) -> str:
    return component["validation_status"] if component["node_type"] == "leaf" else component["derived_summary"]["validation_status"]


def _effective_implementation(component: dict[str, Any]) -> str:
    return component["implementation_status"] if component["node_type"] == "leaf" else component["derived_summary"]["implementation_status"]


def _check_group_summary(component: dict[str, Any], baseline_backends: dict[str, set[str]]) -> None:
    expected_validation, expected_implementation = _derive_validation(component), _derive_implementation(component)
    if component["node_type"] == "leaf":
        _fail(component["validation_status"] == expected_validation, f"leaf validation mismatch for {component['id']}")
        _fail(component["implementation_status"] == expected_implementation, f"leaf implementation mismatch for {component['id']}")
        return
    _fail(not any(component["installed_artifacts"].values()) and not component["source_targets"] and not component["assets"], f"group owns implementation inputs for {component['id']}")
    summary = component["derived_summary"]
    _fail(summary["validation_status"] == expected_validation, f"group validation mismatch for {component['id']}")
    _fail(summary["implementation_status"] == expected_implementation, f"group implementation mismatch for {component['id']}")
    _fail(set(component["required_backends"]) == _positive_backends(component, baseline_backends), f"group backend mismatch for {component['id']}")


def _parent_directories(paths: list[str]) -> set[str]:
    return {
        str(ancestor)
        for path in paths
        for parent in (posixpath.dirname(path),)
        if parent
        for ancestor in (parent, *list(PurePosixPath(parent).parents))
        if str(ancestor) not in {"", "."}
    }


def _debian_relations(value: str) -> set[str]:
    if not value:
        return set()
    return {relation.strip() for relation in value.split(",") if relation.strip()}


def _check_physical_package(manifest: dict[str, Any], record: dict[str, Any], staging_root: str) -> None:
    try:
        snapshot = snapshot_tree(Path(manifest["root"]))
    except (OSError, ValueError) as error:
        raise ParityError(f"physical install inspection failed for {record['backend']}: {error}") from error
    expected_files = {item["path"]: item["digest"] for item in record["payload_entries"]}
    expected_links = {item["path"]: item["target"] for item in manifest["symlinks"]}
    metadata = record.get("package_metadata", [])
    _fail({entry["metadata_kind"] for entry in metadata} == {"license", "notice", "source-offer"} and len(metadata) == 3, f"package license/source metadata coverage mismatch for {record['backend']}")
    for entry in metadata:
        path = Path(manifest["root"]) / entry["path"]
        _fail(_file_digest(path) == entry["digest"] and path.read_text() == entry["text"], f"package metadata content mismatch for {record['backend']}:{entry['path']}")
    expected_directories = _parent_directories([*expected_files, *expected_links, *record.get("directories", [])]) | set(record.get("directories", []))
    snapshot_entries = {entry["path"]: entry for entry in snapshot["entries"]}
    actual_files = {entry["path"]: entry["digest"] for entry in snapshot["entries"] if entry["type"] == "file"}
    actual_links = {entry["path"]: entry["target"] for entry in snapshot["entries"] if entry["type"] == "symlink"}
    actual_directories = {entry["path"] for entry in snapshot["entries"] if entry["type"] == "directory"}
    _fail(actual_files == expected_files, f"physical install payload mismatch for {record['backend']}")
    _fail(actual_links == expected_links, f"physical install symlink mismatch for {record['backend']}")
    _fail(actual_directories == expected_directories, f"physical install directory mismatch for {record['backend']}: missing={sorted(expected_directories - actual_directories)}, unexpected={sorted(actual_directories - expected_directories)}")
    for output in record["outputs"]:
        try:
            archive_path = Path(output["archive_path"]).resolve()
            staging = Path(staging_root).resolve()
            _fail(archive_path.is_relative_to(staging), f"package archive is outside its staging root for {record['backend']}")
            _fail(_file_digest(archive_path) == output["archive_digest"], f"package archive digest mismatch for {output['package_id']}")
            archive = inspect_archive(archive_path)
        except (OSError, ValueError) as error:
            raise ParityError(f"physical package inspection failed for {output['package_id']}: {error}") from error
        output_files = {item["path"]: item["digest"] for item in output["payload_entries"]}
        output_links = {item["path"]: item["target"] for item in output["symlinks"]}
        archive_files = {entry["path"]: entry["digest"] for entry in archive["entries"] if entry["type"] in {"file", "hardlink"}}
        archive_links = {entry["path"]: entry["target"] for entry in archive["entries"] if entry["type"] == "symlink"}
        archive_directories = {entry["path"] for entry in archive["entries"] if entry["type"] == "directory"}
        _fail(archive_files == output_files, f"package archive payload mismatch for {output['package_id']}")
        _fail(archive_links == output_links, f"package archive symlink mismatch for {output['package_id']}")
        _fail(archive_directories == set(output.get("directories", [])), f"package archive explicit directory mismatch for {output['package_id']}")
        for entry in archive["entries"]:
            expected = snapshot_entries.get(entry["path"])
            if expected is None:
                continue
            _fail(entry.get("mode") == expected.get("mode"), f"package mode mismatch for {output['package_id']}:{entry['path']}")
            _fail(entry.get("uid") == entry.get("gid") == 0, f"package ownership mismatch for {output['package_id']}:{entry['path']}")
            _fail(not entry.get("mode", 0) & 0o6000, f"unreviewed privilege bits for {output['package_id']}:{entry['path']}")
        expected_format = "debian" if output["archive_format"] == "deb" else output["archive_format"]
        _fail(archive["format"] == expected_format, f"package archive format mismatch for {output['package_id']}")
        if output["archive_format"] != "deb":
            _fail(not output.get("ar_members") and not output.get("control_members"), f"Debian members attached to tarball {output['package_id']}")
            continue
        _fail(output.get("ar_members") == archive["ar_entries"], f"Debian ar-member mismatch for {output['package_id']}")
        _fail(output.get("control_members") == archive["control_entries"], f"Debian control-member mismatch for {output['package_id']}")
        fields = archive["control_fields"]
        _fail(fields.get("Package") == output["package_name"] and fields.get("Version") == output["package_version"], f"Debian package identity mismatch for {output['package_id']}")
        _fail(fields.get("Architecture") == output["architecture"], f"Debian architecture mismatch for {output['package_id']}")
        for control_name, output_name in (
            ("Depends", "debian_dependencies"),
            ("Conflicts", "debian_conflicts"),
            ("Provides", "debian_provides"),
            ("Replaces", "debian_replaces"),
            ("Breaks", "debian_breaks"),
            ("Pre-Depends", "debian_predepends"),
        ):
            _fail(_debian_relations(fields.get(control_name, "")) == set(output.get(output_name, [])), f"Debian {control_name} mismatch for {output['package_id']}")
        _fail(fields.get("Maintainer") and fields.get("Description"), f"incomplete Debian metadata for {output['package_id']}")
        _fail(output["debian_control_digest"] == "sha256:" + hashlib.sha256(archive["control_text"].encode()).hexdigest(), f"Debian control digest mismatch for {output['package_id']}")
        _fail(output["maintainer_scripts"] == archive["maintainer_scripts"], f"Debian maintainer-script mismatch for {output['package_id']}")
        for entry in archive["control_entries"]:
            if entry["path"] in output["maintainer_scripts"]:
                _fail(bool(entry.get("mode", 0) & 0o111), f"non-executable Debian maintainer script for {output['package_id']}:{entry['path']}")
                _fail(not entry.get("mode", 0) & 0o6000, f"privileged Debian maintainer script for {output['package_id']}:{entry['path']}")


def _check_wheel_host_compatibility(path: Path) -> None:
    try:
        _, _, _, tags = parse_wheel_filename(path.name)
    except ValueError as error:
        raise ParityError(f"invalid wheel filename for host compatibility: {path.name}") from error
    supported = {str(tag) for tag in sys_tags()}
    _fail(any(str(tag) in supported for tag in tags), f"wheel platform incompatibility for {path.name}")


def _check_binary_artifact(manifest: dict[str, Any], artifact: dict[str, Any]) -> dict[str, Any] | None:
    path = Path(manifest["root"]) / artifact["path"]
    content = path.read_bytes()
    backend = manifest["backend"]
    if content.startswith(b"\x7fELF"):
        _fail(artifact["file_type"] == "elf", f"physical ELF has wrong declared type for {artifact['path']}")
        try:
            inspection = inspect_elf_bytes(content, artifact["path"])
        except ValueError as error:
            raise ParityError(f"invalid physical ELF {artifact['path']}: {error}") from error
        origin = artifact.get("origin", "deepstream")
        expected_note = backend if origin == "deepstream" else artifact.get("backend_note")
        _fail(inspection["backend_notes"] == ([] if expected_note is None else [expected_note]), f"physical backend note mismatch for {artifact['path']}")
        expected_symbol = f"ds_gpu_backend_{backend}" if origin == "deepstream" else artifact.get("backend_symbol")
        _fail((expected_symbol in inspection["exported_symbols"]) if expected_symbol else True, f"physical backend symbol mismatch for {artifact['path']}")
        _fail(artifact.get("backend_note") == expected_note and artifact.get("backend_symbol") == expected_symbol, f"declared backend identity mismatch for {artifact['path']}")
        for field, physical_field in (("elf_needed", "needed"), ("rpath", "rpath"), ("runpath", "runpath")):
            _fail(artifact.get(field, []) == inspection[physical_field], f"physical {physical_field} mismatch for {artifact['path']}")
        return inspection
    _fail(artifact["file_type"] != "elf", f"declared ELF has no physical ELF magic for {artifact['path']}")
    if artifact["file_type"] != "wheel":
        return None
    try:
        wheel = inspect_wheel(path)
    except ValueError as error:
        raise ParityError(f"invalid physical wheel {artifact['path']}: {error}") from error
    metadata = Parser().parsestr(wheel["metadata_text"])
    wheel_metadata = Parser().parsestr(wheel["wheel_text"])
    version = metadata.get("Version", "")
    origin = artifact.get("origin", "deepstream")
    try:
        parsed_version = Version(version)
    except ValueError as error:
        raise ParityError(f"invalid wheel PEP 440 version for {artifact['path']}: {version}") from error
    if origin == "deepstream":
        _fail(re.fullmatch(rf"[0-9]+(?:\.[0-9]+)*\+{backend}(?:\.[0-9]+)?", version) is not None, f"wheel backend local-version mismatch for {artifact['path']}")
    else:
        _fail(bool(parsed_version.public), f"third-party wheel has an empty upstream version for {artifact['path']}")
    _fail(artifact.get("wheel_name") == metadata.get("Name") and artifact.get("wheel_version") == version, f"wheel metadata identity mismatch for {artifact['path']}")
    dependencies = metadata.get_all("Requires-Dist") or []
    _fail(artifact.get("requires_dist", []) == dependencies, f"wheel dependency metadata mismatch for {artifact['path']}")
    if backend == "amd":
        _fail(not any(re.search(r"(?:nvidia|cuda|tensorrt|pycuda)", dependency, re.IGNORECASE) for dependency in dependencies), f"NVIDIA Python dependency in AMD wheel {artifact['path']}")
        _fail(not any("licenseagreement.pdf" in entry["path"].lower() for entry in wheel["entries"]), f"NVIDIA EULA payload in AMD wheel {artifact['path']}")
    tags = wheel_metadata.get_all("Tag") or []
    _fail(artifact.get("wheel_tags") == tags and bool(tags), f"wheel ABI/platform tag mismatch for {artifact['path']}")
    tag_parts = [tag.split("-") for tag in tags]
    _fail(all(len(parts) == 3 for parts in tag_parts), f"invalid wheel tag for {artifact['path']}")
    interpreters = ".".join(dict.fromkeys(parts[0] for parts in tag_parts))
    abis = ".".join(dict.fromkeys(parts[1] for parts in tag_parts))
    platforms = ".".join(dict.fromkeys(parts[2] for parts in tag_parts))
    distribution = re.sub(r"[-_.]+", "_", metadata.get("Name", ""))
    build = f"-{artifact['wheel_build']}" if artifact.get("wheel_build") else ""
    expected_filename = f"{distribution}-{version}{build}-{interpreters}-{abis}-{platforms}.whl"
    _fail(Path(artifact["path"]).name == expected_filename, f"wheel filename/tag mismatch for {artifact['path']}")
    try:
        _, _, _, filename_tags = parse_wheel_filename(path.name)
    except ValueError as error:
        raise ParityError(f"invalid wheel filename/tags for {artifact['path']}") from error
    _fail({str(tag) for tag in filename_tags} == set(tags), f"wheel filename expanded tag set mismatch for {artifact['path']}")
    _check_wheel_host_compatibility(path)
    native_members = wheel["native_elf_members"]
    if native_members:
        _fail(wheel_metadata.get("Root-Is-Purelib", "").lower() == "false" and "py3-none-any" not in tags, f"native wheel tagged as pure Python for {artifact['path']}")
    actual_members = {}
    declared_members = {member["path"]: member for member in artifact.get("native_members", [])}
    origin = artifact.get("origin", "deepstream")
    for member in native_members:
        inspection = member["inspection"]
        declared = declared_members.get(member["path"], {})
        expected_note = backend if origin == "deepstream" else declared.get("backend_note")
        expected_symbol = f"ds_gpu_backend_{backend}" if origin == "deepstream" else declared.get("backend_symbol")
        _fail(inspection["backend_notes"] == ([] if expected_note is None else [expected_note]), f"physical native wheel backend note mismatch for {artifact['path']}:{member['path']}")
        _fail(expected_symbol is None or expected_symbol in inspection["exported_symbols"], f"physical native wheel backend symbol mismatch for {artifact['path']}:{member['path']}")
        actual_members[member["path"]] = member
    _fail(len(declared_members) == len(artifact.get("native_members", [])) and set(declared_members) == set(actual_members), f"native wheel member coverage mismatch for {artifact['path']}")
    for member_path, actual in actual_members.items():
        declared = declared_members[member_path]
        inspection = actual["inspection"]
        expected_note = backend if origin == "deepstream" else declared.get("backend_note")
        expected_symbol = f"ds_gpu_backend_{backend}" if origin == "deepstream" else declared.get("backend_symbol")
        _fail(declared["digest"] == actual["digest"] and declared.get("backend_note") == expected_note and declared.get("backend_symbol") == expected_symbol, f"native wheel member identity mismatch for {artifact['path']}:{member_path}")
        for field, physical_field in (("elf_needed", "needed"), ("rpath", "rpath"), ("runpath", "runpath")):
            _fail(declared.get(field, []) == inspection[physical_field], f"native wheel {physical_field} mismatch for {artifact['path']}:{member_path}")
    return {"wheel": wheel, "native_elf_members": native_members}


def _mounted_runtime_owner(dependency: dict[str, Any], record: dict[str, Any]) -> bool:
    return (
        dependency["relationship"] in {"interpreter", "audit", "filter"}
        and dependency["artifact_path"] == dependency.get("via")
        and dependency["artifact_path"] in record["dependency_objects"]
    )


def _elf_owner_allowed(path: str, record: dict[str, Any], manifest_artifacts: dict[tuple[str, str], Any]) -> bool:
    if path in record["artifact_digests"]:
        return True
    wheel = path.split(":", 1)[0]
    artifact = manifest_artifacts.get((record["backend"], wheel))
    return artifact is not None and artifact["file_type"] == "wheel"


def _check_package_outputs(record: dict[str, Any]) -> None:
    backend = record["backend"]
    outputs = record["outputs"]
    _unique([output["package_id"] for output in outputs], f"package output IDs for {backend}")
    _unique([
        (output["package_name"], output["package_version"], output["architecture"])
        for output in outputs if output["archive_format"] == "deb"
    ], f"Debian package identities for {backend}")
    groups: dict[str, list[dict[str, Any]]] = {}
    for output in outputs:
        groups.setdefault(output["group_id"], []).append(output)
        _fail(output["architecture"] == "amd64", f"unsupported package architecture for {output['package_id']}")
        _fail(("rocm" in output["package_name"]) == (backend == "amd"), f"backend package-name mismatch for {output['package_id']}")
        _fail(output["package_version"] and output["debian_control_digest"], f"missing package output identity for {output['package_id']}")
        if backend == "amd":
            for field in ("debian_conflicts", "debian_replaces"):
                _fail(not any(relation.split()[0] == "deepstream-9.2" or "nvidia" in relation.lower() for relation in output.get(field, [])), f"cross-backend package conflict for {output['package_id']}:{field}")
    _fail(set(groups) == {"all-in-one", "split", "tarball"}, f"incomplete package output groups for {backend}")
    _fail(len(groups["all-in-one"]) == 1 and groups["all-in-one"][0]["archive_format"] == "deb", f"all-in-one DEB missing for {backend}")
    _fail(len(groups["tarball"]) == 1 and groups["tarball"][0]["archive_format"] == "tar", f"package tarball missing for {backend}")
    _fail(bool(groups["split"]) and all(output["archive_format"] == "deb" for output in groups["split"]), f"split DEB set missing for {backend}")
    split_names = {output["package_name"] for output in groups["split"]}
    external_requirements = {relation for relation in record["debian_dependencies"] if relation.split()[0] not in split_names}
    sibling_edges = {}
    for output in groups["split"]:
        if output["payload_entries"]:
            _fail(external_requirements.issubset(set(output["debian_dependencies"])), f"split external dependency closure mismatch for {output['package_id']}")
        sibling_edges[output["package_name"]] = {
            relation.split()[0] for relation in output["debian_dependencies"] if relation.split()[0] in split_names
        }
    visited = set()

    def visit_split(package_name, ancestry):
        _fail(package_name not in ancestry, f"split dependency cycle for {backend}:{' -> '.join([*ancestry, package_name])}")
        if package_name in visited:
            return
        visited.add(package_name)
        for dependency in sibling_edges[package_name]:
            visit_split(dependency, [*ancestry, package_name])

    for package_name in sibling_edges:
        visit_split(package_name, [])
    expected_payload = {item["path"]: item["digest"] for item in record["payload_entries"]}
    expected_links = {item["path"]: item["target"] for item in record["symlinks"]}
    expected_directories = set(record.get("directories", []))
    for group_id, group in groups.items():
        payload = {}
        links = {}
        directories = set()
        dependencies = set()
        for output in group:
            for directory in output.get("directories", []):
                _relative_path(directory, f"package output directory {output['package_id']}")
                directories.add(directory)
            for item in output["payload_entries"]:
                _relative_path(item["path"], f"package output {output['package_id']}")
                _fail(item["path"] not in payload, f"duplicate payload within package group {group_id}:{item['path']}")
                payload[item["path"]] = item["digest"]
            for item in output["symlinks"]:
                _fail(item["path"] not in links, f"duplicate symlink within package group {group_id}:{item['path']}")
                links[item["path"]] = item["target"]
            if output["archive_format"] == "deb":
                dependencies.update(output["debian_dependencies"])
            else:
                _fail(not output["debian_dependencies"] and not output["debian_conflicts"] and not output["maintainer_scripts"], f"Debian metadata attached to tarball {output['package_id']}")
        _fail(payload == expected_payload, f"package group payload mismatch for {backend}:{group_id}")
        _fail(links == expected_links, f"package group symlink mismatch for {backend}:{group_id}")
        _fail(directories == expected_directories, f"package group directory mismatch for {backend}:{group_id}")
        if group_id != "tarball":
            external_dependencies = {relation for relation in dependencies if relation.split()[0] not in split_names}
            _fail(external_dependencies == external_requirements, f"package group dependency mismatch for {backend}:{group_id}")


def _snapshot_api_url(url: str, repo_type: str) -> str:
    parts = urlsplit(url)
    _fail(parts.scheme == "https" and parts.netloc == "huggingface.co" and not parts.query and not parts.fragment and "/tree/" in parts.path, "invalid Hugging Face tree identity")
    repository, revision = parts.path.split("/tree/", 1)
    prefix = {"model": "models", "dataset": "datasets", "space": "spaces"}.get(repo_type)
    web_prefix = {"model": "", "dataset": "/datasets", "space": "/spaces"}.get(repo_type)
    _fail(prefix is not None and revision and re.fullmatch(r"[0-9a-f]{40}", revision) is not None, "invalid Hugging Face repository type or revision")
    _fail(repository.startswith(web_prefix + "/") and len(repository) > len(web_prefix) + 1, "Hugging Face repository type/path mismatch")
    repository_path = repository[len(web_prefix):]
    _fail(not repository_path.endswith("/") and "/api/" not in repository_path, "invalid Hugging Face repository path")
    return f"https://huggingface.co/api/{prefix}{repository_path}/tree/{revision}?recursive=true"


def _snapshot_tree_source_code(request: dict[str, Any]) -> str:
    if request.get("fixture_replay"):
        return f"from pathlib import Path; import sys; sys.stdout.buffer.write(Path({request['manifest_path']!r}).read_bytes())"
    return (
        "import hashlib,json,re,sys,urllib.request\n"
        "from pathlib import Path\n"
        "from urllib.parse import urljoin,urlsplit\n"
        f"url={request['url']!r}\n"
        f"output=Path({request['response_directory']!r})\n"
        "output.mkdir(parents=True,exist_ok=True)\n"
        "pages=[]\n"
        "seen=set()\n"
        "for index in range(10000):\n"
        " assert url not in seen\n"
        " seen.add(url)\n"
        " parts=urlsplit(url)\n"
        " assert parts.scheme=='https' and parts.netloc=='huggingface.co'\n"
        " request=urllib.request.Request(url,headers={'Accept':'application/json','User-Agent':'rocm-parity/1'})\n"
        " with urllib.request.urlopen(request,timeout=60) as response:\n"
        "  assert response.status==200 and response.geturl()==url and response.headers.get_content_type()=='application/json'\n"
        "  body=response.read(67108865)\n"
        "  link=response.headers.get('Link','')\n"
        " assert len(body)<=67108864\n"
        " json.loads(body)\n"
        " path=output/f'page-{index:06d}.json'\n"
        " path.write_bytes(body)\n"
        " digest='sha256:'+hashlib.sha256(body).hexdigest()\n"
        " pages.append({'url':url,'response_path':str(path),'response_digest':digest,'status':200,'link_header':link})\n"
        " next_url=None\n"
        " for item in link.split(','):\n"
        "  match=re.fullmatch(r'\\s*<([^>]+)>\\s*(.*)',item)\n"
        "  if match and any(parameter.strip().lower() in {'rel=\\\"next\\\"','rel=next'} for parameter in match.group(2).split(';')):\n"
        "   next_url=urljoin(url,match.group(1))\n"
        "   break\n"
        " if next_url is None: break\n"
        " url=next_url\n"
        "else: raise RuntimeError('Hugging Face pagination limit exceeded')\n"
        f"manifest={{'repo_type':{request['repo_type']!r},'repository':{request['repository']!r},'revision':{request['revision']!r},'pages':pages}}\n"
        "encoded=json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()\n"
        f"Path({request['manifest_path']!r}).write_bytes(encoded)\n"
        "sys.stdout.buffer.write(encoded)\n"
    )


def _snapshot_next_url(link_header: str, current_url: str) -> str | None:
    from urllib.parse import urljoin
    for item in link_header.split(","):
        match = re.fullmatch(r"\s*<([^>]+)>\s*(.*)", item)
        if match and any(parameter.strip().lower() in {'rel="next"', "rel=next"} for parameter in match.group(2).split(";")):
            return urljoin(current_url, match.group(1))
    return None


def _git_blob_oid(content: bytes) -> str:
    return hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()


def _check_snapshot_api_members(asset: dict[str, Any], entries: dict[str, dict[str, Any]], url: str) -> None:
    root = Path(asset["path"])
    expected = {member["path"]: member for member in asset["members"]}
    for path, member in expected.items():
        _relative_path(path, f"snapshot member for {url}")
        entry = entries.get(path)
        if member["type"] == "directory":
            _fail(entry is None or entry.get("type") == "directory", f"snapshot API directory mismatch for {url}:{path}")
            continue
        _fail(entry is not None and entry.get("type") == "file", f"snapshot API member coverage mismatch for {url}:{path}")
        physical = root.joinpath(*PurePosixPath(path).parts)
        if member["type"] == "symlink":
            content = os.readlink(physical).encode()
        else:
            _fail(member["type"] == "file" and physical.is_file() and not physical.is_symlink(), f"snapshot physical member mismatch for {url}:{path}")
            content = physical.read_bytes()
        lfs = entry.get("lfs")
        if lfs is not None:
            _fail(member["type"] == "file" and lfs.get("oid") == member["digest"].removeprefix("sha256:") and lfs.get("size") == len(content), f"snapshot LFS member identity mismatch for {url}:{path}")
            pointer = f"version https://git-lfs.github.com/spec/v1\noid sha256:{lfs['oid']}\nsize {len(content)}\n".encode()
            _fail(entry.get("oid") == _git_blob_oid(pointer), f"snapshot LFS pointer identity mismatch for {url}:{path}")
            _fail(entry.get("size") in {None, len(content), len(pointer)}, f"snapshot LFS pointer size mismatch for {url}:{path}")
        else:
            _fail(entry.get("oid") == _git_blob_oid(content), f"snapshot Git blob identity mismatch for {url}:{path}")
            _fail(entry.get("size") in {None, len(content)}, f"snapshot member size mismatch for {url}:{path}")
    expected_directories = {path for path, member in expected.items() if member["type"] == "directory"}
    for path, entry in entries.items():
        if entry.get("type") == "directory":
            _fail(path in expected_directories, f"unexpected snapshot API directory for {url}:{path}")
        else:
            _fail(path in expected and expected[path]["type"] in {"file", "symlink"}, f"unexpected snapshot API member for {url}:{path}")


def _check_snapshot_tree_source(data: dict[str, Any], url: str, tree: dict[str, Any]) -> None:
    request = tree.get("source_request", {})
    repo_type = request.get("repo_type")
    production = data["acceptance_run"]["evidence_mode"] == "production"
    _fail(not production or not request.get("fixture_replay"), f"snapshot fixture replay is not production evidence for {url}")
    _fail(request.get("url") == _snapshot_api_url(url, repo_type), f"snapshot tree API identity mismatch for {url}")
    _fail(request.get("repository") == tree["repository"] and request.get("revision") == tree["revision"] and repo_type == tree["repo_type"], f"snapshot tree request mismatch for {url}")
    manifest_path = Path(request["manifest_path"])
    manifest = _json_evidence(manifest_path, request["manifest_digest"], "snapshot tree pagination manifest")
    _fail(set(manifest) == {"repo_type", "repository", "revision", "pages"} and manifest["repo_type"] == repo_type and manifest["repository"] == tree["repository"] and manifest["revision"] == tree["revision"], f"snapshot pagination identity mismatch for {url}")
    execution = _check_execution(
        {"execution": tree["source_execution"]}, data["acceptance_run"]["driver_execution"]["execution_id"], acceptance_run_id=data["acceptance_run"]["id"], check_command=False,
    )
    _fail(execution["invocation"]["argv"] == ["/usr/bin/python3", "-I", "-S", "-B", "-c", _snapshot_tree_source_code(request)], "snapshot tree source execution mismatch")
    _fail(execution["invocation"]["environment"] == {"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"}, "snapshot tree source environment mismatch")
    _fail(Path(execution["terminal"]["stdout_path"]).read_bytes() == manifest_path.read_bytes(), "snapshot tree source output mismatch")
    pages = manifest["pages"]
    _fail(isinstance(pages, list) and bool(pages), f"snapshot API has no pages for {url}")
    entries = {}
    seen_urls = set()
    response_root = Path(request["response_directory"]).resolve()
    for index, page in enumerate(pages):
        _fail(set(page) == {"url", "response_path", "response_digest", "status", "link_header"} and page["status"] == 200, f"snapshot page record mismatch for {url}:{index}")
        _fail(page["url"] not in seen_urls and (index != 0 or page["url"] == request["url"]), f"snapshot page URL mismatch for {url}:{index}")
        seen_urls.add(page["url"])
        if index:
            previous = pages[index - 1]
            _fail(_snapshot_next_url(previous["link_header"], previous["url"]) == page["url"], f"snapshot pagination chain mismatch for {url}:{index}")
        response_path = Path(page["response_path"])
        _fail(response_path.resolve().parent == response_root, f"snapshot page escapes response directory for {url}:{index}")
        response = _json_evidence_value(response_path, page["response_digest"], f"snapshot raw API page for {url}:{index}")
        _fail(isinstance(response, list), f"snapshot API response is not a raw array for {url}:{index}")
        if production:
            _fail(execution["invocation"]["started_wall_ns"] <= response_path.stat().st_mtime_ns <= execution["terminal"]["ended_wall_ns"], f"snapshot response freshness mismatch for {url}:{index}")
        for member in response:
            _fail(isinstance(member, dict) and isinstance(member.get("path"), str), f"invalid snapshot API member for {url}:{index}")
            _relative_path(member["path"], f"snapshot API member for {url}")
            _fail(member["path"] not in entries, f"duplicate snapshot API member for {url}:{member['path']}")
            entries[member["path"]] = member
    _fail(_snapshot_next_url(pages[-1]["link_header"], pages[-1]["url"]) is None, f"snapshot pagination is not terminal for {url}")
    if production:
        _fail(execution["invocation"]["started_wall_ns"] <= manifest_path.stat().st_mtime_ns <= execution["terminal"]["ended_wall_ns"], f"snapshot manifest freshness mismatch for {url}")
    asset = data["acceptance_run"]["offline_assets"][url]
    _check_snapshot_api_members(asset, entries, url)


def _validated_reviewers(value: Any, label: str) -> list[str]:
    _fail(isinstance(value, list) and len(value) >= 2, f"{label} requires at least two reviewers")
    _fail(all(isinstance(reviewer, str) and bool(reviewer.strip()) and reviewer == reviewer.strip() for reviewer in value), f"{label} contains an invalid reviewer identity")
    _fail(len(set(value)) == len(value), f"{label} contains duplicate reviewers")
    return value


def _permission_document(data: dict[str, Any], digest: str, expected: dict[str, Any], document_type: str) -> dict[str, Any]:
    path = Path(data["asset_documents"].get(digest, ""))
    _fail(_file_digest(path) == digest, f"unresolved {document_type} document for {expected['asset_id']}")
    try:
        document = json.loads(path.read_text())
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ParityError(f"invalid {document_type} document for {expected['asset_id']}") from error
    _fail(document.get("schema_version") == 1 and document.get("document_type") == document_type, f"{document_type} document identity mismatch for {expected['asset_id']}")
    for field in ("asset_id", "uri", "revision", "asset_digest"):
        _fail(document.get(field) == expected[field], f"{document_type} {field} mismatch for {expected['asset_id']}")
    _validated_reviewers(document.get("reviewers"), f"{document_type} reviewers for {expected['asset_id']}")
    if document_type == "grant":
        _fail(isinstance(document.get("amd_use"), bool) and isinstance(document.get("redistribution"), bool), f"grant permission type mismatch for {expected['asset_id']}")
    if document_type == "license":
        _fail(document.get("license") == expected["license"], f"license identifier mismatch for {expected['asset_id']}")
        _fail(isinstance(document.get("license_text"), str) and bool(document["license_text"].strip()), f"substantive license text missing for {expected['asset_id']}")
    if document_type in {"grant", "snapshot-tree"}:
        for field in ("issuer", "recipient", "redistribution_terms"):
            _fail(isinstance(document.get(field), str) and bool(document[field].strip()), f"{document_type} {field} missing for {expected['asset_id']}")
        expected_scope = {key: expected[key] for key in ("asset_id", "uri", "revision", "asset_digest")}
        _fail(document.get("scope") == expected_scope, f"{document_type} scope mismatch for {expected['asset_id']}")
        if document_type == "grant":
            _fail(isinstance(document.get("permitted_uses"), list) and all(isinstance(value, str) and value for value in document["permitted_uses"]) and (not (document["amd_use"] or document["redistribution"]) or bool(document["permitted_uses"])), f"grant permitted uses missing for {expected['asset_id']}")
        _fail(isinstance(document.get("conditions"), list) and bool(document["conditions"]) and all(isinstance(value, str) and value for value in document["conditions"]), f"{document_type} conditions missing for {expected['asset_id']}")
        authentication = document.get("authenticated_provenance", {})
        body = {key: value for key, value in document.items() if key != "authenticated_provenance"}
        _fail(authentication.get("body_digest") == _digest(body), f"grant signed-body identity mismatch for {expected['asset_id']}")
        body_path = Path(data.get("grant_bodies", {}).get(authentication.get("body_digest", ""), ""))
        _fail(body_path.is_file() and _file_digest(body_path) == authentication["body_digest"], f"grant signed body missing for {expected['asset_id']}")
        _fail(body_path.read_bytes() == json.dumps(body, sort_keys=True, separators=(",", ":")).encode(), f"grant signed body is not canonical for {expected['asset_id']}")
        signature_digest = authentication.get("signature_digest")
        signature_path = Path(data.get("grant_signatures", {}).get(signature_digest, ""))
        _fail(signature_path.is_file() and _file_digest(signature_path) == signature_digest, f"grant signature missing for {expected['asset_id']}")
        key_id = authentication.get("key_id")
        authorized = data["baseline_catalog"].get("trusted_grant_fingerprints", {})
        _fail(authorized.get(key_id) == document["issuer"], f"untrusted grant signer for {expected['asset_id']}")
        key_path = Path(data.get("trusted_keys", {}).get(key_id, ""))
        _fail(key_path.is_file(), f"grant trusted key missing for {expected['asset_id']}")
        key_info = subprocess.run(["gpg", "--batch", "--with-colons", "--show-keys", str(key_path)], check=False, capture_output=True, text=True)
        _fail(key_info.returncode == 0, f"grant trusted key is unreadable for {expected['asset_id']}")
        primary_fingerprints = []
        primary = False
        for line in key_info.stdout.splitlines():
            if line.startswith("pub:"):
                primary = True
            elif line.startswith("sub:"):
                primary = False
            elif line.startswith("fpr:") and primary:
                primary_fingerprints.append(line.split(":")[9])
        _fail(len(primary_fingerprints) == 1 and primary_fingerprints[0] == key_id, f"grant trusted keyring coverage mismatch for {expected['asset_id']}")
        _fail(any(line.startswith("uid:") and document["issuer"] in line for line in key_info.stdout.splitlines()), f"grant issuer/key identity mismatch for {expected['asset_id']}")
        expected_argv = ["gpg", "--batch", "--homedir", str(body_path.parent / "gnupg"), "--status-fd", "1", "--no-default-keyring", "--keyring", str(key_path), "--verify", str(signature_path), str(body_path)]
        verification = _check_execution(
            {"command": shlex.join(expected_argv), "execution": authentication.get("verification_execution", {})},
            data["acceptance_run"]["driver_execution"]["execution_id"],
            acceptance_run_id=data["acceptance_run"]["id"],
        )
        _fail(verification["invocation"]["argv"] == expected_argv, f"grant verification argv mismatch for {expected['asset_id']}")
        terminal = verification["terminal"]
        status_path = Path(terminal["stdout_path"])
        _fail(authentication.get("status_path") == str(status_path) and authentication.get("status_digest") == terminal["stdout_digest"], f"grant verification status binding mismatch for {expected['asset_id']}")
        valid_signatures = [line.split() for line in status_path.read_text().splitlines() if line.startswith("[GNUPG:] VALIDSIG ")]
        _fail(len(valid_signatures) == 1 and len(valid_signatures[0]) > 2 and valid_signatures[0][2] == key_id, f"grant signer fingerprint mismatch for {expected['asset_id']}")
    return document


def _check_asset_documents(data: dict[str, Any], assets: dict[str, Any], full_parity: bool) -> None:
    for asset in assets.values():
        expected = {"asset_id": asset["id"], "uri": asset["uri"], "revision": asset["revision"], "asset_digest": asset["digest"], "license": asset["license"]}
        license_document = _permission_document(data, asset["license_evidence"], expected, "license")
        _fail(license_document.get("license") == asset["license"], f"license text identity mismatch for {asset['id']}")
        grant = _permission_document(data, asset["amd_use"]["grant_evidence"], expected, "grant")
        redistribution = _permission_document(data, asset["redistribution"]["grant_evidence"], expected, "grant")
        _fail(grant["amd_use"] == asset["amd_use"]["allowed"] and redistribution["redistribution"] == asset["redistribution"]["allowed"], f"grant permission mismatch for {asset['id']}")
        _fail(asset["amd_use"]["reviewer"] in grant["reviewers"] and asset["redistribution"]["reviewer"] in redistribution["reviewers"], f"grant reviewer mismatch for {asset['id']}")
    if not full_parity:
        return
    for url, asset in data["acceptance_run"]["offline_assets"].items():
        expected = {"asset_id": url, "uri": url, "revision": asset["revision"], "asset_digest": asset["digest"], "license": asset["license"]}
        _permission_document(data, asset["license_evidence"], expected, "license")
        amd_grant = _permission_document(data, asset["amd_use_grant"], expected, "grant")
        redistribution_grant = _permission_document(data, asset["redistribution_grant"], expected, "grant")
        _fail(asset["reviewer"] in amd_grant["reviewers"] and asset["reviewer"] in redistribution_grant["reviewers"], f"offline asset reviewer mismatch for {url}")
        _fail(isinstance(amd_grant["amd_use"], bool) and isinstance(redistribution_grant["redistribution"], bool), f"offline grant permission type mismatch for {url}")
        if "amd" in asset["backend_scope"]:
            _fail(amd_grant["amd_use"] is True and redistribution_grant["redistribution"] is True, f"AMD offline asset permission missing for {url}")
        if url == data["baseline_catalog"]["canonical_acceptance"]["amd_asset_uri"]:
            _fail("amd" in asset["backend_scope"] and amd_grant["amd_use"] is True and redistribution_grant["redistribution"] is True, "canonical AMD asset scope/permission mismatch")
        parts = PurePosixPath(urlsplit(url).path).parts
        for marker in ("resolve", "tree"):
            if marker in parts:
                index = parts.index(marker)
                _fail(index + 1 < len(parts) and re.fullmatch(r"[0-9a-f]{40}", parts[index + 1]) is not None and parts[index + 1] == asset["revision"], f"offline asset revision mismatch for {url}")
        if asset.get("kind") == "snapshot":
            tree = _permission_document(data, asset.get("tree_manifest", ""), expected, "snapshot-tree")
            _fail(tree.get("repository") == url.split("/tree/", 1)[0] and tree.get("members") == asset["members"], f"authenticated snapshot tree mismatch for {url}")
            _check_snapshot_tree_source(data, url, tree)
            for member in asset["members"]:
                member_expected = {
                    "asset_id": f"{url}:{member['path']}",
                    "uri": f"{url}#{member['path']}",
                    "revision": asset["revision"],
                    "asset_digest": member["digest"],
                    "license": member["license"],
                }
                _permission_document(data, member["license_evidence"], member_expected, "license")
                grant = _permission_document(data, member["redistribution_evidence"], member_expected, "grant")
                _fail(member["reviewer"] in grant["reviewers"], f"snapshot member reviewer mismatch for {member['path']}")
                if "amd" in asset["backend_scope"]:
                    _fail(grant["amd_use"] is True and grant["redistribution"] is True, f"snapshot member permission mismatch for {member['path']}")


def _check_toolchain(manifest: dict[str, Any], environment: dict[str, Any], acceptance: dict[str, Any]) -> None:
    toolchain = manifest["toolchain"]
    runtime_root = Path(toolchain["runtime_root"]).resolve()
    _fail(runtime_root.is_dir(), f"missing physical toolchain root for {manifest['backend']}")
    expected_root = environment["rocm_path"] if manifest["backend"] == "amd" else environment["cuda_path"]
    _fail(runtime_root == Path(expected_root).resolve(), f"toolchain runtime root mismatch for {manifest['backend']}")
    compiler = Path(toolchain["compiler_path"]).resolve()
    reviewed_host_compiler = any(
        item.get("kind") in {"host-tool", "system-runtime"}
        and Path(item["path"]).resolve() == compiler
        and _file_digest(Path(item["path"])) == item["digest"] == toolchain["compiler_digest"]
        for item in acceptance.get("immutable_inputs", [])
    )
    _fail((compiler.is_relative_to(runtime_root) or reviewed_host_compiler) and _file_digest(compiler) == toolchain["compiler_digest"], f"toolchain compiler identity mismatch for {manifest['backend']}")
    _fail(os.access(compiler, os.X_OK), f"toolchain compiler is not executable for {manifest['backend']}")
    _fail(compiler.read_bytes()[:4] == b"\x7fELF", f"toolchain compiler wrapper is not a physical ELF for {manifest['backend']}")
    version_execution = _check_execution(
        {"execution": toolchain["version_execution"]},
        acceptance["driver_execution"]["execution_id"],
        acceptance_run_id=acceptance["id"],
        check_command=False,
    )
    invocation = version_execution["invocation"]
    _fail(invocation["argv"] == [toolchain["compiler_path"], "--version"], f"toolchain compiler version argv mismatch for {manifest['backend']}")
    _fail(Path(invocation["executable_path"]).resolve() == compiler and invocation["executable_digest"] == toolchain["compiler_digest"], f"toolchain compiler version executable mismatch for {manifest['backend']}")
    allowlist = _json_evidence(acceptance["host_allowlist_path"], acceptance["host_allowlist_digest"], "host allowlist")
    allowed_paths = set()
    for executable in allowlist["executables"]:
        path = Path(executable["path"])
        _fail(path.is_absolute() and _file_digest(path) == executable["digest"], "host allowlist executable mismatch")
        allowed_paths.update((str(path), str(path.resolve())))
    _check_allowed_executable(version_execution, allowed_paths)
    version_output = Path(version_execution["terminal"]["stdout_path"]).read_text()
    _fail(bool(version_output.strip()) and version_output == toolchain["version_output"], f"toolchain version output mismatch for {manifest['backend']}")
    for collection in ("runtime_headers", "runtime_libraries"):
        for name, evidence in toolchain[collection].items():
            path = Path(evidence["path"]).resolve()
            _fail(path.is_relative_to(runtime_root) and _file_digest(path) == evidence["digest"], f"toolchain {collection} identity mismatch for {manifest['backend']}:{name}")
            if collection == "runtime_headers":
                expected_macro = f"DEEPSTREAM_{manifest['backend'].upper()}_TOOLCHAIN 1"
                _fail(expected_macro in path.read_text(), f"toolchain header API mismatch for {manifest['backend']}:{name}")


def _check_replacement_physical_evidence(replacement: dict[str, Any], acceptance: dict[str, Any]) -> None:
    disposition = replacement["disposition"]
    if disposition == "debian":
        evidence = replacement.get("package_evidence")
        _fail(evidence is not None, f"missing physical Debian evidence for {replacement['to']}")
        path = Path(evidence["path"])
        _fail(_file_digest(path) == evidence["digest"] == replacement["digest"], f"physical Debian digest mismatch for {replacement['to']}")
        try:
            archive = inspect_archive(path)
        except (OSError, ValueError) as error:
            raise ParityError(f"invalid Debian dependency evidence for {replacement['to']}: {error}") from error
        fields = archive["control_fields"]
        _fail(archive["format"] == "debian" and archive["source_digest"] == evidence["digest"], f"Debian dependency archive mismatch for {replacement['to']}")
        _fail(fields.get("Package") == evidence["package"] and fields.get("Version") == evidence["version"] == replacement["version"], f"Debian dependency identity mismatch for {replacement['to']}")
        _fail(fields.get("Architecture") == evidence["architecture"], f"Debian dependency architecture mismatch for {replacement['to']}")
        _fail(_debian_relations(fields.get("Depends", "")) == set(evidence["dependencies"]), f"Debian dependency relationship mismatch for {replacement['to']}")
        _fail(replacement["to"] == f"{evidence['package']} (= {evidence['version']})", f"Debian replacement relation mismatch for {replacement['to']}")
    elif disposition == "build-only":
        evidence = replacement.get("tool_evidence")
        _fail(evidence is not None, f"missing physical build tool evidence for {replacement['to']}")
        path = Path(evidence["path"])
        _fail(path.is_file() and os.access(path, os.X_OK), f"build tool is not executable for {replacement['to']}")
        _fail(_file_digest(path) == evidence["digest"] == replacement["digest"], f"build tool digest mismatch for {replacement['to']}")
        execution = _check_execution(
            {"command": f"{path} --version", "execution": evidence["execution"]},
            acceptance["driver_execution"]["execution_id"],
            acceptance_run_id=acceptance["id"],
        )
        output_path = Path(execution["invocation"]["stdout_path"])
        _fail(_file_digest(output_path) == evidence["output_digest"], f"build tool output digest mismatch for {replacement['to']}")
        _fail(output_path.read_text().strip() == evidence["version_output"], f"build tool version output mismatch for {replacement['to']}")
        _fail(evidence["version_output"].split()[-1] == replacement["version"], f"build tool version mismatch for {replacement['to']}")


def _check_wheelhouse(data: dict[str, Any], manifests: dict[str, dict[str, Any]], manifest_artifacts: dict[tuple[str, str], Any]) -> None:
    acceptance = data["acceptance_run"]
    declarations = acceptance.get("wheelhouse", {})
    requirements = [requirement for artifact in manifest_artifacts.values() for requirement in artifact.get("requires_dist", [])]
    for (backend, artifact_path), artifact in manifest_artifacts.items():
        if artifact["file_type"] == "wheel":
            _check_wheel_host_compatibility(Path(manifests[backend]["root"]) / artifact_path)
    if not declarations and not requirements:
        return
    parser = acceptance.get("wheelhouse_parser", {})
    _fail(parser.get("name") == "packaging" and parser.get("version") == packaging.__version__ == "25.0", "wheelhouse parser identity mismatch")
    _fail(_file_digest(Path(packaging.requirements.__file__)) == parser.get("digest"), "wheelhouse parser digest mismatch")
    registry = {}
    for name, evidence in declarations.items():
        _fail(canonicalize_name(name) == name, f"noncanonical wheelhouse name {name}")
        key = (evidence["backend"], name)
        artifact = manifest_artifacts.get((evidence["backend"], evidence["artifact_path"]))
        _fail(artifact is not None and artifact["file_type"] == "wheel" and canonicalize_name(artifact["wheel_name"]) == name, f"wheelhouse manifest identity mismatch for {name}")
        physical = Path(manifests[evidence["backend"]]["root"]) / evidence["artifact_path"]
        _fail(Path(evidence["path"]).is_absolute() and Path(evidence["path"]).resolve() == physical.resolve(), f"wheelhouse physical path mismatch for {name}")
        _fail(_file_digest(physical) == evidence["digest"] == artifact["digest"], f"wheelhouse digest mismatch for {name}")
        if artifact.get("origin", "deepstream") == "third-party":
            source_lock = evidence.get("source_lock")
            lock = acceptance.get("dependency_locks", {}).get(source_lock)
            _fail(isinstance(lock, dict), f"third-party wheelhouse source lock is unresolved for {name}")
            callsite = evidence.get("source_callsite")
            _fail(isinstance(callsite, str) and bool(callsite) and acceptance.get("resolved_urls", {}).get(callsite) == evidence["uri"], f"third-party wheelhouse callsite/URI mismatch for {name}")
            _third_party_artifact_permissions(
                data,
                {"backend": evidence["backend"]},
                {"path": evidence["artifact_path"], "digest": artifact["digest"]},
                artifact,
                lock["revision"],
            )
        _fail(key not in registry, f"duplicate wheelhouse backend entry for {name}")
        registry[key] = physical

    supported_tags = {str(tag) for tag in sys_tags()}
    inspections = {}

    def inspect(backend: str, name: str) -> tuple[Any, Any]:
        key = (backend, name)
        if key in inspections:
            return inspections[key]
        path = registry[key]
        try:
            wheel = inspect_wheel(path)
            metadata = Parser().parsestr(wheel["metadata_text"])
            wheel_metadata = Parser().parsestr(wheel["wheel_text"])
            filename_name, filename_version, _, filename_tags = parse_wheel_filename(path.name)
            declared_tags = set(wheel_metadata.get_all("Tag") or [])
            _fail(canonicalize_name(filename_name) == name == canonicalize_name(metadata.get("Name", "")), f"wheelhouse filename/name mismatch for {name}")
            _fail(str(filename_version) == metadata.get("Version"), f"wheelhouse filename/version mismatch for {name}")
            _fail({str(tag) for tag in filename_tags} == declared_tags, f"wheelhouse filename/tag mismatch for {name}")
            _fail(bool({str(tag) for tag in filename_tags}.intersection(supported_tags)), f"wheelhouse platform incompatibility for {name}")
            _fail(declared_tags and not (wheel["native_elf_members"] and "py3-none-any" in declared_tags), f"native wheel tagged as pure Python for {name}")
        except (OSError, ValueError) as error:
            raise ParityError(f"invalid wheelhouse wheel for {name}: {error}") from error
        inspections[key] = (metadata, wheel_metadata)
        return inspections[key]

    def applicable(requirement: Requirement, extras: set[str]) -> bool:
        if requirement.marker is None:
            return True
        from packaging.markers import default_environment
        return any(requirement.marker.evaluate({**default_environment(), "extra": extra}) for extra in extras or {""})

    def resolve(requirement: Requirement, backend: str, chain: tuple[str, ...]) -> None:
        _fail(requirement.url is None, f"direct URL Python dependency is not offline wheelhouse evidence for {requirement.name}")
        name = canonicalize_name(requirement.name)
        _fail(name not in chain, f"Python dependency cycle for {' -> '.join([*chain, name])}")
        key = (backend, name)
        _fail(key in registry, f"missing wheelhouse dependency {name} for {backend}")
        metadata, _ = inspect(backend, name)
        version = Version(metadata.get("Version", ""))
        _fail(version in requirement.specifier, f"wheelhouse version mismatch for {name}: {version} does not satisfy {requirement.specifier}")
        for dependency_text in metadata.get_all("Requires-Dist") or []:
            dependency = Requirement(dependency_text)
            if applicable(dependency, set(requirement.extras)):
                resolve(dependency, backend, (*chain, name))

    for (backend, _), artifact in manifest_artifacts.items():
        if artifact["file_type"] != "wheel":
            continue
        for requirement_text in artifact.get("requires_dist", []):
            requirement = Requirement(requirement_text)
            if applicable(requirement, set()):
                resolve(requirement, backend, ())


def _source_legal_entries(data: dict[str, Any]) -> list[dict[str, Any]]:
    acceptance = data["acceptance_run"]
    entries = []

    def add(lock: dict[str, Any], identity: str, repository: str) -> None:
        entries.append({
            "id": identity,
            "repository": repository,
            "revision": lock["revision"],
            "tree_id": lock["tree_id"],
            "checkout_digest": lock["checkout_digest"],
            "license_path": lock["license_path"],
            "license_member": lock["license_member"],
            "license_evidence": lock["license_evidence"],
            "lfs_closure_digest": _digest(lock.get("lfs_objects", {})),
        })

    if acceptance.get("source_mirror"):
        add(acceptance["source_mirror"], acceptance["source_repository"], acceptance["source_repository"])
        for path, mirror in sorted(acceptance.get("source_gitlink_mirrors", {}).items()):
            add(mirror, f"{acceptance['source_repository']}#{path}", acceptance["source_repository"])
    for lock_key, lock in sorted(acceptance.get("dependency_locks", {}).items()):
        add(lock, lock_key, lock["repository"])
        for path, mirror in sorted(lock.get("gitlink_mirrors", {}).items()):
            add(mirror, f"{lock_key}#{path}", lock["repository"])
    _fail(len({entry["id"] for entry in entries}) == len(entries), "duplicate source-tree legal identity")
    return entries


def _third_party_artifact_permissions(
    data: dict[str, Any],
    record: dict[str, Any],
    artifact: dict[str, Any],
    manifest_artifact: dict[str, Any],
    revision: str,
) -> dict[str, Any]:
    backend = record["backend"]
    if manifest_artifact["file_type"] == "wheel":
        declarations = [
            evidence for evidence in data["acceptance_run"].get("wheelhouse", {}).values()
            if evidence["backend"] == backend and evidence["artifact_path"] == artifact["path"]
        ]
        _fail(len(declarations) == 1, f"third-party wheel permission declaration is ambiguous for {backend}:{artifact['path']}")
        evidence = declarations[0]
    else:
        evidence = artifact
    for field in ("uri", "license", "license_evidence", "amd_use_grant", "redistribution_grant", "reviewer"):
        _fail(isinstance(evidence.get(field), str) and bool(evidence[field]), f"third-party artifact lacks {field} permission evidence for {backend}:{artifact['path']}")
    expected = {
        "asset_id": f"third-party:{backend}:{artifact['path']}",
        "uri": evidence["uri"],
        "revision": revision,
        "asset_digest": artifact["digest"],
        "license": evidence["license"],
    }
    license_document = _permission_document(data, evidence["license_evidence"], expected, "license")
    amd_grant = _permission_document(data, evidence["amd_use_grant"], expected, "grant")
    redistribution_grant = _permission_document(data, evidence["redistribution_grant"], expected, "grant")
    _fail(amd_grant["amd_use"] is True and redistribution_grant["redistribution"] is True, f"third-party artifact AMD-use/redistribution permission denied for {backend}:{artifact['path']}")
    _fail(evidence["reviewer"] in amd_grant["reviewers"] and evidence["reviewer"] in redistribution_grant["reviewers"], f"third-party artifact grant reviewer mismatch for {backend}:{artifact['path']}")
    member_digests = {member["path"]: member["digest"] for member in manifest_artifact.get("native_members", [])}
    _fail(amd_grant.get("member_digests", {}) == member_digests and redistribution_grant.get("member_digests", {}) == member_digests, f"third-party native-member grant scope mismatch for {backend}:{artifact['path']}")
    return {
        "license": evidence["license"],
        "license_evidence": evidence["license_evidence"],
        "amd_use_grant": evidence["amd_use_grant"],
        "redistribution_grant": evidence["redistribution_grant"],
        "license_text": license_document["license_text"],
        "redistribution_terms": redistribution_grant["redistribution_terms"],
        "conditions": redistribution_grant["conditions"],
    }


def _third_party_artifact_provenance(
    record: dict[str, Any],
    data: dict[str, Any],
    artifact: dict[str, Any],
    manifest_artifact: dict[str, Any],
) -> tuple[str, str, dict[str, Any]]:
    acceptance = data["acceptance_run"]
    source_lock = artifact.get("source_lock")
    _fail(isinstance(source_lock, str) and bool(source_lock), f"third-party artifact lacks a source lock for {record['backend']}:{artifact['path']}")
    lock = acceptance.get("dependency_locks", {}).get(source_lock)
    _fail(isinstance(lock, dict), f"third-party artifact source lock is unresolved for {record['backend']}:{artifact['path']}")
    repository = artifact.get("source_repository")
    revision = artifact.get("source_revision")
    _fail(isinstance(repository, str) and bool(repository) and isinstance(revision, str) and bool(revision), f"third-party artifact lacks explicit source provenance for {record['backend']}:{artifact['path']}")
    _fail(lock["repository"] == repository and lock["revision"] == revision, f"third-party artifact source lock mismatch for {record['backend']}:{artifact['path']}")
    if manifest_artifact["file_type"] == "wheel":
        declarations = [
            evidence for evidence in acceptance.get("wheelhouse", {}).values()
            if evidence["backend"] == record["backend"] and evidence["artifact_path"] == artifact["path"]
        ]
        _fail(len(declarations) == 1, f"third-party wheel lacks a unique wheelhouse declaration for {record['backend']}:{artifact['path']}")
        evidence = declarations[0]
        _fail(evidence.get("source_lock") == source_lock, f"third-party wheel/source lock mismatch for {record['backend']}:{artifact['path']}")
        callsite = artifact.get("source_callsite")
        _fail(isinstance(callsite, str) and bool(callsite) and evidence.get("source_callsite") == callsite, f"third-party wheel callsite mismatch for {record['backend']}:{artifact['path']}")
        _fail(acceptance.get("resolved_urls", {}).get(callsite) == evidence["uri"], f"third-party wheel URI is not independently resolved for {record['backend']}:{artifact['path']}")
    permissions = _third_party_artifact_permissions(data, record, artifact, manifest_artifact, revision)
    return repository, revision, permissions


def _canonical_package_legal_manifest(record: dict[str, Any], data: dict[str, Any], assets: dict[str, Any]) -> dict[str, Any]:
    acceptance = data["acceptance_run"]
    source_trees = _source_legal_entries(data)
    metadata_paths = {entry["path"] for entry in record["package_metadata"]}
    manifest = next((item for item in data.get("install_manifests", []) if item["id"] == record.get("install_manifest_id")), None)
    manifest_artifacts = {item["path"]: item for item in (manifest or {}).get("artifacts", [])}
    artifacts = []
    for artifact in sorted(record["artifacts"], key=lambda item: item["path"]):
        if artifact["path"] in metadata_paths:
            continue
        manifest_artifact = manifest_artifacts.get(artifact["path"], {})
        if manifest_artifact.get("origin", "deepstream") == "third-party":
            repository, revision, permissions = _third_party_artifact_provenance(record, data, artifact, manifest_artifact)
        else:
            repository = artifact.get("source_repository", acceptance["source_repository"])
            revision = artifact.get("source_revision", data["evaluation_commit"])
            permissions = {}
        _fail(any(tree["repository"] == repository and tree["revision"] == revision for tree in source_trees) or not source_trees and repository == acceptance["source_repository"] and revision == data["evaluation_commit"], f"artifact lacks a source-tree legal binding for {record['backend']}:{artifact['path']}")
        artifacts.append({
            "path": artifact["path"],
            "digest": artifact["digest"],
            "component_id": artifact["component_id"],
            "source_repository": repository,
            "source_revision": revision,
            **permissions,
        })
    packaged_assets = []
    for payload in sorted(record["asset_payloads"], key=lambda item: (item["asset_id"], item["path"])):
        asset = assets[payload["asset_id"]]
        expected = {"asset_id": asset["id"], "uri": asset["uri"], "revision": asset["revision"], "asset_digest": asset["digest"], "license": asset["license"]}
        license_document = _permission_document(data, asset["license_evidence"], expected, "license")
        redistribution = _permission_document(data, asset["redistribution"]["grant_evidence"], expected, "grant")
        _fail(redistribution["redistribution"] is True, f"packaged asset redistribution is denied for {asset['id']}")
        packaged_assets.append({
            "asset_id": payload["asset_id"],
            "path": payload["path"],
            "digest": payload["digest"],
            "license": asset["license"],
            "license_evidence": asset["license_evidence"],
            "redistribution_evidence": asset["redistribution"]["grant_evidence"],
            "license_text": license_document["license_text"],
            "redistribution_terms": redistribution["redistribution_terms"],
            "conditions": redistribution["conditions"],
        })
    return {
        "schema_version": 1,
        "backend": record["backend"],
        "source_trees": source_trees,
        "artifacts": artifacts,
        "assets": packaged_assets,
    }


def _package_license_text(manifest: dict[str, Any]) -> str:
    sections = [f"DeepStream {manifest['backend']} package licenses\n"]
    for tree in manifest["source_trees"]:
        license_text = Path(tree["license_path"]).read_text()
        sections.append(
            f"\nSource tree: {tree['id']}\nRevision: {tree['revision']}\n"
            f"License member: {tree['license_member']}\nLicense SHA256: {tree['license_evidence']}\n"
            f"LFS closure: {tree['lfs_closure_digest']}\n\n{license_text}"
        )
        if not license_text.endswith("\n"):
            sections.append("\n")
    for artifact in manifest["artifacts"]:
        if "license_text" not in artifact:
            continue
        sections.append(
            f"\nThird-party artifact: {artifact['path']}\nPayload SHA256: {artifact['digest']}\n"
            f"License: {artifact['license']}\nLicense SHA256: {artifact['license_evidence']}\n\n{artifact['license_text']}"
        )
        if not artifact["license_text"].endswith("\n"):
            sections.append("\n")
    for asset in manifest["assets"]:
        sections.append(
            f"\nPackaged asset: {asset['asset_id']}\nPath: {asset['path']}\nPayload SHA256: {asset['digest']}\n"
            f"License: {asset['license']}\nLicense SHA256: {asset['license_evidence']}\n\n{asset['license_text']}"
        )
        if not asset["license_text"].endswith("\n"):
            sections.append("\n")
    return "".join(sections)


def _package_notice_text(manifest: dict[str, Any]) -> str:
    lines = [f"DeepStream {manifest['backend']} actual-closure notices"]
    for artifact in manifest["artifacts"]:
        lines.append(f"artifact {artifact['path']} {artifact['digest']} source={artifact['source_repository']} revision={artifact['source_revision']}")
        if "license" in artifact:
            lines.append(f"artifact {artifact['path']} license={artifact['license']} license-evidence={artifact['license_evidence']} amd-use-evidence={artifact['amd_use_grant']} redistribution-evidence={artifact['redistribution_grant']}")
            lines.append(f"artifact {artifact['path']} redistribution-terms: {artifact['redistribution_terms']}")
            lines.extend(f"artifact {artifact['path']} condition: {condition}" for condition in artifact["conditions"])
    for asset in manifest["assets"]:
        lines.append(f"asset {asset['asset_id']} path={asset['path']} license={asset['license']} license-evidence={asset['license_evidence']} redistribution-evidence={asset['redistribution_evidence']}")
        lines.append(f"asset {asset['asset_id']} redistribution-terms: {asset['redistribution_terms']}")
        lines.extend(f"asset {asset['asset_id']} condition: {condition}" for condition in asset["conditions"])
    for tree in manifest["source_trees"]:
        lines.append(f"source-tree {tree['id']} revision={tree['revision']} checkout={tree['checkout_digest']} license={tree['license_evidence']} lfs={tree['lfs_closure_digest']}")
    return "\n".join(lines) + "\n"


def _source_offer_text(metadata: dict[str, Any]) -> str:
    return (
        "Corresponding sources:\n"
        f"repository: {metadata['source_uri']}\n"
        f"commit: {metadata['source_commit']}\n"
        f"tree_digest: {metadata['source_tree_digest']}\n"
        f"closure_digest: {metadata['closure_digest']}\n"
        f"legal_manifest_digest: {metadata['legal_manifest_digest']}\n"
        "Retrieve the repository and check out the recorded commit. Recursive mirrors and sealed LFS objects are required.\n"
    )


def _check_package_legal_manifest(record: dict[str, Any], data: dict[str, Any], assets: dict[str, Any]) -> None:
    backend = record["backend"]
    legal_manifest = _canonical_package_legal_manifest(record, data, assets)
    _fail(record.get("legal_manifest") == legal_manifest, f"package legal manifest mismatch for {backend}")
    legal_manifest_digest = _digest(legal_manifest)
    closure_digest = _package_closure_digest(record)
    for item in record["package_metadata"]:
        _fail(item["closure_digest"] == closure_digest and item["legal_manifest_digest"] == legal_manifest_digest, f"package legal closure mismatch for {backend}:{item['path']}")
        if item["metadata_kind"] == "license":
            _fail(item["text"] == _package_license_text(legal_manifest), f"package generated license mismatch for {backend}")
        elif item["metadata_kind"] == "notice":
            _fail(item["text"] == _package_notice_text(legal_manifest), f"package generated notice mismatch for {backend}")
        elif item["metadata_kind"] == "source-offer":
            _fail(item["text"] == _source_offer_text(item), f"package source-offer content mismatch for {backend}")


def _package_closure_digest(record: dict[str, Any]) -> str:
    metadata_paths = {item["path"] for item in record["package_metadata"]}
    return _digest({
        "artifacts": [item for item in record["artifacts"] if item["path"] not in metadata_paths],
        "asset_payloads": record["asset_payloads"],
        "symlinks": record["symlinks"],
        "directories": record.get("directories", []),
        "debian_dependencies": record["debian_dependencies"],
        "legal_manifest": record["legal_manifest"],
        "package_relationships": [
            {
                "package_id": output["package_id"],
                **{key: output.get(key, []) for key in ("debian_dependencies", "debian_conflicts", "debian_provides", "debian_replaces", "debian_breaks", "debian_predepends")},
                "maintainer_scripts": output.get("maintainer_scripts", {}),
            }
            for output in record.get("outputs", [])
        ],
    })


def _required_dynamic_loads(inventory_records: list[dict[str, Any]], component_ids: list[str]) -> set[str]:
    required = set()
    owners = set(component_ids)
    for record in inventory_records:
        if record["category"] != "dynamic" or record["component_id"] not in owners:
            continue
        origin = record["origin"]
        if origin.startswith("dynamic:"):
            required.add(origin.rsplit(":", 1)[-1])
        elif origin.startswith("dynamic-runtime:"):
            required.add(origin.rsplit(":", 1)[-1])
    return required


def _check_dynamic_inventory_coverage(record: dict[str, Any], inventory_records: list[dict[str, Any]]) -> set[str]:
    required = _required_dynamic_loads(inventory_records, record["component_ids"])
    actual = {dependency["needed"] for dependency in record["elf_dependencies"] if dependency["relationship"] == "dynamic"}
    _fail(required.issubset(actual), f"missing dynamic-load scanner/build coverage for {record['backend']}: {sorted(required - actual)}")
    return required


def _reviewed_runtime_mapping_paths(data: dict[str, Any], install_manifest: dict[str, Any]) -> set[str]:
    reviewed = set()

    def add(path_value: str, digest: str) -> None:
        path = Path(path_value)
        _fail(_file_digest(path) == digest, f"reviewed runtime object identity mismatch for {path}")
        reviewed.update((str(path), str(path.resolve())))

    for evidence in data["acceptance_run"].get("immutable_inputs", []):
        if evidence.get("kind") in {"system-python", "system-python-tree"}:
            continue
        add(evidence["path"], evidence["digest"])
    for artifact in install_manifest["artifacts"]:
        if artifact["file_type"] == "elf":
            add(str(Path(install_manifest["root"]) / artifact["path"]), artifact["digest"])
    for build in data["build_records"]:
        if build["backend"] != install_manifest["backend"]:
            continue
        for evidence in build.get("dependency_objects", {}).values():
            add(evidence["path"], evidence["digest"])
        for artifact_path, root_value in build.get("wheel_extraction_roots", {}).items():
            artifact = next(item for item in install_manifest["artifacts"] if item["path"] == artifact_path)
            for member in artifact.get("native_members", []):
                add(str(Path(root_value) / member["path"]), member["digest"])
    return reviewed


def _check_runtime_mapping_coverage(reviewed_paths: set[str], mapped: list[str]) -> None:
    unexpected = {str(Path(path).resolve()) for path in mapped} - reviewed_paths
    _fail(not unexpected, f"unexpected runtime mappings: {sorted(unexpected)}")


def _check_runtime_python_import_inventory(acceptance: dict[str, Any], wheel_root: Path, imports: dict[str, Any], name: str, additional_wheel_roots: list[Path] | None = None) -> None:
    reviewed_files = {}
    reviewed_trees = []
    for evidence in acceptance.get("immutable_inputs", []):
        kind = evidence.get("kind")
        if kind not in {"system-python", "system-python-tree"}:
            continue
        path = Path(evidence["path"])
        if kind == "system-python":
            _fail(path.is_file() and _file_digest(path) == evidence["digest"], f"reviewed system-Python input identity mismatch for {path}")
            reviewed_files[str(path.resolve())] = evidence["digest"]
        else:
            _fail(path.is_dir() and _tree_identity(path)[0] == evidence["digest"], f"reviewed system-Python tree identity mismatch for {path}")
            reviewed_trees.append(path.resolve())
    wheel_root = wheel_root.resolve(strict=True)
    wheel_roots = [wheel_root, *(Path(root).resolve(strict=True) for root in additional_wheel_roots or [])]
    for imported_name, imported in imports.items():
        root_module = imported_name.partition(".")[0].lower()
        _fail(root_module not in {"nvidia", "cuda", "pycuda", "tensorrt"}, f"runtime Python imported an NVIDIA package for {name}:{imported_name}")
        paths = [imported.get("file"), *imported.get("path", [])]
        present = [path for path in paths if path is not None]
        if not present:
            _fail(imported_name in sys.builtin_module_names, f"runtime Python import has no physical or built-in identity for {name}:{imported_name}")
            continue
        for value in present:
            _fail(isinstance(value, str) and Path(value).is_absolute(), f"runtime Python imported path mismatch for {name}:{imported_name}")
            candidate = Path(value).resolve(strict=True)
            _fail(not any(token in str(candidate).lower() for token in AMD_FORBIDDEN_LIBRARIES) and not any(part.lower() in {"nvidia", "cuda", "pycuda", "tensorrt"} for part in candidate.parts), f"runtime Python imported an NVIDIA path for {name}:{imported_name}")
            if any(candidate.is_relative_to(root) for root in wheel_roots):
                _fail(candidate.is_file() or candidate.is_dir(), f"runtime Python wheel import is not a physical file/directory for {name}:{imported_name}")
                continue
            if candidate.is_file():
                _fail(str(candidate) in reviewed_files or any(candidate.is_relative_to(root) for root in reviewed_trees), f"unreviewed runtime Python import for {name}:{imported_name}:{candidate}")
                continue
            if candidate.is_dir():
                _fail(any(candidate.is_relative_to(root) for root in reviewed_trees), f"unreviewed runtime Python namespace path for {name}:{imported_name}:{candidate}")
                continue
            _fail(False, f"runtime Python imported path is not regular for {name}:{imported_name}:{candidate}")


def _check_manifest_artifact_identity(manifest: dict[str, Any], artifact: dict[str, Any]) -> None:
    if artifact["file_type"] == "elf" and artifact.get("origin", "deepstream") == "deepstream":
        _fail(artifact.get("backend_note") == manifest["backend"], f"artifact backend note mismatch for {artifact['path']}")
        _fail(artifact.get("backend_symbol") == f"ds_gpu_backend_{manifest['backend']}", f"artifact backend symbol mismatch for {artifact['path']}")


def _loader_dependency_parents(dependencies: list[dict[str, Any]]) -> dict[str, set[str]]:
    parents = {}
    for dependency in dependencies:
        if dependency["relationship"] not in {"direct", "transitive", "dynamic"}:
            continue
        consumer = dependency.get("via", dependency["artifact_path"])
        parents.setdefault(dependency["resolved_path"], set()).add(consumer)
    return parents


def _check_dependency_architecture(consumer: dict[str, Any], provider: dict[str, Any], backend: str, owner: str, needed: str) -> None:
    _fail(provider.get("elf_class") == consumer.get("elf_class") and provider.get("machine") == consumer.get("machine"), f"physical dependency architecture mismatch for {backend}:{owner}:{needed}")
    _fail(provider.get("elf_class") == "ELF64" and provider.get("machine") == 62, f"physical dependency provider is not x86-64 for {backend}:{owner}:{needed}")


def _check_packages(data: dict[str, Any], index: dict[str, dict[str, Any]], assets: dict[str, Any], baseline_backends: dict[str, set[str]], full_parity: bool) -> None:
    manifests = {manifest["backend"]: manifest for manifest in data["install_manifests"]}
    _fail(len(manifests) == 2 and set(manifests) == {"amd", "nvidia"}, "install manifests must be backend unique")
    packages = {record["backend"]: record for record in data["package_records"]}
    _fail(len(packages) == len(data["package_records"]), "duplicate backend package records")
    declared_owners = {}
    for component in _leaves(data):
        for backend in ("amd", "nvidia"):
            for path in _artifacts(component, backend):
                key = (backend, path)
                _fail(key not in declared_owners or declared_owners[key] == component["id"], f"duplicate artifact owner for {backend}:{path}")
                declared_owners[key] = component["id"]
    manifest_artifacts = {}
    for manifest in data["install_manifests"]:
        expected_runtime = "rocm" if manifest["backend"] == "amd" else "cuda"
        _fail(manifest["runtime_name"] == expected_runtime, f"manifest runtime mismatch for {manifest['backend']}")
        for artifact in manifest["artifacts"]:
            _relative_path(artifact["path"], "install artifact")
            key = (manifest["backend"], artifact["path"])
            _fail(key not in manifest_artifacts, f"duplicate manifest artifact {key}")
            component = index.get(artifact["component_id"])
            _fail(component is not None and component["node_type"] == "leaf", f"manifest artifact owned by unknown/non-leaf {artifact['component_id']}")
            _fail(artifact["path"] in _artifacts(component, manifest["backend"]), f"undeclared artifact {artifact['path']}")
            _check_manifest_artifact_identity(manifest, artifact)
            manifest_artifacts[key] = artifact
        artifact_paths = {path for backend, path in manifest_artifacts if backend == manifest["backend"]}
        links = {}
        for link in manifest["symlinks"]:
            _fail(link["path"] not in links and link["path"] not in artifact_paths, f"symlink collision for {link['path']}")
            links[link["path"]] = _resolve_symlink(link["path"], link["target"])
        for path in links:
            seen = set()
            target = path
            while target in links:
                _fail(target not in seen, f"symlink cycle for {path}")
                seen.add(target)
                target = links[target]
            _fail(target in artifact_paths, f"dangling symlink for {path}")
        package = packages.get(manifest["backend"])
        if package is not None:
            _fail(package["symlinks"] == manifest["symlinks"], f"package symlink mismatch for {manifest['backend']}")
    acceptance = data["acceptance_run"]
    execution_mounts = _acceptance_execution_mounts(acceptance)
    environments = acceptance["backend_environments"]
    for backend, environment in environments.items():
        _fail(environment["gpu_vendor"] == backend, f"backend selection mismatch for {backend}")
        manifest = manifests[backend]
        _fail(environment["toolchain_digest"] == manifest["toolchain_digest"], f"acceptance toolchain mismatch for {backend}")
        _fail(environment["ds_root"] == manifest["root"], f"acceptance install root mismatch for {backend}")
        for field in ("ds_root", "deps_root", "package_staging_root"):
            _fail(Path(environment[field]).is_absolute(), f"non-absolute {field} for {backend}")
    owned_roots = {
        f"{backend}:{field}": Path(environment[field]).resolve(strict=False)
        for backend, environment in environments.items()
        for field in ("ds_root", "deps_root", "package_staging_root")
    }
    for backend, environment in environments.items():
        runtime_field = "rocm_path" if backend == "amd" else "cuda_path"
        owned_roots[f"{backend}:runtime_root"] = Path(environment[runtime_field]).resolve(strict=False)
    for left_name, left in owned_roots.items():
        for right_name, right in owned_roots.items():
            if left_name >= right_name:
                continue
            _fail(left != right and left not in right.parents and right not in left.parents, f"overlapping backend roots {left_name} and {right_name}")
    for backend, environment in environments.items():
        runtime_field = "rocm_path" if backend == "amd" else "cuda_path"
        other_field = "cuda_path" if backend == "amd" else "rocm_path"
        _fail(environment[other_field] == "", f"unexpected {other_field} for {backend}")
        _fail(Path(environment[runtime_field]).is_absolute(), f"non-absolute {runtime_field} for {backend}")
        if full_parity:
            _fail(Path(environment[runtime_field]).is_dir(), f"missing {runtime_field} for {backend}")
            _check_toolchain(manifests[backend], environment, acceptance)
    _fail(acceptance["ds_root"] == environments["amd"]["ds_root"] and acceptance["deps_root"] == environments["amd"]["deps_root"], "AMD acceptance environment mismatch")
    for record in data["build_records"]:
        environment = environments[record["backend"]]
        _fail(record["root"] == environment["ds_root"] and record["sysroot"] == environment["deps_root"], f"build environment mismatch for {record['backend']}")
        _fail(record["source_commit"] == data["evaluation_commit"] and record["acceptance_run_id"] == acceptance["id"], "stale/unbound build record")
        _check_execution(record, data["acceptance_run"]["driver_execution"]["execution_id"], acceptance_run_id=data["acceptance_run"]["id"], path_mappings={"/workspace": str(Path(data["acceptance_run"]["repository_root"]).resolve())}, mounts=execution_mounts, mount_copy_relocation=True)
        _fail(record["source_digest"] == data["baseline_catalog"]["source_tree_digest"], "build source digest mismatch")
        for component_id in record["component_ids"]:
            _fail(component_id in index and index[component_id]["node_type"] == "leaf", f"invalid build component {component_id}")
        free = set(record["dependency_free_artifacts"])
        _fail(all(_elf_owner_allowed(path, record, manifest_artifacts) for path in free) and set(record["dependency_free_evidence"]) == free, "dependency-free ELF evidence mismatch")
        scanned = {dependency["artifact_path"] for dependency in record["elf_dependencies"]}
        for path in record["artifact_digests"]:
            artifact = manifest_artifacts.get((record["backend"], path))
            if artifact is not None and artifact["file_type"] == "elf":
                _fail(path in scanned or path in free, f"missing ELF dependency audit for {path}")
            if artifact is not None and artifact["file_type"] == "wheel":
                for member in artifact.get("native_members", []):
                    owner = f"{path}:{member['path']}"
                    origin = artifact.get("origin", "deepstream")
                    expected_note = record["backend"] if origin == "deepstream" else member.get("backend_note")
                    expected_symbol = f"ds_gpu_backend_{record['backend']}" if origin == "deepstream" else member.get("backend_symbol")
                    _fail(member.get("backend_note") == expected_note and member.get("backend_symbol") == expected_symbol, f"native wheel backend identity mismatch for {owner}")
                    _fail(owner in scanned or owner in free, f"missing native wheel dependency audit for {owner}")
        for dependency in record["elf_dependencies"]:
            allow_absolute = any(
                replacement["from"] == dependency["needed"] and replacement["disposition"] in {"external-runtime", "system-runtime"}
                for replacement in record["dependency_replacements"]
            )
            mounted_owner = _mounted_runtime_owner(dependency, record)
            if mounted_owner:
                _resolved_dependency_path(dependency["artifact_path"], "ELF owner", True)
            else:
                _relative_path(dependency["artifact_path"], "ELF owner")
                _fail(_elf_owner_allowed(dependency["artifact_path"], record, manifest_artifacts), "ELF dependency owner mismatch")
            _resolved_dependency_path(dependency["resolved_path"], "ELF dependency", allow_absolute)
            if record["backend"] == "amd":
                identity = f"{dependency['needed']} {dependency['resolved_path']}".lower()
                _fail(not any(token in identity for token in AMD_FORBIDDEN_LIBRARIES), f"NVIDIA runtime dependency {dependency['needed']} resolved as {dependency['resolved_path']}")
    for component in _leaves(data):
        if component["build_method"] == "no-build":
            _fail(not any(component["installed_artifacts"].values()), f"no-build component installs binary for {component['id']}")
        if component["validation_status"] != "passed":
            continue
        if not any(component["installed_artifacts"].values()):
            _fail("no_installed_artifact_disposition" in component, f"missing installed artifact for {component['id']}")
        if not component["source_targets"]:
            _fail("source_less_disposition" in component, f"missing source-less disposition for {component['id']}")
        for backend in sorted(_required_backends(component, baseline_backends)):
            manifest = manifests[backend]
            for path in _artifacts(component, backend):
                _fail((backend, path) in manifest_artifacts, f"missing {backend} artifact {path}")
            records = [record for record in data["build_records"] if component["id"] in record["component_ids"] and record["backend"] == backend]
            if component["build_method"] == "no-build":
                _fail(not records, f"unexpected build record for {component['id']}")
                continue
            _fail(bool(records), f"missing {backend} build record for {component['id']}")
            for record in records:
                _fail(record["root"] == manifest["root"], f"build root mismatch for {backend}")
                _fail(record["install_digest"] == manifest["digest"], f"build install digest mismatch for {backend}")
                expected = {path: artifact["digest"] for (item_backend, path), artifact in manifest_artifacts.items() if item_backend == backend and artifact["component_id"] in record["component_ids"]}
                _fail(record["artifact_digests"] == expected, f"build output mismatch for {backend}:{component['id']}")
    for (backend, path), artifact in manifest_artifacts.items():
        owner = index[artifact["component_id"]]
        if owner["validation_status"] == "passed" or full_parity:
            _fail(any(
                owner["id"] in record["component_ids"] and record["backend"] == backend
                and record["artifact_digests"].get(path) == artifact["digest"]
                for record in data["build_records"]
            ), f"missing build evidence for {backend}:{path}")
    for run_owner in _leaves(data):
        if run_owner["validation_status"] != "passed":
            continue
        for backend in sorted(_required_backends(run_owner, baseline_backends)):
            package = packages.get(backend)
            _fail(package is not None, f"missing {backend} package for {run_owner['id']}")
            for behavior in run_owner["behaviors"]:
                for asset_id in behavior["required_asset_ids"]:
                    _fail(asset_id in package["asset_ids"] or asset_id in package["external_asset_ids"], f"required asset {asset_id} lacks {backend} package disposition")
        for run in run_owner["validation_runs"]:
            for path, digest in run["artifact_digests"].items():
                artifact = manifest_artifacts.get((run["backend"], path))
                _fail(artifact is not None and artifact["digest"] == digest, f"artifact digest mismatch for {run['backend']}:{path}")
    _check_wheelhouse(data, manifests, manifest_artifacts)
    expected_debian = {"amd": set(), "nvidia": set()}
    for record in data["build_records"]:
        package = packages.get(record["backend"])
        _fail(package is not None, f"missing package for build {record['backend']}")
        dependencies = record["elf_dependencies"]
        replacements = record["dependency_replacements"]
        runtime_names = {dependency["needed"] for dependency in dependencies}
        build_only_names = {replacement["from"] for replacement in replacements if replacement["disposition"] == "build-only"}
        _fail(set(replacement["from"] for replacement in replacements) == runtime_names | build_only_names, f"dependency replacement coverage mismatch for {record['backend']}")
        replacement_identities = {(replacement["from"], replacement["to"], replacement["disposition"], replacement["destination"], replacement.get("digest")) for replacement in replacements}
        _fail(len(replacement_identities) == len(replacements), f"conflicting dependency replacements for {record['backend']}")
        replacement_edges = {}
        for dependency in dependencies:
            candidates = [replacement for replacement in replacements if replacement["from"] == dependency["needed"]]
            _fail(len(candidates) == 1, f"dependency disposition count mismatch for {dependency['needed']}")
            replacement_edges[id(candidates[0])] = dependency
        for replacement in replacements:
            _fail(replacement["consumer"] in record["component_ids"], f"dependency consumer outside build for {replacement['consumer']}")
            disposition = replacement["disposition"]
            if disposition != "build-only":
                dependency = replacement_edges[id(replacement)]
                mounted_owner = _mounted_runtime_owner(dependency, record)
                if not mounted_owner:
                    owner = manifest_artifacts[(record["backend"], dependency["artifact_path"].partition(":")[0])]
                    _fail(replacement["consumer"] == owner["component_id"], f"dependency consumer mismatch for {replacement['consumer']}")
            _fail(replacement["revision"].strip().lower() not in MUTABLE_REVISIONS, f"mutable dependency revision {replacement['revision']}")
            if disposition == "debian":
                _check_replacement_physical_evidence(replacement, acceptance)
                _fail("digest" in replacement, f"missing Debian dependency digest {replacement['to']}")
                expected_debian[record["backend"]].add(replacement["to"])
            elif disposition == "bundled-runtime":
                dependency = replacement_edges[id(replacement)]
                _fail(replacement["destination"] == dependency["resolved_path"], f"bundled dependency destination mismatch for {replacement['to']}")
                _fail("digest" in replacement, f"missing bundled dependency digest {replacement['to']}")
                _fail(any(item["path"] == replacement["destination"] and item["digest"] == replacement["digest"] for item in package["payload_entries"]), f"missing bundled payload {replacement['destination']}")
                if "asset_id" in replacement:
                    asset = assets.get(replacement["asset_id"])
                    _fail(asset is not None, f"unknown dependency asset {replacement['asset_id']}")
                    _fail(asset["digest"] == replacement["digest"], f"dependency asset digest mismatch for {replacement['asset_id']}")
                    _fail(record["backend"] != "amd" or asset["amd_use"]["allowed"], f"AMD use denied for {replacement['asset_id']}")
                    _fail(asset["redistribution"]["allowed"], f"redistribution denied for {replacement['asset_id']}")
                dependency_object = record["dependency_objects"].get(dependency["resolved_path"])
                _fail(dependency_object is not None and _file_digest(Path(dependency_object["path"])) == replacement["digest"], f"bundled dependency object mismatch for {replacement['to']}")
            elif disposition in {"external-runtime", "system-runtime"}:
                dependency = replacement_edges[id(replacement)]
                evidence = replacement.get("external_evidence")
                _fail(evidence is not None and evidence["digest"] == replacement.get("digest"), f"missing external runtime evidence {replacement['to']}")
                _fail(evidence["location"] == dependency["resolved_path"], f"external dependency location mismatch for {replacement['to']}")
                if "asset_id" in replacement:
                    asset = assets.get(replacement["asset_id"])
                    _fail(asset is not None and asset["digest"] == replacement["digest"], f"external asset digest mismatch for {replacement['asset_id']}")
                    _fail(record["backend"] != "amd" or asset["amd_use"]["allowed"], f"AMD use denied for {replacement['asset_id']}")
                dependency_object = record.get("external_mount_objects", {}).get(dependency["resolved_path"]) or record["dependency_objects"].get(dependency["resolved_path"])
                _fail(dependency_object is not None, f"missing external dependency object for {replacement['to']}")
                _fail(_file_digest(Path(dependency_object["path"])) == replacement["digest"], f"external dependency object mismatch for {replacement['to']}")
            else:
                _check_replacement_physical_evidence(replacement, acceptance)
                _fail(replacement["from"] not in runtime_names, f"runtime dependency marked build-only {replacement['to']}")
                _fail("digest" in replacement, f"missing build dependency digest {replacement['to']}")
                if "asset_id" in replacement:
                    asset = assets.get(replacement["asset_id"])
                    _fail(asset is not None and asset["digest"] == replacement["digest"], f"build asset digest mismatch for {replacement['asset_id']}")
                    _fail(record["backend"] != "amd" or asset["amd_use"]["allowed"], f"AMD use denied for {replacement['asset_id']}")
    for record in data["package_records"]:
        backend = record["backend"]
        _fail(record["source_commit"] == data["evaluation_commit"], "stale package record")
        _check_execution(record, data["acceptance_run"]["driver_execution"]["execution_id"], acceptance_run_id=data["acceptance_run"]["id"], path_mappings={"/workspace": str(Path(data["acceptance_run"]["repository_root"]).resolve())}, mounts=execution_mounts, mount_copy_relocation=True)
        manifest = next((item for item in data["install_manifests"] if item["id"] == record["install_manifest_id"]), None)
        _fail(manifest is not None and manifest["backend"] == backend, "package manifest/backend mismatch")
        for field in ("digest", "runtime_name", "runtime_version", "gpu_architecture", "toolchain"):
            _fail(record["manifest_digest" if field == "digest" else field] == manifest[field], f"package metadata mismatch for {backend}:{field}")
        _fail(set(record["debian_dependencies"]) == expected_debian[backend], f"Debian dependency closure mismatch for {backend}")
        _check_package_outputs(record)
        expected_artifacts = {path: artifact for (item_backend, path), artifact in manifest_artifacts.items() if item_backend == backend}
        actual_artifacts = {artifact["path"]: artifact for artifact in record["artifacts"]}
        _fail(len(actual_artifacts) == len(record["artifacts"]) and set(actual_artifacts) == set(expected_artifacts), f"package artifact coverage mismatch for {backend}")
        expected_payload = {}
        for path, artifact in expected_artifacts.items():
            actual = actual_artifacts[path]
            _fail(actual["component_id"] == artifact["component_id"] and actual["digest"] == artifact["digest"], f"package artifact digest mismatch: {path}")
            expected_payload[path] = artifact["digest"]
        _fail(set(record["asset_ids"]) == {item["asset_id"] for item in record["asset_payloads"]}, f"package asset identity mismatch for {backend}")
        _fail(set(record["external_asset_ids"]) == set(record["external_asset_evidence"]), f"external asset evidence mismatch for {backend}")
        _fail(set(record["unused_asset_ids"]) == set(record["unused_asset_evidence"]), f"unused asset evidence mismatch for {backend}")
        _fail(not set(record["asset_ids"]).intersection(record["external_asset_ids"]), "asset is both packaged and external")
        covered_assets = set(record["asset_ids"]) | set(record["external_asset_ids"]) | set(record["unused_asset_ids"])
        _fail(covered_assets == set(assets), f"registered asset disposition mismatch for {backend}")
        _fail(not set(record["unused_asset_ids"]).intersection(record["asset_ids"] + record["external_asset_ids"]), "unused asset has another disposition")
        for asset_id in record["external_asset_ids"]:
            asset = assets[asset_id]
            evidence = record["external_asset_evidence"][asset_id]
            _fail(evidence["digest"] == asset["digest"] and evidence["location"] == asset["uri"], f"external asset identity mismatch for {asset_id}")
            _fail(evidence["license_evidence"] == asset["license_evidence"] and evidence["grant_evidence"] == asset["amd_use"]["grant_evidence"], f"external asset permission mismatch for {asset_id}")
        for asset_id in record["asset_ids"] + record["external_asset_ids"]:
            _fail(asset_id in assets, f"unknown package asset {asset_id}")
        for item in record["asset_payloads"]:
            _relative_path(item["path"], "asset payload")
            _fail(item.get("source_digest", item["digest"]) == assets[item["asset_id"]]["digest"], f"packaged asset digest mismatch for {item['asset_id']}")
            _fail(item["path"] not in expected_payload, f"duplicate package payload path {item['path']}")
            expected_payload[item["path"]] = item["digest"]
        for asset_id in record["asset_ids"]:
            members = [item for item in record["asset_payloads"] if item["asset_id"] == asset_id]
            if len(members) > 1:
                extraction_map = [{"asset_id": asset_id, "path": item["path"], "digest": item["digest"]} for item in members]
                _fail(assets[asset_id].get("extraction_map_digest") == _digest(extraction_map), f"asset extraction map mismatch for {asset_id}")
        _check_package_legal_manifest(record, data, assets)
        closure_digest = _package_closure_digest(record)
        for item in record["package_metadata"]:
            _fail(item["source_path"] == acceptance["repository_root"] and item["source_commit"] == data["evaluation_commit"] and item["source_tree_digest"] == data["baseline_catalog"]["source_tree_digest"], f"package legal source identity mismatch for {backend}:{item['path']}")
            _fail(item["source_uri"] == acceptance["source_repository"], f"package source repository mismatch for {backend}:{item['path']}")
            _fail(urlsplit(item["source_uri"]).scheme in {"https", "http", "file"}, f"unsupported package source repository for {backend}:{item['path']}")
            if urlsplit(item["source_uri"]).scheme == "file":
                _fail(item["source_uri"] == Path(item["source_path"]).as_uri(), f"package local source repository mismatch for {backend}:{item['path']}")
            if item["metadata_kind"] == "source-offer":
                _fail(item["text"] == _source_offer_text(item), f"package source-offer content mismatch for {backend}")
            _relative_path(item["path"], "package metadata")
            _fail(not item["path"].startswith(("bin/", "lib/", "libexec/")), f"executable package metadata path {item['path']}")
            _fail(item["path"] not in expected_payload or expected_payload[item["path"]] == item["digest"], f"conflicting duplicate package payload path {item['path']}")
            expected_payload[item["path"]] = item["digest"]
        actual_payload = {item["path"]: item["digest"] for item in record["payload_entries"]}
        _fail(len(actual_payload) == len(record["payload_entries"]), f"duplicate payload entry for {backend}")
        for path in actual_payload:
            _relative_path(path, "package payload")
        _fail(actual_payload == expected_payload, f"package payload coverage mismatch for {backend}")
        for asset_id in record["asset_ids"]:
            _fail(backend != "amd" or assets[asset_id]["amd_use"]["allowed"], f"AMD use denied for {asset_id}")
            _fail(assets[asset_id]["redistribution"]["allowed"], f"redistribution denied for {asset_id}")
    for manifest in data["install_manifests"]:
        _fail(manifest["digest"] == _digest({key: value for key, value in manifest.items() if key != "digest"}), f"install manifest content digest mismatch for {manifest['backend']}")
    for package in data["package_records"]:
        _fail(package["package_digest"] == _digest({key: value for key, value in package.items() if key not in {"package_digest", "execution"}}), f"package content digest mismatch for {package['backend']}")
    if full_parity:
        _fail(set(packages) == {"amd", "nvidia"}, "full parity requires current AMD and NVIDIA packages")
        for backend, package in packages.items():
            _check_physical_package(manifests[backend], package, acceptance["backend_environments"][backend]["package_staging_root"])
        binary_inspections = {}
        physical_by_owner = {}
        for (backend, path), artifact in manifest_artifacts.items():
            _fail(index[artifact["component_id"]]["validation_status"] == "passed", f"unpassed installed artifact {path}")
            inspection = _check_binary_artifact(manifests[backend], artifact)
            if inspection is None:
                continue
            binary_inspections[(backend, path)] = inspection
            if "needed" in inspection:
                physical_by_owner[(backend, path)] = inspection
            for member in inspection.get("native_elf_members", []):
                physical_by_owner[(backend, f"{path}:{member['path']}")] = member["inspection"]
        for record in data["build_records"]:
            backend = record["backend"]
            wheel_consumers = {}
            wheel_object_files = {}
            expected_wheel_roots = {
                path for path in record["artifact_digests"]
                if (backend, path) in manifest_artifacts and manifest_artifacts[(backend, path)]["file_type"] == "wheel" and manifest_artifacts[(backend, path)].get("native_members")
            }
            declared_wheel_roots = record.get("wheel_extraction_roots", {})
            _fail(set(declared_wheel_roots) == expected_wheel_roots, f"physical wheel extraction coverage mismatch for {backend}")
            for artifact_path in sorted(expected_wheel_roots):
                wheel_root = Path(declared_wheel_roots[artifact_path])
                _fail(wheel_root.is_absolute(), f"wheel extraction root is not absolute for {backend}:{artifact_path}")
                _check_wheel_installation(Path(record["root"]) / artifact_path, wheel_root, artifact_path)
                for member in manifest_artifacts[(backend, artifact_path)].get("native_members", []):
                    owner = f"{artifact_path}:{member['path']}"
                    physical = wheel_root.joinpath(*PurePosixPath(member["path"]).parts)
                    _fail(physical.is_file() and _file_digest(physical) == member["digest"], f"physical wheel member mismatch for {backend}:{owner}")
                    inspection = physical_by_owner[(backend, owner)]
                    wheel_consumers[owner] = physical
                    wheel_object_files[owner] = (physical, inspection)
            scanned = {
                dependency["artifact_path"]
                for dependency in record["elf_dependencies"]
                if dependency["relationship"] in {"direct", "dynamic", "interpreter", "audit", "filter"}
                and not _mounted_runtime_owner(dependency, record)
            }
            free = set(record["dependency_free_artifacts"])
            expected_elves = {
                path for (item_backend, path) in physical_by_owner
                if item_backend == backend and path.split(":", 1)[0] in record["artifact_digests"]
            }
            _fail(scanned | free == expected_elves and not scanned & free, f"physical ELF audit coverage mismatch for {backend}")
            dynamic_owners = {dependency["artifact_path"] for dependency in record["elf_dependencies"] if dependency["relationship"] == "dynamic"}
            _fail(free == {path for path in expected_elves if path not in dynamic_owners and not physical_by_owner[(backend, path)]["needed"] and not loader_dependencies(physical_by_owner[(backend, path)])}, f"dependency-free physical ELF mismatch for {backend}")
            actual_direct = {(path, needed) for path in expected_elves for needed in physical_by_owner[(backend, path)]["needed"]}
            recorded_direct = {(dependency["artifact_path"], dependency["needed"]) for dependency in record["elf_dependencies"] if dependency["relationship"] == "direct"}
            _fail(recorded_direct == actual_direct, f"physical DT_NEEDED mismatch for {backend}")
            objects = {}
            object_files = {}
            for resolved, evidence in record["dependency_objects"].items():
                allow_absolute = any(
                    replacement["destination"] == resolved and replacement["disposition"] in {"external-runtime", "system-runtime"}
                    for replacement in record["dependency_replacements"]
                )
                _resolved_dependency_path(resolved, "dependency object", allow_absolute)
                path = Path(evidence["path"])
                _fail(_file_digest(path) == evidence["digest"], f"dependency object digest mismatch for {backend}:{resolved}")
                try:
                    objects[resolved] = inspect_elf_bytes(path.read_bytes(), resolved)
                    object_files[resolved] = (path, objects[resolved])
                except ValueError as error:
                    raise ParityError(f"invalid dependency object {backend}:{resolved}: {error}") from error
                if backend == "amd":
                    identity = f"{resolved} {path.resolve()} {objects[resolved]['soname']}".lower()
                    _fail(not any(token in identity for token in AMD_FORBIDDEN_LIBRARIES), f"NVIDIA physical dependency alias for {backend}:{resolved}")
            _fail(not set(objects).intersection(wheel_object_files), f"wheel member/external dependency identity collision for {backend}")
            object_files.update(wheel_object_files)
            for owner in free:
                inspection = physical_by_owner.get((backend, owner))
                if inspection is not None:
                    _fail(record["dependency_free_evidence"].get(owner) == _digest(inspection), f"dependency-free scan digest mismatch for {backend}:{owner}")

            dependency_parents = _loader_dependency_parents(record["elf_dependencies"])

            def consumer_object(owner):
                if owner in wheel_consumers:
                    return wheel_consumers[owner], physical_by_owner[(backend, owner)]
                if (backend, owner) in physical_by_owner:
                    return Path(record["root"]) / owner, physical_by_owner[(backend, owner)]
                return object_files[owner][0], objects[owner]

            def inherited_lineages(owner):
                if owner not in objects:
                    return [()]
                lineages = []

                def visit(current, ancestry):
                    parents = sorted(dependency_parents.get(current, ()))
                    if not parents:
                        yield ()
                        return
                    for parent in parents:
                        if parent in ancestry:
                            continue
                        for lineage in visit(parent, (parent, *ancestry)):
                            yield (parent, *lineage)

                for lineage in visit(owner, (owner,)):
                    lineages.append(lineage)
                    _fail(len(lineages) <= 128, f"too many loader RPATH inheritance paths for {backend}:{owner}")
                return lineages or [()]

            def resolve(owner, needed):
                consumer, inspection = consumer_object(owner)
                if Path(needed).is_absolute() and needed in object_files:
                    _fail(Path(needed).is_file(), f"mounted dependency is missing for {backend}:{owner}:{needed}")
                    return needed
                try:
                    resolutions = set()
                    for lineage in inherited_lineages(owner):
                        inherited = [consumer_object(ancestor) for ancestor in lineage]
                        resolutions.add(resolve_library(
                            needed,
                            consumer=consumer,
                            inspection=inspection,
                            objects=object_files,
                            library_path=record.get("ld_library_path", []),
                            cache_entries=record.get("loader_cache", []),
                            working_directory=Path(record["root"]),
                            inherited_rpaths=inherited,
                        ))
                    for resolved in resolutions:
                        _check_dependency_architecture(inspection, object_files[resolved][1], backend, owner, needed)
                    _fail(len(resolutions) == 1, f"loader RPATH inheritance paths select different dependencies for {backend}:{owner}:{needed}")
                    return resolutions.pop()
                except ValueError as error:
                    raise ParityError(f"loader resolution failed for {backend}:{owner}:{needed}: {error}") from error

            loader_edges = [dependency for dependency in record["elf_dependencies"] if dependency["relationship"] in {"interpreter", "audit", "filter"}]
            direct_edges = [dependency for dependency in record["elf_dependencies"] if dependency["relationship"] == "direct"]
            for dependency in direct_edges:
                _fail("via" not in dependency, f"direct dependency has an intermediate owner for {backend}:{dependency['needed']}")
                resolved = resolve(dependency["artifact_path"], dependency["needed"])
                _fail(dependency["resolved_path"] == resolved, f"direct dependency resolution mismatch for {backend}:{dependency['needed']}")
            required_dynamic = _check_dynamic_inventory_coverage(record, data["baseline_catalog"]["records"])
            dynamic_edges = [dependency for dependency in record["elf_dependencies"] if dependency["relationship"] == "dynamic"]
            for dependency in dynamic_edges:
                owner = dependency["artifact_path"]
                if dependency["resolved_path"] == owner:
                    inspection = physical_by_owner.get((backend, owner))
                    filename = PurePosixPath(owner.rsplit(":", 1)[-1]).name
                    _fail(
                        inspection is not None and (inspection.get("soname") == dependency["needed"] or (inspection.get("soname") is None and filename == dependency["needed"])),
                        f"dynamic self-load identity mismatch for {backend}:{owner}:{dependency['needed']}",
                    )
                    continue
                resolved = resolve(owner, dependency["needed"])
                _fail(dependency["resolved_path"] == resolved, f"dynamic dependency resolution mismatch for {backend}:{dependency['needed']}")
            if dynamic_edges or required_dynamic:
                dynamic_scan = record["dynamic_scan"]
                execution = _check_execution(dynamic_scan, acceptance["driver_execution"]["execution_id"], acceptance_run_id=acceptance["id"])
                output_path = Path(dynamic_scan["output_path"])
                _fail(_file_digest(output_path) == dynamic_scan["output_digest"], f"dynamic scanner output digest mismatch for {backend}")
                try:
                    dynamic_output = json.loads(output_path.read_text())
                except json.JSONDecodeError as error:
                    raise ParityError(f"invalid dynamic scanner output for {backend}") from error
                _fail(dynamic_output == {"edges": dynamic_edges}, f"dynamic scanner output mismatch for {backend}")
                _fail(output_path.read_bytes() == Path(execution["invocation"]["stdout_path"]).read_bytes(), f"dynamic scanner stdout mismatch for {backend}")
            reachable = {dependency["resolved_path"] for dependency in [*direct_edges, *dynamic_edges, *loader_edges]}
            pending = list(reachable)
            while pending:
                via = pending.pop()
                for dependency in record["elf_dependencies"]:
                    if dependency.get("via") == via and dependency["resolved_path"] not in reachable:
                        reachable.add(dependency["resolved_path"])
                        pending.append(dependency["resolved_path"])
            _fail(reachable - set(wheel_object_files) == set(objects), f"unreachable or undeclared dependency object for {backend}")
            actual_edges = {
                (dependency["artifact_path"], dependency.get("via", dependency["artifact_path"]), dependency["relationship"], dependency["needed"], dependency["resolved_path"])
                for dependency in record["elf_dependencies"] if dependency["relationship"] != "dynamic"
            }
            for via in objects:
                via_edges = [dependency for dependency in record["elf_dependencies"] if dependency.get("via") == via and dependency["relationship"] == "transitive"]
                direct_via_edges = [dependency for dependency in direct_edges if dependency["artifact_path"] == via]
                _fail(bool(via_edges) or bool(direct_via_edges) or not objects[via]["needed"], f"missing transitive dependency edges for {backend}:{via}")
                _fail({dependency["needed"] for dependency in [*via_edges, *direct_via_edges]} == set(objects[via]["needed"]), f"transitive DT_NEEDED mismatch for {backend}:{via}")
                for dependency in via_edges:
                    _fail(dependency["relationship"] == "transitive" and dependency["resolved_path"] in objects, f"invalid transitive dependency edge for {backend}:{via}")
                    resolved = resolve(via, dependency["needed"])
                    _fail(dependency["resolved_path"] == resolved, f"transitive dependency resolution mismatch for {backend}:{via}")
            expected_loader = set()
            for owner in expected_elves:
                for relationship, needed in loader_dependencies(physical_by_owner[(backend, owner)]):
                    expected_loader.add((owner, owner, relationship, needed, resolve(owner, needed)))
            for via, inspection in objects.items():
                for relationship, needed in loader_dependencies(inspection):
                    expected_loader.add((via, via, relationship, needed, resolve(via, needed)))
            actual_loader = {
                (dependency["artifact_path"], dependency.get("via", dependency["artifact_path"]), dependency["relationship"], dependency["needed"], dependency["resolved_path"])
                for dependency in loader_edges
            }
            _fail(actual_loader == expected_loader and len(actual_loader) == len(loader_edges), f"interpreter/audit/filter dependency coverage mismatch for {backend}")
            for owner in {dependency["artifact_path"] for dependency in direct_edges}:
                owner_edges = {dependency["needed"] for dependency in direct_edges if dependency["artifact_path"] == owner}
                _fail(owner_edges == set(physical_by_owner[(backend, owner)]["needed"]), f"direct dependency edge coverage mismatch for {backend}:{owner}")
            _fail(len(actual_edges) == len([dependency for dependency in record["elf_dependencies"] if dependency["relationship"] != "dynamic"]), f"duplicate flattened dependency edge for {backend}")
            scan_path = Path(record["elf_scan_path"])
            _fail(_file_digest(scan_path) == record["elf_scan_digest"], f"ELF scanner digest mismatch for {backend}")
            try:
                scan = json.loads(scan_path.read_text())
            except json.JSONDecodeError as error:
                raise ParityError(f"invalid ELF scanner output for {backend}") from error
            _fail(scan == {"dependencies": record["elf_dependencies"], "objects": record["dependency_objects"], "dependency_free_artifacts": record["dependency_free_artifacts"]}, f"ELF scanner output mismatch for {backend}")


def _git(repository: Path, *args: str) -> bytes:
    environment = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    result = subprocess.run(["git", "-C", str(repository), *args], check=False, capture_output=True, env=environment)
    _fail(result.returncode == 0, f"repository probe failed: {' '.join(args)}: {result.stderr.decode(errors='replace')}")
    return result.stdout


def _repository_entries(repository: Path, commit: str) -> list[dict[str, Any]]:
    entries = []
    for raw in _git(repository, "ls-tree", "-r", "-z", commit).split(b"\0"):
        if not raw:
            continue
        metadata, path_bytes = raw.split(b"\t", 1)
        mode, object_type, object_id = metadata.decode().split()
        entries.append({"mode": mode, "type": object_type, "object": object_id, "path": path_bytes.decode(), "raw": raw + b"\0"})
    return entries


def _source_tree_digest(entries: list[dict[str, Any]], gitlink_roots: dict[str, str] | None = None, prefix: str = "", visited: set[tuple[str, str]] | None = None) -> str:
    visited = set() if visited is None else visited
    payload = []
    for entry in entries:
        if not prefix and entry["path"] in GENERATED_LEDGER_PATHS:
            continue
        raw = entry["raw"]
        if entry["type"] == "commit":
            logical_path = prefix + entry["path"]
            root = (gitlink_roots or {}).get(logical_path)
            _fail(root is not None, f"missing sealed gitlink mirror for {logical_path}")
            identity = (str(Path(root).resolve()), entry["object"])
            _fail(identity not in visited, f"source mirror gitlink cycle at {logical_path}")
            nested = _source_tree_digest(_repository_entries(Path(root), entry["object"]), gitlink_roots, logical_path + "/", visited | {identity})
            raw += f"\0sealed-gitlink:{logical_path}:{nested}\n".encode()
        payload.append(raw)
    return "sha256:" + hashlib.sha256(b"".join(payload)).hexdigest()


def _verify_physical_repository(
    repository: Path,
    commit: str,
    gitlink_roots: dict[str, str],
    prefix: str = "",
    consumed_gitlinks: set[str] | None = None,
    visited: set[tuple[str, str]] | None = None,
) -> set[str]:
    consumed_gitlinks = consumed_gitlinks if consumed_gitlinks is not None else set()
    visited = visited if visited is not None else set()
    identity = (str(repository.resolve()), commit)
    _fail(identity not in visited, f"recursive gitlink cycle at {prefix or repository}")
    visited.add(identity)
    bare = _git(repository, "rev-parse", "--is-bare-repository").decode().strip() == "true"
    _git(repository, "cat-file", "-e", f"{commit}^{{commit}}")
    if not bare:
        _fail(_git(repository, "rev-parse", "HEAD").decode().strip() == commit, f"physical checkout HEAD mismatch for {prefix or repository}")
        _fail(_git(repository, "status", "--porcelain", "--ignored") == b"", f"physical checkout is not clean for {prefix or repository}")
        flagged = []
        for raw in _git(repository, "ls-files", "-v", "-z").split(b"\0"):
            if not raw:
                continue
            tag, path = raw.split(b" ", 1)
            if tag != b"H":
                flagged.append((tag.decode(errors="replace"), path.decode(errors="replace")))
        _fail(not flagged, f"skip-worktree/assume-unchanged or invalid index flags for {prefix or repository}: {flagged}")
    for entry in _repository_entries(repository, commit):
        relative_path = entry["path"]
        logical_path = prefix + relative_path
        if entry["type"] == "commit":
            nested = gitlink_roots.get(logical_path)
            _fail(nested is not None and Path(nested).is_dir(), f"materialized gitlink missing for {logical_path}")
            consumed_gitlinks.add(logical_path)
            _verify_physical_repository(Path(nested), entry["object"], gitlink_roots, f"{logical_path}/", consumed_gitlinks, visited)
            continue
        _fail(entry["type"] == "blob", f"unsupported repository object for {logical_path}")
        content = _git(repository, "show", f"{commit}:{relative_path}")
        if bare:
            continue
        path = repository / relative_path
        if entry["mode"] == "120000":
            _fail(path.is_symlink(), f"symlink mode mismatch for {logical_path}")
            _fail(os.readlink(os.fsencode(path)) == content, f"symlink target mismatch for {logical_path}")
            continue
        _fail(path.is_file() and not path.is_symlink(), f"missing or non-regular source file for {logical_path}")
        mode = stat.S_IMODE(path.lstat().st_mode)
        _fail(not mode & 0o7000, f"privilege bits on source file for {logical_path}")
        _fail(bool(mode & 0o111) == (entry["mode"] == "100755"), f"source executable-mode mismatch for {logical_path}")
        if content.startswith(b"version https://git-lfs.github.com/spec/v1"):
            oid = next((line.decode().removeprefix("oid sha256:") for line in content.splitlines() if line.startswith(b"oid sha256:")), None)
            size = next((int(line.removeprefix(b"size ")) for line in content.splitlines() if line.startswith(b"size ")), None)
            materialized = path.read_bytes()
            _fail(oid is not None and size == len(materialized), f"LFS object size mismatch for {logical_path}")
            _fail("sha256:" + hashlib.sha256(materialized).hexdigest() == f"sha256:{oid}", f"LFS object digest mismatch for {logical_path}")
        else:
            _fail(path.read_bytes() == content, f"physical source byte mismatch for {logical_path}")
    visited.remove(identity)
    return consumed_gitlinks


def _inventory_generator_digest() -> str:
    digest = hashlib.sha256()
    root = Path(__file__).parent
    paths = [Path(__file__), *sorted(root.glob("rocm_*.py"), key=lambda path: path.name)]
    for path in paths:
        digest.update(path.name.encode())
        digest.update(b"\0")
        content = path.read_bytes()
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    for name, version in (("httpx", httpx.__version__), ("requests", requests.__version__)):
        digest.update(f"{name}=={version}".encode())
        digest.update(b"\0")
    return "sha256:" + digest.hexdigest()


def _clang_public_declarations(path: str, content: bytes, clang_path: str, clang_arguments: list[str]) -> list[dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="rocm-inventory-ast-") as temporary:
        source = Path(temporary) / posixpath.basename(path)
        source.write_bytes(content)
        result = subprocess.run(
            [clang_path, "-x", "c++-header", "-std=c++17", "-fsyntax-only", "-Wno-everything", *clang_arguments, "-Xclang", "-ast-dump=json", str(source)],
            check=False,
            capture_output=True,
        )
        preprocessor = subprocess.run(
            [clang_path, "-x", "c++-header", "-std=c++17", "-Wno-everything", *clang_arguments, "-dM", "-E", str(source)],
            check=False,
            capture_output=True,
        )
        definitions = subprocess.run(
            [clang_path, "-x", "c++-header", "-std=c++17", "-Wno-everything", *clang_arguments, "-dD", "-E", str(source)],
            check=False,
            capture_output=True,
        )
    if result.returncode != 0 or preprocessor.returncode != 0 or definitions.returncode != 0:
        raise ParityError(f"Clang AST extraction failed for {path}: {result.stderr.decode(errors='replace')} {preprocessor.stderr.decode(errors='replace')} {definitions.stderr.decode(errors='replace')}")
    try:
        tree = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise ParityError(f"invalid Clang AST for {path}") from error
    declarations = []

    def normalized_macro_definition(value):
        value = re.sub(r"/\*.*?\*/|//[^\n]*", " ", value, flags=re.DOTALL)
        value = re.sub(r"^\s*#\s*define\s+", "#define ", re.sub(r"\\\r?\n", " ", value))
        return re.sub(r"\s+", " ", value).strip()

    source_macros = {}
    directive = rb"(?m)^[\t ]*(?:/\*.*?\*/[\t ]*)*(#)(?:[\t ]|/\*.*?\*/)*define(?:[\t ]|/\*.*?\*/)+([A-Za-z_]\w*)"
    for match in re.finditer(directive, content, flags=re.DOTALL):
        offset = match.start(1)
        end = match.end()
        while True:
            newline = content.find(b"\n", end)
            if newline < 0:
                end = len(content)
                break
            end = newline + 1
            preceding = content[:newline].rstrip(b"\r")
            if not preceding.endswith(b"\\"):
                end = newline + 1
                break
        definition = content[offset:end].decode(errors="replace")
        line = content.count(b"\n", 0, match.start(2)) + 1
        source_macros.setdefault(match.group(2).decode(), []).append((offset, line, normalized_macro_definition(definition), definition))

    active_macro_locations = {}
    current_file = None
    current_line = 0
    for output_line in definitions.stdout.splitlines():
        marker = re.match(rb"#\s+(\d+)\s+\"([^\"]+)\"", output_line)
        if marker is not None:
            current_file = marker.group(2)
            current_line = int(marker.group(1))
            continue
        if current_file == str(source).encode():
            macro_match = re.match(rb"#define\s+([A-Za-z_]\w*)", output_line)
            if macro_match is not None:
                active_macro_locations.setdefault(macro_match.group(1).decode(), []).append(current_line)
        current_line += 1

    for match in re.finditer(rb"(?m)^#define\s+([A-Za-z_]\w*)([^\n]*)", preprocessor.stdout):
        name = match.group(1).decode()
        declaration = match.group(0).decode()
        candidates = source_macros.get(name, [])
        if not candidates:
            continue
        normalized = normalized_macro_definition(declaration)
        active_locations = active_macro_locations.get(name, [])
        matching = [
            (offset, line, source_definition)
            for offset, line, candidate_definition, source_definition in candidates
            if candidate_definition == normalized and line in active_locations
        ]
        if not matching:
            raise ParityError(f"unable to map active macro definition for {path}:{name}")
        offset, _, source_definition = max(matching, key=lambda item: item[1])
        declarations.append({
            "name": name,
            "qualified_name": name,
            "kind": "MacroDefinition",
            "offset": offset,
            "declaration": source_definition,
            "pure_virtual": False,
            "const": False,
        })

    def location(node: dict[str, Any]) -> int | None:
        loc = node.get("loc", {})
        if "includedFrom" in loc:
            return None
        offset = loc.get("offset", node.get("range", {}).get("begin", {}).get("offset"))
        return offset if isinstance(offset, int) and 0 <= offset < len(content) else None

    def visit(node: dict[str, Any], parents: list[str], in_function: bool) -> None:
        kind = node.get("kind")
        name = node.get("name")
        nested_parents = parents
        if kind in {"NamespaceDecl", "CXXRecordDecl", "RecordDecl", "ClassTemplateDecl"} and name:
            nested_parents = [*parents, name]
        nested_function = in_function or kind in {"FunctionDecl", "CXXMethodDecl", "CXXConstructorDecl", "CXXDestructorDecl", "CXXConversionDecl", "ConstructorDecl", "DestructorDecl"}
        offset = location(node)
        public_kinds = {
            "FunctionDecl", "CXXMethodDecl", "CXXConstructorDecl", "CXXDestructorDecl", "CXXConversionDecl", "ConstructorDecl", "DestructorDecl",
            "VarDecl", "TypedefDecl", "TypeAliasDecl",
            "EnumDecl", "EnumConstantDecl", "CXXRecordDecl", "RecordDecl", "FieldDecl",
            "ClassTemplateDecl", "FunctionTemplateDecl", "TypeAliasTemplateDecl", "UsingDecl",
        }
        if not in_function and offset is not None and name and not node.get("isImplicit", False) and kind in public_kinds:
            begin = node.get("range", {}).get("begin", {}).get("offset", offset)
            end = node.get("range", {}).get("end", {}).get("offset", offset)
            declaration = content[begin:min(len(content), end + 1)].decode(errors="replace")
            declarations.append({
                "name": name,
                "qualified_name": "::".join([*parents, name]),
                "kind": kind,
                "offset": offset,
                "declaration": declaration,
                "pure_virtual": bool(node.get("isPure", False)),
                "const": bool(node.get("const", False)),
                "type": node.get("type", {}).get("qualType"),
                "value": node.get("value"),
                "complete_definition": bool(node.get("completeDefinition", False)),
            })
        for child in node.get("inner", []):
            if isinstance(child, dict):
                visit(child, nested_parents, nested_function)

    visit(tree, [], False)
    return declarations


def _clang_dynamic_loads(path: str, content: bytes, clang_path: str, clang_arguments: list[str]) -> list[tuple[int, str]]:
    language, standard = {
        ".c": ("c", "c17"),
        ".hip": ("hip", "c++17"),
        ".cu": ("cuda", "c++17"),
        ".cuh": ("cuda", "c++17"),
    }.get(posixpath.splitext(path)[1].lower(), ("c++", "c++17"))
    with tempfile.TemporaryDirectory(prefix="rocm-inventory-loads-") as temporary:
        source = Path(temporary) / posixpath.basename(path)
        source.write_bytes(content)
        result = subprocess.run(
            [clang_path, "-x", language, f"-std={standard}", "-fsyntax-only", "-Wno-everything", *clang_arguments, "-Xclang", "-ast-dump=json", str(source)],
            check=False,
            capture_output=True,
        )
    if result.returncode != 0:
        raise ParityError(f"Clang dynamic-load extraction failed for {path}: {result.stderr.decode(errors='replace')}")
    try:
        tree = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise ParityError(f"invalid Clang dynamic-load AST for {path}") from error
    loads = []

    def visit(node: dict[str, Any]) -> None:
        if node.get("kind") == "CallExpr":
            inner = node.get("inner", [])
            callee_name = ""
            if inner:
                callee = inner[0]
                callee_name = callee.get("name") or callee.get("referencedDecl", {}).get("name", "")
                if not callee_name:
                    for child in callee.get("inner", []):
                        if child.get("kind") == "DeclRefExpr":
                            callee_name = child.get("name") or child.get("referencedDecl", {}).get("name", "")
                            break
            if callee_name in {"dlopen", "dlmopen"} and len(inner) > 1:
                argument_index = 1 if callee_name == "dlmopen" and len(inner) > 2 else 0
                argument = inner[argument_index + 1]
                begin = argument.get("range", {}).get("begin", {}).get("offset")
                end_location = argument.get("range", {}).get("end", {})
                end = end_location.get("offset")
                if isinstance(begin, int) and isinstance(end, int):
                    end += max(0, (end_location.get("tokLen") or 1) - 1)
                    expression = content[begin:end + 1].decode(errors="replace").strip()
                    loads.append((begin, expression))
        for child in node.get("inner", []):
            if isinstance(child, dict):
                visit(child)

    visit(tree)
    return loads


def _python_expression(node: python_ast.AST, constants: dict[str, Any]) -> tuple[str | None, str]:
    expression = python_ast.unparse(node)
    try:
        value = python_ast.literal_eval(node)
        return value if isinstance(value, str) else None, expression
    except (ValueError, TypeError, SyntaxError):
        if isinstance(node, python_ast.Name) and node.id in constants:
            value = constants[node.id]
            return (value if isinstance(value, str) else None), expression
        if isinstance(node, python_ast.BinOp) and isinstance(node.op, python_ast.Add):
            left, _ = _python_expression(node.left, constants)
            right, _ = _python_expression(node.right, constants)
            if left is not None and right is not None:
                return left + right, expression
        return None, expression


def _shell_logical_text(text: str) -> str:
    return re.sub(r"\\\r?\n", " ", text)


_OPENCLIP_3_2_0_MODEL_CONFIGS = {
    "ViT-B-16-SigLIP": {
        "embed_dim": 768,
        "init_logit_bias": -10,
        "custom_text": True,
        "vision_cfg": {
            "image_size": 224,
            "timm_model_name": "vit_base_patch16_siglip_224",
            "timm_model_pretrained": False,
            "timm_pool": "map",
            "timm_proj": "none",
        },
        "text_cfg": {
            "context_length": 64,
            "vocab_size": 32000,
            "hf_tokenizer_name": "timm/ViT-B-16-SigLIP",
            "tokenizer_kwargs": {"clean": "canonicalize"},
            "width": 768,
            "heads": 12,
            "layers": 12,
            "no_causal_mask": True,
            "proj_bias": True,
            "pool_type": "last",
            "norm_kwargs": {"eps": 1e-6},
        },
    },
    "ViT-B-32": {
        "embed_dim": 512,
        "vision_cfg": {"image_size": 224, "layers": 12, "width": 768, "patch_size": 32},
        "text_cfg": {"context_length": 77, "vocab_size": 49408, "width": 512, "heads": 8, "layers": 12},
    },
    "ViT-H-14": {
        "embed_dim": 1024,
        "vision_cfg": {"image_size": 224, "layers": 32, "width": 1280, "head_width": 80, "patch_size": 14},
        "text_cfg": {"context_length": 77, "vocab_size": 49408, "width": 1024, "heads": 16, "layers": 24},
    },
    "roberta-ViT-B-32": {
        "embed_dim": 512,
        "quick_gelu": True,
        "vision_cfg": {"image_size": 224, "layers": 12, "width": 768, "patch_size": 32},
        "text_cfg": {
            "hf_model_name": "roberta-base",
            "hf_tokenizer_name": "roberta-base",
            "hf_pooler_type": "mean_pooler",
        },
    },
    "xlm-roberta-base-ViT-B-32": {
        "embed_dim": 512,
        "vision_cfg": {"image_size": 224, "layers": 12, "width": 768, "patch_size": 32},
        "text_cfg": {
            "hf_model_name": "xlm-roberta-base",
            "hf_tokenizer_name": "xlm-roberta-base",
            "hf_pooler_type": "mean_pooler",
        },
    },
}


def _valid_openclip_model_config(document):
    return (
        isinstance(document, dict)
        and isinstance(document.get("text_cfg"), dict)
        and isinstance(document.get("vision_cfg"), dict)
        and isinstance(document.get("embed_dim"), int)
        and not isinstance(document.get("embed_dim"), bool)
        and document["embed_dim"] > 0
    )


def _python_dynamic_inventory(path: str, text: str, resolved_urls: dict[str, str] | None = None, resolved_revisions: dict[str, str] | None = None, openclip_config_reader: Any = None, openclip_directory_reader: Any = None) -> tuple[list[tuple[int, str]], list[dict[str, Any]]]:
    try:
        tree = python_ast.parse(text, filename=path)
    except SyntaxError as error:
        raise ParityError(f"invalid Python source for {path}: {error}") from error
    class_definitions = {}
    queue_module_names = {"queue"}
    queue_class_names = {"Queue"}
    for candidate in python_ast.walk(tree):
        if isinstance(candidate, python_ast.ClassDef):
            class_definitions.setdefault(candidate.name, []).append(candidate)
        elif isinstance(candidate, python_ast.Import):
            for alias in candidate.names:
                if alias.name == "queue":
                    queue_module_names.add(alias.asname or "queue")
        elif isinstance(candidate, python_ast.ImportFrom) and candidate.module == "queue":
            for alias in candidate.names:
                if alias.name == "Queue":
                    queue_class_names.add(alias.asname or "Queue")

    openclip_registration_paths = []
    has_openclip_registration = False
    for candidate in python_ast.walk(tree):
        if not (
            isinstance(candidate, python_ast.Call) and isinstance(candidate.func, python_ast.Attribute)
            and candidate.func.attr == "add_model_config" and candidate.args
        ):
            continue
        has_openclip_registration = True
        try:
            registration = python_ast.literal_eval(candidate.args[0])
        except (ValueError, TypeError, SyntaxError):
            continue
        if isinstance(registration, str) and registration:
            openclip_registration_paths.append(registration)

    openclip_model_configs = {}
    openclip_model_config_locations = {}

    def read_openclip_model_config(location, require_wrapper=False):
        try:
            content = openclip_config_reader(location) if openclip_config_reader is not None else Path(location).read_bytes()
            document = json.loads(content)
        except (OSError, TypeError, UnicodeError, json.JSONDecodeError, subprocess.CalledProcessError):
            return None
        if require_wrapper:
            if not isinstance(document, dict) or "model_cfg" not in document:
                return None
            document = document["model_cfg"]
        return document if _valid_openclip_model_config(document) else None

    def registered_openclip_config(model_name):
        if model_name in openclip_model_configs:
            return openclip_model_configs[model_name]
        config = None
        if has_openclip_registration:
            locations = []
            for registration in openclip_registration_paths:
                location = registration if posixpath.isabs(registration) else posixpath.join(posixpath.dirname(path), registration)
                location = posixpath.normpath(location)
                if location.endswith(".json"):
                    if posixpath.basename(location) == model_name + ".json":
                        locations.append(location)
                else:
                    locations.append(posixpath.join(location, model_name + ".json"))
            if not openclip_registration_paths or any(
                not posixpath.isabs(registration) for registration in openclip_registration_paths
            ):
                locations.extend(
                    posixpath.join(posixpath.dirname(path), directory, model_name + ".json")
                    for directory in ("configs", "optimizer/configs")
                )
            for location in dict.fromkeys(locations):
                config = read_openclip_model_config(location)
                if config is not None:
                    openclip_model_config_locations[model_name] = location
                    break
        if config is None and model_name in _OPENCLIP_3_2_0_MODEL_CONFIGS:
            config = _OPENCLIP_3_2_0_MODEL_CONFIGS[model_name]
            openclip_model_config_locations[model_name] = f"open_clip@3.2.0/src/open_clip/model_configs/{model_name}.json"
        openclip_model_configs[model_name] = config
        return config

    def openclip_config_for_repository(repository):
        if not repository.startswith("local-dir:"):
            return registered_openclip_config(repository)
        if repository in openclip_model_configs:
            return openclip_model_configs[repository]
        directory = repository.removeprefix("local-dir:")
        location = directory if posixpath.isabs(directory) else posixpath.join(posixpath.dirname(path), directory)
        config_location = posixpath.join(posixpath.normpath(location), "open_clip_config.json")
        config = read_openclip_model_config(config_location, require_wrapper=True)
        if config is not None:
            openclip_model_config_locations[repository] = config_location
        openclip_model_configs[repository] = config
        return config

    def openclip_checkpoint_in_dir(repository):
        directory = repository.removeprefix("local-dir:")
        location = directory if posixpath.isabs(directory) else posixpath.join(posixpath.dirname(path), directory)
        location = posixpath.normpath(location)
        if openclip_directory_reader is not None:
            entries = openclip_directory_reader(location)
        else:
            root = Path(location)
            if not root.is_dir():
                return None
            entries = []
            for child in root.iterdir():
                if child.is_symlink():
                    entries.append({"name": child.name, "type": "symlink"})
                elif child.is_file():
                    entries.append({
                        "name": child.name, "type": "file",
                        "digest": "sha256:" + hashlib.sha256(child.read_bytes()).hexdigest(),
                    })
                else:
                    entries.append({"name": child.name, "type": "other"})
        if entries is None:
            return None
        checkpoints = []
        for entry in entries:
            if Path(entry.get("name", "")).suffix not in {".safetensors", ".bin", ".pth"}:
                continue
            if entry.get("type") != "file" or not entry.get("digest"):
                return None
            checkpoints.append(entry)
        checkpoints.sort(key=lambda entry: entry["name"])
        checkpoints.sort(key=lambda entry: Path(entry["name"]).suffix == ".safetensors", reverse=True)
        preferred_order = [
            "open_clip_model.safetensors", "open_clip_pytorch_model.safetensors",
            "open_clip_pytorch_model.bin", "open_clip_pytorch_model.pth",
            "model.safetensors", "pytorch_model.bin", "pytorch_model.pth", "model.pth",
        ]
        preferred = [entry for entry in checkpoints if entry["name"] in preferred_order]
        if preferred:
            preferred.sort(key=lambda entry: preferred_order.index(entry["name"]))
            return preferred[0]
        return checkpoints[0] if checkpoints else False

    class_attribute_values = {}
    for class_name, definitions in class_definitions.items():
        for definition in definitions:
            for statement in definition.body:
                if not isinstance(statement, (python_ast.Assign, python_ast.AnnAssign)) or statement.value is None:
                    continue
                targets = statement.targets if isinstance(statement, python_ast.Assign) else [statement.target]
                try:
                    value = python_ast.literal_eval(statement.value)
                except (ValueError, TypeError, SyntaxError):
                    continue
                if not isinstance(value, str):
                    continue
                for target in targets:
                    if isinstance(target, python_ast.Name):
                        class_attribute_values.setdefault(target.id, set()).add((class_name, value))

    def queue_type_syntax(node):
        if isinstance(node, python_ast.Name):
            return node.id in queue_class_names
        return (
            isinstance(node, python_ast.Attribute) and node.attr == "Queue"
            and isinstance(node.value, python_ast.Name) and node.value.id in queue_module_names
        )

    non_http_instance_attributes = {}
    possibly_http_instance_attributes = {}
    for definitions in class_definitions.values():
        for definition in definitions:
            attributes = set()
            http_attributes = set()
            for candidate in python_ast.walk(definition):
                if isinstance(candidate, python_ast.AnnAssign) and isinstance(candidate.target, python_ast.Attribute) and candidate.value is None and queue_type_syntax(candidate.annotation):
                    attributes.add(candidate.target.attr)
                if not isinstance(candidate, (python_ast.Assign, python_ast.AnnAssign)) or candidate.value is None:
                    continue
                targets = candidate.targets if isinstance(candidate, python_ast.Assign) else [candidate.target]
                attribute_names = {target.attr for target in targets if isinstance(target, python_ast.Attribute)}
                if isinstance(candidate.value, python_ast.Call) and queue_type_syntax(candidate.value.func):
                    attributes.update(attribute_names)
                    continue
                if isinstance(candidate.value, (python_ast.Constant, python_ast.Dict, python_ast.List, python_ast.Tuple, python_ast.Set)):
                    attributes.update(attribute_names)
                else:
                    http_attributes.update(attribute_names)
            non_http_instance_attributes[definition] = attributes
            possibly_http_instance_attributes[definition] = http_attributes
    load_results = {}
    download_results = {}
    deferred = {}
    pending = {}
    local_calls = {}
    analysis_inputs_changed = False
    scope_order = []
    rebind_generations = {}
    rebind_sites = {}

    class LexicalScope:
        def __init__(self, kind, parent=None):
            self.kind = kind
            self.parent = parent
            self.order = len(scope_order)
            scope_order.append(self)
            self.module = self if parent is None else parent.module
            self.values = {}
            self.deferred_values = {}
            self.version = 0
            self.local_names = set()
            self.global_names = set()
            self.nonlocal_names = set()
            self.parameter_defaults = {}
            self.parameter_values = {}
            self.return_values = missing_location

        def ancestors(self):
            scope = self.parent
            while scope is not None:
                yield scope
                scope = scope.parent

    class ReachingValues:
        def __init__(self, values):
            self.values = frozenset(values)

        def __eq__(self, other):
            return isinstance(other, ReachingValues) and self.values == other.values

        def __hash__(self):
            return hash(self.values)

        def __repr__(self):
            return f"ReachingValues({sorted(self.values, key=repr)!r})"

    class LiteralValue:
        def __init__(self, value):
            self.value = value

        def __eq__(self, other):
            return isinstance(other, LiteralValue) and self.value == other.value

        def __hash__(self):
            return hash(self.value)

        def __repr__(self):
            return f"LiteralValue({self.value!r})"

    class ParamsInput:
        def __init__(self, kind, pairs):
            self.kind = kind
            self.pairs = pairs

        def __eq__(self, other):
            return isinstance(other, ParamsInput) and self.kind == other.kind and self.pairs == other.pairs

        def __hash__(self):
            return hash((self.kind, repr(self.pairs)))

        def __repr__(self):
            return f"ParamsInput({self.kind!r}, {self.pairs!r})"

    class ClientValue(tuple):
        def __new__(cls, constructor, params=None):
            value = super().__new__(cls, ("http-alias", constructor, ""))
            value.params = params
            return value

        def __eq__(self, other):
            return isinstance(other, ClientValue) and tuple(self) == tuple(other) and self.params == other.params

        def __hash__(self):
            return hash((tuple(self), self.params))

        def __repr__(self):
            return f"ClientValue({tuple(self)!r}, params={self.params!r})"

    class BoundMethodValue(tuple):
        def __new__(cls, kind, module, attribute, defaults, receiver_locations=()):
            value = super().__new__(cls, (kind, module, attribute))
            value.defaults = defaults
            value.receiver_locations = frozenset(receiver_locations)
            return value

        def __eq__(self, other):
            return isinstance(other, BoundMethodValue) and tuple(self) == tuple(other) and self.defaults == other.defaults and self.receiver_locations == other.receiver_locations

        def __hash__(self):
            return hash((tuple(self), repr(self.defaults), self.receiver_locations))

        def __repr__(self):
            return f"BoundMethodValue({tuple(self)!r}, defaults={self.defaults!r})"

    class RequestURL(str):
        def __new__(cls, url, base_url, params=None, prepared=False):
            value = super().__new__(cls, url)
            value.base_url = base_url
            value.params = params
            value.prepared = prepared
            return value

    class MappingValue:
        def __init__(self, entries, open=False, open_keys=()):
            self.entries = tuple(sorted(entries, key=lambda entry: (repr(entry[0]), repr(entry[1]), entry[2])))
            self.ordered_entries = tuple(entries)
            self.open = open
            self.open_keys = frozenset(open_keys)

        def __eq__(self, other):
            return isinstance(other, MappingValue) and self.entries == other.entries and self.ordered_entries == other.ordered_entries and self.open == other.open and self.open_keys == other.open_keys

        def __hash__(self):
            return hash((self.entries, self.ordered_entries, self.open, self.open_keys))

        def __repr__(self):
            return f"MappingValue({self.entries!r}, open={self.open!r}, open_keys={sorted(self.open_keys, key=repr)!r})"

    class SequenceValue:
        def __init__(self, elements, open=False, ordered=True):
            self.elements = tuple(elements)
            self.open = open
            self.ordered = ordered

        def __eq__(self, other):
            return isinstance(other, SequenceValue) and self.elements == other.elements and self.open == other.open and self.ordered == other.ordered

        def __hash__(self):
            return hash((self.elements, self.open, self.ordered))

        def __repr__(self):
            return f"SequenceValue({self.elements!r}, open={self.open!r}, ordered={self.ordered!r})"

    class ReferenceValue:
        def __init__(self, locations, fallback):
            self.locations = frozenset(locations)
            self.fallback = fallback
            self.generations = {location: rebind_generations.get(location, 0) for location in self.locations}

        def __eq__(self, other):
            return isinstance(other, ReferenceValue) and self.locations == other.locations and self.fallback == other.fallback and self.generations == other.generations

        def __hash__(self):
            return hash((self.locations, self.fallback, tuple(sorted(self.generations.items(), key=repr))))

        def __repr__(self):
            return f"ReferenceValue({self.locations!r}, fallback={self.fallback!r})"

    class EvaluatedExpression(python_ast.expr):
        _fields = ()

        def __init__(self, value, expression, origin=None):
            self.value = value
            self.expression = expression
            self.origin = origin

    class PartialValue:
        def __init__(self, function, function_expression, function_origin, arguments, keywords, open_expression=None):
            self.function = function
            self.function_expression = function_expression
            self.function_origin = function_origin
            self.arguments = tuple(arguments)
            self.keywords = tuple(keywords)
            self.open_expression = open_expression

        def identity(self):
            return (
                self.function, self.function_expression, self.function_origin,
                self.arguments, self.keywords, self.open_expression,
            )

        def __eq__(self, other):
            return isinstance(other, PartialValue) and self.identity() == other.identity()

        def __hash__(self):
            return hash(self.identity())

        def __repr__(self):
            arguments = [(value, expression) for value, expression, _ in self.arguments]
            keywords = [(name, value, expression) for name, value, expression, _ in self.keywords]
            return f"PartialValue({self.function_expression!r}, arguments={arguments!r}, keywords={keywords!r})"

    def expression_text(node):
        return node.expression if isinstance(node, EvaluatedExpression) else python_ast.unparse(node)

    def reaching_values(*values):
        possibilities = set()
        for value in values:
            if isinstance(value, ReachingValues):
                possibilities.update(value.values)
            else:
                possibilities.add(value)
        if len(possibilities) == 1:
            return next(iter(possibilities))
        return ReachingValues(possibilities)

    non_http_value = ("non-http", "", "")
    fallback_http_namespace = "<fallback>"
    url_first_http_namespace = "<url-first-fallback>"
    factory_http_namespace = "<factory-fallback>"
    unknown_star_binding = object()
    widened_alias = object()
    postponed_annotations = any(
        isinstance(statement, python_ast.ImportFrom) and statement.module == "__future__"
        and any(alias.name == "annotations" for alias in statement.names)
        for statement in tree.body
    )

    def value_possibilities(value):
        return set(value.values) if isinstance(value, ReachingValues) else {value}

    def http_request_markers(value):
        candidates = value if isinstance(value, (set, frozenset)) else value_possibilities(value)
        return {
            candidate for candidate in candidates
            if isinstance(candidate, tuple) and len(candidate) == 3 and candidate[0] == "http-request"
        }

    def partial_value_markers(value):
        candidates = value if isinstance(value, (set, frozenset)) else value_possibilities(value)
        return {candidate for candidate in candidates if isinstance(candidate, PartialValue)}

    def python_value_marker(value, kind):
        return isinstance(value, tuple) and len(value) == 3 and value[0] == kind

    def has_python_marker(value):
        return any(
            python_value_marker(candidate, "python-class") or python_value_marker(candidate, "python-instance")
            or python_value_marker(candidate, "python-callable")
            for candidate in value_possibilities(value)
        )

    def has_non_http_marker(value):
        candidates = value_possibilities(value)
        return any(candidate == non_http_value for candidate in candidates)

    def has_structured_marker(value):
        return any(isinstance(candidate, (MappingValue, SequenceValue)) for candidate in value_possibilities(value))

    def known_non_http_value(value):
        return isinstance(value, (str, LiteralValue, MappingValue, SequenceValue)) or value == non_http_value

    def known_http_url(value):
        if not isinstance(value, str):
            return False
        parsed = urlsplit(value)
        return parsed.scheme in {"http", "https"} and bool(parsed.netloc)

    def function_annotations(node):
        arguments = node.args
        parameters = [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs, arguments.vararg, arguments.kwarg]
        return [
            annotation for annotation in [*(parameter.annotation for parameter in parameters if parameter is not None), node.returns]
            if annotation is not None
        ]

    def scope_bindings(body):
        bindings = set()
        globals_ = set()
        nonlocals = set()

        class BindingVisitor(python_ast.NodeVisitor):
            def visit_Name(self, node):
                if isinstance(node.ctx, (python_ast.Store, python_ast.Del)):
                    bindings.add(node.id)

            def visit_Global(self, node):
                globals_.update(node.names)

            def visit_Nonlocal(self, node):
                nonlocals.update(node.names)

            def visit_NamedExpr(self, node):
                bindings.add(node.target.id)
                self.visit(node.value)

            def visit_ExceptHandler(self, node):
                if node.name:
                    bindings.add(node.name)
                self.generic_visit(node)

            def visit_MatchAs(self, node):
                if node.name:
                    bindings.add(node.name)
                self.generic_visit(node)

            def visit_MatchStar(self, node):
                if node.name:
                    bindings.add(node.name)
                self.generic_visit(node)

            def visit_MatchMapping(self, node):
                if node.rest:
                    bindings.add(node.rest)
                self.generic_visit(node)

            def visit_Import(self, node):
                for alias in node.names:
                    bindings.add(alias.asname or alias.name.split(".", 1)[0])

            def visit_ImportFrom(self, node):
                for alias in node.names:
                    if alias.name != "*":
                        bindings.add(alias.asname or alias.name)

            def visit_FunctionDef(self, node):
                bindings.add(node.name)
                for expression in [*node.decorator_list, *node.args.defaults, *node.args.kw_defaults, *function_annotations(node)]:
                    if expression is not None:
                        self.visit(expression)

            visit_AsyncFunctionDef = visit_FunctionDef

            def visit_ClassDef(self, node):
                bindings.add(node.name)
                for expression in [*node.decorator_list, *node.bases, *(keyword.value for keyword in node.keywords)]:
                    self.visit(expression)

            def visit_Lambda(self, node):
                for expression in [*node.args.defaults, *node.args.kw_defaults]:
                    if expression is not None:
                        self.visit(expression)

            def visit_comprehension(self, node):
                for generator in node.generators:
                    self.visit(generator.iter)
                    for condition in generator.ifs:
                        self.visit(condition)
                if isinstance(node, python_ast.DictComp):
                    self.visit(node.key)
                    self.visit(node.value)
                else:
                    self.visit(node.elt)

            visit_ListComp = visit_comprehension
            visit_SetComp = visit_comprehension
            visit_DictComp = visit_comprehension
            visit_GeneratorExp = visit_comprehension

        for statement in body if isinstance(body, list) else [body]:
            BindingVisitor().visit(statement)
        return bindings, globals_, nonlocals

    def configure_scope(scope, body, arguments=None):
        bindings, globals_, nonlocals = scope_bindings(body)
        if arguments is not None:
            bindings.update(parameter.arg for parameter in [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs, arguments.vararg, arguments.kwarg] if parameter is not None)
        scope.local_names = bindings - globals_ - nonlocals
        scope.global_names = globals_
        scope.nonlocal_names = nonlocals

    def function_parent(scope):
        while scope is not None and scope.kind == "class":
            scope = scope.parent
        return scope

    def nonlocal_scope(scope, name):
        parent = scope.parent
        while parent is not None:
            if parent.kind == "function":
                if name in parent.local_names:
                    return parent
                if name in parent.nonlocal_names:
                    return nonlocal_scope(parent, name)
            parent = parent.parent
        return scope.module

    def assignment_scope(scope, name, named_expression=False):
        if named_expression:
            while scope.kind == "comprehension":
                scope = scope.parent
        if name in scope.global_names:
            return scope.module, True
        if name in scope.nonlocal_names:
            return nonlocal_scope(scope, name), True
        return scope, False

    class ScopeState:
        def __init__(self, scope, parent=None, record_deferred=False):
            self.scope = scope
            self.owner = scope if parent is None else parent.owner
            self.record_deferred = record_deferred if parent is None else parent.record_deferred
            values = {name: None for name in scope.local_names} if scope.kind == "function" else {}
            values.update(scope.parameter_values)
            self.values = {scope: values}
            for ancestor in scope.ancestors():
                if parent is not None and ancestor in parent.values:
                    self.values[ancestor] = dict(parent.values[ancestor])
                else:
                    self.values[ancestor] = dict(ancestor.values)

        def fork(self):
            scope = object.__new__(ScopeState)
            scope.scope = self.scope
            scope.owner = self.owner
            scope.record_deferred = self.record_deferred
            scope.values = {parent: dict(values) for parent, values in self.values.items()}
            return scope

        def read_value(self, scope, name, values, default):
            present = name in values or scope.kind == "function" and name in scope.local_names
            if not present and name not in scope.deferred_values:
                return default
            value = values.get(name) if present else None
            if name in scope.deferred_values:
                return reaching_values(value, scope.deferred_values[name]) if present else scope.deferred_values[name]
            return value

        def get(self, name, default=None):
            scope = self.scope
            while scope is not None:
                if name in scope.global_names:
                    return self.read_value(scope.module, name, self.values.get(scope.module, {}), default)
                if name in scope.nonlocal_names:
                    parent = nonlocal_scope(scope, name)
                    return self.read_value(parent, name, self.values.get(parent, {}), default)
                values = self.values.get(scope, {})
                if name in values or name in scope.deferred_values or scope.kind == "function" and name in scope.local_names:
                    return self.read_value(scope, name, values, default)
                scope = scope.parent
            return default

        def __contains__(self, name):
            marker = object()
            return self.get(name, marker) is not marker

        def __getitem__(self, name):
            marker = object()
            value = self.get(name, marker)
            if value is marker:
                raise KeyError(name)
            return value

        def __setitem__(self, name, value):
            self.set(name, value)

        def __iter__(self):
            return (name for name in self.values[self.scope] if isinstance(name, str))

        def set(self, name, value, named_expression=False):
            scope, declared = assignment_scope(self.scope, name, named_expression)
            if scope not in self.values:
                self.values[scope] = dict(scope.values)
            self.values[scope][name] = value
            if self.record_deferred and declared and scope != self.owner:
                if name in scope.deferred_values:
                    scope.deferred_values[name] = reaching_values(scope.deferred_values[name], value)
                else:
                    scope.deferred_values[name] = value

        def adopt_shared(self, other):
            for scope, values in other.values.items():
                if scope != other.scope and scope in self.values:
                    self.values[scope] = dict(values)

        def commit(self):
            for scope, values in self.values.items():
                merged = dict(scope.values)
                for name, value in values.items():
                    merged[name] = reaching_values(merged[name], value) if name in merged else value
                widen_fixed_point_values({scope: scope.values}, {scope: merged})
                if scope.values != merged:
                    scope.values = merged
                    scope.version += 1

    def copy_scope(constants):
        return constants.fork()

    missing_location = object()

    def abstract_location(scope, name, path=()):
        return scope, name, path

    def mark_rebind(location, site=None, value=missing_location, constants=None):
        previous_site = rebind_sites.get(location, missing_location)
        if site is not None and previous_site is site and constants is not None:
            scope = location[0]
            key = location_value_key(location)
            previous_value = constants.values.get(scope, {}).get(key, scope.values.get(key, missing_location))
            if previous_value == value:
                return
        rebind_generations[location] = rebind_generations.get(location, 0) + 1
        if site is not None:
            rebind_sites[location] = site

    def is_abstract_location(value):
        return isinstance(value, tuple) and len(value) == 3 and isinstance(value[0], LexicalScope) and isinstance(value[2], tuple)

    def location_value_key(location):
        return "abstract-location", location

    def alias_value_key(location):
        return "abstract-alias", location

    def state_name_location(constants, name):
        scope = constants.scope
        while scope is not None:
            if name in scope.global_names:
                return abstract_location(scope.module, name)
            if name in scope.nonlocal_names:
                parent = nonlocal_scope(scope, name)
                return abstract_location(parent, name)
            values = constants.values.get(scope, {})
            if name in values or name in scope.deferred_values or scope.kind == "function" and name in scope.local_names:
                return abstract_location(scope, name)
            scope = scope.parent
        return abstract_location(constants.scope.module, name)

    def stored_location_value(location, constants):
        scope, name, path = location
        return constants.values.get(scope, {}).get(location_value_key(location), missing_location)

    def read_location_values(locations, constants):
        values = []
        found = False
        for location in locations:
            value = stored_location_value(location, constants)
            if value is missing_location:
                values.append(None)
            else:
                values.append(value)
                found = True
        return found, reaching_values(*values) if values else None

    def live_value(value, constants):
        if isinstance(value, ReferenceValue):
            values = []
            for location in value.locations:
                if rebind_generations.get(location, 0) != value.generations[location]:
                    values.append(value.fallback)
                    continue
                found, stored = read_location_values({location}, constants)
                values.append(stored if found else value.fallback)
            return reaching_values(*values)
        if isinstance(value, ReachingValues):
            return reaching_values(*(live_value(candidate, constants) for candidate in value.values))
        return value

    def copy_location_subtree(source, target, constants):
        source_scope, source_name, source_path = source
        for key, value in list(constants.values.get(source_scope, {}).items()):
            if not isinstance(key, tuple) or len(key) != 2 or key[0] != "abstract-location":
                continue
            location = key[1]
            scope, name, path = location
            if scope is not source_scope or name != source_name or path[:len(source_path)] != source_path:
                continue
            target_location = abstract_location(
                target[0], target[1], (*target[2], *path[len(source_path):]),
            )
            store_location(target_location, value, constants)

    def snapshot_aliases_for_rebind(location, constants):
        aliases = []
        for values in constants.values.values():
            for key, marker in values.items():
                if not isinstance(key, tuple) or len(key) != 2 or key[0] != "abstract-alias":
                    continue
                alias_root = key[1]
                locations = {candidate for candidate in value_possibilities(marker) if is_abstract_location(candidate)}
                if alias_root != location and location in locations:
                    aliases.append((alias_root, locations))
        if not aliases:
            return
        direct = [item for item in aliases if item[1] == {location}]
        canonical = min(direct or aliases, key=lambda item: (item[0][0].order, repr(item[0][1]), repr(item[0][2])))[0]
        for alias_root, _ in aliases:
            copy_location_subtree(location, alias_root, constants)
        for alias_root, locations in aliases:
            remaining = locations - {location}
            if alias_root == canonical:
                marker = reaching_values(*remaining) if remaining else None
            else:
                marker = reaching_values(canonical, *remaining)
            constants.values[alias_root[0]][alias_value_key(alias_root)] = marker

    def nested_location_value(value, path):
        for operation, key in path:
            candidates = []
            for candidate in value_possibilities(value):
                if operation == "attribute":
                    candidates.append(non_http_value if candidate == non_http_value else None)
                elif isinstance(candidate, MappingValue):
                    matches = [entry_value for entry_key, entry_value, _ in candidate.entries if entry_key == key]
                    candidates.extend(matches or ([] if candidate.open else [non_http_value]))
                    if candidate.open or key in candidate.open_keys:
                        candidates.append(None)
                elif isinstance(candidate, SequenceValue) and isinstance(key, int):
                    if candidate.ordered:
                        try:
                            candidates.append(candidate.elements[key])
                        except IndexError:
                            candidates.append(non_http_value)
                    else:
                        candidates.extend(candidate.elements)
                    if candidate.open:
                        candidates.append(None)
                elif candidate == non_http_value:
                    candidates.append(non_http_value)
                else:
                    candidates.append(None)
            value = reaching_values(*candidates) if candidates else non_http_value
        return value

    def invalidate_location_descendants(location, value, constants):
        scope, name, path = location
        for key in list(constants.values.get(scope, {})):
            if not isinstance(key, tuple) or len(key) != 2 or key[0] != "abstract-location":
                continue
            candidate = key[1]
            candidate_scope, candidate_name, candidate_path = candidate
            if candidate == location or candidate_scope is not scope or candidate_name != name or candidate_path[:len(path)] != path:
                continue
            store_location(candidate, nested_location_value(value, candidate_path[len(path):]), constants)

    def alias_locations(root, constants):
        scope, name, path = root
        marker = constants.values.get(scope, {}).get(alias_value_key(root), missing_location)
        if marker is missing_location or marker is None:
            return {root}, False
        possibilities = value_possibilities(marker)
        if any(candidate is widened_alias for candidate in possibilities):
            return {root}, False
        locations = {candidate for candidate in possibilities if is_abstract_location(candidate)}
        if locations and any(candidate is None for candidate in possibilities):
            locations.add(root)
        return (locations or {root}), bool(locations)

    def location_for(node, constants):
        if isinstance(node, python_ast.Name):
            root = state_name_location(constants, node.id)
            locations, aliased = alias_locations(root, constants)
            return locations if aliased else {root}
        if isinstance(node, python_ast.Attribute):
            return {
                abstract_location(scope, name, (*path, ("attribute", node.attr)))
                for scope, name, path in location_for(node.value, constants)
            }
        if isinstance(node, python_ast.Subscript):
            key = static_key(node.slice, constants)
            if key is unknown_key:
                return set()
            try:
                hash(key)
            except TypeError:
                return set()
            return {
                abstract_location(scope, name, (*path, ("subscript", key)))
                for scope, name, path in location_for(node.value, constants)
            }
        return set()

    def store_location(location, value, constants):
        scope, name, path = location
        if scope not in constants.values:
            constants.values[scope] = dict(scope.values)
        constants.values[scope][location_value_key(location)] = value

    def update_container_location(location, value, target, constants):
        scope, name, path = location
        if not path:
            return
        parent = abstract_location(scope, name, path[:-1])
        operation, key = path[-1]
        if operation == "attribute":
            return
        found, current = read_location_values({parent}, constants)
        if not found:
            current = None
            if isinstance(target, python_ast.Subscript) and isinstance(target.value, python_ast.Attribute) and target.value.attr == "params":
                if any(isinstance(candidate, ClientValue) and candidate[1] in {"requests.Session", "requests.sessions.Session"} for candidate in possible_expression_values(target.value.value, constants)):
                    current = MappingValue([])
        updated = []
        for candidate in value_possibilities(current):
            if operation == "subscript" and isinstance(candidate, SequenceValue) and isinstance(key, int) and not candidate.open:
                index = key if key >= 0 else len(candidate.elements) + key
                if 0 <= index < len(candidate.elements):
                    elements = list(candidate.elements)
                    elements[index] = value
                    updated.append(SequenceValue(elements, candidate.open, candidate.ordered))
                else:
                    updated.append(None)
            elif operation == "subscript" and isinstance(candidate, MappingValue):
                entries = list(candidate.ordered_entries)
                index = next((index for index, (entry_key, _, _) in enumerate(entries) if entry_key == key), None)
                if index is None:
                    entries.append((key, value, python_ast.unparse(target)))
                else:
                    entries[index] = (key, value, python_ast.unparse(target))
                updated.append(MappingValue(entries, candidate.open, candidate.open_keys))
            else:
                updated.append(None)
        updated_value = reaching_values(*updated)
        store_location(parent, updated_value, constants)
        update_container_location(parent, updated_value, target, constants)

    def update_request_url(location, value, target, constants):
        if not isinstance(target, python_ast.Attribute) or target.attr not in {"url", "full_url", "params"}:
            return
        scope, name, path = location
        parent = abstract_location(scope, name, path[:-1])
        parents = {parent}
        for values in constants.values.values():
            for key, marker in values.items():
                if not isinstance(key, tuple) or len(key) != 2 or key[0] != "abstract-alias":
                    continue
                alias_root = key[1]
                locations = {candidate for candidate in value_possibilities(marker) if is_abstract_location(candidate)}
                if parent in locations or alias_root == parent:
                    parents.add(alias_root)
                    parents.update(locations)
        for parent in parents:
            found, current = read_location_values({parent}, constants)
            if not found:
                continue
            updated = []
            for candidate in value_possibilities(current):
                if not python_value_marker(candidate, "http-request"):
                    updated.append(candidate)
                    continue
                constructor = candidate[1]
                compatible = (
                    target.attr == "full_url" and constructor == "urllib.request.Request"
                    or target.attr in {"url", "params"} and constructor in {"requests.Request", "httpx.Request"}
                )
                if not compatible:
                    updated.append(candidate)
                    continue
                style = "requests" if constructor == "requests.Request" else "httpx"
                current_url = candidate[2]
                prepared = isinstance(current_url, RequestURL) and current_url.prepared
                if target.attr == "params":
                    if prepared:
                        updated.append(("http-request", constructor, current_url))
                        continue
                    base = current_url.base_url if isinstance(current_url, RequestURL) else current_url
                    for params in params_alternatives(value):
                        resolved = urls_with_params([(base, "")], True, [params], [style])[0][0] if isinstance(base, str) else None
                        updated.append((
                            "http-request", constructor,
                            RequestURL(resolved, base, (True, (params,)), prepared) if isinstance(resolved, str) else resolved,
                        ))
                    continue
                existing_params = current_url.params if isinstance(current_url, RequestURL) else None
                for url in value_possibilities(value):
                    if not isinstance(url, str):
                        updated.append(("http-request", constructor, None))
                        continue
                    if existing_params and not prepared:
                        present, alternatives = existing_params
                        resolved_arguments = urls_with_params([(url, "")], present, list(alternatives), [style])
                        for resolved, _ in resolved_arguments:
                            updated.append(("http-request", constructor, RequestURL(resolved, url, existing_params, prepared) if isinstance(resolved, str) else resolved))
                    else:
                        normalized = normalize_http_url(url, style) if known_http_url(url) else url
                        updated.append(("http-request", constructor, RequestURL(normalized, normalized, prepared=prepared)))
            store_location(parent, reaching_values(*updated), constants)

    def assign_location(target, value, constants):
        locations = location_for(target, constants)
        if locations:
            for location in locations:
                snapshot_aliases_for_rebind(location, constants)
                if isinstance(target, python_ast.Attribute):
                    mark_rebind(location, target, value, constants)
                invalidate_location_descendants(location, value, constants)
                store_location(location, value, constants)
                update_request_url(location, value, target, constants)
                if isinstance(target, python_ast.Subscript):
                    update_container_location(location, value, target, constants)
            return
        if not isinstance(target, python_ast.Subscript):
            return
        bases = location_for(target.value, constants)
        for base in bases:
            scope, name, path = base
            found, current = read_location_values({base}, constants)
            store_location(base, reaching_values(current, None) if found else None, constants)
            for candidate_scope, values in constants.values.items():
                for key in list(values):
                    if not isinstance(key, tuple) or len(key) != 2 or key[0] != "abstract-location":
                        continue
                    location = key[1]
                    candidate_scope_name, candidate_name, candidate_path = location
                    if location != base and candidate_scope_name is scope and candidate_name == name and candidate_path[:len(path)] == path:
                        previous = stored_location_value(location, constants)
                        store_location(location, reaching_values(previous, value) if previous is not missing_location else value, constants)

    def name_value(node, constants):
        root = state_name_location(constants, node.id)
        found, value = read_location_values({root}, constants)
        if found:
            deferred = root[0].deferred_values.get(root[1], missing_location)
            return reaching_values(value, deferred) if deferred is not missing_location else value
        return constants.get(node.id)

    def merge(scopes, constants):
        for parent in constants.values:
            keys = set().union(*(scope.values.get(parent, {}).keys() for scope in scopes)) if scopes else set()
            values = constants.values[parent]
            for key in keys:
                candidates = [scope.values.get(parent, {}).get(key) for scope in scopes]
                values[key] = reaching_values(*candidates)

    def dependency_versions(scope):
        return {parent: parent.version for parent in (scope, *scope.ancestors())}

    def function_parameters(node):
        return [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]

    def tracked_value(node, constants):
        value = http_value(node, constants)
        if isinstance(value, (MappingValue, SequenceValue)):
            locations = location_for(node, constants)
            if locations:
                return ReferenceValue(locations, value)
        return value

    def function_default_values(node, constants):
        parameters = function_parameters(node)
        positional = [*node.args.posonlyargs, *node.args.args]
        defaults = {}
        for parameter, default in zip(positional[len(positional) - len(node.args.defaults):], node.args.defaults):
            defaults[parameter.arg] = tracked_value(default, constants)
        for parameter, default in zip(node.args.kwonlyargs, node.args.kw_defaults):
            if default is not None:
                defaults[parameter.arg] = tracked_value(default, constants)
        return {parameter.arg: defaults[parameter.arg] for parameter in parameters if parameter.arg in defaults}

    def refresh_local_call_bindings():
        for function_node, task in deferred.items():
            if not isinstance(function_node, (python_ast.FunctionDef, python_ast.AsyncFunctionDef, python_ast.Lambda)):
                continue
            scope = task["scope"]
            parameters = function_parameters(function_node)
            records = [record for record in local_calls.values() if function_node in record["targets"]]
            values = {}
            for index, parameter in enumerate(parameters):
                name = parameter.arg
                if not records:
                    values[name] = reaching_values(None, scope.parameter_defaults.get(name))
                    continue
                alternatives = []
                for record in records:
                    explicit = index < len(record["positional"])
                    if explicit:
                        alternatives.append(record["positional"][index])
                    elif name in record["keywords"]:
                        alternatives.extend(record["keywords"][name])
                        explicit = True
                    elif name in scope.parameter_defaults:
                        alternatives.append(record["defaults"][function_node][name])
                    else:
                        alternatives.append(None)
                    if record["open_positional"] or record["open_keywords"] and not explicit:
                        alternatives.append(None)
                values[name] = reaching_values(*alternatives)
            if scope.parameter_values != values:
                scope.parameter_values = values

    def defer_function(node, parent, constants):
        if node not in deferred:
            scope = LexicalScope("function", function_parent(parent))
            configure_scope(scope, node.body, node.args)
            deferred[node] = {"scope": scope, "versions": {}}
            pending[node] = None
        scope = deferred[node]["scope"]
        defaults = function_default_values(node, constants)
        if scope.parameter_defaults != defaults:
            scope.parameter_defaults = defaults

    def record_return(scope, value):
        if scope.kind != "function":
            return
        updated = value if scope.return_values is missing_location else reaching_values(scope.return_values, value)
        if scope.return_values is missing_location or updated != scope.return_values:
            scope.return_values = updated

    def widen_recursive_value(value, depth=0):
        if isinstance(value, ReachingValues):
            return reaching_values(*(widen_recursive_value(candidate, depth) for candidate in value.values))
        if isinstance(value, SequenceValue):
            if depth >= 8:
                return None
            elements = []
            for element in value.elements:
                widened = widen_recursive_value(element, depth + 1)
                if widened not in elements:
                    elements.append(widened)
            return SequenceValue(elements, True, value.ordered and not value.open)
        if isinstance(value, MappingValue):
            if depth >= 8:
                return None
            entries = [
                (key, widen_recursive_value(entry_value, depth + 1), expression)
                for key, entry_value, expression in value.ordered_entries
            ]
            return MappingValue(entries, True, {*value.open_keys, *(key for key, _, _ in entries)})
        return value

    def widen_fixed_point_values(previous, values):
        for scope, scope_values in values.items():
            previous_values = previous.get(scope, {})
            for key, value in scope_values.items():
                previous_value = previous_values.get(key, missing_location)
                if previous_value is missing_location or previous_value == value:
                    continue
                if isinstance(key, tuple) and len(key) == 2 and key[0] == "abstract-alias":
                    old_locations = {candidate for candidate in value_possibilities(previous_value) if is_abstract_location(candidate)}
                    new_locations = {candidate for candidate in value_possibilities(value) if is_abstract_location(candidate)}
                    growing = any(
                        new[:2] == old[:2] and len(new[2]) > len(old[2]) and new[2][:len(old[2])] == old[2]
                        for old in old_locations for new in new_locations
                    )
                    if growing:
                        scope_values[key] = widened_alias
                else:
                    scope_values[key] = widen_recursive_value(value)

    def local_call_value(node, constants, handled_values=()):
        if not isinstance(node, python_ast.Call):
            return False, None
        local_calls.pop(node, None)
        values = value_possibilities(http_value(node.func, constants))
        unhandled_values = values - set(handled_values)
        targets = {
            candidate[1] for candidate in values
            if python_value_marker(candidate, "python-callable")
            and isinstance(candidate[1], (python_ast.FunctionDef, python_ast.AsyncFunctionDef, python_ast.Lambda))
        }
        if not targets:
            return False, None
        recursive = any(deferred[target]["scope"] is constants.owner for target in targets)
        positional = []
        open_positional = False
        for argument in node.args:
            if isinstance(argument, python_ast.Starred):
                open_positional = True
            else:
                value = live_value(http_value(argument, constants), constants)
                positional.append(widen_recursive_value(value) if recursive else value)
        keywords = {}
        explicit_keywords = set()
        open_keywords = False
        for keyword in node.keywords:
            if keyword.arg is not None:
                value = live_value(http_value(keyword.value, constants), constants)
                keywords[keyword.arg] = [widen_recursive_value(value) if recursive else value]
                explicit_keywords.add(keyword.arg)
                continue
            expanded = http_value(keyword.value, constants)
            for candidate in value_possibilities(expanded):
                if not isinstance(candidate, MappingValue):
                    open_keywords = True
                    continue
                for key, value, _ in candidate.entries:
                    if isinstance(key, str) and key not in explicit_keywords:
                        value = live_value(value, constants)
                        keywords.setdefault(key, []).append(widen_recursive_value(value) if recursive else value)
                open_keywords = open_keywords or candidate.open or bool(candidate.open_keys)
        local_calls[node] = {
            "targets": targets,
            "positional": positional,
            "keywords": keywords,
            "defaults": {
                target: {
                    name: live_value(value, constants)
                    for name, value in deferred[target]["scope"].parameter_defaults.items()
                }
                for target in targets
            },
            "open_positional": open_positional,
            "open_keywords": open_keywords,
        }
        refresh_local_call_bindings()
        unknown = len(targets) != len(unhandled_values) or any(not python_value_marker(candidate, "python-callable") for candidate in unhandled_values)
        returns = []
        for target in targets:
            scope = deferred[target]["scope"]
            returns.append(None if scope.return_values is missing_location else scope.return_values)
        if unknown:
            returns.append(None)
        return True, reaching_values(*returns)

    def analysis_input_snapshot():
        return {
            task["scope"]: (task["scope"].parameter_defaults, task["scope"].parameter_values, task["scope"].return_values)
            for node, task in deferred.items()
            if isinstance(node, (python_ast.FunctionDef, python_ast.AsyncFunctionDef, python_ast.Lambda))
        }

    def update_analysis_input_versions(before):
        changed = False
        for node, task in deferred.items():
            if not isinstance(node, (python_ast.FunctionDef, python_ast.AsyncFunctionDef, python_ast.Lambda)):
                continue
            scope = task["scope"]
            current = (scope.parameter_defaults, scope.parameter_values, scope.return_values)
            if before.get(scope) != current:
                scope.version += 1
                changed = True
        return changed

    def reaching_http_markers(value):
        candidates = value.values if isinstance(value, ReachingValues) else (value,)
        kinds = {"http-alias", "http-constructor", "http-request-constructor", "http-unbound-method", "non-http-alias", "non-http-constructor"}
        return {candidate for candidate in candidates if isinstance(candidate, tuple) and len(candidate) == 3 and candidate[0] in kinds}

    openclip_apis = {"create_model", "create_model_and_transforms", "create_model_from_pretrained", "get_tokenizer"}
    huggingface_apis = {"hf_hub_download", "snapshot_download", "from_pretrained", "load_dataset", *openclip_apis}
    huggingface_namespaces = {"huggingface_hub", "huggingface_hub.file_download", "datasets", "open_clip"}
    huggingface_star_exports = {
        "huggingface_hub": {"hf_hub_download", "snapshot_download"},
        "huggingface_hub.file_download": {"hf_hub_download", "snapshot_download"},
        "datasets": {"load_dataset"},
        "open_clip": {"create_model", "create_model_and_transforms", "create_model_from_pretrained", "get_tokenizer"},
    }

    def huggingface_value_markers(value):
        candidates = value.values if isinstance(value, ReachingValues) else (value,)
        return {
            candidate for candidate in candidates
            if isinstance(candidate, tuple) and len(candidate) == 3 and candidate[0] in {"hf-callable", "hf-namespace"}
        }

    def huggingface_expression_markers(node: python_ast.AST, constants: ScopeState) -> set[tuple[str, str, str]]:
        if isinstance(node, EvaluatedExpression):
            return huggingface_value_markers(node.value)
        if isinstance(node, python_ast.Name):
            return huggingface_value_markers(name_value(node, constants))
        if isinstance(node, python_ast.Attribute):
            if node.attr == "from_pretrained":
                return {("hf-callable", python_ast.unparse(node.value), "from_pretrained")}
            markers = set()
            for marker in huggingface_expression_markers(node.value, constants):
                if marker[0] == "hf-namespace" and node.attr in huggingface_apis:
                    markers.add(("hf-callable", marker[1], node.attr))
                canonical = f"{marker[1]}.{node.attr}"
                if marker[0] == "hf-namespace" and canonical in huggingface_namespaces:
                    markers.add(("hf-namespace", canonical, ""))
            return markers
        if isinstance(node, (python_ast.IfExp, python_ast.BoolOp)):
            alternatives = (node.body, node.orelse) if isinstance(node, python_ast.IfExp) else node.values
            return set().union(*(huggingface_expression_markers(alternative, constants) for alternative in alternatives))
        if isinstance(node, (python_ast.Call, python_ast.Subscript)):
            return huggingface_value_markers(http_value(node, constants))
        return set()

    def huggingface_callable_markers(node: python_ast.AST, constants: ScopeState) -> set[tuple[str, str, str]]:
        return {
            marker for marker in huggingface_expression_markers(node, constants)
            if marker[0] == "hf-callable"
        }

    def http_named_markers(node: python_ast.AST, constants: ScopeState) -> set[tuple[str, str, str]]:
        if not isinstance(node, python_ast.Name):
            return set()
        markers = set()
        for marker in reaching_http_markers(name_value(node, constants)):
            module, attribute = marker[1], marker[2]
            canonical = f"{module}.{attribute}" if attribute else module
            if marker[0] != "http-constructor" and attribute and canonical in supported_constructors:
                markers.add(("http-constructor", canonical, ""))
            elif marker[0] != "http-request-constructor" and attribute and canonical in request_constructors:
                markers.add(("http-request-constructor", canonical, ""))
            elif marker[0] != "http-constructor" and attribute and canonical in opener_factories:
                markers.add(("http-constructor", opener_factories[canonical], ""))
            else:
                markers.add(marker)
        return markers

    def http_receiver_name(value: str) -> bool:
        name = value.lower()
        if name in {"client", "clients", "session", "sessions", "http", "httpx", "requests", "urllib", "http_client", "http_session"}:
            return True
        return re.fullmatch(r"(?:get|make|create|new|build)_(?:http_)?(?:client|session)(?:_factory)?|(?:http_)?(?:client|session)_factory", name) is not None

    def http_config_name(node: python_ast.AST) -> bool:
        if isinstance(node, python_ast.Call):
            return http_config_name(node.func)
        name = node.id if isinstance(node, python_ast.Name) else node.attr if isinstance(node, python_ast.Attribute) else ""
        return name.lower() in {"client_config", "session_config"} or name.lower().endswith("_config")

    def http_receiver_syntax(node: python_ast.AST) -> bool:
        if isinstance(node, python_ast.Name):
            return http_receiver_name(node.id)
        if isinstance(node, python_ast.Attribute):
            canonical = python_ast.unparse(node)
            if canonical in http_namespaces or canonical in supported_constructors:
                return True
            if isinstance(node.value, python_ast.Name) and node.value.id == "self":
                return True
            return http_receiver_name(node.attr)
        if isinstance(node, python_ast.Subscript):
            return http_receiver_syntax(node.value)
        if isinstance(node, python_ast.Call):
            return http_receiver_syntax(node.func)
        return False

    def known_non_http_expression(node: python_ast.AST, constants: ScopeState) -> bool:
        values = possible_expression_values(node, constants)
        if values and all(known_non_http_value(value) for value in values):
            return True
        if reaching_http_markers(values) or http_request_markers(values):
            return False
        if isinstance(node, python_ast.Attribute) and isinstance(node.value, python_ast.Name) and node.value.id == "self":
            for definition, attributes in non_http_instance_attributes.items():
                if (
                    node.attr in attributes and node.attr not in possibly_http_instance_attributes[definition]
                    and definition.lineno <= node.lineno <= (definition.end_lineno or definition.lineno)
                ):
                    return True
        return False

    def http_receiver_fallback(node: python_ast.AST, constants: ScopeState) -> bool:
        return not known_non_http_expression(node, constants) and http_receiver_syntax(node)

    def generic_stream_factory(node: python_ast.AST, constants: ScopeState) -> bool:
        return (
            isinstance(node, python_ast.Call) and not http_config_name(node)
            and not known_non_http_expression(node, constants) and not http_receiver_fallback(node, constants)
        )

    def stream_fallback_namespace(node: python_ast.AST, constants: ScopeState) -> str:
        if generic_stream_factory(node, constants):
            return factory_http_namespace
        if isinstance(node, python_ast.Call) and http_receiver_fallback(node, constants):
            return url_first_http_namespace
        return fallback_http_namespace

    def http_fallback_receiver(node: python_ast.AST, constants: ScopeState, api: str) -> bool:
        if known_non_http_expression(node, constants):
            return False
        return http_receiver_fallback(node, constants) or (api == "stream" and generic_stream_factory(node, constants))

    def httpx_stream_marker(marker) -> bool:
        return marker[1] in {"httpx", "httpx._api", "httpx.Client", "httpx.AsyncClient"} or marker[1].startswith("httpx._api.")

    def proven_httpx_stream_receiver(node: python_ast.AST, constants: ScopeState) -> bool:
        if isinstance(node, python_ast.Name):
            values = possible_expression_values(node, constants)
            return bool(values) and all(isinstance(value, tuple) and len(value) == 3 and httpx_stream_marker(value) for value in values)
        if isinstance(node, (python_ast.IfExp, python_ast.BoolOp)):
            alternatives = (node.body, node.orelse) if isinstance(node, python_ast.IfExp) else node.values
            return all(proven_httpx_stream_receiver(alternative, constants) for alternative in alternatives)
        if isinstance(node, (python_ast.Call, python_ast.Subscript, EvaluatedExpression)):
            values = possible_expression_values(node, constants)
            return bool(values) and all(isinstance(value, tuple) and len(value) == 3 and httpx_stream_marker(value) for value in values)
        if isinstance(node, python_ast.Attribute):
            markers = http_attribute(node, constants)
            return bool(markers) and all(httpx_stream_marker(marker) for marker in markers)
        return False

    def literal_non_string(node: python_ast.AST) -> bool:
        if isinstance(node, EvaluatedExpression):
            return node.origin is not None and literal_non_string(node.origin)
        try:
            value = python_ast.literal_eval(node)
        except (ValueError, TypeError, SyntaxError):
            return False
        return not isinstance(value, str)

    def valid_http_method(value) -> bool:
        return isinstance(value, str) and re.fullmatch(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+", value) is not None

    def http_method_name(node: python_ast.AST) -> bool:
        if isinstance(node, EvaluatedExpression):
            return node.origin is not None and http_method_name(node.origin)
        if isinstance(node, python_ast.Call):
            return http_method_name(node.func)
        name = node.id if isinstance(node, python_ast.Name) else node.attr if isinstance(node, python_ast.Attribute) else ""
        name = name.lower()
        return name in {"method", "verb", "http_method", "http_verb", "method_name", "verb_name"} or name.endswith(("_method", "_verb"))

    def http_url_name(node: python_ast.AST) -> bool:
        if isinstance(node, EvaluatedExpression):
            return node.origin is not None and http_url_name(node.origin)
        if isinstance(node, python_ast.Call):
            return http_url_name(node.func)
        name = node.id if isinstance(node, python_ast.Name) else node.attr if isinstance(node, python_ast.Attribute) else ""
        name = name.lower()
        return name in {"url", "uri", "payload", "endpoint"} or name.endswith(("_url", "_uri"))

    def http_optional_name(node: python_ast.AST) -> bool:
        if isinstance(node, EvaluatedExpression):
            return node.origin is not None and http_optional_name(node.origin)
        if isinstance(node, python_ast.Call):
            return http_optional_name(node.func)
        name = node.id if isinstance(node, python_ast.Name) else node.attr if isinstance(node, python_ast.Attribute) else ""
        name = name.lower()
        return name in {"timeout", "params", "options", "kwargs", "body", "content", "headers"} or name.endswith("_timeout")

    def ambiguous_stream_method_first(node: python_ast.Call, receiver_offset: int, constants: ScopeState, allow_unknown: bool = False) -> bool:
        if len(node.args) <= receiver_offset + 1 or literal_non_string(node.args[receiver_offset + 1]):
            return False
        method = node.args[receiver_offset]
        method_values = possible_expression_values(method, constants)
        if any(valid_http_method(value) for value in method_values):
            return True
        if any(known_http_url(value) for value in method_values):
            return False
        if not any(isinstance(value, str) for value in method_values) and http_method_name(method):
            return True
        return allow_unknown and not http_url_name(method) and not http_optional_name(node.args[receiver_offset + 1]) and not any(isinstance(value, str) for value in method_values)

    def proven_url_only_stream_receiver(node, constants):
        classes = set()
        for candidate in possible_expression_values(node, constants):
            if python_value_marker(candidate, "python-instance"):
                classes.add(candidate[1])
            elif isinstance(candidate, tuple) and len(candidate) == 3 and candidate[1] in {fallback_http_namespace, url_first_http_namespace, factory_http_namespace}:
                continue
            else:
                return False
        if not classes:
            return False
        for class_name in classes:
            definitions = class_definitions.get(class_name, [])
            if len(definitions) != 1:
                return False
            methods = [
                statement for statement in definitions[0].body
                if isinstance(statement, (python_ast.FunctionDef, python_ast.AsyncFunctionDef)) and statement.name == "stream"
            ]
            if not methods:
                return False
            method = methods[-1]
            if method.decorator_list or method.args.vararg is not None:
                return False
            if len([*method.args.posonlyargs, *method.args.args]) != 2:
                return False
        return True

    def add_fallback_stream_interpretations(interpretations, node, receiver_offset, constants, namespace):
        receiver = node.func.value if isinstance(node.func, python_ast.Attribute) else node.func
        if proven_url_only_stream_receiver(receiver, constants):
            interpretations.add((url_first_stream_api, receiver_offset))
            return
        interpretations.add((url_first_stream_api, receiver_offset))
        if ambiguous_stream_method_first(node, receiver_offset, constants, allow_unknown=namespace != url_first_http_namespace):
            interpretations.add(("stream", receiver_offset))

    def known_local_callable(node, constants):
        values = possible_expression_values(node, constants)
        return bool(values) and all(python_value_marker(value, "python-callable") for value in values)

    def has_resolved_attribute_value(node, constants):
        if not isinstance(node, python_ast.Attribute):
            return False
        found, stored = read_location_values(location_for(node, constants), constants)
        return found and all(candidate is not None for candidate in value_possibilities(stored))

    def http_call(node: python_ast.Call, constants: ScopeState) -> set[tuple[str, int]]:
        name = expression_text(node.func)
        syntactic_api = name.rsplit(".", 1)[-1]
        methods = http_methods
        interpretations = set()
        stream_receiver = node.func.value if isinstance(node.func, python_ast.Attribute) else node.func
        syntactic_proven_httpx = syntactic_api == "stream" and proven_httpx_stream_receiver(stream_receiver, constants)
        for marker in http_attribute(node.func, constants):
            api = marker[2].rsplit(".", 1)[-1] if marker[2] else syntactic_api
            offset = 1 if marker[0] == "http-unbound-method" else 0
            proven_httpx = api == "stream" and proven_httpx_stream_receiver(stream_receiver, constants)
            if api in methods:
                if api == "stream" and marker[1] in {fallback_http_namespace, url_first_http_namespace, factory_http_namespace}:
                    add_fallback_stream_interpretations(interpretations, node, offset, constants, marker[1])
                    continue
                if api == "stream" and not httpx_stream_marker(marker):
                    api = url_first_stream_api
                elif api == "stream" and not proven_httpx:
                    interpretations.add((url_first_stream_api, offset))
                    if not ambiguous_stream_method_first(node, offset, constants, allow_unknown=True):
                        continue
                interpretations.add((api, offset))
        if syntactic_api not in methods:
            return interpretations
        if not interpretations and syntactic_api in {"urlretrieve", "urlopen"}:
            receiver = node.func.value if isinstance(node.func, python_ast.Attribute) else node.func
            if not has_resolved_attribute_value(node.func, constants) and not known_non_http_expression(receiver, constants) and not known_local_callable(node.func, constants):
                interpretations.add((syntactic_api, 0))
        if (
            isinstance(node.func, python_ast.Attribute) and not interpretations
            and not has_resolved_attribute_value(node.func, constants)
            and http_fallback_receiver(node.func.value, constants, syntactic_api)
        ):
            receiver = python_ast.unparse(node.func.value)
            offset = 1 if receiver in supported_constructors else 0
            if syntactic_api == "stream" and not syntactic_proven_httpx:
                add_fallback_stream_interpretations(
                    interpretations, node, offset, constants, stream_fallback_namespace(node.func.value, constants),
                )
            else:
                interpretations.add((syntactic_api, offset))
        return interpretations

    http_methods = {"get", "open", "post", "put", "patch", "delete", "head", "options", "request", "download", "send", "stream", "urlretrieve", "urlopen"}
    method_first_apis = {"request", "stream"}
    url_first_stream_api = "stream-url-first"
    http_namespaces = {"requests", "requests.api", "requests.sessions", "httpx", "httpx._api", "urllib", "urllib.request"}
    http_import_namespaces = {*http_namespaces, "functools"}
    http_value_namespaces = {
        *http_namespaces, "functools.partial", "importlib.import_module",
        "urllib.request.build_opener", "requests.Session.prepare_request", "requests.sessions.Session.prepare_request",
        "httpx.Client.build_request", "httpx.AsyncClient.build_request",
    }
    supported_constructors = {"requests.Session", "requests.sessions.Session", "httpx.Client", "httpx.AsyncClient", "urllib.request.Session", "urllib.request.OpenerDirector"}
    request_constructors = {"urllib.request.Request": 0, "httpx.Request": 1, "requests.Request": 1}
    opener_factories = {"urllib.request.build_opener": "urllib.request.OpenerDirector"}
    non_http_constructors = {"queue.Queue"}
    http_star_exports = {
        "requests": {"Request", "delete", "get", "head", "options", "patch", "post", "put", "request", "Session"},
        "requests.api": {"delete", "get", "head", "options", "patch", "post", "put", "request"},
        "requests.sessions": {"Session"},
        "httpx": {"AsyncClient", "Client", "Request", "delete", "get", "head", "options", "patch", "post", "put", "request", "stream"},
        "httpx._api": {"Client", "delete", "get", "head", "options", "patch", "post", "put", "request", "stream"},
        "urllib": {"request"},
        "urllib.request": {"OpenerDirector", "Request", "build_opener", "urlopen", "urlretrieve"},
        "functools": {"partial"},
        "importlib": {"import_module"},
    }

    dynamic_params = object()
    no_expansion = object()

    def param_scalar_alternatives(value):
        alternatives = []
        for candidate in value_possibilities(value):
            if isinstance(candidate, LiteralValue):
                alternatives.append(candidate.value)
            elif isinstance(candidate, (str, bytes, int, float, bool)) or candidate is None:
                alternatives.append(candidate)
            elif isinstance(candidate, SequenceValue):
                if candidate.open or not candidate.ordered:
                    alternatives.append(dynamic_params)
                    continue
                nested = [[]]
                for element in candidate.elements:
                    values = param_scalar_alternatives(element)
                    if dynamic_params in values:
                        return [dynamic_params]
                    nested = [[*prefix, item] for prefix in nested for item in values]
                alternatives.extend(nested)
            else:
                alternatives.append(dynamic_params)
        return list({repr(value): value for value in alternatives}.values())

    def param_pair_alternatives(entries):
        alternatives = [[]]
        for key, value in entries:
            values = param_scalar_alternatives(value)
            if dynamic_params in values:
                return [dynamic_params]
            alternatives = [[*prefix, (key, item)] for prefix in alternatives for item in values]
            if len(alternatives) > 256:
                return [dynamic_params]
        return alternatives

    def params_alternatives(value):
        alternatives = []
        for candidate in value_possibilities(value):
            if isinstance(candidate, LiteralValue) and candidate.value is None:
                alternatives.append(None)
            elif isinstance(candidate, MappingValue):
                if candidate.open or candidate.open_keys:
                    alternatives.append(dynamic_params)
                    continue
                alternatives.extend(ParamsInput("mapping", pairs) for pairs in param_pair_alternatives((key, value) for key, value, _ in candidate.ordered_entries))
            elif isinstance(candidate, SequenceValue):
                if candidate.open or not candidate.ordered:
                    alternatives.append(dynamic_params)
                    continue
                pairs = []
                valid = True
                for element in candidate.elements:
                    if not isinstance(element, SequenceValue) or element.open or not element.ordered or len(element.elements) != 2:
                        valid = False
                        break
                    pairs.append((element.elements[0], element.elements[1]))
                if valid:
                    alternatives.extend(ParamsInput("sequence", pairs) for pairs in param_pair_alternatives(pairs))
                else:
                    alternatives.append(dynamic_params)
            else:
                alternatives.append(dynamic_params)
        return list({repr(value): value for value in alternatives}.values())

    def parameter_argument(node, constants):
        present = False
        alternatives = []
        explicit = False
        for keyword in node.keywords:
            if keyword.arg == "params":
                present = explicit = True
                alternatives.extend(params_alternatives(live_value(http_value(keyword.value, constants), constants)))
                break
        if explicit and not getattr(node, "partial_invocation", False):
            return True, alternatives
        for keyword in node.keywords:
            if keyword.arg is not None:
                continue
            expansion = live_value(http_value(keyword.value, constants), constants)
            for candidate in value_possibilities(expansion):
                if not isinstance(candidate, MappingValue):
                    present = True
                    alternatives.append(dynamic_params)
                    continue
                matches = [value for key, value, _ in candidate.ordered_entries if key == "params"]
                if matches:
                    present = True
                    for value in matches:
                        alternatives.extend(params_alternatives(value))
                elif not explicit and not candidate.open and "params" not in candidate.open_keys:
                    present = True
                    alternatives.append(None)
                if candidate.open or "params" in candidate.open_keys:
                    present = True
                    alternatives.append(dynamic_params)
        return present, list({repr(value): value for value in alternatives}.values())

    def httpx_param_value(value):
        if isinstance(value, list):
            return [httpx_param_value(item) for item in value]
        if value is None:
            return ""
        if isinstance(value, bool):
            return "true" if value else "false"
        return str(value)

    def apply_httpx_client_params(url, default, call):
        if any(ord(character) < 0x20 or ord(character) == 0x7F for character in url):
            raise ParityError("invalid HTTPX URL: non-printable ASCII character")

        def pairs(value):
            if value is None:
                return None
            raw_pairs = value.pairs if isinstance(value, ParamsInput) else value
            expanded = [(key, item) for key, item_value in raw_pairs for item in (item_value if isinstance(item_value, list) else [item_value])]
            return [(httpx_param_value(key), httpx_param_value(item)) for key, item in expanded]
        return str(httpx.Client(params=pairs(default)).build_request("GET", url, params=pairs(call)).url)

    def apply_query_params(url, params, style):
        if params is None:
            return url
        raw_pairs = params.pairs if isinstance(params, ParamsInput) else params
        if style == "httpx":
            if any(ord(character) < 0x20 or ord(character) == 0x7F for character in url):
                raise ParityError("invalid HTTPX URL: non-printable ASCII character")
            expanded_pairs = [(key, item) for key, value in raw_pairs for item in (value if isinstance(value, list) else [value])]
            pairs = [(httpx_param_value(key), httpx_param_value(value)) for key, value in expanded_pairs]
            return str(httpx.Request("GET", url, params=pairs).url)
        pairs = [(key, value) for key, value in raw_pairs if value is not None]
        return requests.Request("GET", url, params=pairs).prepare().url

    def requests_normalize_url(url):
        return requests.Request("GET", url).prepare().url

    def normalize_http_url(url, style):
        if style == "requests":
            return requests_normalize_url(url)
        if style == "httpx":
            if any(ord(character) < 0x20 or ord(character) == 0x7F for character in url):
                raise ParityError("invalid HTTPX URL: non-printable ASCII character")
            return str(httpx.Request("GET", url).url)
        return url

    def merge_param_inputs(default, call, style):
        if default is dynamic_params or call is dynamic_params:
            return dynamic_params
        if default is None:
            return call
        if call is None:
            return default
        if style == "requests" and (default.kind == "sequence" or call.kind == "sequence"):
            return call
        call_keys = {key for key, _ in call.pairs}
        default_keys = {key for key, _ in default.pairs}
        merged = []
        inserted = set()
        for key, value in default.pairs:
            if key in call_keys:
                if key not in inserted:
                    merged.extend((call_key, call_value) for call_key, call_value in call.pairs if call_key == key)
                    inserted.add(key)
            else:
                merged.append((key, value))
        merged.extend((key, value) for key, value in call.pairs if key not in default_keys)
        return ParamsInput(call.kind, merged)

    def urls_with_params(arguments, present, alternatives, styles, defaults=None, client_request=False):
        defaults = defaults or {}
        if not styles and not present:
            return arguments
        call_alternatives = alternatives if present else [None]
        result = []
        for value, expression in arguments:
            for style in styles:
                default_present, default_alternatives = defaults.get(style, (False, [None]))
                for call in call_alternatives:
                    for default in default_alternatives if default_present else [None]:
                        if call is dynamic_params or default is dynamic_params:
                            params = dynamic_params
                        elif not present and not default_present:
                            params = None
                        elif not default_present:
                            params = call
                        elif not present:
                            params = default
                        else:
                            params = merge_param_inputs(default, call, style)
                        if params is dynamic_params or not isinstance(value, str):
                            resolved = None
                        elif style == "httpx" and client_request:
                            resolved = apply_httpx_client_params(
                                value, default if default_present else None, call if present else None,
                            )
                        elif params is None:
                            resolved = normalize_http_url(value, style) if known_http_url(value) else value
                        else:
                            resolved = apply_query_params(value, params, style)
                        result.append((resolved, expression))
        return list(dict.fromkeys(result))

    def client_value(constructor, node, constants):
        if constructor in {"httpx.Client", "httpx.AsyncClient"}:
            present, alternatives = parameter_argument(node, constants)
            return ClientValue(constructor, (present, tuple(alternatives)) if present else None)
        if constructor in {"requests.Session", "requests.sessions.Session"}:
            return ClientValue(constructor)
        return ("http-alias", constructor, "")

    def request_values(constructor, node, constants):
        arguments, unknown_arguments = expanded_keyword_arguments(node, constants, {"url"})
        url_index = request_constructors[constructor]
        if not arguments:
            if url_index < len(node.args):
                arguments = expression_arguments(node.args[url_index], constants)
            else:
                arguments = unknown_arguments
        if not arguments:
            arguments = [(None, "")]
        present, alternatives = parameter_argument(node, constants)
        styles = {"requests"} if constructor == "requests.Request" else {"httpx"} if constructor == "httpx.Request" else set()
        requests = set()
        for value, expression in arguments:
            resolved_arguments = urls_with_params([(value, expression)], present, alternatives, list(styles)) if styles else [(value, expression)]
            for resolved, resolved_expression in resolved_arguments:
                request_url = RequestURL(
                    resolved, value, (present, tuple(alternatives)) if present else None,
                    constructor == "httpx.Request",
                ) if isinstance(resolved, str) else resolved
                requests.add(("http-request", constructor, request_url))
        return requests

    def http_constructor(node: python_ast.AST, constants: ScopeState) -> set[tuple[str, str, str]]:
        if not isinstance(node, python_ast.Call):
            return set()
        name = expression_text(node.func)
        found_stored = (
            isinstance(node.func, python_ast.Attribute)
            and read_location_values(location_for(node.func, constants), constants)[0]
        )
        if not found_stored and name in opener_factories:
            receiver = node.func.value if isinstance(node.func, python_ast.Attribute) else node.func
            return set() if known_non_http_expression(receiver, constants) else {("http-alias", opener_factories[name], "")}
        if not found_stored and name in supported_constructors:
            receiver = node.func.value if isinstance(node.func, python_ast.Attribute) else node.func
            return set() if known_non_http_expression(receiver, constants) else {client_value(name, node, constants)}
        if not found_stored and name in non_http_constructors:
            return {non_http_value}
        instances = set()
        for marker in http_constructor_references(node.func, constants):
            if marker[0] == "http-constructor":
                instances.add(client_value(marker[1], node, constants))
            elif marker[0] == "http-request-constructor":
                instances.update(request_values(marker[1], node, constants))
            elif marker[0] == "non-http-constructor":
                instances.add(non_http_value)
            elif marker[0] == "python-class":
                instances.add(("python-instance", marker[1], ""))
        return instances

    def http_attribute(node: python_ast.AST, constants: ScopeState) -> set[tuple[str, str, str]]:
        if isinstance(node, EvaluatedExpression):
            return reaching_http_markers(node.value)
        if isinstance(node, python_ast.NamedExpr):
            return http_attribute(node.target, constants)
        if isinstance(node, (python_ast.IfExp, python_ast.BoolOp)):
            alternatives = (node.body, node.orelse) if isinstance(node, python_ast.IfExp) else node.values
            return set().union(*(http_attribute(alternative, constants) for alternative in alternatives))
        if isinstance(node, python_ast.Name):
            return http_named_markers(node, constants)
        if isinstance(node, python_ast.Call):
            return reaching_http_markers(http_value(node, constants))
        if isinstance(node, python_ast.Subscript):
            return reaching_http_markers(http_value(node, constants))
        if isinstance(node, python_ast.Attribute):
            found, stored = read_location_values(location_for(node, constants), constants)
            stored_markers = set()
            if found:
                stored_markers = reaching_http_markers(stored)
                if all(candidate is not None for candidate in value_possibilities(stored)):
                    return stored_markers
            receiver_markers = http_attribute(node.value, constants)
            constructors = set()
            for marker in receiver_markers:
                module, attribute = marker[1], marker[2]
                canonical = f"{module}.{attribute + '.' if attribute else ''}{node.attr}"
                if canonical in supported_constructors:
                    constructors.add(("http-constructor", canonical, ""))
                elif canonical in request_constructors:
                    constructors.add(("http-request-constructor", canonical, ""))
                elif canonical in opener_factories:
                    constructors.add(("http-constructor", opener_factories[canonical], ""))
                elif canonical in non_http_constructors:
                    constructors.add(("non-http-constructor", canonical, ""))
            if constructors:
                return stored_markers | constructors
            if node.attr not in http_methods:
                receiver_markers = {
                    marker for marker in receiver_markers
                    if marker[0] == "http-alias" and f"{marker[1]}.{marker[2] + '.' if marker[2] else ''}{node.attr}" in http_value_namespaces
                }
            markers = set(stored_markers)
            for marker in receiver_markers:
                kind = "http-unbound-method" if marker[0] == "http-constructor" else "http-alias"
                module, attribute = marker[1], marker[2]
                method_attribute = f"{attribute + '.' if attribute else ''}{node.attr}"
                if isinstance(marker, ClientValue):
                    synthetic = python_ast.Call(
                        func=python_ast.Attribute(value=node.value, attr=node.attr, ctx=python_ast.Load()),
                        args=[], keywords=[],
                    )
                    defaults = http_receiver_parameter_defaults(synthetic, 0, constants)
                    markers.add(BoundMethodValue(kind, module, method_attribute, defaults, location_for(node.value, constants)))
                else:
                    markers.add((kind, module, method_attribute))
            return markers
        return set()

    def http_constructor_attribute(node: python_ast.AST, constants: ScopeState) -> set[tuple[str, str, str]]:
        if not isinstance(node, python_ast.Attribute):
            return set()
        constructors = set()
        for marker in http_attribute(node.value, constants):
            module, attribute = marker[1], marker[2]
            canonical = f"{module}.{attribute + '.' if attribute else ''}{node.attr}"
            if canonical in supported_constructors:
                constructors.add(("http-constructor", canonical, ""))
            elif canonical in request_constructors:
                constructors.add(("http-request-constructor", canonical, ""))
            elif canonical in opener_factories:
                constructors.add(("http-constructor", opener_factories[canonical], ""))
            elif canonical in non_http_constructors:
                constructors.add(("non-http-constructor", canonical, ""))
        return constructors

    def http_constructor_references(node: python_ast.AST, constants: ScopeState) -> set[tuple[str, str, str]]:
        def constructor_values(value):
            markers = reaching_http_markers(value)
            markers.update(
                candidate for candidate in value_possibilities(value)
                if python_value_marker(candidate, "python-class")
            )
            return markers

        if isinstance(node, EvaluatedExpression):
            return constructor_values(node.value)
        if isinstance(node, python_ast.NamedExpr):
            return http_constructor_references(node.target, constants)
        if isinstance(node, python_ast.Name):
            return http_named_markers(node, constants) | constructor_values(name_value(node, constants))
        if isinstance(node, python_ast.Attribute):
            found, stored = read_location_values(location_for(node, constants), constants)
            if found:
                stored_constructors = constructor_values(stored)
                if all(candidate is not None for candidate in value_possibilities(stored)):
                    return stored_constructors
                return stored_constructors | http_constructor_attribute(node, constants)
            return http_constructor_attribute(node, constants) | constructor_values(http_value(node, constants))
        if isinstance(node, (python_ast.Call, python_ast.Subscript)):
            return constructor_values(http_value(node, constants))
        if isinstance(node, (python_ast.IfExp, python_ast.BoolOp)):
            alternatives = (node.body, node.orelse) if isinstance(node, python_ast.IfExp) else node.values
            return set().union(*(http_constructor_references(alternative, constants) for alternative in alternatives))
        return set()

    def potentially_shadowed_builtin(name: str, constants: ScopeState) -> bool:
        wildcard = constants.get(unknown_star_binding)
        return name in constants or any(candidate is True for candidate in value_possibilities(wildcard))

    def definite_non_http_expression(node: python_ast.AST, constants: ScopeState) -> bool:
        if isinstance(node, python_ast.Name) and hasattr(builtins, node.id) and not potentially_shadowed_builtin(node.id, constants):
            return True
        if isinstance(node, python_ast.Constant):
            return not isinstance(node.value, str)
        if isinstance(node, (python_ast.List, python_ast.Tuple, python_ast.Dict, python_ast.Set)):
            return True
        return (
            isinstance(node, python_ast.Call) and isinstance(node.func, python_ast.Name)
            and node.func.id in {
                "bool", "bytearray", "bytes", "complex", "dict", "float", "frozenset", "int", "list", "set", "str", "tuple",
            }
            and not potentially_shadowed_builtin(node.func.id, constants)
        )

    def known_non_http_annotation(node, constants):
        if isinstance(node, python_ast.Attribute):
            if python_ast.unparse(node) in non_http_constructors:
                return True
            return any(marker[0] == "non-http-constructor" for marker in http_constructor_attribute(node, constants))
        if isinstance(node, python_ast.Name):
            return any(marker[0] == "non-http-constructor" for marker in http_named_markers(node, constants))
        return False

    unknown_key = object()

    def static_key(node, constants):
        try:
            return python_ast.literal_eval(node)
        except (ValueError, TypeError, SyntaxError):
            if isinstance(node, python_ast.Name):
                value = constants.get(node.id)
                if isinstance(value, (str, int, bytes, bool, float)):
                    return value
            return unknown_key

    def dictionary_value(node: python_ast.Dict, constants: ScopeState) -> MappingValue:
        entries = []
        open = False
        open_keys = set()

        def values_for(source, key):
            return [(value, expression) for candidate_key, value, expression in source if candidate_key == key]

        for key_node, value_node in zip(node.keys, node.values):
            if key_node is None:
                expanded = http_value(value_node, constants)
                candidates = list(value_possibilities(expanded))
                mappings = [candidate for candidate in candidates if isinstance(candidate, MappingValue)]
                old_entries = entries
                old_keys = {key for key, _, _ in old_entries}
                expanded_keys = {key for candidate in mappings for key, _, _ in candidate.entries}
                keys = old_keys | expanded_keys
                entries = []
                next_open_keys = set()
                for key in keys:
                    old_values = values_for(old_entries, key)
                    merged = []
                    for candidate in mappings:
                        candidate_values = values_for(candidate.entries, key)
                        merged.extend(candidate_values or old_values)
                        if key in candidate.open_keys or not candidate_values and (candidate.open or key in open_keys):
                            next_open_keys.add(key)
                    if len(mappings) != len(candidates):
                        merged.extend(old_values)
                        next_open_keys.add(key)
                    entries.extend((key, value, expression) for value, expression in dict.fromkeys(merged))
                open_keys = next_open_keys
                open = open or len(mappings) != len(candidates) or any(candidate.open for candidate in mappings)
                continue
            key = static_key(key_node, constants)
            if key is unknown_key:
                open = True
                open_keys.update(key for key, _, _ in entries)
                continue
            try:
                hash(key)
            except TypeError:
                open = True
                open_keys.update(key for key, _, _ in entries)
                continue
            entries = [entry for entry in entries if entry[0] != key]
            entries.append((key, http_value(value_node, constants), python_ast.unparse(value_node)))
            open_keys.discard(key)
        return MappingValue(entries, open, open_keys)

    def sequence_value(node: python_ast.List | python_ast.Tuple | python_ast.Set, constants: ScopeState) -> Any:
        alternatives = [([], False, not isinstance(node, python_ast.Set))]
        for element in node.elts:
            if isinstance(element, python_ast.Starred):
                expanded = http_value(element.value, constants)
                candidates = value_possibilities(expanded)
                next_alternatives = []
                for elements, open, ordered in alternatives:
                    for candidate in candidates:
                        if isinstance(candidate, SequenceValue):
                            next_alternatives.append((
                                [*elements, *candidate.elements],
                                open or candidate.open,
                                ordered and candidate.ordered,
                            ))
                        elif isinstance(candidate, MappingValue):
                            next_alternatives.append((
                                [*elements, *(key for key, _, _ in candidate.entries)],
                                open or candidate.open,
                                False,
                            ))
                        else:
                            next_alternatives.append((elements, True, ordered))
                alternatives = next_alternatives
            else:
                value = http_value(element, constants)
                alternatives = [([*elements, value], open, ordered) for elements, open, ordered in alternatives]
        return reaching_values(*(SequenceValue(elements, open, ordered) for elements, open, ordered in alternatives))

    def subscript_value(node: python_ast.Subscript, constants: ScopeState) -> Any:
        found, stored = read_location_values(location_for(node, constants), constants)
        if found and not any(candidate is None for candidate in value_possibilities(stored)):
            return stored
        key = static_key(node.slice, constants)
        base = http_value(node.value, constants)
        values = []
        for candidate in value_possibilities(base):
            if isinstance(candidate, MappingValue):
                entries = {}
                for entry_key, value, expression in candidate.entries:
                    entries.setdefault(entry_key, []).append((value, expression))
                if key is unknown_key:
                    values.extend(value for alternatives in entries.values() for value, _ in alternatives)
                    if candidate.open:
                        values.append(None)
                elif key in entries:
                    values.extend(value for value, _ in entries[key])
                    if key in candidate.open_keys:
                        values.append(None)
                elif candidate.open:
                    values.append(None)
            elif isinstance(candidate, SequenceValue) and isinstance(key, int):
                if candidate.ordered:
                    try:
                        values.append(candidate.elements[key])
                    except IndexError:
                        pass
                else:
                    values.extend(candidate.elements)
                if candidate.open:
                    values.append(None)
            else:
                values.append(None)
        computed = reaching_values(*values) if values else non_http_value
        return reaching_values(stored, computed) if found else computed

    def sequence_conversion_value(node: python_ast.AST, constants: ScopeState):
        if not (
            isinstance(node, python_ast.Call) and isinstance(node.func, python_ast.Name)
            and node.func.id in {"list", "tuple"} and not potentially_shadowed_builtin(node.func.id, constants)
            and not node.keywords and len(node.args) <= 1
            and not any(isinstance(argument, python_ast.Starred) for argument in node.args)
        ):
            return False, None
        if not node.args:
            return True, SequenceValue([])
        converted = http_value(node.args[0], constants)
        sequences = []
        for candidate in value_possibilities(converted):
            if isinstance(candidate, SequenceValue):
                sequences.append(SequenceValue(candidate.elements, candidate.open, candidate.ordered))
            elif isinstance(candidate, MappingValue):
                sequences.append(SequenceValue([key for key, _, _ in candidate.entries], candidate.open, False))
            else:
                sequences.append(SequenceValue([], True))
        return True, reaching_values(*sequences)

    def getattr_value(node: python_ast.AST, constants: ScopeState):
        if not (
            isinstance(node, python_ast.Call) and isinstance(node.func, python_ast.Name)
            and node.func.id == "getattr" and not potentially_shadowed_builtin(node.func.id, constants)
            and not node.keywords and len(node.args) in {2, 3}
            and not any(isinstance(argument, python_ast.Starred) for argument in node.args)
        ):
            return False, None

        def unknown_attribute_values():
            markers = set()
            for marker in http_attribute(node.args[0], constants):
                kind = "http-unbound-method" if marker[0] == "http-constructor" else "http-alias"
                module, attribute = marker[1], marker[2]
                prefix = f"{attribute}." if attribute else ""
                for api in {"get", "request", "stream", "urlopen", "urlretrieve"}:
                    markers.add((kind, module, prefix + api))
                if marker[0] == "http-alias" and module in http_namespaces:
                    for constructor in supported_constructors:
                        root = constructor.split(".", 1)[0]
                        if module == root or module.startswith(root + "."):
                            markers.add(("http-constructor", constructor, ""))
            return reaching_values(*markers) if markers else None

        values = []
        default_needed = False
        for attribute, _ in expression_arguments(node.args[1], constants):
            if attribute is None:
                values.append(unknown_attribute_values())
                default_needed = True
                continue
            synthetic = python_ast.Attribute(value=node.args[0], attr=attribute, ctx=python_ast.Load())
            found, stored = read_location_values(location_for(synthetic, constants), constants)
            values.append(http_value(synthetic, constants))
            present = found and all(candidate is not None for candidate in value_possibilities(stored))
            present = present or bool(http_attribute(synthetic, constants) or http_constructor_attribute(synthetic, constants))
            default_needed = default_needed or not present
        if len(node.args) == 3 and default_needed:
            values.append(http_value(node.args[2], constants))
        return True, reaching_values(*values)

    def request_prepare_value(node: python_ast.AST, constants: ScopeState):
        if not (
            isinstance(node, python_ast.Call) and isinstance(node.func, python_ast.Attribute)
            and node.func.attr == "prepare" and not node.args and not node.keywords
        ):
            return False, None
        values = possible_expression_values(node.func.value, constants)
        prepared = []
        for marker in http_request_markers(values):
            if marker[1] != "requests.Request":
                continue
            url = marker[2]
            if isinstance(url, RequestURL):
                url = RequestURL(url, url.base_url, url.params, True)
            elif isinstance(url, str):
                url = RequestURL(url, url, prepared=True)
            prepared.append(("http-request", marker[1], url))
        if not prepared:
            return False, None
        unknown = [
            None for candidate in values
            if candidate not in http_request_markers(values) and not known_non_http_value(candidate)
        ]
        return True, reaching_values(*prepared, *unknown)

    def request_builder_value(node: python_ast.AST, constants: ScopeState):
        if not isinstance(node, python_ast.Call):
            return False, None
        constructors = []
        for marker in http_attribute(node.func, constants):
            api = marker[2].rsplit(".", 1)[-1] if marker[2] else ""
            receiver_offset = 1 if marker[0] == "http-unbound-method" else 0
            if api == "prepare_request" and marker[1] in {"requests.Session", "requests.sessions.Session"}:
                constructors.append(("requests.Request", receiver_offset, {"request"}, True))
            elif api == "build_request" and marker[1] in {"httpx.Client", "httpx.AsyncClient"}:
                constructors.append(("httpx.Request", receiver_offset + 1, {"url"}, False))
        if not constructors:
            return False, None
        built_requests = []
        for constructor, index, keyword_names, request_objects in constructors:
            arguments, unknown_arguments = expanded_keyword_arguments(node, constants, keyword_names, request_objects)
            if not arguments:
                if index < len(node.args):
                    arguments = expression_arguments(node.args[index], constants, request_objects)
                else:
                    arguments = unknown_arguments
            if constructor == "requests.Request":
                defaults = http_receiver_parameter_defaults(node, index, constants).get("requests", (False, [None]))
                if defaults[0]:
                    prepared_arguments = []
                    for value, expression in arguments:
                        if isinstance(value, RequestURL):
                            base = value.base_url
                            call_present, call_alternatives = value.params or (False, [None])
                        else:
                            base = value
                            call_present, call_alternatives = False, [None]
                        resolved_arguments = urls_with_params(
                            [(base, expression)], call_present, list(call_alternatives), ["requests"], {"requests": defaults},
                        )
                        for resolved, resolved_expression in resolved_arguments:
                            prepared_arguments.append((RequestURL(resolved, resolved, prepared=True) if isinstance(resolved, str) else resolved, resolved_expression))
                    arguments = prepared_arguments
            elif constructor == "httpx.Request":
                present, alternatives = parameter_argument(node, constants)
                defaults = http_receiver_parameter_defaults(node, index - 1, constants)
                arguments = urls_with_params(arguments, present, alternatives, ["httpx"], defaults, client_request=True)
            built_requests.extend(("http-request", constructor, value) for value, _ in arguments)
        return True, reaching_values(*built_requests) if built_requests else non_http_value

    def httpx_url_value(node: python_ast.AST, constants: ScopeState):
        if not (
            isinstance(node, python_ast.Call) and python_ast.unparse(node.func) == "httpx.URL"
            and len(node.args) == 1 and not node.keywords
        ):
            return False, None
        arguments = expression_arguments(node.args[0], constants)
        return True, reaching_values(*(value for value, _ in arguments))

    def import_value(node: python_ast.AST, constants: ScopeState):
        if not (
            isinstance(node, python_ast.Call) and isinstance(node.func, python_ast.Name)
            and node.func.id == "__import__" and not potentially_shadowed_builtin(node.func.id, constants)
            and node.args and len(node.args) <= 5
            and not any(isinstance(argument, python_ast.Starred) for argument in node.args)
            and all(keyword.arg is not None for keyword in node.keywords)
        ):
            return False, None
        module, _ = _python_expression(node.args[0], constants)
        if module not in http_import_namespaces:
            return False, None
        keywords = {keyword.arg: keyword.value for keyword in node.keywords if keyword.arg is not None}
        level_node = node.args[4] if len(node.args) > 4 else keywords.get("level")
        if level_node is not None:
            try:
                if python_ast.literal_eval(level_node) != 0:
                    return False, None
            except (ValueError, TypeError, SyntaxError):
                return False, None
        fromlist_node = node.args[3] if len(node.args) > 3 else keywords.get("fromlist")
        root = module.split(".", 1)[0]
        root_marker = ("http-alias", root, "")
        module_marker = ("http-alias", module, "")
        if fromlist_node is None:
            return True, root_marker
        try:
            fromlist = python_ast.literal_eval(fromlist_node)
        except (ValueError, TypeError, SyntaxError):
            return True, reaching_values(root_marker, module_marker)
        return True, module_marker if fromlist else root_marker

    def import_module_value(node: python_ast.AST, constants: ScopeState):
        if not (
            isinstance(node, python_ast.Call) and 1 <= len(node.args) <= 2
            and not any(isinstance(argument, python_ast.Starred) for argument in node.args)
            and all(keyword.arg in {"package"} for keyword in node.keywords)
        ):
            return False, None
        markers = http_attribute(node.func, constants)
        if not any(marker[0] == "http-alias" and marker[1] == "importlib" and marker[2] == "import_module" for marker in markers):
            return False, None
        module, _ = _python_expression(node.args[0], constants)
        if module not in http_import_namespaces:
            return True, None
        return True, ("http-alias", module, "")

    def huggingface_import_value(node: python_ast.AST, constants: ScopeState) -> set[tuple[str, str, str]]:
        if not isinstance(node, python_ast.Call) or not node.args:
            return set()
        if isinstance(node.func, python_ast.Name) and node.func.id == "__import__" and not potentially_shadowed_builtin("__import__", constants):
            if len(node.args) > 5 or any(isinstance(argument, python_ast.Starred) for argument in node.args):
                return set()
            dynamic_import = True
        elif 1 <= len(node.args) <= 2 and not any(isinstance(argument, python_ast.Starred) for argument in node.args):
            dynamic_import = False
            markers = http_attribute(node.func, constants)
            if not any(marker[0] == "http-alias" and marker[1] == "importlib" and marker[2] == "import_module" for marker in markers):
                return set()
        else:
            return set()
        module, _ = _python_expression(node.args[0], constants)
        if module not in huggingface_namespaces:
            return set()
        root = module.split(".", 1)[0]
        if not dynamic_import:
            return {("hf-namespace", module, "")}
        keywords = {keyword.arg: keyword.value for keyword in node.keywords if keyword.arg is not None}
        level_node = node.args[4] if len(node.args) > 4 else keywords.get("level")
        if level_node is not None:
            try:
                if python_ast.literal_eval(level_node) != 0:
                    return set()
            except (ValueError, TypeError, SyntaxError):
                return set()
        fromlist_node = node.args[3] if len(node.args) > 3 else keywords.get("fromlist")
        if fromlist_node is None:
            return {("hf-namespace", root, "")}
        try:
            fromlist = python_ast.literal_eval(fromlist_node)
        except (ValueError, TypeError, SyntaxError):
            return {("hf-namespace", root, ""), ("hf-namespace", module, "")}
        return {("hf-namespace", module if fromlist else root, "")}

    def environment_get_value(node: python_ast.AST, constants: ScopeState):
        if not (
            isinstance(node, python_ast.Call) and python_ast.unparse(node.func) in {"os.environ.get", "os.getenv"}
            and 1 <= len(node.args) <= 2 and not node.keywords
            and not any(isinstance(argument, python_ast.Starred) for argument in node.args)
        ):
            return False, None
        if len(node.args) == 1:
            return True, None
        return True, reaching_values(None, http_value(node.args[1], constants))

    def partial_value(node: python_ast.AST, constants: ScopeState):
        if not isinstance(node, python_ast.Call) or not node.args:
            return False, None
        markers = http_attribute(node.func, constants)
        if not any(marker[0] == "http-alias" and marker[1] == "functools" and marker[2] == "partial" for marker in markers):
            return False, None
        function_node = node.args[0]
        function = http_value(function_node, constants)
        arguments = []
        keywords = []
        open_expression = None
        for argument in node.args[1:]:
            if isinstance(argument, python_ast.Starred):
                open_expression = python_ast.unparse(argument)
                continue
            arguments.append((tracked_value(argument, constants), python_ast.unparse(argument), argument))
        for keyword in node.keywords:
            if keyword.arg is not None:
                keywords.append((keyword.arg, tracked_value(keyword.value, constants), python_ast.unparse(keyword.value), keyword.value))
                continue
            expansion = http_value(keyword.value, constants)
            for candidate in value_possibilities(expansion):
                if not isinstance(candidate, MappingValue):
                    open_expression = "**" + python_ast.unparse(keyword.value)
                    continue
                for key, value, expression in candidate.entries:
                    if isinstance(key, str):
                        keywords.append((key, value, expression, None))
                if candidate.open or candidate.open_keys:
                    open_expression = "**" + python_ast.unparse(keyword.value)
        value = PartialValue(
            function, python_ast.unparse(function_node), function_node,
            arguments, keywords, open_expression,
        )
        return True, value

    def partial_invocation(node, partial, constants):
        function = EvaluatedExpression(partial.function, partial.function_expression, partial.function_origin)
        arguments = [EvaluatedExpression(value, expression, origin) for value, expression, origin in partial.arguments]
        invocation_keyword_names = {keyword.arg for keyword in node.keywords if keyword.arg is not None}
        for keyword in node.keywords:
            if keyword.arg is not None:
                continue
            mapping_candidates = [
                candidate for candidate in value_possibilities(http_value(keyword.value, constants))
                if isinstance(candidate, MappingValue)
            ]
            candidate_keys = {key for candidate in mapping_candidates for key, _, _ in candidate.entries if isinstance(key, str)}
            for key in candidate_keys:
                if all(key in {entry_key for entry_key, _, _ in candidate.entries} for candidate in mapping_candidates):
                    invocation_keyword_names.add(key)
        keywords = [
            python_ast.keyword(arg=name, value=EvaluatedExpression(value, expression, origin))
            for name, value, expression, origin in partial.keywords if name not in invocation_keyword_names
        ]
        if partial.open_expression and partial.open_expression.startswith("**"):
            keywords.append(python_ast.keyword(
                arg=None, value=EvaluatedExpression(None, partial.open_expression[2:], None),
            ))
        synthetic = python_ast.Call(
            func=function,
            args=[*arguments, *node.args],
            keywords=[*keywords, *node.keywords],
        )
        synthetic.partial_invocation = True
        return synthetic

    def http_value(node: python_ast.AST, constants: ScopeState, partial_depth=0) -> Any:
        if isinstance(node, EvaluatedExpression):
            return node.value
        if isinstance(node, python_ast.Constant) and not isinstance(node.value, str):
            return LiteralValue(node.value)
        if isinstance(node, python_ast.NamedExpr):
            return name_value(node.target, constants)
        if isinstance(node, (python_ast.IfExp, python_ast.BoolOp)):
            alternatives = (node.body, node.orelse) if isinstance(node, python_ast.IfExp) else node.values
            return reaching_values(*(http_value(alternative, constants) for alternative in alternatives))
        if isinstance(node, python_ast.Lambda):
            return "python-callable", node, ""
        if isinstance(node, python_ast.Call):
            huggingface_imports = huggingface_import_value(node, constants)
            if huggingface_imports:
                return reaching_values(*huggingface_imports)
        if isinstance(node, python_ast.Call) and isinstance(node.func, python_ast.Attribute) and python_ast.unparse(node.func) in {*supported_constructors, *request_constructors} and known_non_http_expression(node.func.value, constants):
            return non_http_value
        function_value = http_value(node.func, constants) if isinstance(node, python_ast.Call) else None
        partials = partial_value_markers(function_value)
        partial_results = []
        if partials:
            _fail(partial_depth < 16, f"nested Python partial analysis did not converge for {path}:{getattr(node, 'lineno', 0)}")
            for partial in sorted(partials, key=repr):
                synthetic = partial_invocation(node, partial, constants)
                partial_results.append(http_value(synthetic, constants, partial_depth + 1))
                if partial.open_expression and not partial.open_expression.startswith("**"):
                    partial_results.append(None)
        constructors = http_constructor(node, constants)
        if constructors or partial_results:
            values = [*constructors, *partial_results]
            if any(python_value_marker(candidate, "python-callable") for candidate in value_possibilities(function_value)):
                handled, local_value = local_call_value(
                    node, constants, http_constructor_references(node.func, constants) | partials,
                )
                if handled:
                    values.append(local_value)
            return reaching_values(*values)
        if isinstance(node, python_ast.Name):
            value = name_value(node, constants)
            markers = http_named_markers(node, constants)
            if markers:
                raw_markers = reaching_http_markers(value)
                remaining = [candidate for candidate in value_possibilities(value) if candidate not in raw_markers]
                return reaching_values(*markers, *remaining)
            if isinstance(value, (ReachingValues, ReferenceValue)) or has_non_http_marker(value) or has_structured_marker(value) or has_python_marker(value) or huggingface_value_markers(value) or http_request_markers(value) or partial_value_markers(value):
                return value
        elif isinstance(node, python_ast.Attribute):
            found, stored = read_location_values(location_for(node, constants), constants)
            if found:
                return stored
            huggingface_markers = huggingface_expression_markers(node, constants)
            if huggingface_markers:
                return reaching_values(*huggingface_markers)
            constructors = http_constructor_attribute(node, constants)
            if constructors:
                return reaching_values(*constructors)
            markers = http_attribute(node, constants)
            if not markers and node.attr in http_methods and http_fallback_receiver(node.value, constants, node.attr):
                instances = [
                    candidate for candidate in possible_expression_values(node.value, constants)
                    if python_value_marker(candidate, "python-instance")
                ]
                return reaching_values(("http-alias", stream_fallback_namespace(node.value, constants), node.attr), *instances)
            if markers:
                if node.attr == "stream" and isinstance(node.value, (python_ast.Name, python_ast.IfExp, python_ast.BoolOp)) and any(value is None for value in possible_expression_values(node.value, constants)):
                    return reaching_values(None, *markers)
                return reaching_values(*markers)
        elif isinstance(node, python_ast.Subscript):
            return subscript_value(node, constants)
        elif isinstance(node, python_ast.Dict):
            return dictionary_value(node, constants)
        elif isinstance(node, (python_ast.List, python_ast.Tuple, python_ast.Set)):
            return sequence_value(node, constants)
        for handler in (sequence_conversion_value, getattr_value, request_prepare_value, request_builder_value, httpx_url_value, import_value, import_module_value, environment_get_value, partial_value):
            handled, value = handler(node, constants)
            if handled:
                return value
        handled, value = local_call_value(node, constants)
        if handled:
            return value
        if isinstance(node, python_ast.Call) and isinstance(node.func, python_ast.Name):
            instances = []
            for candidate in value_possibilities(constants.get(node.func.id)):
                if python_value_marker(candidate, "python-class"):
                    instances.append(("python-instance", candidate[1], ""))
                else:
                    instances.append(None)
            if any(python_value_marker(candidate, "python-instance") for candidate in instances):
                return reaching_values(*instances)
        if definite_non_http_expression(node, constants):
            return non_http_value
        return _python_expression(node, constants)[0]

    def possible_expression_values(node: python_ast.AST, constants: ScopeState) -> set[Any]:
        if isinstance(node, EvaluatedExpression):
            return value_possibilities(live_value(node.value, constants))
        if isinstance(node, python_ast.Constant):
            return value_possibilities(http_value(node, constants))
        if isinstance(node, python_ast.NamedExpr):
            return value_possibilities(http_value(node, constants))
        if isinstance(node, (python_ast.IfExp, python_ast.BoolOp)):
            alternatives = (node.body, node.orelse) if isinstance(node, python_ast.IfExp) else node.values
            return set().union(*(possible_expression_values(alternative, constants) for alternative in alternatives))
        if isinstance(node, python_ast.Name):
            return value_possibilities(live_value(name_value(node, constants), constants))
        if isinstance(node, python_ast.Attribute):
            found, stored = read_location_values(location_for(node, constants), constants)
            if found:
                return value_possibilities(live_value(stored, constants))
        if isinstance(node, (python_ast.Call, python_ast.Dict, python_ast.List, python_ast.Tuple, python_ast.Set, python_ast.Subscript)):
            return value_possibilities(live_value(http_value(node, constants), constants))
        value, _ = _python_expression(node, constants)
        return {value}

    def value_arguments(value, expression, request_objects=False):
        possibilities = value if isinstance(value, (set, frozenset)) else value_possibilities(value)
        candidates = sorted(possibilities, key=repr)
        arguments = []
        for candidate in candidates:
            if python_value_marker(candidate, "http-request"):
                arguments.append((candidate[2], expression))
            elif request_objects and known_non_http_value(candidate):
                continue
            elif isinstance(candidate, str) and not request_objects:
                arguments.append((candidate, expression))
            else:
                arguments.append((None, expression))
        return list(dict.fromkeys(arguments))

    def expression_arguments(node: python_ast.AST, constants: ScopeState, request_objects=False):
        expression = expression_text(node)
        if isinstance(node, python_ast.BinOp) and isinstance(node.op, python_ast.Add):
            arguments = []
            for left, _ in expression_arguments(node.left, constants):
                for right, _ in expression_arguments(node.right, constants):
                    arguments.append((left + right if left is not None and right is not None else None, expression))
            return list(dict.fromkeys(arguments))
        return value_arguments(possible_expression_values(node, constants), expression, request_objects)

    def receiver_compatibility(node: python_ast.AST, constants: ScopeState) -> bool | None:
        if isinstance(node, (python_ast.IfExp, python_ast.BoolOp)):
            alternatives = (node.body, node.orelse) if isinstance(node, python_ast.IfExp) else node.values
            compatibilities = [receiver_compatibility(alternative, constants) for alternative in alternatives]
            return compatibilities[0] if all(value == compatibilities[0] for value in compatibilities) else None
        values = possible_expression_values(node, constants)
        if values and all(isinstance(value, tuple) and len(value) == 3 and value[0] == "http-alias" and value[1] in supported_constructors and not value[2] for value in values):
            return True
        if values and all(known_non_http_value(value) for value in values):
            return False
        if not isinstance(node, (python_ast.Name, python_ast.IfExp)):
            markers = http_attribute(node, constants)
            if markers and all(marker[0] == "http-alias" and marker[1] in supported_constructors and not marker[2] for marker in markers):
                return True
        if isinstance(node, (python_ast.Constant, python_ast.List, python_ast.Tuple, python_ast.Dict, python_ast.Set)):
            return False
        return None

    def expanded_keyword_arguments(node: python_ast.Call, constants: ScopeState, names: set[str], request_objects=False, include_empty=False):
        explicit = []
        expanded = []
        unknown = []
        empty_alternative = False
        for keyword in node.keywords:
            if keyword.arg is not None:
                if keyword.arg in names:
                    explicit.extend(expression_arguments(keyword.value, constants, request_objects))
                continue
            expression = "**" + expression_text(keyword.value)
            expansion = http_value(keyword.value, constants)
            candidate_expanded = []
            candidate_unknown = []
            for candidate in value_possibilities(expansion):
                if not isinstance(candidate, MappingValue):
                    candidate_unknown.append((None, expression))
                    continue
                matches = [
                    match
                    for key, value, value_expression in candidate.entries if key in names
                    for match in value_arguments(value, value_expression, request_objects)
                ]
                matched_keys = {key for key, _, _ in candidate.entries if key in names}
                if matches:
                    candidate_expanded.extend(matches)
                    if matched_keys & candidate.open_keys:
                        candidate_expanded.append((None, expression))
                elif candidate.open:
                    candidate_unknown.append((None, expression))
                else:
                    empty_alternative = True
            if candidate_expanded:
                expanded.extend([*candidate_expanded, *candidate_unknown])
            else:
                unknown.extend(candidate_unknown)
        if include_empty and empty_alternative and not explicit:
            expanded.append((no_expansion, ""))
        if explicit:
            if getattr(node, "partial_invocation", False):
                return list(dict.fromkeys([*explicit, *expanded, *unknown])), []
            return list(dict.fromkeys(explicit)), []
        if expanded:
            return list(dict.fromkeys(expanded)), []
        return [], list(dict.fromkeys(unknown))

    def http_receiver_parameter_defaults(node, receiver_offset, constants):
        if receiver_offset and node.args:
            receiver = node.args[0]
        elif isinstance(node.func, python_ast.Attribute):
            receiver = node.func.value
        else:
            states = {}
            for candidate in possible_expression_values(node.func, constants):
                if not isinstance(candidate, BoundMethodValue):
                    continue
                for style, (present, alternatives) in candidate.defaults.items():
                    previous_present, previous_alternatives = states.get(style, (False, []))
                    states[style] = (previous_present or present, [*previous_alternatives, *alternatives])
                for location in candidate.receiver_locations:
                    scope, name, path = location
                    params_location = abstract_location(scope, name, (*path, ("attribute", "params")))
                    found, stored = read_location_values({params_location}, constants)
                    if found:
                        style = "httpx" if candidate[1] in {"httpx.Client", "httpx.AsyncClient"} else "requests"
                        states[style] = (True, params_alternatives(stored))
            return states
        states = {}
        for candidate in possible_expression_values(receiver, constants):
            if not isinstance(candidate, ClientValue):
                continue
            style = "httpx" if candidate[1] in {"httpx.Client", "httpx.AsyncClient"} else "requests"
            present, alternatives = candidate.params or (False, [None])
            previous_present, previous_alternatives = states.get(style, (False, []))
            states[style] = (previous_present or present, [*previous_alternatives, *alternatives])
        if isinstance(receiver, python_ast.AST):
            params_node = python_ast.Attribute(value=receiver, attr="params", ctx=python_ast.Load())
            found, stored = read_location_values(location_for(params_node, constants), constants)
            if found:
                for candidate in possible_expression_values(receiver, constants):
                    if isinstance(candidate, ClientValue):
                        style = "httpx" if candidate[1] in {"httpx.Client", "httpx.AsyncClient"} else "requests"
                        states[style] = (True, params_alternatives(stored))
        return states

    def http_parameter_styles(node, constants):
        styles = set()
        urllib_only = False
        for marker in http_attribute(node.func, constants):
            if marker[1] == "requests" or marker[1].startswith("requests."):
                styles.add("requests")
            elif marker[1] == "httpx" or marker[1].startswith("httpx."):
                styles.add("httpx")
            elif marker[1] == "urllib" or marker[1].startswith("urllib."):
                urllib_only = True
        return styles or (set() if urllib_only else {"requests"})

    def resolution_nodes(scope):
        nodes = []
        for call, record in local_calls.items():
            if any(target in deferred and deferred[target]["scope"] is scope for target in record["targets"]):
                nodes.append(call)
        return sorted(nodes, key=lambda node: (node.lineno, node.col_offset))

    def store_http_download(target, expression, value, outer_nodes):
        for outer in outer_nodes or [None]:
            line = outer.lineno if outer is not None else target.lineno
            column = outer.col_offset if outer is not None else target.col_offset
            resolution_key = f"{path}:http:{line}:{column}:{expression}"
            download_results[(target, "http", expression, value, resolution_key)] = {
                "url": value, "expression": expression, "offset": (line, column),
                "resolution_key": resolution_key,
            }

    def hf_resolution_context(api, target, expression, revision_expression, revision, outer_nodes):
        for outer in outer_nodes or [None]:
            line = outer.lineno if outer is not None else target.lineno
            column = outer.col_offset if outer is not None else target.col_offset
            resolution_key = f"{path}:{api}:{line}:{column}:{expression}:{revision_expression}"
            resolved_revision = revision or (resolved_revisions or {}).get(resolution_key)
            yield resolution_key, resolved_revision, line, column

    def emit_call(node: python_ast.Call, constants: ScopeState, result_node=None, partial_depth=0) -> None:
        target = result_node or node
        outer_nodes = resolution_nodes(constants.scope)
        if result_node is None:
            load_results.pop(target, None)
            for key in list(download_results):
                if key[0] is target:
                    download_results.pop(key)
        function_value = http_value(node.func, constants)
        partials = partial_value_markers(function_value)
        if partials:
            _fail(partial_depth < 16, f"nested Python partial analysis did not converge for {path}:{target.lineno}")
            for partial in sorted(partials, key=repr):
                if partial.open_expression:
                    huggingface_markers = {
                        marker for marker in huggingface_value_markers(partial.function)
                        if marker[0] == "hf-callable"
                    }
                    if huggingface_markers:
                        function = EvaluatedExpression(partial.function, partial.function_expression, partial.function_origin)
                        arguments = [EvaluatedExpression(value, expression, origin) for value, expression, origin in partial.arguments]
                        keywords = [
                            python_ast.keyword(arg=name, value=EvaluatedExpression(value, expression, origin))
                            for name, value, expression, origin in partial.keywords
                        ]
                        if partial.open_expression.startswith("**"):
                            keywords.append(python_ast.keyword(
                                arg=None,
                                value=EvaluatedExpression(None, partial.open_expression[2:], None),
                            ))
                        synthetic = python_ast.Call(
                            func=function,
                            args=[*arguments, *node.args],
                            keywords=[*keywords, *node.keywords],
                        )
                        emit_call(synthetic, constants, target, partial_depth + 1)
                    else:
                        expression = partial.open_expression
                        store_http_download(target, expression, None, outer_nodes)
                    if huggingface_markers:
                        continue
                synthetic = partial_invocation(node, partial, constants)
                emit_call(synthetic, constants, target, partial_depth + 1)
            if len(partials) == len(value_possibilities(function_value)):
                return
        if not (node.args or node.keywords):
            syntactic_api = expression_text(node.func).rsplit(".", 1)[-1]
            if syntactic_api not in huggingface_apis and not huggingface_callable_markers(node.func, constants):
                return
        name = expression_text(node.func)
        if name.endswith("CDLL") and node.args:
            load_results[target] = ((target.lineno, target.col_offset), expression_text(node.args[0]))
        http_apis = http_call(node, constants)
        positional_methods = set()
        positional_urls = set()
        for http_api, receiver_offset in http_apis:
            if http_api not in method_first_apis or len(node.args) <= receiver_offset + 1:
                continue
            method = node.args[receiver_offset]
            method_values = possible_expression_values(method, constants)
            has_url = any(known_http_url(value) for value in method_values)
            has_method = any(valid_http_method(value) for value in method_values)
            has_string = any(isinstance(value, str) for value in method_values)
            if has_url and not has_method:
                positional_urls.add(receiver_offset)
            if not has_url and ((not has_string and http_method_name(method)) or (method_values and all(valid_http_method(value) for value in method_values))):
                positional_methods.add(receiver_offset)
        ambiguous_url_first = set()
        for http_api, receiver_offset in http_apis:
            if http_api != url_first_stream_api or len(node.args) <= receiver_offset + 1:
                continue
            first_values = possible_expression_values(node.args[receiver_offset], constants)
            second_values = possible_expression_values(node.args[receiver_offset + 1], constants)
            if (
                not any(valid_http_method(value) for value in first_values)
                and not any(known_http_url(value) for value in first_values)
                and any(known_http_url(value) for value in second_values)
            ):
                ambiguous_url_first.add(receiver_offset)
        clear_receivers = set()
        incompatible_receivers = set()
        for http_api, receiver_offset in http_apis:
            if not receiver_offset or len(node.args) <= receiver_offset + (1 if http_api in method_first_apis else 0):
                continue
            compatibility = receiver_compatibility(node.args[0], constants)
            if compatibility is True:
                clear_receivers.add(receiver_offset)
            elif compatibility is False:
                incompatible_receivers.add(receiver_offset)
        for http_api, receiver_offset in sorted(http_apis):
            if clear_receivers and receiver_offset not in clear_receivers:
                continue
            if receiver_offset in incompatible_receivers:
                continue
            if http_api in method_first_apis and receiver_offset in positional_urls:
                continue
            if http_api in method_first_apis and positional_methods and receiver_offset not in positional_methods:
                continue
            if (
                http_api not in method_first_apis and receiver_offset in positional_methods
                and not (http_api == url_first_stream_api and receiver_offset in ambiguous_url_first)
            ):
                continue
            index = (1 if http_api in method_first_apis else 0) + receiver_offset
            request_objects = http_api == "send"
            keyword_names = {"request"} if request_objects else {"url", "uri", "fullurl"} if http_api == "open" else {"url", "uri"}
            arguments, unknown_arguments = expanded_keyword_arguments(node, constants, keyword_names, request_objects, include_empty=True)
            if any(value is no_expansion for value, _ in arguments):
                arguments = [(value, expression) for value, expression in arguments if value is not no_expansion]
                if 0 <= index < len(node.args):
                    arguments.extend(expression_arguments(node.args[index], constants, request_objects))
            if not arguments:
                if 0 <= index < len(node.args):
                    arguments = expression_arguments(node.args[index], constants, request_objects)
                else:
                    arguments = unknown_arguments
            if (
                http_api not in method_first_apis and index == receiver_offset
                and any(candidate_api in method_first_apis for candidate_api, _ in http_apis)
            ):
                arguments = [(value, expression) for value, expression in arguments if not valid_http_method(value)]
            if not request_objects:
                present, alternatives = parameter_argument(node, constants)
                arguments = urls_with_params(
                    arguments, present, alternatives, list(http_parameter_styles(node, constants)),
                    http_receiver_parameter_defaults(node, receiver_offset, constants), client_request=True,
                )
            for value, expression in arguments:
                store_http_download(target, expression, value, outer_nodes)
        syntactic_api = name.rsplit(".", 1)[-1]
        hf_apis = {marker[2] for marker in huggingface_callable_markers(node.func, constants)}
        if syntactic_api in huggingface_apis:
            hf_apis.add(syntactic_api)
        if not hf_apis:
            return

        def explicit_argument(names, index):
            for keyword in node.keywords:
                if keyword.arg in names:
                    return keyword.value
            if 0 <= index < len(node.args):
                return node.args[index]
            return None

        def alternative_argument(names, index, class_attributes=False):
            explicit = explicit_argument(names, index)
            if explicit is not None:
                arguments = expression_arguments(explicit, constants)
                if getattr(node, "partial_invocation", False):
                    expanded, unknown = expanded_keyword_arguments(node, constants, names)
                    arguments = list(dict.fromkeys([*arguments, *expanded, *unknown]))
            else:
                arguments, unknown = expanded_keyword_arguments(node, constants, names)
                if arguments:
                    pass
                elif unknown:
                    arguments = unknown
                else:
                    arguments = [(None, "")]
            if class_attributes and isinstance(explicit, python_ast.Attribute) and all(value is None for value, _ in arguments):
                class_name = explicit.value.id if isinstance(explicit.value, python_ast.Name) and explicit.value.id not in {"self", "cls"} else None
                values = sorted({
                    value for owner, value in class_attribute_values.get(explicit.attr, set())
                    if class_name is None or owner == class_name
                })
                if values:
                    return [(value, expression_text(explicit)) for value in values]
            return arguments

        def scalar_argument(names, index, label):
            explicit = explicit_argument(names, index)
            if explicit is not None and not isinstance(explicit, EvaluatedExpression):
                return _python_expression(explicit, constants)
            if explicit is not None:
                arguments, unknown = expression_arguments(explicit, constants), []
            else:
                arguments, unknown = expanded_keyword_arguments(node, constants, names)
            if arguments:
                values = list(dict.fromkeys(value for value, _ in arguments if value is not None))
                unresolved = [expression for value, expression in arguments if value is None]
                if unresolved:
                    expression = unresolved[0]
                    _fail(not values, f"conflicting static and unresolved Hugging Face {label} for {path}:{expression}")
                    return None, expression
                if len(values) == 1:
                    return values[0], arguments[0][1]
                return None, arguments[0][1]
            if unknown:
                return None, unknown[0][1]
            return None, ""

        packaged_dataset_builders = {
            "arrow", "audiofolder", "conll", "csv", "eval", "fasta", "fastq", "genbank", "harbor", "hdf5",
            "iceberg", "imagefolder", "json", "lance", "meshfolder", "mmcif", "niftifolder", "pandas", "parquet",
            "pdb", "pdffolder", "sql", "text", "tsfile", "videofolder", "vortex", "webdataset", "xml",
        }

        def has_open_keyword_mapping(node):
            return bool(getattr(node, "partial_invocation", False) and any(
                not isinstance(candidate, MappingValue) or candidate.open or candidate.open_keys
                for keyword in node.keywords if keyword.arg is None
                for candidate in value_possibilities(http_value(keyword.value, constants))
            ))

        def structured_argument(names, index):
            explicit = explicit_argument(names, index)
            if explicit is not None:
                values = [(http_value(explicit, constants), expression_text(explicit))]
                if has_open_keyword_mapping(node):
                    values.extend(
                        (None, "**" + expression_text(keyword.value))
                        for keyword in node.keywords if keyword.arg is None
                    )
                return values
            values = []
            for keyword in node.keywords:
                if keyword.arg is not None:
                    continue
                expression = "**" + expression_text(keyword.value)
                for candidate in value_possibilities(http_value(keyword.value, constants)):
                    if not isinstance(candidate, MappingValue):
                        values.append((None, expression))
                        continue
                    matched_keys = {key for key, _, _ in candidate.entries if key in names}
                    values.extend((value, value_expression) for key, value, value_expression in candidate.entries if key in names)
                    if matched_keys & candidate.open_keys or not matched_keys and candidate.open:
                        values.append((None, expression))
            return values or [(None, "")]

        def hf_data_file_identity(value, expression, resolution_key):
            location = value.removeprefix("hf://")
            prefix = ""
            repo_type = "model"
            first, separator, remainder = location.partition("/")
            if separator and first in {"datasets", "models", "spaces", "kernels"}:
                location = remainder
                prefix = {"datasets": "datasets/", "models": "", "spaces": "spaces/", "kernels": "kernels/"}[first]
                repo_type = {"datasets": "dataset", "models": "model", "spaces": "space", "kernels": "kernel"}[first]
            _fail(not location.startswith("buckets/"), f"unsupported Hugging Face bucket data-file URI for {path}:{expression}")
            parts = location.split("/", 2)
            _fail(len(parts) == 3 and all(parts), f"invalid Hugging Face data-file URI for {path}:{expression}")
            namespace, repository, path_in_repo = parts
            repository, separator, revision = repository.partition("@")
            revision = unquote(revision) if separator else None
            resolved_revision = revision or (resolved_revisions or {}).get(resolution_key)
            url = None
            if resolved_revision:
                url = f"https://huggingface.co/{prefix}{namespace}/{repository}/resolve/{quote(resolved_revision, safe='')}/{quote(path_in_repo)}"
            return url, resolved_revision, repo_type, path_in_repo

        def emit_data_files():
            def emit_data_file(url, expression, element_path, revision=None, repo_type=None, filename=None, hf_uri=False, collection_open=False):
                resolution_key = f"{path}:load_dataset-data-file:{target.lineno}:{target.col_offset}:{expression}{element_path}"
                record = {
                    "url": url, "expression": expression, "offset": (target.lineno, target.col_offset),
                    "resolution_key": resolution_key, "kind": "file", "api": "load_dataset", "data_file": True,
                    "element_path": element_path, "collection_open": collection_open,
                }
                if hf_uri:
                    record.update({
                        "revision": revision, "revision_expression": "", "repo_type": repo_type,
                        "filename": filename, "endpoint": "https://huggingface.co",
                        "repository_identity": f"{namespace}/{repository}",
                    })
                download_results[(target, "huggingface-data-file", expression, element_path, url, revision)] = record

            pending = [(value, expression, "") for value, expression in structured_argument({"data_files"}, -1)]
            while pending:
                value, expression, element_path = pending.pop(0)
                for candidate in value_possibilities(value):
                    if isinstance(candidate, str):
                        if candidate.startswith("hf://"):
                            expression = candidate
                            resolution_key = f"{path}:load_dataset-data-file:{target.lineno}:{target.col_offset}:{expression}{element_path}"
                            url, resolved_revision, repo_type, path_in_repo = hf_data_file_identity(candidate, expression, resolution_key)
                            emit_data_file(url, expression, element_path, resolved_revision, repo_type, path_in_repo, hf_uri=True)
                        elif known_http_url(candidate):
                            emit_data_file(candidate, candidate, element_path)
                    elif isinstance(candidate, MappingValue):
                        for key, entry_value, entry_expression in candidate.entries:
                            pending.append((entry_value, entry_expression, f"{element_path}[{key!r}]"))
                        if candidate.open:
                            pending.append((None, expression, element_path + "[*]"))
                    elif isinstance(candidate, SequenceValue):
                        for index, element in enumerate(candidate.elements):
                            pending.append((element, expression, f"{element_path}[{index}]"))
                        if candidate.open:
                            pending.append((None, expression, element_path + "[*]"))
                    elif expression:
                        emit_data_file(None, expression, element_path, collection_open=not element_path or element_path.endswith("[*]"))

        for api in sorted(hf_apis):
            repository_names = {
                "load_dataset": {"path", "repo_id"},
                **{name: {"model_name"} for name in openclip_apis},
            }.get(api, {"repo_id", "model_id", "pretrained_model_name_or_path"})
            repositories = alternative_argument(repository_names, 0, class_attributes=True)
            if api == "load_dataset":
                emit_data_files()
                repositories = [item for item in repositories if item[0] not in packaged_dataset_builders]
            if all(repository and repository.startswith((".", "/")) for repository, _ in repositories):
                continue
            filenames = alternative_argument({"filename", "path"}, 1) if api == "hf_hub_download" else [(None, "")]
            subfolders = alternative_argument({"subfolder"}, -1) if api == "hf_hub_download" else [("", "")]
            subfolders = [(subfolder, expression) if expression else ("", expression) for subfolder, expression in subfolders]
            if any(subfolder is None and expression for subfolder, expression in subfolders):
                subfolders.insert(0, ("", ""))
            endpoints = alternative_argument({"endpoint"}, -1)
            endpoints = [(endpoint, expression) if expression else ("https://huggingface.co", expression) for endpoint, expression in endpoints]
            if any(endpoint is None and expression for endpoint, expression in endpoints):
                endpoints.insert(0, ("https://huggingface.co", ""))
            def emit_unresolved_openclip_model(expression, resolution_key):
                download_results[(target, "openclip-unresolved", api, expression, resolution_key)] = {
                    "url": None, "expression": expression, "offset": (target.lineno, target.col_offset),
                    "resolution_key": resolution_key, "kind": "openclip-local-model", "api": api,
                    "openclip_unresolved": True,
                }

            if api == "get_tokenizer":
                def openclip_non_string_revision_constructor(expression):
                    if isinstance(expression, EvaluatedExpression):
                        expression = expression.origin if isinstance(expression.origin, python_ast.AST) else expression.expression
                    if isinstance(expression, str):
                        if not expression:
                            return False
                        try:
                            expression = python_ast.parse(expression, mode="eval").body
                        except SyntaxError:
                            return False
                    if isinstance(expression, python_ast.NamedExpr):
                        return openclip_non_string_revision_constructor(expression.value)
                    if isinstance(expression, python_ast.IfExp):
                        return any(openclip_non_string_revision_constructor(item) for item in (expression.body, expression.orelse))
                    if isinstance(expression, python_ast.BoolOp):
                        return any(openclip_non_string_revision_constructor(item) for item in expression.values)
                    if not (
                        isinstance(expression, python_ast.Call) and isinstance(expression.func, python_ast.Name)
                        and expression.func.id in {"object", "type"}
                        and not potentially_shadowed_builtin(expression.func.id, constants)
                        and not expression.keywords
                    ):
                        return False
                    if expression.func.id == "object":
                        return not expression.args
                    return len(expression.args) == 1 and isinstance(expression.args[0], python_ast.Constant) and expression.args[0].value is None

                def openclip_caller_revision():
                    explicit = explicit_argument({"revision", "commit_hash", "commit"}, -1)
                    if explicit is not None:
                        if openclip_non_string_revision_constructor(explicit):
                            return None, expression_text(explicit), False
                        for candidate in possible_expression_values(explicit, constants):
                            if candidate == non_http_value or isinstance(candidate, (MappingValue, SequenceValue)) or isinstance(candidate, LiteralValue) and (not isinstance(candidate.value, str) or not candidate.value):
                                return None, expression_text(explicit), False
                    for keyword in node.keywords:
                        if keyword.arg is not None:
                            continue
                        expanded = live_value(http_value(keyword.value, constants), constants)
                        for mapping in value_possibilities(expanded):
                            if not isinstance(mapping, MappingValue):
                                continue
                            matches = [(value, value_expression) for key, value, value_expression in mapping.entries if key in {"revision", "commit_hash", "commit"}]
                            if any(openclip_non_string_revision_constructor(value_expression) for _, value_expression in matches):
                                return None, "**" + expression_text(keyword.value), False
                            for candidate in value_possibilities(live_value(reaching_values(*(value for value, _ in matches)), constants)):
                                if candidate == non_http_value or isinstance(candidate, (MappingValue, SequenceValue)) or isinstance(candidate, LiteralValue) and (not isinstance(candidate.value, str) or not candidate.value):
                                    return None, "**" + expression_text(keyword.value), False
                    revision, expression = scalar_argument({"revision", "commit_hash", "commit"}, -1, "revision")
                    return revision, expression, revision is None or bool(revision)

                def openclip_tokenizer_settings(config, repository, expression):
                    text_config = config.get("text_cfg", {})
                    tokenizer_source = text_config.get("hf_tokenizer_name")
                    if tokenizer_source is not None and not isinstance(tokenizer_source, str):
                        location = openclip_model_config_locations.get(repository, repository)
                        raise ParityError(f"invalid OpenCLIP tokenizer source for {path}:{expression} in {location}")
                    tokenizer_kwargs = text_config.get("tokenizer_kwargs", {})
                    config_revision_present = isinstance(tokenizer_kwargs, dict) and "revision" in tokenizer_kwargs
                    config_revision = tokenizer_kwargs.get("revision") if config_revision_present else None
                    return tokenizer_source, tokenizer_kwargs, config_revision_present, config_revision

                def emit_openclip_revision_validation(
                    expression, resolution_key, tokenizer_key, caller_revision, caller_revision_expression,
                    caller_revision_valid, config_revision_present, config_revision, tokenizer_kwargs,
                ):
                    if not caller_revision_valid:
                        tokenizer_revision = None
                    elif caller_revision:
                        tokenizer_revision = caller_revision
                    elif caller_revision_expression:
                        tokenizer_revision = (resolved_revisions or {}).get(tokenizer_key)
                    elif config_revision_present:
                        tokenizer_revision = config_revision
                    else:
                        tokenizer_revision = (resolved_revisions or {}).get(tokenizer_key)
                    download_results[(target, "huggingface", api, expression, "tokenizer", resolution_key, tokenizer_revision, None)] = {
                        "url": None, "expression": expression, "offset": (target.lineno, target.col_offset),
                        "revision": tokenizer_revision, "revision_expression": caller_revision_expression,
                        "resolution_key": tokenizer_key, "kind": "local-tokenizer-revision", "api": "AutoTokenizer.from_pretrained",
                        "repo_type": "model", "filename": None, "endpoint": None,
                        "repository_identity": None, "tokenizer": True, "local_tokenizer": True,
                        "config_resolution_key": resolution_key,
                        "openclip_local_config": True, "openclip_caller_revision_valid": caller_revision_valid,
                        "openclip_tokenizer_revision": config_revision,
                        "openclip_tokenizer_revision_present": config_revision_present,
                        "openclip_tokenizer_kwargs_valid": isinstance(tokenizer_kwargs, dict),
                    }

                def emit_openclip_siglip_vocab(expression, resolution_key, tokenizer_key, repository):
                    variant = "gemma" if "siglip2" in repository.lower() else "mc4" if "i18n" in repository.lower() else "c4-en"
                    vocab_url = {
                        "c4-en": "http://storage.googleapis.com/t5-data/vocabs/cc_en.32000/sentencepiece.model",
                        "mc4": "http://storage.googleapis.com/t5-data/vocabs/mc4.250000.100extra/sentencepiece.model",
                        "gemma": "https://storage.googleapis.com/big_vision/gemma_tokenizer.model",
                    }[variant]
                    download_results[(target, "siglip-tokenizer", api, expression, resolution_key, vocab_url)] = {
                        "url": vocab_url, "expression": expression, "offset": (target.lineno, target.col_offset),
                        "resolution_key": tokenizer_key + ":siglip-vocab", "kind": "file", "api": "SigLipTokenizer",
                        "filename": posixpath.basename(vocab_url), "openclip_local_config": True,
                        "config_resolution_key": resolution_key,
                    }

                for repository, expression in repositories:
                    resolution_key = f"{path}:{api}:{target.lineno}:{target.col_offset}:{expression}:"
                    tokenizer_key = resolution_key + ":tokenizer"
                    caller_revision, caller_revision_expression, caller_revision_valid = openclip_caller_revision()
                    if repository and repository.startswith("local-dir:"):
                        local_config = openclip_config_for_repository(repository)
                        if local_config is None:
                            emit_unresolved_openclip_model(expression, resolution_key)
                        else:
                            _, tokenizer_kwargs, config_revision_present, config_revision = openclip_tokenizer_settings(
                                local_config, repository, expression,
                            )
                            if caller_revision_expression or config_revision_present or not caller_revision_valid:
                                emit_openclip_revision_validation(
                                    expression, resolution_key, tokenizer_key, caller_revision, caller_revision_expression,
                                    caller_revision_valid, config_revision_present, config_revision, tokenizer_kwargs,
                                )
                        continue
                    if repository and repository.startswith((".", "/")):
                        continue
                    if repository and not repository.startswith("hf-hub:"):
                        local_config = registered_openclip_config(repository)
                        if local_config is not None:
                            resolution_key = resolution_key + "local:" + quote(repository, safe="") + ":"
                            tokenizer_key = resolution_key + ":tokenizer"
                            tokenizer_source, tokenizer_kwargs, config_revision_present, config_revision = openclip_tokenizer_settings(
                                local_config, repository, expression,
                            )
                            if tokenizer_source and not tokenizer_source.startswith((".", "/")):
                                if not caller_revision_valid:
                                    tokenizer_revision = None
                                elif caller_revision:
                                    tokenizer_revision = caller_revision
                                elif caller_revision_expression:
                                    tokenizer_revision = (resolved_revisions or {}).get(tokenizer_key)
                                elif config_revision_present:
                                    tokenizer_revision = config_revision
                                else:
                                    tokenizer_revision = (resolved_revisions or {}).get(tokenizer_key)
                                tokenizer_url = None
                                if tokenizer_revision:
                                    tokenizer_url = f"https://huggingface.co/{tokenizer_source}/tree/{quote(tokenizer_revision, safe='')}"
                                tokenizer_url = tokenizer_url or (resolved_urls or {}).get(tokenizer_key)
                                download_results[(target, "huggingface", api, expression, "tokenizer", resolution_key, tokenizer_revision, tokenizer_url)] = {
                                    "url": tokenizer_url, "expression": expression, "offset": (target.lineno, target.col_offset),
                                    "revision": tokenizer_revision, "revision_expression": caller_revision_expression,
                                    "resolution_key": tokenizer_key, "kind": "snapshot", "api": "AutoTokenizer.from_pretrained",
                                    "repo_type": "model", "filename": None, "endpoint": "https://huggingface.co",
                                    "repository_identity": tokenizer_source, "tokenizer": True,
                                    "openclip_local_config": True, "config_resolution_key": resolution_key,
                                    "openclip_tokenizer_revision": config_revision,
                                    "openclip_tokenizer_revision_present": config_revision_present,
                                    "openclip_tokenizer_kwargs_valid": isinstance(tokenizer_kwargs, dict),
                                    "openclip_caller_revision_valid": caller_revision_valid,
                                }
                            else:
                                if caller_revision_expression or config_revision_present or not caller_revision_valid:
                                    emit_openclip_revision_validation(
                                        expression, resolution_key, tokenizer_key, caller_revision, caller_revision_expression,
                                        caller_revision_valid, config_revision_present, config_revision, tokenizer_kwargs,
                                    )
                                if not tokenizer_source and "siglip" in repository.lower():
                                    emit_openclip_siglip_vocab(expression, resolution_key, tokenizer_key, repository)
                            continue
                        emit_unresolved_openclip_model(expression, resolution_key)
                        continue
                    repository_identity = repository.removeprefix("hf-hub:") if repository else None
                    config_revision = (resolved_revisions or {}).get(resolution_key)
                    tokenizer_revision = caller_revision if caller_revision_valid and caller_revision else None if not caller_revision_valid else (resolved_revisions or {}).get(tokenizer_key)
                    config_url = None
                    if repository_identity and config_revision:
                        config_url = f"https://huggingface.co/{repository_identity}/resolve/{quote(config_revision, safe='')}/open_clip_config.json"
                    config_url = config_url or (resolved_urls or {}).get(resolution_key)
                    download_results[(target, "huggingface", api, expression, "open_clip_config.json", config_revision, config_url)] = {
                        "url": config_url, "expression": expression, "offset": (target.lineno, target.col_offset),
                        "revision": config_revision, "revision_expression": "", "resolution_key": resolution_key,
                        "kind": "file", "api": api, "repo_type": "model", "filename": "open_clip_config.json",
                        "endpoint": "https://huggingface.co", "repository_identity": repository_identity,
                        "openclip_config": True, "config_resolution_key": resolution_key,
                    }
                    tokenizer_url = None
                    if repository_identity and tokenizer_revision:
                        tokenizer_url = f"https://huggingface.co/{repository_identity}/tree/{quote(tokenizer_revision, safe='')}"
                    tokenizer_url = tokenizer_url or (resolved_urls or {}).get(tokenizer_key)
                    download_results[(target, "huggingface", api, expression, "tokenizer", resolution_key, tokenizer_revision, tokenizer_url)] = {
                        "url": tokenizer_url, "expression": expression, "offset": (target.lineno, target.col_offset),
                        "revision": tokenizer_revision, "revision_expression": caller_revision_expression, "resolution_key": tokenizer_key,
                        "kind": "snapshot", "api": api, "repo_type": "model", "filename": None,
                        "endpoint": "https://huggingface.co", "repository_identity": repository_identity,
                        "tokenizer": True, "config_resolution_key": resolution_key,
                        "openclip_caller_revision_valid": caller_revision_valid,
                    }
                    if repository is None and not config_url:
                        emit_unresolved_openclip_model(expression, resolution_key)
                continue
            if api in openclip_apis:
                def openclip_option_values(names, default, presence=False):
                    explicit = explicit_argument(names, -1)
                    found = explicit is not None
                    candidates = []
                    if explicit is not None:
                        candidates.extend(value_possibilities(live_value(http_value(explicit, constants), constants)))
                    for keyword in node.keywords:
                        if keyword.arg is not None:
                            continue
                        expanded = live_value(http_value(keyword.value, constants), constants)
                        for candidate in value_possibilities(expanded):
                            if not isinstance(candidate, MappingValue):
                                found = True
                                candidates.append(None)
                                continue
                            matches = [value for key, value, _ in candidate.entries if key in names]
                            if matches:
                                found = True
                                candidates.extend(value_possibilities(live_value(reaching_values(*matches), constants)))
                            if candidate.open or candidate.open_keys.intersection(names):
                                found = True
                                candidates.append(None)
                    if not found:
                        return {default}
                    if has_open_keyword_mapping(node):
                        candidates.append(None)
                    values = set()
                    for candidate in candidates:
                        if candidate is None:
                            values.add(None)
                        elif isinstance(candidate, LiteralValue):
                            values.add(candidate.value is not None if presence else bool(candidate.value))
                        elif isinstance(candidate, str):
                            values.add(True if presence else bool(candidate))
                        elif isinstance(candidate, MappingValue):
                            values.add(None if candidate.open and not candidate.entries else bool(candidate.entries))
                        elif isinstance(candidate, SequenceValue):
                            values.add(None if candidate.open and not candidate.elements else bool(candidate.elements))
                        else:
                            values.add(None)
                    return values or {None}

                def openclip_option_present(names):
                    if explicit_argument(names, -1) is not None:
                        return True
                    present = False
                    open = False
                    for keyword in node.keywords:
                        if keyword.arg is not None:
                            continue
                        expanded = live_value(http_value(keyword.value, constants), constants)
                        for candidate in value_possibilities(expanded):
                            if not isinstance(candidate, MappingValue):
                                open = True
                                continue
                            if any(key in names for key, _, _ in candidate.entries):
                                present = True
                            if candidate.open or candidate.open_keys.intersection(names):
                                open = True
                    if present and open:
                        return None
                    if present:
                        return True
                    return None if open else False

                pretrained_text_options = openclip_option_values({"pretrained_text"}, True)
                pretrained_hf_presence = openclip_option_present({"pretrained_hf"})
                if pretrained_hf_presence is not False:
                    pretrained_hf_options = openclip_option_values({"pretrained_hf"}, True)
                    if pretrained_hf_presence is True:
                        pretrained_text_options = pretrained_hf_options
                    else:
                        pretrained_text_options = pretrained_text_options | pretrained_hf_options

                pretrained_sources = alternative_argument({"pretrained"}, 1)
                pretrained_node = explicit_argument({"pretrained"}, 1)
                local_pretrained_expression = isinstance(pretrained_node, python_ast.JoinedStr) and any(
                    isinstance(value, python_ast.Constant) and isinstance(value.value, str) and value.value.startswith((".", "/"))
                    for value in pretrained_node.values
                )
                load_weight_options = openclip_option_values({"load_weights"}, True)
                text_path_options = openclip_option_values({"pretrained_text_path"}, False, presence=True)
                for repository, expression in repositories:
                    if repository and repository.startswith((".", "/")):
                        continue
                    include_config = False
                    selected = False
                    unresolved = False
                    repository_identity = repository
                    checkpoint_candidates = set()
                    checkpoint = None
                    local_config = openclip_config_for_repository(repository) if repository and not repository.startswith("hf-hub:") else None
                    if repository is None:
                        include_config = True
                        selected = True
                        unresolved = True
                        checkpoint_candidates.update((True, None))
                    elif repository.startswith("local-dir:"):
                        checkpoint = openclip_checkpoint_in_dir(repository)
                        if checkpoint is None:
                            checkpoint_candidates.add(None)
                            unresolved = True
                        elif checkpoint is False:
                            checkpoint_candidates.add(False)
                        else:
                            checkpoint_candidates.add(True)
                        unresolved = unresolved or local_config is None
                    elif repository.startswith("hf-hub:"):
                        repository_identity = repository.removeprefix("hf-hub:")
                        include_config = True
                        selected = True
                        checkpoint_candidates.add(True)
                    else:
                        for pretrained, pretrained_expression in pretrained_sources:
                            if pretrained is None and pretrained_expression in {"", "None"}:
                                checkpoint_candidates.add(False)
                                continue
                            if local_pretrained_expression or pretrained and pretrained.startswith((".", "/")):
                                checkpoint_candidates.add(True)
                                continue
                            _fail(
                                (repository, pretrained) == ("ViT-B-32", "openai"),
                                f"unsupported OpenCLIP model/pretrained source for {path}:{expression}",
                            )
                            repository_identity = "timm/vit_base_patch32_clip_224.openai"
                            selected = True
                            checkpoint_candidates.add(True)
                        if not selected and local_config is None and repository not in {"ViT-B-32", "ViT-H-14"}:
                            unresolved = True
                    checkpoint_states = {
                        False if candidate is False or load is False else None if candidate is None or load is None else True
                        for candidate in checkpoint_candidates for load in load_weight_options
                    }
                    text_pretrained_states = {
                        False if pretrained_text is False or text_path is True or checkpoint is True
                        else True if pretrained_text is True and text_path is False and checkpoint is False
                        else None
                        for pretrained_text in pretrained_text_options
                        for text_path in text_path_options
                        for checkpoint in checkpoint_states
                    }
                    text_pretrained_required = any(state is not False for state in text_pretrained_states)
                    filenames = [
                        *(("open_clip_config.json",) if include_config else ()),
                        *(("open_clip_model.safetensors", "open_clip_pytorch_model.bin") if selected else ()),
                    ]
                    resolution_key = f"{path}:{api}:{target.lineno}:{target.col_offset}:{expression}:"
                    resolved_revision = (resolved_revisions or {}).get(resolution_key)
                    for filename in filenames:
                        url = None
                        if repository_identity and resolved_revision:
                            url = f"https://huggingface.co/{repository_identity}/resolve/{quote(resolved_revision, safe='')}/{quote(filename)}"
                        url_resolution_key = f"{resolution_key}:{filename}"
                        url = url or (resolved_urls or {}).get(url_resolution_key)
                        endpoint_expression = ""
                        download_results[(target, "huggingface", api, expression, filename, endpoint_expression, resolved_revision, url)] = {
                                "url": url, "expression": expression, "offset": (target.lineno, target.col_offset),
                                "revision": resolved_revision, "revision_expression": "",
                                "resolution_key": resolution_key, "url_resolution_key": url_resolution_key,
                                "kind": "file", "api": api,
                                "repo_type": "model", "filename": filename, "endpoint": "https://huggingface.co",
                                "repository_identity": repository_identity,
                                "openclip_config": filename == "open_clip_config.json",
                                "openclip_text_pretrained_states": sorted(text_pretrained_states, key=repr),
                                "config_resolution_key": resolution_key,
                            }
                    if unresolved and not (filenames and all((resolved_urls or {}).get(f"{resolution_key}:{filename}") for filename in filenames)):
                        emit_unresolved_openclip_model(expression, resolution_key)
                    text_model_name = (local_config or {}).get("text_cfg", {}).get("hf_model_name")
                    text_resolution_base = resolution_key + "local:" + quote(repository, safe="") + ":" if local_config else resolution_key
                    for text_api, text_key, text_tower in (
                        ("AutoConfig.from_pretrained", text_resolution_base + ":text-config", "config"),
                        ("AutoModel.from_pretrained", text_resolution_base + ":text-model", "model"),
                    ):
                        if text_tower == "model" and not text_pretrained_required:
                            continue
                        if not text_model_name and text_key not in (resolved_urls or {}) and text_key not in (resolved_revisions or {}):
                            continue
                        text_revision = (resolved_revisions or {}).get(text_key)
                        text_repository = text_model_name or repository_identity
                        text_url = None
                        if text_repository and text_revision:
                            text_url = f"https://huggingface.co/{text_repository}/tree/{quote(text_revision, safe='')}"
                        text_url = text_url or (resolved_urls or {}).get(text_key)
                        download_results[(target, "huggingface", api, expression, text_resolution_base, text_tower, text_revision, text_url)] = {
                            "url": text_url, "expression": expression, "offset": (target.lineno, target.col_offset),
                            "revision": text_revision, "revision_expression": "", "resolution_key": text_key,
                            "kind": "snapshot", "api": text_api, "repo_type": "model", "filename": None,
                            "endpoint": "https://huggingface.co", "repository_identity": text_repository,
                            "text_tower": text_tower, "config_resolution_key": text_resolution_base,
                            "openclip_local_config": local_config is not None,
                            "openclip_text_pretrained": text_pretrained_required,
                            "openclip_checkpoint": checkpoint if repository and repository.startswith("local-dir:") else None,
                        }
                continue
            revision, revision_expression = scalar_argument({"revision", "commit_hash", "commit"}, -1, "revision")
            revision_alternatives = [(revision, revision_expression)]
            if revision is not None and has_open_keyword_mapping(node):
                revision_alternatives.extend(
                    (None, "**" + expression_text(keyword.value))
                    for keyword in node.keywords if keyword.arg is None
                )
            repo_type, repo_type_expression = scalar_argument({"repo_type"}, len(node.args), "repository type")
            open_repo_type_override = bool(getattr(node, "partial_invocation", False) and repo_type_expression.startswith("**"))
            _fail(repo_type is not None or not repo_type_expression or open_repo_type_override, f"unresolved Hugging Face repository type for {path}:{repo_type_expression}")
            repo_type = repo_type or ("dataset" if api == "load_dataset" else "model")
            prefixes = {"model": "", "dataset": "datasets/", "space": "spaces/"}
            _fail(repo_type in prefixes, f"unsupported Hugging Face repository type for {path}:{repo_type}")
            open_invocation_keywords = has_open_keyword_mapping(node)
            for revision, revision_expression in revision_alternatives:
                for repository, expression in repositories:
                    if repository and repository.startswith((".", "/")):
                        continue
                    repository_identity = repository
                    if api == "create_model_from_pretrained" and repository:
                        if not repository.startswith("hf-hub:"):
                            continue
                        repository_identity = repository.removeprefix("hf-hub:")
                    for filename, filename_expression in filenames:
                        for subfolder, subfolder_expression in subfolders:
                            for endpoint, endpoint_expression in endpoints:
                                for resolution_key, resolved_revision, line, column in hf_resolution_context(api, target, expression, revision_expression, revision, outer_nodes):
                                    if open_invocation_keywords:
                                        if revision is not None and (repository is None or api == "hf_hub_download" and filename is None):
                                            continue
                                        if revision is None and repository is None and (endpoint is not None or api == "hf_hub_download" and subfolder is not None):
                                            continue
                                        if revision is None and repository is not None and (api == "hf_hub_download" and filename is None or subfolder is None or endpoint is None):
                                            continue
                                        if revision is not None and repository is not None and (subfolder is None or endpoint is None):
                                            continue
                                    url = None
                                    relative_path = (f"{subfolder}/{filename}" if subfolder else filename) if api == "hf_hub_download" and filename and subfolder is not None else None
                                    if repository_identity and resolved_revision and endpoint is not None:
                                        encoded_revision = quote(resolved_revision, safe="")
                                        if api == "hf_hub_download":
                                            if relative_path:
                                                url = f"{endpoint}/{prefixes[repo_type]}{repository_identity}/resolve/{encoded_revision}/{quote(relative_path)}"
                                        else:
                                            url = f"{endpoint}/{prefixes[repo_type]}{repository_identity}/tree/{encoded_revision}"
                                    url = url or (resolved_urls or {}).get(resolution_key)
                                    open_override = bool(getattr(node, "partial_invocation", False) and any(
                                        component is None for component in (repository, revision, filename, subfolder, endpoint)
                                    ))
                                    download_results[(target, "huggingface", api, expression, filename_expression, subfolder_expression, endpoint_expression, resolved_revision, url, resolution_key)] = {
                                        "url": url, "expression": expression, "offset": (line, column),
                                        "revision": resolved_revision, "revision_expression": revision_expression,
                                        "resolution_key": resolution_key, "kind": "file" if api == "hf_hub_download" else "snapshot",
                                        "api": api, "repo_type": None if open_override else repo_type,
                                        "filename": relative_path, "endpoint": endpoint,
                                        "repository_identity": repository_identity,
                                    }

    def update_session_params(node, constants):
        if not (
            isinstance(node, python_ast.Call) and isinstance(node.func, python_ast.Attribute)
            and node.func.attr == "update" and len(node.args) <= 1
            and not any(isinstance(argument, python_ast.Starred) for argument in node.args)
            and all(keyword.arg is not None for keyword in node.keywords)
            and isinstance(node.func.value, python_ast.Attribute) and node.func.value.attr == "params"
        ):
            return
        receiver = node.func.value.value
        if not any(isinstance(candidate, ClientValue) and candidate[1] in {"requests.Session", "requests.sessions.Session"} for candidate in possible_expression_values(receiver, constants)):
            return
        update = http_value(node.args[0], constants) if node.args else MappingValue([])
        for location in location_for(node.func.value, constants):
            found, current = read_location_values({location}, constants)
            if not found:
                current = MappingValue([])
            merged = []
            for existing in value_possibilities(current):
                for update_candidate in value_possibilities(update):
                    if not isinstance(existing, MappingValue) or not isinstance(update_candidate, MappingValue) or existing.open or update_candidate.open:
                        merged.append(None)
                        continue
                    entries = list(existing.ordered_entries)
                    for key, value, expression in update_candidate.ordered_entries:
                        index = next((index for index, (existing_key, _, _) in enumerate(entries) if existing_key == key), None)
                        if index is None:
                            entries.append((key, value, expression))
                        else:
                            entries[index] = (key, value, expression)
                    for keyword in node.keywords:
                        key = keyword.arg
                        value = http_value(keyword.value, constants)
                        expression = python_ast.unparse(keyword.value)
                        index = next((index for index, (existing_key, _, _) in enumerate(entries) if existing_key == key), None)
                        if index is None:
                            entries.append((key, value, expression))
                        else:
                            entries[index] = (key, value, expression)
                    merged.append(MappingValue(entries, existing.open, existing.open_keys))
            store_location(location, reaching_values(*merged), constants)

    def setattr_request_value(node, constants):
        if not (
            isinstance(node, python_ast.Call) and isinstance(node.func, python_ast.Name)
            and node.func.id == "setattr" and not potentially_shadowed_builtin("setattr", constants)
            and len(node.args) == 3 and not node.keywords
        ):
            return
        for attribute, _ in expression_arguments(node.args[1], constants):
            if attribute not in {"url", "full_url", "params"}:
                continue
            target = python_ast.Attribute(value=node.args[0], attr=attribute, ctx=python_ast.Store())
            assign_location(target, http_value(node.args[2], constants), constants)

    def visit_expression(node: python_ast.AST, constants: ScopeState) -> None:
        if isinstance(node, python_ast.Call):
            visit_expression(node.func, constants)
            for argument in node.args:
                visit_expression(argument, constants)
            for keyword in node.keywords:
                visit_expression(keyword.value, constants)
            setattr_request_value(node, constants)
            update_session_params(node, constants)
            local_call_value(node, constants)
            emit_call(node, constants)
            return
        if isinstance(node, python_ast.NamedExpr):
            visit_expression(node.value, constants)
            value = http_value(node.value, constants)
            if constants.scope.kind == "comprehension":
                value = reaching_values(constants.get(node.target.id), value)
            assign(node.target, value, constants, named_expression=True)
            return
        elif isinstance(node, python_ast.BoolOp):
            visit_expression(node.values[0], constants)
            for operand in node.values[1:]:
                incoming = copy_scope(constants)
                visit_expression(operand, constants)
                merge([incoming, constants], constants)
            return
        elif isinstance(node, python_ast.IfExp):
            visit_expression(node.test, constants)
            body_scope = copy_scope(constants)
            visit_expression(node.body, body_scope)
            alternate_scope = copy_scope(constants)
            visit_expression(node.orelse, alternate_scope)
            merge([body_scope, alternate_scope], constants)
            return
        elif isinstance(node, python_ast.Lambda):
            for default in [*node.args.defaults, *node.args.kw_defaults]:
                if default is not None:
                    visit_expression(default, constants)
            defer_function(node, constants.scope, constants)
            return
        elif isinstance(node, (python_ast.ListComp, python_ast.SetComp, python_ast.DictComp, python_ast.GeneratorExp)):
            visit_comprehension(node, constants)
            return
        for child in python_ast.iter_child_nodes(node):
            visit_expression(child, constants)

    def visit_comprehension(node: python_ast.AST, constants: ScopeState) -> None:
        visit_expression(node.generators[0].iter, constants)
        parent = function_parent(constants.scope) if constants.scope.kind == "class" else constants.scope
        local = ScopeState(LexicalScope("comprehension", parent), constants)
        for index, generator in enumerate(node.generators):
            if index:
                visit_expression(generator.iter, local)
            assign_iteration_target(generator.target, generator.iter, local)
            for condition in generator.ifs:
                visit_expression(condition, local)
        if isinstance(node, python_ast.DictComp):
            visit_expression(node.key, local)
            visit_expression(node.value, local)
        else:
            visit_expression(node.elt, local)
        constants.adopt_shared(local)

    def visit_target(target: python_ast.AST, constants: ScopeState) -> None:
        if isinstance(target, python_ast.Attribute):
            visit_expression(target.value, constants)
        elif isinstance(target, python_ast.Subscript):
            visit_expression(target.value, constants)
            visit_expression(target.slice, constants)
        elif isinstance(target, (python_ast.Tuple, python_ast.List)):
            for element in target.elts:
                visit_target(element, constants)
        elif isinstance(target, python_ast.Starred):
            visit_target(target.value, constants)

    def unpacked_target_values(target, value):
        starred = [index for index, element in enumerate(target.elts) if isinstance(element, python_ast.Starred)]
        values = []
        for index, element in enumerate(target.elts):
            candidates = []
            for candidate in value_possibilities(value):
                if not isinstance(candidate, SequenceValue):
                    candidates.append(None)
                    continue
                elements = candidate.elements
                if candidate.open or not candidate.ordered:
                    if isinstance(element, python_ast.Starred):
                        candidates.append(SequenceValue(elements, candidate.open, candidate.ordered))
                    else:
                        candidates.extend(elements)
                        if candidate.open or not elements:
                            candidates.append(None)
                    continue
                if not starred and len(elements) == len(target.elts):
                    candidates.append(elements[index])
                elif starred and len(elements) >= len(target.elts) - 1:
                    star_index = starred[0]
                    if index < star_index:
                        candidates.append(elements[index])
                    elif index == star_index:
                        rest_length = len(elements) - len(target.elts) + 1
                        candidates.append(SequenceValue(elements[index:index + rest_length]))
                    else:
                        candidates.append(elements[index + len(elements) - len(target.elts)])
                else:
                    candidates.append(None)
            values.append(reaching_values(*candidates))
        return values

    def assign(target: python_ast.AST, value: Any, constants: ScopeState, named_expression: bool = False, source: python_ast.AST | None = None) -> None:
        if isinstance(target, python_ast.Name):
            constants.set(target.id, value, named_expression)
            root = state_name_location(constants, target.id)
            snapshot_aliases_for_rebind(root, constants)
            mark_rebind(root, target, value, constants)
            invalidate_location_descendants(root, value, constants)
            store_location(root, value, constants)
            aliases = set()
            if source is not None:
                aliases = location_for(source, constants) - {root}
            constants.values[root[0]][alias_value_key(root)] = reaching_values(*aliases) if aliases else None
        elif isinstance(target, (python_ast.Tuple, python_ast.List)):
            for element, element_value in zip(target.elts, unpacked_target_values(target, value)):
                assign(element, element_value, constants, named_expression)
        elif isinstance(target, python_ast.Starred):
            assign(target.value, value, constants, named_expression)
        elif isinstance(target, (python_ast.Attribute, python_ast.Subscript)):
            assign_location(target, value, constants)

    def prebind_loop(scope, body):
        bindings, globals_, nonlocals = scope_bindings(body)
        outer = scope.scope.global_names | scope.scope.nonlocal_names
        for name in bindings - globals_ - nonlocals - outer:
            scope.values[scope.scope][name] = None

    def branch(bodies: list[list[python_ast.stmt]], constants: ScopeState, include_incoming: bool = False) -> None:
        scopes = [copy_scope(constants)] if include_incoming else []
        for body in bodies:
            scope = copy_scope(constants)
            process(body, scope)
            scopes.append(scope)
        merge(scopes, constants)

    def iteration_items(node, constants):
        iterable = http_value(node, constants)
        items = []
        for candidate in value_possibilities(iterable):
            if isinstance(candidate, SequenceValue):
                items.extend(candidate.elements)
                if candidate.open:
                    items.append(None)
            elif isinstance(candidate, MappingValue):
                items.extend(key for key, _, _ in candidate.entries)
                if candidate.open:
                    items.append(None)
            else:
                items.append(None)
        return items or [None]

    def assign_iteration_target(target, iterable, constants):
        assign(target, reaching_values(*iteration_items(iterable, constants)), constants)

    def process_loop(node, constants: ScopeState) -> None:
        incoming = copy_scope(constants)
        head = copy_scope(constants)
        prebind_loop(head, [*node.body, *node.orelse])
        limit = max(16, 2 * len(list(python_ast.walk(node))))
        for _ in range(limit):
            before = copy_scope(head)
            body_scope = copy_scope(head)
            if isinstance(node, (python_ast.For, python_ast.AsyncFor)):
                assign_iteration_target(node.target, node.iter, body_scope)
            else:
                visit_expression(node.test, body_scope)
            process(node.body, body_scope)
            next_head = copy_scope(body_scope)
            merge([before, body_scope], next_head)
            widen_fixed_point_values(before.values, next_head.values)
            if next_head.values == before.values:
                head = next_head
                break
            head = next_head
        else:
            _fail(False, f"Python loop analysis did not converge for {path}:{node.lineno}")
        alternate = copy_scope(head)
        if isinstance(node, python_ast.While):
            visit_expression(node.test, alternate)
        process(node.orelse, alternate)
        merge([incoming, head, alternate], constants)

    def assign_capture(name, value, constants):
        assign(python_ast.Name(id=name, ctx=python_ast.Store()), value, constants)

    def assign_match_pattern(pattern, subject, constants):
        if isinstance(pattern, python_ast.MatchAs):
            if pattern.name:
                assign_capture(pattern.name, subject, constants)
            if pattern.pattern is not None:
                assign_match_pattern(pattern.pattern, subject, constants)
        elif isinstance(pattern, python_ast.MatchStar):
            if pattern.name:
                assign_capture(pattern.name, subject, constants)
        elif isinstance(pattern, python_ast.MatchSequence):
            target = python_ast.Tuple(elts=[
                python_ast.Starred(value=python_ast.Name(id="capture", ctx=python_ast.Store()))
                if isinstance(subpattern, python_ast.MatchStar) else python_ast.Name(id="capture", ctx=python_ast.Store())
                for subpattern in pattern.patterns
            ])
            for subpattern, value in zip(pattern.patterns, unpacked_target_values(target, subject)):
                assign_match_pattern(subpattern, value, constants)
        elif isinstance(pattern, python_ast.MatchMapping):
            matched_keys = set()
            for key_node, subpattern in zip(pattern.keys, pattern.patterns):
                key = static_key(key_node, constants)
                matched_keys.add(key)
                values = []
                for candidate in value_possibilities(subject):
                    if not isinstance(candidate, MappingValue):
                        values.append(None)
                        continue
                    entries = {entry_key: (value, expression) for entry_key, value, expression in candidate.entries}
                    if key is unknown_key:
                        values.extend(value for value, _ in entries.values())
                        if candidate.open:
                            values.append(None)
                    else:
                        values.append(entries.get(key, (None, None))[0])
                assign_match_pattern(subpattern, reaching_values(*values), constants)
            if pattern.rest:
                values = []
                for candidate in value_possibilities(subject):
                    if isinstance(candidate, MappingValue):
                        values.append(MappingValue([
                            (key, value, expression) for key, value, expression in candidate.entries if key not in matched_keys
                        ], candidate.open, candidate.open_keys - matched_keys))
                    else:
                        values.append(None)
                assign_capture(pattern.rest, reaching_values(*values), constants)
        elif isinstance(pattern, python_ast.MatchClass):
            for subpattern in [*pattern.patterns, *pattern.kwd_patterns]:
                assign_match_pattern(subpattern, None, constants)
        elif isinstance(pattern, python_ast.MatchOr):
            alternatives = []
            for subpattern in pattern.patterns:
                alternative = copy_scope(constants)
                assign_match_pattern(subpattern, subject, alternative)
                alternatives.append(alternative)
            merge(alternatives, constants)

    def process(body: list[python_ast.stmt], constants: ScopeState) -> None:
        for node in body:
            if isinstance(node, (python_ast.FunctionDef, python_ast.AsyncFunctionDef)):
                for decorator in node.decorator_list:
                    visit_expression(decorator, constants)
                for default in [*node.args.defaults, *node.args.kw_defaults]:
                    if default is not None:
                        visit_expression(default, constants)
                if not postponed_annotations:
                    for annotation in function_annotations(node):
                        visit_expression(annotation, constants)
                assign(python_ast.Name(id=node.name, ctx=python_ast.Store()), ("python-callable", node, ""), constants)
                defer_function(node, constants.scope, constants)
            elif isinstance(node, python_ast.ClassDef):
                for decorator in node.decorator_list:
                    visit_expression(decorator, constants)
                for base in node.bases:
                    visit_expression(base, constants)
                for keyword in node.keywords:
                    visit_expression(keyword.value, constants)
                inherited_constructors = set().union(*(http_constructor_references(base, constants) for base in node.bases))
                class_scope = LexicalScope("class", function_parent(constants.scope))
                configure_scope(class_scope, node.body)
                class_state = ScopeState(class_scope, constants)
                process(node.body, class_state)
                constants.adopt_shared(class_state)
                if len(class_definitions[node.name]) == 1:
                    assign(
                        python_ast.Name(id=node.name, ctx=python_ast.Store()),
                        reaching_values(("python-class", node.name, ""), *inherited_constructors),
                        constants,
                    )
            elif isinstance(node, (python_ast.Import, python_ast.ImportFrom)):
                for alias in node.names:
                    if alias.name == "*":
                        module = node.module or ""
                        if module in huggingface_star_exports:
                            for export in huggingface_star_exports[module]:
                                constants[export] = ("hf-callable", module, export)
                            continue
                        exports = http_star_exports.get(module)
                        if exports is None:
                            constants[unknown_star_binding] = True
                            for name in list(constants):
                                constants[name] = None
                        else:
                            for export in exports:
                                constants[export] = ("http-alias", module, export)
                        continue
                    if isinstance(node, python_ast.Import):
                        target_name = alias.asname or alias.name.split(".", 1)[0]
                        module = alias.name if alias.asname else target_name
                        attribute = ""
                    else:
                        target_name = alias.asname or alias.name
                        module = node.module or ""
                        attribute = alias.name
                    if isinstance(node, python_ast.Import) and module == "queue":
                        marker = ("non-http-alias", module, attribute)
                    elif isinstance(node, python_ast.ImportFrom) and module == "queue" and f"queue.{attribute}" in non_http_constructors:
                        marker = ("non-http-constructor", f"queue.{attribute}", "")
                    elif module.split(".", 1)[0] in {"requests", "httpx", "urllib", "functools", "importlib"}:
                        marker = ("http-alias", module, attribute)
                    elif isinstance(node, python_ast.Import) and module in huggingface_namespaces:
                        marker = ("hf-namespace", module, "")
                    elif isinstance(node, python_ast.ImportFrom) and module == "huggingface_hub" and attribute == "file_download":
                        marker = ("hf-namespace", "huggingface_hub.file_download", "")
                    elif isinstance(node, python_ast.ImportFrom) and module in huggingface_namespaces and attribute in huggingface_apis:
                        marker = ("hf-callable", module, attribute)
                    else:
                        marker = None
                    constants[target_name] = marker
            elif isinstance(node, python_ast.Delete):
                for target in node.targets:
                    visit_target(target, constants)
                    assign(target, None, constants)
            elif isinstance(node, python_ast.Assign):
                visit_expression(node.value, constants)
                value = http_value(node.value, constants)
                for target in node.targets:
                    visit_target(target, constants)
                    assign(target, value, constants, source=node.value)
            elif isinstance(node, python_ast.AnnAssign):
                non_http_annotation = known_non_http_annotation(node.annotation, constants)
                if node.value is not None:
                    visit_expression(node.value, constants)
                    value = http_value(node.value, constants)
                    if non_http_annotation and not reaching_http_markers(value) and not http_request_markers(value):
                        value = non_http_value
                else:
                    value = non_http_value if non_http_annotation else None
                visit_target(node.target, constants)
                if node.value is not None:
                    assign(node.target, value, constants, source=node.value)
                if not postponed_annotations and constants.scope.kind in {"module", "class"}:
                    visit_expression(node.annotation, constants)
            elif isinstance(node, python_ast.AugAssign):
                visit_target(node.target, constants)
                visit_expression(node.value, constants)
                assign(node.target, None, constants)
            elif isinstance(node, python_ast.If):
                visit_expression(node.test, constants)
                branch([node.body, node.orelse] if node.orelse else [node.body], constants, not node.orelse)
            elif isinstance(node, (python_ast.For, python_ast.AsyncFor)):
                visit_expression(node.iter, constants)
                process_loop(node, constants)
            elif isinstance(node, python_ast.While):
                process_loop(node, constants)
            elif isinstance(node, (python_ast.Try, getattr(python_ast, "TryStar", python_ast.Try))):
                scopes = []
                body_scope = copy_scope(constants)
                process(node.body, body_scope)
                exception_scope = copy_scope(constants)
                merge([constants, body_scope], exception_scope)
                process(node.orelse, body_scope)
                scopes.append(body_scope)
                for handler in node.handlers:
                    scope = copy_scope(exception_scope)
                    if handler.name:
                        scope[handler.name] = None
                    if handler.type is not None:
                        visit_expression(handler.type, scope)
                    process(handler.body, scope)
                    scopes.append(scope)
                merge(scopes, constants)
                process(node.finalbody, constants)
            elif isinstance(node, (python_ast.With, python_ast.AsyncWith)):
                for item in node.items:
                    visit_expression(item.context_expr, constants)
                    if item.optional_vars is not None:
                        assign(item.optional_vars, http_value(item.context_expr, constants), constants)
                process(node.body, constants)
            elif isinstance(node, python_ast.Match):
                visit_expression(node.subject, constants)
                subject = http_value(node.subject, constants)
                bodies = []
                for case in node.cases:
                    scope = copy_scope(constants)
                    assign_match_pattern(case.pattern, subject, scope)
                    if case.guard is not None:
                        visit_expression(case.guard, scope)
                    process(case.body, scope)
                    bodies.append(scope)
                merge([copy_scope(constants), *bodies], constants)
            elif isinstance(node, python_ast.Return):
                if node.value is not None:
                    visit_expression(node.value, constants)
                    record_return(constants.owner, http_value(node.value, constants))
            elif isinstance(node, (python_ast.Global, python_ast.Nonlocal)):
                continue
            else:
                for child in python_ast.iter_child_nodes(node):
                    if isinstance(child, python_ast.expr):
                        visit_expression(child, constants)

    module = LexicalScope("module")
    configure_scope(module, tree.body)
    module_state = ScopeState(module)
    process(tree.body, module_state)
    module_state.commit()
    refresh_local_call_bindings()
    deferred[tree] = {"scope": module, "versions": dependency_versions(module)}
    analyses = 0
    while pending:
        node = next(iter(pending))
        pending.pop(node)
        task = deferred[node]
        scope = task["scope"]
        before_inputs = analysis_input_snapshot()
        task["versions"] = dependency_versions(scope)
        constants = ScopeState(scope, record_deferred=True)
        if isinstance(node, (python_ast.Module, python_ast.FunctionDef, python_ast.AsyncFunctionDef)):
            process(node.body, constants)
        else:
            visit_expression(node.body, constants)
            record_return(scope, http_value(node.body, constants))
        refresh_local_call_bindings()
        analysis_inputs_changed = update_analysis_input_versions(before_inputs)
        constants.commit()
        analyses += 1
        _fail(analyses <= max(1024, (len(deferred) + 1) ** 2), f"deferred Python scope analysis did not converge for {path}")
        if analysis_inputs_changed:
            for candidate_node in deferred:
                pending[candidate_node] = None
        else:
            for candidate_node, candidate in deferred.items():
                if candidate_node in pending:
                    continue
                candidate_scope = candidate["scope"]
                if any(candidate["versions"].get(parent, -1) != parent.version for parent in (candidate_scope, *candidate_scope.ancestors())):
                    pending[candidate_node] = None
    loads = sorted(load_results.values(), key=lambda item: item[0])
    unique_downloads = {}
    for key, download in download_results.items():
        unique_key = repr(sorted(download.items())) if key[1] in {"huggingface", "huggingface-data-file"} else key
        unique_downloads[unique_key] = download
    downloads = sorted(unique_downloads.values(), key=lambda item: (item["offset"], item["expression"]))
    return loads, downloads


def _archive_member_bytes(path: Path, archive_format: str, member_path: str) -> bytes | None:
    if archive_format == "file":
        return path.read_bytes()
    if archive_format == "zip":
        with zipfile.ZipFile(path) as archive:
            info = archive.getinfo(member_path)
            return archive.read(info) if not info.is_dir() else None
    if archive_format == "debian":
        members = debian_ar_members(path.read_bytes(), str(path))
        data_name = next(name for name in members if name.startswith("data.tar"))
        archive = tarfile.open(fileobj=io.BytesIO(members[data_name]), mode="r:*")
    else:
        archive = tarfile.open(path, mode="r:*")
    with archive:
        member = archive.getmember(member_path)
        return archive.extractfile(member).read() if member.isfile() else None


def _offline_member_bytes(asset: dict[str, Any], member_path: str) -> bytes:
    path = Path(asset["path"])
    archive_format = asset.get("kind", "archive")
    inspection_format = "file" if archive_format == "file" else inspect_archive(path)["format"]
    content = _archive_member_bytes(path, inspection_format, member_path)
    _fail(content is not None, f"missing configuration member {member_path}")
    return content


def _offline_configuration_files(asset: dict[str, Any], root_member: str) -> dict[str, bytes]:
    inspection = inspect_archive(Path(asset["path"]))
    files = {}
    for entry in inspection["entries"]:
        if entry["type"] != "file" or not entry["path"].endswith(".txt"):
            continue
        logical_path = SOURCE4_CONFIG_PATH if entry["path"] == root_member else entry["path"]
        content = _archive_member_bytes(Path(asset["path"]), inspection["format"], entry["path"])
        _fail(content is not None, f"missing configuration member {entry['path']}")
        files[logical_path] = content
    _fail(SOURCE4_CONFIG_PATH in files, f"missing source4 root configuration {root_member}")
    return files


def _release_inventory(url: str, asset: dict[str, Any]) -> list[dict[str, Any]]:
    archive_path = Path(asset["path"])
    archive_format = asset.get("kind", "archive")
    if archive_format == "snapshot":
        inspection = {"format": "snapshot", **snapshot_tree(archive_path), "control_entries": [], "ar_entries": []}
        _fail(_digest(inspection["entries"]) == asset["digest"], f"offline snapshot digest mismatch for {url}")
    else:
        _fail(_file_digest(archive_path) == asset["digest"], f"offline release digest mismatch for {url}")
        inspection = {"format": "file", "entries": [{"path": posixpath.basename(urlsplit(url).path), "type": "file", "digest": asset["digest"]}], "control_entries": [], "ar_entries": []} if archive_format == "file" else inspect_archive(archive_path)
    records = []

    def emit_members(entries: list[dict[str, Any]], declarations: list[dict[str, Any]], id_prefix: str, origin_prefix: str, read_content: bool = True) -> None:
        declared = {member["path"]: member for member in declarations}
        _fail(len(declared) == len(declarations), f"duplicate declared release member for {url}:{id_prefix}")
        actual = {entry["path"]: entry for entry in entries}
        _fail(len(actual) == len(entries) and set(actual) == set(declared), f"release member coverage mismatch for {url}:{id_prefix}")
        for member_path, entry in actual.items():
            declaration = declared[member_path]
            _fail(declaration.get("type", "file") == entry["type"], f"release member type mismatch for {url}:{member_path}")
            digest = entry.get("digest", "sha256:" + hashlib.sha256(entry.get("target", entry["path"]).encode()).hexdigest())
            if entry["type"] == "directory":
                digest = _digest({"type": "directory", "path": member_path})
            _fail(declaration["digest"] == digest, f"release member digest mismatch for {url}:{member_path}")
            if entry["type"] in {"symlink", "hardlink"}:
                _fail(declaration.get("target") == entry["target"], f"release member link mismatch for {url}:{member_path}")
            content = ((archive_path / member_path).read_bytes() if archive_format == "snapshot" else _archive_member_bytes(archive_path, inspection["format"], member_path)) if read_content and entry["type"] == "file" else None
            exports, needed = [], []
            if content is not None and content.startswith(b"\x7fELF"):
                elf = inspect_elf_bytes(content, f"{url}:{member_path}")
                exports, needed = elf["exported_symbols"], elf["needed"]
            _fail(declaration["exports"] == exports and declaration["dynamic"] == needed, f"release ELF metadata mismatch for {url}:{member_path}")
            resource_hex = url.encode("utf-8").hex()
            record_id = f"{id_prefix}/{member_path}/{resource_hex}"
            origin = f"{origin_prefix}:{url}:{member_path}"
            records.append({"id": record_id, "category": "release", "origin": origin, "digest": digest})
            if posixpath.basename(member_path).startswith("source4_") and member_path.endswith(".txt"):
                records.append({"id": f"sample/{member_path}", "category": "sample", "origin": origin, "digest": digest})
            for symbol in exports:
                records.append({"id": f"symbol/{record_id}/{symbol}", "category": "symbol", "origin": f"release-symbol:{url}:{member_path}:{symbol}", "digest": _digest({"url": url, "member": member_path, "symbol": symbol})})
            for library in needed:
                records.append({"id": f"dynamic/{record_id}/{library}", "category": "dynamic", "origin": f"release-dynamic:{url}:{member_path}:{library}", "digest": _digest({"url": url, "member": member_path, "library": library})})

    source_path = asset["source_path"]
    emit_members(inspection["entries"], asset["members"], f"release/{source_path}", "release")
    if inspection["format"] == "debian":
        control_bytes = {name: content for name, content in debian_ar_members(archive_path.read_bytes(), str(archive_path)).items() if name.startswith("control.tar")}
        control_name = next(iter(control_bytes))
        with tarfile.open(fileobj=io.BytesIO(control_bytes[control_name]), mode="r:*") as control_archive:
            for entry in inspection["control_entries"]:
                if entry["type"] == "file":
                    member = control_archive.getmember(entry["path"])
                    content = control_archive.extractfile(member).read()
                    _fail("sha256:" + hashlib.sha256(content).hexdigest() == entry["digest"], f"Debian control content mismatch for {url}:{entry['path']}")
        emit_members(inspection["control_entries"], asset["control_members"], f"release/{source_path}/debian-control", "release-control", False)
        emit_members(inspection["ar_entries"], asset["container_members"], f"release/{source_path}/debian-ar", "release-container", False)
    else:
        _fail(not asset.get("control_members") and not asset.get("container_members"), f"unexpected Debian metadata declarations for {url}")
    return records


def _lfs_pointer(content: bytes) -> tuple[str, int] | None:
    if not content.startswith(b"version https://git-lfs.github.com/spec/v1"):
        return None
    lines = content.splitlines()
    _fail(len(lines) == 3 and lines[0] == b"version https://git-lfs.github.com/spec/v1" and lines[1].startswith(b"oid sha256:") and lines[2].startswith(b"size "), "invalid Git LFS pointer")
    oid = lines[1].removeprefix(b"oid sha256:").decode()
    _fail(re.fullmatch(r"[0-9a-f]{64}", oid) is not None and lines[2].removeprefix(b"size ").isdigit(), "invalid Git LFS pointer identity")
    return oid, int(lines[2].removeprefix(b"size "))


def _verify_mirror_lfs(repository: Path, revision: str, objects: dict[str, Any], lock_key: str, prefix: str) -> None:
    consumed = set()
    for entry in _repository_entries(repository, revision):
        if entry["type"] != "blob":
            continue
        pointer = _lfs_pointer(_git(repository, "show", f"{revision}:{entry['path']}"))
        if pointer is None:
            continue
        oid, size = pointer
        evidence = objects.get(oid)
        _fail(isinstance(evidence, dict), f"missing sealed LFS object for {lock_key}:{prefix}{entry['path']}")
        path = Path(evidence["path"])
        _fail(_file_digest(path) == f"sha256:{oid}" == evidence["digest"], f"LFS object digest mismatch for {lock_key}:{prefix}{entry['path']}")
        _fail(evidence.get("size") == size == path.stat().st_size, f"LFS object size mismatch for {lock_key}:{prefix}{entry['path']}")
        consumed.add(oid)
    _fail(consumed == set(objects), f"LFS object cache coverage mismatch for {lock_key}: unused={sorted(set(objects) - consumed)}")


def _dependency_lock_identity(lock: dict[str, Any]) -> tuple[Any, ...]:
    return (
        lock["repository"], lock["revision"], lock["mirror_path"], lock["mirror_digest"],
        lock["tree_id"], lock["checkout_digest"], _digest(lock.get("gitlink_mirrors", {})),
        _digest(lock.get("lfs_objects", {})),
    )


def _dependency_mirror_digest(
    lock: dict[str, Any],
    lock_key: str,
    gitlink_roots: dict[str, str] | None = None,
    gitlink_mirrors: dict[str, Any] | None = None,
    prefix: str = "",
    consumed_gitlinks: set[str] | None = None,
    visited: set[tuple[str, str]] | None = None,
) -> str:
    mirror_path = Path(lock["mirror_path"])
    _fail(lock.get("mirror_type") == "bare-git", f"dependency mirror must be bare Git for {lock_key}")
    _fail(mirror_path.is_dir(), f"dependency mirror is not bare Git for {lock_key}")
    for relative in ("objects/info/alternates", "objects/info/http-alternates", "info/grafts", "refs/replace", "shallow"):
        _fail(not (mirror_path / relative).exists(), f"dependency mirror has unsealed object configuration {relative} for {lock_key}")
    format_version = _git(mirror_path, "config", "--get", "core.repositoryformatversion").decode().strip()
    _fail(format_version in {"", "0"}, f"dependency mirror has unsupported repository format for {lock_key}")
    partial = subprocess.run(["git", "-C", str(mirror_path), "config", "--get-regexp", r"^(remote\..*\.promisor|remote\..*\.partialclonefilter|extensions\.partialclone|extensions\.worktreeconfig)$"], check=False, capture_output=True)
    _fail(partial.returncode in {0, 1} and not partial.stdout.strip(), f"dependency mirror has partial-object configuration for {lock_key}")
    connectivity = subprocess.run(["git", "-C", str(mirror_path), "fsck", "--full", "--no-dangling", "--connectivity-only"], check=False, capture_output=True)
    _fail(connectivity.returncode == 0, f"dependency mirror object connectivity failed for {lock_key}: {connectivity.stderr.decode(errors='replace')}")
    mirror_digest = _digest(snapshot_tree(mirror_path)["entries"])
    _fail(mirror_digest == lock["mirror_digest"], f"dependency mirror digest mismatch for {lock_key}")
    _fail(_git(mirror_path, "rev-parse", "--is-bare-repository").decode().strip() == "true", f"dependency mirror is not bare Git for {lock_key}")
    revision = lock["revision"]
    _fail(_git(mirror_path, "rev-parse", f"{revision}^{{commit}}").decode().strip() == revision, f"dependency commit mismatch for {lock_key}")
    _fail(_git(mirror_path, "rev-parse", f"{revision}^{{tree}}").decode().strip() == lock["tree_id"], f"dependency tree mismatch for {lock_key}")
    declarations = lock.get("gitlink_mirrors", {}) if gitlink_mirrors is None else gitlink_mirrors
    roots = {path: declaration["path"] for path, declaration in declarations.items()} if gitlink_roots is None else gitlink_roots
    consumed = set() if consumed_gitlinks is None else consumed_gitlinks
    visited = set() if visited is None else visited
    identity = (str(mirror_path.resolve()), revision)
    _fail(identity not in visited, f"dependency mirror gitlink cycle for {lock_key}")
    visited.add(identity)
    checkout_digest = _source_tree_digest(_repository_entries(mirror_path, revision), roots, prefix + "/" if prefix else "")
    _fail(checkout_digest == lock["checkout_digest"], f"dependency checkout identity mismatch for {lock_key}")
    _verify_mirror_lfs(mirror_path, revision, lock.get("lfs_objects", {}), lock_key, prefix + "/" if prefix else "")
    license_bytes = _git(mirror_path, "show", f"{revision}:{lock['license_member']}")
    _fail("sha256:" + hashlib.sha256(license_bytes).hexdigest() == lock["license_evidence"], f"dependency licensed-member mismatch for {lock_key}")
    _fail(_file_digest(Path(lock["license_path"])) == lock["license_evidence"], f"dependency license mismatch for {lock_key}")
    for entry in _repository_entries(mirror_path, revision):
        if entry["type"] != "commit":
            continue
        logical_path = prefix + entry["path"]
        declaration = declarations.get(logical_path)
        _fail(isinstance(declaration, dict), f"missing nested dependency mirror for {lock_key}:{logical_path}")
        _fail(declaration["revision"] == entry["object"], f"nested mirror revision mismatch for {lock_key}:{logical_path}")
        _fail(Path(roots.get(logical_path, "")).resolve() == Path(declaration["path"]).resolve(), f"nested mirror path mismatch for {lock_key}:{logical_path}")
        consumed.add(logical_path)
        nested_lock = {
            **declaration,
            "mirror_path": declaration["path"],
            "mirror_type": "bare-git",
            "mirror_digest": declaration["digest"],
        }
        _dependency_mirror_digest(nested_lock, f"{lock_key}:{logical_path}", roots, declarations, logical_path, consumed, visited)
    expected_here = {path for path in declarations if not prefix or path.startswith(prefix + "/")}
    _fail(expected_here.issubset(consumed), f"nested mirror declaration coverage mismatch for {lock_key}")
    if not prefix:
        _fail(consumed == set(declarations), f"nested mirror root coverage mismatch for {lock_key}")
    visited.remove(identity)
    return mirror_digest


def _container_definition_context(path: str, text: str) -> bool:
    name = posixpath.basename(path).lower()
    if "dockerfile" in name or "containerfile" in name or re.match(r"^#![^\n]*dockerfile", text, re.IGNORECASE):
        return True
    try:
        if docker_syntax_references(text):
            return True
        instructions = docker_logical_instructions(text)
    except ValueError:
        return False
    saw_from = False
    saw_docker_instruction = False
    for offset, instruction, declaration in instructions:
        if instruction == "FROM":
            try:
                tokens = shlex.split(declaration, comments=True, posix=True)
            except ValueError:
                return False
            while tokens and tokens[0].startswith("--"):
                flag = tokens.pop(0)
                if not (flag.startswith("--platform=") or flag == "--platform"):
                    return False
                if flag == "--platform":
                    if not tokens:
                        return False
                    tokens.pop(0)
            if len(tokens) == 1 or len(tokens) == 3 and tokens[1].upper() == "AS":
                saw_from = True
            else:
                return False
        elif instruction in {
            "ADD", "ARG", "CMD", "COPY", "ENTRYPOINT", "ENV", "EXPOSE", "HEALTHCHECK", "LABEL", "MAINTAINER",
            "ONBUILD", "RUN", "SHELL", "STOPSIGNAL", "USER", "VOLUME", "WORKDIR",
        }:
            saw_docker_instruction = True
    return saw_from and saw_docker_instruction


def _docker_stages(text: str, build_args: dict[str, str] | None = None, require_resolved: bool = False) -> list[dict[str, Any]]:
    try:
        return docker_stages(text, build_args, require_resolved)
    except ValueError as error:
        raise ParityError(str(error)) from error


def _final_docker_base(path: str, text: str, build_args: dict[str, str] | None = None, target: str | None = None) -> dict[str, Any]:
    try:
        selection = docker_target_stage(text, build_args, target)
    except ValueError as error:
        raise ParityError(str(error)) from error
    base = selection["ancestors"][-1]
    return {
        "id": f"container-base/{path}/{base['offset']}",
        "origin": f"base:{path}:{base['image']}",
        "image": base["image"],
        "target": target,
        "target_stage": selection,
    }


def _container_base_selection(
    record: dict[str, Any],
    source_base: dict[str, Any] | None,
    definition_path: str,
    definition_text: str,
    build_args: dict[str, str],
    target: str | None = None,
) -> tuple[str, str]:
    _fail(source_base is not None and source_base["category"] == "container-base" and record["base_reference_digest"] == source_base["digest"], f"container base reference identity mismatch for {record['image_id']}")
    final_base = _final_docker_base(definition_path, definition_text, build_args, target)
    resolved = {
        "resolved_base_inventory_id": final_base["id"],
        "resolved_base_origin": final_base["origin"],
        "resolved_base_reference_digest": _digest({"scratch": True}) if final_base["image"] == "scratch" else _digest(final_base["image"]),
    }
    present = set(resolved).intersection(record)
    if present:
        _fail(len(present) == len(resolved) and all(record[key] == value for key, value in resolved.items()), f"container ARG-resolved base mismatch for {record['image_id']}")
        return record["resolved_base_inventory_id"], record["resolved_base_origin"]
    _fail(record["base_inventory_id"] == final_base["id"] and source_base["origin"] == final_base["origin"], f"container final-stage base mismatch for {record['image_id']}")
    return record["base_inventory_id"], source_base["origin"]


def _check_container_resolved_base_input(record: dict[str, Any], build: dict[str, Any], reference: str, base_image: dict[str, Any]) -> None:
    entries = [entry for entry in build.get("local_base_inputs", []) if entry.get("reference") == reference]
    _fail(len(entries) == 1, f"resolved base local proof coverage mismatch for {record['image_id']}:{reference}")
    entry = entries[0]
    _fail(entry["image_manifest_digest"] == record["base_image_digest"] == base_image["manifest_digest"], f"resolved base local manifest mismatch for {record['image_id']}:{reference}")
    _fail(Path(record["base_oci_layout_path"]) == Path(entry["oci_layout_path"]), f"resolved base local layout mismatch for {record['image_id']}:{reference}")
    _fail(base_image["config_digest"] == entry["image_config_digest"] and base_image["diff_ids"] == entry["diff_ids"], f"resolved base local inspection mismatch for {record['image_id']}:{reference}")


def _git_clone_instructions(
    path: str,
    text: str,
    dependency_locks: dict[str, Any],
    resolved_revisions: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    clones = []
    active = None

    def same_directory(clone, directory):
        candidate = posixpath.normpath(directory.strip("'\""))
        destination = posixpath.normpath(clone["destination"])
        return candidate == destination or candidate.endswith("/" + destination)

    def select(clone, kind, value):
        value = value.strip("'\"") if value else ""
        _fail(bool(value) and not value.startswith("-"), f"missing git clone/checkout revision for {clone['lock_key']}")
        resolution_key = f"{clone['lock_key']}:{kind}:{value}"
        revision = value if re.fullmatch(r"[0-9a-f]{40}", value) else (resolved_revisions or {}).get(resolution_key)
        _fail(re.fullmatch(r"[0-9a-f]{40}", revision or "") is not None, f"unresolved git clone revision for {resolution_key}")
        clone["selections"].append({"kind": kind, "value": value, "revision": revision, "resolution_key": resolution_key})

    logical_text = _shell_logical_text(text)
    if not re.search(r"\bgit\s+(?:-C\s+\S+\s+)?clone(?:\s|$)", logical_text):
        return []
    for logical_line in logical_text.splitlines():
        try:
            lexer = shlex.shlex(logical_line, posix=True, punctuation_chars=";&|")
            lexer.whitespace_split = True
            lexer.commenters = "#"
            tokens = list(lexer)
        except ValueError as error:
            raise ParityError(f"invalid shell instruction in {path}: {error}") from error
        commands = []
        command = []
        for token in tokens:
            if token in {"&&", "||", ";", "|", "&"}:
                if command:
                    commands.append(command)
                    command = []
            else:
                command.append(token)
        if command:
            commands.append(command)
        for command in commands:
            if command[0] == "cd":
                if len(command) > 1:
                    active = next((clone for clone in reversed(clones) if same_directory(clone, command[1])), None)
                continue
            if command[0] != "git" or len(command) < 2:
                continue
            index = 1
            directory = None
            if command[index] == "-C":
                _fail(len(command) > index + 2, f"incomplete git -C instruction for {path}")
                directory = command[index + 1]
                index += 2
            if index >= len(command):
                continue
            operation = command[index]
            arguments = command[index + 1:]
            if operation == "clone":
                repository_match = re.search(r"https?://[^\s\"'<>`]+", " ".join(arguments))
                clone_index = len(clones)
                lock_key = f"{path}:git-clone-{clone_index}"
                _fail(repository_match is not None, f"unresolved git clone repository for {path}:{clone_index}")
                repository_url = repository_match.group(0).rstrip(".,;')\"")
                repository_token = next((position for position, argument in enumerate(arguments) if repository_url in argument), None)
                destination = arguments[repository_token + 1].strip("'\"") if repository_token is not None and repository_token + 1 < len(arguments) else ""
                if not destination or destination.startswith("-"):
                    destination = posixpath.basename(urlsplit(repository_url).path).removesuffix(".git")
                clone = {
                    "index": clone_index,
                    "lock_key": lock_key,
                    "repository": repository_url,
                    "destination": destination,
                    "selections": [],
                }
                clones.append(clone)
                active = clone
                for position, argument in enumerate(arguments):
                    if argument in {"--branch", "-b"} and position + 1 < len(arguments):
                        select(clone, "branch", arguments[position + 1])
                    elif argument.startswith("--branch="):
                        select(clone, "branch", argument.split("=", 1)[1])
            elif operation == "checkout":
                candidates = [clone for clone in clones if directory is not None and same_directory(clone, directory)]
                if directory is None and active is not None:
                    candidates = [active]
                _fail(len(candidates) == 1, f"unbound git checkout for {path}:{directory or active}")
                _fail(bool(arguments), f"missing git checkout revision for {candidates[0]['lock_key']}")
                select(candidates[0], "checkout", arguments[-1])

    for clone in clones:
        lock = dependency_locks.get(clone["lock_key"])
        _fail(lock is not None, f"missing dependency lock for {clone['lock_key']}")
        _fail(lock["repository"] == clone["repository"] and re.fullmatch(r"[0-9a-f]{40}", lock["revision"]) is not None, f"mutable or mismatched git clone lock for {clone['lock_key']}")
        _fail(bool(clone["selections"]), f"default HEAD is not locked for {clone['lock_key']}")
        revisions = {selection["revision"] for selection in clone["selections"]}
        _fail(len(revisions) == 1, f"conflicting git clone/checkout revisions for {clone['lock_key']}")
        _fail(revisions == {lock["revision"]}, f"git clone/checkout revision mismatch for {clone['lock_key']}")
        clone["lock"] = lock
        clone["revision"] = lock["revision"]
    return clones


def _source_inventory(
    repository: Path,
    commit: str,
    gitlink_roots: dict[str, str],
    owner_rules: list[dict[str, Any]] | None = None,
    offline_assets: dict[str, Any] | None = None,
    frontend: dict[str, Any] | None = None,
    dependency_locks: dict[str, Any] | None = None,
    resolved_urls: dict[str, str] | None = None,
    runtime_inventory: dict[str, list[str]] | None = None,
    resolved_revisions: dict[str, str] | None = None,
    source_gitlink_mirrors: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    clang_path = (frontend or {}).get("path") or shutil.which("clang")
    _fail(clang_path is not None and Path(clang_path).is_file(), "pinned Clang inventory frontend is unavailable")
    clang_arguments = (frontend or {}).get("arguments", [])
    records: list[dict[str, Any]] = []
    visited: set[tuple[str, str]] = set()
    emitted_release_urls: set[str] = set()

    def sealed_lfs_objects(root: Path, tree_commit: str, prefix: str) -> dict[str, Any] | None:
        candidates = []
        declaration = (source_gitlink_mirrors or {}).get(prefix.rstrip("/")) if prefix else None
        if declaration is not None and Path(declaration["path"]).resolve() == root.resolve():
            candidates.append(declaration)
        for lock in (dependency_locks or {}).values():
            if Path(lock["mirror_path"]).resolve() == root.resolve():
                candidates.append(lock)
            for mirror in lock.get("gitlink_mirrors", {}).values():
                if Path(mirror["path"]).resolve() == root.resolve():
                    candidates.append(mirror)
        matching = [candidate.get("lfs_objects", {}) for candidate in candidates if candidate["revision"] == tree_commit]
        _fail(len(matching) <= 1, f"conflicting sealed LFS evidence for {prefix or root}")
        return matching[0] if matching else None

    def emit_release(url: str, asset: dict[str, Any]) -> None:
        try:
            records.extend(_release_inventory(url, asset))
        except (KeyError, OSError, ValueError, tarfile.TarError, zipfile.BadZipFile) as error:
            raise ParityError(f"invalid offline release {url}: {error}") from error

    def collect(root: Path, tree_commit: str, prefix: str) -> None:
        if prefix and (root / ".git").exists():
            _fail(_git(root, "rev-parse", "HEAD").decode().strip() == tree_commit, f"gitlink HEAD mismatch for {prefix}")
            _fail(_git(root, "status", "--porcelain", "--ignored") == b"", f"dirty gitlink worktree for {prefix}")
        identity = (str(root.resolve()), tree_commit)
        _fail(identity not in visited, f"recursive gitlink cycle at {prefix}")
        visited.add(identity)
        for entry in _repository_entries(root, tree_commit):
            relative_path = entry["path"]
            path = prefix + relative_path
            if not prefix and relative_path in GENERATED_LEDGER_PATHS:
                continue
            if entry["type"] == "commit":
                records.append({"id": f"gitlink/{path}", "category": "gitlink", "origin": f"git:{path}", "digest": _digest({"object": entry["object"], "path": path})})
                nested = gitlink_roots.get(path)
                _fail(nested is not None and Path(nested).is_dir(), f"materialized gitlink missing for {path}")
                collect(Path(nested), entry["object"], f"{path}/")
                continue
            content = _git(root, "show", f"{tree_commit}:{relative_path}")
            digest = "sha256:" + hashlib.sha256(content).hexdigest()
            pointer = _lfs_pointer(content)
            if pointer is not None:
                oid, size = pointer
                bare = _git(root, "rev-parse", "--is-bare-repository").decode().strip() == "true"
                if bare:
                    sealed = sealed_lfs_objects(root, tree_commit, prefix) or {}
                    evidence = sealed.get(oid)
                    _fail(isinstance(evidence, dict), f"missing LFS object for {path}")
                    materialized_path = Path(evidence["path"])
                    _fail(materialized_path.is_file() and materialized_path.stat().st_size == size == evidence.get("size"), f"LFS object size mismatch for {path}")
                else:
                    materialized_path = root / relative_path
                    evidence = None
                    _fail(materialized_path.is_file() and materialized_path.stat().st_size == size, f"LFS object size mismatch for {path}")
                materialized = materialized_path.read_bytes()
                digest = "sha256:" + hashlib.sha256(materialized).hexdigest()
                _fail(digest == f"sha256:{oid}" and (evidence is None or evidence.get("digest") == digest), f"LFS object digest mismatch for {path}")
            records.append({"id": f"target/{path}", "category": "target", "origin": f"git:{path}", "digest": digest})
            try:
                text = content.decode()
            except UnicodeDecodeError:
                continue
            if relative_path.endswith((".h", ".hpp")):
                records.append({"id": f"api/{path}", "category": "api", "origin": f"api:{path}", "digest": digest})
                for declaration in _clang_public_declarations(path, content, clang_path, clang_arguments):
                    symbol = re.sub(r"[^A-Za-z0-9._/-]+", "-", declaration["name"])
                    records.append({
                        "id": f"symbol/{path}/{declaration['offset']}/{declaration['kind']}/{symbol}",
                        "category": "symbol",
                        "origin": f"symbol:{path}:{declaration['qualified_name']}",
                        "digest": _digest({"path": path, **declaration}),
                    })
            for match in re.finditer(r"GST_ELEMENT_REGISTER_DEFINE\s*\(\s*[A-Za-z_]\w*\s*,\s*\"([^\"]+)\"", text):
                factory = match.group(1)
                records.append({"id": f"factory/{path}/{match.start()}/{factory}", "category": "factory", "origin": f"factory:{path}:{factory}", "digest": _digest({"path": path, "factory": factory, "offset": match.start()})})
            for match in re.finditer(r"GST_ELEMENT_REGISTER\s*\(\s*([A-Za-z_]\w*)\s*\)", text):
                factory = match.group(1)
                records.append({"id": f"factory/{path}/{match.start()}/{factory}", "category": "factory", "origin": f"factory:{path}:{factory}", "digest": _digest({"path": path, "factory": factory, "offset": match.start()})})
            for match in re.finditer(r"gst_element_register\s*\([^,]+,\s*\"([^\"]+)\"", text):
                factory = match.group(1)
                records.append({"id": f"factory/{path}/{match.start()}/{factory}", "category": "factory", "origin": f"factory:{path}:{factory}", "digest": _digest({"path": path, "factory": factory, "offset": match.start()})})
            for match in re.finditer(r"gst_element_register\s*\(\s*[^,]+,\s*([A-Za-z_]\w*)\s*,", text):
                variable = match.group(1)
                assignment = re.search(rf"\b{re.escape(variable)}\s*=\s*g_strdup_printf\s*\(\s*\"([^\"]+)\"", text)
                expression = assignment.group(1) if assignment else variable
                records.append({"id": f"factory/{path}/{match.start()}/{variable}", "category": "factory", "origin": f"factory-computed:{path}:{variable}", "digest": _digest({"path": path, "variable": variable, "expression": expression, "offset": match.start()})})
            definitions = {
                match.group(1): match.group(2)
                for match in re.finditer(r"(?m)^\s*#define\s+([A-Za-z_]\w*)\s+(\"[^\"]+\")", text)
            }
            for match in re.finditer(r"(?m)^\s*(?:const\s+)?(?:char|gchar)\s*\*\s*([A-Za-z_]\w*)\s*=\s*(\"[^\"]+\")", text):
                definitions[match.group(1)] = match.group(2)
            python_downloads = []
            if relative_path.endswith((".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".hip", ".cu", ".cuh")):
                load_sites = _clang_dynamic_loads(path, content, clang_path, clang_arguments)
            elif relative_path.endswith(".py"):
                def openclip_config_reader(candidate):
                    logical_path = posixpath.normpath(candidate)
                    if prefix:
                        if not logical_path.startswith(prefix):
                            return None
                        source_path = logical_path[len(prefix):]
                    else:
                        source_path = logical_path
                    if source_path.startswith(("/", "../")) or source_path == "..":
                        return None
                    try:
                        return _git(root, "show", f"{tree_commit}:{source_path}")
                    except (ParityError, subprocess.CalledProcessError):
                        return None
                def openclip_directory_reader(candidate):
                    logical_path = posixpath.normpath(candidate)
                    if prefix:
                        if not logical_path.startswith(prefix):
                            return None
                        source_path = logical_path[len(prefix):]
                    else:
                        source_path = logical_path
                    if source_path.startswith(("/", "../")) or source_path == "..":
                        return None
                    directory_prefix = source_path.rstrip("/") + "/" if source_path not in {"", "."} else ""
                    entries = []
                    for entry in _repository_entries(root, tree_commit):
                        if not entry["path"].startswith(directory_prefix):
                            continue
                        name = entry["path"][len(directory_prefix):]
                        if not name or "/" in name:
                            continue
                        item = {"name": name, "type": "other"}
                        if entry["mode"] == "120000":
                            item["type"] = "symlink"
                        elif entry["type"] == "blob" and entry["mode"] in {"100644", "100755"}:
                            content = _git(root, "show", f"{tree_commit}:{entry['path']}")
                            item.update(type="file", digest="sha256:" + hashlib.sha256(content).hexdigest())
                        entries.append(item)
                    return entries
                load_sites, python_downloads = _python_dynamic_inventory(
                    path, text, resolved_urls, resolved_revisions, openclip_config_reader, openclip_directory_reader,
                )
            else:
                load_sites = []
            for offset, expression in load_sites:
                resolved = definitions.get(expression, expression)
                literal = resolved[1:-1] if resolved.startswith(("\"", "'")) else None
                load_identity = literal or expression
                id_identity = re.sub(r"[^A-Za-z0-9._/-]+", "-", load_identity)
                origin = f"dynamic:{path}:{load_identity}" if literal else f"dynamic-expression:{path}:{expression}"
                records.append({"id": f"dynamic/{path}/{offset}/{id_identity}", "category": "dynamic", "origin": origin, "digest": _digest({"path": path, "library": literal, "expression": expression, "offset": offset})})
            def expand_url(value: str, offset: int | None = None, source_text: str | None = None) -> str:
                source = text if source_text is None else source_text
                prefix = source if offset is None else source[:offset]
                variables = {}
                events = [
                    (match.start(), match)
                    for pattern in (r"(?m)^\s*(?:set\s*\(\s*|export\s+)?([A-Za-z_]\w*)[\s:=]+[\"']?([^\s\"')]+)", r"(?m)^\s*unset\s+([A-Za-z_]\w*)\s*$")
                    for match in re.finditer(pattern, prefix)
                ]
                for _, assignment in sorted(events, key=lambda event: event[0]):
                    if assignment.group(0).lstrip().startswith("unset"):
                        variables.pop(assignment.group(1), None)
                    else:
                        variables[assignment.group(1)] = assignment.group(2)
                for _ in range(16):
                    expanded = re.sub(r"\$\{([A-Za-z_]\w*)\}|\$([A-Za-z_]\w*)", lambda match: variables.get(match.group(1) or match.group(2), match.group(0)), value)
                    if expanded == value:
                        break
                    value = expanded
                return value

            for match in re.finditer(r"FetchContent_Declare\s*\(\s*([A-Za-z0-9_-]+)(.*?)\)", text, re.DOTALL):
                name, body = match.group(1), match.group(2)
                repository_match = re.search(r"\bGIT_REPOSITORY\s+([^\s]+)", body)
                tag_match = re.search(r"\bGIT_TAG\s+([^\s]+)", body)
                _fail(repository_match is not None and tag_match is not None, f"incomplete FetchContent identity for {path}:{name}")
                repository_url = expand_url(repository_match.group(1).strip("'\""), match.start())
                tag = expand_url(tag_match.group(1).strip("'\""), match.start())
                _fail(re.fullmatch(r"[0-9a-f]{40}", tag) is not None, f"mutable FetchContent revision for {path}:{name}:{tag}")
                lock_key = f"{path}:{name}"
                lock = (dependency_locks or {}).get(lock_key)
                _fail(lock is not None, f"missing dependency lock for {lock_key}")
                _fail(lock["repository"] == repository_url and lock["revision"] == tag, f"dependency lock identity mismatch for {lock_key}")
                mirror_digest = _dependency_mirror_digest(lock, lock_key)
                records.append({"id": f"dependency/{path}/{name}", "category": "dependency", "origin": f"fetch:{path}:{name}", "digest": _digest({"repository": repository_url, "revision": tag, "mirror": mirror_digest, "license": lock["license_evidence"]})})
            for clone in _git_clone_instructions(path, text, dependency_locks or {}, resolved_revisions):
                lock = clone["lock"]
                mirror_digest = _dependency_mirror_digest(lock, clone["lock_key"])
                records.append({
                    "id": f"dependency/{path}/git-clone-{clone['index']}",
                    "category": "dependency",
                    "origin": f"git-clone:{path}:{clone['repository']}",
                    "digest": _digest({
                        "repository": clone["repository"],
                        "revision": clone["revision"],
                        "selection": clone["selections"],
                        "mirror": mirror_digest,
                        "license": lock["license_evidence"],
                    }),
                })
            logical_text = _shell_logical_text(text)
            urls = []
            shell_variables = {}
            container_lines = []

            def shell_command_text(line: str) -> str:
                single = double = escaped = False
                for index, character in enumerate(line):
                    if escaped:
                        escaped = False
                        continue
                    if character == "\\" and not single:
                        escaped = True
                        continue
                    if character == "'" and not double:
                        single = not single
                    elif character == '"' and not single:
                        double = not double
                    elif character == "#" and not single and not double and (index == 0 or line[index - 1].isspace()):
                        return line[:index]
                return line

            for line in logical_text.splitlines():
                assignment = re.match(r"^\s*(?:export\s+)?([A-Za-z_]\w*)=(?:\"([^\"]*)\"|'([^']*)'|([^\s]+))\s*$", line)
                if assignment is not None:
                    shell_variables[assignment.group(1)] = next(value for value in assignment.groups()[1:] if value is not None)
                    container_lines.append(line)
                    continue
                unset = re.match(r"^\s*unset\s+([A-Za-z_]\w*)\s*$", line)
                if unset is not None:
                    shell_variables.pop(unset.group(1), None)
                    container_lines.append(line)
                    continue
                expanded_line = shell_command_text(line)
                download = re.search(r"\b(?:curl|wget|docker\s+pull)\b", expanded_line)
                if download is not None:
                    had_references = False
                    for _ in range(16):
                        references = list(dict.fromkeys(re.findall(r"\$\{([A-Za-z_]\w*)\}|\$([A-Za-z_]\w*)", expanded_line)))
                        if not references:
                            break
                        had_references = True
                        changed = False
                        for name_match in references:
                            name = name_match[0] or name_match[1]
                            value = shell_variables.get(name) or (resolved_urls or {}).get(f"{path}:${name}")
                            _fail(bool(value), f"unresolved shell download URL for {path}:${name}")
                            substituted = re.sub(rf"\$\{{{name}\}}|\${name}\b", value, expanded_line)
                            changed = changed or substituted != expanded_line
                            expanded_line = substituted
                        if not changed:
                            break
                    else:
                        _fail(False, f"shell download expansion did not reach a fixed point for {path}:{line.strip()}")
                    _fail(not re.search(r"\$\{?[A-Za-z_]", expanded_line), f"residual shell download reference for {path}:{line.strip()}")
                    if had_references and re.search(r"https?://", expanded_line) is None and "docker pull" not in expanded_line:
                        _fail(False, f"unsupported shell download URL for {path}:{line.strip()}")
                    if not had_references and re.search(r"https?://", expanded_line) is None and "docker pull" not in expanded_line:
                        _fail(False, f"nonliteral shell download arguments for {path}:{line.strip()}")
                container_lines.append(expanded_line)
                line_offset = logical_text.find(line)
                for match in re.finditer(r"https?://[^\s\"'<>`]+", expanded_line):
                    raw_url = match.group(0).rstrip(".,;")
                    while raw_url.endswith(")") and raw_url.count(")") > raw_url.count("("):
                        raw_url = raw_url[:-1]
                    urls.append((raw_url, line_offset + match.start()))
            container_text = "\n".join(container_lines)
            for index, (source_url, match_offset) in enumerate(urls):
                url = expand_url(source_url, match_offset, logical_text)
                if re.search(r"\$\{?[A-Za-z_]", url):
                    url = (resolved_urls or {}).get(f"{path}:{source_url}", url)
                _fail(not re.search(r"\$\{?[A-Za-z_]", url), f"unresolved computed URL for {path}:{source_url}")
                records.append({"id": f"url/{path}/{index}", "category": "url", "origin": f"url:{path}:{url}", "digest": _digest(url)})
                line_end = logical_text.find("\n", match_offset)
                line = logical_text[logical_text.rfind("\n", 0, match_offset) + 1:line_end if line_end >= 0 else len(logical_text)]
                downloaded = bool(re.search(r"\b(?:wget|curl|git\s+clone|docker\s+pull|download|FetchContent|pip\s+install)\b", line))
                archive_url = urlsplit(url).path.endswith((".deb", ".tbz2", ".whl", ".tar.gz", ".zip", ".tar", ".tar.xz", ".tar.bz2"))
                if downloaded:
                    _fail(not re.search(r"/(?:raw|blob)/(?:main|master)(?:/|$)|(?:[?&](?:ref|branch)=)(?:main|master)(?:&|$)", url), f"mutable downloaded content for {url}")
                if archive_url or (downloaded and "git clone" not in line):
                    records.append({"id": f"release/{path}/{index}", "category": "release", "origin": f"release:{path}:{url}", "digest": _digest(url)})
                    asset = (offline_assets or {}).get(url)
                    _fail(asset is not None, f"missing offline {'release' if archive_url else 'input'} asset for {url}")
                    if not archive_url:
                        _fail(asset.get("kind") == "file", f"non-archive download requires file evidence for {url}")
                    if url not in emitted_release_urls:
                        emit_release(url, asset)
                        emitted_release_urls.add(url)
            legacy_http_callsites = {}
            legacy_huggingface_callsites = {}
            for download in python_downloads:
                if not download["url"]:
                    legacy_key = f"{path}:{download['expression']}"
                    callsites = legacy_huggingface_callsites if "revision" in download else legacy_http_callsites
                    callsites.setdefault(legacy_key, set()).add(download["resolution_key"])
            dynamic_http_resolution_keys = {
                download["resolution_key"] for download in python_downloads
                if "revision" not in download and not download["url"]
            }
            def validate_huggingface_url(download, url):
                endpoint = download.get("endpoint")
                if not endpoint:
                    return
                parts = urlsplit(url)
                _fail(url.startswith(endpoint + "/") and not parts.query and not parts.fragment, f"Hugging Face endpoint/resolution contradiction for {download['resolution_key']}")
                repo_type = download.get("repo_type")
                endpoint_path = urlsplit(endpoint).path.rstrip("/")
                prefix = ""
                if repo_type is not None:
                    prefix = {"model": "", "dataset": "datasets/", "space": "spaces/", "kernel": "kernels/"}.get(repo_type)
                    _fail(prefix is not None, f"unsupported Hugging Face repository type for {download['resolution_key']}")
                    _fail(parts.path.startswith(endpoint_path + "/" + prefix), f"Hugging Face repository-type/resolution contradiction for {download['resolution_key']}")
                repository = download.get("repository_identity")
                if repository:
                    relative_path = posixpath.normpath(re.sub(r"%2[eE]", ".", parts.path[len(endpoint_path):]))
                    expected_repository = posixpath.normpath(f"/{prefix}{repository}/")
                    _fail(relative_path.startswith(expected_repository), f"Hugging Face repository/resolution contradiction for {download['resolution_key']}")
                revision = download.get("revision")
                if revision:
                    encoded_revision = quote(revision, safe="")
                    if download["kind"] == "snapshot":
                        _fail(parts.path.endswith(f"/tree/{encoded_revision}"), f"Hugging Face revision/resolution contradiction for {download['resolution_key']}")
                    else:
                        _fail(f"/resolve/{encoded_revision}/" in parts.path, f"Hugging Face revision/resolution contradiction for {download['resolution_key']}")
                filename = download.get("filename")
                if filename:
                    _fail(parts.path.endswith("/" + quote(filename)), f"Hugging Face filename/resolution contradiction for {download['resolution_key']}")

            openclip_tokenizer_sources = {}
            openclip_text_model_sources = {}
            openclip_tokenizer_revisions = {}
            openclip_local_tokenizer_configs = set()
            openclip_simple_tokenizer_configs = set()
            for config_download in list(python_downloads):
                if not config_download.get("openclip_config"):
                    continue
                config_url = config_download["url"] or (resolved_urls or {}).get(config_download.get("url_resolution_key", config_download["resolution_key"]))
                config_url = config_url or (resolved_urls or {}).get(f"{path}:{config_download['expression']}")
                config_asset = (offline_assets or {}).get(config_url)
                if config_asset is None:
                    continue
                try:
                    document = json.loads(_offline_member_bytes(config_asset, posixpath.basename(urlsplit(config_url).path)).decode())
                except (UnicodeError, json.JSONDecodeError) as error:
                    raise ParityError(f"invalid OpenCLIP config for {config_url}") from error
                if config_download["api"] in {"create_model", "create_model_and_transforms", "create_model_from_pretrained"}:
                    _fail(isinstance(document, dict) and "model_cfg" in document, f"invalid OpenCLIP model config for {config_url}")
                model_config = document.get("model_cfg", document)
                if config_download["api"] in {"create_model", "create_model_and_transforms", "create_model_from_pretrained"}:
                    _fail(_valid_openclip_model_config(model_config), f"invalid OpenCLIP model config for {config_url}")
                outer_model_config = document.get("model_cfg") if isinstance(document, dict) else None
                if outer_model_config:
                    _fail(isinstance(outer_model_config, dict), f"invalid OpenCLIP model config for {config_url}")
                    text_config = outer_model_config.get("text_cfg", {})
                    _fail(isinstance(text_config, dict), f"invalid OpenCLIP model config for {config_url}")
                else:
                    text_config = {}
                config_resolution_key = config_download["config_resolution_key"]
                tokenizer_source = text_config.get("hf_tokenizer_name")
                if tokenizer_source is not None and not isinstance(tokenizer_source, str):
                    raise ParityError(f"invalid OpenCLIP tokenizer source for {path}:{config_download['expression']}")
                if not outer_model_config:
                    openclip_tokenizer_sources[config_resolution_key] = config_download["repository_identity"]
                elif not tokenizer_source:
                    openclip_simple_tokenizer_configs.add(config_resolution_key)
                    openclip_tokenizer_sources[config_resolution_key] = None
                elif tokenizer_source.startswith((".", "/")):
                    openclip_local_tokenizer_configs.add(config_resolution_key)
                    openclip_tokenizer_sources[config_resolution_key] = None
                else:
                    openclip_tokenizer_sources[config_resolution_key] = tokenizer_source
                if any(download.get("tokenizer") and download["config_resolution_key"] == config_resolution_key for download in python_downloads):
                    tokenizer_kwargs = text_config.get("tokenizer_kwargs", {})
                    _fail(isinstance(tokenizer_kwargs, dict), f"invalid OpenCLIP tokenizer kwargs for {path}:{config_download['expression']}")
                    if "revision" in tokenizer_kwargs:
                        revision = tokenizer_kwargs["revision"]
                        openclip_tokenizer_revisions[config_resolution_key] = (True, revision)
                    else:
                        openclip_tokenizer_revisions[config_resolution_key] = (False, None)
                text_model_name = text_config.get("hf_model_name")
                text_pretrained_states = config_download.get("openclip_text_pretrained_states", [True])
                text_pretrained = any(state is not False for state in text_pretrained_states)
                openclip_text_model_sources[config_resolution_key] = (text_model_name, text_pretrained)
                if text_model_name:
                    existing_keys = {item["resolution_key"] for item in python_downloads}
                    for text_api, text_key, text_tower in (
                        ("AutoConfig.from_pretrained", config_resolution_key + ":text-config", "config"),
                        ("AutoModel.from_pretrained", config_resolution_key + ":text-model", "model"),
                    ):
                        if text_key in existing_keys or text_tower == "model" and not text_pretrained:
                            continue
                        text_revision = (resolved_revisions or {}).get(text_key)
                        text_url = f"https://huggingface.co/{text_model_name}/tree/{quote(text_revision, safe='')}" if text_revision else None
                        python_downloads.append({
                            "url": text_url, "expression": config_download["expression"], "offset": config_download["offset"],
                            "revision": text_revision, "revision_expression": "", "resolution_key": text_key,
                            "kind": "snapshot", "api": text_api, "repo_type": "model", "filename": None,
                            "endpoint": "https://huggingface.co", "repository_identity": text_model_name,
                            "text_tower": text_tower, "config_resolution_key": config_resolution_key,
                            "openclip_text_pretrained": text_pretrained,
                        })
            unresolved_openclip = next((download for download in python_downloads if download.get("openclip_unresolved")), None)
            _fail(unresolved_openclip is None, f"unresolved OpenCLIP local model for {path}:{unresolved_openclip['expression'] if unresolved_openclip else ''}")
            for download in python_downloads:
                expression = download["expression"]
                legacy_key = f"{path}:{expression}"
                huggingface = "revision" in download
                if download.get("tokenizer"):
                    _fail(download.get("openclip_caller_revision_valid", True), f"invalid OpenCLIP tokenizer revision for {path}:{expression}")
                    _fail(download.get("openclip_tokenizer_kwargs_valid", True), f"invalid OpenCLIP tokenizer kwargs for {path}:{expression}")
                    config_revision_present, config_revision = openclip_tokenizer_revisions.get(
                        download["config_resolution_key"],
                        (download.get("openclip_tokenizer_revision_present", False), download.get("openclip_tokenizer_revision")),
                    )
                    caller_revision_expression = download.get("revision_expression", "")
                    if caller_revision_expression:
                        tokenizer_revision = download["revision"] or (resolved_revisions or {}).get(download["resolution_key"])
                    elif config_revision_present:
                        _fail(isinstance(config_revision, str), f"invalid OpenCLIP tokenizer revision for {path}:{expression}")
                        tokenizer_revision = config_revision
                    else:
                        tokenizer_revision = download["revision"] or (resolved_revisions or {}).get(download["resolution_key"])
                    download = {**download, "revision": tokenizer_revision}
                    if download["config_resolution_key"] in openclip_local_tokenizer_configs:
                        download = {**download, "local_tokenizer": True}
                    if download["config_resolution_key"] in openclip_simple_tokenizer_configs:
                        download = {**download, "simple_tokenizer": True}
                _fail(not download.get("collection_open"), f"dynamic data_files collection requires per-element evidence for {path}:{expression}")
                _fail(not download.get("openclip_unresolved"), f"unresolved OpenCLIP local model for {path}:{expression}")
                revision_validation_only = download.get("kind") == "local-tokenizer-revision"
                if huggingface and not download.get("simple_tokenizer") and (revision_validation_only or not download.get("local_tokenizer") or download.get("revision_expression")):
                    _fail(re.fullmatch(r"[0-9a-f]{40}", download.get("revision") or "") is not None, f"mutable or unresolved Hugging Face revision for {path}:{expression}")
                if download.get("simple_tokenizer"):
                    continue
                if download.get("text_tower"):
                    fallback_text_model = download["repository_identity"] if download.get("openclip_local_config") else None
                    text_model_name, text_pretrained = openclip_text_model_sources.get(
                        download["config_resolution_key"],
                        (fallback_text_model, download.get("openclip_text_pretrained", True)),
                    )
                    if text_model_name and not (download["text_tower"] == "model" and not text_pretrained):
                        download = {
                            **download, "repository_identity": text_model_name,
                            "url": f"https://huggingface.co/{text_model_name}/tree/{quote(download['revision'], safe='')}",
                        }
                if download.get("tokenizer"):
                    tokenizer_source = openclip_tokenizer_sources.get(download["config_resolution_key"], download["repository_identity"])
                    if tokenizer_source:
                        download = {
                            **download, "repository_identity": tokenizer_source,
                            "url": f"https://huggingface.co/{tokenizer_source}/tree/{quote(download['revision'], safe='')}",
                        }
                resolved_url = (resolved_urls or {}).get(download.get("url_resolution_key", download["resolution_key"]))
                _fail(
                    not download["url"] or download["resolution_key"] in dynamic_http_resolution_keys or resolved_url is None or resolved_url == download["url"],
                    f"contradictory Python download URL resolver for {download['resolution_key']}: static={download['url']} resolved={resolved_url}",
                )
                if (huggingface or download.get("data_file")) and download["url"] and legacy_key in (resolved_urls or {}):
                    _fail((resolved_urls or {})[legacy_key] == download["url"], f"contradictory legacy Python download URL resolver for {legacy_key}")
                url = download["url"] or resolved_url
                if not url and legacy_key in (resolved_urls or {}):
                    if huggingface:
                        _fail(len(legacy_huggingface_callsites[legacy_key]) == 1, f"legacy Hugging Face download URL resolver is ambiguous for {legacy_key}; use callsite-specific resolution keys")
                    else:
                        _fail(len(legacy_http_callsites[legacy_key]) == 1, f"legacy Python download URL resolver is ambiguous for {legacy_key}; use callsite-specific resolution keys")
                    url = (resolved_urls or {})[legacy_key]
                if download.get("text_tower"):
                    fallback_text_model = download["repository_identity"] if download.get("openclip_local_config") else None
                    text_model_name, text_pretrained = openclip_text_model_sources.get(
                        download["config_resolution_key"],
                        (fallback_text_model, download.get("openclip_text_pretrained", True)),
                    )
                    if not text_model_name or download["text_tower"] == "model" and not text_pretrained:
                        continue
                    expected_url = f"https://huggingface.co/{text_model_name}/tree/{quote(download['revision'], safe='')}"
                    _fail(resolved_url is None or resolved_url == expected_url, f"Hugging Face text-tower repository/resolution contradiction for {download['resolution_key']}")
                    url = expected_url
                    download = {**download, "url": expected_url, "repository_identity": text_model_name}
                if download.get("local_tokenizer"):
                    continue
                if download.get("tokenizer"):
                    tokenizer_source = openclip_tokenizer_sources.get(download["config_resolution_key"], download["repository_identity"])
                    if tokenizer_source:
                        expected_url = f"https://huggingface.co/{tokenizer_source}/tree/{quote(download['revision'], safe='')}"
                        _fail(resolved_url is None or resolved_url == expected_url, f"Hugging Face tokenizer repository/resolution contradiction for {download['resolution_key']}")
                        url = expected_url
                        download = {**download, "url": expected_url, "repository_identity": tokenizer_source}
                if url:
                    validate_huggingface_url(download, url)
                _fail(bool(url), f"unresolved Python download URL for {path}:{expression}")
                _fail(urlsplit(url).scheme in {"http", "https"}, f"unsupported Python download URL for {path}:{url}")
                download_identity_key = f"{download['resolution_key']}:{url}" if download.get("data_file") or download.get("text_tower") or "revision" in download else f"{download['offset']}:{expression}:{url}"
                download_identity = hashlib.sha256(download_identity_key.encode()).hexdigest()
                records.append({"id": f"url/{path}/python-{download_identity}", "category": "url", "origin": f"url:{path}:{url}", "digest": _digest(url)})
                archive_url = urlsplit(url).path.endswith((".deb", ".tbz2", ".whl", ".tar.gz", ".zip", ".tar", ".tar.xz", ".tar.bz2"))
                records.append({"id": f"release/{path}/python-{download_identity}", "category": "release", "origin": f"release:{path}:{url}", "digest": _digest(url)})
                asset = (offline_assets or {}).get(url)
                _fail(asset is not None, f"missing offline input asset for {url}")
                if "kind" in download:
                    expected_kind = download["kind"]
                    _fail(asset.get("kind", "archive") == expected_kind, f"download requires {expected_kind} evidence for {url}")
                elif not archive_url:
                    _fail(asset.get("kind") == "file", f"non-archive download requires file evidence for {url}")
                if download.get("revision"):
                    _fail(asset["revision"] == download["revision"], f"download revision mismatch for {url}")
                if url not in emitted_release_urls:
                    emit_release(url, asset)
                    emitted_release_urls.add(url)
            if posixpath.basename(path).startswith("source4_") and path.endswith(".txt"):
                records.append({"id": f"sample/{path}", "category": "sample", "origin": f"sample:{path}", "digest": digest})
            if (relative_path.startswith("src/apps/") and relative_path.endswith(("Makefile", "CMakeLists.txt"))) or (relative_path.startswith("src/service-maker/sources/apps/") and relative_path.endswith(("CMakeLists.txt", ".py"))):
                records.append({"id": f"sample/{posixpath.dirname(path)}", "category": "sample", "origin": f"sample:{posixpath.dirname(path)}", "digest": digest})
            if relative_path.startswith("example_prompts/") or (relative_path.startswith("tools/inference_builder/") and relative_path.endswith((".yaml", ".yml"))) or (relative_path.startswith("deepstream_libraries/scripts/") and relative_path.endswith(".py")):
                records.append({"id": f"workflow/{path}", "category": "workflow", "origin": f"workflow:{path}", "digest": digest})
            if relative_path == "deepstream_libraries/scripts/run_testcases.sh":
                for case_match in re.finditer(r"(?m)^\s*([A-Za-z0-9_./*-]+)\)", text):
                    case_id = case_match.group(1)
                    records.append({"id": f"workflow/{path}/{case_match.start()}/{case_id}", "category": "workflow", "origin": f"workflow-case:{path}:{case_id}", "digest": _digest({"path": path, "case": case_id})})
            docker_arguments = dict(re.findall(r"(?m)^\s*ARG\s+([A-Za-z_]\w*)=([^\s#]+)", text))
            if _container_definition_context(path, text):
                records.append({"id": f"container-definition/{path}", "category": "container-definition", "origin": f"container-definition:{path}", "digest": digest})
                for stage in _docker_stages(text):
                    if stage["base"] is None:
                        image = stage["image"]
                        records.append({"id": f"container-base/{path}/{stage['offset']}", "category": "container-base", "origin": f"base:{path}:{image}", "digest": _digest({"scratch": True}) if image == "scratch" else _digest(image)})
            for match in re.finditer(r"\bdocker\s+(?:pull|run)\s+([^\s]+)", container_text):
                image = match.group(1).strip("'\"")
                records.append({"id": f"container-base/{path}/{match.start()}", "category": "container-base", "origin": f"base:{path}:{image}", "digest": _digest(image)})
            for match in re.finditer(r"\bdocker\s+build\s+([^\n]+)", container_text):
                arguments = match.group(1)
                tags = re.findall(r"(?:^|\s)(?:-t|--tag)(?:=|\s+)([^\s]+)", arguments)
                for tag_index, image in enumerate(tags):
                    records.append({"id": f"container-image/{path}/{match.start()}/{tag_index}", "category": "container-image", "origin": f"container-image:{path}:{image}", "digest": _digest({"definition": path, "content": digest, "image": image, "arguments": docker_arguments})})
        visited.remove(identity)

    collect(repository, commit, "")
    for url, asset in (offline_assets or {}).items():
        if url not in emitted_release_urls:
            emit_release(url, asset)
            emitted_release_urls.add(url)
    for record in list(records):
        origin = record["origin"]
        if not origin.startswith(("factory-computed:", "dynamic-expression:")):
            continue
        resolutions = (runtime_inventory or {}).get(origin)
        _fail(bool(resolutions) and len(resolutions) == len(set(resolutions)), f"missing runtime inventory resolution for {origin}")
        category = "factory" if origin.startswith("factory-computed:") else "dynamic"
        for value in resolutions:
            records.append({
                "id": f"{category}-runtime/{record['id']}/{value}",
                "category": category,
                "origin": f"{category}-runtime:{origin}:{value}",
                "digest": _digest({"computed": record["digest"], "resolved": value}),
            })
    for record in records:
        candidates = sorted((rule for rule in owner_rules or [] if record["id"].startswith(rule["prefix"])), key=lambda rule: len(rule["prefix"]))
        _fail(bool(candidates), f"unowned inventory record {record['id']}")
        owner = candidates[-1]
        record["component_id"] = owner["component_id"]
        record["behavior_id"] = owner["behavior_id"]
    records.sort(key=lambda record: (record["category"], record["id"]))
    _fail(len({record["id"] for record in records}) == len(records), "duplicate generated inventory ID")
    return records


def _verify_detached_ledger(data: dict[str, Any]) -> None:
    acceptance = data["acceptance_run"]
    resolved_repository = Path(acceptance["repository_root"]).resolve()
    ledger_path = Path(acceptance["populated_ledger_path"]).resolve()
    _fail(not ledger_path.is_relative_to(resolved_repository), "populated ledger must be detached from the evaluation checkout")
    canonical_ledger = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    _fail(ledger_path.is_file() and ledger_path.read_bytes() == canonical_ledger, "detached populated ledger mismatch")
    manifest_path = Path(acceptance["generated_file_manifest_path"])
    _fail(manifest_path.is_absolute() and not manifest_path.resolve().is_relative_to(resolved_repository), "generated-file manifest must be detached from the evaluation checkout")
    _fail(_file_digest(manifest_path) == acceptance["generated_file_manifest_digest"], "generated-file manifest digest mismatch")
    try:
        generated_manifest = json.loads(manifest_path.read_text())
    except json.JSONDecodeError as error:
        raise ParityError("invalid generated-file manifest") from error
    _fail(generated_manifest.get("schema_version") == 1 and generated_manifest.get("populated_ledger_path") == str(ledger_path), "generated-file ledger binding mismatch")
    _fail(isinstance(generated_manifest.get("entries"), list) and bool(generated_manifest["entries"]), "generated-file manifest must not be empty")
    actual_entries = {}
    generated_roots = acceptance.get("generated_roots", [])
    _fail(bool(generated_roots), "missing generated evidence roots")
    excluded = {ledger_path, manifest_path.resolve()}
    for root_value in generated_roots:
        root = Path(root_value)
        _fail(root.is_absolute() and root.is_dir() and not root.resolve().is_relative_to(resolved_repository), f"invalid generated evidence root {root}")
        for entry in snapshot_tree(root)["entries"]:
            if entry["type"] not in {"file", "symlink"}:
                continue
            path = root / entry["path"]
            if path.resolve() in excluded:
                continue
            item = {"type": entry["type"]}
            if entry["type"] == "file":
                item["digest"] = entry["digest"]
            else:
                item["target"] = entry["target"]
            actual_entries[str(path)] = item
    declared_entries = {}
    for entry in generated_manifest["entries"]:
        path = Path(entry["path"])
        _fail(path.is_absolute() and not path.resolve().is_relative_to(resolved_repository), f"tracked generated evidence {path}")
        _fail(str(path) not in declared_entries, f"duplicate generated evidence entry {path}")
        declared_entries[str(path)] = {key: value for key, value in entry.items() if key != "path"}
    _fail(declared_entries == actual_entries, f"generated-file coverage mismatch: missing={sorted(set(actual_entries) - set(declared_entries))}, unexpected={sorted(set(declared_entries) - set(actual_entries))}")
    source_roots = [resolved_repository, *[Path(path).resolve() for path in acceptance.get("gitlink_roots", {}).values()]]
    immutable_inputs = set()
    for item in acceptance.get("immutable_inputs", []):
        path = Path(item["path"])
        kind = item.get("kind")
        _fail(path.is_absolute() and kind in {"host-tool", "system-runtime", "source-runner", "parser-module", "system-python", "system-python-tree"} and bool(item.get("reviewer")), "invalid immutable input declaration")
        if kind == "system-python-tree":
            _fail(path.is_dir() and _tree_identity(path)[0] == item["digest"], f"immutable Python tree identity mismatch for {path}")
        else:
            _fail(_file_digest(path) == item["digest"], f"immutable input identity mismatch for {path}")
        immutable_inputs.add(str(path.resolve()))

    def check_references(value: Any, parent_key: str | None = None) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                registry_path = parent_key in {"trusted_keys", "asset_documents", "grant_bodies", "grant_signatures"}
                if isinstance(item, str) and (key == "path" or key.endswith("_path") or registry_path):
                    path = Path(item)
                    if path.resolve() in excluded:
                        continue
                    if path.is_absolute() and path.is_file() and not any(path.is_relative_to(root) for root in source_roots):
                        _fail(str(path) in actual_entries or str(path.resolve()) in immutable_inputs, f"unmanifested generated evidence reference {path}")
                check_references(item, key)
        elif isinstance(value, list):
            for item in value:
                check_references(item, parent_key)

    check_references(data)


def _verify_repository_catalog(data: dict[str, Any]) -> None:
    repository = Path(data["acceptance_run"]["repository_root"])
    _fail(repository.is_dir(), "acceptance repository root is unavailable")
    commit = _git(repository, "rev-parse", "HEAD").decode().strip()
    _fail(commit == data["evaluation_commit"], "acceptance checkout commit mismatch")
    _fail(_git(repository, "status", "--porcelain") == b"", "acceptance checkout is not clean")
    _fail(_git(repository, "status", "--porcelain", "--ignored") == b"", "ignored build inputs in acceptance checkout")
    consumed_gitlinks = _verify_physical_repository(repository, commit, data["acceptance_run"]["gitlink_roots"])
    _fail(consumed_gitlinks == set(data["acceptance_run"]["gitlink_roots"]), "materialized gitlink coverage mismatch")
    entries = _repository_entries(repository, commit)
    _fail(not any(entry["path"].startswith("docs/design/generated/") for entry in entries), "tracked generated ledger/evidence entries")
    _fail(data["baseline_catalog"]["source_tree_digest"] == _source_tree_digest(entries, data["acceptance_run"]["gitlink_roots"]), "acceptance source tree digest mismatch")
    _fail(_git(repository, "remote", "get-url", "origin").decode().strip() == data["acceptance_run"]["source_repository"], "acceptance source repository mismatch")
    source_mirror = data["acceptance_run"].get("source_mirror")
    _fail(source_mirror is not None, "source-offer mirror missing")
    _dependency_mirror_digest(
        {**source_mirror, "repository": data["acceptance_run"]["source_repository"], "mirror_path": source_mirror["path"], "mirror_type": "bare-git", "mirror_digest": source_mirror["digest"]},
        "source-offer",
        {path: mirror["path"] for path, mirror in data["acceptance_run"].get("source_gitlink_mirrors", data["acceptance_run"]["gitlink_roots"]).items()},
        data["acceptance_run"].get("source_gitlink_mirrors", {}),
    )
    _fail(source_mirror["revision"] == commit and source_mirror["checkout_digest"] == data["baseline_catalog"]["source_tree_digest"], "source-offer revision/tree mismatch")
    catalog_entry = next((entry for entry in entries if entry["path"] == CATALOG_RELPATH and entry["type"] == "blob"), None)
    _fail(catalog_entry is not None, "independent baseline catalog is not tracked")
    template = json.loads(_git(repository, "show", f"{commit}:{CATALOG_RELPATH}"))
    generated = {key: value for key, value in data["baseline_catalog"].items() if key not in {"evaluation_commit", "source_tree_digest", "catalog_digest"}}
    _fail(generated == template, "independent baseline catalog mismatch")
    _unique([record["integration_commit"] for record in data["baseline_catalog"]["prs"]], "PR integration commits")
    for record in data["baseline_catalog"]["prs"]:
        merge_commit = record.get("integration_commit")
        _fail(merge_commit is not None, f"missing integration merge commit for {record['id']}")
        ancestry = subprocess.run(["git", "-C", str(repository), "merge-base", "--is-ancestor", merge_commit, commit], check=False, capture_output=True)
        _fail(ancestry.returncode == 0, f"PR {record['id']} is not merged into the acceptance branch")
        for dependency_id in record["depends_on"]:
            prerequisite = next(item for item in data["baseline_catalog"]["prs"] if item["id"] == dependency_id)
            ordering = subprocess.run(["git", "-C", str(repository), "merge-base", "--is-ancestor", prerequisite["integration_commit"], merge_commit], check=False, capture_output=True)
            _fail(prerequisite["integration_commit"] != merge_commit and ordering.returncode == 0, f"PR {dependency_id} merged after dependent {record['id']}")
    _fail(data["baseline_catalog"]["generator_digest"] == _inventory_generator_digest(), "inventory generator identity mismatch")
    frontend = data["acceptance_run"]["inventory_frontend"]
    _fail(_file_digest(Path(frontend["path"])) == frontend["digest"], "inventory frontend digest mismatch")
    records = data["baseline_catalog"]["records"]
    expected_records = _source_inventory(
        repository,
        commit,
        data["acceptance_run"]["gitlink_roots"],
        data["baseline_catalog"]["owner_rules"],
        data["acceptance_run"].get("offline_assets", {}),
        frontend,
        data["acceptance_run"].get("dependency_locks", {}),
        data["acceptance_run"].get("resolved_urls", {}),
        data["acceptance_run"]["runtime_inventory_resolutions"],
        data["acceptance_run"].get("resolved_revisions", {}),
        data["acceptance_run"].get("source_gitlink_mirrors", {}),
    )
    _fail(records == expected_records, "independent source inventory mismatch")


def _json_evidence_value(path_value: str, digest: str, label: str) -> Any:
    path = Path(path_value)
    _fail(_file_digest(path) == digest, f"{label} digest mismatch")
    try:
        return json.loads(path.read_text())
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ParityError(f"invalid {label}") from error


def _json_evidence(path_value: str, digest: str, label: str) -> dict[str, Any]:
    value = _json_evidence_value(path_value, digest, label)
    _fail(isinstance(value, dict), f"invalid {label} object")
    return value


def _probe_execution_events(evidence: dict[str, Any], expected_kind: str, manager: str | None = None) -> list[dict[str, Any]]:
    terminal = evidence["terminal"]
    events = []
    for stream in ("stdout", "stderr"):
        path = Path(terminal[f"{stream}_path"])
        for line_number, line in enumerate(path.read_bytes().splitlines(), 1):
            if b'"rocm_confinement_event"' not in line:
                continue
            try:
                event = json.loads(line)
            except (UnicodeError, json.JSONDecodeError) as error:
                raise ParityError(f"malformed confinement event in {path}:{line_number}") from error
            _fail(isinstance(event, dict) and event.get("rocm_confinement_event") == 1 and event.get("kind") == expected_kind, f"unexpected confinement event in {path}:{line_number}")
            _fail(manager is None or event.get("manager") == manager, f"confinement event manager mismatch in {path}:{line_number}")
            _fail(event.get("result") == "denied" and isinstance(event.get("operation"), str) and bool(event["operation"]), f"confinement denial operation missing in {path}:{line_number}")
            observed_exit = event.get("observed_exit")
            _fail(isinstance(observed_exit, int) and not isinstance(observed_exit, bool) and observed_exit == terminal["exit_code"], f"confinement event exit mismatch in {path}:{line_number}")
            events.append({
                "event": event,
                "source_path": str(path),
                "source_digest": terminal[f"{stream}_digest"],
                "stream": stream,
                "line": line_number,
            })
    _fail(bool(events) and terminal["exit_code"] != 0, f"missing {expected_kind} denial evidence")
    return events


def _check_probe(acceptance: dict[str, Any], prefix: str, require_success: bool = True, allowed_paths: set[str] | None = None) -> dict[str, Any]:
    document = _json_evidence(acceptance[f"{prefix}_path"], acceptance[f"{prefix}_digest"], prefix)
    _fail(document["acceptance_run_id"] == acceptance["id"] and document["probe_id"] == prefix, f"{prefix} identity mismatch")
    for execution_index, item in enumerate(document["executions"]):
        evidence = _check_execution(item, acceptance["driver_execution"]["execution_id"], require_success, acceptance["id"])
        if allowed_paths is not None:
            _check_allowed_executable(evidence, allowed_paths)
        if not require_success:
            _fail(evidence["terminal"]["exit_code"] != 0, f"{prefix} rejection missing")
        if document["observation_mode"] == "canonical":
            expected = json.dumps(document["observations"], sort_keys=True, separators=(",", ":")).encode() + b"\n"
            _fail(Path(evidence["terminal"]["stdout_path"]).read_bytes() == expected, f"{prefix} stdout/observation mismatch")
        elif document["observation_mode"] == "events" and prefix == "network_probe":
            events = _probe_execution_events(evidence, "network")
            expected_attempts = [
                {
                    "operation": bound["event"]["operation"],
                    "denied": bound["event"]["result"] == "denied",
                    "source_path": bound["source_path"],
                    "source_digest": bound["source_digest"],
                }
                for bound in events
            ]
            _fail(document["observations"].get("attempts") == expected_attempts, "network probe event coverage/content mismatch")
            _fail(document["observations"].get("network_disabled") is True, "network confinement was not denied")
        elif document["observation_mode"] == "events" and prefix == "package_manager_probe":
            results = document["observations"].get("runs", [])
            _fail(len(results) == len(document["executions"]), "package-manager probe execution coverage mismatch")
            result = results[execution_index]
            events = _probe_execution_events(evidence, "package_manager", result["manager"])
            _fail(result.get("events") == events, f"package-manager event coverage/content mismatch for {result['manager']}")
            _fail(result.get("denied") is True and result["run"]["execution"] == item["execution"], f"package-manager denial/execution mismatch for {result['manager']}")
            _fail(document["observations"].get("all_denied") is True, f"package-manager aggregate denial mismatch for {result['manager']}")
        elif document["observation_mode"] != "canonical":
            raise ParityError(f"unsupported probe observation mode for {prefix}")
    return document["observations"]


def _check_source4_topology(semantic: dict[str, Any]) -> None:
    required = {
        "source0": {"enable": 1, "type": 3, "num-sources": 4},
        "streammux": {"batch-size": 4, "width": 1920, "height": 1080},
        "primary-gie": {"enable": 1, "gie-unique-id": 1, "batch-size": 4, "process-mode": 1},
        "secondary-gie0": {"enable": 1, "gie-unique-id": 4, "operate-on-gie-id": 1, "process-mode": 2},
        "secondary-gie1": {"enable": 1, "gie-unique-id": 5, "operate-on-gie-id": 1, "process-mode": 2},
        "tracker": {"enable": 1, "ll-config-file": "config_tracker_NvDCF_perf.yml"},
        "tiled-display": {"enable": 1, "rows": 2, "columns": 2},
        "sink0": {"enable": 1, "type": 2},
    }
    for group, properties in required.items():
        for key, value in properties.items():
            _fail(semantic.get(group, {}).get(key) == value, f"canonical source4 topology mismatch for {group}:{key}")


def _check_source4_stage_evidence(run: dict[str, Any], canonical: dict[str, Any]) -> None:
    evidence = run.get("stage_evidence")
    _fail(evidence is not None, f"missing source4 stage evidence for {run['run_id']}")
    document = _json_evidence(evidence["path"], evidence["digest"], f"source4 stages for {run['run_id']}")
    _fail(document.get("run_id") == run["run_id"] and document.get("execution_id") == run["execution"]["execution_id"], f"source4 stage run identity mismatch for {run['run_id']}")
    execution = _check_execution(run, run["execution"]["parent_execution_id"], acceptance_run_id=run["acceptance_run_id"], check_command=False)
    output = Path(execution["invocation"]["stdout_path"]).read_bytes()
    _fail(document.get("result_digest") == "sha256:" + hashlib.sha256(output).hexdigest(), f"source4 stage result digest mismatch for {run['run_id']}")
    try:
        stages = json.loads(output)
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ParityError(f"invalid source4 stage stdout for {run['run_id']}") from error
    _fail(document.get("stages") == stages, f"source4 stage stdout mismatch for {run['run_id']}")
    _fail(execution["invocation"]["started_wall_ns"] <= Path(evidence["path"]).stat().st_mtime_ns <= execution["terminal"]["ended_wall_ns"], f"source4 stage creation outside producer interval for {run['run_id']}")
    sources = stages.get("sources", {})
    _fail(set(sources) == set(canonical["source_ids"]), f"source4 stage source coverage mismatch for {run['run_id']}")
    for source_id, source in sources.items():
        frame_ids = source.get("frame_ids", [])
        _fail(source.get("decoded_frames", 0) > 0 and len(frame_ids) == source["decoded_frames"] and len(set(frame_ids)) == len(frame_ids), f"source4 frame coverage mismatch for {run['run_id']}:{source_id}")
    objects = stages.get("pgie", {}).get("objects", [])
    object_ids = {obj.get("object_id") for obj in objects}
    _fail(len(objects) == len(object_ids) == len(sources) and {obj.get("source_id") for obj in objects} == set(sources), f"source4 PGIE object/source mismatch for {run['run_id']}")
    _fail(stages["pgie"].get("detections") == len(objects), f"source4 PGIE detection count mismatch for {run['run_id']}")
    _fail(set(stages.get("tracker", {}).get("track_ids", [])) == object_ids, f"source4 tracker/object mismatch for {run['run_id']}")
    for group in ("sgie0", "sgie1"):
        classifications = stages.get(group, {}).get("classifications", [])
        _fail(stages[group].get("labels") == len(classifications) and {item.get("parent_object_id") for item in classifications} == object_ids, f"source4 classification parent mismatch for {run['run_id']}:{group}")
    composition = stages.get("tiled", {}).get("composition", [])
    _fail(bool(composition) and stages["tiled"].get("frames") == len(composition), f"source4 tiled-output evidence missing for {run['run_id']}")
    for frame in composition:
        _fail(set(frame.get("source_ids", [])) == set(sources) and set(frame.get("object_ids", [])) == object_ids, f"source4 tiled composition mismatch for {run['run_id']}")


def _check_production_entry_transition(record: dict[str, Any]) -> None:
    method_id = record["id"]
    before_entries = record["before_entries"]
    after_entries = record["after_entries"]
    before = {entry["path"]: entry for entry in before_entries}
    after = {entry["path"]: entry for entry in after_entries}
    _fail(len(before) == len(before_entries) and len(after) == len(after_entries), f"acceptance method has duplicate entries for {method_id}")
    declared_files = record["outputs"]
    declared_links = record["links"]
    declared = set(declared_files) | set(declared_links)
    for path, previous in before.items():
        if path not in declared:
            _fail(after.get(path) == previous, f"acceptance method modified an earlier entry for {method_id}:{path}")
    for path, entry in after.items():
        if path in before or path in declared:
            continue
        _fail(entry["type"] == "directory", f"acceptance method produced an undeclared entry for {method_id}:{path}")
    for path, digest in declared_files.items():
        entry = after.get(path)
        _fail(entry is not None and entry["type"] == "file" and entry.get("digest") == digest, f"acceptance method current-output entry mismatch for {method_id}:{path}")
    for path, target in declared_links.items():
        entry = after.get(path)
        _fail(entry is not None and entry["type"] == "symlink" and entry.get("target") == target, f"acceptance method current-link entry mismatch for {method_id}:{path}")


def _check_production_symlink_transition(record: dict[str, Any], expected_before_entries: list[dict[str, Any]]) -> None:
    method_id = record["id"]
    before_entries = [entry for entry in record["before_entries"] if entry["type"] == "symlink"]
    after_entries = [entry for entry in record["after_entries"] if entry["type"] == "symlink"]
    before_links = {entry["path"]: entry["target"] for entry in before_entries}
    expected_before_links = {entry["path"]: entry["target"] for entry in expected_before_entries if entry["type"] == "symlink"}
    _fail(len(before_links) == len(before_entries) and len(after_entries) == len({entry["path"] for entry in after_entries}), f"acceptance method has duplicate symlink entries for {method_id}")
    _fail(before_links == expected_before_links, f"acceptance method before symlink snapshot mismatch for {method_id}")
    after_links = {entry["path"]: entry["target"] for entry in after_entries}
    declared_links = record["links"]
    _fail(all(path not in before_links for path in declared_links), f"acceptance method did not create its declared symlinks for {method_id}")
    _fail(after_links == {**before_links, **declared_links}, f"acceptance method after symlink snapshot mismatch for {method_id}")


def _check_production_compiler_invocation(method: dict[str, Any], invocation: dict[str, Any], toolchain: dict[str, Any]) -> None:
    method_id = method["id"]
    method_type = method.get("method_type")
    _fail(method_type in {"compilation", "auxiliary", "package"}, f"acceptance method has invalid method_type for {method_id}")
    compiler_path = toolchain["compiler_path"]
    argv = invocation["argv"]
    if method_type == "compilation":
        compiler = Path(compiler_path).resolve()
        _fail(argv and argv[0] == compiler_path, f"acceptance method compiler argv mismatch for {method_id}")
        _fail(Path(invocation["executable_path"]).resolve() == compiler and invocation["executable_digest"] == toolchain["compiler_digest"], f"acceptance method compiler executable mismatch for {method_id}")
        _fail(compiler.is_file() and compiler.read_bytes()[:4] == b"\x7fELF", f"acceptance method compiler wrapper is not a physical ELF for {method_id}")
        _fail(bool(method.get("dependency_file")), f"acceptance compilation lacks dependency-file evidence for {method_id}")
        return
    operation = method.get("operation")
    expected = {"native-finalize", "wheel-build", "install-assets", "link-assets", "metadata"} if method_type == "auxiliary" else {"archive-package"}
    _fail(operation in expected, f"acceptance method has an invalid auxiliary operation for {method_id}")
    if operation == "metadata" and argv and argv[0] in {"/bin/chmod", "/bin/rmdir"}:
        return
    if operation in {"wheel-build", "archive-package"}:
        _fail(len(argv) >= 3 and argv[0] == "/usr/bin/python3" and argv[1] in method["source_inputs"], f"acceptance method does not execute its declared tracked builder for {method_id}")
        return
    _fail(len(argv) == 3 and argv[:2] == ["/bin/sh", "-c"], f"acceptance method must use an explicit confined shell operation for {method_id}")
    _fail("`" not in argv[2] and "$(" not in argv[2], f"acceptance method contains shell command substitution for {method_id}")
    try:
        commands = auxiliary_shell_commands(argv[2])
    except ValueError as error:
        raise ParityError(f"acceptance method {error} for {method_id}") from error
    _fail(not any("$(" in argument for command in commands for argument in command), f"acceptance method contains shell command substitution for {method_id}")
    if operation == "native-finalize":
        allowed = {"/usr/bin/strip", "/bin/chmod"}
    elif operation == "link-assets":
        allowed = {"/bin/ln", "/usr/bin/true"}
    elif operation == "metadata":
        allowed = {"/bin/chmod", "/bin/rmdir"}
    else:
        allowed = {"/bin/cp", "/bin/chmod", "/usr/bin/python3"}
    for command in commands:
        _fail(command[0] in allowed, f"acceptance method has a disallowed {operation} command for {method_id}: {command[0]}")
        _fail(command[0] != "/usr/bin/python3" or len(command) >= 3 and command[1] == "-c", f"acceptance method must use inline reviewed installation logic for {method_id}")


def _dependency_file_inputs(path: Path) -> set[str]:
    text = re.sub(r"\\\r?\n", " ", path.read_text())
    inputs = set()
    for line in text.splitlines():
        _, separator, dependencies = line.partition(":")
        _fail(bool(separator), f"invalid compiler dependency file {path}")
        for value in shlex.split(dependencies):
            candidate = Path(value)
            _fail(candidate.is_absolute(), f"non-absolute compiler input in {path}: {value}")
            inputs.add(str(candidate))
    _fail(bool(inputs), f"empty compiler input closure in {path}")
    return inputs


def _check_independent_source_input(source_path: str, digest: str, data: dict[str, Any], prior_outputs: dict[str, str]) -> None:
    acceptance = data["acceptance_run"]
    candidate = Path(source_path)
    _fail(candidate.is_absolute() and str(candidate.resolve()) == source_path, f"noncanonical production source input {source_path}")
    _fail(candidate.is_file() or candidate.is_dir(), f"missing evidence file {candidate}")
    _fail(source_input_digest(candidate) == digest, f"production source input digest mismatch for {source_path}")
    if prior_outputs.get(source_path) == digest:
        return
    repository = Path(acceptance["repository_root"]).resolve()
    if candidate.is_relative_to(repository):
        relative = candidate.relative_to(repository).as_posix()
        exists = subprocess.run(["git", "-C", str(repository), "cat-file", "-e", f"{data['evaluation_commit']}:{relative}"], check=False, capture_output=True)
        if exists.returncode == 0:
            _fail("sha256:" + hashlib.sha256(_git(repository, "show", f"{data['evaluation_commit']}:{relative}")).hexdigest() == digest, f"production source is not the tracked input for {source_path}")
            return
    for package in data.get("package_records", []):
        if candidate.name != f"package-{package['backend']}-spec.json":
            continue
        manifest = next(item for item in data["install_manifests"] if item["backend"] == package["backend"])
        expected = json.dumps({"backend": package["backend"], "install_root": manifest["root"], "outputs": package["outputs"]}, sort_keys=True, separators=(",", ":")).encode()
        _fail("sha256:" + hashlib.sha256(expected).hexdigest() == digest, f"production package spec identity mismatch for {source_path}")
        return
    for prefix, root_value in acceptance.get("gitlink_roots", {}).items():
        root = Path(root_value).resolve()
        if not candidate.is_relative_to(root):
            continue
        relative = candidate.relative_to(root).as_posix()
        mirror = acceptance.get("source_gitlink_mirrors", {}).get(prefix, {})
        revision = mirror.get("revision") or _git(root, "rev-parse", "HEAD").decode().strip()
        exists = subprocess.run(["git", "-C", str(root), "cat-file", "-e", f"{revision}:{relative}"], check=False, capture_output=True)
        if exists.returncode == 0:
            _fail("sha256:" + hashlib.sha256(_git(root, "show", f"{revision}:{relative}")).hexdigest() == digest, f"production source is not the sealed gitlink input for {source_path}")
            return
    for build in data.get("build_records", []):
        for evidence in build.get("dependency_objects", {}).values():
            if Path(evidence["path"]).resolve() == candidate:
                _fail(evidence["digest"] == digest, f"production source is not the reviewed dependency object for {source_path}")
                return
    for environment in acceptance.get("backend_environments", {}).values():
        root = Path(environment["deps_root"]).resolve()
        if not root.is_dir() or not candidate.is_relative_to(root):
            continue
        relative = candidate.relative_to(root).as_posix()
        if candidate.is_dir():
            return
        entries = {entry["path"]: entry for entry in snapshot_tree(root)["entries"]}
        evidence = entries.get(relative)
        _fail(evidence is not None and evidence["type"] == "file" and evidence.get("digest") == digest, f"production source is not sealed dependency content for {source_path}")
        return
    _fail(False, f"production source input is outside tracked/sealed sources for {source_path}")


def _production_activity_inputs(trace_path: Path, cwd: Path, argv: list[str], preexisting_paths: set[str] | None = None, initial_symlinks: dict[str, str] | None = None, initial_symlink_inodes: dict[str, list[int]] | None = None, initial_non_symlinks: list[str] | None = None, initial_descriptors: dict[str, dict[str, Any]] | None = None, initial_sealed_directories: list[str] | None = None, evidence_paths: Iterable[Path] = (), search_paths: Iterable[Path] = ()) -> tuple[dict[str, list[str]], set[str], set[str]]:
    try:
        closure = read_activity_trace(trace_path, cwd, preexisting_paths, initial_symlinks, initial_symlink_inodes, initial_non_symlinks, initial_descriptors, initial_sealed_directories)
    except (OSError, ValueError) as error:
        raise ParityError(f"invalid production activity trace: {error}") from error
    trusted_roots = ("/bin", "/sbin", "/lib", "/lib64", "/usr", "/etc", "/proc", "/sys", "/dev")
    inputs = {
        value for value in closure["inputs"]
        if not any(Path(value).is_relative_to(root) for root in trusted_roots)
    }
    metadata_inputs = activity_behavior_metadata_inputs(closure, evidence_paths, search_paths)
    metadata_inputs = {
        value for value in metadata_inputs
        if not any(Path(value).is_relative_to(root) for root in trusted_roots)
    }
    for argument in argv[1:]:
        try:
            tokens = shlex.split(argument)
        except ValueError:
            tokens = [argument]
        for token in tokens:
            candidate = Path(token)
            resolved = str((candidate if candidate.is_absolute() else cwd / candidate).resolve(strict=False))
            if resolved in closure["inputs"]:
                inputs.add(resolved)
            if resolved in closure["metadata_inputs"]:
                metadata_inputs.add(resolved)
    return closure, inputs, metadata_inputs


def _check_production_source_closure(record: dict[str, Any], method: dict[str, Any], data: dict[str, Any], evidence: dict[str, Any], prior_outputs: dict[str, str]) -> None:
    method_id = record["id"]
    _fail(record.get("method_type") == method.get("method_type"), f"acceptance method type mismatch for {method_id}")
    _fail(record["source_inputs"] == method["source_inputs"], f"acceptance method source declaration mismatch for {method_id}")
    for source_path, digest in record["source_inputs"].items():
        _check_independent_source_input(source_path, digest, data, prior_outputs)
    invocation = evidence["invocation"]
    preexisting_paths = {str(Path(record["root"]) / entry["path"]) for entry in record["before_entries"]}
    activity = invocation["activity_trace"]
    closure, activity_inputs, activity_metadata_inputs = _production_activity_inputs(
        Path(activity["path"]), Path(invocation["cwd"]), invocation["argv"], preexisting_paths,
        activity["symlinks"], activity["symlink_inodes"], activity["non_symlinks"], activity["inherited_descriptors"], activity.get("sealed_directories"),
        (Path(evidence["terminal"]["stdout_path"]), Path(evidence["terminal"]["stderr_path"])),
        [
            *activity_search_paths(Path(invocation["cwd"]), invocation["environment"]),
            *script_activity_search_paths(invocation["execution_image"]["images"], Path(invocation["cwd"])),
            *ACTIVITY_DEVICE_SEARCH_PATHS,
        ],
    )
    root = Path(os.path.normpath(record["root"]))
    declared_dependency_file = record.get("dependency_file")
    dependency_file_lexical = None if declared_dependency_file is None else Path(os.path.normpath(declared_dependency_file))
    for value in [*closure["outputs"], *closure["mutations"]]:
        candidate = Path(os.path.normpath(value))
        if dependency_file_lexical is not None and candidate == dependency_file_lexical:
            continue
        if candidate.is_absolute() and candidate.is_relative_to(root):
            continue
        _fail(candidate.parent == Path("/tmp") and value in closure["owned_temporary"] and not candidate.exists() and not candidate.is_symlink(), f"production write outside declared root for {method_id}: {value}")
    _fail(record.get("activity_mutations") == closure["mutations"], f"production mutation record mismatch for {method_id}")
    _fail(record.get("activity_inputs") == sorted(activity_inputs) and record.get("activity_metadata_inputs") == sorted(activity_metadata_inputs), f"production activity input record mismatch for {method_id}")
    executable_allowlist = None
    if data["acceptance_run"].get("host_allowlist_path"):
        allowlist_document = _json_evidence(data["acceptance_run"]["host_allowlist_path"], data["acceptance_run"]["host_allowlist_digest"], "host allowlist")
        executable_allowlist = {}
        for item in allowlist_document["executables"]:
            path = Path(item["path"])
            executable_allowlist[str(path)] = item["digest"]
            executable_allowlist[str(path.resolve())] = item["digest"]
    try:
        validate_activity_executions(method, invocation, closure["executions"], executable_allowlist)
    except (OSError, ValueError) as error:
        raise ParityError(f"invalid production descendant closure for {method_id}: {error}") from error
    expected_executions = [
        {"path": str(Path(value).resolve()), "digest": _file_digest(Path(value))}
        for value in closure["executions"]
    ]
    recorded_executions = [
        {"path": str(Path(item["path"]).resolve()), "digest": item["digest"]}
        for item in record.get("activity_executions", [])
    ]
    _fail(recorded_executions == expected_executions, f"production descendant execution closure mismatch for {method_id}")
    details = root.stat()
    current_metadata = {"mode": details.st_mode & 0o7777, "uid": details.st_uid, "gid": details.st_gid}
    _fail(record.get("root_metadata_before") == record.get("root_metadata_after") == current_metadata, f"production root-directory metadata changed for {method_id}")
    declared = set(record["source_inputs"])
    if record["method_type"] != "compilation":
        operation = method.get("operation")
        metadata_required = operation in {"metadata", "link-assets", "install-assets", "native-finalize"}
        actual_inputs = activity_inputs | activity_metadata_inputs if metadata_required else activity_inputs
        _fail(actual_inputs == declared, f"auxiliary actual/declared input closure mismatch for {method_id}")
        return
    _fail(record.get("dependency_file") == method.get("dependency_file") and record.get("link_inputs", []) == method.get("link_inputs", []), f"acceptance compiler evidence identity mismatch for {method_id}")
    dependency_file = Path(record["dependency_file"])
    _fail(dependency_file.is_absolute() and str(dependency_file) == os.path.normpath(dependency_file), f"noncanonical compiler dependency file for {method_id}")
    _fail(_file_digest(dependency_file) == record["dependency_file_digest"], f"compiler dependency-file digest mismatch for {method_id}")
    try:
        arguments = compiler_argument_inputs(invocation["argv"], Path(invocation["cwd"]), closure["inputs"])
    except (OSError, ValueError) as error:
        raise ParityError(f"invalid compiler/link arguments for {method_id}: {error}") from error
    inputs = _dependency_file_inputs(dependency_file) | activity_inputs | set(arguments["actual_inputs"])
    _fail(set(record.get("link_inputs", [])) == set(arguments["link_inputs"]), f"compiler link-input declaration mismatch for {method_id}")
    _fail(inputs == declared and record.get("compiler_inputs") == sorted(inputs), f"compiler actual/declared input closure mismatch for {method_id}")
    _fail(invocation["started_wall_ns"] <= dependency_file.stat().st_mtime_ns <= evidence["terminal"]["ended_wall_ns"], f"compiler dependency file is stale for {method_id}")


def _check_digest_base_evidence(build: dict[str, Any], build_execution: dict[str, Any], entry: dict[str, Any], index: int) -> None:
    reference = entry["reference"]
    _fail(entry.get("frontend_pin_execution") is None and entry.get("frontend_events") is None, f"digest-qualified base used a mutable pin/event channel: {reference}")
    _fail(build["runtime_executions"].get(f"base_frontend_pin_{index}") is None and build["runtime_executions"].get(f"base_frontend_events_{index}") is None, f"digest-qualified base has unexpected pin/event executions: {reference}")
    inspection = entry.get("frontend_inspection")
    _fail(isinstance(inspection, dict), f"missing digest-qualified post-build identity proof for {reference}")
    post = inspection.get("execution")
    _fail(isinstance(post, dict) and build["runtime_executions"].get(f"base_frontend_inspect_{index}") == post, f"digest-qualified post-build inspection census mismatch for {reference}")
    post_evidence = _check_execution({"execution": post}, build["execution"]["execution_id"], acceptance_run_id=build["acceptance_run_id"], check_command=False)
    _fail(post_evidence["invocation"]["argv"][1:] == ["image", "inspect", "--format", "{{json .}}", reference], f"digest-qualified post-build inspection argv mismatch for {reference}")
    _fail(build_execution["terminal"]["ended_monotonic_ns"] <= post_evidence["invocation"]["started_monotonic_ns"], f"digest-qualified post-build inspection predates build completion for {reference}")
    output = Path(inspection["stdout_path"])
    _fail(output == Path(post_evidence["terminal"]["stdout_path"]) and _file_digest(output) == inspection["stdout_digest"] == post_evidence["terminal"]["stdout_digest"], f"digest-qualified post-build inspection output mismatch for {reference}")
    local = json.loads(output.read_text())
    _fail(local == inspection["local_inspection"], f"digest-qualified post-build inspection content mismatch for {reference}")
    _fail(_docker_base_inspection_matches(reference, local, entry), f"digest-qualified post-build identity mismatch for {reference}")


def _check_native_base_alias_evidence(build: dict[str, Any], build_execution: dict[str, Any], entry: dict[str, Any], index: int, inspection_execution: dict[str, Any]) -> None:
    if _docker_digest_reference(entry["reference"]) is not None:
        _check_digest_base_evidence(build, build_execution, entry, index)
        return
    reference = entry["reference"]
    expected_alias = entry["build_reference"]
    identity = build["runtime_identity"]
    pin = entry.get("frontend_pin_execution")
    _fail(isinstance(pin, dict) and build["runtime_executions"].get(f"base_frontend_pin_{index}") == pin, f"native base pin census mismatch for {reference}")
    pin_evidence = _check_execution({"execution": pin}, build["parent_execution_id"], acceptance_run_id=build["acceptance_run_id"], check_command=False)
    pin_invocation = pin_evidence["invocation"]
    _fail(pin_invocation["argv"][1:] == ["tag", entry["image_config_digest"], expected_alias], f"native base pin argv mismatch for {reference}")
    _fail(pin_invocation["executable_path"] == identity["docker_cli_path"] and pin_invocation["executable_digest"] == identity["docker_cli_digest"], f"native base pin executable mismatch for {reference}")
    _fail(pin_invocation["environment"] == build_execution["invocation"]["environment"] and pin_invocation["cwd"] == build_execution["invocation"]["cwd"], f"native base pin context mismatch for {reference}")
    _fail(inspection_execution["terminal"]["ended_monotonic_ns"] <= pin_invocation["started_monotonic_ns"] <= build_execution["invocation"]["started_monotonic_ns"], f"native base pin timing mismatch for {reference}")

    inspection = entry.get("frontend_inspection")
    _fail(isinstance(inspection, dict), f"missing native base post-build identity proof for {reference}")
    post = inspection.get("execution")
    _fail(isinstance(post, dict) and build["runtime_executions"].get(f"base_frontend_inspect_{index}") == post, f"native base post-build inspection census mismatch for {reference}")
    post_evidence = _check_execution({"execution": post}, build["execution"]["execution_id"], acceptance_run_id=build["acceptance_run_id"], check_command=False)
    _fail(post_evidence["invocation"]["argv"][1:] == ["image", "inspect", "--format", "{{json .}}", expected_alias], f"native base post-build inspection argv mismatch for {reference}")
    _fail(build_execution["terminal"]["ended_monotonic_ns"] <= post_evidence["invocation"]["started_monotonic_ns"], f"native base post-build inspection predates build completion for {reference}")
    output = Path(inspection["stdout_path"])
    _fail(output == Path(post_evidence["terminal"]["stdout_path"]) and _file_digest(output) == inspection["stdout_digest"] == post_evidence["terminal"]["stdout_digest"], f"native base post-build inspection output mismatch for {reference}")
    local = json.loads(output.read_text())
    _fail(local == inspection["local_inspection"] and local.get("Id") == entry["image_config_digest"] and local.get("RootFS", {}).get("Layers") == entry["diff_ids"], f"native base post-build identity mismatch for {reference}")

    events = entry.get("frontend_events")
    _fail(isinstance(events, dict), f"missing native base tag-event proof for {reference}")
    event_record = events.get("execution")
    _fail(isinstance(event_record, dict) and build["runtime_executions"].get(f"base_frontend_events_{index}") == event_record, f"native base tag-event census mismatch for {reference}")
    event_evidence = _check_execution({"execution": event_record}, build["execution"]["execution_id"], acceptance_run_id=build["acceptance_run_id"], check_command=False)
    event_invocation = event_evidence["invocation"]
    timestamp = lambda value: f"{value // 1_000_000_000}.{value % 1_000_000_000:09d}"
    _fail(event_invocation["argv"][1:] == [
        "events", "--since", timestamp(pin_invocation["started_wall_ns"]),
        "--until", timestamp(build_execution["terminal"]["ended_wall_ns"]),
        "--filter", "type=image", "--filter", "event=tag", "--format", "{{json .}}",
    ], f"native base tag-event argv mismatch for {reference}")
    _fail(event_invocation["environment"] == build_execution["invocation"]["environment"] and event_invocation["cwd"] == build_execution["invocation"]["cwd"], f"native base tag-event context mismatch for {reference}")
    _fail(build_execution["terminal"]["ended_monotonic_ns"] <= event_invocation["started_monotonic_ns"], f"native base tag-event proof predates build completion for {reference}")
    event_output = Path(events["stdout_path"])
    _fail(event_output == Path(event_evidence["terminal"]["stdout_path"]) and _file_digest(event_output) == events["stdout_digest"] == event_evidence["terminal"]["stdout_digest"], f"native base tag-event output mismatch for {reference}")
    recorded = [json.loads(line) for line in event_output.read_text().splitlines()]
    matching = [
        event for event in recorded
        if isinstance(event, dict) and (event.get("Actor") or {}).get("Attributes", {}).get("name") in {expected_alias, expected_alias + ":latest"}
    ]
    _fail(matching == events["events"] and len(matching) == 1 and matching[0].get("Action") == "tag" and (matching[0].get("Actor") or {}).get("ID") == entry["image_config_digest"], f"generated native base alias was retagged during the build: {expected_alias}")


def _check_container_base_inputs(build: dict[str, Any], build_execution: dict[str, Any]) -> None:
    text = Path(build["definition_path"]).read_text()
    build_args = build.get("build_args", {})
    syntax_references = [build_args["BUILDKIT_SYNTAX"]] if "BUILDKIT_SYNTAX" in build_args else docker_syntax_references(text)
    direct_references = docker_external_image_references(text, build_args, include_syntax=False)
    stages = docker_stages(text, build_args, require_resolved=True)
    direct_set = set(direct_references)
    syntax_set = set(syntax_references)
    expected = list(dict.fromkeys([*syntax_references, *direct_references]))
    entries = build.get("local_base_inputs", [])
    _fail([entry["reference"] for entry in entries[:len(expected)]] == expected, f"container local base proof coverage mismatch for {build['image_reference']}")
    by_reference = {entry["reference"]: entry for entry in entries[:len(expected)]}
    recursive = set()
    onbuild_parents = {reference: set() for reference in expected}
    queue = list(expected)
    processed = set()
    while queue:
        reference = queue.pop(0)
        if reference in processed:
            continue
        entry = by_reference.get(reference)
        _fail(entry is not None, f"missing recursive ONBUILD proof for {reference} in {build['image_reference']}")
        processed.add(reference)
        if reference not in direct_set and reference not in recursive:
            continue
        parent_offsets = [stage["offset"] for stage in stages if stage["base"] is None and stage["image"] == reference]
        for parent_offset in parent_offsets or [None]:
            for child in _docker_onbuild_external_references(text, build_args, entry["config"], parent_offset):
                onbuild_parents.setdefault(child, set()).add(reference)
                if child not in expected:
                    expected.append(child)
                newly_recursive = child not in recursive
                recursive.add(child)
                if newly_recursive and child not in direct_set:
                    processed.discard(child)
                queue.append(child)
                by_reference[child] = next((candidate for candidate in entries if candidate["reference"] == child), None)
    _fail([entry["reference"] for entry in entries] == expected, f"container recursive ONBUILD proof coverage mismatch for {build['image_reference']}")
    for entry in entries:
        reference = entry["reference"]
        _fail(entry.get("proof_origin") == ("onbuild" if reference in recursive else "definition"), f"container base proof origin mismatch for {reference}")
        _fail(entry.get("onbuild_parents") == sorted(onbuild_parents.get(reference, set())), f"container recursive ONBUILD parent mismatch for {reference}")
        _fail(entry.get("frontend") == (reference in syntax_set), f"container base frontend classification mismatch for {reference}")
    identity = build["runtime_identity"]
    for index, entry in enumerate(entries):
        layout = Path(entry["oci_layout_path"])
        _fail(_tree_identity(layout)[0] == entry["oci_layout_digest"], f"local base layout identity mismatch for {entry['reference']}")
        cache = entry.get("loader_cache")
        cache_present = entry.get("loader_cache_present")
        _fail(isinstance(cache_present, bool) and cache_present == (cache is not None), f"local base loader-cache evidence mismatch for {entry['reference']}")
        cache_record = cache.get("execution") if isinstance(cache, dict) else None
        registered_cache = build["runtime_executions"].get(f"base_loader_cache_{index}")
        if cache is None:
            _fail(registered_cache is None, f"unexpected local base loader-cache execution for {entry['reference']}")
        else:
            _fail(isinstance(cache_record, dict) and registered_cache == cache_record, f"local base loader-cache census binding mismatch for {entry['reference']}")
        execution = _check_execution(
            {"execution": entry["inspection_execution"]}, build["parent_execution_id"],
            acceptance_run_id=build["acceptance_run_id"], check_command=False,
        )
        cache_execution = None
        if cache_record is not None:
            cache_execution = _check_execution(
                {"execution": cache_record}, build["parent_execution_id"],
                acceptance_run_id=build["acceptance_run_id"], check_command=False,
            )
        inspection = inspect_oci_layout(
            layout,
            expected_manifest_digest=entry["image_manifest_digest"],
            execution_context={"execution": cache_record} if cache_record is not None else None,
        )
        _fail(inspection["config_digest"] == entry["image_config_digest"] and inspection["diff_ids"] == entry["diff_ids"], f"local base config identity mismatch for {entry['reference']}")
        _fail(inspection["config"] == entry["config"], f"local base runtime config mismatch for {entry['reference']}")
        _fail(inspection["loader_cache_present"] == cache_present and inspection.get("loader_cache") == cache, f"local base loader-cache inspection mismatch for {entry['reference']}")
        _fail(build["runtime_executions"].get(f"base_inspect_{index}") == entry["inspection_execution"], f"local base inspection census binding mismatch for {entry['reference']}")
        _fail(execution["invocation"]["argv"][1:] == ["image", "inspect", "--format", "{{json .}}", entry["reference"]], f"local base inspection argv mismatch for {entry['reference']}")
        _fail(execution["invocation"]["executable_path"] == identity["docker_cli_path"] and execution["invocation"]["executable_digest"] == identity["docker_cli_digest"], f"local base inspection executable mismatch for {entry['reference']}")
        _fail(execution["invocation"]["environment"] == build_execution["invocation"]["environment"], f"local base inspection environment mismatch for {entry['reference']}")
        _fail(execution["invocation"]["cwd"] == build_execution["invocation"]["cwd"], f"local base inspection cwd mismatch for {entry['reference']}")
        _fail(execution["terminal"]["ended_monotonic_ns"] <= build_execution["invocation"]["started_monotonic_ns"], f"local base proof is not pre-build for {entry['reference']}")
        output_path = Path(entry["inspection_stdout_path"])
        _fail(output_path == Path(execution["terminal"]["stdout_path"]) and _file_digest(output_path) == entry["inspection_stdout_digest"] == execution["terminal"]["stdout_digest"], f"local base inspection output binding mismatch for {entry['reference']}")
        local = json.loads(output_path.read_text())
        _fail(local == entry["local_inspection"] and _docker_base_inspection_matches(entry["reference"], local, entry), f"local base daemon identity mismatch for {entry['reference']}")
        if entry.get("source_index_path") is not None:
            _fail(_file_digest(Path(entry["source_index_path"])) == entry["source_index_digest"], f"local base source index digest mismatch for {entry['reference']}")
        expected_build_reference = _docker_entry_build_reference(entries, index, build["execution_id"])
        _fail(entry.get("build_reference") == expected_build_reference, f"local base build reference mismatch for {entry['reference']}")
        needs_context = entry["reference"] in direct_set or entry["reference"] in recursive
        expected_build_context = None
        _fail(entry.get("build_context") == expected_build_context, f"local base native image context mismatch for {entry['reference']}")
        if entry.get("frontend") and not needs_context and _docker_digest_reference(entry["reference"]) is None:
            _fail(entry.get("build_context") is None, f"frontend must use its execution-scoped alias rather than a local rootfs context for {entry['reference']}")
            _fail(all(entry.get(key) is None for key in ("build_rootfs_path", "build_rootfs_digest", "build_rootfs_entries")), f"frontend unexpectedly records an unused materialized rootfs for {entry['reference']}")
            frontend_pin = entry.get("frontend_pin_execution")
            _fail(isinstance(frontend_pin, dict) and build["runtime_executions"].get(f"base_frontend_pin_{index}") == frontend_pin, f"frontend pin census mismatch for {entry['reference']}")
            frontend_pin_evidence = _check_execution(
                {"execution": frontend_pin}, build["parent_execution_id"],
                acceptance_run_id=build["acceptance_run_id"], check_command=False,
            )
            frontend_pin_invocation = frontend_pin_evidence["invocation"]
            _fail(frontend_pin_invocation["argv"][1:] == ["tag", entry["image_config_digest"], expected_build_reference], f"frontend pin argv mismatch for {entry['reference']}")
            _fail(frontend_pin_invocation["executable_path"] == identity["docker_cli_path"] and frontend_pin_invocation["executable_digest"] == identity["docker_cli_digest"], f"frontend pin executable mismatch for {entry['reference']}")
            _fail(frontend_pin_invocation["environment"] == build_execution["invocation"]["environment"] and frontend_pin_invocation["cwd"] == build_execution["invocation"]["cwd"], f"frontend pin context mismatch for {entry['reference']}")
            _fail(execution["terminal"]["ended_monotonic_ns"] <= frontend_pin_invocation["started_monotonic_ns"] and frontend_pin_evidence["terminal"]["ended_monotonic_ns"] <= build_execution["invocation"]["started_monotonic_ns"], f"frontend pin is not between inspection and build for {entry['reference']}")
            frontend_inspection = entry.get("frontend_inspection")
            _fail(isinstance(frontend_inspection, dict), f"missing frontend post-build identity proof for {entry['reference']}")
            frontend_inspect_record = frontend_inspection.get("execution")
            _fail(isinstance(frontend_inspect_record, dict) and build["runtime_executions"].get(f"base_frontend_inspect_{index}") == frontend_inspect_record, f"frontend post-build inspection census mismatch for {entry['reference']}")
            frontend_inspect_evidence = _check_execution(
                {"execution": frontend_inspect_record}, build["execution"]["execution_id"],
                acceptance_run_id=build["acceptance_run_id"], check_command=False,
            )
            frontend_inspect_invocation = frontend_inspect_evidence["invocation"]
            _fail(frontend_inspect_invocation["argv"][1:] == ["image", "inspect", "--format", "{{json .}}", expected_build_reference], f"frontend post-build inspection argv mismatch for {entry['reference']}")
            _fail(frontend_inspect_invocation["environment"] == build_execution["invocation"]["environment"] and frontend_inspect_invocation["cwd"] == build_execution["invocation"]["cwd"], f"frontend post-build inspection context mismatch for {entry['reference']}")
            _fail(build_execution["terminal"]["ended_monotonic_ns"] <= frontend_inspect_invocation["started_monotonic_ns"], f"frontend post-build inspection predates build completion for {entry['reference']}")
            frontend_output = Path(frontend_inspection["stdout_path"])
            _fail(frontend_output == Path(frontend_inspect_evidence["terminal"]["stdout_path"]) and _file_digest(frontend_output) == frontend_inspection["stdout_digest"] == frontend_inspect_evidence["terminal"]["stdout_digest"], f"frontend post-build inspection output mismatch for {entry['reference']}")
            frontend_local = json.loads(frontend_output.read_text())
            _fail(frontend_local == frontend_inspection["local_inspection"] and frontend_local.get("Id") == entry["image_config_digest"] and frontend_local.get("RootFS", {}).get("Layers") == entry["diff_ids"], f"post-build frontend alias identity mismatch for {entry['reference']}")
            frontend_events = entry.get("frontend_events")
            _fail(isinstance(frontend_events, dict), f"missing frontend tag-event proof for {entry['reference']}")
            frontend_event_record = frontend_events.get("execution")
            _fail(isinstance(frontend_event_record, dict) and build["runtime_executions"].get(f"base_frontend_events_{index}") == frontend_event_record, f"frontend tag-event census mismatch for {entry['reference']}")
            frontend_event_evidence = _check_execution(
                {"execution": frontend_event_record}, build["execution"]["execution_id"],
                acceptance_run_id=build["acceptance_run_id"], check_command=False,
            )
            frontend_event_invocation = frontend_event_evidence["invocation"]
            def event_timestamp(value: int) -> str:
                return f"{value // 1_000_000_000}.{value % 1_000_000_000:09d}"
            _fail(frontend_event_invocation["argv"][1:] == [
                "events", "--since", event_timestamp(frontend_pin_evidence["invocation"]["started_wall_ns"]),
                "--until", event_timestamp(build_execution["terminal"]["ended_wall_ns"]),
                "--filter", "type=image", "--filter", "event=tag", "--format", "{{json .}}",
            ], f"frontend tag-event argv mismatch for {entry['reference']}")
            _fail(frontend_event_invocation["environment"] == build_execution["invocation"]["environment"] and frontend_event_invocation["cwd"] == build_execution["invocation"]["cwd"], f"frontend tag-event context mismatch for {entry['reference']}")
            _fail(build_execution["terminal"]["ended_monotonic_ns"] <= frontend_event_invocation["started_monotonic_ns"], f"frontend tag-event proof predates build completion for {entry['reference']}")
            frontend_event_output = Path(frontend_events["stdout_path"])
            _fail(frontend_event_output == Path(frontend_event_evidence["terminal"]["stdout_path"]) and _file_digest(frontend_event_output) == frontend_events["stdout_digest"] == frontend_event_evidence["terminal"]["stdout_digest"], f"frontend tag-event output mismatch for {entry['reference']}")
            recorded_events = [json.loads(line) for line in frontend_event_output.read_text().splitlines()]
            matching_events = [
                event for event in recorded_events
                if isinstance(event, dict)
                and (event.get("Actor") or {}).get("Attributes", {}).get("name") in {expected_build_reference, expected_build_reference + ":latest"}
            ]
            _fail(matching_events == frontend_events["events"] and len(matching_events) == 1 and matching_events[0].get("Action") == "tag" and (matching_events[0].get("Actor") or {}).get("ID") == entry["image_config_digest"], f"generated frontend alias was retagged during the build: {expected_build_reference}")
        else:
            _check_native_base_alias_evidence(build, build_execution, entry, index, execution)
            if _docker_digest_reference(entry["reference"]) is not None:
                _fail(all(entry.get(key) is None for key in ("build_rootfs_path", "build_rootfs_digest", "build_rootfs_entries")), f"digest-qualified base unexpectedly records a rootfs for {entry['reference']}")
            if needs_context and _docker_digest_reference(entry["reference"]) is None:
                build_rootfs = Path(entry["build_rootfs_path"])
                build_rootfs_identity, build_rootfs_entries = _tree_identity(build_rootfs, image_root=True)
                _fail(build_rootfs_identity == entry["build_rootfs_digest"] and build_rootfs_entries == entry["build_rootfs_entries"], f"local base sealed rootfs identity mismatch for {entry['reference']}")
                try:
                    with tempfile.TemporaryDirectory(prefix="rocm-base-materialization-") as temporary:
                        recomputed_rootfs = Path(temporary) / "rootfs"
                        _materialize_oci_rootfs(layout, inspection, recomputed_rootfs)
                        _, recomputed_entries = _tree_identity(recomputed_rootfs, image_root=True)
                except (OSError, ValueError) as error:
                    raise ParityError(f"cannot independently materialize local base {entry['reference']}: {error}") from error

                def stable_identity(entries):
                    return [{key: value for key, value in item.items() if key != "mtime_ns"} for item in entries]

                _fail(stable_identity(build_rootfs_entries) == stable_identity(entry["build_rootfs_entries"]) == stable_identity(recomputed_entries), f"local base materialized rootfs identity mismatch for {entry['reference']}")
        if cache_execution is not None:
            invocation = cache_execution["invocation"]
            terminal = cache_execution["terminal"]
            argv = invocation["argv"]
            tool = Path(cache["tool_path"])
            _fail(tool.is_absolute() and invocation["executable_path"] == str(tool) and invocation["executable_digest"] == cache["tool_digest"] == _file_digest(tool), f"local base loader-cache executable identity mismatch for {entry['reference']}")
            _fail(len(argv) == 4 and argv[:3] == [str(tool), "-p", "-C"], f"local base loader-cache command mismatch for {entry['reference']}")
            cache_path = Path(argv[3])
            _fail(cache_path.is_absolute() and _file_digest(cache_path) == cache["cache_digest"], f"local base loader-cache content identity mismatch for {entry['reference']}")
            evidence_root = Path(cache_record["invocation_path"]).parent
            _fail(invocation["cwd"] == str(evidence_root) and cache_path.parent == evidence_root, f"local base loader-cache execution context mismatch for {entry['reference']}")
            _fail(invocation["environment"] == build_execution["invocation"]["environment"], f"local base loader-cache environment mismatch for {entry['reference']}")
            _fail(invocation.get("source_commit") == build_execution["invocation"].get("source_commit") and invocation.get("source_tree_digest") == build_execution["invocation"].get("source_tree_digest"), f"local base loader-cache source identity mismatch for {entry['reference']}")
            _fail(terminal["ended_monotonic_ns"] <= execution["invocation"]["started_monotonic_ns"], f"local base loader-cache proof is not pre-inspection for {entry['reference']}")
            _fail(terminal["ended_monotonic_ns"] <= build_execution["invocation"]["started_monotonic_ns"], f"local base loader-cache proof is not pre-build for {entry['reference']}")
            parsed_cache = {}
            for line in Path(terminal["stdout_path"]).read_text().splitlines():
                soname = line.partition("(")[0].strip()
                target = line.partition(" => ")[2]
                if target:
                    parsed_cache.setdefault(soname, []).append(target.lstrip("/"))
            _fail(parsed_cache == cache["objects"], f"local base loader-cache output mismatch for {entry['reference']}")


def _check_sealed_container_build_inputs(build: dict[str, Any]) -> None:
    label = build.get("image_id", build["image_reference"])
    required = {
        "sealed_definition_path", "sealed_definition_digest", "sealed_build_args",
        "sealed_context_path", "sealed_context_digest", "sealed_context_entries",
        "build_definition_argument", "build_context_argument",
        "sealed_context_archive_path", "sealed_context_archive_digest", "sealed_context_archive_entries",
        "context_requests", "definition_requests",
    }
    _fail(all(key in build for key in required), f"missing sealed container build inputs for {label}")
    try:
        original_text = Path(build["definition_path"]).read_text()
        sealed_text = Path(build["sealed_definition_path"]).read_text()
        expected_text, expected_args = docker_pin_build_definition(original_text, build.get("build_args", {}), build.get("local_base_inputs", []), build["execution_id"])
        expected_references = docker_external_image_references(expected_text, expected_args)
        actual_references = docker_external_image_references(sealed_text, build["sealed_build_args"])
        sealed_context_identity, sealed_context_entries = _tree_identity(Path(build["sealed_context_path"]))
        archive_path = Path(build["sealed_context_archive_path"])
        archive_digest = _file_digest(archive_path)
        with tempfile.TemporaryDirectory(prefix="rocm-sealed-context-validation-") as temporary:
            extracted = Path(temporary) / "context"
            extracted.mkdir()
            with tarfile.open(archive_path, "r") as archive:
                archive.extractall(extracted, filter=_sealed_context_tar_filter)
            _, archive_entries = _tree_identity(extracted)
        definition_url = urlsplit(build["build_definition_argument"])
        context_url = urlsplit(build["build_context_argument"])
        definition_port = definition_url.port
        context_port = context_url.port
    except (OSError, UnicodeError, ValueError, KeyError) as error:
        raise ParityError(f"invalid sealed container build inputs for {label}: {error}") from error
    _fail(build["sealed_build_args"] == expected_args, f"sealed container build ARG mismatch for {label}")
    _fail(sealed_text == expected_text and actual_references == expected_references, f"sealed container definition mismatch for {label}")
    _fail(_file_digest(Path(build["sealed_definition_path"])) == build["sealed_definition_digest"], f"sealed container definition digest mismatch for {label}")
    _fail(sealed_context_identity == build["sealed_context_digest"] and sealed_context_entries == build["sealed_context_entries"], f"sealed container context mismatch for {label}")
    _fail(sealed_context_identity == build["context_digest"] and sealed_context_entries == build["context_entries"], f"source/sealed container context identity mismatch for {label}")
    _fail(archive_digest == build["sealed_context_archive_digest"], f"sealed container context archive digest mismatch for {label}")
    stable = lambda entries: [{key: value for key, value in entry.items() if key != "mtime_ns"} for entry in entries]
    _fail(stable(archive_entries) == stable(build["sealed_context_archive_entries"]) == stable(sealed_context_entries), f"sealed container context archive entries mismatch for {label}")
    _fail(build["context_requests"] in ([], ["/context.tar"]) and build["definition_requests"] == ["/definition.Dockerfile"], f"immutable build input request census mismatch for {label}")
    _fail(
        definition_url.scheme == context_url.scheme == "http"
        and definition_url.hostname == context_url.hostname == "127.0.0.1"
        and definition_url.netloc == context_url.netloc
        and definition_port == context_port and definition_port is not None
        and definition_url.path == "/definition.Dockerfile" and context_url.path == "/context.tar"
        and not definition_url.query and not context_url.query
        and definition_url.fragment == build["sealed_definition_digest"]
        and context_url.fragment == build["sealed_context_archive_digest"],
        f"immutable build input URL identity mismatch for {label}",
    )
    _fail(Path(build["sealed_definition_path"]).is_absolute() and Path(build["sealed_context_path"]).is_absolute(), f"sealed container build paths are not absolute for {label}")
    _fail(Path(build["sealed_definition_path"]).resolve() != Path(build["definition_path"]).resolve() and Path(build["sealed_context_path"]).resolve() != Path(build["context_path"]).resolve(), f"container build inputs are not separately sealed for {label}")


def _check_container_build_command(build_execution: dict[str, Any], build: dict[str, Any], save_execution: dict[str, Any] | None = None) -> None:
    invocation = build_execution["invocation"]
    argv = invocation["argv"]
    identity = build["runtime_identity"]
    label = build.get("image_id", build["image_reference"])
    _check_sealed_container_build_inputs(build)
    _authenticated_docker_info(build, build["acceptance_run_id"])
    _fail(invocation["executable_path"] == identity["docker_cli_path"] and invocation["executable_digest"] == identity["docker_cli_digest"], f"container builder executable identity mismatch for {label}")
    if argv[1:3] == ["buildx", "build"]:
        buildx = True
    elif argv[1:2] == ["build"]:
        buildx = False
    else:
        _fail(False, f"container builder command mismatch for {label}")

    def option_values(name: str) -> list[str]:
        values = []
        for index, argument in enumerate(argv):
            if argument == name and index + 1 < len(argv):
                values.append(argv[index + 1])
            elif argument.startswith(name + "="):
                values.append(argument.split("=", 1)[1])
        return values

    _fail(option_values("--network") == ["none"], f"container build network is not offline for {label}")
    _fail(option_values("--pull") == ["false"], f"container build pull is not disabled for {label}")
    _fail(option_values("--file") == [build["build_definition_argument"]], f"container build definition argument mismatch for {label}")
    _fail(option_values("--tag") == [build["image_reference"]], f"container build tag argument mismatch for {label}")
    supplied_build_args = []
    for index, argument in enumerate(argv):
        if argument == "--build-arg" and index + 1 < len(argv):
            supplied_build_args.append(argv[index + 1])
        elif argument.startswith("--build-arg="):
            supplied_build_args.append(argument.split("=", 1)[1])
    expected_build_args = [f"{key}={value}" for key, value in sorted((build.get("sealed_build_args") or {}).items())]
    _fail(supplied_build_args == expected_build_args, f"container build ARG evidence mismatch for {label}")
    expected_build_contexts = [entry["build_context"] for entry in build.get("local_base_inputs", []) if entry.get("build_context") is not None]
    _fail(option_values("--build-context") == expected_build_contexts, f"sealed container build-context census mismatch for {label}")
    _fail(bool(argv) and argv[-1] == build["build_context_argument"], f"container build context argument mismatch for {label}")
    platform = option_values("--platform")
    _fail(len(platform) <= 1 and all(platform), f"container build platform argument mismatch for {label}")
    archive = Path(build["oci_archive_path"])
    _fail(archive.is_file(), f"container build archive is missing for {label}")
    archive_mtime = archive.stat().st_mtime_ns
    if buildx:
        expected_builder = [build["builder"]] if build.get("builder") is not None else []
        _fail(option_values("--builder") == expected_builder, f"buildx builder argument mismatch for {label}")
        expected_target = [build["target"]] if build.get("target") is not None else []
        _fail(option_values("--target") == expected_target, f"buildx target argument mismatch for {label}")
        expected_stage = docker_target_stage(Path(build["definition_path"]).read_text(), build.get("build_args", {}), build.get("target"))
        _fail(build.get("target_stage") == expected_stage, f"container target stage provenance mismatch for {label}")
        inspection = build["runtime_executions"].get("builder_inspect")
        _fail(isinstance(inspection, dict), f"buildx builder inspection missing for {label}")
        builder_evidence = _check_execution(
            {"execution": inspection}, build["parent_execution_id"],
            acceptance_run_id=build["acceptance_run_id"], check_command=False,
        )
        builder_invocation = builder_evidence["invocation"]
        _fail(builder_invocation["executable_path"] == identity["docker_cli_path"] and builder_invocation["executable_digest"] == identity["docker_cli_digest"], f"buildx builder inspection executable identity mismatch for {label}")
        _fail(builder_invocation["argv"] and builder_invocation["argv"][0] == invocation["argv"][0], f"buildx builder inspection argv executable mismatch for {label}")
        _fail(builder_invocation["environment"] == invocation["environment"], f"buildx builder inspection environment mismatch for {label}")
        _fail(builder_invocation["cwd"] == invocation["cwd"], f"buildx builder inspection cwd mismatch for {label}")
        _fail(builder_invocation["argv"][1:] == ["buildx", "inspect", *expected_builder], f"buildx builder inspection argv mismatch for {label}")
        _fail(builder_evidence["terminal"]["ended_monotonic_ns"] <= build_execution["invocation"]["started_monotonic_ns"], f"buildx builder proof is not pre-build for {label}")
        builder_output = Path(builder_evidence["terminal"]["stdout_path"]).read_text()
        builder_name = re.search(r"(?m)^Name:\s*(\S+)\s*$", builder_output)
        _fail(builder_name is not None and builder_name.group(1) == build.get("effective_builder"), f"buildx effective builder identity mismatch for {label}")
        _fail(build.get("builder") is None or build["builder"] == build.get("effective_builder"), f"buildx selected/effective builder mismatch for {label}")
        _fail(re.search(r"(?m)^Driver:\s*docker\s*$", builder_output) is not None and build.get("builder_driver") == "docker", f"buildx builder driver is not local for {label}")
        _fail(option_values("--output") == [f"type=oci,dest={build['oci_archive_path']}"], f"buildx output identity mismatch for {label}")
        _fail(build_execution["invocation"]["started_wall_ns"] <= archive_mtime <= build_execution["terminal"]["ended_wall_ns"], f"buildx output freshness mismatch for {label}")
        expected_argv = [
            argv[0], "buildx", "build", "--network=none", "--pull=false",
            "--output", f"type=oci,dest={build['oci_archive_path']}", "--tag", build["image_reference"],
            "--file", build["build_definition_argument"], "--provenance=false", "--progress=plain",
        ]
        if build.get("builder") is not None:
            expected_argv.extend(["--builder", build["builder"]])
        for build_context in expected_build_contexts:
            expected_argv.extend(["--build-context", build_context])
        for argument in expected_build_args:
            expected_argv.extend(["--build-arg", argument])
        if build.get("target") is not None:
            expected_argv.extend(["--target", build["target"]])
        if platform:
            expected_argv.extend(["--platform", platform[0]])
        expected_argv.append(build["build_context_argument"])
        _fail(argv == expected_argv, f"container builder command has unexpected or misordered arguments for {label}")
        return
    _fail(save_execution is not None, f"classic build save evidence missing for {label}")
    _fail(option_values("--iidfile") == [build.get("iid_path")], f"classic build immutable identity mismatch for {label}")
    iid_path = Path(build["iid_path"])
    _fail(iid_path.is_file() and _file_digest(iid_path) == build.get("iid_digest") and iid_path.read_text().strip() == build.get("image_iid"), f"classic build IID evidence mismatch for {label}")
    _fail(build.get("image_iid") == build["image_config_digest"], f"classic build/archive immutable identity mismatch for {label}")
    save_invocation = save_execution["invocation"]
    save_argv = save_invocation["argv"]
    _fail(save_invocation["executable_path"] == identity["docker_cli_path"] and save_invocation["executable_digest"] == identity["docker_cli_digest"], f"classic build save executable mismatch for {label}")
    _fail(save_argv[1:] == ["save", "--output", build["oci_archive_path"], build["image_iid"]], f"classic build save command mismatch for {label}")
    _fail(build_execution["terminal"]["ended_monotonic_ns"] <= save_execution["invocation"]["started_monotonic_ns"], f"classic save started before build completion for {label}")
    _fail(save_execution["invocation"]["started_wall_ns"] <= archive_mtime <= save_execution["terminal"]["ended_wall_ns"], f"classic archive freshness mismatch for {label}")
    expected_argv = [
        argv[0], "build", "--network=none", "--pull=false", "--file", build["build_definition_argument"],
        "--tag", build["image_reference"], "--iidfile", build["iid_path"],
    ]
    for build_context in expected_build_contexts:
        expected_argv.extend(["--build-context", build_context])
    for argument in expected_build_args:
        expected_argv.extend(["--build-arg", argument])
    if platform:
        expected_argv.extend(["--platform", platform[0]])
    expected_argv.append(build["build_context_argument"])
    _fail(argv == expected_argv, f"container builder command has unexpected or misordered arguments for {label}")


def _check_driver_image_evidence(build: dict[str, Any], driver_execution_id: str | None = None) -> None:
    label = build["image_reference"]
    build_execution = _check_execution(
        {"execution": build["execution"]}, driver_execution_id or build["parent_execution_id"],
        acceptance_run_id=build["acceptance_run_id"], check_command=False,
    )
    save_execution = _check_execution(
        {"execution": build["runtime_executions"]["save"]}, build["execution"]["execution_id"],
        acceptance_run_id=build["acceptance_run_id"], check_command=False,
    ) if "save" in build["runtime_executions"] else None
    build_document = _json_evidence(build["record_path"], _file_digest(Path(build["record_path"])), "driver-image build record")
    _fail(build_document.get("record_digest") == _digest({key: value for key, value in build_document.items() if key != "record_digest"}), f"driver-image build record digest mismatch for {label}")
    _fail(build_document == build, f"driver-image build content mismatch for {label}")
    _check_container_build_command(build_execution, build, save_execution)
    _check_container_base_inputs(build, build_execution)
    context_identity, context_entries = _tree_identity(Path(build["context_path"]))
    _fail(context_identity == build["context_digest"] and context_entries == build["context_entries"], f"driver-image build context mismatch for {label}")
    _fail(_file_digest(Path(build["definition_path"])) == build["definition_digest"], f"driver-image build definition mismatch for {label}")
    _fail(_file_digest(Path(build["oci_archive_path"])) == build["oci_archive_digest"], f"driver-image build archive mismatch for {label}")
    _fail(_tree_identity(Path(build["oci_layout_path"]))[0] == build["oci_layout_digest"], f"driver-image build layout mismatch for {label}")
    inspection_document = _json_evidence(build["oci_inspection_path"], build["oci_inspection_digest"], "driver-image OCI inspection")
    _fail(inspection_document.get("record_digest") == _digest({key: value for key, value in inspection_document.items() if key != "record_digest"}) == build["oci_inspection_record_digest"], f"driver-image OCI inspection digest mismatch for {label}")
    _fail(inspection_document.get("record_type") == "oci_layout_inspection" and inspection_document.get("execution_id") == build["execution_id"] and inspection_document.get("acceptance_run_id") == build["acceptance_run_id"] and inspection_document.get("image_reference") == build["image_reference"], f"driver-image OCI inspection identity mismatch for {label}")
    recorded_image = inspection_document["inspection"]
    for key, build_key in (("manifest_digest", "image_manifest_digest"), ("config_digest", "image_config_digest"), ("index_digest", "oci_index_digest"), ("layer_digests", "layer_digests"), ("diff_ids", "diff_ids")):
        _fail(recorded_image[key] == build[build_key], f"driver-image output identity mismatch for {label}: {key}")
    recorded_cache = recorded_image.get("loader_cache")
    image = inspect_oci_layout(
        Path(build["oci_layout_path"]),
        expected_image_id=recorded_image.get("image_id"),
        expected_manifest_digest=build["image_manifest_digest"],
        execution_context={"execution": recorded_cache["execution"]} if recorded_cache else None,
    )
    _fail(image == recorded_image, f"driver-image physical/recorded inspection mismatch for {label}")
    with tempfile.TemporaryDirectory(prefix="rocm-driver-image-") as temporary:
        normalized = Path(temporary) / "layout"
        docker = _prepare_oci_archive_layout(
            Path(build["oci_archive_path"]), build["image_reference"], normalized,
            selection_image=build["image_config_digest"], image_id=recorded_image.get("image_id"),
        )
        normalized_image = inspect_oci_layout(
            normalized,
            expected_image_id=recorded_image.get("image_id"),
            expected_manifest_digest=build["image_manifest_digest"],
            execution_context={"execution": recorded_cache["execution"]} if recorded_cache else None,
        )
        _fail(normalized_image == recorded_image, f"driver-image normalized archive/recorded inspection mismatch for {label}")
        _validate_docker_oci_equivalence(normalized_image, docker)


def _check_acceptance_production(data: dict[str, Any]) -> None:
    acceptance = data["acceptance_run"]
    execution_mounts = _acceptance_execution_mounts(acceptance)
    input_document = _json_evidence(acceptance["production_manifest_path"], acceptance["production_manifest_digest"], "acceptance production input")
    production_path = Path(input_document["production_path"])
    production = _json_evidence(production_path, _file_digest(production_path), "acceptance production")
    _fail(production.get("record_digest") == _digest({key: value for key, value in production.items() if key != "record_digest"}), "acceptance production content digest mismatch")
    _fail(production.get("schema") == "deepstream-rocm-acceptance-production-v1", "acceptance production schema mismatch")
    for key in ("evaluation_commit", "source_tree_digest", "acceptance_run_id", "parent_execution_id", "repository_root", "evidence_root"):
        _fail(production.get(key) == input_document.get(key), f"acceptance production identity mismatch for {key}")
    _fail(production["evaluation_commit"] == data["evaluation_commit"] and production["source_tree_digest"] == data["baseline_catalog"]["source_tree_digest"], "acceptance production source identity mismatch")
    repository = Path(acceptance["repository_root"]).resolve()
    tracked_paths = {entry["path"] for entry in _repository_entries(repository, data["evaluation_commit"])}
    for generator in production["generator"]:
        generator_path = generator["path"]
        if generator_path == "/workspace" or generator_path.startswith("/workspace/"):
            generator_path = str(repository / generator_path.removeprefix("/workspace").lstrip("/"))
        path = Path(generator_path).resolve()
        _fail(path.is_relative_to(repository) and path.relative_to(repository).as_posix() in tracked_paths, "acceptance generator is outside the evaluation commit")
        _fail(_file_digest(path) == generator["digest"], "acceptance generator digest mismatch")
    input_methods = input_document["methods"]
    production_methods = {method["id"]: method for method in production["methods"]}
    _fail(set(production_methods) == {method["id"] for method in input_methods} and len(production_methods) == len(input_methods), "acceptance production method coverage mismatch")
    envelopes = {}
    root_snapshots = {}
    produced_outputs = {}
    for method in input_methods:
        method_id = method["id"]
        record = production_methods[method_id]
        _fail(record.get("record_digest") == _digest({key: value for key, value in record.items() if key != "record_digest"}), f"acceptance method digest mismatch for {method_id}")
        for key in ("kind", "method_type", "operation", "depends_on", "root", "environment", "outputs", "links", "source_inputs"):
            _fail(record.get(key) == method.get(key), f"acceptance method identity mismatch for {method_id}:{key}")
        evidence = _check_execution({"execution": record["execution"]}, acceptance["driver_execution"]["execution_id"], acceptance_run_id=acceptance["id"], check_command=False, path_mappings={"/workspace": str(repository)}, mounts=execution_mounts, mount_copy_relocation=True)
        invocation = evidence["invocation"]
        _fail(invocation["argv"] == method["argv"] and invocation["environment"] == method["environment"], f"acceptance method argv/environment mismatch for {method_id}")
        backend = method_id.split("-", 2)[1]
        _fail(backend in {"amd", "nvidia"}, f"acceptance method backend mismatch for {method_id}")
        toolchain = next(item["toolchain"] for item in data["install_manifests"] if item["backend"] == backend)
        compiler = toolchain["compiler_path"]
        _fail(invocation["environment"].get("CC") == compiler, f"acceptance method compiler environment mismatch for {method_id}: actual={invocation['environment'].get('CC')} expected={compiler}")
        _fail(_file_digest(Path(compiler)) == toolchain["compiler_digest"], f"acceptance compiler identity mismatch for {method_id}")
        _check_production_compiler_invocation(method, invocation, toolchain)
        _check_production_source_closure(record, method, data, evidence, produced_outputs)
        _fail(invocation["cwd"] == method["cwd"], f"acceptance method cwd mismatch for {method_id}")
        _fail(invocation["record_digest"] == record["invocation_digest"] and evidence["terminal"]["record_digest"] == record["terminal_digest"], f"acceptance method envelope binding mismatch for {method_id}")
        for dependency in method.get("depends_on", []):
            _fail(dependency in envelopes, f"acceptance method executed before prerequisite {method_id}:{dependency}")
            _fail(envelopes[dependency]["terminal"]["ended_monotonic_ns"] <= invocation["started_monotonic_ns"], f"acceptance prerequisite did not finish before {method_id}:{dependency}")
        expected_before = root_snapshots.get(record["root"], [])
        _fail(record["before_entries"] == expected_before, f"acceptance method before snapshot mismatch for {method_id}")
        root_snapshots[record["root"]] = record["after_entries"]
        after_files = {entry["path"]: entry["digest"] for entry in record["after_entries"] if entry["type"] == "file"}
        _fail(all(after_files.get(path) == digest for path, digest in record["outputs"].items()), f"acceptance method output snapshot mismatch for {method_id}")
        before_entries = {entry["path"]: entry for entry in record["before_entries"]}
        after_entries = {entry["path"]: entry for entry in record["after_entries"]}
        _fail(all(before_entries.get(path) != after_entries.get(path) for path in record["outputs"]), f"acceptance method did not change its declared outputs for {method_id}")
        _check_production_entry_transition(record)
        _check_production_symlink_transition(record, expected_before)
        produced_outputs.update({str(Path(record["root"]) / path): digest for path, digest in record["outputs"].items()})
        envelopes[method_id] = evidence
    for record in data["build_records"]:
        method_ids = record.get("production_method_ids", [])
        _fail(bool(method_ids) and all(method_id in production_methods and production_methods[method_id]["kind"] == "build" for method_id in method_ids), f"build production method mismatch for {record['backend']}")
        for method_id in method_ids:
            method = production_methods[method_id]
            _fail(method_id.split("-", 2)[1] == record["backend"] and method["root"] == record["root"] and method["environment"].get("GPU_VENDOR") == record["backend"], f"build backend/root/environment mismatch for {record['backend']}:{method_id}")
        _fail(record["execution"]["execution_id"] in method_ids and production_methods[record["execution"]["execution_id"]]["execution"] == record["execution"], f"build execution/production binding mismatch for {record['backend']}")
        outputs = {path: digest for method_id in method_ids for path, digest in production_methods[method_id]["outputs"].items()}
        _fail(outputs == record["artifact_digests"], f"build production output mismatch for {record['backend']}")
    for record in data["package_records"]:
        method_ids = record.get("production_method_ids", [])
        _fail(len(method_ids) == 1 and production_methods[method_ids[0]]["kind"] == "package", f"package production method mismatch for {record['backend']}")
        method = production_methods[method_ids[0]]
        expected_root = acceptance["backend_environments"][record["backend"]]["package_staging_root"]
        _fail(method_ids[0].split("-", 2)[1] == record["backend"] and method["root"] == expected_root and method["environment"].get("GPU_VENDOR") == record["backend"], f"package backend/root/environment mismatch for {record['backend']}")
        _fail(method["execution"] == record["execution"], f"package execution/production binding mismatch for {record['backend']}")
        outputs = method["outputs"]
        _fail(outputs == {Path(output["archive_path"]).name: output["archive_digest"] for output in record["outputs"]}, f"package production output mismatch for {record['backend']}")
    driver = _check_execution({"execution": acceptance["driver_execution"]}, acceptance_run_id=acceptance["id"], check_command=False)
    for method_id, evidence in envelopes.items():
        _fail(
            driver["invocation"]["started_monotonic_ns"] <= evidence["invocation"]["started_monotonic_ns"]
            and evidence["terminal"]["ended_monotonic_ns"] <= driver["terminal"]["ended_monotonic_ns"],
            f"acceptance method outside parent execution interval: {method_id}",
        )
    try:
        summary = json.loads(Path(driver["terminal"]["stdout_path"]).read_text())
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ParityError(f"invalid acceptance driver production output: {error}") from error
    _fail(summary == {"path": str(production_path), "digest": _file_digest(production_path), "methods": [method["id"] for method in input_methods]}, "acceptance driver production output mismatch")


def _check_host_driver_confinement_record(confinement: dict[str, Any]) -> None:
    path = Path(confinement["record_path"])
    record = _json_evidence(path, _file_digest(path), "host-driver confinement aggregate")
    _fail(record.get("record_digest") == _digest({key: value for key, value in record.items() if key != "record_digest"}), "host-driver confinement aggregate digest mismatch")
    _fail(record == confinement, "host-driver confinement aggregate content mismatch")


def _check_confinement_denials(acceptance: dict[str, Any], confinement: dict[str, Any]) -> None:
    try:
        network_run = confinement["network_probe"]
        network_events = _probe_events(network_run, "network")
        _fail(network_events == confinement["network_events"], "confined network event aggregate mismatch")
        network_denied = _denial_observed(network_run, network_events)
        _fail(confinement["network_denied"] == network_denied and confinement["network_disabled"] == network_denied and network_denied, "confined network denial aggregate mismatch")
        network_document = _json_evidence(acceptance["network_probe_path"], acceptance["network_probe_digest"], "network probe")
        _fail([item["execution"]["execution_id"] for item in network_document["executions"]] == [network_run["execution"]["execution_id"]], "network probe/confinement execution binding mismatch")

        package_results = confinement["package_manager_probes"]
        package_denied = bool(package_results)
        for probe in package_results:
            events = _probe_events(probe["run"], "package_manager")
            _fail(events == probe["events"], f"confined package-manager event aggregate mismatch for {probe['manager']}")
            denied = _denial_observed(probe["run"], events, manager=probe["manager"])
            _fail(probe["denied"] == denied and denied, f"confined package-manager denial aggregate mismatch for {probe['manager']}")
            package_denied = package_denied and denied
        _fail(confinement["package_managers_denied"] == package_denied and confinement["package_managers_disabled"] == package_denied and package_denied, "confined package-manager denial aggregate mismatch")
        package_document = _json_evidence(acceptance["package_manager_probe_path"], acceptance["package_manager_probe_digest"], "package manager probe")
        _fail([item["execution"]["execution_id"] for item in package_document["executions"]] == [probe["run"]["execution"]["execution_id"] for probe in package_results], "package-manager probe/confinement execution binding mismatch")
    except (OSError, ValueError, KeyError) as error:
        if isinstance(error, ParityError):
            raise
        raise ParityError(f"invalid confined denial evidence: {error}") from error


def _check_acceptance_driver_tools_image(acceptance: dict[str, Any], invocation: dict[str, Any]) -> None:
    run = acceptance["driver_confinement"]["driver"]
    build = acceptance["driver_image"]
    _fail(
        run["image_manifest_digest"] == build["image_manifest_digest"] and run["image_config_digest"] == build["image_config_digest"],
        "acceptance driver tools original image mismatch",
    )
    execution_manifest = run.get("execution_image_manifest_digest") or run["image_manifest_digest"]
    execution_config = run.get("execution_image_config_digest") or run["image_config_digest"]
    _fail(
        invocation["image_manifest_digest"] == execution_manifest and invocation["image_config_digest"] == execution_config,
        "acceptance driver tools image mismatch",
    )
    delivery = run.get("mount_delivery")
    expected_manifest = delivery["image_manifest_digest"] if delivery else build["image_manifest_digest"]
    expected_config = delivery["image_config_digest"] if delivery else build["image_config_digest"]
    _fail(
        execution_manifest == expected_manifest and execution_config == expected_config,
        "acceptance driver tools execution image mismatch",
    )


def _check_oci_execution_aliases(data: dict[str, Any]) -> None:
    acceptance = data["acceptance_run"]
    if "driver_confinement" in acceptance:
        _fail(acceptance["driver_execution"] == acceptance["driver_confinement"]["driver"]["execution"], "acceptance driver/OCI execution identity mismatch")
    for component in _leaves(data):
        for run in component["validation_runs"]:
            if "oci_runtime" in run:
                _fail(run["oci_runtime"]["execution"] == run["execution"], f"validation run/OCI execution identity mismatch for {run['run_id']}")


def validate_ledger(data: dict[str, Any], full_parity: bool = False, schema_path: Path = SCHEMA_PATH, allow_fixture: bool = False) -> None:
    if full_parity and data["acceptance_run"]["evidence_mode"] != "production" and not allow_fixture:
        raise ParityError("full parity requires production evidence")
    _check_finite(data)
    schema = json.loads(schema_path.read_text())
    try:
        Draft202012Validator(schema).validate(data)
    except ValidationError as error:
        raise ParityError(str(error)) from error
    _check_oci_execution_aliases(data)
    nodes = list(_components(data["components"]))
    _unique([node["id"] for node in nodes], "component IDs")
    index = {node["id"]: node for node in nodes}
    leaves = _leaves(data)
    baseline_backends, behavior_map = _check_catalog(data, index)
    _unique([platform["id"] for platform in data["evaluation_platforms"]], "evaluation platform IDs")
    platforms = {platform["id"]: platform for platform in data["evaluation_platforms"]}
    _fail({platform["backend"] for platform in platforms.values()} == {"amd", "nvidia"}, "evaluation platform coverage mismatch")
    if full_parity and data["acceptance_run"]["evidence_mode"] == "production":
        _check_workload_gpu_activity(data, evidence_mode="production")
    _check_platform_profilers(data)
    physical_evidence_declared = "host_observation" in data["acceptance_run"] and all("physical_evidence" in platform for platform in data["evaluation_platforms"])
    if full_parity and physical_evidence_declared:
        _check_physical_gpu_evidence(data)
    baseline_runs = _check_baseline_runs(data, platforms)
    assets = {}
    for component in leaves:
        for asset in component["assets"]:
            _fail(asset["id"] not in assets, f"duplicate asset ID {asset['id']}")
            _fail(asset["revision"].strip().lower() not in MUTABLE_REVISIONS, f"mutable asset revision {asset['revision']}")
            assets[asset["id"]] = asset
    _check_asset_documents(data, assets, full_parity)
    manifests = {manifest["id"]: manifest for manifest in data["install_manifests"]}
    packages = {package["backend"]: package for package in data["package_records"]}
    current_runs = {}
    for component in leaves:
        _check_unique_leaf_test_ids(component)
        behavior_ids = {behavior["id"] for behavior in component["behaviors"]}
        _fail(len(behavior_ids) == len(component["behaviors"]), f"duplicate behavior ID for {component['id']}")
        for run in component["validation_runs"]:
            _fail(run["run_id"] not in current_runs, f"duplicate validation run ID {run['run_id']}")
            current_runs[run["run_id"]] = {**run, "component_id": component["id"]}
            _check_execution(run, data["acceptance_run"]["driver_execution"]["execution_id"], all(test["outcome"] != "failed" for test in run["test_results"]), run["acceptance_run_id"], check_command=not _uses_direct_workload_profiler(run))
            _check_test_results(component, run, data["evaluation_commit"], behavior_ids)
            _check_configuration(run, data["baseline_catalog"]["configuration_mappings"], run["run_id"])
            platform = platforms.get(run["platform_id"])
            _fail(platform is not None and platform["backend"] == run["backend"] and platform["gpu"] == run["gpu"], f"validation platform mismatch for {run['run_id']}")
            manifest = manifests.get(run["install_manifest_id"])
            _fail(manifest is not None and manifest["backend"] == run["backend"], f"run install backend mismatch for {run['run_id']}")
            if component["validation_status"] == "passed" or full_parity:
                _fail(run["acceptance_run_id"] == data["acceptance_run"]["id"], f"run acceptance identity mismatch for {run['run_id']}")
                _fail(manifest["digest"] == run["manifest_digest"], f"run install mismatch for {run['run_id']}")
                package = packages.get(run["backend"])
                _fail(package is not None and package["package_digest"] == run["package_digest"], f"run package mismatch for {run['run_id']}")
            runtime_field = "rocm" if run["backend"] == "amd" else "cuda"
            _fail(platform["host"] == run["host"], f"run host mismatch for {run['run_id']}")
            endpoint_ids = run.get("endpoint_platform_ids", [])
            if endpoint_ids:
                _fail(len(endpoint_ids) == 2 and endpoint_ids[0] == run["platform_id"], f"two-host endpoint selection mismatch for {run['run_id']}")
                endpoints = [platforms.get(endpoint_id) for endpoint_id in endpoint_ids]
                _fail(all(endpoint is not None and endpoint["backend"] == run["backend"] for endpoint in endpoints), f"unknown/wrong-backend two-host endpoint for {run['run_id']}")
                _fail(endpoints[0]["host_id"] != endpoints[1]["host_id"] and endpoints[0]["host"] != endpoints[1]["host"], f"two-host endpoints are not physically distinct for {run['run_id']}")
                _fail(set(run["rdma_interfaces"]) == set(endpoint_ids) and all(run["rdma_interfaces"].values()), f"RDMA interface coverage mismatch for {run['run_id']}")
            else:
                _fail("rdma_interfaces" not in run, f"RDMA interfaces without two-host endpoints for {run['run_id']}")
            _fail(manifest["gpu_architecture"] == platform["gpu"], f"run architecture mismatch for {run['run_id']}")
            _fail(manifest["runtime_version"] == manifest["toolchain"]["runtime_version"] == run[runtime_field], f"run toolchain mismatch for {run['run_id']}")
            _fail(manifest["toolchain"]["driver_version"] == platform["driver"], f"run driver mismatch for {run['run_id']}")
            _fail(manifest["toolchain_digest"] == platform["toolchain_digest"] == run["toolchain_digest"] == _digest(manifest["toolchain"]), f"run toolchain identity mismatch for {run['run_id']}")
            _fail(manifest["device_config_digest"] == platform["device_config_digest"] == run["device_config_digest"] == _device_digest(platform), f"run device identity mismatch for {run['run_id']}")
            _fail(platform["hardware_config_digest"] == run["hardware_config_digest"] == _hardware_digest(platform), f"run hardware identity mismatch for {run['run_id']}")
    _check_packages(data, index, assets, baseline_backends, full_parity)
    for component in leaves:
        if component["validation_status"] == "passed":
            for run in component["validation_runs"]:
                _fail(all(test["outcome"] == "passed" for test in run["test_results"]), f"failed current evidence for {component['id']}")
        for behavior in component["behaviors"]:
            _check_behavior(component, behavior, assets, baseline_backends, baseline_runs, current_runs, behavior_map[(component["id"], behavior["id"])], data["baseline_catalog"]["workload_policies"], data["numerical_samples"], data["distribution_evidence"], data["performance_samples"], data["memory_evidence"], data["stress_evidence"], data["rdma_evidence"], data["baseline_catalog"]["records"], data)
        if component["portability"] == "nvidia-only":
            negative_ids = set(component["applicability_evidence"]["negative_test_ids"])
            _fail(negative_ids and negative_ids.issubset(_passing_test_ids(component["validation_runs"], "amd", evidence_role="negative")), f"missing NVIDIA-only negative evidence for {component['id']}")
        if component["applicability"] == "not-applicable":
            evidence = component["applicability_evidence"]
            _fail(len(set(evidence.get("reviewers", []))) == 2, f"unreviewed exclusion for {component['id']}")
            negative_ids = set(evidence["negative_test_ids"])
            _fail(negative_ids and negative_ids.issubset(_passing_test_ids(component["validation_runs"], "amd", evidence_role="negative")), f"missing exclusion evidence for {component['id']}")
    for component in nodes:
        _check_group_summary(component, baseline_backends)
    for component in nodes:
        if _effective_validation(component) != "passed":
            continue
        for dependency_id in component["depends_on"]:
            dependency = index[dependency_id]
            details = component.get("dependency_kinds", {}).get(dependency_id, {"kind": "build"})
            if details["kind"] == "negative-evidence":
                negative_ids = set(details.get("negative_test_ids", []))
                _fail(bool(negative_ids), f"empty negative dependency evidence for {dependency_id}")
                expected_behavior = details.get("behavior_id")
                _fail(expected_behavior in _behavior_ids(dependency), f"negative dependency behavior mismatch for {dependency_id}")
                _fail("configuration_digest" in details and "diagnostic" in details, f"incomplete negative dependency assertion for {dependency_id}")
                runs = _all_validation_runs(dependency)
                _fail(negative_ids.issubset(_passing_test_ids(runs, "amd", evidence_role="negative")), f"missing negative dependency evidence for {dependency_id}")
                for run in runs:
                    if run["backend"] != "amd":
                        continue
                    for test in run["test_results"]:
                        if test["test_id"] in negative_ids and test["evidence_role"] == "negative" and test["outcome"] == "passed":
                            rejection = test["rejection"]
                            _fail(rejection["behavior_id"] == expected_behavior, f"negative dependency rejected-behavior mismatch for {dependency_id}")
                            _fail(rejection["configuration_digest"] == details["configuration_digest"] == run["configuration_digest"], f"negative dependency configuration mismatch for {dependency_id}")
                            _fail(rejection["diagnostic"] == details["diagnostic"], f"negative dependency diagnostic mismatch for {dependency_id}")
                continue
            _fail(_effective_implementation(dependency) == "implemented", f"unimplemented dependency {dependency_id}")
            _fail(_effective_validation(dependency) == "passed", f"unpassed dependency {dependency_id}")
            backends = {details["backend"]} if "backend" in details else _positive_backends(component, baseline_backends)
            for backend in backends:
                if backend == "amd" and details["kind"] == "runtime":
                    _fail(dependency["portability"] == "portable", f"NVIDIA-only AMD runtime dependency {dependency_id}")
                _fail(backend in _positive_backends(dependency, baseline_backends), f"dependency backend mismatch for {dependency_id}")
                _fail(bool(_passing_test_ids(_all_validation_runs(dependency), backend)), f"missing positive {backend} dependency evidence for {dependency_id}")
    if full_parity:
        if not physical_evidence_declared:
            _check_physical_gpu_evidence(data)
        acceptance = data["acceptance_run"]
        runtime_document = _json_evidence(acceptance["runtime_inventory_path"], acceptance["runtime_inventory_digest"], "runtime inventory")
        _fail(runtime_document == {"resolutions": acceptance["runtime_inventory_resolutions"]}, "runtime inventory content mismatch")
        runtime_execution = _check_execution({"command": acceptance["runtime_inventory_command"], "execution": acceptance["runtime_inventory_execution"]}, acceptance["driver_execution"]["execution_id"], acceptance_run_id=acceptance["id"], mounts=_acceptance_execution_mounts(acceptance), mount_copy_relocation=True)
        _fail(Path(runtime_execution["invocation"]["stdout_path"]).read_bytes() == Path(acceptance["runtime_inventory_path"]).read_bytes(), "runtime inventory stdout mismatch")
        _verify_repository_catalog(data)
        _fail({record["category"] for record in data["baseline_catalog"]["records"]} == INVENTORY_CATEGORIES, "incomplete independent inventory categories")
        for component in leaves:
            if any(behavior["validation_status"] == "blocked-external" for behavior in component["behaviors"]):
                raise ParityError(f"external blocker in {component['id']}")
            if component["portability"] == "portable" and component["applicability"] == "applicable":
                _fail(component["validation_status"] == "passed", f"unpassed portable component {component['id']}")
                for behavior in component["behaviors"]:
                    _fail(behavior["validation_status"] == "passed", f"unpassed behavior in {component['id']}")
        acceptance = data["acceptance_run"]
        _fail(acceptance["source_commit"] == data["evaluation_commit"], "stale acceptance run")
        _fail("driver_confinement" in acceptance and "driver_image" in acceptance, "full parity requires an inspected confined driver")
        driver = _check_execution({**acceptance, "command": f"bash build/build.sh {' '.join(acceptance['driver_options'])}", "execution": acceptance["driver_execution"]}, acceptance_run_id=acceptance["id"])
        if "driver_confinement" in acceptance:
            confinement = acceptance["driver_confinement"]
            _check_host_driver_confinement_record(confinement)
            _fail(driver["invocation"]["execution_backend"] == "oci", "acceptance driver is not confined by OCI")
            _fail(driver["invocation"]["container_argv"] == ["bash", "build/build.sh", *acceptance["driver_options"]], "acceptance driver container argv mismatch")
            _fail(driver["invocation"]["container_working_dir"] == "/workspace", "acceptance driver container working directory mismatch")
            _check_acceptance_driver_tools_image(acceptance, driver["invocation"])
            _fail(confinement["driver"]["confinement_verified"], "acceptance driver confinement was not verified")
            _fail(all(mount["read_only"] for mount in [*confinement["sealed_dependency_mounts"], *confinement["allowlisted_tool_mounts"]]), "acceptance confinement mounts are not read-only")
            expected_writable = {
                str(Path(acceptance["driver_environment"]["BUILD_LOG"]).parent.resolve()),
                *[str(Path(manifest["root"]).resolve()) for manifest in data["install_manifests"]],
                *[str(Path(environment["package_staging_root"]).resolve()) for environment in acceptance["backend_environments"].values()],
            }
            actual_writable = {mount["target"] for mount in confinement.get("writable_mounts", []) if mount["read_only"] is False and mount["source"] == mount["target"]}
            _fail(actual_writable == expected_writable and len(confinement.get("writable_mounts", [])) == len(expected_writable), "acceptance writable mount scope mismatch")
        else:
            _fail(driver["invocation"]["argv"] == ["bash", "build/build.sh", *acceptance["driver_options"]], "acceptance driver argv mismatch")
            _fail(driver["invocation"]["cwd"] == str(Path(acceptance["repository_root"]).resolve()), "acceptance driver working directory mismatch")
        effective_driver_environment = driver["invocation"]["container_environment"] if "driver_confinement" in acceptance else driver["invocation"]["environment"]
        _fail(effective_driver_environment == acceptance["driver_environment"], "acceptance driver environment mismatch")
        _fail(effective_driver_environment.get("GPU_VENDOR") == "amd" and effective_driver_environment.get("ROCM_PATH") == acceptance["backend_environments"]["amd"]["rocm_path"], "acceptance driver backend selection mismatch")
        _fail(not any(key in effective_driver_environment for key in ("LD_PRELOAD", "LD_AUDIT", "PYTHONHOME", "PYTHONPATH", "NVIDIA_VISIBLE_DEVICES")), "acceptance driver inherited forbidden loader/startup hooks")
        for key in ("BUILD_LOG", "STAGE_STATE_DIR", "PACKAGE_STAGING_ROOT"):
            output_path = Path(acceptance["driver_environment"][key])
            _fail(output_path.is_absolute() and not output_path.resolve().is_relative_to(Path(acceptance["repository_root"]).resolve()), f"acceptance {key} is inside the checkout")
        _fail(acceptance["driver_environment"]["PACKAGE_STAGING_ROOT"] == acceptance["backend_environments"]["amd"]["package_staging_root"], "acceptance package staging environment mismatch")
        _fail(acceptance["driver_environment"]["DS_ROOT"] == acceptance["ds_root"] and acceptance["driver_environment"]["DEPS_ROOT"] == acceptance["deps_root"], "acceptance driver root environment mismatch")
        _check_acceptance_production(data)
        confined_runs = []
        if "driver_confinement" in acceptance:
            confinement = acceptance["driver_confinement"]
            confined_runs.extend([confinement["driver"], confinement["network_probe"], *[probe["run"] for probe in confinement["package_manager_probes"]]])
        if "runtime_probe_result" in acceptance:
            confined_runs.append(acceptance["runtime_probe_result"])
        allowlist = _json_evidence(acceptance["host_allowlist_path"], acceptance["host_allowlist_digest"], "host allowlist")
        for executable in allowlist["executables"]:
            _fail(Path(executable["path"]).is_absolute() and _file_digest(Path(executable["path"])) == executable["digest"], "host allowlist executable mismatch")
        allowed_paths = {
            alias
            for executable in allowlist["executables"]
            for alias in (str(Path(executable["path"])), str(Path(executable["path"]).resolve()))
        }
        execution_records = [*data["baseline_runs"]]
        execution_records.extend(
            {"execution": run["performance"]["memory_profiler"][key]}
            for run in data["baseline_runs"] if "memory_profiler" in run.get("performance", {})
            for key in ("producer_execution", "output_capture")
        )
        execution_records.extend({"execution": manifest["toolchain"]["version_execution"]} for manifest in data["install_manifests"])
        execution_records.extend(
            {"execution": platform[f"{purpose}_profiler"]["version_execution"]}
            for platform in data["evaluation_platforms"] for purpose in ("workload", "memory")
        )
        production_input = _json_evidence(acceptance["production_manifest_path"], acceptance["production_manifest_digest"], "acceptance production methods")
        production_output_path = Path(production_input["production_path"])
        production_document = _json_evidence(production_output_path, _file_digest(production_output_path), "acceptance production executions")
        execution_records.extend(production_document["methods"])
        execution_records.extend(record for record in [*data["build_records"], *data["package_records"]] if not record.get("production_method_ids"))
        execution_records.extend(record["dynamic_scan"] for record in data["build_records"] if "dynamic_scan" in record)
        execution_records.extend(
            {"command": f"{replacement['tool_evidence']['path']} --version", "execution": replacement["tool_evidence"]["execution"]}
            for record in data["build_records"]
            for replacement in record["dependency_replacements"]
            if replacement["disposition"] == "build-only"
        )
        for container in data["container_records"]:
            execution_records.append({"execution": container["build_execution"]["execution"]})
            execution_records.extend({"execution": record} for record in container["build_execution"]["runtime_executions"].values())
            inspection = _json_evidence(container["build_execution"]["oci_inspection_path"], container["build_execution"]["oci_inspection_digest"], "OCI build inspection execution")
            cache = inspection["inspection"].get("loader_cache")
            if cache:
                execution_records.append({"execution": cache["execution"]})
                cache_execution = _check_execution({"execution": cache["execution"]}, cache["execution"]["parent_execution_id"], acceptance_run_id=cache["execution"]["acceptance_run_id"], check_command=False)
                _check_allowed_executable(cache_execution, allowed_paths)
        if "driver_image" in acceptance:
            execution_records.append({"execution": acceptance["driver_image"]["execution"]})
            execution_records.extend({"execution": record} for record in acceptance["driver_image"]["runtime_executions"].values())
            driver_image_inspection = _json_evidence(acceptance["driver_image"]["oci_inspection_path"], acceptance["driver_image"]["oci_inspection_digest"], "driver-image OCI inspection")
            driver_image_cache = driver_image_inspection["inspection"].get("loader_cache")
            if driver_image_cache:
                execution_records.append({"execution": driver_image_cache["execution"]})
        execution_records.append({"execution": acceptance["runtime_inventory_execution"]})
        execution_records.extend(
            {"execution": check["execution"]}
            for checks in (acceptance.get("runtime_plugin_checks", {}), acceptance.get("runtime_python_checks", {}))
            for check in checks.values()
        )
        execution_records.append({"execution": acceptance["host_observation"]["execution"]})
        execution_records.extend(
            {"execution": platform["physical_evidence"]["info"][f"{probe}_execution"] if probe in {"gpu", "device"} else platform["physical_evidence"][probe]["execution"]}
            for platform in data["evaluation_platforms"] if "physical_evidence" in platform
            for probe in ("info", "smoke", "gpu", "device")
        )
        for prefix in ("empty_root_proof", "network_probe", "package_manager_probe", "runtime_probe", "dependency_transition"):
            execution_records.extend(_json_evidence(acceptance[f"{prefix}_path"], acceptance[f"{prefix}_digest"], prefix)["executions"])
        execution_records.extend(_json_evidence(acceptance["failure_shims_path"], acceptance["failure_shims_digest"], "failure shims")["shims"])
        execution_records.extend(run for component in leaves for run in component["validation_runs"])
        execution_records.extend(
            {"execution": run["performance"]["memory_profiler"][key]}
            for component in leaves for run in component["validation_runs"] if "memory_profiler" in run.get("performance", {})
            for key in ("producer_execution", "output_capture")
        )
        execution_records.extend(test for component in leaves for run in component["validation_runs"] for test in run["test_results"])
        execution_records.extend(
            {"execution": observation[key]}
            for component in leaves for run in component["validation_runs"] for test in run["test_results"]
            for observation in test.get("endpoint_observations", {}).values() for key in ("command_execution", "gpu_execution", "device_execution")
        )
        execution_records.extend(
            {"execution": run["workload_gpu_activity"]["profiler_execution"]}
            for component in leaves for run in component["validation_runs"]
            if "workload_gpu_activity" in run and not _uses_direct_workload_profiler(run)
        )
        execution_records.extend(
            {"execution": run["workload_gpu_activity"]["workload_process_observation_execution"]}
            for component in leaves for run in component["validation_runs"]
            if "workload_gpu_activity" in run and not _uses_direct_workload_profiler(run)
        )
        execution_records.extend(
            {"execution": run["workload_gpu_activity"]["profiler_output_capture"]}
            for component in leaves for run in component["validation_runs"]
            if "workload_gpu_activity" in run
        )
        execution_records.extend(
            {"execution": endpoint_execution}
            for component in leaves for run in component["validation_runs"] for test in run["test_results"]
            for endpoint_execution in test.get("endpoint_executions", {}).values()
            if endpoint_execution["execution_id"] != test["execution"]["execution_id"]
        )
        execution_records.extend({"execution": run["execution"]} for run in confined_runs)
        execution_records.extend({"execution": run["cleanup_execution"]} for run in confined_runs)
        execution_records.extend({"execution": nested} for run in confined_runs for nested in _oci_nested_executions(run))
        execution_records.extend({"execution": run["oci_runtime"]["execution"]} for component in leaves for run in component["validation_runs"] if "oci_runtime" in run)
        execution_records.extend({"execution": run["oci_runtime"]["cleanup_execution"]} for component in leaves for run in component["validation_runs"] if "oci_runtime" in run)
        execution_records.extend({"execution": nested} for component in leaves for run in component["validation_runs"] if "oci_runtime" in run for nested in _oci_nested_executions(run["oci_runtime"]))
        verification_records = []
        for document_path in data["asset_documents"].values():
            document = _json_evidence(document_path, _file_digest(Path(document_path)), "grant verification")
            if document.get("document_type") in {"grant", "snapshot-tree"}:
                verification_records.append({"execution": document["authenticated_provenance"]["verification_execution"]})
            if document.get("document_type") == "snapshot-tree":
                verification_records.append({"execution": document["source_execution"]})
        execution_records.extend(verification_records)
        execution_records.extend(record for session in data.get("stress_sessions", {}).values() for record in _stress_session_execution_records(session))
        execution_records = _execution_census([{"execution": acceptance["driver_execution"]}, *execution_records])
        ledger_mtime = Path(acceptance["populated_ledger_path"]).stat().st_mtime_ns
        profiler_captures = [
            run["performance"]["memory_profiler"]["output_capture"]
            for run in [*data["baseline_runs"], *[run for component in leaves for run in component["validation_runs"]]]
            if "memory_profiler" in run.get("performance", {})
        ]
        profiler_captures.extend(
            run["workload_gpu_activity"]["profiler_output_capture"]
            for component in leaves for run in component["validation_runs"] if "workload_gpu_activity" in run
        )
        for capture in profiler_captures:
            terminal = _json_evidence(capture["terminal_path"], capture["terminal_digest"], f"profiler capture ledger ordering for {capture['execution_id']}")
            _fail(terminal["ended_wall_ns"] <= ledger_mtime, f"profiler capture postdates ledger generation for {capture['execution_id']}")
        for execution in [record["execution"] for record in execution_records]:
            invocation = _json_evidence(execution["invocation_path"], execution["invocation_digest"], f"execution source identity for {execution['execution_id']}")
            _fail(invocation["acceptance_run_id"] in {acceptance["id"], "baseline-registry"}, f"unexpected execution acceptance identity for {execution['execution_id']}")
            _fail(invocation.get("source_commit") == data["evaluation_commit"] and invocation.get("source_tree_digest") == data["baseline_catalog"]["source_tree_digest"], f"execution source identity mismatch for {execution['execution_id']}")
        _unique([record["execution"]["execution_id"] for record in execution_records], "execution IDs")
        _fail(acceptance["command"] == "bash build/build.sh", "acceptance command mismatch")
        _fail(set(acceptance["driver_options"]) == {"--stage-only", "--skip-deps", "--skip-artifacts", "--package"}, "unconfined acceptance driver options")
        prs = {record["id"]: {"order": PR_ORDER[record["id"]]} for record in data["baseline_catalog"]["prs"]}
        _fail(acceptance["schedule_digest"] == _digest(_canonical_schedule(index, prs)), "acceptance schedule digest mismatch")
        cache = _json_evidence(acceptance["offline_cache_path"], acceptance["offline_cache_digest"], "offline cache")
        cache_entries = cache["entries"]
        dependency_locks = list(acceptance.get("dependency_locks", {}).values())
        physical_replacements = [
            replacement
            for record in data["build_records"]
            for replacement in record["dependency_replacements"]
            if replacement["disposition"] in {"debian", "build-only"}
        ]
        replacement_urls = {
            replacement["package_evidence" if replacement["disposition"] == "debian" else "tool_evidence"]["uri"]
            for replacement in physical_replacements
        }
        wheelhouse_urls = {evidence["uri"] for evidence in acceptance.get("wheelhouse", {}).values()}
        expected_cache_urls = set(acceptance["offline_assets"]) | {lock["repository"] for lock in dependency_locks} | replacement_urls | wheelhouse_urls
        if acceptance.get("source_mirror"):
            expected_cache_urls.add(acceptance["source_repository"])
            expected_cache_urls.update(f"{acceptance['source_repository']}#{path}" for path in acceptance.get("source_gitlink_mirrors", {}))
        for lock in dependency_locks:
            expected_cache_urls.update(f"{lock['repository']}#{path}" for path in lock.get("gitlink_mirrors", {}))
        _fail({entry["url"] for entry in cache_entries} == expected_cache_urls and len(cache_entries) == len(expected_cache_urls), "offline cache URL coverage mismatch")
        for entry in cache_entries:
            if entry.get("kind") == "wheel":
                candidates = [evidence for evidence in acceptance.get("wheelhouse", {}).values() if evidence["uri"] == entry["url"]]
                _fail(len(candidates) == 1, f"offline wheel identity mismatch for {entry['url']}")
                evidence = candidates[0]
                _fail(entry["path"] == evidence["path"] and entry["digest"] == evidence["digest"], f"offline wheel binding mismatch for {entry['url']}")
                _fail(_file_digest(Path(entry["path"])) == entry["digest"], f"offline wheel payload mismatch for {entry['url']}")
                continue
            if entry.get("kind") in {"debian", "build-tool"}:
                disposition = "debian" if entry["kind"] == "debian" else "build-only"
                field = "package_evidence" if disposition == "debian" else "tool_evidence"
                candidates = [replacement for replacement in physical_replacements if replacement["disposition"] == disposition and replacement[field]["uri"] == entry["url"]]
                _fail(len(candidates) == 1, f"offline replacement identity mismatch for {entry['url']}")
                evidence = candidates[0][field]
                _fail(entry["path"] == evidence["path"] and entry["digest"] == evidence["digest"], f"offline replacement binding mismatch for {entry['url']}")
                _fail(_file_digest(Path(entry["path"])) == entry["digest"], f"offline replacement payload mismatch for {entry['url']}")
                continue
            if entry.get("kind") == "bare-git":
                if entry["url"] == acceptance["source_repository"]:
                    lock = acceptance["source_mirror"]
                    mirror_lock = {**lock, "mirror_path": lock["path"], "mirror_type": "bare-git", "mirror_digest": lock["digest"]}
                    declarations = acceptance.get("source_gitlink_mirrors", {})
                    roots = {path: mirror["path"] for path, mirror in declarations.items()}
                    prefix = ""
                elif entry["url"].startswith(acceptance["source_repository"] + "#"):
                    prefix = entry["url"].split("#", 1)[1]
                    lock = acceptance["source_gitlink_mirrors"][prefix]
                    mirror_lock = {**lock, "mirror_path": lock["path"], "mirror_type": "bare-git", "mirror_digest": lock["digest"]}
                    declarations = acceptance.get("source_gitlink_mirrors", {})
                    roots = {path: mirror["path"] for path, mirror in declarations.items()}
                else:
                    candidates = [lock for lock in dependency_locks if entry["url"] == lock["repository"] or entry["url"].startswith(lock["repository"] + "#")]
                    identities = {_dependency_lock_identity(lock) for lock in candidates}
                    _fail(len(identities) == 1, f"offline source mirror identity mismatch for {entry['url']}")
                    lock = candidates[0]
                    declarations = lock.get("gitlink_mirrors", {})
                    roots = {path: mirror["path"] for path, mirror in declarations.items()}
                    prefix = entry["url"][len(lock["repository"]):].removeprefix("#")
                    if prefix:
                        declaration = declarations[prefix]
                        mirror_lock = {**declaration, "mirror_path": declaration["path"], "mirror_type": "bare-git", "mirror_digest": declaration["digest"]}
                    else:
                        mirror_lock = lock
                expected = {
                    "path": mirror_lock["mirror_path"],
                    "digest": mirror_lock["mirror_digest"],
                    "revision": mirror_lock["revision"],
                    "tree_id": mirror_lock["tree_id"],
                    "checkout_digest": mirror_lock["checkout_digest"],
                }
                _fail(all(entry.get(key) == value for key, value in expected.items()), f"offline source mirror binding mismatch for {entry['url']}")
                _fail(entry.get("lfs_objects", {}) == mirror_lock.get("lfs_objects", {}), f"offline LFS object binding mismatch for {entry['url']}")
                _fail(_dependency_mirror_digest(mirror_lock, f"offline-cache:{entry['url']}", roots, declarations, prefix) == entry["digest"], f"offline source mirror payload mismatch for {entry['url']}")
                continue
            asset = acceptance["offline_assets"][entry["url"]]
            _fail(entry["path"] == asset["path"] and entry["digest"] == asset["digest"], f"offline cache identity mismatch for {entry['url']}")
            _fail(entry.get("kind", "archive") == asset.get("kind", "archive"), f"offline cache kind mismatch for {entry['url']}")
            if entry.get("kind") == "snapshot":
                _fail(_digest(snapshot_tree(Path(entry["path"]))["entries"]) == entry["digest"], f"offline cache snapshot mismatch for {entry['url']}")
            else:
                _fail(_file_digest(Path(entry["path"])) == entry["digest"], f"offline cache payload mismatch for {entry['url']}")
        install_manifest = next(item for item in data["install_manifests"] if item["backend"] == "amd")
        expected_plugins = set()
        expected_python = set()
        for artifact in install_manifest["artifacts"]:
            if artifact["file_type"] == "elf" and artifact["path"].endswith(".so"):
                expected_plugins.add(artifact["path"])
            if artifact["file_type"] == "wheel":
                expected_python.update(_python_import_targets(Path(install_manifest["root"]) / artifact["path"], artifact["path"]))
                expected_plugins.update(f"{artifact['path']}:{member['path']}" for member in artifact.get("native_members", []))
        _fail(set(acceptance.get("runtime_plugin_checks", {})) == expected_plugins, "runtime plugin manifest coverage mismatch")
        _fail(set(acceptance.get("runtime_python_checks", {})) == expected_python, "runtime Python manifest coverage mismatch")
        runtime_artifacts = {artifact["path"]: artifact for artifact in install_manifest["artifacts"]}
        python_checks = acceptance.get("runtime_python_checks", {})
        validated_wheel_roots = []
        for artifact_path, artifact in runtime_artifacts.items():
            if artifact["file_type"] != "wheel":
                continue
            names = [name for name in python_checks if name.partition(":")[0] == artifact_path]
            if not names:
                continue
            roots = sorted({python_checks[name]["wheel_root"] for name in names})
            _fail(len(roots) == 1, f"runtime Python wheel extraction root mismatch for {artifact_path}")
            root = Path(roots[0]).resolve(strict=True)
            _check_wheel_installation(Path(install_manifest["root"]) / artifact_path, root, artifact_path)
            validated_wheel_roots.append(root)
        reviewed_runtime_paths = _reviewed_runtime_mapping_paths(data, install_manifest)
        for kind, checks in (("plugin", acceptance.get("runtime_plugin_checks", {})), ("python", acceptance.get("runtime_python_checks", {}))):
            _fail(set(checks) == set(acceptance[f"runtime_{kind}_closure"]), f"runtime {kind} closure/check coverage mismatch")
            for name, check in checks.items():
                execution = _check_execution(
                    {"execution": check["execution"]},
                    acceptance["driver_execution"]["execution_id"],
                    acceptance_run_id=acceptance["id"],
                    check_command=False,
                )
                _check_allowed_executable(execution, allowed_paths)
                target = check.get("target")
                _fail(isinstance(target, str), f"runtime {kind} target is not a physical path for {name}")
                if kind == "plugin":
                    artifact_path, separator, member_path = name.partition(":")
                    artifact = runtime_artifacts[artifact_path]
                    expected_digest = artifact["digest"]
                    if separator:
                        member = next(item for item in artifact.get("native_members", []) if item["path"] == member_path)
                        expected_digest = member["digest"]
                    dynamic_dependencies = [
                        str(Path(build["dependency_objects"][dependency["resolved_path"]]["path"]))
                        for build in data["build_records"]
                        if build["backend"] == "amd"
                        for dependency in build["elf_dependencies"]
                        if dependency["relationship"] in {"dynamic", "audit", "filter"} and dependency["artifact_path"] == name and dependency["resolved_path"] in build["dependency_objects"]
                    ]
                    expected_code = _runtime_plugin_probe_code(target, dynamic_dependencies)
                else:
                    artifact_path, _, _ = name.partition(":")
                    artifact = runtime_artifacts[artifact_path]
                    wheel_path = Path(install_manifest["root"]) / artifact_path
                    imports = _python_import_targets(wheel_path, artifact_path)
                    _fail(name in imports, f"runtime Python import is not manifested for {name}")
                    imported = imports[name]
                    _fail(check["module"] == imported["module"] and check["namespace"] == imported["namespace"], f"runtime Python import identity mismatch for {name}")
                    _fail(check["import_root"] == str(Path(check["wheel_root"]) / imported["install_prefix"]), f"runtime Python import root mismatch for {name}")
                    target_path = Path(check["wheel_root"]) / imported["member"]
                    _fail(target_path == Path(target) and target_path.is_dir() if imported["namespace"] else target_path == Path(target) and target_path.is_file(), f"runtime Python target mismatch for {name}")
                    with zipfile.ZipFile(wheel_path) as wheel:
                        expected_digest = None if imported["namespace"] else "sha256:" + hashlib.sha256(wheel.read(imported["member"])).hexdigest()
                    current_wheel_root = Path(check["wheel_root"]).resolve(strict=True)
                    dependency_roots = [str(root) for root in validated_wheel_roots if root != current_wheel_root]
                    expected_code = _runtime_python_probe_code(imported["module"], check["import_root"], target, imported["namespace"], dependency_roots)
                if expected_digest is not None:
                    _fail(_file_digest(Path(target)) == expected_digest, f"runtime {kind} target digest mismatch for {name}")
                _fail(execution["invocation"]["argv"] == ["/usr/bin/python3", "-I", "-S", "-B", "-c", expected_code], f"runtime {kind} probe argv mismatch for {name}")
                _fail(execution["invocation"]["environment"] == _runtime_probe_environment(), f"runtime {kind} probe environment mismatch for {name}")
                output_path = Path(execution["invocation"]["stdout_path"])
                _fail(_file_digest(output_path) == check["output_digest"], f"runtime {kind} output digest mismatch for {name}")
                output = json.loads(output_path.read_text())
                _fail(output.get("flags") == _runtime_probe_flags(), f"runtime {kind} isolation mismatch for {name}")
                if kind == "python":
                    _fail(output.get("module") == check["module"] and output.get("path") == target, f"runtime Python output mismatch for {name}")
                    mapped = output.get("mapped")
                    _fail(isinstance(mapped, list) and all(isinstance(path, str) and path.startswith("/") for path in mapped), f"runtime Python mappings missing for {name}")
                    _fail(not any(token in path.lower() for path in mapped for token in AMD_FORBIDDEN_LIBRARIES), f"runtime Python loaded an NVIDIA dependency for {name}")
                    deps_root = Path(acceptance["deps_root"])
                    _fail(not any(Path(path).is_relative_to(deps_root) for path in mapped), f"runtime Python loaded a dependency-root library for {name}")
                    _fail(not Path(check["wheel_root"]).is_relative_to(deps_root), f"runtime Python wheel root is inside the dependency root for {name}")
                    expected_mappings = set()
                    for build in data["build_records"]:
                        if build["backend"] != "amd" or build["install_digest"] != install_manifest["digest"] or Path(build["root"]) != Path(install_manifest["root"]):
                            continue
                        for dependency in build["elf_dependencies"]:
                            if not dependency["artifact_path"].startswith(artifact_path + ":") or dependency["resolved_path"] == dependency["artifact_path"]:
                                continue
                            evidence = build.get("dependency_objects", {}).get(dependency["resolved_path"])
                            wheel_artifact, separator, wheel_member = dependency["resolved_path"].partition(":")
                            if evidence is None and separator and wheel_artifact in build.get("wheel_extraction_roots", {}):
                                candidate = Path(build["wheel_extraction_roots"][wheel_artifact]) / wheel_member
                            else:
                                candidate = Path(evidence["path"]) if evidence is not None else Path(dependency["resolved_path"])
                            if not candidate.is_absolute():
                                candidate = Path(install_manifest["root"]) / candidate
                            if candidate.is_file():
                                expected_mappings.add(str(candidate.resolve()))
                    _fail(expected_mappings.issubset(set(mapped)), f"runtime Python dependency closure mismatch for {name}")
                    _check_runtime_mapping_coverage(reviewed_runtime_paths, mapped)
                    wheel_root = Path(check["wheel_root"]).resolve()
                    declared_native = {
                        str((wheel_root / member["path"]).resolve())
                        for member in artifact.get("native_members", [])
                    }
                    actual_native = {str(Path(path).resolve()) for path in mapped if Path(path).is_relative_to(wheel_root)}
                    _fail(actual_native.issubset(declared_native), f"runtime Python loaded an unrecorded wheel native member for {name}")
                    imports = output.get("imports")
                    _fail(isinstance(imports, dict), f"runtime Python import inventory missing for {name}")
                    for imported_name, imported in imports.items():
                        _fail(isinstance(imported_name, str) and isinstance(imported, dict), f"runtime Python import record mismatch for {name}")
                        paths = [imported.get("file"), *imported.get("path", [])]
                        _fail(all(path is None or isinstance(path, str) and Path(path).is_absolute() and Path(path).exists() for path in paths), f"runtime Python imported path mismatch for {name}:{imported_name}")
                        _fail(all(path is None or not Path(path).is_relative_to(deps_root) for path in paths), f"runtime Python dependency-root import for {name}:{imported_name}")
                    _check_runtime_python_import_inventory(acceptance, wheel_root, imports, name, [root for root in validated_wheel_roots if root != wheel_root])
                    continue
                _fail(output.get("loaded") == target and output.get("path") == target, f"runtime plugin output mismatch for {name}")
                mapped = output.get("mapped")
                _fail(isinstance(mapped, list) and all(isinstance(path, str) and path.startswith("/") for path in mapped), f"runtime plugin mappings missing for {name}")
                _fail(str(Path(target).resolve()) in mapped, f"runtime plugin target is not mapped for {name}")
                _fail(not any(token in path.lower() for path in mapped for token in AMD_FORBIDDEN_LIBRARIES), f"runtime plugin loaded an NVIDIA dependency for {name}")
                deps_root = Path(acceptance["deps_root"])
                _fail(not any(Path(path).is_relative_to(deps_root) for path in mapped), f"runtime plugin loaded a dependency-root library for {name}")
                expected_mappings = {str(Path(target).resolve())}
                for build in data["build_records"]:
                    if build["backend"] != "amd" or build["install_digest"] != install_manifest["digest"] or Path(build["root"]) != Path(install_manifest["root"]):
                        continue
                    for dependency in build["elf_dependencies"]:
                        if dependency["artifact_path"] != name:
                            continue
                        evidence = build.get("dependency_objects", {}).get(dependency["resolved_path"])
                        wheel_artifact, separator, wheel_member = dependency["resolved_path"].partition(":")
                        if evidence is None and separator and wheel_artifact in build.get("wheel_extraction_roots", {}):
                            candidate = Path(build["wheel_extraction_roots"][wheel_artifact]) / wheel_member
                        else:
                            candidate = Path(evidence["path"]) if evidence is not None else Path(dependency["resolved_path"])
                        if not candidate.is_absolute():
                            candidate = Path(install_manifest["root"]) / candidate
                        if candidate.is_file():
                            expected_mappings.add(str(candidate.resolve()))
                _fail(expected_mappings.issubset(set(mapped)), f"runtime plugin dependency closure mismatch for {name}")
                _check_runtime_mapping_coverage(reviewed_runtime_paths, mapped)
        _check_allowed_executable(driver, allowed_paths)
        _check_allowed_executable(runtime_execution, allowed_paths)
        writable_targets = {
            mount["target"]
            for mount in acceptance.get("driver_confinement", {}).get("writable_mounts", [])
            if mount["read_only"] is False
        }
        for confined_run in confined_runs:
            _check_container_cleanup(confined_run, acceptance["id"], allowed_paths)
            native_mounts = [
                mount
                for mount in confined_run.get("requested_mounts", [])
                if mount["read_only"] is not False or mount["target"] not in writable_targets
            ]
            _check_oci_runtime_evidence(confined_run, acceptance["id"], allowed_paths, native_mounts)
        execution_mounts = _acceptance_execution_mounts(acceptance)
        for method in production_document["methods"]:
            execution = _check_execution({"execution": method["execution"]}, acceptance["driver_execution"]["execution_id"], acceptance_run_id=acceptance["id"], check_command=False, path_mappings={"/workspace": str(Path(acceptance["repository_root"]).resolve())}, mounts=execution_mounts, mount_copy_relocation=True)
            _check_allowed_executable(execution, allowed_paths)
        for container in data["container_records"]:
            build = container["build_execution"]
            _check_allowed_executable(_check_execution({"execution": build["execution"]}, acceptance["driver_execution"]["execution_id"], acceptance_run_id=acceptance["id"], check_command=False), allowed_paths)
            for nested in build["runtime_executions"].values():
                _check_allowed_executable(_check_execution({"execution": nested}, nested["parent_execution_id"], acceptance_run_id=acceptance["id"], check_command=False), allowed_paths)
        if "driver_image" in acceptance:
            image_build = acceptance["driver_image"]
            _check_driver_image_evidence(image_build, acceptance["driver_execution"]["execution_id"])
            inspection = _json_evidence(image_build["oci_inspection_path"], image_build["oci_inspection_digest"], "driver-image OCI inspection")
            cache = inspection["inspection"].get("loader_cache")
            if cache:
                cache_execution = _check_execution({"execution": cache["execution"]}, cache["execution"]["parent_execution_id"], acceptance_run_id=cache["execution"]["acceptance_run_id"], check_command=False)
                _check_allowed_executable(cache_execution, allowed_paths)
            _check_allowed_executable(_check_execution({"execution": image_build["execution"]}, acceptance["driver_execution"]["execution_id"], acceptance_run_id=acceptance["id"], check_command=False), allowed_paths)
            for nested in image_build["runtime_executions"].values():
                _check_allowed_executable(_check_execution({"execution": nested}, nested["parent_execution_id"], acceptance_run_id=acceptance["id"], check_command=False), allowed_paths)
        for record in data["baseline_runs"]:
            _check_allowed_executable(_check_execution(record, acceptance_run_id="baseline-registry"), allowed_paths)
        host_observation_execution = _check_execution({"execution": acceptance["host_observation"]["execution"]}, acceptance["driver_execution"]["execution_id"], acceptance_run_id=acceptance["id"], check_command=False)
        _check_allowed_executable(host_observation_execution, allowed_paths)
        for platform in data["evaluation_platforms"]:
            for probe in ("info", "smoke", "gpu", "device"):
                execution = platform["physical_evidence"]["info" if probe in {"gpu", "device"} else probe][f"{probe}_execution" if probe in {"gpu", "device"} else "execution"]
                evidence = _check_execution({"execution": execution}, acceptance["driver_execution"]["execution_id"], acceptance_run_id=acceptance["id"], check_command=False)
                _check_allowed_executable(evidence, allowed_paths)
            for purpose in ("workload", "memory"):
                execution = platform[f"{purpose}_profiler"]["version_execution"]
                evidence = _check_execution({"execution": execution}, acceptance["driver_execution"]["execution_id"], acceptance_run_id=acceptance["id"], check_command=False)
                _check_allowed_executable(evidence, allowed_paths)
        for record in verification_records:
            _check_allowed_executable(_check_execution(record, acceptance["driver_execution"]["execution_id"], acceptance_run_id=acceptance["id"], check_command=False), allowed_paths)
        for session in data.get("stress_sessions", {}).values():
            for record in _stress_session_execution_records(session):
                execution = record["execution"]
                _check_allowed_executable(_check_execution(record, execution["parent_execution_id"], acceptance_run_id=execution["acceptance_run_id"], check_command=False), allowed_paths)
        for record in [*data["build_records"], *data["package_records"]]:
            _check_allowed_executable(_check_execution(record, acceptance["driver_execution"]["execution_id"], acceptance_run_id=acceptance["id"], path_mappings={"/workspace": str(Path(acceptance["repository_root"]).resolve())}, mounts=execution_mounts, mount_copy_relocation=True), allowed_paths)
            if "dynamic_scan" in record:
                _check_allowed_executable(_check_execution(record["dynamic_scan"], acceptance["driver_execution"]["execution_id"], acceptance_run_id=acceptance["id"], mounts=execution_mounts, mount_copy_relocation=True), allowed_paths)
            for replacement in record.get("dependency_replacements", []):
                if replacement["disposition"] == "build-only":
                    evidence = replacement["tool_evidence"]
                    execution = _check_execution(
                        {"command": f"{evidence['path']} --version", "execution": evidence["execution"]},
                        acceptance["driver_execution"]["execution_id"],
                        acceptance_run_id=acceptance["id"],
                        mounts=execution_mounts, mount_copy_relocation=True,
                    )
                    _check_allowed_executable(execution, allowed_paths)
        for run in data["baseline_runs"]:
            if "memory_profiler" in run.get("performance", {}):
                binding = run["performance"]["memory_profiler"]
                baseline_acceptance_id = run["execution"]["acceptance_run_id"]
                producer = _check_execution({"execution": binding["producer_execution"]}, run["execution"]["execution_id"], acceptance_run_id=baseline_acceptance_id, check_command=False)
                _check_allowed_executable(producer, allowed_paths)
                capture = _check_execution({"execution": binding["output_capture"]}, producer["invocation"]["execution_id"], acceptance_run_id=baseline_acceptance_id, check_command=False)
                _check_allowed_executable(capture, allowed_paths)
        for component in leaves:
            for run in component["validation_runs"]:
                _check_allowed_executable(_check_execution(run, acceptance["driver_execution"]["execution_id"], all(test["outcome"] != "failed" for test in run["test_results"]), run["acceptance_run_id"], check_command=not _uses_direct_workload_profiler(run)), allowed_paths)
                if "memory_profiler" in run.get("performance", {}):
                    binding = run["performance"]["memory_profiler"]
                    producer = _check_execution({"execution": binding["producer_execution"]}, run["execution"]["execution_id"], acceptance_run_id=run["acceptance_run_id"], check_command=False)
                    _check_allowed_executable(producer, allowed_paths)
                    capture = _check_execution({"execution": binding["output_capture"]}, producer["invocation"]["execution_id"], acceptance_run_id=run["acceptance_run_id"], check_command=False)
                    _check_allowed_executable(capture, allowed_paths)
                if "workload_gpu_activity" in run:
                    activity = run["workload_gpu_activity"]
                    parent_id = run["execution"]["parent_execution_id"] if activity["profiler_execution"]["execution_id"] == run["execution"]["execution_id"] else run["execution"]["execution_id"]
                    profiler_execution = _check_execution({"execution": activity["profiler_execution"]}, parent_id, acceptance_run_id=run["acceptance_run_id"], check_command=False)
                    _check_allowed_executable(profiler_execution, allowed_paths)
                    capture_execution = _check_execution({"execution": activity["profiler_output_capture"]}, profiler_execution["invocation"]["execution_id"], acceptance_run_id=run["acceptance_run_id"], check_command=False)
                    _check_allowed_executable(capture_execution, allowed_paths)
                    if "workload_process_observation_execution" in activity:
                        observation_execution = activity["workload_process_observation_execution"]
                        _check_allowed_executable(_check_execution({"execution": observation_execution}, observation_execution["parent_execution_id"], acceptance_run_id=observation_execution["acceptance_run_id"], check_command=False), allowed_paths)
                if "oci_runtime" in run:
                    _check_container_cleanup(run["oci_runtime"], run["acceptance_run_id"], allowed_paths)
                    _check_oci_runtime_evidence(run["oci_runtime"], run["acceptance_run_id"], allowed_paths, backend=run["backend"])
                for test in run["test_results"]:
                    _check_allowed_executable(_check_execution(test, run["execution"]["execution_id"], test["outcome"] == "passed" and test["evidence_role"] != "negative", run["acceptance_run_id"], check_command=not test.get("endpoint_platform_ids")), allowed_paths)
                    for endpoint_execution in test.get("endpoint_executions", {}).values():
                        evidence = _check_execution({"execution": endpoint_execution}, run["execution"]["execution_id"], acceptance_run_id=run["acceptance_run_id"], check_command=False)
                        _check_allowed_executable(evidence, allowed_paths)
                    for observation in test.get("endpoint_observations", {}).values():
                        for key in ("command_execution", "gpu_execution", "device_execution"):
                            evidence = _check_execution({"execution": observation[key]}, run["execution"]["execution_id"], acceptance_run_id=run["acceptance_run_id"], check_command=False)
                            _check_allowed_executable(evidence, allowed_paths)
        shims = _json_evidence(acceptance["failure_shims_path"], acceptance["failure_shims_digest"], "failure shims")["shims"]
        shim_managers = set()
        for shim in shims:
            _fail(shim["manager"] not in shim_managers, "duplicate failure shim")
            shim_managers.add(shim["manager"])
            _fail(_file_digest(Path(shim["path"])) == shim["digest"], f"failure shim digest mismatch for {shim['manager']}")
            execution = _check_execution({**shim, "command": shim["path"]}, acceptance["driver_execution"]["execution_id"], False, acceptance["id"])
            _check_allowed_executable(execution, allowed_paths)
            _fail(execution["terminal"]["exit_code"] != 0, f"failure shim succeeded for {shim['manager']}")
        _fail({"apt", "pip", "sudo", "git", "wget", "curl", "docker"}.issubset(shim_managers), "incomplete failure-shim coverage")
        empty = _check_probe(acceptance, "empty_root_proof", allowed_paths=allowed_paths)
        _fail(len(empty["roots"]) == 4 and all(not root["before_entries"] for root in empty["roots"]), "acceptance roots were not newly empty")
        for root in empty["roots"]:
            environment = acceptance["backend_environments"][root["backend"]]
            _fail(root["path"] == environment[root["field"]], "acceptance empty-root identity mismatch")
        network = _check_probe(acceptance, "network_probe", False, allowed_paths)
        _fail(network["network_disabled"] and network["attempts"] and all(attempt["denied"] for attempt in network["attempts"]), "network confinement was not exercised")
        for attempt in network["attempts"]:
            if "source_path" in attempt:
                _fail(_file_digest(Path(attempt["source_path"])) == attempt["source_digest"], "network probe event digest mismatch")
        managers = _check_probe(acceptance, "package_manager_probe", False, allowed_paths)
        _fail(managers["all_denied"] and set(managers["managers"]) == shim_managers, "package-manager confinement coverage mismatch")
        for result in managers.get("runs", []):
            _fail(result["denied"] and result["events"], f"package-manager probe was not rejected for {result['manager']}")
            for bound in result["events"]:
                _fail(_file_digest(Path(bound["source_path"])) == bound["source_digest"], f"package-manager event digest mismatch for {result['manager']}")
        if "driver_confinement" in acceptance:
            _check_confinement_denials(acceptance, acceptance["driver_confinement"])
        runtime = _check_probe(acceptance, "runtime_probe", allowed_paths=allowed_paths)
        _fail(runtime["deps_root_visible"] is False and runtime["environment_contains_deps_root"] is False, "runtime dependency root was visible")
        transition = _check_probe(acceptance, "dependency_transition", allowed_paths=allowed_paths)
        _fail(transition["sealed"] and not transition["before_entries"], "dependency root was not sealed from an empty origin")
        _fail(transition["sealed_entries"] == snapshot_tree(Path(acceptance["deps_root"]))["entries"], "dependency transition snapshot mismatch")
        amd_manifest = next(manifest for manifest in data["install_manifests"] if manifest["backend"] == "amd")
        _fail(acceptance["ds_root"] == amd_manifest["root"], "acceptance install root mismatch")
        for record in data["build_records"]:
            if record["backend"] == "amd":
                _fail(record["sysroot"] == acceptance["deps_root"], "acceptance sysroot mismatch")
        _fail(acceptance["package_closure_digest"] == _digest(data["package_records"]), "acceptance package closure mismatch")
        expected_runtime_closure = {
            "elf": [record["elf_dependencies"] for record in data["build_records"] if record["backend"] == "amd"],
            "plugin": acceptance["runtime_plugin_closure"],
            "python": acceptance["runtime_python_closure"],
        }
        _fail(runtime["elf"] == expected_runtime_closure["elf"] and runtime["plugin"] == expected_runtime_closure["plugin"] and runtime["python"] == expected_runtime_closure["python"], "runtime probe closure mismatch")
        _fail(acceptance["runtime_closure_digest"] == _digest(expected_runtime_closure), "acceptance runtime closure mismatch")
        canonical = data["baseline_catalog"]["canonical_acceptance"]
        _fail(canonical["source4_inventory_id"] == f"sample/{SOURCE4_CONFIG_PATH}", "canonical source4 inventory mismatch")
        _fail(canonical["command"] == SOURCE4_COMMAND, "canonical source4 command mismatch")
        source4 = next((record for record in data["baseline_catalog"]["records"] if record["id"] == canonical["source4_inventory_id"]), None)
        _fail(source4 is not None and source4["category"] == "sample" and source4["digest"] == canonical["configuration_bytes_digest"], "canonical source4 content mismatch")
        amd_source4 = next((record for record in data["baseline_catalog"]["records"] if record["id"] == canonical["amd_source4_inventory_id"]), None)
        _fail(amd_source4 is not None and amd_source4["category"] == "sample" and amd_source4["digest"] == canonical["amd_configuration_bytes_digest"], "canonical AMD source4 content mismatch")
        nvidia_asset = acceptance["offline_assets"][canonical["source4_asset_uri"]]
        amd_asset = acceptance["offline_assets"][canonical["amd_asset_uri"]]
        nvidia_config_bytes = _offline_member_bytes(nvidia_asset, SOURCE4_CONFIG_PATH)
        amd_member_path = amd_source4["origin"].rsplit(":", 1)[-1]
        amd_config_bytes = _offline_member_bytes(amd_asset, amd_member_path)
        _fail("sha256:" + hashlib.sha256(nvidia_config_bytes).hexdigest() == canonical["configuration_bytes_digest"], "canonical NVIDIA raw configuration mismatch")
        _fail("sha256:" + hashlib.sha256(amd_config_bytes).hexdigest() == canonical["amd_configuration_bytes_digest"], "canonical AMD raw release configuration mismatch")
        try:
            canonical_pair = canonicalize_pair(
                SOURCE4_CONFIG_PATH,
                _offline_configuration_files(amd_asset, amd_member_path),
                SOURCE4_CONFIG_PATH,
                _offline_configuration_files(nvidia_asset, SOURCE4_CONFIG_PATH),
                data["baseline_catalog"]["configuration_mappings"],
                canonical.get("configuration_include_roots", {}),
            )
        except ValueError as error:
            raise ParityError(f"canonical source4 semantic configuration mismatch: {error}") from error
        _fail(canonical_pair["digest"] == canonical["semantic_configuration_digest"], "canonical source4 semantic digest mismatch")
        for group, keys in canonical["required_stage_contract"].items():
            _fail(all(key in canonical_pair["semantic"].get(group, {}) for key in keys), f"canonical source4 stage {group} is incomplete")
        _check_source4_topology(canonical_pair["semantic"])
        amd_config_artifact = next((artifact for artifact in amd_manifest["artifacts"] if artifact["path"] == canonical["amd_config_artifact_path"]), None)
        _fail(amd_config_artifact is not None and amd_config_artifact["file_type"] == "config" and amd_config_artifact["digest"] == "sha256:" + hashlib.sha256(amd_config_bytes).hexdigest(), "canonical AMD packaged config mismatch")
        _fail(any(item["inventory_id"] == source4["id"] and item["component_id"] == canonical["component_id"] and item["behavior_id"] == canonical["behavior_id"] for item in data["baseline_items"]), "canonical source4 ownership mismatch")
        component = index.get(canonical["component_id"])
        _fail(component is not None and component["node_type"] == "leaf", "invalid canonical acceptance owner")
        behavior = next((item for item in component["behaviors"] if item["id"] == canonical["behavior_id"]), None)
        _fail(behavior is not None and behavior["kind"] == "workflow" and behavior.get("stress_required"), "invalid canonical acceptance behavior")
        policy = _workload_policy(data["baseline_catalog"]["workload_policies"], component["id"], behavior["id"])
        _fail(policy["id"] == canonical["policy_id"], "canonical stress policy mismatch")
        stress_runs = [
            run for run in component["validation_runs"]
            if run["backend"] == "amd" and run["kind"] == "stress"
            and run["workload_digests"].get(behavior["id"]) == canonical["workload_digest"]
            and _passing_test_ids([run], "amd", behavior["id"], "stress")
        ]
        _fail(bool(stress_runs), "missing canonical full-acceptance stress evidence")
        for run in stress_runs:
            _fail(set(run["stress"]["source_progress"]) == set(canonical["source_ids"]), "canonical stress source mismatch")
            _fail(run["configuration_digest"] == canonical["semantic_configuration_digest"], "canonical AMD configuration mismatch")
            _fail(run["configuration_bytes_digest"] == canonical["amd_configuration_bytes_digest"], "canonical AMD raw configuration mismatch")
            _fail(set(run["source_ids"]) == set(canonical["source_ids"]), "canonical AMD run source mismatch")
            _check_source4_stage_evidence(run, canonical)
        amd_source4_runs = [
            run for run in component["validation_runs"]
            if run["backend"] == "amd" and run["kind"] == "end-to-end"
            and run["command"] == canonical["command"]
            and run["workload_digests"].get(behavior["id"]) == canonical["workload_digest"]
            and run["configuration_digest"] == canonical["semantic_configuration_digest"]
            and set(run["source_ids"]) == set(canonical["source_ids"])
            and _passing_test_ids([run], "amd", behavior["id"], "end-to-end")
        ]
        _fail(bool(amd_source4_runs), "missing canonical AMD source4 end-to-end evidence")
        for run in amd_source4_runs:
            _fail(run["configuration_bytes_digest"] == canonical["amd_configuration_bytes_digest"], "canonical AMD source4 raw config mismatch")
            execution = _check_execution(run, acceptance["driver_execution"]["execution_id"], acceptance_run_id=run["acceptance_run_id"], check_command=not _uses_direct_workload_profiler(run))
            expected_cwd = "/" if run.get("oci_runtime") else str(Path(amd_manifest["root"]).resolve())
            _fail(execution["invocation"]["container_working_dir"] == expected_cwd if run.get("oci_runtime") else execution["invocation"]["cwd"] == expected_cwd, "canonical AMD source4 working directory mismatch")
            _check_source4_stage_evidence(run, canonical)
        sanity_runs = [
            run for run in component["validation_runs"]
            if run["backend"] == "nvidia" and run["kind"] == "end-to-end"
            and run["command"] == canonical["command"]
            and canonical["nvidia_sanity_test_id"] in _passing_test_ids([run], "nvidia", behavior["id"], "end-to-end")
        ]
        _fail(bool(sanity_runs), "missing canonical NVIDIA source4 sanity")
        for run in sanity_runs:
            _fail(run["workload_digests"].get(behavior["id"]) == canonical["workload_digest"], "canonical NVIDIA workload mismatch")
            _fail(run["configuration_digest"] == canonical["semantic_configuration_digest"], "canonical NVIDIA configuration mismatch")
            _fail(run["configuration_bytes_digest"] == canonical["configuration_bytes_digest"], "canonical NVIDIA raw configuration mismatch")
            _fail(set(run["source_ids"]) == set(canonical["source_ids"]), "canonical NVIDIA source mismatch")
            execution = _check_execution(run, acceptance["driver_execution"]["execution_id"], acceptance_run_id=run["acceptance_run_id"], check_command=not _uses_direct_workload_profiler(run))
            nvidia_manifest = manifests[run["install_manifest_id"]]
            _fail(execution["invocation"]["cwd"] == str(Path(nvidia_manifest["root"]).resolve()), "canonical NVIDIA source4 working directory mismatch")
            _check_source4_stage_evidence(run, canonical)
        containers = data["container_records"]
        _unique([record["image_id"] for record in containers], "container image IDs")
        expected_images = {record["id"] for record in data["baseline_catalog"]["records"] if record["category"] == "container-image"}
        _fail({record["image_id"] for record in containers} == expected_images, "container inventory coverage mismatch")
        inventory = {record["id"]: record for record in data["baseline_catalog"]["records"]}

        def check_payload_permission(record, entry, uri, revision):
            expected = {"asset_id": f"{record['image_id']}:{entry['path']}", "uri": uri, "revision": revision, "asset_digest": entry["digest"], "license": entry["license"]}
            _permission_document(data, entry["license_evidence"], expected, "license")
            grant = _permission_document(data, entry["redistribution_evidence"], expected, "grant")
            _fail(grant["amd_use"] is True and grant["redistribution"] is True, f"OCI payload permission denied for {expected['asset_id']}")
            _fail(entry["reviewer"] in grant["reviewers"], f"OCI payload reviewer mismatch for {expected['asset_id']}")

        for record in containers:
            run = current_runs.get(record["validation_run_id"])
            _fail(run is not None and run["backend"] == record["backend"], f"container validation mismatch for {record['image_id']}")
            _fail(run["kind"] == "end-to-end" and bool(_passing_test_ids([run], record["backend"])), f"container execution evidence missing for {record['image_id']}")
            _fail(run["acceptance_run_id"] == data["acceptance_run"]["id"], f"container acceptance identity mismatch for {record['image_id']}")
            _fail(run["backend_input_digests"].get(f"container-image:{record['image_id']}") == record["image_digest"], f"container run image mismatch for {record['image_id']}")
            _fail(run["backend_input_digests"].get(f"container-context:{record['image_id']}") == record["context_digest"], f"container context mismatch for {record['image_id']}")
            _fail(run["backend_input_digests"].get(f"container-base:{record['image_id']}") == record["base_image_digest"], f"container base mismatch for {record['image_id']}")
            _fail(record["backend"] == "amd", f"container AMD execution required for {record['image_id']}")
            build = record["build_execution"]
            build_document = _json_evidence(build["record_path"], "sha256:" + hashlib.sha256(Path(build["record_path"]).read_bytes()).hexdigest(), f"container build for {record['image_id']}")
            _fail(build_document["record_digest"] == _digest({key: value for key, value in build_document.items() if key != "record_digest"}), f"container build record digest mismatch for {record['image_id']}")
            _fail(build_document == build, f"container build content mismatch for {record['image_id']}")
            build_execution = _check_execution({"execution": build["execution"]}, acceptance["driver_execution"]["execution_id"], acceptance_run_id=acceptance["id"], check_command=False)
            save_execution = _check_execution({"execution": build["runtime_executions"]["save"]}, build["execution"]["execution_id"], acceptance_run_id=acceptance["id"], check_command=False) if "save" in build["runtime_executions"] else None
            _check_container_build_command(build_execution, build, save_execution)
            _check_container_base_inputs(build, build_execution)
            context_identity, context_entries = _tree_identity(Path(build["context_path"]))
            _fail(context_identity == build["context_digest"] and context_entries == build["context_entries"], f"container build context mismatch for {record['image_id']}")
            _fail(_file_digest(Path(build["definition_path"])) == build["definition_digest"], f"container build definition mismatch for {record['image_id']}")
            _fail(_file_digest(Path(build["oci_archive_path"])) == build["oci_archive_digest"], f"container build archive mismatch for {record['image_id']}")
            _fail(build["oci_layout_path"] == record["oci_layout_path"] and build["image_manifest_digest"] == record["image_digest"] and build["image_config_digest"] == record["config_digest"], f"container build output identity mismatch for {record['image_id']}")
            _fail(build["layer_digests"] == record["layer_digests"] and build["diff_ids"] == record["diff_ids"], f"container build layer identity mismatch for {record['image_id']}")
            definition = inventory.get(record["definition_inventory_id"])
            _fail(definition is not None and definition["category"] == "container-definition" and record["definition_digest"] == definition["digest"], f"container definition identity mismatch for {record['image_id']}")
            definition_path = definition["origin"].removeprefix("container-definition:")
            definition_text = Path(build["definition_path"]).read_text()
            resolved_base_inventory_id, resolved_base_origin = _container_base_selection(
                record, inventory.get(record["base_inventory_id"]), definition_path, definition_text, build.get("build_args", {}), build.get("target"),
            )
            try:
                context_path = Path(record["context_path"])
                _fail(_file_digest(context_path) == record["context_digest"], f"container context digest mismatch for {record['image_id']}")
                context = inspect_archive(context_path)
                declared_context = {entry["path"]: entry for entry in record["context_entries"]}
                actual_context = {entry["path"]: entry for entry in context["entries"]}
                _fail(len(declared_context) == len(record["context_entries"]) and set(declared_context) == set(actual_context), f"container context coverage mismatch for {record['image_id']}")
                for path, declared in declared_context.items():
                    actual = actual_context[path]
                    _fail(declared["type"] == actual["type"], f"container context type mismatch for {record['image_id']}:{path}")
                    if actual["type"] in {"symlink", "hardlink"}:
                        _fail(declared.get("target") == actual["target"], f"container context link mismatch for {record['image_id']}:{path}")
                    else:
                        actual_digest = _digest({"type": "directory", "path": path}) if actual["type"] == "directory" else actual.get("digest")
                        _fail(declared["digest"] == actual_digest, f"container context file mismatch for {record['image_id']}:{path}")
                    _fail(declared["license"] and declared["reviewer"], f"unreviewed container context payload for {record['image_id']}:{path}")
                    check_payload_permission(record, declared, f"{record['context_path']}#{path}", data["evaluation_commit"])
                build_context = {entry["path"]: entry for entry in build["context_entries"]}
                _fail(set(build_context) == set(declared_context), f"container build/archive context coverage mismatch for {record['image_id']}")
                for path, declared in declared_context.items():
                    actual = build_context[path]
                    _fail(declared["type"] == actual["type"], f"container build/archive context type mismatch for {record['image_id']}:{path}")
                    if declared["type"] in {"symlink", "hardlink"}:
                        _fail(declared.get("target") == actual.get("target"), f"container build/archive context target mismatch for {record['image_id']}:{path}")
                    elif declared["type"] == "file":
                        _fail(declared["digest"] == actual.get("digest"), f"container build/archive context digest mismatch for {record['image_id']}:{path}")
                package = packages[record["backend"]]
                expected_payload = {item["path"]: item["digest"] for item in package["payload_entries"]}
                base_payload = {item["path"]: item["digest"] for item in record["base_payload_entries"]}
                for item in record["base_payload_entries"]:
                    check_payload_permission(record, item, f"oci:{resolved_base_inventory_id}:{item['path']}", record["base_image_digest"])
                _fail(not set(expected_payload).intersection(base_payload), f"package/base payload overlap for {record['image_id']}")
                expected_payload.update(base_payload)
                build_inspection = _json_evidence(build["oci_inspection_path"], build["oci_inspection_digest"], "OCI build inspection")
                recorded_image = build_inspection["inspection"]
                if build.get("builder") == "docker":
                    _fail(isinstance(build.get("archive_inspection"), dict), f"missing classic Docker archive inspection for {record['image_id']}")
                    _check_oci_archive_evidence({
                        "execution": {"execution_id": build["execution_id"], "acceptance_run_id": acceptance["id"]},
                        "archive_inspection": build["archive_inspection"],
                        "image_archive": {"path": build["oci_archive_path"], "digest": build["oci_archive_digest"]},
                        "image_manifest_digest": build["image_manifest_digest"],
                        "image_config_digest": build["image_config_digest"],
                        "layer_digests": build["layer_digests"],
                        "diff_ids": build["diff_ids"],
                        "image_reference": build["image_reference"],
                    }, mounts=(run.get("oci_runtime") or {}).get("requested_mounts", []))
                _fail(recorded_image == build.get("archive_inspection", {}).get("inspection", recorded_image), f"container build/archive inspection mismatch for {record['image_id']}")
                recorded_cache = recorded_image.get("loader_cache")
                image = inspect_oci_layout(
                    Path(record["oci_layout_path"]),
                    expected_image_id=recorded_image.get("image_id"),
                    expected_manifest_digest=record["image_digest"],
                    expected_payload=expected_payload,
                    optional_payload={"Dockerfile": build["definition_digest"]},
                    execution_context={"execution": recorded_cache["execution"]} if recorded_cache else None,
                )
                build_inspection = _json_evidence(build["oci_inspection_path"], build["oci_inspection_digest"], "OCI build inspection")
                _fail(build_inspection.get("record_digest") == _digest({key: value for key, value in build_inspection.items() if key != "record_digest"}), "OCI build inspection content digest mismatch")
                recorded_cache = build_inspection["inspection"].get("loader_cache")
                if recorded_cache:
                    _fail(image["loader_cache"]["objects"] == recorded_cache["objects"] and image["loader_cache"]["tool_path"] == recorded_cache["tool_path"] and image["loader_cache"]["tool_digest"] == recorded_cache["tool_digest"], "OCI loader-cache inspection mismatch")
                    image["loader_cache"]["execution"] = recorded_cache["execution"]
                else:
                    _fail(not image.get("loader_cache_present"), "unrecorded OCI loader cache")
                _check_oci_native_closure(image, (run.get("oci_runtime") or {}).get("requested_mounts", []))
            except (OSError, ValueError, KeyError) as error:
                raise ParityError(f"invalid OCI evidence for {record['image_id']}: {error}") from error
            _fail(image["index_digest"] == record["oci_index_digest"], f"container OCI index mismatch for {record['image_id']}")
            _fail(image["config_digest"] == record["config_digest"], f"container OCI config mismatch for {record['image_id']}")
            _fail(image["layer_digests"] == record["layer_digests"] and image["diff_ids"] == record["diff_ids"], f"container OCI layer mismatch for {record['image_id']}")
            _fail(record["package_digest"] == package["package_digest"] == run["package_digest"], f"container package identity mismatch for {record['image_id']}")
            execution = _check_execution(run, data["acceptance_run"]["driver_execution"]["execution_id"], acceptance_run_id=run["acceptance_run_id"])
            invocation = execution["invocation"]
            runtime = run.get("oci_runtime") or {}
            execution_manifest = runtime.get("execution_image_manifest_digest") or image["manifest_digest"]
            execution_config = runtime.get("execution_image_config_digest") or image["config_digest"]
            _fail(invocation["execution_backend"] == "oci" and invocation["image_manifest_digest"] == execution_manifest and invocation["image_config_digest"] == execution_config, f"container execution identity mismatch for {record['image_id']}")
            _fail([*(image["entrypoint"] or []), *(image["cmd"] or [])] == invocation["container_argv"], f"container entrypoint/command mismatch for {record['image_id']}")
            _fail(image["environment"] == invocation["container_environment"], f"container execution environment mismatch for {record['image_id']}")
            _fail(not any(key.startswith("NVIDIA_") for key in invocation["container_environment"]), f"NVIDIA container tooling present for {record['image_id']}")
            runtime = run.get("oci_runtime")
            _fail(runtime is not None and runtime.get("confinement_verified") is True, f"container confinement not verified for {record['image_id']}")
            _check_oci_runtime_evidence(runtime, acceptance["id"], allowed_paths)
            _fail(runtime.get("container_exit_code") == 0, f"container execution failed for {record['image_id']}")
            _fail(runtime.get("cleanup_execution") is not None, f"container cleanup evidence missing for {record['image_id']}")
            if record["backend"] == "amd":
                device_paths = {device.get("source") for device in runtime.get("devices", [])}
                _fail({"/dev/kfd", "/dev/dri"}.issubset(device_paths), f"AMD device exposure missing for {record['image_id']}")
            package_paths = {item["path"] for item in package["payload_entries"]}
            for member in image["native_elf_members"]:
                if member["path"] in package_paths:
                    _fail(member["backend_notes"] == [record["backend"]] and f"ds_gpu_backend_{record['backend']}" in member["exports"], f"container native backend mismatch for {record['image_id']}:{member['path']}")
            if resolved_base_origin.endswith(":scratch"):
                _fail(not base_payload and "base_oci_layout_path" not in record, f"scratch base has physical payload for {record['image_id']}")
            else:
                _fail("base_oci_layout_path" in record, f"resolved base OCI layout missing for {record['image_id']}")
                try:
                    base_image = inspect_oci_layout(
                        Path(record["base_oci_layout_path"]),
                        expected_manifest_digest=record["base_image_digest"],
                        expected_payload=base_payload,
                    )
                except ValueError as error:
                    raise ParityError(f"invalid base OCI evidence for {record['image_id']}: {error}") from error
                _fail(base_image["manifest_digest"] == record["base_image_digest"], f"resolved base manifest mismatch for {record['image_id']}")
                resolved_base_reference = resolved_base_origin.removeprefix(f"base:{definition_path}:")
                _check_container_resolved_base_input(record, build, resolved_base_reference, base_image)
        _verify_detached_ledger(data)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a DeepStream AMD parity ledger")
    parser.add_argument("ledger", type=Path)
    parser.add_argument("--schema", type=Path, default=SCHEMA_PATH)
    parser.add_argument("--full-parity", action="store_true")
    args = parser.parse_args()
    validate_ledger(json.loads(args.ledger.read_text(), parse_constant=_reject_constant), args.full_parity, args.schema)
    print("parity ledger: valid")


if __name__ == "__main__":
    main()
