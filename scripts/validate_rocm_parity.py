#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import ast as python_ast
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
import tarfile
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from email.parser import Parser
from pathlib import Path, PurePosixPath
from typing import Any, Iterator
from urllib.parse import urlsplit

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError
from packaging.requirements import Requirement
from packaging.tags import sys_tags
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version
import packaging

from scripts.rocm_binary_evidence import debian_ar_members, inspect_archive, inspect_elf_bytes, inspect_wheel, snapshot_tree
from scripts.rocm_config import canonicalize_configuration, canonicalize_pair, canonicalizer_digest
from scripts.rocm_execution import validate_execution_record
from scripts.rocm_numerical import compute_metric, normalized_elementwise_error, validate_tensor_datatype
from scripts.rocm_loader import loader_dependencies, resolve_library
from scripts.rocm_oci_evidence import inspect_oci_layout
from scripts.rocm_oci_runtime import _tree_identity
from scripts.rocm_results import validate_class_scopes, validate_coverage, validate_result_manifest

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
AMD_FORBIDDEN_LIBRARIES = (
    "libcuda.so", "libcudart", "libcublas", "libcufft", "libcudnn", "libnpp",
    "libnvinfer", "libnvonnxparser", "libnvparsers", "libnvvpi", "libnvml",
    "libnvidia-", "libglx_nvidia", "libegl_nvidia", "libgles_nvidia", "libnvcuvid",
    "libtorch_cuda", "libcuvid", "libnvjpeg", "libnvencode",
    "libnvdec", "libnvrtc", "libcurand", "libcusparse", "libcusolver", "libcublaslt",
    "libcupti", "libcufile", "libnvjitlink", "libnvJitLink", "libcudadevrt",
    "libcudacxx", "libnvToolsExt", "opt/nvidia", "/nvidia/",
)


class ParityError(ValueError):
    pass


def _reject_constant(value: str) -> None:
    raise ParityError(f"nonstandard numeric constant {value}")


def _fail(condition: bool, message: str) -> None:
    if not condition:
        raise ParityError(message)


def _digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def _hardware_digest(platform: dict[str, Any]) -> str:
    return _digest({key: platform[key] for key in ("architecture", "gpu", "os", "driver", "host", "host_id")})


def _device_digest(platform: dict[str, Any]) -> str:
    return _digest({key: platform[key] for key in ("architecture", "gpu", "os", "driver")})


def _components(nodes: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    for node in nodes:
        yield node
        yield from _components(node["children"])


def _unique(items: list[str], label: str) -> None:
    _fail(len(items) == len(set(items)), f"duplicate {label}")


def _leaves(data: dict[str, Any]) -> list[dict[str, Any]]:
    return [node for node in _components(data["components"]) if node["node_type"] == "leaf"]


def _artifacts(component: dict[str, Any], backend: str) -> list[str]:
    return component["installed_artifacts"][backend]


def _relative_path(path: str, label: str) -> None:
    parsed = PurePosixPath(path)
    _fail(not parsed.is_absolute() and path == parsed.as_posix(), f"noncanonical path for {label}")
    _fail(all(part not in {"", ".", ".."} for part in parsed.parts), f"escaping path for {label}")
    _fail("\\" not in path, f"nonportable path for {label}")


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
        _check_junit(run["evidence_root"], {"junit_path": run["junit_path"], "junit_digest": run["junit_digest"], "test_id": run["run_id"], "expected": run["expected"], "failed": run["failed"], "unverified": run["unverified"], "passed": run["passed"], "outcome": run["outcome"]}, run["run_id"], run["backend"])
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
    except ValueError as error:
        raise ParityError(f"invalid JUnit counts for {test['test_id']}") from error
    _fail(expected > 0 and failed >= 0 and unverified >= 0, f"invalid JUnit counts for {test['test_id']}")
    cases = list(suite.iter("testcase"))
    _fail(len(cases) == expected, f"JUnit testcase count mismatch for {test['test_id']}")
    derived_failed = 0
    derived_unverified = 0
    identities = set()
    for case in cases:
        identity = case.get("id") or f"{case.get('classname', '')}:{case.get('name', '')}"
        _fail(identity and identity not in identities, f"duplicate JUnit testcase for {test['test_id']}")
        identities.add(identity)
        result = (case.get("result") or case.get("status") or "").lower()
        if result in {"xfail", "xpass", "expected-failure", "unexpected-pass"} or case.find("skipped") is not None:
            derived_unverified += 1
        elif case.find("failure") is not None or case.find("error") is not None:
            derived_failed += 1
    _fail((derived_failed, derived_unverified) == (failed, unverified), f"JUnit count mismatch for {test['test_id']}: nested outcomes")
    outcome = "failed" if failed else "unverified" if unverified else "passed"
    _fail(outcome == test["outcome"], f"JUnit outcome mismatch for {test['test_id']}")
    _fail(expected - failed - unverified == test["passed"], f"JUnit passed count mismatch for {test['test_id']}")


def _check_execution(record: dict[str, Any], parent_execution_id: str | None = None, require_success: bool = True, acceptance_run_id: str | None = None, check_command: bool = True, path_mappings: dict[str, str] | None = None) -> dict[str, Any]:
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
        )
    except (KeyError, OSError, ValueError) as error:
        raise ParityError(f"invalid execution evidence for {execution.get('execution_id', 'unknown')}: {error}") from error
    if check_command:
        expected_command = evidence["invocation"]["container_command"] if evidence["invocation"]["execution_backend"] == "oci" else evidence["invocation"]["command"]
        _fail(expected_command == record["command"], "execution command mismatch")
    return evidence


def _check_allowed_executable(execution: dict[str, Any], allowed_paths: set[str]) -> None:
    invocation = execution["invocation"]
    candidate = Path(invocation["executable_path"])
    _fail(candidate.is_absolute() and candidate.is_file() and os.access(candidate, os.X_OK), f"captured executable is not a regular executable: {candidate}")
    _fail(str(candidate) in allowed_paths, f"executable is not allowlisted: {candidate}")
    _fail(_file_digest(candidate) == invocation["executable_digest"], f"executable identity mismatch: {candidate}")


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
    _fail(absent_evidence["terminal"]["exit_code"] != 0, f"container remains after cleanup for {container_id}")
    _fail(absent_evidence["invocation"]["argv"][1:] == ["container", "inspect", container_id], f"post-cleanup inspect argv mismatch for {container_id}")
    _check_allowed_executable(execution, allowed_paths)
    _check_allowed_executable(absent_evidence, allowed_paths)


def _oci_nested_executions(runtime: dict[str, Any]) -> list[dict[str, Any]]:
    records = [*runtime.get("runtime_executions", {}).values()]
    for key in ("image_load_execution", "native_oci_load_execution", "image_inspect_execution", "container_inspect_execution", "absence_execution"):
        record = runtime.get(key)
        if isinstance(record, dict):
            records.append(record)
    return records


def _check_oci_runtime_evidence(runtime: dict[str, Any], acceptance_run_id: str, allowed_paths: set[str]) -> None:
    record = _json_evidence(runtime["record_path"], _file_digest(Path(runtime["record_path"])), "OCI runtime record")
    _fail(record.get("record_digest") == _digest({key: value for key, value in record.items() if key != "record_digest"}), "OCI runtime record digest mismatch")
    changed = sorted(key for key in set(record) | set(runtime) if record.get(key) != runtime.get(key))
    _fail(record == runtime, f"OCI runtime record content mismatch: {changed}")
    inspection_path = Path(runtime["container_inspection_path"])
    inspection_record = _json_evidence(inspection_path, runtime["container_inspection_digest"], "OCI daemon inspection")
    _fail(inspection_record.get("record_digest") == _digest({key: value for key, value in inspection_record.items() if key != "record_digest"}), "OCI inspection record digest mismatch")
    _fail(inspection_record.get("execution_id") == runtime["execution"]["execution_id"] and inspection_record.get("acceptance_run_id") == acceptance_run_id, "OCI inspection execution identity mismatch")
    _fail(inspection_record.get("container_id") == runtime.get("container_id"), "OCI inspection container identity mismatch")
    inspection = inspection_record["inspection"]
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
    _fail(inspect_evidence["invocation"]["argv"][1:] == ["container", "inspect", container_id], "OCI inspect argv mismatch")
    host = inspection.get("HostConfig") or {}
    _fail(host.get("NetworkMode") == "none" and host.get("ReadonlyRootfs") is True, "OCI network/rootfs confinement mismatch")
    _fail(host.get("Privileged") is False and not host.get("CapAdd"), "OCI unexpected privilege/capability")
    _fail("ALL" in (host.get("CapDrop") or []), "OCI capability confinement mismatch")
    _fail("no-new-privileges" in (host.get("SecurityOpt") or []), "OCI privilege confinement mismatch")
    _fail(runtime.get("actual_mounts") == (inspection.get("Mounts") or []), "OCI mount evidence mismatch")
    requested_mounts = {mount["target"]: mount for mount in runtime.get("requested_mounts", [])}
    for mount in inspection.get("Mounts") or []:
        requested = requested_mounts.get(mount.get("Destination"))
        _fail(requested is not None and requested["source"] == mount.get("Source") and requested["read_only"] != mount.get("RW"), "OCI inspected mount mismatch")
    _fail(len(requested_mounts) == len(inspection.get("Mounts") or []), "OCI unexpected mount entries")
    actual_devices = host.get("Devices") or []
    _fail(runtime.get("actual_devices") == actual_devices, "OCI device evidence mismatch")
    requested_devices = {device["source"]: device["target"] for device in runtime.get("devices", [])}
    inspected_devices = {device.get("PathOnHost"): device.get("PathInContainer") for device in actual_devices if isinstance(device, dict)}
    _fail(inspected_devices == requested_devices, "OCI device target mismatch")
    _fail({"/dev/kfd", "/dev/dri"}.issubset(set(inspected_devices)), "inspected AMD device exposure missing")
    inspected_config = inspection.get("Config") or {}
    actual_environment = {}
    for item in inspected_config.get("Env") or []:
        key, value = item.split("=", 1)
        actual_environment[key] = value
    _fail(actual_environment == runtime.get("container_environment"), "OCI environment mismatch")
    _fail(not any(key in actual_environment for key in ("LD_PRELOAD", "LD_AUDIT")), "OCI inherited loader hook")
    _fail((inspected_config.get("WorkingDir") or "/") == runtime.get("container_working_dir") and (inspected_config.get("User") or "") == runtime.get("container_user"), "OCI working directory/user mismatch")
    inspected_command = [inspection.get("Path"), *(inspection.get("Args") or [])]
    _fail(inspected_command == runtime.get("container_argv"), "OCI command mismatch")
    for nested in _oci_nested_executions(runtime):
        execution = _check_execution(
            {"execution": nested},
            nested["parent_execution_id"],
            require_success=nested.get("execution_id") != runtime.get("absence_execution", {}).get("execution_id"),
            acceptance_run_id=acceptance_run_id,
            check_command=False,
        )
        _check_allowed_executable(execution, allowed_paths)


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
        execution = _check_execution(test, run["execution"]["execution_id"], test["outcome"] == "passed" and test["evidence_role"] != "negative", run["acceptance_run_id"])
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
        return {(record["metric"], record["scope"]) for record in catalog_record.get("specialized_oracles", [])}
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


def _check_performance(component: dict[str, Any], behavior: dict[str, Any], run: dict[str, Any], baseline_runs: dict[str, Any], policies: list[dict[str, Any]], performance_samples: dict[str, Any], memory_evidence: dict[str, Any]) -> None:
    behavior_id = behavior["id"]
    perf = run["performance"]
    profiler = _resolve_raw_document(memory_evidence, perf["profiler_digest"], run["evidence_root"], behavior_id)
    _fail(perf["profiler_protocol_digest"] == _digest({key: profiler[key] for key in ("tool", "version", "protocol")}), f"profiler protocol mismatch for {behavior_id}")
    profiler_consumers = _profiler_consumers(profiler, behavior_id)
    policy = _workload_policy(policies, component["id"], behavior_id)["performance"]
    execution = _check_execution(run, run["execution"]["parent_execution_id"], acceptance_run_id=run["acceptance_run_id"], check_command=False)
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


def _check_rdma_evidence(run: dict[str, Any], test: dict[str, Any], registry: dict[str, Any]) -> None:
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
    expected_execution_ids = {}
    for endpoint in endpoints:
        endpoint_execution = _check_execution(
            {"execution": executions[endpoint]},
            run["execution"]["execution_id"],
            acceptance_run_id=run["acceptance_run_id"],
            check_command=False,
        )
        expected_execution_ids[endpoint] = executions[endpoint]["execution_id"]
        _fail(_file_digest(Path(endpoint_execution["invocation"]["stdout_path"])) == run["result_digests"][test_id], f"RDMA endpoint result mismatch for {test_id}:{endpoint}")
    _fail(evidence.get("endpoint_execution_ids") == expected_execution_ids, f"RDMA endpoint execution identity mismatch for {test_id}")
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


def _check_behavior(component: dict[str, Any], behavior: dict[str, Any], assets: dict[str, Any], baseline_backends: dict[str, set[str]], baseline_runs: dict[str, Any], current_runs: dict[str, Any], catalog_record: dict[str, Any], policies: list[dict[str, Any]], numerical_samples: dict[str, Any], distribution_evidence: dict[str, Any], performance_samples: dict[str, Any], memory_evidence: dict[str, Any], stress_evidence: dict[str, Any], rdma_evidence: dict[str, Any], inventory_records: list[dict[str, Any]]) -> None:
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
                _check_rdma_evidence(run, test, rdma_evidence)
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
            _check_performance(component, behavior, run, baseline_runs, policies, performance_samples, memory_evidence)
        elif run["kind"] == "stress":
            _check_stress(component, behavior, run, policies, stress_evidence)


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
    _fail(re.fullmatch(rf"[0-9]+(?:\.[0-9]+)*\+{backend}(?:\.[0-9]+)?", version) is not None, f"wheel backend local-version mismatch for {artifact['path']}")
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
    for group_id, group in groups.items():
        payload = {}
        links = {}
        dependencies = set()
        for output in group:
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
        if group_id != "tarball":
            _fail(dependencies == set(record["debian_dependencies"]), f"package group dependency mismatch for {backend}:{group_id}")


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
    _fail(len(set(document.get("reviewers", []))) >= 2, f"{document_type} reviewers missing for {expected['asset_id']}")
    if document_type == "license":
        _fail(isinstance(document.get("license_text"), str) and bool(document["license_text"].strip()), f"substantive license text missing for {expected['asset_id']}")
    if document_type == "grant":
        for field in ("issuer", "recipient", "redistribution_terms"):
            _fail(isinstance(document.get(field), str) and bool(document[field].strip()), f"grant {field} missing for {expected['asset_id']}")
        _fail(document.get("scope") == expected, f"grant scope mismatch for {expected['asset_id']}")
        _fail(isinstance(document.get("permitted_uses"), list) and all(isinstance(value, str) and value for value in document["permitted_uses"]), f"grant permitted uses missing for {expected['asset_id']}")
        _fail(isinstance(document.get("conditions"), list) and all(isinstance(value, str) and value for value in document["conditions"]), f"grant conditions missing for {expected['asset_id']}")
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
        _fail(any(line.startswith("fpr:") and line.split(":")[9] == key_id for line in key_info.stdout.splitlines()), f"grant key fingerprint mismatch for {expected['asset_id']}")
        _fail(any(line.startswith("uid:") and document["issuer"] in line for line in key_info.stdout.splitlines()), f"grant issuer/key identity mismatch for {expected['asset_id']}")
        expected_argv = ["gpg", "--batch", "--homedir", str(body_path.parent / "gnupg"), "--no-default-keyring", "--keyring", str(key_path), "--verify", str(signature_path), str(body_path)]
        verification = _check_execution(
            {"command": shlex.join(expected_argv), "execution": authentication.get("verification_execution", {})},
            data["acceptance_run"]["driver_execution"]["execution_id"],
            acceptance_run_id=data["acceptance_run"]["id"],
        )
        _fail(verification["invocation"]["argv"] == expected_argv, f"grant verification argv mismatch for {expected['asset_id']}")
    return document


def _check_asset_documents(data: dict[str, Any], assets: dict[str, Any], full_parity: bool) -> None:
    for asset in assets.values():
        expected = {"asset_id": asset["id"], "uri": asset["uri"], "revision": asset["revision"], "asset_digest": asset["digest"]}
        license_document = _permission_document(data, asset["license_evidence"], expected, "license")
        _fail(license_document.get("license") == asset["license"], f"license text identity mismatch for {asset['id']}")
        grant = _permission_document(data, asset["amd_use"]["grant_evidence"], expected, "grant")
        redistribution = _permission_document(data, asset["redistribution"]["grant_evidence"], expected, "grant")
        _fail(grant["amd_use"] == asset["amd_use"]["allowed"] and redistribution["redistribution"] == asset["redistribution"]["allowed"], f"grant permission mismatch for {asset['id']}")
        _fail(asset["amd_use"]["reviewer"] in grant["reviewers"] and asset["redistribution"]["reviewer"] in redistribution["reviewers"], f"grant reviewer mismatch for {asset['id']}")
    if not full_parity:
        return
    for url, asset in data["acceptance_run"]["offline_assets"].items():
        expected = {"asset_id": url, "uri": url, "revision": asset["revision"], "asset_digest": asset["digest"]}
        _permission_document(data, asset["license_evidence"], expected, "license")
        amd_grant = _permission_document(data, asset["amd_use_grant"], expected, "grant")
        redistribution_grant = _permission_document(data, asset["redistribution_grant"], expected, "grant")
        if url == data["baseline_catalog"]["canonical_acceptance"]["amd_asset_uri"]:
            _fail(amd_grant["amd_use"] and redistribution_grant["redistribution"], "canonical AMD asset permission missing")


def _check_toolchain(manifest: dict[str, Any], environment: dict[str, Any]) -> None:
    toolchain = manifest["toolchain"]
    runtime_root = Path(toolchain["runtime_root"]).resolve()
    _fail(runtime_root.is_dir(), f"missing physical toolchain root for {manifest['backend']}")
    expected_root = environment["rocm_path"] if manifest["backend"] == "amd" else environment["cuda_path"]
    _fail(runtime_root == Path(expected_root).resolve(), f"toolchain runtime root mismatch for {manifest['backend']}")
    compiler = Path(toolchain["compiler_path"]).resolve()
    _fail(compiler.is_relative_to(runtime_root) and _file_digest(compiler) == toolchain["compiler_digest"], f"toolchain compiler identity mismatch for {manifest['backend']}")
    _fail(os.access(compiler, os.X_OK), f"toolchain compiler is not executable for {manifest['backend']}")
    version_execution = _check_execution(
        {"execution": toolchain["version_execution"]},
        toolchain["version_execution"]["parent_execution_id"],
        acceptance_run_id=toolchain["version_execution"]["acceptance_run_id"],
        check_command=False,
    )
    version_output = Path(version_execution["invocation"]["stdout_path"]).read_text()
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
            if artifact["file_type"] == "elf":
                _fail(artifact.get("backend_note") == manifest["backend"], f"artifact backend note mismatch for {artifact['path']}")
                _fail(artifact.get("backend_symbol") == f"ds_gpu_backend_{manifest['backend']}", f"artifact backend symbol mismatch for {artifact['path']}")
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
            _check_toolchain(manifests[backend], environment)
    _fail(acceptance["ds_root"] == environments["amd"]["ds_root"] and acceptance["deps_root"] == environments["amd"]["deps_root"], "AMD acceptance environment mismatch")
    for record in data["build_records"]:
        environment = environments[record["backend"]]
        _fail(record["root"] == environment["ds_root"] and record["sysroot"] == environment["deps_root"], f"build environment mismatch for {record['backend']}")
        _fail(record["source_commit"] == data["evaluation_commit"] and record["acceptance_run_id"] == acceptance["id"], "stale/unbound build record")
        _check_execution(record, data["acceptance_run"]["driver_execution"]["execution_id"], acceptance_run_id=data["acceptance_run"]["id"], path_mappings={"/workspace": str(Path(data["acceptance_run"]["repository_root"]).resolve())})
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
            _relative_path(dependency["artifact_path"], "ELF owner")
            _relative_path(dependency["resolved_path"], "ELF dependency")
            _fail(_elf_owner_allowed(dependency["artifact_path"], record, manifest_artifacts), "ELF dependency owner mismatch")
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
                owner = manifest_artifacts[(record["backend"], dependency["artifact_path"])]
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
                dependency_object = record["dependency_objects"].get(dependency["resolved_path"])
                _fail(dependency_object is not None and _file_digest(Path(dependency_object["path"])) == replacement["digest"], f"external dependency object mismatch for {replacement['to']}")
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
        _check_execution(record, data["acceptance_run"]["driver_execution"]["execution_id"], acceptance_run_id=data["acceptance_run"]["id"], path_mappings={"/workspace": str(Path(data["acceptance_run"]["repository_root"]).resolve())})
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
        for item in record["package_metadata"]:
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
            scanned = {dependency["artifact_path"] for dependency in record["elf_dependencies"] if dependency["relationship"] in {"direct", "dynamic", "interpreter", "audit", "filter"}}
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
                _relative_path(resolved, "dependency object")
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
            for owner in free:
                inspection = physical_by_owner.get((backend, owner))
                if inspection is not None:
                    _fail(record["dependency_free_evidence"].get(owner) == _digest(inspection), f"dependency-free scan digest mismatch for {backend}:{owner}")

            def resolve(owner, needed):
                if (backend, owner) in physical_by_owner:
                    inspection = physical_by_owner[(backend, owner)]
                    consumer = Path(record["root"]) / owner.split(":", 1)[-1]
                else:
                    inspection = objects[owner]
                    consumer = object_files[owner][0]
                try:
                    return resolve_library(
                        needed,
                        consumer=consumer,
                        inspection=inspection,
                        objects=object_files,
                        library_path=record.get("ld_library_path", []),
                        cache_entries=record.get("loader_cache", []),
                        working_directory=Path(record["root"]),
                    )
                except ValueError as error:
                    raise ParityError(f"loader resolution failed for {backend}:{owner}:{needed}: {error}") from error

            loader_edges = [dependency for dependency in record["elf_dependencies"] if dependency["relationship"] in {"interpreter", "audit", "filter"}]
            direct_edges = [dependency for dependency in record["elf_dependencies"] if dependency["relationship"] == "direct"]
            for dependency in direct_edges:
                _fail("via" not in dependency, f"direct dependency has an intermediate owner for {backend}:{dependency['needed']}")
                resolved = resolve(dependency["artifact_path"], dependency["needed"])
                _fail(dependency["resolved_path"] == resolved, f"direct dependency resolution mismatch for {backend}:{dependency['needed']}")
            dynamic_edges = [dependency for dependency in record["elf_dependencies"] if dependency["relationship"] == "dynamic"]
            for dependency in dynamic_edges:
                resolved = resolve(dependency["artifact_path"], dependency["needed"])
                _fail(dependency["resolved_path"] == resolved, f"dynamic dependency resolution mismatch for {backend}:{dependency['needed']}")
            if dynamic_edges:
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
            _fail(reachable == set(objects), f"unreachable or undeclared dependency object for {backend}")
            actual_edges = {
                (dependency["artifact_path"], dependency.get("via", dependency["artifact_path"]), dependency["relationship"], dependency["needed"], dependency["resolved_path"])
                for dependency in record["elf_dependencies"] if dependency["relationship"] != "dynamic"
            }
            for via in objects:
                via_edges = [dependency for dependency in record["elf_dependencies"] if dependency.get("via") == via and dependency["relationship"] == "transitive"]
                _fail(bool(via_edges) or not objects[via]["needed"], f"missing transitive dependency edges for {backend}:{via}")
                _fail({dependency["needed"] for dependency in via_edges} == set(objects[via]["needed"]), f"transitive DT_NEEDED mismatch for {backend}:{via}")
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
    result = subprocess.run(["git", "-C", str(repository), *args], check=False, capture_output=True)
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


def _source_tree_digest(entries: list[dict[str, Any]]) -> str:
    payload = b"".join(entry["raw"] for entry in entries if entry["path"] not in GENERATED_LEDGER_PATHS)
    return "sha256:" + hashlib.sha256(payload).hexdigest()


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
    return consumed_gitlinks


def _inventory_generator_digest() -> str:
    digest = hashlib.sha256()
    for path in (Path(__file__), Path(__file__).with_name("rocm_binary_evidence.py")):
        digest.update(path.read_bytes())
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
    if result.returncode != 0 or preprocessor.returncode != 0:
        raise ParityError(f"Clang AST extraction failed for {path}: {result.stderr.decode(errors='replace')} {preprocessor.stderr.decode(errors='replace')}")
    try:
        tree = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise ParityError(f"invalid Clang AST for {path}") from error
    declarations = []
    for match in re.finditer(rb"(?m)^#define\s+([A-Za-z_]\w*)([^\n]*)", preprocessor.stdout):
        name = match.group(1).decode()
        declaration = match.group(0).decode()
        offset = content.find(declaration.encode())
        if offset < 0:
            continue
        declarations.append({
            "name": name,
            "qualified_name": name,
            "kind": "MacroDefinition",
            "offset": max(0, offset),
            "declaration": declaration,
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
    with tempfile.TemporaryDirectory(prefix="rocm-inventory-loads-") as temporary:
        source = Path(temporary) / posixpath.basename(path)
        source.write_bytes(content)
        result = subprocess.run(
            [clang_path, "-x", "c++", "-std=c++17", "-fsyntax-only", "-Wno-everything", *clang_arguments, "-Xclang", "-ast-dump=json", str(source)],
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


def _python_dynamic_inventory(path: str, text: str) -> tuple[list[tuple[int, str]], list[dict[str, Any]]]:
    try:
        tree = python_ast.parse(text, filename=path)
    except SyntaxError as error:
        raise ParityError(f"invalid Python source for {path}: {error}") from error
    constants = {}
    for node in python_ast.walk(tree):
        if isinstance(node, python_ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], python_ast.Name):
            _, expression = _python_expression(node.value, constants)
            try:
                constants[node.targets[0].id] = python_ast.literal_eval(node.value)
            except (ValueError, TypeError, SyntaxError):
                constants[node.targets[0].id] = expression
    loads = []
    downloads = []
    for node in python_ast.walk(tree):
        if not isinstance(node, python_ast.Call) or not node.args:
            continue
        name = python_ast.unparse(node.func)
        if name.endswith("CDLL"):
            loads.append((node.col_offset, python_ast.unparse(node.args[0])))
        if name.startswith(("requests.", "httpx.", "urllib.")) or name.rsplit(".", 1)[-1] in {"urlretrieve", "urlopen"}:
            value, expression = _python_expression(node.args[0], constants)
            downloads.append({"url": value, "expression": expression, "offset": node.col_offset})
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
    _fail(_file_digest(archive_path) == asset["digest"], f"offline release digest mismatch for {url}")
    archive_format = asset.get("kind", "archive")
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
            content = _archive_member_bytes(archive_path, inspection["format"], member_path) if read_content and entry["type"] == "file" else None
            exports, needed = [], []
            if content is not None and content.startswith(b"\x7fELF"):
                elf = inspect_elf_bytes(content, f"{url}:{member_path}")
                exports, needed = elf["exported_symbols"], elf["needed"]
            _fail(declaration["exports"] == exports and declaration["dynamic"] == needed, f"release ELF metadata mismatch for {url}:{member_path}")
            record_id = f"{id_prefix}/{member_path}"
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


def _dependency_mirror_digest(lock: dict[str, Any], lock_key: str) -> str:
    mirror_path = Path(lock["mirror_path"])
    _fail(lock.get("mirror_type") == "bare-git", f"dependency mirror must be bare Git for {lock_key}")
    _fail(mirror_path.is_dir(), f"dependency mirror is not bare Git for {lock_key}")
    mirror_digest = _file_digest(mirror_path) if mirror_path.is_file() else _digest(snapshot_tree(mirror_path)["entries"])
    _fail(mirror_digest == lock["mirror_digest"], f"dependency mirror digest mismatch for {lock_key}")
    _fail(_git(mirror_path, "rev-parse", "--is-bare-repository").decode().strip() == "true", f"dependency mirror is not bare Git for {lock_key}")
    revision = lock["revision"]
    _fail(_git(mirror_path, "rev-parse", f"{revision}^{{commit}}").decode().strip() == revision, f"dependency commit mismatch for {lock_key}")
    _fail(_git(mirror_path, "rev-parse", f"{revision}^{{tree}}").decode().strip() == lock["tree_id"], f"dependency tree mismatch for {lock_key}")
    checkout_digest = _source_tree_digest(_repository_entries(mirror_path, revision))
    _fail(checkout_digest == lock["checkout_digest"], f"dependency checkout identity mismatch for {lock_key}")
    license_bytes = _git(mirror_path, "show", f"{revision}:{lock['license_member']}")
    _fail("sha256:" + hashlib.sha256(license_bytes).hexdigest() == lock["license_evidence"], f"dependency licensed-member mismatch for {lock_key}")
    _fail(_file_digest(Path(lock["license_path"])) == lock["license_evidence"], f"dependency license mismatch for {lock_key}")
    return mirror_digest


def _docker_stages(text: str) -> list[dict[str, Any]]:
    arguments = dict(re.findall(r"(?m)^\s*ARG\s+([A-Za-z_]\w*)=([^\s#]+)", text))
    stages = []
    aliases = {}
    for match in re.finditer(r"(?m)^\s*FROM\s+(.+)$", text):
        tokens = match.group(1).split()
        while tokens and tokens[0].startswith("--"):
            flag = tokens.pop(0)
            _fail(flag.startswith("--platform=") or flag == "--platform", f"unsupported FROM flag in {match.group(0)!r}")
            if flag == "--platform":
                _fail(bool(tokens), f"missing FROM platform value in {match.group(0)!r}")
                tokens.pop(0)
        if not tokens:
            continue
        image = re.sub(r"\$\{([A-Za-z_]\w*)(?::-([^}]+))?\}", lambda found: arguments.get(found.group(1), found.group(2) or found.group(0)), tokens[0])
        alias = tokens[2] if len(tokens) >= 3 and tokens[1].upper() == "AS" else None
        stage = {"offset": match.start(), "image": image, "alias": alias, "base": aliases.get(image)}
        stages.append(stage)
        if alias:
            aliases[alias] = stage
    return stages


def _final_docker_base(path: str, text: str) -> dict[str, Any]:
    stages = _docker_stages(text)
    _fail(bool(stages), f"container definition has no FROM stage: {path}")
    base = stages[-1]
    while base["base"] is not None:
        base = base["base"]
    return {"id": f"container-base/{path}/{base['offset']}", "origin": f"base:{path}:{base['image']}", "image": base["image"]}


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
) -> list[dict[str, Any]]:
    clang_path = (frontend or {}).get("path") or shutil.which("clang")
    _fail(clang_path is not None and Path(clang_path).is_file(), "pinned Clang inventory frontend is unavailable")
    clang_arguments = (frontend or {}).get("arguments", [])
    records: list[dict[str, Any]] = []
    visited: set[tuple[str, str]] = set()
    emitted_release_urls: set[str] = set()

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
            if content.startswith(b"version https://git-lfs.github.com/spec/v1"):
                oid = next((line.decode().removeprefix("oid sha256:") for line in content.splitlines() if line.startswith(b"oid sha256:")), None)
                materialized_path = root / relative_path
                _fail(oid is not None and materialized_path.is_file(), f"missing LFS object for {path}")
                materialized = materialized_path.read_bytes()
                digest = "sha256:" + hashlib.sha256(materialized).hexdigest()
                _fail(digest == f"sha256:{oid}", f"LFS object digest mismatch for {path}")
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
                load_sites, python_downloads = _python_dynamic_inventory(path, text)
            else:
                load_sites = []
            for offset, expression in load_sites:
                resolved = definitions.get(expression, expression)
                literal = resolved[1:-1] if resolved.startswith(("\"", "'")) else None
                load_identity = literal or expression
                id_identity = re.sub(r"[^A-Za-z0-9._/-]+", "-", load_identity)
                origin = f"dynamic:{path}:{load_identity}" if literal else f"dynamic-expression:{path}:{expression}"
                records.append({"id": f"dynamic/{path}/{offset}/{id_identity}", "category": "dynamic", "origin": origin, "digest": _digest({"path": path, "library": literal, "expression": expression, "offset": offset})})
            variables = {}
            for match in re.finditer(r"(?m)^\s*(?:set\s*\(\s*|export\s+)?([A-Za-z_]\w*)[\s:=]+[\"']?([^\s\"')]+)", text):
                variables[match.group(1)] = match.group(2)

            def expand_url(value: str) -> str:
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
                repository_url = expand_url(repository_match.group(1).strip("'\""))
                tag = expand_url(tag_match.group(1).strip("'\""))
                _fail(re.fullmatch(r"[0-9a-f]{40}", tag) is not None, f"mutable FetchContent revision for {path}:{name}:{tag}")
                lock_key = f"{path}:{name}"
                lock = (dependency_locks or {}).get(lock_key)
                _fail(lock is not None, f"missing dependency lock for {lock_key}")
                _fail(lock["repository"] == repository_url and lock["revision"] == tag, f"dependency lock identity mismatch for {lock_key}")
                mirror_digest = _dependency_mirror_digest(lock, lock_key)
                records.append({"id": f"dependency/{path}/{name}", "category": "dependency", "origin": f"fetch:{path}:{name}", "digest": _digest({"repository": repository_url, "revision": tag, "mirror": mirror_digest, "license": lock["license_evidence"]})})
            for clone_index, clone in enumerate(re.finditer(r"\bgit\s+clone\s+([^\n]+)", text)):
                repository_match = re.search(r"https?://[^\s\"'<>`]+", clone.group(1))
                _fail(repository_match is not None, f"unresolved git clone repository for {path}:{clone_index}")
                repository_url = repository_match.group(0).rstrip(".,;')\"")
                lock_key = f"{path}:git-clone-{clone_index}"
                lock = (dependency_locks or {}).get(lock_key)
                _fail(lock is not None, f"missing dependency lock for {lock_key}")
                _fail(lock["repository"] == repository_url and re.fullmatch(r"[0-9a-f]{40}", lock["revision"]) is not None, f"mutable or mismatched git clone lock for {lock_key}")
                mirror_digest = _dependency_mirror_digest(lock, lock_key)
                records.append({"id": f"dependency/{path}/git-clone-{clone_index}", "category": "dependency", "origin": f"git-clone:{path}:{repository_url}", "digest": _digest({"repository": repository_url, "revision": lock["revision"], "mirror": mirror_digest, "license": lock["license_evidence"]})})
            raw_urls = [url.rstrip(".,;") for url in re.findall(r"https?://[^\s\"'<>`]+", text)]
            urls = []
            for raw_url in raw_urls:
                while raw_url.endswith(")") and raw_url.count(")") > raw_url.count("("):
                    raw_url = raw_url[:-1]
                urls.append(raw_url)
            for index, source_url in enumerate(urls):
                url = expand_url(source_url)
                if re.search(r"\$\{?[A-Za-z_]", url):
                    url = (resolved_urls or {}).get(f"{path}:{source_url}", url)
                _fail(not re.search(r"\$\{?[A-Za-z_]", url), f"unresolved computed URL for {path}:{source_url}")
                records.append({"id": f"url/{path}/{index}", "category": "url", "origin": f"url:{path}:{url}", "digest": _digest(url)})
                line = text[text.rfind("\n", 0, text.find(source_url)) + 1:text.find("\n", text.find(source_url)) if text.find("\n", text.find(source_url)) >= 0 else len(text)]
                downloaded = bool(re.search(r"\b(?:wget|curl|git\s+clone|docker\s+pull|download|FetchContent|pip\s+install)\b", line))
                archive_url = urlsplit(url).path.endswith((".deb", ".tbz2", ".whl", ".tar.gz", ".zip", ".tar", ".tar.xz", ".tar.bz2"))
                if downloaded:
                    _fail(not re.search(r"/(?:raw|blob)/(?:main|master)(?:/|$)|(?:[?&](?:ref|branch)=)(?:main|master)(?:&|$)", url), f"mutable downloaded content for {url}")
                if archive_url or (downloaded and "git clone" not in line):
                    records.append({"id": f"release/{path}/{index}", "category": "release", "origin": f"release:{path}:{url}", "digest": _digest(url)})
                    asset = (offline_assets or {}).get(url)
                    _fail(asset is not None, f"missing offline {'release' if archive_url else 'input'} asset for {url}")
                    if url not in emitted_release_urls:
                        emit_release(url, asset)
                        emitted_release_urls.add(url)
            for download in python_downloads:
                expression = download["expression"]
                url = download["url"] or (resolved_urls or {}).get(f"{path}:{expression}")
                _fail(bool(url), f"unresolved Python download URL for {path}:{expression}")
                _fail(urlsplit(url).scheme in {"http", "https"}, f"unsupported Python download URL for {path}:{url}")
                records.append({"id": f"url/{path}/python-{download['offset']}", "category": "url", "origin": f"url:{path}:{url}", "digest": _digest(url)})
                archive_url = urlsplit(url).path.endswith((".deb", ".tbz2", ".whl", ".tar.gz", ".zip", ".tar", ".tar.xz", ".tar.bz2"))
                records.append({"id": f"release/{path}/python-{download['offset']}", "category": "release", "origin": f"release:{path}:{url}", "digest": _digest(url)})
                asset = (offline_assets or {}).get(url)
                _fail(asset is not None, f"missing offline input asset for {url}")
                if not archive_url:
                    _fail(asset.get("kind") == "file", f"non-archive download requires file evidence for {url}")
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
            if "dockerfile" in posixpath.basename(path).lower():
                records.append({"id": f"container-definition/{path}", "category": "container-definition", "origin": f"container-definition:{path}", "digest": digest})
            for stage in _docker_stages(text):
                if stage["base"] is None:
                    image = stage["image"]
                    records.append({"id": f"container-base/{path}/{stage['offset']}", "category": "container-base", "origin": f"base:{path}:{image}", "digest": _digest({"scratch": True}) if image == "scratch" else _digest(image)})
            for match in re.finditer(r"\bdocker\s+(?:pull|run)\s+([^\s]+)", text):
                image = match.group(1)
                records.append({"id": f"container-base/{path}/{match.start()}", "category": "container-base", "origin": f"base:{path}:{image}", "digest": _digest(image)})
            for match in re.finditer(r"\bdocker\s+build\s+([^\n]+)", text):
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
        _fail(path.is_absolute() and item.get("kind") in {"host-tool", "system-runtime", "source-runner", "parser-module"} and bool(item.get("reviewer")), "invalid immutable input declaration")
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
    _fail(data["baseline_catalog"]["source_tree_digest"] == _source_tree_digest(entries), "acceptance source tree digest mismatch")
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
    )
    _fail(records == expected_records, "independent source inventory mismatch")


def _json_evidence(path_value: str, digest: str, label: str) -> dict[str, Any]:
    path = Path(path_value)
    _fail(_file_digest(path) == digest, f"{label} digest mismatch")
    try:
        value = json.loads(path.read_text())
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ParityError(f"invalid {label}") from error
    _fail(isinstance(value, dict), f"invalid {label} object")
    return value


def _check_probe(acceptance: dict[str, Any], prefix: str, require_success: bool = True, allowed_paths: set[str] | None = None) -> dict[str, Any]:
    document = _json_evidence(acceptance[f"{prefix}_path"], acceptance[f"{prefix}_digest"], prefix)
    _fail(document["acceptance_run_id"] == acceptance["id"] and document["probe_id"] == prefix, f"{prefix} identity mismatch")
    for item in document["executions"]:
        evidence = _check_execution(item, acceptance["driver_execution"]["execution_id"], require_success, acceptance["id"])
        if allowed_paths is not None:
            _check_allowed_executable(evidence, allowed_paths)
        if not require_success:
            _fail(evidence["terminal"]["exit_code"] != 0, f"{prefix} rejection missing")
        if document["observation_mode"] == "canonical":
            expected = json.dumps(document["observations"], sort_keys=True, separators=(",", ":")).encode() + b"\n"
            _fail(Path(evidence["terminal"]["stdout_path"]).read_bytes() == expected, f"{prefix} stdout/observation mismatch")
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


def _check_acceptance_production(data: dict[str, Any]) -> None:
    acceptance = data["acceptance_run"]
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
    for method in input_methods:
        method_id = method["id"]
        record = production_methods[method_id]
        _fail(record.get("record_digest") == _digest({key: value for key, value in record.items() if key != "record_digest"}), f"acceptance method digest mismatch for {method_id}")
        for key in ("kind", "depends_on", "root", "environment", "outputs", "links", "source_inputs"):
            _fail(record.get(key) == method.get(key), f"acceptance method identity mismatch for {method_id}:{key}")
        evidence = _check_execution({"execution": record["execution"]}, acceptance["driver_execution"]["execution_id"], acceptance_run_id=acceptance["id"], check_command=False, path_mappings={"/workspace": str(repository)})
        invocation = evidence["invocation"]
        _fail(invocation["argv"] == method["argv"] and invocation["environment"] == method["environment"], f"acceptance method argv/environment mismatch for {method_id}")
        backend = method_id.split("-", 2)[1]
        _fail(backend in {"amd", "nvidia"}, f"acceptance method backend mismatch for {method_id}")
        toolchain = next(item["toolchain"] for item in data["install_manifests"] if item["backend"] == backend)
        compiler = toolchain["compiler_path"]
        _fail(invocation["environment"].get("CC") == compiler, f"acceptance method compiler environment mismatch for {method_id}: actual={invocation['environment'].get('CC')} expected={compiler}")
        _fail(_file_digest(Path(compiler)) == toolchain["compiler_digest"], f"acceptance compiler identity mismatch for {method_id}")
        if method_id.startswith("compile-"):
            _fail(compiler in invocation["command"], f"acceptance method did not use manifested compiler for {method_id}")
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
        before_files = {entry["path"]: entry["digest"] for entry in record["before_entries"] if entry["type"] == "file"}
        _fail(all(before_files.get(path) != digest for path, digest in record["outputs"].items()), f"acceptance method did not change its declared outputs for {method_id}")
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


def validate_ledger(data: dict[str, Any], full_parity: bool = False, schema_path: Path = SCHEMA_PATH) -> None:
    _check_finite(data)
    schema = json.loads(schema_path.read_text())
    try:
        Draft202012Validator(schema).validate(data)
    except ValidationError as error:
        raise ParityError(str(error)) from error
    nodes = list(_components(data["components"]))
    _unique([node["id"] for node in nodes], "component IDs")
    index = {node["id"]: node for node in nodes}
    leaves = _leaves(data)
    baseline_backends, behavior_map = _check_catalog(data, index)
    _unique([platform["id"] for platform in data["evaluation_platforms"]], "evaluation platform IDs")
    platforms = {platform["id"]: platform for platform in data["evaluation_platforms"]}
    _fail({platform["backend"] for platform in platforms.values()} == {"amd", "nvidia"}, "evaluation platform coverage mismatch")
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
            _check_execution(run, data["acceptance_run"]["driver_execution"]["execution_id"], all(test["outcome"] != "failed" for test in run["test_results"]), run["acceptance_run_id"])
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
            _check_behavior(component, behavior, assets, baseline_backends, baseline_runs, current_runs, behavior_map[(component["id"], behavior["id"])], data["baseline_catalog"]["workload_policies"], data["numerical_samples"], data["distribution_evidence"], data["performance_samples"], data["memory_evidence"], data["stress_evidence"], data["rdma_evidence"], data["baseline_catalog"]["records"])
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
        acceptance = data["acceptance_run"]
        runtime_document = _json_evidence(acceptance["runtime_inventory_path"], acceptance["runtime_inventory_digest"], "runtime inventory")
        _fail(runtime_document == {"resolutions": acceptance["runtime_inventory_resolutions"]}, "runtime inventory content mismatch")
        runtime_execution = _check_execution({"command": acceptance["runtime_inventory_command"], "execution": acceptance["runtime_inventory_execution"]}, acceptance["driver_execution"]["execution_id"], acceptance_run_id=acceptance["id"])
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
            _fail(driver["invocation"]["execution_backend"] == "oci", "acceptance driver is not confined by OCI")
            _fail(driver["invocation"]["container_argv"] == ["bash", "build/build.sh", *acceptance["driver_options"]], "acceptance driver container argv mismatch")
            _fail(driver["invocation"]["container_working_dir"] == "/workspace", "acceptance driver container working directory mismatch")
            _fail(driver["invocation"]["image_manifest_digest"] == acceptance["driver_image"]["image_manifest_digest"] and driver["invocation"]["image_config_digest"] == acceptance["driver_image"]["image_config_digest"], "acceptance driver tools image mismatch")
            _fail(confinement["driver"]["confinement_verified"] and confinement["network_denied"] and confinement["package_managers_denied"], "acceptance driver confinement was not verified")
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
        execution_records = [*data["baseline_runs"]]
        execution_records.extend({"execution": manifest["toolchain"]["version_execution"]} for manifest in data["install_manifests"])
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
        if "driver_image" in acceptance:
            execution_records.append({"execution": acceptance["driver_image"]["execution"]})
            execution_records.extend({"execution": record} for record in acceptance["driver_image"]["runtime_executions"].values())
        execution_records.append({"execution": acceptance["runtime_inventory_execution"]})
        execution_records.extend(
            {"execution": check["execution"]}
            for checks in (acceptance.get("runtime_plugin_checks", {}), acceptance.get("runtime_python_checks", {}))
            for check in checks.values()
        )
        for prefix in ("empty_root_proof", "network_probe", "package_manager_probe", "runtime_probe", "dependency_transition"):
            execution_records.extend(_json_evidence(acceptance[f"{prefix}_path"], acceptance[f"{prefix}_digest"], prefix)["executions"])
        execution_records.extend(_json_evidence(acceptance["failure_shims_path"], acceptance["failure_shims_digest"], "failure shims")["shims"])
        execution_records.extend(run for component in leaves for run in component["validation_runs"])
        execution_records.extend(test for component in leaves for run in component["validation_runs"] for test in run["test_results"])
        execution_records.extend(
            {"execution": endpoint_execution}
            for component in leaves for run in component["validation_runs"] for test in run["test_results"]
            for endpoint_execution in test.get("endpoint_executions", {}).values()
            if endpoint_execution["execution_id"] != test["execution"]["execution_id"]
        )
        execution_records.extend({"execution": run["cleanup_execution"]} for run in confined_runs)
        execution_records.extend({"execution": nested} for run in confined_runs for nested in _oci_nested_executions(run))
        execution_records.extend({"execution": run["oci_runtime"]["cleanup_execution"]} for component in leaves for run in component["validation_runs"] if "oci_runtime" in run)
        execution_records.extend({"execution": nested} for component in leaves for run in component["validation_runs"] if "oci_runtime" in run for nested in _oci_nested_executions(run["oci_runtime"]))
        verification_records = []
        for document_path in data["asset_documents"].values():
            document = _json_evidence(document_path, _file_digest(Path(document_path)), "grant verification")
            if document.get("document_type") == "grant":
                verification_records.append({"execution": document["authenticated_provenance"]["verification_execution"]})
        execution_records.extend(verification_records)
        _unique([acceptance["driver_execution"]["execution_id"], *[record["execution"]["execution_id"] for record in execution_records]], "execution IDs")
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
                candidates = [lock for lock in dependency_locks if lock["repository"] == entry["url"]]
                identities = {(lock["revision"], lock["mirror_path"], lock["mirror_digest"], lock["tree_id"], lock["checkout_digest"]) for lock in candidates}
                _fail(len(identities) == 1, f"offline source mirror identity mismatch for {entry['url']}")
                lock = candidates[0]
                expected = {
                    "path": lock["mirror_path"],
                    "digest": lock["mirror_digest"],
                    "revision": lock["revision"],
                    "tree_id": lock["tree_id"],
                    "checkout_digest": lock["checkout_digest"],
                }
                _fail(all(entry.get(key) == value for key, value in expected.items()), f"offline source mirror binding mismatch for {entry['url']}")
                _fail(_dependency_mirror_digest(lock, f"offline-cache:{entry['url']}") == entry["digest"], f"offline source mirror payload mismatch for {entry['url']}")
                continue
            asset = acceptance["offline_assets"][entry["url"]]
            _fail(entry["path"] == asset["path"] and entry["digest"] == asset["digest"], f"offline cache identity mismatch for {entry['url']}")
            _fail(entry.get("kind", "archive") == asset.get("kind", "archive"), f"offline cache kind mismatch for {entry['url']}")
            _fail(_file_digest(Path(entry["path"])) == entry["digest"], f"offline cache payload mismatch for {entry['url']}")
        allowlist = _json_evidence(acceptance["host_allowlist_path"], acceptance["host_allowlist_digest"], "host allowlist")
        for executable in allowlist["executables"]:
            _fail(Path(executable["path"]).is_absolute() and _file_digest(Path(executable["path"])) == executable["digest"], "host allowlist executable mismatch")
        allowed_paths = {
            alias
            for executable in allowlist["executables"]
            for alias in (str(Path(executable["path"])), str(Path(executable["path"]).resolve()))
        }
        install_manifest = next(item for item in data["install_manifests"] if item["backend"] == "amd")
        expected_plugins = set()
        expected_python = set()
        for artifact in install_manifest["artifacts"]:
            if artifact["file_type"] == "elf" and artifact["path"].endswith(".so"):
                expected_plugins.add(artifact["path"])
            if artifact["file_type"] == "wheel":
                expected_python.add(re.sub(r"[-_.]+", "_", artifact["wheel_name"]))
                expected_plugins.update(f"{artifact['path']}:{member['path']}" for member in artifact.get("native_members", []))
        _fail(set(acceptance.get("runtime_plugin_checks", {})) == expected_plugins, "runtime plugin manifest coverage mismatch")
        _fail(set(acceptance.get("runtime_python_checks", {})) == expected_python, "runtime Python manifest coverage mismatch")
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
                output_path = Path(execution["invocation"]["stdout_path"])
                _fail(_file_digest(output_path) == check["output_digest"], f"runtime {kind} output digest mismatch for {name}")
                output = json.loads(output_path.read_text())
                expected = {"loaded": check["target"]} if kind == "plugin" else {"module": name}
                _fail(output == expected, f"runtime {kind} output mismatch for {name}")
        _check_allowed_executable(driver, allowed_paths)
        _check_allowed_executable(runtime_execution, allowed_paths)
        for confined_run in confined_runs:
            _check_container_cleanup(confined_run, acceptance["id"], allowed_paths)
            _check_oci_runtime_evidence(confined_run, acceptance["id"], allowed_paths)
        for method in production_document["methods"]:
            execution = _check_execution({"execution": method["execution"]}, acceptance["driver_execution"]["execution_id"], acceptance_run_id=acceptance["id"], check_command=False, path_mappings={"/workspace": str(Path(acceptance["repository_root"]).resolve())})
            _check_allowed_executable(execution, allowed_paths)
        for container in data["container_records"]:
            build = container["build_execution"]
            _check_allowed_executable(_check_execution({"execution": build["execution"]}, acceptance["driver_execution"]["execution_id"], acceptance_run_id=acceptance["id"], check_command=False), allowed_paths)
            for nested in build["runtime_executions"].values():
                _check_allowed_executable(_check_execution({"execution": nested}, nested["parent_execution_id"], acceptance_run_id=acceptance["id"], check_command=False), allowed_paths)
        if "driver_image" in acceptance:
            image_build = acceptance["driver_image"]
            _check_allowed_executable(_check_execution({"execution": image_build["execution"]}, acceptance["driver_execution"]["execution_id"], acceptance_run_id=acceptance["id"], check_command=False), allowed_paths)
            for nested in image_build["runtime_executions"].values():
                _check_allowed_executable(_check_execution({"execution": nested}, nested["parent_execution_id"], acceptance_run_id=acceptance["id"], check_command=False), allowed_paths)
        for record in data["baseline_runs"]:
            _check_allowed_executable(_check_execution(record, acceptance_run_id="baseline-registry"), allowed_paths)
        for record in verification_records:
            _check_allowed_executable(_check_execution(record, acceptance["driver_execution"]["execution_id"], acceptance_run_id=acceptance["id"], check_command=False), allowed_paths)
        for record in [*data["build_records"], *data["package_records"]]:
            _check_allowed_executable(_check_execution(record, acceptance["driver_execution"]["execution_id"], acceptance_run_id=acceptance["id"], path_mappings={"/workspace": str(Path(acceptance["repository_root"]).resolve())}), allowed_paths)
            if "dynamic_scan" in record:
                _check_allowed_executable(_check_execution(record["dynamic_scan"], acceptance["driver_execution"]["execution_id"], acceptance_run_id=acceptance["id"]), allowed_paths)
            for replacement in record.get("dependency_replacements", []):
                if replacement["disposition"] == "build-only":
                    evidence = replacement["tool_evidence"]
                    execution = _check_execution(
                        {"command": f"{evidence['path']} --version", "execution": evidence["execution"]},
                        acceptance["driver_execution"]["execution_id"],
                        acceptance_run_id=acceptance["id"],
                    )
                    _check_allowed_executable(execution, allowed_paths)
        for component in leaves:
            for run in component["validation_runs"]:
                _check_allowed_executable(_check_execution(run, acceptance["driver_execution"]["execution_id"], all(test["outcome"] != "failed" for test in run["test_results"]), run["acceptance_run_id"]), allowed_paths)
                if "oci_runtime" in run:
                    _check_container_cleanup(run["oci_runtime"], run["acceptance_run_id"], allowed_paths)
                for test in run["test_results"]:
                    _check_allowed_executable(_check_execution(test, run["execution"]["execution_id"], test["outcome"] == "passed" and test["evidence_role"] != "negative", run["acceptance_run_id"]), allowed_paths)
                    for endpoint_execution in test.get("endpoint_executions", {}).values():
                        evidence = _check_execution({"execution": endpoint_execution}, run["execution"]["execution_id"], acceptance_run_id=run["acceptance_run_id"], check_command=False)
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
            execution = _check_execution(run, acceptance["driver_execution"]["execution_id"], acceptance_run_id=run["acceptance_run_id"])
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
            execution = _check_execution(run, acceptance["driver_execution"]["execution_id"], acceptance_run_id=run["acceptance_run_id"])
            nvidia_manifest = manifests[run["install_manifest_id"]]
            _fail(execution["invocation"]["cwd"] == str(Path(nvidia_manifest["root"]).resolve()), "canonical NVIDIA source4 working directory mismatch")
            _check_source4_stage_evidence(run, canonical)
        containers = data["container_records"]
        _unique([record["image_id"] for record in containers], "container image IDs")
        expected_images = {record["id"] for record in data["baseline_catalog"]["records"] if record["category"] == "container-image"}
        _fail({record["image_id"] for record in containers} == expected_images, "container inventory coverage mismatch")
        inventory = {record["id"]: record for record in data["baseline_catalog"]["records"]}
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
            _fail(build_execution["invocation"]["argv"][1] == "build", f"container builder command mismatch for {record['image_id']}")
            context_identity, context_entries = _tree_identity(Path(build["context_path"]))
            _fail(context_identity == build["context_digest"] and context_entries == build["context_entries"], f"container build context mismatch for {record['image_id']}")
            _fail(_file_digest(Path(build["definition_path"])) == build["definition_digest"], f"container build definition mismatch for {record['image_id']}")
            _fail(_file_digest(Path(build["oci_archive_path"])) == build["oci_archive_digest"], f"container build archive mismatch for {record['image_id']}")
            _fail(build["oci_layout_path"] == record["oci_layout_path"] and build["image_manifest_digest"] == record["image_digest"] and build["image_config_digest"] == record["config_digest"], f"container build output identity mismatch for {record['image_id']}")
            _fail(build["layer_digests"] == record["layer_digests"] and build["diff_ids"] == record["diff_ids"], f"container build layer identity mismatch for {record['image_id']}")
            if "save" in build["runtime_executions"]:
                _check_execution({"execution": build["runtime_executions"]["save"]}, build["execution"]["execution_id"], acceptance_run_id=acceptance["id"], check_command=False)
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
                if build.get("builder") == "docker":
                    expected_payload["Dockerfile"] = build["definition_digest"]
                base_payload = {item["path"]: item["digest"] for item in record["base_payload_entries"]}
                _fail(not set(expected_payload).intersection(base_payload), f"package/base payload overlap for {record['image_id']}")
                expected_payload.update(base_payload)
                image = inspect_oci_layout(
                    Path(record["oci_layout_path"]),
                    record["image_id"],
                    record["image_digest"],
                    expected_payload=expected_payload,
                )
            except (OSError, ValueError, KeyError) as error:
                raise ParityError(f"invalid OCI evidence for {record['image_id']}: {error}") from error
            _fail(image["index_digest"] == record["oci_index_digest"], f"container OCI index mismatch for {record['image_id']}")
            _fail(image["config_digest"] == record["config_digest"], f"container OCI config mismatch for {record['image_id']}")
            _fail(image["layer_digests"] == record["layer_digests"] and image["diff_ids"] == record["diff_ids"], f"container OCI layer mismatch for {record['image_id']}")
            _fail(record["package_digest"] == package["package_digest"] == run["package_digest"], f"container package identity mismatch for {record['image_id']}")
            execution = _check_execution(run, data["acceptance_run"]["driver_execution"]["execution_id"], acceptance_run_id=run["acceptance_run_id"])
            invocation = execution["invocation"]
            _fail(invocation["execution_backend"] == "oci" and invocation["image_manifest_digest"] == image["manifest_digest"] and invocation["image_config_digest"] == image["config_digest"], f"container execution identity mismatch for {record['image_id']}")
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
            base_origin = inventory[record["base_inventory_id"]]["origin"]
            if base_origin.endswith(":scratch"):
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
            definition = inventory.get(record["definition_inventory_id"])
            _fail(definition is not None and definition["category"] == "container-definition" and record["definition_digest"] == definition["digest"], f"container definition identity mismatch for {record['image_id']}")
            definition_path = definition["origin"].removeprefix("container-definition:")
            definition_text = Path(build["definition_path"]).read_text()
            final_base = _final_docker_base(definition_path, definition_text)
            _fail(record["base_inventory_id"] == final_base["id"] and base_origin == final_base["origin"], f"container final-stage base mismatch for {record['image_id']}")
            base = inventory.get(record["base_inventory_id"])
            _fail(base is not None and base["category"] == "container-base" and record["base_reference_digest"] == base["digest"], f"container base reference identity mismatch for {record['image_id']}")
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
