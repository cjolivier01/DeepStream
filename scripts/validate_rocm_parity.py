#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterator

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "docs/design/rocm-parity.schema.json"
NVIDIA_ONLY_CRITERIA = {
    "dla",
    "jetson-nvrm",
    "jetson-nvsci",
    "nvlink",
    "rivermax",
    "cuda-binary",
    "tensorrt-binary",
}
RESOURCE_METRICS = ("host_bytes", "device_bytes", "live_pools", "mappings")


class ParityError(ValueError):
    pass


def _reject_constant(value: str) -> None:
    raise ParityError(f"nonstandard numeric constant {value}")


def _fail(condition: bool, message: str) -> None:
    if not condition:
        raise ParityError(message)


def _components(nodes: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    for node in nodes:
        yield node
        yield from _components(node["children"])


def _unique(items: list[str], label: str) -> None:
    _fail(len(items) == len(set(items)), f"duplicate {label}")


def _leaves(data: dict[str, Any]) -> list[dict[str, Any]]:
    return [node for node in _components(data["components"]) if node["node_type"] == "leaf"]


def _digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def numerical_policy(profile: str, metric: str, datatype: str) -> dict[str, Any]:
    if profile == "tensor" and metric == "elementwise-error":
        thresholds = {
            "FP32": {"atol": 1e-5, "rtol": 1e-4},
            "FP16": {"atol": 1e-3, "rtol": 1e-2},
            "INT8": {"max_error": 1},
        }
        threshold = thresholds.get(datatype)
    else:
        threshold = {
            ("image", "pixel-max-abs-error"): {"max_error": 2},
            ("image", "psnr"): {"min_value": 50},
            ("detector", "mAP"): {"max_error": 0.5},
            ("detector", "recall"): {"max_error": 0.5},
            ("classifier", "top-1"): {"max_error": 0.1},
            ("segmentation", "mIoU"): {"max_error": 0.5},
            ("tracker", "MOTA"): {"max_error": 1},
            ("tracker", "IDF1"): {"max_error": 1},
            ("tracker", "HOTA"): {"max_error": 1},
            ("tracker", "ID-switches-relative-increase"): {"max_error": 0.02},
        }.get((profile, metric))
    _fail(threshold is not None, f"unknown canonical numerical policy for {profile}/{metric}/{datatype}")
    identity = {"profile": profile, "metric": metric, "datatype": datatype, "threshold": threshold}
    return {
        "name": f"deepstream-rocm-{profile}-{metric}",
        "version": "1",
        "digest": _digest(identity),
        "threshold": threshold,
    }


def _required_oracles(behavior: dict[str, Any]) -> set[tuple[str, str]]:
    profile = behavior["numerical_profile"]
    if profile == "tensor":
        return {("elementwise-error", "per-element")}
    if profile == "image":
        return {("pixel-max-abs-error", "per-plane-per-pixel"), ("psnr", "per-plane")}
    if profile == "tracker":
        return {(metric, "overall") for metric in ("MOTA", "IDF1", "HOTA", "ID-switches-relative-increase")}
    metrics = {
        "detector": ("mAP", "recall"),
        "classifier": ("top-1",),
        "segmentation": ("mIoU",),
    }.get(profile)
    _fail(metrics is not None, f"missing PR1 numerical policy registry for {profile}/{behavior['id']}")
    classes = behavior.get("numerical_classes", [])
    _fail(bool(classes), f"missing numerical classes for {behavior['id']}")
    return {(metric, scope) for metric in metrics for scope in ["overall", *[f"class:{name}" for name in classes]]}


def _dependency_graph(index: dict[str, dict[str, Any]]) -> None:
    for node in index.values():
        for dependency_id in node["depends_on"]:
            _fail(dependency_id in index, f"unknown dependency {dependency_id}")
        details = node.get("dependency_kinds", {})
        _fail(set(details).issubset(node["depends_on"]), f"unknown dependency detail for {node['id']}")
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(component_id: str) -> None:
        _fail(component_id not in visiting, f"dependency cycle at {component_id}")
        if component_id in visited:
            return
        visiting.add(component_id)
        for dependency_id in index[component_id]["depends_on"]:
            visit(dependency_id)
        visiting.remove(component_id)
        visited.add(component_id)

    for component_id in index:
        visit(component_id)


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


def _positive_backends(
    component: dict[str, Any], baseline_backends: dict[str, set[str]]
) -> set[str]:
    if component["node_type"] == "leaf":
        return _required_backends(component, baseline_backends)
    return set().union(*(_positive_backends(child, baseline_backends) for child in component["children"]))


def _all_validation_runs(component: dict[str, Any]) -> list[dict[str, Any]]:
    if component["node_type"] == "leaf":
        return component["validation_runs"]
    return [run for child in component["children"] for run in _all_validation_runs(child)]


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


def _check_test_results(run: dict[str, Any], evaluation_commit: str, behavior_ids: set[str]) -> None:
    _fail(run["commit"] == evaluation_commit, f"stale validation run at {run['commit']}")
    ids = [test["test_id"] for test in run["test_results"]]
    _unique(ids, f"test IDs in {run['kind']} run")
    for test in run["test_results"]:
        _fail(set(test["behavior_ids"]).issubset(behavior_ids), f"unknown behavior coverage for {test['test_id']}")
        _fail(set(test["artifact_paths"]).issubset(run["artifact_digests"]), f"unmanifested test artifact for {test['test_id']}")
        _fail(
            test["expected"] == test["passed"] + test["failed"] + test["unverified"],
            f"invalid test count for {test['test_id']}",
        )
        if test["outcome"] == "passed":
            _fail(
                test["expected"] == test["passed"] and test["failed"] == 0 and test["unverified"] == 0,
                f"passing outcome with incomplete result for {test['test_id']}",
            )
        elif test["outcome"] == "failed":
            _fail(test["failed"] > 0, f"failed outcome without failure for {test['test_id']}")
        else:
            _fail(test["unverified"] > 0 and "unverified_reason" in test, f"unverified outcome without reason for {test['test_id']}")


def _check_unique_leaf_test_ids(component: dict[str, Any]) -> None:
    seen: set[tuple[str, str]] = set()
    for run in component["validation_runs"]:
        for test in run["test_results"]:
            key = (run["backend"], test["test_id"])
            _fail(key not in seen, f"duplicate or contradictory test evidence for {key}")
            seen.add(key)


def _check_numerical(behavior: dict[str, Any], baseline_runs: dict[str, Any]) -> None:
    oracles = behavior.get("oracles", [])
    actual = [(oracle["metric"], oracle["scope"]) for oracle in oracles]
    _fail(len(actual) == len(set(actual)), f"duplicate numerical oracle for {behavior['id']}")
    _fail(set(actual) == _required_oracles(behavior), f"incomplete numerical coverage for {behavior['id']}")
    for oracle in oracles:
        profile = behavior["numerical_profile"]
        policy = numerical_policy(profile, oracle["metric"], oracle["binding_datatype"])
        _fail(oracle["policy"] == {key: policy[key] for key in ("name", "version", "digest")}, f"unknown numerical policy for {behavior['id']}")
        _fail(oracle["policy_threshold"] == policy["threshold"], f"policy threshold mismatch for {behavior['id']}")
        _fail(oracle["nan_inf_policy"] != "ignore", f"nonfinite values ignored for {behavior['id']}")
        reference = baseline_runs.get(oracle["reference_run_id"])
        _fail(reference is not None and reference["backend"] == "nvidia", f"missing CUDA reference run for {behavior['id']}")
        _fail(reference["record_digest"] == oracle["reference_digest"], f"reference digest mismatch for {behavior['id']}")
        threshold = oracle["threshold"]
        if threshold != oracle["policy_threshold"]:
            approval = oracle.get("relaxation_approval", {})
            _fail(len(set(approval.get("reviewers", []))) == 2, f"unapproved numerical relaxation for {behavior['id']}")
            _fail(bool(approval.get("distributional_evidence")), f"missing relaxation evidence for {behavior['id']}")
        measured = oracle["measured"]
        _fail(measured["sample_count"] == oracle["sample_count"], f"oracle sample count mismatch for {behavior['id']}")
        value = measured["value"]
        if any(key in threshold for key in ("max_error", "max_value", "atol", "rtol")):
            _fail(value >= 0, f"negative error measurement for {behavior['id']}")
        if "max_error" in threshold:
            _fail(value <= threshold["max_error"], f"numerical threshold missed for {behavior['id']}")
        if "min_value" in threshold:
            _fail(value >= threshold["min_value"], f"numerical minimum missed for {behavior['id']}")
        if "max_value" in threshold:
            _fail(value <= threshold["max_value"], f"numerical maximum missed for {behavior['id']}")
        if "atol" in threshold or "rtol" in threshold:
            relative = 0
            if "rtol" in threshold:
                _fail("reference_value" in oracle, f"missing reference value for {behavior['id']}")
                relative = threshold["rtol"] * abs(oracle["reference_value"])
            _fail(value <= threshold.get("atol", 0) + relative, f"absolute/relative tolerance missed for {behavior['id']}")


def _check_performance(run: dict[str, Any], behavior_id: str, baseline_runs: dict[str, Any]) -> None:
    perf = run["performance"]
    baseline = perf["baseline"]
    reference = baseline_runs.get(baseline["run_id"])
    _fail(reference is not None, f"unknown performance baseline for {behavior_id}")
    _fail(reference["backend"] == run["backend"] == baseline["backend"], f"performance backend mismatch for {behavior_id}")
    _fail(reference["source_commit"] == baseline["commit"], f"performance baseline commit mismatch for {behavior_id}")
    _fail(reference["performance_digest"] == baseline["digest"], f"performance baseline digest mismatch for {behavior_id}")
    _fail(reference["hardware_config_digest"] == baseline["hardware_config_digest"] == run["hardware_config_digest"], f"performance hardware mismatch for {behavior_id}")
    _fail(reference["toolchain_digest"] == baseline["toolchain_digest"] == run["toolchain_digest"], f"performance toolchain mismatch for {behavior_id}")
    results = perf["results"]
    _fail(results["latency_sample_count"] >= perf["minimum_latency_samples"], f"insufficient latency samples for {behavior_id}")
    _fail(results["p50_seconds"] <= results["p95_seconds"] <= results["p99_seconds"], f"unordered percentiles for {behavior_id}")
    expected_throughput = perf["measured_frames"] / perf["measured_seconds"]
    _fail(math.isclose(results["throughput"], expected_throughput, rel_tol=1e-6), f"aggregate throughput mismatch for {behavior_id}")
    _fail(sum(stream["frames"] for stream in perf["per_stream"].values()) == perf["measured_frames"], f"per-stream frame count mismatch for {behavior_id}")
    for source, stream in perf["per_stream"].items():
        _fail(math.isclose(stream["throughput"], stream["frames"] / perf["measured_seconds"], rel_tol=1e-6), f"stream throughput mismatch for {behavior_id}:{source}")
        _fail(stream["p50_seconds"] <= stream["p95_seconds"] <= stream["p99_seconds"], f"stream percentile mismatch for {behavior_id}:{source}")
    _fail(math.isclose(sum(stream["throughput"] for stream in perf["per_stream"].values()), expected_throughput, rel_tol=1e-6), f"stream throughput sum mismatch for {behavior_id}")
    ratio = baseline["throughput"] / results["throughput"]
    _fail(ratio <= perf["budget"]["max_regression_ratio"], f"performance regression for {behavior_id}")
    for key, budget in (
        ("retained_host_bytes", "max_host_bytes"),
        ("retained_device_bytes", "max_device_bytes"),
        ("peak_host_bytes", "max_peak_host_bytes"),
        ("peak_device_bytes", "max_peak_device_bytes"),
    ):
        _fail(results[key] <= perf["budget"][budget], f"memory budget missed for {behavior_id}:{key}")
    _fail(results["retained_host_bytes"] <= results["peak_host_bytes"] and results["retained_device_bytes"] <= results["peak_device_bytes"], f"retained memory exceeds peak for {behavior_id}")


def _check_stress(run: dict[str, Any], behavior_id: str) -> None:
    stress = run["stress"]
    _fail(stress["outcome"] == "passed", f"unpassed stress evidence for {behavior_id}")
    _fail(stress["duration_seconds"] >= 7200, f"short stress run for {behavior_id}")
    _fail(stress["dynamic_cycles"] == 100 and stress["restarts"] == 100, f"incomplete stress cycles for {behavior_id}")
    sources = set(stress["source_progress"])
    _fail(len(sources) >= 4 and sources == set(stress["restart_frame_deltas"]), f"stress source mismatch for {behavior_id}")
    _fail(all(stress["source_progress"][source] > 0 for source in sources), f"stalled source for {behavior_id}")
    cycles = stress["cycle_records"]
    restarts = stress["restart_records"]
    _fail([record["cycle"] for record in cycles] == list(range(1, 101)), f"dynamic-cycle identities for {behavior_id}")
    _fail([record["restart"] for record in restarts] == list(range(1, 101)), f"restart identities for {behavior_id}")
    for record in cycles:
        _fail(record["fresh"], f"stale output after re-add for {behavior_id}")
        _fail(set(record["source_progress"]) == sources, f"cycle source mismatch for {behavior_id}")
        _fail(all(record["source_progress"][source] > 0 for source in sources), f"no frames after re-add for {behavior_id}")
    for record in restarts:
        _fail(set(record["source_progress"]) == sources, f"restart source mismatch for {behavior_id}")
        _fail(record["source_progress"] == stress["restart_frame_deltas"], f"restart frame deltas for {behavior_id}")
        _fail(record["quiescence_seconds"] <= stress["max_quiescence_seconds"], f"quiescence timeout for {behavior_id}")
    checkpoints = stress["checkpoints"]
    _fail(len(checkpoints) == 101, f"checkpoint count for {behavior_id}")
    _fail([point["restart"] for point in checkpoints] == list(range(101)), f"checkpoint restart identities for {behavior_id}")
    _fail(checkpoints[0]["cycle"] == 0 and checkpoints[-1]["cycle"] == 100, f"checkpoint cycle identities for {behavior_id}")
    _fail(checkpoints[0]["elapsed_seconds"] == 0, f"checkpoint origin for {behavior_id}")
    _fail(all(later["elapsed_seconds"] > earlier["elapsed_seconds"] for earlier, later in zip(checkpoints, checkpoints[1:])), f"checkpoint timestamps for {behavior_id}")
    _fail(all(a["cycle"] <= b["cycle"] for a, b in zip(checkpoints, checkpoints[1:])), f"checkpoint cycle order for {behavior_id}")
    _fail(math.isclose(checkpoints[-1]["elapsed_seconds"], stress["duration_seconds"]), f"stress duration identity for {behavior_id}")
    for point in checkpoints:
        _fail(point["quiesced"], f"nonquiesced checkpoint for {behavior_id}")
        _fail(point["quiescence_seconds"] <= stress["max_quiescence_seconds"], f"checkpoint quiescence timeout for {behavior_id}")
    elapsed_hours = checkpoints[-1]["elapsed_seconds"] / 3600
    for metric in RESOURCE_METRICS:
        slope = (checkpoints[-1][metric] - checkpoints[0][metric]) / elapsed_hours
        _fail(slope <= stress["max_growth_slopes_per_hour"][metric], f"resource growth for {behavior_id}:{metric}")
        initial = checkpoints[stress["plateau_start_restart"]][metric]
        allowance = stress["plateau_max_growth"][metric]
        _fail(all(point[metric] - initial <= allowance for point in checkpoints[stress["plateau_start_restart"]:]), f"resource plateau for {behavior_id}:{metric}")
    _fail(checkpoints[-1]["live_objects"] <= stress["final_live_object_budget"], f"final live-object budget for {behavior_id}")
    _fail(checkpoints[-1]["fd_count"] <= stress["final_fd_budget"], f"final FD budget for {behavior_id}")


def _check_behavior(
    component: dict[str, Any], behavior: dict[str, Any], assets: dict[str, Any],
    baseline_backends: dict[str, set[str]], baseline_runs: dict[str, Any],
) -> None:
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
    kinds = set(component["validation_profile"]["required_run_kinds"])
    if behavior["kind"] == "workflow":
        kinds.update({"integration", "end-to-end", "performance"})
    if behavior.get("performance_required"):
        kinds.add("performance")
    if behavior.get("stress_required"):
        kinds.add("stress")
    for backend in _required_backends(component, baseline_backends):
        _fail(set(behavior["expected_test_ids"]).issubset(_passing_test_ids(component["validation_runs"], backend, behavior["id"])), f"missing expected {backend} passing evidence for {behavior_id}")
        for kind in kinds:
            _fail(bool(_passing_test_ids(component["validation_runs"], backend, behavior["id"], kind)), f"missing {backend} {kind} evidence for {behavior_id}")
    if behavior["numerical_profile"] != "non-numerical":
        _check_numerical(behavior, baseline_runs)
    for run in component["validation_runs"]:
        if not any(behavior["id"] in test["behavior_ids"] for test in run["test_results"]):
            continue
        if run["kind"] == "performance":
            _check_performance(run, behavior_id, baseline_runs)
        elif run["kind"] == "stress":
            _check_stress(run, behavior_id)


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
    statuses = ({behavior["validation_status"] for behavior in component["behaviors"]} if component["node_type"] == "leaf" else {_derive_validation(child) for child in component["children"]})
    return _combine_status(statuses, False)


def _derive_implementation(component: dict[str, Any]) -> str:
    statuses = ({behavior["implementation_status"] for behavior in component["behaviors"]} if component["node_type"] == "leaf" else {_derive_implementation(child) for child in component["children"]})
    return _combine_status(statuses, True)


def _effective_validation(component: dict[str, Any]) -> str:
    return component["validation_status"] if component["node_type"] == "leaf" else component["derived_summary"]["validation_status"]


def _effective_implementation(component: dict[str, Any]) -> str:
    return component["implementation_status"] if component["node_type"] == "leaf" else component["derived_summary"]["implementation_status"]


def _check_group_summary(component: dict[str, Any], baseline_backends: dict[str, set[str]]) -> None:
    expected_validation = _derive_validation(component)
    expected_implementation = _derive_implementation(component)
    if component["node_type"] == "leaf":
        _fail(component["validation_status"] == expected_validation, f"leaf validation mismatch for {component['id']}")
        _fail(component["implementation_status"] == expected_implementation, f"leaf implementation mismatch for {component['id']}")
        return
    _fail(not component["installed_artifacts"] and not component["source_targets"] and not component["assets"], f"group owns implementation inputs for {component['id']}")
    summary = component["derived_summary"]
    _fail(summary["validation_status"] == expected_validation, f"group validation mismatch for {component['id']}")
    _fail(summary["implementation_status"] == expected_implementation, f"group implementation mismatch for {component['id']}")
    _fail(set(component["required_backends"]) == _positive_backends(component, baseline_backends), f"group backend mismatch for {component['id']}")


def _check_packages(
    data: dict[str, Any], index: dict[str, dict[str, Any]], assets: dict[str, Any],
    baseline_backends: dict[str, set[str]], full_parity: bool,
) -> None:
    manifests = {manifest["backend"]: manifest for manifest in data["install_manifests"]}
    _fail(len(manifests) == 2 and set(manifests) == {"amd", "nvidia"}, "install manifests must be backend unique")
    _unique([record["backend"] for record in data["package_records"]], "backend package records")
    packages = {record["backend"]: record for record in data["package_records"]}
    manifest_artifacts = {}
    for manifest in data["install_manifests"]:
        for artifact in manifest["artifacts"]:
            key = (manifest["backend"], artifact["path"])
            _fail(key not in manifest_artifacts, f"duplicate manifest artifact {key}")
            component = index[artifact["component_id"]]
            _fail(component["node_type"] == "leaf", f"manifest artifact owned by non-leaf {artifact['component_id']}")
            _fail(artifact["path"] in component["installed_artifacts"], f"undeclared artifact {artifact['path']}")
            manifest_artifacts[key] = artifact
    for component in _leaves(data):
        if component["validation_status"] != "passed":
            continue
        if not component["installed_artifacts"]:
            _fail("no_installed_artifact_disposition" in component, f"missing installed artifact for {component['id']}")
        if not component["source_targets"]:
            _fail("source_less_disposition" in component, f"missing source-less disposition for {component['id']}")
        for backend in _required_backends(component, baseline_backends):
            manifest = manifests[backend]
            for path in component["installed_artifacts"]:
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
    for run_owner in _leaves(data):
        if run_owner["validation_status"] != "passed":
            continue
        for backend in _required_backends(run_owner, baseline_backends):
            package = packages.get(backend)
            _fail(package is not None, f"missing {backend} package for {run_owner['id']}")
            for behavior in run_owner["behaviors"]:
                for asset_id in behavior["required_asset_ids"]:
                    _fail(asset_id in package["asset_ids"] or asset_id in package["external_asset_ids"], f"required asset {asset_id} lacks {backend} package disposition")
        for run in run_owner["validation_runs"]:
            for path, digest in run["artifact_digests"].items():
                artifact = manifest_artifacts.get((run["backend"], path))
                _fail(artifact is not None and artifact["digest"] == digest, f"artifact digest mismatch for {run['backend']}:{path}")
    for record in data["package_records"]:
        backend = record["backend"]
        _fail(record["source_commit"] == data["evaluation_commit"], "stale package record")
        manifest = next((item for item in data["install_manifests"] if item["id"] == record["install_manifest_id"]), None)
        _fail(manifest is not None and manifest["backend"] == backend, "package manifest/backend mismatch")
        _fail(manifest["digest"] == record["manifest_digest"], "package manifest digest mismatch")
        expected_artifacts = {path: artifact for (item_backend, path), artifact in manifest_artifacts.items() if item_backend == backend}
        actual_artifacts = {artifact["path"]: artifact for artifact in record["artifacts"]}
        _fail(len(actual_artifacts) == len(record["artifacts"]), f"duplicate package artifact for {backend}")
        _fail(set(actual_artifacts) == set(expected_artifacts), f"package artifact coverage mismatch for {backend}")
        expected_payload = {}
        for path, artifact in expected_artifacts.items():
            actual = actual_artifacts[path]
            _fail(actual["component_id"] == artifact["component_id"] and actual["digest"] == artifact["digest"], f"package artifact digest mismatch: {path}")
            expected_payload[path] = artifact["digest"]
        _fail(set(record["asset_ids"]) == {item["asset_id"] for item in record["asset_payloads"]}, f"package asset identity mismatch for {backend}")
        _fail(set(record["external_asset_ids"]) == set(record["external_asset_evidence"]), f"external asset evidence mismatch for {backend}")
        _fail(not set(record["asset_ids"]).intersection(record["external_asset_ids"]), "asset is both packaged and external")
        for asset_id in record["asset_ids"] + record["external_asset_ids"]:
            _fail(asset_id in assets, f"unknown package asset {asset_id}")
        _unique([item["asset_id"] for item in record["asset_payloads"]], f"asset payloads for {backend}")
        for item in record["asset_payloads"]:
            _fail(item["digest"] == assets[item["asset_id"]]["digest"], f"packaged asset digest mismatch for {item['asset_id']}")
            _fail(item["path"] not in expected_payload, f"duplicate package payload path {item['path']}")
            expected_payload[item["path"]] = item["digest"]
        for item in record["package_metadata"]:
            _fail(item["path"] not in expected_payload, f"duplicate package payload path {item['path']}")
            expected_payload[item["path"]] = item["digest"]
        actual_payload = {item["path"]: item["digest"] for item in record["payload_entries"]}
        _fail(len(actual_payload) == len(record["payload_entries"]), f"duplicate payload entry for {backend}")
        _fail(actual_payload == expected_payload, f"package payload coverage mismatch for {backend}")
        for asset_id in record["asset_ids"] + record["external_asset_ids"]:
            _fail(asset_id in assets, f"unknown package asset {asset_id}")
        for asset_id in record["asset_ids"]:
            _fail(backend != "amd" or assets[asset_id]["amd_use"]["allowed"], f"AMD use denied for {asset_id}")
            _fail(assets[asset_id]["redistribution"]["allowed"], f"redistribution denied for {asset_id}")
    for record in data["build_records"]:
        for replacement in record["dependency_replacements"]:
            _fail(replacement["consumer"] in index, f"unknown dependency consumer {replacement['consumer']}")
            if "asset_id" in replacement:
                _fail(replacement["asset_id"] in assets, f"unknown dependency asset {replacement['asset_id']}")
            package = packages.get(record["backend"])
            _fail(package is not None, f"missing package for dependency {replacement['to']}")
            if replacement["disposition"] == "debian":
                _fail(replacement["to"] in package["debian_dependencies"], f"missing Debian dependency {replacement['to']}")
            else:
                _fail(replacement["to"] not in package["debian_dependencies"], f"unexpected Debian dependency {replacement['to']}")
    if full_parity:
        _fail(set(packages) == {"amd", "nvidia"}, "full parity requires current AMD and NVIDIA packages")
        for artifact in manifest_artifacts.values():
            owner = index[artifact["component_id"]]
            _fail(owner["validation_status"] == "passed", f"unpassed installed artifact {artifact['path']}")


def validate_ledger(data: dict[str, Any], full_parity: bool = False, schema_path: Path = SCHEMA_PATH) -> None:
    _check_finite(data)
    schema = json.loads(schema_path.read_text())
    try:
        Draft202012Validator(schema).validate(data)
    except ValidationError as error:
        raise ParityError(str(error)) from error
    nodes = list(_components(data["components"]))
    ids = [node["id"] for node in nodes]
    _unique(ids, "component IDs")
    index = {node["id"]: node for node in nodes}
    _dependency_graph(index)
    leaves = _leaves(data)
    baseline_backends: dict[str, set[str]] = {}
    baseline_ids = [item["id"] for item in data["baseline_items"]]
    _unique(baseline_ids, "baseline IDs")
    baseline_components = set()
    for item in data["baseline_items"]:
        component = index.get(item["component_id"])
        _fail(component is not None and component["node_type"] == "leaf", f"baseline references unknown/non-leaf {item['component_id']}")
        _fail(item["component_id"] not in baseline_components, f"multiple baseline dispositions for {item['component_id']}")
        baseline_components.add(item["component_id"])
        baseline_backends[component["id"]] = set(item["backend_scope"])
        _fail(component["applicability_evidence"]["platform_scope"] == item["platform_scope"], f"baseline platform mismatch for {component['id']}")
        expected = {
            "in-scope": ("portable", "applicable"),
            "out-of-scope": ("portable", "not-applicable"),
            "nvidia-only": ("nvidia-only", "applicable"),
        }[item["evaluation_applicability"]]
        _fail((component["portability"], component["applicability"]) == expected, f"baseline applicability mismatch for {component['id']}")
        _fail(set(component["required_backends"]) == set(item["backend_scope"]), f"declared backend scope mismatch for {component['id']}")
        if item["evaluation_applicability"] == "in-scope":
            _fail(set(item["backend_scope"]) == {"amd", "nvidia"}, f"portable baseline lacks CUDA regression scope for {component['id']}")
    for component in leaves:
        if component["id"] not in baseline_components:
            _fail("reviewed_addition" in component, f"unreviewed AMD addition {component['id']}")
    for manifest in data["install_manifests"]:
        for artifact in manifest["artifacts"]:
            _fail(artifact["component_id"] in index, f"manifest references unknown component {artifact['component_id']}")
    for record in data["build_records"]:
        _fail(record["source_commit"] == data["evaluation_commit"], "stale build record")
        for component_id in record["component_ids"]:
            _fail(component_id in index and index[component_id]["node_type"] == "leaf", f"invalid build component {component_id}")
    assets = {}
    for component in leaves:
        for asset in component["assets"]:
            _fail(asset["id"] not in assets, f"duplicate asset ID {asset['id']}")
            assets[asset["id"]] = asset
    baseline_run_list = data["baseline_runs"]
    _unique([run["run_id"] for run in baseline_run_list], "baseline run IDs")
    baseline_runs = {run["run_id"]: run for run in baseline_run_list}
    _check_packages(data, index, assets, baseline_backends, full_parity)
    for component in leaves:
        _check_unique_leaf_test_ids(component)
        behavior_ids = {behavior["id"] for behavior in component["behaviors"]}
        _fail(len(behavior_ids) == len(component["behaviors"]), f"duplicate behavior ID for {component['id']}")
        for run in component["validation_runs"]:
            _check_test_results(run, data["evaluation_commit"], behavior_ids)
        if component["validation_status"] == "passed":
            for run in component["validation_runs"]:
                _fail(all(test["outcome"] == "passed" for test in run["test_results"]), f"failed current evidence for {component['id']}")
        for behavior in component["behaviors"]:
            _check_behavior(component, behavior, assets, baseline_backends, baseline_runs)
        if component["portability"] == "nvidia-only":
            criterion = component["applicability_evidence"].get("criterion")
            _fail(criterion in NVIDIA_ONLY_CRITERIA, f"invalid NVIDIA-only criterion for {component['id']}")
            negative_ids = set(component["applicability_evidence"]["negative_test_ids"])
            _fail(negative_ids.issubset(_passing_test_ids(component["validation_runs"], "amd", evidence_role="negative")), f"missing NVIDIA-only negative evidence for {component['id']}")
        if component["applicability"] == "not-applicable":
            evidence = component["applicability_evidence"]
            _fail(len(set(evidence.get("reviewers", []))) == 2, f"unreviewed exclusion for {component['id']}")
            negative_ids = set(evidence["negative_test_ids"])
            _fail(negative_ids and negative_ids.issubset(_passing_test_ids(component["validation_runs"], "amd", evidence_role="negative")), f"missing exclusion evidence for {component['id']}")
    for component in nodes:
        _check_group_summary(component, baseline_backends)
    for component in nodes:
        if _effective_validation(component) == "passed":
            for dependency_id in component["depends_on"]:
                dependency = index[dependency_id]
                details = component.get("dependency_kinds", {}).get(dependency_id, {"kind": "build"})
                if details["kind"] == "negative-evidence":
                    runs = _all_validation_runs(dependency)
                    _fail(set(dependency["applicability_evidence"]["negative_test_ids"]).issubset(_passing_test_ids(runs, "amd", evidence_role="negative")), f"missing negative dependency evidence for {dependency_id}")
                    continue
                _fail(_effective_implementation(dependency) == "implemented", f"unimplemented dependency {dependency_id}")
                _fail(_effective_validation(dependency) == "passed", f"unpassed dependency {dependency_id}")
                backends = {details["backend"]} if "backend" in details else _positive_backends(component, baseline_backends)
                for backend in backends:
                    _fail(backend in _positive_backends(dependency, baseline_backends), f"dependency backend mismatch for {dependency_id}")
                    _fail(bool(_passing_test_ids(_all_validation_runs(dependency), backend)), f"missing positive {backend} dependency evidence for {dependency_id}")
    if full_parity:
        for component in leaves:
            if any(behavior["validation_status"] == "blocked-external" for behavior in component["behaviors"]):
                raise ParityError(f"external blocker in {component['id']}")
            if component["portability"] == "portable" and component["applicability"] == "applicable":
                _fail(component["validation_status"] == "passed", f"unpassed portable component {component['id']}")
                for behavior in component["behaviors"]:
                    _fail(behavior["validation_status"] == "passed", f"unpassed behavior in {component['id']}")
        acceptance = data["acceptance_stress"]
        component = index.get(acceptance["component_id"])
        _fail(component is not None and component["node_type"] == "leaf", "invalid acceptance stress owner")
        behavior = next((item for item in component["behaviors"] if item["id"] == acceptance["behavior_id"]), None)
        _fail(behavior is not None and behavior["kind"] == "workflow" and behavior.get("stress_required"), "invalid acceptance stress behavior")
        _fail(bool(_passing_test_ids(component["validation_runs"], "amd", behavior["id"], "stress")), "missing canonical full-acceptance stress evidence")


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
