#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path, PurePosixPath
from typing import Any, Iterator

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "docs/design/rocm-parity.schema.json"
CATALOG_RELPATH = "docs/design/rocm-baseline.catalog.json"
NVIDIA_ONLY_CRITERIA = {"dla", "jetson-nvrm", "jetson-nvsci", "nvlink", "rivermax", "cuda-binary", "tensorrt-binary"}
INVENTORY_CATEGORIES = {"target", "gitlink", "release", "symbol", "factory", "api", "sample", "workflow", "url", "container"}
PR_ORDER = {name: index for index, name in enumerate(("0", "0A", "1", "2A", "2B", "2C", "2D", "3", "4", "5", "6", "7", "8", "9", "9A", "10", "11", "12", "13"))}
RESOURCE_METRICS = ("host_bytes", "device_bytes", "live_pools", "mappings")
MUTABLE_REVISIONS = {"main", "master", "latest", "head", "develop", "none", "unknown", "n/a"}
AMD_FORBIDDEN_LIBRARIES = ("libcuda.so", "libcudart", "libnvinfer", "libnvonnxparser", "libnvparsers", "libnvidia-", "libtorch_cuda")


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


def _dependency_graph(index: dict[str, dict[str, Any]], prs: dict[str, Any]) -> None:
    for node in index.values():
        _fail(node["owner_pr"] in prs, f"unknown owner PR {node['owner_pr']}")
        _fail(set(node.get("dependency_kinds", {})).issubset(node["depends_on"]), f"unknown dependency detail for {node['id']}")
        for dependency_id in node["depends_on"]:
            _fail(dependency_id in index, f"unknown dependency {dependency_id}")
            _fail(prs[index[dependency_id]["owner_pr"]]["order"] <= prs[node["owner_pr"]]["order"], f"later-PR dependency {dependency_id} for {node['id']}")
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


def _check_catalog(data: dict[str, Any], index: dict[str, dict[str, Any]]) -> tuple[dict[str, set[str]], dict[tuple[str, str], Any]]:
    catalog = data["baseline_catalog"]
    _fail(catalog["evaluation_commit"] == data["evaluation_commit"], "catalog commit mismatch")
    canonical = {key: value for key, value in catalog.items() if key != "catalog_digest"}
    _fail(catalog["catalog_digest"] == _digest(canonical), "baseline catalog digest mismatch")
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
        _fail(item["origin"] == record["origin"] and item["digest"] == record["digest"], f"inventory provenance mismatch for {item['id']}")
        baseline_backends.setdefault(component["id"], set()).update(item["backend_scope"])
        _fail(component["applicability_evidence"]["platform_scope"] == item["platform_scope"], f"baseline platform mismatch for {component['id']}")
        expected = {"in-scope": ("portable", "applicable"), "out-of-scope": ("portable", "not-applicable"), "nvidia-only": ("nvidia-only", "applicable")}[item["evaluation_applicability"]]
        _fail((component["portability"], component["applicability"]) == expected, f"baseline applicability mismatch for {component['id']}")
        _fail(set(component["required_backends"]) == set(item["backend_scope"]), f"declared backend scope mismatch for {component['id']}")
        if item["evaluation_applicability"] == "in-scope":
            _fail(set(item["backend_scope"]) == {"amd", "nvidia"}, f"portable baseline lacks CUDA regression scope for {component['id']}")
    for component in _leaves(data):
        if component["id"] not in baseline_backends:
            _fail("reviewed_addition" in component, f"unreviewed AMD addition {component['id']}")
    behavior_records = catalog["behaviors"]
    keys = [(record["component_id"], record["behavior_id"]) for record in behavior_records]
    _fail(len(keys) == len(set(keys)), "duplicate catalog behavior")
    behavior_map = dict(zip(keys, behavior_records))
    for component in _leaves(data):
        expected_keys = {key for key in behavior_map if key[0] == component["id"]}
        actual_keys = {(component["id"], behavior["id"]) for behavior in component["behaviors"]}
        _fail(actual_keys == expected_keys, f"behavior catalog coverage mismatch for {component['id']}")
        for behavior in component["behaviors"]:
            record = behavior_map[(component["id"], behavior["id"])]
            for field in ("kind", "numerical_profile", "required_asset_ids"):
                _fail(behavior[field] == record[field], f"catalog {field} mismatch for {component['id']}:{behavior['id']}")
            _fail(component["validation_profile"]["required_run_kinds"] == record["required_run_kinds"], f"catalog run-kind mismatch for {component['id']}")
            _fail(behavior.get("performance_required", False) == record["performance_required"], f"catalog performance requirement mismatch for {behavior['id']}")
            _fail(behavior.get("stress_required", False) == record["stress_required"], f"catalog stress requirement mismatch for {behavior['id']}")
            _fail(behavior.get("numerical_classes", []) == record["numerical_classes"], f"catalog class mismatch for {behavior['id']}")
            _fail((component["portability"], component["applicability"]) == (record["portability"], record["applicability"]), f"catalog portability mismatch for {component['id']}")
            if component["portability"] == "nvidia-only":
                _fail(record.get("nvidia_only_criterion") in NVIDIA_ONLY_CRITERIA, f"invalid NVIDIA-only catalog criterion for {component['id']}")
                _fail(component["applicability_evidence"].get("criterion") == record["nvidia_only_criterion"], f"NVIDIA-only criterion mismatch for {component['id']}")
            for field in ("image_operation", "pixel_format", "significant_bits"):
                if field in record or field in behavior:
                    _fail(behavior.get(field) == record.get(field), f"catalog {field} mismatch for {behavior['id']}")
    prs = {}
    _unique([record["id"] for record in catalog["prs"]], "catalog PR IDs")
    for record in catalog["prs"]:
        _fail(record["id"] in PR_ORDER, f"unknown catalog PR {record['id']}")
        prs[record["id"]] = {"order": PR_ORDER[record["id"]], "depends_on": record["depends_on"]}
    for pr_id, record in prs.items():
        for dependency in record["depends_on"]:
            _fail(dependency in prs and prs[dependency]["order"] < record["order"], f"invalid PR dependency {pr_id}->{dependency}")
    _dependency_graph(index, prs)
    return baseline_backends, behavior_map


def _check_baseline_runs(data: dict[str, Any], platforms: dict[str, Any]) -> dict[str, Any]:
    runs = data["baseline_runs"]
    _unique([run["run_id"] for run in runs], "baseline run IDs")
    result = {}
    for run in runs:
        _fail(run["expected"] == run["passed"] + run["failed"] + run["unverified"], f"baseline count mismatch for {run['run_id']}")
        _fail(run["outcome"] == "passed" and run["failed"] == 0 and run["unverified"] == 0, f"unpassed baseline {run['run_id']}")
        _fail(run["record_digest"] == _digest({key: value for key, value in run.items() if key != "record_digest"}), f"baseline record digest mismatch for {run['run_id']}")
        _fail(run["performance_digest"] == _digest(run["performance"]), f"baseline performance digest mismatch for {run['run_id']}")
        _fail(run["platform_id"] in platforms and platforms[run["platform_id"]]["backend"] == run["backend"], f"baseline platform mismatch for {run['run_id']}")
        perf = run["performance"]
        _fail(math.isclose(perf["throughput"], perf["measured_frames"] / perf["measured_seconds"], rel_tol=1e-6), f"baseline throughput mismatch for {run['run_id']}")
        result[run["run_id"]] = run
    return result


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
                _fail("no_installed_artifact_disposition" in component and "test-fixture" in run["input_digests"], f"missing fixture identity for {test['test_id']}")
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


def _check_unique_leaf_test_ids(component: dict[str, Any]) -> None:
    seen: set[tuple[str, str]] = set()
    for run in component["validation_runs"]:
        for test in run["test_results"]:
            key = (run["backend"], test["test_id"])
            _fail(key not in seen, f"duplicate or contradictory test evidence for {key}")
            seen.add(key)


def numerical_policy(profile: str, metric: str, datatype: str, behavior: dict[str, Any] | None = None) -> dict[str, Any]:
    behavior = behavior or {}
    common = {"units": "percentage-point", "aggregation": "max-absolute-difference", "comparator": "absolute-difference-v1", "comparator_version": "1", "minimum_samples": 1}
    if profile == "tensor" and metric == "elementwise-error":
        tolerances = {"FP32": (1e-5, 1e-4), "FP16": (1e-3, 1e-2)}.get(datatype)
        _fail(tolerances is not None, f"unknown tensor datatype {datatype}")
        atol, rtol = tolerances
        threshold = {"atol": atol, "rtol": rtol, "max_normalized_error": 1}
        common.update(units="normalized-error", aggregation="max-normalized-element-error", comparator="paired-element-v1")
    elif profile == "image" and metric == "pixel-max-abs-error":
        operation = behavior.get("image_operation")
        significant_bits = behavior.get("significant_bits", 8)
        _fail(operation in {"lossless", "color-conversion", "resize"}, "missing image operation policy")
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
    identity = {"profile": profile, "metric": metric, "datatype": datatype, "threshold": threshold, "behavior": {key: behavior.get(key) for key in ("image_operation", "pixel_format", "significant_bits")}}
    return {"name": f"deepstream-rocm-{profile}-{metric}", "version": "1", "digest": _digest(identity), "threshold": threshold, **common}


def _required_oracles(behavior: dict[str, Any], catalog_record: dict[str, Any]) -> set[tuple[str, str]]:
    profile = behavior["numerical_profile"]
    if profile in {"codec", "audio", "other"}:
        return {(record["metric"], record["scope"]) for record in catalog_record.get("specialized_oracles", [])}
    if profile == "tensor":
        return {("elementwise-error", "per-element")}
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


def _check_numerical(component: dict[str, Any], behavior: dict[str, Any], catalog_record: dict[str, Any], baseline_runs: dict[str, Any], current_runs: dict[str, Any]) -> None:
    oracles = behavior.get("oracles", [])
    actual = [(oracle["metric"], oracle["scope"]) for oracle in oracles]
    _fail(len(actual) == len(set(actual)), f"duplicate numerical oracle for {behavior['id']}")
    _fail(set(actual) == _required_oracles(behavior, catalog_record), f"incomplete numerical coverage for {behavior['id']}")
    specialized = {(record["metric"], record["scope"]): record for record in catalog_record.get("specialized_oracles", [])}
    for oracle in oracles:
        profile = behavior["numerical_profile"]
        key = (oracle["metric"], oracle["scope"])
        if profile in {"codec", "audio", "other"}:
            spec = specialized[key]
            policy = {"name": "catalog-specialized-numerical-policy", "version": "1", "digest": _digest(spec), "threshold": spec["threshold"], "minimum_samples": spec["minimum_samples"]}
            for field in ("units", "aggregation", "comparator", "comparator_version", "binding_datatype"):
                _fail(oracle[field] == spec[field], f"specialized policy {field} mismatch for {behavior['id']}")
        else:
            policy = numerical_policy(profile, oracle["metric"], oracle["binding_datatype"], behavior)
            for field in ("units", "aggregation", "comparator", "comparator_version"):
                _fail(oracle[field] == policy[field], f"numerical policy {field} mismatch for {behavior['id']}")
        _fail(oracle["policy"] == {key: policy[key] for key in ("name", "version", "digest")}, f"unknown numerical policy for {behavior['id']}")
        _fail(oracle["policy_threshold"] == policy["threshold"], f"policy threshold mismatch for {behavior['id']}")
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
        threshold = oracle["threshold"]
        if threshold != oracle["policy_threshold"]:
            approval = oracle.get("relaxation_approval", {})
            _fail(len(set(approval.get("reviewers", []))) == 2 and bool(approval.get("distributional_evidence")), f"unapproved numerical relaxation for {behavior['id']}")
        _fail(measured["sample_count"] == oracle["sample_count"] and oracle["sample_count"] >= policy["minimum_samples"], f"oracle sample count mismatch for {behavior['id']}")
        value = measured["value"]
        if oracle["metric"] == "ID-switches-relative-increase":
            counts = oracle.get("tracker_counts")
            _fail(counts is not None, f"missing tracker switch counts for {behavior['id']}")
            cuda, amd = counts["cuda_switches"], counts["amd_switches"]
            _fail(cuda != 0 or amd == 0, f"zero-baseline tracker switches for {behavior['id']}")
            expected = (amd - cuda) / max(1, cuda)
            _fail(math.isclose(value, expected, rel_tol=1e-9, abs_tol=1e-12), f"tracker switch arithmetic mismatch for {behavior['id']}")
            _fail(expected <= threshold["max_error"], f"tracker switch regression for {behavior['id']}")
            continue
        if any(key in threshold for key in ("max_error", "max_value", "max_normalized_error")):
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


def _check_performance(component: dict[str, Any], behavior: dict[str, Any], run: dict[str, Any], baseline_runs: dict[str, Any], policies: list[dict[str, Any]]) -> None:
    behavior_id = behavior["id"]
    perf = run["performance"]
    policy = _workload_policy(policies, component["id"], behavior_id)["performance"]
    _fail(perf["minimum_latency_samples"] == policy["minimum_latency_samples"], f"performance sample policy mismatch for {behavior_id}")
    _fail(perf["budget"] == policy["budget"], f"performance budget policy mismatch for {behavior_id}")
    baseline = perf["baseline"]
    reference = baseline_runs.get(baseline["run_id"])
    _fail(reference is not None, f"unknown performance baseline for {behavior_id}")
    _fail(reference["backend"] == run["backend"] == baseline["backend"], f"performance backend mismatch for {behavior_id}")
    _fail(reference["source_commit"] == baseline["commit"], f"performance baseline commit mismatch for {behavior_id}")
    _fail(reference["performance_digest"] == baseline["digest"], f"performance baseline digest mismatch for {behavior_id}")
    _fail(reference["hardware_config_digest"] == baseline["hardware_config_digest"] == run["hardware_config_digest"], f"performance hardware mismatch for {behavior_id}")
    _fail(reference["toolchain_digest"] == baseline["toolchain_digest"] == run["toolchain_digest"], f"performance toolchain mismatch for {behavior_id}")
    baseline_perf = reference["performance"]
    _fail(baseline_perf["throughput"] == baseline["throughput"], f"baseline throughput identity mismatch for {behavior_id}")
    _fail(reference["workload_digest"] == run["workload_digests"][behavior_id], f"performance workload mismatch for {behavior_id}")
    _fail(reference["configuration_digest"] == run["configuration_digest"] and reference["input_digests"] == run["input_digests"], f"performance input/config mismatch for {behavior_id}")
    _fail(set(baseline_perf["source_ids"]) == set(perf["per_stream"]), f"performance stream mismatch for {behavior_id}")
    for field in ("throughput_unit", "latency_start", "latency_end", "percentile_algorithm", "profiler_digest"):
        _fail(perf[field] == baseline_perf[field], f"performance protocol mismatch for {behavior_id}:{field}")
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
    _fail(baseline_perf["throughput"] / results["throughput"] <= perf["budget"]["max_regression_ratio"], f"performance regression for {behavior_id}")
    for metric in ("peak_host_bytes", "peak_device_bytes", "retained_host_bytes", "retained_device_bytes"):
        _fail(sum(record[metric] for record in perf["memory_records"]) == results[metric], f"memory observation mismatch for {behavior_id}:{metric}")
    for record in perf["memory_records"]:
        _fail(record["retained_host_bytes"] <= record["peak_host_bytes"] and record["retained_device_bytes"] <= record["peak_device_bytes"], f"retained memory exceeds peak for {behavior_id}")
    for key, budget in (("retained_host_bytes", "max_host_bytes"), ("retained_device_bytes", "max_device_bytes"), ("peak_host_bytes", "max_peak_host_bytes"), ("peak_device_bytes", "max_peak_device_bytes")):
        _fail(results[key] <= perf["budget"][budget], f"memory budget missed for {behavior_id}:{key}")


def _check_stress(component: dict[str, Any], behavior: dict[str, Any], run: dict[str, Any], policies: list[dict[str, Any]]) -> None:
    behavior_id = behavior["id"]
    stress = run["stress"]
    policy = _workload_policy(policies, component["id"], behavior_id)["stress"]
    _fail(stress["outcome"] == "passed", f"unpassed stress evidence for {behavior_id}")
    _fail(stress["duration_seconds"] >= 7200, f"short stress run for {behavior_id}")
    _fail(stress["dynamic_cycles"] == 100 and stress["restarts"] == 100, f"incomplete stress cycles for {behavior_id}")
    for field in ("restart_frame_deltas", "max_quiescence_seconds", "final_live_object_budget", "final_fd_budget", "plateau_start_restart", "plateau_max_growth", "max_growth_slopes_per_hour"):
        _fail(stress[field] == policy[field], f"stress policy mismatch for {behavior_id}:{field}")
    sources = set(stress["source_progress"])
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
        if index:
            previous = checkpoints[index - 1]
            _fail(point["elapsed_seconds"] > previous["elapsed_seconds"] and point["cycle"] > previous["cycle"], f"checkpoint ordering for {behavior_id}")
            _fail(point["elapsed_seconds"] - previous["elapsed_seconds"] <= policy["max_progress_interval_seconds"], f"stalled stress interval for {behavior_id}")
            _fail(all(point["source_progress"][source] > previous["source_progress"][source] for source in sources), f"stalled source checkpoint for {behavior_id}")
    for record in cycles:
        point = checkpoints[record["cycle"]]
        _fail(record["fresh"], f"stale output after re-add for {behavior_id}")
        _fail(set(record["source_progress"]) == sources and all(record["source_progress"][source] > 0 for source in sources), f"cycle source mismatch for {behavior_id}")
        _fail(record["elapsed_seconds"] == point["elapsed_seconds"] and record["cumulative_progress"] == point["source_progress"], f"cycle checkpoint mismatch for {behavior_id}")
    for record in restarts:
        point = checkpoints[record["restart"]]
        _fail(record["source_progress"] == stress["restart_frame_deltas"], f"restart frame deltas for {behavior_id}")
        _fail(record["quiescence_seconds"] <= stress["max_quiescence_seconds"], f"quiescence timeout for {behavior_id}")
        _fail(record["elapsed_seconds"] == point["elapsed_seconds"] and record["cumulative_progress"] == point["source_progress"], f"restart checkpoint mismatch for {behavior_id}")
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


def _check_behavior(component: dict[str, Any], behavior: dict[str, Any], assets: dict[str, Any], baseline_backends: dict[str, set[str]], baseline_runs: dict[str, Any], current_runs: dict[str, Any], catalog_record: dict[str, Any], policies: list[dict[str, Any]]) -> None:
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
    kinds = set(catalog_record["required_run_kinds"])
    if behavior["kind"] == "workflow":
        kinds.update({"integration", "end-to-end", "performance"})
    if behavior.get("performance_required"):
        kinds.add("performance")
    if behavior.get("stress_required"):
        kinds.add("stress")
    for backend in sorted(_required_backends(component, baseline_backends)):
        _fail(set(behavior["expected_test_ids"]).issubset(_passing_test_ids(component["validation_runs"], backend, behavior["id"])), f"missing expected {backend} passing evidence for {behavior_id}")
        for kind in sorted(kinds):
            _fail(bool(_passing_test_ids(component["validation_runs"], backend, behavior["id"], kind)), f"missing {backend} {kind} evidence for {behavior_id}")
    for run in component["validation_runs"]:
        if any(behavior["id"] in test["behavior_ids"] for test in run["test_results"]):
            for asset_id in behavior["required_asset_ids"]:
                _fail(run["input_digests"].get(asset_id) == assets[asset_id]["digest"], f"validation input asset mismatch for {behavior_id}:{asset_id}")
    if behavior["numerical_profile"] != "non-numerical":
        _check_numerical(component, behavior, catalog_record, baseline_runs, current_runs)
    for run in component["validation_runs"]:
        if not any(behavior["id"] in test["behavior_ids"] for test in run["test_results"]):
            continue
        if run["kind"] == "performance":
            _check_performance(component, behavior, run, baseline_runs, policies)
        elif run["kind"] == "stress":
            _check_stress(component, behavior, run, policies)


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


def _check_packages(data: dict[str, Any], index: dict[str, dict[str, Any]], assets: dict[str, Any], baseline_backends: dict[str, set[str]], full_parity: bool) -> None:
    manifests = {manifest["backend"]: manifest for manifest in data["install_manifests"]}
    _fail(len(manifests) == 2 and set(manifests) == {"amd", "nvidia"}, "install manifests must be backend unique")
    packages = {record["backend"]: record for record in data["package_records"]}
    _fail(len(packages) == len(data["package_records"]), "duplicate backend package records")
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
            manifest_artifacts[key] = artifact
        for link in manifest["symlinks"]:
            _relative_path(link["path"], "install symlink")
            _relative_path(link["target"], "install symlink target")
    acceptance = data["acceptance_run"]
    for record in data["build_records"]:
        _fail(record["source_commit"] == data["evaluation_commit"] and record["acceptance_run_id"] == acceptance["id"], "stale/unbound build record")
        _fail(record["source_digest"] == data["baseline_catalog"]["source_tree_digest"], "build source digest mismatch")
        for component_id in record["component_ids"]:
            _fail(component_id in index and index[component_id]["node_type"] == "leaf", f"invalid build component {component_id}")
        for dependency in record["elf_dependencies"]:
            _relative_path(dependency["artifact_path"], "ELF owner")
            _relative_path(dependency["resolved_path"], "ELF dependency")
            _fail(dependency["artifact_path"] in record["artifact_digests"], "ELF dependency owner mismatch")
            if record["backend"] == "amd":
                _fail(not any(token in dependency["needed"] for token in AMD_FORBIDDEN_LIBRARIES), f"NVIDIA runtime dependency {dependency['needed']}")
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
    expected_debian = {"amd": set(), "nvidia": set()}
    for record in data["build_records"]:
        package = packages.get(record["backend"])
        _fail(package is not None, f"missing package for build {record['backend']}")
        dependencies = record["elf_dependencies"]
        replacements = record["dependency_replacements"]
        runtime_names = {dependency["needed"] for dependency in dependencies}
        build_only_names = {replacement["from"] for replacement in replacements if replacement["disposition"] == "build-only"}
        _fail(set(replacement["from"] for replacement in replacements) == runtime_names | build_only_names, f"dependency replacement coverage mismatch for {record['backend']}")
        for replacement in replacements:
            _fail(replacement["consumer"] in index, f"unknown dependency consumer {replacement['consumer']}")
            _fail(replacement["revision"].strip().lower() not in MUTABLE_REVISIONS, f"mutable dependency revision {replacement['revision']}")
            disposition = replacement["disposition"]
            if disposition == "debian":
                expected_debian[record["backend"]].add(replacement["to"])
            elif disposition == "bundled-runtime":
                _fail("digest" in replacement, f"missing bundled dependency digest {replacement['to']}")
                _fail(any(item["path"] == replacement["destination"] and item["digest"] == replacement["digest"] for item in package["payload_entries"]), f"missing bundled payload {replacement['destination']}")
                if "asset_id" in replacement:
                    asset = assets.get(replacement["asset_id"])
                    _fail(asset is not None, f"unknown dependency asset {replacement['asset_id']}")
                    _fail(record["backend"] != "amd" or asset["amd_use"]["allowed"], f"AMD use denied for {replacement['asset_id']}")
                    _fail(asset["redistribution"]["allowed"], f"redistribution denied for {replacement['asset_id']}")
            elif disposition in {"external-runtime", "system-runtime"}:
                evidence = replacement.get("external_evidence")
                _fail(evidence is not None and evidence["digest"] == replacement.get("digest"), f"missing external runtime evidence {replacement['to']}")
            else:
                _fail(replacement["from"] not in runtime_names, f"runtime dependency marked build-only {replacement['to']}")
                _fail("digest" in replacement, f"missing build dependency digest {replacement['to']}")
                if "asset_id" in replacement:
                    _fail(replacement["asset_id"] in assets, f"unknown dependency asset {replacement['asset_id']}")
    for record in data["package_records"]:
        backend = record["backend"]
        _fail(record["source_commit"] == data["evaluation_commit"], "stale package record")
        manifest = next((item for item in data["install_manifests"] if item["id"] == record["install_manifest_id"]), None)
        _fail(manifest is not None and manifest["backend"] == backend, "package manifest/backend mismatch")
        for field in ("digest", "runtime_name", "runtime_version", "gpu_architecture", "toolchain"):
            _fail(record["manifest_digest" if field == "digest" else field] == manifest[field], f"package metadata mismatch for {backend}:{field}")
        _fail(set(record["debian_dependencies"]) == expected_debian[backend], f"Debian dependency closure mismatch for {backend}")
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
        _fail(not set(record["asset_ids"]).intersection(record["external_asset_ids"]), "asset is both packaged and external")
        for asset_id in record["asset_ids"] + record["external_asset_ids"]:
            _fail(asset_id in assets, f"unknown package asset {asset_id}")
        _unique([item["asset_id"] for item in record["asset_payloads"]], f"asset payloads for {backend}")
        for item in record["asset_payloads"]:
            _relative_path(item["path"], "asset payload")
            _fail(item["digest"] == assets[item["asset_id"]]["digest"], f"packaged asset digest mismatch for {item['asset_id']}")
            _fail(item["path"] not in expected_payload, f"duplicate package payload path {item['path']}")
            expected_payload[item["path"]] = item["digest"]
        for item in record["package_metadata"]:
            _relative_path(item["path"], "package metadata")
            _fail(item["path"] not in expected_payload, f"duplicate package payload path {item['path']}")
            expected_payload[item["path"]] = item["digest"]
        actual_payload = {item["path"]: item["digest"] for item in record["payload_entries"]}
        _fail(len(actual_payload) == len(record["payload_entries"]), f"duplicate payload entry for {backend}")
        for path in actual_payload:
            _relative_path(path, "package payload")
        _fail(actual_payload == expected_payload, f"package payload coverage mismatch for {backend}")
        for asset_id in record["asset_ids"]:
            _fail(backend != "amd" or assets[asset_id]["amd_use"]["allowed"], f"AMD use denied for {asset_id}")
            _fail(assets[asset_id]["redistribution"]["allowed"], f"redistribution denied for {asset_id}")
    if full_parity:
        _fail(set(packages) == {"amd", "nvidia"}, "full parity requires current AMD and NVIDIA packages")
        for artifact in manifest_artifacts.values():
            _fail(index[artifact["component_id"]]["validation_status"] == "passed", f"unpassed installed artifact {artifact['path']}")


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
    payload = b"".join(entry["raw"] for entry in entries if entry["path"] != CATALOG_RELPATH)
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def _verify_repository_catalog(data: dict[str, Any]) -> None:
    repository = Path(data["acceptance_run"]["repository_root"])
    _fail(repository.is_dir(), "acceptance repository root is unavailable")
    commit = _git(repository, "rev-parse", "HEAD").decode().strip()
    _fail(commit == data["evaluation_commit"], "acceptance checkout commit mismatch")
    _fail(_git(repository, "status", "--porcelain") == b"", "acceptance checkout is not clean")
    entries = _repository_entries(repository, commit)
    _fail(data["baseline_catalog"]["source_tree_digest"] == _source_tree_digest(entries), "acceptance source tree digest mismatch")
    template_path = repository / CATALOG_RELPATH
    _fail(template_path.is_file(), "independent baseline catalog is missing")
    template = json.loads(template_path.read_text())
    generated = {key: value for key, value in data["baseline_catalog"].items() if key not in {"evaluation_commit", "source_tree_digest", "catalog_digest"}}
    _fail(generated == template, "independent baseline catalog mismatch")
    records = data["baseline_catalog"]["records"]
    targets = {record["origin"].removeprefix("git:"): record for record in records if record["category"] == "target"}
    gitlinks = {record["origin"].removeprefix("git:"): record for record in records if record["category"] == "gitlink"}
    expected_targets = {entry["path"]: entry for entry in entries if entry["type"] == "blob" and entry["path"] != CATALOG_RELPATH}
    expected_gitlinks = {entry["path"]: entry for entry in entries if entry["type"] == "commit"}
    _fail(set(targets) == set(expected_targets), "repository target coverage mismatch")
    _fail(set(gitlinks) == set(expected_gitlinks), "repository gitlink coverage mismatch")
    for path, entry in expected_targets.items():
        content = _git(repository, "show", f"{commit}:{path}")
        expected_digest = "sha256:" + hashlib.sha256(content).hexdigest()
        _fail(targets[path]["digest"] == expected_digest, f"repository target digest mismatch for {path}")
    for path, entry in expected_gitlinks.items():
        expected_digest = _digest({"object": entry["object"], "path": path})
        _fail(gitlinks[path]["digest"] == expected_digest, f"repository gitlink digest mismatch for {path}")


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
    platforms = {platform["id"]: platform for platform in data["evaluation_platforms"]}
    _fail(len(platforms) == 2 and {platform["backend"] for platform in platforms.values()} == {"amd", "nvidia"}, "evaluation platform coverage mismatch")
    baseline_runs = _check_baseline_runs(data, platforms)
    assets = {}
    for component in leaves:
        for asset in component["assets"]:
            _fail(asset["id"] not in assets, f"duplicate asset ID {asset['id']}")
            _fail(asset["revision"].strip().lower() not in MUTABLE_REVISIONS, f"mutable asset revision {asset['revision']}")
            assets[asset["id"]] = asset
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
            _check_test_results(component, run, data["evaluation_commit"], behavior_ids)
            platform = platforms.get(run["platform_id"])
            _fail(platform is not None and platform["backend"] == run["backend"] and platform["gpu"] == run["gpu"], f"validation platform mismatch for {run['run_id']}")
            manifest = manifests.get(run["install_manifest_id"])
            _fail(manifest is not None and manifest["backend"] == run["backend"] and manifest["digest"] == run["manifest_digest"], f"run install mismatch for {run['run_id']}")
            package = packages.get(run["backend"])
            _fail(package is not None and package["package_digest"] == run["package_digest"], f"run package mismatch for {run['run_id']}")
            runtime_field = "rocm" if run["backend"] == "amd" else "cuda"
            _fail(run[runtime_field] == manifest["runtime_version"], f"run toolchain mismatch for {run['run_id']}")
    _check_packages(data, index, assets, baseline_backends, full_parity)
    for component in leaves:
        if component["validation_status"] == "passed":
            for run in component["validation_runs"]:
                _fail(all(test["outcome"] == "passed" for test in run["test_results"]), f"failed current evidence for {component['id']}")
        for behavior in component["behaviors"]:
            _check_behavior(component, behavior, assets, baseline_backends, baseline_runs, current_runs, behavior_map[(component["id"], behavior["id"])], data["baseline_catalog"]["workload_policies"])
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
                runs = _all_validation_runs(dependency)
                _fail(negative_ids.issubset(_passing_test_ids(runs, "amd", evidence_role="negative")), f"missing negative dependency evidence for {dependency_id}")
                for run in runs:
                    for test in run["test_results"]:
                        if test["test_id"] in negative_ids:
                            rejection = test["rejection"]
                            if "configuration_digest" in details:
                                _fail(rejection["configuration_digest"] == details["configuration_digest"], f"negative dependency configuration mismatch for {dependency_id}")
                            if "diagnostic" in details:
                                _fail(rejection["diagnostic"] == details["diagnostic"], f"negative dependency diagnostic mismatch for {dependency_id}")
                continue
            _fail(_effective_implementation(dependency) == "implemented", f"unimplemented dependency {dependency_id}")
            _fail(_effective_validation(dependency) == "passed", f"unpassed dependency {dependency_id}")
            backends = _positive_backends(component, baseline_backends)
            if "backend" in details and details["kind"] == "build":
                backends = {details["backend"]}
            for backend in backends:
                if backend == "amd" and details["kind"] == "runtime":
                    _fail(dependency["portability"] == "portable", f"NVIDIA-only AMD runtime dependency {dependency_id}")
                _fail(backend in _positive_backends(dependency, baseline_backends), f"dependency backend mismatch for {dependency_id}")
                _fail(bool(_passing_test_ids(_all_validation_runs(dependency), backend)), f"missing positive {backend} dependency evidence for {dependency_id}")
    if full_parity:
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
        _fail({"--stage-only", "--skip-deps", "--skip-artifacts", "--package"}.issubset(acceptance["driver_options"]), "unconfined acceptance driver options")
        amd_manifest = next(manifest for manifest in data["install_manifests"] if manifest["backend"] == "amd")
        _fail(acceptance["ds_root"] == amd_manifest["root"], "acceptance install root mismatch")
        for record in data["build_records"]:
            if record["backend"] == "amd":
                _fail(record["sysroot"] == acceptance["deps_root"], "acceptance sysroot mismatch")
        _fail(acceptance["package_closure_digest"] == _digest(data["package_records"]), "acceptance package closure mismatch")
        _fail(acceptance["runtime_closure_digest"] == _digest([record["elf_dependencies"] for record in data["build_records"]]), "acceptance runtime closure mismatch")
        canonical = data["baseline_catalog"]["canonical_acceptance"]
        component = index.get(canonical["component_id"])
        _fail(component is not None and component["node_type"] == "leaf", "invalid canonical acceptance owner")
        behavior = next((item for item in component["behaviors"] if item["id"] == canonical["behavior_id"]), None)
        _fail(behavior is not None and behavior["kind"] == "workflow" and behavior.get("stress_required"), "invalid canonical acceptance behavior")
        policy = _workload_policy(data["baseline_catalog"]["workload_policies"], component["id"], behavior["id"])
        _fail(policy["id"] == canonical["policy_id"], "canonical stress policy mismatch")
        stress_runs = [run for run in component["validation_runs"] if run["backend"] == "amd" and run["kind"] == "stress" and run["workload_digests"].get(behavior["id"]) == canonical["workload_digest"]]
        _fail(bool(stress_runs), "missing canonical full-acceptance stress evidence")
        for run in stress_runs:
            _fail(set(run["stress"]["source_progress"]) == set(canonical["source_ids"]), "canonical stress source mismatch")
        _fail(canonical["nvidia_sanity_test_id"] in _passing_test_ids(component["validation_runs"], "nvidia", behavior["id"], "end-to-end"), "missing canonical NVIDIA source4 sanity")
        containers = data["container_records"]
        _unique([record["image_id"] for record in containers], "container image IDs")
        expected_images = {record["id"] for record in data["baseline_catalog"]["records"] if record["category"] == "container"}
        _fail({record["image_id"] for record in containers} == expected_images, "container inventory coverage mismatch")
        inventory = {record["id"]: record for record in data["baseline_catalog"]["records"]}
        for record in containers:
            run = current_runs.get(record["validation_run_id"])
            _fail(run is not None and run["backend"] == record["backend"], f"container validation mismatch for {record['image_id']}")
            _fail(record["image_digest"] == inventory[record["image_id"]]["digest"], f"container image identity mismatch for {record['image_id']}")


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
