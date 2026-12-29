#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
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


class ParityError(ValueError):
    pass


def _reject_constant(value: str) -> None:
    raise ParityError(f"nonstandard numeric constant {value}")


def _fail(condition: bool, message: str) -> None:
    if not condition:
        raise ParityError(message)


def _components(nodes: list[dict[str, Any]], prefix: str = "") -> Iterator[dict[str, Any]]:
    for node in nodes:
        node["_validation_path"] = f"{prefix}{node['id']}"
        yield node
        yield from _components(node["children"], f"{prefix}{node['id']}/")


def _unique(items: list[str], label: str) -> None:
    _fail(len(items) == len(set(items)), f"duplicate {label}")


def _leaves(data: dict[str, Any]) -> list[dict[str, Any]]:
    return [node for node in _components(data["components"]) if node["node_type"] == "leaf"]


def _check_dependency_graph(index: dict[str, dict[str, Any]]) -> None:
    for node in index.values():
        for dependency_id in node["depends_on"]:
            _fail(dependency_id in index, f"unknown dependency {dependency_id}")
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


def _passing_test_ids(runs: list[dict[str, Any]], backend: str | None = None) -> set[str]:
    result = set()
    for run in runs:
        if backend is not None and run["backend"] != backend:
            continue
        for test in run["test_results"]:
            if (
                test["outcome"] == "passed"
                and test["expected"] == test["passed"]
                and test["failed"] == 0
                and test["unverified"] == 0
            ):
                result.add(test["test_id"])
    return result


def _check_test_results(run: dict[str, Any], evaluation_commit: str) -> None:
    _fail(run["commit"] == evaluation_commit, f"stale validation run at {run['commit']}")
    ids = [test["test_id"] for test in run["test_results"]]
    _unique(ids, f"test IDs in {run['kind']} run")
    for test in run["test_results"]:
        _fail(
            test["expected"] == test["passed"] + test["failed"] + test["unverified"],
            f"invalid test count for {test['test_id']}",
        )
        if test["outcome"] == "passed":
            _fail(
                test["expected"] == test["passed"]
                and test["failed"] == 0
                and test["unverified"] == 0,
                f"passing outcome with incomplete result for {test['test_id']}",
            )
        elif test["outcome"] == "failed":
            _fail(test["failed"] > 0, f"failed outcome without failure for {test['test_id']}")
        else:
            _fail(
                test["unverified"] > 0 and "unverified_reason" in test,
                f"unverified outcome without reason for {test['test_id']}",
            )


def _check_unique_leaf_test_ids(component: dict[str, Any]) -> None:
    seen: set[tuple[str, str]] = set()
    for run in component["validation_runs"]:
        for test in run["test_results"]:
            key = (run["backend"], test["test_id"])
            _fail(key not in seen, f"duplicate or contradictory test evidence for {key}")
            seen.add(key)


def _required_backends(component: dict[str, Any]) -> set[str]:
    required = set(component["required_backends"])
    if component["portability"] == "portable" and component["applicability"] == "applicable":
        required.add("amd")
    return required


def _check_finite(value: Any, path: str = "ledger") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            _check_finite(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _check_finite(item, f"{path}[{index}]")
    elif isinstance(value, float):
        _fail(math.isfinite(value), f"nonfinite number at {path}")


def _check_numerical(behavior: dict[str, Any]) -> None:
    _fail("oracle" in behavior, f"missing oracle for {behavior['id']}")
    oracle = behavior["oracle"]
    _fail(oracle["nan_inf_policy"] != "ignore", f"nonfinite values ignored for {behavior['id']}")
    _fail(
        oracle["threshold"] == oracle["policy_threshold"] or "relaxation_approval" in oracle,
        f"unapproved numerical relaxation for {behavior['id']}",
    )
    measured = oracle["measured"]
    _fail(
        measured["sample_count"] == oracle["sample_count"],
        f"oracle sample count mismatch for {behavior['id']}",
    )
    threshold = oracle["threshold"]
    value = measured["value"]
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
        allowed = threshold.get("atol", 0) + relative
        _fail(value <= allowed, f"absolute/relative tolerance missed for {behavior['id']}")


def _check_performance(run: dict[str, Any], behavior_id: str) -> None:
    perf = run["performance"]
    _fail(
        all(test["outcome"] == "passed" for test in run["test_results"]),
        f"failed test result in performance evidence for {behavior_id}",
    )
    baseline = perf["baseline"]
    _fail(baseline["backend"] == "amd", f"non-AMD performance baseline for {behavior_id}")
    _fail(
        baseline["hardware_config_digest"] == run["hardware_config_digest"],
        f"performance hardware mismatch for {behavior_id}",
    )
    results = perf["results"]
    _fail(
        results["latency_sample_count"] >= perf["minimum_latency_samples"],
        f"insufficient latency samples for {behavior_id}",
    )
    _fail(
        results["p50_seconds"] <= results["p95_seconds"] <= results["p99_seconds"],
        f"unordered percentiles for {behavior_id}",
    )
    ratio = baseline["throughput"] / results["throughput"]
    _fail(ratio <= perf["budget"]["max_regression_ratio"], f"performance regression for {behavior_id}")
    _fail(
        results["retained_host_bytes"] <= perf["budget"]["max_host_bytes"],
        f"host memory budget missed for {behavior_id}",
    )
    _fail(
        results["retained_device_bytes"] <= perf["budget"]["max_device_bytes"],
        f"device memory budget missed for {behavior_id}",
    )
    _fail(
        results["peak_host_bytes"] <= perf["budget"]["max_peak_host_bytes"],
        f"peak host memory budget missed for {behavior_id}",
    )
    _fail(
        results["peak_device_bytes"] <= perf["budget"]["max_peak_device_bytes"],
        f"peak device memory budget missed for {behavior_id}",
    )
    _fail(
        results["retained_host_bytes"] <= results["peak_host_bytes"]
        and results["retained_device_bytes"] <= results["peak_device_bytes"],
        f"retained memory exceeds peak for {behavior_id}",
    )
    _fail(
        sum(stream["frames"] for stream in perf["per_stream"].values()) == perf["measured_frames"],
        f"per-stream frame count mismatch for {behavior_id}",
    )


def _check_stress(run: dict[str, Any], behavior_id: str) -> None:
    stress = run["stress"]
    _fail(stress["outcome"] == "passed", f"unpassed stress evidence for {behavior_id}")
    _fail(
        all(test["outcome"] == "passed" for test in run["test_results"]),
        f"failed test result in stress evidence for {behavior_id}",
    )
    _fail(stress["duration_seconds"] >= 7200, f"short stress run for {behavior_id}")
    _fail(stress["dynamic_cycles"] == 100, f"incomplete dynamic cycles for {behavior_id}")
    _fail(stress["restarts"] == 100, f"incomplete restarts for {behavior_id}")
    _fail(len(stress["source_progress"]) >= 4, f"fewer than four stress sources for {behavior_id}")
    _fail(all(frames > 0 for frames in stress["source_progress"].values()), f"stalled source for {behavior_id}")
    _fail(all(point["quiesced"] for point in stress["checkpoints"]), f"nonquiesced checkpoint for {behavior_id}")
    _fail(
        stress["growth_slope_per_hour"] <= stress["max_growth_slope_per_hour"],
        f"resource growth above budget for {behavior_id}",
    )
    _fail(
        len(stress["cycle_records"]) == stress["dynamic_cycles"],
        f"missing dynamic-cycle records for {behavior_id}",
    )
    _fail(
        len(stress["restart_records"]) == stress["restarts"],
        f"missing restart records for {behavior_id}",
    )
    for record in stress["cycle_records"]:
        _fail(record["fresh"], f"stale output after re-add for {behavior_id}")
        _fail(
            all(frames > 0 for frames in record["source_progress"].values()),
            f"no frames after re-add for {behavior_id}",
        )
    for record in stress["restart_records"]:
        _fail(
            all(frames > 0 for frames in record["source_progress"].values()),
            f"no frames after restart for {behavior_id}",
        )
        _fail(
            record["quiescence_seconds"] <= stress["max_quiescence_seconds"],
            f"quiescence timeout for {behavior_id}",
        )
    final = stress["checkpoints"][-1]
    _fail(
        final["live_objects"] <= stress["final_live_object_budget"],
        f"final live-object budget missed for {behavior_id}",
    )
    _fail(final["fd_count"] <= stress["final_fd_budget"], f"final FD budget missed for {behavior_id}")
    _fail(
        all(point["quiescence_seconds"] <= stress["max_quiescence_seconds"] for point in stress["checkpoints"]),
        f"checkpoint quiescence timeout for {behavior_id}",
    )


def _check_behavior(component: dict[str, Any], behavior: dict[str, Any], assets: dict[str, Any]) -> None:
    behavior_id = f"{component['_validation_path']}:{behavior['id']}"
    for asset_id in behavior["required_asset_ids"]:
        _fail(asset_id in assets, f"unknown asset {asset_id} for {behavior_id}")
        asset = assets[asset_id]
        if not asset["amd_use"]["allowed"]:
            _fail(
                behavior["validation_status"] == "blocked-external" and behavior["blocker"] is not None,
                f"unlicensed AMD asset {asset_id} is not blocked for {behavior_id}",
            )
    if behavior["validation_status"] != "passed":
        return
    _fail(behavior["implementation_status"] == "implemented", f"unimplemented pass for {behavior_id}")
    _fail(behavior["baseline"] not in {"", "unverified", "unknown", "placeholder"}, f"placeholder baseline for {behavior_id}")
    _fail(
        bool(component["source_targets"]) or "source_less_disposition" in component,
        f"missing source/build input for {behavior_id}",
    )
    _fail(behavior["blocker"] is None, f"blocker attached to passing behavior {behavior_id}")
    for backend in _required_backends(component):
        passing = _passing_test_ids(component["validation_runs"], backend)
        _fail(
            set(behavior["expected_test_ids"]).issubset(passing),
            f"missing expected {backend} passing evidence for {behavior_id}",
        )
    if behavior["numerical_profile"] != "non-numerical":
        _check_numerical(behavior)
    if behavior.get("performance_required") or behavior["kind"] == "workflow":
        runs = [run for run in component["validation_runs"] if run["kind"] == "performance" and run["backend"] == "amd"]
        _fail(bool(runs), f"missing AMD performance evidence for {behavior_id}")
        for run in runs:
            _check_performance(run, behavior_id)
    if behavior.get("stress_required"):
        runs = [run for run in component["validation_runs"] if run["kind"] == "stress" and run["backend"] == "amd"]
        _fail(bool(runs), f"missing AMD stress evidence for {behavior_id}")
        for run in runs:
            _check_stress(run, behavior_id)


def _combine_status(statuses: set[str], implementation: bool) -> str:
    if "blocked-external" in statuses:
        return "blocked-external"
    if not implementation and "failed" in statuses:
        return "failed"
    if "unverified" in statuses:
        return "unverified"
    if "failed" in statuses:
        return "failed"
    if implementation and statuses == {"implemented"}:
        return "implemented"
    if implementation and "in-progress" in statuses:
        return "in-progress"
    if implementation:
        return "not-started"
    return "passed"


def _derive_validation(component: dict[str, Any]) -> str:
    if component["node_type"] == "leaf":
        return _combine_status({behavior["validation_status"] for behavior in component["behaviors"]}, False)
    return _combine_status({_derive_validation(child) for child in component["children"]}, False)


def _derive_implementation(component: dict[str, Any]) -> str:
    if component["node_type"] == "leaf":
        return _combine_status({behavior["implementation_status"] for behavior in component["behaviors"]}, True)
    return _combine_status({_derive_implementation(child) for child in component["children"]}, True)


def _effective_validation(component: dict[str, Any]) -> str:
    if component["node_type"] == "leaf":
        return component["validation_status"]
    return component["derived_summary"]["validation_status"]


def _effective_implementation(component: dict[str, Any]) -> str:
    if component["node_type"] == "leaf":
        return component["implementation_status"]
    return component["derived_summary"]["implementation_status"]


def _check_group_summary(component: dict[str, Any]) -> None:
    if component["node_type"] == "leaf":
        expected_validation = _derive_validation(component)
        expected_implementation = _derive_implementation(component)
        _fail(
            component["validation_status"] == expected_validation,
            f"leaf validation mismatch for {component['_validation_path']}",
        )
        _fail(
            component["implementation_status"] == expected_implementation,
            f"leaf implementation mismatch for {component['_validation_path']}",
        )
        return
    _fail(not component["installed_artifacts"], f"group declares artifacts for {component['_validation_path']}")
    children = component["children"]
    child_validations = {_effective_validation(child) for child in children}
    if "failed" in child_validations:
        validation = "failed"
    elif "blocked-external" in child_validations:
        validation = "blocked-external"
    elif "unverified" in child_validations:
        validation = "unverified"
    else:
        validation = "passed"
    child_implementations = {_effective_implementation(child) for child in children}
    if "blocked-external" in child_implementations:
        implementation = "blocked-external"
    elif child_implementations == {"implemented"}:
        implementation = "implemented"
    elif "in-progress" in child_implementations:
        implementation = "in-progress"
    else:
        implementation = "not-started"
    summary = component["derived_summary"]
    _fail(summary["validation_status"] == validation, f"group validation mismatch for {component['_validation_path']}")
    _fail(
        summary["implementation_status"] == implementation,
        f"group implementation mismatch for {component['_validation_path']}",
    )


def _check_packages(
    data: dict[str, Any], index: dict[str, dict[str, Any]], assets: dict[str, Any], full_parity: bool
) -> None:
    manifests = {manifest["id"]: manifest for manifest in data["install_manifests"]}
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
        _fail(
            len(component["installed_artifacts"]) == len(set(component["installed_artifacts"])),
            f"duplicate installed artifact for {component['_validation_path']}",
        )
        if component["validation_status"] == "passed":
            for backend in _required_backends(component):
                for path in component["installed_artifacts"]:
                    _fail((backend, path) in manifest_artifacts, f"missing {backend} artifact {path}")
                    if full_parity:
                        package = next((record for record in data["package_records"] if record["backend"] == backend), None)
                        _fail(package is not None, f"missing {backend} package for {path}")
                        _fail(any(artifact["path"] == path for artifact in package["artifacts"]), f"missing {backend} package artifact {path}")
            if not component["installed_artifacts"]:
                _fail("no_installed_artifact_disposition" in component, f"missing installed artifact for {component['_validation_path']}")
            for backend in _required_backends(component):
                manifest = next(manifest for manifest in data["install_manifests"] if manifest["backend"] == backend)
                matching = [
                    record for record in data["build_records"]
                    if component["id"] in record["component_ids"] and record["backend"] == backend
                ]
                _fail(bool(matching), f"missing {backend} build record for {component['_validation_path']}")
                for record in matching:
                    _fail(record["root"] == manifest["root"], f"build root mismatch for {backend}")
                    _fail(record["install_digest"] == manifest["digest"], f"build install digest mismatch for {backend}")
    packaged_asset_ids = {asset_id for record in data["package_records"] for asset_id in record["asset_ids"]}
    external_asset_ids = {asset_id for record in data["package_records"] for asset_id in record["external_asset_ids"]}
    for run_owner in _leaves(data):
        for behavior in run_owner["behaviors"]:
            for asset_id in behavior["required_asset_ids"]:
                _fail(asset_id in packaged_asset_ids or asset_id in external_asset_ids, f"required asset {asset_id} lacks package disposition")
        if run_owner["validation_status"] != "passed":
            continue
        for run in run_owner["validation_runs"]:
            for path, digest in run["artifact_digests"].items():
                artifact = manifest_artifacts.get((run["backend"], path))
                _fail(artifact is not None and artifact["digest"] == digest, f"artifact digest mismatch for {run['backend']}:{path}")
    for record in data["package_records"]:
        _fail(record["source_commit"] == data["evaluation_commit"], "stale package record")
        manifest = manifests.get(record["install_manifest_id"])
        _fail(manifest is not None, f"unknown install manifest {record['install_manifest_id']}")
        _fail(manifest["backend"] == record["backend"], "package backend mismatch")
        _fail(manifest["digest"] == record["manifest_digest"], "package manifest digest mismatch")
        for artifact in record["artifacts"]:
            component = index[artifact["component_id"]]
            _fail(artifact["path"] in component["installed_artifacts"], f"package artifact not installed: {artifact['path']}")
            manifest_artifact = manifest_artifacts.get((record["backend"], artifact["path"]))
            _fail(manifest_artifact is not None and manifest_artifact["digest"] == artifact["digest"], f"package artifact digest mismatch: {artifact['path']}")
        _fail(not set(record["asset_ids"]).intersection(record["external_asset_ids"]), "asset is both packaged and external")
        for asset_id in record["asset_ids"] + record["external_asset_ids"]:
            _fail(asset_id in assets, f"unknown package asset {asset_id}")
        for asset_id in record["asset_ids"]:
            _fail(assets[asset_id]["amd_use"]["allowed"], f"AMD use denied for {asset_id}")
            _fail(assets[asset_id]["redistribution"]["allowed"], f"redistribution denied for {asset_id}")
    for record in data["build_records"]:
        for replacement in record["dependency_replacements"]:
            _fail(replacement["consumer"] in index, f"unknown dependency consumer {replacement['consumer']}")
            if "asset_id" in replacement:
                _fail(replacement["asset_id"] in assets, f"unknown dependency asset {replacement['asset_id']}")
            package = next((item for item in data["package_records"] if item["backend"] == record["backend"]), None)
            _fail(package is not None, f"missing package for dependency {replacement['to']}")
            if replacement["disposition"] == "debian":
                _fail(replacement["to"] in package["debian_dependencies"], f"missing Debian dependency {replacement['to']}")
            else:
                _fail(replacement["to"] not in package["debian_dependencies"], f"unexpected Debian dependency {replacement['to']}")
    if full_parity:
        backends = {record["backend"] for record in data["package_records"]}
        _fail(backends == {"amd", "nvidia"}, "full parity requires current AMD and NVIDIA packages")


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
    _check_dependency_graph(index)
    leaves = _leaves(data)
    baseline_ids = [item["id"] for item in data["baseline_items"]]
    _unique(baseline_ids, "baseline IDs")
    baseline_component_ids = set()
    for item in data["baseline_items"]:
        _fail(item["component_id"] in index, f"baseline references unknown component {item['component_id']}")
        _fail(index[item["component_id"]]["node_type"] == "leaf", f"baseline references non-leaf {item['component_id']}")
        baseline_component_ids.add(item["component_id"])
    for component in leaves:
        if component["id"] not in baseline_component_ids:
            _fail("reviewed_addition" in component, f"unreviewed AMD addition {component['id']}")
    for manifest in data["install_manifests"]:
        for artifact in manifest["artifacts"]:
            _fail(artifact["component_id"] in index, f"manifest references unknown component {artifact['component_id']}")
    for record in data["build_records"]:
        _fail(record["source_commit"] == data["evaluation_commit"], "stale build record")
        for component_id in record["component_ids"]:
            _fail(component_id in index, f"build record references unknown component {component_id}")
    assets = {}
    for component in leaves:
        for asset in component["assets"]:
            _fail(asset["id"] not in assets, f"duplicate asset ID {asset['id']}")
            assets[asset["id"]] = asset
    _check_packages(data, index, assets, full_parity)
    for run_owner in leaves:
        _check_unique_leaf_test_ids(run_owner)
        for run in run_owner["validation_runs"]:
            _check_test_results(run, data["evaluation_commit"])
        if run_owner["validation_status"] == "passed":
            required_backends = _required_backends(run_owner)
            _fail(required_backends.issubset({run["backend"] for run in run_owner["validation_runs"]}), f"missing backend evidence for {run_owner['_validation_path']}")
        for behavior in run_owner["behaviors"]:
            _check_behavior(run_owner, behavior, assets)
        if run_owner["portability"] == "nvidia-only":
            criterion = run_owner["applicability_evidence"].get("criterion")
            _fail(criterion in NVIDIA_ONLY_CRITERIA, f"invalid NVIDIA-only criterion for {run_owner['_validation_path']}")
            negative_ids = set(run_owner["applicability_evidence"]["negative_test_ids"])
            _fail(negative_ids.issubset(_passing_test_ids(run_owner["validation_runs"], "amd")), f"missing NVIDIA-only negative evidence for {run_owner['_validation_path']}")
    for component in nodes:
        _check_group_summary(component)
    for component in nodes:
        if _effective_validation(component) == "passed":
            for dependency_id in component["depends_on"]:
                dependency = index[dependency_id]
                details = component.get("dependency_kinds", {}).get(dependency_id, {"kind": "build"})
                if details["kind"] == "negative-evidence":
                    continue
                _fail(_effective_implementation(dependency) == "implemented", f"unimplemented dependency {dependency_id}")
                _fail(_effective_validation(dependency) == "passed", f"unpassed dependency {dependency_id}")
                if "backend" in details:
                    _fail(details["backend"] in _required_backends(dependency), f"dependency backend mismatch for {dependency_id}")
    if full_parity:
        for component in leaves:
            for behavior in component["behaviors"]:
                if behavior["validation_status"] == "blocked-external":
                    raise ParityError(f"external blocker in {component['_validation_path']}")
            if component["portability"] == "portable" and component["applicability"] == "applicable":
                _fail(component["validation_status"] == "passed", f"unpassed portable component {component['_validation_path']}")
                for run in component["validation_runs"]:
                    if not run.get("informational", False):
                        _fail(
                            all(test["outcome"] == "passed" for test in run["test_results"]),
                            f"failed current evidence for {component['_validation_path']}",
                        )
                required = set(component["validation_profile"]["required_run_kinds"])
                if any(behavior["kind"] == "workflow" for behavior in component["behaviors"]):
                    required.update({"integration", "end-to-end", "performance"})
                if any(behavior.get("stress_required") for behavior in component["behaviors"]):
                    required.add("stress")
                for backend in _required_backends(component):
                    for kind in required:
                        runs = [run for run in component["validation_runs"] if run["kind"] == kind and run["backend"] == backend]
                        _fail(bool(runs), f"missing {backend} {kind} evidence for {component['_validation_path']}")
                        for run in runs:
                            _fail(
                                all(test["outcome"] == "passed" for test in run["test_results"]),
                                f"unpassed {backend} {kind} evidence for {component['_validation_path']}",
                            )
                for behavior in component["behaviors"]:
                    _fail(behavior["validation_status"] == "passed", f"unpassed behavior in {component['_validation_path']}")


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
