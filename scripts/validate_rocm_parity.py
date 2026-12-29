#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import json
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


def _required_backends(component: dict[str, Any]) -> set[str]:
    scope = component["applicability_evidence"]["platform_scope"].lower()
    if scope == "shared":
        return {"amd", "nvidia"}
    if scope == "nvidia":
        return {"nvidia"}
    return {"amd"}


def _check_numerical(behavior: dict[str, Any]) -> None:
    oracle = behavior["oracle"]
    _fail(oracle["nan_inf_policy"] != "ignore", f"nonfinite values ignored for {behavior['id']}")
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


def _check_performance(run: dict[str, Any], behavior_id: str) -> None:
    perf = run["performance"]
    results = perf["results"]
    _fail(
        results["latency_sample_count"] >= perf["minimum_latency_samples"],
        f"insufficient latency samples for {behavior_id}",
    )
    _fail(
        results["p50_seconds"] <= results["p95_seconds"] <= results["p99_seconds"],
        f"unordered percentiles for {behavior_id}",
    )
    baseline = perf["baseline"]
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


def _check_stress(run: dict[str, Any], behavior_id: str) -> None:
    stress = run["stress"]
    if stress["outcome"] != "passed":
        return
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
    _fail(behavior["blocker"] is None, f"blocker attached to passing behavior {behavior_id}")
    for backend in _required_backends(component):
        passing = _passing_test_ids(component["validation_runs"], backend)
        _fail(
            set(behavior["expected_test_ids"]).issubset(passing),
            f"missing expected {backend} passing evidence for {behavior_id}",
        )
    if behavior.get("numerical"):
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


def _derive_validation(component: dict[str, Any]) -> str:
    behaviors = component["behaviors"]
    statuses = {behavior["validation_status"] for behavior in behaviors}
    if "failed" in statuses:
        return "failed"
    if "blocked-external" in statuses:
        return "blocked-external"
    if "unverified" in statuses:
        return "unverified"
    return "passed"


def _derive_implementation(component: dict[str, Any]) -> str:
    statuses = {behavior["implementation_status"] for behavior in component["behaviors"]}
    if "blocked-external" in statuses:
        return "blocked-external"
    if statuses == {"implemented"}:
        return "implemented"
    if "in-progress" in statuses:
        return "in-progress"
    return "not-started"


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
    children = component["children"]
    child_validations = {_derive_validation(child) for child in children}
    if "failed" in child_validations:
        validation = "failed"
    elif "blocked-external" in child_validations:
        validation = "blocked-external"
    elif "unverified" in child_validations:
        validation = "unverified"
    else:
        validation = "passed"
    child_implementations = {_derive_implementation(child) for child in children}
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


def validate_ledger(data: dict[str, Any], full_parity: bool = False, schema_path: Path = SCHEMA_PATH) -> None:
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
    for run_owner in leaves:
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
        if run_owner["validation_status"] == "passed":
            for dependency_id in run_owner["depends_on"]:
                _fail(dependency_id in index, f"unknown dependency {dependency_id}")
                _fail(index[dependency_id]["validation_status"] == "passed", f"unpassed dependency {dependency_id}")
    for component in nodes:
        _check_group_summary(component)
    if full_parity:
        for component in leaves:
            if component["portability"] == "portable" and component["applicability"] == "applicable":
                _fail(component["validation_status"] == "passed", f"unpassed portable component {component['_validation_path']}")
                for behavior in component["behaviors"]:
                    _fail(behavior["validation_status"] == "passed", f"unpassed behavior in {component['_validation_path']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a DeepStream AMD parity ledger")
    parser.add_argument("ledger", type=Path)
    parser.add_argument("--schema", type=Path, default=SCHEMA_PATH)
    parser.add_argument("--full-parity", action="store_true")
    args = parser.parse_args()
    validate_ledger(json.loads(args.ledger.read_text()), args.full_parity, args.schema)
    print("parity ledger: valid")


if __name__ == "__main__":
    main()
