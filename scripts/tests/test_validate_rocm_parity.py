# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy

import pytest

from scripts.validate_rocm_parity import ParityError, validate_ledger

DIGEST = "sha256:" + "0" * 64
COMMIT = "1" * 40


def behavior():
    return {
        "id": "probe/artifact",
        "kind": "artifact",
        "baseline": "unverified",
        "numerical_profile": "non-numerical",
        "implementation_status": "not-started",
        "validation_status": "unverified",
        "blocker": None,
        "required_asset_ids": [],
        "expected_test_ids": [],
    }


def component():
    return {
        "id": "probe",
        "node_type": "leaf",
        "owner_pr": "0A",
        "depends_on": [],
        "portability": "portable",
        "applicability": "applicable",
        "applicability_evidence": {
            "rationale": "smoke",
            "reviewer": "test",
            "platform_scope": "amd",
            "negative_test_ids": [],
        },
        "required_backends": ["amd"],
        "validation_profile": {"required_run_kinds": ["unit"]},
        "source_targets": [],
        "installed_artifacts": ["libprobe.so"],
        "build_method": "manual",
        "assets": [],
        "children": [],
        "implementation_status": "not-started",
        "validation_status": "unverified",
        "blocker": None,
        "behaviors": [behavior()],
        "validation_runs": [],
    }


def ledger():
    return {
        "schema_version": 2,
        "evaluation_commit": COMMIT,
        "baseline_items": [
            {
                "id": "baseline/probe",
                "origin": "manual",
                "platform_scope": "amd",
                "digest": DIGEST,
                "component_id": "probe",
            }
        ],
        "install_manifests": [
            {
                "id": "amd-manifest",
                "backend": "amd",
                "root": "/tmp/amd",
                "digest": DIGEST,
                "rocm_version": "7.19",
                "gpu_architecture": "gfx1200",
                "toolchain": {"hip_version": "7.19", "compiler": "amdclang", "migraphx_version": "2.21"},
                "artifacts": [],
            },
            {
                "id": "nvidia-manifest",
                "backend": "nvidia",
                "root": "/tmp/nvidia",
                "digest": DIGEST,
                "rocm_version": "7.19",
                "gpu_architecture": "gfx1200",
                "toolchain": {"hip_version": "7.19", "compiler": "amdclang", "migraphx_version": "2.21"},
                "artifacts": [
                    {"path": "libprobe.so", "digest": DIGEST, "component_id": "probe"}
                ],
            },
        ],
        "build_records": [
            {
                "component_ids": ["probe"],
                "backend": "amd",
                "command": "make probe",
                "source_commit": COMMIT,
                "root": "/tmp/amd",
                "sysroot": "/tmp/deps",
                "source_digest": DIGEST,
                "install_digest": DIGEST,
                "log_digest": DIGEST,
                "dependency_replacements": [],
            }
        ],
        "package_records": [
            {
                "backend": "amd",
                "command": "make package",
                "source_commit": COMMIT,
                "install_manifest_id": "amd-manifest",
                "manifest_digest": DIGEST,
                "package_digest": DIGEST,
                "log_digest": DIGEST,
                "asset_ids": [],
                "external_asset_ids": [],
                "artifacts": [],
                "debian_dependencies": [],
                "rocm_version": "7.19",
                "gpu_architecture": "gfx1200",
                "toolchain": {"hip_version": "7.19", "compiler": "amdclang", "migraphx_version": "2.21"},
            }
        ],
        "components": [component()],
    }


def make_test_result(outcome="passed"):
    result = {
        "test_id": "test",
        "outcome": outcome,
        "expected": 1,
        "passed": 1 if outcome == "passed" else 0,
        "failed": 1 if outcome == "failed" else 0,
        "unverified": 1 if outcome == "unverified" else 0,
        "duration_seconds": 1,
        "junit_digest": DIGEST,
    }
    if outcome == "unverified":
        result["unverified_reason"] = "missing-hardware"
    return result


def validation_run(kind="unit", outcome="passed"):
    run = {
        "kind": kind,
        "backend": "amd",
        "commit": COMMIT,
        "host": "test",
        "gpu": "amd-test",
        "hardware_config_digest": DIGEST,
        "rocm": "7.19",
        "artifact_digests": {"libprobe.so": DIGEST},
        "input_digests": {"input": DIGEST},
        "test_results": [make_test_result(outcome)],
    }
    if kind == "stress":
        run["stress"] = {
            "duration_seconds": 10,
            "dynamic_cycles": 0,
            "restarts": 0,
            "source_progress": {"source0": 0},
            "checkpoints": [
                {
                    "quiesced": False,
                    "quiescence_seconds": 1,
                    "host_bytes": 1,
                    "device_bytes": 1,
                    "live_objects": 1,
                    "fd_count": 1,
                }
            ],
            "cycle_records": [],
            "restart_records": [],
            "max_quiescence_seconds": 5,
            "final_live_object_budget": 100,
            "final_fd_budget": 100,
            "growth_slope_per_hour": 100,
            "max_growth_slope_per_hour": 1,
            "outcome": outcome,
        }
    if kind == "performance":
        run["performance"] = {
            "warmup_seconds": 1,
            "measured_seconds": 1,
            "warmup_frames": 1,
            "measured_frames": 30,
            "sample_digest": DIGEST,
            "percentile_algorithm": "nearest-rank",
            "latency_start": "submit",
            "latency_end": "output",
            "throughput_unit": "frames/s",
            "minimum_latency_samples": 30,
            "baseline": {
                "run_id": "baseline",
                "backend": "amd",
                "commit": COMMIT,
                "digest": DIGEST,
                "hardware_config_digest": DIGEST,
                "throughput": 100,
                "peak_host_bytes": 100,
                "peak_device_bytes": 100,
                "comparison": "baseline_throughput/current_throughput",
            },
            "profiler_digest": DIGEST,
            "per_stream": {
                "source0": {"frames": 30, "throughput": 50, "p50_seconds": 0.01, "p95_seconds": 0.02, "p99_seconds": 0.03}
            },
            "results": {
                "p50_seconds": 0.01,
                "p95_seconds": 0.02,
                "p99_seconds": 0.03,
                "throughput": 50,
                "latency_sample_count": 30,
                "peak_host_bytes": 100,
                "peak_device_bytes": 100,
                "retained_host_bytes": 100,
                "retained_device_bytes": 100,
            },
            "budget": {
                "max_regression_ratio": 1.5,
                "max_host_bytes": 100,
                "max_device_bytes": 100,
                "max_peak_host_bytes": 100,
                "max_peak_device_bytes": 100,
            },
        }
    return run


def mark_passing(data, kind="unit", outcome="passed"):
    amd_manifest = next(manifest for manifest in data["install_manifests"] if manifest["backend"] == "amd")
    if not amd_manifest["artifacts"]:
        amd_manifest["artifacts"].append(
            {"path": "libprobe.so", "digest": DIGEST, "component_id": "probe"}
        )
    data["package_records"][0]["artifacts"].append(
        {"path": "libprobe.so", "digest": DIGEST, "component_id": "probe"}
    )
    node = data["components"][0]
    node["source_targets"] = ["probe.c"]
    node["implementation_status"] = "implemented"
    node["validation_status"] = outcome
    node["validation_runs"] = [validation_run(kind, outcome)]
    for item in node["behaviors"]:
        item["baseline"] = "validated"
        item["implementation_status"] = "implemented"
        item["validation_status"] = outcome
        item["expected_test_ids"] = ["test"]


def add_nvidia_package(data):
    record = copy.deepcopy(data["package_records"][0])
    record["backend"] = "nvidia"
    record["install_manifest_id"] = "nvidia-manifest"
    data["package_records"].append(record)
    build = copy.deepcopy(data["build_records"][0])
    build["backend"] = "nvidia"
    build["root"] = "/tmp/nvidia"
    data["build_records"].append(build)


def make_group(child):
    return {
        key: value
        for key, value in {
            **child,
            "node_type": "group",
            "derived_summary": {
                "implementation_status": "implemented",
                "validation_status": "passed",
            },
        }.items()
        if key not in {"behaviors", "validation_runs", "implementation_status", "validation_status", "blocker", "installed_artifacts"}
    }


def test_valid_unverified_initial_ledger():
    validate_ledger(ledger())


@pytest.mark.parametrize(
    "mutation",
    [
        lambda node: node.update(validation_status="passed", implementation_status="implemented"),
        lambda node: node.update(validation_status="blocked-external"),
        lambda node: node.update(node_type="group"),
    ],
)
def test_invalid_component_states(mutation):
    data = ledger()
    mutation(data["components"][0])
    with pytest.raises(ParityError):
        validate_ledger(data)


def test_dependency_cycle_rejected():
    data = ledger()
    other = component()
    other["id"] = "other"
    other["depends_on"] = ["probe"]
    other["reviewed_addition"] = {"reviewer": "test", "rationale": "new"}
    data["components"][0]["depends_on"] = ["other"]
    data["components"].append(other)
    with pytest.raises(ParityError, match="dependency cycle"):
        validate_ledger(data)


def test_denied_asset_cannot_pass():
    data = ledger()
    node = data["components"][0]
    node["assets"] = [
        {
            "id": "restricted",
            "uri": "test",
            "revision": "1",
            "digest": DIGEST,
            "license": "restricted",
            "license_evidence": "test",
            "amd_use": {"allowed": False, "grant_evidence": "none", "reviewer": "test"},
            "redistribution": {"allowed": False, "grant_evidence": "none", "reviewer": "test"},
        }
    ]
    node["behaviors"][0]["required_asset_ids"] = ["restricted"]
    data["package_records"][0]["external_asset_ids"] = ["restricted"]
    mark_passing(data)
    with pytest.raises(ParityError, match="unlicensed AMD asset"):
        validate_ledger(data)


def test_failed_stress_observation_is_valid():
    data = ledger()
    data["components"][0]["behaviors"][0]["stress_required"] = True
    data["components"][0]["validation_runs"] = [validation_run("stress", "failed")]
    validate_ledger(data)


def test_short_passing_stress_is_rejected():
    data = ledger()
    data["components"][0]["behaviors"][0]["stress_required"] = True
    mark_passing(data, "stress")
    with pytest.raises(ParityError, match="short stress run"):
        validate_ledger(data)


def test_performance_regression_is_rejected():
    data = ledger()
    data["components"][0]["behaviors"][0]["performance_required"] = True
    mark_passing(data, "performance")
    with pytest.raises(ParityError, match="performance regression"):
        validate_ledger(data)


def test_leaf_summary_mismatch_is_rejected():
    data = ledger()
    mark_passing(data)
    data["components"][0]["behaviors"][0]["validation_status"] = "unverified"
    with pytest.raises(ParityError, match="leaf validation mismatch"):
        validate_ledger(data)


def test_nested_group_and_group_dependency():
    data = ledger()
    mark_passing(data)
    leaf = data["components"][0]
    group = make_group(leaf)
    group["id"] = "group"
    group["installed_artifacts"] = []
    group["children"] = [leaf]
    data["components"] = [group]
    validate_ledger(data)
    dependent = component()
    dependent["id"] = "dependent"
    dependent["depends_on"] = ["group"]
    dependent["reviewed_addition"] = {"reviewer": "test", "rationale": "new"}
    data["components"].append(dependent)
    validate_ledger(data)
    dependent["depends_on"] = ["missing"]
    with pytest.raises(ParityError, match="unknown dependency"):
        validate_ledger(data)


def test_failed_stress_cannot_support_passing_behavior():
    data = ledger()
    data["components"][0]["behaviors"][0]["stress_required"] = True
    mark_passing(data, "stress")
    data["components"][0]["validation_runs"][0]["stress"]["outcome"] = "failed"
    with pytest.raises(ParityError, match="unpassed stress evidence"):
        validate_ledger(data)


def test_contradictory_test_runs_are_rejected():
    data = ledger()
    mark_passing(data)
    data["components"][0]["validation_runs"].append(validation_run("integration", "failed"))
    with pytest.raises(ParityError, match="duplicate or contradictory test evidence"):
        validate_ledger(data)


def test_full_parity_requires_amd_artifact_and_both_packages():
    data = ledger()
    mark_passing(data)
    add_nvidia_package(data)
    data["install_manifests"][0]["artifacts"] = []
    with pytest.raises(ParityError, match="missing amd artifact"):
        validate_ledger(data, full_parity=True)


def test_full_parity_requires_nvidia_package():
    data = ledger()
    mark_passing(data)
    with pytest.raises(ParityError, match="requires current AMD and NVIDIA packages"):
        validate_ledger(data, full_parity=True)


def test_full_parity_requires_amd_evidence_even_for_nvidia_scope():
    data = ledger()
    mark_passing(data)
    add_nvidia_package(data)
    node = data["components"][0]
    node["required_backends"] = ["nvidia"]
    node["validation_runs"][0]["backend"] = "nvidia"
    node["validation_runs"][0]["cuda"] = "13.2"
    with pytest.raises(ParityError, match="missing backend evidence"):
        validate_ledger(data, full_parity=True)


def test_redistribution_denied_asset_cannot_be_packaged():
    data = ledger()
    node = data["components"][0]
    node["assets"] = [
        {
            "id": "restricted",
            "uri": "test",
            "revision": "1",
            "digest": DIGEST,
            "license": "restricted",
            "license_evidence": "test",
            "amd_use": {"allowed": True, "grant_evidence": "test", "reviewer": "test"},
            "redistribution": {"allowed": False, "grant_evidence": "none", "reviewer": "test"},
        }
    ]
    data["package_records"][0]["asset_ids"] = ["restricted"]
    with pytest.raises(ParityError, match="redistribution denied"):
        validate_ledger(data)


def test_nonfinite_measurement_is_rejected():
    data = ledger()
    mark_passing(data, "performance")
    data["components"][0]["validation_runs"][0]["performance"]["baseline"]["throughput"] = float("inf")
    with pytest.raises(ParityError, match="nonfinite number"):
        validate_ledger(data)


def test_workflow_requires_end_to_end_evidence():
    data = ledger()
    mark_passing(data, "performance")
    add_nvidia_package(data)
    data["components"][0]["behaviors"][0]["kind"] = "workflow"
    data["components"][0]["validation_runs"][0]["performance"]["baseline"]["throughput"] = 50
    with pytest.raises(ParityError, match="missing .* evidence"):
        validate_ledger(data, full_parity=True)


def test_placeholder_baseline_fails_full_parity():
    data = ledger()
    mark_passing(data)
    add_nvidia_package(data)
    data["components"][0]["behaviors"][0]["baseline"] = "unverified"
    with pytest.raises(ParityError, match="placeholder baseline"):
        validate_ledger(data, full_parity=True)


def make_oracle(threshold, reference_value=None):
    oracle = {
        "metric": "normalized-error",
        "aggregation": "max",
        "units": "error",
        "binding_datatype": "FP32",
        "comparator": "max-abs-error",
        "comparator_version": "1",
        "reference_digest": DIGEST,
        "sample_count": 1,
        "threshold": threshold,
        "policy": {"name": "test-policy", "version": "1", "digest": DIGEST},
        "policy_threshold": copy.deepcopy(threshold),
        "measured": {
            "value": 0.005,
            "sample_count": 1,
            "raw_digest": DIGEST,
            "result_digest": DIGEST,
        },
        "nan_inf_policy": "error",
    }
    if reference_value is not None:
        oracle["reference_value"] = reference_value
    return oracle


def test_atol_only_oracle_does_not_require_reference_value():
    data = ledger()
    mark_passing(data)
    behavior = data["components"][0]["behaviors"][0]
    behavior["numerical_profile"] = "tensor"
    behavior["numerical"] = True
    behavior["oracle"] = make_oracle({"atol": 0.01})
    validate_ledger(data)


def test_rtol_requires_reference_value():
    data = ledger()
    mark_passing(data)
    behavior = data["components"][0]["behaviors"][0]
    behavior["numerical_profile"] = "tensor"
    behavior["numerical"] = True
    behavior["oracle"] = make_oracle({"rtol": 0.01})
    with pytest.raises(ParityError, match="missing reference value"):
        validate_ledger(data)
