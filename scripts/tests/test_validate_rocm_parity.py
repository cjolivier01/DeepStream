# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy

import pytest

from scripts.validate_rocm_parity import ParityError, numerical_policy, validate_ledger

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
            "platform_scope": "linux-x86_64",
            "negative_test_ids": [],
        },
        "required_backends": ["amd", "nvidia"],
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
        "evaluation_platform": {
            "id": "amd-test",
            "architecture": "x86_64",
            "gpu": "gfx1200",
            "os": "linux",
            "driver": "amdgpu",
        },
        "acceptance_stress": {"component_id": "probe", "behavior_id": "probe/artifact"},
        "baseline_runs": [
            {
                "run_id": "baseline",
                "backend": "amd",
                "source_commit": COMMIT,
                "command": "run baseline",
                "hardware_config_digest": DIGEST,
                "toolchain_digest": DIGEST,
                "input_digests": {"input": DIGEST},
                "junit_digest": DIGEST,
                "performance_digest": DIGEST,
                "record_digest": DIGEST,
            },
            {
                "run_id": "cuda-reference",
                "backend": "nvidia",
                "source_commit": COMMIT,
                "command": "run reference",
                "hardware_config_digest": DIGEST,
                "toolchain_digest": DIGEST,
                "input_digests": {"input": DIGEST},
                "junit_digest": DIGEST,
                "performance_digest": DIGEST,
                "record_digest": DIGEST,
            },
        ],
        "baseline_items": [
            {
                "id": "baseline/probe",
                "origin": "manual",
                "platform_scope": "linux-x86_64",
                "evaluation_applicability": "in-scope",
                "backend_scope": ["amd", "nvidia"],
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
                "artifact_digests": {},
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
                "external_asset_evidence": {},
                "artifacts": [],
                "asset_payloads": [],
                "package_metadata": [],
                "payload_entries": [],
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
        "behavior_ids": ["probe/artifact"],
        "artifact_paths": ["libprobe.so"],
        "evidence_role": "positive",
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
        "toolchain_digest": DIGEST,
        "rocm": "7.19",
        "artifact_digests": {"libprobe.so": DIGEST},
        "input_digests": {"input": DIGEST},
        "test_results": [make_test_result(outcome)],
    }
    if kind != "unit":
        run["test_results"][0]["test_id"] = f"test-{kind}"
    if kind == "stress":
        sources = {f"source{index}": 10 for index in range(4)}
        run["stress"] = {
            "duration_seconds": 7200,
            "dynamic_cycles": 100,
            "restarts": 100,
            "source_progress": {source: 1000 for source in sources},
            "restart_frame_deltas": copy.deepcopy(sources),
            "checkpoints": [
                {
                    "elapsed_seconds": index * 72,
                    "cycle": index,
                    "restart": index,
                    "quiesced": True,
                    "quiescence_seconds": 1,
                    "host_bytes": 1,
                    "device_bytes": 1,
                    "live_pools": 1,
                    "mappings": 1,
                    "live_objects": 1,
                    "fd_count": 1,
                }
                for index in range(101)
            ],
            "cycle_records": [
                {"cycle": index, "source_progress": copy.deepcopy(sources), "fresh": True}
                for index in range(1, 101)
            ],
            "restart_records": [
                {"restart": index, "source_progress": copy.deepcopy(sources), "quiescence_seconds": 1}
                for index in range(1, 101)
            ],
            "max_quiescence_seconds": 5,
            "final_live_object_budget": 100,
            "final_fd_budget": 100,
            "plateau_start_restart": 50,
            "plateau_max_growth": {"host_bytes": 0, "device_bytes": 0, "live_pools": 0, "mappings": 0},
            "max_growth_slopes_per_hour": {"host_bytes": 1, "device_bytes": 1, "live_pools": 1, "mappings": 1},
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
                "toolchain_digest": DIGEST,
                "throughput": 100,
                "peak_host_bytes": 100,
                "peak_device_bytes": 100,
                "comparison": "baseline_throughput/current_throughput",
            },
            "profiler_digest": DIGEST,
            "per_stream": {
                "source0": {"frames": 30, "throughput": 30, "p50_seconds": 0.01, "p95_seconds": 0.02, "p99_seconds": 0.03}
            },
            "results": {
                "p50_seconds": 0.01,
                "p95_seconds": 0.02,
                "p99_seconds": 0.03,
                "throughput": 30,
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
    package = data["package_records"][0]
    package["artifacts"] = [{"path": "libprobe.so", "digest": DIGEST, "component_id": "probe"}]
    package["payload_entries"] = [{"path": "libprobe.so", "digest": DIGEST}]
    data["build_records"][0]["artifact_digests"] = {"libprobe.so": DIGEST}
    node = data["components"][0]
    node["source_targets"] = ["probe.c"]
    node["implementation_status"] = "implemented"
    node["validation_status"] = outcome
    amd_runs = [validation_run(kind, outcome)]
    if kind != "unit":
        amd_runs.append(validation_run("unit", outcome))
    nvidia_runs = copy.deepcopy(amd_runs)
    for nvidia_run in nvidia_runs:
        nvidia_run["backend"] = "nvidia"
        del nvidia_run["rocm"]
        nvidia_run["cuda"] = "13.2"
    node["validation_runs"] = [*amd_runs, *nvidia_runs]
    for item in node["behaviors"]:
        item["baseline"] = "validated"
        item["implementation_status"] = "implemented"
        item["validation_status"] = outcome
        item["expected_test_ids"] = ["test"]
    add_nvidia_package(data)


def add_nvidia_package(data):
    if not any(record["backend"] == "nvidia" for record in data["package_records"]):
        record = copy.deepcopy(data["package_records"][0])
        record["backend"] = "nvidia"
        record["install_manifest_id"] = "nvidia-manifest"
        data["package_records"].append(record)
    if not any(record["backend"] == "nvidia" for record in data["build_records"]):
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
    data["package_records"][0]["external_asset_evidence"] = {
        "restricted": {"reason": "license", "reviewer": "test"}
    }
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
    data["components"][0]["validation_runs"][0]["stress"]["duration_seconds"] = 10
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
    group["source_targets"] = []
    group["required_backends"] = ["amd", "nvidia"]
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
    data["components"][0]["validation_runs"].append(validation_run("unit", "failed"))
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
    data["package_records"] = [record for record in data["package_records"] if record["backend"] == "amd"]
    with pytest.raises(ParityError, match="missing nvidia package"):
        validate_ledger(data, full_parity=True)


def test_full_parity_requires_amd_evidence_even_for_nvidia_scope():
    data = ledger()
    mark_passing(data)
    add_nvidia_package(data)
    node = data["components"][0]
    node["validation_runs"] = [node["validation_runs"][1]]
    with pytest.raises(ParityError, match="missing expected amd passing evidence"):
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
    data["package_records"][0]["asset_payloads"] = [
        {"asset_id": "restricted", "path": "restricted.bin", "digest": DIGEST}
    ]
    data["package_records"][0]["payload_entries"] = [
        {"path": "restricted.bin", "digest": DIGEST}
    ]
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
    data["components"][0]["validation_runs"][0]["performance"]["baseline"]["throughput"] = 30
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
    policy = numerical_policy("tensor", "elementwise-error", "FP32")
    oracle = {
        "metric": "elementwise-error",
        "scope": "per-element",
        "aggregation": "max",
        "units": "error",
        "binding_datatype": "FP32",
        "comparator": "max-abs-error",
        "comparator_version": "1",
        "reference_run_id": "cuda-reference",
        "reference_digest": DIGEST,
        "sample_count": 1,
        "threshold": threshold,
        "policy": {key: policy[key] for key in ("name", "version", "digest")},
        "policy_threshold": copy.deepcopy(policy["threshold"]),
        "measured": {
            "value": 0.005,
            "sample_count": 1,
            "raw_digest": DIGEST,
            "result_digest": DIGEST,
        },
        "nan_inf_policy": "error",
    }
    if threshold != policy["threshold"]:
        oracle["relaxation_approval"] = {
            "reviewers": ["reviewer-a", "reviewer-b"],
            "distributional_evidence": "distribution digest",
        }
    if reference_value is not None:
        oracle["reference_value"] = reference_value
    return oracle


def test_atol_only_oracle_does_not_require_reference_value():
    data = ledger()
    mark_passing(data)
    behavior = data["components"][0]["behaviors"][0]
    behavior["numerical_profile"] = "tensor"
    behavior["oracles"] = [make_oracle({"atol": 0.01})]
    validate_ledger(data)


def test_rtol_requires_reference_value():
    data = ledger()
    mark_passing(data)
    behavior = data["components"][0]["behaviors"][0]
    behavior["numerical_profile"] = "tensor"
    behavior["oracles"] = [make_oracle({"rtol": 0.01})]
    with pytest.raises(ParityError, match="missing reference value"):
        validate_ledger(data)


def make_full_acceptance(data):
    mark_passing(data)
    node = data["components"][0]
    behavior = node["behaviors"][0]
    behavior["kind"] = "workflow"
    behavior["stress_required"] = True
    if not any(run["run_id"] == "baseline-nvidia" for run in data["baseline_runs"]):
        baseline = copy.deepcopy(data["baseline_runs"][0])
        baseline["run_id"] = "baseline-nvidia"
        baseline["backend"] = "nvidia"
        data["baseline_runs"].append(baseline)
    runs = []
    for backend in ("amd", "nvidia"):
        for kind in ("unit", "integration", "end-to-end", "performance", "stress"):
            run = validation_run(kind)
            if backend == "nvidia":
                run["backend"] = "nvidia"
                del run["rocm"]
                run["cuda"] = "13.2"
            if kind == "performance":
                baseline = run["performance"]["baseline"]
                baseline["run_id"] = "baseline" if backend == "amd" else "baseline-nvidia"
                baseline["backend"] = backend
                baseline["throughput"] = 30
            runs.append(run)
    node["validation_runs"] = runs


def test_valid_full_parity():
    data = ledger()
    make_full_acceptance(data)
    validate_ledger(data, full_parity=True)


def test_portable_exclusion_requires_typed_reviewed_evidence():
    data = ledger()
    make_full_acceptance(data)
    node = data["components"][0]
    node["applicability"] = "not-applicable"
    data["baseline_items"][0]["evaluation_applicability"] = "out-of-scope"
    with pytest.raises(ParityError, match="unreviewed exclusion"):
        validate_ledger(data, full_parity=True)


def test_required_kind_cannot_use_other_backend_without_full_parity():
    data = ledger()
    mark_passing(data)
    node = data["components"][0]
    node["validation_profile"]["required_run_kinds"] = ["unit", "integration"]
    node["validation_runs"].append(validation_run("integration"))
    with pytest.raises(ParityError, match="missing nvidia integration evidence"):
        validate_ledger(data)


def test_failed_current_evidence_blocks_even_when_kind_is_not_required():
    data = ledger()
    mark_passing(data)
    data["components"][0]["validation_runs"].append(validation_run("integration", "failed"))
    with pytest.raises(ParityError, match="failed current evidence"):
        validate_ledger(data)


def test_test_coverage_is_behavior_specific():
    data = ledger()
    mark_passing(data)
    other = behavior()
    other.update(
        id="probe/other",
        kind="api",
        baseline="validated",
        implementation_status="implemented",
        validation_status="passed",
        expected_test_ids=["test"],
    )
    data["components"][0]["behaviors"].append(other)
    with pytest.raises(ParityError, match="missing expected .* passing evidence"):
        validate_ledger(data)


def test_numerical_profile_requires_oracles():
    data = ledger()
    mark_passing(data)
    data["components"][0]["behaviors"][0]["numerical_profile"] = "tensor"
    with pytest.raises(ParityError):
        validate_ledger(data)


def test_numerical_policy_cannot_be_self_certified():
    data = ledger()
    mark_passing(data)
    item = data["components"][0]["behaviors"][0]
    item["numerical_profile"] = "tensor"
    item["oracles"] = [make_oracle({"atol": 1.0, "rtol": 1.0})]
    item["oracles"][0]["policy_threshold"] = {"atol": 1.0, "rtol": 1.0}
    with pytest.raises(ParityError, match="policy threshold mismatch"):
        validate_ledger(data)


def test_numerical_relaxation_requires_distinct_reviewers():
    data = ledger()
    mark_passing(data)
    item = data["components"][0]["behaviors"][0]
    item["numerical_profile"] = "tensor"
    item["oracles"] = [make_oracle({"atol": 0.01})]
    item["oracles"][0]["relaxation_approval"]["reviewers"] = ["same", "same"]
    with pytest.raises(ParityError):
        validate_ledger(data)


def test_negative_numerical_error_is_rejected():
    data = ledger()
    mark_passing(data)
    item = data["components"][0]["behaviors"][0]
    item["numerical_profile"] = "tensor"
    item["oracles"] = [make_oracle({"atol": 0.01})]
    item["oracles"][0]["measured"]["value"] = -1
    with pytest.raises(ParityError, match="negative error measurement"):
        validate_ledger(data)


def test_detector_requires_per_class_map_and_recall():
    data = ledger()
    mark_passing(data)
    item = data["components"][0]["behaviors"][0]
    item["numerical_profile"] = "detector"
    item["numerical_classes"] = ["car", "person"]
    item["oracles"] = []
    with pytest.raises(ParityError):
        validate_ledger(data)


def test_wrong_backend_build_cannot_cover_amd():
    data = ledger()
    mark_passing(data)
    data["build_records"] = [record for record in data["build_records"] if record["backend"] == "nvidia"]
    with pytest.raises(ParityError, match="missing amd build record"):
        validate_ledger(data)


def test_build_outputs_must_match_install_manifest():
    data = ledger()
    mark_passing(data)
    data["build_records"][0]["artifact_digests"]["libprobe.so"] = "sha256:" + "1" * 64
    with pytest.raises(ParityError, match="build output mismatch"):
        validate_ledger(data)


def test_package_rejects_unexplained_payload():
    data = ledger()
    mark_passing(data)
    data["package_records"][0]["payload_entries"].append({"path": "rogue.so", "digest": DIGEST})
    with pytest.raises(ParityError, match="package payload coverage mismatch"):
        validate_ledger(data)


def test_manifest_artifact_owner_is_enforced():
    data = ledger()
    mark_passing(data)
    other = component()
    other["id"] = "other"
    other["reviewed_addition"] = {"reviewer": "test", "rationale": "new"}
    data["components"].append(other)
    data["install_manifests"][0]["artifacts"][0]["component_id"] = "other"
    with pytest.raises(ParityError, match="build output mismatch"):
        validate_ledger(data)


def test_group_cannot_own_artifact():
    data = ledger()
    mark_passing(data)
    group = make_group(data["components"][0])
    group["id"] = "group"
    group["installed_artifacts"] = ["rogue.so"]
    group["children"] = [data["components"][0]]
    data["components"] = [group]
    with pytest.raises(ParityError):
        validate_ledger(data)


def test_source_less_disposition_does_not_waive_required_build():
    data = ledger()
    mark_passing(data)
    node = data["components"][0]
    node["source_targets"] = []
    node["source_less_disposition"] = {"reviewer": "test", "rationale": "external source"}
    data["build_records"] = [record for record in data["build_records"] if record["backend"] == "nvidia"]
    with pytest.raises(ParityError, match="missing amd build record"):
        validate_ledger(data)


def test_amd_use_denied_asset_cannot_be_packaged():
    data = ledger()
    data["components"][0]["assets"] = [
        {
            "id": "restricted",
            "uri": "test",
            "revision": "1",
            "digest": DIGEST,
            "license": "restricted",
            "license_evidence": "test",
            "amd_use": {"allowed": False, "grant_evidence": "none", "reviewer": "test"},
            "redistribution": {"allowed": True, "grant_evidence": "test", "reviewer": "test"},
        }
    ]
    data["package_records"][0]["asset_ids"] = ["restricted"]
    data["package_records"][0]["asset_payloads"] = [
        {"asset_id": "restricted", "path": "restricted.bin", "digest": DIGEST}
    ]
    data["package_records"][0]["payload_entries"] = [{"path": "restricted.bin", "digest": DIGEST}]
    with pytest.raises(ParityError, match="AMD use denied"):
        validate_ledger(data)


def test_stress_cycle_identities_are_exact():
    data = ledger()
    data["components"][0]["behaviors"][0]["stress_required"] = True
    mark_passing(data, "stress")
    stress = data["components"][0]["validation_runs"][0]["stress"]
    stress["cycle_records"][1]["cycle"] = 1
    with pytest.raises(ParityError, match="dynamic-cycle identities"):
        validate_ledger(data)


def test_stress_sources_cannot_be_omitted():
    data = ledger()
    data["components"][0]["behaviors"][0]["stress_required"] = True
    mark_passing(data, "stress")
    stress = data["components"][0]["validation_runs"][0]["stress"]
    del stress["cycle_records"][0]["source_progress"]["source3"]
    with pytest.raises(ParityError, match="cycle source mismatch"):
        validate_ledger(data)


def test_stress_restart_delta_is_fixed():
    data = ledger()
    data["components"][0]["behaviors"][0]["stress_required"] = True
    mark_passing(data, "stress")
    stress = data["components"][0]["validation_runs"][0]["stress"]
    stress["restart_records"][0]["source_progress"]["source0"] = 11
    with pytest.raises(ParityError, match="restart frame deltas"):
        validate_ledger(data)


def test_stress_growth_is_derived_from_checkpoints():
    data = ledger()
    data["components"][0]["behaviors"][0]["stress_required"] = True
    mark_passing(data, "stress")
    stress = data["components"][0]["validation_runs"][0]["stress"]
    stress["checkpoints"][-1]["host_bytes"] = 10000
    with pytest.raises(ParityError, match="resource growth"):
        validate_ledger(data)


def test_performance_baseline_must_resolve():
    data = ledger()
    data["components"][0]["behaviors"][0]["performance_required"] = True
    mark_passing(data, "performance")
    data["components"][0]["validation_runs"][0]["performance"]["baseline"]["run_id"] = "unknown"
    with pytest.raises(ParityError, match="unknown performance baseline"):
        validate_ledger(data)


def test_performance_throughput_is_cross_checked():
    data = ledger()
    data["components"][0]["behaviors"][0]["performance_required"] = True
    mark_passing(data, "performance")
    data["components"][0]["validation_runs"][0]["performance"]["results"]["throughput"] = 10
    with pytest.raises(ParityError, match="aggregate throughput mismatch"):
        validate_ledger(data)


def test_performance_toolchain_must_match_baseline():
    data = ledger()
    data["components"][0]["behaviors"][0]["performance_required"] = True
    mark_passing(data, "performance")
    data["components"][0]["validation_runs"][0]["toolchain_digest"] = "sha256:" + "1" * 64
    with pytest.raises(ParityError, match="performance toolchain mismatch"):
        validate_ledger(data)


def test_performance_stream_percentiles_are_ordered():
    data = ledger()
    data["components"][0]["behaviors"][0]["performance_required"] = True
    mark_passing(data, "performance")
    stream = data["components"][0]["validation_runs"][0]["performance"]["per_stream"]["source0"]
    stream["p95_seconds"] = 0.001
    with pytest.raises(ParityError, match="stream percentile mismatch"):
        validate_ledger(data)


def test_full_acceptance_stress_is_mandatory():
    data = ledger()
    make_full_acceptance(data)
    node = data["components"][0]
    node["validation_runs"] = [run for run in node["validation_runs"] if run["kind"] != "stress"]
    with pytest.raises(ParityError, match="missing .* stress evidence"):
        validate_ledger(data, full_parity=True)


def test_unknown_component_fields_and_repeated_validation():
    data = ledger()
    original = copy.deepcopy(data)
    validate_ledger(data)
    validate_ledger(data)
    assert data == original
    data["components"][0]["validation_statsu"] = "failed"
    with pytest.raises(ParityError):
        validate_ledger(data)


def test_negative_nvidia_evidence_cannot_satisfy_amd_dependency():
    data = ledger()
    mark_passing(data)
    other = copy.deepcopy(data["components"][0])
    other["id"] = "other"
    other["reviewed_addition"] = {"reviewer": "test", "rationale": "vendor ABI"}
    other["portability"] = "nvidia-only"
    other["required_backends"] = ["nvidia"]
    other["installed_artifacts"] = []
    other["no_installed_artifact_disposition"] = {"reviewer": "test", "rationale": "header-only ABI test"}
    other["build_method"] = "no-build"
    other["applicability_evidence"].update(criterion="cuda-binary", negative_test_ids=["amd-negative"])
    other["behaviors"][0]["id"] = "other/artifact"
    other["behaviors"][0]["expected_test_ids"] = ["nv-positive"]
    for run in other["validation_runs"]:
        run["test_results"][0]["behavior_ids"] = ["other/artifact"]
        run["test_results"][0]["test_id"] = "amd-negative" if run["backend"] == "amd" else "nv-positive"
        if run["backend"] == "amd":
            run["test_results"][0]["evidence_role"] = "negative"
    data["components"].append(other)
    data["components"][0]["depends_on"] = ["other"]
    data["components"][0]["dependency_kinds"] = {"other": {"kind": "runtime", "backend": "amd"}}
    with pytest.raises(ParityError, match="dependency backend mismatch"):
        validate_ledger(data)


def test_positive_test_cannot_double_as_nvidia_only_rejection():
    data = ledger()
    mark_passing(data)
    node = data["components"][0]
    node["portability"] = "nvidia-only"
    node["required_backends"] = ["nvidia"]
    data["baseline_items"][0]["evaluation_applicability"] = "nvidia-only"
    data["baseline_items"][0]["backend_scope"] = ["nvidia"]
    node["applicability_evidence"].update(criterion="cuda-binary", negative_test_ids=["test"])
    node["validation_runs"] = [run for run in node["validation_runs"] if run["backend"] == "nvidia"]
    with pytest.raises(ParityError, match="missing NVIDIA-only negative evidence"):
        validate_ledger(data)


def test_packaged_asset_digest_must_match_reviewed_asset():
    data = ledger()
    data["components"][0]["assets"] = [
        {
            "id": "asset",
            "uri": "test",
            "revision": "1",
            "digest": DIGEST,
            "license": "Apache-2.0",
            "license_evidence": "test",
            "amd_use": {"allowed": True, "grant_evidence": "test", "reviewer": "test"},
            "redistribution": {"allowed": True, "grant_evidence": "test", "reviewer": "test"},
        }
    ]
    package = data["package_records"][0]
    package["asset_ids"] = ["asset"]
    package["asset_payloads"] = [{"asset_id": "asset", "path": "asset.bin", "digest": "sha256:" + "1" * 64}]
    package["payload_entries"] = [{"path": "asset.bin", "digest": "sha256:" + "1" * 64}]
    with pytest.raises(ParityError, match="packaged asset digest mismatch"):
        validate_ledger(data)


def test_passed_component_can_depend_on_group_evidence():
    data = ledger()
    mark_passing(data)
    leaf = data["components"][0]
    group = make_group(leaf)
    group["id"] = "group"
    group["source_targets"] = []
    group["installed_artifacts"] = []
    group["required_backends"] = ["amd", "nvidia"]
    group["children"] = [leaf]
    dependent = copy.deepcopy(leaf)
    dependent["id"] = "dependent"
    dependent["reviewed_addition"] = {"reviewer": "test", "rationale": "header-only addition"}
    dependent["installed_artifacts"] = []
    dependent["no_installed_artifact_disposition"] = {"reviewer": "test", "rationale": "header-only"}
    dependent["build_method"] = "no-build"
    dependent["depends_on"] = ["group"]
    dependent["dependency_kinds"] = {"group": {"kind": "runtime"}}
    dependent["behaviors"][0]["id"] = "dependent/artifact"
    dependent["behaviors"][0]["expected_test_ids"] = ["dependent-test"]
    for run in dependent["validation_runs"]:
        run["test_results"][0]["behavior_ids"] = ["dependent/artifact"]
        run["test_results"][0]["test_id"] = "dependent-test"
    data["components"] = [group, dependent]
    validate_ledger(data)
