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
            {"backend": "amd", "root": "/tmp/amd", "artifacts": []},
            {
                "backend": "nvidia",
                "root": "/tmp/nvidia",
                "artifacts": [
                    {"path": "libprobe.so", "digest": DIGEST, "component_id": "probe"}
                ],
            },
        ],
        "build_records": [
            {
                "component_ids": ["probe"],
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
                "manifest_digest": DIGEST,
                "package_digest": DIGEST,
                "log_digest": DIGEST,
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
                {"quiesced": False, "host_bytes": 1, "device_bytes": 1, "live_objects": 1, "fd_count": 1}
            ],
            "growth_slope_per_hour": 100,
            "max_growth_slope_per_hour": 1,
            "outcome": outcome,
        }
    if kind == "performance":
        run["performance"] = {
            "warmup_seconds": 1,
            "measured_seconds": 1,
            "warmup_frames": 1,
            "measured_frames": 1,
            "sample_digest": DIGEST,
            "percentile_algorithm": "nearest-rank",
            "latency_start": "submit",
            "latency_end": "output",
            "throughput_unit": "frames/s",
            "minimum_latency_samples": 1,
            "baseline": {
                "run_id": "baseline",
                "digest": DIGEST,
                "hardware_config_digest": DIGEST,
                "throughput": 100,
                "peak_host_bytes": 100,
                "peak_device_bytes": 100,
                "comparison": "baseline_throughput/current_throughput",
            },
            "profiler_digest": DIGEST,
            "per_stream": {
                "source0": {"frames": 1, "throughput": 50, "p50_seconds": 0.01, "p95_seconds": 0.02, "p99_seconds": 0.03}
            },
            "results": {
                "p50_seconds": 0.01,
                "p95_seconds": 0.02,
                "p99_seconds": 0.03,
                "throughput": 50,
                "latency_sample_count": 1,
                "peak_host_bytes": 100,
                "peak_device_bytes": 100,
                "retained_host_bytes": 100,
                "retained_device_bytes": 100,
            },
            "budget": {"max_regression_ratio": 1.5, "max_host_bytes": 100, "max_device_bytes": 100},
        }
    return run


def mark_passing(data, kind="unit", outcome="passed"):
    node = data["components"][0]
    node["implementation_status"] = "implemented"
    node["validation_status"] = outcome
    node["validation_runs"] = [validation_run(kind, outcome)]
    for item in node["behaviors"]:
        item["implementation_status"] = "implemented"
        item["validation_status"] = outcome
        item["expected_test_ids"] = ["test"]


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
