# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import hashlib
import io
import json
import subprocess
import tarfile
import tempfile
from pathlib import Path

import pytest

from scripts.validate_rocm_parity import (
    CATALOG_RELPATH,
    ParityError,
    _digest,
    _inventory_generator_digest,
    _repository_entries,
    _source_inventory,
    _source_tree_digest,
    normalized_tensor_error,
    numerical_policy,
    validate_ledger,
)

DIGEST = "sha256:" + "0" * 64
COMMIT = "1" * 40
REPOSITORY_TEMPS = []
EXECUTION_EVIDENCE_ROOTS = {}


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
        "installed_artifacts": {"amd": ["libprobe.so"], "nvidia": ["libprobe.so"]},
        "build_method": "manual",
        "assets": [],
        "children": [],
        "implementation_status": "not-started",
        "validation_status": "unverified",
        "blocker": None,
        "behaviors": [behavior()],
        "validation_runs": [],
    }


def memory_evidence():
    return {
        "consumers": [
            {
                "process_id": "process0",
                "device_id": "device0",
                "peak_host_bytes": 100,
                "peak_device_bytes": 100,
                "retained_host_bytes": 100,
                "retained_device_bytes": 100,
            }
        ]
    }


def baseline_performance(throughput=100):
    return {
        "throughput": throughput,
        "measured_frames": throughput,
        "measured_seconds": 1,
        "source_ids": [f"source{index}" for index in range(4)],
        "throughput_unit": "frames/s",
        "latency_start": "submit",
        "latency_end": "output",
        "percentile_algorithm": "nearest-rank",
        "sample_digest": _digest(latency_evidence()),
        "profiler_digest": _digest(memory_evidence()),
    }


def tensor_evidence():
    return {
        "shape": [1],
        "reference": [1.0],
        "amd": [1.00005],
        "reference_result_digest": DIGEST,
        "amd_result_digest": DIGEST,
        "classifications": {
            "reference": {"nan": 0, "positive_infinity": 0, "negative_infinity": 0},
            "amd": {"nan": 0, "positive_infinity": 0, "negative_infinity": 0},
        },
        "metrics": {
            "psnr/overall": 55,
            "pixel-max-abs-error/per-plane-per-pixel": 1,
            "MOTA/overall": 0,
            "IDF1/overall": 0,
            "HOTA/overall": 0,
            "ID-switches-relative-increase/overall": 1,
        },
        "tracker_counts": {"cuda_switches": 0, "amd_switches": 1},
    }


def latency_evidence():
    latencies = [0.01] * 10 + [0.02] * 10 + [0.03] * 10
    return [
        {"source_id": f"source{index % 4}", "frame_id": f"frame{index}", "latency_seconds": latency}
        for index, latency in enumerate(latencies)
    ]


def baseline_run(run_id, backend, throughput=100):
    record = {
        "run_id": run_id,
        "backend": backend,
        "platform_id": "amd-test" if backend == "amd" else "nvidia-test",
        "source_commit": COMMIT,
        "command": "run baseline",
        "outcome": "passed",
        "expected": 1,
        "passed": 1,
        "failed": 0,
        "unverified": 0,
        "hardware_config_digest": DIGEST,
        "toolchain_digest": DIGEST,
        "workload_digest": DIGEST,
        "configuration_digest": DIGEST,
        "configuration_bytes_digest": DIGEST,
        "input_digests": {"input": DIGEST, "test-fixture": DIGEST, "container-image": DIGEST, "container-context": DIGEST, "container-base": DIGEST},
        "evidence_root": "/evidence",
        "junit_path": f"{run_id}.xml",
        "junit_digest": DIGEST,
        "output_digest": DIGEST,
        "performance": baseline_performance(throughput),
    }
    record["performance_digest"] = _digest(record["performance"])
    record["record_digest"] = _digest(record)
    return record


def refresh_baseline(record):
    record["performance_digest"] = _digest(record["performance"])
    record["record_digest"] = _digest({key: value for key, value in record.items() if key != "record_digest"})


def catalog():
    categories = ["target", "gitlink", "release", "symbol", "factory", "api", "sample", "workflow", "url", "container"]
    result = {
        "generator": "deepstream-independent-inventory-v1",
        "generator_digest": _inventory_generator_digest(),
        "evaluation_commit": COMMIT,
        "source_tree_digest": DIGEST,
        "records": [
            {
                "id": f"inventory/{category}",
                "category": category,
                "origin": "git:probe.c" if category == "target" else f"generated/{category}",
                "digest": DIGEST,
                "component_id": "probe",
                "behavior_id": "probe/artifact",
            }
            for category in categories
        ],
        "owner_rules": [{"prefix": "", "component_id": "probe", "behavior_id": "probe/artifact"}],
        "behaviors": [
            {
                "component_id": "probe",
                "behavior_id": "probe/artifact",
                "kind": "artifact",
                "numerical_profile": "non-numerical",
                "required_run_kinds": ["unit"],
                "performance_required": False,
                "stress_required": False,
                "numerical_classes": [],
                "required_asset_ids": [],
                "portability": "portable",
                "applicability": "applicable",
            }
        ],
        "prs": [],
        "canonical_acceptance": {
            "component_id": "probe",
            "behavior_id": "probe/artifact",
            "workload_digest": DIGEST,
            "semantic_configuration_digest": DIGEST,
            "configuration_bytes_digest": DIGEST,
            "source4_inventory_id": "sample/configs/source4_1080p_dec_infer-resnet_tracker_sgie_tiled_display.txt",
            "command": "deepstream-app -c configs/source4_1080p_dec_infer-resnet_tracker_sgie_tiled_display.txt",
            "source_ids": [f"source{index}" for index in range(4)],
            "nvidia_sanity_test_id": "source4-nvidia-sanity",
            "policy_id": "policy-probe",
            "reviewers": ["reviewer-a", "reviewer-b"],
        },
        "workload_policies": [
            {
                "id": "policy-probe",
                "component_id": "probe",
                "behavior_id": "probe/artifact",
                "performance": {
                    "minimum_latency_samples": 30,
                    "baseline_run_ids": {"amd": "baseline", "nvidia": "cuda-reference"},
                    "budget": {
                        "max_regression_ratio": 1.5,
                        "max_host_bytes": 100,
                        "max_device_bytes": 100,
                        "max_peak_host_bytes": 100,
                        "max_peak_device_bytes": 100,
                    },
                },
                "stress": {
                    "restart_frame_deltas": {f"source{index}": 10 for index in range(4)},
                    "max_quiescence_seconds": 5,
                    "final_live_object_budget": 100,
                    "final_fd_budget": 100,
                    "plateau_start_restart": 50,
                    "plateau_max_growth": {"host_bytes": 0, "device_bytes": 0, "live_pools": 0, "mappings": 0},
                    "max_growth_slopes_per_hour": {"host_bytes": 1, "device_bytes": 1, "live_pools": 1, "mappings": 1},
                    "growth_warmup_restarts": 10,
                    "peak_resource_limits": {"host_bytes": 1000, "device_bytes": 1000, "live_pools": 100, "mappings": 100},
                    "max_progress_interval_seconds": 100,
                },
                "reviewers": ["reviewer-a", "reviewer-b"],
            }
        ],
    }
    pr_names = ["0", "0A", "1", "2A", "2B", "2C", "2D", "3", "4", "5", "6", "7", "8", "9", "9A", "10", "11", "12", "13"]
    result["prs"] = [
        {"id": name, "depends_on": [] if index == 0 else [pr_names[index - 1]]}
        for index, name in enumerate(pr_names)
    ]
    next(record for record in result["prs"] if record["id"] == "9A")["depends_on"] = ["8", "9"]
    result["catalog_digest"] = _digest(result)
    return result


def toolchain(backend):
    if backend == "amd":
        return {
            "runtime_name": "rocm",
            "runtime_version": "7.19",
            "gpu_architecture": "gfx1200",
            "toolchain": {
                "runtime_version": "7.19",
                "compiler": "amdclang",
                "inference_engine_version": "2.21",
                "driver_version": "amdgpu",
            },
        }
    return {
        "runtime_name": "cuda",
        "runtime_version": "13.2",
        "gpu_architecture": "sm_86",
        "toolchain": {
            "runtime_version": "13.2",
            "compiler": "nvcc",
            "inference_engine_version": "10.0",
            "driver_version": "nvidia",
        },
    }


def ledger():
    catalog_record = catalog()
    data = {
        "schema_version": 3,
        "evaluation_commit": COMMIT,
        "evaluation_platforms": [
            {"id": "amd-test", "backend": "amd", "architecture": "x86_64", "gpu": "gfx1200", "os": "linux", "driver": "amdgpu", "host": "amd-host"},
            {"id": "nvidia-test", "backend": "nvidia", "architecture": "x86_64", "gpu": "sm_86", "os": "linux", "driver": "nvidia", "host": "nvidia-host"},
        ],
        "baseline_catalog": catalog_record,
        "acceptance_run": {
            "id": "acceptance",
            "source_commit": COMMIT,
            "command": "bash build/build.sh",
            "driver_options": ["--stage-only", "--skip-deps", "--skip-artifacts", "--package"],
            "repository_root": "/nonexistent",
            "gitlink_roots": {},
            "backend_environments": {
                "amd": {
                    "gpu_vendor": "amd",
                    "rocm_path": "/opt/rocm",
                    "ds_root": "/tmp/amd",
                    "deps_root": "/tmp/deps",
                    "package_staging_root": "/tmp/amd-package",
                    "toolchain_digest": DIGEST,
                },
                "nvidia": {
                    "gpu_vendor": "nvidia",
                    "rocm_path": "",
                    "ds_root": "/tmp/nvidia",
                    "deps_root": "/tmp/nvidia-deps",
                    "package_staging_root": "/tmp/nvidia-package",
                    "toolchain_digest": DIGEST,
                },
            },
            "ds_root": "/tmp/amd",
            "deps_root": "/tmp/deps",
            "empty_roots": True,
            "empty_root_proof_path": "/evidence/empty.txt",
            "empty_root_proof_digest": DIGEST,
            "network_probe_path": "/evidence/network.txt",
            "network_probe_digest": DIGEST,
            "package_manager_probe_path": "/evidence/package-manager.txt",
            "package_manager_probe_digest": DIGEST,
            "runtime_probe_path": "/evidence/runtime.txt",
            "runtime_probe_digest": DIGEST,
            "dependency_transition_path": "/evidence/transition.txt",
            "dependency_transition_digest": DIGEST,
            "offline_cache_digest": DIGEST,
            "offline_assets": {},
            "host_allowlist_digest": DIGEST,
            "failure_shims_digest": DIGEST,
            "schedule_digest": _digest(["probe"]),
            "package_closure_digest": DIGEST,
            "runtime_closure_digest": DIGEST,
            "network_disabled": True,
            "package_managers_disabled": True,
            "runtime_closure_without_deps": True,
        },
        "container_records": [
            {
                "image_id": "inventory/container",
                "context_digest": DIGEST,
                "definition_digest": DIGEST,
                "base_image_digest": DIGEST,
                "image_digest": DIGEST,
                "oci_manifest_path": "/evidence/oci-manifest.json",
                "validation_run_id": "amd-end-to-end",
                "backend": "amd",
            }
        ],
        "baseline_runs": [baseline_run("baseline", "amd"), baseline_run("cuda-reference", "nvidia")],
        "baseline_items": [
            {
                "id": f"baseline/{record['category']}",
                "inventory_id": record["id"],
                "origin": record["origin"],
                "platform_scope": "linux-x86_64",
                "evaluation_applicability": "in-scope",
                "backend_scope": ["amd", "nvidia"],
                "digest": record["digest"],
                "component_id": "probe",
                "behavior_id": "probe/artifact",
            }
            for record in catalog_record["records"]
        ],
        "install_manifests": [
            {
                "id": "amd-manifest",
                "backend": "amd",
                "root": "/tmp/amd",
                "digest": DIGEST,
                **toolchain("amd"),
                "artifacts": [],
                "symlinks": [],
            },
            {
                "id": "nvidia-manifest",
                "backend": "nvidia",
                "root": "/tmp/nvidia",
                "digest": DIGEST,
                **toolchain("nvidia"),
                "artifacts": [
                    {"path": "libprobe.so", "digest": DIGEST, "component_id": "probe", "file_type": "elf", "backend_note": "nvidia", "backend_symbol": "ds_gpu_backend_nvidia"}
                ],
                "symlinks": [],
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
                "acceptance_run_id": "acceptance",
                "source_digest": DIGEST,
                "install_digest": DIGEST,
                "artifact_digests": {},
                "elf_dependencies": [],
                "dependency_free_artifacts": [],
                "dependency_free_evidence": {},
                "log_path": "/evidence/build-amd.log",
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
                "archive_path": "/evidence/package-amd.tar",
                "archive_format": "tar",
                "archive_digest": DIGEST,
                "log_path": "/evidence/package-amd.log",
                "log_digest": DIGEST,
                "asset_ids": [],
                "external_asset_ids": [],
                "external_asset_evidence": {},
                "unused_asset_ids": [],
                "unused_asset_evidence": {},
                "artifacts": [],
                "asset_payloads": [],
                "package_metadata": [],
                "payload_entries": [],
                "symlinks": [],
                "debian_dependencies": [],
                **toolchain("amd"),
            }
        ],
        "components": [component()],
    }
    refresh_acceptance(data)
    tensor = tensor_evidence()
    data["numerical_samples"] = {_digest(tensor): tensor}
    latency = latency_evidence()
    data["performance_samples"] = {_digest(latency): latency}
    memory = memory_evidence()
    data["memory_evidence"] = {_digest(memory): memory}
    return data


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
        "junit_path": "test.xml",
        "junit_digest": DIGEST,
    }
    if outcome == "unverified":
        result["unverified_reason"] = "missing-hardware"
    return result


def validation_run(kind="unit", outcome="passed"):
    run = {
        "run_id": f"amd-{kind}",
        "kind": kind,
        "backend": "amd",
        "platform_id": "amd-test",
        "command": f"run {kind}",
        "commit": COMMIT,
        "host": "amd-host",
        "gpu": "gfx1200",
        "evidence_root": "/evidence",
        "acceptance_run_id": "acceptance",
        "source_ids": [f"source{index}" for index in range(4)],
        "install_manifest_id": "amd-manifest",
        "manifest_digest": DIGEST,
        "package_digest": DIGEST,
        "configuration_digest": DIGEST,
        "configuration_bytes_digest": DIGEST,
        "workload_digests": {"probe/artifact": DIGEST},
        "hardware_config_digest": DIGEST,
        "toolchain_digest": DIGEST,
        "rocm": "7.19",
        "artifact_digests": {"libprobe.so": DIGEST},
        "input_digests": {"input": DIGEST, "test-fixture": DIGEST, "container-image": DIGEST, "container-context": DIGEST, "container-base": DIGEST},
        "result_digests": {"test": DIGEST},
        "test_results": [make_test_result(outcome)],
    }
    if kind != "unit":
        run["test_results"][0]["test_id"] = f"test-{kind}"
        run["result_digests"] = {f"test-{kind}": DIGEST}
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
                    "source_progress": {source: index * 10 for source in sources},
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
                {
                    "cycle": index,
                    "elapsed_seconds": index * 72,
                    "source_progress": copy.deepcopy(sources),
                    "cumulative_progress": {source: index * 10 for source in sources},
                    "fresh": True,
                }
                for index in range(1, 101)
            ],
            "restart_records": [
                {
                    "restart": index,
                    "elapsed_seconds": index * 72,
                    "source_progress": copy.deepcopy(sources),
                    "cumulative_progress": {source: index * 10 for source in sources},
                    "quiescence_seconds": 1,
                }
                for index in range(1, 101)
            ],
            "max_quiescence_seconds": 5,
            "final_live_object_budget": 100,
            "final_fd_budget": 100,
            "plateau_start_restart": 50,
            "plateau_max_growth": {"host_bytes": 0, "device_bytes": 0, "live_pools": 0, "mappings": 0},
            "max_growth_slopes_per_hour": {"host_bytes": 1, "device_bytes": 1, "live_pools": 1, "mappings": 1},
            "growth_warmup_restarts": 10,
            "peak_resource_limits": {"host_bytes": 1000, "device_bytes": 1000, "live_pools": 100, "mappings": 100},
            "outcome": outcome,
        }
    if kind == "performance":
        run["performance"] = {
            "warmup_seconds": 1,
            "measured_seconds": 1,
            "warmup_frames": 1,
            "measured_frames": 30,
            "sample_digest": _digest(latency_evidence()),
            "percentile_algorithm": "nearest-rank",
            "latency_start": "submit",
            "latency_end": "output",
            "throughput_unit": "frames/s",
            "minimum_latency_samples": 30,
            "baseline": {
                "run_id": "baseline",
                "backend": "amd",
                "commit": COMMIT,
                "digest": _digest(baseline_performance(100)),
                "hardware_config_digest": DIGEST,
                "toolchain_digest": DIGEST,
                "throughput": 100,
                "peak_host_bytes": 100,
                "peak_device_bytes": 100,
                "comparison": "baseline_throughput/current_throughput",
            },
            "profiler_digest": _digest(memory_evidence()),
            "per_stream": {
                f"source{index}": {
                    "frames": 8 if index < 2 else 7,
                    "throughput": 8 if index < 2 else 7,
                    "p50_seconds": 0.02,
                    "p95_seconds": 0.03,
                    "p99_seconds": 0.03,
                }
                for index in range(4)
            },
            "results": {
                "p50_seconds": 0.02,
                "p95_seconds": 0.03,
                "p99_seconds": 0.03,
                "throughput": 30,
                "latency_sample_count": 30,
                "peak_host_bytes": 100,
                "peak_device_bytes": 100,
                "retained_host_bytes": 100,
                "retained_device_bytes": 100,
            },
            "memory_records": [
                {
                    "process_id": "process0",
                    "device_id": "device0",
                    "peak_host_bytes": 100,
                    "peak_device_bytes": 100,
                    "retained_host_bytes": 100,
                    "retained_device_bytes": 100,
                }
            ],
            "expected_memory_consumers": [{"process_id": "process0", "device_id": "device0"}],
            "budget": {
                "max_regression_ratio": 1.5,
                "max_host_bytes": 100,
                "max_device_bytes": 100,
                "max_peak_host_bytes": 100,
                "max_peak_device_bytes": 100,
            },
        }
    return run


def _evidence_root(data):
    if id(data) not in EXECUTION_EVIDENCE_ROOTS:
        temporary = tempfile.TemporaryDirectory(prefix="parity-evidence-")
        REPOSITORY_TEMPS.append(temporary)
        EXECUTION_EVIDENCE_ROOTS[id(data)] = Path(temporary.name)
    return EXECUTION_EVIDENCE_ROOTS[id(data)]


def _write_evidence(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _iter_leaves(nodes):
    for node in nodes:
        if node["node_type"] == "leaf":
            yield node
        else:
            yield from _iter_leaves(node["children"])


def _refresh_execution_evidence(data):
    root = _evidence_root(data)
    acceptance = data["acceptance_run"]
    proofs = {
        "empty_root_proof": "empty=true\n",
        "network_probe": "network_disabled=true\n",
        "package_manager_probe": "package_managers_disabled=true\n",
        "runtime_probe": "deps_root_absent=true\n",
        "dependency_transition": "dependency_root_sealed=true\n",
    }
    for prefix, content in proofs.items():
        path = root / f"{prefix}.txt"
        acceptance[f"{prefix}_path"] = str(path)
        acceptance[f"{prefix}_digest"] = _write_evidence(path, content)
    for reference in data["baseline_runs"]:
        reference["evidence_root"] = str(root)
        reference["junit_path"] = f"{reference['run_id']}.xml"
        path = root / reference["junit_path"]
        content = (
            f'<testsuite name="{reference["run_id"]}" component="{reference["run_id"]}" '
            f'backend="{reference["backend"]}" tests="{reference["expected"]}" '
            f'failures="{reference["failed"]}" errors="0" skipped="{reference["unverified"]}"></testsuite>\n'
        )
        reference["junit_digest"] = _write_evidence(path, content)
    for component in _iter_leaves(data["components"]):
        for run in component["validation_runs"]:
            run["evidence_root"] = str(root)
            for test in run["test_results"]:
                test["junit_path"] = f"{run['run_id']}/{test['test_id']}.xml"
                path = root / test["junit_path"]
                failures = test["failed"] if test["outcome"] == "failed" else 0
                content = (
                    f'<testsuite name="{test["test_id"]}" component="{component["id"]}" '
                    f'backend="{run["backend"]}" tests="{test["expected"]}" '
                    f'failures="{failures}" errors="0" skipped="{test["unverified"]}"></testsuite>\n'
                )
                test["junit_digest"] = _write_evidence(path, content)
    for index, record in enumerate(data["build_records"]):
        path = root / f"build-{record['backend']}-{index}.log"
        record["log_path"] = str(path)
        record["log_digest"] = _write_evidence(path, f"command={record['command']}\nexit=0\n")
    for index, record in enumerate(data["package_records"]):
        path = root / f"package-{record['backend']}-{index}.log"
        record["log_path"] = str(path)
        record["log_digest"] = _write_evidence(path, f"command={record['command']}\nexit=0\n")


def refresh_acceptance(data):
    _refresh_execution_evidence(data)
    platforms = {platform["backend"]: platform for platform in data["evaluation_platforms"]}
    for platform in platforms.values():
        platform["hardware_config_digest"] = _digest(
            {key: platform[key] for key in ("architecture", "gpu", "os", "driver", "host")}
        )
    manifests = {manifest["backend"]: manifest for manifest in data["install_manifests"]}
    for backend, manifest in manifests.items():
        platform = platforms[backend]
        manifest["hardware_config_digest"] = platform["hardware_config_digest"]
        manifest["toolchain_digest"] = _digest(manifest["toolchain"])
        platform["toolchain_digest"] = manifest["toolchain_digest"]
        data["acceptance_run"]["backend_environments"][backend]["toolchain_digest"] = manifest["toolchain_digest"]
        manifest["digest"] = _digest({key: value for key, value in manifest.items() if key != "digest"})
    for record in data["build_records"]:
        record["install_digest"] = manifests[record["backend"]]["digest"]
    for package in data["package_records"]:
        manifest = next(item for item in data["install_manifests"] if item["id"] == package["install_manifest_id"])
        package["manifest_digest"] = manifest["digest"]
        package["package_digest"] = _digest(
            {key: value for key, value in package.items() if key != "package_digest"}
        )
    for reference in data["baseline_runs"]:
        platform = platforms[reference["backend"]]
        reference["hardware_config_digest"] = platform["hardware_config_digest"]
        reference["toolchain_digest"] = platform["toolchain_digest"]
        refresh_baseline(reference)
    for component in data["components"]:
        if component["node_type"] != "leaf":
            continue
        for run in component["validation_runs"]:
            manifest = next(item for item in data["install_manifests"] if item["id"] == run["install_manifest_id"])
            package = next(item for item in data["package_records"] if item["backend"] == run["backend"])
            run["manifest_digest"] = manifest["digest"]
            run["package_digest"] = package["package_digest"]
            run["hardware_config_digest"] = manifest["hardware_config_digest"]
            run["toolchain_digest"] = manifest["toolchain_digest"]
            if run["kind"] == "performance":
                baseline = run["performance"]["baseline"]
                reference = next(item for item in data["baseline_runs"] if item["run_id"] == baseline["run_id"])
                baseline["hardware_config_digest"] = reference["hardware_config_digest"]
                baseline["toolchain_digest"] = reference["toolchain_digest"]
                baseline["digest"] = reference["performance_digest"]
    data["acceptance_run"]["package_closure_digest"] = _digest(data["package_records"])
    data["acceptance_run"]["runtime_closure_digest"] = _digest(
        [record["elf_dependencies"] for record in data["build_records"]]
    )


def mark_passing(data, kind="unit", outcome="passed"):
    amd_manifest = next(manifest for manifest in data["install_manifests"] if manifest["backend"] == "amd")
    if not amd_manifest["artifacts"]:
        amd_manifest["artifacts"].append(
            {"path": "libprobe.so", "digest": DIGEST, "component_id": "probe", "file_type": "elf", "backend_note": "amd", "backend_symbol": "ds_gpu_backend_amd"}
        )
    package = data["package_records"][0]
    package["artifacts"] = [{"path": "libprobe.so", "digest": DIGEST, "component_id": "probe"}]
    package["payload_entries"] = [{"path": "libprobe.so", "digest": DIGEST}]
    data["build_records"][0]["artifact_digests"] = {"libprobe.so": DIGEST}
    data["build_records"][0]["dependency_free_artifacts"] = ["libprobe.so"]
    data["build_records"][0]["dependency_free_evidence"] = {"libprobe.so": DIGEST}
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
        nvidia_run["run_id"] = nvidia_run["run_id"].replace("amd-", "nvidia-", 1)
        nvidia_run["platform_id"] = "nvidia-test"
        nvidia_run["gpu"] = "sm_86"
        nvidia_run["host"] = "nvidia-host"
        nvidia_run["install_manifest_id"] = "nvidia-manifest"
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
        record.update(toolchain("nvidia"))
        data["package_records"].append(record)
    if not any(record["backend"] == "nvidia" for record in data["build_records"]):
        build = copy.deepcopy(data["build_records"][0])
        build["backend"] = "nvidia"
        build["root"] = "/tmp/nvidia"
        build["sysroot"] = "/tmp/nvidia-deps"
        data["build_records"].append(build)
    refresh_acceptance(data)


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
    add_component_catalog(data, other)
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
            "license_evidence": DIGEST,
            "amd_use": {"allowed": False, "grant_evidence": DIGEST, "reviewer": "test"},
            "redistribution": {"allowed": False, "grant_evidence": DIGEST, "reviewer": "test"},
        }
    ]
    node["behaviors"][0]["required_asset_ids"] = ["restricted"]
    data["baseline_catalog"]["behaviors"][0]["required_asset_ids"] = ["restricted"]
    refresh_catalog(data)
    data["package_records"][0]["external_asset_ids"] = ["restricted"]
    data["package_records"][0]["external_asset_evidence"] = {
        "restricted": {"reason": "license", "reviewer": "test"}
    }
    mark_passing(data)
    with pytest.raises(ParityError, match="unlicensed AMD asset"):
        validate_ledger(data)


def test_failed_stress_observation_is_valid():
    data = ledger()
    set_stress_required(data)
    data["components"][0]["validation_runs"] = [validation_run("stress", "failed")]
    refresh_acceptance(data)
    validate_ledger(data)


def test_short_passing_stress_is_rejected():
    data = ledger()
    set_stress_required(data)
    mark_passing(data, "stress")
    data["components"][0]["validation_runs"][0]["stress"]["duration_seconds"] = 10
    with pytest.raises(ParityError, match="short stress run"):
        validate_ledger(data)


def test_performance_regression_is_rejected():
    data = ledger()
    set_performance_required(data)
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
    group["installed_artifacts"] = {"amd": [], "nvidia": []}
    group["source_targets"] = []
    group["required_backends"] = ["amd", "nvidia"]
    group["children"] = [leaf]
    data["components"] = [group]
    validate_ledger(data)
    dependent = component()
    dependent["id"] = "dependent"
    dependent["depends_on"] = ["group"]
    dependent["installed_artifacts"] = {"amd": [], "nvidia": []}
    dependent["reviewed_addition"] = {"reviewer": "test", "rationale": "new"}
    add_component_catalog(data, dependent)
    data["components"].append(dependent)
    validate_ledger(data)
    dependent["depends_on"] = ["missing"]
    with pytest.raises(ParityError, match="unknown dependency"):
        validate_ledger(data)


def test_failed_stress_cannot_support_passing_behavior():
    data = ledger()
    set_stress_required(data)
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
    with pytest.raises(ParityError, match="run package mismatch"):
        validate_ledger(data, full_parity=True)


def test_full_parity_requires_amd_evidence_even_for_nvidia_scope():
    data = ledger()
    mark_passing(data)
    add_nvidia_package(data)
    node = data["components"][0]
    node["validation_runs"] = [node["validation_runs"][1]]
    _materialize_installs(data)
    refresh_acceptance(data)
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
            "license_evidence": DIGEST,
            "amd_use": {"allowed": True, "grant_evidence": DIGEST, "reviewer": "test"},
            "redistribution": {"allowed": False, "grant_evidence": DIGEST, "reviewer": "test"},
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
    set_workflow(data)
    for reference in data["baseline_runs"]:
        reference["performance"]["throughput"] = 30
        reference["performance"]["measured_frames"] = 30
        refresh_baseline(reference)
    for run in data["components"][0]["validation_runs"]:
        if run["kind"] == "performance":
            reference = next(item for item in data["baseline_runs"] if item["run_id"] == run["performance"]["baseline"]["run_id"])
            run["performance"]["baseline"]["throughput"] = 30
            run["performance"]["baseline"]["digest"] = reference["performance_digest"]
    refresh_acceptance(data)
    _materialize_installs(data)
    refresh_acceptance(data)
    with pytest.raises(ParityError, match="missing .* evidence"):
        validate_ledger(data, full_parity=True)


def test_placeholder_baseline_fails_full_parity():
    data = ledger()
    mark_passing(data)
    add_nvidia_package(data)
    data["components"][0]["behaviors"][0]["baseline"] = "unverified"
    _materialize_installs(data)
    refresh_acceptance(data)
    with pytest.raises(ParityError, match="placeholder baseline"):
        validate_ledger(data, full_parity=True)


def _refresh_catalog_digest(data):
    data["baseline_catalog"]["catalog_digest"] = _digest(
        {key: value for key, value in data["baseline_catalog"].items() if key != "catalog_digest"}
    )


def _test_git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout.strip()


def _bind_commit(value, commit):
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {"evaluation_commit", "source_commit", "commit"}:
                value[key] = commit
            else:
                _bind_commit(item, commit)
    elif isinstance(value, list):
        for item in value:
            _bind_commit(item, commit)


def _write_catalog_template(data, root):
    template = {
        key: value
        for key, value in data["baseline_catalog"].items()
        if key not in {"evaluation_commit", "source_tree_digest", "catalog_digest"}
    }
    path = root / CATALOG_RELPATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(template, sort_keys=True, indent=2) + "\n")


def _refresh_repository_metadata(data):
    root = Path(data["acceptance_run"]["repository_root"])
    commit = _test_git(root, "rev-parse", "HEAD")
    _bind_commit(data, commit)
    entries = _repository_entries(root, commit)
    data["baseline_catalog"]["source_tree_digest"] = _source_tree_digest(entries)
    for record in data["build_records"]:
        record["source_digest"] = data["baseline_catalog"]["source_tree_digest"]
    if data["container_records"]:
        for container in data["container_records"]:
            image_id = container["image_id"]
            for reference in data["baseline_runs"]:
                reference["input_digests"][f"container-image:{image_id}"] = container["image_digest"]
                reference["input_digests"][f"container-context:{image_id}"] = container["context_digest"]
                reference["input_digests"][f"container-base:{image_id}"] = container["base_image_digest"]
            for component in data["components"]:
                if component["node_type"] == "leaf":
                    for run in component["validation_runs"]:
                        run["input_digests"][f"container-image:{image_id}"] = container["image_digest"]
                        run["input_digests"][f"container-context:{image_id}"] = container["context_digest"]
                        run["input_digests"][f"container-base:{image_id}"] = container["base_image_digest"]
    for reference in data["baseline_runs"]:
        refresh_baseline(reference)
    refresh_acceptance(data)
    _refresh_catalog_digest(data)


def _refresh_archive(data, backend):
    manifest = next(item for item in data["install_manifests"] if item["backend"] == backend)
    if not Path(manifest["root"]).is_dir():
        return
    package = next(item for item in data["package_records"] if item["backend"] == backend)
    archive_path = Path(package["archive_path"])
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "w") as archive:
        for item in package["payload_entries"]:
            path = Path(manifest["root"]) / item["path"]
            if path.is_file():
                archive.add(path, arcname=item["path"])
    package["archive_format"] = "tar"
    package["archive_digest"] = "sha256:" + hashlib.sha256(archive_path.read_bytes()).hexdigest()


def _materialize_installs(data):
    for backend in ("amd", "nvidia"):
        temporary = tempfile.TemporaryDirectory(prefix=f"parity-install-{backend}-")
        REPOSITORY_TEMPS.append(temporary)
        root = Path(temporary.name)
        manifest = next(item for item in data["install_manifests"] if item["backend"] == backend)
        manifest["root"] = str(root)
        data["acceptance_run"]["backend_environments"][backend]["ds_root"] = str(root)
        if backend == "amd":
            data["acceptance_run"]["ds_root"] = str(root)
        package = next(item for item in data["package_records"] if item["backend"] == backend)
        package["archive_path"] = str(root / f"deepstream-{backend}.tar")
        for artifact in manifest["artifacts"]:
            path = root / artifact["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"probe payload\n")
            digest = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
            artifact["digest"] = digest
            for record in data["build_records"]:
                if record["backend"] == backend and artifact["path"] in record["artifact_digests"]:
                    record["artifact_digests"][artifact["path"]] = digest
            for item in package["artifacts"]:
                if item["path"] == artifact["path"]:
                    item["digest"] = digest
            for item in package["payload_entries"]:
                if item["path"] == artifact["path"]:
                    item["digest"] = digest
            for component in _iter_leaves(data["components"]):
                for run in component["validation_runs"]:
                    if run["backend"] == backend and artifact["path"] in run["artifact_digests"]:
                        run["artifact_digests"][artifact["path"]] = digest
        for record in data["build_records"]:
            if record["backend"] == backend:
                record["root"] = str(root)
        _refresh_archive(data, backend)


def _materialize_offline_release(data):
    temporary = tempfile.TemporaryDirectory(prefix="parity-release-")
    REPOSITORY_TEMPS.append(temporary)
    archive_path = Path(temporary.name) / "probe.tar"
    members = {"libprobe.so": b"EXPORT probe\n", "libcompanion.so": b"companion\n"}
    with tarfile.open(archive_path, "w") as archive:
        for path, content in members.items():
            info = tarfile.TarInfo(path)
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
    data["acceptance_run"]["offline_assets"] = {
        "https://example.invalid/probe.deb": {
            "source_path": "build/models.txt",
            "path": str(archive_path),
            "digest": "sha256:" + hashlib.sha256(archive_path.read_bytes()).hexdigest(),
            "members": [
                {
                    "path": "libprobe.so",
                    "digest": "sha256:" + hashlib.sha256(members["libprobe.so"]).hexdigest(),
                    "exports": ["probe"],
                    "dynamic": [],
                },
                {
                    "path": "libcompanion.so",
                    "digest": "sha256:" + hashlib.sha256(members["libcompanion.so"]).hexdigest(),
                    "exports": [],
                    "dynamic": ["libcompanion.so"],
                },
            ],
        }
    }


def _materialize_container_manifests(data):
    root = _evidence_root(data)
    for index, container in enumerate(data["container_records"]):
        path = root / f"oci-{index}.json"
        container["oci_manifest_path"] = str(path)
        container["image_digest"] = _write_evidence(
            path,
            json.dumps({"schemaVersion": 2, "mediaType": "application/vnd.oci.image.manifest.v1+json"}, sort_keys=True) + "\n",
        )


def _new_repository(data):
    temporary = tempfile.TemporaryDirectory(prefix="parity-mini-")
    REPOSITORY_TEMPS.append(temporary)
    root = Path(temporary.name)
    _test_git(root, "init", "-q")
    _test_git(root, "config", "user.name", "Parity Test")
    _test_git(root, "config", "user.email", "parity@example.invalid")
    for directory in ("includes", "example_prompts", "src/apps/probe", "build", "src", "configs"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    (root / "probe.c").write_text("int probe(void) { return 0; }\n")
    (root / "includes/probe.h").write_text("int probe(void);\n")
    (root / "Dockerfile").write_text("FROM scratch\n")
    (root / "example_prompts/probe.md").write_text("probe workflow\n")
    (root / "src/apps/probe/Makefile").write_text("all:\n\ttrue\n")
    (root / "src/factory.c").write_text("GST_ELEMENT_REGISTER(probe);\n")
    (root / "src/dynamic.c").write_text("dlopen(\"libprobe.so\", 0);\n")
    (root / "build/models.txt").write_text("https://example.invalid/probe.deb\n")
    config_path = "configs/source4_1080p_dec_infer-resnet_tracker_sgie_tiled_display.txt"
    (root / config_path).write_text("source4 fixture configuration\n")
    _test_git(root, "add", ".")
    _test_git(root, "commit", "-q", "-m", "base")
    gitlink_commit = _test_git(root, "rev-parse", "HEAD")
    nested_temporary = tempfile.TemporaryDirectory(prefix="parity-nested-")
    REPOSITORY_TEMPS.append(nested_temporary)
    nested = Path(nested_temporary.name)
    _test_git(root, "clone", "-q", str(root), str(nested))
    for record in data["baseline_catalog"]["prs"]:
        _test_git(root, "commit", "--allow-empty", "-q", "-m", f"merge {record['id']}")
        record["integration_commit"] = _test_git(root, "rev-parse", "HEAD")
    _test_git(root, "update-index", "--add", "--cacheinfo", f"160000,{gitlink_commit},vendor/probe")
    data["acceptance_run"]["repository_root"] = str(root)
    data["acceptance_run"]["gitlink_roots"] = {"vendor/probe": str(nested)}
    _write_catalog_template(data, root)
    _test_git(root, "add", CATALOG_RELPATH)
    _test_git(root, "commit", "-q", "-m", "catalog scaffold")
    _materialize_offline_release(data)
    records = _source_inventory(root, _test_git(root, "rev-parse", "HEAD"), data["acceptance_run"]["gitlink_roots"], data["baseline_catalog"]["owner_rules"], data["acceptance_run"].get("offline_assets", {}))
    data["baseline_catalog"]["records"] = records
    data["baseline_items"] = [
        {
            "id": f"baseline/{record['id']}",
            "inventory_id": record["id"],
            "origin": record["origin"],
            "platform_scope": "linux-x86_64",
            "evaluation_applicability": "in-scope",
            "backend_scope": ["amd", "nvidia"],
            "digest": record["digest"],
            "component_id": "probe",
            "behavior_id": "probe/artifact",
        }
        for record in records
    ]
    source4 = next(record for record in records if record["id"] == data["baseline_catalog"]["canonical_acceptance"]["source4_inventory_id"])
    data["baseline_catalog"]["canonical_acceptance"]["configuration_bytes_digest"] = source4["digest"]
    data["container_records"] = [
        {
            "image_id": record["id"],
            "context_digest": record["digest"],
            "definition_digest": record["digest"],
            "base_image_digest": DIGEST,
            "image_digest": "sha256:" + "1" * 64,
            "validation_run_id": "amd-end-to-end",
            "backend": "amd",
        }
        for record in records if record["category"] == "container"
    ]
    _materialize_container_manifests(data)
    _write_catalog_template(data, root)
    _test_git(root, "add", CATALOG_RELPATH)
    _test_git(root, "commit", "-q", "-m", "parity fixture")
    (root / "vendor/probe").mkdir(parents=True, exist_ok=True)
    _materialize_installs(data)
    _refresh_repository_metadata(data)


def refresh_catalog(data):
    _refresh_catalog_digest(data)
    root = Path(data["acceptance_run"]["repository_root"])
    if not root.is_dir():
        return
    _write_catalog_template(data, root)
    _test_git(root, "add", CATALOG_RELPATH)
    changed = subprocess.run(["git", "-C", str(root), "diff", "--cached", "--quiet"], check=False).returncode
    if changed:
        _test_git(root, "commit", "-q", "-m", "update parity catalog")
    _refresh_repository_metadata(data)


def set_stress_required(data):
    data["components"][0]["behaviors"][0]["stress_required"] = True
    data["baseline_catalog"]["behaviors"][0]["stress_required"] = True
    refresh_catalog(data)


def set_performance_required(data):
    data["components"][0]["behaviors"][0]["performance_required"] = True
    data["baseline_catalog"]["behaviors"][0]["performance_required"] = True
    refresh_catalog(data)


def set_workflow(data):
    data["components"][0]["behaviors"][0]["kind"] = "workflow"
    data["baseline_catalog"]["behaviors"][0]["kind"] = "workflow"
    refresh_catalog(data)


def set_numerical_profile(data, profile, classes=None, **fields):
    item = data["components"][0]["behaviors"][0]
    record = data["baseline_catalog"]["behaviors"][0]
    item["numerical_profile"] = profile
    record["numerical_profile"] = profile
    if classes is not None:
        item["numerical_classes"] = classes
        record["numerical_classes"] = classes
    for key, value in fields.items():
        item[key] = value
        record[key] = value
    refresh_catalog(data)


def add_component_catalog(data, component):
    for item in component["behaviors"]:
        if any(
            record["component_id"] == component["id"] and record["behavior_id"] == item["id"]
            for record in data["baseline_catalog"]["behaviors"]
        ):
            continue
        record = {
            "component_id": component["id"],
            "behavior_id": item["id"],
            "kind": item["kind"],
            "numerical_profile": item["numerical_profile"],
            "required_run_kinds": component["validation_profile"]["required_run_kinds"],
            "performance_required": item.get("performance_required", False),
            "stress_required": item.get("stress_required", False),
            "numerical_classes": item.get("numerical_classes", []),
            "required_asset_ids": item["required_asset_ids"],
            "portability": component["portability"],
            "applicability": component["applicability"],
        }
        if "criterion" in component["applicability_evidence"]:
            record["nvidia_only_criterion"] = component["applicability_evidence"]["criterion"]
        data["baseline_catalog"]["behaviors"].append(record)
    refresh_catalog(data)


def make_oracle(threshold):
    policy = numerical_policy("tensor", "elementwise-error", "FP32")
    threshold = copy.deepcopy(threshold)
    if "atol" in threshold or "rtol" in threshold:
        merged = copy.deepcopy(policy["threshold"])
        merged.update(threshold)
        threshold = merged
    sample = tensor_evidence()
    oracle = {
        "metric": "elementwise-error",
        "scope": "per-element",
        "aggregation": policy["aggregation"],
        "units": policy["units"],
        "binding_datatype": "FP32",
        "comparator": policy["comparator"],
        "comparator_version": policy["comparator_version"],
        "reference_run_id": "cuda-reference",
        "reference_digest": DIGEST,
        "sample_count": 1,
        "threshold": threshold,
        "policy": {key: policy[key] for key in ("name", "version", "digest")},
        "policy_threshold": copy.deepcopy(policy["threshold"]),
        "measured": {
            "validation_run_id": "amd-unit",
            "test_id": "test",
            "value": normalized_tensor_error(sample, threshold["atol"], threshold["rtol"]) if "atol" in threshold or "rtol" in threshold else 0.5,
            "sample_count": 1,
            "raw_digest": _digest(sample),
            "result_digest": DIGEST,
        },
        "nan_inf_policy": "error",
    }
    if threshold != policy["threshold"]:
        oracle["relaxation_approval"] = {
            "reviewers": ["reviewer-a", "reviewer-b"],
            "distributional_evidence": DIGEST,
        }
    return oracle


def test_normalized_tensor_oracle_passes():
    data = ledger()
    mark_passing(data)
    set_numerical_profile(data, "tensor")
    behavior = data["components"][0]["behaviors"][0]
    behavior["oracles"] = [make_oracle({"atol": 0.01})]
    validate_ledger(data)


def test_tensor_rejects_unrelated_scalar_reference():
    data = ledger()
    mark_passing(data)
    set_numerical_profile(data, "tensor")
    behavior = data["components"][0]["behaviors"][0]
    behavior["oracles"] = [make_oracle({"rtol": 0.01})]
    behavior["oracles"][0]["reference_value"] = 1e9
    with pytest.raises(ParityError):
        validate_ledger(data)


def make_full_acceptance(data):
    mark_passing(data)
    node = data["components"][0]
    behavior = node["behaviors"][0]
    behavior["kind"] = "workflow"
    behavior["stress_required"] = True
    catalog_behavior = data["baseline_catalog"]["behaviors"][0]
    catalog_behavior["kind"] = "workflow"
    catalog_behavior["stress_required"] = True
    refresh_catalog(data)
    for reference in data["baseline_runs"]:
        reference["performance"]["throughput"] = 30
        reference["performance"]["measured_frames"] = 30
        refresh_baseline(reference)
    runs = []
    for backend in ("amd", "nvidia"):
        for kind in ("unit", "integration", "end-to-end", "performance", "stress"):
            run = validation_run(kind)
            if backend == "nvidia":
                run["backend"] = "nvidia"
                run["run_id"] = run["run_id"].replace("amd-", "nvidia-", 1)
                run["platform_id"] = "nvidia-test"
                run["gpu"] = "sm_86"
                run["host"] = "nvidia-host"
                run["install_manifest_id"] = "nvidia-manifest"
                del run["rocm"]
                run["cuda"] = "13.2"
            if kind == "performance":
                baseline = run["performance"]["baseline"]
                baseline["run_id"] = "baseline" if backend == "amd" else "cuda-reference"
                baseline["backend"] = backend
                baseline["throughput"] = 30
                reference = next(item for item in data["baseline_runs"] if item["run_id"] == baseline["run_id"])
                baseline["digest"] = reference["performance_digest"]
            if kind == "end-to-end":
                run["command"] = data["baseline_catalog"]["canonical_acceptance"]["command"]
            if backend == "nvidia" and kind == "end-to-end":
                run["test_results"][0]["test_id"] = "source4-nvidia-sanity"
                run["result_digests"] = {"source4-nvidia-sanity": DIGEST}
            runs.append(run)
    node["validation_runs"] = runs
    refresh_acceptance(data)
    _new_repository(data)


def test_valid_full_parity():
    data = ledger()
    make_full_acceptance(data)
    validate_ledger(data, full_parity=True)


def test_portable_exclusion_requires_typed_reviewed_evidence():
    data = ledger()
    make_full_acceptance(data)
    node = data["components"][0]
    node["applicability"] = "not-applicable"
    for item in data["baseline_items"]:
        item["evaluation_applicability"] = "out-of-scope"
    data["baseline_catalog"]["behaviors"][0]["applicability"] = "not-applicable"
    refresh_catalog(data)
    with pytest.raises(ParityError, match="unreviewed exclusion"):
        validate_ledger(data, full_parity=True)


def test_required_kind_cannot_use_other_backend_without_full_parity():
    data = ledger()
    mark_passing(data)
    node = data["components"][0]
    node["validation_profile"]["required_run_kinds"] = ["unit", "integration"]
    data["baseline_catalog"]["behaviors"][0]["required_run_kinds"] = ["unit", "integration"]
    refresh_catalog(data)
    node["validation_runs"].append(validation_run("integration"))
    refresh_acceptance(data)
    with pytest.raises(ParityError, match="missing nvidia integration evidence"):
        validate_ledger(data)


def test_failed_current_evidence_blocks_even_when_kind_is_not_required():
    data = ledger()
    mark_passing(data)
    data["components"][0]["validation_runs"].append(validation_run("integration", "failed"))
    refresh_acceptance(data)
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
    add_component_catalog(data, data["components"][0])
    with pytest.raises(ParityError, match="missing expected .* passing evidence"):
        validate_ledger(data)


def test_numerical_profile_requires_oracles():
    data = ledger()
    mark_passing(data)
    set_numerical_profile(data, "tensor")
    with pytest.raises(ParityError):
        validate_ledger(data)


def test_numerical_policy_cannot_be_self_certified():
    data = ledger()
    mark_passing(data)
    item = data["components"][0]["behaviors"][0]
    set_numerical_profile(data, "tensor")
    item["oracles"] = [make_oracle({"atol": 1.0, "rtol": 1.0})]
    item["oracles"][0]["policy_threshold"] = {"atol": 1.0, "rtol": 1.0}
    with pytest.raises(ParityError, match="policy threshold mismatch"):
        validate_ledger(data)


def test_numerical_relaxation_requires_distinct_reviewers():
    data = ledger()
    mark_passing(data)
    item = data["components"][0]["behaviors"][0]
    set_numerical_profile(data, "tensor")
    item["oracles"] = [make_oracle({"atol": 0.01})]
    item["oracles"][0]["relaxation_approval"]["reviewers"] = ["same", "same"]
    with pytest.raises(ParityError):
        validate_ledger(data)


def test_negative_numerical_error_is_rejected():
    data = ledger()
    mark_passing(data)
    item = data["components"][0]["behaviors"][0]
    set_numerical_profile(data, "tensor")
    item["oracles"] = [make_oracle({"atol": 0.01})]
    item["oracles"][0]["measured"]["value"] = -1
    with pytest.raises(ParityError, match="tensor comparator mismatch"):
        validate_ledger(data)


def test_detector_requires_per_class_map_and_recall():
    data = ledger()
    mark_passing(data)
    item = data["components"][0]["behaviors"][0]
    set_numerical_profile(data, "detector", classes=["car", "person"])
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
    add_component_catalog(data, other)
    data["components"].append(other)
    data["install_manifests"][0]["artifacts"][0]["component_id"] = "other"
    with pytest.raises(ParityError, match="duplicate artifact owner"):
        validate_ledger(data)


def test_group_cannot_own_artifact():
    data = ledger()
    mark_passing(data)
    group = make_group(data["components"][0])
    group["id"] = "group"
    group["installed_artifacts"] = {"amd": ["rogue.so"], "nvidia": []}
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
            "license_evidence": DIGEST,
            "amd_use": {"allowed": False, "grant_evidence": DIGEST, "reviewer": "test"},
            "redistribution": {"allowed": True, "grant_evidence": DIGEST, "reviewer": "test"},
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
    set_stress_required(data)
    mark_passing(data, "stress")
    stress = data["components"][0]["validation_runs"][0]["stress"]
    stress["cycle_records"][1]["cycle"] = 1
    with pytest.raises(ParityError, match="dynamic-cycle identities"):
        validate_ledger(data)


def test_stress_sources_cannot_be_omitted():
    data = ledger()
    set_stress_required(data)
    mark_passing(data, "stress")
    stress = data["components"][0]["validation_runs"][0]["stress"]
    del stress["cycle_records"][0]["source_progress"]["source3"]
    with pytest.raises(ParityError, match="cycle source mismatch"):
        validate_ledger(data)


def test_stress_restart_delta_is_fixed():
    data = ledger()
    set_stress_required(data)
    mark_passing(data, "stress")
    stress = data["components"][0]["validation_runs"][0]["stress"]
    stress["restart_records"][0]["source_progress"]["source0"] = 11
    with pytest.raises(ParityError, match="restart frame deltas"):
        validate_ledger(data)


def test_stress_growth_is_derived_from_checkpoints():
    data = ledger()
    set_stress_required(data)
    mark_passing(data, "stress")
    stress = data["components"][0]["validation_runs"][0]["stress"]
    stress["checkpoints"][-1]["host_bytes"] = 10000
    with pytest.raises(ParityError, match="resource growth|peak resource budget"):
        validate_ledger(data)


def test_performance_baseline_must_resolve():
    data = ledger()
    set_performance_required(data)
    mark_passing(data, "performance")
    data["components"][0]["validation_runs"][0]["performance"]["baseline"]["run_id"] = "unknown"
    with pytest.raises(ParityError, match="unknown performance baseline"):
        validate_ledger(data)


def test_performance_throughput_is_cross_checked():
    data = ledger()
    set_performance_required(data)
    mark_passing(data, "performance")
    data["components"][0]["validation_runs"][0]["performance"]["results"]["throughput"] = 10
    with pytest.raises(ParityError, match="aggregate throughput mismatch"):
        validate_ledger(data)


def test_performance_toolchain_must_match_baseline():
    data = ledger()
    set_performance_required(data)
    mark_passing(data, "performance")
    data["components"][0]["validation_runs"][0]["performance"]["baseline"]["toolchain_digest"] = "sha256:" + "1" * 64
    with pytest.raises(ParityError, match="performance toolchain mismatch"):
        validate_ledger(data)


def test_performance_stream_percentiles_are_ordered():
    data = ledger()
    set_performance_required(data)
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
    other["installed_artifacts"] = {"amd": [], "nvidia": []}
    other["no_installed_artifact_disposition"] = {"reviewer": "test", "rationale": "header-only ABI test"}
    other["build_method"] = "no-build"
    other["applicability_evidence"].update(criterion="cuda-binary", negative_test_ids=["amd-negative"])
    other["behaviors"][0]["id"] = "other/artifact"
    other["behaviors"][0]["expected_test_ids"] = ["nv-positive"]
    for run in other["validation_runs"]:
        run["run_id"] = f"other-{run['run_id']}"
        run["workload_digests"] = {"other/artifact": DIGEST}
        run["test_results"][0]["behavior_ids"] = ["other/artifact"]
        run["test_results"][0]["artifact_paths"] = []
        run["test_results"][0]["test_id"] = "amd-negative" if run["backend"] == "amd" else "nv-positive"
        run["result_digests"] = {run["test_results"][0]["test_id"]: DIGEST}
        if run["backend"] == "amd":
            run["test_results"][0]["evidence_role"] = "negative"
            run["test_results"][0]["rejection"] = {
                "behavior_id": "other/artifact",
                "configuration_digest": DIGEST,
                "diagnostic": "CUDA binary rejected on AMD",
            }
    add_component_catalog(data, other)
    data["components"].append(other)
    data["components"][0]["depends_on"] = ["other"]
    data["components"][0]["dependency_kinds"] = {"other": {"kind": "runtime", "backend": "amd"}}
    refresh_acceptance(data)
    with pytest.raises(ParityError, match="NVIDIA-only AMD runtime dependency"):
        validate_ledger(data)


def test_positive_test_cannot_double_as_nvidia_only_rejection():
    data = ledger()
    mark_passing(data)
    node = data["components"][0]
    node["portability"] = "nvidia-only"
    node["required_backends"] = ["nvidia"]
    for item in data["baseline_items"]:
        item["evaluation_applicability"] = "nvidia-only"
        item["backend_scope"] = ["nvidia"]
    data["baseline_catalog"]["behaviors"][0]["portability"] = "nvidia-only"
    data["baseline_catalog"]["behaviors"][0]["nvidia_only_criterion"] = "cuda-binary"
    refresh_catalog(data)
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
            "license_evidence": DIGEST,
            "amd_use": {"allowed": True, "grant_evidence": DIGEST, "reviewer": "test"},
            "redistribution": {"allowed": True, "grant_evidence": DIGEST, "reviewer": "test"},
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
    group["installed_artifacts"] = {"amd": [], "nvidia": []}
    group["required_backends"] = ["amd", "nvidia"]
    group["children"] = [leaf]
    dependent = copy.deepcopy(leaf)
    dependent["id"] = "dependent"
    dependent["reviewed_addition"] = {"reviewer": "test", "rationale": "header-only addition"}
    dependent["installed_artifacts"] = {"amd": [], "nvidia": []}
    dependent["no_installed_artifact_disposition"] = {"reviewer": "test", "rationale": "header-only"}
    dependent["build_method"] = "no-build"
    dependent["depends_on"] = ["group"]
    dependent["dependency_kinds"] = {"group": {"kind": "runtime"}}
    dependent["behaviors"][0]["id"] = "dependent/artifact"
    dependent["behaviors"][0]["expected_test_ids"] = ["dependent-test"]
    for run in dependent["validation_runs"]:
        run["run_id"] = f"dependent-{run['run_id']}"
        run["workload_digests"] = {"dependent/artifact": DIGEST}
        run["test_results"][0]["behavior_ids"] = ["dependent/artifact"]
        run["test_results"][0]["artifact_paths"] = []
        run["test_results"][0]["test_id"] = "dependent-test"
        run["result_digests"] = {"dependent-test": DIGEST}
    add_component_catalog(data, dependent)
    data["components"] = [group, dependent]
    refresh_acceptance(data)
    validate_ledger(data)


def rename_backend_artifact(data, backend, old_path, new_path):
    node = data["components"][0]
    node["installed_artifacts"][backend] = [new_path if path == old_path else path for path in node["installed_artifacts"][backend]]
    manifest = next(item for item in data["install_manifests"] if item["backend"] == backend)
    for artifact in manifest["artifacts"]:
        if artifact["path"] == old_path:
            artifact["path"] = new_path
            artifact["file_type"] = "wheel" if new_path.endswith(".whl") else "elf"
    for record in data["build_records"]:
        if record["backend"] == backend and old_path in record["artifact_digests"]:
            record["artifact_digests"][new_path] = record["artifact_digests"].pop(old_path)
        if record["backend"] == backend and old_path in record["dependency_free_artifacts"]:
            record["dependency_free_artifacts"] = [new_path if path == old_path else path for path in record["dependency_free_artifacts"]]
            record["dependency_free_evidence"][new_path] = record["dependency_free_evidence"].pop(old_path)
    for package in data["package_records"]:
        if package["backend"] != backend:
            continue
        for collection in ("artifacts", "payload_entries"):
            for item in package[collection]:
                if item["path"] == old_path:
                    item["path"] = new_path
    for run in node["validation_runs"]:
        if run["backend"] != backend:
            continue
        if old_path in run["artifact_digests"]:
            run["artifact_digests"][new_path] = run["artifact_digests"].pop(old_path)
        for test in run["test_results"]:
            test["artifact_paths"] = [new_path if path == old_path else path for path in test["artifact_paths"]]
    old_file = Path(manifest["root"]) / old_path
    if old_file.exists():
        new_file = Path(manifest["root"]) / new_path
        new_file.parent.mkdir(parents=True, exist_ok=True)
        old_file.rename(new_file)
    _refresh_archive(data, backend)
    refresh_acceptance(data)


def add_header_leaf(data, name):
    leaf = copy.deepcopy(data["components"][0])
    leaf["id"] = name
    leaf["reviewed_addition"] = {"reviewer": "test", "rationale": "header-only addition"}
    leaf["installed_artifacts"] = {"amd": [], "nvidia": []}
    leaf["no_installed_artifact_disposition"] = {"reviewer": "test", "rationale": "header-only"}
    leaf["build_method"] = "no-build"
    leaf["behaviors"][0]["id"] = f"{name}/artifact"
    leaf["behaviors"][0]["expected_test_ids"] = [f"{name}-test"]
    for run in leaf["validation_runs"]:
        run["run_id"] = f"{name}-{run['run_id']}"
        run["workload_digests"] = {f"{name}/artifact": DIGEST}
        run["test_results"][0]["behavior_ids"] = [f"{name}/artifact"]
        run["test_results"][0]["artifact_paths"] = []
        run["test_results"][0]["test_id"] = f"{name}-test"
        run["result_digests"] = {f"{name}-test": DIGEST}
    add_component_catalog(data, leaf)
    data["components"].append(leaf)
    return leaf


def metric_oracle(profile, metric, scope, value, item):
    datatype = "UINT8" if profile == "image" else "FP32"
    policy = numerical_policy(profile, metric, datatype, item)
    oracle = make_oracle(policy["threshold"])
    oracle["binding_datatype"] = datatype
    oracle.update(
        metric=metric,
        scope=scope,
        aggregation=policy["aggregation"],
        units=policy["units"],
        comparator=policy["comparator"],
        comparator_version=policy["comparator_version"],
        policy={key: policy[key] for key in ("name", "version", "digest")},
        policy_threshold=copy.deepcopy(policy["threshold"]),
    )
    oracle["measured"]["value"] = value
    oracle.pop("relaxation_approval", None)
    return oracle


def test_backend_specific_wheel_filenames_pass_full_parity():
    data = ledger()
    make_full_acceptance(data)
    rename_backend_artifact(data, "amd", "libprobe.so", "py-1+amd.whl")
    rename_backend_artifact(data, "nvidia", "libprobe.so", "py-1+cuda.whl")
    validate_ledger(data, full_parity=True)


def test_repository_inventory_cannot_omit_component():
    data = ledger()
    make_full_acceptance(data)
    removed = data["baseline_catalog"]["records"].pop(0)
    data["baseline_items"] = [item for item in data["baseline_items"] if item["inventory_id"] != removed["id"]]
    refresh_catalog(data)
    with pytest.raises(ParityError, match="independent source inventory mismatch"):
        validate_ledger(data, full_parity=True)


def test_behavior_relabeling_requires_catalog_change():
    data = ledger()
    mark_passing(data)
    data["components"][0]["behaviors"][0]["kind"] = "workflow"
    with pytest.raises(ParityError, match="catalog kind mismatch"):
        validate_ledger(data)


def test_current_run_platform_is_checked():
    data = ledger()
    mark_passing(data)
    data["components"][0]["validation_runs"][0]["gpu"] = "unrelated-gpu"
    with pytest.raises(ParityError, match="validation platform mismatch"):
        validate_ledger(data)


def test_baseline_record_digest_is_checked():
    data = ledger()
    mark_passing(data)
    data["baseline_runs"][0]["command"] = "false"
    with pytest.raises(ParityError, match="baseline record digest mismatch"):
        validate_ledger(data)


def test_artifact_path_traversal_is_rejected():
    data = ledger()
    mark_passing(data)
    rename_backend_artifact(data, "amd", "libprobe.so", "../../outside.so")
    with pytest.raises(ParityError, match="escaping path"):
        validate_ledger(data)


def test_no_build_cannot_install_binary():
    data = ledger()
    mark_passing(data)
    data["components"][0]["build_method"] = "no-build"
    with pytest.raises(ParityError, match="no-build component installs binary"):
        validate_ledger(data)


def test_amd_elf_closure_rejects_cuda():
    data = ledger()
    mark_passing(data)
    data["build_records"][0]["elf_dependencies"] = [
        {"artifact_path": "libprobe.so", "needed": "libcuda.so.1", "resolved_path": "libcuda.so.1", "relationship": "direct"}
    ]
    with pytest.raises(ParityError, match="NVIDIA runtime dependency"):
        validate_ledger(data)


def test_bundled_runtime_requires_payload():
    data = ledger()
    mark_passing(data)
    record = data["build_records"][0]
    record["elf_dependencies"] = [
        {"artifact_path": "libprobe.so", "needed": "libamdhip64.so", "resolved_path": "libamdhip64.so", "relationship": "direct"}
    ]
    record["dependency_replacements"] = [
        {
            "from": "libamdhip64.so",
            "to": "libamdhip64.so",
            "disposition": "bundled-runtime",
            "version": "7.19",
            "revision": "7.19.26503",
            "digest": DIGEST,
            "destination": "libamdhip64.so",
            "license": "MIT",
            "consumer": "probe",
        }
    ]
    with pytest.raises(ParityError, match="missing bundled payload"):
        validate_ledger(data)


def test_positive_test_cannot_be_artifact_free():
    data = ledger()
    mark_passing(data)
    data["components"][0]["validation_runs"][0]["test_results"][0]["artifact_paths"] = []
    with pytest.raises(ParityError, match="artifact-free positive test"):
        validate_ledger(data)


def test_positive_test_cannot_use_other_component_artifact():
    data = ledger()
    mark_passing(data)
    run = data["components"][0]["validation_runs"][0]
    run["artifact_digests"]["other.so"] = DIGEST
    run["test_results"][0]["artifact_paths"] = ["other.so"]
    with pytest.raises(ParityError, match="cross-component test artifact"):
        validate_ledger(data)


def test_negative_dependency_requires_nonempty_tests():
    data = ledger()
    mark_passing(data)
    add_header_leaf(data, "other")
    data["components"][0]["depends_on"] = ["other"]
    data["components"][0]["dependency_kinds"] = {"other": {"kind": "negative-evidence"}}
    refresh_acceptance(data)
    with pytest.raises(ParityError, match="empty negative dependency evidence"):
        validate_ledger(data)


def test_numerical_result_must_reference_current_run():
    data = ledger()
    mark_passing(data)
    set_numerical_profile(data, "tensor")
    item = data["components"][0]["behaviors"][0]
    item["oracles"] = [make_oracle(numerical_policy("tensor", "elementwise-error", "FP32")["threshold"])]
    item["oracles"][0]["measured"]["validation_run_id"] = "unknown"
    with pytest.raises(ParityError, match="unbound numerical AMD run"):
        validate_ledger(data)


def test_performance_budget_must_match_policy():
    data = ledger()
    set_performance_required(data)
    mark_passing(data, "performance")
    data["components"][0]["validation_runs"][0]["performance"]["budget"]["max_regression_ratio"] = 1000
    with pytest.raises(ParityError, match="performance budget policy mismatch"):
        validate_ledger(data)


def test_performance_workload_must_match_baseline():
    data = ledger()
    set_performance_required(data)
    mark_passing(data, "performance")
    data["baseline_runs"][0]["workload_digest"] = "sha256:" + "1" * 64
    refresh_baseline(data["baseline_runs"][0])
    with pytest.raises(ParityError, match="performance workload mismatch"):
        validate_ledger(data)


def test_stress_limits_must_match_policy():
    data = ledger()
    set_stress_required(data)
    mark_passing(data, "stress")
    data["components"][0]["validation_runs"][0]["stress"]["max_quiescence_seconds"] = 999
    with pytest.raises(ParityError, match="stress policy mismatch"):
        validate_ledger(data)


def test_stress_total_progress_is_reconciled():
    data = ledger()
    set_stress_required(data)
    mark_passing(data, "stress")
    data["components"][0]["validation_runs"][0]["stress"]["source_progress"]["source0"] = 1
    with pytest.raises(ParityError, match="stress total progress mismatch"):
        validate_ledger(data)


def test_stress_intermediate_stall_is_rejected():
    data = ledger()
    set_stress_required(data)
    mark_passing(data, "stress")
    stress = data["components"][0]["validation_runs"][0]["stress"]
    stress["checkpoints"][50]["source_progress"]["source0"] = stress["checkpoints"][49]["source_progress"]["source0"]
    with pytest.raises(ParityError, match="stalled source checkpoint"):
        validate_ledger(data)


def test_canonical_stress_sources_are_pinned():
    data = ledger()
    make_full_acceptance(data)
    data["baseline_catalog"]["canonical_acceptance"]["source_ids"] = [f"wrong{index}" for index in range(4)]
    refresh_catalog(data)
    with pytest.raises(ParityError, match="canonical stress source mismatch"):
        validate_ledger(data, full_parity=True)


def test_canonical_nvidia_sanity_is_required():
    data = ledger()
    make_full_acceptance(data)
    run = next(run for run in data["components"][0]["validation_runs"] if run["run_id"] == "nvidia-end-to-end")
    run["test_results"][0]["test_id"] = "unrelated"
    run["result_digests"] = {"unrelated": DIGEST}
    refresh_acceptance(data)
    with pytest.raises(ParityError, match="missing canonical NVIDIA source4 sanity"):
        validate_ledger(data, full_parity=True)


def test_passed_test_cannot_have_skip_reason():
    data = ledger()
    mark_passing(data)
    data["components"][0]["validation_runs"][0]["test_results"][0]["unverified_reason"] = "skip"
    with pytest.raises(ParityError):
        validate_ledger(data)


def test_performance_record_cannot_hide_on_unit_run():
    data = ledger()
    mark_passing(data)
    data["components"][0]["validation_runs"][0]["performance"] = validation_run("performance")["performance"]
    with pytest.raises(ParityError):
        validate_ledger(data)


def test_amd_run_cannot_claim_cuda_toolchain():
    data = ledger()
    mark_passing(data)
    data["components"][0]["validation_runs"][0]["cuda"] = "13.2"
    with pytest.raises(ParityError):
        validate_ledger(data)


def test_unknown_manifest_owner_is_parity_error():
    data = ledger()
    mark_passing(data)
    data["install_manifests"][0]["artifacts"][0]["component_id"] = "missing"
    with pytest.raises(ParityError, match="unknown/non-leaf"):
        validate_ledger(data)


def test_package_toolchain_must_match_manifest():
    data = ledger()
    mark_passing(data)
    data["package_records"][0]["runtime_version"] = "0.0"
    with pytest.raises(ParityError, match="package metadata mismatch"):
        validate_ledger(data)


def test_mutable_asset_revision_is_rejected():
    data = ledger()
    data["components"][0]["assets"] = [
        {
            "id": "asset",
            "uri": "test",
            "revision": "main",
            "digest": DIGEST,
            "license": "Apache-2.0",
            "license_evidence": DIGEST,
            "amd_use": {"allowed": True, "grant_evidence": DIGEST, "reviewer": "test"},
            "redistribution": {"allowed": True, "grant_evidence": DIGEST, "reviewer": "test"},
        }
    ]
    with pytest.raises(ParityError, match="mutable asset revision"):
        validate_ledger(data)


def test_external_asset_digest_must_be_run_input():
    data = ledger()
    node = data["components"][0]
    node["assets"] = [
        {
            "id": "asset",
            "uri": "test",
            "revision": "v1.0",
            "digest": DIGEST,
            "license": "Apache-2.0",
            "license_evidence": DIGEST,
            "amd_use": {"allowed": True, "grant_evidence": DIGEST, "reviewer": "test"},
            "redistribution": {"allowed": True, "grant_evidence": DIGEST, "reviewer": "test"},
        }
    ]
    node["behaviors"][0]["required_asset_ids"] = ["asset"]
    data["baseline_catalog"]["behaviors"][0]["required_asset_ids"] = ["asset"]
    refresh_catalog(data)
    data["package_records"][0]["external_asset_ids"] = ["asset"]
    data["package_records"][0]["external_asset_evidence"] = {"asset": {"reason": "external", "reviewer": "test"}}
    mark_passing(data)
    with pytest.raises(ParityError, match="validation input asset mismatch"):
        validate_ledger(data)


def test_tracker_zero_baseline_rule_is_enforced():
    data = ledger()
    mark_passing(data)
    set_numerical_profile(data, "tracker")
    item = data["components"][0]["behaviors"][0]
    item["oracles"] = [metric_oracle("tracker", metric, "overall", 0, item) for metric in ("MOTA", "IDF1", "HOTA")]
    switches = metric_oracle("tracker", "ID-switches-relative-increase", "overall", 1, item)
    switches["tracker_counts"] = {"cuda_switches": 0, "amd_switches": 1}
    item["oracles"].append(switches)
    with pytest.raises(ParityError, match="zero-baseline tracker switches"):
        validate_ledger(data)


def test_specialized_numerical_policy_passes():
    data = ledger()
    mark_passing(data)
    set_numerical_profile(data, "codec")
    spec = {
        "metric": "psnr",
        "scope": "overall",
        "units": "dB",
        "aggregation": "per-frame-minimum",
        "comparator": "codec-psnr-v1",
        "comparator_version": "1",
        "binding_datatype": "UINT8",
        "threshold": {"min_value": 50},
        "minimum_samples": 1,
        "reviewers": ["reviewer-a", "reviewer-b"],
        "distribution_digest": DIGEST,
    }
    data["baseline_catalog"]["behaviors"][0]["specialized_oracles"] = [spec]
    refresh_catalog(data)
    oracle = make_oracle({"min_value": 50})
    oracle.update(
        metric="psnr",
        scope="overall",
        units="dB",
        aggregation="per-frame-minimum",
        comparator="codec-psnr-v1",
        binding_datatype="UINT8",
        policy={"name": "catalog-specialized-numerical-policy", "version": "1", "digest": _digest(spec)},
        policy_threshold=copy.deepcopy(spec["threshold"]),
    )
    oracle["measured"]["value"] = 55
    oracle.pop("relaxation_approval", None)
    data["components"][0]["behaviors"][0]["oracles"] = [oracle]
    validate_ledger(data)


def test_lossless_image_rejects_nonzero_plane_error():
    data = ledger()
    mark_passing(data)
    set_numerical_profile(data, "image", image_operation="lossless", pixel_format="NV12", significant_bits=8)
    item = data["components"][0]["behaviors"][0]
    item["oracles"] = [metric_oracle("image", "pixel-max-abs-error", "per-plane-per-pixel", 1, item)]
    with pytest.raises(ParityError, match="numerical threshold missed"):
        validate_ledger(data)


def test_container_inventory_requires_validation_record():
    data = ledger()
    make_full_acceptance(data)
    data["container_records"] = []
    with pytest.raises(ParityError, match="container inventory coverage mismatch"):
        validate_ledger(data, full_parity=True)


def test_acceptance_package_closure_is_checked():
    data = ledger()
    make_full_acceptance(data)
    data["acceptance_run"]["package_closure_digest"] = "sha256:" + "1" * 64
    with pytest.raises(ParityError, match="acceptance package closure mismatch"):
        validate_ledger(data, full_parity=True)


def test_later_pr_dependency_is_rejected():
    data = ledger()
    mark_passing(data)
    other = component()
    other["id"] = "other"
    other["owner_pr"] = "10"
    other["reviewed_addition"] = {"reviewer": "test", "rationale": "new"}
    add_component_catalog(data, other)
    data["components"].append(other)
    data["components"][0]["depends_on"] = ["other"]
    with pytest.raises(ParityError, match="later-PR dependency"):
        validate_ledger(data)


def test_tensor_declared_scalar_must_match_raw_values():
    data = ledger()
    mark_passing(data)
    set_numerical_profile(data, "tensor")
    item = data["components"][0]["behaviors"][0]
    item["oracles"] = [make_oracle(numerical_policy("tensor", "elementwise-error", "FP32")["threshold"])]
    item["oracles"][0]["measured"]["value"] = 0
    with pytest.raises(ParityError, match="tensor comparator mismatch"):
        validate_ledger(data)


def test_tensor_nonfinite_classification_is_enforced():
    data = ledger()
    mark_passing(data)
    set_numerical_profile(data, "tensor")
    sample = tensor_evidence()
    sample["amd"] = ["NaN"]
    sample["classifications"]["amd"]["nan"] = 1
    data["numerical_samples"][_digest(sample)] = sample
    item = data["components"][0]["behaviors"][0]
    item["oracles"] = [make_oracle(numerical_policy("tensor", "elementwise-error", "FP32")["threshold"])]
    item["oracles"][0]["measured"]["raw_digest"] = _digest(sample)
    with pytest.raises(ParityError, match="nonfinite tensor evidence"):
        validate_ledger(data)


def test_numerical_tightening_needs_no_relaxation():
    data = ledger()
    mark_passing(data)
    set_numerical_profile(data, "tensor")
    sample = tensor_evidence()
    sample["amd"] = [1.00001]
    data["numerical_samples"][_digest(sample)] = sample
    item = data["components"][0]["behaviors"][0]
    oracle = make_oracle(numerical_policy("tensor", "elementwise-error", "FP32")["threshold"])
    oracle["threshold"]["max_normalized_error"] = 0.25
    oracle["measured"]["raw_digest"] = _digest(sample)
    oracle["measured"]["value"] = normalized_tensor_error(sample, oracle["threshold"]["atol"], oracle["threshold"]["rtol"])
    item["oracles"] = [oracle]
    validate_ledger(data)


def test_latency_percentiles_are_recomputed():
    data = ledger()
    set_performance_required(data)
    mark_passing(data, "performance")
    data["components"][0]["validation_runs"][0]["performance"]["results"]["p50_seconds"] = 0.01
    with pytest.raises(ParityError, match="aggregate percentile mismatch"):
        validate_ledger(data)


def test_memory_consumers_cannot_be_omitted():
    data = ledger()
    make_full_acceptance(data)
    perf = next(run for run in data["components"][0]["validation_runs"] if run["kind"] == "performance")["performance"]
    perf["expected_memory_consumers"].append({"process_id": "worker", "device_id": "device0"})
    with pytest.raises(ParityError, match="memory consumer coverage mismatch"):
        validate_ledger(data)


def test_restart_delta_cannot_hide_in_final_surge():
    data = ledger()
    set_stress_required(data)
    mark_passing(data, "stress")
    stress = data["components"][0]["validation_runs"][0]["stress"]
    for index in range(1, 100):
        stress["checkpoints"][index]["source_progress"]["source0"] = index
        stress["cycle_records"][index - 1]["cumulative_progress"]["source0"] = index
        stress["restart_records"][index - 1]["cumulative_progress"]["source0"] = index
    with pytest.raises(ParityError, match="(cycle|restart) delta mismatch"):
        validate_ledger(data)


def test_canonical_nvidia_workload_is_checked():
    data = ledger()
    make_full_acceptance(data)
    run = next(run for run in data["components"][0]["validation_runs"] if run["run_id"] == "nvidia-end-to-end")
    run["workload_digests"]["probe/artifact"] = "sha256:" + "1" * 64
    with pytest.raises(ParityError, match="canonical NVIDIA workload mismatch"):
        validate_ledger(data, full_parity=True)


def test_container_cannot_use_unrelated_unit_run():
    data = ledger()
    make_full_acceptance(data)
    data["container_records"][0]["validation_run_id"] = "amd-unit"
    with pytest.raises(ParityError, match="container execution evidence missing"):
        validate_ledger(data, full_parity=True)


def test_safe_internal_symlink_is_accepted():
    data = ledger()
    mark_passing(data)
    link = {"path": "alias/libprobe.so", "target": "../libprobe.so"}
    data["install_manifests"][0]["symlinks"] = [link]
    data["package_records"][0]["symlinks"] = [link]
    refresh_acceptance(data)
    validate_ledger(data)


def test_dangling_symlink_is_rejected():
    data = ledger()
    mark_passing(data)
    link = {"path": "alias/missing.so", "target": "../missing.so"}
    data["install_manifests"][0]["symlinks"] = [link]
    data["package_records"][0]["symlinks"] = [link]
    with pytest.raises(ParityError, match="dangling symlink"):
        validate_ledger(data)


def test_stale_baseline_is_rejected():
    data = ledger()
    mark_passing(data)
    data["baseline_runs"][0]["source_commit"] = "2" * 40
    refresh_baseline(data["baseline_runs"][0])
    with pytest.raises(ParityError, match="stale baseline"):
        validate_ledger(data)


def test_unapproved_performance_baseline_is_rejected():
    data = ledger()
    set_performance_required(data)
    mark_passing(data, "performance")
    data["components"][0]["validation_runs"][0]["performance"]["baseline"]["run_id"] = "cuda-reference"
    with pytest.raises(ParityError, match="unapproved performance baseline"):
        validate_ledger(data)


def test_runtime_backend_qualifier_is_honored():
    data = ledger()
    mark_passing(data)
    other = add_header_leaf(data, "other")
    other["required_backends"] = ["amd"]
    other["validation_runs"] = [run for run in other["validation_runs"] if run["backend"] == "amd"]
    data["components"][0]["depends_on"] = ["other"]
    data["components"][0]["dependency_kinds"] = {"other": {"kind": "runtime", "backend": "amd"}}
    refresh_acceptance(data)
    validate_ledger(data)


def test_pr9a_requires_both_prerequisites():
    data = ledger()
    record = next(record for record in data["baseline_catalog"]["prs"] if record["id"] == "9A")
    record["depends_on"] = ["9"]
    refresh_catalog(data)
    with pytest.raises(ParityError, match="PR9A lacks"):
        validate_ledger(data)


def test_shared_object_requires_elf_audit():
    data = ledger()
    mark_passing(data)
    record = data["build_records"][0]
    record["dependency_free_artifacts"] = []
    record["dependency_free_evidence"] = {}
    with pytest.raises(ParityError, match="missing ELF dependency audit"):
        validate_ledger(data)


def test_catalog_must_be_tracked_in_evaluation_commit():
    data = ledger()
    make_full_acceptance(data)
    root = Path(data["acceptance_run"]["repository_root"])
    _test_git(root, "rm", "--cached", CATALOG_RELPATH)
    _test_git(root, "commit", "-q", "-m", "remove catalog")
    (root / CATALOG_RELPATH).unlink()
    _refresh_repository_metadata(data)
    with pytest.raises(ParityError, match="catalog is not tracked"):
        validate_ledger(data, full_parity=True)


def test_non_git_inventory_cannot_omit_symbol():
    data = ledger()
    make_full_acceptance(data)
    index = next(index for index, record in enumerate(data["baseline_catalog"]["records"]) if record["category"] == "symbol")
    removed = data["baseline_catalog"]["records"].pop(index)
    data["baseline_items"] = [item for item in data["baseline_items"] if item["inventory_id"] != removed["id"]]
    refresh_catalog(data)
    with pytest.raises(ParityError, match="independent source inventory mismatch"):
        validate_ledger(data, full_parity=True)


def test_external_dependency_cannot_substitute_asset_bytes():
    data = ledger()
    node = data["components"][0]
    node["assets"] = [
        {
            "id": "asset",
            "uri": "test",
            "revision": "v1.0",
            "digest": DIGEST,
            "license": "MIT",
            "license_evidence": DIGEST,
            "amd_use": {"allowed": True, "grant_evidence": DIGEST, "reviewer": "test"},
            "redistribution": {"allowed": True, "grant_evidence": DIGEST, "reviewer": "test"},
        }
    ]
    data["package_records"][0]["external_asset_ids"] = ["asset"]
    data["package_records"][0]["external_asset_evidence"] = {"asset": {"reason": "external", "reviewer": "test"}}
    mark_passing(data)
    record = data["build_records"][0]
    record["elf_dependencies"] = [
        {"artifact_path": "libprobe.so", "needed": "libfoo.so", "resolved_path": "libfoo.so", "relationship": "direct"}
    ]
    replacement_digest = "sha256:" + "1" * 64
    record["dependency_replacements"] = [
        {
            "from": "libfoo.so",
            "to": "libfoo.so",
            "disposition": "external-runtime",
            "version": "1",
            "revision": "v1.0",
            "asset_id": "asset",
            "digest": replacement_digest,
            "destination": "external/libfoo.so",
            "external_evidence": {"digest": replacement_digest, "location": "libfoo.so", "license": "MIT"},
            "license": "MIT",
            "consumer": "probe",
        }
    ]
    with pytest.raises(ParityError, match="external asset digest mismatch"):
        validate_ledger(data)


def test_physical_install_byte_change_is_detected():
    data = ledger()
    make_full_acceptance(data)
    manifest = next(item for item in data["install_manifests"] if item["backend"] == "amd")
    path = Path(manifest["root"]) / "libprobe.so"
    path.write_bytes(path.read_bytes() + b"mutation\n")
    with pytest.raises(ParityError, match="physical artifact digest mismatch"):
        validate_ledger(data, full_parity=True)


def test_non_tensor_raw_digest_is_required():
    data = ledger()
    mark_passing(data)
    set_numerical_profile(data, "image", image_operation="lossless", pixel_format="NV12", significant_bits=8)
    item = data["components"][0]["behaviors"][0]
    item["oracles"] = [metric_oracle("image", "pixel-max-abs-error", "per-plane-per-pixel", 0, item)]
    item["oracles"][0]["measured"]["raw_digest"] = "sha256:" + "1" * 64
    with pytest.raises(ParityError, match="unresolved image evidence"):
        validate_ledger(data)


def test_int8_quantized_tensor_policy_passes():
    data = ledger()
    mark_passing(data)
    set_numerical_profile(data, "tensor")
    sample = tensor_evidence()
    sample["reference"] = [1, 2]
    sample["amd"] = [1, 3]
    sample["shape"] = [2]
    sample["metrics"] = {}
    data["numerical_samples"][_digest(sample)] = sample
    policy = numerical_policy("tensor", "elementwise-error", "INT8")
    oracle = make_oracle(policy["threshold"])
    oracle.update(
        aggregation=policy["aggregation"],
        units=policy["units"],
        binding_datatype="INT8",
        comparator=policy["comparator"],
        comparator_version=policy["comparator_version"],
        policy={key: policy[key] for key in ("name", "version", "digest")},
        policy_threshold=copy.deepcopy(policy["threshold"]),
    )
    oracle["measured"].update(value=1, raw_digest=_digest(sample), sample_count=2)
    oracle["sample_count"] = 2
    oracle.pop("relaxation_approval", None)
    data["components"][0]["behaviors"][0]["oracles"] = [oracle]
    validate_ledger(data)


def test_multi_file_release_asset_payload_passes():
    data = ledger()
    member_one = "sha256:" + "1" * 64
    member_two = "sha256:" + "2" * 64
    extraction_map = [
        {"asset_id": "asset", "path": "lib/one.so", "digest": member_one},
        {"asset_id": "asset", "path": "lib/two.so", "digest": member_two},
    ]
    data["components"][0]["assets"] = [
        {
            "id": "asset",
            "uri": "test.tar",
            "revision": "v1.0",
            "digest": DIGEST,
            "extraction_map_digest": _digest(extraction_map),
            "license": "MIT",
            "license_evidence": DIGEST,
            "amd_use": {"allowed": True, "grant_evidence": DIGEST, "reviewer": "test"},
            "redistribution": {"allowed": True, "grant_evidence": DIGEST, "reviewer": "test"},
        }
    ]
    package = data["package_records"][0]
    package["asset_ids"] = ["asset"]
    package["asset_payloads"] = [
        {"asset_id": "asset", "path": "lib/one.so", "digest": member_one, "source_digest": DIGEST},
        {"asset_id": "asset", "path": "lib/two.so", "digest": member_two, "source_digest": DIGEST},
    ]
    package["payload_entries"] = [
        {"path": "lib/one.so", "digest": member_one},
        {"path": "lib/two.so", "digest": member_two},
    ]
    mark_passing(data)
    for record in data["package_records"]:
        record["payload_entries"].extend([
            {"path": "lib/one.so", "digest": member_one},
            {"path": "lib/two.so", "digest": member_two},
        ])
    validate_ledger(data)


def test_opposite_infinities_are_not_zero_error():
    data = ledger()
    mark_passing(data)
    set_numerical_profile(data, "tensor")
    data["baseline_catalog"]["behaviors"][0]["nan_inf_policy"] = "propagate"
    refresh_catalog(data)
    sample = tensor_evidence()
    sample["reference"] = ["Infinity"]
    sample["amd"] = ["-Infinity"]
    sample["classifications"]["reference"]["positive_infinity"] = 1
    sample["classifications"]["amd"]["negative_infinity"] = 1
    data["numerical_samples"][_digest(sample)] = sample
    oracle = make_oracle(numerical_policy("tensor", "elementwise-error", "FP32")["threshold"])
    oracle["nan_inf_policy"] = "propagate"
    oracle["measured"].update(value=0, raw_digest=_digest(sample))
    data["components"][0]["behaviors"][0]["oracles"] = [oracle]
    with pytest.raises(ParityError, match="nonfinite tensor mismatch"):
        validate_ledger(data)


def test_backend_roots_must_be_disjoint():
    data = ledger()
    make_full_acceptance(data)
    amd_root = data["acceptance_run"]["backend_environments"]["amd"]["ds_root"]
    data["acceptance_run"]["backend_environments"]["nvidia"]["ds_root"] = amd_root
    data["install_manifests"][1]["root"] = amd_root
    data["build_records"][1]["root"] = amd_root
    refresh_acceptance(data)
    with pytest.raises(ParityError, match="shared backend ds_root"):
        validate_ledger(data, full_parity=True)


def test_junit_backend_identity_is_enforced():
    data = ledger()
    mark_passing(data)
    run = data["components"][0]["validation_runs"][0]
    test = run["test_results"][0]
    path = Path(run["evidence_root"]) / test["junit_path"]
    content = path.read_text().replace('backend="amd"', 'backend="nvidia"')
    test["junit_digest"] = _write_evidence(path, content)
    with pytest.raises(ParityError, match="JUnit owner/backend mismatch"):
        validate_ledger(data)


def test_inventory_owner_must_match_catalog_record():
    data = ledger()
    make_full_acceptance(data)
    other = component()
    other["id"] = "other"
    other["reviewed_addition"] = {"reviewer": "test", "rationale": "new"}
    add_component_catalog(data, other)
    data["components"].append(other)
    data["baseline_items"][0]["component_id"] = "other"
    refresh_catalog(data)
    with pytest.raises(ParityError, match="inventory ownership mismatch"):
        validate_ledger(data, full_parity=True)


def test_release_member_cannot_be_omitted():
    data = ledger()
    make_full_acceptance(data)
    index = next(
        index
        for index, record in enumerate(data["baseline_catalog"]["records"])
        if "libprobe.so" in record["origin"] and record["origin"].startswith("release:")
    )
    removed = data["baseline_catalog"]["records"].pop(index)
    data["baseline_items"] = [item for item in data["baseline_items"] if item["inventory_id"] != removed["id"]]
    refresh_catalog(data)
    with pytest.raises(ParityError, match="independent source inventory mismatch"):
        validate_ledger(data, full_parity=True)


def test_release_url_requires_offline_asset():
    data = ledger()
    make_full_acceptance(data)
    data["acceptance_run"]["offline_assets"] = {}
    with pytest.raises(ParityError, match="missing offline release asset"):
        validate_ledger(data, full_parity=True)


def test_failed_junit_report_cannot_support_passed_test():
    data = ledger()
    mark_passing(data)
    run = data["components"][0]["validation_runs"][0]
    test = run["test_results"][0]
    path = Path(run["evidence_root"]) / test["junit_path"]
    content = path.read_text().replace('failures="0"', 'failures="1"')
    test["junit_digest"] = _write_evidence(path, content)
    with pytest.raises(ParityError, match="JUnit count mismatch"):
        validate_ledger(data)


def test_native_wheel_member_requires_dependency_audit():
    data = ledger()
    make_full_acceptance(data)
    rename_backend_artifact(data, "amd", "libprobe.so", "py-1+amd.whl")
    manifest = next(item for item in data["install_manifests"] if item["backend"] == "amd")
    manifest["artifacts"][0]["native_members"] = [
        {"path": "lib/ext.so", "digest": DIGEST, "backend_note": "amd", "backend_symbol": "ds_gpu_backend_amd"}
    ]
    with pytest.raises(ParityError, match="missing native wheel dependency audit"):
        validate_ledger(data, full_parity=True)
