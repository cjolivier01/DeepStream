# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import base64
import concurrent.futures
import copy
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
import tarfile
import tempfile
import time
import zipfile
from pathlib import Path

import packaging
import pytest
import zstandard

from scripts.rocm_binary_evidence import inspect_archive, inspect_elf_bytes, inspect_wheel, snapshot_tree
from scripts.rocm_config import canonicalize_configuration, canonicalize_pair, canonicalizer_digest
from scripts.rocm_execution import execute, validate_execution_record
from scripts.rocm_oci_runtime import _docker_archive_from_oci, build_image_classic, run_container, run_host_driver_confinement
from scripts.rocm_oci_evidence import _apply_layer, inspect_oci_layout
from scripts.rocm_numerical import _hota_assignments, _validate_structured_values, compute_metric
from scripts.rocm_loader import loader_dependencies, resolve_library
from scripts.rocm_results import build_result_artifact, build_result_manifest, validate_class_scopes, validate_coverage, validate_result_manifest
from scripts.validate_rocm_parity import (
    CATALOG_RELPATH,
    SOURCE4_COMMAND,
    SOURCE4_CONFIG_PATH,
    STRESS_DURATION_SECONDS,
    ParityError,
    _digest,
    _final_docker_base,
    _check_allowed_executable,
    _check_package_outputs,
    _check_source4_topology,
    _execution_input_path,
    _profiler_consumers,
    _inventory_generator_digest,
    _repository_entries,
    _source_inventory,
    _source_tree_digest,
    _verify_physical_repository,
    normalized_tensor_error,
    numerical_policy,
    validate_ledger as _validate_ledger,
)

DIGEST = "sha256:" + "0" * 64
SOURCE4_APP_PATH = "usr/local/bin/deepstream-app"
COMMIT = "1" * 40
CUDA_REFERENCE_RESULT_DIGEST = "sha256:" + hashlib.sha256(b"cuda-reference\n").hexdigest()
AMD_TEST_RESULT_DIGEST = "sha256:" + hashlib.sha256(b"test\n").hexdigest()
REPOSITORY_TEMPS = []
EXECUTION_EVIDENCE_ROOTS = {}
SHARED_FIXTURE_TEMP = None
ELF_FIXTURES = {}
ELF_FIXTURE_ROOTS = {}
FRONTEND_DIGESTS = {}
PERFORMANCE_BINDINGS = {}
INVENTORY_CATEGORIES = ["target", "gitlink", "release", "symbol", "factory", "api", "sample", "workflow", "url", "dynamic", "dependency", "container-definition", "container-base", "container-image"]


def package_metadata_entries():
    documents = [
        ("share/doc/deepstream/LICENSE", "license", "Apache License, Version 2.0\n"),
        ("share/doc/deepstream/NOTICE", "notice", "DeepStream AMD fixture and third-party notices\n"),
        ("share/doc/deepstream/CORRESPONDING_SOURCES", "source-offer", "Corresponding sources: https://example.invalid/deepstream-amd/source-offer\n"),
    ]
    return [
        {
            "path": path,
            "digest": "sha256:" + hashlib.sha256(text.encode()).hexdigest(),
            "reviewer": "test",
            "file_type": "package-metadata",
            "metadata_kind": kind,
            "text": text,
        }
        for path, kind, text in documents
    ]


def source4_stage_payload():
    object_ids = [f"object-{index}" for index in range(4)]
    source_ids = [f"source{index}" for index in range(4)]
    return {
        "sources": {source_id: {"decoded_frames": 10, "frame_ids": list(range(10))} for source_id in source_ids},
        "pgie": {
            "detections": 4,
            "objects": [
                {"source_id": source_id, "frame_id": 0, "object_id": object_id}
                for source_id, object_id in zip(source_ids, object_ids)
            ],
        },
        "tracker": {"track_ids": object_ids},
        "sgie0": {"labels": 4, "classifications": [{"parent_object_id": object_id, "label": f"label-{index}"} for index, object_id in enumerate(object_ids)]},
        "sgie1": {"labels": 4, "classifications": [{"parent_object_id": object_id, "label": f"label-{index}"} for index, object_id in enumerate(object_ids)]},
        "tiled": {"frames": 1, "composition": [{"frame_id": 0, "source_ids": source_ids, "object_ids": object_ids}]},
    }


def assembly_stage_json():
    content = json.dumps(source4_stage_payload(), sort_keys=True, separators=(",", ":")) + "\n"
    return content.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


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
        "inventory_ids": [f"inventory/{category}" for category in INVENTORY_CATEGORIES],
        "semantic_input_keys": ["input", "dataset", "annotations"],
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
        "installed_artifacts": {
            "amd": ["libprobe.so"],
            "nvidia": ["libprobe.so", *(entry["path"] for entry in package_metadata_entries())],
        },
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
        "evidence_path": "profiler.json",
        "tool": "rocprofiler",
        "version": "1",
        "protocol": {"clock": "monotonic", "aggregation": "independent-peaks-v1"},
        "activities": [{"process_id": "process0", "device_id": "device0", "kind": "compute"}],
        "observations": [
            {
                "timestamp_ns": index,
                "process_id": "process0",
                "device_id": "device0",
                "peak_host_bytes": 100,
                "peak_device_bytes": 100,
                "retained_host_bytes": 100,
                "retained_device_bytes": 100,
            }
            for index in (1, 2)
        ],
    }


def profiler_protocol_digest():
    evidence = memory_evidence()
    return _digest({key: evidence[key] for key in ("tool", "version", "protocol")})


def performance_evidence(samples):
    return {"evidence_path": f"latency-{len(samples)}.json", "samples": samples}


def baseline_performance(throughput=100):
    samples = latency_evidence(throughput)
    return {
        "throughput": throughput,
        "measured_frames": throughput,
        "measured_seconds": 1,
        "peak_host_bytes": 100,
        "peak_device_bytes": 100,
        "retained_host_bytes": 100,
        "retained_device_bytes": 100,
        "source_ids": [f"source{index}" for index in range(4)],
        "throughput_unit": "frames/s",
        "latency_start": "submit",
        "latency_end": "output",
        "percentile_algorithm": "nearest-rank",
        "sample_digest": _digest(performance_evidence(samples)),
        "clock_id": "monotonic",
        "profiler_digest": _digest(memory_evidence()),
        "profiler_protocol_digest": profiler_protocol_digest(),
    }


def tensor_evidence():
    return {
        "collection_id": "tensor-fixture",
        "evidence_path": "tensor.json",
        "dataset_digest": DIGEST,
        "annotation_digest": DIGEST,
        "binding_datatype": "FP32",
        "reference_result_digest": CUDA_REFERENCE_RESULT_DIGEST,
        "amd_result_digest": AMD_TEST_RESULT_DIGEST,
        "records": [{"id": "tensor0", "binding_id": "output0", "shape": [1], "reference": [1.0], "amd": [1.00006103515625]}],
    }


def latency_evidence(count=30):
    third = count // 3
    latencies = [0.01] * third + [0.02] * third + [0.03] * (count - 2 * third)
    result = []
    previous_by_source = {}
    for index, latency in enumerate(latencies):
        source_id = f"source{index % 4}"
        start_ns = 1_000_000_000 - round(latency * 1_000_000_000) if index == count - 1 else index * 5_000_000
        if source_id in previous_by_source:
            start_ns = max(start_ns, previous_by_source[source_id])
        end_ns = start_ns + round(latency * 1_000_000_000)
        result.append({
            "source_id": source_id,
            "frame_id": f"frame{index}",
            "latency_seconds": latency,
            "clock_id": "monotonic",
            "start_ns": start_ns,
            "end_ns": end_ns,
        })
        previous_by_source[source_id] = end_ns
    return result


def raw_evidence(profile):
    if profile == "tensor":
        return tensor_evidence()
    records = {
        "image": [{"id": "plane0", "shape": [2], "reference": [0, 255], "amd": [0, 255]}],
        "detector": [{
            "id": "frame0",
            "reference": [
                {"class_id": "car", "score": 0.8999999761581421, "box": [0, 0, 10, 10]},
                {"class_id": "person", "score": 0.800000011920929, "box": [20, 20, 30, 30]},
            ],
            "amd": [
                {"class_id": "car", "score": 0.8999999761581421, "box": [0, 0, 10, 10]},
                {"class_id": "person", "score": 0.800000011920929, "box": [20, 20, 30, 30]},
            ],
            "annotation": [
                {"class_id": "car", "box": [0, 0, 10, 10]},
                {"class_id": "person", "box": [20, 20, 30, 30]},
            ],
        }],
        "classifier": [
            {"id": "sample0", "reference_top1": "car", "amd_top1": "car", "annotation": {"class_id": "car"}},
            {"id": "sample1", "reference_top1": "person", "amd_top1": "person", "annotation": {"class_id": "person"}},
        ],
        "segmentation": [{"id": "mask0", "shape": [4], "reference": [0, 0, 1, 1], "amd": [0, 0, 1, 1], "annotation": [0, 0, 1, 1]}],
        "tracker": [{
            "id": "tracker0",
            "frame_id": 0,
            "reference": [{"track_id": "track0", "box": [0, 0, 10, 10]}],
            "amd": [{"track_id": "track0", "box": [0, 0, 10, 10]}],
            "annotation": [{"track_id": "truth0", "box": [0, 0, 10, 10]}],
        }],
    }
    record_list = records.get(profile, [{"id": "sequence0", "shape": [2], "reference": [0.0, 1.0], "amd": [0.0, 1.0]}])
    datatype = "UINT8" if profile in {"image", "segmentation", "codec"} else "FP32"
    for record in record_list:
        if profile == "image":
            record["plane_id"] = "Y"
        if profile == "segmentation":
            record["binding_id"] = "mask"
    return {
        "collection_id": f"{profile}-fixture",
        "evidence_path": f"{profile}.json",
        "dataset_digest": DIGEST,
        "annotation_digest": DIGEST,
        "binding_datatype": datatype,
        "reference_result_digest": CUDA_REFERENCE_RESULT_DIGEST,
        "amd_result_digest": AMD_TEST_RESULT_DIGEST,
        "records": copy.deepcopy(record_list),
    }


def set_oracle_coverage(oracle, profile, sample, computed, item, policy=None):
    records = []
    identity_fields = ("sample_id", "frame_id", "sequence_id", "source_id", "binding_id", "plane_id")
    for record in sample["records"]:
        descriptor = {
            "id": record["id"],
            "binding_datatype": sample["binding_datatype"],
            **{key: copy.deepcopy(record[key]) for key in identity_fields if key in record},
        }
        if "shape" in record:
            descriptor["shape"] = copy.deepcopy(record["shape"])
        records.append(descriptor)
    coverage = {
        "schema": "deepstream-rocm-evaluation-coverage-v1",
        "schema_version": 1,
        "profile": profile,
        "metric": oracle["metric"],
        "scope": oracle["scope"],
        "collection_id": sample["collection_id"],
        "dataset_digest": sample["dataset_digest"],
        "annotation_digest": sample["annotation_digest"],
        "records": records,
        "sample_counts": {oracle["scope"]: computed["sample_count"]},
        "classes": list(item.get("numerical_classes", [])),
    }
    if policy and policy.get("comparator"):
        coverage["comparator"] = policy["comparator"]
    coverage["manifest_digest"] = _digest(coverage)
    oracle["coverage"] = coverage


def source4_configuration_files(backend):
    return {
        SOURCE4_CONFIG_PATH: source4_config(backend),
        source4_include_path("config_infer_primary.txt"): source4_include_config("config_infer_primary.txt", backend),
        source4_include_path("config_infer_secondary_vehicletypes.txt"): source4_include_config("config_infer_secondary_vehicletypes.txt", backend),
        source4_include_path("config_infer_secondary_vehiclemake.txt"): source4_include_config("config_infer_secondary_vehiclemake.txt", backend),
    }


def baseline_run(run_id, backend, throughput=100):
    record = {
        "run_id": run_id,
        "backend": backend,
        "platform_id": "amd-test" if backend == "amd" else "nvidia-test",
        "source_commit": COMMIT,
        "command": f"run {run_id}",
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
        "input_digests": {"input": DIGEST, "dataset": DIGEST, "annotations": DIGEST},
        "backend_input_digests": {"test-fixture": DIGEST, "container-image": DIGEST, "container-context": DIGEST, "container-base": DIGEST},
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


def configuration_mappings():
    def execution(identifier, group, key, root, amd_value, nvidia_value, input_key, sidecar_key=""):
        return {
            "id": identifier,
            "semantic_group": group,
            "semantic_key": key,
            "semantic_value": "execution-only",
            "amd_value": amd_value,
            "nvidia_value": nvidia_value,
            "execution_only": True,
            "reviewers": ["reviewer-a", "reviewer-b"],
            "configuration_root": root,
            "backend_input_key": input_key,
            "backend_sidecar_key": sidecar_key,
        }

    mappings = [
        execution("primary-cache-root", "primary-gie", "model-engine-file", SOURCE4_CONFIG_PATH, "migraphx-primary.cache", "../../models/Primary_Detector/resnet18_trafficcamnet_pruned.onnx_b4_gpu0_fp16.engine", "primary-cache", "primary-cache-sidecar"),
        execution("primary-cache-include", "property", "model-engine-file", source4_include_path("config_infer_primary.txt"), "migraphx-primary.cache", "../../models/Primary_Detector/resnet18_trafficcamnet_pruned.onnx_b30_gpu0_fp16.engine", "primary-cache", "primary-cache-sidecar"),
        execution("vehicletypes-cache-root", "secondary-gie0", "model-engine-file", SOURCE4_CONFIG_PATH, "migraphx-vehicletypes.cache", "../../models/Secondary_VehicleTypes/resnet18_vehicletypenet_pruned.onnx_b16_gpu0_fp16.engine", "vehicletypes-cache", "vehicletypes-cache-sidecar"),
        execution("vehicletypes-cache-include", "property", "model-engine-file", source4_include_path("config_infer_secondary_vehicletypes.txt"), "migraphx-vehicletypes.cache", "../../models/Secondary_VehicleTypes/resnet18_vehicletypenet_pruned.onnx_b16_gpu0_fp16.engine", "vehicletypes-cache", "vehicletypes-cache-sidecar"),
        execution("vehiclemake-cache-root", "secondary-gie1", "model-engine-file", SOURCE4_CONFIG_PATH, "migraphx-vehiclemake.cache", "../../models/Secondary_VehicleMake/resnet18_vehiclemakenet_pruned.onnx_b16_gpu0_fp16.engine", "vehiclemake-cache", "vehiclemake-cache-sidecar"),
        execution("vehiclemake-cache-include", "property", "model-engine-file", source4_include_path("config_infer_secondary_vehiclemake.txt"), "migraphx-vehiclemake.cache", "../../models/Secondary_VehicleMake/resnet18_vehiclemakenet_pruned.onnx_b16_gpu0_fp16.engine", "vehiclemake-cache", "vehiclemake-cache-sidecar"),
        execution("tracker-library", "tracker", "ll-lib-file", SOURCE4_CONFIG_PATH, "libds_amdobjecttracker.so", "/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so", "tracker-library"),
        {
            "id": "source0-uri",
            "semantic_group": "source0",
            "semantic_key": "uri",
            "semantic_value": "asset:source0",
            "amd_value": "file://../../streams/sample_1080p_h264.mp4",
            "nvidia_value": "file://../../streams/sample_1080p_h264.mp4",
            "execution_only": False,
            "reviewers": ["reviewer-a", "reviewer-b"],
            "configuration_root": SOURCE4_CONFIG_PATH,
            "backend_input_key": "source0",
        },
    ]
    return mappings


def catalog():
    categories = INVENTORY_CATEGORIES
    result = {
        "generator": "deepstream-independent-inventory-v1",
        "generator_digest": _inventory_generator_digest(),
        "configuration_mappings": configuration_mappings(),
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
                "inventory_ids": [f"inventory/{category}" for category in categories],
                "semantic_input_keys": ["input", "dataset", "annotations"],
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
            "source4_inventory_id": f"sample/{SOURCE4_CONFIG_PATH}",
            "amd_source4_inventory_id": "sample/configs/amd/source4_1080p_dec_infer-resnet_tracker_sgie_tiled_display.txt",
            "amd_configuration_bytes_digest": DIGEST,
            "configuration_canonicalizer_digest": canonicalizer_digest(),
            "configuration_mappings_digest": _digest(configuration_mappings()),
            "source4_asset_uri": "https://example.invalid/probe.deb",
            "amd_asset_uri": "https://example.invalid/amd-samples.deb",
            "amd_config_artifact_path": SOURCE4_CONFIG_PATH,
            "command": SOURCE4_COMMAND,
            "source_ids": [f"source{index}" for index in range(4)],
            "nvidia_sanity_test_id": "source4-nvidia-sanity",
            "policy_id": "policy-probe",
            "required_stage_contract": {
                "source0": ["uri", "num-sources"],
                "streammux": ["batch-size"],
                "primary-gie": ["onnx-file"],
                "secondary-gie0": ["onnx-file"],
                "secondary-gie1": ["onnx-file"],
                "tracker": ["ll-config-file"],
                "tiled-display": ["rows", "columns"],
            },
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
        "schema_version": 4,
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
            "driver_environment": {},
            "repository_root": "/nonexistent",
            "gitlink_roots": {},
            "backend_environments": {
                "amd": {
                    "gpu_vendor": "amd",
                    "rocm_path": "/opt/rocm",
                    "cuda_path": "",
                    "ds_root": "/tmp/amd",
                    "deps_root": "/tmp/deps",
                    "package_staging_root": "/tmp/amd-package",
                    "toolchain_digest": DIGEST,
                },
                "nvidia": {
                    "gpu_vendor": "nvidia",
                    "rocm_path": "",
                    "cuda_path": "/usr/local/cuda",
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
                "image_id": "inventory/container-image",
                "context_digest": DIGEST,
                "definition_inventory_id": "inventory/container-definition",
                "definition_digest": DIGEST,
                "base_inventory_id": "inventory/container-base",
                "base_reference_digest": DIGEST,
                "base_image_digest": DIGEST,
                "image_digest": DIGEST,
                "package_digest": DIGEST,
                "context_path": "/evidence/oci-context.tar",
                "context_entries": [],
                "oci_layout_path": "/evidence/oci-layout",
                "oci_index_digest": DIGEST,
                "config_digest": DIGEST,
                "layer_digests": [],
                "diff_ids": [],
                "base_payload_entries": [],
                "build_execution": {},
                "image_reference": "parity/initial:latest",
                "oci_archive_path": "/evidence/oci-image.tar",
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
                    {"path": "libprobe.so", "digest": DIGEST, "component_id": "probe", "file_type": "elf", "backend_note": "nvidia", "backend_symbol": "ds_gpu_backend_nvidia"},
                    *(
                        {
                            "path": entry["path"],
                            "digest": entry["digest"],
                            "component_id": "probe",
                            "file_type": "package-metadata",
                        }
                        for entry in package_metadata_entries()
                    ),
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
                "outputs": [],
                "asset_ids": [],
                "external_asset_ids": [],
                "external_asset_evidence": {},
                "unused_asset_ids": [],
                "unused_asset_evidence": {},
                "artifacts": [],
                "asset_payloads": [],
                "package_metadata": package_metadata_entries(),
                "payload_entries": [{"path": entry["path"], "digest": entry["digest"]} for entry in package_metadata_entries()],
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
    baseline_latency = latency_evidence(100)
    data["performance_samples"] = {
        _digest(performance_evidence(latency)): performance_evidence(latency),
        _digest(performance_evidence(baseline_latency)): performance_evidence(baseline_latency),
    }
    memory = memory_evidence()
    data["memory_evidence"] = {_digest(memory): memory}
    _refresh_numerical_files(data)
    _refresh_profiler_files(data)
    _refresh_elf_scans(data)
    _refresh_rdma_evidence(data)
    _refresh_baseline_registry(data)
    _refresh_detached_ledger(data)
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
        "command": "run test",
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
        "input_digests": {"input": DIGEST, "dataset": DIGEST, "annotations": DIGEST},
        "backend_input_digests": {"test-fixture": DIGEST, "container-image": DIGEST, "container-context": DIGEST, "container-base": DIGEST},
        "result_digests": {"test": DIGEST},
        "test_results": [make_test_result(outcome)],
    }
    if kind != "unit":
        run["test_results"][0]["test_id"] = f"test-{kind}"
        run["result_digests"] = {f"test-{kind}": DIGEST}
    if kind == "stress":
        sources = {f"source{index}": 10 for index in range(4)}
        run["stress"] = {
            "duration_seconds": STRESS_DURATION_SECONDS,
            "dynamic_cycles": 100,
            "restarts": 100,
            "source_progress": {source: 1000 for source in sources},
            "restart_frame_deltas": copy.deepcopy(sources),
            "checkpoints": [
                {
                    "elapsed_seconds": index * STRESS_DURATION_SECONDS / 100,
                    "monotonic_ns": index,
                    "cycle": index,
                    "restart": index,
                    "source_progress": {source: index * 10 for source in sources},
                    "quiesced": True,
                    "quiescence_seconds": 0.001,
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
                    "elapsed_seconds": index * STRESS_DURATION_SECONDS / 100,
                    "monotonic_ns": index,
                    "source_progress": copy.deepcopy(sources),
                    "cumulative_progress": {source: index * 10 for source in sources},
                    "fresh": True,
                }
                for index in range(1, 101)
            ],
            "restart_records": [
                {
                    "restart": index,
                    "elapsed_seconds": index * STRESS_DURATION_SECONDS / 100,
                    "monotonic_ns": index,
                    "source_progress": copy.deepcopy(sources),
                    "cumulative_progress": {source: index * 10 for source in sources},
                    "quiescence_seconds": 0.001,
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
            "sample_digest": _digest(performance_evidence(latency_evidence())),
            "clock_id": "monotonic",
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
        "profiler_protocol_digest": profiler_protocol_digest(),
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


def _shared_fixture_root():
    global SHARED_FIXTURE_TEMP
    if SHARED_FIXTURE_TEMP is None:
        SHARED_FIXTURE_TEMP = tempfile.TemporaryDirectory(prefix="deepstream-parity-shared-")
        REPOSITORY_TEMPS.append(SHARED_FIXTURE_TEMP)
    return Path(SHARED_FIXTURE_TEMP.name)


def _evidence_root(data):
    if id(data) not in EXECUTION_EVIDENCE_ROOTS:
        temporary = tempfile.TemporaryDirectory(prefix="parity-evidence-")
        REPOSITORY_TEMPS.append(temporary)
        EXECUTION_EVIDENCE_ROOTS[id(data)] = (data, Path(temporary.name))
    return EXECUTION_EVIDENCE_ROOTS[id(data)][1]


def _write_evidence(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _register_numerical_sample(data, sample):
    digest = _digest(sample)
    data["numerical_samples"][digest] = sample
    path = _evidence_root(data) / sample["evidence_path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json.dumps(sample, sort_keys=True, separators=(",", ":")).encode())
    return digest


def _refresh_numerical_files(data):
    for digest, sample in data.get("numerical_samples", {}).items():
        if _digest(sample) != digest:
            continue
        path = _evidence_root(data) / sample["evidence_path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(json.dumps(sample, sort_keys=True, separators=(",", ":")).encode())


def _refresh_elf_scans(data):
    root = _evidence_root(data)
    for index, record in enumerate(data["build_records"]):
        backend = record["backend"]
        objects = record.setdefault("dependency_objects", {})
        for dependency in record["elf_dependencies"]:
            resolved = dependency["resolved_path"]
            if resolved not in objects:
                if resolved == "libfoo.so":
                    _linked_elf_fixture(backend)
                    path = ELF_FIXTURE_ROOTS[(backend, "linked")] / resolved
                elif resolved == "libaudit.so":
                    _audit_elf_fixture(backend)
                    path = ELF_FIXTURE_ROOTS[(backend, "audit")] / resolved
                else:
                    path = _evidence_root(data) / f"dependency-{backend}-{len(objects)}.so"
                    path.write_bytes(_elf_fixture(backend, Path(resolved).name))
                objects[resolved] = {
                    "path": str(path),
                    "digest": "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest(),
                }
        for owner in record["dependency_free_artifacts"]:
            root_path = Path(record["root"]) / owner.split(":", 1)[0]
            if root_path.suffix == ".whl":
                member_path = owner.split(":", 1)[1]
                member = next(item for item in inspect_wheel(root_path)["native_elf_members"] if item["path"] == member_path)
                record["dependency_free_evidence"][owner] = _digest(member["inspection"])
            elif root_path.is_file():
                inspection = inspect_elf_bytes(root_path.read_bytes(), owner)
                record["dependency_free_evidence"][owner] = _digest(inspection)
        evidence = {
            "dependencies": record["elf_dependencies"],
            "objects": objects,
            "dependency_free_artifacts": record["dependency_free_artifacts"],
        }
        path = _evidence_root(data) / f"elf-scan-{backend}-{index}.json"
        path.write_bytes(json.dumps(evidence, sort_keys=True, separators=(",", ":")).encode())
        record["elf_scan_path"] = str(path)
        record["elf_scan_digest"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
        dynamic = [dependency for dependency in record["elf_dependencies"] if dependency["relationship"] == "dynamic"]
        if dynamic:
            scanner = root / "commands" / f"dynamic-scan-{backend}-{index}"
            payload = json.dumps({"edges": dynamic}, sort_keys=True, separators=(",", ":")) + "\n"
            scanner.write_text(f"#!/bin/sh\nprintf '%s\\n' '{payload}'\n")
            scanner.chmod(0o755)
            execution = execute(
                [str(scanner)],
                cwd=root,
                evidence_root=root,
                execution_id=f"dynamic-scan-{backend}-{index}",
                acceptance_run_id=data["acceptance_run"]["id"],
                parent_execution_id="driver",
                environment={"PATH": f"{root / 'commands'}:/usr/bin:/bin"},
            )
            stdout_path = root / (hashlib.sha256(execution["execution_id"].encode()).hexdigest()[:24] + ".stdout")
            record["dynamic_scan"] = {
                "command": str(scanner),
                "execution": execution,
                "output_path": str(stdout_path),
                "output_digest": "sha256:" + hashlib.sha256(stdout_path.read_bytes()).hexdigest(),
            }
        else:
            record.pop("dynamic_scan", None)


def _refresh_stress_evidence(data):
    data.setdefault("stress_evidence", {})
    for component in _iter_leaves(data["components"]):
        for run in component["validation_runs"]:
            if run["kind"] != "stress":
                continue
            stress = run["stress"]
            if stress.get("raw_digest") in data["stress_evidence"]:
                continue
            output = bytearray()
            output_records = []
            for cycle in stress["cycle_records"]:
                for source_id in sorted(stress["source_progress"]):
                    content = f"cycle={cycle['cycle']};source={source_id};frame={cycle['source_progress'][source_id]}\n".encode()
                    offset = len(output)
                    output.extend(content)
                    output_records.append({
                        "cycle": cycle["cycle"],
                        "source_id": source_id,
                        "frame_id": cycle["source_progress"][source_id],
                        "offset": offset,
                        "length": len(content),
                        "digest": "sha256:" + hashlib.sha256(content).hexdigest(),
                        "monotonic_ns": cycle["monotonic_ns"],
                    })
            output_path = Path(run["evidence_root"]) / "stress-output.bin"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(output)
            raw_run = {key: copy.deepcopy(value) for key, value in stress.items() if key != "raw_digest"}
            invocation = json.loads(Path(run["execution"]["invocation_path"]).read_text())
            terminal = json.loads(Path(run["execution"]["terminal_path"]).read_text())
            evidence = {
                "evidence_path": "stress.json",
                "output_path": "stress-output.bin",
                "output_digest": "sha256:" + hashlib.sha256(output).hexdigest(),
                "output_records": output_records,
                "terminal": {"exit_code": 0 if stress["outcome"] == "passed" else 1, "early_exit": stress["outcome"] != "passed"},
                "gpu_errors": [] if stress["outcome"] == "passed" else ["forced stress failure"],
                "sanitizer_findings": [],
                "leak_findings": [],
                "run": raw_run,
                "started_monotonic_ns": invocation["started_monotonic_ns"],
                "ended_monotonic_ns": terminal["ended_monotonic_ns"],
            }
            path = Path(run["evidence_root"]) / evidence["evidence_path"]
            path.write_bytes(json.dumps(evidence, sort_keys=True, separators=(",", ":")).encode())
            digest = _digest(evidence)
            data["stress_evidence"][digest] = evidence
            stress["raw_digest"] = digest


def _refresh_rdma_evidence(data):
    data.setdefault("rdma_evidence", {})
    for component in _iter_leaves(data["components"]):
        for run in component["validation_runs"]:
            endpoints = run.get("endpoint_platform_ids")
            if not endpoints:
                continue
            digests = {}
            registrations = {
                endpoint: {
                    "registered": True,
                    "memory_type": "rocm-device",
                    "bytes": 4096,
                    "allocation_id": f"hip-allocation-{index}",
                    "generation": 1,
                }
                for index, endpoint in enumerate(endpoints)
            }
            transfers = []
            for index, direction in enumerate((f"{endpoints[0]}->{endpoints[1]}", f"{endpoints[1]}->{endpoints[0]}")):
                transfers.append({
                    "direction": direction,
                    "registered_allocations": {endpoint: registrations[endpoint]["allocation_id"] for endpoint in endpoints},
                    "bytes": 4096,
                    "transfer_id": f"transfer-{index}",
                    "session_id": "rdma-session-0",
                    "allocation_generations": {endpoint: 1 for endpoint in endpoints},
                    "payload": direction + ":" + "x" * (4095 - len(direction)),
                    "payload_digest": "sha256:" + hashlib.sha256((direction + ":" + "x" * (4095 - len(direction))).encode()).hexdigest(),
                    "submitted": [1, 2, 3],
                    "completed": [1, 2, 3],
                    "data_acknowledged": [1, 2, 3],
                    "close_acknowledged": True,
                    "close_sequence": [4, 5, 6],
                    "close_results": {"hipIpcCloseMemHandle": 0, "mapped_close": 0, "pool_reuse_authorized": True},
                })
            for test in run["test_results"]:
                if not test["test_id"].startswith("rdma-"):
                    continue
                document = {
                    "evidence_path": f"{run['run_id']}/{test['test_id']}-rdma.json",
                    "run_id": run["run_id"],
                    "test_id": test["test_id"],
                    "execution_id": test["execution"]["execution_id"],
                    "endpoint_execution_ids": {endpoint: execution["execution_id"] for endpoint, execution in test["endpoint_executions"].items()},
                    "result_digest": run["result_digests"][test["test_id"]],
                    "endpoint_platform_ids": copy.deepcopy(endpoints),
                    "rdma_interfaces": copy.deepcopy(run["rdma_interfaces"]),
                    "registered_memory": copy.deepcopy(registrations),
                    "transfers": copy.deepcopy(transfers),
                }
                path = Path(run["evidence_root"]) / document["evidence_path"]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
                digest = _digest(document)
                data["rdma_evidence"][digest] = document
                digests[test["test_id"]] = digest
            run["rdma_evidence_digests"] = digests


def _refresh_profiler_files(data, force=False, target_run=None):
    runs = [*data["baseline_runs"], *[run for component in _iter_leaves(data["components"]) for run in component["validation_runs"]]]
    for run in runs:
        if target_run is not None and run is not target_run:
            continue
        performance = run.get("performance")
        if not performance:
            continue
        execution_id = f"baseline-{run['run_id']}" if any(reference is run for reference in data["baseline_runs"]) else f"run-{run['run_id']}"
        if not force and PERFORMANCE_BINDINGS.get(id(run)) == execution_id:
            continue
        for digest, registry_name in ((performance["sample_digest"], "performance_samples"), (performance["profiler_digest"], "memory_evidence")):
            evidence = data.get(registry_name, {}).get(digest)
            if evidence is None or _digest(evidence) != digest:
                continue
            path = Path(run["evidence_root"]) / evidence["evidence_path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            content = json.dumps(evidence, sort_keys=True, separators=(",", ":")).encode()
            if force or not path.exists() or path.read_bytes() != content:
                path.write_bytes(content)


def _bind_performance_execution(data, run):
    performance = run.get("performance")
    if not performance or "performance_samples" not in data:
        return
    baseline = next((reference for reference in data["baseline_runs"] if reference is run), None)
    execution_id = f"baseline-{run['run_id']}" if baseline is not None else f"run-{run['run_id']}"
    invocation_path = Path(run["evidence_root"]) / (hashlib.sha256(execution_id.encode()).hexdigest()[:24] + ".invocation.json")
    started = json.loads(invocation_path.read_text())["started_monotonic_ns"]
    sample_digest = performance["sample_digest"]
    sample = data["performance_samples"].pop(sample_digest, None)
    if sample is None:
        evidence_path = f"latency-{performance['measured_frames']}.json"
        candidates = [value for value in data["performance_samples"].values() if value["evidence_path"].endswith(evidence_path)]
        if not candidates:
            raise ValueError(f"cannot resolve shared performance samples for {execution_id}")
        sample = copy.deepcopy(candidates[0])
    origin = min(record["start_ns"] for record in sample["samples"])
    for record in sample["samples"]:
        record["start_ns"] = started + record["start_ns"] - origin
        record["end_ns"] = started + record["end_ns"] - origin
    sample["evidence_path"] = f"{run['run_id']}-latency-{len(sample['samples'])}.json"
    sample_digest = _digest(sample)
    data["performance_samples"][sample_digest] = sample
    performance["sample_digest"] = sample_digest
    profiler_digest = performance["profiler_digest"]
    profiler = data["memory_evidence"].pop(profiler_digest, None)
    if profiler is None:
        profiler = copy.deepcopy(next(iter(data["memory_evidence"].values())))
    for index, observation in enumerate(profiler["observations"], 1):
        observation["timestamp_ns"] = started + index
    profiler["evidence_path"] = f"{run['run_id']}-profiler.json"
    profiler_digest = _digest(profiler)
    data["memory_evidence"][profiler_digest] = profiler
    performance["profiler_digest"] = profiler_digest
    if baseline is not None:
        refresh_baseline(baseline)
    deadline = max(record["end_ns"] for record in sample["samples"])
    remaining = deadline - time.monotonic_ns()
    if remaining > 0:
        time.sleep(remaining / 1_000_000_000)
    PERFORMANCE_BINDINGS[id(run)] = execution_id
    _refresh_profiler_files(data, force=True, target_run=run)


def _refresh_baseline_registry(data):
    path = _evidence_root(data) / "baseline-registry.json"
    document = {
        "registry_id": "baseline-registry",
        "runs": {run["run_id"]: run["record_digest"] for run in data["baseline_runs"]},
    }
    path.write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
    data["acceptance_run"]["baseline_registry_path"] = str(path)
    data["acceptance_run"]["baseline_registry_digest"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _refresh_detached_ledger(data):
    root = _evidence_root(data)
    acceptance = data["acceptance_run"]
    ledger_path = root / "rocm-parity.json"
    manifest_path = root / "generated-files.json"
    acceptance["populated_ledger_path"] = str(ledger_path)
    generated_roots = {root}
    for component in _iter_leaves(data["components"]):
        for run in component["validation_runs"]:
            if run["kind"] == "stress":
                stress_root = _stress_root(data, run)
                if stress_root.is_dir():
                    generated_roots.add(stress_root)
    generated_roots.update(Path(manifest["root"]) for manifest in data["install_manifests"] if Path(manifest["root"]).is_dir())
    generated_roots.update(Path(manifest["toolchain"]["runtime_root"]) for manifest in data["install_manifests"] if Path(manifest["toolchain"]["runtime_root"]).is_dir())
    generated_roots.update(Path(environment["package_staging_root"]) for environment in acceptance["backend_environments"].values() if Path(environment["package_staging_root"]).is_dir())
    for asset in acceptance.get("offline_assets", {}).values():
        generated_roots.add(Path(asset["path"]).parent)
    for record in data["build_records"]:
        for evidence in record.get("dependency_objects", {}).values():
            generated_roots.add(Path(evidence["path"]).parent)
    acceptance["generated_roots"] = sorted(str(path) for path in generated_roots)
    entries = []
    excluded = {ledger_path.resolve(), manifest_path.resolve()}
    for generated_root in generated_roots:
        for entry in snapshot_tree(generated_root)["entries"]:
            if entry["type"] not in {"file", "symlink"}:
                continue
            path = generated_root / entry["path"]
            if path.resolve() in excluded:
                continue
            item = {"path": str(path), "type": entry["type"]}
            if entry["type"] == "file":
                item["digest"] = entry["digest"]
            else:
                item["target"] = entry["target"]
            entries.append(item)
    entries.sort(key=lambda entry: entry["path"])
    manifest = {"schema_version": 1, "populated_ledger_path": str(ledger_path), "entries": entries}
    manifest_path.write_bytes(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())
    acceptance["generated_file_manifest_path"] = str(manifest_path)
    acceptance["generated_file_manifest_digest"] = "sha256:" + hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    ledger_path.write_bytes(json.dumps(data, sort_keys=True, separators=(",", ":")).encode())


def _iter_leaves(nodes):
    for node in nodes:
        if node["node_type"] == "leaf":
            yield node
        else:
            yield from _iter_leaves(node["children"])


def _stress_root(data, run):
    return _shared_fixture_root() / f"run-{run['run_id']}" / data["evaluation_commit"]


def _shared_stress_execution(data, run):
    execution_id = f"run-{run['run_id']}"
    run["evidence_root"] = str(_evidence_root(data))
    root = _stress_root(data, run)
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    worker_source = Path(__file__).with_name("fixture_stress_worker.py")
    worker = root / "fixture_stress_worker.py"
    worker.write_bytes(worker_source.read_bytes())
    runner_source = worker_source.parent.parent / "rocm_execution.py"
    (root / "runner.py").write_bytes(runner_source.read_bytes())
    stress = {key: copy.deepcopy(value) for key, value in run["stress"].items() if key != "raw_digest"}
    spec = {
        "stress": stress,
        "execution_id": execution_id,
        "run_id": run["run_id"],
        "acceptance_run_id": run["acceptance_run_id"],
    }
    spec_path = root / "stress-spec.json"
    spec_path.write_bytes(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode())
    backend_environment = data["acceptance_run"]["backend_environments"][run["backend"]]
    environment = {
        "PATH": "/usr/bin:/bin",
        "GPU_VENDOR": run["backend"],
        "DS_ROOT": backend_environment["ds_root"],
        "DEPS_ROOT": backend_environment["deps_root"],
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if run["backend"] == "amd":
        environment["ROCM_PATH"] = backend_environment["rocm_path"]
    else:
        environment["CUDA_PATH"] = backend_environment["cuda_path"]
    execution = execute(
        ["/usr/bin/python3", str(worker), str(spec_path)],
        cwd=root,
        evidence_root=root,
        execution_id=execution_id,
        acceptance_run_id=run["acceptance_run_id"],
        parent_execution_id="driver",
        environment=environment,
        source_commit=data["evaluation_commit"],
        source_tree_digest=data["baseline_catalog"]["source_tree_digest"],
        on_complete=lambda _process: _refresh_source4_stage_evidence(data, target_run=run, force=True, stdout_path=root / (hashlib.sha256(execution_id.encode()).hexdigest()[:24] + ".stdout")),
    )
    runner_path = json.loads(Path(execution["invocation_path"]).read_text())["runner_path"]
    mappings = {str(root): str(root), runner_path: str(root / "runner.py")}
    evidence = validate_execution_record(
        execution,
        acceptance_run_id=run["acceptance_run_id"],
        expected_execution_id=execution_id,
        parent_execution_id="driver",
        path_mappings=mappings,
    )
    invocation = evidence["invocation"]
    terminal = evidence["terminal"]
    if (invocation["source_commit"], invocation["source_tree_digest"]) != (data["evaluation_commit"], data["baseline_catalog"]["source_tree_digest"]) or invocation["runner_path"] != runner_path or invocation["environment"] != environment:
        raise ValueError("stress execution source/environment mismatch")
    expected_argv = ["/usr/bin/python3", str(worker), str(spec_path)]
    if invocation["argv"] != expected_argv or invocation["cwd"] != str(root):
        raise ValueError("stress execution command mismatch")
    document = json.loads((root / "stress.json").read_text())
    for field in ("duration_seconds", "checkpoints", "cycle_records", "restart_records"):
        stress[field] = copy.deepcopy(document["run"][field])
        run["stress"][field] = copy.deepcopy(document["run"][field])
    started = document.get("started_monotonic_ns")
    ended = document.get("ended_monotonic_ns")
    if not isinstance(started, int) or not isinstance(ended, int) or not invocation["started_monotonic_ns"] <= started <= ended <= terminal["ended_monotonic_ns"]:
        raise ValueError("stress worker interval is invalid")
    if ended - started < STRESS_DURATION_SECONDS * 1_000_000_000 or terminal["monotonic_duration_ns"] < STRESS_DURATION_SECONDS * 1_000_000_000:
        raise ValueError("stress execution is shorter than the configured duration")
    if document.get("run") != stress or document.get("execution_id") != execution_id or document.get("run_id") != run["run_id"] or document.get("acceptance_run_id") != run["acceptance_run_id"]:
        raise ValueError("stress evidence identity mismatch")
    output = (root / "stress-output.bin").read_bytes()
    if document.get("output_digest") != "sha256:" + hashlib.sha256(output).hexdigest():
        raise ValueError("stress output digest mismatch")
    document["evidence_path"] = f"{run['run_id']}-stress.json"
    document["output_path"] = f"{run['run_id']}-stress-output.bin"
    document["execution_path_mappings"] = mappings
    (root / "stress.json").write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
    digest = _digest(document)
    run["execution"] = execution
    run["command"] = invocation["command"]
    run["stress"]["raw_digest"] = digest
    data.setdefault("stress_evidence", {})[digest] = copy.deepcopy(document)
    for source_name, destination_name in (("stress.json", document["evidence_path"]), ("stress-output.bin", document["output_path"])):
        destination = Path(run["evidence_root"]) / destination_name
        if source_name == "stress.json":
            destination.write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
        else:
            shutil.copy2(root / source_name, destination)


def _normalize_driver_output_permissions(data):
    evidence = _evidence_root(data)
    evidence.chmod(0o777)
    for pattern in ("*.cid", "rocm-production.json"):
        for path in evidence.glob(pattern):
            path.unlink()
    roots = [item["root"] for item in data["install_manifests"]]
    roots.extend(item["package_staging_root"] for item in data["acceptance_run"]["backend_environments"].values())
    for root in roots:
        root = Path(root)
        for path in (root, *root.rglob("*")):
            if path.is_symlink():
                continue
            if path.is_dir():
                path.chmod(0o777)
            elif path.is_file():
                path.chmod(path.stat().st_mode | 0o666)


def _production_manifest(data):
    acceptance = data["acceptance_run"]
    repository = Path(acceptance["repository_root"])
    if not repository.is_dir():
        acceptance.pop("production_manifest_path", None)
        acceptance.pop("production_manifest_digest", None)
        return None
    root = _evidence_root(data)
    for manifest in data["install_manifests"]:
        _refresh_archive(data, manifest["backend"])
    methods = []

    def source_digest(path):
        return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()

    for manifest in data["install_manifests"]:
        backend = manifest["backend"]
        build = next(record for record in data["build_records"] if record["backend"] == backend)
        package = next(record for record in data["package_records"] if record["backend"] == backend)
        environment = data["acceptance_run"]["backend_environments"][backend]
        execution_environment = {
            "PATH": "/usr/bin:/bin",
            "GPU_VENDOR": backend,
            "ROCM_PATH": environment["rocm_path"],
            "CUDA_PATH": environment["cuda_path"],
            "DS_ROOT": environment["ds_root"],
            "DEPS_ROOT": environment["deps_root"],
            "PACKAGE_STAGING_ROOT": environment["package_staging_root"],
            "CC": manifest["toolchain"]["compiler_path"],
            "STRIP": "/usr/bin/strip",
        }
        compile_methods = []
        if "libprobe.so" in build["artifact_digests"]:
            output = Path(manifest["root"]) / "libprobe.so"
            arguments = ["/usr/bin/cc", "-shared", "-nostdlib"]
            linked = next((dependency for dependency in build.get("elf_dependencies", []) if dependency["relationship"] == "direct" and dependency["resolved_path"] in build.get("dependency_objects", {})), None)
            audited = next((dependency for dependency in build.get("elf_dependencies", []) if dependency["relationship"] == "audit" and dependency["resolved_path"] in build.get("dependency_objects", {})), None)
            if linked is not None or audited is not None:
                dependency = audited or linked
                dependency_path = Path(build["dependency_objects"][dependency["resolved_path"]]["path"])
                arguments.extend([str(repository / f"src/probe_{backend}_linked.s"), "-Wl,--no-as-needed,-soname,libprobe.so"])
                if audited is not None:
                    arguments.append(f"-Wl,--audit,{dependency_path}")
                else:
                    arguments.extend([f"-Wl,-rpath,{dependency_path.parent}", f"-L{dependency_path.parent}", "-l:libfoo.so"])
                arguments.extend(["-o", str(output)])
                command = shlex.join(arguments) + " && /bin/chmod 777 " + shlex.quote(str(output))
            else:
                arguments.extend(["-Wl,-soname,libprobe.so", "-x", "assembler", str(repository / f"src/probe_{backend}.s"), "-o", str(output)])
                command = shlex.join(arguments) + " && /usr/bin/strip --strip-unneeded " + shlex.quote(str(output)) + " && /bin/chmod 777 " + shlex.quote(str(output))
            compile_methods.append((
                f"compile-{backend}-libprobe",
                ["/bin/sh", "-c", command],
                {"libprobe.so": build["artifact_digests"]["libprobe.so"]},
                [],
            ))
        for artifact in manifest["artifacts"]:
            artifact_path = artifact["path"]
            if artifact["file_type"] != "wheel" or artifact_path not in build["artifact_digests"]:
                continue
            native = bool(artifact.get("native_members")) or any(tag != "py3-none-any" for tag in artifact.get("wheel_tags", []))
            argv = [
                "/usr/bin/python3", str(repository / "build/fixture_wheel_worker.py"),
                "--output", str(Path(manifest["root"]) / artifact_path),
                "--name", artifact["wheel_name"], "--version", artifact["wheel_version"],
                "--tag", artifact["wheel_tags"][0], "--backend", backend,
            ]
            for requirement in artifact.get("requires_dist", []):
                argv.extend(["--require", requirement])
            if native:
                argv.append("--native")
            if native and artifact.get("origin") == "third-party":
                argv.append("--third-party")
            compile_methods.append((
                f"build-{backend}-wheel-{hashlib.sha256(artifact_path.encode()).hexdigest()[:16]}",
                argv,
                {artifact_path: build["artifact_digests"][artifact_path]},
                [],
            ))
        compile_methods.extend([
            (
                f"compile-{backend}-source4-app",
                ["/bin/sh", "-c", shlex.join(["/usr/bin/cc", "-static-pie", "-nostdlib", "-Wl,--export-dynamic", "-x", "assembler", str(repository / f"src/app_{backend}.s"), "-o", str(Path(manifest["root"]) / SOURCE4_APP_PATH)]) + " && /usr/bin/strip --strip-unneeded " + shlex.quote(str(Path(manifest["root"]) / SOURCE4_APP_PATH)) + " && /bin/chmod 777 " + shlex.quote(str(Path(manifest["root"]) / SOURCE4_APP_PATH))],
                {SOURCE4_APP_PATH: build["artifact_digests"][SOURCE4_APP_PATH]},
                [f"compile-{backend}-libprobe"] if "libprobe.so" in build["artifact_digests"] else [],
            ),
            (
                f"copy-{backend}-source4-config",
                ["/bin/sh", "-c", shlex.join(["/bin/cp", f"configs/source4-{backend}.txt", str(Path(manifest["root"]) / SOURCE4_CONFIG_PATH)]) + " && /bin/chmod 666 " + shlex.quote(str(Path(manifest["root"]) / SOURCE4_CONFIG_PATH))],
                {SOURCE4_CONFIG_PATH: build["artifact_digests"][SOURCE4_CONFIG_PATH]},
                [f"compile-{backend}-source4-app"],
            ),
        ])
        directories = package.get("directories", [])
        if directories:
            script = "from pathlib import Path;" + ";".join(
                f"Path({str(Path(manifest['root']) / directory)!r}).mkdir(parents=True, exist_ok=True)"
                for directory in directories
            )
            compile_methods[-1][1][2] += " && " + shlex.join(["/usr/bin/python3", "-c", script])
        metadata_operations = []
        for entry in package_metadata_entries():
            destination = Path(manifest["root"]) / entry["path"]
            metadata_operations.extend([
                f"Path({str(destination.parent)!r}).mkdir(parents=True, exist_ok=True)",
                f"Path({str(destination)!r}).write_text({entry['text']!r})",
                f"Path({str(destination)!r}).chmod(0o666)",
            ])
        metadata_script = "from pathlib import Path;" + ";".join(metadata_operations)
        compile_methods[-1][1][2] += " && " + shlex.join(["/usr/bin/python3", "-c", metadata_script])
        compile_methods[-1][2].update({entry["path"]: entry["digest"] for entry in package_metadata_entries()})
        for method_id, argv, outputs, depends_on in compile_methods:
            argv = [argument.replace("/usr/bin/cc", execution_environment["CC"]) for argument in argv]
            if method_id == f"compile-{backend}-libprobe":
                source_path = repository / f"src/probe_{backend}{'_linked' if linked or audited else ''}.s"
                source_inputs = {str(source_path): source_digest(source_path)}
                if linked is not None or audited is not None:
                    source_inputs[str(dependency_path)] = source_digest(dependency_path)
            elif method_id == f"compile-{backend}-source4-app":
                source_path = repository / f"src/app_{backend}.s"
                source_inputs = {str(source_path): source_digest(source_path)}
            elif method_id == f"copy-{backend}-source4-config":
                source_path = repository / f"configs/source4-{backend}.txt"
                source_inputs = {str(source_path): source_digest(source_path)}
            else:
                source_inputs = {str(repository / "build/fixture_wheel_worker.py"): source_digest(repository / "build/fixture_wheel_worker.py")}
            methods.append({
                "id": method_id,
                "kind": "build",
                "depends_on": depends_on,
                "root": manifest["root"],
                "cwd": manifest["root"] if method_id.startswith(("compile-", "build-")) else str(repository),
                "environment": execution_environment,
                "argv": argv,
                "outputs": outputs,
                "links": {},
                "source_inputs": source_inputs,
            })
        build["production_method_ids"] = [method[0] for method in compile_methods]
        spec_path = root / f"package-{backend}-spec.json"
        spec = {"backend": backend, "install_root": manifest["root"], "outputs": package["outputs"]}
        spec_path.write_bytes(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode())
        spec_path.chmod(0o644)
        method_id = f"package-{backend}"
        methods.append({
            "id": method_id,
            "kind": "package",
            "depends_on": [f"copy-{backend}-source4-config"],
            "root": environment["package_staging_root"],
            "cwd": str(repository),
            "environment": execution_environment,
            "argv": ["/usr/bin/python3", str(repository / "build/fixture_package_worker.py"), str(spec_path)],
            "outputs": {Path(output["archive_path"]).name: output["archive_digest"] for output in package["outputs"]},
            "links": {},
            "source_inputs": {
                str(repository / "build/fixture_package_worker.py"): source_digest(repository / "build/fixture_package_worker.py"),
                str(spec_path): source_digest(spec_path),
                **{str(Path(manifest["root"]) / path): digest for path, digest in build["artifact_digests"].items()},
            },
        })
        package["production_method_ids"] = [method_id]
    document = {
        "schema": "deepstream-rocm-acceptance-production-v1",
        "evaluation_commit": data["evaluation_commit"],
        "source_tree_digest": data["baseline_catalog"]["source_tree_digest"],
        "acceptance_run_id": acceptance["id"],
        "parent_execution_id": "driver",
        "repository_root": str(repository),
        "evidence_root": str(root),
        "production_path": str(root / "rocm-production.json"),
        "methods": methods,
    }
    path = root / "acceptance-production-input.json"
    path.write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
    path.chmod(0o644)
    acceptance["production_manifest_path"] = str(path)
    acceptance["production_manifest_digest"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    output_roots = [item["root"] for item in data["install_manifests"]]
    output_roots.extend(item["package_staging_root"] for item in acceptance["backend_environments"].values())
    for output_root in output_roots:
        output_path = Path(output_root)
        if output_path.exists():
            shutil.rmtree(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        output_path.chmod(0o777)
    return path


def _prepare_numerical_samples(data):
    samples = data.get("numerical_samples", {})
    rebound_digests = {}
    for component in _iter_leaves(data["components"]):
        for behavior in component["behaviors"]:
            for oracle in behavior.get("oracles", []):
                old_digest = oracle["measured"]["raw_digest"]
                sample = samples.get(rebound_digests.get(old_digest, old_digest))
                profile = behavior["numerical_profile"]
                if sample is None:
                    collection_id = raw_evidence(profile)["collection_id"]
                    candidates = [value for value in samples.values() if value["collection_id"] == collection_id]
                    if len(candidates) == 1:
                        sample = candidates[0]
                if sample is None:
                    continue
                reference_artifact = build_result_artifact(profile, sample, "reference")
                amd_artifact = build_result_artifact(profile, sample, "amd")
                sample["reference_result_digest"] = reference_artifact["digest"]
                sample["amd_result_digest"] = amd_artifact["digest"]
                oracle["reference_raw_result_digest"] = reference_artifact["digest"]
                oracle["measured"]["raw_result_digest"] = amd_artifact["digest"]
                new_digest = _digest(sample)
                if new_digest != old_digest:
                    samples.pop(old_digest, None)
                samples[new_digest] = sample
                oracle["measured"]["raw_digest"] = new_digest
                rebound_digests[old_digest] = new_digest


def _refresh_execution_evidence(data):
    root = _evidence_root(data)
    acceptance = data["acceptance_run"]
    _prepare_numerical_samples(data)
    command_root = root / "commands"
    command_root.mkdir(exist_ok=True)
    for name in ("run", "make", "deepstream-app"):
        path = command_root / name
        path.write_text(
            '#!/bin/sh\n'
            'printf "%s\\n" "$*"\n'
            'for argument in "$@"; do\n'
            '  if [ "$argument" = "--fail" ] || [ "$argument" = "--reject" ]; then exit 1; fi\n'
            'done\n'
        )
        path.chmod(0o755)
    environment = {"PATH": f"{command_root}:/usr/bin:/bin"}
    repository = Path(acceptance["repository_root"])
    cwd = repository if repository.is_dir() else root
    container = next((item for item in data["container_records"] if item.get("build_execution")), None)
    if container:
        _normalize_driver_output_permissions(data)
    production_manifest = _production_manifest(data)
    driver_environment = {
        **environment,
        "GPU_VENDOR": "amd",
        "ROCM_PATH": acceptance["backend_environments"]["amd"]["rocm_path"],
        "DS_ROOT": acceptance["ds_root"],
        "DEPS_ROOT": acceptance["deps_root"],
        "BUILD_LOG": str(root / "build.log"),
        "STAGE_STATE_DIR": str(root / "stage-state"),
        "PACKAGE_STAGING_ROOT": acceptance["backend_environments"]["amd"]["package_staging_root"],
    }
    if production_manifest is not None:
        driver_environment["ACCEPTANCE_PRODUCTION_MANIFEST"] = str(production_manifest)
    acceptance["driver_environment"] = driver_environment
    if container:
        driver_environment["DEEPSTREAM_PACKAGE_DIGEST"] = container["package_digest"]
        network_source = (
            "import json,socket\n"
            "try:\n"
            " socket.create_connection(('127.0.0.1',80),1)\n"
            "except OSError:\n"
            " print(json.dumps({'rocm_confinement_event':1,'kind':'network','operation':'connect','result':'denied','observed_exit':2}))\n"
            " raise SystemExit(2)\n"
            "raise SystemExit(0)\n"
        )
        package_commands = {}
        for manager, operation in (
            ("apt", "apt-get update"),
            ("pip", "pip --version"),
            ("sudo", "sudo true"),
            ("git", "git ls-remote https://example.invalid/repo"),
            ("wget", "wget https://example.invalid/model.onnx"),
            ("curl", "curl https://example.invalid/model.onnx"),
            ("docker", "docker pull alpine"),
        ):
            script = (
                f"{operation}; status=$?; "
                "printf '{\"rocm_confinement_event\":1,\"kind\":\"package_manager\","
                f"\"manager\":\"{manager}\",\"operation\":\"{operation}\",\"result\":\"denied\",\"observed_exit\":%s}}\\n' \"$status\"; "
                "exit \"$status\""
            )
            package_commands[manager] = ["/bin/sh", "-c", script]
        driver_image = acceptance["driver_image"]
        confinement = run_host_driver_confinement(
            image=driver_image["image_reference"],
            driver_command=["bash", "build/build.sh", *acceptance["driver_options"]],
            network_probe_command=["/usr/bin/python3", "-c", network_source],
            package_manager_probes=package_commands,
            sealed_dependencies=[{"source": acceptance["deps_root"], "target": acceptance["deps_root"], "read_only": True}],
            allowlisted_tools=[
                {"source": str(repository), "target": "/workspace", "read_only": True},
                {"source": str(repository), "target": str(repository), "read_only": True},
                *{
                    evidence["path"]: {"source": evidence["path"], "target": evidence["path"], "read_only": True}
                    for record in data["build_records"]
                    for evidence in record.get("dependency_objects", {}).values()
                }.values(),
                *[
                    {"source": manifest["toolchain"]["runtime_root"], "target": manifest["toolchain"]["runtime_root"], "read_only": True}
                    for manifest in data["install_manifests"]
                ],
            ],
            writable_mounts=list({
                mount["target"]: mount
                for mount in [
                    {"source": str(root), "target": str(root), "read_only": False},
                    *[
                        {"source": str(manifest["root"]), "target": str(manifest["root"]), "read_only": False}
                        for manifest in data["install_manifests"]
                    ],
                    *[
                        {"source": str(environment["package_staging_root"]), "target": str(environment["package_staging_root"]), "read_only": False}
                        for environment in acceptance["backend_environments"].values()
                    ],
                ]
            }.values()),
            evidence_root=root,
            execution_id="driver",
            acceptance_run_id=acceptance["id"],
            image_manifest_digest=driver_image["image_manifest_digest"],
            image_config_digest=driver_image["image_config_digest"],
            image_archive=Path(driver_image["oci_archive_path"]),
            container_environment=driver_environment,
            working_dir="/workspace",
            user=f"{os.getuid()}:{os.getgid()}",
            rocm_devices=True,
            environment=driver_environment,
            source_commit=data["evaluation_commit"],
            source_tree_digest=data["baseline_catalog"]["source_tree_digest"],
        )
        acceptance["driver_execution"] = confinement["driver"]["execution"]
        acceptance["driver_confinement"] = confinement
        if confinement["driver"]["exit_code"] != 0:
            output = confinement["driver"]["in_container_output"]
            stderr = Path(output["stderr_path"]).read_text(errors="replace")
            stdout = Path(output["stdout_path"]).read_text(errors="replace")
            raise RuntimeError(f"acceptance driver exited {confinement['driver']['exit_code']}: {stderr}\n{stdout}")
    else:
        acceptance["driver_execution"] = execute(
            ["bash", "build/build.sh", *acceptance["driver_options"]],
            cwd=cwd,
            evidence_root=root,
            execution_id="driver",
            acceptance_run_id=acceptance["id"],
            environment=driver_environment,
        )
    for reference in data["baseline_runs"]:
        reference["evidence_root"] = str(root)
        reference["junit_path"] = f"{reference['run_id']}.xml"
        path = root / reference["junit_path"]
        content = (
            f'<testsuite name="{reference["run_id"]}" component="{reference["run_id"]}" '
            f'backend="{reference["backend"]}" tests="{reference["expected"]}" '
            f'failures="{reference["failed"]}" errors="0" skipped="{reference["unverified"]}">'
            f'<testcase classname="probe" id="{reference["run_id"]}" name="{reference["run_id"]}"/>'
            f'</testsuite>\n'
        )
        reference["junit_digest"] = _write_evidence(path, content)
        stdout_path = root / (hashlib.sha256(f"baseline-{reference['run_id']}".encode()).hexdigest()[:24] + ".stdout")

        def produce_reference(_process):
            reference["output_digest"] = "sha256:" + hashlib.sha256(stdout_path.read_bytes()).hexdigest()
            for component in _iter_leaves(data["components"]):
                for behavior in component["behaviors"]:
                    for oracle in behavior.get("oracles", []):
                        if oracle["reference_run_id"] != reference["run_id"]:
                            continue
                        sample = data["numerical_samples"].get(oracle["measured"]["raw_digest"])
                        if sample is not None:
                            _write_raw_result_binding(
                                reference, behavior["id"], behavior["numerical_profile"], sample, "reference",
                                f"baseline-{reference['run_id']}", reference["output_digest"], force=True,
                            )

        def complete_reference(process):
            produce_reference(process)
            _bind_performance_execution(data, reference)

        reference["execution"] = execute(
            shlex.split(reference["command"]),
            cwd=cwd,
            evidence_root=root,
            execution_id=f"baseline-{reference['run_id']}",
            acceptance_run_id="baseline-registry",
            environment=environment,
            on_complete=complete_reference,
        )
        reference["output_digest"] = "sha256:" + hashlib.sha256(stdout_path.read_bytes()).hexdigest()
    stress_runs = [
        run
        for component in _iter_leaves(data["components"])
        for run in component["validation_runs"]
        if run["kind"] == "stress"
    ]
    if stress_runs:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(stress_runs)) as executor:
            futures = [executor.submit(_shared_stress_execution, data, run) for run in stress_runs]
            for future in futures:
                future.result()
    for component in _iter_leaves(data["components"]):
        for run in component["validation_runs"]:
            run["evidence_root"] = str(root)
            container = next((item for item in data["container_records"] if item["validation_run_id"] == run["run_id"]), None)
            run_manifest = next(item for item in data["install_manifests"] if item["id"] == run["install_manifest_id"])
            run_cwd = Path(run_manifest["root"]) if run["command"] == SOURCE4_COMMAND and Path(run_manifest["root"]).is_dir() else cwd
            run_environment = dict(environment)
            if run["command"] == SOURCE4_COMMAND and Path(run_manifest["root"]).is_dir():
                run_environment["PATH"] = f"{run_manifest['root']}/usr/local/bin:/usr/bin:/bin"
            if run["kind"] == "stress":
                pass
            elif container and container.get("build_execution"):
                if run.get("oci_runtime", {}).get("image_config_digest") != container["config_digest"]:
                    runtime = run_container(
                        image=container["image_reference"],
                        evidence_root=root,
                        execution_id=f"run-{run['run_id']}",
                        acceptance_run_id=acceptance["id"],
                        parent_execution_id="driver",
                        container_environment={"GPU_VENDOR": "amd", "DEEPSTREAM_PACKAGE_DIGEST": container["package_digest"]},
                        working_dir="/",
                        rocm_devices=True,
                        image_manifest_digest=container["image_digest"],
                        image_config_digest=container["config_digest"],
                        environment=environment,
                        source_commit=data["evaluation_commit"],
                        source_tree_digest=data["baseline_catalog"]["source_tree_digest"],
                        on_complete=(lambda _process: _refresh_source4_stage_evidence(data, target_run=run, force=True)) if run["command"] == SOURCE4_COMMAND else None,
                    )
                    run["execution"] = runtime["execution"]
                    run["oci_runtime"] = runtime
            else:
                run.pop("oci_runtime", None)

                def complete_run(_process):
                    if run.get("performance"):
                        _bind_performance_execution(data, run)
                    if run["command"] == SOURCE4_COMMAND:
                        _refresh_source4_stage_evidence(data, target_run=run, force=True)

                run["execution"] = execute(
                    shlex.split(run["command"]),
                    cwd=run_cwd,
                    evidence_root=root,
                    execution_id=f"run-{run['run_id']}",
                    acceptance_run_id=acceptance["id"],
                    parent_execution_id="driver",
                    environment=run_environment,
                    on_complete=complete_run,
                )
            for test in run["test_results"]:
                test["junit_path"] = f"{run['run_id']}/{test['test_id']}.xml"
                path = root / test["junit_path"]
                failures = test["failed"] if test["outcome"] == "failed" else 0
                result = "<failure/>" if test["outcome"] == "failed" else "<skipped/>" if test["outcome"] == "unverified" else ""
                content = (
                    f'<testsuite name="{test["test_id"]}" component="{component["id"]}" '
                    f'backend="{run["backend"]}" tests="{test["expected"]}" '
                    f'failures="{failures}" errors="0" skipped="{test["unverified"]}">'
                    f'<testcase classname="{component["id"]}" id="{test["test_id"]}" name="{test["test_id"]}">{result}</testcase>'
                    f'</testsuite>\n'
                )
                test["junit_digest"] = _write_evidence(path, content)
                suffix = " --reject" if test["evidence_role"] == "negative" else " --fail" if test["outcome"] == "failed" else ""
                test["command"] = f"run {test['test_id']}{suffix}"
                stdout_path = root / (hashlib.sha256(f"test-{run['run_id']}-{test['test_id']}".encode()).hexdigest()[:24] + ".stdout")

                def produce_test(_process):
                    result_digest = "sha256:" + hashlib.sha256(stdout_path.read_bytes()).hexdigest()
                    run["result_digests"][test["test_id"]] = result_digest
                    for behavior in component["behaviors"]:
                        for oracle in behavior.get("oracles", []):
                            measured = oracle["measured"]
                            if measured["validation_run_id"] != run["run_id"] or measured["test_id"] != test["test_id"]:
                                continue
                            sample = data["numerical_samples"].get(measured["raw_digest"])
                            if sample is not None:
                                _write_raw_result_binding(
                                    run, behavior["id"], behavior["numerical_profile"], sample, "amd",
                                    f"test-{run['run_id']}-{test['test_id']}", result_digest, force=True,
                                )

                test["execution"] = execute(
                    shlex.split(test["command"]),
                    cwd=cwd,
                    evidence_root=root,
                    execution_id=f"test-{run['run_id']}-{test['test_id']}",
                    acceptance_run_id=acceptance["id"],
                    parent_execution_id=run["execution"]["execution_id"],
                    environment=environment,
                    on_complete=produce_test,
                )
                run["result_digests"][test["test_id"]] = "sha256:" + hashlib.sha256(stdout_path.read_bytes()).hexdigest()
                endpoints = test.get("endpoint_platform_ids")
                if endpoints:
                    remote_execution = execute(
                        shlex.split(test["command"]),
                        cwd=cwd,
                        evidence_root=root,
                        execution_id=f"test-{run['run_id']}-{test['test_id']}-remote",
                        acceptance_run_id=acceptance["id"],
                        parent_execution_id=run["execution"]["execution_id"],
                        environment=environment,
                    )
                    test["endpoint_executions"] = {
                        endpoints[0]: test["execution"],
                        endpoints[1]: remote_execution,
                    }
    production_methods = {}
    if production_manifest is not None:
        production_document = json.loads(Path(acceptance["production_manifest_path"]).with_name("rocm-production.json").read_text())
        production_methods = {method["id"]: method for method in production_document["methods"]}
    for index, record in enumerate([*data["build_records"], *data["package_records"]]):
        method_ids = record.get("production_method_ids", [])
        if method_ids:
            method = production_methods[method_ids[-1]]
            record["execution"] = method["execution"]
            record["command"] = json.loads(Path(method["execution"]["terminal_path"]).read_text())["command"]
        else:
            record["execution"] = execute(
                shlex.split(record["command"]),
                cwd=cwd,
                evidence_root=root,
                execution_id=f"command-{index}-{record['backend']}",
                acceptance_run_id=acceptance["id"],
                parent_execution_id="driver",
                environment=environment,
            )


def _refresh_configurations(data):
    runs = [run for component in _iter_leaves(data["components"]) for run in component["validation_runs"]]
    source4_mode = any(run["command"] == SOURCE4_COMMAND for run in runs)
    mappings = data["baseline_catalog"]["configuration_mappings"]
    for record in [*data["baseline_runs"], *runs]:
        root_path = SOURCE4_CONFIG_PATH if source4_mode else "fixture.ini"
        if record.get("configuration_files") and record.get("configuration_digest") != DIGEST and record.get("configuration_path") == root_path:
            continue
        content = source4_config(record["backend"]) if source4_mode else (
            "[application]\nenable-perf-measurement=true\n"
            "[primary-gie]\nmodel-file=resnet.onnx\n"
        ).encode()
        evidence = Path(record["evidence_root"]) / f"{record['run_id']}-config.ini"
        evidence.parent.mkdir(parents=True, exist_ok=True)
        evidence.write_bytes(content)
        raw_digest = "sha256:" + hashlib.sha256(content).hexdigest()
        configuration_files = {root_path: {"path": str(evidence), "digest": raw_digest}}
        canonical_files = {root_path: content}
        if source4_mode:
            for name in ("config_infer_primary.txt", "config_infer_secondary_vehicletypes.txt", "config_infer_secondary_vehiclemake.txt"):
                include_content = source4_include_config(name, record["backend"])
                include_path = evidence.parent / record["run_id"] / name
                include_path.parent.mkdir(parents=True, exist_ok=True)
                include_path.write_bytes(include_content)
                include_digest = "sha256:" + hashlib.sha256(include_content).hexdigest()
                configuration_files[source4_include_path(name)] = {"path": str(include_path), "digest": include_digest}
                canonical_files[source4_include_path(name)] = include_content
        result = canonicalize_configuration(root_path, canonical_files, record["backend"], mappings)
        record.update(
            configuration_path=root_path,
            configuration_files=configuration_files,
            configuration_bytes_digest=raw_digest,
            configuration_digest=result["digest"],
            configuration_canonicalizer_digest=canonicalizer_digest(),
            configuration_mappings_digest=_digest(mappings),
            configuration_include_roots={},
        )
        for test in record.get("test_results", []):
            if test["evidence_role"] == "negative":
                test["rejection"]["configuration_digest"] = result["digest"]
                test["rejection"]["diagnostic"] = f"{test['test_id']} --reject"
        backend_evidence = {}
        for binding in result["execution_bindings"]:
            value = binding["value"]
            configured_path = value.removeprefix("file://")
            if configured_path.startswith("/"):
                resolved_path = posixpath.normpath(configured_path).lstrip("/")
            else:
                resolved_path = posixpath.normpath(posixpath.join(posixpath.dirname(binding["source"]), configured_path))
            if resolved_path in {"", ".", ".."} or resolved_path.startswith("../"):
                raise ValueError(f"execution input escapes the fixture root: {value}")
            cache_path = evidence.parent / record["run_id"] / "inputs" / resolved_path
            if value.startswith("file://"):
                cache_bytes = f"{value} stream bytes\n".encode()
            else:
                cache_bytes = f"{record['backend']} serialized program\n".encode()
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_bytes(cache_bytes)
            cache_digest = "sha256:" + hashlib.sha256(cache_bytes).hexdigest()
            backend_evidence[binding["backend_input_key"]] = {
                "path": str(cache_path), "resolved_path": resolved_path, "digest": cache_digest, "configuration_value": value,
            }
            record["backend_input_digests"][binding["backend_input_key"]] = cache_digest
            if binding["backend_sidecar_key"]:
                sidecar_value = f"{value}.sidecar"
                sidecar_path = cache_path.with_name(cache_path.name + ".sidecar")
                sidecar_bytes = json.dumps({"format": "migraphx-cache-v1", "program_digest": cache_digest}, sort_keys=True).encode()
                sidecar_path.write_bytes(sidecar_bytes)
                sidecar_digest = "sha256:" + hashlib.sha256(sidecar_bytes).hexdigest()
                backend_evidence[binding["backend_sidecar_key"]] = {
                    "path": str(sidecar_path), "resolved_path": resolved_path + ".sidecar", "digest": sidecar_digest, "configuration_value": sidecar_value,
                }
                record["backend_input_digests"][binding["backend_sidecar_key"]] = sidecar_digest
        record["backend_input_evidence"] = backend_evidence
    if source4_mode:
        pair = canonicalize_pair(
            SOURCE4_CONFIG_PATH,
            source4_configuration_files("amd"),
            SOURCE4_CONFIG_PATH,
            source4_configuration_files("nvidia"),
            mappings,
        )
        canonical = data["baseline_catalog"]["canonical_acceptance"]
        canonical["semantic_configuration_digest"] = pair["digest"]
        canonical["configuration_bytes_digest"] = "sha256:" + hashlib.sha256(source4_config("nvidia")).hexdigest()
        canonical["amd_configuration_bytes_digest"] = "sha256:" + hashlib.sha256(source4_config("amd")).hexdigest()


def _record_empty_root(data, backend, field, path):
    path = Path(path)
    acceptance = data["acceptance_run"]
    observations = acceptance.setdefault("empty_root_observations", [])
    observations[:] = [item for item in observations if (item["backend"], item["field"]) != (backend, field)]
    observations.append({
        "backend": backend,
        "field": field,
        "path": str(path),
        "before_entries": snapshot_tree(path)["entries"] if path.is_dir() else [],
    })


def _refresh_dependency_roots(data):
    acceptance = data["acceptance_run"]
    observed_roots = {(item["backend"], item["field"]) for item in acceptance.get("empty_root_observations", [])}
    for backend, environment in acceptance["backend_environments"].items():
        for field in ("ds_root", "package_staging_root"):
            if (backend, field) not in observed_roots:
                _record_empty_root(data, backend, field, environment[field])
    if "dependency_transition_before" not in acceptance:
        root = _evidence_root(data) / "deps-amd"
        acceptance["dependency_transition_before"] = snapshot_tree(root)["entries"] if root.is_dir() else []
    for backend, environment in data["acceptance_run"]["backend_environments"].items():
        root = _evidence_root(data) / f"deps-{backend}"
        root.mkdir(parents=True, exist_ok=True)
        (root / "sysroot.img").write_bytes(f"sealed {backend} sysroot\n".encode())
        environment["deps_root"] = str(root)
        for build in data["build_records"]:
            if build["backend"] == backend:
                build["sysroot"] = str(root)
    data["acceptance_run"]["deps_root"] = data["acceptance_run"]["backend_environments"]["amd"]["deps_root"]
    data["acceptance_run"]["runtime_plugin_closure"] = ["probe"]
    data["acceptance_run"]["runtime_python_closure"] = ["py"]


def _refresh_runtime_inventory(data):
    root = _evidence_root(data)
    resolutions = {}
    for prefix in ("", "vendor/probe/"):
        resolutions[f"factory-computed:{prefix}src/computed.c:type_name"] = ["v4l2h264enc"]
        resolutions[f"dynamic-expression:{prefix}src/dynamic_config.c:self->protoLib"] = ["libprobe.so"]
    document = json.dumps({"resolutions": resolutions}, sort_keys=True, separators=(",", ":")) + "\n"
    scanner = root / "commands" / "runtime-inventory"
    scanner.write_text(f"#!/bin/sh\nprintf '%s\\n' '{document}'\n")
    scanner.chmod(0o755)
    acceptance = data["acceptance_run"]
    acceptance["runtime_inventory_command"] = str(scanner)
    acceptance["runtime_inventory_resolutions"] = resolutions
    acceptance["runtime_inventory_execution"] = execute(
        [str(scanner)],
        cwd=root,
        evidence_root=root,
        execution_id="runtime-inventory",
        acceptance_run_id=acceptance["id"],
        parent_execution_id="driver",
        environment={"PATH": f"{root / 'commands'}:/usr/bin:/bin"},
    )
    stdout_path = root / (hashlib.sha256(acceptance["runtime_inventory_execution"]["execution_id"].encode()).hexdigest()[:24] + ".stdout")
    acceptance["runtime_inventory_path"] = str(stdout_path)
    acceptance["runtime_inventory_digest"] = "sha256:" + hashlib.sha256(stdout_path.read_bytes()).hexdigest()


def _refresh_replacement_evidence(data):
    root = _evidence_root(data)
    acceptance = data["acceptance_run"]
    acceptance["wheelhouse_parser"] = {
        "name": "packaging",
        "version": packaging.__version__,
        "digest": "sha256:" + hashlib.sha256(Path(packaging.requirements.__file__).read_bytes()).hexdigest(),
    }
    for evidence in acceptance.get("wheelhouse", {}).values():
        evidence["digest"] = "sha256:" + hashlib.sha256(Path(evidence["path"]).read_bytes()).hexdigest()
    for record in data["build_records"]:
        for replacement in record["dependency_replacements"]:
            if replacement["disposition"] == "debian":
                evidence = replacement["package_evidence"]
                path = Path(evidence["path"])
                path.parent.mkdir(parents=True, exist_ok=True)
                control_fields = [
                    f"Package: {evidence['package']}",
                    f"Version: {evidence['version']}",
                    f"Architecture: {evidence['architecture']}",
                    "Maintainer: Parity Test <parity@example.invalid>",
                    "Description: Physical dependency fixture",
                ]
                if evidence["dependencies"]:
                    control_fields.append(f"Depends: {', '.join(evidence['dependencies'])}")
                _write_debian_archive(
                    path,
                    "\n".join(control_fields) + "\n",
                    {},
                    {"usr/lib/libfoo.so": _elf_fixture(record["backend"], "libfoo.so")},
                )
                evidence["digest"] = replacement["digest"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
            elif replacement["disposition"] == "build-only":
                evidence = replacement["tool_evidence"]
                path = Path(evidence["path"])
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(f"#!/bin/sh\nprintf '%s\\n' '{evidence['version_output']}'\n")
                path.chmod(0o755)
                evidence["digest"] = replacement["digest"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
                if "execution" not in evidence:
                    evidence["execution"] = execute(
                        [str(path), "--version"],
                        cwd=root,
                        evidence_root=root,
                        execution_id=f"build-tool-{record['backend']}-{hashlib.sha256(str(path).encode()).hexdigest()[:16]}",
                        acceptance_run_id=data["acceptance_run"]["id"],
                        parent_execution_id="driver",
                        environment={"PATH": f"{root / 'commands'}:/usr/bin:/bin"},
                    )
                    stdout_path = root / (hashlib.sha256(evidence["execution"]["execution_id"].encode()).hexdigest()[:24] + ".stdout")
                    evidence["output_digest"] = "sha256:" + hashlib.sha256(stdout_path.read_bytes()).hexdigest()


def _refresh_runtime_checks(data):
    acceptance = data["acceptance_run"]
    manifest = next(item for item in data["install_manifests"] if item["backend"] == "amd")
    root = _evidence_root(data)
    plugin_checks = {}
    python_checks = {}
    plugin_index = 0
    for artifact in manifest["artifacts"]:
        native_targets = []
        if artifact["file_type"] == "elf" and artifact["path"].endswith(".so"):
            native_targets.append((artifact["path"], Path(manifest["root"]) / artifact["path"]))
        elif artifact["file_type"] == "wheel":
            wheel_path = Path(manifest["root"]) / artifact["path"]
            with zipfile.ZipFile(wheel_path) as wheel:
                for member in artifact.get("native_members", []):
                    member_path = f"{artifact['path']}:{member['path']}"
                    destination = root / "runtime-native" / f"{plugin_index}-libext.so"
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(wheel.read(member["path"]))
                    native_targets.append((member_path, destination))
                    plugin_index += 1
        for member_path, library_path in native_targets:
            execution_id = f"runtime-plugin-{plugin_index}"
            code = f"import ctypes,json; ctypes.CDLL({str(library_path)!r}); print(json.dumps({{'loaded': {str(library_path)!r}}}))"
            execution = execute(
                ["/usr/bin/python3", "-c", code],
                cwd=root,
                evidence_root=root,
                execution_id=execution_id,
                acceptance_run_id=acceptance["id"],
                parent_execution_id="driver",
                environment={"PATH": "/usr/bin:/bin"},
            )
            stdout_path = root / (hashlib.sha256(execution_id.encode()).hexdigest()[:24] + ".stdout")
            plugin_checks[member_path] = {
                "execution": execution,
                "target": str(library_path),
                "output_digest": "sha256:" + hashlib.sha256(stdout_path.read_bytes()).hexdigest(),
            }
            plugin_index += 1
        if artifact["file_type"] == "wheel":
            distribution = re.sub(r"[-_.]+", "_", artifact["wheel_name"])
            module_root = root / "runtime-python"
            module_path = module_root / distribution / "__init__.py"
            module_path.parent.mkdir(parents=True, exist_ok=True)
            module_path.write_bytes(b"")
            execution_id = f"runtime-python-{distribution}"
            code = f"import json,{distribution}; print(json.dumps({{'module': {distribution!r}}}))"
            execution = execute(
                ["/usr/bin/python3", "-c", code],
                cwd=root,
                evidence_root=root,
                execution_id=execution_id,
                acceptance_run_id=acceptance["id"],
                parent_execution_id="driver",
                environment={"PATH": "/usr/bin:/bin", "PYTHONPATH": str(module_root)},
            )
            stdout_path = root / (hashlib.sha256(execution_id.encode()).hexdigest()[:24] + ".stdout")
            python_checks[distribution] = {
                "execution": execution,
                "output_digest": "sha256:" + hashlib.sha256(stdout_path.read_bytes()).hexdigest(),
            }
    acceptance["runtime_plugin_checks"] = plugin_checks
    acceptance["runtime_python_checks"] = python_checks
    acceptance["runtime_plugin_closure"] = list(plugin_checks)
    acceptance["runtime_python_closure"] = list(python_checks)


def _refresh_confinement(data):
    root = _evidence_root(data)
    acceptance = data["acceptance_run"]
    _refresh_runtime_checks(data)
    _refresh_replacement_evidence(data)
    environment = {"PATH": f"{root / 'commands'}:/usr/bin:/bin"}

    def write_manifest(name, value):
        path = root / f"{name}.json"
        path.write_bytes(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())
        return str(path), "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()

    cache_entries = [
        {"url": url, "path": asset["path"], "digest": asset["digest"], "kind": asset.get("kind", "archive")}
        for url, asset in acceptance.get("offline_assets", {}).items()
    ]
    mirrored_repositories = set()
    for lock in acceptance.get("dependency_locks", {}).values():
        if lock["repository"] in mirrored_repositories:
            continue
        mirrored_repositories.add(lock["repository"])
        cache_entries.append({
            "url": lock["repository"],
            "path": lock["mirror_path"],
            "digest": lock["mirror_digest"],
            "kind": "bare-git",
            "revision": lock["revision"],
            "tree_id": lock["tree_id"],
            "checkout_digest": lock["checkout_digest"],
        })
    for evidence in acceptance.get("wheelhouse", {}).values():
        cache_entries.append({"url": evidence["uri"], "path": evidence["path"], "digest": evidence["digest"], "kind": "wheel"})
    for record in data["build_records"]:
        for replacement in record["dependency_replacements"]:
            if replacement["disposition"] not in {"debian", "build-only"}:
                continue
            evidence = replacement["package_evidence" if replacement["disposition"] == "debian" else "tool_evidence"]
            cache_entries.append({
                "url": evidence["uri"],
                "path": evidence["path"],
                "digest": evidence["digest"],
                "kind": "debian" if replacement["disposition"] == "debian" else "build-tool",
            })
    acceptance["offline_cache_path"], acceptance["offline_cache_digest"] = write_manifest("offline-cache", {"entries": cache_entries})
    dynamic_paths = []
    for index, record in enumerate(data["build_records"]):
        dynamic = [dependency for dependency in record["elf_dependencies"] if dependency["relationship"] == "dynamic"]
        if dynamic:
            scanner = root / "commands" / f"dynamic-scan-{record['backend']}-{index}"
            payload = json.dumps({"edges": dynamic}, sort_keys=True, separators=(",", ":")) + "\n"
            scanner.write_text(f"#!/bin/sh\nprintf '%s\\n' '{payload}'\n")
            scanner.chmod(0o755)
            dynamic_paths.append(str(scanner))
    shim_managers = ("apt", "pip", "sudo", "git", "wget", "curl", "docker")
    for manager in shim_managers:
        path = root / "commands" / f"deny-{manager}"
        path.write_text("#!/bin/sh\nexit 1\n")
        path.chmod(0o755)
    executable_paths = {
        "/usr/bin/bash", "/bin/sh", "/usr/bin/cc", "/usr/bin/docker", "/usr/bin/python3", "/bin/cp", "/usr/bin/strip", "/bin/chmod", "/usr/bin/as", "/usr/bin/ld", "/usr/bin/gpg", acceptance["inventory_frontend"]["path"],
        *(str(Path(manifest["root"]) / SOURCE4_APP_PATH) for manifest in data["install_manifests"] if (Path(manifest["root"]) / SOURCE4_APP_PATH).is_file()),
        *(manifest["toolchain"]["compiler_path"] for manifest in data["install_manifests"]),
        *(str(root / "commands" / name) for name in ("run", "make", "deepstream-app", "runtime-inventory")),
        *(str(root / "commands" / f"deny-{manager}") for manager in shim_managers),
        *dynamic_paths,
        *(
            replacement["tool_evidence"]["path"]
            for record in data["build_records"]
            for replacement in record["dependency_replacements"]
            if replacement["disposition"] == "build-only"
        ),
    }
    allowlist = [
        {"path": path, "digest": "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()}
        for path in sorted(executable_paths)
    ]
    acceptance["host_allowlist_path"], acceptance["host_allowlist_digest"] = write_manifest("host-allowlist", {"executables": allowlist})
    immutable = {}

    def add_immutable(path_value, digest, kind):
        if not path_value:
            return
        path = Path(path_value)
        for candidate in {str(path), str(path.resolve())}:
            immutable[candidate] = {"path": candidate, "digest": digest, "kind": kind, "reviewer": "test"}

    for entry in allowlist:
        add_immutable(entry["path"], entry["digest"], "host-tool")
    add_immutable(execute.__code__.co_filename, "sha256:" + hashlib.sha256(Path(execute.__code__.co_filename).read_bytes()).hexdigest(), "source-runner")
    add_immutable(packaging.requirements.__file__, acceptance["wheelhouse_parser"]["digest"], "parser-module")
    runtime_identities = [*(record["build_execution"]["runtime_identity"] for record in data["container_records"] if record.get("build_execution"))]
    if "driver_image" in acceptance:
        runtime_identities.append(acceptance["driver_image"]["runtime_identity"])
    for identity in runtime_identities:
        for path_key, digest_key in (("runtime_path", "runtime_digest"), ("docker_cli_path", "docker_cli_digest"), ("buildx_path", "buildx_digest"), ("container_runtime_path", "container_runtime_digest")):
            add_immutable(identity.get(path_key), identity.get(digest_key), "system-runtime")
    acceptance["immutable_inputs"] = sorted(immutable.values(), key=lambda item: item["path"])
    shims = []
    for manager in shim_managers:
        path = root / "commands" / f"deny-{manager}"
        execution = execute(
            [str(path)],
            cwd=root,
            evidence_root=root,
            execution_id=f"shim-{manager}",
            acceptance_run_id=acceptance["id"],
            parent_execution_id="driver",
            environment=environment,
        )
        shims.append({"manager": manager, "path": str(path), "digest": "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest(), "execution": execution})
    acceptance["failure_shims_path"], acceptance["failure_shims_digest"] = write_manifest("failure-shims", {"shims": shims})
    confinement = acceptance.get("driver_confinement")
    network_observations = {"attempts": [{"operation": "connect", "denied": True}], "network_disabled": True}
    package_observations = {"managers": [shim["manager"] for shim in shims], "all_denied": True}
    if confinement:
        network_observations = {
            "attempts": [
                {"operation": bound["event"]["operation"], "denied": bound["event"]["result"] == "denied", "source_path": bound["source_path"], "source_digest": bound["source_digest"]}
                for bound in confinement["network_events"]
            ],
            "network_disabled": confinement["network_denied"],
        }
        package_observations = {
            "managers": [result["manager"] for result in confinement["package_manager_probes"]],
            "all_denied": confinement["package_managers_denied"],
            "runs": confinement["package_manager_probes"],
        }
    probe_observations = {
        "empty_root_proof": {"roots": acceptance["empty_root_observations"]},
        "network_probe": network_observations,
        "package_manager_probe": package_observations,
        "runtime_probe": {
            "deps_root_visible": False,
            "environment_contains_deps_root": False,
            "elf": [record["elf_dependencies"] for record in data["build_records"] if record["backend"] == "amd"],
            "plugin": acceptance["runtime_plugin_closure"],
            "python": acceptance["runtime_python_closure"],
        },
        "dependency_transition": {
            "before_entries": acceptance["dependency_transition_before"],
            "sealed": True,
            "sealed_entries": snapshot_tree(Path(acceptance["deps_root"]))["entries"],
        },
    }
    container = next((item for item in data["container_records"] if item.get("build_execution")), None)
    if container:
        runtime_observation = {
            "deps_root_visible": False,
            "environment_contains_deps_root": False,
            "elf": [record["elf_dependencies"] for record in data["build_records"] if record["backend"] == "amd"],
            "plugin": acceptance["runtime_plugin_closure"],
            "python": acceptance["runtime_python_closure"],
        }
        source = (
            "import json,os\n"
            f"observation={runtime_observation!r}\n"
            f"observation['deps_root_visible']=os.path.exists({acceptance['deps_root']!r})\n"
            "observation['environment_contains_deps_root']='DEPS_ROOT' in os.environ\n"
            "print(json.dumps(observation,sort_keys=True,separators=(',',':')))\n"
        )
        runtime_run = run_container(
            image=container["image_reference"],
            evidence_root=root,
            execution_id="runtime-probe",
            acceptance_run_id=acceptance["id"],
            parent_execution_id="driver",
            command=["/usr/bin/python3", "-c", source],
            entrypoint="",
            container_environment={"GPU_VENDOR": "amd"},
            working_dir="/",
            mounts=[
                {"source": str(_prepare_host_tools(data) / source), "target": target, "read_only": True}
                for source, target in (
                    ("bin", "/bin"),
                    ("usr/bin", "/usr/bin"),
                    ("lib", "/lib"),
                    ("lib64", "/lib64"),
                    ("usr/lib/python3.12", "/usr/lib/python3.12"),
                    ("usr/lib/x86_64-linux-gnu", "/usr/lib/x86_64-linux-gnu"),
                )
            ],
            rocm_devices=True,
            image_manifest_digest=container["image_digest"],
            image_config_digest=container["config_digest"],
            environment=environment,
            source_commit=data["evaluation_commit"],
            source_tree_digest=data["baseline_catalog"]["source_tree_digest"],
        )
        probe_observations["runtime_probe"] = json.loads(Path(runtime_run["in_container_output"]["stdout_path"]).read_text())
        acceptance["runtime_probe_result"] = runtime_run
    for prefix, observations in probe_observations.items():
        if prefix == "runtime_probe" and container:
            executions = [{"execution": runtime_run["execution"], "command": runtime_run["container_command"]}]
            observation_mode = "canonical"
        elif prefix == "network_probe" and confinement:
            executions = [{"execution": confinement["network_probe"]["execution"], "command": confinement["network_probe"]["container_command"]}]
            observation_mode = "events"
        elif prefix == "package_manager_probe" and confinement:
            executions = [{"execution": result["run"]["execution"], "command": result["run"]["container_command"]} for result in confinement["package_manager_probes"]]
            observation_mode = "events"
        else:
            payload = json.dumps(observations, sort_keys=True, separators=(",", ":")) + "\n"
            scanner = root / "commands" / f"probe-{prefix}"
            scanner.write_text(f"#!/bin/sh\nprintf '%s' '{payload}'\n")
            scanner.chmod(0o755)
            execution = execute(
                [str(scanner)],
                cwd=root,
                evidence_root=root,
                execution_id=f"probe-{prefix}",
                acceptance_run_id=acceptance["id"],
                parent_execution_id="driver",
                environment=environment,
            )
            executions = [{"execution": execution, "command": str(scanner)}]
            observation_mode = "canonical"
        document = {
            "acceptance_run_id": acceptance["id"],
            "probe_id": prefix,
            "executions": executions,
            "observation_mode": observation_mode,
            "observations": observations,
        }
        acceptance[f"{prefix}_path"], acceptance[f"{prefix}_digest"] = write_manifest(prefix, document)
    probe_paths = [entry for entry in allowlist if "/commands/probe-" in entry["path"]]
    existing_paths = {entry["path"] for entry in probe_paths}
    for prefix in probe_observations:
        path = root / "commands" / f"probe-{prefix}"
        if path.is_file() and str(path) not in existing_paths:
            allowlist.append({"path": str(path), "digest": "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()})
    acceptance["host_allowlist_path"], acceptance["host_allowlist_digest"] = write_manifest("host-allowlist", {"executables": allowlist})


def _refresh_asset_documents(data):
    documents = {}

    def write_document(label, document):
        path = _evidence_root(data) / f"{label}.json"
        path.write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
        digest = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
        documents[digest] = str(path)
        return digest

    def write_grant(label, document):
        root = _evidence_root(data) / "grant-signing"
        root.mkdir(exist_ok=True)
        home = root / "gnupg"
        home.mkdir(exist_ok=True)
        fingerprint_path = root / "fingerprint"
        if not fingerprint_path.exists():
            subprocess.run(
                ["gpg", "--batch", "--homedir", str(home), "--pinentry-mode", "loopback", "--passphrase", "", "--quick-generate-key", "DeepStream Parity Grant <parity@example.invalid>", "rsa2048", "sign", "never"],
                check=True,
                capture_output=True,
            )
            fingerprint = next(
                line.split(":")[9]
                for line in subprocess.run(["gpg", "--homedir", str(home), "--list-keys", "--with-colons"], check=True, capture_output=True, text=True).stdout.splitlines()
                if line.startswith("fpr:")
            )
            fingerprint_path.write_text(fingerprint)
        else:
            fingerprint = fingerprint_path.read_text()
        public_key = root / "grant-public.key"
        if not public_key.exists():
            subprocess.run(["gpg", "--homedir", str(home), "--batch", "--yes", "--export", "--output", str(public_key), fingerprint], check=True, capture_output=True)
        body = {
            **document,
            "instrument_id": label,
            "issuer": "DeepStream Parity Grant <parity@example.invalid>",
            "recipient": "DeepStream-amd contributors",
            "scope": {key: document[key] for key in ("asset_id", "uri", "revision", "asset_digest")},
            "permitted_uses": ["build", "inference", "test"] if document["amd_use"] else [],
            "redistribution_terms": "AMD build and redistribution permitted" if document["redistribution"] else "No redistribution",
            "conditions": ["Retain upstream copyright and license notices."],
        }
        body_path = root / f"{label}-body.json"
        body_path.write_bytes(json.dumps(body, sort_keys=True, separators=(",", ":")).encode())
        body_digest = _digest(body)
        signature_path = root / f"{label}.sig"
        subprocess.run(
            ["gpg", "--homedir", str(home), "--batch", "--yes", "--pinentry-mode", "loopback", "--passphrase", "", "--local-user", fingerprint, "--detach-sign", "--output", str(signature_path), str(body_path)],
            check=True,
            capture_output=True,
        )
        signature_digest = "sha256:" + hashlib.sha256(signature_path.read_bytes()).hexdigest()
        argv = ["gpg", "--batch", "--homedir", str(home), "--no-default-keyring", "--keyring", str(public_key), "--verify", str(signature_path), str(body_path)]
        execution = execute(
            argv,
            cwd=root,
            evidence_root=root,
            execution_id=f"grant-verify-{label}",
            acceptance_run_id=data["acceptance_run"]["id"],
            parent_execution_id="driver",
            environment={"PATH": "/usr/bin:/bin"},
        )
        data.setdefault("grant_bodies", {})[body_digest] = str(body_path)
        data.setdefault("grant_signatures", {})[signature_digest] = str(signature_path)
        data.setdefault("trusted_keys", {})[fingerprint] = str(public_key)
        data["baseline_catalog"].setdefault("trusted_grant_fingerprints", {})[fingerprint] = body["issuer"]
        return write_document(label, {
            **body,
            "authenticated_provenance": {
                "key_id": fingerprint,
                "body_digest": body_digest,
                "signature_digest": signature_digest,
                "verification_execution": execution,
            },
        })

    for component in _iter_leaves(data["components"]):
        for asset in component["assets"]:
            expected = {"asset_id": asset["id"], "uri": asset["uri"], "revision": asset["revision"], "asset_digest": asset["digest"]}
            asset["license_evidence"] = write_document(
                f"asset-{asset['id']}-license",
                {"schema_version": 1, "document_type": "license", **expected, "license": asset["license"], "license_text": f"{asset['license']} license text and conditions\n", "reviewers": ["test", "reviewer-b"]},
            )
            asset["amd_use"]["grant_evidence"] = write_grant(
                f"asset-{asset['id']}-amd-grant",
                {"schema_version": 1, "document_type": "grant", **expected, "amd_use": asset["amd_use"]["allowed"], "redistribution": asset["redistribution"]["allowed"], "reviewers": ["test", "reviewer-b"]},
            )
            asset["redistribution"]["grant_evidence"] = write_grant(
                f"asset-{asset['id']}-redistribution-grant",
                {"schema_version": 1, "document_type": "grant", **expected, "amd_use": asset["amd_use"]["allowed"], "redistribution": asset["redistribution"]["allowed"], "reviewers": ["test", "reviewer-b"]},
            )
    for package in data["package_records"]:
        for component in _iter_leaves(data["components"]):
            for asset in component["assets"]:
                if asset["id"] in package["external_asset_evidence"]:
                    package["external_asset_evidence"][asset["id"]].update(
                        location=asset["uri"],
                        digest=asset["digest"],
                        license_evidence=asset["license_evidence"],
                        grant_evidence=asset["amd_use"]["grant_evidence"],
                    )
    for url, asset in data["acceptance_run"].get("offline_assets", {}).items():
        allowed = url == "https://example.invalid/amd-samples.deb"
        expected = {"asset_id": url, "uri": url, "revision": "1", "asset_digest": asset["digest"]}
        asset["revision"] = "1"
        asset["license_evidence"] = write_document(
            f"offline-{len(documents)}-license",
            {"schema_version": 1, "document_type": "license", **expected, "license": "Apache-2.0" if allowed else "NVIDIA-Proprietary", "license_text": "Apache-2.0 license text and conditions\n" if allowed else "NVIDIA proprietary license text and conditions\n", "reviewers": ["test", "reviewer-b"]},
        )
        asset["amd_use_grant"] = write_grant(
            f"offline-{len(documents)}-amd-grant",
            {"schema_version": 1, "document_type": "grant", **expected, "amd_use": allowed, "redistribution": allowed, "reviewers": ["test", "reviewer-b"]},
        )
        asset["redistribution_grant"] = write_grant(
            f"offline-{len(documents)}-redistribution-grant",
            {"schema_version": 1, "document_type": "grant", **expected, "amd_use": allowed, "redistribution": allowed, "reviewers": ["test", "reviewer-b"]},
        )
    data["asset_documents"] = documents


def _prepare_host_tools(data):
    root = _evidence_root(data) / "host-tools"
    if root.is_dir():
        return root
    root.parent.chmod(0o755)
    for directory in ("bin", "usr/bin", "lib", "lib64", "usr/lib/python3.12", "usr/lib/x86_64-linux-gnu", "usr/lib/gcc"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    for directory in (root, root / "usr", *(root / name for name in ("bin", "usr/bin", "lib", "lib64", "usr/lib/python3.12", "usr/lib/x86_64-linux-gnu", "usr/lib/gcc"))):
        directory.chmod(0o755)
    for binary in ("/bin/bash", "/bin/sh", "/usr/bin/python3", "/usr/bin/make", "/bin/cp", "/usr/bin/strip", "/bin/chmod", "/usr/bin/cc", "/usr/bin/as", "/usr/bin/ld"):
        result = subprocess.run(["ldd", binary], check=True, capture_output=True, text=True).stdout
        sources = [binary, *re.findall(r"=>\s*(/[^\s]+)", result), *re.findall(r"^\s*(/[^\s]+)", result, re.MULTILINE)]
        for alias, target in re.findall(r"^\s*(\S+)\s*=>\s*(/[^\s]+)", result, re.MULTILINE):
            sources.append(str(Path(target).parent / alias))
        for source in dict.fromkeys(sources):
            resolved = Path(source).resolve()
            for logical in dict.fromkeys((source, str(resolved))):
                destination = root / Path(logical).relative_to("/")
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(resolved, destination)
    shutil.copytree("/usr/lib/python3.12", root / "usr/lib/python3.12", dirs_exist_ok=True)
    shutil.copytree("/usr/lib/gcc", root / "usr/lib/gcc", dirs_exist_ok=True)
    for directory in (root, *(path for path in root.rglob("*") if path.is_dir() and not path.is_symlink())):
        directory.chmod(0o755)
    return root


def _refresh_toolchains(data):
    for manifest in data["install_manifests"]:
        backend = manifest["backend"]
        root = _shared_fixture_root() / f"toolchain-{backend}"
        compiler = root / "bin" / ("clang" if backend == "amd" else "nvcc")
        header = root / "include" / ("hip/hip_runtime.h" if backend == "amd" else "cuda_runtime.h")
        library = root / "lib" / ("libamdhip64.so" if backend == "amd" else "libcudart.so")
        toolchain = manifest["toolchain"]
        version_execution = toolchain.get("version_execution")
        version_output_path = root / (hashlib.sha256(f"toolchain-version-{backend}".encode()).hexdigest()[:24] + ".stdout")
        reusable = (
            toolchain.get("runtime_root") == str(root)
            and toolchain.get("compiler_path") == str(compiler)
            and compiler.is_file()
            and compiler.read_bytes() == b"#!/bin/sh\nexec /usr/bin/cc \"$@\"\n"
            and header.is_file()
            and header.read_text() == f"#pragma once\n#define DEEPSTREAM_{backend.upper()}_TOOLCHAIN 1\n"
            and library.is_file()
            and library.read_bytes() == _elf_fixture(backend)
            and isinstance(version_execution, dict)
            and version_output_path.is_file()
            and Path(version_execution["invocation_path"]).is_file()
            and Path(version_execution["terminal_path"]).is_file()
            and toolchain.get("version_output") == version_output_path.read_text()
        )
        if reusable:
            for package in data["package_records"]:
                if package["backend"] == backend:
                    package["toolchain"] = copy.deepcopy(toolchain)
            environment = data["acceptance_run"]["backend_environments"][backend]
            environment["rocm_path" if backend == "amd" else "cuda_path"] = str(root)
            continue
        if root.exists():
            shutil.rmtree(root)
        for path in (compiler, header, library):
            path.parent.mkdir(parents=True, exist_ok=True)
        compiler.write_text("#!/bin/sh\nexec /usr/bin/cc \"$@\"\n")
        compiler.chmod(0o755)
        header.write_text(f"#pragma once\n#define DEEPSTREAM_{backend.upper()}_TOOLCHAIN 1\n")
        library.write_bytes(_elf_fixture(backend))
        version_execution = execute(
            [str(compiler), "--version"],
            cwd=root,
            evidence_root=root,
            execution_id=f"toolchain-version-{backend}",
            acceptance_run_id=data["acceptance_run"]["id"],
            parent_execution_id="driver",
            environment={"PATH": "/usr/bin:/bin"},
        )
        version_output_path = root / (hashlib.sha256(version_execution["execution_id"].encode()).hexdigest()[:24] + ".stdout")

        def identity(path):
            return {"path": str(path), "digest": "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()}

        toolchain = manifest["toolchain"]
        toolchain.update(
            runtime_root=str(root),
            compiler_path=str(compiler),
            compiler_digest=identity(compiler)["digest"],
            runtime_headers={header.name: identity(header)},
            runtime_libraries={library.name: identity(library)},
            version_execution=version_execution,
            version_output=version_output_path.read_text(),
        )
        for package in data["package_records"]:
            if package["backend"] == backend:
                package["toolchain"] = copy.deepcopy(toolchain)
        environment = data["acceptance_run"]["backend_environments"][backend]
        environment["rocm_path" if backend == "amd" else "cuda_path"] = str(root)


def _refresh_source4_stage_evidence(data, target_run=None, force=False, stdout_path=None):
    if not Path(data["acceptance_run"]["repository_root"]).is_dir():
        for component in _iter_leaves(data["components"]):
            for run in component["validation_runs"]:
                run.pop("stage_evidence", None)
        return
    for component in _iter_leaves(data["components"]):
        for run in component["validation_runs"]:
            if target_run is not None and run is not target_run:
                continue
            if run["command"] != SOURCE4_COMMAND and run["kind"] != "stress":
                continue
            execution_id = f"run-{run['run_id']}"
            invocation_path = run.get("execution", {}).get("invocation_path")
            if stdout_path is not None:
                pass
            elif invocation_path and Path(invocation_path).is_file():
                stdout_path = Path(json.loads(Path(invocation_path).read_text())["stdout_path"])
            else:
                stdout_path = Path(run["evidence_root"]) / (hashlib.sha256(execution_id.encode()).hexdigest()[:24] + ".stdout")
            try:
                stages = json.loads(stdout_path.read_text())
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid source4 stage output for {execution_id}: {stdout_path.read_text(errors='replace')[:200]!r}") from error
            document = {
                "run_id": run["run_id"],
                "execution_id": execution_id,
                "result_digest": "sha256:" + hashlib.sha256(stdout_path.read_bytes()).hexdigest(),
                "stages": stages,
            }
            path = Path(run["evidence_root"]) / f"{run['run_id']}-stages.json"
            content = json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
            if force or not path.exists() or path.read_bytes() != content:
                path.write_bytes(content)
            run["stage_evidence"] = {"path": str(path), "digest": "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()}


def refresh_acceptance(data):
    _prepare_host_tools(data)
    _refresh_toolchains(data)
    _refresh_dependency_roots(data)
    _refresh_execution_evidence(data)
    _refresh_configurations(data)
    _refresh_source4_stage_evidence(data)
    _refresh_stress_evidence(data)
    _refresh_asset_documents(data)
    frontend_path = shutil.which("clang") or "/usr/bin/clang"
    if frontend_path not in FRONTEND_DIGESTS:
        FRONTEND_DIGESTS[frontend_path] = "sha256:" + hashlib.sha256(Path(frontend_path).read_bytes()).hexdigest()
    data["acceptance_run"]["inventory_frontend"] = {
        "path": frontend_path,
        "digest": FRONTEND_DIGESTS[frontend_path],
        "arguments": [],
    }
    data["acceptance_run"].setdefault("dependency_locks", {})
    data["acceptance_run"].setdefault("resolved_urls", {})
    _refresh_runtime_inventory(data)
    _refresh_confinement(data)
    platforms = {platform["backend"]: platform for platform in data["evaluation_platforms"]}
    for platform in data["evaluation_platforms"]:
        platform.setdefault("host_id", platform["host"])
        platform["hardware_config_digest"] = _digest(
            {key: platform[key] for key in ("architecture", "gpu", "os", "driver", "host", "host_id")}
        )
        platform["device_config_digest"] = _digest(
            {key: platform[key] for key in ("architecture", "gpu", "os", "driver")}
        )
    manifests = {manifest["backend"]: manifest for manifest in data["install_manifests"]}
    for backend, manifest in manifests.items():
        platform = platforms[backend]
        manifest["device_config_digest"] = platform["device_config_digest"]
        manifest.pop("hardware_config_digest", None)
        manifest["toolchain_digest"] = _digest(manifest["toolchain"])
        platform["toolchain_digest"] = manifest["toolchain_digest"]
        data["acceptance_run"]["backend_environments"][backend]["toolchain_digest"] = manifest["toolchain_digest"]
        manifest["digest"] = _digest({key: value for key, value in manifest.items() if key != "digest"})
    for record in data["build_records"]:
        record["install_digest"] = manifests[record["backend"]]["digest"]
    for package in data["package_records"]:
        if not package["outputs"]:
            package["outputs"] = _package_outputs(package)
        for output in package["outputs"]:
            with_payload = output["package_id"] != f"{package['backend']}-split-docs"
            output["payload_entries"] = copy.deepcopy(package["payload_entries"]) if with_payload else []
            output["symlinks"] = copy.deepcopy(package["symlinks"]) if with_payload else []
            output["debian_dependencies"] = list(package["debian_dependencies"]) if output["archive_format"] == "deb" and with_payload else []
        manifest = next(item for item in data["install_manifests"] if item["id"] == package["install_manifest_id"])
        package["manifest_digest"] = manifest["digest"]
        _refresh_archive(data, package["backend"])
        package["package_digest"] = _digest(
            {key: value for key, value in package.items() if key not in {"package_digest", "execution"}}
        )
    for reference in data["baseline_runs"]:
        platform = next(platform for platform in data["evaluation_platforms"] if platform["id"] == reference["platform_id"])
        reference["hardware_config_digest"] = platform["hardware_config_digest"]
        reference["device_config_digest"] = platform["device_config_digest"]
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
            run["hardware_config_digest"] = next(platform["hardware_config_digest"] for platform in data["evaluation_platforms"] if platform["id"] == run["platform_id"])
            run["device_config_digest"] = manifest["device_config_digest"]
            run["toolchain_digest"] = manifest["toolchain_digest"]
            if run["kind"] == "performance":
                baseline = run["performance"]["baseline"]
                reference = next(item for item in data["baseline_runs"] if item["run_id"] == baseline["run_id"])
                baseline["hardware_config_digest"] = reference["hardware_config_digest"]
                baseline["device_config_digest"] = reference["device_config_digest"]
                baseline["toolchain_digest"] = reference["toolchain_digest"]
                baseline["digest"] = reference["performance_digest"]
    data["acceptance_run"]["package_closure_digest"] = _digest(data["package_records"])
    data["acceptance_run"]["runtime_closure_digest"] = _digest({
        "elf": [record["elf_dependencies"] for record in data["build_records"] if record["backend"] == "amd"],
        "plugin": data["acceptance_run"]["runtime_plugin_closure"],
        "python": data["acceptance_run"]["runtime_python_closure"],
    })
    _refresh_numerical_bindings(data)
    _refresh_numerical_files(data)
    _refresh_catalog_digest(data)
    _refresh_profiler_files(data)
    _refresh_elf_scans(data)
    _refresh_rdma_evidence(data)
    _refresh_baseline_registry(data)
    _refresh_detached_ledger(data)


def _write_raw_result_binding(record, behavior_id, profile, sample, backend, producer_execution_id=None, producer_result_digest=None, force=False):
    artifact = build_result_artifact(profile, sample, backend)
    identity = _digest(sample).removeprefix("sha256:")[:20]
    behavior_directory = re.sub(r"[^A-Za-z0-9_.-]+", "-", behavior_id)
    directory = Path(record["evidence_root"]) / "raw-results" / behavior_directory
    directory.mkdir(parents=True, exist_ok=True)
    artifact_name = f"{identity}-{backend}.json"
    artifact_path = directory / artifact_name
    if force or not artifact_path.exists() or artifact_path.read_bytes() != artifact["canonical_bytes"]:
        artifact_path.write_bytes(artifact["canonical_bytes"])
    if producer_execution_id is None:
        if backend == "reference":
            producer_execution_id = record["execution"]["execution_id"]
            producer_result_digest = record["output_digest"]
        else:
            producer_test = next(test for test in record["test_results"] if behavior_id in test["behavior_ids"])
            producer_execution_id = producer_test["execution"]["execution_id"]
            producer_result_digest = record["result_digests"][producer_test["test_id"]]
    manifest = build_result_manifest(profile, sample, backend, artifact_name, producer_execution_id, producer_result_digest)
    manifest_path = directory / f"{identity}-{backend}-manifest.json"
    if force or not manifest_path.exists() or manifest_path.read_bytes() != manifest["canonical_bytes"]:
        manifest_path.write_bytes(manifest["canonical_bytes"])
    record.setdefault("raw_result_manifests", {})[behavior_id] = {
        "path": str(manifest_path),
        "digest": manifest["digest"],
    }
    return artifact


def _refresh_distribution_evidence(data, component, behavior, catalog_behavior, oracle, reference, run, sample):
    approval = oracle.get("relaxation_approval")
    if not approval or len(set(approval.get("reviewers", []))) != 2:
        return
    profile = behavior["numerical_profile"]
    try:
        actual_binding = build_result_manifest(profile, sample, "amd", "amd.json")["output_binding_datatype"]
        if oracle["binding_datatype"] != actual_binding:
            raise ParityError(f"{profile} physical output datatype mismatch for {behavior['id']}")
    except ValueError as error:
        raise ParityError(str(error)) from error
    if profile in {"codec", "audio", "other"}:
        spec = next(
            record for record in catalog_behavior.get("specialized_oracles", [])
            if (record["metric"], record["scope"]) == (oracle["metric"], oracle["scope"])
        )
        policy = spec
    else:
        policy = numerical_policy(profile, oracle["metric"], oracle["binding_datatype"], behavior)
    comparator_policy = {
        **behavior,
        **policy,
        **policy.get("comparison_protocol", {}),
        "binding_datatype": oracle["binding_datatype"],
        "nan_inf_policy": oracle["nan_inf_policy"],
    }
    try:
        computed = compute_metric(profile, oracle["metric"], oracle["scope"], sample, comparator_policy)
    except ValueError as error:
        raise ParityError(str(error)) from error
    observations = [{"key": key, "value": computed["scope_values"][key]} for key in sorted(computed["scope_values"])]
    values = [record["value"] for record in observations]
    ordered = sorted(values)
    raw_digest = oracle["measured"]["raw_digest"]
    behavior_directory = re.sub(r"[^A-Za-z0-9_.-]+", "-", behavior["id"])
    metric_directory = re.sub(r"[^A-Za-z0-9_.-]+", "-", f"{oracle['metric']}-{oracle['scope']}")
    evidence_path = f"distributions/{behavior_directory}/{metric_directory}-{raw_digest.removeprefix('sha256:')[:20]}.json"
    document = {
        "schema": "deepstream-rocm-distribution-evidence-v1",
        "evidence_path": evidence_path,
        "component_id": component["id"],
        "behavior_id": behavior["id"],
        "reference_run_id": reference["run_id"],
        "validation_run_id": run["run_id"],
        "test_id": oracle["measured"]["test_id"],
        "reference_execution_id": reference["execution"]["execution_id"],
        "amd_execution_id": run["execution"]["execution_id"],
        "workload_digest": run["workload_digests"][behavior["id"]],
        "raw_digest": raw_digest,
        "reference_result_digest": oracle["reference_raw_result_digest"],
        "amd_result_digest": oracle["measured"]["raw_result_digest"],
        "dataset_digest": sample["dataset_digest"],
        "annotation_digest": sample["annotation_digest"],
        "evaluation_manifest_digest": oracle["coverage"]["manifest_digest"],
        "policy_digest": oracle["policy"]["digest"],
        "metric": oracle["metric"],
        "scope": oracle["scope"],
        "binding_datatype": oracle["binding_datatype"],
        "policy_threshold": copy.deepcopy(oracle["policy_threshold"]),
        "threshold": copy.deepcopy(oracle["threshold"]),
        "sample_count": computed["sample_count"],
        "observations": observations,
        "statistics": {
            "count": len(values),
            "min": min(values),
            "max": max(values),
            "mean": math.fsum(values) / len(values),
            "p95": ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)],
        },
        "reviewers": copy.deepcopy(approval["reviewers"]),
    }
    digest = _digest(document)
    data.setdefault("distribution_evidence", {})[digest] = document
    path = _evidence_root(data) / evidence_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
    approval["distributional_evidence"] = digest


def _refresh_numerical_bindings(data):
    data.setdefault("distribution_evidence", {})
    baselines = {record["run_id"]: record for record in data["baseline_runs"]}
    runs = {
        run["run_id"]: run
        for component in _iter_leaves(data["components"])
        for run in component["validation_runs"]
    }
    samples = data.get("numerical_samples", {})
    updated_samples = {}
    superseded = set()
    rebound_digests = {}
    for component in _iter_leaves(data["components"]):
        for behavior in component["behaviors"]:
            catalog_behavior = next(
                record for record in data["baseline_catalog"]["behaviors"]
                if record["component_id"] == component["id"] and record["behavior_id"] == behavior["id"]
            )
            evaluation_manifests = catalog_behavior.setdefault("evaluation_manifests", [])
            for oracle in behavior.get("oracles", []):
                key = (oracle["metric"], oracle["scope"])
                if not any((entry["metric"], entry["scope"]) == key for entry in evaluation_manifests):
                    evaluation_manifests.append({
                        "metric": oracle["metric"],
                        "scope": oracle["scope"],
                        "document": copy.deepcopy(oracle["coverage"]),
                        "reviewers": ["reviewer-a", "reviewer-b"],
                    })
                reference = baselines.get(oracle["reference_run_id"])
                run = runs.get(oracle["measured"]["validation_run_id"])
                if reference is None or run is None:
                    oracle.setdefault("reference_raw_result_digest", DIGEST)
                    oracle["measured"].setdefault("raw_result_digest", DIGEST)
                    continue
                if oracle["reference_digest"] == DIGEST:
                    oracle["reference_digest"] = reference["output_digest"]
                if oracle["measured"]["result_digest"] == DIGEST:
                    oracle["measured"]["result_digest"] = run["result_digests"][oracle["measured"]["test_id"]]
                old_digest = oracle["measured"]["raw_digest"]
                sample = updated_samples.get(rebound_digests.get(old_digest, old_digest), samples.get(old_digest))
                if sample is None:
                    oracle.setdefault("reference_raw_result_digest", DIGEST)
                    oracle["measured"].setdefault("raw_result_digest", DIGEST)
                    continue
                profile = behavior["numerical_profile"]
                reference_artifact = _write_raw_result_binding(reference, behavior["id"], profile, sample, "reference")
                amd_artifact = _write_raw_result_binding(run, behavior["id"], profile, sample, "amd")
                sample["reference_result_digest"] = reference_artifact["digest"]
                sample["amd_result_digest"] = amd_artifact["digest"]
                oracle["reference_raw_result_digest"] = reference_artifact["digest"]
                oracle["measured"]["raw_result_digest"] = amd_artifact["digest"]
                new_digest = _digest(sample)
                if new_digest != old_digest:
                    superseded.add(old_digest)
                oracle["measured"]["raw_digest"] = new_digest
                updated_samples[new_digest] = sample
                rebound_digests[old_digest] = new_digest
                _write_raw_result_binding(reference, behavior["id"], profile, sample, "reference")
                _write_raw_result_binding(run, behavior["id"], profile, sample, "amd")
                _refresh_distribution_evidence(data, component, behavior, catalog_behavior, oracle, reference, run, sample)
                refresh_baseline(reference)
    for digest, sample in samples.items():
        if digest not in superseded:
            updated_samples.setdefault(digest, sample)
    data["numerical_samples"] = updated_samples


def validate_ledger(data, full_parity=False, schema_path=None):
    needs_bindings = any(
        "reference_raw_result_digest" not in oracle or "raw_result_digest" not in oracle["measured"]
        for component in _iter_leaves(data["components"])
        for behavior in component["behaviors"]
        for oracle in behavior.get("oracles", [])
    )
    if needs_bindings:
        refresh_acceptance(data)
    if schema_path is None:
        return _validate_ledger(data, full_parity)
    return _validate_ledger(data, full_parity, schema_path)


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
    for entry in package_metadata_entries():
        path = entry["path"]
        data["build_records"][0]["artifact_digests"][path] = entry["digest"]
        data["components"][0]["installed_artifacts"]["amd"].append(path)
        amd_manifest["artifacts"].append({
            "path": path,
            "digest": entry["digest"],
            "component_id": "probe",
            "file_type": "package-metadata",
        })
        package["artifacts"].append({"path": path, "digest": entry["digest"], "component_id": "probe"})
        package["payload_entries"].append({"path": path, "digest": entry["digest"]})
    data["build_records"][0]["dependency_free_artifacts"] = ["libprobe.so"]
    data["build_records"][0]["dependency_free_evidence"] = {"libprobe.so": DIGEST}
    node = data["components"][0]
    node["source_targets"] = ["probe.c"]
    node["implementation_status"] = "implemented"
    node["validation_status"] = outcome
    amd_runs = [validation_run(kind, outcome)]
    for required_kind in ("unit", "integration", "end-to-end"):
        if required_kind != kind:
            amd_runs.append(validation_run(required_kind, outcome))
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
        if nvidia_run["kind"] == "performance":
            nvidia_run["performance"]["baseline"]["run_id"] = "cuda-reference"
            nvidia_run["performance"]["baseline"]["backend"] = "nvidia"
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
        record["outputs"] = []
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
    data["components"][0]["validation_runs"][0]["stress"]["duration_seconds"] = 1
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
    refresh_acceptance(data)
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
    node["validation_runs"] = [run for run in node["validation_runs"] if run["backend"] == "nvidia"]
    _materialize_installs(data)
    refresh_acceptance(data)
    with pytest.raises(ParityError, match="missing amd unit evidence for inventory"):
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
        {"path": "restricted.bin", "digest": DIGEST},
        *({"path": entry["path"], "digest": entry["digest"]} for entry in package_metadata_entries()),
    ]
    refresh_acceptance(data)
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
    data["components"][0]["validation_runs"] = [
        run for run in data["components"][0]["validation_runs"] if run["kind"] != "end-to-end"
    ]
    for reference in data["baseline_runs"]:
        reference["performance"] = baseline_performance(30)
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
    environment = os.environ.copy()
    environment.update({
        "GIT_AUTHOR_DATE": "2001-01-01T00:00:00+00:00",
        "GIT_COMMITTER_DATE": "2001-01-01T00:00:00+00:00",
    })
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True, env=environment).stdout.strip()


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
                reference["backend_input_digests"][f"container-image:{image_id}"] = container["image_digest"]
                reference["backend_input_digests"][f"container-context:{image_id}"] = container["context_digest"]
                reference["backend_input_digests"][f"container-base:{image_id}"] = container["base_image_digest"]
            for component in data["components"]:
                if component["node_type"] == "leaf":
                    for run in component["validation_runs"]:
                        run["backend_input_digests"][f"container-image:{image_id}"] = container["image_digest"]
                        run["backend_input_digests"][f"container-context:{image_id}"] = container["context_digest"]
                        run["backend_input_digests"][f"container-base:{image_id}"] = container["base_image_digest"]
    for reference in data["baseline_runs"]:
        refresh_baseline(reference)
    refresh_acceptance(data)
    _refresh_catalog_digest(data)
    _refresh_profiler_files(data)
    _refresh_elf_scans(data)
    _refresh_rdma_evidence(data)
    _refresh_baseline_registry(data)
    _refresh_detached_ledger(data)


def _package_outputs(package):
    backend = package["backend"]
    name = "deepstream-9.2-rocm" if backend == "amd" else "deepstream-9.2"
    version = "9.2.0-1+amd" if backend == "amd" else "9.2.0-1"
    scripts = {
        "postinst": "#!/bin/sh\nset -e\nexit 0\n",
        "prerm": "#!/bin/sh\nset -e\nexit 0\n",
    }

    def output(group, suffix, archive_format, with_payload=True):
        is_deb = archive_format == "deb"
        return {
            "package_id": f"{backend}-{group}-{suffix}",
            "group_id": group,
            "package_name": f"{name}-{suffix}" if suffix else name,
            "package_version": version,
            "architecture": "amd64",
            "archive_format": archive_format,
            "archive_path": f"/evidence/{backend}-{group}-{suffix}.{archive_format}",
            "archive_digest": DIGEST,
            "payload_entries": copy.deepcopy(package["payload_entries"]) if with_payload else [],
            "symlinks": copy.deepcopy(package["symlinks"]) if with_payload else [],
            "directories": list(package.get("directories", [])) if with_payload else [],
            "ar_members": [],
            "control_members": [],
            "debian_dependencies": list(package["debian_dependencies"]) if is_deb and with_payload else [],
            "debian_conflicts": [],
            "debian_provides": [],
            "debian_replaces": [],
            "debian_breaks": [],
            "debian_predepends": [],
            "debian_control_digest": DIGEST,
            "maintainer_scripts": copy.deepcopy(scripts) if is_deb else {},
        }

    return [
        output("all-in-one", "", "deb"),
        output("split", "runtime", "deb"),
        output("split", "docs", "deb", with_payload=False),
        output("tarball", "", "tar"),
    ]


def _tar_bytes(entries):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for path, content in entries.items():
            info = tarfile.TarInfo(path)
            if isinstance(content, tuple) and content[0] == "symlink":
                info.type = tarfile.SYMTYPE
                info.linkname = content[1]
                info.size = 0
                info.mode = 0o777
                archive.addfile(info)
            elif isinstance(content, tuple) and content[0] == "directory":
                info.type = tarfile.DIRTYPE
                info.mode = content[1]
                info.size = 0
                archive.addfile(info)
            elif isinstance(content, tuple) and content[0] == "file":
                info.size = len(content[1])
                info.mode = content[2]
                archive.addfile(info, io.BytesIO(content[1]))
            else:
                info.size = len(content)
                archive.addfile(info, io.BytesIO(content))
    return buffer.getvalue()


def _write_debian_archive(path, control_text, scripts, data_entries):
    members = {
        "debian-binary": b"2.0\n",
        "control.tar": _tar_bytes({"control": control_text.encode(), **{name: ("file", text.encode(), 0o755) for name, text in scripts.items()}}),
        "data.tar": _tar_bytes(data_entries),
    }
    with path.open("wb") as stream:
        stream.write(b"!<arch>\n")
        for name, content in members.items():
            header = f"{name:<16}{0:<12}{0:<6}{0:<6}{0o100644:<8o}{len(content):<10}`\n".encode()
            if len(header) != 60:
                raise AssertionError("invalid fixture ar header")
            stream.write(header)
            stream.write(content)
            if len(content) % 2:
                stream.write(b"\n")


def _refresh_archive(data, backend):
    manifest = next(item for item in data["install_manifests"] if item["backend"] == backend)
    if not Path(manifest["root"]).is_dir():
        return
    package = next(item for item in data["package_records"] if item["backend"] == backend)
    staging = Path(data["acceptance_run"]["backend_environments"][backend]["package_staging_root"])
    staging.mkdir(parents=True, exist_ok=True)
    for output in package["outputs"]:
        with_payload = output["package_id"] != f"{backend}-split-docs"
        output["payload_entries"] = copy.deepcopy(package["payload_entries"]) if with_payload else []
        output["symlinks"] = copy.deepcopy(package["symlinks"]) if with_payload else []
        output["directories"] = list(package.get("directories", [])) if with_payload else []
        output["debian_dependencies"] = list(package["debian_dependencies"]) if output["archive_format"] == "deb" and with_payload else []
        entries = {}
        for item in output["payload_entries"]:
            source = Path(manifest["root"]) / item["path"]
            entries[item["path"]] = ("file", source.read_bytes(), source.lstat().st_mode & 0o777)
        for item in output["symlinks"]:
            entries[item["path"]] = ("symlink", item["target"])
        for directory in output["directories"]:
            entries[directory] = ("directory", 0o755)
        suffix = "deb" if output["archive_format"] == "deb" else "tar"
        archive_path = staging / f"{output['package_id']}.{suffix}"
        if output["archive_format"] == "deb":
            fields = [
                f"Package: {output['package_name']}",
                f"Version: {output['package_version']}",
                f"Architecture: {output['architecture']}",
                "Maintainer: DeepStream Maintainers <deepstream@example.invalid>",
                f"Description: DeepStream {backend} {output['group_id']} package",
            ]
            if output["debian_dependencies"]:
                fields.append(f"Depends: {', '.join(output['debian_dependencies'])}")
            if output["debian_conflicts"]:
                fields.append(f"Conflicts: {', '.join(output['debian_conflicts'])}")
            for control_name, output_name in (
                ("Provides", "debian_provides"),
                ("Replaces", "debian_replaces"),
                ("Breaks", "debian_breaks"),
                ("Pre-Depends", "debian_predepends"),
            ):
                if output[output_name]:
                    fields.append(f"{control_name}: {', '.join(output[output_name])}")
            control_text = "\n".join(fields) + "\n"
            output["debian_control_digest"] = "sha256:" + hashlib.sha256(control_text.encode()).hexdigest()
            _write_debian_archive(archive_path, control_text, output["maintainer_scripts"], entries)
            inspection = inspect_archive(archive_path)
            output["ar_members"] = inspection["ar_entries"]
            output["control_members"] = inspection["control_entries"]
        else:
            archive_path.write_bytes(_tar_bytes(entries))
            output["ar_members"] = []
            output["control_members"] = []
            output["debian_control_digest"] = _digest({})
        output["archive_path"] = str(archive_path)
        output["archive_digest"] = "sha256:" + hashlib.sha256(archive_path.read_bytes()).hexdigest()


def _elf_fixture(backend, soname="libprobe.so"):
    key = (backend, soname)
    if key not in ELF_FIXTURES:
        temporary = tempfile.TemporaryDirectory(prefix=f"parity-elf-{backend}-")
        REPOSITORY_TEMPS.append(temporary)
        root = Path(temporary.name)
        source = root / "probe.s"
        output = root / soname
        source.write_text(
            '.section .note.deepstream,"a",@note\n'
            '.balign 4\n'
            f'.long 11\n.long {len(backend)}\n.long 1\n'
            '.ascii "DEEPSTREAM\\0"\n.byte 0\n'
            f'.ascii "{backend}"\n.balign 4\n'
            '.section .text\n'
            f'.globl ds_gpu_backend_{backend}\n'
            f'.type ds_gpu_backend_{backend},@function\n'
            f'ds_gpu_backend_{backend}:\n'
            'xor %eax, %eax\nret\n'
            f'.size ds_gpu_backend_{backend}, .-ds_gpu_backend_{backend}\n'
        )
        subprocess.run(
            ["cc", "-shared", "-nostdlib", f"-Wl,-soname,{soname}", "-x", "assembler", str(source), "-o", str(output)],
            check=True,
            capture_output=True,
        )
        subprocess.run(["strip", "--strip-unneeded", str(output)], check=True, capture_output=True)
        ELF_FIXTURES[key] = output.read_bytes()
    return ELF_FIXTURES[key]


def _linked_elf_fixture(backend):
    key = (backend, "linked")
    if key not in ELF_FIXTURES:
        dependency = _elf_fixture(backend, "libfoo.so")
        temporary = tempfile.TemporaryDirectory(prefix=f"parity-linked-{backend}-")
        REPOSITORY_TEMPS.append(temporary)
        root = Path(temporary.name)
        ELF_FIXTURE_ROOTS[key] = root
        (root / "libfoo.so").write_bytes(dependency)
        source = root / "linked.s"
        source.write_text(
            '.section .note.deepstream,"a",@note\n.balign 4\n'
            f'.long 11\n.long {len(backend)}\n.long 1\n'
            '.ascii "DEEPSTREAM\\0"\n.byte 0\n'
            f'.ascii "{backend}"\n.balign 4\n'
            '.section .text\n'
            f'.globl ds_gpu_backend_{backend}\n.type ds_gpu_backend_{backend},@function\n'
            f'ds_gpu_backend_{backend}:\nxor %eax, %eax\nret\n'
        )
        output = root / "libprobe.so"
        subprocess.run(
            ["cc", "-shared", "-nostdlib", str(source), "-Wl,--no-as-needed,-soname,libprobe.so", f"-Wl,-rpath,{root}", f"-L{root}", "-l:libfoo.so", "-o", str(output)],
            check=True,
            capture_output=True,
        )
        ELF_FIXTURES[key] = output.read_bytes()
    return ELF_FIXTURES[key]


def _audit_elf_fixture(backend):
    key = (backend, "audit")
    if key not in ELF_FIXTURES:
        temporary = tempfile.TemporaryDirectory(prefix=f"parity-audit-{backend}-")
        REPOSITORY_TEMPS.append(temporary)
        root = Path(temporary.name)
        ELF_FIXTURE_ROOTS[key] = root
        (root / "libaudit.so").write_bytes(_elf_fixture(backend, "libaudit.so"))
        source = root / "probe.s"
        source.write_text(
            '.section .note.deepstream,"a",@note\n.balign 4\n'
            f'.long 11\n.long {len(backend)}\n.long 1\n'
            '.ascii "DEEPSTREAM\\0"\n.byte 0\n'
            f'.ascii "{backend}"\n.balign 4\n'
            '.section .text\n'
            f'.globl ds_gpu_backend_{backend}\n.type ds_gpu_backend_{backend},@function\n'
            f'ds_gpu_backend_{backend}:\nxor %eax, %eax\nret\n'
        )
        output = root / "libprobe.so"
        subprocess.run(
            ["cc", "-shared", "-nostdlib", str(source), "-Wl,--no-as-needed,-soname,libprobe.so", f"-Wl,--audit,{root / 'libaudit.so'}", "-o", str(output)],
            check=True,
            capture_output=True,
        )
        ELF_FIXTURES[key] = output.read_bytes()
    return ELF_FIXTURES[key]


def _third_party_elf_fixture():
    key = ("third-party", "native")
    if key not in ELF_FIXTURES:
        temporary = tempfile.TemporaryDirectory(prefix="parity-third-party-elf-")
        REPOSITORY_TEMPS.append(temporary)
        root = Path(temporary.name)
        source = root / "third-party.s"
        output = root / "libext.so"
        source.write_text(
            ".section .text\n"
            ".globl third_party_entry\n"
            ".type third_party_entry,@function\n"
            "third_party_entry:\nxor %eax, %eax\nret\n"
        )
        subprocess.run(["cc", "-shared", "-nostdlib", "-Wl,-soname,libext.so", "-x", "assembler", str(source), "-o", str(output)], check=True, capture_output=True)
        ELF_FIXTURES[key] = output.read_bytes()
    return ELF_FIXTURES[key]


def loader_fixture():
    temporary = tempfile.TemporaryDirectory(prefix="parity-loader-")
    REPOSITORY_TEMPS.append(temporary)
    root = Path(temporary.name)
    consumer = root / "bin" / "consumer.so"
    consumer.parent.mkdir()
    consumer.write_bytes(b"consumer")
    objects = {}
    for name in ("rpath", "runpath", "environment", "cache"):
        directory = root / name
        directory.mkdir()
        path = directory / "libfoo.so"
        path.write_bytes(name.encode())
        objects[name] = (path, {"soname": "libfoo.so"})
    return root, consumer, objects


def test_rpath_origin_precedes_library_path():
    root, consumer, objects = loader_fixture()
    selected = resolve_library(
        "libfoo.so",
        consumer=consumer,
        inspection={"rpath": ["$ORIGIN/../rpath"], "runpath": []},
        objects=objects,
        library_path=[str(root / "environment")],
    )
    assert selected == "rpath"


def test_runpath_follows_library_path_and_ignores_rpath():
    root, consumer, objects = loader_fixture()
    selected = resolve_library(
        "libfoo.so",
        consumer=consumer,
        inspection={"rpath": ["$ORIGIN/../rpath"], "runpath": ["$ORIGIN/../runpath"]},
        objects=objects,
        library_path=[str(root / "environment")],
    )
    assert selected == "environment"


def test_cache_entry_precedes_default_paths():
    root, consumer, objects = loader_fixture()
    assert resolve_library("libfoo.so", consumer=consumer, inspection={}, objects=objects, cache_entries=[str(root / "cache")]) == "cache"


def test_loader_rejects_unexplained_soname_alias():
    root, consumer, objects = loader_fixture()
    path, _ = objects["cache"]
    objects["cache"] = (path, {"soname": "libcuda.so.1"})
    with pytest.raises(ValueError, match="loader alias mismatch"):
        resolve_library("libfoo.so", consumer=consumer, inspection={}, objects=objects, cache_entries=[str(root / "cache")])


def test_loader_supports_direct_paths_and_tag_inventory():
    root, consumer, objects = loader_fixture()
    direct = root / "cache" / "libfoo.so"
    assert resolve_library(str(direct), consumer=consumer, inspection={}, objects=objects) == "cache"
    tags = loader_dependencies({
        "pt_interp": "/lib64/ld-linux-x86-64.so.2",
        "dt_audit": ["libaudit.so"],
        "dt_depaudit": ["libdepaudit.so"],
        "dt_auxiliary": ["libaux.so"],
        "dt_filter": ["libfilter.so"],
    })
    assert tags == [
        ("interpreter", "/lib64/ld-linux-x86-64.so.2"),
        ("audit", "libaudit.so"),
        ("audit", "libdepaudit.so"),
        ("filter", "libaux.so"),
        ("filter", "libfilter.so"),
    ]


def _replace_artifact_bytes(data, backend, artifact_path, content):
    manifest = next(item for item in data["install_manifests"] if item["backend"] == backend)
    path = Path(manifest["root"]) / artifact_path
    path.write_bytes(content)
    digest = "sha256:" + hashlib.sha256(content).hexdigest()
    for artifact in manifest["artifacts"]:
        if artifact["path"] == artifact_path:
            inspection = inspect_elf_bytes(content, artifact_path)
            artifact["digest"] = digest
            artifact["elf_needed"] = inspection["needed"]
            artifact["rpath"] = inspection["rpath"]
            artifact["runpath"] = inspection["runpath"]
    for record in data["build_records"]:
        if record["backend"] == backend and artifact_path in record["artifact_digests"]:
            record["artifact_digests"][artifact_path] = digest
    for package in data["package_records"]:
        if package["backend"] != backend:
            continue
        for collection in ("artifacts", "payload_entries"):
            for item in package[collection]:
                if item["path"] == artifact_path:
                    item["digest"] = digest
    for component in _iter_leaves(data["components"]):
        for run in component["validation_runs"]:
            if run["backend"] == backend and artifact_path in run["artifact_digests"]:
                run["artifact_digests"][artifact_path] = digest
    _refresh_archive(data, backend)


def _static_app_fixture(backend):
    key = (backend, "static-app")
    if key not in ELF_FIXTURES:
        temporary = tempfile.TemporaryDirectory(prefix=f"parity-app-{backend}-")
        REPOSITORY_TEMPS.append(temporary)
        root = Path(temporary.name)
        source = root / "app.s"
        output = root / "deepstream-app"
        source.write_text(
            '.section .note.deepstream,"a",@note\n.balign 4\n'
            f'.long 11\n.long {len(backend)}\n.long 1\n'
            '.ascii "DEEPSTREAM\\0"\n.byte 0\n'
            f'.ascii "{backend}"\n.balign 4\n'
            '.section .text\n'
            f'.globl ds_gpu_backend_{backend}\n.type ds_gpu_backend_{backend},@function\n'
            f'ds_gpu_backend_{backend}:\nxor %eax, %eax\nret\n'
            '.globl _start\n_start:\n'
            'mov $1, %rax\nmov $1, %rdi\nlea message(%rip), %rsi\nmov $message_end-message, %rdx\nsyscall\n'
            'mov $35, %rax\nlea duration(%rip), %rdi\nxor %rsi, %rsi\nsyscall\n'
            'mov $60, %rax\nxor %rdi, %rdi\nsyscall\n'
            f'message: .ascii "{assembly_stage_json()}"\nmessage_end:\n'
            'duration: .quad 0, 500000000\n'
        )
        subprocess.run(
            ["cc", "-static-pie", "-nostdlib", "-Wl,--export-dynamic", "-x", "assembler", str(source), "-o", str(output)],
            check=True,
            capture_output=True,
        )
        subprocess.run(["strip", "--strip-unneeded", str(output)], check=True, capture_output=True)
        ELF_FIXTURES[key] = output.read_bytes()
    return ELF_FIXTURES[key]


def _materialize_installs(data):
    for backend in ("amd", "nvidia"):
        root = _shared_fixture_root() / f"install-{backend}"
        if root.exists():
            shutil.rmtree(root)
        root.mkdir(parents=True)
        _record_empty_root(data, backend, "ds_root", root)
        manifest = next(item for item in data["install_manifests"] if item["backend"] == backend)
        manifest["root"] = str(root)
        data["acceptance_run"]["backend_environments"][backend]["ds_root"] = str(root)
        if backend == "amd":
            data["acceptance_run"]["ds_root"] = str(root)
        package = next(item for item in data["package_records"] if item["backend"] == backend)
        staging = _shared_fixture_root() / f"package-{backend}"
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True)
        data["acceptance_run"]["backend_environments"][backend]["package_staging_root"] = str(staging)
        _record_empty_root(data, backend, "package_staging_root", staging)
        metadata_by_path = {entry["path"]: entry for entry in package_metadata_entries()}
        for artifact in manifest["artifacts"]:
            path = root / artifact["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            content = _static_app_fixture(backend) if artifact["path"] == SOURCE4_APP_PATH else _elf_fixture(backend) if artifact["file_type"] == "elf" else source4_config(backend) if artifact["path"] == SOURCE4_CONFIG_PATH else metadata_by_path[artifact["path"]]["text"].encode() if artifact["file_type"] == "package-metadata" else b"probe payload\n"
            path.write_bytes(content)
            if artifact["file_type"] == "elf":
                path.chmod(0o777)
            elif artifact["file_type"] in {"config", "package-metadata"}:
                path.chmod(0o666)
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


OFFICIAL_SOURCE4_ROOT = Path("/opt/nvidia/deepstream/deepstream-9.2/samples/configs/deepstream-app")
SOURCE4_ENGINE_VALUES = {
    "../../models/Primary_Detector/resnet18_trafficcamnet_pruned.onnx_b30_gpu0_fp16.engine": "migraphx-primary.cache",
    "../../models/Primary_Detector/resnet18_trafficcamnet_pruned.onnx_b4_gpu0_fp16.engine": "migraphx-primary.cache",
    "../../models/Secondary_VehicleTypes/resnet18_vehicletypenet_pruned.onnx_b16_gpu0_fp16.engine": "migraphx-vehicletypes.cache",
    "../../models/Secondary_VehicleMake/resnet18_vehiclemakenet_pruned.onnx_b16_gpu0_fp16.engine": "migraphx-vehiclemake.cache",
}


def _official_source4_bytes(name, backend):
    content = (OFFICIAL_SOURCE4_ROOT / name).read_bytes()
    if backend == "nvidia":
        return content
    text = content.decode()
    for original, replacement in SOURCE4_ENGINE_VALUES.items():
        text = text.replace(original, replacement)
    return text.replace("/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so", "libds_amdobjecttracker.so").encode()


def source4_config(backend):
    return _official_source4_bytes("source4_1080p_dec_infer-resnet_tracker_sgie_tiled_display.txt", backend)


def source4_include_path(name):
    return f"{Path(SOURCE4_CONFIG_PATH).parent}/{name}"


def source4_include_config(name, backend):
    return _official_source4_bytes(name, backend)


def _offline_release_asset(source_path, archive_path, members):
    control_text = (
        "Package: probe\nVersion: 1\nArchitecture: amd64\n"
        "Maintainer: DeepStream Maintainers <deepstream@example.invalid>\n"
        "Description: Offline release fixture\n"
    )
    scripts = {"postinst": "#!/bin/sh\nset -e\nexit 0\n"}
    _write_debian_archive(archive_path, control_text, scripts, members)
    inspection = inspect_archive(archive_path)

    def declarations(entries):
        result = []
        for entry in entries:
            path = entry["path"]
            content = members.get(path)
            elf = inspect_elf_bytes(content, path) if content is not None and content.startswith(b"\x7fELF") else None
            item = {
                "path": path,
                "digest": entry.get("digest", _digest({"type": entry["type"], "path": path})),
                "type": entry["type"],
                "exports": elf["exported_symbols"] if elf else [],
                "dynamic": elf["needed"] if elf else [],
            }
            if "target" in entry:
                item["target"] = entry["target"]
            result.append(item)
        return result

    return {
        "source_path": source_path,
        "path": str(archive_path),
        "kind": "archive",
        "digest": "sha256:" + hashlib.sha256(archive_path.read_bytes()).hexdigest(),
        "members": declarations(inspection["entries"]),
        "control_members": declarations(inspection["control_entries"]),
        "container_members": declarations(inspection["ar_entries"]),
    }


def _materialize_offline_release(data):
    temporary = tempfile.TemporaryDirectory(prefix="parity-release-")
    REPOSITORY_TEMPS.append(temporary)
    root = Path(temporary.name)
    data["acceptance_run"]["offline_assets"] = {
        "https://example.invalid/probe.deb": _offline_release_asset(
            "build/models.txt",
            root / "probe.deb",
            {
                "libprobe.so": _elf_fixture("amd"),
                "libcompanion.so": b"companion\n",
                SOURCE4_CONFIG_PATH: source4_config("nvidia"),
                source4_include_path("config_infer_primary.txt"): source4_include_config("config_infer_primary.txt", "nvidia"),
                source4_include_path("config_infer_secondary_vehicletypes.txt"): source4_include_config("config_infer_secondary_vehicletypes.txt", "nvidia"),
                source4_include_path("config_infer_secondary_vehiclemake.txt"): source4_include_config("config_infer_secondary_vehiclemake.txt", "nvidia"),
            },
        ),
        "https://example.invalid/amd-samples.deb": _offline_release_asset(
            "build/amd-models.txt",
            root / "amd-samples.deb",
            {
                "configs/amd/source4_1080p_dec_infer-resnet_tracker_sgie_tiled_display.txt": source4_config("amd"),
                source4_include_path("config_infer_primary.txt"): source4_include_config("config_infer_primary.txt", "amd"),
                source4_include_path("config_infer_secondary_vehicletypes.txt"): source4_include_config("config_infer_secondary_vehicletypes.txt", "amd"),
                source4_include_path("config_infer_secondary_vehiclemake.txt"): source4_include_config("config_infer_secondary_vehiclemake.txt", "amd"),
            },
        ),
        "https://example.invalid/model.onnx": {
            "source_path": "deepstream_libraries/object_detection/model_inference.py",
            "path": str(root / "model.onnx"),
            "kind": "file",
            "digest": "sha256:" + hashlib.sha256(b"onnx fixture\n").hexdigest(),
            "members": [{
                "path": "model.onnx",
                "digest": "sha256:" + hashlib.sha256(b"onnx fixture\n").hexdigest(),
                "exports": [],
                "dynamic": [],
            }],
        },
    }
    (root / "model.onnx").write_bytes(b"onnx fixture\n")


def image_definition(package):
    return (
        "FROM scratch\n"
        "COPY . /\n"
        "ENV GPU_VENDOR=amd DEEPSTREAM_PACKAGE_DIGEST=" + package["package_digest"] + "\n"
        f'ENTRYPOINT ["deepstream-app", "-c", "{SOURCE4_CONFIG_PATH}"]\n'
    ).encode()


def _materialize_driver_image(data):
    acceptance = data["acceptance_run"]
    evidence = _evidence_root(data)
    context = evidence / "driver-image-context"
    archive = evidence / "driver-image.tar"
    layout = evidence / "driver-image-layout"
    for path in (context, archive, layout):
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()
    context.mkdir()
    shutil.copytree(_prepare_host_tools(data), context, dirs_exist_ok=True)
    definition = b"FROM scratch\nCOPY . /\nENV PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin\n"
    (context / "Dockerfile").write_bytes(definition)
    image_reference = f"parity-driver-tools:{hashlib.sha256(str(evidence).encode()).hexdigest()[:16]}"
    build = build_image_classic(
        context_path=context,
        definition_path=context / "Dockerfile",
        output_archive=archive,
        output_layout=layout,
        evidence_root=evidence,
        execution_id="driver-tools-build",
        acceptance_run_id=acceptance["id"],
        parent_execution_id="driver",
        environment={"PATH": "/usr/bin:/bin"},
        image_reference=image_reference,
        image_id="driver-tools",
        source_commit=data["evaluation_commit"],
        source_tree_digest=data["baseline_catalog"]["source_tree_digest"],
    )
    acceptance["driver_image"] = build


def _materialize_container_manifests(data):
    evidence = _evidence_root(data)
    package = next(item for item in data["package_records"] if item["backend"] == "amd")
    manifest_owner = next(item for item in data["install_manifests"] if item["backend"] == "amd")
    for index, container in enumerate(data["container_records"]):
        layout = evidence / f"oci-layout-{index}"
        context = evidence / f"oci-context-{index}"
        archive = evidence / f"oci-image-{index}.tar"
        for path in (layout, context, archive):
            if path.is_dir():
                shutil.rmtree(path)
            elif path.exists():
                path.unlink()
        context.mkdir(parents=True)
        definition = image_definition(package)
        (context / "Dockerfile").write_bytes(definition)
        for item in package["payload_entries"]:
            source = Path(manifest_owner["root"]) / item["path"]
            destination = context / item["path"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(source.read_bytes())
            if source.stat().st_mode & 0o111:
                destination.chmod(source.stat().st_mode)
        image_reference = f"parity-acceptance:{index}-{hashlib.sha256(str(evidence).encode()).hexdigest()[:12]}"
        build = build_image_classic(
            context_path=context,
            definition_path=context / "Dockerfile",
            output_archive=archive,
            output_layout=layout,
            evidence_root=evidence,
            execution_id=f"oci-build-{index}",
            acceptance_run_id=data["acceptance_run"]["id"],
            parent_execution_id="driver",
            environment={"PATH": "/usr/bin:/bin"},
            image_reference=image_reference,
            image_id=container["image_id"],
            source_commit=data["evaluation_commit"],
            source_tree_digest=data["baseline_catalog"]["source_tree_digest"],
        )
        context_archive = evidence / f"oci-context-{index}.tar"
        context_members = {}
        declared_context = []
        for entry in build["context_entries"]:
            path = entry["path"]
            kind = entry["type"]
            declared = {"path": path, "type": kind, "license": "Apache-2.0", "reviewer": "test"}
            if kind == "file":
                content = (context / path).read_bytes()
                context_members[path] = ("file", content, entry["mode"])
                declared["digest"] = "sha256:" + hashlib.sha256(content).hexdigest()
            elif kind == "directory":
                context_members[path] = ("directory", entry["mode"])
                declared["digest"] = _digest({"type": "directory", "path": path})
            elif kind == "symlink":
                target = entry["target"]
                context_members[path] = ("symlink", target)
                declared["target"] = target
                declared["digest"] = _digest({"type": "symlink", "path": path, "target": target})
            else:
                raise ValueError(f"unsupported fixture context entry type: {kind}")
            declared_context.append(declared)
        context_archive.write_bytes(_tar_bytes(context_members))
        container.update(
            build_execution=build,
            image_reference=image_reference,
            oci_archive_path=str(archive),
            context_path=str(context_archive),
            context_digest="sha256:" + hashlib.sha256(context_archive.read_bytes()).hexdigest(),
            context_entries=declared_context,
            oci_layout_path=build["oci_layout_path"],
            oci_index_digest=build["oci_index_digest"],
            image_digest=build["image_manifest_digest"],
            config_digest=build["image_config_digest"],
            layer_digests=build["layer_digests"],
            diff_ids=build["diff_ids"],
            package_digest=package["package_digest"],
            base_payload_entries=[],
        )
        container.pop("base_oci_layout_path", None)
        container.pop("oci_manifest_path", None)
    _materialize_driver_image(data)


def _new_repository(data):
    temporary = tempfile.TemporaryDirectory(prefix="parity-mini-")
    REPOSITORY_TEMPS.append(temporary)
    root = Path(temporary.name)
    root.chmod(0o755)
    _test_git(root, "init", "-q")
    _test_git(root, "config", "user.name", "Parity Test")
    _test_git(root, "config", "user.email", "parity@example.invalid")
    for directory in ("includes", "example_prompts", "src/apps/probe", "build", "src", "configs", "scripts"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    (root / "probe.c").write_text("int probe(void) { return 0; }\n")
    (root / "build/build.sh").write_text(
        "#!/bin/sh\nset -eu\nexport PYTHONPATH=\"$PWD\"\nexport PYTHONDONTWRITEBYTECODE=1\n"
        "exec /usr/bin/python3 \"$PWD/scripts/rocm_acceptance.py\" \"$ACCEPTANCE_PRODUCTION_MANIFEST\"\n"
    )
    for name in ("rocm_acceptance.py", "rocm_execution.py", "rocm_binary_evidence.py"):
        (root / "scripts" / name).write_bytes(Path(__file__).parents[1].joinpath(name).read_bytes())
    (root / "build/fixture_package_worker.py").write_bytes(Path(__file__).with_name("fixture_package_worker.py").read_bytes())
    (root / "build/fixture_wheel_worker.py").write_bytes(Path(__file__).with_name("fixture_wheel_worker.py").read_bytes())
    for backend in ("amd", "nvidia"):
        (root / f"src/probe_{backend}.s").write_text(
            '.section .note.deepstream,"a",@note\n.balign 4\n'
            f'.long 11\n.long {len(backend)}\n.long 1\n'
            '.ascii "DEEPSTREAM\\0"\n.byte 0\n'
            f'.ascii "{backend}"\n.balign 4\n'
            '.section .text\n'
            f'.globl ds_gpu_backend_{backend}\n.type ds_gpu_backend_{backend},@function\n'
            f'ds_gpu_backend_{backend}:\nxor %eax, %eax\nret\n'
            f'.size ds_gpu_backend_{backend}, .-ds_gpu_backend_{backend}\n'
        )
        (root / f"src/probe_{backend}_linked.s").write_text(
            (root / f"src/probe_{backend}.s").read_text().replace(f".size ds_gpu_backend_{backend}, .-ds_gpu_backend_{backend}\n", "")
        )
        (root / f"src/app_{backend}.s").write_text(
            '.section .note.deepstream,"a",@note\n.balign 4\n'
            f'.long 11\n.long {len(backend)}\n.long 1\n'
            '.ascii "DEEPSTREAM\\0"\n.byte 0\n'
            f'.ascii "{backend}"\n.balign 4\n'
            '.section .text\n'
            f'.globl ds_gpu_backend_{backend}\n.type ds_gpu_backend_{backend},@function\n'
            f'ds_gpu_backend_{backend}:\nxor %eax, %eax\nret\n'
            '.globl _start\n_start:\n'
            'mov $1, %rax\nmov $1, %rdi\nlea message(%rip), %rsi\nmov $message_end-message, %rdx\nsyscall\n'
            'mov $35, %rax\nlea duration(%rip), %rdi\nxor %rsi, %rsi\nsyscall\n'
            'mov $60, %rax\nxor %rdi, %rdi\nsyscall\n'
            f'message: .ascii "{assembly_stage_json()}"\nmessage_end:\n'
            'duration: .quad 0, 500000000\n'
        )
        (root / f"configs/source4-{backend}.txt").write_bytes(source4_config(backend))
    (root / "includes/probe.h").write_text(
        "#define NVDSINFER_MAX_DIMS 8\n"
        "struct NvDsInferDims { int numDims; int d[NVDSINFER_MAX_DIMS]; };\n"
        "struct LifecycleApi { LifecycleApi(); virtual ~LifecycleApi(); virtual int work() const = 0; };\n"
        "enum NvDsInferDataType { FLOAT = 0, HALF = 1 };\n"
        "template<typename T> T probe_identity(T value);\n"
        "int probe(void);\n"
    )
    (root / "includes/inline_loader.h").write_text(
        "extern void *dlopen(const char *, int);\n"
        "inline void *load_inline(void) { return dlopen(\"libprobe.so\", 0); }\n"
    )
    (root / "Dockerfile").write_bytes(image_definition(data["package_records"][0]))
    (root / "example_prompts/probe.md").write_text("probe workflow\n")
    (root / "src/apps/probe/Makefile").write_text("all:\n\ttrue\n")
    (root / "src/factory.c").write_text("#define GST_ELEMENT_REGISTER(name) void register_##name(void) {}\nGST_ELEMENT_REGISTER(probe);\n")
    (root / "src/dynamic.c").write_text("extern void *dlopen(const char *, int);\nvoid load_literal(void) { dlopen(\"libprobe.so\", 0); }\n")
    (root / "src/computed.c").write_text(
        'extern const char *g_strdup_printf(const char *, ...);\n'
        'extern int gst_element_register(void *, const char *, int, int);\n'
        'void register_computed(void *plugin, const char *codec) {\n'
        '  char *type_name = (char *)g_strdup_printf("v4l2%senc", codec);\n'
        '  gst_element_register(plugin, type_name, 0, 0);\n'
        '}\n'
    )
    (root / "src/dynamic_config.c").write_text(
        'extern void *dlopen(const char *, int);\n'
        'struct Broker { const char *protoLib; };\n'
        'void load(struct Broker *self) { dlopen(self->protoLib, 0); }\n'
    )
    (root / "deepstream_libraries/object_detection").mkdir(parents=True, exist_ok=True)
    (root / "deepstream_libraries/object_detection/model_inference.py").write_text(
        "import urllib.request\n"
        "url = 'https://example.invalid/' 'model.onnx'\n"
        "urllib.request.urlretrieve(url)\n"
    )
    (root / "src/fetch.cmake").write_text(
        "FetchContent_Declare(\n"
        "  repo-demo\n"
        "  GIT_REPOSITORY https://example.invalid/repo.git\n"
        f"  GIT_TAG {'2' * 40}\n"
        ")\n"
    )
    (root / "build/image.sh").write_text("docker build -t probe/image:1 .\n")
    (root / "build/models.txt").write_text("https://example.invalid/probe.deb\n")
    (root / "build/amd-models.txt").write_text("https://example.invalid/amd-samples.deb\n")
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
    mirror_temporary = tempfile.TemporaryDirectory(prefix="parity-dependency-source-")
    REPOSITORY_TEMPS.append(mirror_temporary)
    mirror_source = Path(mirror_temporary.name)
    _test_git(mirror_source, "init", "-q")
    _test_git(mirror_source, "config", "user.name", "Parity Test")
    _test_git(mirror_source, "config", "user.email", "parity@example.invalid")
    (mirror_source / "dependency.c").write_text("int dependency(void) { return 0; }\n")
    (mirror_source / "LICENSE").write_text("Apache-2.0\n")
    _test_git(mirror_source, "add", ".")
    _test_git(mirror_source, "commit", "-q", "-m", "dependency source")
    revision = _test_git(mirror_source, "rev-parse", "HEAD")
    mirror = _evidence_root(data) / "dependency-mirror.git"
    _test_git(mirror_source, "clone", "--bare", "-q", str(mirror_source), str(mirror))
    _test_git(mirror, "config", "remote.origin.url", "https://example.invalid/repo.git")
    (root / "src/fetch.cmake").write_text((root / "src/fetch.cmake").read_text().replace("2" * 40, revision))
    (nested / "src/fetch.cmake").write_text((nested / "src/fetch.cmake").read_text().replace("2" * 40, revision))
    _test_git(nested, "add", "src/fetch.cmake")
    _test_git(nested, "commit", "-q", "-m", "pin dependency mirror")
    nested_revision = _test_git(nested, "rev-parse", "HEAD")
    _test_git(root, "add", "src/fetch.cmake")
    _test_git(root, "update-index", "--add", "--cacheinfo", f"160000,{nested_revision},vendor/probe")
    _test_git(root, "commit", "-q", "-m", "pin dependency mirror")
    license_path = _evidence_root(data) / "dependency-license.txt"
    license_path.write_text("Apache-2.0\n")
    data["acceptance_run"]["dependency_locks"] = {
        "src/fetch.cmake:repo-demo": {
            "repository": "https://example.invalid/repo.git",
            "revision": revision,
            "mirror_path": str(mirror),
            "mirror_digest": _digest(snapshot_tree(mirror)["entries"]),
            "mirror_type": "bare-git",
            "tree_id": _test_git(mirror, "rev-parse", f"{revision}^{{tree}}"),
            "checkout_digest": _source_tree_digest(_repository_entries(mirror, revision)),
            "license_path": str(license_path),
            "license_member": "LICENSE",
            "license_evidence": "sha256:" + hashlib.sha256(license_path.read_bytes()).hexdigest(),
        }
    }
    data["acceptance_run"]["dependency_locks"]["vendor/probe/src/fetch.cmake:repo-demo"] = copy.deepcopy(
        data["acceptance_run"]["dependency_locks"]["src/fetch.cmake:repo-demo"]
    )
    records = _source_inventory(
        root,
        _test_git(root, "rev-parse", "HEAD"),
        data["acceptance_run"]["gitlink_roots"],
        data["baseline_catalog"]["owner_rules"],
        data["acceptance_run"].get("offline_assets", {}),
        data["acceptance_run"]["inventory_frontend"],
        data["acceptance_run"].get("dependency_locks", {}),
        data["acceptance_run"].get("resolved_urls", {}),
        data["acceptance_run"]["runtime_inventory_resolutions"],
    )
    data["baseline_catalog"]["records"] = records
    for component in _iter_leaves(data["components"]):
        for behavior in component["behaviors"]:
            inventory_ids = sorted(
                record["id"] for record in records
                if record["component_id"] == component["id"] and record["behavior_id"] == behavior["id"]
            )
            behavior["inventory_ids"] = inventory_ids
            catalog_behavior = next(
                item for item in data["baseline_catalog"]["behaviors"]
                if item["component_id"] == component["id"] and item["behavior_id"] == behavior["id"]
            )
            catalog_behavior["inventory_ids"] = inventory_ids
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
    amd_source4 = next(record for record in records if record["id"] == data["baseline_catalog"]["canonical_acceptance"]["amd_source4_inventory_id"])
    data["baseline_catalog"]["canonical_acceptance"]["amd_configuration_bytes_digest"] = amd_source4["digest"]
    for reference in data["baseline_runs"]:
        reference["configuration_bytes_digest"] = amd_source4["digest"] if reference["backend"] == "amd" else source4["digest"]
    for component in _iter_leaves(data["components"]):
        for run in component["validation_runs"]:
            run["configuration_bytes_digest"] = amd_source4["digest"] if run["backend"] == "amd" else source4["digest"]
    data["container_records"] = [
        {
            "image_id": record["id"],
            "context_digest": record["digest"],
            "definition_inventory_id": "container-definition/Dockerfile",
            "definition_digest": next(item["digest"] for item in records if item["id"] == "container-definition/Dockerfile"),
            "base_inventory_id": next(item["id"] for item in records if item["category"] == "container-base"),
            "base_reference_digest": next(item["digest"] for item in records if item["category"] == "container-base"),
            "base_image_digest": next(item["digest"] for item in records if item["category"] == "container-base"),
            "image_digest": "sha256:" + "1" * 64,
            "validation_run_id": "amd-end-to-end",
            "backend": "amd",
        }
        for record in records if record["category"] == "container-image"
    ]
    _refresh_asset_documents(data)
    _write_catalog_template(data, root)
    _test_git(root, "add", CATALOG_RELPATH)
    _test_git(root, "commit", "-q", "-m", "parity fixture")
    (root / "vendor/probe").mkdir(parents=True, exist_ok=True)
    for path in (root, *root.rglob("*")):
        if path.is_symlink():
            continue
        if path.is_dir():
            path.chmod(0o755)
        else:
            path.chmod(0o755 if path.stat().st_mode & 0o111 else 0o644)
    _materialize_installs(data)
    commit = _test_git(root, "rev-parse", "HEAD")
    _bind_commit(data, commit)
    data["baseline_catalog"]["source_tree_digest"] = _source_tree_digest(_repository_entries(root, commit))
    for record in data["build_records"]:
        record["source_digest"] = data["baseline_catalog"]["source_tree_digest"]
    refresh_acceptance(data)
    _materialize_container_manifests(data)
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
    if profile == "detector":
        item["comparison_protocol"] = {"detector_iou_threshold": 0.5, "detector_confidence_threshold": 0.25}
        record["comparison_protocol"] = copy.deepcopy(item["comparison_protocol"])
    elif profile == "tracker":
        item["comparison_protocol"] = {"tracker_iou_threshold": 0.5}
        record["comparison_protocol"] = copy.deepcopy(item["comparison_protocol"])
    if classes is not None:
        item["numerical_classes"] = classes
        record["numerical_classes"] = classes
    for key, value in fields.items():
        item[key] = value
        record[key] = value
    refresh_catalog(data)
    data["numerical_samples"] = {}
    _register_numerical_sample(data, raw_evidence(profile))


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
            "inventory_ids": item.get("inventory_ids", []),
            "semantic_input_keys": item["semantic_input_keys"],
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
    computed = compute_metric(
        "tensor", "elementwise-error", "per-element", sample,
        {**policy, "binding_datatype": "FP32", "nan_inf_policy": "error"},
    )
    oracle = {
        "metric": "elementwise-error",
        "scope": "per-element",
        "aggregation": policy["aggregation"],
        "units": policy["units"],
        "binding_datatype": "FP32",
        "comparator": policy["comparator"],
        "comparator_version": policy["comparator_version"],
        "reference_run_id": "cuda-reference",
        "reference_digest": CUDA_REFERENCE_RESULT_DIGEST,
        "sample_count": computed["sample_count"],
        "threshold": threshold,
        "policy": {key: policy[key] for key in ("name", "version", "digest")},
        "policy_threshold": copy.deepcopy(policy["threshold"]),
        "measured": {
            "validation_run_id": "amd-unit",
            "test_id": "test",
            "value": computed["value"],
            "sample_count": computed["sample_count"],
            "scope_values": computed["scope_values"],
            "classifications": computed["classifications"],
            "raw_digest": _digest(sample),
            "result_digest": AMD_TEST_RESULT_DIGEST,
        },
        "nan_inf_policy": "error",
    }
    set_oracle_coverage(oracle, "tensor", sample, computed, {}, policy)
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
    for backend in ("amd", "nvidia"):
        node["installed_artifacts"][backend].append(SOURCE4_CONFIG_PATH)
        manifest = next(item for item in data["install_manifests"] if item["backend"] == backend)
        manifest["artifacts"].append({
            "path": SOURCE4_CONFIG_PATH,
            "digest": DIGEST,
            "component_id": "probe",
            "file_type": "config",
        })
        build = next(item for item in data["build_records"] if item["backend"] == backend)
        build["artifact_digests"][SOURCE4_CONFIG_PATH] = DIGEST
        package = next(item for item in data["package_records"] if item["backend"] == backend)
        package["artifacts"].append({"path": SOURCE4_CONFIG_PATH, "digest": DIGEST, "component_id": "probe"})
        package["payload_entries"].append({"path": SOURCE4_CONFIG_PATH, "digest": DIGEST})
        node["installed_artifacts"][backend].append(SOURCE4_APP_PATH)
        manifest["artifacts"].append({
            "path": SOURCE4_APP_PATH,
            "digest": DIGEST,
            "component_id": "probe",
            "file_type": "elf",
            "backend_note": backend,
            "backend_symbol": f"ds_gpu_backend_{backend}",
        })
        build["artifact_digests"][SOURCE4_APP_PATH] = DIGEST
        build["dependency_free_artifacts"].append(SOURCE4_APP_PATH)
        build["dependency_free_evidence"][SOURCE4_APP_PATH] = DIGEST
        package["artifacts"].append({"path": SOURCE4_APP_PATH, "digest": DIGEST, "component_id": "probe"})
        package["payload_entries"].append({"path": SOURCE4_APP_PATH, "digest": DIGEST})
        for entry in package_metadata_entries():
            path = entry["path"]
            if path in build["artifact_digests"]:
                continue
            node["installed_artifacts"][backend].append(path)
            manifest["artifacts"].append({
                "path": path,
                "digest": entry["digest"],
                "component_id": "probe",
                "file_type": "package-metadata",
            })
            build["artifact_digests"][path] = entry["digest"]
            package["artifacts"].append({"path": path, "digest": entry["digest"], "component_id": "probe"})
            package["payload_entries"].append({"path": path, "digest": entry["digest"]})
    behavior = node["behaviors"][0]
    behavior["kind"] = "workflow"
    behavior["stress_required"] = True
    catalog_behavior = data["baseline_catalog"]["behaviors"][0]
    catalog_behavior["kind"] = "workflow"
    catalog_behavior["stress_required"] = True
    refresh_catalog(data)
    for reference in data["baseline_runs"]:
        reference["performance"] = baseline_performance(30)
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
            run["artifact_digests"][SOURCE4_CONFIG_PATH] = DIGEST
            run["artifact_digests"][SOURCE4_APP_PATH] = DIGEST
            runs.append(run)
    node["validation_runs"] = runs
    refresh_acceptance(data)
    _new_repository(data)


def test_valid_full_parity():
    data = ledger()
    make_full_acceptance(data)
    validate_ledger(data, full_parity=True)


def test_noop_driver_cannot_use_pre_materialized_artifacts():
    data = ledger()
    make_full_acceptance(data)
    repository = Path(data["acceptance_run"]["repository_root"])
    driver_path = repository / "build/build.sh"
    original_driver = driver_path.read_bytes()
    driver_path.write_text("#!/bin/sh\nexit 0\n")
    subprocess.run(["bash", "build/build.sh"], cwd=repository, check=True)
    driver_path.write_bytes(original_driver)
    input_document = json.loads(Path(data["acceptance_run"]["production_manifest_path"]).read_text())
    Path(input_document["production_path"]).unlink()
    with pytest.raises(ParityError, match="missing evidence file"):
        validate_ledger(data, full_parity=True)


def test_generated_file_coverage_rejects_non_tmp_reference():
    data = ledger()
    make_full_acceptance(data)
    temporary = tempfile.TemporaryDirectory(prefix="parity-non-tmp-", dir="/var/tmp")
    REPOSITORY_TEMPS.append(temporary)
    run = next(run for run in data["components"][0]["validation_runs"] if run["run_id"] == "amd-end-to-end")
    evidence = run["stage_evidence"]
    source = Path(evidence["path"])
    relocated = Path(temporary.name) / "stage.json"
    shutil.copy2(source, relocated)
    evidence["path"] = str(relocated)
    Path(data["acceptance_run"]["populated_ledger_path"]).write_bytes(json.dumps(data, sort_keys=True, separators=(",", ":")).encode())
    with pytest.raises(ParityError, match="unmanifested generated evidence reference"):
        validate_ledger(data, full_parity=True)


def test_production_method_outside_driver_is_rejected():
    data = ledger()
    make_full_acceptance(data)
    acceptance = data["acceptance_run"]
    input_document = json.loads(Path(acceptance["production_manifest_path"]).read_text())
    production_path = Path(input_document["production_path"])
    production = json.loads(production_path.read_text())
    method = production["methods"][-1]
    execution = method["execution"]
    delta = 10_000_000_000
    for kind in ("invocation", "terminal"):
        path = Path(execution[f"{kind}_path"])
        envelope = json.loads(path.read_text())
        for field in ("started_wall_ns", "started_monotonic_ns", "ended_wall_ns", "ended_monotonic_ns"):
            if field in envelope:
                envelope[field] += delta
        envelope["record_digest"] = _digest({key: value for key, value in envelope.items() if key != "record_digest"})
        path.write_bytes(json.dumps(envelope, sort_keys=True, separators=(",", ":")).encode())
        execution[f"{kind}_digest"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
        method[f"{kind}_digest"] = envelope["record_digest"]
    method["record_digest"] = _digest({key: value for key, value in method.items() if key != "record_digest"})
    production["record_digest"] = _digest({key: value for key, value in production.items() if key != "record_digest"})
    production_path.write_bytes(json.dumps(production, sort_keys=True, separators=(",", ":")).encode())
    for record in [*data["build_records"], *data["package_records"]]:
        if record["execution"]["execution_id"] == execution["execution_id"]:
            record["execution"] = copy.deepcopy(execution)
    _refresh_detached_ledger(data)
    with pytest.raises(ParityError, match="outside parent execution interval"):
        validate_ledger(data, full_parity=True)


def test_generated_file_manifest_rejects_empty_missing_and_unlisted_evidence():
    data = ledger()
    make_full_acceptance(data)
    acceptance = data["acceptance_run"]
    manifest_path = Path(acceptance["generated_file_manifest_path"])
    original = manifest_path.read_bytes()
    def sync_ledger():
        Path(acceptance["populated_ledger_path"]).write_bytes(json.dumps(data, sort_keys=True, separators=(",", ":")).encode())
    document = json.loads(original)
    document["entries"] = []
    manifest_path.write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
    acceptance["generated_file_manifest_digest"] = "sha256:" + hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    sync_ledger()
    with pytest.raises(ParityError, match="generated-file manifest must not be empty"):
        validate_ledger(data, full_parity=True)

    document = json.loads(original)
    document["entries"].pop()
    manifest_path.write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
    acceptance["generated_file_manifest_digest"] = "sha256:" + hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    sync_ledger()
    with pytest.raises(ParityError, match="generated-file coverage mismatch"):
        validate_ledger(data, full_parity=True)

    manifest_path.write_bytes(original)
    acceptance["generated_file_manifest_digest"] = "sha256:" + hashlib.sha256(original).hexdigest()
    unlisted = _evidence_root(data).parent / "unlisted-evidence.json"
    unlisted.write_text("{}")
    acceptance["driver_image"]["unlisted_evidence_path"] = str(unlisted)
    sync_ledger()
    with pytest.raises(ParityError, match="unmanifested generated evidence reference"):
        validate_ledger(data, full_parity=True)

    acceptance["driver_image"].pop("unlisted_evidence_path")
    acceptance["generated_file_manifest_path"] = str(Path(acceptance["repository_root"]) / "generated-files.json")
    sync_ledger()
    with pytest.raises(ParityError, match="generated-file manifest must be detached"):
        validate_ledger(data, full_parity=True)


def test_official_source4_configuration_matches():
    result = canonicalize_pair(
        SOURCE4_CONFIG_PATH,
        source4_configuration_files("amd"),
        SOURCE4_CONFIG_PATH,
        source4_configuration_files("nvidia"),
        configuration_mappings(),
    )
    contract = catalog()["canonical_acceptance"]["required_stage_contract"]
    for group, keys in contract.items():
        assert set(keys).issubset(result["semantic"][group])


def test_source4_topology_rejects_wrong_source_count():
    files = source4_configuration_files("amd")
    files[SOURCE4_CONFIG_PATH] = files[SOURCE4_CONFIG_PATH].replace(b"num-sources=4", b"num-sources=1")
    result = canonicalize_configuration(SOURCE4_CONFIG_PATH, files, "amd", configuration_mappings())
    with pytest.raises(ParityError, match="canonical source4 topology mismatch for source0:num-sources"):
        _check_source4_topology(result["semantic"])


def test_source4_stage_removals_are_rejected():
    for group in ("source0", "primary-gie", "secondary-gie0", "secondary-gie1", "tracker", "tiled-display"):
        root = source4_config("nvidia").decode()
        modified = re.sub(rf"(?ms)^\[{re.escape(group)}\]\n.*?(?=^\[|\Z)", "", root)
        assert modified != root
        files = {**source4_configuration_files("nvidia"), SOURCE4_CONFIG_PATH: modified.encode()}
        with pytest.raises(ValueError):
            canonicalize_pair(
                SOURCE4_CONFIG_PATH,
                files,
                SOURCE4_CONFIG_PATH,
                source4_configuration_files("nvidia"),
                configuration_mappings(),
            )


def test_source4_rejects_partial_source_lineage():
    data = ledger()
    make_full_acceptance(data)
    run = next(run for run in data["components"][0]["validation_runs"] if run["run_id"] == "amd-end-to-end")
    stages_path = Path(run["stage_evidence"]["path"])
    stage_mtime_ns = stages_path.stat().st_mtime_ns
    document = json.loads(stages_path.read_text())
    document["stages"]["pgie"]["objects"].pop()
    document["stages"]["pgie"]["detections"] -= 1
    output_path = Path(run["execution"]["invocation_path"])
    invocation = json.loads(output_path.read_text())
    stdout_path = Path(invocation["stdout_path"])
    stdout_path.write_bytes(json.dumps(document["stages"], sort_keys=True, separators=(",", ":")).encode() + b"\n")
    document["result_digest"] = "sha256:" + hashlib.sha256(stdout_path.read_bytes()).hexdigest()
    stages_path.write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
    os.utime(stages_path, ns=(stage_mtime_ns, stage_mtime_ns))
    run["stage_evidence"]["digest"] = "sha256:" + hashlib.sha256(stages_path.read_bytes()).hexdigest()
    terminal_path = Path(run["execution"]["terminal_path"])
    terminal = json.loads(terminal_path.read_text())
    terminal["stdout_digest"] = document["result_digest"]
    terminal["record_digest"] = _digest({key: value for key, value in terminal.items() if key != "record_digest"})
    terminal_path.write_bytes(json.dumps(terminal, sort_keys=True, separators=(",", ":")).encode())
    run["execution"]["terminal_digest"] = "sha256:" + hashlib.sha256(terminal_path.read_bytes()).hexdigest()
    with pytest.raises(ParityError, match="PGIE object/source mismatch"):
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
    node["validation_runs"] = [
        run for run in node["validation_runs"]
        if run["backend"] != "nvidia" or run["kind"] != "integration"
    ]
    refresh_acceptance(data)
    with pytest.raises(ParityError, match="missing nvidia integration evidence"):
        validate_ledger(data)


def test_failed_current_evidence_blocks_even_when_kind_is_not_required():
    data = ledger()
    mark_passing(data)
    data["components"][0]["validation_runs"] = [
        validation_run("integration", "failed")
        if run["backend"] == "amd" and run["kind"] == "integration" else run
        for run in data["components"][0]["validation_runs"]
    ]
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
        inventory_ids=[],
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


def relaxed_tensor_ledger():
    data = ledger()
    mark_passing(data)
    set_numerical_profile(data, "tensor")
    item = data["components"][0]["behaviors"][0]
    item["oracles"] = [make_oracle({"atol": 0.01})]
    refresh_acceptance(data)
    return data


def test_relaxation_requires_physical_distribution_document():
    data = relaxed_tensor_ledger()
    data["distribution_evidence"] = {}
    with pytest.raises(ParityError, match="unresolved raw evidence for relaxation distribution"):
        validate_ledger(data)


def test_relaxation_distribution_statistics_are_recomputed():
    data = relaxed_tensor_ledger()
    oracle = data["components"][0]["behaviors"][0]["oracles"][0]
    approval = oracle["relaxation_approval"]
    document = copy.deepcopy(data["distribution_evidence"][approval["distributional_evidence"]])
    document["statistics"]["max"] += 1
    digest = _digest(document)
    data["distribution_evidence"][digest] = document
    approval["distributional_evidence"] = digest
    path = Path(data["components"][0]["validation_runs"][0]["evidence_root"]) / document["evidence_path"]
    path.write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
    with pytest.raises(ParityError, match="distribution statistic max mismatch"):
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
    with pytest.raises(ParityError, match="package group payload mismatch"):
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
    data["package_records"][0]["payload_entries"] = [
        {"path": "restricted.bin", "digest": DIGEST},
        *({"path": entry["path"], "digest": entry["digest"]} for entry in package_metadata_entries()),
    ]
    refresh_acceptance(data)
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
    other["behaviors"][0]["inventory_ids"] = []
    other["validation_runs"] = [run for run in other["validation_runs"] if run["kind"] == "unit"]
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
    for run in other["validation_runs"]:
        if run["backend"] == "amd":
            rejection = run["test_results"][0]["rejection"]
            rejection["configuration_digest"] = run["configuration_digest"]
            rejection["diagnostic"] = f"{run['test_results'][0]['test_id']} --reject"
    with pytest.raises(ParityError, match="NVIDIA-only AMD runtime dependency"):
        validate_ledger(data)


def test_negative_rejection_requires_matching_output():
    data = ledger()
    mark_passing(data)
    test = data["components"][0]["validation_runs"][0]["test_results"][0]
    test["evidence_role"] = "negative"
    test["rejection"] = {"behavior_id": "probe/artifact", "configuration_digest": DIGEST, "diagnostic": "specific unsupported-format rejection"}
    refresh_acceptance(data)
    test["rejection"]["configuration_digest"] = data["components"][0]["validation_runs"][0]["configuration_digest"]
    test["rejection"]["diagnostic"] = "specific unsupported-format rejection"
    with pytest.raises(ParityError, match="negative rejection diagnostic mismatch"):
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
    refresh_acceptance(data)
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
    dependent["behaviors"][0]["inventory_ids"] = []
    dependent["validation_runs"] = [run for run in dependent["validation_runs"] if run["kind"] == "unit"]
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


def _wheel_fixture(backend, native=False, requires=(), name="py", version=None, tag=None, native_content=None):
    version = version or f"1+{backend}"
    tag = tag or ("cp312-cp312-linux_x86_64" if native else "py3-none-any")
    distribution = re.sub(r"[-_.]+", "_", name)
    dist_info = f"{distribution}-{version}.dist-info"
    requirement_metadata = "".join(f"Requires-Dist: {requirement}\n" for requirement in requires)
    members = {
        f"{distribution}/__init__.py": b"",
        f"{dist_info}/METADATA": f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n{requirement_metadata}".encode(),
        f"{dist_info}/WHEEL": f"Wheel-Version: 1.0\nGenerator: parity-fixture\nRoot-Is-Purelib: {'false' if native else 'true'}\nTag: {tag}\n".encode(),
    }
    if native:
        members["lib/ext.so"] = native_content if native_content is not None else _elf_fixture(backend)
    record_path = f"{dist_info}/RECORD"
    rows = []
    for path, content in members.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).rstrip(b"=").decode()
        rows.append(f"{path},sha256={digest},{len(content)}")
    rows.append(f"{record_path},,")
    members[record_path] = ("\n".join(rows) + "\n").encode()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path, content in members.items():
            info = zipfile.ZipInfo(path, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, content)
    return buffer.getvalue()


def add_wheelhouse_wheel(data, name, version, requires=(), native=False):
    backend = "amd"
    distribution = re.sub(r"[-_.]+", "_", name)
    tag = "cp312-cp312-linux_x86_64" if native else "py3-none-any"
    artifact_path = f"{distribution}-{version}-{tag}.whl"
    manifest = next(item for item in data["install_manifests"] if item["backend"] == backend)
    path = Path(manifest["root"]) / artifact_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_wheel_fixture(backend, native=native, requires=requires, name=name, version=version, tag=tag))
    digest = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    data["components"][0]["installed_artifacts"][backend].append(artifact_path)
    artifact = {
        "path": artifact_path,
        "digest": digest,
        "component_id": "probe",
        "file_type": "wheel",
        "origin": "third-party",
        "wheel_name": name,
        "wheel_version": version,
        "wheel_tags": [tag],
        "requires_dist": list(requires),
        "native_members": [],
    }
    manifest["artifacts"].append(artifact)
    build = next(record for record in data["build_records"] if record["backend"] == backend)
    build["artifact_digests"][artifact_path] = digest
    package = next(record for record in data["package_records"] if record["backend"] == backend)
    package["artifacts"].append({"path": artifact_path, "digest": digest, "component_id": "probe"})
    package["payload_entries"].append({"path": artifact_path, "digest": digest})
    data["acceptance_run"].setdefault("wheelhouse", {})[name] = {
        "backend": backend,
        "artifact_path": artifact_path,
        "path": str(path),
        "digest": digest,
        "uri": f"https://example.invalid/{artifact_path}",
        "license": "MIT",
        "reviewer": "test",
    }
    return artifact


def rename_backend_artifact(data, backend, old_path, new_path, native_wheel=False):
    node = data["components"][0]
    node["installed_artifacts"][backend] = [new_path if path == old_path else path for path in node["installed_artifacts"][backend]]
    manifest = next(item for item in data["install_manifests"] if item["backend"] == backend)
    for artifact in manifest["artifacts"]:
        if artifact["path"] == old_path:
            artifact["path"] = new_path
            artifact["file_type"] = "wheel" if new_path.endswith(".whl") else "elf"
            if artifact["file_type"] == "wheel":
                artifact.pop("backend_note", None)
                artifact.pop("backend_symbol", None)
                native_digest = "sha256:" + hashlib.sha256(_elf_fixture(backend)).hexdigest()
                artifact.update(
                    wheel_name="py",
                    wheel_version=f"1+{backend}",
                    wheel_tags=["cp312-cp312-linux_x86_64" if native_wheel else "py3-none-any"],
                    requires_dist=[],
                    native_members=[{
                        "path": "lib/ext.so", "digest": native_digest,
                        "backend_note": backend, "backend_symbol": f"ds_gpu_backend_{backend}",
                        "elf_needed": [], "rpath": [], "runpath": [],
                    }] if native_wheel else [],
                )
    for record in data["build_records"]:
        if record["backend"] == backend and old_path in record["artifact_digests"]:
            record["artifact_digests"][new_path] = record["artifact_digests"].pop(old_path)
        if record["backend"] == backend and old_path in record["dependency_free_artifacts"]:
            if new_path.endswith(".whl"):
                record["dependency_free_artifacts"] = [path for path in record["dependency_free_artifacts"] if path != old_path]
                record["dependency_free_evidence"].pop(old_path, None)
                if native_wheel:
                    owner = f"{new_path}:lib/ext.so"
                    record["dependency_free_artifacts"].append(owner)
                    record["dependency_free_evidence"][owner] = DIGEST
            else:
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
        if new_path.endswith(".whl"):
            new_file.write_bytes(_wheel_fixture(backend, native_wheel))
            old_file.unlink()
        else:
            old_file.rename(new_file)
        digest = "sha256:" + hashlib.sha256(new_file.read_bytes()).hexdigest()
        for artifact in manifest["artifacts"]:
            if artifact["path"] == new_path:
                artifact["digest"] = digest
        for record in data["build_records"]:
            if record["backend"] == backend and new_path in record["artifact_digests"]:
                record["artifact_digests"][new_path] = digest
        for package in data["package_records"]:
            if package["backend"] != backend:
                continue
            for collection in ("artifacts", "payload_entries"):
                for item in package[collection]:
                    if item["path"] == new_path:
                        item["digest"] = digest
        for run in node["validation_runs"]:
            if run["backend"] == backend and new_path in run["artifact_digests"]:
                run["artifact_digests"][new_path] = digest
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
    leaf["behaviors"][0]["inventory_ids"] = []
    leaf["validation_runs"] = [run for run in leaf["validation_runs"] if run["kind"] == "unit"]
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


def metric_oracle(profile, metric, scope, item, sample=None):
    datatype = "UINT8" if profile in {"image", "segmentation", "codec"} else "FP32"
    policy = numerical_policy(profile, metric, datatype, item)
    sample = raw_evidence(profile) if sample is None else sample
    computed = compute_metric(
        profile, metric, scope, sample,
        {
            **item,
            **policy,
            **policy.get("comparison_protocol", {}),
            "binding_datatype": datatype,
            "nan_inf_policy": "error",
        },
    )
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
        sample_count=computed["sample_count"],
    )
    oracle["measured"].update(
        value=computed["value"],
        sample_count=computed["sample_count"],
        scope_values=computed["scope_values"],
        classifications=computed["classifications"],
        raw_digest=_digest(sample),
    )
    set_oracle_coverage(oracle, profile, sample, computed, item, policy)
    if metric == "ID-switches-relative-increase":
        oracle["tracker_counts"] = computed["counts"]
    oracle.pop("relaxation_approval", None)
    return oracle


def test_recursive_physical_wheelhouse_closure_passes():
    data = ledger()
    make_full_acceptance(data)
    add_wheelhouse_wheel(data, "leaf", "2+amd")
    add_wheelhouse_wheel(data, "dep", "1+amd", ["leaf==2+amd"])
    add_wheelhouse_wheel(data, "py", "1+amd", ["dep==1+amd"])
    refresh_acceptance(data)
    _materialize_container_manifests(data)
    _refresh_repository_metadata(data)
    validate_ledger(data, full_parity=True)
    del data["acceptance_run"]["wheelhouse"]["leaf"]
    with pytest.raises(ParityError, match="missing wheelhouse dependency leaf"):
        validate_ledger(data, full_parity=True)


def test_third_party_native_wheel_does_not_require_deepstream_notes():
    data = ledger()
    make_full_acceptance(data)
    backend = "amd"
    wheel_path = "py-1+amd-cp312-cp312-linux_x86_64.whl"
    rename_backend_artifact(data, backend, "libprobe.so", wheel_path, native_wheel=True)
    manifest = next(item for item in data["install_manifests"] if item["backend"] == backend)
    artifact = next(item for item in manifest["artifacts"] if item["path"] == wheel_path)
    artifact["origin"] = "third-party"
    artifact["native_members"][0].pop("backend_note")
    artifact["native_members"][0].pop("backend_symbol")
    native_content = _third_party_elf_fixture()
    artifact["native_members"][0]["digest"] = "sha256:" + hashlib.sha256(native_content).hexdigest()
    content = _wheel_fixture(backend, native=True, native_content=native_content)
    path = Path(manifest["root"]) / wheel_path
    path.write_bytes(content)
    digest = "sha256:" + hashlib.sha256(content).hexdigest()
    artifact["digest"] = digest
    build = next(record for record in data["build_records"] if record["backend"] == backend)
    build["artifact_digests"][wheel_path] = digest
    for component in _iter_leaves(data["components"]):
        for run in component["validation_runs"]:
            if run["backend"] == backend and wheel_path in run["artifact_digests"]:
                run["artifact_digests"][wheel_path] = digest
    package = next(record for record in data["package_records"] if record["backend"] == backend)
    for collection in (package["artifacts"], package["payload_entries"]):
        for item in collection:
            if item["path"] == wheel_path:
                item["digest"] = digest
    _refresh_archive(data, backend)
    refresh_acceptance(data)
    _materialize_container_manifests(data)
    _refresh_repository_metadata(data)
    validate_ledger(data, full_parity=True)


def test_package_modes_directories_relationships_and_identity_checks():
    data = ledger()
    make_full_acceptance(data)
    backend = "amd"
    package = next(record for record in data["package_records"] if record["backend"] == backend)
    package["directories"] = ["share/empty"]
    manifest = next(item for item in data["install_manifests"] if item["backend"] == backend)
    empty = Path(manifest["root"]) / "share/empty"
    empty.mkdir(parents=True)
    empty.chmod(0o755)
    for output in package["outputs"]:
        output["debian_provides"] = ["deepstream-9.2-rocm-api (= 9.2)"]
        output["debian_breaks"] = ["deepstream-9.2-rocm-legacy (<< 9.2)"]
        output["debian_predepends"] = ["dpkg (>= 1.22)"]
    refresh_acceptance(data)
    _materialize_container_manifests(data)
    _refresh_repository_metadata(data)
    validate_ledger(data, full_parity=True)

    runtime = next(output for output in package["outputs"] if output["package_id"] == "amd-split-runtime")
    all_in_one = next(output for output in package["outputs"] if output["group_id"] == "all-in-one")
    original_name = runtime["package_name"]
    runtime["package_name"] = all_in_one["package_name"]
    with pytest.raises(ParityError, match="duplicate Debian package identities"):
        _check_package_outputs(package)
    runtime["package_name"] = original_name

    split_record = copy.deepcopy(package)
    relation = "libfoo-dev (= 1.0)"
    split_record["debian_dependencies"] = [relation]
    for output in split_record["outputs"]:
        if output["group_id"] == "all-in-one" or output["package_id"] == "amd-split-docs":
            output["debian_dependencies"] = [relation]
        elif output["package_id"] == "amd-split-runtime":
            output["debian_dependencies"] = []
    with pytest.raises(ParityError, match="split external dependency closure mismatch"):
        _check_package_outputs(split_record)

    conflict_record = copy.deepcopy(package)
    conflict_record["outputs"][0]["debian_conflicts"] = ["deepstream-9.2"]
    with pytest.raises(ParityError, match="cross-backend package conflict"):
        _check_package_outputs(conflict_record)

    application = Path(manifest["root"]) / SOURCE4_APP_PATH
    application.chmod(0o644)
    with pytest.raises(ParityError, match="package mode mismatch"):
        validate_ledger(data, full_parity=True)


def test_backend_specific_wheel_filenames_pass_full_parity():
    data = ledger()
    make_full_acceptance(data)
    rename_backend_artifact(data, "amd", "libprobe.so", "py-1+amd-py3-none-any.whl")
    rename_backend_artifact(data, "nvidia", "libprobe.so", "py-1+nvidia-py3-none-any.whl")
    _materialize_container_manifests(data)
    _refresh_repository_metadata(data)
    validate_ledger(data, full_parity=True)


def test_repository_inventory_cannot_omit_component():
    data = ledger()
    make_full_acceptance(data)
    removed = data["baseline_catalog"]["records"].pop(0)
    data["baseline_items"] = [item for item in data["baseline_items"] if item["inventory_id"] != removed["id"]]
    for behavior in (data["components"][0]["behaviors"][0], data["baseline_catalog"]["behaviors"][0]):
        behavior["inventory_ids"] = [inventory_id for inventory_id in behavior["inventory_ids"] if inventory_id != removed["id"]]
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
    data["baseline_runs"][0]["record_digest"] = DIGEST
    _refresh_baseline_registry(data)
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
    _refresh_baseline_registry(data)
    with pytest.raises(ParityError, match="performance workload mismatch"):
        validate_ledger(data)


def test_stress_limits_must_match_policy():
    data = ledger()
    set_stress_required(data)
    mark_passing(data, "stress")
    data["components"][0]["validation_runs"][0]["stress"]["max_quiescence_seconds"] = 999
    with pytest.raises(ParityError, match="stress policy mismatch"):
        validate_ledger(data)


def test_stress_quiescence_cannot_exceed_restart_interval():
    data = ledger()
    mark_passing(data, "stress")
    run = data["components"][0]["validation_runs"][0]
    run["stress"]["restart_records"][0]["quiescence_seconds"] = 1
    run["stress"]["checkpoints"][1]["quiescence_seconds"] = 1
    run["stress"].pop("raw_digest", None)
    data["stress_evidence"].clear()
    _refresh_stress_evidence(data)
    with pytest.raises(ParityError, match="quiescence exceeds restart interval"):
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


def test_grant_requires_authenticated_instrument():
    data = ledger()
    node = data["components"][0]
    node["assets"] = [{
        "id": "asset",
        "uri": "test",
        "revision": "v1.0",
        "digest": DIGEST,
        "license": "MIT",
        "license_evidence": DIGEST,
        "amd_use": {"allowed": True, "grant_evidence": DIGEST, "reviewer": "test"},
        "redistribution": {"allowed": True, "grant_evidence": DIGEST, "reviewer": "test"},
    }]
    mark_passing(data)
    asset = node["assets"][0]
    path = Path(data["asset_documents"][asset["amd_use"]["grant_evidence"]])
    document = json.loads(path.read_text())
    document.pop("authenticated_provenance")
    path.write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
    digest = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    asset["amd_use"]["grant_evidence"] = digest
    data["asset_documents"][digest] = str(path)
    with pytest.raises(ParityError, match="grant signed-body identity mismatch"):
        validate_ledger(data)


def test_grant_rejects_unanchored_signer():
    data = ledger()
    make_full_acceptance(data)
    data["baseline_catalog"]["trusted_grant_fingerprints"].clear()
    _refresh_catalog_digest(data)
    with pytest.raises(ParityError, match="untrusted grant signer"):
        validate_ledger(data, full_parity=True)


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
    sample = raw_evidence("tracker")
    first = sample["records"][0]
    second = copy.deepcopy(first)
    second["id"] = "tracker1"
    second["frame_id"] = 1
    sample["records"].append(second)
    sample["records"][1]["amd"][0]["track_id"] = "switched"
    data["numerical_samples"] = {}
    _register_numerical_sample(data, sample)
    switches = metric_oracle("tracker", "ID-switches-relative-increase", "overall", item)
    switches["measured"]["raw_digest"] = _digest(sample)
    item["oracles"] = [switches, *[metric_oracle("tracker", metric, "overall", item, sample) for metric in ("MOTA", "IDF1", "HOTA")]]
    with pytest.raises(ParityError, match="zero-baseline tracker switches"):
        validate_ledger(data)


def specialized_metric_cases():
    def instance(mask, score=None):
        result = {"instance_id": "i0", "class_id": "car", "mask": mask}
        if score is not None:
            result["score"] = score
        return result

    matching_instances = {
        "shape": [4],
        "reference": [instance([1, 1, 0, 0], 0.8999999761581421)],
        "amd": [instance([1, 1, 0, 0], 0.8999999761581421)],
        "annotation": [instance([1, 1, 0, 0])],
    }
    mismatching_instances = copy.deepcopy(matching_instances)
    mismatching_instances["amd"][0]["mask"] = [0, 1, 1, 0]
    matching_reid = {
        "annotation": {"identity": "person0"},
        "reference": [{"gallery_id": "g0", "identity": "person0", "score": 0.8999999761581421}],
        "amd": [{"gallery_id": "g0", "identity": "person0", "score": 0.8999999761581421}],
    }
    mismatching_reid = copy.deepcopy(matching_reid)
    mismatching_reid["amd"][0]["identity"] = "person1"
    matching_vectors = {"shape": [2], "reference": [1.0, 2.0], "amd": [1.0, 2.0], "annotation": [0.0, 0.0], "valid": [True]}
    mismatching_vectors = copy.deepcopy(matching_vectors)
    mismatching_vectors["amd"] = [2.0, 2.0]
    return [
        ("instance-ap-v1", "AP", matching_instances, mismatching_instances),
        ("instance-pq-v1", "PQ", matching_instances, mismatching_instances),
        ("reid-rank1-v1", "Rank-1", matching_reid, mismatching_reid),
        ("ocr-cer-v1", "CER", {"reference": "abc", "amd": "abc", "annotation": "abc"}, {"reference": "abc", "amd": "axc", "annotation": "abc"}),
        ("ocr-wer-v1", "WER", {"reference": "two words", "amd": "two words", "annotation": "two words"}, {"reference": "two words", "amd": "two other", "annotation": "two words"}),
        ("optical-flow-epe-v1", "EPE", matching_vectors, mismatching_vectors),
        ("reprojection-error-v1", "reprojection-error", matching_vectors, mismatching_vectors),
        ("trajectory-error-v1", "trajectory-error", matching_vectors, mismatching_vectors),
    ]


@pytest.mark.parametrize("comparator,metric,matching,mismatching", specialized_metric_cases())
def test_specialized_comparators_discriminate_regressions(comparator, metric, matching, mismatching):
    def collection(record):
        return {
            "collection_id": "specialized",
            "dataset_digest": DIGEST,
            "annotation_digest": DIGEST,
            "reference_result_digest": CUDA_REFERENCE_RESULT_DIGEST,
            "amd_result_digest": AMD_TEST_RESULT_DIGEST,
            "records": [{"id": "sample0", **copy.deepcopy(record)}],
        }

    policy = {"comparator": comparator, "nan_inf_policy": "error"}
    matching_collection = {**collection(matching), "binding_datatype": "FP32"}
    computed = compute_metric("other", metric, "overall", matching_collection, policy)
    assert computed["value"] == 0
    assert compute_metric("other", metric, "overall", collection(mismatching), policy)["value"] > 0
    oracle = {"metric": metric, "scope": "overall"}
    classes = ["car"] if comparator.startswith("instance-") else ["person0"] if comparator == "reid-rank1-v1" else []
    set_oracle_coverage(oracle, "other", matching_collection, computed, {"numerical_classes": classes}, policy)
    for backend in ("reference", "amd"):
        artifact = build_result_artifact("other", matching_collection, backend)
        manifest = build_result_manifest("other", matching_collection, backend, f"{backend}.json")
        validate_result_manifest("other", matching_collection, backend, manifest["canonical_bytes"], artifact["canonical_bytes"])
    validate_coverage(matching_collection, oracle["coverage"], "other", metric, "overall", computed)
    if classes:
        validate_class_scopes(oracle["coverage"], computed, {"max_error": 0}, "overall")


@pytest.mark.parametrize("comparator,metric,matching,mismatching", specialized_metric_cases()[:3])
def test_specialized_class_coverage_and_thresholds(comparator, metric, matching, mismatching):
    class_name = "person0" if comparator == "reid-rank1-v1" else "car"
    scope = f"class:{class_name}"
    sample = {
        "collection_id": "specialized-class",
        "dataset_digest": DIGEST,
        "annotation_digest": DIGEST,
        "binding_datatype": "FP32",
        "reference_result_digest": CUDA_REFERENCE_RESULT_DIGEST,
        "amd_result_digest": AMD_TEST_RESULT_DIGEST,
        "records": [{"id": "sample0", **copy.deepcopy(matching)}],
    }
    policy = {"comparator": comparator, "nan_inf_policy": "error"}
    computed = compute_metric("other", metric, scope, sample, policy)
    oracle = {"metric": metric, "scope": scope}
    set_oracle_coverage(oracle, "other", sample, computed, {"numerical_classes": [class_name]}, policy)
    validate_coverage(sample, oracle["coverage"], "other", metric, scope, computed)
    validate_class_scopes(oracle["coverage"], computed, {"max_error": 0}, scope)


def test_instance_specialized_oracles_pass_full_ledger():
    data = ledger()
    mark_passing(data)
    set_numerical_profile(data, "other", classes=["car"])
    item = data["components"][0]["behaviors"][0]
    matching = specialized_metric_cases()[0][2]
    sample = {
        "collection_id": "instance-ledger",
        "evidence_path": "instance.json",
        "dataset_digest": DIGEST,
        "annotation_digest": DIGEST,
        "binding_datatype": "FP32",
        "reference_result_digest": CUDA_REFERENCE_RESULT_DIGEST,
        "amd_result_digest": AMD_TEST_RESULT_DIGEST,
        "records": [{"id": "sample0", **copy.deepcopy(matching)}],
    }
    data["numerical_samples"] = {}
    _register_numerical_sample(data, sample)
    specs = [{
        "metric": "AP",
        "scope": scope,
        "units": "percentage-point",
        "aggregation": "max-absolute-difference",
        "comparator": "instance-ap-v1",
        "comparator_version": "1",
        "binding_datatype": "FP32",
        "threshold": {"max_error": 0},
        "minimum_samples": 1,
        "reviewers": ["reviewer-a", "reviewer-b"],
        "distribution_digest": DIGEST,
    } for scope in ("overall", "class:car")]
    data["baseline_catalog"]["behaviors"][0]["specialized_oracles"] = specs
    refresh_catalog(data)
    item["oracles"] = [specialized_oracle(spec, "other", sample, item) for spec in specs]
    validate_ledger(data)


def test_ssim_rejects_error_threshold_direction():
    data = ledger()
    mark_passing(data)
    set_numerical_profile(data, "codec")
    item = data["components"][0]["behaviors"][0]
    spec = {
        "metric": "ssim",
        "scope": "overall",
        "units": "ratio",
        "aggregation": "per-frame-minimum",
        "comparator": "ssim-v1",
        "comparator_version": "1",
        "binding_datatype": "UINT8",
        "significant_bits": 8,
        "threshold": {"max_error": 0.01},
        "minimum_samples": 1,
        "reviewers": ["reviewer-a", "reviewer-b"],
        "distribution_digest": DIGEST,
    }
    data["baseline_catalog"]["behaviors"][0]["specialized_oracles"] = [spec]
    refresh_catalog(data)
    sample = raw_evidence("codec")
    sample["records"] = [{"id": "frame0", "shape": [2], "reference": [0, 255], "amd": [0, 255]}]
    data["numerical_samples"] = {}
    _register_numerical_sample(data, sample)
    item["oracles"] = [specialized_oracle(spec, "codec", sample, item)]
    with pytest.raises(ParityError, match="specialized threshold direction mismatch"):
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
        "comparator": "psnr-v1",
        "comparator_version": "1",
        "binding_datatype": "UINT8",
        "significant_bits": 8,
        "threshold": {"min_value": 50},
        "minimum_samples": 1,
        "reviewers": ["reviewer-a", "reviewer-b"],
        "distribution_digest": DIGEST,
    }
    data["baseline_catalog"]["behaviors"][0]["specialized_oracles"] = [spec]
    refresh_catalog(data)
    sample = raw_evidence("codec")
    sample["records"] = [{"id": "frame0", "shape": [2], "reference": [0, 255], "amd": [0, 255]}]
    data["numerical_samples"] = {}
    raw_digest = _register_numerical_sample(data, sample)
    computed = compute_metric("codec", "psnr", "overall", sample, {**spec, "nan_inf_policy": "error"})
    oracle = make_oracle({"min_value": 50})
    oracle.update(
        metric="psnr",
        scope="overall",
        units="dB",
        aggregation="per-frame-minimum",
        comparator="psnr-v1",
        binding_datatype="UINT8",
        policy={"name": "catalog-specialized-numerical-policy", "version": "1", "digest": _digest(spec)},
        policy_threshold=copy.deepcopy(spec["threshold"]),
        sample_count=computed["sample_count"],
    )
    oracle["measured"].update(
        value=computed["value"], sample_count=computed["sample_count"], raw_digest=raw_digest,
        scope_values=computed["scope_values"], classifications=computed["classifications"],
    )
    set_oracle_coverage(oracle, "codec", sample, computed, data["components"][0]["behaviors"][0], spec)
    oracle.pop("relaxation_approval", None)
    data["components"][0]["behaviors"][0]["oracles"] = [oracle]
    validate_ledger(data)


def test_lossless_image_rejects_nonzero_plane_error():
    data = ledger()
    mark_passing(data)
    set_numerical_profile(data, "image", image_operation="lossless", pixel_format="NV12", significant_bits=8)
    item = data["components"][0]["behaviors"][0]
    sample = raw_evidence("image")
    sample["records"][0]["amd"] = [1, 255]
    data["numerical_samples"] = {}
    _register_numerical_sample(data, sample)
    item["oracles"] = [metric_oracle("image", "pixel-max-abs-error", "per-plane-per-pixel", item, sample)]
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
    sample["records"][0]["amd"] = ["NaN"]
    data["numerical_samples"] = {}
    raw_digest = _register_numerical_sample(data, sample)
    item = data["components"][0]["behaviors"][0]
    item["oracles"] = [make_oracle(numerical_policy("tensor", "elementwise-error", "FP32")["threshold"])]
    item["oracles"][0]["measured"]["raw_digest"] = raw_digest
    with pytest.raises(ParityError, match="nonfinite"):
        validate_ledger(data)


def test_numerical_tightening_needs_no_relaxation():
    data = ledger()
    mark_passing(data)
    set_numerical_profile(data, "tensor")
    sample = tensor_evidence()
    sample["records"][0]["amd"] = [1.0000076293945312]
    data["numerical_samples"] = {}
    raw_digest = _register_numerical_sample(data, sample)
    item = data["components"][0]["behaviors"][0]
    oracle = make_oracle(numerical_policy("tensor", "elementwise-error", "FP32")["threshold"])
    oracle["threshold"]["max_normalized_error"] = 0.25
    computed = compute_metric(
        "tensor", "elementwise-error", "per-element", sample,
        {"binding_datatype": "FP32", "comparator": "paired-element-v1", "threshold": oracle["policy_threshold"], "nan_inf_policy": "error"},
    )
    oracle["measured"].update(
        raw_digest=raw_digest, value=computed["value"], scope_values=computed["scope_values"],
        classifications=computed["classifications"], sample_count=computed["sample_count"],
    )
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
    _refresh_baseline_registry(data)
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
    for behavior in (data["components"][0]["behaviors"][0], data["baseline_catalog"]["behaviors"][0]):
        behavior["inventory_ids"] = [inventory_id for inventory_id in behavior["inventory_ids"] if inventory_id != removed["id"]]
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
    with pytest.raises(ParityError, match="physical install payload mismatch"):
        validate_ledger(data, full_parity=True)


def test_non_tensor_raw_digest_is_required():
    data = ledger()
    mark_passing(data)
    set_numerical_profile(data, "image", image_operation="lossless", pixel_format="NV12", significant_bits=8)
    item = data["components"][0]["behaviors"][0]
    item["oracles"] = [metric_oracle("image", "pixel-max-abs-error", "per-plane-per-pixel", item)]
    item["oracles"][0]["reference_raw_result_digest"] = DIGEST
    item["oracles"][0]["measured"]["raw_result_digest"] = DIGEST
    refresh_acceptance(data)
    item["oracles"][0]["measured"]["raw_digest"] = "sha256:" + "1" * 64
    with pytest.raises(ParityError, match="unresolved image evidence"):
        _validate_ledger(data)


def test_int8_quantized_tensor_policy_passes():
    data = ledger()
    mark_passing(data)
    set_numerical_profile(data, "tensor")
    sample = tensor_evidence()
    sample["binding_datatype"] = "INT8"
    sample["records"] = [{"id": "int8", "binding_id": "output0", "shape": [2], "reference": [1, 2], "amd": [1, 3]}]
    data["numerical_samples"] = {}
    raw_digest = _register_numerical_sample(data, sample)
    policy = numerical_policy("tensor", "elementwise-error", "INT8")
    computed = compute_metric(
        "tensor", "elementwise-error", "per-element", sample,
        {**policy, "binding_datatype": "INT8", "nan_inf_policy": "error"},
    )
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
    oracle["measured"].update(
        value=computed["value"], raw_digest=raw_digest, sample_count=computed["sample_count"],
        scope_values=computed["scope_values"], classifications=computed["classifications"],
    )
    oracle["sample_count"] = computed["sample_count"]
    set_oracle_coverage(oracle, "tensor", sample, computed, {}, policy)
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
    refresh_acceptance(data)
    validate_ledger(data)


def test_opposite_infinities_are_not_zero_error():
    data = ledger()
    mark_passing(data)
    set_numerical_profile(data, "tensor")
    data["baseline_catalog"]["behaviors"][0]["nan_inf_policy"] = "classify"
    refresh_catalog(data)
    sample = tensor_evidence()
    sample["records"][0]["reference"] = ["Infinity"]
    sample["records"][0]["amd"] = ["-Infinity"]
    data["numerical_samples"] = {}
    raw_digest = _register_numerical_sample(data, sample)
    oracle = make_oracle(numerical_policy("tensor", "elementwise-error", "FP32")["threshold"])
    oracle["nan_inf_policy"] = "classify"
    oracle["measured"].update(value=0, raw_digest=raw_digest)
    data["components"][0]["behaviors"][0]["oracles"] = [oracle]
    with pytest.raises(ParityError, match="nonfinite reference/AMD mismatch"):
        validate_ledger(data)


def test_backend_roots_must_be_disjoint():
    data = ledger()
    make_full_acceptance(data)
    amd_root = data["acceptance_run"]["backend_environments"]["amd"]["ds_root"]
    data["acceptance_run"]["backend_environments"]["nvidia"]["ds_root"] = amd_root
    data["install_manifests"][1]["root"] = amd_root
    data["build_records"][1]["root"] = amd_root
    with pytest.raises(ParityError, match="overlapping backend roots"):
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
    for behavior in (data["components"][0]["behaviors"][0], data["baseline_catalog"]["behaviors"][0]):
        behavior["inventory_ids"] = [inventory_id for inventory_id in behavior["inventory_ids"] if inventory_id != removed["id"]]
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
    rename_backend_artifact(data, "amd", "libprobe.so", "py-1+amd-cp312-cp312-linux_x86_64.whl", native_wheel=True)
    owner = "py-1+amd-cp312-cp312-linux_x86_64.whl:lib/ext.so"
    record = next(item for item in data["build_records"] if item["backend"] == "amd")
    record["dependency_free_artifacts"].remove(owner)
    record["dependency_free_evidence"].pop(owner)
    with pytest.raises(ParityError, match="missing native wheel dependency audit"):
        validate_ledger(data, full_parity=True)


def test_backend_execution_inputs_may_differ():
    data = ledger()
    make_full_acceptance(data)
    for record in data["baseline_runs"]:
        record["backend_input_digests"]["engine-cache"] = _digest(record["backend"])
    for run in data["components"][0]["validation_runs"]:
        run["backend_input_digests"]["engine-cache"] = _digest(run["backend"])
    refresh_acceptance(data)
    validate_ledger(data, full_parity=True)


def test_two_host_amd_endpoints_are_supported_and_checked():
    data = ledger()
    make_full_acceptance(data)
    second = copy.deepcopy(data["evaluation_platforms"][0])
    second.update(id="amd-second", host="amd-second-host", host_id="amd-second-host-id")
    data["evaluation_platforms"].append(second)
    behavior = data["components"][0]["behaviors"][0]
    behavior["two_host_required"] = True
    behavior["two_host_test_ids"] = ["rdma-register", "rdma-a-b", "rdma-b-a", "rdma-ordering"]
    data["baseline_catalog"]["behaviors"][0]["two_host_required"] = True
    data["baseline_catalog"]["behaviors"][0]["two_host_test_ids"] = copy.deepcopy(behavior["two_host_test_ids"])
    run = next(run for run in data["components"][0]["validation_runs"] if run["run_id"] == "amd-integration")
    run["endpoint_platform_ids"] = ["amd-test", "amd-second"]
    run["rdma_interfaces"] = {"amd-test": "rdma0", "amd-second": "rdma1"}
    for test_id in behavior["two_host_test_ids"]:
        test = copy.deepcopy(run["test_results"][0])
        test["test_id"] = test_id
        test["endpoint_platform_ids"] = copy.deepcopy(run["endpoint_platform_ids"])
        test["rdma_interfaces"] = copy.deepcopy(run["rdma_interfaces"])
        run["test_results"].append(test)
        run["result_digests"][test_id] = DIGEST
    refresh_catalog(data)
    _materialize_container_manifests(data)
    _refresh_repository_metadata(data)
    validate_ledger(data, full_parity=True)
    digest = run["rdma_evidence_digests"]["rdma-b-a"]
    document = copy.deepcopy(data["rdma_evidence"][digest])
    document["transfers"] = [document["transfers"][0]]
    updated_digest = _digest(document)
    data["rdma_evidence"][updated_digest] = document
    run["rdma_evidence_digests"]["rdma-b-a"] = updated_digest
    path = Path(run["evidence_root"]) / document["evidence_path"]
    path.write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
    with pytest.raises(ParityError, match="missing reverse RDMA transfer"):
        validate_ledger(data, full_parity=True)
    for field, value, message in (("bytes", 1, "payload byte-count mismatch"), ("close_sequence", [1], "close preceded data acknowledgement")):
        document = copy.deepcopy(data["rdma_evidence"][digest])
        document["transfers"][0][field] = value
        updated_digest = _digest(document)
        data["rdma_evidence"][updated_digest] = document
        run["rdma_evidence_digests"]["rdma-b-a"] = updated_digest
        path = Path(run["evidence_root"]) / document["evidence_path"]
        path.write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
        with pytest.raises(ParityError, match=message):
            validate_ledger(data, full_parity=True)
    second["host_id"] = "amd-host"
    with pytest.raises(ParityError, match="physically distinct"):
        validate_ledger(data, full_parity=True)


def test_bare_gitlink_object_mirror_is_supported():
    data = ledger()
    make_full_acceptance(data)
    temporary = tempfile.TemporaryDirectory(prefix="parity-bare-")
    REPOSITORY_TEMPS.append(temporary)
    bare = Path(temporary.name) / "mirror.git"
    subprocess.run(["git", "clone", "--bare", "-q", data["acceptance_run"]["gitlink_roots"]["vendor/probe"], str(bare)], check=True)
    data["acceptance_run"]["gitlink_roots"]["vendor/probe"] = str(bare)
    _refresh_baseline_registry(data)
    _refresh_detached_ledger(data)
    validate_ledger(data, full_parity=True)


def test_physical_repository_verifies_materialized_lfs_content():
    temporary = tempfile.TemporaryDirectory(prefix="parity-lfs-")
    REPOSITORY_TEMPS.append(temporary)
    root = Path(temporary.name)
    _test_git(root, "init", "-q")
    _test_git(root, "config", "user.name", "Parity Test")
    _test_git(root, "config", "user.email", "parity@example.invalid")
    _test_git(root, "lfs", "install", "--local")
    (root / ".gitattributes").write_text("media.bin filter=lfs diff=lfs merge=lfs -text\n")
    content = b"materialized LFS payload\x00\xff\n"
    (root / "media.bin").write_bytes(content)
    _test_git(root, "add", ".")
    _test_git(root, "commit", "-q", "-m", "LFS fixture")
    commit = _test_git(root, "rev-parse", "HEAD")
    assert _test_git(root, "show", f"{commit}:media.bin").startswith("version https://git-lfs.github.com/spec/v1")
    assert _verify_physical_repository(root, commit, {}) == set()
    (root / "media.bin").write_bytes(b"changed LFS payload\x00\xff\n")
    with pytest.raises(ParityError, match="physical checkout is not clean"):
        _verify_physical_repository(root, commit, {})


@pytest.mark.parametrize("flag", ["--skip-worktree", "--assume-unchanged"])
def test_acceptance_rejects_hidden_index_flags(flag):
    data = ledger()
    make_full_acceptance(data)
    root = Path(data["acceptance_run"]["repository_root"])
    (root / "probe.c").write_text("int hidden_change(void) { return 1; }\n")
    _test_git(root, "update-index", flag, "probe.c")
    with pytest.raises(ParityError, match="skip-worktree/assume-unchanged"):
        validate_ledger(data, full_parity=True)


def test_acceptance_rejects_dirty_nested_gitlink():
    data = ledger()
    make_full_acceptance(data)
    nested = Path(data["acceptance_run"]["gitlink_roots"]["vendor/probe"])
    (nested / "probe.c").write_text("int nested_change(void) { return 1; }\n")
    with pytest.raises(ParityError, match="physical checkout is not clean for vendor/probe/"):
        validate_ledger(data, full_parity=True)


def test_dependency_mirror_requires_physical_git_and_offline_coverage():
    data = ledger()
    make_full_acceptance(data)
    acceptance = data["acceptance_run"]
    original_locks = copy.deepcopy(acceptance["dependency_locks"])
    invalid = _evidence_root(data) / "invalid-mirror.txt"
    invalid.write_text("not a Git mirror\n")
    for lock in acceptance["dependency_locks"].values():
        lock["mirror_path"] = str(invalid)
        lock["mirror_digest"] = "sha256:" + hashlib.sha256(invalid.read_bytes()).hexdigest()
    with pytest.raises(ParityError, match="dependency mirror is not bare Git"):
        validate_ledger(data, full_parity=True)

    acceptance["dependency_locks"] = copy.deepcopy(original_locks)
    acceptance["dependency_locks"]["src/fetch.cmake:repo-demo"]["tree_id"] = "1" * 40
    with pytest.raises(ParityError, match="dependency tree mismatch"):
        validate_ledger(data, full_parity=True)

    acceptance["dependency_locks"] = copy.deepcopy(original_locks)
    acceptance["dependency_locks"]["src/fetch.cmake:repo-demo"]["checkout_digest"] = DIGEST
    with pytest.raises(ParityError, match="dependency checkout identity mismatch"):
        validate_ledger(data, full_parity=True)

    acceptance["dependency_locks"] = copy.deepcopy(original_locks)
    cache_path = Path(acceptance["offline_cache_path"])
    cache = json.loads(cache_path.read_text())
    cache["entries"] = [entry for entry in cache["entries"] if entry.get("kind") != "bare-git"]
    cache_path.write_bytes(json.dumps(cache, sort_keys=True, separators=(",", ":")).encode())
    acceptance["offline_cache_digest"] = "sha256:" + hashlib.sha256(cache_path.read_bytes()).hexdigest()
    with pytest.raises(ParityError, match="offline cache URL coverage mismatch"):
        validate_ledger(data, full_parity=True)


def test_mutable_fetchcontent_revision_is_rejected():
    data = ledger()
    make_full_acceptance(data)
    root = Path(data["acceptance_run"]["repository_root"])
    path = root / "src/fetch.cmake"
    revision = data["acceptance_run"]["dependency_locks"]["src/fetch.cmake:repo-demo"]["revision"]
    path.write_text(path.read_text().replace(revision, "main"))
    _test_git(root, "add", "src/fetch.cmake")
    _test_git(root, "commit", "-q", "-m", "mutable fixture")
    refresh_catalog(data)
    with pytest.raises(ParityError, match="mutable FetchContent revision"):
        validate_ledger(data, full_parity=True)


def test_physical_linked_elf_closure_passes():
    data = ledger()
    make_full_acceptance(data)
    backend = "amd"
    _replace_artifact_bytes(data, backend, "libprobe.so", _linked_elf_fixture(backend))
    build = next(record for record in data["build_records"] if record["backend"] == backend)
    build["dependency_free_artifacts"].remove("libprobe.so")
    build["dependency_free_evidence"].pop("libprobe.so", None)
    dependency_digest = "sha256:" + hashlib.sha256(_elf_fixture(backend, "libfoo.so")).hexdigest()
    build["elf_dependencies"] = [
        {"artifact_path": "libprobe.so", "needed": "libfoo.so", "resolved_path": "libfoo.so", "relationship": "direct"},
        {"artifact_path": "libprobe.so", "needed": "libfoo.so", "resolved_path": "libfoo.so", "relationship": "dynamic"},
    ]
    build["dependency_objects"] = {
        "libfoo.so": {"path": str(ELF_FIXTURE_ROOTS[(backend, "linked")] / "libfoo.so"), "digest": dependency_digest},
    }
    build["dependency_replacements"] = [{
        "from": "libfoo.so",
        "to": "libfoo.so",
        "disposition": "external-runtime",
        "version": "1",
        "revision": "v1",
        "destination": "libfoo.so",
        "digest": dependency_digest,
        "external_evidence": {"digest": dependency_digest, "location": "libfoo.so", "license": "MIT"},
        "license": "MIT",
        "consumer": "probe",
    }]
    refresh_acceptance(data)
    _materialize_container_manifests(data)
    _refresh_repository_metadata(data)
    validate_ledger(data, full_parity=True)


def test_physical_debian_and_build_tool_replacements_pass():
    data = ledger()
    make_full_acceptance(data)
    backend = "amd"
    _replace_artifact_bytes(data, backend, "libprobe.so", _linked_elf_fixture(backend))
    build = next(record for record in data["build_records"] if record["backend"] == backend)
    build["dependency_free_artifacts"].remove("libprobe.so")
    build["dependency_free_evidence"].pop("libprobe.so", None)
    build["elf_dependencies"] = [
        {"artifact_path": "libprobe.so", "needed": "libfoo.so", "resolved_path": "libfoo.so", "relationship": "direct"},
    ]
    dependency_digest = "sha256:" + hashlib.sha256(_elf_fixture(backend, "libfoo.so")).hexdigest()
    build["dependency_objects"] = {
        "libfoo.so": {"path": str(ELF_FIXTURE_ROOTS[(backend, "linked")] / "libfoo.so"), "digest": dependency_digest},
    }
    package = next(record for record in data["package_records"] if record["backend"] == backend)
    package["debian_dependencies"] = ["libfoo-dev (= 1.0)"]
    evidence_root = _evidence_root(data)
    debian_path = evidence_root / "libfoo-dev_1.0_amd64.deb"
    tool_path = evidence_root / "protoc"
    build["dependency_replacements"] = [
        {
            "from": "libfoo.so",
            "to": "libfoo-dev (= 1.0)",
            "disposition": "debian",
            "version": "1.0",
            "revision": "v1",
            "destination": "libfoo.so",
            "digest": DIGEST,
            "license": "MIT",
            "consumer": "probe",
            "package_evidence": {
                "path": str(debian_path),
                "digest": DIGEST,
                "uri": "https://example.invalid/libfoo-dev_1.0_amd64.deb",
                "package": "libfoo-dev",
                "version": "1.0",
                "architecture": "amd64",
                "dependencies": [],
            },
        },
        {
            "from": "protoc",
            "to": "protoc",
            "disposition": "build-only",
            "version": "3.21.12",
            "revision": "v3.21.12",
            "destination": "tools/protoc",
            "digest": DIGEST,
            "license": "MIT",
            "consumer": "probe",
            "tool_evidence": {
                "path": str(tool_path),
                "digest": DIGEST,
                "uri": "https://example.invalid/protoc-3.21.12",
                "version_output": "protoc 3.21.12",
            },
        },
    ]
    refresh_acceptance(data)
    _materialize_container_manifests(data)
    _refresh_repository_metadata(data)
    validate_ledger(data, full_parity=True)
    debian_path.unlink()
    with pytest.raises(ParityError, match="missing evidence file"):
        validate_ledger(data, full_parity=True)


def test_audit_dependency_closure_passes():
    data = ledger()
    make_full_acceptance(data)
    backend = "amd"
    _replace_artifact_bytes(data, backend, "libprobe.so", _audit_elf_fixture(backend))
    build = next(record for record in data["build_records"] if record["backend"] == backend)
    build["dependency_free_artifacts"].remove("libprobe.so")
    build["dependency_free_evidence"].pop("libprobe.so", None)
    audit_path = ELF_FIXTURE_ROOTS[(backend, "audit")] / "libaudit.so"
    dependency_digest = "sha256:" + hashlib.sha256(audit_path.read_bytes()).hexdigest()
    build["elf_dependencies"] = [
        {"artifact_path": "libprobe.so", "needed": str(audit_path), "resolved_path": "libaudit.so", "relationship": "audit"},
    ]
    build["dependency_objects"] = {
        "libaudit.so": {"path": str(audit_path), "digest": dependency_digest},
    }
    build["dependency_replacements"] = [{
        "from": str(audit_path),
        "to": str(audit_path),
        "disposition": "external-runtime",
        "version": "1",
        "revision": "v1",
        "destination": "libaudit.so",
        "digest": dependency_digest,
        "external_evidence": {"digest": dependency_digest, "location": "libaudit.so", "license": "MIT"},
        "license": "MIT",
        "consumer": "probe",
    }]
    refresh_acceptance(data)
    _materialize_container_manifests(data)
    _refresh_repository_metadata(data)
    validate_ledger(data, full_parity=True)


def test_loader_rejects_canonical_nvidia_alias_target():
    data = ledger()
    make_full_acceptance(data)
    backend = "amd"
    _replace_artifact_bytes(data, backend, "libprobe.so", _linked_elf_fixture(backend))
    build = next(record for record in data["build_records"] if record["backend"] == backend)
    build["dependency_free_artifacts"].remove("libprobe.so")
    build["dependency_free_evidence"].pop("libprobe.so", None)
    dependency_digest = "sha256:" + hashlib.sha256(_elf_fixture(backend, "libfoo.so")).hexdigest()
    build["elf_dependencies"] = [
        {"artifact_path": "libprobe.so", "needed": "libfoo.so", "resolved_path": "libfoo.so", "relationship": "direct"},
    ]
    build["dependency_objects"] = {
        "libfoo.so": {"path": str(ELF_FIXTURE_ROOTS[(backend, "linked")] / "libfoo.so"), "digest": dependency_digest},
    }
    build["dependency_replacements"] = [{
        "from": "libfoo.so",
        "to": "libfoo.so",
        "disposition": "external-runtime",
        "version": "1",
        "revision": "v1",
        "destination": "libfoo.so",
        "digest": dependency_digest,
        "external_evidence": {"digest": dependency_digest, "location": "libfoo.so", "license": "MIT"},
        "license": "MIT",
        "consumer": "probe",
    }]
    refresh_acceptance(data)
    _materialize_container_manifests(data)
    _refresh_repository_metadata(data)
    dependency = ELF_FIXTURE_ROOTS[(backend, "linked")] / "libfoo.so"
    target = dependency.with_name("libcuda.so.1")
    target.write_bytes(dependency.read_bytes())
    dependency.unlink()
    dependency.symlink_to(target.name)
    with pytest.raises(ParityError, match="NVIDIA physical dependency alias"):
        validate_ledger(data, full_parity=True)


def test_nvidia_glvnd_dependency_is_rejected():
    data = ledger()
    make_full_acceptance(data)
    build = next(record for record in data["build_records"] if record["backend"] == "amd")
    build["elf_dependencies"].append({
        "artifact_path": "libprobe.so",
        "needed": "libGLX_nvidia.so.0",
        "resolved_path": "libGLX_nvidia.so.0",
        "relationship": "direct",
    })
    with pytest.raises(ParityError, match="NVIDIA runtime dependency"):
        validate_ledger(data, full_parity=True)


@pytest.mark.parametrize(
    "profile,classes,metrics",
    [
        ("detector", ["car", "person"], ["mAP", "recall"]),
        ("classifier", ["car", "person"], ["top-1"]),
        ("segmentation", ["0", "1"], ["mIoU"]),
        ("tracker", [], ["MOTA", "IDF1", "HOTA", "ID-switches-relative-increase"]),
    ],
)
def test_raw_object_and_tracker_comparators_pass(profile, classes, metrics):
    data = ledger()
    mark_passing(data)
    set_numerical_profile(data, profile, classes=classes)
    item = data["components"][0]["behaviors"][0]
    scopes = ["overall"] if profile == "tracker" else ["overall", *[f"class:{name}" for name in classes]]
    item["oracles"] = [metric_oracle(profile, metric, scope, item) for metric in metrics for scope in scopes]
    validate_ledger(data)


def specialized_oracle(spec, profile, sample, item):
    computed = compute_metric(profile, spec["metric"], spec["scope"], sample, {**spec, "nan_inf_policy": "error"})
    oracle = make_oracle(copy.deepcopy(spec["threshold"]))
    oracle.update(
        metric=spec["metric"],
        scope=spec["scope"],
        aggregation=spec["aggregation"],
        units=spec["units"],
        binding_datatype=spec["binding_datatype"],
        comparator=spec["comparator"],
        comparator_version=spec["comparator_version"],
        policy={"name": "catalog-specialized-numerical-policy", "version": "1", "digest": _digest(spec)},
        policy_threshold=copy.deepcopy(spec["threshold"]),
        sample_count=computed["sample_count"],
    )
    oracle["measured"].update(
        value=computed["value"],
        sample_count=computed["sample_count"],
        scope_values=computed["scope_values"],
        classifications=computed["classifications"],
        raw_digest=_digest(sample),
    )
    set_oracle_coverage(oracle, profile, sample, computed, item, spec)
    oracle.pop("relaxation_approval", None)
    return oracle


def test_raw_result_artifact_substitution_is_rejected():
    data = ledger()
    mark_passing(data)
    set_numerical_profile(data, "tensor")
    item = data["components"][0]["behaviors"][0]
    item["oracles"] = [make_oracle(numerical_policy("tensor", "elementwise-error", "FP32")["threshold"])]
    refresh_acceptance(data)
    sample = tensor_evidence()
    sample["records"][0]["amd"] = [1.0]
    data["numerical_samples"] = {}
    raw_digest = _register_numerical_sample(data, sample)
    item["oracles"][0]["measured"]["raw_digest"] = raw_digest
    with pytest.raises(ParityError, match="raw result binding"):
        validate_ledger(data)


def test_oracle_rejects_artifacts_from_another_test():
    data = ledger()
    mark_passing(data)
    set_numerical_profile(data, "tensor")
    data["components"][0]["behaviors"][0]["oracles"] = [metric_oracle("tensor", "elementwise-error", "per-element", data["components"][0]["behaviors"][0])]
    run = data["components"][0]["validation_runs"][0]
    other = copy.deepcopy(run["test_results"][0])
    other["test_id"] = "other"
    run["test_results"].insert(0, other)
    run["result_digests"]["other"] = DIGEST
    refresh_acceptance(data)
    with pytest.raises(ParityError, match="producer execution identity mismatch"):
        validate_ledger(data)


def test_evaluation_coverage_requires_every_image_plane():
    data = ledger()
    mark_passing(data)
    set_numerical_profile(data, "image", image_operation="lossless", pixel_format="NV12", significant_bits=8)
    item = data["components"][0]["behaviors"][0]
    sample = raw_evidence("image")
    sample["records"].append({"id": "plane1", "plane_id": "UV", "shape": [2], "reference": [128, 128], "amd": [128, 128]})
    oracle = metric_oracle("image", "pixel-max-abs-error", "per-plane-per-pixel", item, sample)
    oracle["coverage"]["records"].pop()
    oracle["coverage"].pop("manifest_digest")
    oracle["coverage"]["manifest_digest"] = _digest(oracle["coverage"])
    data["numerical_samples"] = {}
    item["oracles"] = [oracle]
    item["oracles"][0]["measured"]["raw_digest"] = _register_numerical_sample(data, sample)
    with pytest.raises(ParityError, match="record key-set mismatch"):
        validate_ledger(data)


def test_fp32_manifest_cannot_claim_fp16_tolerance():
    data = ledger()
    mark_passing(data)
    set_numerical_profile(data, "tensor")
    policy = numerical_policy("tensor", "elementwise-error", "FP16")
    oracle = make_oracle(policy["threshold"])
    oracle.update(
        binding_datatype="FP16",
        policy={key: policy[key] for key in ("name", "version", "digest")},
        policy_threshold=copy.deepcopy(policy["threshold"]),
    )
    data["components"][0]["behaviors"][0]["oracles"] = [oracle]
    with pytest.raises(ParityError, match="physical output datatype mismatch"):
        validate_ledger(data)


def test_resize_image_comparators_pass():
    data = ledger()
    mark_passing(data)
    set_numerical_profile(data, "image", image_operation="resize", pixel_format="NV12", significant_bits=8)
    item = data["components"][0]["behaviors"][0]
    item["oracles"] = [
        metric_oracle("image", "pixel-max-abs-error", "per-plane-per-pixel", item),
        metric_oracle("image", "psnr", "per-plane", item),
    ]
    validate_ledger(data)


def test_fp16_impossible_raw_value_is_rejected():
    data = ledger()
    mark_passing(data)
    set_numerical_profile(data, "tensor")
    sample = tensor_evidence()
    sample["binding_datatype"] = "FP16"
    sample["records"][0]["amd"] = [1e308]
    data["numerical_samples"] = {}
    raw_digest = _register_numerical_sample(data, sample)
    policy = numerical_policy("tensor", "elementwise-error", "FP16")
    oracle = make_oracle(policy["threshold"])
    oracle.update(
        binding_datatype="FP16",
        policy={key: policy[key] for key in ("name", "version", "digest")},
        policy_threshold=copy.deepcopy(policy["threshold"]),
    )
    oracle["measured"]["raw_digest"] = raw_digest
    for record in oracle["coverage"]["records"]:
        record["binding_datatype"] = "FP16"
    oracle["coverage"].pop("manifest_digest")
    oracle["coverage"]["manifest_digest"] = _digest(oracle["coverage"])
    data["components"][0]["behaviors"][0]["oracles"] = [oracle]
    with pytest.raises(ParityError, match="representable|round-trip"):
        validate_ledger(data)


def test_classify_matched_nan_is_reported():
    data = ledger()
    mark_passing(data)
    set_numerical_profile(data, "tensor")
    data["baseline_catalog"]["behaviors"][0]["nan_inf_policy"] = "classify"
    refresh_catalog(data)
    sample = tensor_evidence()
    sample["records"][0]["reference"] = ["NaN"]
    sample["records"][0]["amd"] = ["NaN"]
    data["numerical_samples"] = {}
    raw_digest = _register_numerical_sample(data, sample)
    policy = numerical_policy("tensor", "elementwise-error", "FP32")
    computed = compute_metric(
        "tensor", "elementwise-error", "per-element", sample,
        {**policy, "binding_datatype": "FP32", "nan_inf_policy": "classify"},
    )
    oracle = make_oracle(policy["threshold"])
    oracle["nan_inf_policy"] = "classify"
    oracle["measured"].update(
        value=computed["value"], raw_digest=raw_digest, sample_count=computed["sample_count"],
        scope_values=computed["scope_values"], classifications=computed["classifications"],
    )
    data["components"][0]["behaviors"][0]["oracles"] = [oracle]
    validate_ledger(data)


def test_profiler_accepts_compute_and_copy_activities():
    evidence = memory_evidence()
    evidence["activities"].append({"process_id": "process0", "device_id": "device0", "kind": "copy"})
    consumers = _profiler_consumers(evidence, "probe")
    assert len(consumers) == 1
    assert consumers[0]["process_id"] == "process0" and consumers[0]["device_id"] == "device0"


def test_baseline_profiler_evidence_is_independent():
    data = ledger()
    make_full_acceptance(data)
    reference = next(record for record in data["baseline_runs"] if record["run_id"] == "baseline")
    profiler = copy.deepcopy(data["memory_evidence"][reference["performance"]["profiler_digest"]])
    profiler["evidence_path"] = "baseline-profiler.json"
    for observation in profiler["observations"]:
        for field in ("peak_host_bytes", "peak_device_bytes", "retained_host_bytes", "retained_device_bytes"):
            observation[field] = 50
    for field in ("peak_host_bytes", "peak_device_bytes", "retained_host_bytes", "retained_device_bytes"):
        reference["performance"][field] = 50
    digest = _digest(profiler)
    data["memory_evidence"][digest] = profiler
    reference["performance"]["profiler_digest"] = digest
    refresh_baseline(reference)
    run = next(run for run in data["components"][0]["validation_runs"] if run["run_id"] == "amd-performance")
    run["performance"]["baseline"]["peak_host_bytes"] = 50
    run["performance"]["baseline"]["peak_device_bytes"] = 50
    refresh_acceptance(data)
    validate_ledger(data, full_parity=True)


def test_semantic_configuration_difference_is_rejected():
    data = ledger()
    make_full_acceptance(data)
    run = next(run for run in data["components"][0]["validation_runs"] if run["run_id"] == "amd-end-to-end")
    root_path = run["configuration_path"]
    evidence = run["configuration_files"][root_path]
    content = source4_config("amd").replace(b"batch-size=4", b"batch-size=8")
    path = Path(evidence["path"])
    path.write_bytes(content)
    evidence["digest"] = "sha256:" + hashlib.sha256(content).hexdigest()
    run["configuration_bytes_digest"] = evidence["digest"]
    with pytest.raises(ParityError, match="semantic configuration mismatch"):
        validate_ledger(data, full_parity=True)


def test_backend_input_rejects_unrelated_path():
    data = ledger()
    make_full_acceptance(data)
    evidence = data["baseline_runs"][0]["backend_input_evidence"]["primary-cache"]
    evidence["resolved_path"] = "unrelated.bin"
    with pytest.raises(ParityError, match="execution input path mismatch"):
        validate_ledger(data)


def test_file_uri_forms_resolve_canonically():
    binding = {"source": "samples/configs/deepstream-app/source4.txt"}
    assert _execution_input_path(binding, "file:/models/foo.engine") == "models/foo.engine"
    assert _execution_input_path(binding, "file://../../streams/sample.mp4") == "samples/streams/sample.mp4"


def test_oci_layer_tamper_is_detected():
    data = ledger()
    make_full_acceptance(data)
    container = data["container_records"][0]
    blob = Path(container["oci_layout_path"]) / "blobs" / "sha256" / container["layer_digests"][0].removeprefix("sha256:")
    blob.write_bytes(blob.read_bytes() + b"tamper")
    with pytest.raises(ParityError, match="invalid OCI evidence"):
        validate_ledger(data, full_parity=True)


def test_allowlist_uses_captured_executable_identity(tmp_path, monkeypatch):
    executed = tmp_path / "executed"
    other = tmp_path / "other"
    executed.mkdir()
    other.mkdir()
    for directory in (executed, other):
        (directory / "tool").write_text("#!/bin/sh\nexit 0\n")
        (directory / "tool").chmod(0o755)
    candidate = executed / "tool"
    execution = {
        "invocation": {
            "argv": ["tool"],
            "cwd": str(executed),
            "environment": {"PATH": ""},
            "executable_path": str(candidate),
            "executable_digest": "sha256:" + hashlib.sha256(candidate.read_bytes()).hexdigest(),
        }
    }
    monkeypatch.chdir(other)
    _check_allowed_executable(execution, {str(candidate)})
    with pytest.raises(ParityError, match="not allowlisted"):
        _check_allowed_executable(execution, {str(other / "tool")})


def test_oci_runtime_record_tamper_is_rejected():
    data = ledger()
    make_full_acceptance(data)
    run = next(run for run in data["components"][0]["validation_runs"] if "oci_runtime" in run)
    run["oci_runtime"]["actual_devices"] = []
    with pytest.raises(ParityError, match="OCI runtime record content mismatch"):
        validate_ledger(data, full_parity=True)


def test_oci_daemon_device_tamper_is_rejected():
    data = ledger()
    make_full_acceptance(data)
    runtime = next(run for run in data["components"][0]["validation_runs"] if "oci_runtime" in run)["oci_runtime"]
    path = Path(runtime["container_inspection_path"])
    document = json.loads(path.read_text())
    document["inspection"]["HostConfig"]["Devices"] = []
    document["record_digest"] = _digest({key: value for key, value in document.items() if key != "record_digest"})
    path.write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
    runtime["container_inspection_digest"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    inspect_execution = runtime["container_inspect_execution"]
    terminal_path = Path(inspect_execution["terminal_path"])
    terminal = json.loads(terminal_path.read_text())
    stdout_path = Path(terminal["stdout_path"])
    stdout_path.write_bytes(json.dumps([document["inspection"]], sort_keys=True, separators=(",", ":")).encode())
    terminal["stdout_digest"] = "sha256:" + hashlib.sha256(stdout_path.read_bytes()).hexdigest()
    terminal["record_digest"] = _digest({key: value for key, value in terminal.items() if key != "record_digest"})
    terminal_path.write_bytes(json.dumps(terminal, sort_keys=True, separators=(",", ":")).encode())
    inspect_execution["terminal_digest"] = "sha256:" + hashlib.sha256(terminal_path.read_bytes()).hexdigest()
    record_path = Path(runtime["record_path"])
    record = json.loads(record_path.read_text())
    record["container_inspect_execution"]["terminal_digest"] = inspect_execution["terminal_digest"]
    record["container_inspection_digest"] = runtime["container_inspection_digest"]
    record["record_digest"] = _digest({key: value for key, value in record.items() if key != "record_digest"})
    record_path.write_bytes(json.dumps(record, sort_keys=True, separators=(",", ":")).encode())
    runtime["record_digest"] = record["record_digest"]
    with pytest.raises(ParityError, match="OCI device evidence mismatch"):
        validate_ledger(data, full_parity=True)


def test_execution_rejects_same_digest_different_executable_path(tmp_path):
    actual = tmp_path / "actual"
    allowed = tmp_path / "allowed"
    actual.mkdir()
    allowed.mkdir()
    executable = actual / "tool"
    other = allowed / "tool"
    for path in (executable, other):
        path.write_text("#!/bin/sh\nexit 0\n")
        path.chmod(0o755)
    execution = execute(
        [str(executable)],
        cwd=actual,
        evidence_root=actual,
        execution_id="same-digest-path",
        acceptance_run_id="acceptance",
        environment={"PATH": "/usr/bin:/bin"},
    )
    for kind in ("invocation", "terminal"):
        path = Path(execution[f"{kind}_path"])
        document = json.loads(path.read_text())
        document["executable_path"] = str(other)
        document["record_digest"] = _digest({key: value for key, value in document.items() if key != "record_digest"})
        path.write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
        execution[f"{kind}_digest"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="resolved executable path mismatch"):
        validate_execution_record(execution, acceptance_run_id="acceptance")


def test_execution_evidence_supports_digest_bound_relocation(tmp_path):
    original = tmp_path / "original"
    original.mkdir()
    execution = execute(
        ["/bin/sh", "-c", "printf relocated"],
        cwd=original,
        evidence_root=original,
        execution_id="relocated-execution",
        acceptance_run_id="acceptance",
        parent_execution_id="driver",
        environment={"PATH": "/usr/bin:/bin"},
    )
    relocated = tmp_path / "relocated"
    original.rename(relocated)
    with pytest.raises(ValueError, match="missing execution evidence"):
        validate_execution_record(execution, acceptance_run_id="acceptance", parent_execution_id="driver")
    evidence = validate_execution_record(
        execution,
        acceptance_run_id="acceptance",
        expected_execution_id="relocated-execution",
        parent_execution_id="driver",
        path_mappings={str(original): str(relocated)},
    )
    assert evidence["terminal"]["exit_code"] == 0
    stdout = relocated / (hashlib.sha256(b"relocated-execution").hexdigest()[:24] + ".stdout")
    assert stdout.read_bytes() == b"relocated"


def _nested_zstd_oci_layout(root):
    blobs = root / "blobs" / "sha256"
    blobs.mkdir(parents=True)

    def blob(value):
        data = json.dumps(value, sort_keys=True, separators=(",", ":")).encode() if isinstance(value, dict) else value
        digest = "sha256:" + hashlib.sha256(data).hexdigest()
        (blobs / digest.removeprefix("sha256:")).write_bytes(data)
        return {"digest": digest, "size": len(data)}, data

    payload = b"nested zstd OCI payload\n"
    tar_buffer = io.BytesIO()
    with tarfile.open(fileobj=tar_buffer, mode="w") as archive:
        member = tarfile.TarInfo("etc/deepstream-probe.txt")
        member.size = len(payload)
        member.mode = 0o640
        archive.addfile(member, io.BytesIO(payload))
    tar_bytes = tar_buffer.getvalue()
    compressed = zstandard.ZstdCompressor().compress(tar_bytes)
    layer_descriptor, _ = blob(compressed)
    layer_descriptor["mediaType"] = "application/vnd.oci.image.layer.v1.tar+zstd"
    config = {
        "created": "2026-01-01T00:00:00Z",
        "architecture": "amd64",
        "os": "linux",
        "config": {"Env": ["PATH=/usr/bin:/bin"], "Cmd": ["/bin/true"]},
        "rootfs": {"type": "layers", "diff_ids": ["sha256:" + hashlib.sha256(tar_bytes).hexdigest()]},
    }
    config_descriptor, _ = blob(config)
    config_descriptor["mediaType"] = "application/vnd.oci.image.config.v1+json"
    manifest = {
        "schemaVersion": 2,
        "mediaType": "application/vnd.oci.image.manifest.v1+json",
        "config": config_descriptor,
        "layers": [layer_descriptor],
    }
    manifest_descriptor, _ = blob(manifest)
    manifest_descriptor["mediaType"] = "application/vnd.oci.image.manifest.v1+json"
    nested = {
        "schemaVersion": 2,
        "mediaType": "application/vnd.oci.image.index.v1+json",
        "manifests": [manifest_descriptor],
    }
    nested_descriptor, _ = blob(nested)
    nested_descriptor.update(
        mediaType="application/vnd.oci.image.index.v1+json",
        platform={"os": "linux", "architecture": "amd64"},
        annotations={
            "org.deepstream.image.id": "nested-image",
            "org.opencontainers.image.ref.name": "example/nested:latest",
        },
    )
    index = {
        "schemaVersion": 2,
        "mediaType": "application/vnd.oci.image.index.v1+json",
        "manifests": [nested_descriptor],
    }
    (root / "index.json").write_bytes(json.dumps(index, sort_keys=True, separators=(",", ":")).encode())
    (root / "oci-layout").write_text('{"imageLayoutVersion":"1.0.0"}')
    return manifest_descriptor["digest"], config_descriptor["digest"], tar_bytes, "sha256:" + hashlib.sha256(payload).hexdigest()


def test_header_dynamic_loads_are_inventoried():
    data = ledger()
    make_full_acceptance(data)
    assert any(
        record["category"] == "dynamic" and record["origin"] == "dynamic:includes/inline_loader.h:libprobe.so"
        for record in data["baseline_catalog"]["records"]
    )
    assert any("/CXXConstructorDecl/" in record["id"] for record in data["baseline_catalog"]["records"])
    assert any("/CXXDestructorDecl/" in record["id"] for record in data["baseline_catalog"]["records"])
    validate_ledger(data, full_parity=True)


def test_non_scratch_base_reference_and_manifest_are_distinct(tmp_path):
    definition = (
        "ARG BASE=example/rocm-base:1\n"
        "FROM --platform=linux/amd64 ${BASE} AS build\n"
        "FROM scratch AS packaged\n"
        "FROM build\n"
    )
    reference = _final_docker_base("Dockerfile", definition)
    assert reference["image"] == "example/rocm-base:1"
    assert reference["id"].startswith("container-base/Dockerfile/")
    layout = tmp_path / "base"
    manifest_digest, _, _, _ = _nested_zstd_oci_layout(layout)
    assert _digest(reference["image"]) != manifest_digest
    inspection = inspect_oci_layout(layout, expected_manifest_digest=manifest_digest)
    assert inspection["manifest_digest"] == manifest_digest
    with pytest.raises(ValueError, match="found 0"):
        inspect_oci_layout(layout, expected_manifest_digest="sha256:" + "f" * 64)
    with pytest.raises(ValueError, match="cannot lstat OCI layout root"):
        inspect_oci_layout(tmp_path / "missing", expected_manifest_digest=manifest_digest)


def test_oci_nested_index_and_zstd_are_supported(tmp_path):
    layout = tmp_path / "layout"
    manifest_digest, config_digest, _, payload_digest = _nested_zstd_oci_layout(layout)
    inspection = inspect_oci_layout(layout, expected_image_id="nested-image", expected_manifest_digest=manifest_digest)
    assert inspection["config_digest"] == config_digest
    assert inspection["manifest_descriptor"]["platform"] == {"os": "linux", "architecture": "amd64"}
    assert inspection["manifest_descriptor"]["annotations"]["org.deepstream.image.id"] == "nested-image"
    assert inspection["file_digests"]["etc/deepstream-probe.txt"] == payload_digest
    assert inspection["image_reference_annotations"] == ["example/nested:latest"]
    with pytest.raises(ValueError, match="unexpected final payload paths"):
        inspect_oci_layout(layout, expected_payload={})


def test_oci_nested_zstd_docker_archive_adaptation(tmp_path):
    layout = tmp_path / "layout"
    manifest_digest, config_digest, tar_bytes, _ = _nested_zstd_oci_layout(layout)
    archive_path = tmp_path / "oci.tar"
    with tarfile.open(archive_path, "w") as archive:
        for path in sorted(layout.iterdir(), key=lambda item: item.name):
            archive.add(path, arcname=path.name)
    conversion = _docker_archive_from_oci(
        archive_path,
        "example/nested:latest",
        evidence_root=tmp_path / "evidence",
        execution_id="nested-zstd-load",
        acceptance_run_id="acceptance",
        expected_manifest_digest=manifest_digest,
        expected_config_digest=config_digest,
    )
    with tarfile.open(conversion["docker_archive_path"]) as archive:
        manifest = json.load(archive.extractfile("manifest.json"))
        assert manifest[0]["RepoTags"] == ["example/nested:latest"]
        assert archive.extractfile(manifest[0]["Layers"][0]).read() == tar_bytes


def test_oci_hardlinks_preserve_operation_generation():
    original = {"digest": "sha256:" + "0" * 64, "size": 1, "layer": 0, "member": 0}
    replacement = {"digest": "sha256:" + "1" * 64, "size": 1, "layer": 1, "member": 0}
    rootfs = {"a": {"type": "file", "_content": original}}
    operations = [
        {"path": "b", "type": "hardlink", "target": "a", "_content": None},
        {"path": "a", "type": "file", "_content": replacement},
    ]
    _apply_layer(rootfs, operations, 1)
    assert rootfs["b"]["digest"] == original["digest"]
    assert rootfs["a"]["_content"]["digest"] == replacement["digest"]


def test_oci_hardlink_rejects_missing_target_at_operation_time():
    rootfs = {}
    operations = [
        {"path": "b", "type": "hardlink", "target": "a", "_content": None},
        {"path": "a", "type": "file", "_content": {"digest": "sha256:" + "1" * 64, "size": 1, "layer": 1, "member": 0}},
    ]
    with pytest.raises(ValueError, match="missing hardlink target"):
        _apply_layer(rootfs, operations, 1)


def test_hota_recomputes_assignment_at_each_alpha():
    frame = {
        "annotation": [
            {"track_id": "gt0", "box": [5, 0, 20, 10]},
            {"track_id": "gt1", "box": [1, 0, 21, 10]},
        ],
        "reference": [
            {"track_id": "p0", "box": [3, 0, 21, 10]},
            {"track_id": "p1", "box": [2, 0, 30, 10]},
        ],
    }
    alignment = {
        ("gt0", "p0"): 0.833333,
        ("gt0", "p1"): 0.535714,
        ("gt1", "p0"): 0.9,
        ("gt1", "p1"): 0.655172,
    }
    matches = _hota_assignments(frame, "reference", alignment, 0.9)
    assert len(matches) == 1
    ground_truth_index, prediction_index, similarity = matches[0]
    assert ground_truth_index == 1 and prediction_index == 0 and similarity == 0.9


def test_structured_values_require_exact_binding_round_trip():
    fields = {"values": {"box": "FP32"}, "explicit": set()}
    _validate_structured_values([0.10000000149011612], "box", "values", fields)
    with pytest.raises(ValueError, match="does not round-trip exactly"):
        _validate_structured_values([0.1], "box", "values", fields)


def test_stress_output_tamper_is_detected():
    data = ledger()
    make_full_acceptance(data)
    run = next(run for run in data["components"][0]["validation_runs"] if run["run_id"] == "amd-stress")
    raw = data["stress_evidence"][run["stress"]["raw_digest"]]
    path = Path(run["evidence_root"]) / raw["output_path"]
    content = bytearray(path.read_bytes())
    content[0] ^= 1
    path.write_bytes(content)
    with pytest.raises(ParityError, match="stress output stream digest mismatch"):
        validate_ledger(data, full_parity=True)
