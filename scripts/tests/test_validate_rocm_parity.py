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
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

import packaging
import pytest
import zstandard

import scripts.rocm_oci_runtime as oci_runtime_module
from scripts.rocm_binary_evidence import inspect_archive, inspect_elf_bytes, inspect_wheel, snapshot_tree
from scripts.rocm_config import canonicalize_configuration, canonicalize_pair, canonicalizer_digest
from scripts.rocm_execution import _activity_symlink_snapshot, canonical_digest, compiler_argument_inputs, execute, read_activity_trace, validate_activity_executions, validate_execution_record
from scripts.rocm_acceptance import _validate_auxiliary_operation, run_production
from scripts.rocm_oci_runtime import _docker_archive_from_oci, _docker_userns_remapping, _prepare_oci_archive_layout, _probe_events, _tree_identity, _verify_inspected_confinement, _verify_inspected_container_identity, _verify_userns_confinement, build_image, build_image_classic, docker_external_image_references, docker_pin_build_definition, docker_stages, docker_syntax_references, docker_target_stage, run_container, run_host_driver_confinement
from scripts.rocm_oci_evidence import _apply_layer, _final_regular_content, inspect_oci_layout
from scripts.rocm_numerical import _hota_assignments, _match_frame, _structured_field_datatypes, _tracker_backend, _tracker_records, _validate_structured_values, compute_metric
from scripts.rocm_loader import loader_dependencies, resolve_library
from scripts.rocm_results import build_result_artifact, build_result_manifest, validate_class_scopes, validate_coverage, validate_result_manifest
from scripts.validate_rocm_parity import (
    CATALOG_RELPATH,
    SOURCE4_COMMAND,
    SOURCE4_CONFIG_PATH,
    STRESS_DURATION_SECONDS,
    ParityError,
    _digest,
    _execution_census,
    _unique,
    _check_junit,
    _check_memory_production,
    _profiler_consumers,
    _dependency_mirror_digest,
    _dependency_lock_identity,
    _check_snapshot_api_members,
    _check_workload_process,
    _check_attach_ancestry,
    _workload_process_observation_code,
    _oci_workload_process_observation_code,
    _check_snapshot_tree_source,
    _check_host_bound_execution,
    _check_completed_before,
    _check_oci_archive_evidence,
    _check_container_cleanup,
    _check_container_base_inputs,
    _check_container_resolved_base_input,
    _check_driver_image_evidence,
    _check_confinement_denials,
    _oci_nested_executions,
    _check_native_oci_load_evidence,
    _final_docker_base,
    _container_base_selection,
    _check_allowed_executable,
    _check_oci_runtime_evidence,
    _authenticated_docker_info,
    _check_oci_execution_aliases,
    _check_oci_launch_state,
    _check_host_driver_confinement_record,
    _probe_execution_events,
    _check_dynamic_inventory_coverage,
    _check_runtime_mapping_coverage,
    _check_runtime_python_import_inventory,
    _check_wheel_host_compatibility,
    _check_wheelhouse,
    _check_package_outputs,
    _check_production_compiler_invocation,
    _check_production_source_closure,
    _check_probe,
    _check_production_entry_transition,
    _check_production_symlink_transition,
    _check_dependency_architecture,
    _check_binary_artifact,
    _check_manifest_artifact_identity,
    _git_clone_instructions,
    _loader_dependency_parents,
    _check_rdma_evidence,
    _check_stress_concurrency,
    _stress_coordinator_observation_code,
    _stress_session_execution_records,
    _check_toolchain,
    _permission_document,
    _package_closure_digest,
    _canonical_package_legal_manifest,
    _check_package_legal_manifest,
    _package_license_text,
    _package_notice_text,
    _source_offer_text,
    _snapshot_api_url,
    _snapshot_tree_source_code,
    _git_blob_oid,
    _check_oci_native_closure,
    _check_oci_device_policy,
    _check_oci_namespace_policy,
    _check_container_build_command,
    _check_source4_topology,
    _check_workload_gpu_activity,
    _parse_rocprof_activity,
    _gpu_smoke_code,
    _gpu_environment,
    _host_observation_code,
    _host_bound_execution_code,
    _parse_cupti_activity,
    _runtime_plugin_probe_code,
    _runtime_python_probe_code,
    _runtime_probe_environment,
    _python_import_targets,
    _check_wheel_installation,
    _hardware_digest,
    _device_digest,
    _platform_probe_code,
    _platform_tool_queries,
    _platform_device_candidates,
    _rdma_endpoint_observation_code,
    _clang_dynamic_loads,
    _execution_input_path,
    _python_dynamic_inventory,
    _profiler_consumers,
    _shell_logical_text,
    _inventory_generator_digest,
    _repository_entries,
    _source_inventory,
    _release_inventory,
    _source_tree_digest,
    _lfs_pointer,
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
STRESS_ORCHESTRATIONS = {}
HOST_RUNTIME_INPUTS = {
    "/usr/lib/locale/C.utf8/LC_CTYPE",
    "/usr/lib/locale/locale-archive",
    "/usr/lib/x86_64-linux-gnu/gconv/gconv-modules.cache",
}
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
        "production": {"execution_id": "pending", "process_id": "process0", "device_id": "device0"},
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
        "testcase_ids": [run_id],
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
            "evidence_mode": "validator-fixture",
            "source_commit": COMMIT,
            "source_repository": "https://github.com/cjolivier01/DeepStream.git",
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


def _set_test_id(test, test_id):
    test["test_id"] = test_id
    test["testcase_ids"] = [test_id]


def make_test_result(outcome="passed"):
    result = {
        "test_id": "test",
        "behavior_ids": ["probe/artifact"],
        "artifact_paths": ["libprobe.so"],
        "evidence_role": "positive",
        "outcome": outcome,
        "expected": 1,
        "testcase_ids": ["test"],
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
        _set_test_id(run["test_results"][0], f"test-{kind}")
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


def _source_identity(data):
    return {"source_commit": data["evaluation_commit"], "source_tree_digest": data["baseline_catalog"]["source_tree_digest"]}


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
        manifest = next(item for item in data["install_manifests"] if item["backend"] == backend)
        for artifact in manifest["artifacts"]:
            if artifact["file_type"] != "wheel" or artifact["path"] not in record["artifact_digests"] or not artifact.get("native_members"):
                continue
            wheel = inspect_wheel(Path(record["root"]) / artifact["path"])
            members = {member["path"]: member for member in wheel["native_elf_members"]}
            for member in artifact["native_members"]:
                inspection = members[member["path"]]["inspection"]
                member["rpath"] = inspection["rpath"]
                member["runpath"] = inspection["runpath"]
                member["elf_needed"] = inspection["needed"]
        objects = record.setdefault("dependency_objects", {})
        for dependency in record["elf_dependencies"]:
            resolved = dependency["resolved_path"]
            wheel_artifact, separator, wheel_member = resolved.partition(":")
            if separator and wheel_artifact in record.get("wheel_extraction_roots", {}):
                path = Path(record["wheel_extraction_roots"][wheel_artifact]) / wheel_member
                for mapping in (objects, record.setdefault("external_mount_objects", {})):
                    for key in list(mapping):
                        if key.startswith(f"{wheel_artifact}:") and key != resolved:
                            mapping.pop(key)
                objects.pop(resolved, None)
                record.setdefault("external_mount_objects", {})[resolved] = {
                    "path": str(path),
                    "digest": "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest(),
                }
                continue
            if resolved in objects:
                existing = Path(objects[resolved]["path"])
                if existing.is_file():
                    objects[resolved]["digest"] = "sha256:" + hashlib.sha256(existing.read_bytes()).hexdigest()
                    continue
                del objects[resolved]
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
                **_source_identity(data),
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


def _stress_clock_domain(data):
    observation = data["acceptance_run"].get("host_observation")
    if observation is None:
        return {"host": socket.gethostname(), "host_id": Path("/etc/machine-id").read_text().strip()}
    return {"host": observation["host"], "host_id": observation["host_id"]}


def _stress_session_id(data, run):
    identity = {
        "acceptance_run_id": run["acceptance_run_id"],
        "behavior_workloads": sorted(
            (behavior_id, digest)
            for behavior_id, digest in run["workload_digests"].items()
            if any(behavior_id in test["behavior_ids"] for test in run["test_results"])
        ),
    }
    return "stress-session-" + hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _refresh_stress_sessions(data):
    groups = {}
    for component in _iter_leaves(data["components"]):
        for run in component["validation_runs"]:
            if run["kind"] != "stress" or run["stress"].get("raw_digest") not in data.get("stress_evidence", {}):
                continue
            raw = data["stress_evidence"][run["stress"]["raw_digest"]]
            groups.setdefault(raw.get("session_id", _stress_session_id(data, run)), []).append((run, raw))
    sessions = {}
    for session_id, participants in groups.items():
        if len(participants) != 2 or {run["backend"] for run, _ in participants} != {"amd", "nvidia"}:
            continue
        workers = []
        orchestration = STRESS_ORCHESTRATIONS.get(id(data), {})
        observations = orchestration.get("observations", {})
        if any(run["run_id"] not in observations for run, _ in participants):
            raise ValueError(f"missing coordinator observation for stress session {session_id}")
        released_wall_ns = orchestration.get("released") or min(observations[run["run_id"]]["started_wall_ns"] for run, _ in participants)
        for run, raw in sorted(participants, key=lambda item: item[0]["backend"]):
            invocation = json.loads(Path(run["execution"]["invocation_path"]).read_text())
            terminal = json.loads(Path(run["execution"]["terminal_path"]).read_text())
            observation = observations[run["run_id"]]
            workers.append({
                "run_id": run["run_id"],
                "backend": run["backend"],
                "execution_id": raw["execution_id"],
                "raw_digest": run["stress"]["raw_digest"],
                "ready_wall_ns": orchestration.get("ready", {}).get(run["run_id"], released_wall_ns),
                "started_wall_ns": invocation["started_wall_ns"],
                "ended_wall_ns": terminal["ended_wall_ns"],
                "coordinator_ready_wall_ns": observation["ready_wall_ns"],
                "coordinator_started_wall_ns": observation["started_wall_ns"],
                "coordinator_ended_wall_ns": observation["ended_wall_ns"],
                "coordinator_process_id": observation["process_id"],
                "process_id": raw.get("process_id"),
                "time_namespace": raw.get("time_namespace"),
                "coordinator_ready_execution": observation["ready_execution"],
                "coordinator_spawn_execution": observation["spawn_execution"],
                "coordinator_completion_execution": observation["completion_execution"],
            })
        session = {
            "schema": "deepstream-rocm-stress-session-v1",
            "session_id": session_id,
            "clock_id": "coordinator-wall",
            "clock_domain": orchestration["clock_domain"],
            "coordinator_id": orchestration["coordinator_id"],
            "evidence_path": str(_evidence_root(data) / f"{session_id}.json"),
            "barrier": {
                "participant_run_ids": sorted(worker["run_id"] for worker in workers),
                "released_wall_ns": released_wall_ns,
                "release_execution": orchestration.get("release_execution"),
            },
            "workers": workers,
        }
        session["record_digest"] = _digest(session)
        Path(session["evidence_path"]).write_bytes(json.dumps(session, sort_keys=True, separators=(",", ":")).encode())
        sessions[session_id] = session
    data["stress_sessions"] = sessions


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
                "execution_id": run["execution"]["execution_id"],
                "run_id": run["run_id"],
                "acceptance_run_id": run["acceptance_run_id"],
                "session_id": _stress_session_id(data, run),
                "process_id": terminal["process_id"],
                "time_namespace": terminal["process_namespaces"].get("time"),
                "started_monotonic_ns": invocation["started_monotonic_ns"],
                "ended_monotonic_ns": terminal["ended_monotonic_ns"],
            }
            path = Path(run["evidence_root"]) / evidence["evidence_path"]
            path.write_bytes(json.dumps(evidence, sort_keys=True, separators=(",", ":")).encode())
            digest = _digest(evidence)
            data["stress_evidence"][digest] = evidence
            stress["raw_digest"] = digest
    _refresh_stress_sessions(data)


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
                    "endpoint_observation_digests": {endpoint: observation["digest"] for endpoint, observation in test["endpoint_observations"].items()},
                    "endpoint_result_digests": {endpoint: observation["result_digest"] for endpoint, observation in test["endpoint_observations"].items()},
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


def _bind_performance_execution(data, run, workload_pid):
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
    platform = next(item for item in data["evaluation_platforms"] if item["id"] == run["platform_id"])
    profiler["production"] = {
        "execution_id": execution_id,
        "process_id": str(workload_pid),
        "device_id": platform.get("device", {}).get("uuid", "device0"),
    }
    for record in [*profiler["activities"], *profiler["observations"], *performance.get("memory_records", []), *performance.get("expected_memory_consumers", [])]:
        record["process_id"] = profiler["production"]["process_id"]
        record["device_id"] = profiler["production"]["device_id"]
    profiler["evidence_path"] = f"{run['run_id']}-profiler.json"
    profiler_digest = _digest(profiler)
    data["memory_evidence"][profiler_digest] = profiler
    performance["profiler_digest"] = profiler_digest
    if baseline is not None:
        refresh_baseline(baseline)
    deadline = max(record["end_ns"] for record in sample["samples"])
    remaining = deadline - time.monotonic_ns()
    if remaining > 5_000_000_000:
        raise ValueError(f"performance sample deadline exceeds execution interval: started={started} deadline={deadline} now={time.monotonic_ns()}")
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


def _shared_stress_execution(data, run, orchestration=None):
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
    if orchestration is None:
        orchestration = STRESS_ORCHESTRATIONS.setdefault(id(data), {
            "barrier": None, "lock": threading.Lock(), "ready": {}, "released": None,
            "observations": {}, "coordinator_id": f"fixture-coordinator-{os.getpid()}",
            "clock_domain": _stress_clock_domain(data),
        })
    def coordinator_record(kind, record_id, parent_id, target_id, target_process_id):
        code = _stress_coordinator_observation_code(kind, orchestration["coordinator_id"], target_id, target_process_id)
        record = execute(
            ["/usr/bin/python3", "-I", "-S", "-B", "-c", code],
            cwd=root, evidence_root=_evidence_root(data), execution_id=record_id,
            acceptance_run_id=run["acceptance_run_id"], parent_execution_id=parent_id,
            environment=_runtime_probe_environment(), source_commit=data["evaluation_commit"],
            source_tree_digest=data["baseline_catalog"]["source_tree_digest"],
        )
        terminal = json.loads(Path(record["terminal_path"]).read_text())
        return record, json.loads(Path(terminal["stdout_path"]).read_text())

    ready_record, ready_observation = coordinator_record("ready", f"{execution_id}-coordinator-ready-{id(orchestration):x}", "driver", execution_id, 0)
    with orchestration["lock"]:
        orchestration["ready"][run["run_id"]] = ready_observation["observed_wall_ns"]
        orchestration["observations"][run["run_id"]] = {
            "ready_execution": ready_record,
            "ready_wall_ns": ready_observation["observed_wall_ns"],
        }
    if orchestration["barrier"] is not None:
        orchestration["barrier"].wait()
        with orchestration["lock"]:
            if orchestration["released"] is None:
                session_id = _stress_session_id(data, run)
                release_record, release_observation = coordinator_record("release", f"{session_id}-coordinator-release", "driver", session_id, 0)
                orchestration["release_execution"] = release_record
                orchestration["released"] = release_observation["observed_wall_ns"]

    def observe_spawn(process):
        spawn_record, spawn_observation = coordinator_record("spawn", f"{execution_id}-coordinator-spawn", execution_id, execution_id, process.pid)
        with orchestration["lock"]:
            orchestration["observations"][run["run_id"]].update(
                spawn_execution=spawn_record,
                started_wall_ns=spawn_observation["observed_wall_ns"], process_id=process.pid,
            )

    def observe_complete(process):
        completion_record, completion_observation = coordinator_record("completion", f"{execution_id}-coordinator-completion", execution_id, execution_id, process.pid)
        with orchestration["lock"]:
            orchestration["observations"][run["run_id"]].update(
                completion_execution=completion_record,
                ended_wall_ns=completion_observation["observed_wall_ns"],
            )
        _refresh_source4_stage_evidence(data, target_run=run, force=True, stdout_path=root / (hashlib.sha256(execution_id.encode()).hexdigest()[:24] + ".stdout"))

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
        on_spawn=observe_spawn,
        on_complete=observe_complete,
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
    document["session_id"] = _stress_session_id(data, run)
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
    for pattern in ("rocm-production.json",):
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
    _materialize_installs(data)
    for manifest in data["install_manifests"]:
        _refresh_archive(data, manifest["backend"])
    methods = []

    def source_digest(path):
        return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def compiler_output_digest(argv, output, environment):
        original = output.read_bytes()
        mode = output.stat().st_mode
        try:
            subprocess.run(
                [argument.replace("/usr/bin/cc", environment["CC"]) for argument in argv],
                cwd=environment["DS_ROOT"],
                env=environment,
                check=True,
                capture_output=True,
            )
            output.chmod(mode)
            return "sha256:" + hashlib.sha256(output.read_bytes()).hexdigest()
        except Exception:
            output.write_bytes(original)
            output.chmod(mode)
            raise

    def bind_compiled_artifact(manifest, build, package, path, digest):
        backend = manifest["backend"]
        build["artifact_digests"][path] = digest
        for artifact in manifest["artifacts"]:
            if artifact["path"] == path:
                artifact["digest"] = digest
                if artifact["file_type"] == "elf":
                    inspection = inspect_elf_bytes((Path(manifest["root"]) / path).read_bytes(), path)
                    artifact["rpath"] = inspection["rpath"]
                    artifact["runpath"] = inspection["runpath"]
                    artifact["elf_needed"] = inspection["needed"]
        for collection in (package["artifacts"], package["payload_entries"]):
            for artifact in collection:
                if artifact["path"] == path:
                    artifact["digest"] = digest
        for component in _iter_leaves(data["components"]):
            for run in component["validation_runs"]:
                if run["backend"] == backend and path in run["artifact_digests"]:
                    run["artifact_digests"][path] = digest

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
            arguments = ["/usr/bin/cc", "-shared", "-nostdlib", "-Wl,--build-id=none"]
            linked = next((dependency for dependency in build.get("elf_dependencies", []) if dependency["relationship"] == "direct" and dependency["resolved_path"] in build.get("dependency_objects", {})), None)
            audited = next((dependency for dependency in build.get("elf_dependencies", []) if dependency["relationship"] == "audit" and dependency["resolved_path"] in build.get("dependency_objects", {})), None)
            if linked is not None or audited is not None:
                dependency = audited or linked
                dependency_path = Path(build["dependency_objects"][dependency["resolved_path"]]["path"])
                arguments.extend(["-x", "assembler-with-cpp", str(repository / f"src/probe_{backend}_linked.s"), "-x", "none", "-Wl,--no-as-needed,-soname,libprobe.so"])
                if audited is not None:
                    arguments.extend(["-Wl,-rpath,$ORIGIN", f"-Wl,--audit,{dependency_path}"])
                else:
                    arguments.extend([f"-Wl,-rpath,{dependency_path.parent}:$ORIGIN", str(dependency_path)])
                arguments.extend(["-o", str(output)])
                finalize = "/bin/chmod 777 " + shlex.quote(str(output))
            else:
                arguments.extend(["-Wl,-rpath,$ORIGIN", "-Wl,-soname,libprobe.so", "-s", "-x", "assembler-with-cpp", str(repository / f"src/probe_{backend}.s"), "-o", str(output)])
                finalize = "/usr/bin/strip --strip-all " + shlex.quote(str(output)) + " && /bin/chmod 777 " + shlex.quote(str(output))
            compiled_digest = compiler_output_digest(arguments, output, execution_environment)
            bind_compiled_artifact(manifest, build, package, "libprobe.so", compiled_digest)
            if not any(dependency["relationship"] == "dynamic" and dependency["needed"] == "libprobe.so" for dependency in build["elf_dependencies"]):
                build["elf_dependencies"].append({
                    "artifact_path": "libprobe.so",
                    "needed": "libprobe.so",
                    "resolved_path": "libprobe.so",
                    "relationship": "dynamic",
                })
            build["dependency_free_artifacts"] = [path for path in build["dependency_free_artifacts"] if path != "libprobe.so"]
            build["dependency_free_evidence"].pop("libprobe.so", None)
            external_object = root / f"dependency-{backend}" / "libprobe.so"
            external_object.parent.mkdir(exist_ok=True)
            external_object.write_bytes(output.read_bytes())
            build["external_mount_objects"] = {"libprobe.so": {"path": str(external_object), "digest": compiled_digest}}
            build["dependency_objects"]["libprobe.so"] = {"path": str(output), "digest": compiled_digest}
            if not any(replacement["from"] == "libprobe.so" for replacement in build["dependency_replacements"]):
                build["dependency_replacements"].append({
                    "from": "libprobe.so",
                    "to": "libprobe.so",
                    "disposition": "external-runtime",
                    "version": "1",
                    "revision": "v1",
                    "destination": "libprobe.so",
                    "digest": compiled_digest,
                    "external_evidence": {"digest": compiled_digest, "location": "libprobe.so", "license": "Apache-2.0"},
                    "license": "Apache-2.0",
                    "consumer": "probe",
                })
            compile_methods.extend([
                (
                    f"compile-{backend}-libprobe",
                    arguments,
                    {"libprobe.so": compiled_digest},
                    [],
                ),
                (
                    f"finalize-{backend}-libprobe",
                    ["/bin/sh", "-c", finalize],
                    {"libprobe.so": compiled_digest},
                    [f"compile-{backend}-libprobe"],
                ),
            ])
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
        source4_arguments = ["/usr/bin/cc", "-static-pie", "-nostdlib", "-Wl,--build-id=none", "-s", "-Wl,--export-dynamic", "-x", "assembler-with-cpp", str(repository / f"src/app_{backend}.s"), "-o", str(Path(manifest["root"]) / SOURCE4_APP_PATH)]
        source4_compile_digest = compiler_output_digest(source4_arguments, Path(manifest["root"]) / SOURCE4_APP_PATH, execution_environment)
        bind_compiled_artifact(manifest, build, package, SOURCE4_APP_PATH, source4_compile_digest)
        _refresh_package_legal_metadata(data)
        compile_methods.extend([
            (
                f"compile-{backend}-source4-app",
                source4_arguments,
                {SOURCE4_APP_PATH: source4_compile_digest},
                [f"finalize-{backend}-libprobe"] if "libprobe.so" in build["artifact_digests"] else [],
            ),
            (
                f"finalize-{backend}-source4-app",
                ["/bin/sh", "-c", "/usr/bin/strip --strip-all " + shlex.quote(str(Path(manifest["root"]) / SOURCE4_APP_PATH)) + " && /bin/chmod 777 " + shlex.quote(str(Path(manifest["root"]) / SOURCE4_APP_PATH))],
                {SOURCE4_APP_PATH: build["artifact_digests"][SOURCE4_APP_PATH]},
                [f"compile-{backend}-source4-app"],
            ),
            (
                f"copy-{backend}-source4-config",
                ["/bin/sh", "-c", shlex.join(["/bin/cp", f"configs/source4-{backend}.txt", str(Path(manifest["root"]) / SOURCE4_CONFIG_PATH)]) + " && /bin/chmod 666 " + shlex.quote(str(Path(manifest["root"]) / SOURCE4_CONFIG_PATH))],
                {SOURCE4_CONFIG_PATH: build["artifact_digests"][SOURCE4_CONFIG_PATH]},
                [f"finalize-{backend}-source4-app"],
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
        for entry in package["package_metadata"]:
            destination = Path(manifest["root"]) / entry["path"]
            metadata_operations.extend([
                f"Path({str(destination.parent)!r}).mkdir(parents=True, exist_ok=True)",
                f"Path({str(destination)!r}).write_text({entry['text']!r})",
                f"Path({str(destination)!r}).chmod(0o666)",
            ])
        metadata_script = "from pathlib import Path;" + ";".join(metadata_operations)
        compile_methods[-1][1][2] += " && " + shlex.join(["/usr/bin/python3", "-c", metadata_script])
        compile_methods[-1][2].update({entry["path"]: entry["digest"] for entry in package["package_metadata"]})
        for method_id, argv, outputs, depends_on in compile_methods:
            method_type = "compilation" if method_id.startswith("compile-") else "auxiliary"
            dependency_file = str(root / f"{method_id}.d") if method_type == "compilation" else None
            if dependency_file is not None:
                argv = [*argv, "-nostdinc", "-MD", "-MF", dependency_file]
            link_inputs = [str(dependency_path)] if method_id == f"compile-{backend}-libprobe" and (linked is not None or audited is not None) else []
            argv = [argument.replace("/usr/bin/cc", execution_environment["CC"]) for argument in argv]
            if method_id == f"compile-{backend}-libprobe":
                source_path = repository / f"src/probe_{backend}{'_linked' if linked or audited else ''}.s"
                source_inputs = {str(source_path): source_digest(source_path)}
                if linked is not None or audited is not None:
                    source_inputs[str(dependency_path)] = source_digest(dependency_path)
            elif method_id == f"finalize-{backend}-libprobe":
                output_path = Path(manifest["root"]) / "libprobe.so"
                source_inputs = {str(output_path): outputs["libprobe.so"]}
            elif method_id == f"compile-{backend}-source4-app":
                source_path = repository / f"src/app_{backend}.s"
                source_inputs = {str(source_path): source_digest(source_path)}
            elif method_id == f"finalize-{backend}-source4-app":
                output_path = Path(manifest["root"]) / SOURCE4_APP_PATH
                source_inputs = {str(output_path): outputs[SOURCE4_APP_PATH]}
            elif method_id == f"copy-{backend}-source4-config":
                source_path = repository / f"configs/source4-{backend}.txt"
                source_inputs = {str(source_path): source_digest(source_path)}
            else:
                source_inputs = {str(repository / "build/fixture_wheel_worker.py"): source_digest(repository / "build/fixture_wheel_worker.py")}
            operation = None
            if method_type == "auxiliary":
                if method_id.startswith("finalize-"):
                    operation = "native-finalize" if any("/usr/bin/strip" in argument for argument in argv) else "metadata"
                elif method_id.startswith("build-"):
                    operation = "wheel-build"
                else:
                    operation = "install-assets"
            methods.append({
                "id": method_id,
                "kind": "build",
                "method_type": method_type,
                "operation": operation,
                "depends_on": depends_on,
                "root": manifest["root"],
                "cwd": manifest["root"] if method_id.startswith(("compile-", "build-")) else str(repository),
                "environment": execution_environment,
                "argv": argv,
                "outputs": outputs,
                "links": {},
                "source_inputs": source_inputs,
                **({"dependency_file": dependency_file, "link_inputs": link_inputs} if method_type == "compilation" else {}),
            })
        build["production_method_ids"] = [method[0] for method in compile_methods]
        spec_path = root / f"package-{backend}-spec.json"
        _refresh_archive(data, backend)
        spec = {"backend": backend, "install_root": manifest["root"], "outputs": package["outputs"]}
        spec_path.write_bytes(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode())
        spec_path.chmod(0o644)
        method_id = f"package-{backend}"
        methods.append({
            "id": method_id,
            "kind": "package",
            "method_type": "package",
            "operation": "archive-package",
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
        "executable_allowlist": {
            alias: entry["digest"]
            for entry in json.loads(Path(acceptance["host_allowlist_path"]).read_text())["executables"]
            for alias in {entry["path"], str(Path(entry["path"]).resolve())}
        } if Path(acceptance["host_allowlist_path"]).is_file() else {},
        "sealed_source_roots": [
            str(repository),
            str(root),
            *acceptance["gitlink_roots"].values(),
            *(environment["deps_root"] for environment in acceptance["backend_environments"].values()),
            *(str(Path(evidence["path"]).parent) for record in data["build_records"] for evidence in record.get("dependency_objects", {}).values()),
        ],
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


def _host_observation_reference(path):
    path = Path(path)
    return {"path": str(path), "digest": "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()}


def _run_platform_queries(root, backend, tool_path, device_tool_path, execution_id, acceptance_run_id, parent_execution_id=None, source_identity=None):
    query_executions = {}
    for name, argv in _platform_tool_queries(backend, tool_path, device_tool_path).items():
        observation_path = root / f"{execution_id}-{name}-host.json"
        query_executions[name] = execute(
            ["/usr/bin/python3", "-I", "-S", "-B", "-c", _host_bound_execution_code(argv, str(observation_path))],
            cwd=root,
            evidence_root=root,
            execution_id=f"{execution_id}-{name}",
            acceptance_run_id=acceptance_run_id,
            parent_execution_id=parent_execution_id,
            environment=_gpu_environment(backend),
            **(source_identity or {}),
        )
    return query_executions


def _run_platform_probe(root, backend, tool_path, device_tool_path, execution_id, acceptance_run_id, parent_execution_id=None, source_identity=None):
    query_executions = _run_platform_queries(root, backend, tool_path, device_tool_path, execution_id, acceptance_run_id, parent_execution_id, source_identity)
    output_paths = {
        name: json.loads(Path(execution["terminal_path"]).read_text())["stdout_path"]
        for name, execution in query_executions.items()
    }
    info_execution = execute(
        ["/usr/bin/python3", "-I", "-S", "-c", _platform_probe_code(backend, output_paths["gpu"], output_paths["device"])],
        cwd=root,
        evidence_root=root,
        execution_id=execution_id,
        acceptance_run_id=acceptance_run_id,
        parent_execution_id=parent_execution_id,
        environment=_gpu_environment(backend),
        **(source_identity or {}),
    )
    info_path = root / (hashlib.sha256(info_execution["execution_id"].encode()).hexdigest()[:24] + ".stdout")
    return info_execution, info_path, json.loads(info_path.read_text()), query_executions


def _run_rdma_endpoint(data, run, test, endpoint, execution_id, command_environment, on_complete=None):
    root = _evidence_root(data)
    cwd = Path(data["acceptance_run"]["repository_root"])
    platform = next(item for item in data["evaluation_platforms"] if item["id"] == endpoint)
    command_observation_path = root / f"{execution_id}-command-host.json"
    command_execution = execute(
        ["/usr/bin/python3", "-I", "-S", "-B", "-c", _host_bound_execution_code(shlex.split(test["command"]), str(command_observation_path))],
        cwd=cwd,
        evidence_root=root,
        execution_id=f"{execution_id}-command",
        acceptance_run_id=run["acceptance_run_id"],
        parent_execution_id=run["execution"]["execution_id"],
        environment=command_environment,
        **_source_identity(data),
    )
    query_executions = _run_platform_queries(
        root,
        run["backend"],
        platform["physical_evidence"]["info"]["tool_path"],
        platform["physical_evidence"]["info"]["device_tool_path"],
        execution_id,
        run["acceptance_run_id"],
        run["execution"]["execution_id"],
        _source_identity(data),
    )
    command_terminal = json.loads(Path(command_execution["terminal_path"]).read_text())
    output_paths = {
        name: json.loads(Path(execution["terminal_path"]).read_text())["stdout_path"]
        for name, execution in query_executions.items()
    }
    observation_path = root / f"endpoint-{run['run_id']}-{test['test_id']}-{endpoint}.json"
    code = _rdma_endpoint_observation_code(
        run["backend"],
        output_paths["gpu"],
        output_paths["device"],
        command_execution["execution_id"],
        command_terminal["stdout_path"],
        command_terminal["stderr_path"],
        command_terminal["exit_code"],
        platform["device"]["uuid"],
        run["rdma_interfaces"][endpoint],
        str(observation_path),
        data["acceptance_run"]["evidence_mode"] == "production",
    )
    execution = execute(
        ["/usr/bin/python3", "-I", "-S", "-B", "-c", code],
        cwd=cwd,
        evidence_root=root,
        execution_id=execution_id,
        acceptance_run_id=run["acceptance_run_id"],
        parent_execution_id=run["execution"]["execution_id"],
        environment={**command_environment, "PYTHONDONTWRITEBYTECODE": "1"},
        **_source_identity(data),
        on_complete=on_complete,
    )
    observation = {
        "path": str(observation_path),
        "digest": "sha256:" + hashlib.sha256(observation_path.read_bytes()).hexdigest(),
        "result_digest": command_terminal["stdout_digest"],
        "command_execution": command_execution,
        "command_host_observation": _host_observation_reference(command_observation_path),
        "gpu_execution": query_executions["gpu"],
        "gpu_host_observation": _host_observation_reference(root / f"{execution_id}-gpu-host.json"),
        "device_execution": query_executions["device"],
        "device_host_observation": _host_observation_reference(root / f"{execution_id}-device-host.json"),
    }
    return execution, observation


def _refresh_physical_gpu_evidence(data):
    root = _evidence_root(data)
    acceptance = data["acceptance_run"]
    host_execution = execute(
        ["/usr/bin/python3", "-I", "-S", "-B", "-c", _host_observation_code()],
        cwd=root,
        evidence_root=root,
        execution_id="host-observation",
        acceptance_run_id=acceptance["id"],
        parent_execution_id="driver",
        environment={"PATH": "/usr/bin:/bin"},
        **_source_identity(data),
    )
    host_path = root / (hashlib.sha256(host_execution["execution_id"].encode()).hexdigest()[:24] + ".stdout")
    host_document = json.loads(host_path.read_text())
    acceptance["host_observation"] = {
        "execution": host_execution,
        "output_path": str(host_path),
        "output_digest": "sha256:" + hashlib.sha256(host_path.read_bytes()).hexdigest(),
        **host_document,
    }
    for platform in data["evaluation_platforms"]:
        backend = platform["backend"]
        if backend == "amd":
            tool_path = "/home/colivier/.local/rocm/bin/rocminfo"
            device_tool_path = "/home/colivier/.local/rocm/bin/amd-smi"
            library_path = "/home/colivier/.local/rocm/lib/libamdhip64.so"
        else:
            tool_path = device_tool_path = "/usr/bin/nvidia-smi"
            library_path = "/usr/lib/x86_64-linux-gnu/libcuda.so.1"
        environment = _gpu_environment(backend)
        info_execution, info_path, probe, query_executions = _run_platform_probe(
            root, backend, tool_path, device_tool_path, f"platform-info-{platform['id']}", data["acceptance_run"]["id"], "driver", _source_identity(data),
        )
        ordinal = platform.get("device", {}).get("ordinal", 0)
        candidates = _platform_device_candidates(backend, probe)
        device, driver_version = next((device, driver) for device, driver in candidates if device["ordinal"] == ordinal)
        smoke_observation_path = root / f"platform-smoke-{platform['id']}-host.json"
        smoke_execution = execute(
            ["/usr/bin/python3", "-I", "-S", "-B", "-c", _host_bound_execution_code(["/usr/bin/python3", "-I", "-S", "-c", _gpu_smoke_code(backend, library_path, device)], str(smoke_observation_path))],
            cwd=root,
            evidence_root=root,
            execution_id=f"platform-smoke-{platform['id']}",
            acceptance_run_id=data["acceptance_run"]["id"],
            parent_execution_id="driver",
            environment=environment,
            **_source_identity(data),
        )
        smoke_path = root / (hashlib.sha256(smoke_execution["execution_id"].encode()).hexdigest()[:24] + ".stdout")
        platform["host"] = probe["host"]
        platform["host_id"] = probe["host_id"]
        platform["device"] = device
        platform["driver"] = driver_version
        platform["physical_evidence"] = {
            "info": {
                "execution": info_execution,
                "gpu_execution": query_executions["gpu"],
                "device_execution": query_executions["device"],
                "gpu_host_observation": _host_observation_reference(root / f"platform-info-{platform['id']}-gpu-host.json"),
                "device_host_observation": _host_observation_reference(root / f"platform-info-{platform['id']}-device-host.json"),
                "output_path": str(info_path),
                "output_digest": "sha256:" + hashlib.sha256(info_path.read_bytes()).hexdigest(),
                "tool_path": tool_path,
                "device_tool_path": device_tool_path,
            },
            "smoke": {"execution": smoke_execution, "host_observation": _host_observation_reference(smoke_observation_path), "output_path": str(smoke_path), "output_digest": "sha256:" + hashlib.sha256(smoke_path.read_bytes()).hexdigest()},
            "runtime_library": {"path": library_path, "digest": "sha256:" + hashlib.sha256(Path(library_path).read_bytes()).hexdigest()},
            "device": device,
            "marketing_name": device["marketing_name"],
            "driver_version": driver_version,
            "host": probe["host"],
            "host_id": probe["host_id"],
        }
        for manifest in data["install_manifests"]:
            if manifest["backend"] == backend:
                manifest["toolchain"]["driver_version"] = driver_version
        for package in data["package_records"]:
            if package["backend"] == backend:
                package["toolchain"]["driver_version"] = driver_version
    for component in _iter_leaves(data["components"]):
        for run in component["validation_runs"]:
            platform = next(item for item in data["evaluation_platforms"] if item["id"] == run["platform_id"])
            run["host"] = platform["host"]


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
                    for evidence in {**record.get("dependency_objects", {}), **record.get("external_mount_objects", {})}.values()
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
        if production_manifest is not None and acceptance["driver_execution"]["exit_code"] != 0:
            terminal = json.loads(Path(acceptance["driver_execution"]["terminal_path"]).read_text())
            stderr = Path(terminal["stderr_path"]).read_text(errors="replace")
            stdout = Path(terminal["stdout_path"]).read_text(errors="replace")
            raise RuntimeError(f"acceptance driver exited {acceptance['driver_execution']['exit_code']}: {stderr}\n{stdout}")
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
            _bind_performance_execution(data, reference, process.pid)

        reference["execution"] = execute(
            shlex.split(reference["command"]),
            cwd=cwd,
            evidence_root=root,
            execution_id=f"baseline-{reference['run_id']}",
            acceptance_run_id="baseline-registry",
            environment=environment,
            **_source_identity(data),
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
        orchestration = {
            "barrier": threading.Barrier(len(stress_runs)),
            "lock": threading.Lock(),
            "ready": {},
            "released": None,
            "observations": {},
            "coordinator_id": f"fixture-coordinator-{os.getpid()}",
            "clock_domain": _stress_clock_domain(data),
        }
        STRESS_ORCHESTRATIONS[id(data)] = orchestration
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(stress_runs)) as executor:
            futures = [executor.submit(_shared_stress_execution, data, run, orchestration) for run in stress_runs]
            for future in futures:
                future.result()
    if repository.is_dir():
        _refresh_physical_gpu_evidence(data)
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
                        mounts=[
                            {"source": evidence["path"], "target": evidence["path"], "read_only": True}
                            for build in data["build_records"]
                            for evidence in {**build.get("dependency_objects", {}), **build.get("external_mount_objects", {})}.values()
                        ],
                        rocm_devices=True,
                        image_manifest_digest=container["image_digest"],
                        image_config_digest=container["config_digest"],
                        image_archive=Path(container["oci_archive_path"]),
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
                        _bind_performance_execution(data, run, _process.pid)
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
                    **_source_identity(data),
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

                endpoints = test.get("endpoint_platform_ids")
                if endpoints:
                    test["execution"], observation = _run_rdma_endpoint(
                        data, run, test, endpoints[0], f"test-{run['run_id']}-{test['test_id']}", environment, produce_test,
                    )
                    test["endpoint_observations"] = {endpoints[0]: observation}
                else:
                    test["execution"] = execute(
                        shlex.split(test["command"]),
                        cwd=cwd,
                        evidence_root=root,
                        execution_id=f"test-{run['run_id']}-{test['test_id']}",
                        acceptance_run_id=acceptance["id"],
                        parent_execution_id=run["execution"]["execution_id"],
                        environment=environment,
                        **_source_identity(data),
                        on_complete=produce_test,
                    )
                run["result_digests"][test["test_id"]] = "sha256:" + hashlib.sha256(stdout_path.read_bytes()).hexdigest()
                if endpoints:
                    remote_execution, observation = _run_rdma_endpoint(
                        data, run, test, endpoints[1], f"test-{run['run_id']}-{test['test_id']}-remote", environment,
                    )
                    test["endpoint_executions"] = {
                        endpoints[0]: test["execution"],
                        endpoints[1]: remote_execution,
                    }
                    test["endpoint_observations"][endpoints[1]] = observation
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
                **_source_identity(data),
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
    acceptance = data["acceptance_run"]
    resolutions = {}
    for prefix in ("", "vendor/probe/"):
        resolutions[f"factory-computed:{prefix}src/computed.c:type_name"] = ["v4l2h264enc"]
        key = f"dynamic-expression:{prefix}src/dynamic_config.c:self->protoLib"
        resolutions[key] = acceptance.get("runtime_inventory_resolutions", {}).get(key, ["libprobe.so"])
    document = json.dumps({"resolutions": resolutions}, sort_keys=True, separators=(",", ":")) + "\n"
    scanner = root / "commands" / "runtime-inventory"
    scanner.write_text(f"#!/bin/sh\nprintf '%s\\n' '{document}'\n")
    scanner.chmod(0o755)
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
        **_source_identity(data),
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
                        **_source_identity(data),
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
            targets = _python_import_targets(wheel_path, artifact["path"])
            module_root = root / "runtime-python" / hashlib.sha256(artifact["path"].encode()).hexdigest()[:16]
            if module_root.exists():
                shutil.rmtree(module_root)
            with zipfile.ZipFile(wheel_path) as wheel:
                wheel.extractall(module_root)
                if artifact.get("native_members"):
                    for build in data["build_records"]:
                        if build["backend"] == "amd" and artifact["path"] in build["artifact_digests"]:
                            build.setdefault("wheel_extraction_roots", {})[artifact["path"]] = str(module_root)
                for member in artifact.get("native_members", []):
                    member_path = f"{artifact['path']}:{member['path']}"
                    destination = module_root / member["path"]
                    native_targets.append((member_path, destination))
                    plugin_index += 1
        for build in data["build_records"]:
            if build["backend"] != "amd":
                continue
            for dependency in build["elf_dependencies"]:
                if dependency["relationship"] != "dynamic":
                    continue
                evidence = build["dependency_objects"].get(dependency["resolved_path"])
                if evidence is None:
                    continue
                if dependency["artifact_path"] == artifact["path"] or not any(item["file_type"] == "elf" and item["path"] == dependency["artifact_path"] for item in manifest["artifacts"]):
                    if all(member_path != dependency["artifact_path"] for member_path, _ in native_targets):
                        native_targets.append((dependency["artifact_path"], Path(evidence["path"])))
        for member_path, library_path in native_targets:
            execution_id = f"runtime-plugin-{plugin_index}"
            dependencies = [
                str(Path(build["dependency_objects"][dependency["resolved_path"]]["path"]))
                for build in data["build_records"]
                if build["backend"] == "amd"
                for dependency in build["elf_dependencies"]
                if dependency["relationship"] in {"dynamic", "audit", "filter"} and dependency["artifact_path"] == member_path and dependency["resolved_path"] in build["dependency_objects"]
            ]
            code = _runtime_plugin_probe_code(str(library_path), dependencies)
            execution = execute(
                ["/usr/bin/python3", "-I", "-S", "-B", "-c", code],
                cwd=root,
                evidence_root=root,
                execution_id=execution_id,
                acceptance_run_id=acceptance["id"],
                parent_execution_id="driver",
                environment=_runtime_probe_environment(),
                **_source_identity(data),
            )
            stdout_path = root / (hashlib.sha256(execution_id.encode()).hexdigest()[:24] + ".stdout")
            plugin_checks[member_path] = {
                "execution": execution,
                "target": str(library_path),
                "output_digest": "sha256:" + hashlib.sha256(stdout_path.read_bytes()).hexdigest(),
            }
            plugin_index += 1
        if artifact["file_type"] == "wheel":
            for name, target in targets.items():
                module = target["module"]
                import_root = module_root / target["install_prefix"]
                module_path = module_root / target["member"]
                execution_id = f"runtime-python-{hashlib.sha256(name.encode()).hexdigest()[:24]}"
                code = _runtime_python_probe_code(module, str(import_root), str(module_path), target["namespace"])
                execution = execute(
                    ["/usr/bin/python3", "-I", "-S", "-B", "-c", code],
                    cwd=root,
                    evidence_root=root,
                    execution_id=execution_id,
                    acceptance_run_id=acceptance["id"],
                    parent_execution_id="driver",
                    environment=_runtime_probe_environment(),
                **_source_identity(data),
                )
                stdout_path = root / (hashlib.sha256(execution_id.encode()).hexdigest()[:24] + ".stdout")
                python_checks[name] = {
                    "execution": execution,
                    "target": str(module_path),
                    "module": module,
                    "namespace": target["namespace"],
                    "wheel_root": str(module_root),
                    "import_root": str(import_root),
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
    if acceptance.get("source_mirror"):
        source_mirror = acceptance["source_mirror"]
        cache_entries.append({
            "url": acceptance["source_repository"],
            "path": source_mirror["path"],
            "digest": source_mirror["digest"],
            "kind": "bare-git",
            "revision": source_mirror["revision"],
            "tree_id": source_mirror["tree_id"],
            "checkout_digest": source_mirror["checkout_digest"],
            "lfs_objects": source_mirror.get("lfs_objects", {}),
        })
        for path, mirror in acceptance.get("source_gitlink_mirrors", {}).items():
            cache_entries.append({
                "url": f"{acceptance['source_repository']}#{path}",
                "path": mirror["path"],
                "digest": mirror["digest"],
                "kind": "bare-git",
                "revision": mirror["revision"],
                "tree_id": mirror["tree_id"],
                "checkout_digest": mirror["checkout_digest"],
                "lfs_objects": mirror.get("lfs_objects", {}),
            })
    mirrored_repositories = set()
    for lock in acceptance.get("dependency_locks", {}).values():
        if lock["repository"] not in mirrored_repositories:
            mirrored_repositories.add(lock["repository"])
            cache_entries.append({
                "url": lock["repository"],
                "path": lock["mirror_path"],
                "digest": lock["mirror_digest"],
                "kind": "bare-git",
                "revision": lock["revision"],
                "tree_id": lock["tree_id"],
                "checkout_digest": lock["checkout_digest"],
                "lfs_objects": lock.get("lfs_objects", {}),
            })
        for path, mirror in lock.get("gitlink_mirrors", {}).items():
            url = f"{lock['repository']}#{path}"
            if url in mirrored_repositories:
                continue
            mirrored_repositories.add(url)
            cache_entries.append({
                "url": url,
                "path": mirror["path"],
                "digest": mirror["digest"],
                "kind": "bare-git",
                "revision": mirror["revision"],
                "tree_id": mirror["tree_id"],
                "checkout_digest": mirror["checkout_digest"],
                "lfs_objects": mirror.get("lfs_objects", {}),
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
        "/usr/bin/bash", "/bin/sh", "/usr/bin/cc", "/usr/bin/strace", "/usr/bin/docker", "/usr/bin/python3", "/bin/cp", "/usr/bin/strip", "/bin/chmod", "/usr/bin/as", "/usr/bin/ld", "/usr/bin/gpg", str(Path("/sbin/ldconfig").resolve()), acceptance["inventory_frontend"]["path"],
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
        *(tool_path for platform in data["evaluation_platforms"] if "physical_evidence" in platform for tool_path in (platform["physical_evidence"]["info"]["tool_path"], platform["physical_evidence"]["info"]["device_tool_path"])),
    }
    for value in HOST_RUNTIME_INPUTS:
        candidate = Path(value)
        if candidate.is_file() and os.access(candidate, os.X_OK) and candidate.read_bytes()[:4] == b"\x7fELF":
            executable_paths.update((str(candidate), str(candidate.resolve())))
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
    for platform in data["evaluation_platforms"]:
        if "physical_evidence" in platform:
            add_immutable(platform["physical_evidence"]["runtime_library"]["path"], platform["physical_evidence"]["runtime_library"]["digest"], "system-runtime")
    add_immutable(execute.__code__.co_filename, "sha256:" + hashlib.sha256(Path(execute.__code__.co_filename).read_bytes()).hexdigest(), "source-runner")
    add_immutable(packaging.requirements.__file__, acceptance["wheelhouse_parser"]["digest"], "parser-module")
    runtime_identities = [*(record["build_execution"]["runtime_identity"] for record in data["container_records"] if record.get("build_execution"))]
    if "driver_image" in acceptance:
        runtime_identities.append(acceptance["driver_image"]["runtime_identity"])
    for identity in runtime_identities:
        for path_key, digest_key in (("runtime_path", "runtime_digest"), ("docker_cli_path", "docker_cli_digest"), ("buildx_path", "buildx_digest"), ("container_runtime_path", "container_runtime_digest")):
            add_immutable(identity.get(path_key), identity.get(digest_key), "system-runtime")
    for check in acceptance["runtime_python_checks"].values():
        terminal = json.loads(Path(check["execution"]["terminal_path"]).read_text())
        output = json.loads(Path(terminal["stdout_path"]).read_text())
        wheel_root = Path(check["wheel_root"]).resolve()
        for imported in output.get("imports", {}).values():
            for value in [imported.get("file"), *imported.get("path", [])]:
                if not value:
                    continue
                candidate = Path(value)
                if candidate.is_file() and not candidate.resolve().is_relative_to(wheel_root) and any(candidate.is_relative_to(root) for root in (Path("/usr/lib/python"), Path("/usr/local/lib/python"))):
                    HOST_RUNTIME_INPUTS.update((str(candidate), str(candidate.resolve())))
    for path in sorted(HOST_RUNTIME_INPUTS):
        candidate = Path(path)
        if candidate.is_file():
            kind = "system-python" if any(candidate.is_relative_to(root) for root in (Path("/usr/lib/python"), Path("/usr/local/lib/python"))) and candidate.suffix == ".py" else "system-runtime"
            add_immutable(candidate, "sha256:" + hashlib.sha256(candidate.read_bytes()).hexdigest(), kind)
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
            **_source_identity(data),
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
            image_archive=Path(container["oci_archive_path"]),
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
                **_source_identity(data),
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
            "permitted_uses": [
                *(["build", "inference", "test"] if document["amd_use"] else []),
                *(["redistribution"] if document["redistribution"] else []),
            ],
            "redistribution_terms": "AMD build and redistribution permitted" if document["redistribution"] else "No redistribution",
            "conditions": ["Retain upstream copyright and license notices."],
        }
        body_path = root / f"{label}-body.json"
        body_path.write_bytes(json.dumps(body, sort_keys=True, separators=(",", ":")).encode())
        body_digest = _digest(body)
        signature_path = root / f"{label}.sig"
        document_path = _evidence_root(data) / f"{label}.json"
        if document_path.is_file() and signature_path.is_file():
            try:
                existing = json.loads(document_path.read_text())
                authentication = existing["authenticated_provenance"]
                execution = authentication["verification_execution"]
                invocation = json.loads(Path(execution["invocation_path"]).read_text())
                signature_digest = "sha256:" + hashlib.sha256(signature_path.read_bytes()).hexdigest()
                reusable = (
                    {key: value for key, value in existing.items() if key != "authenticated_provenance"} == body
                    and authentication["body_digest"] == body_digest
                    and authentication["signature_digest"] == signature_digest
                    and authentication["key_id"] == fingerprint
                    and invocation["source_commit"] == data["evaluation_commit"]
                    and invocation["source_tree_digest"] == data["baseline_catalog"]["source_tree_digest"]
                )
                if reusable:
                    terminal = validate_execution_record(
                        execution,
                        acceptance_run_id=data["acceptance_run"]["id"],
                        parent_execution_id="driver",
                        require_success=True,
                    )["terminal"]
                    if authentication["status_path"] == terminal["stdout_path"] and authentication["status_digest"] == terminal["stdout_digest"]:
                        data.setdefault("grant_bodies", {})[body_digest] = str(body_path)
                        data.setdefault("grant_signatures", {})[signature_digest] = str(signature_path)
                        data.setdefault("trusted_keys", {})[fingerprint] = str(public_key)
                        data["baseline_catalog"].setdefault("trusted_grant_fingerprints", {})[fingerprint] = body["issuer"]
                        digest = "sha256:" + hashlib.sha256(document_path.read_bytes()).hexdigest()
                        documents[digest] = str(document_path)
                        return digest
            except (OSError, ValueError, KeyError, TypeError):
                pass
        subprocess.run(
            ["gpg", "--homedir", str(home), "--batch", "--yes", "--pinentry-mode", "loopback", "--passphrase", "", "--faked-system-time", "2000000000", "--local-user", fingerprint, "--detach-sign", "--output", str(signature_path), str(body_path)],
            check=True,
            capture_output=True,
        )
        signature_digest = "sha256:" + hashlib.sha256(signature_path.read_bytes()).hexdigest()
        argv = ["gpg", "--batch", "--homedir", str(home), "--status-fd", "1", "--no-default-keyring", "--keyring", str(public_key), "--verify", str(signature_path), str(body_path)]
        execution = execute(
            argv,
            cwd=root,
            evidence_root=root,
            execution_id=f"grant-verify-{label}",
            acceptance_run_id=data["acceptance_run"]["id"],
            parent_execution_id="driver",
            environment={"PATH": "/usr/bin:/bin"},
            **_source_identity(data),
        )
        data.setdefault("grant_bodies", {})[body_digest] = str(body_path)
        data.setdefault("grant_signatures", {})[signature_digest] = str(signature_path)
        data.setdefault("trusted_keys", {})[fingerprint] = str(public_key)
        data["baseline_catalog"].setdefault("trusted_grant_fingerprints", {})[fingerprint] = body["issuer"]
        terminal = json.loads(Path(execution["terminal_path"]).read_text())
        return write_document(label, {
            **body,
            "authenticated_provenance": {
                "key_id": fingerprint,
                "body_digest": body_digest,
                "signature_digest": signature_digest,
                "verification_execution": execution,
                "status_path": terminal["stdout_path"],
                "status_digest": terminal["stdout_digest"],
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
    for container in data["container_records"]:
        for base, entries in ((False, container.get("context_entries", [])), (True, container.get("base_payload_entries", []))):
            for entry in entries:
                asset_id = f"{container['image_id']}:{entry['path']}"
                uri = f"oci:{container['base_inventory_id']}:{entry['path']}" if base else f"{container['context_path']}#{entry['path']}"
                expected = {"asset_id": asset_id, "uri": uri, "revision": container["base_image_digest"] if base else data["evaluation_commit"], "asset_digest": entry["digest"]}
                entry.setdefault("license", "Apache-2.0")
                entry.setdefault("reviewer", "test")
                entry["license_evidence"] = write_document(
                    f"oci-{len(documents)}-license",
                    {"schema_version": 1, "document_type": "license", **expected, "license": entry["license"], "license_text": f"{entry['license']} license text and conditions\n", "reviewers": ["test", "reviewer-b"]},
                )
                entry["redistribution_evidence"] = write_grant(
                    f"oci-{len(documents)}-redistribution-grant",
                    {"schema_version": 1, "document_type": "grant", **expected, "amd_use": True, "redistribution": True, "reviewers": ["test", "reviewer-b"]},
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
        allowed = "amd" in asset["backend_scope"]
        expected = {"asset_id": url, "uri": url, "revision": asset.get("revision", "1" * 40), "asset_digest": asset["digest"]}
        asset["revision"] = expected["revision"]
        asset["license_evidence"] = write_document(
            f"offline-{len(documents)}-license",
            {"schema_version": 1, "document_type": "license", **expected, "license": asset["license"], "license_text": f"{asset['license']} license text and conditions\n", "reviewers": ["test", "reviewer-b"]},
        )
        asset["amd_use_grant"] = write_grant(
            f"offline-{len(documents)}-amd-grant",
            {"schema_version": 1, "document_type": "grant", **expected, "amd_use": allowed, "redistribution": allowed, "reviewers": ["test", "reviewer-b"]},
        )
        asset["redistribution_grant"] = write_grant(
            f"offline-{len(documents)}-redistribution-grant",
            {"schema_version": 1, "document_type": "grant", **expected, "amd_use": allowed, "redistribution": allowed, "reviewers": ["test", "reviewer-b"]},
        )
        if asset.get("kind") == "snapshot":
            for member in asset["members"]:
                member_expected = {
                    "asset_id": f"{url}:{member['path']}",
                    "uri": f"{url}#{member['path']}",
                    "revision": expected["revision"],
                    "asset_digest": member["digest"],
                }
                member["license_evidence"] = write_document(
                    f"snapshot-{len(documents)}-license",
                    {"schema_version": 1, "document_type": "license", **member_expected, "license": member["license"], "license_text": f"{member['license']} license text and conditions\n", "reviewers": ["test", "reviewer-b"]},
                )
                member["redistribution_evidence"] = write_grant(
                    f"snapshot-{len(documents)}-grant",
                    {"schema_version": 1, "document_type": "grant", **member_expected, "amd_use": allowed, "redistribution": allowed, "reviewers": ["test", "reviewer-b"]},
                )
            repo_type = "dataset" if "/datasets/" in urlsplit(url).path else "space" if "/spaces/" in urlsplit(url).path else "model"
            repository = url.split("/tree/", 1)[0]
            api_members = []
            for member in asset["members"]:
                if member["type"] == "directory":
                    api_members.append({"path": member["path"], "type": "directory"})
                    continue
                physical = Path(asset["path"]) / member["path"]
                content = os.readlink(physical).encode() if member["type"] == "symlink" else physical.read_bytes()
                api_members.append({"path": member["path"], "type": "file", "oid": _git_blob_oid(content), "size": len(content)})
            response_directory = _evidence_root(data) / f"snapshot-{len(documents)}-api"
            response_directory.mkdir(exist_ok=True)
            split = max(1, (len(api_members) + 1) // 2)
            raw_pages = [api_members[:split], api_members[split:]] if split < len(api_members) else [api_members]
            first_url = _snapshot_api_url(url, repo_type)
            pages = []
            for index, raw_page in enumerate(raw_pages):
                page_url = first_url if index == 0 else f"{first_url}&cursor=fixture-{index}"
                response_path = response_directory / f"page-{index:06d}.json"
                response_path.write_bytes(json.dumps(raw_page, sort_keys=True, separators=(",", ":")).encode())
                next_url = f"{first_url}&cursor=fixture-{index + 1}" if index + 1 < len(raw_pages) else None
                pages.append({
                    "url": page_url,
                    "response_path": str(response_path),
                    "response_digest": "sha256:" + hashlib.sha256(response_path.read_bytes()).hexdigest(),
                    "status": 200,
                    "link_header": f'<{next_url}>; rel="next"' if next_url else "",
                })
            manifest_path = response_directory / "manifest.json"
            manifest = {"repo_type": repo_type, "repository": repository, "revision": expected["revision"], "pages": pages}
            manifest_path.write_bytes(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())
            request = {
                "url": first_url,
                "repo_type": repo_type,
                "repository": repository,
                "revision": expected["revision"],
                "response_directory": str(response_directory),
                "manifest_path": str(manifest_path),
                "manifest_digest": "sha256:" + hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                "fixture_replay": True,
            }
            source_execution = execute(
                ["/usr/bin/python3", "-I", "-S", "-B", "-c", _snapshot_tree_source_code(request)],
                cwd=_evidence_root(data),
                evidence_root=_evidence_root(data),
                execution_id=f"snapshot-source-{len(documents)}",
                acceptance_run_id=data["acceptance_run"]["id"],
                parent_execution_id="driver",
                environment={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"},
                **_source_identity(data),
            )
            tree_document = {
                "schema_version": 1,
                "document_type": "snapshot-tree",
                **expected,
                "repository": repository,
                "repo_type": repo_type,
                "members": copy.deepcopy(asset["members"]),
                "source_request": request,
                "source_execution": source_execution,
                "amd_use": allowed,
                "redistribution": allowed,
                "reviewers": ["test", "reviewer-b"],
            }
            asset["tree_manifest"] = write_grant(f"snapshot-{len(documents)}-tree-evidence", tree_document)
    for install_manifest in data["install_manifests"]:
        package = next((record for record in data["package_records"] if record["backend"] == install_manifest["backend"]), None)
        if package is None:
            continue
        for artifact in install_manifest["artifacts"]:
            if artifact.get("origin", "deepstream") != "third-party":
                continue
            packaged = next(item for item in package["artifacts"] if item["path"] == artifact["path"])
            if artifact["file_type"] == "wheel":
                evidence = next(item for item in data["acceptance_run"].get("wheelhouse", {}).values() if item["backend"] == install_manifest["backend"] and item["artifact_path"] == artifact["path"])
            else:
                evidence = packaged
                evidence.setdefault("uri", f"https://example.invalid/{artifact['path']}")
                evidence.setdefault("license", "MIT")
                evidence.setdefault("reviewer", "test")
            expected = {
                "asset_id": f"third-party:{install_manifest['backend']}:{artifact['path']}",
                "uri": evidence["uri"],
                "revision": packaged["source_revision"],
                "asset_digest": artifact["digest"],
            }
            member_digests = {member["path"]: member["digest"] for member in artifact.get("native_members", [])}
            label = "third-party-" + hashlib.sha256(f"{install_manifest['backend']}:{artifact['path']}".encode()).hexdigest()[:24]
            evidence["license_evidence"] = write_document(
                f"{label}-license",
                {"schema_version": 1, "document_type": "license", **expected, "license": evidence["license"], "license_text": f"{evidence['license']} third-party license and redistribution conditions\n", "reviewers": ["test", "reviewer-b"]},
            )
            evidence["amd_use_grant"] = write_grant(
                f"{label}-amd-grant",
                {"schema_version": 1, "document_type": "grant", **expected, "amd_use": True, "redistribution": True, "member_digests": member_digests, "reviewers": ["test", "reviewer-b"]},
            )
            evidence["redistribution_grant"] = write_grant(
                f"{label}-redistribution-grant",
                {"schema_version": 1, "document_type": "grant", **expected, "amd_use": True, "redistribution": True, "member_digests": member_digests, "reviewers": ["test", "reviewer-b"]},
            )
    data["asset_documents"] = documents


def _prepare_host_tools(data):
    root = _evidence_root(data) / "host-tools"
    if root.is_dir():
        return root
    root.parent.chmod(0o755)
    for directory in ("bin", "usr/bin", "lib", "lib64", "usr/lib/python3.12", "usr/lib/x86_64-linux-gnu", "usr/lib/gcc", "usr/libexec/gcc"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    for directory in (root, root / "usr", *(root / name for name in ("bin", "usr/bin", "lib", "lib64", "usr/lib/python3.12", "usr/lib/x86_64-linux-gnu", "usr/lib/gcc", "usr/libexec/gcc"))):
        directory.chmod(0o755)
    compiler_version = Path("/usr/bin/cc").resolve().name.rsplit("-", 1)[-1]
    gcc_directories = [
        Path("/usr/lib/gcc/x86_64-linux-gnu") / compiler_version,
        Path("/usr/libexec/gcc/x86_64-linux-gnu") / compiler_version,
    ]
    native_tool_inputs = [
        str(path) for base in [*gcc_directories, Path("/usr/lib/python3.12")] for path in base.rglob("*")
        if path.is_file() and (path.stat().st_mode & 0o111 or ".so" in path.name) and not {"32", "x32"}.intersection(path.parts)
    ]
    for binary in ("/bin/bash", "/bin/sh", "/usr/bin/python3", "/usr/bin/make", "/bin/cp", "/usr/bin/strip", "/bin/chmod", "/usr/bin/cc", "/usr/bin/strace", "/usr/bin/as", "/usr/bin/ld", *native_tool_inputs):
        result = subprocess.run(["ldd", binary], check=False, capture_output=True, text=True)
        if result.returncode != 0:
            continue
        sources = [binary, *re.findall(r"=>\s*(/[^\s]+)", result.stdout), *re.findall(r"^\s*(/[^\s]+)", result.stdout, re.MULTILINE)]
        for alias, target in re.findall(r"^\s*(\S+)\s*=>\s*(/[^\s]+)", result.stdout, re.MULTILINE):
            sources.append(str(Path(target).parent / alias))
        for source in dict.fromkeys(sources):
            resolved = Path(source).resolve()
            for logical in dict.fromkeys((source, str(resolved))):
                HOST_RUNTIME_INPUTS.update((source, str(resolved), logical))
                destination = root / Path(logical).relative_to("/")
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(resolved, destination)
    shutil.copytree("/usr/lib/python3.12", root / "usr/lib/python3.12", dirs_exist_ok=True)
    for base in gcc_directories:
        shutil.copytree(base, root / base.relative_to("/"), dirs_exist_ok=True, ignore=shutil.ignore_patterns("32", "x32"))
    for directory in (root, *(path for path in root.rglob("*") if path.is_dir() and not path.is_symlink())):
        directory.chmod(0o755)
    return root


def _refresh_toolchains(data):
    for manifest in data["install_manifests"]:
        backend = manifest["backend"]
        root = _shared_fixture_root() / f"toolchain-{backend}"
        compiler = Path("/usr/bin/cc").resolve()
        header = root / "include" / ("hip/hip_runtime.h" if backend == "amd" else "cuda_runtime.h")
        library = root / "lib" / ("libamdhip64.so" if backend == "amd" else "libcudart.so")
        toolchain = manifest["toolchain"]
        version_execution = toolchain.get("version_execution")
        version_output_path = root / (hashlib.sha256(f"toolchain-version-{backend}".encode()).hexdigest()[:24] + ".stdout")
        reusable = (
            toolchain.get("runtime_root") == str(root)
            and toolchain.get("compiler_path") == str(compiler)
            and compiler.is_file()
            and compiler.read_bytes() == Path("/usr/bin/cc").resolve().read_bytes()
            and header.is_file()
            and header.read_text() == f"#pragma once\n#define DEEPSTREAM_{backend.upper()}_TOOLCHAIN 1\n"
            and library.is_file()
            and library.read_bytes() == _elf_fixture(backend)
            and isinstance(version_execution, dict)
            and version_output_path.is_file()
            and Path(version_execution["invocation_path"]).is_file()
            and Path(version_execution["terminal_path"]).is_file()
            and json.loads(Path(version_execution["invocation_path"]).read_text()).get("source_commit") == data["evaluation_commit"]
            and json.loads(Path(version_execution["invocation_path"]).read_text()).get("source_tree_digest") == data["baseline_catalog"]["source_tree_digest"]
            and Path(json.loads(Path(version_execution["invocation_path"]).read_text()).get("runner_path", "")).is_file()
            and json.loads(Path(version_execution["invocation_path"]).read_text()).get("runner_digest") == "sha256:" + hashlib.sha256(Path(json.loads(Path(version_execution["invocation_path"]).read_text())["runner_path"]).read_bytes()).hexdigest()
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
        for path in (header, library):
            path.parent.mkdir(parents=True, exist_ok=True)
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
            **_source_identity(data),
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


def _refresh_package_legal_metadata(data):
    assets = {asset["id"]: asset for component in _iter_leaves(data["components"]) for asset in component["assets"]}
    for package in data["package_records"]:
        backend = package["backend"]
        package["legal_manifest"] = _canonical_package_legal_manifest(package, data, assets)
        legal_manifest_digest = _digest(package["legal_manifest"])
        closure_digest = _package_closure_digest(package)
        manifest = next(item for item in data["install_manifests"] if item["id"] == package["install_manifest_id"])
        for entry in package["package_metadata"]:
            entry.update(
                closure_digest=closure_digest,
                legal_manifest_digest=legal_manifest_digest,
                source_path=data["acceptance_run"]["repository_root"],
                source_uri=data["acceptance_run"]["source_repository"],
                source_commit=data["evaluation_commit"],
                source_tree_digest=data["baseline_catalog"]["source_tree_digest"],
            )
            if entry["metadata_kind"] == "license":
                entry["text"] = _package_license_text(package["legal_manifest"])
            elif entry["metadata_kind"] == "notice":
                entry["text"] = _package_notice_text(package["legal_manifest"])
            elif entry["metadata_kind"] == "source-offer":
                entry["text"] = _source_offer_text(entry)
            entry["digest"] = "sha256:" + hashlib.sha256(entry["text"].encode()).hexdigest()
            for artifact in manifest["artifacts"]:
                if artifact["path"] == entry["path"]:
                    artifact["digest"] = entry["digest"]
                    physical = Path(manifest["root"]) / entry["path"]
                    if physical.is_file():
                        physical.write_text(entry["text"])
            for artifact in package["artifacts"]:
                if artifact["path"] == entry["path"]:
                    artifact["digest"] = entry["digest"]
            for payload in package["payload_entries"]:
                if payload["path"] == entry["path"]:
                    payload["digest"] = entry["digest"]
            for build in data["build_records"]:
                if build["backend"] == backend and entry["path"] in build["artifact_digests"]:
                    build["artifact_digests"][entry["path"]] = entry["digest"]
        _refresh_archive(data, backend)


def refresh_acceptance(data):
    _refresh_asset_documents(data)
    for package in data["package_records"]:
        if not package["outputs"]:
            package["outputs"] = _package_outputs(package)
    _refresh_package_legal_metadata(data)
    _prepare_host_tools(data)
    _refresh_toolchains(data)
    _refresh_dependency_roots(data)
    _refresh_execution_evidence(data)
    _refresh_configurations(data)
    _refresh_source4_stage_evidence(data)
    _refresh_stress_evidence(data)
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
    data["acceptance_run"].setdefault("resolved_revisions", {})
    _refresh_runtime_inventory(data)
    _refresh_confinement(data)
    platforms = {}
    for platform in data["evaluation_platforms"]:
        platforms.setdefault(platform["backend"], platform)
    for platform in data["evaluation_platforms"]:
        platform.setdefault("host_id", platform["host"])
        platform["hardware_config_digest"] = _hardware_digest(platform)
        platform["device_config_digest"] = _digest(
            {key: platform[key] for key in ("architecture", "gpu", "os", "driver")}
        )
    manifests = {manifest["backend"]: manifest for manifest in data["install_manifests"]}
    for backend, manifest in manifests.items():
        platform = platforms[backend]
        manifest["device_config_digest"] = platform["device_config_digest"]
        manifest.pop("hardware_config_digest", None)
        manifest["toolchain_digest"] = _digest(manifest["toolchain"])
        for candidate in data["evaluation_platforms"]:
            if candidate["backend"] == backend:
                candidate["toolchain_digest"] = manifest["toolchain_digest"]
        data["acceptance_run"]["backend_environments"][backend]["toolchain_digest"] = manifest["toolchain_digest"]
        manifest["digest"] = _digest({key: value for key, value in manifest.items() if key != "digest"})
    for record in data["build_records"]:
        record["install_digest"] = manifests[record["backend"]]["digest"]
    for package in data["package_records"]:
        if not package["outputs"]:
            package["outputs"] = _package_outputs(package)
        _refresh_package_legal_metadata(data)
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
        return _validate_ledger(data, full_parity, allow_fixture=True)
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
    with pytest.raises(ParityError, match="redistribution.*denied"):
        refresh_acceptance(data)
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


def _fixture_lfs_objects(root, commit):
    objects = {}
    for entry in _repository_entries(Path(root), commit):
        if entry["type"] != "blob":
            continue
        content = subprocess.run(["git", "-C", str(root), "show", f"{commit}:{entry['path']}"], check=True, capture_output=True).stdout
        pointer = _lfs_pointer(content)
        if pointer is None:
            continue
        oid, size = pointer
        payload = Path(root) / entry["path"]
        objects[oid] = {
            "path": str(payload),
            "digest": "sha256:" + hashlib.sha256(payload.read_bytes()).hexdigest(),
            "size": size,
        }
    return objects


def _refresh_source_mirrors(data, root, commit):
    evidence = _evidence_root(data)
    mirror = evidence / "source-mirror.git"
    if mirror.exists():
        _test_git(mirror, "fetch", "-q", "--force", str(root), "HEAD:refs/heads/acceptance")
    else:
        _test_git(root, "clone", "--bare", "-q", str(root), str(mirror))
    nested_mirrors = {}
    for path, nested_root in data["acceptance_run"]["gitlink_roots"].items():
        nested_commit = _test_git(nested_root, "rev-parse", "HEAD")
        nested_mirror = evidence / f"source-gitlink-{hashlib.sha256(path.encode()).hexdigest()[:16]}.git"
        if nested_mirror.exists():
            _test_git(nested_mirror, "fetch", "-q", "--force", str(nested_root), "HEAD:refs/heads/acceptance")
        else:
            _test_git(nested_root, "clone", "--bare", "-q", str(nested_root), str(nested_mirror))
        nested_license = Path(nested_root) / "LICENSE"
        nested_mirrors[path] = {
            "path": str(nested_mirror),
            "digest": _digest(snapshot_tree(nested_mirror)["entries"]),
            "revision": nested_commit,
            "tree_id": _test_git(nested_mirror, "rev-parse", f"{nested_commit}^{{tree}}"),
            "checkout_digest": _source_tree_digest(_repository_entries(nested_mirror, nested_commit), data["acceptance_run"]["gitlink_roots"], path + "/"),
            "license_path": str(nested_license),
            "license_member": "LICENSE",
            "license_evidence": "sha256:" + hashlib.sha256(nested_license.read_bytes()).hexdigest(),
            "lfs_objects": _fixture_lfs_objects(nested_root, nested_commit),
        }
    data["acceptance_run"]["source_gitlink_mirrors"] = nested_mirrors
    license_path = root / "LICENSE"
    data["acceptance_run"]["source_mirror"] = {
        "path": str(mirror),
        "digest": _digest(snapshot_tree(mirror)["entries"]),
        "revision": commit,
        "tree_id": _test_git(mirror, "rev-parse", f"{commit}^{{tree}}"),
        "checkout_digest": data["baseline_catalog"]["source_tree_digest"],
        "license_path": str(license_path),
        "license_member": "LICENSE",
        "license_evidence": "sha256:" + hashlib.sha256(license_path.read_bytes()).hexdigest(),
        "lfs_objects": _fixture_lfs_objects(root, commit),
    }


def _refresh_repository_metadata(data):
    root = Path(data["acceptance_run"]["repository_root"])
    commit = _test_git(root, "rev-parse", "HEAD")
    _bind_commit(data, commit)
    entries = _repository_entries(root, commit)
    data["baseline_catalog"]["source_tree_digest"] = _source_tree_digest(entries, data["acceptance_run"]["gitlink_roots"])
    _refresh_source_mirrors(data, root, commit)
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
            ["cc", "-shared", "-nostdlib", "-Wl,--build-id=none", "-Wl,-rpath,$ORIGIN", f"-Wl,-soname,{soname}", "-x", "assembler", str(source), "-o", str(output)],
            check=True,
            capture_output=True,
        )
        subprocess.run(["strip", "--strip-all", str(output)], check=True, capture_output=True)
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
            ["cc", "-shared", "-nostdlib", "-Wl,--build-id=none", str(source), "-Wl,--no-as-needed,-soname,libprobe.so", f"-Wl,-rpath,{root}:$ORIGIN", f"-L{root}", "-l:libfoo.so", "-o", str(output)],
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
            ["cc", "-shared", "-nostdlib", "-Wl,--build-id=none", "-Wl,-rpath,$ORIGIN", str(source), "-Wl,--no-as-needed,-soname,libprobe.so", f"-Wl,--audit,{root / 'libaudit.so'}", "-o", str(output)],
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
        subprocess.run(["cc", "-shared", "-nostdlib", "-Wl,--build-id=none", "-Wl,-rpath,$ORIGIN", "-Wl,-soname,libext.so", "-x", "assembler", str(source), "-o", str(output)], check=True, capture_output=True)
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


def test_inherited_rpath_selects_three_level_dependency_and_runpath_stays_local(tmp_path):
    application = tmp_path / "bin" / "application"
    middle = tmp_path / "rootlib" / "libmiddle.so"
    rpath_grandchild = tmp_path / "rootlib" / "libgrandchild.so"
    default_grandchild = tmp_path / "default" / "libgrandchild.so"
    for path, content in (
        (application, b"application"),
        (middle, b"middle"),
        (rpath_grandchild, b"rpath-grandchild"),
        (default_grandchild, b"default-grandchild"),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    objects = {
        "middle": (middle, {"soname": "libmiddle.so"}),
        "rpath-grandchild": (rpath_grandchild, {"soname": "libgrandchild.so"}),
        "default-grandchild": (default_grandchild, {"soname": "libgrandchild.so"}),
    }
    root_rpath = {"rpath": ["$ORIGIN/../rootlib"], "runpath": []}
    assert resolve_library(
        "libmiddle.so", consumer=application, inspection=root_rpath, objects=objects,
        default_library_paths=[str(default_grandchild.parent)],
    ) == "middle"
    assert resolve_library(
        "libgrandchild.so", consumer=middle, inspection={}, objects=objects,
        default_library_paths=[str(default_grandchild.parent)], inherited_rpaths=[(application, root_rpath)],
    ) == "rpath-grandchild"
    root_runpath = {"rpath": [], "runpath": ["$ORIGIN/../rootlib"]}
    assert resolve_library(
        "libmiddle.so", consumer=application, inspection=root_runpath, objects=objects,
        default_library_paths=[str(default_grandchild.parent)],
    ) == "middle"
    assert resolve_library(
        "libgrandchild.so", consumer=middle, inspection={}, objects=objects,
        default_library_paths=[str(default_grandchild.parent)], inherited_rpaths=[(application, root_runpath)],
    ) == "default-grandchild"


def test_dlopen_only_lineage_inherits_application_rpath(tmp_path):
    root, application, objects = loader_fixture()
    middle = root / "middle" / "libmiddle.so"
    middle.parent.mkdir()
    middle.write_bytes(b"middle")
    dependencies = [
        {"artifact_path": "application", "needed": "libmiddle.so", "resolved_path": "middle", "relationship": "dynamic"},
        {"artifact_path": "application", "via": "middle", "needed": "libfoo.so", "resolved_path": "grandchild", "relationship": "transitive"},
    ]
    parents = _loader_dependency_parents(dependencies)
    assert parents == {"middle": {"application"}, "grandchild": {"middle"}}
    selected = resolve_library(
        "libfoo.so",
        consumer=middle,
        inspection={},
        objects=objects,
        default_library_paths=[str(root / "cache")],
        inherited_rpaths=[(application, {"rpath": ["$ORIGIN/../rpath"], "runpath": []})],
    )
    assert selected == "rpath"


def test_dynamic_inventory_requires_scanner_edges_for_every_load():
    inventory = [
        {"category": "dynamic", "component_id": "probe", "origin": "dynamic:src/load.c:libexample.so"},
        {"category": "dynamic", "component_id": "probe", "origin": "dynamic-runtime:dynamic-expression:src/config.c:name:libresolved.so"},
        {"category": "dynamic", "component_id": "probe", "origin": "release-dynamic:asset:member:libsystem.so"},
    ]
    record = {"backend": "amd", "component_ids": ["probe"], "elf_dependencies": []}
    with pytest.raises(ParityError, match="missing dynamic-load scanner/build coverage"):
        _check_dynamic_inventory_coverage(record, inventory)
    record["elf_dependencies"] = [
        {"artifact_path": "libprobe.so", "needed": "libexample.so", "resolved_path": "libexample.so", "relationship": "dynamic"},
        {"artifact_path": "libprobe.so", "needed": "libresolved.so", "resolved_path": "libresolved.so", "relationship": "dynamic"},
    ]
    assert _check_dynamic_inventory_coverage(record, inventory) == {"libexample.so", "libresolved.so"}


def test_runtime_unexpected_non_nvidia_mapping_is_rejected(tmp_path):
    known = tmp_path / "libknown.so"
    unexpected = tmp_path / "libunexpected.so"
    known.write_bytes(b"known")
    unexpected.write_bytes(b"unexpected")
    reviewed = {str(known), str(known.resolve())}
    _check_runtime_mapping_coverage(reviewed, [str(known)])
    with pytest.raises(ParityError, match="unexpected runtime mappings.*libunexpected"):
        _check_runtime_mapping_coverage(reviewed, [str(known), str(unexpected)])


def test_runtime_python_probe_imports_declared_dependency_wheel_root(tmp_path):
    root_a = tmp_path / "wheel-a"
    root_b = tmp_path / "wheel-b"
    target = root_a / "pkgA" / "__init__.py"
    dependency = root_b / "pkgB" / "__init__.py"
    target.parent.mkdir(parents=True)
    dependency.parent.mkdir(parents=True)
    target.write_text("import pkgB\n")
    dependency.write_text("value = 1\n")
    code = _runtime_python_probe_code("pkgA", str(root_a), str(target), False, [str(root_b)])
    result = subprocess.run(
        ["/usr/bin/python3", "-I", "-S", "-B", "-c", code],
        check=True, capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"},
    )
    document = json.loads(result.stdout)
    assert document["imports"]["pkgB"]["file"] == str(dependency)
    _check_runtime_python_import_inventory({"immutable_inputs": []}, root_a, document["imports"], "wheel-a:pkgA/__init__.py", [root_b])
    with pytest.raises(ParityError, match="unreviewed runtime Python import.*pkgB"):
        _check_runtime_python_import_inventory({"immutable_inputs": []}, root_a, document["imports"], "wheel-a:pkgA/__init__.py")


def test_runtime_python_transitive_imports_require_reviewed_non_nvidia_paths(tmp_path):
    wheel_root = tmp_path / "wheel"
    wheel_root.mkdir()
    local = wheel_root / "pkg" / "__init__.py"
    local.parent.mkdir()
    local.write_text("")
    rogue = tmp_path / "rogue.py"
    rogue.write_text("value = 1\n")
    imports = {
        "pkg": {"file": str(local), "path": []},
        "rogue": {"file": str(rogue), "path": []},
    }
    with pytest.raises(ParityError, match="unreviewed runtime Python import.*rogue"):
        _check_runtime_python_import_inventory({"immutable_inputs": []}, wheel_root, imports, "wheel:pkg/__init__.py")
    imports["rogue"] = {"file": None, "path": [str(tmp_path / "rogue-namespace")]}
    (tmp_path / "rogue-namespace").mkdir()
    with pytest.raises(ParityError, match="unreviewed runtime Python namespace path"):
        _check_runtime_python_import_inventory({"immutable_inputs": []}, wheel_root, imports, "wheel:pkg/__init__.py")
    imports.pop("rogue")
    imports["nvidia"] = {"file": str(rogue), "path": []}
    with pytest.raises(ParityError, match="imported an NVIDIA package"):
        _check_runtime_python_import_inventory({"immutable_inputs": []}, wheel_root, imports, "wheel:pkg/__init__.py")
    imports.pop("nvidia")
    acceptance = {"immutable_inputs": [{"path": str(rogue), "digest": "sha256:" + hashlib.sha256(rogue.read_bytes()).hexdigest(), "kind": "system-python", "reviewer": "test"}]}
    imports["reviewed"] = {"file": str(rogue), "path": []}
    _check_runtime_python_import_inventory(acceptance, wheel_root, imports, "wheel:pkg/__init__.py")


def test_runtime_python_import_accepts_file_within_reviewed_tree(tmp_path):
    wheel_root = tmp_path / "wheel"
    wheel_root.mkdir()
    tree = tmp_path / "system-python"
    tree.mkdir()
    module = tree / "transitive.py"
    module.write_text("value = 1\n")
    acceptance = {"immutable_inputs": [{"path": str(tree), "digest": _tree_identity(tree)[0], "kind": "system-python-tree", "reviewer": "test"}]}
    imports = {"transitive": {"file": str(module), "path": []}}
    _check_runtime_python_import_inventory(acceptance, wheel_root, imports, "wheel:pkg/__init__.py")
    module.write_text("value = 2\n")
    with pytest.raises(ParityError, match="reviewed system-Python tree identity mismatch"):
        _check_runtime_python_import_inventory(acceptance, wheel_root, imports, "wheel:pkg/__init__.py")


def test_production_compiler_requires_actual_executable_identity(tmp_path):
    compiler = tmp_path / "clang"
    shutil.copy2(Path("/usr/bin/cc").resolve(), compiler)
    toolchain = {
        "compiler_path": str(compiler),
        "compiler_digest": "sha256:" + hashlib.sha256(compiler.read_bytes()).hexdigest(),
    }
    invocation = {
        "argv": [str(compiler), "-shared", "-x", "assembler", "probe.s"],
        "executable_path": str(compiler),
        "executable_digest": toolchain["compiler_digest"],
    }
    method = {"id": "build-amd-renamed", "method_type": "compilation", "dependency_file": str(tmp_path / "probe.d")}
    _check_production_compiler_invocation(method, invocation, toolchain)
    wrapper = tmp_path / "wrapper-clang"
    wrapper.write_text("#!/bin/sh\nexec /usr/bin/cc \"$@\"\n")
    wrapper.chmod(0o755)
    wrapped_toolchain = {"compiler_path": str(wrapper), "compiler_digest": "sha256:" + hashlib.sha256(wrapper.read_bytes()).hexdigest()}
    wrapped_invocation = {**invocation, "argv": [str(wrapper), "-shared"], "executable_path": str(wrapper), "executable_digest": wrapped_toolchain["compiler_digest"]}
    with pytest.raises(ParityError, match="compiler wrapper is not a physical ELF"):
        _check_production_compiler_invocation(method, wrapped_invocation, wrapped_toolchain)
    substituted = {
        "argv": ["/bin/sh", "-c", f"echo {compiler}; /usr/bin/cc -shared probe.s"],
        "executable_path": "/bin/sh",
        "executable_digest": "sha256:" + hashlib.sha256(Path("/bin/sh").read_bytes()).hexdigest(),
    }
    with pytest.raises(ParityError, match="compiler argv mismatch"):
        _check_production_compiler_invocation(method, substituted, toolchain)
    substituted["argv"] = invocation["argv"]
    with pytest.raises(ParityError, match="compiler executable mismatch"):
        _check_production_compiler_invocation(method, substituted, toolchain)
    substituted["argv"] = ["/bin/sh", "-c", "/usr/bin/g++ -shared /tmp/hidden.cpp -o /tmp/libhidden.so"]
    with pytest.raises(ParityError, match="disallowed native-finalize command"):
        _check_production_compiler_invocation({**method, "method_type": "auxiliary", "operation": "native-finalize", "source_inputs": {}}, substituted, toolchain)


def test_activity_trace_retains_nonblocking_and_preexisting_inputs(tmp_path):
    trace = tmp_path / "activity.strace"
    trace.write_text(
        '123 openat(AT_FDCWD, "/tmp/hidden.s", O_RDONLY|O_NONBLOCK) = 3\n'
        '123 openat(AT_FDCWD, "/tmp/existing.o", O_WRONLY) = 4\n'
        '123 openat(AT_FDCWD, "/tmp/existing.o", O_RDONLY) = 5\n'
        '123 openat(AT_FDCWD, "/tmp/new.o", O_WRONLY|O_CREAT|O_TRUNC, 0644) = 6\n'
        '123 openat(AT_FDCWD, "/tmp/nontruncate.o", O_RDWR|O_CREAT) = 7\n'
        '123 openat(AT_FDCWD, "/tmp/exclusive.o", O_WRONLY|O_CREAT|O_EXCL, 0644) = 8\n'
        '123 openat(AT_FDCWD, "/tmp/bare-excl.o", O_RDWR|O_EXCL) = 9\n'
        '123 creat("/tmp/creat-output.o", 0644) = 10\n'
        '123 openat(AT_FDCWD, "/tmp/fresh-create.o", O_RDWR|O_CREAT) = 11\n'
        '123 mkdir("/tmp/wheel-tmp", 0700) = 0\n'
        '123 openat(AT_FDCWD, "/tmp/wheel-tmp", O_RDONLY|O_NONBLOCK|O_CLOEXEC) = 7\n'
        '123 newfstatat(AT_FDCWD, "/tmp", {st_mode=S_IFDIR|0755}, 0) = 0\n'
        '123 newfstatat(AT_FDCWD, "/tmp/metadata.o", {st_mode=S_IFREG|0755}, 0) = 0\n'
    )
    result = read_activity_trace(trace, tmp_path, {"/tmp/existing.o", "/tmp/nontruncate.o", "/tmp/bare-excl.o"})
    assert result["inputs"] == ["/tmp/bare-excl.o", "/tmp/existing.o", "/tmp/hidden.s", "/tmp/nontruncate.o"]
    assert result["metadata_inputs"] == ["/tmp/metadata.o"]
    assert result["outputs"] == ["/tmp/bare-excl.o", "/tmp/creat-output.o", "/tmp/exclusive.o", "/tmp/existing.o", "/tmp/fresh-create.o", "/tmp/new.o", "/tmp/nontruncate.o"]


def test_activity_trace_propagates_cwd_across_fork_and_clone_fs(tmp_path):
    sealed = tmp_path / "sealed"
    other = tmp_path / "other"
    sealed.mkdir()
    other.mkdir()
    trace = tmp_path / "fork.strace"
    trace.write_text(
        f'100 chdir("{sealed}", 0) = 0\n'
        '100 clone(child_stack=0, flags=CLONE_VM|SIGCHLD) = 101\n'
        '101 openat(AT_FDCWD, "payload.s", O_RDONLY) = 3\n'
        f'100 chdir("{other}", 0) = 0\n'
        '101 openat(AT_FDCWD, "payload.s", O_RDONLY) = 4\n'
        '100 clone(child_stack=0, flags=CLONE_FS|CLONE_VM|SIGCHLD) = 102\n'
        '102 openat(AT_FDCWD, "payload.s", O_RDONLY) = 5\n'
        '103 openat(AT_FDCWD, "unknown.s", O_RDONLY) = 6\n'
    )
    with pytest.raises(ValueError, match="cannot establish cwd ancestry for PID 103"):
        read_activity_trace(trace, tmp_path)
    trace.write_text(trace.read_text().replace('103 openat(AT_FDCWD, "unknown.s", O_RDONLY) = 6\n', ""))
    result = read_activity_trace(trace, tmp_path)
    assert result["inputs"] == sorted([str(sealed / "payload.s"), str(other / "payload.s")])


def _read_execution_activity(execution, cwd):
    invocation = json.loads(Path(execution["invocation_path"]).read_text())
    activity = invocation["activity_trace"]
    return read_activity_trace(Path(activity["path"]), cwd, initial_symlinks=activity["symlinks"], initial_symlink_inodes=activity["symlink_inodes"], initial_non_symlinks=activity["non_symlinks"], initial_descriptors=activity["inherited_descriptors"], initial_sealed_directories=activity.get("sealed_directories"))


@pytest.mark.parametrize("mode", ["parent", "replacement", "hardlink"])
def test_preexisting_symlink_history_is_sealed(tmp_path, mode):
    method = tmp_path / mode / "method"
    outside = tmp_path / mode / "outside"
    method.mkdir(parents=True)
    outside.mkdir()
    alias = method / "alias"
    hard = method / "hard"
    if mode == "parent":
        (outside / "inner").mkdir()
    alias.symlink_to(outside / "inner" if mode == "parent" else outside, target_is_directory=True)
    if mode == "parent":
        script = f"from pathlib import Path; Path({str(alias / '..' / 'payload')!r}).write_text('payload'); Path({str(alias)!r}).unlink()"
    elif mode == "replacement":
        script = (
            f"from pathlib import Path; Path({str(alias / 'payload')!r}).write_text('payload'); "
            f"Path({str(alias)!r}).unlink(); Path({str(alias)!r}).symlink_to({str(method)!r})"
        )
    else:
        os.link(alias, hard, follow_symlinks=False)
        script = (
            "import os; "
            f"os.rename({str(alias)!r}, {str(hard)!r}); "
            f"open({str(alias / 'payload')!r}, 'w').write('payload'); "
            f"os.unlink({str(alias)!r}); os.unlink({str(hard)!r})"
        )
    execution = execute(
        ["/usr/bin/python3", "-c", script], cwd=method, evidence_root=method.parent,
        execution_id=f"preexisting-{mode}", acceptance_run_id="acceptance",
        parent_execution_id="driver", environment={"PATH": "/usr/bin:/bin"}, activity_trace=True,
    )
    assert execution["exit_code"] == 0 and (outside / "payload").is_file()
    result = _read_execution_activity(execution, method)
    assert str(outside / "payload") in result["outputs"]
    assert str(method / "payload") not in result["outputs"]


def test_sealed_non_symlink_directory_does_not_follow_replay_host_link(tmp_path):
    trace = tmp_path / "container-lib.strace"
    trace.write_text('123 openat(AT_FDCWD, "/lib/example.so", O_RDONLY) = 3\n')
    result = read_activity_trace(
        trace, tmp_path, initial_symlinks={}, initial_symlink_inodes={}, initial_non_symlinks={"/lib"},
    )
    assert result["inputs"] == ["/lib/example.so"]


def test_sealed_directory_snapshot_preserves_regular_files_and_traced_links(tmp_path):
    library = tmp_path / "image-lib"
    library.mkdir()
    payload = library / "payload.so"
    payload.write_bytes(b"image bytes")
    (library / "existing-link.so").symlink_to("payload.so")
    symlinks, symlink_inodes, non_symlinks, sealed_directories = _activity_symlink_snapshot(tmp_path, search_paths=[library])
    assert str(library.resolve()) in sealed_directories
    assert symlinks[str(library / "existing-link.so")] == "payload.so"
    target = tmp_path / "host-target.so"
    target.write_bytes(b"host bytes")
    payload.unlink()
    payload.symlink_to(target)
    trace = tmp_path / "regular-file.strace"
    trace.write_text(f'123 openat(AT_FDCWD, "{payload}", O_RDONLY) = 3\n')
    with pytest.raises(ValueError, match="unsealed symlink state"):
        read_activity_trace(trace, tmp_path, initial_symlinks=symlinks, initial_symlink_inodes=symlink_inodes, initial_non_symlinks=non_symlinks)
    result = read_activity_trace(
        trace, tmp_path, initial_symlinks=symlinks, initial_symlink_inodes=symlink_inodes,
        initial_non_symlinks=non_symlinks, initial_sealed_directories=sealed_directories,
    )
    assert result["inputs"] == [str(payload)]
    created = library / "created.so"
    trace.write_text(f'123 symlink("{target}", "{created}") = 0\n123 openat(AT_FDCWD, "{created}", O_RDONLY) = 4\n')
    result = read_activity_trace(
        trace, tmp_path, initial_symlinks=symlinks, initial_symlink_inodes=symlink_inodes,
        initial_non_symlinks=non_symlinks, initial_sealed_directories=sealed_directories,
    )
    assert result["inputs"] == [str(target)]


def test_activity_snapshot_permission_error_prevents_relative_escape(tmp_path):
    workspace = tmp_path / "workspace"
    blocked = workspace / "blocked"
    outside = tmp_path / "outside"
    blocked.mkdir(parents=True)
    outside.mkdir()
    (blocked / "link").symlink_to(outside)
    blocked.chmod(0)
    script = "import os; from pathlib import Path; os.chmod('blocked', 0o700); Path('blocked/link/escaped').write_text('payload')"
    try:
        with pytest.raises(ValueError, match="cannot enumerate activity snapshot directory.*blocked"):
            execute(
                ["/usr/bin/python3", "-c", script], cwd=workspace, evidence_root=tmp_path,
                execution_id="unreadable-snapshot", acceptance_run_id="acceptance",
                parent_execution_id="driver", environment={"PATH": "/usr/bin:/bin"}, activity_trace=True,
            )
        assert not (outside / "escaped").exists()
    finally:
        blocked.chmod(0o700)


def test_activity_snapshot_permission_error_checks_direct_write_access(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    blocked = parent / "blocked"
    blocked.mkdir(parents=True)
    parent.chmod(0o555)
    blocked.chmod(0o333)
    monkeypatch.setattr("scripts.rocm_execution.os.getuid", lambda: 1001)
    try:
        with pytest.raises(ValueError, match="cannot enumerate activity snapshot directory.*blocked"):
            _activity_symlink_snapshot(parent)
    finally:
        blocked.chmod(0o700)
        parent.chmod(0o755)


def test_unfinished_path_mutations_replay_or_fail_closed(tmp_path):
    method = tmp_path / "method"
    method.mkdir()
    outside = tmp_path / "outside"
    trace = tmp_path / "unfinished.strace"
    unfinished = f'123 symlink("{outside}", "{method / "alias"}" <unfinished ...>\n'
    trace.write_text(unfinished + f'123 openat(AT_FDCWD, "{method / "alias" / "payload"}", O_WRONLY|O_CREAT, 0666) = 3\n')
    with pytest.raises(ValueError, match="interleaved unfinished filesystem mutation"):
        read_activity_trace(trace, method, initial_symlinks={}, initial_symlink_inodes={})
    trace.write_text(
        f'123 openat(AT_FDCWD, "{method / "alias" / "payload"}", O_WRONLY <unfinished ...>\n'
        + f'124 symlink("{method}", "{method / "alias"}") = 0\n'
    )
    with pytest.raises(ValueError, match="interleaved unfinished filesystem mutation"):
        read_activity_trace(trace, method, initial_symlinks={}, initial_symlink_inodes={})
    trace.write_text(
        unfinished
        + '123 <... symlink resumed>) = 0\n'
        + f'123 openat(AT_FDCWD, "{method / "alias" / "payload"}", O_WRONLY|O_CREAT, 0666) = 3\n'
        + f'123 unlink("{method / "alias"}" <unfinished ...>\n'
        + '123 <... unlink resumed>) = 0\n'
    )
    result = read_activity_trace(trace, method, initial_symlinks={}, initial_symlink_inodes={})
    assert result["outputs"] == [str(outside / "payload")]


def test_unfinished_chdir_resumes_and_pending_metadata_fails_closed(tmp_path):
    method = tmp_path / "method"
    other = tmp_path / "other"
    method.mkdir()
    other.mkdir()
    trace = tmp_path / "chdir.strace"
    trace.write_text(
        f'123 chdir("{other}" <unfinished ...>\n'
        '123 <... chdir resumed>) = 0\n'
        '123 openat(AT_FDCWD, "payload", O_RDONLY) = 3\n'
    )
    result = read_activity_trace(trace, method, initial_symlinks={}, initial_symlink_inodes={})
    assert result["inputs"] == [str(other / "payload")]
    trace.write_text(
        f'123 symlink("{other}", "{method / "alias"}") = 0\n'
        f'123 truncate("{method / "alias" / "payload"}", 0 <unfinished ...>\n'
        f'124 unlink("{method / "alias"}") = 0\n'
    )
    with pytest.raises(ValueError, match="interleaved unfinished filesystem mutation"):
        read_activity_trace(trace, method, initial_symlinks={}, initial_symlink_inodes={})


def test_unfinished_stat_resume_accepts_continuation_arguments(tmp_path):
    method = tmp_path / "method"
    outside = tmp_path / "outside"
    method.mkdir()
    outside.write_text("payload")
    trace = tmp_path / "unfinished-stat-resume.strace"
    trace.write_text(
        f'100 newfstatat(AT_FDCWD, "{outside}",  <unfinished ...>\n'
        '100 <... newfstatat resumed>{st_mode=S_IFDIR|0755, ...}, 0) = 0\n'
        f'100 rename("{method / "before"}", "{method / "after"}") = 0\n'
    )
    result = read_activity_trace(trace, method, initial_symlinks={}, initial_symlink_inodes={})
    assert result["metadata_inputs"] == [str(outside)]
    assert result["mutations"] == [str(method / "before"), str(method / "after")]


def test_metadata_and_stat_follow_their_syscall_flags(tmp_path):
    method = tmp_path / "method"
    method.mkdir()
    alias = method / "alias"
    target = tmp_path / "outside"
    trace = tmp_path / "metadata-flags.strace"
    trace.write_text(
        f'123 chmod("{alias}", 0644) = 0\n'
        f'123 lchown("{alias}", 0, 0) = 0\n'
        f'123 stat("{alias}", {{st_mode=S_IFREG|0644}}) = 0\n'
        f'123 newfstatat(AT_FDCWD, "{alias}", {{st_mode=S_IFLNK|0777}}, AT_SYMLINK_NOFOLLOW) = 0\n'
    )
    result = read_activity_trace(trace, method, initial_symlinks={str(alias): str(target)}, initial_symlink_inodes={str(alias): [1, 2]})
    assert result["mutations"] == [str(target), str(alias)]
    assert result["metadata_inputs"] == [str(alias), str(target)]


def test_exec_unshares_clone_files_descriptor_table(tmp_path):
    method = tmp_path / "method"
    method.mkdir()
    outside = tmp_path / "outside"
    trace = tmp_path / "exec-files.strace"
    trace.write_text(
        f'100 openat(AT_FDCWD, "{outside}", O_RDONLY|O_DIRECTORY) = 4\n'
        '100 clone(child_stack=NULL, flags=CLONE_FILES|SIGCHLD) = 101\n'
        '101 execve("/worker", ["worker"], NULL) = 0\n'
        '101 close(4) = 0\n'
        f'101 openat(AT_FDCWD, "{method}", O_RDONLY|O_DIRECTORY) = 4\n'
        '100 openat(4, "payload", O_WRONLY|O_CREAT, 0666) = 5\n'
    )
    result = read_activity_trace(trace, method, initial_symlinks={}, initial_symlink_inodes={})
    assert result["outputs"] == [str(outside / "payload")]


def test_relative_and_linked_search_paths_are_sealed(tmp_path):
    cwd = tmp_path / "search" / "cwd"
    target = tmp_path / "outside" / "target"
    other = tmp_path / "outside" / "other"
    cwd.mkdir(parents=True)
    target.mkdir(parents=True)
    other.mkdir()
    (other / "payload").write_text("payload\n")
    (cwd.parent / "lib").symlink_to(target, target_is_directory=True)
    (target / "nested-link").symlink_to(other, target_is_directory=True)
    execution = execute(
        ["/usr/bin/python3", "-c", "from pathlib import Path; print(Path('../lib/nested-link/payload').read_text())"],
        cwd=cwd, evidence_root=tmp_path, execution_id="relative-search-paths",
        acceptance_run_id="acceptance", parent_execution_id="driver",
        environment={"PATH": "/usr/bin:/bin", "LD_LIBRARY_PATH": "../lib"}, activity_trace=True,
    )
    assert execution["exit_code"] == 0
    result = _read_execution_activity(execution, cwd)
    assert str(other / "payload") in result["inputs"]


def test_openssl_python_activity_has_sealed_runtime_links(tmp_path):
    execution = execute(
        ["/usr/bin/python3", "-c", "import hashlib,ssl; ssl.create_default_context()"],
        cwd=tmp_path, evidence_root=tmp_path, execution_id="openssl-runtime",
        acceptance_run_id="acceptance", parent_execution_id="driver",
        environment={"PATH": "/usr/bin:/bin"}, activity_trace=True,
    )
    assert execution["exit_code"] == 0
    result = _read_execution_activity(execution, tmp_path)
    assert any(path.endswith("/openssl.cnf") for path in [*result["inputs"], *result["metadata_inputs"]])


def test_real_strace_pid_prefixes_capture_descendant_activity(tmp_path):
    source = tmp_path / "source.txt"
    destination = tmp_path / "destination.txt"
    source.write_text("payload\n")
    execution = execute(
        ["/bin/sh", "-c", f"/bin/cp {source} {destination}; /bin/chmod 0644 {destination}; # {'x' * 5000}"],
        cwd=tmp_path, evidence_root=tmp_path, execution_id="real-strace-descendants",
        acceptance_run_id="acceptance", parent_execution_id="driver",
        environment={"PATH": "/usr/bin:/bin"}, activity_trace=True,
    )
    assert execution["exit_code"] == 0
    invocation = json.loads(Path(execution["invocation_path"]).read_text())
    trace_path = Path(invocation["activity_trace"]["path"])
    prefixed = tmp_path / "prefixed.strace"
    prefixed.write_text(re.sub(r"(?m)^(\d+)(?=\s)", r"[pid \1] ", trace_path.read_text()))
    assert "[pid " in prefixed.read_text()
    result = read_activity_trace(prefixed, tmp_path)
    assert str(source) in result["inputs"]
    assert str(destination) in result["outputs"] and str(destination) in result["mutations"]
    assert {Path(value).name for value in result["executions"]} >= {"cp", "chmod"}


def test_parent_symlink_replacement_does_not_rebind_earlier_writes(tmp_path):
    root = tmp_path / "root"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    alias = root / "alias"
    command = f"ln -s {outside} {alias}; printf payload > {alias}/payload; rm {alias}; ln -s {root} {alias}"
    execution = execute(
        ["/bin/sh", "-c", command], cwd=tmp_path, evidence_root=tmp_path,
        execution_id="symlink-replacement", acceptance_run_id="acceptance",
        parent_execution_id="driver", environment={"PATH": "/usr/bin:/bin"}, activity_trace=True,
    )
    assert execution["exit_code"] == 0 and (outside / "payload").is_file()
    invocation = json.loads(Path(execution["invocation_path"]).read_text())
    result = _read_execution_activity(execution, tmp_path)
    assert str(outside / "payload") in result["outputs"]
    assert str(root / "payload") not in result["outputs"]

    fixture_root = tmp_path / "production"
    fixture_root.mkdir()
    manifest, manifest_path = _compile_production_fixture(fixture_root)
    method = manifest["methods"][0]
    method_root = Path(method["root"])
    outside = fixture_root / "outside"
    outside.mkdir()
    alias = method_root / "alias"
    source_path, source_digest = next(iter(method["source_inputs"].items()))
    script = (
        "import os,shutil; "
        f"os.symlink({str(outside)!r},{str(alias)!r}); "
        f"shutil.copyfile({str(source_path)!r},{str(alias / 'payload')!r}); "
        f"os.unlink({str(alias)!r}); os.symlink({str(method_root)!r},{str(alias)!r})"
    )
    method.update({
        "id": "build-amd-symlink-replacement", "method_type": "auxiliary", "operation": "install-assets",
        "argv": ["/bin/sh", "-c", shlex.join(["/usr/bin/python3", "-c", script])], "source_inputs": {source_path: source_digest}, "outputs": {},
    })
    method.pop("dependency_file")
    method.pop("link_inputs")
    manifest_path.write_bytes(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())
    with pytest.raises(ValueError, match="wrote outside its declared root"):
        run_production(manifest_path)


def test_symlink_parent_escape_is_rejected_by_production(tmp_path):
    manifest, manifest_path = _compile_production_fixture(tmp_path)
    method = manifest["methods"][0]
    method_root = Path(method["root"])
    outside = tmp_path / "outside"
    inner = outside / "inner"
    inner.mkdir(parents=True)
    alias = method_root / "alias"
    source_path, source_digest = next(iter(method["source_inputs"].items()))
    script = f"import os,shutil; os.symlink({str(inner)!r},{str(alias)!r}); shutil.copyfile({str(source_path)!r},{str(alias / '..' / 'payload')!r}); os.unlink({str(alias)!r})"
    method.update({
        "id": "build-amd-symlink-parent", "method_type": "auxiliary", "operation": "install-assets",
        "argv": ["/bin/sh", "-c", shlex.join(["/usr/bin/python3", "-c", script])], "source_inputs": {source_path: source_digest}, "outputs": {},
    })
    method.pop("dependency_file")
    method.pop("link_inputs")
    manifest_path.write_bytes(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())
    with pytest.raises(ValueError, match="wrote outside its declared root"):
        run_production(manifest_path)
    assert (outside / "payload").is_file()


def test_final_symlink_rebinding_cannot_authorize_outside_write(tmp_path):
    def prepare(root):
        root.mkdir()
        manifest, manifest_path = _compile_production_fixture(root)
        method = manifest["methods"][0]
        method_root = Path(method["root"])
        outside = Path(manifest["repository_root"]) / "outside" / "tree"
        moved = method_root / "tree"
        source_path, source_digest = next(iter(method["source_inputs"].items()))
        script = (
            "import os,shutil; "
            f"os.makedirs({str(outside)!r}); "
            f"shutil.copyfile({str(source_path)!r},{str(outside / 'payload')!r}); "
            f"os.rename({str(outside)!r},{str(moved)!r}); os.symlink({str(moved)!r},{str(outside)!r})"
        )
        method.update({
            "id": "build-amd-final-rebind", "method_type": "auxiliary", "operation": "install-assets",
            "argv": ["/bin/sh", "-c", shlex.join(["/usr/bin/python3", "-c", script])], "source_inputs": {source_path: source_digest}, "outputs": {},
        })
        method.pop("dependency_file")
        method.pop("link_inputs")
        manifest_path.write_bytes(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())
        return manifest, manifest_path, method, moved

    manifest, manifest_path, _, moved = prepare(tmp_path / "producer")
    with pytest.raises(ValueError, match="wrote outside its declared root"):
        run_production(manifest_path)
    assert (moved / "payload").is_file()

    manifest, _, method, moved = prepare(tmp_path / "independent")
    execution = execute(
        method["argv"], cwd=Path(method.get("cwd", manifest["repository_root"])),
        evidence_root=Path(manifest["evidence_root"]), execution_id=method["id"],
        acceptance_run_id=manifest["acceptance_run_id"], parent_execution_id=manifest["parent_execution_id"],
        environment=method["environment"], source_commit=manifest["evaluation_commit"],
        source_tree_digest=manifest["source_tree_digest"], activity_trace=True,
    )
    assert execution["exit_code"] == 0 and (moved / "payload").is_file()
    record = {
        "id": method["id"], "method_type": method["method_type"],
        "source_inputs": method["source_inputs"], "before_entries": [], "root": method["root"],
    }
    data = ledger()
    data["evaluation_commit"] = manifest["evaluation_commit"]
    data["acceptance_run"]["repository_root"] = manifest["repository_root"]
    evidence = validate_execution_record(
        execution, acceptance_run_id=manifest["acceptance_run_id"],
        parent_execution_id=manifest["parent_execution_id"], require_success=True,
    )
    with pytest.raises(ParityError, match="production write outside declared root"):
        _check_production_source_closure(record, method, data, evidence, {})


@pytest.mark.parametrize("kind", ["linkat", "openat2"])
def test_followed_links_and_rooted_openat2_cannot_hide_outside_writes(tmp_path, kind):
    manifest, manifest_path = _compile_production_fixture(tmp_path)
    method = manifest["methods"][0]
    method_root = Path(method["root"])
    source_path, source_digest = next(iter(method["source_inputs"].items()))
    outside_victim = tmp_path / "victim"
    if kind == "linkat":
        outside_victim.write_text("original")
        alias = method_root / "alias"
        hard = method_root / "hard"
        script = (
            "import os; from pathlib import Path; "
            f"Path({str(source_path)!r}).read_bytes(); os.symlink({str(outside_victim)!r},{str(alias)!r}); "
            f"os.link({str(alias)!r},{str(hard)!r},follow_symlinks=True); os.truncate({str(hard)!r},0); "
            f"os.unlink({str(alias)!r}); os.unlink({str(hard)!r})"
        )
    else:
        outside_root = tmp_path / "outside-root"
        requested = method_root / "victim"
        outside_victim = outside_root / str(requested).lstrip("/")
        script = (
            "import ctypes,os; from pathlib import Path; "
            f"Path({str(source_path)!r}).read_bytes(); "
            f"os.makedirs({str(outside_root)!r},exist_ok=True); "
            f"os.makedirs({str(outside_victim.parent)!r},exist_ok=True); "
            f"Path({str(requested)!r}).write_text('original'); Path({str(outside_victim)!r}).write_text('original'); "
            f"descriptor = os.open({str(outside_root)!r}, os.O_RDONLY | os.O_DIRECTORY); "
            "how_type = type('Openat2', (ctypes.Structure,), {'_fields_': [('flags', ctypes.c_ulonglong), ('mode', ctypes.c_ulonglong), ('resolve', ctypes.c_ulonglong)]}); "
            "how = how_type(os.O_WRONLY | os.O_TRUNC, 0, 16); "
            "libc = ctypes.CDLL(None, use_errno=True); "
            f"result = libc.syscall(437, descriptor, os.fsencode({str(requested)!r}), ctypes.byref(how), 24); "
            "assert result >= 0, ctypes.get_errno(); os.close(result); os.close(descriptor)"
        )
    method.update({
        "id": f"build-amd-{kind}-outside", "method_type": "auxiliary", "operation": "install-assets",
        "argv": ["/bin/sh", "-c", shlex.join(["/usr/bin/python3", "-c", script])], "source_inputs": {source_path: source_digest}, "outputs": {},
    })
    method.pop("dependency_file")
    method.pop("link_inputs")
    manifest_path.write_bytes(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())
    with pytest.raises(ValueError, match="wrote outside its declared root"):
        run_production(manifest_path)
    assert outside_victim.read_text() == ""
    if kind == "openat2":
        assert requested.read_text() == "original"


def test_trailing_dot_openat2_follows_directory_link(tmp_path):
    manifest, manifest_path = _compile_production_fixture(tmp_path)
    method = manifest["methods"][0]
    method_root = Path(method["root"])
    repository = Path(manifest["repository_root"])
    outside_root = tmp_path / "outside-root"
    link = method_root / "sub" / "link"
    source_path, source_digest = next(iter(method["source_inputs"].items()))
    requested = str(method_root.relative_to(tmp_path) / "sub" / "link") + "/."
    script = (
        "import ctypes,os; from pathlib import Path; "
        f"Path({str(source_path)!r}).read_bytes(); "
        f"os.makedirs({str(outside_root)!r},exist_ok=True); "
        f"os.makedirs({str(link.parent)!r},exist_ok=True); "
        f"Path({str(outside_root / 'victim')!r}).write_text('original'); "
        f"os.symlink(os.path.relpath({str(outside_root)!r},{str(link.parent)!r}),{str(link)!r}); "
        f"rootfd = os.open({str(tmp_path)!r}, os.O_RDONLY | os.O_DIRECTORY); "
        "how_type = type('Openat2', (ctypes.Structure,), {'_fields_': [('flags', ctypes.c_ulonglong), ('mode', ctypes.c_ulonglong), ('resolve', ctypes.c_ulonglong)]}); "
        "how = how_type(os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, 0, 16); "
        f"fd = libc.syscall(437, rootfd, os.fsencode({requested!r}), ctypes.byref(how), 24) if (libc := ctypes.CDLL(None, use_errno=True)) else None; "
        "assert fd >= 0, ctypes.get_errno(); "
        f"os.unlink({str(link)!r}); "
        "victim = os.open('victim', os.O_WRONLY | os.O_TRUNC, dir_fd=fd); "
        "os.close(victim); os.close(fd); os.close(rootfd)"
    )
    method.update({
        "id": "build-amd-trailing-dot-openat2", "method_type": "auxiliary", "operation": "install-assets",
        "argv": ["/bin/sh", "-c", shlex.join(["/usr/bin/python3", "-c", script])], "source_inputs": {source_path: source_digest}, "outputs": {},
    })
    method.pop("dependency_file")
    method.pop("link_inputs")
    manifest_path.write_bytes(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())
    with pytest.raises(ValueError, match="wrote outside its declared root"):
        run_production(manifest_path)
    assert (outside_root / "victim").read_text() == ""


def test_fchdir_and_fchmod_are_tracked(tmp_path):
    manifest, manifest_path = _compile_production_fixture(tmp_path)
    method = manifest["methods"][0]
    method_root = Path(method["root"])
    outside = tmp_path / "outside"
    source_path, source_digest = next(iter(method["source_inputs"].items()))
    script = (
        "import ctypes,os; from pathlib import Path; "
        f"Path({str(source_path)!r}).read_bytes(); os.makedirs({str(outside)!r},exist_ok=True); "
        "libc = ctypes.CDLL(None, use_errno=True); "
        f"descriptor = os.open({str(outside)!r}, os.O_RDONLY | os.O_DIRECTORY); "
        "assert libc.fchdir(descriptor) == 0, ctypes.get_errno(); "
        "Path('escaped').write_text('payload'); "
        "victim = os.open('escaped', os.O_RDONLY); "
        "assert libc.fchmod(victim, 0o600) == 0, ctypes.get_errno(); "
        "os.close(victim); os.close(descriptor)"
    )
    method.update({
        "id": "build-amd-fchdir-outside", "method_type": "auxiliary", "operation": "install-assets",
        "cwd": str(method_root), "argv": ["/bin/sh", "-c", shlex.join(["/usr/bin/python3", "-c", script])],
        "source_inputs": {source_path: source_digest}, "outputs": {},
    })
    method.pop("dependency_file")
    method.pop("link_inputs")
    manifest_path.write_bytes(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())
    with pytest.raises(ValueError, match="wrote outside its declared root"):
        run_production(manifest_path)
    assert (outside / "escaped").is_file()


@pytest.mark.parametrize("syscall", ["futimens", "futimes"])
def test_descriptor_timestamp_mutations_are_rejected_outside_root(tmp_path, syscall):
    manifest, manifest_path = _compile_production_fixture(tmp_path)
    method = manifest["methods"][0]
    outside = tmp_path / "outside"
    outside.mkdir()
    target = outside / "owned"
    target.write_bytes(b"payload")
    source_path, source_digest = next(iter(method["source_inputs"].items()))
    script = (
        "import ctypes,os\n"
        "from pathlib import Path\n"
        f"Path({str(source_path)!r}).read_bytes()\n"
        "class Timestamp(ctypes.Structure):\n"
        "    _fields_=[('seconds',ctypes.c_long),('fraction',ctypes.c_long)]\n"
        "timestamps=(Timestamp*2)(Timestamp(1,0),Timestamp(2,0))\n"
        f"descriptor=os.open({str(target)!r},os.O_RDONLY)\n"
        "libc=ctypes.CDLL(None,use_errno=True)\n"
        f"assert libc.{syscall}(descriptor,ctypes.byref(timestamps))==0,ctypes.get_errno()\n"
        "os.close(descriptor)\n"
    )
    method.update({
        "id": f"build-amd-{syscall}-outside", "method_type": "auxiliary", "operation": "install-assets",
        "argv": ["/bin/sh", "-c", shlex.join(["/usr/bin/python3", "-c", script])],
        "source_inputs": {source_path: source_digest}, "outputs": {},
    })
    method.pop("dependency_file")
    method.pop("link_inputs")
    manifest_path.write_bytes(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())
    with pytest.raises(ValueError, match="wrote outside its declared root"):
        run_production(manifest_path)
    trace = Path(manifest["evidence_root"]) / f"{hashlib.sha256(method['id'].encode()).hexdigest()[:24]}.activity.strace"
    assert "utimensat(" in trace.read_text()


def test_fchdir_preserves_clone_fs_cwd(tmp_path):
    method = tmp_path / "method"
    outside = tmp_path / "outside"
    method.mkdir()
    outside.mkdir()
    script = (
        "import ctypes,os,threading; from pathlib import Path; "
        f"descriptor = os.open({str(outside)!r}, os.O_RDONLY); "
        "libc = ctypes.CDLL(None, use_errno=True); "
        "worker = threading.Thread(target=lambda: libc.fchdir(descriptor)); "
        "worker.start(); worker.join(); Path('escaped').write_text('payload')"
    )
    execution = execute(
        ["/usr/bin/python3", "-c", script], cwd=method, evidence_root=tmp_path,
        execution_id="clone-fs-fchdir", acceptance_run_id="acceptance",
        parent_execution_id="driver", environment={"PATH": "/usr/bin:/bin"}, activity_trace=True,
    )
    assert execution["exit_code"] == 0 and (outside / "escaped").is_file()
    result = _read_execution_activity(execution, method)
    assert result["outputs"] == [str(outside / "escaped")]


def test_unshare_separates_clone_fs_cwd(tmp_path):
    method = tmp_path / "method"
    outside = tmp_path / "outside"
    method.mkdir()
    outside.mkdir()
    script = (
        "import ctypes,os,threading; from pathlib import Path; "
        f"outside_fd = os.open({str(outside)!r}, os.O_RDONLY); "
        f"method_fd = os.open({str(method)!r}, os.O_RDONLY); "
        "libc = ctypes.CDLL(None, use_errno=True); ready = threading.Event(); proceed = threading.Event(); "
        "thread = threading.Thread(target=lambda: (libc.unshare(0x200), libc.fchdir(outside_fd), ready.set(), proceed.wait(), Path('escaped').write_text('payload'))); "
        "thread.start(); ready.wait(); "
        "libc.fchdir(method_fd); proceed.set(); thread.join()"
    )
    execution = execute(
        ["/usr/bin/python3", "-c", script], cwd=method, evidence_root=tmp_path,
        execution_id="unshare-clone-fs", acceptance_run_id="acceptance",
        parent_execution_id="driver", environment={"PATH": "/usr/bin:/bin"}, activity_trace=True,
    )
    assert execution["exit_code"] == 0 and (outside / "escaped").is_file()
    result = _read_execution_activity(execution, method)
    assert result["outputs"] == [str(outside / "escaped")]


@pytest.mark.parametrize("flags", ["CLONE_NEWUSER", "CLONE_NEWNS"])
def test_implicit_unshare_separates_cwd(tmp_path, flags):
    method = tmp_path / "method"
    outside = tmp_path / "outside"
    method.mkdir()
    outside.mkdir()
    trace = tmp_path / f"implicit-unshare-{flags}.strace"
    trace.write_text(
        f'100 openat(AT_FDCWD, "{outside}", O_RDONLY|O_DIRECTORY) = 4\n'
        f'100 openat(AT_FDCWD, "{method}", O_RDONLY|O_DIRECTORY) = 5\n'
        '100 clone(child_stack=NULL, flags=CLONE_FS|SIGCHLD) = 101\n'
        f'101 unshare({flags}) = 0\n'
        '101 fchdir(4) = 0\n'
        '100 fchdir(5) = 0\n'
        '101 openat(AT_FDCWD, "escaped", O_WRONLY|O_CREAT|O_TRUNC, 0666) = 9\n'
    )
    result = read_activity_trace(trace, method, initial_symlinks={}, initial_symlink_inodes={})
    assert result["outputs"] == [str(outside / "escaped")]


def test_nonsharing_delayed_clone_descriptor_interleaving_fails_closed(tmp_path):
    method = tmp_path / "method"
    outside = tmp_path / "outside"
    method.mkdir()
    outside.mkdir()
    trace = tmp_path / "nonsharing-clone.strace"
    trace.write_text(
        f'100 openat(AT_FDCWD, "{method}", O_RDONLY|O_DIRECTORY) = 4\n'
        f'100 openat(AT_FDCWD, "{outside}", O_RDONLY|O_DIRECTORY) = 5\n'
        '100 clone(child_stack=NULL, flags=CLONE_FILES|SIGCHLD) = 101\n'
        '100 clone(child_stack=NULL, flags=SIGCHLD <unfinished ...>\n'
        '101 dup2(5, 4) = 4\n'
        '102 openat(4, "escaped", O_WRONLY|O_CREAT|O_TRUNC, 0666) = 6\n'
        '100 <... clone resumed>) = 102\n'
    )
    with pytest.raises(ValueError, match="interleaved unfinished descriptor mutation"):
        read_activity_trace(trace, method, initial_symlinks={}, initial_symlink_inodes={})


def test_nonsharing_delayed_clone_shared_cwd_interleaving_fails_closed(tmp_path):
    method = tmp_path / "method"
    outside = tmp_path / "outside"
    method.mkdir()
    outside.mkdir()
    trace = tmp_path / "nonsharing-clone-cwd.strace"
    trace.write_text(
        f'100 openat(AT_FDCWD, "{outside}", O_RDONLY|O_DIRECTORY) = 4\n'
        '100 clone(child_stack=NULL, flags=CLONE_FS|CLONE_FILES|SIGCHLD) = 101\n'
        '100 clone(child_stack=NULL, flags=SIGCHLD <unfinished ...>\n'
        '101 fchdir(4) = 0\n'
        '102 openat(AT_FDCWD, "escaped", O_WRONLY|O_CREAT|O_TRUNC, 0666) = 6\n'
        '100 <... clone resumed>) = 102\n'
    )
    with pytest.raises(ValueError, match="interleaved unfinished cwd mutation"):
        read_activity_trace(trace, method, initial_symlinks={}, initial_symlink_inodes={})


def test_nonsharing_delayed_clone_allows_unrelated_private_cwd(tmp_path):
    method = tmp_path / "method"
    outside = tmp_path / "outside"
    method.mkdir()
    outside.mkdir()
    trace = tmp_path / "nonsharing-clone-private-cwd.strace"
    trace.write_text(
        f'100 openat(AT_FDCWD, "{outside}", O_RDONLY|O_DIRECTORY) = 4\n'
        '100 clone(child_stack=NULL, flags=SIGCHLD) = 101\n'
        '100 clone(child_stack=NULL, flags=SIGCHLD <unfinished ...>\n'
        '101 fchdir(4) = 0\n'
        '101 openat(AT_FDCWD, "escaped", O_WRONLY|O_CREAT|O_TRUNC, 0666) = 6\n'
        '100 <... clone resumed>) = 102\n'
    )
    result = read_activity_trace(trace, method, initial_symlinks={}, initial_symlink_inodes={})
    assert result["outputs"] == [str(outside / "escaped")]


def test_unfinished_shared_descriptor_mutation_before_clone_fails_closed(tmp_path):
    method = tmp_path / "method"
    outside = tmp_path / "outside"
    method.mkdir()
    outside.mkdir()
    trace = tmp_path / "unfinished-before-clone.strace"
    trace.write_text(
        f'100 openat(AT_FDCWD, "{outside}", O_RDONLY|O_DIRECTORY) = 4\n'
        f'100 openat(AT_FDCWD, "{method}", O_RDONLY|O_DIRECTORY) = 5\n'
        '100 clone(child_stack=NULL, flags=CLONE_FILES|SIGCHLD) = 101\n'
        '101 dup2(5, 4 <unfinished ...>\n'
        '100 clone(child_stack=NULL, flags=SIGCHLD) = 102\n'
        '101 <... dup2 resumed>) = 4\n'
        '102 openat(4, "escaped", O_WRONLY|O_CREAT|O_TRUNC, 0666) = 6\n'
    )
    with pytest.raises(ValueError, match="interleaved unfinished descriptor mutation"):
        read_activity_trace(trace, method, initial_symlinks={}, initial_symlink_inodes={})


def test_unfinished_descriptor_allows_unrelated_process_snapshot(tmp_path):
    method = tmp_path / "method"
    method.mkdir()
    trace = tmp_path / "unrelated-process-snapshot.strace"
    trace.write_text(
        '100 clone(child_stack=NULL, flags=SIGCHLD) = 200\n'
        f'100 openat(AT_FDCWD, "{method}", O_RDONLY|O_DIRECTORY <unfinished ...>\n'
        '200 clone(child_stack=NULL, flags=SIGCHLD) = 201\n'
        '100 <... openat resumed>) = 4\n'
    )
    result = read_activity_trace(trace, method, initial_symlinks={}, initial_symlink_inodes={})
    assert result["outputs"] == []


@pytest.mark.parametrize("kind", ["exec", "close_range"])
def test_delayed_clone_unshare_is_not_relinked(tmp_path, kind):
    method = tmp_path / "method"
    outside = tmp_path / "outside"
    method.mkdir()
    outside.mkdir()
    trace = tmp_path / f"delayed-unshare-{kind}.strace"
    if kind == "exec":
        trace.write_text(
            f'100 openat(AT_FDCWD, "{outside}", O_RDONLY|O_DIRECTORY) = 6\n'
            f'100 openat(AT_FDCWD, "{method}", O_RDONLY|O_DIRECTORY) = 7\n'
            '100 clone(child_stack=NULL, flags=CLONE_FILES|CLONE_VFORK|SIGCHLD <unfinished ...>\n'
            '101 dup2(6, 20) = 20\n'
            '101 execve("/worker", ["worker"], NULL <unfinished ...>\n'
            '100 <... clone resumed>) = 101\n'
            '100 dup2(7, 20) = 20\n'
            '101 <... execve resumed>) = 0\n'
            '101 fchdir(20) = 0\n'
            '101 openat(AT_FDCWD, "escaped", O_WRONLY|O_CREAT|O_TRUNC, 0666) = 6\n'
        )
    else:
        trace.write_text(
            f'100 openat(AT_FDCWD, "{method}", O_RDONLY|O_DIRECTORY) = 4\n'
            '100 clone(child_stack=NULL, flags=CLONE_FILES|SIGCHLD <unfinished ...>\n'
            '101 close_range(5, 5, CLOSE_RANGE_UNSHARE) = 0\n'
            f'101 openat(AT_FDCWD, "{outside}", O_RDONLY|O_DIRECTORY) = 5\n'
            '100 <... clone resumed>) = 101\n'
            '100 dup2(4, 5) = 5\n'
            '101 fchdir(5) = 0\n'
            '101 openat(AT_FDCWD, "escaped", O_WRONLY|O_CREAT|O_TRUNC, 0666) = 6\n'
        )
    if kind == "exec":
        with pytest.raises(ValueError, match="interleaved unfinished descriptor mutation"):
            read_activity_trace(trace, method, initial_symlinks={}, initial_symlink_inodes={})
        return
    result = read_activity_trace(trace, method, initial_symlinks={}, initial_symlink_inodes={})
    assert result["outputs"] == [str(outside / "escaped")]


def test_pending_clone_snapshot_rebases_rename(tmp_path):
    method = tmp_path / "method"
    outside = tmp_path / "outside"
    tree = method / "tree"
    moved = outside / "tree"
    tree.mkdir(parents=True)
    outside.mkdir()
    trace = tmp_path / "pending-clone-rename.strace"
    trace.write_text(
        f'100 openat(AT_FDCWD, "{tree}", O_RDONLY|O_DIRECTORY) = 20\n'
        '100 clone(child_stack=NULL, flags=CLONE_FILES|SIGCHLD) = 101\n'
        '100 clone(child_stack=NULL, flags=SIGCHLD <unfinished ...>\n'
        f'101 rename("{tree}", "{moved}") = 0\n'
        '102 openat(20, "escaped", O_WRONLY|O_CREAT|O_TRUNC, 0666) = 6\n'
        '100 <... clone resumed>) = 102\n'
    )
    result = read_activity_trace(trace, method, initial_symlinks={}, initial_symlink_inodes={})
    assert result["outputs"] == [str(moved / "escaped")]


@pytest.mark.parametrize("flags", ["0", "CLOSE_RANGE_UNSHARE"])
def test_failed_close_range_preserves_prior_unshare(tmp_path, flags):
    method = tmp_path / "method"
    outside = tmp_path / "outside"
    method.mkdir()
    outside.mkdir()
    trace = tmp_path / f"failed-close-range-{flags}.strace"
    trace.write_text(
        f'100 openat(AT_FDCWD, "{method}", O_RDONLY|O_DIRECTORY) = 4\n'
        '100 clone(child_stack=NULL, flags=CLONE_FILES|SIGCHLD <unfinished ...>\n'
        '101 close_range(5, 5, CLOSE_RANGE_UNSHARE) = 0\n'
        f'101 close_range(99, 98, {flags}) = -1 EINVAL\n'
        f'101 openat(AT_FDCWD, "{outside}", O_RDONLY|O_DIRECTORY) = 5\n'
        '100 <... clone resumed>) = 101\n'
        '100 dup2(4, 5) = 5\n'
        '101 fchdir(5) = 0\n'
        '101 openat(AT_FDCWD, "escaped", O_WRONLY|O_CREAT|O_TRUNC, 0666) = 6\n'
    )
    result = read_activity_trace(trace, method, initial_symlinks={}, initial_symlink_inodes={})
    assert result["outputs"] == [str(outside / "escaped")]


@pytest.mark.parametrize("syscall", ["open", "openat", "openat2", "creat"])
def test_unfinished_open_with_descriptor_replacement_fails_closed(tmp_path, syscall):
    method = tmp_path / "method"
    outside = tmp_path / "outside"
    method.mkdir()
    outside.mkdir()
    trace = tmp_path / f"unfinished-{syscall}-replacement.strace"
    arguments = {
        "open": f'"{method}", O_RDONLY|O_DIRECTORY',
        "openat": f'AT_FDCWD, "{method}", O_RDONLY|O_DIRECTORY',
        "openat2": f'AT_FDCWD, "{method}", {{flags=O_RDONLY|O_DIRECTORY}}, 24',
        "creat": f'"{method}", 0666',
    }
    trace.write_text(
        f'100 openat(AT_FDCWD, "{outside}", O_RDONLY|O_DIRECTORY) = 3\n'
        '100 clone(child_stack=NULL, flags=CLONE_FILES|SIGCHLD) = 101\n'
        f'100 {syscall}({arguments[syscall]} <unfinished ...>\n'
        '101 dup2(3, 4) = 4\n'
        f'100 <... {syscall} resumed>) = 4\n'
    )
    with pytest.raises(ValueError, match="interleaved unfinished descriptor mutation"):
        read_activity_trace(trace, method, initial_symlinks={}, initial_symlink_inodes={})


def test_unfinished_open_allows_disjoint_shared_close(tmp_path):
    method = tmp_path / "method"
    outside = tmp_path / "outside"
    method.mkdir()
    outside.mkdir()
    trace = tmp_path / "unfinished-open-disjoint-close.strace"
    trace.write_text(
        '100 clone(child_stack=NULL, flags=CLONE_FILES|SIGCHLD) = 101\n'
        '100 clone(child_stack=NULL, flags=CLONE_FILES|SIGCHLD) = 102\n'
        f'100 openat(AT_FDCWD, "{method}", O_RDONLY|O_DIRECTORY) = 3\n'
        f'101 openat(AT_FDCWD, "{method}", O_RDONLY|O_DIRECTORY) = 4\n'
        f'102 openat(AT_FDCWD, "{outside}", O_RDONLY|O_DIRECTORY <unfinished ...>\n'
        '100 close(3 <unfinished ...>\n'
        '102 <... openat resumed>) = 5\n'
        '100 <... close resumed>) = 0\n'
        '102 close(5) = 0\n'
    )
    result = read_activity_trace(trace, method, initial_symlinks={}, initial_symlink_inodes={})
    assert result["outputs"] == []


def test_unfinished_shared_opens_allow_distinct_results(tmp_path):
    method = tmp_path / "method"
    outside = tmp_path / "outside"
    method.mkdir()
    outside.mkdir()
    trace = tmp_path / "unfinished-opens-distinct.strace"
    trace.write_text(
        '100 clone(child_stack=NULL, flags=CLONE_FILES|SIGCHLD) = 101\n'
        f'100 openat(AT_FDCWD, "{method}", O_RDONLY|O_DIRECTORY <unfinished ...>\n'
        f'101 openat(AT_FDCWD, "{outside}", O_RDONLY|O_DIRECTORY <unfinished ...>\n'
        '100 <... openat resumed>) = 3\n'
        '101 <... openat resumed>) = 4\n'
        '100 close(3) = 0\n'
        '101 close(4) = 0\n'
    )
    result = read_activity_trace(trace, method, initial_symlinks={}, initial_symlink_inodes={})
    assert result["outputs"] == []


def test_unfinished_shared_opens_reject_duplicate_result(tmp_path):
    method = tmp_path / "method"
    outside = tmp_path / "outside"
    method.mkdir()
    outside.mkdir()
    trace = tmp_path / "unfinished-opens-duplicate.strace"
    trace.write_text(
        '100 clone(child_stack=NULL, flags=CLONE_FILES|SIGCHLD) = 101\n'
        f'100 openat(AT_FDCWD, "{method}", O_RDONLY|O_DIRECTORY <unfinished ...>\n'
        f'101 openat(AT_FDCWD, "{outside}", O_RDONLY|O_DIRECTORY <unfinished ...>\n'
        '100 <... openat resumed>) = 3\n'
        '101 <... openat resumed>) = 3\n'
    )
    with pytest.raises(ValueError, match="interleaved unfinished descriptor mutation"):
        read_activity_trace(trace, method, initial_symlinks={}, initial_symlink_inodes={})


def test_unfinished_close_allows_reused_open_after_close_resume(tmp_path):
    method = tmp_path / "method"
    outside = tmp_path / "outside"
    method.mkdir()
    outside.mkdir()
    trace = tmp_path / "unfinished-close-reused-open.strace"
    trace.write_text(
        '100 clone(child_stack=NULL, flags=CLONE_FILES|SIGCHLD) = 101\n'
        '100 clone(child_stack=NULL, flags=CLONE_FILES|SIGCHLD) = 102\n'
        f'101 openat(AT_FDCWD, "{method}", O_RDONLY|O_DIRECTORY) = 3\n'
        '101 close(3 <unfinished ...>\n'
        f'102 openat(AT_FDCWD, "{outside}", O_RDONLY|O_DIRECTORY <unfinished ...>\n'
        '101 <... close resumed>) = 0\n'
        '102 <... openat resumed>) = 3\n'
        '102 close(3) = 0\n'
    )
    result = read_activity_trace(trace, method, initial_symlinks={}, initial_symlink_inodes={})
    assert result["outputs"] == []


def test_pending_close_resume_preserves_reused_descriptor(tmp_path):
    method = tmp_path / "method"
    outside = tmp_path / "outside"
    method.mkdir()
    outside.mkdir()
    trace = tmp_path / "unfinished-open-close-collision.strace"
    trace.write_text(
        '100 clone(child_stack=NULL, flags=CLONE_FILES|SIGCHLD) = 101\n'
        '100 clone(child_stack=NULL, flags=CLONE_FILES|SIGCHLD) = 102\n'
        f'100 openat(AT_FDCWD, "{method}", O_RDONLY|O_DIRECTORY) = 3\n'
        f'102 openat(AT_FDCWD, "{outside}", O_RDONLY|O_DIRECTORY <unfinished ...>\n'
        '100 close(3 <unfinished ...>\n'
        '102 <... openat resumed>) = 3\n'
        '100 <... close resumed>) = 0\n'
        '102 fchdir(3) = 0\n'
        '102 openat(AT_FDCWD, "escaped", O_WRONLY|O_CREAT|O_TRUNC, 0666) = 5\n'
    )
    result = read_activity_trace(trace, method, initial_symlinks={}, initial_symlink_inodes={})
    assert result["outputs"] == [str(outside / "escaped")]


def test_duplicate_pending_close_success_without_reuse_fails(tmp_path):
    method = tmp_path / "method"
    method.mkdir()
    trace = tmp_path / "duplicate-pending-closes.strace"
    trace.write_text(
        '100 clone(child_stack=NULL, flags=CLONE_FILES|SIGCHLD) = 101\n'
        f'100 openat(AT_FDCWD, "{method}", O_RDONLY|O_DIRECTORY) = 3\n'
        '100 close(3 <unfinished ...>\n'
        '101 close(3 <unfinished ...>\n'
        '100 <... close resumed>) = 0\n'
        '101 <... close resumed>) = 0\n'
    )
    with pytest.raises(ValueError, match="interleaved unfinished descriptor mutation"):
        read_activity_trace(trace, method, initial_symlinks={}, initial_symlink_inodes={})


def test_duplicate_pending_closes_allow_intervening_reuse(tmp_path):
    method = tmp_path / "method"
    outside = tmp_path / "outside"
    method.mkdir()
    outside.mkdir()
    trace = tmp_path / "duplicate-pending-closes-reuse.strace"
    trace.write_text(
        '100 clone(child_stack=NULL, flags=CLONE_FILES|SIGCHLD) = 101\n'
        '100 clone(child_stack=NULL, flags=CLONE_FILES|SIGCHLD) = 102\n'
        f'100 openat(AT_FDCWD, "{outside}", O_RDONLY|O_DIRECTORY) = 3\n'
        '100 close(3 <unfinished ...>\n'
        '101 close(3 <unfinished ...>\n'
        f'102 openat(AT_FDCWD, "{method}", O_RDONLY|O_DIRECTORY) = 3\n'
        '100 <... close resumed>) = 0\n'
        '101 <... close resumed>) = 0\n'
        '102 fchdir(3) = 0\n'
    )
    with pytest.raises(ValueError, match="unresolved fchdir descriptor"):
        read_activity_trace(trace, method, initial_symlinks={}, initial_symlink_inodes={})


def test_unfinished_open_does_not_revive_successfully_closed_descriptor(tmp_path):
    method = tmp_path / "method"
    outside = tmp_path / "outside"
    method.mkdir()
    outside.mkdir()
    trace = tmp_path / "unfinished-open-closed-result.strace"
    trace.write_text(
        '100 clone(child_stack=NULL, flags=CLONE_FILES|SIGCHLD) = 101\n'
        f'100 openat(AT_FDCWD, "{outside}", O_RDONLY|O_DIRECTORY <unfinished ...>\n'
        '101 close(4) = 0\n'
        '100 <... openat resumed>) = 4\n'
        '100 fchdir(4) = 0\n'
    )
    with pytest.raises(ValueError, match="unresolved fchdir descriptor"):
        read_activity_trace(trace, method, initial_symlinks={}, initial_symlink_inodes={})


def test_unfinished_open_closed_result_allows_subsequent_descriptor_reuse(tmp_path):
    method = tmp_path / "method"
    outside = tmp_path / "outside"
    method.mkdir()
    outside.mkdir()
    trace = tmp_path / "unfinished-open-closed-result-reuse.strace"
    trace.write_text(
        '100 clone(child_stack=NULL, flags=CLONE_FILES|SIGCHLD) = 101\n'
        f'100 openat(AT_FDCWD, "{method}", O_RDONLY|O_DIRECTORY <unfinished ...>\n'
        '101 close(4) = 0\n'
        '100 <... openat resumed>) = 4\n'
        f'100 openat(AT_FDCWD, "{outside}", O_RDONLY|O_DIRECTORY) = 4\n'
        '100 fchdir(4) = 0\n'
        '100 openat(AT_FDCWD, "escaped", O_WRONLY|O_CREAT|O_TRUNC, 0666) = 5\n'
    )
    result = read_activity_trace(trace, method, initial_symlinks={}, initial_symlink_inodes={})
    assert result["outputs"] == [str(outside / "escaped")]


def test_delayed_vfork_preserves_child_state(tmp_path):
    method = tmp_path / "method"
    outside = tmp_path / "outside"
    method.mkdir()
    outside.mkdir()
    trace = tmp_path / "delayed-vfork.strace"
    trace.write_text(
        '100 vfork( <unfinished ...>\n'
        f'101 openat(AT_FDCWD, "{outside}", O_RDONLY|O_DIRECTORY) = 3\n'
        '101 fchdir(3) = 0\n'
        '101 execve("/worker", ["worker"], NULL <unfinished ...>\n'
        '100 <... vfork resumed>) = 101\n'
        '101 <... execve resumed>) = 0\n'
        '101 openat(AT_FDCWD, "escaped", O_WRONLY|O_CREAT|O_TRUNC, 0666) = 4\n'
    )
    result = read_activity_trace(trace, method, initial_symlinks={}, initial_symlink_inodes={})
    assert result["outputs"] == [str(outside / "escaped")]


def test_vfork_parent_close_during_child_exec_preserves_private_tables(tmp_path):
    method = tmp_path / "method"
    outside = tmp_path / "outside"
    method.mkdir()
    outside.mkdir()
    trace = tmp_path / "vfork-parent-close.strace"
    trace.write_text(
        f'100 openat(AT_FDCWD, "{outside}", O_RDONLY|O_DIRECTORY) = 4\n'
        '100 vfork( <unfinished ...>\n'
        '101 execve("/worker", ["worker"], NULL <unfinished ...>\n'
        '100 <... vfork resumed>) = 101\n'
        '100 close(4) = 0\n'
        '101 <... execve resumed>) = 0\n'
        '101 fchdir(4) = 0\n'
        '101 openat(AT_FDCWD, "escaped", O_WRONLY|O_CREAT|O_TRUNC, 0666) = 5\n'
    )
    result = read_activity_trace(trace, method, initial_symlinks={}, initial_symlink_inodes={})
    assert result["outputs"] == [str(outside / "escaped")]


@pytest.mark.parametrize("kind", ["cwd", "descriptors"])
def test_delayed_clone_reconciles_shared_state(tmp_path, kind):
    method = tmp_path / "method"
    outside = tmp_path / "outside"
    method.mkdir()
    outside.mkdir()
    trace = tmp_path / f"delayed-clone-{kind}.strace"
    if kind == "cwd":
        trace.write_text(
            f'100 openat(AT_FDCWD, "{outside}", O_RDONLY|O_DIRECTORY) = 4\n'
            '100 clone(child_stack=NULL, flags=CLONE_FS|CLONE_VFORK|SIGCHLD <unfinished ...>\n'
            '101 fchdir(4) = 0\n'
            '100 <... clone resumed>) = 101\n'
            '100 openat(AT_FDCWD, "escaped", O_WRONLY|O_CREAT|O_TRUNC, 0666) = 6\n'
        )
    else:
        trace.write_text(
            f'100 openat(AT_FDCWD, "{outside}", O_RDONLY|O_DIRECTORY) = 4\n'
            '100 clone(child_stack=NULL, flags=CLONE_FILES|SIGCHLD <unfinished ...>\n'
            f'101 openat(AT_FDCWD, "{method}", O_RDONLY|O_DIRECTORY) = 5\n'
            '101 fchdir(5) = 0\n'
            '100 <... clone resumed>) = 101\n'
            '100 dup2(4, 5) = 5\n'
            '101 fchdir(5) = 0\n'
            '101 openat(AT_FDCWD, "escaped", O_WRONLY|O_CREAT|O_TRUNC, 0666) = 6\n'
        )
    result = read_activity_trace(trace, method, initial_symlinks={}, initial_symlink_inodes={})
    assert result["outputs"] == [str(outside / "escaped")]


def test_unfinished_descriptor_xattr_fails_closed(tmp_path):
    method = tmp_path / "method"
    outside = tmp_path / "outside"
    inside = tmp_path / "inside"
    method.mkdir()
    outside.mkdir()
    inside.mkdir()
    trace = tmp_path / "descriptor-xattr-resume.strace"
    trace.write_text(
        f'100 openat(AT_FDCWD, "{outside}", O_RDONLY) = 3\n'
        '100 fsetxattr(3, "user.review", "x", 1, 0 <unfinished ...>\n'
        '100 close(3) = 0\n'
        f'100 openat(AT_FDCWD, "{inside}", O_RDONLY) = 3\n'
        '100 <... fsetxattr resumed>) = 0\n'
    )
    with pytest.raises(ValueError, match="interleaved unfinished descriptor mutation"):
        read_activity_trace(trace, method, initial_symlinks={}, initial_symlink_inodes={})


def test_close_range_forgets_removed_descriptors(tmp_path):
    method = tmp_path / "method"
    outside = tmp_path / "outside"
    method.mkdir()
    outside.mkdir()
    trace = tmp_path / "close-range.strace"
    trace.write_text(
        f'100 openat(AT_FDCWD, "{method}", O_RDONLY|O_DIRECTORY) = 3\n'
        f'100 openat(AT_FDCWD, "{outside}", O_RDONLY|O_DIRECTORY) = 4\n'
        '100 close_range(3, 4, 0) = 0\n'
        '100 fchdir(3) = 0\n'
    )
    with pytest.raises(ValueError, match="unresolved fchdir descriptor"):
        read_activity_trace(trace, method, initial_symlinks={}, initial_symlink_inodes={})


def test_descriptor_xattr_mutations_are_recorded(tmp_path):
    execution = execute(
        ["/usr/bin/python3", "-c", "import ctypes; libc=ctypes.CDLL(None,use_errno=True); assert libc.fsetxattr(1,b'user.rocm_review',b'payload',7,0)==0"],
        cwd=tmp_path, evidence_root=tmp_path, execution_id="descriptor-xattr",
        acceptance_run_id="acceptance", parent_execution_id="driver",
        environment={"PATH": "/usr/bin:/bin"}, activity_trace=True,
    )
    assert execution["exit_code"] == 0
    stdout_path = json.loads(Path(execution["terminal_path"]).read_text())["stdout_path"]
    result = _read_execution_activity(execution, tmp_path)
    assert stdout_path in result["mutations"]


def test_renameat_quoted_comma_preserves_dirfd(tmp_path):
    method = tmp_path / "method"
    outside = tmp_path / "outside"
    method.mkdir()
    outside.mkdir()
    source = method / "a, 4, b"
    trace = tmp_path / "quoted-comma.strace"
    trace.write_text(f'123 renameat(AT_FDCWD, "{source}", AT_FDCWD, "dest") = 0\n')
    result = read_activity_trace(trace, outside, initial_symlinks={}, initial_symlink_inodes={})
    assert result["mutations"] == [str(source), str(outside / "dest")]


def test_directory_rename_preserves_symlink_cwd_and_dirfd_state(tmp_path):
    for mode in ("cwd", "dirfd"):
        case_root = tmp_path / mode
        method = case_root / "method"
        outside = case_root / "outside"
        tree = method / "tree"
        moved = method / "moved"
        tree.mkdir(parents=True)
        outside.mkdir()
        if mode == "cwd":
            argv = [
                "/bin/sh", "-c",
                f"ln -s {outside} tree/alias; cd tree; mv {tree} {moved}; "
                f"printf payload > alias/payload; cd {method}; rm moved/alias; ln -s {method} moved/alias",
            ]
        else:
            script = (
                "import os; "
                f"os.symlink({str(outside)!r}, {str(tree / 'alias')!r}); "
                f"descriptor = os.open({str(tree)!r}, os.O_RDONLY | os.O_DIRECTORY); "
                f"os.rename({str(tree)!r}, {str(moved)!r}); "
                "output = os.open('alias/payload', os.O_WRONLY | os.O_CREAT, 0o666, dir_fd=descriptor); "
                "os.write(output, b'payload'); os.close(output); os.close(descriptor); "
                f"os.unlink({str(moved / 'alias')!r}); os.symlink({str(method)!r}, {str(moved / 'alias')!r})"
            )
            argv = ["/usr/bin/python3", "-c", script]
        execution = execute(
            argv, cwd=method, evidence_root=case_root,
            execution_id=f"rename-{mode}", acceptance_run_id="acceptance",
            parent_execution_id="driver", environment={"PATH": "/usr/bin:/bin"}, activity_trace=True,
        )
        assert execution["exit_code"] == 0 and (outside / "payload").is_file()
        invocation = json.loads(Path(execution["invocation_path"]).read_text())
        result = _read_execution_activity(execution, method)
        assert str(outside / "payload") in result["outputs"]
        assert str(method / "payload") not in result["outputs"]


def test_directory_exchange_preserves_both_symlink_subtrees(tmp_path):
    method = tmp_path / "method"
    left = method / "left"
    right = method / "right"
    outside_left = tmp_path / "outside-left"
    outside_right = tmp_path / "outside-right"
    left.mkdir(parents=True)
    right.mkdir()
    outside_left.mkdir()
    outside_right.mkdir()
    script = (
        "import ctypes, os; "
        f"os.symlink({str(outside_left)!r}, {str(left / 'alias')!r}); "
        f"os.symlink({str(outside_right)!r}, {str(right / 'alias')!r}); "
        f"os.rename({str(left)!r}, {str(left)!r}); "
        "renameat2 = ctypes.CDLL(None, use_errno=True).renameat2; "
        f"result = renameat2(-100, {str(left)!r}.encode(), -100, {str(right)!r}.encode(), 2); "
        "assert result == 0, ctypes.get_errno(); "
        f"output = os.open({str(left / 'alias' / 'payload')!r}, os.O_WRONLY | os.O_CREAT); "
        "os.write(output, b'payload'); os.close(output); "
        f"os.unlink({str(left / 'alias')!r}); os.symlink({str(method)!r}, {str(left / 'alias')!r}); "
        f"os.unlink({str(right / 'alias')!r}); os.symlink({str(method)!r}, {str(right / 'alias')!r})"
    )
    execution = execute(
        ["/usr/bin/python3", "-c", script], cwd=method, evidence_root=tmp_path,
        execution_id="exchange-symlinks", acceptance_run_id="acceptance",
        parent_execution_id="driver", environment={"PATH": "/usr/bin:/bin"}, activity_trace=True,
    )
    assert execution["exit_code"] == 0 and (outside_right / "payload").is_file()
    invocation = json.loads(Path(execution["invocation_path"]).read_text())
    result = _read_execution_activity(execution, method)
    assert str(outside_right / "payload") in result["outputs"]
    assert str(outside_left / "payload") not in result["outputs"]
    assert str(left / "payload") not in result["outputs"]


def test_activity_trace_parses_each_operand_dirfd_and_descriptor_mutations(tmp_path):
    trace = tmp_path / "dirfd.strace"
    trace.write_text(
        '123 openat(AT_FDCWD, "/tmp/root", O_RDONLY|O_DIRECTORY) = 3\n'
        '123 openat(AT_FDCWD, "/tmp/outside", O_RDONLY|O_DIRECTORY) = 4\n'
        '123 renameat(3</tmp/root>, "old", 4</tmp/outside>, "new", 0) = 0\n'
        '123 symlinkat("target", 4</tmp/outside>, "link") = 0\n'
        '123 execveat(3</tmp/root>, "worker", ["worker"], 0x1, 0) = 0\n'
        '123 openat(AT_FDCWD, "/tmp/root/file", O_RDWR) = 5\n'
        '123 fchmod(5, 0644) = 0\n'
    )
    result = read_activity_trace(trace, tmp_path)
    assert result["executions"] == ["/tmp/root/worker"]
    assert result["mutations"] == ["/tmp/root/old", "/tmp/outside/new", "/tmp/outside/link", "/tmp/root/file"]


def test_activity_trace_inherits_descriptors_and_honors_exec_transitions(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    trace = tmp_path / "descriptors.strace"
    trace.write_text(
        f'123 openat(AT_FDCWD, "{root}", O_RDONLY|O_DIRECTORY) = 3\n'
        f'123 openat(AT_FDCWD, "{root}/file", O_RDWR) = 4\n'
        '123 clone(SIGCHLD) = 124\n'
        '124 openat(3, "child", O_RDWR) = 5\n'
        '124 dup(5) = 6\n'
        '124 close(5) = 0\n'
        '124 ftruncate(6, 4096) = 0\n'
        '123 close(4) = 0\n'
        '124 fchmod(4, 0644) = 0\n'
        '123 clone(CLONE_FILES|SIGCHLD) = 125\n'
        '125 dup(3) = 7\n'
        '123 openat(7, "shared", O_RDWR|O_CLOEXEC) = 8\n'
        '123 execve("/worker", ["worker"], 0x1) = 0\n'
        '123 openat(7, "after-exec", O_RDWR) = 9\n'
        '123 fchmod(9, 0644) = 0\n'
    )
    result = read_activity_trace(trace, tmp_path)
    assert result["executions"] == ["/worker"]
    assert result["mutations"] == [str(root / "child"), str(root / "file"), str(root / "after-exec")]

    close_on_exec = tmp_path / "close-on-exec.strace"
    close_on_exec.write_text(
        f'123 openat(AT_FDCWD, "{root}", O_RDONLY|O_DIRECTORY|O_CLOEXEC) = 3\n'
        '123 execve("/worker", ["worker"], 0x1) = 0\n'
        '123 openat(3, "unresolved", O_RDWR) = 4\n'
    )
    with pytest.raises(ValueError, match="unresolved dirfd path"):
        read_activity_trace(close_on_exec, tmp_path)


def test_activity_mutations_preserve_final_symlink_components(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    payload = root / "payload"
    payload.write_bytes(b"payload")
    escape = tmp_path / "escape"
    escape.symlink_to(payload)
    renamed = tmp_path / "renamed"
    renamed.symlink_to(payload)
    alias = tmp_path / "alias"
    alias.symlink_to(root, target_is_directory=True)
    trace = tmp_path / "mutation-paths.strace"
    trace.write_text(
        '123 symlinkat("root/payload", AT_FDCWD, "escape") = 0\n'
        '123 linkat(AT_FDCWD, "root/payload", AT_FDCWD, "hard", 0) = 0\n'
        '123 renameat(AT_FDCWD, "escape", AT_FDCWD, "renamed") = 0\n'
        '123 chmod("escape", 0644) = 0\n'
        '123 mkdirat(AT_FDCWD, "alias/newdir", 0755) = 0\n'
    )
    result = read_activity_trace(trace, tmp_path)
    assert result["mutations"] == [str(escape), str(payload), str(tmp_path / "hard"), str(renamed), str(root / "newdir")]


def test_descendant_tools_require_physical_allowlisted_identity(tmp_path):
    root = Path("/bin/sh").resolve()
    python = Path("/usr/bin/python3").resolve()
    host_compiler = Path("/usr/bin/cc").resolve()
    nvcc = tmp_path / "nvcc"
    shutil.copy2("/bin/true", nvcc)
    allowlist = {
        str(path): "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (root, python, host_compiler, nvcc)
    }
    invocation = {"argv": [str(root)], "cwd": str(tmp_path), "environment": {"PATH": "/usr/bin:/bin"}}
    auxiliary = {"id": "auxiliary", "method_type": "auxiliary", "operation": "install-assets"}
    executions = [str(root), str(python)]
    validate_activity_executions(auxiliary, invocation, executions, allowlist)
    with pytest.raises(ValueError, match="unexpected descendant executable"):
        validate_activity_executions(auxiliary, invocation, executions, {**allowlist, str(python): "sha256:" + "0" * 64})

    nvcc_invocation = {"argv": [str(root)], "cwd": str(tmp_path), "environment": {"PATH": "/usr/bin:/bin", "CC": str(nvcc)}}
    compilation = {"id": "nvcc-compilation", "method_type": "compilation", "operation": "compile"}
    executions = [str(root), str(host_compiler)]
    validate_activity_executions(compilation, nvcc_invocation, executions, allowlist)
    with pytest.raises(ValueError, match="unexpected descendant executable"):
        validate_activity_executions(compilation, nvcc_invocation, executions, {**allowlist, str(host_compiler): "sha256:" + "0" * 64})


def test_amdclang_llvm_offload_descendants_are_allowlisted(tmp_path):
    compiler = Path("/home/colivier/.local/rocm/bin/amdclang++")
    if not compiler.is_file():
        pytest.skip("amdclang++ is not available")
    source = tmp_path / "probe.hip"
    source.write_text("extern \"C\" int hipGetDevice(int*);\nint main() { int device = 0; return hipGetDevice(&device); }\n")
    output = tmp_path / "probe"
    execution = execute(
        [str(compiler), "-x", "hip", "-O0", "--rocm-path=/home/colivier/.local/rocm", "--offload-arch=gfx1200", "-Xclang", "-I", "-Xclang", "/home/colivier/.local/rocm/include", str(source), "-o", str(output)],
        cwd=tmp_path, evidence_root=tmp_path, execution_id="amdclang-offload",
        acceptance_run_id="acceptance", parent_execution_id="driver",
        environment={"PATH": "/home/colivier/.local/rocm/bin:/usr/bin:/bin", "CC": str(compiler), "ROCM_PATH": "/home/colivier/.local/rocm"},
        activity_trace=True,
    )
    if execution["exit_code"] != 0:
        terminal = json.loads(Path(execution["terminal_path"]).read_text())
        pytest.fail(Path(terminal["stderr_path"]).read_text(errors="replace"))
    invocation = json.loads(Path(execution["invocation_path"]).read_text())
    result = _read_execution_activity(execution, tmp_path)
    names = {Path(value).name for value in result["executions"]}
    assert {"clang-linker-wrapper", "llvm-offload-binary", "clang-offload-bundler"}.issubset(names)
    allowlist = {
        str(Path(value).resolve()): "sha256:" + hashlib.sha256(Path(value).resolve().read_bytes()).hexdigest()
        for value in result["executions"]
    }
    method = {"id": "amdclang-offload", "method_type": "compilation", "operation": "compile"}
    validate_activity_executions(method, invocation, result["executions"], allowlist)


def test_unowned_tmp_deletion_is_not_exempted(tmp_path):
    manifest, manifest_path = _compile_production_fixture(tmp_path)
    method = manifest["methods"][0]
    source_path, source_digest = next(iter(method["source_inputs"].items()))
    shared = Path(f"/tmp/parity-unowned-{os.getpid()}")
    script = f"from pathlib import Path; p=Path({str(shared)!r}); p.write_bytes(b'unrelated'); p.unlink()"
    method.update({
        "id": "build-amd-unowned-tmp", "method_type": "auxiliary", "operation": "install-assets",
        "argv": ["/bin/sh", "-c", shlex.join(["/usr/bin/python3", "-c", script])],
        "source_inputs": {source_path: source_digest}, "outputs": {},
    })
    method.pop("dependency_file")
    method.pop("link_inputs")
    manifest_path.write_bytes(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())
    with pytest.raises(ValueError, match="wrote outside its declared root"):
        run_production(manifest_path)


def test_compiler_arguments_include_audit_objects(tmp_path):
    audit = tmp_path / "libaudit.so"
    audit.write_bytes(b"audit")
    result = compiler_argument_inputs(["cc", "-x", "assembler", "-Wl,--audit," + str(audit), "probe.s"], tmp_path, [])
    assert result["actual_inputs"] == [str(audit)]
    assert result["link_inputs"] == [str(audit)]


@pytest.mark.parametrize("script", [
    "/usr/bin/strip `/usr/bin/python3 -c 'pass'` /tmp/libprobe.so",
    "/usr/bin/strip \"$(/usr/bin/python3 -c 'pass')\" /tmp/libprobe.so",
])
def test_auxiliary_shell_command_substitution_is_rejected(script):
    method = {"id": "build-amd-finalize", "method_type": "auxiliary", "operation": "native-finalize", "source_inputs": {}}
    invocation = {"argv": ["/bin/sh", "-c", script]}
    with pytest.raises(ParityError, match="shell command substitution"):
        _check_production_compiler_invocation(method, invocation, {"compiler_path": ""})


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_auxiliary_double_quoted_continued_substitution_is_rejected_by_both_validators(newline):
    script = "/usr/bin/strip \"$" + "\\" + newline + "(/usr/bin/python3 -c 'pass')\" /tmp/libprobe.so"
    method = {"id": "build-amd-continued-substitution", "method_type": "auxiliary", "operation": "native-finalize", "source_inputs": {}, "argv": ["/bin/sh", "-c", script]}
    with pytest.raises(ValueError, match="shell command substitution"):
        _validate_auxiliary_operation(method)
    with pytest.raises(ParityError, match="shell command substitution"):
        _check_production_compiler_invocation(method, method, {"compiler_path": ""})


@pytest.mark.parametrize("script", [
    "/bin/cp /a /b || /usr/bin/python3 /tmp/external.py",
    "/bin/cp /a /b\n/usr/bin/python3 /tmp/external.py",
    "/bin/cp /a /b; /usr/bin/python3 /tmp/external.py",
    "/bin/cp /a /b | /usr/bin/python3 /tmp/external.py",
    "/bin/cp /a /b |& /usr/bin/python3 /tmp/external.py",
    "/bin/cp /a /b & /usr/bin/python3 /tmp/external.py",
    "/bin/cp /a /b 2> /tmp/log",
    "/bin/cp /a /b 2>> /tmp/log",
    "/bin/cp /a /b 2>&1",
    "/bin/cp /a /b &> /tmp/log",
    "/bin/cp /a /b <<< /tmp/input",
    "/bin/cp /a /b >| /tmp/output",
    "/bin/cp /a /b &&& /bin/chmod 0644 /b",
    "/bin/cp /a /b ;; /bin/chmod 0644 /b",
    "/bin/cp /a /b ;& /bin/chmod 0644 /b",
    "/bin/cp /a /b ;;& /bin/chmod 0644 /b",
])
def test_auxiliary_shell_control_operators_are_rejected_by_both_validators(script):
    method = {"id": "build-amd-control", "method_type": "auxiliary", "operation": "install-assets", "source_inputs": {}, "argv": ["/bin/sh", "-c", script]}
    with pytest.raises(ValueError, match="unsupported shell operator"):
        _validate_auxiliary_operation(method)
    with pytest.raises(ParityError, match="unsupported shell operator"):
        _check_production_compiler_invocation(method, method, {"compiler_path": ""})


def test_auxiliary_shell_preserves_quoted_and_continued_and_commands():
    script = "/bin/cp '/tmp/a&&b' '/tmp/out>file' && \\\n /bin/chmod 0644 '/tmp/out>file' && /usr/bin/python3 -c 'print(\"&& || >\\n\")'"
    method = {"id": "build-amd-valid-shell", "method_type": "auxiliary", "operation": "install-assets", "source_inputs": {}, "argv": ["/bin/sh", "-c", script]}
    _validate_auxiliary_operation(method)
    _check_production_compiler_invocation(method, method, {"compiler_path": ""})
    method["argv"][2] = "/usr/bin/python3 /tmp/external.py"
    with pytest.raises(ValueError, match="inline reviewed installation logic"):
        _validate_auxiliary_operation(method)
    with pytest.raises(ParityError, match="inline reviewed installation logic"):
        _check_production_compiler_invocation(method, method, {"compiler_path": ""})


def test_physical_elf_compiler_wrapper_is_rejected_by_descendant_policy(tmp_path):
    wrapper_source = tmp_path / "wrapper.c"
    wrapper_source.write_text('#include <unistd.h>\nint main(int argc, char **argv) { (void)argc; argv[0] = (char *)"/usr/bin/cc"; execv("/usr/bin/cc", argv); return 127; }\n')
    wrapper = tmp_path / "ccache-like"
    subprocess.run(["/usr/bin/cc", str(wrapper_source), "-o", str(wrapper)], check=True, capture_output=True)
    manifest, manifest_path = _compile_production_fixture(tmp_path)
    method = manifest["methods"][0]
    method["argv"][0] = str(wrapper)
    method["environment"]["CC"] = str(wrapper)
    manifest_path.write_bytes(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())
    with pytest.raises(ValueError, match="unexpected descendant executable"):
        run_production(manifest_path)


@pytest.mark.parametrize("option", ["-Wl,@{response}", "-Xlinker"])
def test_linker_owned_response_files_and_bare_inputs_are_classified(tmp_path, option):
    response = tmp_path / "link.rsp"
    linked = tmp_path / "hidden.a"
    linked.write_bytes(b"archive")
    response.write_text(str(linked) + "\n")
    arguments = ["cc", option.format(response=response), "probe.s"]
    if option == "-Xlinker":
        arguments.insert(2, f"@{response}")
    result = compiler_argument_inputs(arguments, tmp_path, [str(response), str(linked)])
    assert result["response_inputs"] == [str(response)]
    assert result["link_inputs"] == [str(linked)]
    assert set(result["actual_inputs"]) == {str(response), str(linked)}


def _compile_production_fixture(tmp_path, decoy=False):
    repository = tmp_path / "repository"
    repository.mkdir()
    _test_git(repository, "init", "-q")
    _test_git(repository, "config", "user.name", "Parity Test")
    _test_git(repository, "config", "user.email", "parity@example.invalid")
    assembly = ".section .text\n.globl fixture_entry\nfixture_entry:\nxor %eax, %eax\nret\n"
    source = repository / "actual.s"
    decoy_source = repository / "decoy.s"
    source.write_text(assembly)
    decoy_source.write_text(assembly + ".globl decoy_entry\ndecoy_entry:\nret\n")
    _test_git(repository, "add", ".")
    _test_git(repository, "commit", "-q", "-m", "compiler inputs")
    commit = _test_git(repository, "rev-parse", "HEAD")
    root = tmp_path / "output"
    evidence = tmp_path / "evidence"
    root.mkdir()
    evidence.mkdir()
    dependency_file = evidence / "actual.d"
    output = root / "libactual.so"
    expected = tmp_path / "expected.so"
    argv = [
        "/usr/bin/cc", "-shared", "-nostdlib", "-Wl,-soname,libactual.so", "-x", "assembler-with-cpp",
        str(source), "-nostdinc", "-MD", "-MF", str(dependency_file), "-o", str(output),
    ]
    expected_argv = list(argv)
    expected_argv[-1] = str(expected)
    expected_argv[expected_argv.index(str(dependency_file))] = str(tmp_path / "expected.d")
    subprocess.run(expected_argv, check=True, capture_output=True)
    selected_source = decoy_source if decoy else source
    manifest = {
        "schema": "deepstream-rocm-acceptance-production-v1",
        "evaluation_commit": commit, "source_tree_digest": DIGEST,
        "acceptance_run_id": "acceptance", "parent_execution_id": "driver",
        "repository_root": str(repository), "evidence_root": str(evidence),
        "production_path": str(evidence / "production.json"), "sealed_source_roots": [str(repository)],
        "methods": [{
            "id": "build-renamed-compilation", "kind": "build", "method_type": "compilation",
            "depends_on": [], "root": str(root), "cwd": str(repository),
            "environment": {"PATH": "/usr/bin:/bin", "CC": "/usr/bin/cc"},
            "argv": argv, "dependency_file": str(dependency_file), "link_inputs": [],
            "outputs": {"libactual.so": "sha256:" + hashlib.sha256(expected.read_bytes()).hexdigest()},
            "links": {}, "source_inputs": {str(selected_source): "sha256:" + hashlib.sha256(selected_source.read_bytes()).hexdigest()},
        }],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_bytes(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())
    return manifest, manifest_path


def _external_builder_manifest(root, separator):
    manifest, manifest_path = _compile_production_fixture(root)
    method = manifest["methods"][0]
    source, source_digest = next(iter(method["source_inputs"].items()))
    repository = Path(manifest["repository_root"])
    builder = repository / "external_builder.py"
    output = Path(method["root"]) / "libactual.so"
    builder.write_text(
        "from pathlib import Path\nimport sys\n"
        "out=Path(sys.argv[1]); out.write_bytes(Path(sys.argv[2]).read_bytes()+b'external-builder\\n')\n"
    )
    expected = Path(source).read_bytes() + b"external-builder\n"
    script = (
        f"/bin/cp /definitely/missing /unused{separator}"
        f"/usr/bin/python3 {shlex.quote(str(builder))} {shlex.quote(str(output))} {shlex.quote(source)}"
    )
    method.update({
        "id": "build-amd-external-script", "method_type": "auxiliary", "operation": "install-assets",
        "argv": ["/bin/sh", "-c", script],
        "source_inputs": {
            str(builder): "sha256:" + hashlib.sha256(builder.read_bytes()).hexdigest(),
            source: source_digest,
        },
        "outputs": {"libactual.so": "sha256:" + hashlib.sha256(expected).hexdigest()},
    })
    method.pop("dependency_file")
    method.pop("link_inputs")
    manifest_path.write_bytes(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())
    return method, manifest_path


@pytest.mark.parametrize("separator", [" || ", "\n"])
def test_auxiliary_external_builder_command_chains_fail_end_to_end(tmp_path, separator):
    method, manifest_path = _external_builder_manifest(tmp_path, separator)
    with pytest.raises(ParityError, match="unsupported shell operator"):
        _check_production_compiler_invocation(method, method, {"compiler_path": ""})
    with pytest.raises(ValueError, match="unsupported shell operator"):
        run_production(manifest_path)


def test_auxiliary_quoted_and_command_chain_succeeds_end_to_end(tmp_path):
    manifest, manifest_path = _compile_production_fixture(tmp_path)
    method = manifest["methods"][0]
    prebuilt = tmp_path / "pre&&built>.so"
    shutil.copy2(tmp_path / "expected.so", prebuilt)
    output_name = "libactual&&out>.so"
    output = Path(method["root"]) / output_name
    script = shlex.join(["/bin/cp", str(prebuilt), str(output)]) + " && " + shlex.join(["/bin/chmod", "0644", str(output)])
    method.update({
        "id": "build-amd-quoted-and", "method_type": "auxiliary", "operation": "install-assets",
        "argv": ["/bin/sh", "-c", script],
        "source_inputs": {str(prebuilt): "sha256:" + hashlib.sha256(prebuilt.read_bytes()).hexdigest()},
        "outputs": {output_name: "sha256:" + hashlib.sha256(prebuilt.read_bytes()).hexdigest()},
    })
    method.pop("dependency_file")
    method.pop("link_inputs")
    manifest["sealed_source_roots"].append(str(tmp_path))
    manifest_path.write_bytes(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())
    result = run_production(manifest_path)
    production = json.loads(Path(result["path"]).read_text())
    assert production["methods"][0]["outputs"] == method["outputs"]
    assert output.read_bytes() == prebuilt.read_bytes()


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_auxiliary_continued_substitution_fails_before_end_to_end_execution(tmp_path, newline):
    manifest, manifest_path = _compile_production_fixture(tmp_path)
    method = manifest["methods"][0]
    prebuilt = tmp_path / "prebuilt.so"
    shutil.copy2(tmp_path / "expected.so", prebuilt)
    output = Path(method["root"]) / "libactual.so"
    script = "/bin/cp \"$" + "\\" + newline + "(/bin/echo " + shlex.quote(str(prebuilt)) + ")\" " + shlex.quote(str(output))
    method.update({
        "id": "build-amd-continued-substitution", "method_type": "auxiliary", "operation": "install-assets",
        "argv": ["/bin/sh", "-c", script],
        "source_inputs": {str(prebuilt): "sha256:" + hashlib.sha256(prebuilt.read_bytes()).hexdigest()},
        "outputs": {"libactual.so": "sha256:" + hashlib.sha256(prebuilt.read_bytes()).hexdigest()},
    })
    method.pop("dependency_file")
    method.pop("link_inputs")
    manifest["sealed_source_roots"].append(str(tmp_path))
    manifest_path.write_bytes(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())
    with pytest.raises(ValueError, match="shell command substitution"):
        run_production(manifest_path)
    assert not output.exists()


def test_production_compiler_input_closure_rejects_decoys_and_substitution(tmp_path):
    manifest, manifest_path = _compile_production_fixture(tmp_path)
    result = run_production(manifest_path)
    production = json.loads(Path(result["path"]).read_text())
    record = production["methods"][0]
    evidence = validate_execution_record(
        record["execution"], acceptance_run_id="acceptance", parent_execution_id="driver", require_success=True,
    )
    data = {
        "evaluation_commit": manifest["evaluation_commit"],
        "acceptance_run": {
            "repository_root": manifest["repository_root"], "gitlink_roots": {},
            "backend_environments": {"amd": {"deps_root": str(tmp_path / "empty-deps")}},
        },
        "build_records": [], "package_records": [], "install_manifests": [],
    }
    _check_production_source_closure(record, manifest["methods"][0], data, evidence, {})
    decoy_source = next(iter(Path(manifest["repository_root"]).glob("decoy.s")))
    decoy_digest = "sha256:" + hashlib.sha256(decoy_source.read_bytes()).hexdigest()
    record["source_inputs"] = {str(decoy_source): decoy_digest}
    manifest["methods"][0]["source_inputs"] = {str(decoy_source): decoy_digest}
    with pytest.raises(ParityError, match="compiler actual/declared input closure mismatch"):
        _check_production_source_closure(record, manifest["methods"][0], data, evidence, {})
    decoy_root = tmp_path / "decoy-case"
    decoy_root.mkdir()
    _, decoy_manifest = _compile_production_fixture(decoy_root, decoy=True)
    with pytest.raises(ValueError, match="compiler input closure mismatch"):
        run_production(decoy_manifest)


def test_auxiliary_copy_cannot_use_a_decoy_input_declaration(tmp_path):
    manifest, manifest_path = _compile_production_fixture(tmp_path)
    method = manifest["methods"][0]
    prebuilt = tmp_path / "prebuilt.so"
    shutil.copy2(tmp_path / "expected.so", prebuilt)
    output = Path(method["root"]) / "libactual.so"
    decoy = next(iter(method["source_inputs"].items()))
    method.update({
        "id": "build-amd-copy",
        "method_type": "auxiliary",
        "operation": "install-assets",
        "argv": ["/bin/sh", "-c", shlex.join(["/bin/cp", str(prebuilt), str(output)])],
        "source_inputs": {decoy[0]: decoy[1]},
        "outputs": {"libactual.so": "sha256:" + hashlib.sha256(prebuilt.read_bytes()).hexdigest()},
    })
    method.pop("dependency_file")
    method.pop("link_inputs")
    manifest_path.write_bytes(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())
    with pytest.raises(ValueError, match="auxiliary actual/declared input closure mismatch"):
        run_production(manifest_path)

    output.unlink()
    method["source_inputs"] = {str(prebuilt): "sha256:" + hashlib.sha256(prebuilt.read_bytes()).hexdigest()}
    manifest["sealed_source_roots"].append(str(tmp_path))
    manifest_path.write_bytes(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())
    result = run_production(manifest_path)
    production = json.loads(Path(result["path"]).read_text())
    assert production["methods"][0]["activity_inputs"] == [str(prebuilt)]


def test_auxiliary_builder_cannot_substitute_stat_for_content_input(tmp_path):
    manifest, manifest_path = _compile_production_fixture(tmp_path)
    method = manifest["methods"][0]
    decoy_path, decoy_digest = next(iter(method["source_inputs"].items()))
    output = Path(method["root"]) / "libactual.so"
    payload = b"unrelated embedded bytes\n"
    script = f"import os; from pathlib import Path; os.stat({decoy_path!r}); Path({str(output)!r}).write_bytes({payload!r})"
    method.update({
        "id": "build-amd-stat-only", "method_type": "auxiliary", "operation": "install-assets",
        "argv": ["/bin/sh", "-c", shlex.join(["/usr/bin/python3", "-c", script])],
        "outputs": {"libactual.so": "sha256:" + hashlib.sha256(payload).hexdigest()},
    })
    method.pop("dependency_file")
    method.pop("link_inputs")
    manifest_path.write_bytes(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())
    with pytest.raises(ValueError, match="auxiliary actual/declared input closure mismatch"):
        run_production(manifest_path)


def test_production_traced_writes_are_confined_to_declared_root(tmp_path):
    manifest, manifest_path = _compile_production_fixture(tmp_path)
    method = manifest["methods"][0]
    source_path, source_digest = next(iter(method["source_inputs"].items()))
    other = tmp_path / "other"
    other.mkdir()
    method.update({
        "id": "build-amd-outside", "method_type": "auxiliary", "operation": "install-assets",
        "argv": ["/bin/sh", "-c", shlex.join(["/bin/cp", source_path, str(other / "payload")])],
        "source_inputs": {source_path: source_digest}, "outputs": {},
    })
    method.pop("dependency_file")
    method.pop("link_inputs")
    manifest_path.write_bytes(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())
    with pytest.raises(ValueError, match="wrote outside its declared root"):
        run_production(manifest_path)


def test_production_root_directory_metadata_is_immutable(tmp_path):
    manifest, manifest_path = _compile_production_fixture(tmp_path)
    method = manifest["methods"][0]
    root = Path(method["root"])
    method.update({
        "id": "metadata-root", "method_type": "auxiliary", "operation": "metadata",
        "argv": ["/bin/chmod", "777", str(root)], "source_inputs": {}, "outputs": {},
    })
    method.pop("dependency_file")
    method.pop("link_inputs")
    manifest_path.write_bytes(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())
    with pytest.raises(ValueError, match="modified root-directory metadata"):
        run_production(manifest_path)


@pytest.mark.parametrize("kind", ["object", "archive"])
def test_response_file_and_linker_search_inputs_cannot_hide_objects(tmp_path, kind):
    manifest, manifest_path = _compile_production_fixture(tmp_path)
    method = manifest["methods"][0]
    repository = Path(manifest["repository_root"])
    hidden_source = repository / "hidden.s"
    hidden_source.write_text(".section .text\n.globl hidden_entry\nhidden_entry:\nret\n")
    hidden_object = tmp_path / "hidden.o"
    subprocess.run(["/usr/bin/cc", "-c", "-nostdlib", "-x", "assembler", str(hidden_source), "-o", str(hidden_object)], check=True, capture_output=True)
    hidden_input = hidden_object
    if kind == "archive":
        hidden_input = tmp_path / "libhidden.a"
        subprocess.run(["/usr/bin/ar", "rcs", str(hidden_input), str(hidden_object)], check=True, capture_output=True)
    arguments = [*method["argv"][1:], "-x", "none"]
    arguments.append(str(hidden_input) if kind == "object" else f"-L{hidden_input.parent}")
    if kind == "archive":
        arguments.append("-l:libhidden.a")
    response = tmp_path / "link.rsp"
    response.write_text(shlex.join(arguments) + "\n")
    method["argv"] = [method["argv"][0], f"@{response}"]
    manifest_path.write_bytes(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())
    with pytest.raises(ValueError, match="compiler link-input declaration mismatch"):
        run_production(manifest_path)


def test_response_file_with_sealed_object_is_accepted(tmp_path):
    manifest, manifest_path = _compile_production_fixture(tmp_path)
    method = manifest["methods"][0]
    repository = Path(manifest["repository_root"])
    extra_source = repository / "extra.s"
    extra_source.write_text(".section .text\n.globl extra_entry\nextra_entry:\nret\n")
    extra_object = tmp_path / "extra.o"
    subprocess.run(["/usr/bin/cc", "-c", "-nostdlib", "-x", "assembler", str(extra_source), "-o", str(extra_object)], check=True, capture_output=True)
    arguments = [*method["argv"][1:], "-x", "none", str(extra_object)]
    expected = tmp_path / "expected-with-extra.so"
    output = Path(method["root"]) / "libactual.so"
    expected_arguments = [str(expected) if value == str(output) else value for value in arguments]
    subprocess.run([method["argv"][0], *expected_arguments], check=True, capture_output=True)
    response = tmp_path / "sealed-link.rsp"
    response.write_text(shlex.join(arguments) + "\n")
    method["argv"] = [method["argv"][0], f"@{response}"]
    method["link_inputs"] = [str(extra_object)]
    method["source_inputs"].update({
        str(response): "sha256:" + hashlib.sha256(response.read_bytes()).hexdigest(),
        str(extra_object): "sha256:" + hashlib.sha256(extra_object.read_bytes()).hexdigest(),
    })
    method["outputs"]["libactual.so"] = "sha256:" + hashlib.sha256(expected.read_bytes()).hexdigest()
    manifest["sealed_source_roots"].append(str(tmp_path))
    manifest_path.write_bytes(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())
    result = run_production(manifest_path)
    production = json.loads(Path(result["path"]).read_text())
    assert set(production["methods"][0]["compiler_inputs"]) == set(method["source_inputs"])


def test_native_wheel_builder_preserves_traced_compiler_closure(tmp_path):
    manifest, manifest_path = _compile_production_fixture(tmp_path)
    repository = Path(manifest["repository_root"])
    builder = repository / "build" / "fixture_wheel_worker.py"
    builder.parent.mkdir()
    builder.write_bytes(Path(__file__).with_name("fixture_wheel_worker.py").read_bytes())
    _test_git(repository, "add", "build/fixture_wheel_worker.py")
    _test_git(repository, "commit", "-q", "-m", "tracked native wheel builder")
    manifest["evaluation_commit"] = _test_git(repository, "rev-parse", "HEAD")
    expected = tmp_path / "expected-wheel.whl"
    environment = {"PATH": "/usr/bin:/bin", "CC": "/usr/bin/cc", "STRIP": "/usr/bin/strip"}
    wheel_arguments = [
        "--name", "py", "--version", "1+amd", "--tag", "cp312-cp312-linux_x86_64",
        "--backend", "amd", "--native",
    ]
    subprocess.run(["/usr/bin/python3", str(builder), "--output", str(expected), *wheel_arguments], check=True, capture_output=True, env=environment)
    output = Path(manifest["methods"][0]["root"]) / "py-1+amd-cp312-cp312-linux_x86_64.whl"
    manifest["methods"] = [{
        "id": "build-amd-native-wheel", "kind": "build", "method_type": "auxiliary", "operation": "wheel-build",
        "depends_on": [], "root": manifest["methods"][0]["root"], "cwd": str(repository), "environment": environment,
        "argv": ["/usr/bin/python3", str(builder), "--output", str(output), *wheel_arguments],
        "outputs": {output.name: "sha256:" + hashlib.sha256(expected.read_bytes()).hexdigest()}, "links": {},
        "source_inputs": {str(builder): "sha256:" + hashlib.sha256(builder.read_bytes()).hexdigest()},
    }]
    manifest_path.write_bytes(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())
    result = run_production(manifest_path)
    production = json.loads(Path(result["path"]).read_text())
    record = production["methods"][0]
    assert record["activity_inputs"] == [str(builder)]
    assert any(item["path"].endswith(("/as", "-as")) for item in record["activity_executions"])
    assert any(item["path"].endswith(("/ld", "-ld", "/ld.bfd", "-ld.bfd")) for item in record["activity_executions"])

    shadow_assembler = tmp_path / "as"
    shadow_assembler.write_text("#!/bin/sh\nexec /usr/bin/as \"$@\"\n")
    shadow_assembler.chmod(0o755)
    output.unlink()
    manifest["methods"][0]["environment"]["PATH"] = f"{tmp_path}:/usr/bin:/bin"
    manifest_path.write_bytes(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())
    with pytest.raises(ValueError, match="unexpected descendant executable"):
        run_production(manifest_path)

    strip_wrapper = tmp_path / "strip-wrapper"
    strip_wrapper.write_text("#!/bin/sh\nexec /usr/bin/strip \"$@\"\n")
    strip_wrapper.chmod(0o755)
    output.unlink(missing_ok=True)
    manifest["methods"][0]["environment"]["PATH"] = "/usr/bin:/bin"
    manifest["methods"][0]["environment"]["STRIP"] = str(strip_wrapper)
    manifest_path.write_bytes(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())
    with pytest.raises(ValueError, match="unexpected descendant executable"):
        run_production(manifest_path)


@pytest.mark.parametrize("owner", ["libprobe.so", "py-1.0-py3-none-any.whl:lib/libprobe.so"])
def test_physical_dependency_provider_architecture_is_checked(owner):
    consumer = inspect_elf_bytes(_elf_fixture("amd", "libconsumer.so"), owner)
    provider = inspect_elf_bytes(_elf_fixture("amd", "libprovider.so"), "libprovider.so")
    provider["machine"] = 183
    with pytest.raises(ParityError, match="physical dependency architecture mismatch"):
        _check_dependency_architecture(consumer, provider, "amd", owner, "libprovider.so")
    consumer["machine"] = provider["machine"]
    with pytest.raises(ParityError, match="provider is not x86-64"):
        _check_dependency_architecture(consumer, provider, "amd", owner, "libprovider.so")


def test_cache_entry_precedes_default_paths():
    root, consumer, objects = loader_fixture()
    assert resolve_library("libfoo.so", consumer=consumer, inspection={}, objects=objects, cache_entries=[str(root / "cache")]) == "cache"


def test_cached_library_files_precede_default_paths(tmp_path):
    consumer = tmp_path / "consumer.so"
    cached = tmp_path / "cache" / "libfoo.so.1"
    default = tmp_path / "default" / "libfoo.so.1"
    for path in (consumer, cached, default):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
    provider = inspect_elf_bytes(_elf_fixture("amd", "libfoo.so.1"), "libfoo.so.1")
    objects = {"cached": (cached, provider), "default": (default, provider)}
    resolved = resolve_library(
        "libfoo.so.1",
        consumer=consumer,
        inspection={},
        objects=objects,
        cached_objects={"libfoo.so.1": [str(cached)]},
        default_library_paths=[str(default.parent)],
    )
    assert resolved == "cached"
    resolved = resolve_library(
        "libfoo.so.1",
        consumer=consumer,
        inspection={},
        objects=objects,
        cached_objects={"libfoo.so.1": [str(cached)]},
        default_library_paths=[str(tmp_path / "empty")],
    )
    assert resolved == "cached"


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


def _static_app_fixture(backend, device=None):
    key = (backend, "static-app", device)
    if key not in ELF_FIXTURES:
        temporary = tempfile.TemporaryDirectory(prefix=f"parity-app-{backend}-")
        REPOSITORY_TEMPS.append(temporary)
        root = Path(temporary.name)
        source = root / "app.s"
        output = root / "deepstream-app"
        device_probe = "" if device is None else (
            "mov $257, %rax\nmov $-100, %rdi\nlea device_path(%rip), %rsi\n"
            "xor %rdx, %rdx\nxor %r10, %r10\nsyscall\n"
            "test %rax, %rax\njs device_error\nmov %rax, %rdi\nmov $3, %rax\nsyscall\n"
        )
        device_error = "" if device is None else "device_error:\nmov $60, %rax\nmov $1, %rdi\nsyscall\n"
        device_data = "" if device is None else f'device_path: .asciz "{device}"\n'
        source.write_text(
            '.section .note.deepstream,"a",@note\n.balign 4\n'
            f'.long 11\n.long {len(backend)}\n.long 1\n'
            '.ascii "DEEPSTREAM\\0"\n.byte 0\n'
            f'.ascii "{backend}"\n.balign 4\n'
            '.section .text\n'
            f'.globl ds_gpu_backend_{backend}\n.type ds_gpu_backend_{backend},@function\n'
            f'ds_gpu_backend_{backend}:\nxor %eax, %eax\nret\n'
            '.globl _start\n_start:\n'
            f'{device_probe}'
            'mov $1, %rax\nmov $1, %rdi\nlea message(%rip), %rsi\nmov $message_end-message, %rdx\nsyscall\n'
            'mov $35, %rax\nlea duration(%rip), %rdi\nxor %rsi, %rsi\nsyscall\n'
            'mov $60, %rax\nxor %rdi, %rdi\nsyscall\n'
            f'{device_error}'
            f'message: .ascii "{assembly_stage_json()}"\nmessage_end:\n'
            'duration: .quad 0, 500000000\n'
            f'{device_data}'
        )
        subprocess.run(
            ["cc", "-static-pie", "-nostdlib", "-Wl,--build-id=none", "-Wl,--export-dynamic", "-x", "assembler", str(source), "-o", str(output)],
            check=True,
            capture_output=True,
        )
        subprocess.run(["strip", "--strip-all", str(output)], check=True, capture_output=True)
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
        metadata_by_path = {entry["path"]: entry for entry in package["package_metadata"]}
        for artifact in manifest["artifacts"]:
            path = root / artifact["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            native_content = _third_party_elf_fixture() if artifact["file_type"] == "wheel" and artifact.get("origin") == "third-party" and (bool(artifact.get("native_members")) or any(tag != "py3-none-any" for tag in artifact.get("wheel_tags", []))) else None
            content = _static_app_fixture(backend) if artifact["path"] == SOURCE4_APP_PATH else _elf_fixture(backend) if artifact["file_type"] == "elf" else source4_config(backend) if artifact["path"] == SOURCE4_CONFIG_PATH else metadata_by_path[artifact["path"]]["text"].encode() if artifact["file_type"] == "package-metadata" else _wheel_fixture(backend, native=bool(artifact.get("native_members")) or any(tag != "py3-none-any" for tag in artifact.get("wheel_tags", [])), requires=artifact.get("requires_dist", []), name=artifact["wheel_name"], version=artifact["wheel_version"], tag=artifact["wheel_tags"][0], native_content=native_content) if artifact["file_type"] == "wheel" else b"probe payload\n"
            path.write_bytes(content)
            if artifact["file_type"] == "elf":
                path.chmod(0o777)
            elif artifact["file_type"] in {"config", "package-metadata", "wheel"}:
                path.chmod(0o666)
            digest = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
            artifact["digest"] = digest
            if artifact["file_type"] == "elf":
                inspection = inspect_elf_bytes(path.read_bytes(), artifact["path"])
                artifact["rpath"] = inspection["rpath"]
                artifact["runpath"] = inspection["runpath"]
                artifact["elf_needed"] = inspection["needed"]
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


def _snapshot_release_asset(source_path, root, members):
    for path, content in members.items():
        destination = root / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
    inspection = snapshot_tree(root)
    declarations = []
    for entry in inspection["entries"]:
        item = {key: value for key, value in entry.items() if key in {"path", "type", "digest", "target"}}
        if entry["type"] == "directory":
            item["digest"] = _digest({"type": "directory", "path": entry["path"]})
        elif entry["type"] == "symlink":
            item["digest"] = "sha256:" + hashlib.sha256(entry["target"].encode()).hexdigest()
        content = (root / entry["path"]).read_bytes() if entry["type"] == "file" else None
        elf = inspect_elf_bytes(content, entry["path"]) if content is not None and content.startswith(b"\x7fELF") else None
        item["exports"] = elf["exported_symbols"] if elf else []
        item["dynamic"] = elf["needed"] if elf else []
        item["license"] = "Apache-2.0"
        item["reviewer"] = "test"
        declarations.append(item)
    return {
        "source_path": source_path,
        "path": str(root),
        "kind": "snapshot",
        "revision": "1" * 40,
        "digest": _digest(inspection["entries"]),
        "members": declarations,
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
        f"https://huggingface.co/org/model/tree/{'1' * 40}": _snapshot_release_asset(
            "deepstream_libraries/object_detection/model_inference.py",
            root / "model-snapshot",
            {"config.json": b'{"model_type":"fixture"}\n', "weights.bin": b"weights\n", "empty/.keep": b""},
        ),
    }
    for url, asset in data["acceptance_run"]["offline_assets"].items():
        asset["backend_scope"] = ["nvidia"] if url.endswith("/probe.deb") else ["amd", "nvidia"]
        asset["license"] = "NVIDIA-Proprietary" if url.endswith("/probe.deb") else "Apache-2.0"
        asset["reviewer"] = "test"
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
        context.chmod(0o755)
        definition = image_definition(package)
        (context / "Dockerfile").write_bytes(definition)
        for item in package["payload_entries"]:
            source = Path(manifest_owner["root"]) / item["path"]
            destination = context / item["path"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            for parent in destination.parents:
                parent.chmod(0o755)
                if parent == context:
                    break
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
    data["acceptance_run"]["source_repository"] = root.as_uri()
    _test_git(root, "init", "-q")
    (root / "LICENSE").write_text("Apache-2.0\n")
    _test_git(root, "config", "user.name", "Parity Test")
    _test_git(root, "config", "user.email", "parity@example.invalid")
    _test_git(root, "remote", "add", "origin", root.as_uri())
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
        "from huggingface_hub import snapshot_download\n"
        f"snapshot_download(repo_id='org/model', revision='{'1' * 40}')\n"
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
            "gitlink_mirrors": {},
            "lfs_objects": {},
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
        data["acceptance_run"].get("resolved_revisions", {}),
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
    data["baseline_catalog"]["source_tree_digest"] = _source_tree_digest(_repository_entries(root, commit), data["acceptance_run"]["gitlink_roots"])
    for record in data["build_records"]:
        record["source_digest"] = data["baseline_catalog"]["source_tree_digest"]
    _refresh_source_mirrors(data, root, commit)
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
    if changed and any(record.get("build_execution") for record in data["container_records"]):
        _materialize_container_manifests(data)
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
                _set_test_id(run["test_results"][0], "source4-nvidia-sanity")
                run["result_digests"] = {"source4-nvidia-sanity": DIGEST}
            run["artifact_digests"][SOURCE4_CONFIG_PATH] = DIGEST
            run["artifact_digests"][SOURCE4_APP_PATH] = DIGEST
            runs.append(run)
    node["validation_runs"] = runs
    refresh_acceptance(data)
    _new_repository(data)


def test_valid_full_parity_validator_fixture():
    data = ledger()
    make_full_acceptance(data)
    validate_ledger(data, full_parity=True)


def _driver_image_evidence_fixture(root):
    context = root / "context"
    context.mkdir()
    (context / "tool").write_text("fixture\n")
    (context / "Dockerfile").write_text("FROM scratch\nCOPY tool /tool\n")
    return build_image_classic(
        context_path=context, definition_path=context / "Dockerfile",
        output_archive=root / "image.tar", output_layout=root / "layout", evidence_root=root,
        execution_id="driver-image-check", acceptance_run_id="acceptance", parent_execution_id="driver",
        environment={"PATH": "/usr/bin:/bin"}, image_reference="parity-driver-image-check:latest",
        image_id="driver-image-check", platform="linux/amd64", source_commit=COMMIT, source_tree_digest=DIGEST,
    )


def _rewrite_driver_image_build_record(build):
    record = copy.deepcopy(build)
    record.pop("record_digest", None)
    record["record_digest"] = _digest(record)
    Path(build["record_path"]).write_bytes(json.dumps(record, sort_keys=True, separators=(",", ":")).encode())
    build["record_digest"] = record["record_digest"]


def _rewrite_driver_image_option(build, option, value):
    execution = build["execution"]
    for kind in ("invocation", "terminal"):
        path = Path(execution[f"{kind}_path"])
        document = json.loads(path.read_text())
        index = next(index for index, argument in enumerate(document["argv"]) if argument == option or argument.startswith(option + "="))
        document["argv"][index] = f"{option}={value}"
        document["command"] = shlex.join(document["argv"])
        document["record_digest"] = _digest({key: value for key, value in document.items() if key != "record_digest"})
        path.write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
        execution[f"{kind}_digest"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    _rewrite_driver_image_build_record(build)


def _insert_container_build_arguments(build, additions):
    execution = build["execution"]
    for kind in ("invocation", "terminal"):
        path = Path(execution[f"{kind}_path"])
        document = json.loads(path.read_text())
        document["argv"][-1:-1] = additions
        document["command"] = shlex.join(document["argv"])
        document["record_digest"] = _digest({key: value for key, value in document.items() if key != "record_digest"})
        path.write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
        execution[f"{kind}_digest"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    _rewrite_driver_image_build_record(build)


@pytest.mark.parametrize("arguments", [
    ["--secret", "id=review,src=/tmp/unrecorded-secret"],
    ["--ssh", "default"],
    ["--cache-from", "type=local,src=/tmp/unrecorded-cache"],
    ["--cache-to", "type=local,dest=/tmp/unrecorded-cache-output"],
    ["--build-context", "review=/tmp/unrecorded-context"],
    ["--unmodeled-review-option"],
])
def test_driver_image_rejects_unmodeled_build_inputs(tmp_path, arguments):
    build = _driver_image_evidence_fixture(tmp_path)
    _check_driver_image_evidence(build)
    _insert_container_build_arguments(build, arguments)
    with pytest.raises(ParityError, match="unexpected or misordered arguments"):
        _check_driver_image_evidence(build)


@pytest.mark.parametrize("option,value,message", [
    ("--network", "host", "container build network is not offline"),
    ("--pull", "true", "container build pull is not disabled"),
])
def test_driver_image_rejects_non_offline_build_commands(tmp_path, option, value, message):
    build = _driver_image_evidence_fixture(tmp_path)
    _rewrite_driver_image_option(build, option, value)
    with pytest.raises(ParityError, match=message):
        _check_driver_image_evidence(build)


def test_driver_image_rejects_stale_detached_record(tmp_path):
    build = _driver_image_evidence_fixture(tmp_path)
    path = Path(build["record_path"])
    document = json.loads(path.read_text())
    document["image_reference"] = "stale-driver-image"
    document["record_digest"] = _digest({key: value for key, value in document.items() if key != "record_digest"})
    path.write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
    with pytest.raises(ParityError, match="driver-image build content mismatch"):
        _check_driver_image_evidence(build)


def test_driver_image_requires_external_base_proof(tmp_path):
    build = _driver_image_evidence_fixture(tmp_path)
    definition = Path(build["definition_path"])
    definition.write_text("FROM example.invalid/unproven:latest\n")
    build["definition_digest"] = "sha256:" + hashlib.sha256(definition.read_bytes()).hexdigest()
    build["context_digest"], build["context_entries"] = _tree_identity(Path(build["context_path"]))
    _rewrite_driver_image_build_record(build)
    with pytest.raises(ParityError, match="container local base proof coverage mismatch"):
        _check_driver_image_evidence(build)


def test_driver_image_output_manifest_is_checked(tmp_path):
    build = _driver_image_evidence_fixture(tmp_path)
    build["image_manifest_digest"] = DIGEST
    _rewrite_driver_image_build_record(build)
    with pytest.raises(ParityError, match="driver-image output identity mismatch"):
        _check_driver_image_evidence(build)


def test_driver_image_uses_acceptance_driver_parent(tmp_path):
    build = _driver_image_evidence_fixture(tmp_path)
    _check_driver_image_evidence(build, "driver")
    with pytest.raises(ParityError, match="invalid execution evidence"):
        _check_driver_image_evidence(build, "other-driver")


def test_public_full_parity_rejects_fixture_evidence():
    data = ledger()
    with pytest.raises(ParityError, match="full parity requires production evidence"):
        _validate_ledger(data, full_parity=True)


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


def test_production_symlink_maps_and_creation_transitions_are_exact():
    record = {
        "id": "link-method",
        "links": {"new-link": "new-target"},
        "before_entries": [{"path": "old-link", "type": "symlink", "target": "old-target"}],
        "after_entries": [
            {"path": "old-link", "type": "symlink", "target": "old-target"},
            {"path": "new-link", "type": "symlink", "target": "new-target"},
        ],
    }
    _check_production_symlink_transition(record, record["before_entries"])
    tampered = copy.deepcopy(record)
    tampered["after_entries"][1]["target"] = "substituted-target"
    with pytest.raises(ParityError, match="after symlink snapshot mismatch"):
        _check_production_symlink_transition(tampered, tampered["before_entries"])
    duplicated = copy.deepcopy(record)
    duplicated["after_entries"].append(duplicated["after_entries"][1])
    with pytest.raises(ParityError, match="duplicate symlink entries"):
        _check_production_symlink_transition(duplicated, duplicated["before_entries"])
    preexisting = copy.deepcopy(record)
    preexisting["before_entries"].append({"path": "new-link", "type": "symlink", "target": "new-target"})
    with pytest.raises(ParityError, match="did not create its declared symlinks"):
        _check_production_symlink_transition(preexisting, preexisting["before_entries"])


def test_production_producer_rejects_unchanged_preexisting_symlink(tmp_path):
    repository = tmp_path / "repository"
    evidence = tmp_path / "evidence"
    output = tmp_path / "output"
    for path in (repository, evidence, output):
        path.mkdir()
    source = repository / "worker.sh"
    source.write_text("#!/bin/sh\nexit 0\n")
    (output / "target").write_text("payload")
    (output / "current").symlink_to("target")
    manifest_path = tmp_path / "production.json"
    manifest = {
        "schema": "deepstream-rocm-acceptance-production-v1",
        "evaluation_commit": COMMIT,
        "source_tree_digest": DIGEST,
        "acceptance_run_id": "acceptance",
        "parent_execution_id": "driver",
        "repository_root": str(repository),
        "evidence_root": str(evidence),
        "production_path": str(evidence / "production-output.json"),
        "methods": [{
            "id": "link-method", "kind": "build", "method_type": "auxiliary", "operation": "link-assets", "depends_on": [], "root": str(output),
            "cwd": str(repository), "environment": {"PATH": "/usr/bin:/bin"},
            "argv": ["/bin/sh", "-c", "/usr/bin/true"], "outputs": {}, "links": {"current": "target"},
            "source_inputs": {},
        }],
    }
    manifest_path.write_bytes(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())
    with pytest.raises(ValueError, match="did not produce symlink current"):
        run_production(manifest_path)
    (output / "current").unlink()
    manifest["methods"][0]["argv"] = ["/bin/sh", "-c", f"/bin/ln -s target {output / 'current'}"]
    manifest_path.write_bytes(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())
    result = run_production(manifest_path)
    production = json.loads(Path(result["path"]).read_text())
    method = production["methods"][0]
    assert method["links"] == {"current": "target"}
    assert not [entry for entry in method["before_entries"] if entry["path"] == "current"]
    assert [entry for entry in method["after_entries"] if entry["path"] == "current" and entry["target"] == "target"]


def test_production_validator_preserves_complete_entries_and_directories():
    digest = "sha256:" + hashlib.sha256(b"payload").hexdigest()
    before = [
        {"path": "artifact", "type": "file", "digest": digest, "mode": 0o755, "uid": 1000, "gid": 1000},
        {"path": "empty", "type": "directory", "mode": 0o755, "uid": 1000, "gid": 1000},
    ]
    record = {"id": "metadata-check", "outputs": {}, "links": {}, "before_entries": before, "after_entries": copy.deepcopy(before)}
    _check_production_entry_transition(record)
    chmod = copy.deepcopy(record)
    chmod["after_entries"][0]["mode"] = 0o777
    with pytest.raises(ParityError, match="modified an earlier entry.*artifact"):
        _check_production_entry_transition(chmod)
    removed = copy.deepcopy(record)
    removed["after_entries"].pop(1)
    with pytest.raises(ParityError, match="modified an earlier entry.*empty"):
        _check_production_entry_transition(removed)
    current = {
        "id": "current-output",
        "outputs": {"bin/artifact": digest}, "links": {},
        "before_entries": [],
        "after_entries": [
            {"path": "bin", "type": "directory", "mode": 0o755, "uid": 1000, "gid": 1000},
            {"path": "bin/artifact", "type": "file", "digest": digest, "mode": 0o777, "uid": 0, "gid": 0},
        ],
    }
    _check_production_entry_transition(current)


def test_production_producer_rejects_chmod_and_empty_directory_removal(tmp_path):
    repository = tmp_path / "repository"
    repository.mkdir()
    source = repository / "worker.sh"
    source.write_text("#!/bin/sh\nexit 0\n")
    source_digest = "sha256:" + hashlib.sha256(source.read_bytes()).hexdigest()
    for name, argv in (
        ("chmod", ["/bin/chmod", "777", "artifact"]),
        ("rmdir", ["/bin/rmdir", "empty"]),
    ):
        root = tmp_path / name / "root"
        evidence = tmp_path / name / "evidence"
        root.mkdir(parents=True)
        evidence.mkdir()
        if name == "chmod":
            artifact = root / "artifact"
            artifact.write_text("payload")
            artifact.chmod(0o755)
            argv = [*argv[:-1], str(artifact)]
        else:
            (root / "empty").mkdir()
            argv = [*argv[:-1], str(root / "empty")]
        manifest_path = tmp_path / name / "production.json"
        manifest = {
            "schema": "deepstream-rocm-acceptance-production-v1",
            "evaluation_commit": COMMIT, "source_tree_digest": DIGEST,
            "acceptance_run_id": "acceptance", "parent_execution_id": "driver",
            "repository_root": str(repository), "evidence_root": str(evidence),
            "production_path": str(evidence / "production-output.json"),
            "sealed_source_roots": [str(root)],
            "methods": [{
                "id": f"metadata-{name}", "kind": "build", "method_type": "auxiliary", "operation": "metadata", "depends_on": [], "root": str(root),
                "cwd": str(repository), "environment": {"PATH": "/usr/bin:/bin"},
                "argv": argv, "outputs": {}, "links": {},
                "source_inputs": {str(artifact): "sha256:" + hashlib.sha256(artifact.read_bytes()).hexdigest()} if name == "chmod" else {},
            }],
        }
        manifest_path.write_bytes(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())
        with pytest.raises(ValueError, match="modified an earlier output"):
            run_production(manifest_path)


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
        for field in ("started_wall_ns", "started_monotonic_ns", "ended_wall_ns", "ended_monotonic_ns", "process_exit_monotonic_ns"):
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
        _set_test_id(run["test_results"][0], "amd-negative" if run["backend"] == "amd" else "nv-positive")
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


def test_placeholder_source_offer_is_rejected():
    data = ledger()
    mark_passing(data)
    entry = next(item for item in data["package_records"][0]["package_metadata"] if item["metadata_kind"] == "source-offer")
    entry["text"] = "Corresponding sources: https://example.invalid/placeholder\n"
    with pytest.raises(ParityError, match="package source-offer content mismatch"):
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
        _set_test_id(run["test_results"][0], "dependent-test")
        run["result_digests"] = {"dependent-test": DIGEST}
    add_component_catalog(data, dependent)
    data["components"] = [group, dependent]
    refresh_acceptance(data)
    validate_ledger(data)


def _wheel_fixture(backend, native=False, requires=(), name="py", version=None, tag=None, native_content=None, multi_import=False, native_package_content=None, native_package_suffix=".so"):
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
    if native_package_content is not None:
        native = True
    if multi_import:
        members.pop(f"{distribution}/__init__.py")
        members.update({
            "actual_package/__init__.py": b"",
            "single_module.py": b"",
            "namespace_package/module.py": b"",
            f"{distribution}.data/purelib/data_namespace/module.py": b"",
            f"{distribution}.data/platlib/data_package/__init__.py": b"",
            f"{dist_info}/top_level.txt": b"actual_package\nsingle_module\nnamespace_package\ndata_namespace\ndata_package\n",
        })
    if native_package_content is not None:
        members.pop("actual_package/__init__.py", None)
        members[f"actual_package/__init__{native_package_suffix}"] = native_package_content
    if native:
        members[f"lib/{inspect_elf_bytes(native_content)['soname'] if native_content is not None else 'libprobe.so'}"] = native_content if native_content is not None else _elf_fixture(backend)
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
        if multi_import:
            archive.writestr("actual_package/", b"")
    return buffer.getvalue()


def set_third_party_provenance(data, artifact_path, backend="amd"):
    acceptance = data["acceptance_run"]
    lock_key = next(iter(acceptance["dependency_locks"]))
    lock = acceptance["dependency_locks"][lock_key]
    manifest = next(item for item in data["install_manifests"] if item["backend"] == backend)
    artifact = next(item for item in manifest["artifacts"] if item["path"] == artifact_path)
    package = next(item for item in data["package_records"] if item["backend"] == backend)
    packaged = next(item for item in package["artifacts"] if item["path"] == artifact_path)
    callsite = f"wheelhouse:{backend}:{artifact_path}"
    uri = f"https://example.invalid/{artifact_path}"
    packaged.update(
        source_repository=lock["repository"],
        source_revision=lock["revision"],
        source_lock=lock_key,
        source_callsite=callsite,
    )
    evidence = next((item for item in acceptance.setdefault("wheelhouse", {}).values() if item["backend"] == backend and item["artifact_path"] == artifact_path), None)
    if evidence is None:
        evidence = {
            "backend": backend,
            "artifact_path": artifact_path,
            "path": str(Path(manifest["root"]) / artifact_path),
            "digest": artifact["digest"],
            "uri": uri,
            "license": "MIT",
            "reviewer": "test",
        }
        acceptance["wheelhouse"][artifact["wheel_name"]] = evidence
    evidence.update(source_lock=lock_key, source_callsite=callsite)
    acceptance.setdefault("resolved_urls", {})[callsite] = evidence["uri"]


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
    set_third_party_provenance(data, artifact_path, backend)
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
                        "path": "lib/libprobe.so", "digest": native_digest,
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
                    owner = f"{new_path}:lib/libprobe.so"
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
    if new_path.endswith(".whl"):
        artifact = next(item for item in manifest["artifacts"] if item["path"] == new_path)
        for record in data["build_records"]:
            if record["backend"] != backend:
                continue
            dynamic = [dependency for dependency in record["elf_dependencies"] if dependency["relationship"] == "dynamic" and dependency["resolved_path"] == "libprobe.so"]
            if not dynamic:
                continue
            if native_wheel:
                resolved = f"{new_path}:lib/libprobe.so"
                digest = artifact["native_members"][0]["digest"]
                record["dependency_objects"].pop("libprobe.so", None)
                module_root = _evidence_root(data) / "runtime-python" / hashlib.sha256(new_path.encode()).hexdigest()[:16]
                record.setdefault("wheel_extraction_roots", {})[new_path] = str(module_root)
            else:
                resolved = "libprobe.so"
                external = _evidence_root(data) / f"external-{backend}-libprobe.so"
                external.write_bytes(old_file.read_bytes() if old_file.is_file() else _elf_fixture(backend))
                digest = "sha256:" + hashlib.sha256(external.read_bytes()).hexdigest()
                record["dependency_objects"]["libprobe.so"] = {"path": str(external), "digest": digest}
            for dependency in dynamic:
                dependency["resolved_path"] = resolved
                if native_wheel:
                    dependency["artifact_path"] = resolved
            for replacement in record["dependency_replacements"]:
                if replacement["from"] != "libprobe.so":
                    continue
                replacement.update(to=resolved, destination=resolved, digest=digest)
                replacement["external_evidence"].update(digest=digest, location=resolved)
            if native_wheel:
                owner = f"{new_path}:lib/libprobe.so"
                record["dependency_free_artifacts"] = [path for path in record["dependency_free_artifacts"] if path != owner]
                record["dependency_free_evidence"].pop(owner, None)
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
        _set_test_id(run["test_results"][0], f"{name}-test")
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
    artifact["native_members"][0]["path"] = "lib/libext.so"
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
    set_third_party_provenance(data, wheel_path, backend)
    for dependency in build["elf_dependencies"]:
        if dependency["relationship"] == "dynamic" and dependency["needed"] == "libprobe.so":
            dependency["needed"] = "libext.so"
            dependency["resolved_path"] = f"{wheel_path}:lib/libext.so"
            dependency["artifact_path"] = dependency["resolved_path"]
    for replacement in build["dependency_replacements"]:
        if replacement["from"] == "libprobe.so":
            replacement.update(
                to="libext.so",
                destination=f"{wheel_path}:lib/libext.so",
                digest=artifact["native_members"][0]["digest"],
            )
            replacement["from"] = "libext.so"
            replacement["external_evidence"].update(
                digest=artifact["native_members"][0]["digest"],
                location=f"{wheel_path}:lib/libext.so",
            )
    repository = Path(data["acceptance_run"]["repository_root"])
    dynamic_source = repository / "src/dynamic.c"
    dynamic_source.write_text(dynamic_source.read_text().replace("libprobe.so", "libext.so"))
    _test_git(repository, "add", "src/dynamic.c")
    _test_git(repository, "commit", "-q", "-m", "third-party dynamic identity")
    nested_repository = Path(data["acceptance_run"]["gitlink_roots"]["vendor/probe"])
    nested_dynamic_source = nested_repository / "src/dynamic.c"
    nested_dynamic_source.write_text(nested_dynamic_source.read_text().replace("libprobe.so", "libext.so"))
    _test_git(nested_repository, "add", "src/dynamic.c")
    _test_git(nested_repository, "commit", "-q", "-m", "nested third-party dynamic identity")
    nested_revision = _test_git(nested_repository, "rev-parse", "HEAD")
    _test_git(repository, "update-index", "--add", "--cacheinfo", f"160000,{nested_revision},vendor/probe")
    _test_git(repository, "commit", "-q", "-m", "nested third-party dynamic identity")
    for checkout in (repository, nested_repository):
        inline_loader = checkout / "includes/inline_loader.h"
        inline_loader.write_text(inline_loader.read_text().replace("libprobe.so", "libext.so"))
        _test_git(checkout, "add", "includes/inline_loader.h")
        _test_git(checkout, "commit", "-q", "-m", "third-party inline loader identity")
    nested_revision = _test_git(nested_repository, "rev-parse", "HEAD")
    _test_git(repository, "update-index", "--add", "--cacheinfo", f"160000,{nested_revision},vendor/probe")
    _test_git(repository, "commit", "-q", "-m", "third-party inline loader identity")
    for key, value in list(data["acceptance_run"]["runtime_inventory_resolutions"].items()):
        if value == ["libprobe.so"]:
            data["acceptance_run"]["runtime_inventory_resolutions"][key] = ["libext.so"]
    inventory_records = _source_inventory(
        repository,
        _test_git(repository, "rev-parse", "HEAD"),
        data["acceptance_run"]["gitlink_roots"],
        data["baseline_catalog"]["owner_rules"],
        data["acceptance_run"].get("offline_assets", {}),
        data["acceptance_run"]["inventory_frontend"],
        data["acceptance_run"].get("dependency_locks", {}),
        data["acceptance_run"].get("resolved_urls", {}),
        data["acceptance_run"]["runtime_inventory_resolutions"],
        data["acceptance_run"].get("resolved_revisions", {}),
        data["acceptance_run"].get("source_gitlink_mirrors", {}),
    )
    dynamic_records = [record for record in inventory_records if record["category"] == "dynamic"]
    old_dynamic_ids = {record["id"] for record in data["baseline_catalog"]["records"] if record["category"] == "dynamic"}
    data["baseline_catalog"]["records"] = inventory_records
    for behavior in (data["components"][0]["behaviors"][0], data["baseline_catalog"]["behaviors"][0]):
        behavior["inventory_ids"] = sorted(
            {inventory_id for inventory_id in behavior["inventory_ids"] if inventory_id not in old_dynamic_ids}
            | {record["id"] for record in dynamic_records if record["component_id"] == "probe" and record["behavior_id"] == "probe/artifact"}
        )
    data["baseline_items"] = sorted(
        [item for item in data["baseline_items"] if item["inventory_id"] not in old_dynamic_ids]
        + [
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
            for record in dynamic_records
        ],
        key=lambda item: item["id"],
    )
    inventory_by_id = {record["id"]: record for record in inventory_records}
    for item in data["baseline_items"]:
        record = inventory_by_id.get(item["inventory_id"])
        if record is not None:
            for key in ("origin", "digest", "component_id", "behavior_id"):
                item[key] = record[key]
    nvidia_build = next(record for record in data["build_records"] if record["backend"] == "nvidia")
    third_party_object = _evidence_root(data) / "libext.so"
    third_party_object.write_bytes(native_content)
    third_party_digest = "sha256:" + hashlib.sha256(native_content).hexdigest()
    for dependency in nvidia_build["elf_dependencies"]:
        if dependency["relationship"] == "dynamic" and dependency["needed"] == "libprobe.so":
            dependency["needed"] = "libext.so"
            dependency["resolved_path"] = "libext.so"
    nvidia_build["dependency_objects"]["libext.so"] = {"path": str(third_party_object), "digest": third_party_digest}
    nvidia_build["external_mount_objects"]["libext.so"] = {"path": str(third_party_object), "digest": third_party_digest}
    nvidia_build["ld_library_path"] = [str(third_party_object.parent)]
    for replacement in nvidia_build["dependency_replacements"]:
        if replacement["from"] == "libprobe.so":
            replacement.update(to="libext.so", destination="libext.so", digest=third_party_digest)
            replacement["from"] = "libext.so"
            replacement["external_evidence"].update(digest=third_party_digest, location="libext.so")
    refresh_catalog(data)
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
    package["outputs"][0]["directories"].remove("share/empty")
    with pytest.raises(ParityError, match="package group directory mismatch"):
        _check_package_outputs(package)
    package["outputs"][0]["directories"].append("share/empty")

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


def test_split_package_siblings_are_excluded_from_external_dependencies():
    record = copy.deepcopy(ledger()["package_records"][0])
    runtime = next(output for output in record["outputs"] if output["package_id"] == "amd-split-runtime")
    docs = next(output for output in record["outputs"] if output["package_id"] == "amd-split-docs")
    runtime_relation = f"{runtime['package_name']} (= {runtime['package_version']})"
    docs_relation = f"{docs['package_name']} (= {docs['package_version']})"
    docs["debian_dependencies"].append(runtime_relation)
    record["debian_dependencies"].append(runtime_relation)
    _check_package_outputs(record)
    runtime["debian_dependencies"].append(docs_relation)
    record["debian_dependencies"].append(docs_relation)
    with pytest.raises(ParityError, match="split dependency cycle"):
        _check_package_outputs(record)


def test_dependency_free_wheel_host_tags_are_always_checked(tmp_path):
    tag = "cp312-cp312-linux_aarch64"
    artifact_path = f"py-1+amd-{tag}.whl"
    content = _wheel_fixture("amd", name="py", version="1+amd", tag=tag)
    (tmp_path / artifact_path).write_bytes(content)
    digest = "sha256:" + hashlib.sha256(content).hexdigest()
    manifest = {"backend": "amd", "root": str(tmp_path)}
    artifact = {
        "path": artifact_path, "digest": digest, "component_id": "probe", "file_type": "wheel",
        "wheel_name": "py", "wheel_version": "1+amd", "wheel_tags": [tag],
        "requires_dist": [], "native_members": [],
    }
    with pytest.raises(ParityError, match="wheel platform incompatibility"):
        _check_binary_artifact(manifest, artifact)
    with pytest.raises(ParityError, match="wheel platform incompatibility"):
        _check_wheel_host_compatibility(tmp_path / artifact_path)
    data = {"acceptance_run": {"wheelhouse": {}}}
    with pytest.raises(ParityError, match="wheel platform incompatibility"):
        _check_wheelhouse(data, {"amd": manifest}, {("amd", artifact_path): artifact})


def test_backend_specific_wheel_filenames_pass_full_parity():
    data = ledger()
    make_full_acceptance(data)
    for backend in ("amd", "nvidia"):
        version = f"1+{backend}"
        tag = "py3-none-any"
        wheel_path = f"py-{version}-{tag}.whl"
        manifest = next(item for item in data["install_manifests"] if item["backend"] == backend)
        content = _wheel_fixture(backend, name="py", version=version, tag=tag)
        (Path(manifest["root"]) / wheel_path).write_bytes(content)
        digest = "sha256:" + hashlib.sha256(content).hexdigest()
        data["components"][0]["installed_artifacts"][backend].append(wheel_path)
        manifest["artifacts"].append({
            "path": wheel_path, "digest": digest, "component_id": "probe", "file_type": "wheel",
            "wheel_name": "py", "wheel_version": version, "wheel_tags": [tag],
            "requires_dist": [], "native_members": [],
        })
        build = next(item for item in data["build_records"] if item["backend"] == backend)
        build["artifact_digests"][wheel_path] = digest
        package = next(item for item in data["package_records"] if item["backend"] == backend)
        package["artifacts"].append({"path": wheel_path, "digest": digest, "component_id": "probe"})
        package["payload_entries"].append({"path": wheel_path, "digest": digest})
    refresh_catalog(data)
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


def test_amd_elf_closure_rejects_nvtx():
    data = ledger()
    mark_passing(data)
    data["build_records"][0]["elf_dependencies"] = [
        {"artifact_path": "libprobe.so", "needed": "libnvToolsExt.so", "resolved_path": "usr/local/cuda/lib64/libnvToolsExt.so", "relationship": "direct"}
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


def test_stress_requires_digest_bound_overlap_and_rejects_serialized_workers():
    data = ledger()
    set_stress_required(data)
    mark_passing(data, "stress")
    validate_ledger(data)
    runs = [run for run in data["components"][0]["validation_runs"] if run["kind"] == "stress"]
    raw = data["stress_evidence"][runs[0]["stress"]["raw_digest"]]
    session = data["stress_sessions"][raw["session_id"]]
    orchestration = STRESS_ORCHESTRATIONS[id(data)]
    assert orchestration["released"] is not None and set(orchestration["ready"]) == {run["run_id"] for run in runs}
    assert all(ready <= orchestration["released"] for ready in orchestration["ready"].values())
    starts = [worker["started_wall_ns"] for worker in session["workers"]]
    ends = [worker["ended_wall_ns"] for worker in session["workers"]]
    assert max(starts) < min(ends)
    matching_platforms = {
        platform["id"]: {**platform, "host": session["clock_domain"]["host"], "host_id": session["clock_domain"]["host_id"]}
        for platform in data["evaluation_platforms"]
    }
    _check_stress_concurrency(
        data["components"][0], data["components"][0]["behaviors"][0], data["stress_evidence"], data["stress_sessions"],
        session["clock_domain"], matching_platforms,
    )
    with pytest.raises(ParityError, match="stress worker clock domain mismatch"):
        _check_stress_concurrency(
            data["components"][0], data["components"][0]["behaviors"][0], data["stress_evidence"], data["stress_sessions"],
            session["clock_domain"], {platform["id"]: platform for platform in data["evaluation_platforms"]},
        )

    forged_raw = copy.deepcopy(raw)
    forged_raw["time_namespace"] = "time:[forged]"
    forged_digest = _digest(forged_raw)
    forged_component = copy.deepcopy(data["components"][0])
    forged_run = next(run for run in forged_component["validation_runs"] if run["run_id"] == runs[0]["run_id"])
    forged_run["stress"]["raw_digest"] = forged_digest
    forged_session = copy.deepcopy(session)
    forged_worker = next(worker for worker in forged_session["workers"] if worker["run_id"] == runs[0]["run_id"])
    forged_worker["raw_digest"] = forged_digest
    forged_worker["time_namespace"] = forged_raw["time_namespace"]
    forged_session["evidence_path"] = str(Path(session["evidence_path"]).with_name("forged-time-namespace.json"))
    forged_session["record_digest"] = _digest({key: value for key, value in forged_session.items() if key != "record_digest"})
    Path(forged_session["evidence_path"]).write_bytes(json.dumps(forged_session, sort_keys=True, separators=(",", ":")).encode())
    with pytest.raises(ParityError, match="stress worker time namespace evidence mismatch"):
        _check_stress_concurrency(
            forged_component, forged_component["behaviors"][0], {**data["stress_evidence"], forged_digest: forged_raw},
            {**data["stress_sessions"], raw["session_id"]: forged_session}, session["clock_domain"], matching_platforms,
        )

    original = copy.deepcopy(session)
    different_time = copy.deepcopy(original)
    different_time["workers"][0]["time_namespace"] = "time:[1]"
    different_time["record_digest"] = _digest({key: value for key, value in different_time.items() if key != "record_digest"})
    data["stress_sessions"][raw["session_id"]] = different_time
    Path(different_time["evidence_path"]).write_bytes(json.dumps(different_time, sort_keys=True, separators=(",", ":")).encode())
    with pytest.raises(ParityError, match="stress worker time namespace evidence mismatch"):
        validate_ledger(data)
    session = data["stress_sessions"][raw["session_id"]] = copy.deepcopy(original)
    Path(session["evidence_path"]).write_bytes(json.dumps(session, sort_keys=True, separators=(",", ":")).encode())
    session["workers"][0]["raw_digest"] = DIGEST
    session["record_digest"] = _digest({key: value for key, value in session.items() if key != "record_digest"})
    Path(session["evidence_path"]).write_bytes(json.dumps(session, sort_keys=True, separators=(",", ":")).encode())
    with pytest.raises(ParityError, match="stress orchestration raw binding mismatch"):
        validate_ledger(data)

    session = data["stress_sessions"][raw["session_id"]] = original
    Path(session["evidence_path"]).write_bytes(json.dumps(session, sort_keys=True, separators=(",", ":")).encode())
    assert len(_stress_session_execution_records(original)) == 7
    forged = copy.deepcopy(original)
    forged_start = min(worker["coordinator_started_wall_ns"] for worker in forged["workers"])
    forged_end = max(worker["coordinator_ended_wall_ns"] for worker in forged["workers"])
    for worker in forged["workers"]:
        worker["coordinator_started_wall_ns"] = forged_start
        worker["coordinator_ended_wall_ns"] = forged_end
    forged["record_digest"] = _digest({key: value for key, value in forged.items() if key != "record_digest"})
    data["stress_sessions"][raw["session_id"]] = forged
    Path(forged["evidence_path"]).write_bytes(json.dumps(forged, sort_keys=True, separators=(",", ":")).encode())
    with pytest.raises(ParityError, match="stress coordinator observation timestamp mismatch"):
        validate_ledger(data)
    data["stress_sessions"][raw["session_id"]] = original
    Path(original["evidence_path"]).write_bytes(json.dumps(original, sort_keys=True, separators=(",", ":")).encode())
    STRESS_ORCHESTRATIONS.pop(id(data), None)
    for run in runs:
        _shared_stress_execution(data, run)
    _refresh_stress_sessions(data)
    raw = data["stress_evidence"][runs[0]["stress"]["raw_digest"]]
    session = data["stress_sessions"][raw["session_id"]]
    session["barrier"]["release_execution"] = original["barrier"]["release_execution"]
    session["barrier"]["released_wall_ns"] = original["barrier"]["released_wall_ns"]
    for worker, authenticated in zip(session["workers"], original["workers"]):
        worker["coordinator_ready_wall_ns"] = authenticated["coordinator_ready_wall_ns"]
        worker["coordinator_ready_execution"] = authenticated["coordinator_ready_execution"]
    session["record_digest"] = _digest({key: value for key, value in session.items() if key != "record_digest"})
    Path(session["evidence_path"]).write_bytes(json.dumps(session, sort_keys=True, separators=(",", ":")).encode())
    starts = [worker["started_wall_ns"] for worker in session["workers"]]
    ends = [worker["ended_wall_ns"] for worker in session["workers"]]
    assert max(starts) >= min(ends)
    with pytest.raises(ParityError, match="stress workers did not overlap"):
        validate_ledger(data)

    before_delay = copy.deepcopy(session)
    amd_worker = next(worker for worker in session["workers"] if worker["backend"] == "amd")
    nvidia_worker = next(worker for worker in session["workers"] if worker["backend"] == "nvidia")
    amd_run = next(run for run in runs if run["backend"] == "amd")
    nvidia_run = next(run for run in runs if run["backend"] == "nvidia")
    raw_amd = data["stress_evidence"][amd_run["stress"]["raw_digest"]]
    raw_nvidia = data["stress_evidence"][nvidia_run["stress"]["raw_digest"]]
    assert raw_amd["ended_monotonic_ns"] <= raw_nvidia["started_monotonic_ns"]
    delayed_end = nvidia_worker["coordinator_started_wall_ns"] + 1_000_000
    completion_record = amd_worker["coordinator_completion_execution"]
    completion_record_terminal_digest = completion_record["terminal_digest"]
    completion_terminal_path = Path(completion_record["terminal_path"])
    completion_terminal_bytes = completion_terminal_path.read_bytes()
    completion_terminal = json.loads(completion_terminal_bytes)
    completion_terminal["ended_wall_ns"] = delayed_end
    completion_terminal["wall_duration_ns"] = delayed_end - completion_terminal["started_wall_ns"]
    completion_output_path = Path(completion_terminal["stdout_path"])
    completion_output_bytes = completion_output_path.read_bytes()
    completion_output = json.loads(completion_output_bytes)
    completion_output["observed_wall_ns"] = delayed_end
    completion_output_path.write_bytes(json.dumps(completion_output, sort_keys=True, separators=(",", ":")).encode())
    completion_terminal["stdout_digest"] = "sha256:" + hashlib.sha256(completion_output_path.read_bytes()).hexdigest()
    completion_terminal["record_digest"] = _digest({key: value for key, value in completion_terminal.items() if key != "record_digest"})
    completion_terminal_path.write_bytes(json.dumps(completion_terminal, sort_keys=True, separators=(",", ":")).encode())
    completion_record["terminal_digest"] = "sha256:" + hashlib.sha256(completion_terminal_path.read_bytes()).hexdigest()
    amd_terminal_path = Path(amd_run["execution"]["terminal_path"])
    amd_execution_terminal_bytes = amd_terminal_path.read_bytes()
    amd_execution_terminal_digest = amd_run["execution"]["terminal_digest"]
    amd_execution_terminal = json.loads(amd_execution_terminal_bytes)
    amd_execution_terminal["ended_wall_ns"] = delayed_end
    amd_execution_terminal["wall_duration_ns"] = delayed_end - amd_execution_terminal["started_wall_ns"]
    amd_execution_terminal["record_digest"] = _digest({key: value for key, value in amd_execution_terminal.items() if key != "record_digest"})
    amd_terminal_path.write_bytes(json.dumps(amd_execution_terminal, sort_keys=True, separators=(",", ":")).encode())
    amd_run["execution"]["terminal_digest"] = "sha256:" + hashlib.sha256(amd_terminal_path.read_bytes()).hexdigest()
    amd_worker["ended_wall_ns"] = delayed_end
    amd_worker["coordinator_ended_wall_ns"] = delayed_end
    session["record_digest"] = _digest({key: value for key, value in session.items() if key != "record_digest"})
    Path(session["evidence_path"]).write_bytes(json.dumps(session, sort_keys=True, separators=(",", ":")).encode())
    coordinator_intervals = [(worker["coordinator_started_wall_ns"], worker["coordinator_ended_wall_ns"]) for worker in session["workers"]]
    assert max(started for started, _ in coordinator_intervals) < min(ended for _, ended in coordinator_intervals)
    with pytest.raises(ParityError, match="stress workers did not overlap"):
        _check_stress_concurrency(data["components"][0], data["components"][0]["behaviors"][0], data["stress_evidence"], data["stress_sessions"])
    completion_terminal_path.write_bytes(completion_terminal_bytes)
    completion_output_path.write_bytes(completion_output_bytes)
    completion_record["terminal_digest"] = completion_record_terminal_digest
    amd_terminal_path.write_bytes(amd_execution_terminal_bytes)
    amd_run["execution"]["terminal_digest"] = amd_execution_terminal_digest
    data["stress_sessions"][raw["session_id"]] = before_delay
    Path(before_delay["evidence_path"]).write_bytes(json.dumps(before_delay, sort_keys=True, separators=(",", ":")).encode())
    session = before_delay

    forged_start = min(starts)
    forged_end = max(ends)
    for worker in session["workers"]:
        worker["ready_wall_ns"] = forged_start
        worker["started_wall_ns"] = forged_start
        worker["ended_wall_ns"] = forged_end
    session["record_digest"] = _digest({key: value for key, value in session.items() if key != "record_digest"})
    Path(session["evidence_path"]).write_bytes(json.dumps(session, sort_keys=True, separators=(",", ":")).encode())
    starts = [worker["started_wall_ns"] for worker in session["workers"]]
    ends = [worker["ended_wall_ns"] for worker in session["workers"]]
    assert max(starts) < min(ends)
    with pytest.raises(ParityError, match="stress orchestration execution interval mismatch"):
        validate_ledger(data)

    nvidia = next(run for run in runs if run["backend"] == "nvidia")
    amd = next(run for run in runs if run["backend"] == "amd")
    nvidia_invocation = json.loads(Path(nvidia["execution"]["invocation_path"]).read_text())
    amd_terminal = json.loads(Path(amd["execution"]["terminal_path"]).read_text())
    clock_offset_ns = nvidia_invocation["started_wall_ns"] - amd_terminal["ended_wall_ns"] + 1_000_000_000
    nvidia_worker = next(worker for worker in session["workers"] if worker["backend"] == "nvidia")
    amd_worker = next(worker for worker in session["workers"] if worker["backend"] == "amd")
    coordinator_offset_ns = nvidia_worker["coordinator_started_wall_ns"] - amd_worker["coordinator_ended_wall_ns"] + 2_000_000_000
    clock_offset_ns = max(clock_offset_ns, coordinator_offset_ns)
    assert clock_offset_ns > 0
    for kind in ("invocation", "terminal"):
        path = Path(nvidia["execution"][f"{kind}_path"])
        document = json.loads(path.read_text())
        for field in ("started_wall_ns", "ended_wall_ns", "process_exit_wall_ns"):
            if document.get(field) is not None:
                document[field] -= clock_offset_ns
        document["record_digest"] = _digest({key: value for key, value in document.items() if key != "record_digest"})
        path.write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
        nvidia["execution"][f"{kind}_digest"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    _refresh_stress_sessions(data)
    raw = data["stress_evidence"][runs[0]["stress"]["raw_digest"]]
    session = data["stress_sessions"][raw["session_id"]]
    session["barrier"]["release_execution"] = original["barrier"]["release_execution"]
    session["barrier"]["released_wall_ns"] = original["barrier"]["released_wall_ns"]
    for worker, authenticated in zip(session["workers"], original["workers"]):
        worker["coordinator_ready_wall_ns"] = authenticated["coordinator_ready_wall_ns"]
        worker["coordinator_ready_execution"] = authenticated["coordinator_ready_execution"]
    nvidia_worker = next(worker for worker in session["workers"] if worker["backend"] == "nvidia")
    for field, timestamp_field in (("coordinator_spawn_execution", "coordinator_started_wall_ns"), ("coordinator_completion_execution", "coordinator_ended_wall_ns")):
        record = nvidia_worker[field]
        observed_wall_ns = None
        for kind in ("invocation", "terminal"):
            path = Path(record[f"{kind}_path"])
            document = json.loads(path.read_text())
            for name in ("started_wall_ns", "ended_wall_ns", "process_exit_wall_ns"):
                if document.get(name) is not None:
                    document[name] -= clock_offset_ns
            output_path = Path(document["stdout_path"])
            output = json.loads(output_path.read_text())
            if kind == "terminal":
                output["observed_wall_ns"] -= clock_offset_ns
            observed_wall_ns = output["observed_wall_ns"]
            output_path.write_bytes(json.dumps(output, sort_keys=True, separators=(",", ":")).encode())
            if kind == "terminal":
                document["stdout_digest"] = "sha256:" + hashlib.sha256(output_path.read_bytes()).hexdigest()
            document["record_digest"] = _digest({key: value for key, value in document.items() if key != "record_digest"})
            path.write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
            record[f"{kind}_digest"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
        nvidia_worker[timestamp_field] = observed_wall_ns
    session["record_digest"] = _digest({key: value for key, value in session.items() if key != "record_digest"})
    Path(session["evidence_path"]).write_bytes(json.dumps(session, sort_keys=True, separators=(",", ":")).encode())
    local_intervals = [(worker["started_wall_ns"], worker["ended_wall_ns"]) for worker in session["workers"]]
    coordinator_intervals = [(worker["coordinator_started_wall_ns"], worker["coordinator_ended_wall_ns"]) for worker in session["workers"]]
    assert max(started for started, _ in local_intervals) < min(ended for _, ended in local_intervals)
    assert all(run["stress"]["duration_seconds"] >= STRESS_DURATION_SECONDS and run["stress"]["dynamic_cycles"] == 100 for run in runs)

    before_posthoc = copy.deepcopy(session)
    for worker, run in zip(session["workers"], runs):
        for kind in ("spawn", "completion"):
            code = _stress_coordinator_observation_code(kind, session["coordinator_id"], run["execution"]["execution_id"], worker["coordinator_process_id"])
            record = execute(
                ["/usr/bin/python3", "-I", "-S", "-B", "-c", code],
                cwd=_evidence_root(data), evidence_root=_evidence_root(data),
                execution_id=f"posthoc-{run['run_id']}-{kind}", acceptance_run_id=run["acceptance_run_id"],
                parent_execution_id=run["execution"]["execution_id"], environment=_runtime_probe_environment(),
                source_commit=data["evaluation_commit"], source_tree_digest=data["baseline_catalog"]["source_tree_digest"],
            )
            output = json.loads(Path(json.loads(Path(record["terminal_path"]).read_text())["stdout_path"]).read_text())
            worker[f"coordinator_{kind}_execution"] = record
            worker[f"coordinator_{'started' if kind == 'spawn' else 'ended'}_wall_ns"] = output["observed_wall_ns"]
    session["record_digest"] = _digest({key: value for key, value in session.items() if key != "record_digest"})
    Path(session["evidence_path"]).write_bytes(json.dumps(session, sort_keys=True, separators=(",", ":")).encode())
    with pytest.raises(ParityError, match="spawn observation outside worker startup interval"):
        _check_stress_concurrency(data["components"][0], data["components"][0]["behaviors"][0], data["stress_evidence"], data["stress_sessions"])

    session = data["stress_sessions"][raw["session_id"]] = before_posthoc
    nvidia_worker = next(worker for worker in session["workers"] if worker["backend"] == "nvidia")
    amd_worker = next(worker for worker in session["workers"] if worker["backend"] == "amd")
    second_offset_ns = max(0, nvidia_worker["coordinator_started_wall_ns"] - amd_worker["coordinator_ended_wall_ns"] + 1_000_000_000)
    for field, timestamp_field in (("coordinator_spawn_execution", "coordinator_started_wall_ns"), ("coordinator_completion_execution", "coordinator_ended_wall_ns")):
        record = nvidia_worker[field]
        observed_wall_ns = None
        for kind in ("invocation", "terminal"):
            path = Path(record[f"{kind}_path"])
            document = json.loads(path.read_text())
            for name in ("started_wall_ns", "ended_wall_ns", "process_exit_wall_ns"):
                if document.get(name) is not None:
                    document[name] -= second_offset_ns
            output_path = Path(document["stdout_path"])
            output = json.loads(output_path.read_text())
            if kind == "terminal":
                output["observed_wall_ns"] -= second_offset_ns
            output["observer_host_id"] = "other-clock-domain"
            observed_wall_ns = output["observed_wall_ns"]
            output_path.write_bytes(json.dumps(output, sort_keys=True, separators=(",", ":")).encode())
            if kind == "terminal":
                document["stdout_digest"] = "sha256:" + hashlib.sha256(output_path.read_bytes()).hexdigest()
            document["record_digest"] = _digest({key: value for key, value in document.items() if key != "record_digest"})
            path.write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
            record[f"{kind}_digest"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
        nvidia_worker[timestamp_field] = observed_wall_ns
    session["record_digest"] = _digest({key: value for key, value in session.items() if key != "record_digest"})
    Path(session["evidence_path"]).write_bytes(json.dumps(session, sort_keys=True, separators=(",", ":")).encode())
    coordinator_intervals = [(worker["coordinator_started_wall_ns"], worker["coordinator_ended_wall_ns"]) for worker in session["workers"]]
    assert max(started for started, _ in coordinator_intervals) < min(ended for _, ended in coordinator_intervals)
    with pytest.raises(ParityError, match="stress coordinator clock domain mismatch"):
        _check_stress_concurrency(data["components"][0], data["components"][0]["behaviors"][0], data["stress_evidence"], data["stress_sessions"])


def test_canonical_nvidia_sanity_is_required():
    data = ledger()
    make_full_acceptance(data)
    run = next(run for run in data["components"][0]["validation_runs"] if run["run_id"] == "nvidia-end-to-end")
    _set_test_id(run["test_results"][0], "unrelated")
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


def test_toolchain_version_rejects_substituted_echo():
    data = ledger()
    mark_passing(data)
    acceptance = data["acceptance_run"]
    manifest = data["install_manifests"][0]
    root = _evidence_root(data)
    execution = execute(
        ["/bin/sh", "-c", "printf substituted-compiler"], cwd=root, evidence_root=root,
        execution_id="substituted-compiler-version", acceptance_run_id=acceptance["id"],
        parent_execution_id=acceptance["driver_execution"]["execution_id"],
        environment={"PATH": "/usr/bin:/bin"}, **_source_identity(data),
    )
    manifest["toolchain"]["version_execution"] = execution
    manifest["toolchain"]["version_output"] = "substituted-compiler"
    with pytest.raises(ParityError, match="toolchain compiler version argv mismatch"):
        _check_toolchain(manifest, acceptance["backend_environments"]["amd"], acceptance)


def test_toolchain_compiler_must_be_allowlisted():
    data = ledger()
    mark_passing(data)
    acceptance = data["acceptance_run"]
    manifest = data["install_manifests"][0]
    path = Path(acceptance["host_allowlist_path"])
    document = json.loads(path.read_text())
    compiler = str(Path(manifest["toolchain"]["compiler_path"]).resolve())
    document["executables"] = [entry for entry in document["executables"] if str(Path(entry["path"]).resolve()) != compiler]
    path.write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
    acceptance["host_allowlist_digest"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ParityError, match="not allowlisted"):
        _check_toolchain(manifest, acceptance["backend_environments"]["amd"], acceptance)


def test_toolchain_version_must_use_current_driver_identity():
    data = ledger()
    mark_passing(data)
    acceptance = data["acceptance_run"]
    manifest = data["install_manifests"][0]
    manifest["toolchain"]["version_execution"]["parent_execution_id"] = "stale-driver"
    with pytest.raises(ParityError, match="invalid execution evidence"):
        _check_toolchain(manifest, acceptance["backend_environments"]["amd"], acceptance)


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


@pytest.mark.parametrize("reviewers", ["ab", ["test", " "], ["test", None], ["test", "test"], ["test", " reviewer-b"]])
def test_permission_documents_require_robust_reviewer_ids(tmp_path, reviewers):
    expected = {"asset_id": "asset", "uri": "https://example.invalid/asset", "revision": "1", "asset_digest": DIGEST, "license": "MIT"}
    document = {"schema_version": 1, "document_type": "license", **expected, "license_text": "MIT license\n", "reviewers": reviewers}
    path = tmp_path / "license.json"
    path.write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
    digest = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ParityError, match="reviewers"):
        _permission_document({"asset_documents": {digest: str(path)}}, digest, expected, "license")


@pytest.mark.parametrize("permission", [1, 1.0, "true", None])
def test_component_grants_require_actual_boolean_permissions(tmp_path, permission):
    expected = {"asset_id": "asset", "uri": "https://example.invalid/asset", "revision": "1", "asset_digest": DIGEST, "license": "MIT"}
    document = {
        "schema_version": 1, "document_type": "grant", **expected,
        "amd_use": permission, "redistribution": True, "reviewers": ["test", "reviewer-b"],
    }
    path = tmp_path / "grant.json"
    path.write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
    digest = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ParityError, match="grant permission type mismatch"):
        _permission_document({"asset_documents": {digest: str(path)}}, digest, expected, "grant")


def test_grant_rejects_multi_key_keyring_and_unauthorized_signer():
    data = ledger()
    data["components"][0]["assets"] = [{
        "id": "asset", "uri": "test", "revision": "v1.0", "digest": DIGEST, "license": "MIT",
        "license_evidence": DIGEST,
        "amd_use": {"allowed": True, "grant_evidence": DIGEST, "reviewer": "test"},
        "redistribution": {"allowed": True, "grant_evidence": DIGEST, "reviewer": "test"},
    }]
    mark_passing(data)
    asset = data["components"][0]["assets"][0]
    document_path = Path(data["asset_documents"][asset["amd_use"]["grant_evidence"]])
    document = json.loads(document_path.read_text())
    authentication = document["authenticated_provenance"]
    body_path = Path(data["grant_bodies"][authentication["body_digest"]])
    home = body_path.parent / "gnupg"
    subprocess.run([
        "gpg", "--batch", "--homedir", str(home), "--pinentry-mode", "loopback", "--passphrase", "",
        "--quick-generate-key", "Unauthorized Signer <unauthorized@example.invalid>", "rsa2048", "sign", "never",
    ], check=True, capture_output=True)
    untrusted = next(
        line.split(":")[9]
        for line in subprocess.run(["gpg", "--homedir", str(home), "--list-keys", "--with-colons"], check=True, capture_output=True, text=True).stdout.splitlines()
        if line.startswith("fpr:") and line.split(":")[9] != authentication["key_id"]
    )
    keyring = body_path.parent / "multi-keyring.gpg"
    subprocess.run([
        "gpg", "--homedir", str(home), "--batch", "--yes", "--export", "--output", str(keyring),
        authentication["key_id"], untrusted,
    ], check=True, capture_output=True)
    data["trusted_keys"][authentication["key_id"]] = str(keyring)
    signature = body_path.parent / "unauthorized.sig"
    subprocess.run([
        "gpg", "--homedir", str(home), "--batch", "--yes", "--pinentry-mode", "loopback", "--passphrase", "",
        "--local-user", untrusted, "--detach-sign", "--output", str(signature), str(body_path),
    ], check=True, capture_output=True)
    signature_digest = "sha256:" + hashlib.sha256(signature.read_bytes()).hexdigest()
    data["grant_signatures"][signature_digest] = str(signature)
    authentication["signature_digest"] = signature_digest
    argv = ["gpg", "--batch", "--homedir", str(home), "--status-fd", "1", "--no-default-keyring", "--keyring", str(keyring), "--verify", str(signature), str(body_path)]
    execution = execute(
        argv, cwd=body_path.parent, evidence_root=body_path.parent,
        execution_id="grant-verify-unauthorized", acceptance_run_id=data["acceptance_run"]["id"],
        parent_execution_id="driver", environment={"PATH": "/usr/bin:/bin"}, **_source_identity(data),
    )
    terminal = json.loads(Path(execution["terminal_path"]).read_text())
    authentication.update(
        verification_execution=execution,
        status_path=terminal["stdout_path"], status_digest=terminal["stdout_digest"],
    )
    document_path.write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
    digest = "sha256:" + hashlib.sha256(document_path.read_bytes()).hexdigest()
    data["asset_documents"][digest] = str(document_path)
    expected = {"asset_id": asset["id"], "uri": asset["uri"], "revision": asset["revision"], "asset_digest": asset["digest"], "license": asset["license"]}
    with pytest.raises(ParityError, match="trusted keyring coverage mismatch"):
        _permission_document(data, digest, expected, "grant")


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


def test_tracker_sequences_are_independent():
    records = []
    for sequence_id, prediction_ids in (("sequence-a", ["prediction-a", "prediction-b"]), ("sequence-b", ["prediction-a", "prediction-a"])):
        for frame_id, prediction_id in enumerate(prediction_ids):
            records.append({
                "id": f"{sequence_id}-{frame_id}",
                "sequence_id": sequence_id,
                "frame_id": frame_id,
                "reference": [{"track_id": prediction_id, "box": [0, 0, 10, 10]}],
                "amd": [{"track_id": prediction_id, "box": [0, 0, 10, 10]}],
                "annotation": [{"track_id": "shared-truth", "box": [0, 0, 10, 10]}],
            })
    frames = _tracker_records(records, {}, "error", _structured_field_datatypes({}))
    for side in ("reference", "amd"):
        result = _tracker_backend(frames, side, 0.5)
        assert result["counts"]["id_switches"] == 1
        assert result["counts"]["matched"] == 4
        assert result["MOTA"] == 75


def test_tracker_continuity_uses_sequence_scoped_matches(monkeypatch):
    ground_truth = [{"track_id": "a", "box": ["a"]}, {"track_id": "b", "box": ["b"]}]
    predictions = [{"track_id": "x", "box": ["x"]}, {"track_id": "y", "box": ["y"]}]
    overlaps = {("a", "x"): 0.51, ("a", "y"): 0.6, ("b", "x"): 0.6, ("b", "y"): 0.51}
    monkeypatch.setattr("scripts.rocm_numerical._iou", lambda first, second: overlaps[first[0], second[0]])
    previous = {("sequence-a", "a"): ("sequence-a", "x"), ("sequence-a", "b"): ("sequence-a", "y")}
    matches = _match_frame(ground_truth, predictions, 0.5, previous, "sequence-a")
    assert [(ground_truth_index, prediction_index) for ground_truth_index, prediction_index, _ in matches] == [(0, 0), (1, 1)]
    matches = _match_frame(ground_truth, predictions, 0.5, previous, "sequence-b")
    assert [(ground_truth_index, prediction_index) for ground_truth_index, prediction_index, _ in matches] == [(0, 1), (1, 0)]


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


def test_memory_profiler_requires_authenticated_workload_identity():
    data = ledger()
    set_performance_required(data)
    mark_passing(data, "performance")
    run = next(run for run in data["components"][0]["validation_runs"] if run["kind"] == "performance")
    performance = run["performance"]
    execution = validate_execution_record(run["execution"], acceptance_run_id=run["acceptance_run_id"], parent_execution_id=run["execution"]["parent_execution_id"])
    platform = next(item for item in data["evaluation_platforms"] if item["id"] == run["platform_id"])
    profiler = data["memory_evidence"][performance["profiler_digest"]]
    _check_memory_production(profiler, _profiler_consumers(profiler, run["run_id"]), run, execution, platform)
    reference = data["baseline_runs"][0]
    reference_execution = validate_execution_record(reference["execution"], acceptance_run_id="baseline-registry")
    reference_platform = next(item for item in data["evaluation_platforms"] if item["id"] == reference["platform_id"])
    reference_profiler = data["memory_evidence"][reference["performance"]["profiler_digest"]]
    _check_memory_production(reference_profiler, _profiler_consumers(reference_profiler, reference["run_id"]), reference, reference_execution, reference_platform)
    profiler = data["memory_evidence"].pop(performance["profiler_digest"])
    profiler["production"]["process_id"] = "unrelated-process"
    digest = _digest(profiler)
    data["memory_evidence"][digest] = profiler
    performance["profiler_digest"] = digest
    path = Path(run["evidence_root"]) / profiler["evidence_path"]
    path.write_bytes(json.dumps(profiler, sort_keys=True, separators=(",", ":")).encode())
    with pytest.raises(ParityError, match="memory profiler production identity mismatch"):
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


def test_junit_explicit_failure_statuses_are_rejected():
    for attribute, value in (("status", "failed"), ("result", "error")):
        data = ledger()
        mark_passing(data)
        run = data["components"][0]["validation_runs"][0]
        test = run["test_results"][0]
        path = Path(run["evidence_root"]) / test["junit_path"]
        content = path.read_text().replace("<testcase ", f'<testcase {attribute}="{value}" ', 1)
        test["junit_digest"] = _write_evidence(path, content)
        with pytest.raises(ParityError, match="JUnit count mismatch"):
            validate_ledger(data)


def test_junit_conflicting_and_nonfinal_statuses_are_rejected():
    for attributes, message in (
        ('result="passed" status="failed"', "conflicting JUnit testcase status"),
        ('result="passed" status="skipped"', "conflicting JUnit testcase status"),
        ('status="run"', "unknown JUnit testcase status"),
        ('disabled="true"', "JUnit count mismatch"),
        ('disabled="true" status="passed"', "conflicting JUnit testcase status"),
    ):
        data = ledger()
        mark_passing(data)
        run = data["components"][0]["validation_runs"][0]
        test = run["test_results"][0]
        path = Path(run["evidence_root"]) / test["junit_path"]
        content = path.read_text().replace("<testcase ", f"<testcase {attributes} ", 1)
        test["junit_digest"] = _write_evidence(path, content)
        with pytest.raises(ParityError, match=message):
            validate_ledger(data)


def test_native_wheel_member_requires_dependency_audit():
    data = ledger()
    make_full_acceptance(data)
    rename_backend_artifact(data, "amd", "libprobe.so", "py-1+amd-cp312-cp312-linux_x86_64.whl", native_wheel=True)
    owner = "py-1+amd-cp312-cp312-linux_x86_64.whl:lib/libprobe.so"
    record = next(item for item in data["build_records"] if item["backend"] == "amd")
    record["elf_dependencies"] = [dependency for dependency in record["elf_dependencies"] if dependency["artifact_path"] != owner]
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


def test_two_host_amd_endpoints_require_distinct_observed_hosts():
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
        _set_test_id(test, test_id)
        test["endpoint_platform_ids"] = copy.deepcopy(run["endpoint_platform_ids"])
        test["rdma_interfaces"] = copy.deepcopy(run["rdma_interfaces"])
        run["test_results"].append(test)
        run["result_digests"][test_id] = DIGEST
    refresh_catalog(data)
    with pytest.raises(ParityError, match="physically distinct"):
        validate_ledger(data, full_parity=True)
    second.update(host="amd-second-host", host_id="amd-second-host-id")
    second["hardware_config_digest"] = _hardware_digest(second)
    _refresh_detached_ledger(data)
    validate_ledger(data)
    digest = run["rdma_evidence_digests"]["rdma-b-a"]
    document = copy.deepcopy(data["rdma_evidence"][digest])
    document["transfers"] = [document["transfers"][0]]
    updated_digest = _digest(document)
    data["rdma_evidence"][updated_digest] = document
    run["rdma_evidence_digests"]["rdma-b-a"] = updated_digest
    path = Path(run["evidence_root"]) / document["evidence_path"]
    path.write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
    with pytest.raises(ParityError, match="missing reverse RDMA transfer"):
        validate_ledger(data)
    for field, value, message in (("bytes", 1, "payload byte-count mismatch"), ("close_sequence", [1], "close preceded data acknowledgement")):
        document = copy.deepcopy(data["rdma_evidence"][digest])
        document["transfers"][0][field] = value
        updated_digest = _digest(document)
        data["rdma_evidence"][updated_digest] = document
        run["rdma_evidence_digests"]["rdma-b-a"] = updated_digest
        path = Path(run["evidence_root"]) / document["evidence_path"]
        path.write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
        with pytest.raises(ParityError, match=message):
            validate_ledger(data)


def test_bare_gitlink_object_mirror_is_supported():
    data = ledger()
    make_full_acceptance(data)
    temporary = tempfile.TemporaryDirectory(prefix="parity-bare-")
    REPOSITORY_TEMPS.append(temporary)
    bare = Path(temporary.name) / "mirror.git"
    subprocess.run(["git", "clone", "--bare", "-q", data["acceptance_run"]["gitlink_roots"]["vendor/probe"], str(bare)], check=True)
    data["acceptance_run"]["gitlink_roots"]["vendor/probe"] = str(bare)
    license_bytes = subprocess.run(["git", "-C", str(bare), "show", "HEAD:LICENSE"], check=True, capture_output=True).stdout
    license_path = _evidence_root(data) / "bare-gitlink-LICENSE"
    license_path.write_bytes(license_bytes)
    mirror = data["acceptance_run"]["source_gitlink_mirrors"]["vendor/probe"]
    mirror["license_path"] = str(license_path)
    mirror["license_evidence"] = "sha256:" + hashlib.sha256(license_bytes).hexdigest()
    refresh_acceptance(data)
    _materialize_container_manifests(data)
    refresh_acceptance(data)
    for container in data["container_records"]:
        image_id = container["image_id"]
        for reference in data["baseline_runs"]:
            reference["backend_input_digests"][f"container-image:{image_id}"] = container["image_digest"]
            reference["backend_input_digests"][f"container-context:{image_id}"] = container["context_digest"]
            reference["backend_input_digests"][f"container-base:{image_id}"] = container["base_image_digest"]
            refresh_baseline(reference)
        for run in data["components"][0]["validation_runs"]:
            run["backend_input_digests"][f"container-image:{image_id}"] = container["image_digest"]
            run["backend_input_digests"][f"container-context:{image_id}"] = container["context_digest"]
            run["backend_input_digests"][f"container-base:{image_id}"] = container["base_image_digest"]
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


def test_shared_bare_mirror_can_back_two_gitlink_paths(tmp_path):
    nested = tmp_path / "nested"
    root = tmp_path / "root"
    for repository in (nested, root):
        repository.mkdir()
        _test_git(repository, "init", "-q")
        _test_git(repository, "config", "user.name", "Parity Test")
        _test_git(repository, "config", "user.email", "parity@example.invalid")
    (nested / "payload.txt").write_text("shared mirror payload\n")
    _test_git(nested, "add", "payload.txt")
    _test_git(nested, "commit", "-q", "-m", "shared nested revision")
    nested_revision = _test_git(nested, "rev-parse", "HEAD")
    bare = tmp_path / "shared.git"
    _test_git(nested, "clone", "--bare", "-q", str(nested), str(bare))
    for path in ("vendor/a", "vendor/b"):
        _test_git(root, "update-index", "--add", "--cacheinfo", f"160000,{nested_revision},{path}")
    _test_git(root, "commit", "-q", "-m", "two logical paths share one mirror")
    root_revision = _test_git(root, "rev-parse", "HEAD")
    root_mirror = tmp_path / "root.git"
    _test_git(root, "clone", "--bare", "-q", str(root), str(root_mirror))
    mirrors = {"vendor/a": str(bare), "vendor/b": str(bare)}
    consumed = _verify_physical_repository(root_mirror, root_revision, mirrors)
    assert consumed == set(mirrors)
    records = _source_inventory(
        root_mirror, root_revision, mirrors,
        owner_rules=[{"prefix": "", "component_id": "probe", "behavior_id": "probe/artifact"}],
        frontend={"path": shutil.which("clang") or "/usr/bin/clang", "arguments": []},
    )
    assert {record["id"] for record in records if record["category"] == "gitlink"} == {"gitlink/vendor/a", "gitlink/vendor/b"}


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
    build["dependency_free_artifacts"] = [path for path in build["dependency_free_artifacts"] if path != "libprobe.so"]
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
    build["dependency_free_artifacts"] = [path for path in build["dependency_free_artifacts"] if path != "libprobe.so"]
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
    build["dependency_free_artifacts"] = [path for path in build["dependency_free_artifacts"] if path != "libprobe.so"]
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
    build["dependency_free_artifacts"] = [path for path in build["dependency_free_artifacts"] if path != "libprobe.so"]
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


def test_prediction_only_classifier_scope_is_a_parity_error():
    data = ledger()
    mark_passing(data)
    set_numerical_profile(data, "classifier", classes=["car", "person", "ghost"])
    item = data["components"][0]["behaviors"][0]
    item["oracles"] = [metric_oracle("classifier", "top-1", scope, item) for scope in ("overall", "class:car", "class:person")]
    ghost = copy.deepcopy(item["oracles"][1])
    ghost["scope"] = "class:ghost"
    ghost["coverage"]["scope"] = "class:ghost"
    ghost["coverage"].pop("manifest_digest", None)
    ghost["coverage"]["manifest_digest"] = _digest(ghost["coverage"])
    item["oracles"].append(ghost)
    with pytest.raises(ParityError, match="undefined classifier accuracy for ghost scope with zero annotations"):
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
    _set_test_id(other, "other")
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


def _oci_native_image(members, **updates):
    image = {
        "file_digests": {path: DIGEST for path, _ in members},
        "rootfs_entries": [],
        "native_elf_members": [{"path": path, "inspection": inspection} for path, inspection in members],
    }
    image.update(updates)
    return image


def _oci_inspection(backend, soname, needed=(), rpath=(), runpath=()):
    inspection = inspect_elf_bytes(_elf_fixture(backend, soname), soname)
    inspection.update(needed=list(needed), soname=soname, rpath=list(rpath), runpath=list(runpath))
    return inspection


def test_oci_absolute_internal_symlink_is_image_confined_and_escape_fails(tmp_path):
    layout = tmp_path / "absolute"
    manifest_digest, _, _, _ = _nested_zstd_oci_layout(layout, (
        {"path": "usr/bin/app", "content": b"application"},
        {"path": "bin", "type": "symlink", "target": "/usr/bin"},
    ))
    inspection = inspect_oci_layout(layout, expected_manifest_digest=manifest_digest)
    assert next(entry for entry in inspection["rootfs_entries"] if entry["path"] == "bin")["target"] == "usr/bin"
    escaping = tmp_path / "escaping"
    manifest_digest, _, _, _ = _nested_zstd_oci_layout(escaping, (
        {"path": "bin", "type": "symlink", "target": "../../host"},
    ))
    with pytest.raises(ValueError, match="escaping symlink target"):
        inspect_oci_layout(escaping, expected_manifest_digest=manifest_digest)


def test_oci_working_directory_cannot_escape_temporary_root(tmp_path):
    escape = tmp_path / "parity-escape"
    image = _oci_native_image([], config={"config": {"WorkingDir": f"/../../{str(escape).lstrip('/')}"}})
    with pytest.raises(ParityError, match="noncanonical or escaping config.config.WorkingDir"):
        _check_oci_native_closure(image)
    assert not escape.exists()
    image["config"]["config"]["WorkingDir"] = "/work"
    _check_oci_native_closure(image)


def test_oci_loader_rejects_cross_lineage_provider_conflicts():
    members = [
        ("bin/a", _oci_inspection("amd", "liba.so", ["libc.so"], ["$ORIGIN/../a"])),
        ("bin/b", _oci_inspection("amd", "libb.so", ["libc.so"], ["$ORIGIN/../b"])),
        ("usr/lib/libc.so", _oci_inspection("amd", "libc.so", ["libx.so"])),
        ("a/libx.so", _oci_inspection("amd", "libx.so")),
        ("b/libx.so", _oci_inspection("amd", "libx.so")),
    ]
    with pytest.raises(ParityError, match="conflicting OCI provider selection.*libc.so:libx.so"):
        _check_oci_native_closure(_oci_native_image(members))


def test_oci_loader_audit_edge_retains_inherited_rpath_and_closes_dependencies():
    application = _oci_inspection("amd", "application", [], ["$ORIGIN/../rootlib"])
    application["dt_audit"] = ["libaudit.so"]
    members = [
        ("bin/application", application),
        ("rootlib/libaudit.so", _oci_inspection("amd", "libaudit.so", ["libtransitive.so"])),
        ("rootlib/libtransitive.so", _oci_inspection("amd", "libtransitive.so")),
    ]
    image = _oci_native_image(members)
    _check_oci_native_closure(image)
    members[1][1]["dt_audit"] = ["libtransitive.so"]
    members[1][1]["needed"].append("libmissing.so")
    with pytest.raises(ParityError, match="libmissing.so"):
        _check_oci_native_closure(_oci_native_image(members))


def test_oci_ld_library_path_accepts_colon_and_semicolon_separators():
    default = _oci_inspection("amd", "libwrong.so")
    members = [
        ("usr/lib/libconsumer.so", _oci_inspection("amd", "libconsumer.so", ["libfoo.so"])),
        ("trusted/libfoo.so", _oci_inspection("amd", "libfoo.so")),
        ("usr/lib/libfoo.so", default),
    ]
    image = _oci_native_image(members, environment={"LD_LIBRARY_PATH": "/trusted;/fallback"})
    _check_oci_native_closure(image)


def test_nvidia_oci_worker_uses_native_devices_and_cuda_closure():
    devices = {"/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia0"}
    _check_oci_device_policy("nvidia", devices)
    with pytest.raises(ParityError, match="inspected NVIDIA device exposure missing"):
        _check_oci_device_policy("nvidia", set())
    image = _oci_native_image([
        ("usr/lib/libconsumer.so", _oci_inspection("nvidia", "libconsumer.so", ["libcuda.so.1"])),
        ("usr/lib/libcuda.so.1", _oci_inspection("nvidia", "libcuda.so.1")),
    ])
    _check_oci_native_closure(image, backend="nvidia")
    with pytest.raises(ParityError, match="NVIDIA OCI dependency"):
        _check_oci_native_closure(image)
    without_cuda = _oci_native_image([
        ("usr/lib/libconsumer.so", _oci_inspection("nvidia", "libconsumer.so", ["libfoo.so"])),
        ("usr/lib/libfoo.so", _oci_inspection("nvidia", "libfoo.so")),
    ])
    with pytest.raises(ParityError, match="NVIDIA OCI CUDA closure missing"):
        _check_oci_native_closure(without_cuda, backend="nvidia")


@pytest.mark.parametrize("backend,devices", [
    ("amd", {"/dev/kfd", "/dev/dri", "/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia0"}),
    ("amd", {"/dev/kfd", "/dev/dri", "/dev/tty"}),
    ("nvidia", {"/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia0", "/dev/kfd", "/dev/dri"}),
    ("nvidia", {"/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia0", "/dev/tty"}),
])
def test_oci_device_policy_rejects_cross_backend_and_unrelated_devices(backend, devices):
    with pytest.raises(ParityError, match=f"unexpected inspected {backend.upper()} device exposure"):
        _check_oci_device_policy(backend, devices)


def test_nvidia_oci_runner_enumerates_devices_and_exports_daemon_image(tmp_path):
    context = tmp_path / "context"
    context.mkdir()
    application = context / "deepstream-app"
    application.write_bytes(_static_app_fixture("nvidia"))
    application.chmod(0o755)
    (context / "Dockerfile").write_text('FROM scratch\nCOPY deepstream-app /usr/local/bin/deepstream-app\nENTRYPOINT ["/usr/local/bin/deepstream-app"]\n')
    image_reference = f"parity-nvidia-runner:{hashlib.sha256(str(tmp_path).encode()).hexdigest()[:16]}"
    build = build_image_classic(
        context_path=context,
        definition_path=context / "Dockerfile",
        output_archive=tmp_path / "image.tar",
        output_layout=tmp_path / "layout",
        evidence_root=tmp_path,
        execution_id="nvidia-runner-build",
        acceptance_run_id="acceptance",
        parent_execution_id="driver",
        environment={"PATH": "/usr/bin:/bin"},
        image_reference=image_reference,
        image_id="nvidia-runner",
        source_commit=COMMIT,
        source_tree_digest=DIGEST,
    )
    result = run_container(
        image=image_reference,
        evidence_root=tmp_path,
        execution_id="nvidia-runner",
        acceptance_run_id="acceptance",
        parent_execution_id="driver",
        container_environment={"GPU_VENDOR": "nvidia"},
        working_dir="/",
        nvidia_devices=True,
        image_manifest_digest=build["image_manifest_digest"],
        image_config_digest=build["image_config_digest"],
        environment={"PATH": "/usr/bin:/bin"},
        source_commit=COMMIT,
        source_tree_digest=DIGEST,
        require_success=True,
    )
    sources = {device["source"] for device in result["devices"]}
    assert {"/dev/nvidiactl", "/dev/nvidia-uvm"}.issubset(sources)
    assert any(re.fullmatch(r"/dev/nvidia[0-9]+", source) for source in sources)
    _check_oci_device_policy("nvidia", sources)
    assert result["image_export_execution"] is not None
    assert result["archive_inspection"] is not None
    assert Path(result["image_archive"]["path"]).is_file()
    assert Path(result["archive_inspection"]["oci_layout_path"]).is_dir()
    _check_native_oci_load_evidence(result, "acceptance", {result["runtime_identity"]["docker_cli_path"]})


def test_amd_oci_runner_revalidates_complete_runtime_evidence(tmp_path):
    context = tmp_path / "context"
    context.mkdir()
    application = context / "deepstream-app"
    application.write_bytes(_static_app_fixture("amd", device="/dev/kfd"))
    application.chmod(0o755)
    (context / "Dockerfile").write_text('FROM scratch\nCOPY deepstream-app /usr/local/bin/deepstream-app\nENTRYPOINT ["/usr/local/bin/deepstream-app"]\n')
    image_reference = f"parity-amd-runner:{hashlib.sha256(str(tmp_path).encode()).hexdigest()[:16]}"
    build = build_image_classic(
        context_path=context,
        definition_path=context / "Dockerfile",
        output_archive=tmp_path / "image.tar",
        output_layout=tmp_path / "layout",
        evidence_root=tmp_path,
        execution_id="amd-runner-build",
        acceptance_run_id="acceptance",
        parent_execution_id="driver",
        environment={"PATH": "/usr/bin:/bin"},
        image_reference=image_reference,
        image_id="amd-runner",
        source_commit=COMMIT,
        source_tree_digest=DIGEST,
    )
    result = run_container(
        image=image_reference,
        evidence_root=tmp_path,
        execution_id="amd-runner",
        acceptance_run_id="acceptance",
        parent_execution_id="driver",
        container_environment={"GPU_VENDOR": "amd"},
        working_dir="/",
        rocm_devices=True,
        image_manifest_digest=build["image_manifest_digest"],
        image_config_digest=build["image_config_digest"],
        environment={"PATH": "/usr/bin:/bin"},
        source_commit=COMMIT,
        source_tree_digest=DIGEST,
        require_success=True,
    )
    _check_oci_device_policy("amd", {device["source"] for device in result["devices"]})
    assert result["container_user"] == f"{os.getuid()}:{os.getgid()}"
    assert {int(group) for group in result["container_groups"]} == set(os.getgroups()) | {os.getgid()}
    _check_oci_runtime_evidence(result, "acceptance", {result["runtime_identity"]["docker_cli_path"]})
    launch_invocation = json.loads(Path(result["execution"]["invocation_path"]).read_text())
    wrong_cli = execute(
        ["/usr/bin/python3", "-c", f"import json; print(json.dumps({result['runtime_identity']['docker_info']!r}))"],
        cwd=tmp_path, evidence_root=tmp_path, execution_id="substitute-docker-info",
        acceptance_run_id="acceptance", parent_execution_id=result["parent_execution_id"],
        environment=launch_invocation["environment"], source_commit=COMMIT, source_tree_digest=DIGEST,
    )
    forged_cli = copy.deepcopy(result)
    forged_cli["runtime_executions"]["info"] = wrong_cli
    with pytest.raises(ParityError, match="Docker info executable identity mismatch"):
        _authenticated_docker_info(forged_cli, "acceptance")
    wrong_context = execute(
        ["/usr/bin/docker", "info", "--format", "{{json .}}"],
        cwd=tmp_path, evidence_root=tmp_path, execution_id="other-docker-context",
        acceptance_run_id="acceptance", parent_execution_id=result["parent_execution_id"],
        environment={**launch_invocation["environment"], "DOCKER_CONTEXT": "default"}, source_commit=COMMIT, source_tree_digest=DIGEST,
    )
    forged_context = copy.deepcopy(result)
    forged_context["runtime_executions"]["info"] = wrong_context
    with pytest.raises(ParityError, match="Docker info environment mismatch"):
        _authenticated_docker_info(forged_context, "acceptance")
    other_cwd = tmp_path / "other-cwd"
    other_cwd.mkdir()
    wrong_cwd = execute(
        ["/usr/bin/docker", "info", "--format", "{{json .}}"],
        cwd=other_cwd, evidence_root=tmp_path, execution_id="other-docker-cwd",
        acceptance_run_id="acceptance", parent_execution_id=result["parent_execution_id"],
        environment=launch_invocation["environment"], source_commit=COMMIT, source_tree_digest=DIGEST,
    )
    forged_cwd = copy.deepcopy(result)
    forged_cwd["runtime_executions"]["info"] = wrong_cwd
    with pytest.raises(ParityError, match="Docker info cwd mismatch"):
        _authenticated_docker_info(forged_cwd, "acceptance")
    late_info = execute(
        ["/usr/bin/docker", "info", "--format", "{{json .}}"],
        cwd=tmp_path, evidence_root=tmp_path, execution_id="late-docker-info",
        acceptance_run_id="acceptance", parent_execution_id=result["parent_execution_id"],
        environment=launch_invocation["environment"], source_commit=COMMIT, source_tree_digest=DIGEST,
    )
    forged_late = copy.deepcopy(result)
    forged_late["runtime_executions"]["info"] = late_info
    with pytest.raises(ParityError, match="Docker info proof is not pre-launch"):
        _authenticated_docker_info(forged_late, "acceptance")
    forged_info = copy.deepcopy(result)
    forged_info["runtime_identity"]["docker_info"]["SecurityOptions"] = ["name=userns", *forged_info["runtime_identity"]["docker_info"].get("SecurityOptions", [])]
    with pytest.raises(ParityError, match="Docker info identity/output mismatch"):
        _authenticated_docker_info(forged_info, "acceptance")
    forged_namespace = copy.deepcopy(result)
    detached = copy.deepcopy(forged_namespace["namespace_evidence"])
    forged_namespace["namespace_evidence"]["proc_namespaces"] = {**(forged_namespace["namespace_evidence"].get("proc_namespaces") or {}), "user": "user:[forged]"}
    _rewrite_oci_daemon_inspection(forged_namespace, lambda document: document.__setitem__("namespace_evidence", detached))
    with pytest.raises(ParityError, match="OCI namespace evidence snapshot mismatch"):
        _check_oci_runtime_evidence(forged_namespace, "acceptance", {result["runtime_identity"]["docker_cli_path"]})


def _secure_oci_host_config():
    return {
        "NetworkMode": "none", "ReadonlyRootfs": True, "CapDrop": ["ALL"], "Privileged": False,
        "SecurityOpt": ["no-new-privileges"], "PidMode": "private", "IpcMode": "private",
        "UTSMode": "private", "UsernsMode": "private", "CgroupnsMode": "private",
    }


@pytest.mark.parametrize("field,value", [
    ("PidMode", "host"), ("IpcMode", "host"), ("UTSMode", "host"),
    ("UsernsMode", "host"), ("CgroupnsMode", "host"), ("IpcMode", "container:abc"),
])
def test_oci_host_and_shared_namespaces_are_rejected(field, value):
    inspection = {"HostConfig": {**_secure_oci_host_config(), field: value}}
    with pytest.raises(ValueError, match="host/shared namespace mode"):
        _verify_inspected_confinement(inspection)
    with pytest.raises(ParityError, match="host/shared OCI namespace mode"):
        _check_oci_namespace_policy(inspection["HostConfig"])


def test_oci_seccomp_unconfined_is_rejected():
    inspection = {"HostConfig": _secure_oci_host_config()}
    _verify_inspected_confinement(inspection)
    _check_oci_namespace_policy(inspection["HostConfig"])
    inspection["HostConfig"]["SecurityOpt"].append("seccomp=unconfined")
    with pytest.raises(ValueError, match="seccomp=unconfined"):
        _verify_inspected_confinement(inspection)
    with pytest.raises(ParityError, match="seccomp=unconfined"):
        _check_oci_namespace_policy(inspection["HostConfig"])


@pytest.mark.parametrize("field,value,message", [
    ("DeviceRequests", [{"Driver": "cdi", "DeviceIDs": ["nvidia.com/gpu=0"]}], "CDI/device requests"),
    ("Tmpfs", {"/opt/review-hidden": "rw,nosuid,nodev"}, "tmpfs mounts"),
    ("Privileged", True, "privileged mode"),
    ("CapAdd", ["SYS_ADMIN"], "added capabilities"),
    ("SecurityOpt", ["no-new-privileges:false"], "exact enabled no-new-privileges"),
    ("SecurityOpt", ["no-new-privileges:true"], "exact enabled no-new-privileges"),
])
def test_oci_spawn_confinement_rejects_unmodeled_hostconfig_channels(field, value, message):
    inspection = {"HostConfig": {**_secure_oci_host_config(), field: value}}
    with pytest.raises(ValueError, match=message):
        _verify_inspected_confinement(inspection)


def test_default_userns_requires_actual_isolation_or_authenticated_remapping():
    inspection = {"HostConfig": {**_secure_oci_host_config(), "UsernsMode": ""}}
    shared = {"proc_namespaces": {"user": "user:[1]"}, "host_user_namespace": "user:[1]"}
    with pytest.raises(ValueError, match="requires a non-root workload"):
        _verify_inspected_confinement(inspection, shared, False)
    with pytest.raises(ParityError, match="requires a non-root workload"):
        _check_oci_namespace_policy(inspection["HostConfig"], shared, False)
    with pytest.raises(ValueError, match="lacks actual namespace evidence"):
        _verify_inspected_confinement(inspection, None, False)
    isolated = {"proc_namespaces": {"user": "user:[2]"}, "host_user_namespace": "user:[1]"}
    _verify_inspected_confinement(inspection, isolated, False)
    _check_oci_namespace_policy(inspection["HostConfig"], isolated, False)
    _verify_inspected_confinement(inspection, shared, True)
    _verify_inspected_confinement(inspection, None, True)
    _check_oci_namespace_policy(inspection["HostConfig"], shared, True)
    nonroot_inspection = {**inspection, "Config": {"User": "1000:1000"}}
    _verify_inspected_confinement(nonroot_inspection, shared, False)
    _verify_inspected_confinement(nonroot_inspection, None, False)
    _check_oci_namespace_policy(nonroot_inspection["HostConfig"], shared, False, "1000:1000")
    for user in ("0:1000", "0:root", "00:00", "root:1000", "root:daemon", "daemon"):
        root_inspection = {**inspection, "Config": {"User": user}}
        with pytest.raises(ValueError, match="requires a non-root workload"):
            _verify_inspected_confinement(root_inspection, shared, False)
        with pytest.raises(ParityError, match="requires a non-root workload"):
            _check_oci_namespace_policy(root_inspection["HostConfig"], shared, False, user)
    _check_oci_namespace_policy(nonroot_inspection["HostConfig"], shared, False, "0001:0000")
    assert _docker_userns_remapping({"SecurityOptions": ["name=seccomp", "name=userns"]})
    assert not _docker_userns_remapping({"SecurityOptions": ["name=seccomp"]})


def test_buildx_and_classic_builder_commands_enforce_offline_identity(tmp_path):
    context = tmp_path / "context"
    context.mkdir()
    application = context / "deepstream-app"
    application.write_bytes(_static_app_fixture("amd"))
    application.chmod(0o755)
    (context / "Dockerfile").write_text('ARG BASE\nFROM ${BASE} AS final\nCOPY deepstream-app /usr/local/bin/deepstream-app\nENTRYPOINT ["/usr/local/bin/deepstream-app"]\n')
    image_reference = f"parity-buildx:{hashlib.sha256(str(tmp_path).encode()).hexdigest()[:16]}"
    docker_shim = tmp_path / "buildx-shim"
    docker_shim.write_text(
        "#!/usr/bin/python3\n"
        "import os,subprocess,sys\n"
        "if sys.argv[1:3] == ['buildx','build']:\n"
        "    arguments=sys.argv[3:]\n"
        "    output=next(arguments[index+1] for index,value in enumerate(arguments) if value == '--output')\n"
        "    archive=output.split('dest=',1)[1]\n"
        "    definition=next(arguments[index+1] for index,value in enumerate(arguments) if value == '--file')\n"
        "    tag=next(arguments[index+1] for index,value in enumerate(arguments) if value == '--tag')\n"
        "    build_arguments=[item for index,value in enumerate(arguments) if value == '--build-arg' for item in arguments[index:index+2]]\n"
        "    subprocess.run(['/usr/bin/docker','build','--network=none','--pull=false','--file',definition,'--tag',tag,*build_arguments,arguments[-1]],check=True)\n"
        "    subprocess.run(['/usr/bin/docker','save','--output',archive,tag],check=True)\n"
        "    import tarfile,tempfile\n"
        "    from pathlib import Path\n"
        f"    sys.path.insert(0,{str(Path(__file__).resolve().parents[2])!r})\n"
        "    from scripts.rocm_oci_runtime import _prepare_oci_archive_layout\n"
        "    with tempfile.TemporaryDirectory() as temporary:\n"
        "        layout_path=Path(temporary)/'layout'\n"
        "        _prepare_oci_archive_layout(Path(archive),tag,layout_path)\n"
        "        import json\n"
        "        index_path=layout_path/'index.json'\n"
        "        index=json.loads(index_path.read_text())\n"
        "        for manifest in index['manifests']:\n"
        "            manifest.setdefault('annotations',{})['org.opencontainers.image.ref.name']=tag\n"
        "        index_path.write_text(json.dumps(index,sort_keys=True,separators=(',',':')))\n"
        "        with tarfile.open(archive+'.tmp','w') as output:\n"
        "            for path in layout_path.rglob('*'):\n"
        "                output.add(path,arcname=str(path.relative_to(layout_path)),recursive=False)\n"
        "    os.replace(archive+'.tmp',archive)\n"
        "    raise SystemExit(0)\n"
        "if sys.argv[1:3] == ['buildx','inspect']:\n"
        "    print('Name: ' + (sys.argv[3] if len(sys.argv) > 3 else 'default'))\n"
        "    print('Driver: docker')\n"
        "    raise SystemExit(0)\n"
        "os.execv('/usr/bin/docker',['/usr/bin/docker',*sys.argv[1:]])\n"
    )
    docker_shim.chmod(0o755)
    build = build_image(
        context_path=context,
        definition_path=context / "Dockerfile",
        output_archive=tmp_path / "buildx-image.tar",
        output_layout=tmp_path / "buildx-layout",
        evidence_root=tmp_path,
        execution_id="buildx-image",
        acceptance_run_id="acceptance",
        parent_execution_id="driver",
        environment={"PATH": "/usr/bin:/bin"},
        docker=str(docker_shim),
        builder="default",
        target="final",
        image_reference=image_reference,
        build_args={"BASE": "scratch"},
        source_commit=COMMIT,
        source_tree_digest=DIGEST,
    )
    assert build["builder_driver"] == "docker" and build["target"] == "final"
    assert build["target_stage"]["selected"]["alias"] == "final"
    implicit = build_image(
        context_path=context,
        definition_path=context / "Dockerfile",
        output_archive=tmp_path / "implicit-buildx-image.tar",
        output_layout=tmp_path / "implicit-buildx-layout",
        evidence_root=tmp_path,
        execution_id="implicit-buildx-image",
        acceptance_run_id="acceptance",
        parent_execution_id="driver",
        environment={"PATH": "/usr/bin:/bin"},
        docker=str(docker_shim),
        target="final",
        platform="linux/amd64",
        image_reference=image_reference + "-implicit",
        build_args={"BASE": "scratch"},
        source_commit=COMMIT,
        source_tree_digest=DIGEST,
    )
    assert implicit["builder"] is None and implicit["effective_builder"] == "default"
    implicit_execution = validate_execution_record(implicit["execution"], acceptance_run_id="acceptance", parent_execution_id="driver")
    _check_container_build_command(implicit_execution, implicit)
    without_inspection = copy.deepcopy(implicit)
    without_inspection["runtime_executions"].pop("builder_inspect")
    with pytest.raises(ParityError, match="buildx builder inspection missing"):
        _check_container_build_command(implicit_execution, without_inspection)
    definition_text = (context / "Dockerfile").read_text()
    resolved = _final_docker_base("Dockerfile", definition_text, build["build_args"], build["target"])
    source_base = {"category": "container-base", "origin": "base:Dockerfile:${BASE}", "digest": _digest("${BASE}")}
    resolved_record = {
        "image_id": "buildx-image",
        "base_inventory_id": resolved["id"],
        "base_reference_digest": source_base["digest"],
        "resolved_base_inventory_id": resolved["id"],
        "resolved_base_origin": resolved["origin"],
        "resolved_base_reference_digest": _digest({"scratch": True}),
    }
    assert resolved["origin"] == "base:Dockerfile:scratch"
    assert _container_base_selection(resolved_record, source_base, "Dockerfile", definition_text, build["build_args"]) == (resolved["id"], resolved["origin"])
    with pytest.raises(ParityError, match="container ARG-resolved base mismatch"):
        _container_base_selection({**resolved_record, "resolved_base_origin": "base:Dockerfile:${BASE}"}, source_base, "Dockerfile", definition_text, build["build_args"])
    execution = validate_execution_record(build["execution"], acceptance_run_id="acceptance", parent_execution_id="driver")
    _check_container_build_command(execution, build)
    _check_driver_image_evidence(build)
    wrong_inspection = execute(
        ["/usr/bin/python3", "-c", "print('Name: default\\nDriver: docker')"],
        cwd=tmp_path, evidence_root=tmp_path, execution_id="substitute-builder-inspection",
        acceptance_run_id="acceptance", parent_execution_id="driver",
        environment=execution["invocation"]["environment"], source_commit=COMMIT, source_tree_digest=DIGEST,
    )
    substituted_builder = copy.deepcopy(build)
    substituted_builder["runtime_executions"]["builder_inspect"] = wrong_inspection
    with pytest.raises(ParityError, match="buildx builder inspection executable identity mismatch"):
        _check_container_build_command(execution, substituted_builder)
    other_cwd = tmp_path / "builder-cwd"
    other_cwd.mkdir()
    wrong_cwd = execute(
        [str(docker_shim), "buildx", "inspect", "default"], cwd=other_cwd, evidence_root=tmp_path,
        execution_id="other-builder-cwd", acceptance_run_id="acceptance", parent_execution_id="driver",
        environment=execution["invocation"]["environment"], source_commit=COMMIT, source_tree_digest=DIGEST,
    )
    substituted_cwd = copy.deepcopy(build)
    substituted_cwd["runtime_executions"]["builder_inspect"] = wrong_cwd
    with pytest.raises(ParityError, match="buildx builder inspection cwd mismatch"):
        _check_container_build_command(execution, substituted_cwd)
    with pytest.raises(ParityError, match="buildx builder argument mismatch"):
        _check_container_build_command(execution, {**build, "builder": "remote"})
    with pytest.raises(ParityError, match="buildx target argument mismatch"):
        _check_container_build_command(execution, {**build, "target": "other"})
    with pytest.raises(ParityError, match="buildx builder driver is not local"):
        _check_container_build_command(execution, {**build, "builder_driver": "docker-container"})
    wrong_stage = copy.deepcopy(build["target_stage"])
    wrong_stage["selected"]["alias"] = "substituted"
    with pytest.raises(ParityError, match="container target stage provenance mismatch"):
        _check_container_build_command(execution, {**build, "target_stage": wrong_stage})
    wrong_output = copy.deepcopy(execution)
    output_index = wrong_output["invocation"]["argv"].index("--output") + 1
    wrong_output["invocation"]["argv"][output_index] = "type=oci,dest=/tmp/substituted.tar"
    with pytest.raises(ParityError, match="buildx output identity mismatch"):
        _check_container_build_command(wrong_output, build)
    docker = build["runtime_identity"]["docker_cli_path"]
    iid_path = tmp_path / "classic.iid"
    iid_path.write_text(build["image_config_digest"] + "\n")
    classic_build = {
        **build,
        "builder": "docker",
        "image_iid": build["image_config_digest"],
        "iid_path": str(iid_path),
        "iid_digest": "sha256:" + hashlib.sha256(iid_path.read_bytes()).hexdigest(),
    }
    classic_argv = [
        docker, "build", "--network=none", "--pull=false", "--file", build["sealed_definition_path"],
        "--tag", image_reference, "--iidfile", str(iid_path), "--build-arg", "BASE=scratch", build["sealed_context_path"],
    ]
    classic_execution = {"invocation": {**execution["invocation"], "argv": classic_argv}, "terminal": execution["terminal"]}
    archive_mtime = Path(build["oci_archive_path"]).stat().st_mtime_ns
    save_execution = {
        "invocation": {
            "argv": [docker, "save", "--output", build["oci_archive_path"], classic_build["image_iid"]],
            "executable_path": docker,
            "executable_digest": build["runtime_identity"]["docker_cli_digest"],
            "started_monotonic_ns": execution["terminal"]["ended_monotonic_ns"],
            "started_wall_ns": archive_mtime,
        },
        "terminal": {"ended_wall_ns": archive_mtime},
    }
    _check_container_build_command(classic_execution, classic_build, save_execution)
    classic_execution["invocation"]["argv"][2] = "--network=host"
    with pytest.raises(ParityError, match="container build network is not offline"):
        _check_container_build_command(classic_execution, classic_build, save_execution)
    classic_execution["invocation"]["argv"][2] = "--network=none"
    early_save = copy.deepcopy(save_execution)
    early_save["invocation"]["started_monotonic_ns"] = execution["terminal"]["ended_monotonic_ns"] - 1
    with pytest.raises(ParityError, match="classic save started before build completion"):
        _check_container_build_command(classic_execution, classic_build, early_save)
    stale_save = copy.deepcopy(save_execution)
    stale_save["invocation"]["started_wall_ns"] = archive_mtime + 1
    with pytest.raises(ParityError, match="classic archive freshness mismatch"):
        _check_container_build_command(classic_execution, classic_build, stale_save)
    stale_build = copy.deepcopy(execution)
    stale_build["invocation"]["started_wall_ns"] = archive_mtime + 1
    with pytest.raises(ParityError, match="buildx output freshness mismatch"):
        _check_container_build_command(stale_build, build)
    tag_save = copy.deepcopy(save_execution)
    tag_save["invocation"]["argv"][-1] = image_reference
    with pytest.raises(ParityError, match="classic build save command mismatch"):
        _check_container_build_command(classic_execution, classic_build, tag_save)
    with pytest.raises(ParityError, match="classic build IID evidence mismatch"):
        _check_container_build_command(classic_execution, {**classic_build, "image_iid": DIGEST}, save_execution)
    injected = copy.deepcopy(build)
    _insert_container_build_arguments(injected, [
        "--secret", "id=review,src=/tmp/unrecorded-secret", "--ssh", "default",
        "--cache-from", "type=local,src=/tmp/unrecorded-cache",
        "--cache-to", "type=local,dest=/tmp/unrecorded-cache-output",
        "--build-context", "review=/tmp/unrecorded-context",
    ])
    injected_execution = validate_execution_record(
        injected["execution"], acceptance_run_id="acceptance", parent_execution_id="driver",
    )
    with pytest.raises(ParityError, match="unexpected or misordered arguments"):
        _check_container_build_command(injected_execution, injected)


def test_docker_arg_base_selection_is_preserved_and_unresolved_from_fails():
    definition = "ARG BASE\nFROM ${BASE}\n"
    with pytest.raises(ParityError, match="unresolved FROM expansion"):
        _final_docker_base("Dockerfile", definition)
    resolved = _final_docker_base("Dockerfile", definition, {"BASE": "registry.example.invalid/rocm/base:1.0"})
    assert resolved["image"] == "registry.example.invalid/rocm/base:1.0"
    assert resolved["origin"] == "base:Dockerfile:registry.example.invalid/rocm/base:1.0"
    sequential = "ARG BASE=scratch\nFROM ${BASE}\nARG BASE=alpine\n"
    assert _final_docker_base("Dockerfile", sequential)["image"] == "scratch"
    assert _final_docker_base("Dockerfile", sequential, {"BASE": "busybox"})["image"] == "busybox"
    targeted = "FROM scratch AS first\nFROM alpine AS second\nFROM first AS final\n"
    second = _final_docker_base("Dockerfile", targeted, target="second")
    assert second["image"] == "alpine" and second["target_stage"]["selected"]["alias"] == "second"
    final = _final_docker_base("Dockerfile", targeted, target="final")
    assert final["image"] == "scratch" and [stage["image"] for stage in final["target_stage"]["ancestors"]] == ["first", "scratch"]
    with pytest.raises(ParityError, match="unknown Docker target stage"):
        _final_docker_base("Dockerfile", targeted, target="missing")


def test_final_external_base_rejects_same_payload_manifest_layout_substitution(tmp_path):
    references = ["example.invalid/base-a:1", "example.invalid/base-b:1"]
    layouts = [tmp_path / "layout-a", tmp_path / "layout-b"]
    for layout in layouts:
        _nested_zstd_oci_layout(layout)
    index_path = layouts[1] / "index.json"
    index = json.loads(index_path.read_text())
    nested_descriptor = index["manifests"][0]
    nested_path = layouts[1] / "blobs" / "sha256" / nested_descriptor["digest"].removeprefix("sha256:")
    nested = json.loads(nested_path.read_text())
    manifest_descriptor = nested["manifests"][0]
    manifest_path = layouts[1] / "blobs" / "sha256" / manifest_descriptor["digest"].removeprefix("sha256:")
    manifest = json.loads(manifest_path.read_text())
    manifest["annotations"] = {"org.deepstream.test.variant": "second"}
    manifest_bytes = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    manifest_digest = "sha256:" + hashlib.sha256(manifest_bytes).hexdigest()
    (layouts[1] / "blobs" / "sha256" / manifest_digest.removeprefix("sha256:")).write_bytes(manifest_bytes)
    manifest_path.unlink()
    manifest_descriptor.update(digest=manifest_digest, size=len(manifest_bytes))
    nested_bytes = json.dumps(nested, sort_keys=True, separators=(",", ":")).encode()
    nested_digest = "sha256:" + hashlib.sha256(nested_bytes).hexdigest()
    (layouts[1] / "blobs" / "sha256" / nested_digest.removeprefix("sha256:")).write_bytes(nested_bytes)
    nested_path.unlink()
    index["manifests"][0].update(digest=nested_digest, size=len(nested_bytes))
    index_path.write_bytes(json.dumps(index, sort_keys=True, separators=(",", ":")).encode())
    inspections = [inspect_oci_layout(layout) for layout in layouts]
    assert inspections[0]["manifest_digest"] != inspections[1]["manifest_digest"]
    assert inspections[0]["config_digest"] == inspections[1]["config_digest"]
    assert inspections[0]["rootfs_entries"] == inspections[1]["rootfs_entries"]
    build = {"local_base_inputs": [
        {
            "reference": reference, "oci_layout_path": str(layout),
            "image_manifest_digest": inspection["manifest_digest"], "image_config_digest": inspection["config_digest"],
            "diff_ids": inspection["diff_ids"],
        }
        for reference, layout, inspection in zip(references, layouts, inspections, strict=True)
    ]}
    record = {
        "image_id": "child", "base_image_digest": inspections[1]["manifest_digest"],
        "base_oci_layout_path": str(layouts[1]),
    }
    _check_container_resolved_base_input(record, build, references[1], inspections[1])
    substituted = {
        **record, "base_image_digest": inspections[0]["manifest_digest"],
        "base_oci_layout_path": str(layouts[0]),
    }
    with pytest.raises(ParityError, match="resolved base local manifest mismatch"):
        _check_container_resolved_base_input(substituted, build, references[1], inspections[0])
    duplicated = copy.deepcopy(build)
    duplicated["local_base_inputs"].append(copy.deepcopy(duplicated["local_base_inputs"][1]))
    with pytest.raises(ParityError, match="resolved base local proof coverage mismatch"):
        _check_container_resolved_base_input(record, duplicated, references[1], inspections[1])


def test_external_image_arguments_follow_stage_scope_and_heredocs():
    definition = (
        "ARG IMAGE=alpine\n"
        "FROM scratch AS base\n"
        "ARG IMAGE=busybox\n"
        "FROM base AS final\n"
        "COPY --from=$IMAGE /a /b\n"
        "run --mount=type=bind,from=${IMAGE},source=/a,target=/a true\n"
        "RUN echo --mount=type=bind,from=ignored,source=/a,target=/a\n"
    )
    assert docker_external_image_references(definition) == ["busybox"]
    assert docker_external_image_references(definition, {"IMAGE": "override"}) == ["override"]
    heredoc = (
        "FROM scratch\n"
        "RUN <<EOF\n"
        "FROM ignored\n"
        "copy --from=ignored /a /b\n"
        "EOF\n"
        "copy --from=busybox /a /b\n"
    )
    assert docker_external_image_references(heredoc) == ["busybox"]


def test_docker_syntax_preserves_token_and_stage_identity():
    assert docker_external_image_references("# syntax=debian:12\nFROM scratch\n") == ["debian:12"]
    assert docker_external_image_references('{"syntax":"debian:12"}\n') == ["debian:12"]
    assert docker_external_image_references("\ufeff# syntax=debian:12 # comment\nFROM scratch\n") == ["debian:12"]
    assert docker_external_image_references("// syntax=debian:12\nFROM scratch\n") == ["debian:12"]
    assert docker_external_image_references("#!/usr/bin/env dockerfile\n# syntax=debian:12\nFROM scratch\n") == ["debian:12"]
    assert docker_external_image_references("// escape=\\\n// syntax=debian:12\nFROM scratch\n") == ["debian:12"]
    assert docker_external_image_references("# syntax=alpine:3.20\nFROM scratch\n", {"BUILDKIT_SYNTAX": "dockerfile.v0"}) == ["dockerfile.v0"]
    assert docker_external_image_references("# escape=\\\n#!/not-a-shebang\n# syntax=evil.invalid/frontend:1\nFROM scratch\n") == []
    assert docker_external_image_references("FROM scratch\nRUN <<EOF\n# syntax=evil.invalid/frontend:1\nEOF\n") == []
    assert docker_external_image_references("# ordinary comment\n# syntax=evil.invalid/frontend:1\nFROM scratch\n") == []
    assert docker_external_image_references("FROM scratch\n", {"BUILDKIT_SYNTAX": "debian:12"}) == ["debian:12"]
    assert docker_external_image_references("# syntax=alpine:3.20\nFROM scratch\n", {"BUILDKIT_SYNTAX": "debian:12"}) == ["debian:12"]
    quoted_arg = "ARG B=\nARG A='$B'\nARG C=${A:+debian:12}\nFROM ${C:-scratch}\n"
    assert docker_stages(quoted_arg, require_resolved=True)[0]["image"] == "debian:12"
    assert docker_external_image_references(quoted_arg) == ["debian:12"]
    assert docker_stages(quoted_arg.replace("'$B'", "\\$B"), require_resolved=True)[0]["image"] == "debian:12"
    quoted = 'FROM scratch\nRUN echo "<<EOF"\nCOPY --from=busybox /etc/passwd /passwd\nRUN echo done \\\nEOF\n'
    assert docker_external_image_references(quoted) == ["busybox"]
    continued = "FROM scr\\\natch\nCOPY --from=busy\\\nbox /etc/passwd /passwd\n"
    assert docker_external_image_references(continued) == ["busybox"]
    assert docker_stages(continued)[0]["image"] == "scratch"
    assert docker_external_image_references("\ufeffFROM debian:12\n") == ["debian:12"]
    continued_reference = "FROM scratch\nCOPY --from=parity-actual\\\n /usr/local/bin/deepstream-app /deepstream-app\n"
    assert docker_external_image_references(continued_reference) == ["parity-actual"]
    spaced = "FROM scratch\nCOPY --from=busybox \\\n/etc/passwd /passwd\n"
    assert docker_external_image_references(spaced) == ["busybox"]
    mixed_case = "FROM scratch AS Base\nFROM base AS final\nCOPY --from=BASE /a /b\n"
    assert docker_external_image_references(mixed_case) == []
    assert docker_target_stage(mixed_case)["ancestors"][-1]["image"] == "scratch"
    assert docker_target_stage(mixed_case, target="BASE")["selected"]["alias"] == "Base"
    assert docker_stages('ARG BASE="busybox"\nFROM $BASE\n')[0]["image"] == "busybox"
    empty = "ARG BASE=\nFROM ${BASE:-scratch}\n"
    assert docker_stages(empty)[0]["image"] == "scratch"
    assert docker_stages(empty, {"BASE": ""})[0]["image"] == "scratch"
    assert docker_stages("ARG BASE=busybox\nFROM ${BASE:+scratch}\n")[0]["image"] == "scratch"
    escaped = "FROM debian:12 AS first\nRUN <<" + "\\" + "EOF\nFROM scratch AS mam\nEOF\nFROM debian:12 AS final\nCOPY --from=mam /etc/hostname /hostname\n"
    assert docker_external_image_references(escaped) == ["debian:12", "mam"]
    punctuated = "FROM scratch\nRUN <<EOF.END\nFROM ignored\nEOF.END\nCOPY --from=busybox /a /b\n"
    assert docker_external_image_references(punctuated) == ["busybox"]
    arithmetic = "FROM debian:12\nRUN echo $((1<<2))\nRUN echo $[1<<2]\nCOPY --from=busybox /a /b\n"
    assert docker_external_image_references(arithmetic) == ["debian:12", "busybox"]
    parenthesized = "FROM busybox\nRUN <<EOF(foo)\nEOF() { :; }\nFROM() { :; }\nEOF\nFROM scratch AS base\nEOF(foo)\nFROM base\n"
    assert docker_external_image_references(parenthesized) == ["busybox", "base"]
    substitution = "FROM scratch\nRUN echo $(printf<<RUN)\nFROM mam\nRUN\n"
    assert docker_external_image_references(substitution) == ["mam"]
    static_dollar = "FROM scratch\nRUN <<'$EOF'\n$EOF\nCOPY --from=busybox /a /b\n"
    assert docker_external_image_references(static_dollar) == ["busybox"]
    escaped_quote = "FROM scratch\nRUN <<\"EO\\\\F\"\nEO\\F\nCOPY --from=busybox /a /b\n"
    assert docker_external_image_references(escaped_quote) == ["busybox"]
    ordinary_escape = 'FROM scratch\nRUN <<"EO\\F"\npayload\nEO\\F\nCOPY --from=busybox /a /b\n'
    assert docker_external_image_references(ordinary_escape) == ["busybox"]
    nested_suffix = "ARG OTHER=evil.invalid/example:1\nARG OTHERatch=scratch\nARG BASE=\nFROM ${BASE:-${OTHER}atch}\n"
    assert docker_stages(nested_suffix, require_resolved=True)[0]["image"] == "evil.invalid/example:1atch"
    assert docker_external_image_references(nested_suffix) == ["evil.invalid/example:1atch"]
    literal_double = 'FROM scratch\nRUN <<"$"\necho hi\n$\nCOPY --from=busybox /a /b\n'
    literal_unquoted = 'FROM scratch\nRUN <<$\necho hi\n$\nCOPY --from=busybox /a /b\n'
    assert docker_external_image_references(literal_double) == ["busybox"]
    assert docker_external_image_references(literal_unquoted) == ["busybox"]
    parameter_word = "FROM busybox\nRUN echo ${X:-<<RUN }\nCOPY --from=debian:12 /etc/os-release /os-release\nRUN\n"
    assert docker_external_image_references(parameter_word) == ["busybox", "debian:12"]
    bare_brace = "FROM scratch\nRUN echo ${X:-{} <<BODY}\nFROM scratch AS busybox\nBODY}\nCOPY --from=busybox /bin/sh /sh\n"
    assert docker_external_image_references(bare_brace) == ["busybox"]
    declaration_time = "ARG B=debian:12\nARG A=$$$B\nARG B=scratch\nFROM $A\n"
    assert docker_stages(declaration_time, require_resolved=True)[0]["image"] == "debian:12"
    assert docker_external_image_references(declaration_time) == ["debian:12"]
    assert docker_external_image_references("FROM scratch\nARG UNUSED=$MISSING\n") == []
    assert docker_stages("ARG A=$UNSET\nFROM ${A:-scratch}\n", require_resolved=True)[0]["image"] == "scratch"
    nested_default = "ARG C=debian:12\nARG B=\nARG A=${B:-$C}\nARG C=scratch\nFROM $A\n"
    assert docker_stages(nested_default, require_resolved=True)[0]["image"] == "debian:12"
    assert docker_external_image_references(nested_default) == ["debian:12"]
    assert docker_stages("ARG A\nFROM ${A:+scratch}\n", {"A": "$UNSET"}, require_resolved=True)[0]["image"] == "scratch"
    assert docker_stages("ARG A=default\nFROM ${A:+scratch}\n", {"A": "$UNSET"}, require_resolved=True)[0]["image"] == "scratch"
    cli_nested = "ARG A=default\nARG B=${A:+debian:12}\nFROM ${B:-scratch}\n"
    assert docker_stages(cli_nested, {"A": "$UNSET"}, require_resolved=True)[0]["image"] == "debian:12"
    assert docker_external_image_references(cli_nested, {"A": "$UNSET"}) == ["debian:12"]
    cli_substituted = "ARG A=default\nARG B=$A\nARG C=${B:+debian:12}\nFROM ${C:-scratch}\n"
    assert docker_stages(cli_substituted, {"A": "$UNSET"}, require_resolved=True)[0]["image"] == "debian:12"
    assert docker_external_image_references(cli_substituted, {"A": "$UNSET"}) == ["debian:12"]
    stage_scope = "ARG BASE=scratch\nFROM scratch\nARG FINAL=${BASE:-fallback}\nENV RESULT=$FINAL\n"
    assert docker_stages(stage_scope)[0]["final_arguments"]["FINAL"] == "fallback"
    assert docker_stages(stage_scope, {"BASE": "scratch"})[0]["final_arguments"]["FINAL"] == "fallback"
    redeclared = stage_scope.replace("ARG FINAL", "ARG BASE\nARG FINAL")
    assert docker_stages(redeclared)[0]["final_arguments"]["FINAL"] == "scratch"
    operand_scope = "FROM scratch\nARG EXT=debian:12\nCOPY --from=$EXT /a /b\nARG EXT=alpine:3.20\n"
    assert docker_external_image_references(operand_scope) == ["debian:12"]
    assert docker_stages("ARG BASE=scratch\nFROM ${BASE:-{}\n", require_resolved=True)[0]["image"] == "scratch"
    assert docker_stages("FROM $$busybox\n", require_resolved=True)[0]["image"] == "busybox"
    assert docker_external_image_references("FROM scratch\nCOPY --from=$$busybox /a /b\n") == ["busybox"]
    nested = "ARG OTHER=debian:12\nARG BASE=\nFROM ${BASE:-$OTHER}\n"
    assert docker_stages(nested, require_resolved=True)[0]["image"] == "debian:12"
    assert docker_stages(nested.replace("$OTHER", "${OTHER}"), require_resolved=True)[0]["image"] == "debian:12"


@pytest.mark.parametrize("terminator", ["\\" * 2, "\\" * 3, "\\\v"])
def test_docker_buildkit_non_continuations_preserve_external_image_census(terminator):
    definition = f"FROM scratch\nRUN echo ok{terminator}\nCOPY --from=parity-actual /a /b\n"
    assert docker_external_image_references(definition) == ["parity-actual"]
    assert [instruction for _, instruction, _ in oci_runtime_module.docker_logical_instructions(definition)] == ["FROM", "RUN", "COPY"]


def test_docker_buildkit_continuation_allows_only_spaces_and_tabs_after_escape():
    definition = "FROM scratch\nCOPY --from=parity-actual\\ \t\n /a /b\n"
    assert docker_external_image_references(definition) == ["parity-actual"]
    backtick = "# escape=`\nFROM scratch\nCOPY --from=parity-actual` \t\n /a /b\n"
    assert docker_external_image_references(backtick) == ["parity-actual"]


@pytest.mark.parametrize("prefix", ["FROM scratch\n", "# ordinary comment\n", "\n"])
def test_docker_late_escape_directive_cannot_hide_external_copy(prefix):
    definition = prefix + "# escape=`\nFROM scratch\nRUN echo ok # `\nCOPY --from=registry.invalid/hidden:latest /a /b\n"
    assert docker_external_image_references(definition) == ["registry.invalid/hidden:latest"]
    assert [instruction for _, instruction, _ in oci_runtime_module.docker_logical_instructions(definition)][-2:] == ["RUN", "COPY"]


@pytest.mark.parametrize("prefix", ["\ufeff", "#!/usr/bin/env dockerfile\n", "\ufeff#!/usr/bin/env dockerfile\n"])
def test_docker_initial_escape_directive_preserves_bom_and_shebang(prefix):
    definition = prefix + "# escape=`\nFROM scratch\nCOPY --from=parity-actual` \t\n /a /b\n"
    assert docker_external_image_references(definition) == ["parity-actual"]


def test_sealed_build_context_preserves_hardlinks(tmp_path):
    context = tmp_path / "source-context"
    context.mkdir()
    (context / "first").write_text("payload")
    os.link(context / "first", context / "second")
    _, sealed = oci_runtime_module._seal_build_context(context, tmp_path, "sealed-hardlinks")
    assert (sealed / "first").stat().st_ino == (sealed / "second").stat().st_ino
    assert _tree_identity(sealed) == _tree_identity(context)


def test_docker_definition_pins_every_external_image_operand():
    first = "deepstream-rocm-evidence-base:" + "a" * 64
    second = "deepstream-rocm-evidence-base:" + "b" * 64
    definition = (
        "# syntax=frontend:1\n"
        "FROM base:tag AS local\n"
        "FROM scratch AS final\n"
        "COPY --from=base:tag /a /b\n"
        "COPY --from=local /local /preserved\n"
        "RUN --mount=type=bind,from=other:tag,source=/x,target=/x echo $HOME\n"
        "RUN <<EOF\n"
        "COPY --from=base:tag /heredoc /unchanged\n"
        "EOF\n"
    )
    entries = [
        {"reference": "frontend:1", "image_manifest_digest": "sha256:" + "a" * 64},
        {"reference": "base:tag", "image_manifest_digest": "sha256:" + "a" * 64},
        {"reference": "other:tag", "image_manifest_digest": "sha256:" + "b" * 64},
    ]
    pinned, arguments = docker_pin_build_definition(definition, {}, entries)
    assert arguments == {}
    assert "# syntax=" + first in pinned
    assert "FROM " + first + " AS local" in pinned
    assert "COPY --from=" + first + " /a /b" in pinned
    assert "COPY --from=local /local /preserved" in pinned
    assert "from=" + second + ",source=/x,target=/x echo $HOME" in pinned
    assert "COPY --from=base:tag /heredoc /unchanged" in pinned
    assert docker_external_image_references(pinned) == [first, second]


@pytest.mark.parametrize("kind", ["json", "build-arg", "bom-arg-continuation"])
def test_docker_definition_pins_frontend_and_continued_arg_inputs(kind):
    manifest = "sha256:" + "a" * 64
    alias = "deepstream-rocm-evidence-base:" + "a" * 64
    entries = [{"reference": "frontend:1" if kind != "bom-arg-continuation" else "base:tag", "image_manifest_digest": manifest}]
    if kind == "json":
        definition = '{"syntax":"frontend:1"}\n'
        build_args = {}
    elif kind == "build-arg":
        definition = "# syntax=ignored:1\nFROM scratch\n"
        build_args = {"BUILDKIT_SYNTAX": "frontend:1"}
    else:
        definition = "\ufeffARG BASE=base:tag\nFROM ${BASE}\nCOPY --from=base:\\\ntag /a /b\n"
        build_args = {}
    pinned, arguments = docker_pin_build_definition(definition, build_args, entries)
    if kind == "json":
        assert json.loads(pinned.splitlines()[0])["syntax"] == alias
    elif kind == "build-arg":
        assert arguments == {"BUILDKIT_SYNTAX": alias}
    else:
        assert pinned.startswith("\ufeffARG BASE=base:tag\nFROM " + alias + "\n")
        assert "COPY --from=" + alias + " /a /b" in pinned
    assert docker_external_image_references(pinned, arguments) == [alias]


@pytest.mark.parametrize("channel", ["cache", "secret", "ssh", "tmpfs"])
@pytest.mark.parametrize("driver", ["buildx", "classic"])
def test_unproved_run_mount_channels_fail_before_docker_execution(tmp_path, monkeypatch, driver, channel):
    context = tmp_path / "context"
    context.mkdir()
    (context / "Dockerfile").write_text(f"FROM scratch\nRUN --mount=type={channel},target=/unproved true\n")
    calls = []
    monkeypatch.setattr(oci_runtime_module, "_invoke", lambda *args, **kwargs: calls.append((args, kwargs)))
    function = build_image if driver == "buildx" else build_image_classic
    with pytest.raises(ValueError, match="unmodeled RUN mount input channel"):
        function(
            context_path=context, definition_path=context / "Dockerfile",
            output_archive=tmp_path / f"{driver}-{channel}.tar", output_layout=tmp_path / f"{driver}-{channel}-layout",
            evidence_root=tmp_path, execution_id=f"{driver}-{channel}-mount", acceptance_run_id="acceptance",
            parent_execution_id="driver", environment={"PATH": "/usr/bin:/bin"},
            source_commit=COMMIT, source_tree_digest=DIGEST,
        )
    assert calls == []
    assert docker_external_image_references("FROM scratch\nRUN --mount=target=/context true\n") == []
    assert docker_external_image_references("FROM scratch\nRUN --mount=type=bind,from=scratch,source=/x,target=/x true\n") == []


@pytest.mark.parametrize("path_key", ["definition_path", "sealed_definition_path"])
def test_driver_image_rejects_forged_cache_mount_definitions(tmp_path, path_key):
    build = _driver_image_evidence_fixture(tmp_path)
    Path(build[path_key]).write_text("FROM scratch\nRUN --mount=type=cache,target=/unproved true\n")
    with pytest.raises(ParityError, match="unmodeled RUN mount input channel"):
        _check_driver_image_evidence(build)


@pytest.mark.parametrize("driver", ["buildx", "classic"])
def test_external_images_remain_pinned_when_tag_changes_before_build(tmp_path, monkeypatch, driver):
    reference = f"parity-retag-{driver}:{hashlib.sha256(str(tmp_path).encode()).hexdigest()[:16]}"

    def make_base(label, marker, image_reference):
        context = tmp_path / f"{driver}-{label}-context"
        context.mkdir()
        (context / "marker").write_text(marker)
        application = context / "deepstream-app"
        application.write_bytes(_static_app_fixture("amd"))
        application.chmod(0o755)
        (context / "Dockerfile").write_text("FROM scratch\nCOPY . /\n")
        return build_image_classic(
            context_path=context, definition_path=context / "Dockerfile",
            output_archive=tmp_path / f"{driver}-{label}.tar", output_layout=tmp_path / f"{driver}-{label}-layout",
            evidence_root=tmp_path, execution_id=f"{driver}-{label}-base", acceptance_run_id="acceptance",
            parent_execution_id="driver", environment={"PATH": "/usr/bin:/bin"},
            image_reference=image_reference, image_id=f"{driver}-{label}", source_commit=COMMIT, source_tree_digest=DIGEST,
        )

    first = make_base("first", "proved-first\n", reference)
    second = make_base("second", "substituted-second\n", reference + "-second")
    context = tmp_path / f"{driver}-child-context"
    context.mkdir()
    definition_text = (
        f"FROM {reference}\n"
        f"COPY --from={reference} /marker /copied-marker\n"
        f"RUN --mount=type=bind,from={reference},source=/marker,target=/mounted-marker [\"/deepstream-app\"]\n"
    )
    (context / "Dockerfile").write_text(definition_text)
    original_invoke = oci_runtime_module._invoke
    captured = {}

    def retag_and_interrupt(argv, **kwargs):
        is_build = argv[1:2] == ["build"] or argv[1:3] == ["buildx", "build"]
        if not is_build:
            return original_invoke(argv, **kwargs)
        subprocess.run(["/usr/bin/docker", "tag", second["image_config_digest"], reference], check=True, capture_output=True)
        captured["argv"] = list(argv)
        raise RuntimeError("deterministic retag build interrupt")

    monkeypatch.setattr(oci_runtime_module, "_invoke", retag_and_interrupt)
    function = build_image if driver == "buildx" else build_image_classic
    options = {
        "context_path": context, "definition_path": context / "Dockerfile",
        "output_archive": tmp_path / f"{driver}-retag-child.tar", "output_layout": tmp_path / f"{driver}-retag-child-layout",
        "evidence_root": tmp_path, "execution_id": f"{driver}-retag-child", "acceptance_run_id": "acceptance",
        "parent_execution_id": "driver", "environment": {"PATH": "/usr/bin:/bin"},
        "image_reference": reference + "-child", "local_base_layouts": {reference: Path(first["oci_layout_path"])},
        "source_commit": COMMIT, "source_tree_digest": DIGEST,
    }
    if driver == "classic":
        options["image_id"] = f"{driver}-retag-child"
    with pytest.raises(RuntimeError, match="deterministic retag build interrupt"):
        function(**options)

    argv = captured["argv"]
    sealed_definition = Path(argv[argv.index("--file") + 1])
    sealed_text = sealed_definition.read_text()
    expected_text, expected_args = docker_pin_build_definition(
        definition_text, {}, [{"reference": reference, "image_manifest_digest": first["image_manifest_digest"]}],
    )
    build_reference = f"deepstream-rocm-evidence-base:{first['image_manifest_digest'].removeprefix('sha256:')}"
    assert sealed_text == expected_text
    assert expected_args == {}
    assert sealed_text.count(build_reference) == 3
    assert reference not in sealed_text and second["image_manifest_digest"] not in sealed_text
    assert sealed_definition != context / "Dockerfile"
    assert _tree_identity(Path(argv[-1]))[0] == _tree_identity(context)[0]
    inspection = json.loads(subprocess.run(
        ["/usr/bin/docker", "image", "inspect", "--format", "{{json .Id}}", reference],
        check=True, capture_output=True, text=True,
    ).stdout)
    assert inspection == second["image_config_digest"]


@pytest.mark.parametrize("kind", ["copy", "run"])
def test_sealed_external_operand_builds_preserve_hybrid_identity(tmp_path, kind):
    reference = f"parity-{kind}-hybrid:{hashlib.sha256(str(tmp_path).encode()).hexdigest()[:16]}"
    context = tmp_path / "base-context"
    context.mkdir()
    (context / "marker").write_text("proved-payload\n")
    application = context / "deepstream-app"
    application.write_bytes(_static_app_fixture("amd"))
    application.chmod(0o755)
    (context / "Dockerfile").write_text("FROM scratch\nCOPY . /\n")
    base = build_image_classic(
        context_path=context, definition_path=context / "Dockerfile",
        output_archive=tmp_path / "base.tar", output_layout=tmp_path / "base-layout",
        evidence_root=tmp_path, execution_id=f"{kind}-hybrid-base", acceptance_run_id="acceptance",
        parent_execution_id="driver", environment={"PATH": "/usr/bin:/bin"},
        image_reference=reference, image_id=f"{kind}-hybrid-base", source_commit=COMMIT, source_tree_digest=DIGEST,
    )
    second = reference + "-second"
    subprocess.run(["/usr/bin/docker", "tag", reference, second], check=True, capture_output=True)
    child = tmp_path / "child-context"
    child.mkdir()
    operand = (
        f"COPY --from={second} /marker /copied-marker"
        if kind == "copy"
        else f"RUN --mount=type=bind,from={second},source=/marker,target=/mounted-marker [\"/deepstream-app\"]"
    )
    (child / "Dockerfile").write_text(f"FROM {reference}\n{operand}\n")
    record = build_image_classic(
        context_path=child, definition_path=child / "Dockerfile",
        output_archive=tmp_path / f"{kind}.tar", output_layout=tmp_path / f"{kind}-layout",
        evidence_root=tmp_path, execution_id=f"{kind}-hybrid-child", acceptance_run_id="acceptance",
        parent_execution_id="driver", environment={"PATH": "/usr/bin:/bin"},
        image_reference=reference + "-child", image_id=f"{kind}-hybrid-child",
        local_base_layouts={reference: Path(base["oci_layout_path"]), second: Path(base["oci_layout_path"])},
        source_commit=COMMIT, source_tree_digest=DIGEST,
    )
    assert record["archive_inspection"]["archive_format"] == "hybrid"
    compatibility_kinds = {entry["kind"] for entry in record["archive_inspection"]["docker_archive"]["legacy_blobs"]}
    assert "legacy-docker-scratch-config" in compatibility_kinds
    assert "legacy-docker-config" in compatibility_kinds
    inspection = inspect_oci_layout(
        Path(record["oci_layout_path"]), expected_image_id=record["image_id"],
        expected_manifest_digest=record["image_manifest_digest"],
    )
    assert inspection["config_digest"] == record["image_config_digest"]
    assert inspection["diff_ids"] == record["diff_ids"]
    entries = {entry["path"]: entry for entry in inspection["rootfs_entries"]}
    assert entries["marker"]["digest"] == "sha256:" + hashlib.sha256(b"proved-payload\n").hexdigest()
    if kind == "copy":
        assert entries["copied-marker"]["digest"] == entries["marker"]["digest"]
    execution = validate_execution_record(record["execution"], acceptance_run_id="acceptance", parent_execution_id="driver")
    _check_container_base_inputs(record, execution)
    _check_driver_image_evidence(record)


@pytest.mark.parametrize("mode", ["orphan", "missing-parent"])
def test_hybrid_rejects_unbound_legacy_config_ancestry(tmp_path, mode):
    blobs = tmp_path / "blobs" / "sha256"
    blobs.mkdir(parents=True)
    (tmp_path / "index.json").write_text('{"schemaVersion":2,"manifests":[]}')
    scratch = {
        "container_config": {}, "created": "1969-12-31T16:00:00-08:00",
        "id": "scratch-parent", "os": "linux",
    }
    regular = {
        "architecture": "amd64", "config": {}, "container_config": {},
        "created": "2027-01-01T00:00:00Z", "id": "child", "os": "linux",
        "parent": "missing-parent",
    }
    document = scratch if mode == "orphan" else regular
    encoded = json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
    digest = "sha256:" + hashlib.sha256(encoded).hexdigest()
    (blobs / digest.removeprefix("sha256:")).write_bytes(encoded)
    expected = "unreferenced empty Docker scratch config" if mode == "orphan" else "missing legacy Docker parent config"
    with pytest.raises(ValueError, match=expected):
        oci_runtime_module._discard_docker_legacy_blobs(tmp_path, [])


def test_classic_selective_copy_payload_does_not_require_dockerfile(tmp_path):
    context = tmp_path / "context"
    context.mkdir()
    application = context / "deepstream-app"
    application.write_bytes(_static_app_fixture("amd"))
    application.chmod(0o755)
    (context / "Dockerfile").write_text('FROM scratch\nCOPY deepstream-app /usr/local/bin/deepstream-app\nENTRYPOINT ["/usr/local/bin/deepstream-app"]\n')
    build = build_image_classic(
        context_path=context,
        definition_path=context / "Dockerfile",
        output_archive=tmp_path / "image.tar",
        output_layout=tmp_path / "layout",
        evidence_root=tmp_path,
        execution_id="classic-selective",
        acceptance_run_id="acceptance",
        parent_execution_id="driver",
        environment={"PATH": "/usr/bin:/bin"},
        image_reference=f"parity-classic-selective:{hashlib.sha256(str(tmp_path).encode()).hexdigest()[:16]}",
        image_id="classic-selective",
        source_commit=COMMIT,
        source_tree_digest=DIGEST,
    )
    assert build["image_iid"] == build["image_config_digest"]
    assert build["image_id"] == "classic-selective"
    assert build["archive_inspection"]["inspection"]["image_id"] == "classic-selective"
    assert build["runtime_executions"]["save"]["invocation_path"]
    save_invocation = json.loads(Path(build["runtime_executions"]["save"]["invocation_path"]).read_text())
    assert save_invocation["argv"][-1] == build["image_iid"]
    digest = "sha256:" + hashlib.sha256(application.read_bytes()).hexdigest()
    inspection = inspect_oci_layout(
        build["oci_layout_path"],
        expected_image_id="classic-selective",
        expected_manifest_digest=build["image_manifest_digest"],
        expected_payload={"usr/local/bin/deepstream-app": digest},
    )
    assert not inspection["payload_closure"]["unexpected_elfs"]
    _check_oci_archive_evidence({
        "execution": {"execution_id": build["execution_id"], "acceptance_run_id": "acceptance"},
        "archive_inspection": build["archive_inspection"],
        "image_archive": {"path": build["oci_archive_path"], "digest": build["oci_archive_digest"]},
        "image_manifest_digest": build["image_manifest_digest"],
        "image_config_digest": build["image_config_digest"],
        "layer_digests": build["layer_digests"],
        "diff_ids": build["diff_ids"],
        "image_reference": build["image_reference"],
    })
    with pytest.raises(ValueError, match="selected image reference"):
        _prepare_oci_archive_layout(Path(build["oci_archive_path"]), "parity-classic-selective:substituted", tmp_path / "wrong-tag-layout")


def test_json_frontend_directive_requires_local_proof(tmp_path):
    context = tmp_path / "context"
    context.mkdir()
    application = context / "deepstream-app"
    application.write_bytes(_static_app_fixture("amd"))
    application.chmod(0o755)
    (context / "Dockerfile").write_text('\n  {\n    "syntax": "debian:12"\n  }\n')
    assert docker_syntax_references('\n  {"syntax":"registry.invalid/frontend:1"}\n') == ["registry.invalid/frontend:1"]
    assert docker_syntax_references('#!/usr/bin/env dockerfile\n\t{"syntax":"registry.invalid/frontend:2"}\n') == ["registry.invalid/frontend:2"]
    with pytest.raises(ValueError, match="invalid JSON frontend directive"):
        docker_syntax_references('{"syntax":"debian:12"}\nFROM scratch\n')
    with pytest.raises(ValueError, match="local base layout coverage mismatch"):
        build_image_classic(
            context_path=context,
            definition_path=context / "Dockerfile",
            output_archive=tmp_path / "image.tar",
            output_layout=tmp_path / "layout",
            evidence_root=tmp_path,
            execution_id="json-frontend-proof",
            acceptance_run_id="acceptance",
            parent_execution_id="driver",
            environment={"PATH": "/usr/bin:/bin"},
            image_reference="parity-json-frontend:probe",
            image_id="json-frontend",
            local_base_layouts={},
            source_commit=COMMIT,
            source_tree_digest=DIGEST,
        )


def _local_base_loader_cache_build(root):
    layout = root / "layout"
    _, config_digest, _, _ = _nested_zstd_oci_layout(layout, ({"path": "etc/ld.so.cache", "content": Path("/etc/ld.so.cache").read_bytes()},))
    diff_ids = json.loads((layout / "blobs" / "sha256" / config_digest.removeprefix("sha256:")).read_text())["rootfs"]["diff_ids"]
    reference = "example/nested:latest"
    docker = root / "docker"
    docker.write_text("#!/usr/bin/python3\nimport json\nprint(json.dumps(" + repr({"Id": config_digest, "RootFS": {"Layers": diff_ids}}) + "))\n")
    docker.chmod(0o755)
    definition = root / "Dockerfile"
    definition.write_text(f"FROM {reference}\n")
    common = {
        "cwd": root, "evidence_root": root, "acceptance_run_id": "acceptance", "parent_execution_id": "driver",
        "environment": {"PATH": "/usr/bin:/bin"}, "source_commit": COMMIT, "source_tree_digest": DIGEST,
    }
    entries, executions = oci_runtime_module._prove_local_base_layouts(
        definition=definition, build_args={}, local_base_layouts={reference: layout}, docker=str(docker),
        execution_id="local-base-proof", runtime_identity={}, **common,
    )
    build_record = execute([str(docker), "build"], execution_id="local-base-proof-build", **common)
    build = {
        "definition_path": str(definition), "build_args": {}, "local_base_inputs": entries,
        "image_reference": "child", "runtime_identity": {
            "docker_cli_path": str(docker), "docker_cli_digest": "sha256:" + hashlib.sha256(docker.read_bytes()).hexdigest(),
        },
        "parent_execution_id": "driver", "acceptance_run_id": "acceptance", "runtime_executions": executions,
    }
    evidence = validate_execution_record(build_record, acceptance_run_id="acceptance", parent_execution_id="driver")
    return build, evidence, build_record


def test_local_base_loader_cache_execution_is_censused_and_bound(tmp_path):
    build, evidence, build_record = _local_base_loader_cache_build(tmp_path)
    entry = build["local_base_inputs"][0]
    cache = entry["loader_cache"]
    assert entry["loader_cache_present"] is True
    assert cache["execution"]["execution_id"] == "local-base-proof-base-0-layout"
    assert build["runtime_executions"]["base_loader_cache_0"] == cache["execution"]
    _check_container_base_inputs(build, evidence)
    recorded_ids = {record["execution_id"] for record in build["runtime_executions"].values()} | {build_record["execution_id"]}
    envelope_ids = {json.loads(path.read_text())["execution_id"] for path in tmp_path.glob("*.invocation.json")}
    assert envelope_ids == recorded_ids


def test_local_base_pin_execution_requires_census_record(tmp_path):
    build, evidence, _ = _local_base_loader_cache_build(tmp_path)
    build["runtime_executions"].pop("base_pin_0")
    with pytest.raises(ParityError, match="local base pin census binding mismatch"):
        _check_container_base_inputs(build, evidence)


def test_local_base_loader_cache_requires_census_record(tmp_path):
    build, evidence, _ = _local_base_loader_cache_build(tmp_path)
    build["runtime_executions"].pop("base_loader_cache_0")
    with pytest.raises(ParityError, match="local base loader-cache census binding mismatch"):
        _check_container_base_inputs(build, evidence)


@pytest.mark.parametrize("failure", ["parent", "source", "timing"])
def test_local_base_loader_cache_rejects_unbound_or_late_execution(tmp_path, failure):
    build, evidence, _ = _local_base_loader_cache_build(tmp_path)
    entry = build["local_base_inputs"][0]
    cache = entry["loader_cache"]
    original_invocation = json.loads(Path(cache["execution"]["invocation_path"]).read_text())
    parent = "other" if failure == "parent" else "driver"
    source_commit = None if failure == "source" else COMMIT
    source_tree_digest = None if failure == "source" else DIGEST
    replacement = execute(
        original_invocation["argv"], cwd=tmp_path, evidence_root=tmp_path, execution_id=f"local-base-cache-{failure}",
        acceptance_run_id="acceptance", parent_execution_id=parent, environment={"PATH": "/usr/bin:/bin"},
        source_commit=source_commit, source_tree_digest=source_tree_digest,
    )
    cache["execution"] = replacement
    build["runtime_executions"]["base_loader_cache_0"] = replacement
    expected = {
        "parent": "invalid execution evidence",
        "source": "local base loader-cache source identity mismatch",
        "timing": "local base loader-cache proof is not pre-inspection",
    }[failure]
    with pytest.raises(ParityError, match=expected):
        _check_container_base_inputs(build, evidence)


def test_non_scratch_classic_build_requires_local_base_proof(tmp_path):
    base_context = tmp_path / "base-context"
    base_context.mkdir()
    application = base_context / "deepstream-app"
    application.write_bytes(_static_app_fixture("amd"))
    application.chmod(0o755)
    base_reference = f"parity-local-base:{hashlib.sha256(str(tmp_path).encode()).hexdigest()[:16]}"
    (base_context / "Dockerfile").write_text("FROM scratch\nCOPY deepstream-app /usr/local/bin/deepstream-app\n")
    base = build_image_classic(
        context_path=base_context,
        definition_path=base_context / "Dockerfile",
        output_archive=tmp_path / "base.tar",
        output_layout=tmp_path / "base-layout",
        evidence_root=tmp_path,
        execution_id="local-base-build",
        acceptance_run_id="acceptance",
        parent_execution_id="driver",
        environment={"PATH": "/usr/bin:/bin"},
        image_reference=base_reference,
        image_id="local-base",
        source_commit=COMMIT,
        source_tree_digest=DIGEST,
    )
    second_reference = base_reference + "-copy"
    subprocess.run(["/usr/bin/docker", "tag", base_reference, second_reference], check=True, capture_output=True)
    child_context = tmp_path / "child-context"
    child_context.mkdir()
    (child_context / "Dockerfile").write_text(f"FROM {base_reference}\n")
    copy_flag = f"--from={second_reference}"
    split = len(copy_flag) // 2
    mount_definition = (
        f"from {base_reference}\n"
        f"copy {copy_flag[:split]}\\\n{copy_flag[split:]} /usr/local/bin/deepstream-app /usr/local/bin/deepstream-app-copy\n"
        f"run --mount=type=bind,from={second_reference},source=/usr/local/bin,target=/mnt [\"/mnt/deepstream-app\"]\n"
    )
    assert docker_external_image_references(mount_definition) == [base_reference, second_reference]
    child_reference = f"parity-local-child:{hashlib.sha256(str(tmp_path).encode()).hexdigest()[:16]}"
    inspection_variants = {}
    for label, environment, cwd in (
        ("environment", {"PATH": "/usr/bin:/bin", "DOCKER_CONTEXT": "default"}, child_context),
        ("cwd", {"PATH": "/usr/bin:/bin"}, tmp_path),
    ):
        inspection_variants[label] = execute(
            [base["runtime_identity"]["docker_cli_path"], "image", "inspect", "--format", "{{json .}}", base_reference],
            cwd=cwd, evidence_root=tmp_path, execution_id=f"local-child-{label}-inspection",
            acceptance_run_id="acceptance", parent_execution_id="driver", environment=environment,
            source_commit=COMMIT, source_tree_digest=DIGEST,
        )
    child = build_image_classic(
        context_path=child_context,
        definition_path=child_context / "Dockerfile",
        output_archive=tmp_path / "child.tar",
        output_layout=tmp_path / "child-layout",
        evidence_root=tmp_path,
        execution_id="local-child-build",
        acceptance_run_id="acceptance",
        parent_execution_id="driver",
        environment={"PATH": "/usr/bin:/bin"},
        image_reference=child_reference,
        image_id="local-child",
        local_base_layouts={base_reference: Path(base["oci_layout_path"])},
        source_commit=COMMIT,
        source_tree_digest=DIGEST,
    )
    assert child["archive_inspection"]["inspection"]["image_id"] == "local-child"
    assert len(child["local_base_inputs"]) == 1
    execution = validate_execution_record(child["execution"], acceptance_run_id="acceptance", parent_execution_id="driver")
    _check_container_base_inputs(child, execution)

    def substitute_inspection(record):
        candidate = copy.deepcopy(child)
        inspection = validate_execution_record(record, acceptance_run_id="acceptance", parent_execution_id="driver")
        output = Path(inspection["terminal"]["stdout_path"])
        entry = candidate["local_base_inputs"][0]
        entry["inspection_execution"] = record
        entry["inspection_stdout_path"] = str(output)
        entry["inspection_stdout_digest"] = "sha256:" + hashlib.sha256(output.read_bytes()).hexdigest()
        entry["local_inspection"] = json.loads(output.read_text())
        candidate["runtime_executions"]["base_inspect_0"] = record
        return candidate

    with pytest.raises(ParityError, match="local base inspection environment mismatch"):
        _check_container_base_inputs(substitute_inspection(inspection_variants["environment"]), execution)
    with pytest.raises(ParityError, match="local base inspection cwd mismatch"):
        _check_container_base_inputs(substitute_inspection(inspection_variants["cwd"]), execution)
    mismatched = copy.deepcopy(child)
    mismatched["local_base_inputs"][0]["local_inspection"]["Id"] = DIGEST
    with pytest.raises(ParityError, match="local base daemon identity mismatch"):
        _check_container_base_inputs(mismatched, execution)
    with pytest.raises(ValueError, match="local base layout coverage mismatch"):
        build_image_classic(
            context_path=child_context,
            definition_path=child_context / "Dockerfile",
            output_archive=tmp_path / "unproven.tar",
            output_layout=tmp_path / "unproven-layout",
            evidence_root=tmp_path,
            execution_id="unproven-child-build",
            acceptance_run_id="acceptance",
            parent_execution_id="driver",
            environment={"PATH": "/usr/bin:/bin"},
            image_reference=f"parity-unproven-child:{hashlib.sha256(str(tmp_path).encode()).hexdigest()[:16]}",
            source_commit=COMMIT,
            source_tree_digest=DIGEST,
        )


def test_oci_runtime_requires_physical_archive_for_native_closure():
    with pytest.raises(ParityError, match="missing physical OCI image archive/layout"):
        _check_oci_archive_evidence({"image_archive": None, "archive_inspection": None, "requested_mounts": []})


def test_post_cleanup_absence_requires_docker_identity(tmp_path):
    docker = tmp_path / "docker"
    docker.write_text("#!/bin/sh\ncase \"$1\" in rm) exit 0;; container) if [ \"$3\" = daemon-error ]; then printf 'Cannot connect to the Docker daemon\\n' >&2; else printf 'Error response from daemon: No such container: %s\\n' \"$3\" >&2; fi; exit 1;; run) exit 0;; esac\nexit 0\n")
    docker.chmod(0o755)
    docker_digest = "sha256:" + hashlib.sha256(docker.read_bytes()).hexdigest()

    def record(execution_id, parent, argv):
        return execute(
            argv, cwd=tmp_path, evidence_root=tmp_path, execution_id=execution_id,
            acceptance_run_id="acceptance", parent_execution_id=parent, environment={"PATH": "/usr/bin:/bin"},
        )

    launch = record("launch", "driver", [str(docker), "run", "image"])
    cleanup = record("cleanup", "launch", [str(docker), "rm", "--force", "container"])
    absence = record("absence", "cleanup", [str(docker), "container", "inspect", "container"])
    run = {
        "execution": launch, "cleanup_execution": cleanup, "absence_execution": absence,
        "container_id": "container", "runtime_identity": {"docker_cli_path": str(docker), "docker_cli_digest": docker_digest},
    }
    _check_container_cleanup(run, "acceptance", {str(docker)})
    substituted = record("absence-substituted", "cleanup", ["/bin/false", "container", "inspect", "container"])
    run["absence_execution"] = substituted
    with pytest.raises(ParityError, match="post-cleanup inspect executable identity mismatch"):
        _check_container_cleanup(run, "acceptance", {str(docker), "/bin/false"})
    run["container_id"] = "daemon-error"
    run["cleanup_execution"] = record("cleanup-daemon-error", "launch", [str(docker), "rm", "--force", "daemon-error"])
    run["absence_execution"] = record("absence-daemon-error", "cleanup-daemon-error", [str(docker), "container", "inspect", "daemon-error"])
    with pytest.raises(ParityError, match="container absence was not established"):
        _check_container_cleanup(run, "acceptance", {str(docker)})


def test_oci_cleanup_failure_still_checks_absence_and_preserves_original(tmp_path, monkeypatch):
    execution_id = "failed-launch"
    identity = hashlib.sha256(execution_id.encode()).hexdigest()[:24]
    (tmp_path / f"{identity}.cid").write_text("container\n")
    calls = []

    def failed_run(**_kwargs):
        raise RuntimeError("original launch failure")

    def fake_invoke(argv, **kwargs):
        calls.append((argv, kwargs["require_success"]))
        if argv[1] == "rm":
            raise RuntimeError("cleanup removal failure")
        return {"execution_id": "absence", "exit_code": 1}, {}, b"", b"Error response from daemon: No such container: container\n"

    monkeypatch.setattr(oci_runtime_module, "_run_container", failed_run)
    monkeypatch.setattr(oci_runtime_module, "_invoke", fake_invoke)
    with pytest.raises(ExceptionGroup) as raised:
        run_container(
            image="fixture", evidence_root=tmp_path, execution_id=execution_id,
            acceptance_run_id="acceptance", environment={"PATH": "/usr/bin:/bin"},
        )
    messages = [str(error) for error in raised.value.exceptions]
    assert any("original launch failure" in message for message in messages)
    assert any("cleanup removal failure" in message for message in messages)
    assert [call[0][1] for call in calls] == ["rm", "container"]
    assert calls[0][1] is True and calls[1][1] is False


def test_optional_payload_is_validated_without_being_required(tmp_path):
    layout = tmp_path / "optional"
    manifest_digest, _, _, payload_digest = _nested_zstd_oci_layout(layout, ({"path": "optional-file", "content": b"optional payload\n"},))
    optional = tmp_path / "optional-file"
    optional.write_text("optional payload\n")
    digest = "sha256:" + hashlib.sha256(optional.read_bytes()).hexdigest()
    inspection = inspect_oci_layout(layout, expected_manifest_digest=manifest_digest, expected_payload={"etc/deepstream-probe.txt": payload_digest}, optional_payload={"optional-file": digest})
    assert inspection["payload_closure"] is not None
    with pytest.raises(ValueError, match="optional payload digest mismatch"):
        inspect_oci_layout(layout, expected_manifest_digest=manifest_digest, expected_payload={"etc/deepstream-probe.txt": payload_digest}, optional_payload={"optional-file": "sha256:" + "0" * 64})


def test_direct_cli_entry_points_do_not_require_pythonpath():
    repository = Path(__file__).resolve().parents[2]
    environment = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    for script in ("validate_rocm_parity.py", "rocm_acceptance.py"):
        result = subprocess.run(
            [os.environ.get("PYTHON", "python3"), f"scripts/{script}", "--help"],
            cwd=repository, env=environment, check=False, capture_output=True, text=True,
        )
        assert result.returncode == 0, result.stderr
        assert "usage:" in result.stdout


def test_oci_native_closure_visits_disconnected_cycles():
    root = inspect_elf_bytes(_elf_fixture("amd", "libroot.so"), "usr/lib/libroot.so")
    root.update(needed=[], rpath=[], runpath=[])
    first = inspect_elf_bytes(_elf_fixture("amd", "liba.so"), "usr/lib/liba.so")
    first.update(needed=["libb.so"], rpath=[], runpath=[])
    second = inspect_elf_bytes(_elf_fixture("amd", "libb.so"), "usr/lib/libb.so")
    second.update(needed=["liba.so", "libmissing.so"], rpath=[], runpath=[])
    paths = ["usr/lib/libroot.so", "usr/lib/liba.so", "usr/lib/libb.so"]
    image = {
        "file_digests": {path: DIGEST for path in paths},
        "rootfs_entries": [],
        "native_elf_members": [
            {"path": "usr/lib/libroot.so", "inspection": root},
            {"path": "usr/lib/liba.so", "inspection": first},
            {"path": "usr/lib/libb.so", "inspection": second},
        ],
    }
    with pytest.raises(ParityError, match="libmissing.so"):
        _check_oci_native_closure(image)


def test_oci_native_closure_inherits_rpath_but_not_runpath():
    def fixture(use_runpath=False):
        application = inspect_elf_bytes(_elf_fixture("amd", "libapplication.so"), "bin/application")
        application.update(needed=["libmiddle.so"], rpath=[] if use_runpath else ["$ORIGIN/../rootlib"], runpath=["$ORIGIN/../rootlib"] if use_runpath else [])
        middle = inspect_elf_bytes(_elf_fixture("amd", "libmiddle.so"), "rootlib/libmiddle.so")
        middle.update(needed=["libgrandchild.so"], rpath=[], runpath=[])
        inherited = inspect_elf_bytes(_elf_fixture("amd", "libgrandchild.so"), "rootlib/libgrandchild.so")
        inherited.update(needed=[], rpath=[], runpath=[])
        default = inspect_elf_bytes(_elf_fixture("amd", "libwrong.so"), "usr/lib/libgrandchild.so")
        default.update(needed=[], rpath=[], runpath=[])
        paths = ["bin/application", "rootlib/libmiddle.so", "rootlib/libgrandchild.so", "usr/lib/libgrandchild.so"]
        return {
            "file_digests": {path: DIGEST for path in paths},
            "rootfs_entries": [],
            "native_elf_members": [
                {"path": "bin/application", "inspection": application},
                {"path": "rootlib/libmiddle.so", "inspection": middle},
                {"path": "rootlib/libgrandchild.so", "inspection": inherited},
                {"path": "usr/lib/libgrandchild.so", "inspection": default},
            ],
        }

    _check_oci_native_closure(fixture())
    with pytest.raises(ParityError, match="loader alias mismatch"):
        _check_oci_native_closure(fixture(use_runpath=True))


def test_oci_native_closure_rejects_nvidia_library():
    consumer = inspect_elf_bytes(_elf_fixture("amd", "libconsumer.so"), "libconsumer.so")
    consumer["needed"] = ["libcuda.so.1"]
    provider = inspect_elf_bytes(_elf_fixture("amd", "libcuda.so.1"), "libcuda.so.1")
    image = {
        "file_digests": {"usr/lib/libconsumer.so": DIGEST, "usr/lib/libcuda.so.1": DIGEST},
        "rootfs_entries": [],
        "native_elf_members": [
            {"path": "usr/lib/libconsumer.so", "inspection": consumer},
            {"path": "usr/lib/libcuda.so.1", "inspection": provider},
        ],
    }
    with pytest.raises(ParityError, match="NVIDIA OCI dependency"):
        _check_oci_native_closure(image)


def test_oci_native_closure_rejects_loader_preload():
    image = {"file_digests": {}, "rootfs_entries": [], "native_elf_members": [], "ld_preload": "libcuda.so\n"}
    with pytest.raises(ParityError, match="OCI loader preload file"):
        _check_oci_native_closure(image)


def test_oci_native_closure_resolves_soname_symlink():
    consumer = inspect_elf_bytes(_elf_fixture("amd", "libconsumer.so"), "libconsumer.so")
    consumer["needed"] = ["libfoo.so.1"]
    consumer["soname"] = None
    provider = inspect_elf_bytes(_elf_fixture("amd", "libfoo.so.1"), "libfoo.so.1.0")
    image = {
        "file_digests": {"usr/lib/libconsumer.so": DIGEST, "usr/lib/libfoo.so.1.0": DIGEST},
        "rootfs_entries": [{"path": "usr/lib/libfoo.so.1", "type": "symlink", "target": "usr/lib/libfoo.so.1.0"}],
        "native_elf_members": [
            {"path": "usr/lib/libconsumer.so", "inspection": consumer},
            {"path": "usr/lib/libfoo.so.1.0", "inspection": provider},
        ],
    }
    _check_oci_native_closure(image)


def test_oci_native_closure_resolves_digest_bound_external_mount(tmp_path):
    consumer = inspect_elf_bytes(_elf_fixture("amd", "libconsumer.so"), "libconsumer.so")
    consumer.update(needed=["libfoo.so"], soname=None, rpath=["/external"], runpath=[])
    provider_bytes = _elf_fixture("amd", "libfoo.so")
    provider_path = tmp_path / "libfoo.so"
    provider_path.write_bytes(provider_bytes)
    image = {
        "file_digests": {"libprobe.so": DIGEST, "external/libfoo.so": DIGEST},
        "rootfs_entries": [],
        "native_elf_members": [
            {"path": "libprobe.so", "inspection": consumer},
            {"path": "external/libfoo.so", "inspection": inspect_elf_bytes(provider_bytes, "external/libfoo.so")},
        ],
    }
    mount = {
        "source": str(provider_path),
        "target": "/external/libfoo.so",
        "source_type": "file",
        "source_digest": "sha256:" + hashlib.sha256(provider_bytes).hexdigest(),
        "read_only": True,
    }
    _check_oci_native_closure(image, [mount])
    mount["source_digest"] = DIGEST
    with pytest.raises(ParityError, match="native mount identity mismatch"):
        _check_oci_native_closure(image, [mount])
    mount["source_digest"] = "sha256:" + hashlib.sha256(provider_bytes).hexdigest()
    mount["read_only"] = False
    with pytest.raises(ParityError, match="native mount is not read-only"):
        _check_oci_native_closure(image, [mount])
    mount["read_only"] = True
    provider_path.write_bytes(b"not an ELF\n")
    mount["source_digest"] = "sha256:" + hashlib.sha256(provider_path.read_bytes()).hexdigest()
    with pytest.raises(ParityError, match="declared physical objects"):
        _check_oci_native_closure(image, [mount])


def test_oci_native_closure_directory_mounts_shadow_and_close_cycles(tmp_path):
    consumer = inspect_elf_bytes(_elf_fixture("amd", "liba.so"), "usr/lib/liba.so")
    consumer.update(needed=["libb.so"], rpath=["/external"], runpath=[])
    shadowed = inspect_elf_bytes(_elf_fixture("amd", "libwrong.so"), "external/libb.so")
    shadowed.update(needed=[], rpath=[], runpath=[])
    provider = tmp_path / "provider"
    provider.mkdir()
    build = tmp_path / "build"
    build.mkdir()
    (build / "liba.so").write_bytes(_elf_fixture("amd", "liba.so"))
    (build / "b.s").write_text(".section .text\n.globl cycle_b\ncycle_b:\nxor %eax, %eax\nret\n")
    subprocess.run([
        "/usr/bin/cc", "-shared", "-nostdlib", str(build / "b.s"),
        "-Wl,--no-as-needed,-soname,libb.so", "-L" + str(build), "-l:liba.so",
        "-o", str(provider / "libb.so"),
    ], check=True, capture_output=True)
    provider_bytes = (provider / "libb.so").read_bytes()
    image = {
        "file_digests": {"usr/lib/liba.so": DIGEST, "external/libb.so": DIGEST},
        "rootfs_entries": [],
        "native_elf_members": [
            {"path": "usr/lib/liba.so", "inspection": consumer},
            {"path": "external/libb.so", "inspection": shadowed},
        ],
    }

    def mount(read_only=True):
        return {
            "source": str(provider), "target": "/external", "source_type": "directory",
            "source_digest": _tree_identity(provider)[0], "read_only": read_only,
        }

    _check_oci_native_closure(image, [mount()])
    with pytest.raises(ParityError, match="native mount is not read-only"):
        _check_oci_native_closure(image, [mount(read_only=False)])
    stale_mount = mount()
    (provider / "libb.so").write_bytes(provider_bytes + b"mutation")
    with pytest.raises(ParityError, match="native mount identity mismatch"):
        _check_oci_native_closure(image, [stale_mount])
    (provider / "libb.so").write_bytes(provider_bytes)
    consumer["needed"].append("libmissing.so")
    with pytest.raises(ParityError, match="libmissing.so"):
        _check_oci_native_closure(image, [mount()])


def test_oci_native_closure_rejects_non_elf_and_wrong_architecture_providers():
    for wrong_architecture in (False, True):
        consumer = inspect_elf_bytes(_elf_fixture("amd", "libconsumer.so"), "libconsumer.so")
        consumer["needed"] = ["libfoo.so.1"]
        members = [{"path": "usr/lib/libconsumer.so", "inspection": consumer}]
        if wrong_architecture:
            provider = inspect_elf_bytes(_elf_fixture("amd", "libfoo.so.1"), "libfoo.so.1")
            provider["machine"] = 183
            members.append({"path": "usr/lib/libfoo.so.1", "inspection": provider})
        image = {
            "file_digests": {"usr/lib/libconsumer.so": DIGEST, "usr/lib/libfoo.so.1": DIGEST},
            "rootfs_entries": [],
            "native_elf_members": members,
        }
        message = "unsupported OCI ELF provider" if wrong_architecture else "invalid OCI native dependency"
        with pytest.raises(ParityError, match=message):
            _check_oci_native_closure(image)


def test_oci_native_closure_excludes_relocatable_link_objects():
    link_object = inspect_elf_bytes(_elf_fixture("amd", "crtbegin.o"), "crtbegin.o")
    link_object.update(object_type="ET_REL", object_type_id=1, elf_class="ELF32", machine=3)
    image = {
        "file_digests": {"usr/lib/gcc/32/crtbegin.o": DIGEST},
        "rootfs_entries": [],
        "native_elf_members": [{"path": "usr/lib/gcc/32/crtbegin.o", "inspection": link_object}],
    }
    _check_oci_native_closure(image)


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


def _rewrite_oci_daemon_inspection(runtime, update):
    path = Path(runtime["container_inspection_path"])
    document = json.loads(path.read_text())
    update(document)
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
    record["container_inspect_execution"] = copy.deepcopy(inspect_execution)
    record["container_inspection_digest"] = runtime["container_inspection_digest"]
    record["namespace_evidence"] = copy.deepcopy(runtime["namespace_evidence"])
    for key in ("container_argv", "container_command", "container_environment", "container_working_dir", "container_user", "requested_mounts", "devices"):
        record[key] = copy.deepcopy(runtime[key])
    record["record_digest"] = _digest({key: value for key, value in record.items() if key != "record_digest"})
    record_path.write_bytes(json.dumps(record, sort_keys=True, separators=(",", ":")).encode())
    runtime["record_digest"] = record["record_digest"]
    return document


def _add_oci_device_evidence(runtime, path):
    runtime["devices"].append({"source": path, "target": path, "source_type": "character-device"})
    inspected = {"PathOnHost": path, "PathInContainer": path, "CgroupPermissions": "rwm"}
    runtime["actual_devices"].append(inspected)
    _rewrite_oci_daemon_inspection(runtime, lambda document: document["inspection"]["HostConfig"].setdefault("Devices", []).append(inspected))
    execution = runtime["execution"]
    for kind in ("invocation", "terminal"):
        envelope_path = Path(execution[f"{kind}_path"])
        envelope = json.loads(envelope_path.read_text())
        argv = list(envelope["argv"])
        image_index = argv.index(runtime["image_config_digest"])
        argv[image_index:image_index] = ["--device", f"{path}:{path}"]
        envelope["argv"] = argv
        envelope["command"] = shlex.join(argv)
        envelope["devices"] = copy.deepcopy(runtime["devices"])
        envelope["record_digest"] = _digest({key: value for key, value in envelope.items() if key != "record_digest"})
        envelope_path.write_bytes(json.dumps(envelope, sort_keys=True, separators=(",", ":")).encode())
        execution[f"{kind}_digest"] = "sha256:" + hashlib.sha256(envelope_path.read_bytes()).hexdigest()
        if kind == "terminal":
            runtime["host_argv"] = argv
            runtime["host_command"] = envelope["command"]
    record = copy.deepcopy(runtime)
    record.pop("record_digest", None)
    record["record_digest"] = _digest(record)
    Path(runtime["record_path"]).write_bytes(json.dumps(record, sort_keys=True, separators=(",", ":")).encode())
    runtime["record_digest"] = record["record_digest"]


def _full_oci_device_runtime(root, backend):
    context = root / "context"
    context.mkdir()
    application = context / "deepstream-app"
    application.write_bytes(_static_app_fixture(backend, device="/dev/kfd" if backend == "amd" else "/dev/nvidia0"))
    application.chmod(0o755)
    (context / "Dockerfile").write_text('FROM scratch\nCOPY . /\nENTRYPOINT ["/deepstream-app"]\n')
    if backend == "nvidia":
        (context / "libcuda.so.1").write_bytes(_elf_fixture("nvidia", "libcuda.so.1"))
        source = root / "consumer.s"
        source.write_text(".section .text\n")
        subprocess.run([
            "cc", "-shared", "-nostdlib", "-Wl,--build-id=none", "-Wl,--no-as-needed,-soname,libconsumer.so", "-Wl,-rpath,$ORIGIN",
            f"-L{context}", "-l:libcuda.so.1", "-x", "assembler", str(source), "-o", str(context / "libconsumer.so"),
        ], check=True, capture_output=True)
    image_reference = f"parity-{backend}-device-policy:{hashlib.sha256(str(root).encode()).hexdigest()[:16]}"
    build = build_image_classic(
        context_path=context, definition_path=context / "Dockerfile",
        output_archive=root / "image.tar", output_layout=root / "layout", evidence_root=root,
        execution_id=f"{backend}-device-build", acceptance_run_id="acceptance", parent_execution_id="driver",
        environment={"PATH": "/usr/bin:/bin"}, image_reference=image_reference, image_id=f"{backend}-device-policy",
        source_commit=COMMIT, source_tree_digest=DIGEST,
    )
    runtime = run_container(
        image=image_reference, evidence_root=root, execution_id=f"{backend}-device-run",
        acceptance_run_id="acceptance", parent_execution_id="driver", working_dir="/",
        rocm_devices=backend == "amd", nvidia_devices=backend == "nvidia",
        image_manifest_digest=build["image_manifest_digest"], image_config_digest=build["image_config_digest"],
        environment={"PATH": "/usr/bin:/bin"}, source_commit=COMMIT, source_tree_digest=DIGEST, require_success=True,
    )
    allowed = {runtime["runtime_identity"]["docker_cli_path"]}
    _check_oci_runtime_evidence(runtime, "acceptance", allowed, backend=backend)
    return runtime, allowed


def _add_oci_cdi_request(runtime, cdi_name):
    request = {"Capabilities": None, "Count": 0, "DeviceIDs": [cdi_name], "Driver": "cdi", "Options": None}
    _rewrite_oci_daemon_inspection(
        runtime,
        lambda document: document["inspection"]["HostConfig"].__setitem__("DeviceRequests", [request]),
    )
    execution = runtime["execution"]
    for kind in ("invocation", "terminal"):
        envelope_path = Path(execution[f"{kind}_path"])
        envelope = json.loads(envelope_path.read_text())
        argv = list(envelope["argv"])
        image_index = argv.index(runtime["image_config_digest"])
        argv[image_index:image_index] = ["--device", cdi_name]
        envelope["argv"] = argv
        envelope["command"] = shlex.join(argv)
        envelope["record_digest"] = _digest({key: value for key, value in envelope.items() if key != "record_digest"})
        envelope_path.write_bytes(json.dumps(envelope, sort_keys=True, separators=(",", ":")).encode())
        execution[f"{kind}_digest"] = "sha256:" + hashlib.sha256(envelope_path.read_bytes()).hexdigest()
        if kind == "terminal":
            runtime["host_argv"] = argv
            runtime["host_command"] = envelope["command"]
    record = copy.deepcopy(runtime)
    record.pop("record_digest", None)
    record["record_digest"] = _digest(record)
    Path(runtime["record_path"]).write_bytes(json.dumps(record, sort_keys=True, separators=(",", ":")).encode())
    runtime["record_digest"] = record["record_digest"]


@pytest.mark.parametrize("backend,additions", [
    ("amd", ["/dev/nvidia0"]),
    ("amd", ["/dev/tty"]),
    ("nvidia", ["/dev/kfd", "/dev/dri"]),
])
def test_full_oci_runtime_rejects_unpermitted_inspected_devices(tmp_path, backend, additions):
    runtime, allowed = _full_oci_device_runtime(tmp_path, backend)
    for path in additions:
        _add_oci_device_evidence(runtime, path)
    with pytest.raises(ParityError, match=f"unexpected inspected {backend.upper()} device exposure"):
        _check_oci_runtime_evidence(runtime, "acceptance", allowed, backend=backend)


def test_full_oci_runtime_rejects_amd_with_nvidia_cdi(tmp_path):
    runtime, allowed = _full_oci_device_runtime(tmp_path, "amd")
    _add_oci_cdi_request(runtime, "nvidia.com/gpu=0")
    with pytest.raises(ParityError, match="OCI CDI/device requests are not permitted"):
        _check_oci_runtime_evidence(runtime, "acceptance", allowed, backend="amd")
    _rewrite_oci_daemon_inspection(
        runtime,
        lambda document: document["inspection"]["HostConfig"].__setitem__("DeviceRequests", []),
    )
    with pytest.raises(ParityError, match="OCI launch device evidence mismatch"):
        _check_oci_runtime_evidence(runtime, "acceptance", allowed, backend="amd")


def test_full_oci_runtime_rejects_tmpfs(tmp_path):
    runtime, allowed = _full_oci_device_runtime(tmp_path, "amd")
    _rewrite_oci_daemon_inspection(
        runtime,
        lambda document: document["inspection"]["HostConfig"].__setitem__("Tmpfs", {"/opt/review-hidden": "rw,nosuid,nodev"}),
    )
    with pytest.raises(ParityError, match="OCI tmpfs mounts are not permitted"):
        _check_oci_runtime_evidence(runtime, "acceptance", allowed, backend="amd")


def _launch_state_fixture():
    mounts = [{"source": "/tmp/input", "target": "/input", "read_only": True}]
    devices = [{"source": "/dev/kfd", "target": "/dev/kfd"}]
    runtime = {
        "container_argv": ["/bin/workload", "--flag"],
        "container_command": "/bin/workload --flag",
        "container_environment": {"MODE": "test"},
        "container_working_dir": "/work",
        "container_user": "1000:1000",
        "requested_mounts": mounts,
        "devices": devices,
    }
    invocation = {
        "container_argv": runtime["container_argv"],
        "container_command": runtime["container_command"],
        "container_environment": runtime["container_environment"],
        "container_working_dir": runtime["container_working_dir"],
        "container_user": runtime["container_user"],
        "mounts": mounts,
        "devices": devices,
    }
    inspection = {
        "Path": "/bin/workload",
        "Args": ["--flag"],
        "Config": {"Env": ["MODE=test"], "WorkingDir": "/work", "User": "1000:1000"},
    }
    return runtime, invocation, inspection


@pytest.mark.parametrize("field,value,message", [
    ("container_argv", ["/bin/other"], "command mismatch"),
    ("container_command", "/bin/other", "command string mismatch"),
    ("container_environment", {"MODE": "other"}, "environment mismatch"),
    ("container_working_dir", "/other", "working directory mismatch"),
    ("container_user", "0:0", "user mismatch"),
    ("mounts", [], "requested mount mismatch"),
    ("devices", [], "requested device mismatch"),
])
def test_oci_launch_outer_and_daemon_state_must_match(field, value, message):
    runtime, invocation, inspection = _launch_state_fixture()
    _check_oci_launch_state(runtime, invocation, inspection)
    invocation[field] = value
    with pytest.raises(ParityError, match=message):
        _check_oci_launch_state(runtime, invocation, inspection)


def test_non_container_oci_run_receives_full_network_validation():
    data = ledger()
    make_full_acceptance(data)
    data["container_records"] = []
    runtime = next(run for run in data["components"][0]["validation_runs"] if "oci_runtime" in run)["oci_runtime"]
    runtime["namespace_evidence"]["network_mode"] = "bridge"

    def tamper(document):
        document["inspection"]["HostConfig"]["NetworkMode"] = "bridge"
        document["namespace_evidence"]["network_mode"] = "bridge"

    _rewrite_oci_daemon_inspection(runtime, tamper)
    with pytest.raises(ParityError, match="OCI network/rootfs confinement mismatch"):
        validate_ledger(data, full_parity=True)


@pytest.mark.parametrize("field,value,message", [
    ("Image", "sha256:" + "f" * 64, "daemon inspection image identity mismatch"),
    ("Id", "f" * 64, "daemon inspection container identity mismatch"),
])
def test_oci_validator_binds_daemon_image_and_container(field, value, message):
    data = ledger()
    make_full_acceptance(data)
    runtime = next(run for run in data["components"][0]["validation_runs"] if "oci_runtime" in run)["oci_runtime"]
    _rewrite_oci_daemon_inspection(runtime, lambda document: document["inspection"].__setitem__(field, value))
    with pytest.raises(ParityError, match=message):
        validate_ledger(data, full_parity=True)


def test_oci_validator_binds_cidfile_to_container():
    data = ledger()
    make_full_acceptance(data)
    runtime = next(run for run in data["components"][0]["validation_runs"] if "oci_runtime" in run)["oci_runtime"]
    Path(runtime["cidfile_path"]).write_text("f" * 64 + "\n")
    with pytest.raises(ParityError, match="OCI cidfile container identity mismatch"):
        validate_ledger(data, full_parity=True)


@pytest.mark.parametrize("driver", [False, True])
def test_oci_launch_envelope_tamper_is_rejected(driver):
    data = ledger()
    make_full_acceptance(data)
    runtime = data["acceptance_run"]["driver_confinement"]["driver"] if driver else next(run for run in data["components"][0]["validation_runs"] if "oci_runtime" in run)["oci_runtime"]
    runtime["container_environment"]["FORGED"] = "1"

    def tamper(document):
        document["inspection"]["Config"].setdefault("Env", []).append("FORGED=1")

    _rewrite_oci_daemon_inspection(runtime, tamper)
    if driver:
        confinement = data["acceptance_run"]["driver_confinement"]
        aggregate_path = Path(confinement["record_path"])
        aggregate = json.loads(aggregate_path.read_text())
        aggregate["driver"] = copy.deepcopy(runtime)
        aggregate["record_digest"] = _digest({key: value for key, value in aggregate.items() if key != "record_digest"})
        confinement["record_digest"] = aggregate["record_digest"]
        aggregate_path.write_bytes(json.dumps(aggregate, sort_keys=True, separators=(",", ":")).encode())
    with pytest.raises(ParityError, match="OCI launch/outer/daemon environment mismatch"):
        validate_ledger(data, full_parity=True)


def test_oci_runtime_record_tamper_is_rejected():
    data = ledger()
    make_full_acceptance(data)
    run = next(run for run in data["components"][0]["validation_runs"] if "oci_runtime" in run)
    run["oci_runtime"]["actual_devices"] = []
    with pytest.raises(ParityError, match="OCI runtime record content mismatch"):
        validate_ledger(data, full_parity=True)


def test_execution_source_identity_mismatch_is_rejected():
    data = ledger()
    make_full_acceptance(data)
    check = next(iter(data["acceptance_run"]["runtime_plugin_checks"].values()))
    execution = check["execution"]
    for kind in ("invocation", "terminal"):
        path = Path(execution[f"{kind}_path"])
        document = json.loads(path.read_text())
        document["source_commit"] = "2" * 40
        document["record_digest"] = _digest({key: value for key, value in document.items() if key != "record_digest"})
        path.write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
        execution[f"{kind}_digest"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    _refresh_detached_ledger(data)
    with pytest.raises(ParityError, match="execution source identity mismatch"):
        validate_ledger(data, full_parity=True)


def _nvidia_activity_fixture(root):
    device = {
        "uuid": "GPU-01234567-89ab-cdef-0123-456789abcdef",
        "pci_bdf": "0000:01:00.0",
        "ordinal": 0,
        "architecture": "sm_86",
        "marketing_name": "NVIDIA Fixture GPU",
    }
    runner = root / "cupti-json-runner"
    runner.write_text(
        "#!/usr/bin/python3\n"
        "import json,os,socket,subprocess,sys,time\n"
        "from pathlib import Path\n"
        "arguments=sys.argv[1:]\n"
        "output=arguments[arguments.index('--output-file')+1]\n"
        "target=arguments[arguments.index('--')+1:]\n"
        "started=time.monotonic_ns()\n"
        "process=subprocess.Popen(target)\n"
        "operation_start=time.monotonic_ns()\n"
        "result=process.wait()\n"
        "operation_end=time.monotonic_ns()\n"
        "finished=time.monotonic_ns()\n"
        f"device={device!r}\n"
        "document={'format':'cupti-activity-json-v1','metadata':{'hostname':socket.gethostname(),'machine_id':Path('/etc/machine-id').read_text().strip(),'pid':process.pid,'init_time':started,'fini_time':finished},'devices':[device],'records':[{'kind':'kernel','operation':'fixture_kernel','process_id':process.pid,'thread_id':process.pid+1,'correlation_id':1,'start_timestamp':operation_start,'end_timestamp':operation_end,'device_uuid':device['uuid']}]}\n"
        "Path(output).write_text(json.dumps(document,sort_keys=True,separators=(',',':')))\n"
        "raise SystemExit(result)\n"
    )
    runner.chmod(0o755)
    output = root / "nvidia-activity.json"
    target = ["/bin/sh", "-c", "printf nvidia-workload"]
    result_digest = _digest({"test": DIGEST})
    process_observation_path = root / "nvidia-workload-process.json"

    def observe_workload(process):
        document = json.loads(output.read_text())
        observation = {
            "execution_id": "nvidia-workload",
            "process_id": document["metadata"]["pid"],
            "parent_process_id": process.pid,
            "argv": target,
            "host": document["metadata"]["hostname"],
            "host_id": document["metadata"]["machine_id"],
            "observation_kind": "direct-profiler-child",
            "started_monotonic_ns": document["metadata"]["init_time"],
            "ended_monotonic_ns": document["metadata"]["fini_time"],
            "result_digest": result_digest,
        }
        process_observation_path.write_bytes(json.dumps(observation, sort_keys=True, separators=(",", ":")).encode())

    execution = execute(
        [str(runner), "--trace=cuda", "--output-file", str(output), "--", *target],
        cwd=root,
        evidence_root=root,
        execution_id="nvidia-workload",
        acceptance_run_id="production-test",
        environment={"PATH": "/usr/bin:/bin"},
        on_complete=observe_workload,
    )
    document = json.loads(output.read_text())
    host = document["metadata"]["hostname"]
    host_id = document["metadata"]["machine_id"]
    _, records = _parse_cupti_activity(document, device, host, host_id)
    activity = {
        "path": str(output),
        "digest": "sha256:" + hashlib.sha256(output.read_bytes()).hexdigest(),
        "profiler": {
            "name": "cupti-json-runner",
            "version": "1",
            "format": "cupti-activity-json-v1",
            "path": str(runner),
            "digest": "sha256:" + hashlib.sha256(runner.read_bytes()).hexdigest(),
        },
        "profiler_execution": execution,
        "execution_id": execution["execution_id"],
        "process_id": document["metadata"]["pid"],
        "device": device,
        "result_digest": result_digest,
        "workload_argv": target,
        "workload_process": json.loads(process_observation_path.read_text()),
        "workload_process_observation": _host_observation_reference(process_observation_path),
        "records": records,
    }
    run = {
        "run_id": "nvidia-production-run",
        "backend": "nvidia",
        "command": shlex.join(target),
        "platform_id": "nvidia-test",
        "acceptance_run_id": "production-test",
        "execution": execution,
        "result_digests": {"test": DIGEST},
        "workload_gpu_activity": activity,
    }
    platform = {"id": "nvidia-test", "backend": "nvidia", "device": device, "host": host, "host_id": host_id}
    return run, platform


def test_cupti_d2d_requires_both_selected_device_endpoints():
    device = {"uuid": "GPU-selected", "architecture": "sm_86", "marketing_name": "NVIDIA Fixture GPU", "pci_bdf": "0000:01:00.0"}
    document = {
        "format": "cupti-activity-json-v1",
        "metadata": {"hostname": "test-host", "machine_id": "test-machine", "pid": 100, "init_time": 0, "fini_time": 100},
        "devices": [device],
        "records": [{
            "kind": "copy", "operation": "memcpy-d2d", "copy_kind": "DeviceToDevice",
            "process_id": 100, "thread_id": 101, "correlation_id": 1,
            "start_timestamp": 1, "end_timestamp": 2,
            "source_device_uuid": device["uuid"], "destination_device_uuid": device["uuid"],
        }],
    }
    _, records = _parse_cupti_activity(document, device, "test-host", "test-machine")
    assert len(records) == 1
    for field, value in (("destination_device_uuid", None), ("destination_device_uuid", "GPU-other"), ("source_device_uuid", "GPU-other")):
        invalid = copy.deepcopy(document)
        invalid["records"][0][field] = value
        with pytest.raises(ParityError, match="CUPTI D2D source/destination device mismatch"):
            _parse_cupti_activity(invalid, device, "test-host", "test-machine")


@pytest.mark.parametrize("copy_kind", ["DeviceToDevice", "hipMemcpyDeviceToDevice", "3"])
def test_rocprofiler_accepts_same_device_d2d_and_rejects_cross_device(copy_kind):
    def agent(handle, ordinal, uuid_value):
        values = uuid_value.to_bytes(16, "little")
        return {
            "type": 2, "id": {"handle": handle}, "gpu_index": ordinal,
            "uuid": {"bytes": {f"value{index}": value for index, value in enumerate(values)}},
            "name": "gfx90a", "product_name": "AMD Test GPU",
        }

    device = {"uuid": "AMD-0x1234", "architecture": "gfx90a", "marketing_name": "AMD Test GPU"}
    document = {
        "rocprofiler-sdk-tool": [{
            "metadata": {"node": {"hostname": "test-host", "machine_id": "test-machine"}, "pid": 100, "init_time": 0, "fini_time": 1000},
            "agents": [agent(1, 0, 0x1234), agent(2, 1, 0x5678)],
            "strings": {"buffer_records": [{"kind": "HIP_RUNTIME_API", "operations": ["hipSetDevice", "hipMemcpyAsync"]}]},
            "buffer_records": {
                "hip_api": [
                    {"operation": 0, "thread_id": 101, "args": [{"name": "deviceId", "value": "0"}], "retval": 0, "correlation_id": {"internal": 0}, "start_timestamp": 1, "end_timestamp": 2},
                    {"operation": 1, "thread_id": 101, "args": [{"name": "kind", "value": copy_kind}, {"name": "srcDevice", "value": "0"}, {"name": "dstDevice", "value": "0"}], "retval": {"uint64_t_retval": 0}, "correlation_id": {"internal": 1}, "start_timestamp": 3, "end_timestamp": 4},
                ],
                "memory_copy": [{"src_agent_id": {"handle": 1}, "dst_agent_id": {"handle": 1}, "thread_id": 101, "correlation_id": {"internal": 1}, "start_timestamp": 4, "end_timestamp": 5}],
                "kernel_dispatch": [],
            },
            "kernel_symbols": [],
        }],
    }
    _, records = _parse_rocprof_activity(document, device, "test-host", "test-machine")
    assert len(records) == 1 and records[0]["copy_kind"] == copy_kind
    missing_association = copy.deepcopy(document)
    missing_association["rocprofiler-sdk-tool"][0]["buffer_records"]["hip_api"] = missing_association["rocprofiler-sdk-tool"][0]["buffer_records"]["hip_api"][1:]
    with pytest.raises(ParityError, match="copy device association missing"):
        _parse_rocprof_activity(missing_association, device, "test-host", "test-machine")
    missing_endpoint = copy.deepcopy(document)
    copy_record = missing_endpoint["rocprofiler-sdk-tool"][0]["buffer_records"]["hip_api"][1]
    copy_record["args"] = [argument for argument in copy_record["args"] if argument["name"] != "srcDevice"]
    with pytest.raises(ParityError, match="D2D endpoint ordinal missing"):
        _parse_rocprof_activity(missing_endpoint, device, "test-host", "test-machine")
    cross = copy.deepcopy(document)
    copy_record = cross["rocprofiler-sdk-tool"][0]["buffer_records"]["hip_api"][1]
    copy_record["args"][-1]["value"] = "1"
    with pytest.raises(ParityError, match="D2D source/destination device mismatch"):
        _parse_rocprof_activity(cross, device, "test-host", "test-machine")
    for index in (0, 1):
        for retval in (1, {"uint64_t_retval": 1}, {"uint64_t_retval": 0, "extra": 0}, {}):
            failed = copy.deepcopy(document)
            failed["rocprofiler-sdk-tool"][0]["buffer_records"]["hip_api"][index]["retval"] = retval
            with pytest.raises(ParityError, match="rocprofiler HIP operation failed"):
                _parse_rocprof_activity(failed, device, "test-host", "test-machine")
    wrong_activity_agent = copy.deepcopy(document)
    wrong_activity_agent["rocprofiler-sdk-tool"][0]["buffer_records"]["memory_copy"][0]["dst_agent_id"] = {"handle": 2}
    with pytest.raises(ParityError, match="async activity agent mismatch"):
        _parse_rocprof_activity(wrong_activity_agent, device, "test-host", "test-machine")
    incomplete = copy.deepcopy(document)
    incomplete["rocprofiler-sdk-tool"][0]["buffer_records"]["memory_copy"] = []
    with pytest.raises(ParityError, match="async activity completion missing"):
        _parse_rocprof_activity(incomplete, device, "test-host", "test-machine")


def _rocprof_async_fixture(copy_kind="HostToDevice", completion="memory_copy"):
    def agent(handle, ordinal, uuid_value):
        values = uuid_value.to_bytes(16, "little")
        return {
            "type": 2, "id": {"handle": handle}, "gpu_index": ordinal,
            "uuid": {"bytes": {f"value{index}": value for index, value in enumerate(values)}},
            "name": "gfx90a", "product_name": "AMD Test GPU",
        }

    device = {"uuid": "AMD-0x1234", "architecture": "gfx90a", "marketing_name": "AMD Test GPU"}
    operation = "hipMemsetAsync" if copy_kind == "Device" else "hipMemcpyAsync"
    arguments = [] if operation == "hipMemsetAsync" else [{"name": "kind", "value": copy_kind}]
    if copy_kind in {"DeviceToDevice", "hipMemcpyDeviceToDevice", "3"}:
        arguments.extend([
            {"name": "dst", "type": "Pv", "value": "0x2000"},
            {"name": "src", "type": "PKv", "value": "0x1000"},
            {"name": "sizeBytes", "type": "m", "value": "16"},
            {"name": "stream", "type": "P12ihipStream_t", "value": "0x3000"},
        ])
    memory_copy = []
    kernel_dispatch = []
    if completion == "memory_copy":
        source, destination = {
            "HostToDevice": (99, 1),
            "hipMemcpyHostToDevice": (99, 1),
            "1": (99, 1),
            "DeviceToHost": (1, 99),
            "hipMemcpyDeviceToHost": (1, 99),
            "2": (1, 99),
            "Device": (0, 1),
            "DeviceToDevice": (1, 1),
            "hipMemcpyDeviceToDevice": (1, 1),
            "3": (1, 1),
        }[copy_kind]
        memory_copy = [{
            "size": 96, "kind": 10, "operation": 2, "bytes": 16,
            "src_agent_id": {"handle": source}, "dst_agent_id": {"handle": destination},
            "thread_id": 101, "correlation_id": {"internal": 1, "external": 0},
            "start_timestamp": 4, "end_timestamp": 5, "stream_id": {"handle": 1},
        }]
    else:
        kernel_dispatch = [{
            "size": 192, "kind": 11, "operation": 2, "thread_id": 101,
            "correlation_id": {"internal": 1, "external": 0}, "start_timestamp": 4, "end_timestamp": 5,
            "dispatch_info": {"agent_id": {"handle": 1}, "kernel_id": 7, "dispatch_id": 1},
            "stream_id": {"handle": 1},
        }]
    document = {
        "rocprofiler-sdk-tool": [{
            "metadata": {"node": {"hostname": "test-host", "machine_id": "test-machine"}, "pid": 100, "init_time": 0, "fini_time": 1000},
            "agents": [
                {"type": 1, "id": {"handle": 99}, "gpu_index": -1, "logical_node_id": 0, "name": "AMD Test CPU", "product_name": "AMD Test CPU"},
                agent(1, 0, 0x1234), agent(2, 1, 0x5678),
            ],
            "strings": {"buffer_records": [{"kind": "HIP_RUNTIME_API", "operations": ["hipSetDevice", operation]}]},
            "buffer_records": {
                "hip_api": [
                    {"operation": 0, "thread_id": 101, "args": [{"name": "deviceId", "value": "0"}], "retval": {"uint64_t_retval": 0}, "correlation_id": {"internal": 0}, "start_timestamp": 1, "end_timestamp": 2},
                    {"operation": 1, "thread_id": 101, "args": arguments, "retval": {"uint64_t_retval": 0}, "correlation_id": {"internal": 1}, "start_timestamp": 3, "end_timestamp": 4},
                ],
                "memory_copy": memory_copy,
                "kernel_dispatch": kernel_dispatch,
            },
            "kernel_symbols": [{"kernel_id": 7, "kernel_name": "async_completion_kernel"}],
        }],
    }
    return device, document


@pytest.mark.parametrize("copy_kind,selected_field", [
    ("HostToDevice", "dst_agent_id"),
    ("1", "dst_agent_id"),
    ("DeviceToHost", "src_agent_id"),
    ("2", "src_agent_id"),
    ("Device", "dst_agent_id"),
])
def test_rocprofiler_accepts_real_memory_copy_completion(copy_kind, selected_field):
    device, document = _rocprof_async_fixture(copy_kind)
    _, records = _parse_rocprof_activity(document, device, "test-host", "test-machine")
    assert len(records) == 1 and records[0]["ended_monotonic_ns"] == 5
    wrong_agent = copy.deepcopy(document)
    activity = wrong_agent["rocprofiler-sdk-tool"][0]["buffer_records"]["memory_copy"][0]
    activity[selected_field] = {"handle": 2}
    with pytest.raises(ParityError, match="async activity agent mismatch"):
        _parse_rocprof_activity(wrong_agent, device, "test-host", "test-machine")
    wrong_thread = copy.deepcopy(document)
    wrong_thread["rocprofiler-sdk-tool"][0]["buffer_records"]["memory_copy"][0]["thread_id"] = 102
    with pytest.raises(ParityError, match="async activity thread mismatch"):
        _parse_rocprof_activity(wrong_thread, device, "test-host", "test-machine")


@pytest.mark.parametrize("copy_kind", ["DeviceToDevice", "hipMemcpyDeviceToDevice", "3"])
@pytest.mark.parametrize("completion", ["memory_copy", "kernel_dispatch"])
def test_rocprofiler_accepts_real_format_d2d_completion(copy_kind, completion):
    device, document = _rocprof_async_fixture(copy_kind, completion=completion)
    api_record = document["rocprofiler-sdk-tool"][0]["buffer_records"]["hip_api"][1]
    argument_names = {argument["name"] for argument in api_record["args"]}
    assert {"dst", "src", "sizeBytes", "kind", "stream"}.issubset(argument_names)
    assert not {"srcDevice", "dstDevice"}.intersection(argument_names)
    _, records = _parse_rocprof_activity(document, device, "test-host", "test-machine")
    assert len(records) == (1 if completion == "memory_copy" else 2)
    if completion == "memory_copy":
        for field in ("src_agent_id", "dst_agent_id"):
            wrong_agent = copy.deepcopy(document)
            wrong_agent["rocprofiler-sdk-tool"][0]["buffer_records"]["memory_copy"][0][field] = {"handle": 2}
            with pytest.raises(ParityError, match="async activity agent mismatch"):
                _parse_rocprof_activity(wrong_agent, device, "test-host", "test-machine")
    else:
        wrong_agent = copy.deepcopy(document)
        wrong_agent["rocprofiler-sdk-tool"][0]["buffer_records"]["kernel_dispatch"][0]["dispatch_info"]["agent_id"] = {"handle": 2}
        with pytest.raises(ParityError, match="async activity agent mismatch"):
            _parse_rocprof_activity(wrong_agent, device, "test-host", "test-machine")


@pytest.mark.parametrize("completion", ["memory_copy", "kernel_dispatch"])
def test_rocprofiler_synchronous_d2d_requires_correlated_completion(completion):
    device, document = _rocprof_async_fixture("DeviceToDevice", completion=completion)
    tool = document["rocprofiler-sdk-tool"][0]
    tool["strings"]["buffer_records"][0]["operations"][1] = "hipMemcpy"
    argument_names = {argument["name"] for argument in tool["buffer_records"]["hip_api"][1]["args"]}
    assert not {"srcDevice", "dstDevice"}.intersection(argument_names)
    _, records = _parse_rocprof_activity(document, device, "test-host", "test-machine")
    assert len(records) == (1 if completion == "memory_copy" else 2)
    if completion == "memory_copy":
        for field in ("src_agent_id", "dst_agent_id"):
            invalid = copy.deepcopy(document)
            invalid["rocprofiler-sdk-tool"][0]["buffer_records"]["memory_copy"][0][field] = {"handle": 2}
            with pytest.raises(ParityError, match="async activity agent mismatch"):
                _parse_rocprof_activity(invalid, device, "test-host", "test-machine")
    else:
        invalid = copy.deepcopy(document)
        invalid["rocprofiler-sdk-tool"][0]["buffer_records"]["kernel_dispatch"][0]["dispatch_info"]["agent_id"] = {"handle": 2}
        with pytest.raises(ParityError, match="async activity agent mismatch"):
            _parse_rocprof_activity(invalid, device, "test-host", "test-machine")
    missing = copy.deepcopy(document)
    missing["rocprofiler-sdk-tool"][0]["buffer_records"][completion] = []
    with pytest.raises(ParityError, match="async activity completion missing"):
        _parse_rocprof_activity(missing, device, "test-host", "test-machine")


def test_rocprofiler_completion_correlation_is_injective():
    device, document = _rocprof_async_fixture()
    duplicate_api = copy.deepcopy(document["rocprofiler-sdk-tool"][0]["buffer_records"]["hip_api"][1])
    document["rocprofiler-sdk-tool"][0]["buffer_records"]["hip_api"].append(duplicate_api)
    with pytest.raises(ParityError, match="duplicate HIP API correlation"):
        _parse_rocprof_activity(document, device, "test-host", "test-machine")

    device, document = _rocprof_async_fixture()
    tool = document["rocprofiler-sdk-tool"][0]
    second_api = copy.deepcopy(tool["buffer_records"]["hip_api"][1])
    second_api["correlation_id"]["internal"] = 2
    second_api["start_timestamp"], second_api["end_timestamp"] = 6, 7
    second_completion = copy.deepcopy(tool["buffer_records"]["memory_copy"][0])
    second_completion["correlation_id"]["internal"] = 2
    second_completion["start_timestamp"], second_completion["end_timestamp"] = 7, 8
    tool["buffer_records"]["hip_api"].append(second_api)
    tool["buffer_records"]["memory_copy"].append(second_completion)
    _, records = _parse_rocprof_activity(document, device, "test-host", "test-machine")
    assert len(records) == 2 and {record["correlation_id"] for record in records} == {1, 2}


@pytest.mark.parametrize("copy_kind,host_field", [
    ("HostToDevice", "src_agent_id"),
    ("hipMemcpyHostToDevice", "src_agent_id"),
    ("1", "src_agent_id"),
    ("DeviceToHost", "dst_agent_id"),
    ("hipMemcpyDeviceToHost", "dst_agent_id"),
    ("2", "dst_agent_id"),
])
@pytest.mark.parametrize("failure", ["missing", "null", "unknown", "cross-gpu"])
def test_rocprofiler_async_memory_copy_requires_manifested_host_endpoint(copy_kind, host_field, failure):
    device, document = _rocprof_async_fixture(copy_kind)
    activity = document["rocprofiler-sdk-tool"][0]["buffer_records"]["memory_copy"][0]
    if failure == "missing":
        activity.pop(host_field)
    elif failure == "null":
        activity[host_field] = None
    elif failure == "unknown":
        activity[host_field] = {"handle": 999}
    else:
        activity[host_field] = {"handle": 2}
    with pytest.raises(ParityError, match="async activity agent mismatch"):
        _parse_rocprof_activity(document, device, "test-host", "test-machine")


def test_rocprofiler_accepts_kernel_backed_async_completion():
    device, document = _rocprof_async_fixture(completion="kernel_dispatch")
    _, records = _parse_rocprof_activity(document, device, "test-host", "test-machine")
    assert [(record["kind"], record["ended_monotonic_ns"]) for record in records] == [("copy", 5), ("kernel", 5)]
    assert records[1]["operation"] == "async_completion_kernel"
    unrelated = copy.deepcopy(document)
    unrelated["rocprofiler-sdk-tool"][0]["buffer_records"]["kernel_dispatch"][0]["correlation_id"]["internal"] = 2
    with pytest.raises(ParityError, match="async activity completion missing"):
        _parse_rocprof_activity(unrelated, device, "test-host", "test-machine")
    wrong_agent = copy.deepcopy(document)
    wrong_agent["rocprofiler-sdk-tool"][0]["buffer_records"]["kernel_dispatch"][0]["dispatch_info"]["agent_id"] = {"handle": 2}
    with pytest.raises(ParityError, match="async activity agent mismatch"):
        _parse_rocprof_activity(wrong_agent, device, "test-host", "test-machine")
    wrong_thread = copy.deepcopy(document)
    wrong_thread["rocprofiler-sdk-tool"][0]["buffer_records"]["kernel_dispatch"][0]["thread_id"] = 102
    with pytest.raises(ParityError, match="async activity thread mismatch"):
        _parse_rocprof_activity(wrong_thread, device, "test-host", "test-machine")


def test_rocprofiler_async_completion_rejects_ambiguity_and_unverified_legacy():
    device, document = _rocprof_async_fixture()
    _, kernel_document = _rocprof_async_fixture(completion="kernel_dispatch")
    document["rocprofiler-sdk-tool"][0]["buffer_records"]["kernel_dispatch"] = kernel_document["rocprofiler-sdk-tool"][0]["buffer_records"]["kernel_dispatch"]
    with pytest.raises(ParityError, match="async activity completion ambiguous"):
        _parse_rocprof_activity(document, device, "test-host", "test-machine")
    duplicate = _rocprof_async_fixture()[1]
    activities = duplicate["rocprofiler-sdk-tool"][0]["buffer_records"]["memory_copy"]
    activities.append(copy.deepcopy(activities[0]))
    with pytest.raises(ParityError, match="async activity completion ambiguous"):
        _parse_rocprof_activity(duplicate, device, "test-host", "test-machine")
    legacy = _rocprof_async_fixture()[1]
    tool = legacy["rocprofiler-sdk-tool"][0]
    activity = tool["buffer_records"].pop("memory_copy")[0]
    activity["agent_id"] = {"handle": 1}
    activity["status"] = "COMPLETE"
    del activity["src_agent_id"], activity["dst_agent_id"]
    tool["buffer_records"]["memcpy"] = [activity]
    with pytest.raises(ParityError, match="async activity completion missing"):
        _parse_rocprof_activity(legacy, device, "test-host", "test-machine")


@pytest.mark.parametrize("operation", ["hipMemcpy", "hipMemcpyAsync"])
def test_rocprofiler_memcpy_device_kind_cannot_bypass_cross_endpoint_validation(operation):
    device, document = _rocprof_async_fixture("Device")
    tool = document["rocprofiler-sdk-tool"][0]
    tool["strings"]["buffer_records"][0]["operations"][1] = operation
    tool["buffer_records"]["hip_api"][1]["args"] = [
        {"name": "kind", "value": "Device"},
        {"name": "srcDevice", "value": "0"},
        {"name": "dstDevice", "value": "0"},
    ]
    tool["buffer_records"]["memory_copy"][0]["src_agent_id"] = {"handle": 2}
    with pytest.raises(ParityError, match="rocprofiler copy lacks a GPU direction"):
        _parse_rocprof_activity(document, device, "test-host", "test-machine")


@pytest.mark.parametrize("field", ["status", "retval"])
@pytest.mark.parametrize("value", [False, 0.0, True, 1, None, {}, [], {"uint64_t_retval": 0}, "FAILED"])
def test_rocprofiler_async_status_requires_strict_success_types(field, value):
    device, document = _rocprof_async_fixture()
    document["rocprofiler-sdk-tool"][0]["buffer_records"]["memory_copy"][0][field] = value
    with pytest.raises(ParityError, match="async activity failed"):
        _parse_rocprof_activity(document, device, "test-host", "test-machine")


@pytest.mark.parametrize("value", [0, "0", "hipSuccess", "SUCCESS", "COMPLETE", "completed"])
def test_rocprofiler_async_status_accepts_supported_success_values(value):
    device, document = _rocprof_async_fixture()
    document["rocprofiler-sdk-tool"][0]["buffer_records"]["memory_copy"][0]["status"] = value
    _parse_rocprof_activity(document, device, "test-host", "test-machine")


def test_rocprofiler_async_status_checks_status_and_retval():
    device, document = _rocprof_async_fixture()
    activity = document["rocprofiler-sdk-tool"][0]["buffer_records"]["memory_copy"][0]
    activity.update({"status": "COMPLETE", "retval": 0.0})
    with pytest.raises(ParityError, match="async activity failed"):
        _parse_rocprof_activity(document, device, "test-host", "test-machine")


@pytest.mark.parametrize("field,value", [
    ("start_timestamp", True),
    ("end_timestamp", False),
    ("start_timestamp", 4.0),
    ("end_timestamp", 5.0),
    ("start_timestamp", None),
    ("end_timestamp", None),
    ("start_timestamp", 6),
    ("start_timestamp", 2),
])
def test_rocprofiler_async_completion_requires_complete_ordered_timestamps(field, value):
    device, document = _rocprof_async_fixture()
    document["rocprofiler-sdk-tool"][0]["buffer_records"]["memory_copy"][0][field] = value
    with pytest.raises(ParityError, match="async activity incomplete"):
        _parse_rocprof_activity(document, device, "test-host", "test-machine")


def test_attach_workload_observation_authenticates_real_ancestry_and_lifetime(tmp_path):
    target = ["/usr/bin/python3", "-c", "import time;time.sleep(0.2)"]
    execution_id = "host-workload"
    result_digest = _digest({"test": DIGEST})
    observation = {}

    def start_observation(process):
        terminal_path = tmp_path / (hashlib.sha256(execution_id.encode()).hexdigest()[:24] + ".terminal.json")
        code = _workload_process_observation_code(execution_id, process.pid, process.pid, result_digest, str(terminal_path))

        def monitor():
            observation["record"] = execute(
                ["/usr/bin/python3", "-I", "-S", "-B", "-c", code],
                cwd=tmp_path, evidence_root=tmp_path, execution_id=f"{execution_id}-observation",
                acceptance_run_id="acceptance", parent_execution_id=execution_id,
                environment=_runtime_probe_environment(),
            )

        observation["thread"] = threading.Thread(target=monitor)
        observation["thread"].start()

    execution = execute(
        target, cwd=tmp_path, evidence_root=tmp_path, execution_id=execution_id,
        acceptance_run_id="acceptance", parent_execution_id="driver",
        environment={"PATH": "/usr/bin:/bin"}, on_spawn=start_observation,
    )
    observation["thread"].join()
    observation_record = observation["record"]
    observation_terminal = json.loads(Path(observation_record["terminal_path"]).read_text())
    process = json.loads(Path(observation_terminal["stdout_path"]).read_text())
    device = {
        "uuid": "GPU-01234567-89ab-cdef-0123-456789abcdef", "pci_bdf": "0000:01:00.0",
        "ordinal": 0, "architecture": "sm_86", "marketing_name": "NVIDIA Fixture GPU",
    }
    output = tmp_path / "cupti-activity.json"
    profiler_code = (
        "import json,socket\n"
        "from pathlib import Path\n"
        f"process={process!r}\n"
        f"device={device!r}\n"
        "document={'format':'cupti-activity-json-v1','metadata':{'hostname':socket.gethostname(),'machine_id':Path('/etc/machine-id').read_text().strip(),'pid':process['process_id'],'init_time':process['started_monotonic_ns'],'fini_time':process['ended_monotonic_ns']},'devices':[device],'records':[{'kind':'kernel','operation':'fixture_kernel','process_id':process['process_id'],'thread_id':process['process_id']+1,'correlation_id':1,'start_timestamp':process['started_monotonic_ns'],'end_timestamp':process['ended_monotonic_ns'],'device_uuid':device['uuid']}]}\n"
        f"Path({str(output)!r}).write_text(json.dumps(document,sort_keys=True,separators=(',',':')))\n"
    )
    profiler_execution = execute(
        ["/usr/bin/python3", "-c", profiler_code, "--pid", str(process["process_id"])], cwd=tmp_path, evidence_root=tmp_path,
        execution_id="host-profiler", acceptance_run_id="acceptance", parent_execution_id=execution_id,
        environment={"PATH": "/usr/bin:/bin"},
    )
    document = json.loads(output.read_text())
    host = document["metadata"]["hostname"]
    host_id = document["metadata"]["machine_id"]
    metadata, records = _parse_cupti_activity(document, device, host, host_id)
    activity = {
        "path": str(output), "digest": "sha256:" + hashlib.sha256(output.read_bytes()).hexdigest(),
        "execution_id": execution_id, "process_id": process["process_id"], "device": device,
        "result_digest": result_digest, "workload_argv": target, "workload_process": process,
        "workload_process_observation": _host_observation_reference(Path(observation_terminal["stdout_path"])),
        "workload_process_observation_execution": observation_record,
        "profiler_execution": profiler_execution,
        "records": records,
    }
    run = {"run_id": execution_id, "acceptance_run_id": "acceptance", "command": shlex.join(target), "execution": execution, "result_digests": {"test": DIGEST}}
    platform = {"host": host, "host_id": host_id}
    execution_evidence = validate_execution_record(execution, acceptance_run_id="acceptance", parent_execution_id="driver")
    profiler_evidence = validate_execution_record(profiler_execution, acceptance_run_id="acceptance", parent_execution_id=execution_id)
    _check_workload_process(run, activity, execution_evidence, profiler_evidence, metadata, platform)
    activity.pop("workload_process_observation_execution")
    with pytest.raises(ParityError, match="missing workload process observation execution"):
        _check_workload_process(run, activity, execution_evidence, profiler_evidence, metadata, platform)


def test_attach_ancestry_accepts_direct_and_multi_level_descendants():
    _check_attach_ancestry({"process_id": 222, "parent_process_id": 111, "ancestor_process_ids": [111], "observation_kind": "runner-descendant"}, 111, "direct")
    _check_attach_ancestry({"process_id": 333, "parent_process_id": 222, "ancestor_process_ids": [222, 111], "observation_kind": "runner-descendant"}, 111, "multi")
    _check_attach_ancestry({"process_id": 222, "parent_process_id": 111, "ancestor_process_ids": [], "observation_kind": "runner-descendant"}, 222, "self")
    with pytest.raises(ParityError, match="ancestry mismatch"):
        _check_attach_ancestry({"process_id": 222, "parent_process_id": 111, "ancestor_process_ids": [222], "observation_kind": "runner-descendant"}, 222, "wrong-parent")


def test_workload_observation_handles_process_names_with_spaces(tmp_path):
    target = ["/bin/bash", "-c", "exec -a 'worker A' /usr/bin/python3 -c 'import time;time.sleep(0.2)'"]
    execution_id = "worker-with-spaces"
    result_digest = _digest({"test": DIGEST})
    observation = {}

    def start(process):
        terminal_path = tmp_path / (hashlib.sha256(execution_id.encode()).hexdigest()[:24] + ".terminal.json")
        code = _workload_process_observation_code(execution_id, process.pid, process.pid, result_digest, str(terminal_path))

        def monitor():
            observation["record"] = execute(
                ["/usr/bin/python3", "-I", "-S", "-B", "-c", code], cwd=tmp_path, evidence_root=tmp_path,
                execution_id=f"{execution_id}-observation", acceptance_run_id="acceptance",
                parent_execution_id=execution_id, environment=_runtime_probe_environment(),
            )

        observation["thread"] = threading.Thread(target=monitor)
        observation["thread"].start()

    execute(target, cwd=tmp_path, evidence_root=tmp_path, execution_id=execution_id, acceptance_run_id="acceptance", parent_execution_id="driver", environment={"PATH": "/usr/bin:/bin"}, on_spawn=start)
    observation["thread"].join()
    terminal = json.loads(Path(observation["record"]["terminal_path"]).read_text())
    process = json.loads(Path(terminal["stdout_path"]).read_text())
    assert process["process_id"] > 0 and process["parent_process_id"] > 0 and process["ended_monotonic_ns"] >= process["started_monotonic_ns"]


def test_workload_gpu_activity_binds_profiler_process(tmp_path):
    tool_path = "/home/colivier/.local/rocm/bin/rocminfo"
    device_tool_path = "/home/colivier/.local/rocm/bin/amd-smi"
    _, _, probe, _ = _run_platform_probe(tmp_path, "amd", tool_path, device_tool_path, "activity-platform-info", "production-test")
    device, _ = _platform_device_candidates("amd", probe)[0]
    profiler_path = "/home/colivier/.local/rocm/bin/rocprofv3"
    prefix = str(tmp_path / "trace.json")
    smoke_code = _gpu_smoke_code("amd", "/home/colivier/.local/rocm/lib/libamdhip64.so", device)
    imports, worker_body = smoke_code.split("from pathlib import Path\n", 1)
    threaded_code = (
        imports + "from pathlib import Path\nimport threading\n"
        "def gpu_worker():\n"
        + "\n".join("    " + line for line in worker_body.splitlines())
        + "\nworker=threading.Thread(target=gpu_worker)\nworker.start()\nworker.join()\n"
    )
    argv = [
        profiler_path, "--runtime-trace", "--output-format", "json", "--output-file", prefix, "--",
        "/usr/bin/python3", "-c", threaded_code,
    ]
    trace_path = prefix + "_results.json"
    workload_argv = argv[argv.index("--") + 1:]
    result_digest = _digest({"test": DIGEST})
    process_observation_path = tmp_path / "workload-process.json"

    def observe_workload(process):
        document = json.loads(Path(trace_path).read_text())
        metadata = document["rocprofiler-sdk-tool"][0]["metadata"]
        observation = {
            "execution_id": "workload",
            "process_id": metadata["pid"],
            "parent_process_id": process.pid,
            "argv": workload_argv,
            "host": probe["host"],
            "host_id": probe["host_id"],
            "observation_kind": "direct-profiler-child",
            "started_monotonic_ns": metadata["init_time"],
            "ended_monotonic_ns": metadata["fini_time"],
            "result_digest": result_digest,
        }
        process_observation_path.write_bytes(json.dumps(observation, sort_keys=True, separators=(",", ":")).encode())

    run_execution = execute(
        argv,
        cwd=tmp_path,
        evidence_root=tmp_path,
        execution_id="workload",
        acceptance_run_id="production-test",
        environment=_gpu_environment("amd"),
        on_complete=observe_workload,
    )
    document = json.loads(Path(trace_path).read_text())
    metadata, records = _parse_rocprof_activity(document, device, probe["host"], probe["host_id"])
    assert any(record["thread_id"] != metadata["pid"] for record in records)
    activity = {
        "path": trace_path,
        "digest": "sha256:" + hashlib.sha256(Path(trace_path).read_bytes()).hexdigest(),
        "profiler": {
            "name": "rocprofv3",
            "version": "1.6.0",
            "format": "rocprofiler-sdk-json-v1",
            "path": profiler_path,
            "digest": "sha256:" + hashlib.sha256(Path(profiler_path).read_bytes()).hexdigest(),
        },
        "profiler_execution": run_execution,
        "execution_id": "workload",
        "process_id": metadata["pid"],
        "device": device,
        "result_digest": result_digest,
        "workload_argv": workload_argv,
        "workload_process": json.loads(process_observation_path.read_text()),
        "workload_process_observation": _host_observation_reference(process_observation_path),
        "records": records,
    }
    run = {
        "run_id": "production-run",
        "backend": "amd",
        "command": shlex.join(workload_argv),
        "platform_id": "amd-test",
        "acceptance_run_id": "production-test",
        "execution": run_execution,
        "result_digests": {"test": DIGEST},
        "workload_gpu_activity": activity,
    }
    data = {
        "evaluation_platforms": [{"id": "amd-test", "backend": "amd", "device": device, "host": probe["host"], "host_id": probe["host_id"]}],
        "components": [{"node_type": "leaf", "children": [], "validation_runs": [run]}],
    }
    _check_workload_gpu_activity(data)
    invalid = copy.deepcopy(data)
    invalid_activity = invalid["components"][0]["validation_runs"][0]["workload_gpu_activity"]
    trace_path = Path(invalid_activity["path"])
    original_trace = trace_path.read_bytes()
    document = json.loads(original_trace)
    copy_record = next(
        record for record in document["rocprofiler-sdk-tool"][0]["buffer_records"]["hip_api"]
        if any(argument.get("name") == "kind" and argument.get("value") == "DeviceToHost" for argument in record.get("args", []))
    )
    copy_record["thread_id"] += 1
    Path(invalid_activity["path"]).write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
    invalid_activity["digest"] = "sha256:" + hashlib.sha256(Path(invalid_activity["path"]).read_bytes()).hexdigest()
    with pytest.raises(ParityError, match="copy device association missing"):
        _parse_rocprof_activity(document, device, probe["host"], probe["host_id"])
    trace_path.write_bytes(original_trace)
    trace_document = json.loads(original_trace)
    host_only = copy.deepcopy(trace_document)
    tool = host_only["rocprofiler-sdk-tool"][0]
    operations = next(entry["operations"] for entry in tool["strings"]["buffer_records"] if entry["kind"] == "HIP_RUNTIME_API")
    copy_record = next(record for record in tool["buffer_records"]["hip_api"] if operations[record["operation"]] == "hipMemcpy")
    for argument in copy_record["args"]:
        if argument["name"] == "kind":
            argument["value"] = "HostToHost"
    tool["buffer_records"]["hip_api"] = [copy_record]
    tool["buffer_records"]["kernel_dispatch"] = []
    with pytest.raises(ParityError, match="no workload GPU operations"):
        _parse_rocprof_activity(host_only, device, probe["host"], probe["host_id"])
    wrong_device = copy.deepcopy(trace_document)
    tool = wrong_device["rocprofiler-sdk-tool"][0]
    operations = next(entry["operations"] for entry in tool["strings"]["buffer_records"] if entry["kind"] == "HIP_RUNTIME_API")
    for record in tool["buffer_records"]["hip_api"]:
        if operations[record["operation"]] == "hipSetDevice":
            for argument in record["args"]:
                if argument["name"] in {"device", "deviceId"}:
                    argument["value"] = "999"
    with pytest.raises(ParityError, match="copy device mismatch"):
        _parse_rocprof_activity(wrong_device, device, probe["host"], probe["host_id"])
    unrelated = copy.deepcopy(data)
    unrelated_activity = unrelated["components"][0]["validation_runs"][0]["workload_gpu_activity"]
    unrelated_process = copy.deepcopy(unrelated_activity["workload_process"])
    unrelated_process["parent_process_id"] += 1
    unrelated_observation_path = tmp_path / "unrelated-process.json"
    unrelated_observation_path.write_bytes(json.dumps(unrelated_process, sort_keys=True, separators=(",", ":")).encode())
    invocation = json.loads(Path(unrelated_activity["profiler_execution"]["invocation_path"]).read_text())
    os.utime(unrelated_observation_path, ns=(invocation["started_wall_ns"], invocation["started_wall_ns"]))
    unrelated_activity["workload_process"] = unrelated_process
    unrelated_activity["workload_process_observation"] = _host_observation_reference(unrelated_observation_path)
    with pytest.raises(ParityError, match="direct-child ancestry mismatch"):
        _check_workload_gpu_activity(unrelated)
    nvidia_run, nvidia_platform = _nvidia_activity_fixture(tmp_path)
    data["evaluation_platforms"].append(nvidia_platform)
    data["components"][0]["validation_runs"].append(nvidia_run)
    _check_workload_gpu_activity(data)


def test_post_workload_profiler_is_rejected(tmp_path):
    _, _, probe, _ = _run_platform_probe(
        tmp_path, "amd", "/home/colivier/.local/rocm/bin/rocminfo", "/home/colivier/.local/rocm/bin/amd-smi", "posthoc-platform-info", "production-test",
    )
    device, _ = _platform_device_candidates("amd", probe)[0]
    post_run = execute(
        ["/bin/sh", "-c", "printf 'no-op\\n'"],
        cwd=tmp_path,
        evidence_root=tmp_path,
        execution_id="posthoc",
        acceptance_run_id="production-test",
        environment={"PATH": "/usr/bin:/bin"},
    )
    prefix = str(tmp_path / "posthoc.json")
    argv = [
        "/home/colivier/.local/rocm/bin/rocprofv3", "--runtime-trace", "--output-format", "json", "--output-file", prefix, "--",
        "/usr/bin/python3", "-c", _gpu_smoke_code("amd", "/home/colivier/.local/rocm/lib/libamdhip64.so", device),
    ]
    profiler_execution = execute(
        argv,
        cwd=tmp_path,
        evidence_root=tmp_path,
        execution_id="posthoc-profiler",
        acceptance_run_id="production-test",
        parent_execution_id="posthoc",
        environment=_gpu_environment("amd"),
    )
    trace_path = prefix + "_results.json"
    document = json.loads(Path(trace_path).read_text())
    metadata, records = _parse_rocprof_activity(document, device, probe["host"], probe["host_id"])
    activity = {
        "path": trace_path,
        "digest": "sha256:" + hashlib.sha256(Path(trace_path).read_bytes()).hexdigest(),
        "profiler": {
            "name": "rocprofv3", "version": "1.6.0", "format": "rocprofiler-sdk-json-v1", "path": argv[0],
            "digest": "sha256:" + hashlib.sha256(Path(argv[0]).read_bytes()).hexdigest(),
        },
        "profiler_execution": profiler_execution,
        "execution_id": "posthoc",
        "process_id": metadata["pid"],
        "device": device,
        "result_digest": _digest({"test": DIGEST}),
        "records": records,
    }
    run = {
        "run_id": "posthoc-run", "backend": "amd", "platform_id": "amd-test", "acceptance_run_id": "production-test",
        "execution": post_run, "result_digests": {"test": DIGEST}, "workload_gpu_activity": activity,
    }
    data = {
        "evaluation_platforms": [{"id": "amd-test", "backend": "amd", "device": device, "host": probe["host"], "host_id": probe["host_id"]}],
        "components": [{"node_type": "leaf", "children": [], "validation_runs": [run]}],
    }
    with pytest.raises(ParityError, match="workload GPU profiler outside execution interval"):
        _check_workload_gpu_activity(data)


def test_production_parity_requires_workload_scoped_gpu_activity():
    data = ledger()
    mark_passing(data)
    data["acceptance_run"]["evidence_mode"] = "production"
    with pytest.raises(ParityError, match="missing workload GPU activity"):
        validate_ledger(data, full_parity=True)


def test_platform_probe_must_match_declared_hardware_identity():
    for field in ("host", "host_id", "driver", "device"):
        data = ledger()
        make_full_acceptance(data)
        platform = data["evaluation_platforms"][0]
        if field == "device":
            platform["device"]["uuid"] = "different-device-identity"
        else:
            platform[field] = "different-hardware-identity"
        platform["hardware_config_digest"] = _hardware_digest(platform)
        platform["device_config_digest"] = _device_digest(platform)
        message = "host/PID/target observation mismatch" if field in {"host", "host_id"} else f"physical platform {field} identity mismatch"
        with pytest.raises(ParityError, match=message):
            validate_ledger(data, full_parity=True)


@pytest.mark.parametrize("backend", ["amd", "nvidia"])
def test_physical_gpu_probe_binds_device(tmp_path, backend):
    if backend == "amd":
        tool_path = "/home/colivier/.local/rocm/bin/rocminfo"
        device_tool_path = "/home/colivier/.local/rocm/bin/amd-smi"
        library_path = "/home/colivier/.local/rocm/lib/libamdhip64.so"
    else:
        tool_path = device_tool_path = "/usr/bin/nvidia-smi"
        library_path = "/usr/lib/x86_64-linux-gnu/libcuda.so.1"
    info_execution, _, probe, _ = _run_platform_probe(tmp_path, backend, tool_path, device_tool_path, f"physical-info-{backend}", "physical-test")
    info = json.loads(Path(info_execution["terminal_path"]).read_text())
    probe = json.loads(Path(info["stdout_path"]).read_text())
    device, _ = _platform_device_candidates(backend, probe)[0]
    smoke_execution = execute(
        ["/usr/bin/python3", "-I", "-S", "-c", _gpu_smoke_code(backend, library_path, device)],
        cwd=tmp_path,
        evidence_root=tmp_path,
        execution_id=f"physical-smoke-{backend}",
        acceptance_run_id="physical-test",
        environment=_gpu_environment(backend),
    )
    terminal = json.loads(Path(smoke_execution["terminal_path"]).read_text())
    result = json.loads(Path(terminal["stdout_path"]).read_text())
    assert result["pci_bdf"] == device["pci_bdf"]
    assert result["library_digest"] == "sha256:" + hashlib.sha256(Path(library_path).read_bytes()).hexdigest()
    assert result["smoke_digest"] == "sha256:" + hashlib.sha256(b"\xa5" * 16).hexdigest()


def test_runtime_print_only_probe_is_rejected():
    data = ledger()
    make_full_acceptance(data)
    check = next(iter(data["acceptance_run"]["runtime_plugin_checks"].values()))
    execution = check["execution"]
    for kind in ("invocation", "terminal"):
        path = Path(execution[f"{kind}_path"])
        document = json.loads(path.read_text())
        document["argv"] = ["/usr/bin/python3", "-c", "import json; print('no-op')"]
        document["command"] = shlex.join(document["argv"])
        document["record_digest"] = _digest({key: value for key, value in document.items() if key != "record_digest"})
        path.write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
        execution[f"{kind}_digest"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    _refresh_detached_ledger(data)
    with pytest.raises(ParityError, match="runtime plugin probe argv mismatch"):
        validate_ledger(data, full_parity=True)


def test_native_oci_load_substituted_failure_is_rejected():
    data = ledger()
    make_full_acceptance(data)
    runtime = data["acceptance_run"]["driver_confinement"]["driver"]
    evidence_root = Path(runtime["record_path"]).parent
    execution = execute(
        ["/bin/sh", "-c", "printf 'does not contain a manifest.json\\n' >&2; exit 1"],
        cwd=evidence_root,
        evidence_root=evidence_root,
        execution_id="native-oci-load",
        acceptance_run_id=runtime["acceptance_run_id"],
        parent_execution_id=runtime["execution"]["parent_execution_id"],
        environment={"PATH": "/usr/bin:/bin"},
        source_commit=data["evaluation_commit"],
        source_tree_digest=data["baseline_catalog"]["source_tree_digest"],
    )
    runtime["native_oci_load_execution"] = execution
    record_path = Path(runtime["record_path"])
    record = json.loads(record_path.read_text())
    record["native_oci_load_execution"] = execution
    record["record_digest"] = _digest({key: value for key, value in record.items() if key != "record_digest"})
    record_path.write_bytes(json.dumps(record, sort_keys=True, separators=(",", ":")).encode())
    runtime["record_digest"] = record["record_digest"]
    _refresh_detached_ledger(data)
    with pytest.raises(ParityError, match="native OCI load command mismatch"):
        validate_ledger(data, full_parity=True)


def test_isolated_runtime_probes_and_wheel_import_layouts(tmp_path):
    library = tmp_path / "libprobe.so"
    library.write_bytes(_elf_fixture("amd"))
    execution = execute(
        ["/usr/bin/python3", "-I", "-S", "-B", "-c", _runtime_plugin_probe_code(str(library))],
        cwd=tmp_path,
        evidence_root=tmp_path,
        execution_id="isolated-plugin",
        acceptance_run_id="runtime-test",
        environment=_runtime_probe_environment(),
    )
    terminal = json.loads(Path(execution["terminal_path"]).read_text())
    output = json.loads(Path(terminal["stdout_path"]).read_text())
    assert str(library.resolve()) in output["mapped"]
    wheel_path = tmp_path / "multi.whl"
    wheel_path.write_bytes(_wheel_fixture("amd", multi_import=True))
    targets = _python_import_targets(wheel_path, wheel_path.name)
    assert {target["module"]: target["namespace"] for target in targets.values()} == {
        "actual_package": False,
        "namespace_package": True,
        "single_module": False,
        "data_namespace": True,
        "data_package": False,
    }
    wheel_root = tmp_path / "imports"
    with zipfile.ZipFile(wheel_path) as wheel:
        wheel.extractall(wheel_root)
    _check_wheel_installation(wheel_path, wheel_root, wheel_path.name)
    for name, target in targets.items():
        import_root = wheel_root / target["install_prefix"]
        module_path = wheel_root / target["member"]
        execution = execute(
            ["/usr/bin/python3", "-I", "-S", "-B", "-c", _runtime_python_probe_code(target["module"], str(import_root), str(module_path), target["namespace"])],
            cwd=tmp_path,
            evidence_root=tmp_path,
            execution_id=f"isolated-import-{target['module']}",
            acceptance_run_id="runtime-test",
            environment=_runtime_probe_environment(),
        )
        terminal = json.loads(Path(execution["terminal_path"]).read_text())
        output = json.loads(Path(terminal["stdout_path"]).read_text())
        assert output["path"] == str(module_path)


def test_native_package_initializer_import(tmp_path):
    source = tmp_path / "package.c"
    source.write_text(
        "#include <Python.h>\n"
        "static struct PyModuleDef definition = {PyModuleDef_HEAD_INIT, \"actual_package\", NULL, -1, NULL};\n"
        "PyMODINIT_FUNC PyInit_actual_package(void) { return PyModule_Create(&definition); }\n"
    )
    suffix = subprocess.run(["python3-config", "--extension-suffix"], check=True, capture_output=True, text=True).stdout.strip()
    includes = subprocess.run(["python3-config", "--includes"], check=True, capture_output=True, text=True).stdout.split()
    output = tmp_path / f"__init__{suffix}"
    subprocess.run(["/usr/bin/cc", "-shared", "-fPIC", *includes, str(source), "-o", str(output)], check=True, capture_output=True)
    wheel_path = tmp_path / "native-package.whl"
    wheel_path.write_bytes(_wheel_fixture("amd", multi_import=True, native_package_content=output.read_bytes(), native_package_suffix=suffix, tag="cp312-cp312-linux_x86_64"))
    targets = _python_import_targets(wheel_path, wheel_path.name)
    target = next(target for target in targets.values() if target["module"] == "actual_package")
    assert target["namespace"] is False and target["member"].endswith(suffix)
    wheel_root = tmp_path / "native-import"
    with zipfile.ZipFile(wheel_path) as wheel:
        wheel.extractall(wheel_root)
    _check_wheel_installation(wheel_path, wheel_root, wheel_path.name)
    module_path = wheel_root / target["member"]
    execution = execute(
        ["/usr/bin/python3", "-I", "-S", "-B", "-c", _runtime_python_probe_code("actual_package", str(wheel_root), str(module_path), False)],
        cwd=tmp_path,
        evidence_root=tmp_path,
        execution_id="native-package-import",
        acceptance_run_id="runtime-test",
        environment=_runtime_probe_environment(),
    )
    terminal = json.loads(Path(execution["terminal_path"]).read_text())
    result = json.loads(Path(terminal["stdout_path"]).read_text())
    assert result["path"] == str(module_path)
    assert str(module_path) in result["mapped"]


def test_rdma_primary_endpoint_must_be_the_test_execution(tmp_path):
    test_id = "rdma-a-b"
    evidence = {
        "evidence_path": "rdma.json",
        "run_id": "rdma-run",
        "test_id": test_id,
        "execution_id": "primary",
        "result_digest": DIGEST,
        "endpoint_platform_ids": ["amd-a", "amd-b"],
        "rdma_interfaces": {"amd-a": "rdma0", "amd-b": "rdma0"},
    }
    digest = _digest(evidence)
    (tmp_path / "rdma.json").write_bytes(json.dumps(evidence, sort_keys=True, separators=(",", ":")).encode())
    run = {
        "run_id": "rdma-run", "evidence_root": str(tmp_path),
        "result_digests": {test_id: DIGEST}, "rdma_evidence_digests": {test_id: digest},
        "endpoint_platform_ids": ["amd-a", "amd-b"], "rdma_interfaces": {"amd-a": "rdma0", "amd-b": "rdma0"},
    }
    test = {
        "test_id": test_id, "execution": {"execution_id": "primary"},
        "endpoint_executions": {"amd-a": {"execution_id": "substituted"}, "amd-b": {"execution_id": "remote"}},
    }
    with pytest.raises(ParityError, match="RDMA primary endpoint execution mismatch"):
        _check_rdma_evidence(run, test, {digest: evidence}, {})


def test_rdma_endpoint_observation_binds_host_and_device(tmp_path):
    tool_path = "/home/colivier/.local/rocm/bin/rocminfo"
    device_tool_path = "/home/colivier/.local/rocm/bin/amd-smi"
    info_execution, _, probe, query_executions = _run_platform_probe(tmp_path, "amd", tool_path, device_tool_path, "rdma-platform-info", "rdma-test")
    device, _ = _platform_device_candidates("amd", probe)[0]
    command = ["/bin/sh", "-c", "printf 'rdma-test\\n'"]
    command_execution = execute(
        command,
        cwd=tmp_path,
        evidence_root=tmp_path,
        execution_id="rdma-command",
        acceptance_run_id="rdma-test",
        environment={"PATH": f"{tmp_path}/commands:/usr/bin:/bin"},
    )
    command_terminal = json.loads(Path(command_execution["terminal_path"]).read_text())
    output_paths = {
        name: json.loads(Path(execution["terminal_path"]).read_text())["stdout_path"]
        for name, execution in query_executions.items()
    }
    observation_path = tmp_path / "observation.json"
    code = _rdma_endpoint_observation_code(
        "amd", output_paths["gpu"], output_paths["device"], command_execution["execution_id"], command_terminal["stdout_path"], command_terminal["stderr_path"],
        command_terminal["exit_code"], device["uuid"], "rdma-test0", str(observation_path), False,
    )
    execution = execute(
        ["/usr/bin/python3", "-I", "-S", "-B", "-c", code],
        cwd=tmp_path,
        evidence_root=tmp_path,
        execution_id="rdma-endpoint",
        acceptance_run_id="rdma-test",
        environment={"PATH": f"{tmp_path}/commands:/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"},
    )
    terminal = json.loads(Path(execution["terminal_path"]).read_text())
    observation = json.loads(observation_path.read_text())
    assert observation["process_id"] == terminal["process_id"]
    assert observation["host"] == probe["host"] and observation["host_id"] == probe["host_id"]
    assert observation["device_uuid"] == device["uuid"]
    assert observation["stdout_digest"] == terminal["stdout_digest"]
    assert observation["exit_code"] == 0
    failing = execute(
        ["/usr/bin/python3", "-I", "-S", "-B", "-c", _rdma_endpoint_observation_code("amd", output_paths["gpu"], output_paths["device"], command_execution["execution_id"], command_terminal["stdout_path"], command_terminal["stderr_path"], command_terminal["exit_code"], device["uuid"], "rdma-test0", str(tmp_path / "missing.json"), True)],
        cwd=tmp_path,
        evidence_root=tmp_path,
        execution_id="rdma-missing-interface",
        acceptance_run_id="rdma-test",
        environment={"PATH": f"{tmp_path}/commands:/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert failing["exit_code"] != 0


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


def test_observer_spawn_failure_is_not_success(tmp_path):
    def fail_observer(_process):
        raise RuntimeError("observer failed")

    execution = execute(
        ["/bin/sh", "-c", "exit 0"],
        cwd=tmp_path,
        evidence_root=tmp_path,
        execution_id="observer-failure",
        acceptance_run_id="acceptance",
        environment={"PATH": "/usr/bin:/bin"},
        on_spawn=fail_observer,
    )
    assert execution["exit_code"] != 0
    with pytest.raises(ValueError, match="execution observer failure"):
        validate_execution_record(execution, acceptance_run_id="acceptance", require_success=False)


def test_observer_failure_kills_and_reaps_resistant_child(tmp_path, monkeypatch):
    def fail_observer(_process):
        raise RuntimeError("observer failed")

    def fail_terminate(_process):
        raise RuntimeError("termination race")

    monkeypatch.setattr(subprocess.Popen, "terminate", fail_terminate)
    started = time.monotonic()
    execution = execute(
        ["/usr/bin/python3", "-c", "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"],
        cwd=tmp_path,
        evidence_root=tmp_path,
        execution_id="observer-resistant-child",
        acceptance_run_id="acceptance",
        environment={"PATH": "/usr/bin:/bin"},
        on_spawn=fail_observer,
    )
    assert execution["exit_code"] != 0
    assert time.monotonic() - started < 5
    with pytest.raises(ValueError, match="execution observer failure"):
        validate_execution_record(execution, acceptance_run_id="acceptance", require_success=False)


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


def test_host_execution_rejects_loader_hooks_and_forged_hook_envelopes(tmp_path):
    with pytest.raises(ValueError, match="cannot use LD_PRELOAD or LD_AUDIT"):
        execute(
            ["/bin/true"], cwd=tmp_path, evidence_root=tmp_path, execution_id="preload",
            acceptance_run_id="acceptance", environment={"PATH": "/usr/bin:/bin", "LD_PRELOAD": "/tmp/hook.so"},
            activity_trace=True,
        )
    execution = execute(
        ["/bin/true"], cwd=tmp_path, evidence_root=tmp_path, execution_id="forged-hook",
        acceptance_run_id="acceptance", environment={"PATH": "/usr/bin:/bin"}, activity_trace=True,
    )
    for kind in ("invocation", "terminal"):
        path = Path(execution[f"{kind}_path"])
        document = json.loads(path.read_text())
        document["environment"]["LD_AUDIT"] = "/tmp/hook.so"
        document["environment_digest"] = canonical_digest(document["environment"])
        document["record_digest"] = canonical_digest({key: value for key, value in document.items() if key != "record_digest"})
        path.write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
        execution[f"{kind}_digest"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="uses a loader hook"):
        validate_execution_record(execution, acceptance_run_id="acceptance")


def _nested_zstd_oci_layout(root, extra_members=(), include_payload=True):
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
        if include_payload:
            member = tarfile.TarInfo("etc/deepstream-probe.txt")
            member.size = len(payload)
            member.mode = 0o640
            archive.addfile(member, io.BytesIO(payload))
        for extra in extra_members:
            member = tarfile.TarInfo(extra["path"])
            member.mode = 0o640
            if extra.get("type") == "symlink":
                member.type = tarfile.SYMTYPE
                member.linkname = extra["target"]
                archive.addfile(member)
            else:
                content = extra.get("content", b"")
                member.size = len(content)
                archive.addfile(member, io.BytesIO(content))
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


def test_inventory_handles_c_shell_continuations_and_huggingface():
    content = (
        b"typedef unsigned char guchar;\n"
        b"const guchar *new;\n"
        b"extern void *dlopen(const char *, int);\n"
        b"void *load(void) { return dlopen(\"libprobe.so\", 0); }\n"
    )
    loads = _clang_dynamic_loads("probe.c", content, shutil.which("clang") or "/usr/bin/clang", [])
    assert [expression for _, expression in loads] == ['"libprobe.so"']
    assert _shell_logical_text("git clone --depth 1 \\\n  https://example.invalid/repo.git \\\n  /tmp/repo").split() == ["git", "clone", "--depth", "1", "https://example.invalid/repo.git", "/tmp/repo"]
    revision = "1" * 40
    _, downloads = _python_dynamic_inventory(
        "fetch.py",
        f"hf_hub_download(repo_id='org/model', filename='weights.onnx', revision='{revision}')\n"
        f"snapshot_download(repo_id='org/model', revision='{revision}')\n"
        f"AutoModel.from_pretrained('org/model', revision='{revision}')\n"
        f"hf_hub_download(repo_id='org/dataset', repo_type='dataset', filename='data.json', revision='{revision}')\n"
        f"revision = '{revision}'\n"
        "snapshot_download(repo_id='org/dataset', repo_type='dataset', revision=requested_revision)\n"
        "snapshot_download(repo_id='org/dataset', repo_type='dataset', revision=requested_revision)\n"
        "AutoModel.from_pretrained('org/model', 'config.json')\n"
        "AutoModel.from_pretrained('./local-model')\n",
        resolved_revisions={
            "fetch.py:snapshot_download:6:0:'org/dataset':requested_revision": revision,
            "fetch.py:snapshot_download:7:0:'org/dataset':requested_revision": "2" * 40,
        },
    )
    assert [download["url"] for download in downloads] == [
        f"https://huggingface.co/org/model/resolve/{revision}/weights.onnx",
        f"https://huggingface.co/org/model/tree/{revision}",
        f"https://huggingface.co/org/model/tree/{revision}",
        f"https://huggingface.co/datasets/org/dataset/resolve/{revision}/data.json",
        f"https://huggingface.co/datasets/org/dataset/tree/{revision}",
        f"https://huggingface.co/datasets/org/dataset/tree/{'2' * 40}",
        None,
    ]
    assert [download["revision"] for download in downloads] == [revision, revision, revision, revision, revision, "2" * 40, None]
    assert [download["kind"] for download in downloads] == ["file", "snapshot", "snapshot", "file", "snapshot", "snapshot", "snapshot"]


def test_snapshot_release_requires_complete_tree(tmp_path):
    revision = "1" * 40
    url = f"https://huggingface.co/org/model/tree/{revision}"
    asset = _snapshot_release_asset("fetch.py", tmp_path / "snapshot", {"config.json": b"{}\n", "weights.bin": b"weights\n", "empty/.keep": b""})
    records = _release_inventory(url, asset)
    assert all(any(record["origin"].endswith(f":{name}") for record in records) for name in ("config.json", "weights.bin"))
    (tmp_path / "snapshot" / "weights.bin").write_bytes(b"changed\n")
    with pytest.raises(ParityError, match="offline snapshot digest mismatch"):
        _release_inventory(url, asset)


def test_dynamic_huggingface_revision_uses_typed_mapping():
    data = ledger()
    mark_passing(data)
    data["acceptance_run"]["resolved_revisions"] = {"fetch.py:snapshot_download:6:0:'org/dataset':requested_revision": "1" * 40}
    validate_ledger(data)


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
        "sequence_id": "default",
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
    alignment = {
        (("default", ground_truth), ("default", prediction)): value
        for (ground_truth, prediction), value in alignment.items()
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


def test_execution_census_deduplicates_shared_records_only(tmp_path):
    execution = {"execution_id": "shared-cache", "acceptance_run_id": "acceptance"}
    inspection = {"inspection": {"loader_cache": {"execution": execution}}}
    inspection_path = tmp_path / "conversion.json"
    inspection_path.write_bytes(json.dumps(inspection, sort_keys=True, separators=(",", ":")).encode())
    runtime = {
        "archive_inspection": inspection,
        "docker_load_conversion": {
            "oci_inspection_path": str(inspection_path),
            "oci_inspection_digest": "sha256:" + hashlib.sha256(inspection_path.read_bytes()).hexdigest(),
        },
    }
    assert _oci_nested_executions(runtime) == [execution]
    records = [{"execution": execution}, {"execution": copy.deepcopy(execution)}]
    assert _execution_census(records) == [{"execution": execution}]
    conflicting = {"execution": {**execution, "exit_code": 1}}
    census = _execution_census([*records, conflicting])
    assert len(census) == 2
    with pytest.raises(ParityError, match="duplicate execution IDs"):
        _unique([record["execution"]["execution_id"] for record in census], "execution IDs")


def test_oci_execution_aliases_and_launch_census_conflicts_are_rejected():
    execution = {"execution_id": "run-oci", "invocation_digest": DIGEST}
    data = {
        "acceptance_run": {
            "driver_execution": execution,
            "driver_confinement": {"driver": {"execution": copy.deepcopy(execution)}},
        },
        "components": [{
            "node_type": "leaf", "children": [],
            "validation_runs": [{"run_id": "oci-run", "execution": execution, "oci_runtime": {"execution": copy.deepcopy(execution)}}],
        }],
    }
    _check_oci_execution_aliases(data)
    census = _execution_census([
        {"execution": data["components"][0]["validation_runs"][0]["execution"]},
        {"execution": data["components"][0]["validation_runs"][0]["oci_runtime"]["execution"]},
    ])
    assert len(census) == 1
    data["components"][0]["validation_runs"][0]["oci_runtime"]["execution"] = {**execution, "invocation_digest": "sha256:" + "1" * 64}
    with pytest.raises(ParityError, match="validation run/OCI execution identity mismatch"):
        _check_oci_execution_aliases(data)
    conflicting = _execution_census([
        {"execution": execution},
        {"execution": data["components"][0]["validation_runs"][0]["oci_runtime"]["execution"]},
    ])
    with pytest.raises(ParityError, match="duplicate execution IDs"):
        _unique([record["execution"]["execution_id"] for record in conflicting], "execution IDs")
    data["acceptance_run"]["driver_confinement"]["driver"]["execution"] = {**execution, "execution_id": "other-driver"}
    with pytest.raises(ParityError, match="acceptance driver/OCI execution identity mismatch"):
        _check_oci_execution_aliases(data)


def test_host_driver_confinement_aggregate_is_loaded_and_compared(tmp_path):
    path = tmp_path / "confinement.json"
    confinement = {"record_path": str(path), "record_type": "host_driver_confinement", "driver": {"execution_id": "driver"}}
    confinement["record_digest"] = _digest(confinement)
    path.write_bytes(json.dumps(confinement, sort_keys=True, separators=(",", ":")).encode())
    _check_host_driver_confinement_record(confinement)
    document = json.loads(path.read_text())
    document["driver"]["execution_id"] = "substituted-driver"
    document["record_digest"] = _digest({key: value for key, value in document.items() if key != "record_digest"})
    path.write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
    with pytest.raises(ParityError, match="aggregate content mismatch"):
        _check_host_driver_confinement_record(confinement)


def _network_denial_fixture(tmp_path, event_changes=None, stream="stdout"):
    event = {
        "rocm_confinement_event": 1, "kind": "network", "operation": "connect",
        "result": "denied", "observed_exit": 2,
        **(event_changes or {}),
    }
    source = (
        "import json,sys\n"
        f"event={event!r}\n"
        f"sys.{stream}.write(json.dumps(event,sort_keys=True,separators=(',',':'))+'\\n')\n"
        "raise SystemExit(2)\n"
    )
    execution = execute(
        ["/usr/bin/python3", "-c", source], cwd=tmp_path, evidence_root=tmp_path,
        execution_id="network-denial-test", acceptance_run_id="acceptance",
        parent_execution_id="driver", environment={"PATH": "/usr/bin:/bin"},
    )
    evidence = validate_execution_record(execution, acceptance_run_id="acceptance", parent_execution_id="driver", require_success=False)
    kind = (event_changes or {}).get("kind", "network")
    events = _probe_execution_events(evidence, kind)
    attempts = [{
        "operation": bound["event"]["operation"], "denied": bound["event"]["result"] == "denied",
        "source_path": bound["source_path"], "source_digest": bound["source_digest"],
    } for bound in events]
    document = {
        "acceptance_run_id": "acceptance", "probe_id": "network_probe", "observation_mode": "events",
        "executions": [{"execution": execution, "command": json.loads(Path(execution["terminal_path"]).read_text())["command"]}],
        "observations": {"attempts": attempts, "network_disabled": True},
    }
    path = tmp_path / "network-probe.json"
    path.write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
    acceptance = {
        "id": "acceptance", "driver_execution": {"execution_id": "driver"},
        "network_probe_path": str(path),
        "network_probe_digest": "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    return acceptance, evidence


def test_confinement_denials_are_recomputed_and_execution_bound(tmp_path):
    network_root = tmp_path / "network"
    network_root.mkdir()
    acceptance, _ = _network_denial_fixture(network_root)
    package_root = tmp_path / "package"
    package_root.mkdir()
    package_acceptance, _ = _network_denial_fixture(package_root, {"kind": "package_manager", "manager": "apt"})

    def confined_run(document_path):
        document = json.loads(document_path.read_text())
        execution = document["executions"][0]["execution"]
        terminal = json.loads(Path(execution["terminal_path"]).read_text())
        return {
            "execution": execution,
            "container_exit_code": execution["exit_code"],
            "in_container_output": {
                "stdout_path": terminal["stdout_path"], "stdout_digest": terminal["stdout_digest"],
                "stderr_path": terminal["stderr_path"], "stderr_digest": terminal["stderr_digest"],
            },
        }, document

    network_run, network_document = confined_run(Path(acceptance["network_probe_path"]))
    network_events = _probe_events(network_run, "network")
    package_run, package_document = confined_run(Path(package_acceptance["network_probe_path"]))
    package_events = _probe_events(package_run, "package_manager")
    package_result = {"manager": "apt", "run": package_run, "events": package_events, "denied": True}
    package_document["probe_id"] = "package_manager_probe"
    package_document["observations"] = {"managers": ["apt"], "all_denied": True, "runs": [package_result]}
    package_path = package_root / "package-manager.json"
    package_path.write_bytes(json.dumps(package_document, sort_keys=True, separators=(",", ":")).encode())
    acceptance["package_manager_probe_path"] = str(package_path)
    acceptance["package_manager_probe_digest"] = "sha256:" + hashlib.sha256(package_path.read_bytes()).hexdigest()
    confinement = {
        "network_probe": network_run,
        "network_events": network_events,
        "network_denied": True,
        "network_disabled": True,
        "package_manager_probes": [package_result],
        "package_managers_denied": True,
        "package_managers_disabled": True,
    }
    _check_confinement_denials(acceptance, confinement)

    false_aggregate = copy.deepcopy(confinement)
    false_aggregate["network_probe"]["container_exit_code"] = 0
    with pytest.raises(ParityError, match="confined network denial aggregate mismatch"):
        _check_confinement_denials(acceptance, false_aggregate)

    network_document = copy.deepcopy(network_document)
    network_document["executions"][0]["execution"]["execution_id"] = "unrelated-probe-execution"
    network_path = Path(acceptance["network_probe_path"])
    network_path.write_bytes(json.dumps(network_document, sort_keys=True, separators=(",", ":")).encode())
    acceptance["network_probe_digest"] = "sha256:" + hashlib.sha256(network_path.read_bytes()).hexdigest()
    with pytest.raises(ParityError, match="network probe/confinement execution binding mismatch"):
        _check_confinement_denials(acceptance, confinement)


def test_denial_events_are_derived_from_validated_streams(tmp_path):
    acceptance, evidence = _network_denial_fixture(tmp_path)
    _check_probe(acceptance, "network_probe", False)
    document_path = Path(acceptance["network_probe_path"])
    original = json.loads(document_path.read_text())

    def expect_failure(update, message):
        document = copy.deepcopy(original)
        update(document)
        document_path.write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
        acceptance["network_probe_digest"] = "sha256:" + hashlib.sha256(document_path.read_bytes()).hexdigest()
        with pytest.raises(ParityError, match=message):
            _check_probe(acceptance, "network_probe", False)

    expect_failure(lambda document: document["observations"]["attempts"][0].update(source_path=str(tmp_path / "unrelated.json")), "event coverage/content mismatch")
    other_stream = "stderr"
    expect_failure(lambda document: document["observations"]["attempts"][0].update(source_path=evidence["terminal"][f"{other_stream}_path"]), "event coverage/content mismatch")


def test_denial_events_reject_allowed_wrong_manager_and_mismatched_exit(tmp_path):
    with pytest.raises(ParityError, match="denial operation missing"):
        _network_denial_fixture(tmp_path, {"result": "allowed"})
    with pytest.raises(ParityError, match="event exit mismatch"):
        _network_denial_fixture(tmp_path, {"observed_exit": 0})
    _, evidence = _network_denial_fixture(tmp_path, {"kind": "package_manager", "manager": "apt"})
    with pytest.raises(ParityError, match="manager mismatch"):
        _probe_execution_events(evidence, "package_manager", "pip")


def test_package_probe_duplicate_executions_cannot_hide_manager_results(tmp_path):
    acceptance, evidence = _network_denial_fixture(tmp_path, {"kind": "package_manager", "manager": "apt"})
    path = Path(acceptance.pop("network_probe_path"))
    acceptance["package_manager_probe_path"] = str(path)
    acceptance["package_manager_probe_digest"] = acceptance.pop("network_probe_digest")
    document = json.loads(path.read_text())
    item = document["executions"][0]
    result = {
        "manager": "apt",
        "events": _probe_execution_events(evidence, "package_manager", "apt"),
        "denied": True,
        "run": {"execution": item["execution"]},
    }
    document["probe_id"] = "package_manager_probe"
    document["executions"] = [item, copy.deepcopy(item)]
    document["observations"] = {
        "runs": [result, {**copy.deepcopy(result), "manager": "pip"}],
        "all_denied": True,
    }
    path.write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
    acceptance["package_manager_probe_digest"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ParityError, match="manager mismatch"):
        _check_probe(acceptance, "package_manager_probe", False)


def test_native_only_namespace_and_exact_wheel_installation(tmp_path):
    wheel_path = tmp_path / "ns-0.0-py3-none-any.whl"
    native = _elf_fixture("amd")
    members = {
        "pkg/_native.so": native,
        "ns-0.0.dist-info/METADATA": b"Metadata-Version: 2.1\nName: ns\nVersion: 0.0\n",
        "ns-0.0.dist-info/WHEEL": b"Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: py3-none-any\n",
    }
    record_name = "ns-0.0.dist-info/RECORD"
    rows = []
    for name, content in members.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).rstrip(b"=").decode()
        rows.append(f"{name},sha256={digest},{len(content)}")
    rows.append(f"{record_name},,")
    members[record_name] = ("\n".join(rows) + "\n").encode()
    with zipfile.ZipFile(wheel_path, "w") as wheel:
        for name, content in members.items():
            wheel.writestr(name, content)
    targets = _python_import_targets(wheel_path, wheel_path.name)
    assert len(targets) == 1
    target = next(iter(targets.values()))
    assert target["module"] == "pkg" and target["namespace"] is True
    wheel_root = tmp_path / "installed"
    with zipfile.ZipFile(wheel_path) as wheel:
        wheel.extractall(wheel_root)
    _check_wheel_installation(wheel_path, wheel_root, wheel_path.name)
    (wheel_root / "pkg" / "unrecorded.so").write_bytes(native)
    with pytest.raises(ParityError, match="wheel installation file coverage mismatch"):
        _check_wheel_installation(wheel_path, wheel_root, wheel_path.name)


def _inventory_source_arguments(root, source, filename="instructions.sh"):
    _test_git(root, "init", "-q")
    _test_git(root, "config", "user.name", "Parity Test")
    _test_git(root, "config", "user.email", "parity@example.invalid")
    (root / filename).write_text(source)
    _test_git(root, "add", filename)
    _test_git(root, "commit", "-q", "-m", "source instructions")
    return {
        "repository": root,
        "commit": _test_git(root, "rev-parse", "HEAD"),
        "gitlink_roots": {},
        "owner_rules": [{"prefix": "", "component_id": "probe", "behavior_id": "probe/artifact"}],
        "frontend": {"path": shutil.which("clang") or "/usr/bin/clang", "arguments": []},
        "dependency_locks": {},
        "resolved_urls": {},
        "runtime_inventory": {},
        "offline_assets": {},
    }


@pytest.mark.parametrize("url,message", [
    ("https://example.invalid/model.onnx", "missing offline input asset"),
    ("https://example.invalid/raw/main/model.onnx", "mutable downloaded content"),
])
def test_source_url_semantics_use_each_occurrence_position(tmp_path, url, message):
    source = f"Documentation mentions {url} first.\ncurl -L {url} -o model.onnx\n"
    arguments = _inventory_source_arguments(tmp_path, source)
    with pytest.raises(ParityError, match=message):
        _source_inventory(**arguments)


@pytest.mark.parametrize("command", ["curl --fail --location", "wget --output-document model.onnx", "docker pull"])
def test_multiline_shell_downloads_require_offline_non_archive_inputs(tmp_path, command):
    source = f"{command} \\\n  https://example.invalid/model.onnx\n"
    arguments = _inventory_source_arguments(tmp_path, source)
    with pytest.raises(ParityError, match="missing offline input asset"):
        _source_inventory(**arguments)


@pytest.mark.parametrize("kind", [None, "archive", "snapshot"])
def test_continued_non_archive_download_rejects_non_file_evidence(tmp_path, kind):
    url = "https://example.invalid/model.onnx"
    source = f"curl --fail --location \\\n  {url}\n"
    arguments = _inventory_source_arguments(tmp_path, source)
    asset = _python_offline_file_asset(tmp_path / "model.onnx", url)
    if kind is None:
        asset.pop("kind")
    else:
        asset["kind"] = kind
    arguments["offline_assets"] = {url: asset}
    with pytest.raises(ParityError, match=f"non-archive download requires file evidence for {url}"):
        _source_inventory(**arguments)


def test_continued_non_archive_download_accepts_file_evidence(tmp_path):
    url = "https://example.invalid/model.onnx"
    source = f"wget --output-document model.onnx \\\n  {url}\n"
    arguments = _inventory_source_arguments(tmp_path, source)
    arguments["offline_assets"] = {url: _python_offline_file_asset(tmp_path / "model.onnx", url)}
    records = _source_inventory(**arguments)
    assert any(record["category"] == "release" and record["origin"] == f"release:instructions.sh:{url}" for record in records)


def test_python_from_import_is_not_container_stage_provenance(tmp_path):
    source = "from huggingface_hub import hf_hub_download as fetch\n"
    arguments = _inventory_source_arguments(tmp_path, source, "fetch.py")
    records = _source_inventory(**arguments)
    assert not any(record["category"] in {"container-definition", "container-base"} for record in records)


@pytest.mark.parametrize("filename", ["Dockerfile", "container.recipe"])
def test_container_definition_context_preserves_stage_inventory(tmp_path, filename):
    definition = (
        "FROM scratch AS base\n"
        "COPY --from=busybox /etc/passwd /passwd\n"
        "RUN echo ready\n"
        "FROM busybox AS final\n"
        "COPY --from=base /etc/passwd /passwd\n"
    )
    arguments = _inventory_source_arguments(tmp_path, definition, filename)
    records = _source_inventory(**arguments)
    assert any(record["category"] == "container-definition" and record["origin"] == f"container-definition:{filename}" for record in records)
    assert {
        record["origin"] for record in records if record["category"] == "container-base"
    } == {f"base:{filename}:scratch", f"base:{filename}:busybox"}


def test_multiline_docker_pull_uses_logical_container_instruction(tmp_path):
    arguments = _inventory_source_arguments(tmp_path, "docker pull \\\n  registry.example.invalid/rocm/image:1.0\n")
    records = _source_inventory(**arguments)
    assert any(record["category"] == "container-base" and record["origin"] == "base:instructions.sh:registry.example.invalid/rocm/image:1.0" for record in records)


@pytest.mark.parametrize("command", ["curl -fL", "wget -O payload.bin", "docker pull"])
def test_shell_variable_downloads_require_resolved_offline_inputs(tmp_path, command):
    source = f"PAYLOAD_URL=https://example.invalid/payload.bin\n{command} \"$PAYLOAD_URL\" -o payload.bin\n"
    arguments = _inventory_source_arguments(tmp_path, source)
    with pytest.raises(ParityError, match="missing offline input asset"):
        _source_inventory(**arguments)


def test_unresolved_shell_download_variable_fails_closed(tmp_path):
    arguments = _inventory_source_arguments(tmp_path, "curl -fL \"$MISSING_URL\" -o payload.bin\n")
    with pytest.raises(ParityError, match="unresolved shell download URL"):
        _source_inventory(**arguments)


def test_shell_variable_docker_image_is_expanded(tmp_path):
    arguments = _inventory_source_arguments(tmp_path, "IMAGE=registry.example.invalid/rocm/image:1.0\ndocker pull \"$IMAGE\"\n")
    records = _source_inventory(**arguments)
    assert any(record["category"] == "container-base" and record["origin"] == "base:instructions.sh:registry.example.invalid/rocm/image:1.0" for record in records)


def test_shell_download_typed_resolver_is_supported(tmp_path):
    url = "https://example.invalid/typed-payload.bin"
    arguments = _inventory_source_arguments(tmp_path, "curl -fL \"$PAYLOAD_URL\" -o payload.bin\n")
    arguments["resolved_urls"] = {"instructions.sh:$PAYLOAD_URL": url}
    with pytest.raises(ParityError, match="missing offline input asset"):
        _source_inventory(**arguments)


def test_download_decoy_comment_cannot_replace_expanded_payload_url(tmp_path):
    source = (
        "PAYLOAD_URL=https://example.invalid/actual-payload.tar\n"
        "curl -fL \"$PAYLOAD_URL\" -o payload.tar # https://example.invalid/decoy-payload.tar\n"
    )
    arguments = _inventory_source_arguments(tmp_path, source)
    with pytest.raises(ParityError, match="actual-payload.tar"):
        _source_inventory(**arguments)


def test_download_expansion_uses_assignment_reaching_exact_occurrence(tmp_path):
    source = "VERSION=old\ncurl \"https://example.invalid/$VERSION/model.tar\"\nVERSION=new\n"
    arguments = _inventory_source_arguments(tmp_path, source)
    with pytest.raises(ParityError, match="example.invalid/old/model.tar"):
        _source_inventory(**arguments)


def test_fetchcontent_expansion_uses_assignment_reaching_declaration(tmp_path):
    revision = "1" * 40
    source = (
        "set(VERSION old)\n"
        "FetchContent_Declare(foo GIT_REPOSITORY https://example.invalid/$VERSION/repository.git GIT_TAG "
        + revision + ")\nset(VERSION new)\n"
    )
    arguments = _inventory_source_arguments(tmp_path, source)
    arguments["dependency_locks"] = {
        "instructions.sh:foo": {"repository": "https://example.invalid/new/repository.git", "revision": revision},
    }
    with pytest.raises(ParityError, match="dependency lock identity mismatch"):
        _source_inventory(**arguments)


def test_nested_shell_download_variables_expand_to_fixed_point(tmp_path):
    source = "BASE=https://example.invalid\nPAYLOAD=$BASE/model.tar\ncurl -fL \"$PAYLOAD\" -o model.tar\n"
    arguments = _inventory_source_arguments(tmp_path, source)
    with pytest.raises(ParityError, match="missing offline release asset for https://example.invalid/model.tar"):
        _source_inventory(**arguments)


def test_residual_shell_download_reference_fails_closed(tmp_path):
    arguments = _inventory_source_arguments(tmp_path, "PAYLOAD=$PAYLOAD\ncurl -fL \"$PAYLOAD\" -o model.tar\n")
    with pytest.raises(ParityError, match="residual shell download reference|fixed point"):
        _source_inventory(**arguments)


def test_try_star_downloads_receive_scoped_inventory_analysis():
    source = "import requests\ntry:\n    requests.get('https://example.invalid/model.onnx')\nexcept* Exception:\n    pass\n"
    _, downloads = _python_dynamic_inventory("try-star.py", source)
    assert [download["url"] for download in downloads] == ["https://example.invalid/model.onnx"]


def test_git_clone_checkout_sequence_binds_locked_revision():
    first = "1" * 40
    second = "2" * 40
    repository = "https://example.invalid/repository.git"
    lock_key = "instructions.sh:git-clone-0"
    locks = {lock_key: {"repository": repository, "revision": first}}
    valid = f"git clone {repository} /tmp/repository && cd /tmp/repository && git checkout {first}\n"
    selected = _git_clone_instructions("instructions.sh", valid, locks)
    assert selected[0]["revision"] == first
    assert selected[0]["selections"][-1]["kind"] == "checkout"
    conflicting = valid + f"git checkout {second}\n"
    with pytest.raises(ParityError, match="conflicting git clone/checkout revisions"):
        _git_clone_instructions("instructions.sh", conflicting, locks)
    mismatched = f"git clone {repository} /tmp/repository && git -C /tmp/repository checkout {second}\n"
    with pytest.raises(ParityError, match="git clone/checkout revision mismatch"):
        _git_clone_instructions("instructions.sh", mismatched, locks)
    with pytest.raises(ParityError, match="default HEAD is not locked"):
        _git_clone_instructions("instructions.sh", f"git clone {repository} /tmp/repository\n", locks)


def test_git_clone_branch_uses_typed_revision_resolver():
    revision = "1" * 40
    repository = "https://example.invalid/repository.git"
    lock_key = "instructions.sh:git-clone-0"
    locks = {lock_key: {"repository": repository, "revision": revision}}
    source = f"git clone --depth 1 --branch v1.0 {repository}\n"
    with pytest.raises(ParityError, match="unresolved git clone revision"):
        _git_clone_instructions("instructions.sh", source, locks)
    selected = _git_clone_instructions(
        "instructions.sh", source, locks, {f"{lock_key}:branch:v1.0": revision},
    )
    assert selected[0]["revision"] == revision
    assert selected[0]["selections"][0]["value"] == "v1.0"


def test_dynamic_revisions_are_callsite_and_function_scoped():
    first = "1" * 40
    second = "2" * 40
    source = (
        "revision = 'main'\n"
        "snapshot_download(repo_id='org/model', revision=revision)\n"
        f"revision = '{first}'\n"
        "def first_fetch():\n"
        f"    revision = '{first}'\n"
        "    snapshot_download(repo_id='org/model', revision=revision)\n"
        "def second_fetch():\n"
        f"    revision = '{second}'\n"
        "    snapshot_download(repo_id='org/model', revision=revision)\n"
        "revision = 'main'\n"
        "if condition:\n"
        f"    revision = '{first}'\n"
        "else:\n"
        f"    revision = '{second}'\n"
        "snapshot_download(repo_id='org/model', revision=revision)\n"
    )
    _, downloads = _python_dynamic_inventory("scoped.py", source)
    assert [download["revision"] for download in downloads] == ["main", first, second, None]
    ambiguous = downloads[-1]
    _, resolved = _python_dynamic_inventory("scoped.py", source, resolved_revisions={ambiguous["resolution_key"]: first})
    assert resolved[-1]["revision"] == first


def test_http_keyword_session_and_alias_downloads_are_discovered():
    source = (
        "import requests as rq\n"
        "from requests import get as fetch\n"
        "import httpx as client\n"
        "from urllib import request as urlreq\n"
        "session = rq.Session()\n"
        "rq.get(url='https://example.invalid/keyword.onnx')\n"
        "fetch(url='https://example.invalid/alias.onnx')\n"
        "client.get('https://example.invalid/client.onnx')\n"
        "session.request('GET', url='https://example.invalid/session.onnx')\n"
        "urlreq.urlretrieve(url='https://example.invalid/urllib.onnx')\n"
        "mapping.get('https://example.invalid/not-a-download.onnx')\n"
    )
    _, downloads = _python_dynamic_inventory("downloads.py", source)
    assert [download["url"] for download in downloads] == [
        "https://example.invalid/keyword.onnx",
        "https://example.invalid/alias.onnx",
        "https://example.invalid/client.onnx",
        "https://example.invalid/session.onnx",
        "https://example.invalid/urllib.onnx",
    ]


def test_http_aliases_respect_late_binding_and_lexical_scopes():
    source = (
        "import requests\n"
        "import httpx\n"
        "c = httpx.Client()\n"
        "def outer():\n"
        "    def inner():\n"
        "        fetch('https://example.invalid/late-closure.bin')\n"
        "    fetch = requests.get\n"
        "    inner()\n"
        "def shadow(c):\n"
        "    c.get('https://example.invalid/shadowed.bin')\n"
        "def actual():\n"
        "    global c\n"
        "    return c.get('https://example.invalid/global.bin')\n"
        "def enclosure():\n"
        "    c = httpx.Client()\n"
        "    def nested():\n"
        "        nonlocal c\n"
        "        c.get('https://example.invalid/nonlocal.bin')\n"
        "def late_global():\n"
        "    return fetch('https://example.invalid/late-global.bin')\n"
        "fetch = requests.get\n"
        "class Pipeline:\n"
        "    def fetch(self):\n"
        "        return c.get('https://example.invalid/class-global.bin')\n"
        "async def async_late():\n"
        "    return await fetch_async('https://example.invalid/late-async.bin')\n"
        "fetch_async = httpx.AsyncClient().get\n"
        "handler = lambda: c.get('https://example.invalid/lambda.bin')\n"
    )
    _, downloads = _python_dynamic_inventory("late_bindings.py", source)
    assert {download["url"] for download in downloads} == {
        "https://example.invalid/late-closure.bin",
        "https://example.invalid/global.bin",
        "https://example.invalid/nonlocal.bin",
        "https://example.invalid/late-global.bin",
        "https://example.invalid/class-global.bin",
        "https://example.invalid/late-async.bin",
        "https://example.invalid/lambda.bin",
    }


def test_http_aliases_follow_declared_bindings_and_control_flow():
    source = (
        "import httpx\n"
        "def run():\n"
        "    c.get('https://example.invalid/global-setup.bin')\n"
        "def setup():\n"
        "    global c\n"
        "    c = httpx.Client()\n"
        "def outer():\n"
        "    c = None\n"
        "    def run_inner():\n"
        "        c.get('https://example.invalid/nonlocal-setup.bin')\n"
        "    def setup_inner():\n"
        "        nonlocal c\n"
        "        c = httpx.Client()\n"
        "def comprehension(items):\n"
        "    values = [c for c in items]\n"
        "    c.get('https://example.invalid/comprehension.bin')\n"
        "if condition:\n"
        "    def branch():\n"
        "        c.get('https://example.invalid/branch.bin')\n"
        "c = httpx.Client()\n"
        "handler = lambda: c.get('https://example.invalid/late-lambda.bin')\n"
        "class Outer:\n"
        "    c = None\n"
        "    class Inner:\n"
        "        def method(self):\n"
        "            c.get('https://example.invalid/nested-class.bin')\n"
        "        handler = lambda: c.get('https://example.invalid/class-lambda.bin')\n"
        "def loops(items):\n"
        "    for item in items:\n"
        "        pass\n"
        "    else:\n"
        "        c.get('https://example.invalid/for-else.bin')\n"
        "    while False:\n"
        "        pass\n"
        "    else:\n"
        "        c.get('https://example.invalid/while-else.bin')\n"
        "setup()\n"
        "run()\n"
    )
    _, downloads = _python_dynamic_inventory("declared_bindings.py", source)
    assert {download["url"] for download in downloads} == {
        "https://example.invalid/global-setup.bin",
        "https://example.invalid/nonlocal-setup.bin",
        "https://example.invalid/comprehension.bin",
        "https://example.invalid/branch.bin",
        "https://example.invalid/late-lambda.bin",
        "https://example.invalid/nested-class.bin",
        "https://example.invalid/class-lambda.bin",
        "https://example.invalid/for-else.bin",
        "https://example.invalid/while-else.bin",
    }
    assert len(downloads) == 9


def test_http_aliases_evaluate_all_reaching_markers():
    source = (
        "import requests\n"
        "import httpx\n"
        "if condition:\n"
        "    c = httpx.Client()\n"
        "else:\n"
        "    c = requests.get\n"
        "c('https://example.invalid/reachable.bin')\n"
        "if condition:\n"
        "    c = requests\n"
        "else:\n"
        "    c = httpx\n"
        "s = c.Session()\n"
        "s.get('https://example.invalid/session.bin')\n"
    )
    _, downloads = _python_dynamic_inventory("marker_unions.py", source)
    assert [download["url"] for download in downloads] == [
        "https://example.invalid/reachable.bin",
        "https://example.invalid/session.bin",
    ]


def test_http_constructor_attributes_and_mixed_method_interpretations():
    assigned = (
        "import os, requests, httpx\n"
        "module = requests if os.environ.get('USE_REQUESTS') else httpx\n"
        "Constructor = module.Session\n"
        "x = Constructor()\n"
        "x.get('https://example.invalid/unsealed.bin')\n"
    )
    _, downloads = _python_dynamic_inventory("assigned_constructor.py", assigned)
    assert [download["url"] for download in downloads] == ["https://example.invalid/unsealed.bin"]
    mixed = (
        "import os, requests\n"
        "fetch = requests.request if os.environ.get('USE_REQUEST') else requests.get\n"
        "fetch('GET', PAYLOAD_URL)\n"
    )
    _, downloads = _python_dynamic_inventory("mixed_methods.py", mixed)
    assert [(download["url"], download["expression"]) for download in downloads] == [(None, "PAYLOAD_URL")]


def test_http_unbound_and_conditional_client_forms():
    unbound = (
        "import httpx, requests\n"
        "Client = httpx.Client\n"
        "client = Client()\n"
        "fetch = Client.get\n"
        "fetch(client, 'https://example.invalid/unbound.bin')\n"
        "Session = requests.Session\n"
        "session = Session()\n"
        "request = Session.request\n"
        "request(session, 'GET', PAYLOAD_URL)\n"
    )
    _, downloads = _python_dynamic_inventory("unbound_clients.py", unbound)
    assert [(download["url"], download["expression"]) for download in downloads] == [
        ("https://example.invalid/unbound.bin", "'https://example.invalid/unbound.bin'"),
        (None, "PAYLOAD_URL"),
    ]
    conditional = (
        "import os, requests, httpx\n"
        "x = (requests.Session if os.environ.get('USE_REQUESTS') else httpx.Client)()\n"
        "x.get('https://example.invalid/conditional-callable.bin')\n"
        "client = httpx.Client()\n"
        "with (requests.Session() if os.environ.get('USE_REQUESTS') else httpx.Client()) as manager:\n"
        "    manager.get('https://example.invalid/conditional-context.bin')\n"
        "with client as bound:\n"
        "    bound.get('https://example.invalid/bound-context.bin')\n"
    )
    _, downloads = _python_dynamic_inventory("conditional_clients.py", conditional)
    assert {download["url"] for download in downloads} == {
        "https://example.invalid/conditional-callable.bin",
        "https://example.invalid/conditional-context.bin",
        "https://example.invalid/bound-context.bin",
    }
    filtered = (
        "import os, requests\n"
        "A_METHOD = 'GET'\n"
        "fetch = requests.request if os.environ.get('USE_REQUEST') else requests.get\n"
        "fetch(A_METHOD, PAYLOAD_URL)\n"
        "fetch('TRACE', PAYLOAD_URL)\n"
        "fetch('CONNECT', PAYLOAD_URL)\n"
    )
    _, downloads = _python_dynamic_inventory("filtered_methods.py", filtered)
    assert len(downloads) == 3
    assert all(download["url"] is None and download["expression"] == "PAYLOAD_URL" for download in downloads)


def test_http_conditional_receivers_submodules_and_method_unions():
    conditional = (
        "import requests as r\n"
        "import requests.sessions as rs\n"
        "s = (r if flag else rs).Session()\n"
        "s.get('https://example.invalid/conditional.bin')\n"
    )
    _, downloads = _python_dynamic_inventory("conditional_receiver.py", conditional)
    assert [download["url"] for download in downloads] == ["https://example.invalid/conditional.bin"]
    submodule = (
        "import requests.sessions\n"
        "S = requests.sessions.Session\n"
        "s = S()\n"
        "s.get('https://example.invalid/submodule.bin')\n"
        "request = requests.sessions.Session.request\n"
        "request(s, 'GET', PAYLOAD_URL)\n"
    )
    _, downloads = _python_dynamic_inventory("submodule.py", submodule)
    assert [(download["url"], download["expression"]) for download in downloads] == [
        ("https://example.invalid/submodule.bin", "'https://example.invalid/submodule.bin'"),
        (None, "PAYLOAD_URL"),
    ]
    unbound = (
        "import httpx\n"
        "client = httpx.Client()\n"
        "(httpx.Client.get if flag else httpx.Client.post)(client, 'https://example.invalid/real.bin')\n"
    )
    _, downloads = _python_dynamic_inventory("conditional_unbound.py", unbound)
    assert [download["url"] for download in downloads] == ["https://example.invalid/real.bin"]
    methods = (
        "import requests\n"
        "if flag:\n"
        "    M = 'TRACE'\n"
        "else:\n"
        "    M = 'CONNECT'\n"
        "fetch = requests.request if other else requests.get\n"
        "fetch(M, PAYLOAD_URL)\n"
    )
    _, downloads = _python_dynamic_inventory("method_union.py", methods)
    assert [(download["url"], download["expression"]) for download in downloads] == [(None, "PAYLOAD_URL")]


def test_http_submodule_aliases_and_mixed_request_signatures():
    aliased = (
        "import requests.sessions\n"
        "sessions = requests.sessions\n"
        "S = sessions.Session\n"
        "s = S()\n"
        "s.get('https://example.invalid/payload.bin')\n"
    )
    _, downloads = _python_dynamic_inventory("submodule_alias.py", aliased)
    assert [download["url"] for download in downloads] == ["https://example.invalid/payload.bin"]
    conditional = (
        "import requests\n"
        "modules = requests.api if flag else requests.sessions\n"
        "S = modules.Session\n"
        "s = S()\n"
        "s.get('https://example.invalid/conditional-module.bin')\n"
    )
    _, downloads = _python_dynamic_inventory("conditional_module_alias.py", conditional)
    assert [download["url"] for download in downloads] == ["https://example.invalid/conditional-module.bin"]
    mixed = (
        "import requests.sessions\n"
        "s = requests.sessions.Session()\n"
        "fetch = requests.request if flag else requests.sessions.Session.request\n"
        "if flag:\n"
        "    fetch('GET', 'https://example.invalid/bound.bin')\n"
        "else:\n"
        "    fetch(s, 'GET', 'https://example.invalid/unbound.bin')\n"
    )
    _, downloads = _python_dynamic_inventory("mixed_signatures.py", mixed)
    assert {download["url"] for download in downloads} == {
        "https://example.invalid/bound.bin",
        "https://example.invalid/unbound.bin",
    }
    assert len(downloads) == 2


def test_http_instance_data_attributes_are_not_downloads():
    source = (
        "import requests\n"
        "s = requests.Session()\n"
        "adapters = s.adapters\n"
        "adapter = adapters.get('https://example.invalid/api/')\n"
    )
    _, downloads = _python_dynamic_inventory("instance_data.py", source)
    assert downloads == []


def test_http_attribute_receivers_and_mixed_get_signatures():
    attribute = (
        "import requests\n"
        "class Downloader:\n"
        "    def __init__(self):\n"
        "        self.session = requests.Session()\n"
        "    def run(self):\n"
        "        self.session.get('https://example.invalid/attribute.bin')\n"
    )
    _, downloads = _python_dynamic_inventory("attribute_receiver.py", attribute)
    assert [download["url"] for download in downloads] == ["https://example.invalid/attribute.bin"]
    mixed = (
        "import requests\n"
        "s = requests.Session()\n"
        "f = s.get if flag else requests.Session.get\n"
        "if flag:\n"
        "    f('https://example.invalid/bound.bin')\n"
        "else:\n"
        "    f(s, 'https://example.invalid/unbound.bin')\n"
    )
    _, downloads = _python_dynamic_inventory("mixed_get_signatures.py", mixed)
    assert {download["url"] for download in downloads} == {
        "https://example.invalid/bound.bin",
        "https://example.invalid/unbound.bin",
    }
    assert len(downloads) == 2
    module_data = "import requests\nSession = requests.__dict__.get('Session')\n"
    _, downloads = _python_dynamic_inventory("module_data.py", module_data)
    assert downloads == []


def test_http_optional_arguments_and_receiver_namespaces():
    optional = (
        "import requests\n"
        "s = requests.Session()\n"
        "f = s.get if flag else requests.Session.get\n"
        "f('https://example.invalid/bound.bin', 'https://example.invalid/params.bin')\n"
    )
    _, downloads = _python_dynamic_inventory("optional_arguments.py", optional)
    assert {download["url"] for download in downloads} == {"https://example.invalid/bound.bin"}
    post_body = (
        "import requests\n"
        "s = requests.Session()\n"
        "f = s.post if flag else requests.Session.post\n"
        "f('https://example.invalid/real.onnx', 'https://example.invalid/body')\n"
    )
    _, downloads = _python_dynamic_inventory("optional_post_body.py", post_body)
    assert {download["url"] for download in downloads} == {"https://example.invalid/real.onnx"}
    internal_api = "import httpx._api\nhttpx._api.get('https://example.invalid/internal-api.onnx')\n"
    _, downloads = _python_dynamic_inventory("internal_api.py", internal_api)
    assert [download["url"] for download in downloads] == ["https://example.invalid/internal-api.onnx"]
    mappings = (
        "class Config:\n"
        "    pass\n"
        "self = Config()\n"
        "self.client_config = {}\n"
        "self.client_config.get('https://example.invalid/tenant')\n"
        "def client_config():\n"
        "    return {}\n"
        "client_config().get('https://example.invalid/tenant')\n"
    )
    _, downloads = _python_dynamic_inventory("mapping_receivers.py", mappings)
    assert downloads == []


def test_http_factories_stream_and_conditional_receivers():
    source = (
        "import requests\n"
        "import httpx\n"
        "def http_client_factory():\n"
        "    return requests.Session()\n"
        "http_client_factory().get('https://example.invalid/client-factory.bin')\n"
        "def http_session_factory():\n"
        "    return requests.Session()\n"
        "http_session_factory().get('https://example.invalid/session-factory.bin')\n"
        "httpx._api.stream('GET', 'https://example.invalid/stream.bin')\n"
        "client = object()\n"
        "client.stream('https://example.invalid/url-first.bin')\n"
        "httpx.Client().stream('GET', 'https://example.invalid/actual-stream.bin')\n"
        "s = requests.Session()\n"
        "z_url = 'https://example.invalid/conditional-receiver.bin'\n"
        "f = s.get if flag else requests.Session.get\n"
        "f(s if other else requests.Session(), z_url)\n"
    )
    _, downloads = _python_dynamic_inventory("factory_and_stream.py", source)
    assert {download["url"] for download in downloads} == {
        "https://example.invalid/client-factory.bin",
        "https://example.invalid/session-factory.bin",
        "https://example.invalid/stream.bin",
        "https://example.invalid/url-first.bin",
        "https://example.invalid/actual-stream.bin",
        "https://example.invalid/conditional-receiver.bin",
    }
    assert len(downloads) == 6


def test_http_ambiguous_stream_receivers():
    source = (
        "class Wrapper:\n"
        "    def stream(self, url):\n"
        "        return url\n"
        "httpx = Wrapper()\n"
        "httpx.stream('https://example.invalid/shadowed.bin')\n"
        "c = httpx.Client()\n"
        "def cleanup():\n"
        "    global c\n"
        "    c = Wrapper()\n"
        "cleanup()\n"
        "c.stream('https://example.invalid/competing.bin')\n"
        "client = Wrapper()\n"
        "client.stream(method, 'https://example.invalid/dynamic.bin')\n"
        "client.stream('https://example.invalid/payload.bin', 30)\n"
    )
    _, downloads = _python_dynamic_inventory("ambiguous_stream.py", source)
    assert {download["url"] for download in downloads} == {
        "https://example.invalid/shadowed.bin",
        "https://example.invalid/competing.bin",
        "https://example.invalid/payload.bin",
        None,
    }
    assert len(downloads) == 4


def test_http_dynamic_urls_and_custom_stream_methods():
    dynamic = (
        "class Wrapper:\n"
        "    pass\n"
        "client = Wrapper()\n"
        "client.stream(PAYLOAD_URL, timeout)\n"
    )
    _, downloads = _python_dynamic_inventory("dynamic_stream_url.py", dynamic)
    assert [(download["url"], download["expression"]) for download in downloads] == [(None, "PAYLOAD_URL")]
    custom = (
        "import httpx\n"
        "client = httpx.Client()\n"
        "fetch = client.stream\n"
        "fetch('PROPFIND', MODEL_URL)\n"
    )
    _, downloads = _python_dynamic_inventory("custom_stream_method.py", custom)
    assert [(download["url"], download["expression"]) for download in downloads] == [(None, "MODEL_URL")]
    aliased = (
        "from httpx import stream as fetch\n"
        "from config import M\n"
        "fetch(M, MODEL_URL)\n"
        "fetch(get_method(), MODEL_URL)\n"
    )
    _, downloads = _python_dynamic_inventory("aliased_stream_method.py", aliased)
    assert [(download["url"], download["expression"]) for download in downloads] == [(None, "MODEL_URL"), (None, "MODEL_URL")]
    custom_request = (
        "import requests\n"
        "fetch = requests.request if flag else requests.get\n"
        "fetch('PROPFIND', MODEL_URL)\n"
    )
    _, downloads = _python_dynamic_inventory("custom_request_method.py", custom_request)
    assert [(download["url"], download["expression"]) for download in downloads] == [(None, "MODEL_URL")]
    factory = (
        "import httpx\n"
        "def http_client_factory():\n"
        "    return httpx.Client()\n"
        "http_client_factory().stream(get_method(), MODEL_URL)\n"
    )
    _, downloads = _python_dynamic_inventory("factory_stream_method.py", factory)
    assert [(download["url"], download["expression"]) for download in downloads] == [(None, "MODEL_URL")]
    ambiguous = (
        "import httpx\n"
        "class Wrapper:\n"
        "    pass\n"
        "c = httpx.Client() if flag else Wrapper()\n"
        "c.stream(get_url(), timeout)\n"
        "c.stream(U, timeout)\n"
    )
    _, downloads = _python_dynamic_inventory("ambiguous_dynamic_stream.py", ambiguous)
    assert [(download["url"], download["expression"]) for download in downloads] == [(None, "get_url()"), (None, "U")]


def test_http_factory_bound_methods_preserve_receiver():
    source = (
        "import httpx\n"
        "def http_client_factory():\n"
        "    return httpx.Client()\n"
        "get = http_client_factory().get\n"
        "get('https://example.invalid/factory-get.bin')\n"
        "request = http_client_factory().request\n"
        "request('GET', 'https://example.invalid/factory-request.bin')\n"
        "stream = http_client_factory().stream\n"
        "stream('GET', 'https://example.invalid/factory-stream.bin')\n"
    )
    _, downloads = _python_dynamic_inventory("factory_bound_methods.py", source)
    assert [download["url"] for download in downloads] == [
        "https://example.invalid/factory-get.bin",
        "https://example.invalid/factory-request.bin",
        "https://example.invalid/factory-stream.bin",
    ]


def test_http_ambiguous_receivers_preserve_custom_stream_method():
    source = (
        "import httpx\n"
        "class Wrapper:\n"
        "    pass\n"
        "c = httpx.Client() if flag else Wrapper()\n"
        "c.stream(M, MODEL_URL)\n"
        "c.stream(U, timeout)\n"
        "deferred = httpx.Client()\n"
        "def cleanup():\n"
        "    global deferred\n"
        "    deferred = Wrapper()\n"
        "cleanup()\n"
        "deferred.stream(M, MODEL_URL)\n"
        "def outer():\n"
        "    c = httpx.Client()\n"
        "    def cleanup_inner():\n"
        "        nonlocal c\n"
        "        c = Wrapper()\n"
        "    cleanup_inner()\n"
        "    c.stream(M, MODEL_URL)\n"
    )
    _, downloads = _python_dynamic_inventory("ambiguous_stream_methods.py", source)
    assert [(download["url"], download["expression"]) for download in downloads] == [
        (None, "M"),
        (None, "MODEL_URL"),
        (None, "U"),
        (None, "M"),
        (None, "MODEL_URL"),
        (None, "M"),
        (None, "MODEL_URL"),
    ]


def test_http_deferred_ambiguous_streams_preserve_optional_url_first_evidence():
    source = (
        "import httpx\n"
        "class Wrapper:\n"
        "    pass\n"
        "c = httpx.Client()\n"
        "def cleanup():\n"
        "    global c\n"
        "    c = Wrapper()\n"
        "cleanup()\n"
        "c.stream(U, 'https://reviewed.example/global-optional')\n"
        "def outer():\n"
        "    c = httpx.Client()\n"
        "    def cleanup_inner():\n"
        "        nonlocal c\n"
        "        c = Wrapper()\n"
        "    cleanup_inner()\n"
        "    c.stream(V, 'https://reviewed.example/nonlocal-optional')\n"
    )
    _, downloads = _python_dynamic_inventory("deferred_optional_urls.py", source)
    assert {(download["url"], download["expression"]) for download in downloads} == {
        (None, "U"),
        ("https://reviewed.example/global-optional", "'https://reviewed.example/global-optional'"),
        (None, "V"),
        ("https://reviewed.example/nonlocal-optional", "'https://reviewed.example/nonlocal-optional'"),
    }


def test_http_factory_stream_uses_proven_and_fallback_semantics():
    source = (
        "import httpx\n"
        "def http_client_factory():\n"
        "    return httpx.Client()\n"
        "http_client_factory().stream(value, 'https://reviewed.example/optional')\n"
        "resolve().stream(U, timeout)\n"
        "http_client_factory().stream(get_method(), MODEL_URL)\n"
    )
    _, downloads = _python_dynamic_inventory("factory_url_first_stream.py", source)
    assert [(download["url"], download["expression"]) for download in downloads] == [
        ("https://reviewed.example/optional", "'https://reviewed.example/optional'"),
        (None, "U"),
        (None, "MODEL_URL"),
    ]
    literal_source = "http_client_factory().stream(U, 'https://reviewed.example/optional')\n"
    _, downloads = _python_dynamic_inventory("factory_optional_url.py", literal_source)
    assert [(download["url"], download["expression"]) for download in downloads] == [(None, "U")]


def test_http_request_method_expression_does_not_become_url():
    source = (
        "import requests\n"
        "fetch = requests.request if flag else requests.get\n"
        "fetch(get_method(), MODEL_URL)\n"
        "fetch(PAYLOAD_URL)\n"
    )
    _, downloads = _python_dynamic_inventory("request_method_expression.py", source)
    assert [(download["url"], download["expression"]) for download in downloads] == [
        (None, "MODEL_URL"),
        (None, "PAYLOAD_URL"),
    ]
    unsupported = (
        "import requests\n"
        "fetch = requests.request if flag else requests.get\n"
        "fetch('not a method', MODEL_URL)\n"
    )
    _, downloads = _python_dynamic_inventory("request_non_method_literal.py", unsupported)
    assert {(download["url"], download["expression"]) for download in downloads} == {
        (None, "MODEL_URL"),
        ("not a method", "'not a method'"),
    }


def test_http_bound_fallback_methods_retain_url_first_semantics():
    source = (
        "class Wrapper:\n"
        "    pass\n"
        "client = Wrapper()\n"
        "bound = client.stream\n"
        "bound(PAYLOAD_URL, timeout)\n"
        "def http_client_factory():\n"
        "    return Wrapper()\n"
        "factory_bound = http_client_factory().stream\n"
        "factory_bound(FACTORY_URL, timeout)\n"
        "def resolve():\n"
        "    return Wrapper()\n"
        "resolved_bound = resolve().stream\n"
        "resolved_bound(RESOLVED_URL, timeout)\n"
        "dotted = self.session.stream\n"
        "dotted(DOTTED_URL, timeout)\n"
        "clients = [Wrapper()]\n"
        "subscript = clients[0].stream\n"
        "subscript(SUBSCRIPT_URL, timeout)\n"
        "factory_method = http_client_factory().stream\n"
        "factory_method(get_method(), FACTORY_METHOD_URL)\n"
    )
    _, downloads = _python_dynamic_inventory("bound_fallback_methods.py", source)
    assert [(download["url"], download["expression"]) for download in downloads] == [
        (None, "PAYLOAD_URL"),
        (None, "FACTORY_URL"),
        (None, "RESOLVED_URL"),
        (None, "DOTTED_URL"),
        (None, "SUBSCRIPT_URL"),
        (None, "FACTORY_METHOD_URL"),
    ]


def test_http_ambiguous_unions_preserve_optional_url_first_evidence():
    source = (
        "import httpx\n"
        "import requests\n"
        "class Wrapper:\n"
        "    pass\n"
        "client = httpx.Client() if flag else Wrapper()\n"
        "client.stream(U, 'https://reviewed.example/optional')\n"
        "client.stream('GET', STREAM_METHOD_URL)\n"
        "fetch = requests.request if flag else requests.get\n"
        "fetch(PAYLOAD_URL, timeout)\n"
        "fetch(get_method(), METHOD_URL)\n"
        "fetch('GET', LITERAL_METHOD_URL)\n"
    )
    _, downloads = _python_dynamic_inventory("ambiguous_optional_urls.py", source)
    assert {(download["url"], download["expression"]) for download in downloads} == {
        (None, "U"),
        ("https://reviewed.example/optional", "'https://reviewed.example/optional'"),
        (None, "STREAM_METHOD_URL"),
        (None, "PAYLOAD_URL"),
        (None, "timeout"),
        (None, "METHOD_URL"),
        (None, "LITERAL_METHOD_URL"),
    }


def test_http_loop_reaching_definitions_converge():
    source = (
        "import httpx\n"
        "c = None\n"
        "for item in [0, 1]:\n"
        "    if item:\n"
        "        c.get(FOR_URL)\n"
        "    c = httpx.Client()\n"
        "d = None\n"
        "while condition:\n"
        "    if ready:\n"
        "        d.get(WHILE_URL)\n"
        "    d = httpx.Client()\n"
    )
    _, downloads = _python_dynamic_inventory("loop_fixed_point.py", source)
    assert [(download["url"], download["expression"]) for download in downloads] == [
        (None, "FOR_URL"),
        (None, "WHILE_URL"),
    ]


def test_http_bare_annotations_preserve_existing_clients():
    source = (
        "import httpx\n"
        "c = httpx.Client()\n"
        "c: object\n"
        "c.get(MODULE_URL)\n"
        "def fetch():\n"
        "    c = httpx.Client()\n"
        "    c: object\n"
        "    c.get(FUNCTION_URL)\n"
    )
    _, downloads = _python_dynamic_inventory("bare_annotations.py", source)
    assert [(download["url"], download["expression"]) for download in downloads] == [
        (None, "MODULE_URL"),
        (None, "FUNCTION_URL"),
    ]


@pytest.mark.parametrize("receiver", ["session", "client"])
@pytest.mark.parametrize("value", ["{}", "dict()", "[]", "'text'", "None"])
def test_http_known_non_http_values_do_not_invent_downloads(receiver, value):
    source = f"{receiver} = {value}\n{receiver}.get(PAYLOAD_URL)\n"
    _, downloads = _python_dynamic_inventory("known_non_http.py", source)
    assert downloads == []


def test_http_possible_clients_survive_non_http_unions_and_subscripts():
    source = (
        "import httpx\n"
        "class Wrapper:\n"
        "    pass\n"
        "session = {} if flag else Wrapper()\n"
        "session.stream(CUSTOM_URL, timeout)\n"
        "client = {} if flag else httpx.Client()\n"
        "client.get(HTTP_URL)\n"
        "clients = [httpx.Client()]\n"
        "bound = clients[0].get\n"
        "bound(SUBSCRIPT_URL)\n"
    )
    _, downloads = _python_dynamic_inventory("possible_http_receivers.py", source)
    assert [(download["url"], download["expression"]) for download in downloads] == [
        (None, "CUSTOM_URL"),
        (None, "HTTP_URL"),
        (None, "SUBSCRIPT_URL"),
    ]


def test_http_exception_target_prebinds_function_scope():
    source = (
        "import requests\n"
        "c = requests.Session()\n"
        "def fetch():\n"
        "    try:\n"
        "        c.get(PAYLOAD_URL)\n"
        "    except Exception as c:\n"
        "        pass\n"
    )
    _, downloads = _python_dynamic_inventory("exception_binding.py", source)
    assert downloads == []


@pytest.mark.parametrize("pattern", ["c", "[*c]", "{**c}"])
def test_http_match_capture_prebinds_function_scope(pattern):
    source = (
        "import requests\n"
        "c = requests.Session()\n"
        "def fetch(value):\n"
        "    c.get(PAYLOAD_URL)\n"
        "    match value:\n"
        f"        case {pattern}:\n"
        "            pass\n"
    )
    _, downloads = _python_dynamic_inventory("match_binding.py", source)
    assert downloads == []


def test_dynamic_fallback_inventory_requires_resolution_without_mapping_provenance(tmp_path):
    source = (
        "class Wrapper:\n"
        "    pass\n"
        "client = Wrapper()\n"
        "bound = client.stream\n"
        "bound(PAYLOAD_URL, timeout)\n"
        "session = {}\n"
        "session.get(MAPPING_URL)\n"
    )
    _test_git(tmp_path, "init", "-q")
    _test_git(tmp_path, "config", "user.name", "Parity Test")
    _test_git(tmp_path, "config", "user.email", "parity@example.invalid")
    (tmp_path / "fetch.py").write_text(source)
    _test_git(tmp_path, "add", "fetch.py")
    _test_git(tmp_path, "commit", "-q", "-m", "dynamic fallback")
    commit = _test_git(tmp_path, "rev-parse", "HEAD")
    arguments = dict(
        repository=tmp_path, commit=commit, gitlink_roots={},
        owner_rules=[{"prefix": "", "component_id": "probe", "behavior_id": "probe/artifact"}],
        frontend={"path": shutil.which("clang") or "/usr/bin/clang", "arguments": []},
        dependency_locks={}, resolved_urls={}, runtime_inventory={}, offline_assets={},
    )
    with pytest.raises(ParityError, match="unresolved Python download URL for fetch.py:PAYLOAD_URL"):
        _source_inventory(**arguments)
    arguments["resolved_urls"] = {"fetch.py:PAYLOAD_URL": "https://example.invalid/payload.bin"}
    with pytest.raises(ParityError, match="missing offline input asset for https://example.invalid/payload.bin"):
        _source_inventory(**arguments)


def _python_source_inventory_arguments(root, source):
    _test_git(root, "init", "-q")
    _test_git(root, "config", "user.name", "Parity Test")
    _test_git(root, "config", "user.email", "parity@example.invalid")
    (root / "fetch.py").write_text(source)
    _test_git(root, "add", "fetch.py")
    _test_git(root, "commit", "-q", "-m", "Python inventory probe")
    return dict(
        repository=root, commit=_test_git(root, "rev-parse", "HEAD"), gitlink_roots={},
        owner_rules=[{"prefix": "", "component_id": "probe", "behavior_id": "probe/artifact"}],
        frontend={"path": shutil.which("clang") or "/usr/bin/clang", "arguments": []},
        dependency_locks={}, resolved_urls={}, runtime_inventory={}, offline_assets={},
    )


def _python_offline_file_asset(path, url):
    payload = f"payload:{url}\n".encode()
    path.write_bytes(payload)
    digest = "sha256:" + hashlib.sha256(payload).hexdigest()
    member = posixpath.basename(urlsplit(url).path)
    return {
        "path": str(path), "kind": "file", "digest": digest, "source_path": "fetch.py",
        "members": [{"path": member, "type": "file", "digest": digest, "exports": [], "dynamic": []}],
    }


def _python_offline_assets(root, urls):
    return {
        url: _python_offline_file_asset(root / f"{index}-{posixpath.basename(urlsplit(url).path)}", url)
        for index, url in enumerate(urls)
    }


def _python_huggingface_file_asset(path, url, revision):
    asset = _python_offline_file_asset(path, url)
    asset["revision"] = revision
    return asset


def test_huggingface_typed_aliases_preserve_api_and_revision():
    revision = "1" * 40
    urls = [
        f"https://huggingface.co/org/file/resolve/{revision}/weights.onnx",
        f"https://huggingface.co/org/snapshot/tree/{revision}",
        f"https://huggingface.co/org/pretrained/tree/{revision}",
        f"https://huggingface.co/org/module/resolve/{revision}/module.onnx",
    ]
    source = (
        "from huggingface_hub import hf_hub_download as fetch_file, snapshot_download as fetch_snapshot\n"
        "from transformers import AutoModel\n"
        "import huggingface_hub as hub\n"
        "file_alias = fetch_file\n"
        "snapshot_alias = fetch_snapshot\n"
        "pretrained_alias = AutoModel.from_pretrained\n"
        "module_alias = hub.hf_hub_download\n"
        f"file_alias(repo_id='org/file', filename='weights.onnx', revision='{revision}')\n"
        f"snapshot_alias(repo_id='org/snapshot', revision='{revision}')\n"
        f"pretrained_alias('org/pretrained', revision='{revision}')\n"
        f"module_alias(repo_id='org/module', filename='module.onnx', revision='{revision}')\n"
        "pretrained_alias('./local-model')\n"
    )
    _, downloads = _python_dynamic_inventory("aliases.py", source)
    assert [download["url"] for download in downloads] == urls
    assert [download["kind"] for download in downloads] == ["file", "snapshot", "snapshot", "file"]
    assert [download["revision"] for download in downloads] == [revision] * 4


def test_huggingface_alias_inventory_requires_file_and_snapshot_evidence(tmp_path):
    revision = "1" * 40
    file_url = f"https://huggingface.co/org/file/resolve/{revision}/weights.onnx"
    snapshot_url = f"https://huggingface.co/org/snapshot/tree/{revision}"
    pretrained_url = f"https://huggingface.co/org/pretrained/tree/{revision}"
    source = (
        "from huggingface_hub import hf_hub_download as fetch_file, snapshot_download as fetch_snapshot\n"
        "from transformers import AutoModel\n"
        "file_alias = fetch_file\n"
        "snapshot_alias = fetch_snapshot\n"
        "pretrained_alias = AutoModel.from_pretrained\n"
        f"file_alias(repo_id='org/file', filename='weights.onnx', revision='{revision}')\n"
        f"snapshot_alias(repo_id='org/snapshot', revision='{revision}')\n"
        f"pretrained_alias('org/pretrained', revision='{revision}')\n"
    )
    arguments = _python_source_inventory_arguments(tmp_path, source)
    with pytest.raises(ParityError, match=f"missing offline input asset for {file_url}"):
        _source_inventory(**arguments)

    assets = {file_url: _python_huggingface_file_asset(tmp_path / "weights.onnx", file_url, revision)}
    arguments["offline_assets"] = assets
    with pytest.raises(ParityError, match=f"missing offline input asset for {snapshot_url}"):
        _source_inventory(**arguments)
    assets[snapshot_url] = _snapshot_release_asset("snapshot.py", tmp_path / "snapshot", {"config.json": b"{}\n"})
    with pytest.raises(ParityError, match=f"missing offline input asset for {pretrained_url}"):
        _source_inventory(**arguments)
    assets[pretrained_url] = _snapshot_release_asset("pretrained.py", tmp_path / "pretrained", {"config.json": b"{}\n", "weights.bin": b"weights\n"})
    records = _source_inventory(**arguments)
    assert {
        record["origin"] for record in records
        if record["category"] == "release" and record["origin"].startswith("release:fetch.py:")
    } == {f"release:fetch.py:{url}" for url in (file_url, snapshot_url, pretrained_url)}


def test_huggingface_conditional_repositories_and_filenames_emit_all_urls():
    revision = "1" * 40
    urls = [
        f"https://huggingface.co/org/model/resolve/{revision}/first.onnx",
        f"https://huggingface.co/org/model/resolve/{revision}/second.onnx",
        f"https://huggingface.co/org/first/tree/{revision}",
        f"https://huggingface.co/org/second/tree/{revision}",
    ]
    source = (
        "from huggingface_hub import hf_hub_download as fetch_file, snapshot_download as fetch_snapshot\n"
        "filename = 'first.onnx' if flag else 'second.onnx'\n"
        "repository = 'org/first' if flag else 'org/second'\n"
        f"fetch_file(repo_id='org/model', filename=filename, revision='{revision}')\n"
        f"fetch_snapshot(repo_id=repository, revision='{revision}')\n"
    )
    _, downloads = _python_dynamic_inventory("alternatives.py", source)
    assert [download["url"] for download in downloads] == urls
    assert [download["kind"] for download in downloads] == ["file", "file", "snapshot", "snapshot"]
    assert [download["revision"] for download in downloads] == [revision] * 4


def test_huggingface_alternative_assets_are_independently_required(tmp_path):
    revision = "1" * 40
    first_file = f"https://huggingface.co/org/model/resolve/{revision}/first.onnx"
    second_file = f"https://huggingface.co/org/model/resolve/{revision}/second.onnx"
    first_snapshot = f"https://huggingface.co/org/first/tree/{revision}"
    second_snapshot = f"https://huggingface.co/org/second/tree/{revision}"
    source = (
        "from huggingface_hub import hf_hub_download as fetch_file, snapshot_download as fetch_snapshot\n"
        "filename = 'first.onnx' if flag else 'second.onnx'\n"
        "repository = 'org/first' if flag else 'org/second'\n"
        f"fetch_file(repo_id='org/model', filename=filename, revision='{revision}')\n"
        f"fetch_snapshot(repo_id=repository, revision='{revision}')\n"
    )
    arguments = _python_source_inventory_arguments(tmp_path, source)
    assets = {first_file: _python_huggingface_file_asset(tmp_path / "first.onnx", first_file, revision)}
    arguments["offline_assets"] = assets
    with pytest.raises(ParityError, match=f"missing offline input asset for {second_file}"):
        _source_inventory(**arguments)
    assets[second_file] = _python_huggingface_file_asset(tmp_path / "second.onnx", second_file, revision)
    with pytest.raises(ParityError, match=f"missing offline input asset for {first_snapshot}"):
        _source_inventory(**arguments)
    assets[first_snapshot] = _snapshot_release_asset("fetch.py", tmp_path / "first-snapshot", {"first.bin": b"first\n"})
    with pytest.raises(ParityError, match=f"missing offline input asset for {second_snapshot}"):
        _source_inventory(**arguments)
    assets[second_snapshot] = _snapshot_release_asset("fetch.py", tmp_path / "second-snapshot", {"second.bin": b"second\n"})
    records = _source_inventory(**arguments)
    assert {
        record["origin"] for record in records
        if record["category"] == "release" and record["origin"].startswith("release:fetch.py:")
    } == {f"release:fetch.py:{url}" for url in (first_file, second_file, first_snapshot, second_snapshot)}


def test_huggingface_alias_requires_typed_revision_and_snapshot_evidence(tmp_path):
    revision = "1" * 40
    url = f"https://huggingface.co/org/model/tree/{revision}"
    source = (
        "from huggingface_hub import snapshot_download as fetch_snapshot\n"
        "fetch_snapshot(repo_id='org/model', revision=requested_revision)\n"
    )
    _, downloads = _python_dynamic_inventory("fetch.py", source)
    assert len(downloads) == 1 and downloads[0]["revision"] is None
    resolution_key = downloads[0]["resolution_key"]
    assert resolution_key.startswith("fetch.py:snapshot_download:")
    _, resolved = _python_dynamic_inventory("fetch.py", source, resolved_revisions={resolution_key: revision})
    assert [(download["url"], download["revision"]) for download in resolved] == [(url, revision)]

    arguments = _python_source_inventory_arguments(tmp_path, source)
    with pytest.raises(ParityError, match="mutable or unresolved Hugging Face revision"):
        _source_inventory(**arguments)
    arguments["resolved_revisions"] = {resolution_key: revision}
    with pytest.raises(ParityError, match=f"missing offline input asset for {url}"):
        _source_inventory(**arguments)
    arguments["offline_assets"] = {
        url: _snapshot_release_asset("fetch.py", tmp_path / "snapshot", {"config.json": b"{}\n"}),
    }
    records = _source_inventory(**arguments)
    assert any(record["category"] == "release" and record["origin"] == f"release:fetch.py:{url}" for record in records)


def test_huggingface_subfolders_require_independent_nested_assets(tmp_path):
    revision = "1" * 40
    root_url = f"https://huggingface.co/org/model/resolve/{revision}/weights.onnx"
    nested_url = f"https://huggingface.co/org/model/resolve/{revision}/nested/weights.onnx"
    other_url = f"https://huggingface.co/org/model/resolve/{revision}/other/weights.onnx"
    source = (
        "from huggingface_hub import hf_hub_download as fetch\n"
        "subfolder = 'nested' if flag else 'other'\n"
        f"fetch(repo_id='org/model', filename='weights.onnx', subfolder=subfolder, revision='{revision}')\n"
    )
    _, downloads = _python_dynamic_inventory("fetch.py", source)
    assert [download["url"] for download in downloads] == [nested_url, other_url]
    assert all(download["kind"] == "file" and download["revision"] == revision for download in downloads)

    arguments = _python_source_inventory_arguments(tmp_path, source)
    root_asset = _python_huggingface_file_asset(tmp_path / "root-weights.onnx", root_url, revision)
    root_asset["source_path"] = "root.py"
    arguments["offline_assets"] = {root_url: root_asset}
    with pytest.raises(ParityError, match=f"missing offline input asset for {nested_url}"):
        _source_inventory(**arguments)
    nested_asset = _python_huggingface_file_asset(tmp_path / "nested-weights.onnx", nested_url, revision)
    nested_asset["source_path"] = "nested.py"
    arguments["offline_assets"][nested_url] = nested_asset
    with pytest.raises(ParityError, match=f"missing offline input asset for {other_url}"):
        _source_inventory(**arguments)
    other_asset = _python_huggingface_file_asset(tmp_path / "other-weights.onnx", other_url, revision)
    other_asset["source_path"] = "other.py"
    arguments["offline_assets"][other_url] = other_asset
    records = _source_inventory(**arguments)
    assert {
        record["origin"] for record in records
        if record["category"] == "release" and record["origin"].startswith("release:fetch.py:")
    } == {f"release:fetch.py:{nested_url}", f"release:fetch.py:{other_url}"}


def test_huggingface_literal_kwargs_supply_all_arguments_without_resolver_override(tmp_path):
    revision = "1" * 40
    file_url = f"https://huggingface.co/datasets/org/dataset/resolve/{revision}/nested/weights.onnx"
    snapshot_url = f"https://huggingface.co/datasets/org/dataset/tree/{revision}"
    source = (
        f"hf_hub_download(**{{'repo_id': 'org/dataset', 'filename': 'weights.onnx', 'repo_type': 'dataset', 'subfolder': 'nested', 'revision': '{revision}'}})\n"
        f"snapshot_download(**{{'repo_id': 'org/dataset', 'repo_type': 'dataset', 'revision': '{revision}'}})\n"
    )
    _, downloads = _python_dynamic_inventory("fetch.py", source)
    assert [download["url"] for download in downloads] == [file_url, snapshot_url]
    assert [download["kind"] for download in downloads] == ["file", "snapshot"]
    snapshot_key = downloads[1]["resolution_key"]
    _, resolved = _python_dynamic_inventory(
        "fetch.py", source,
        resolved_revisions={snapshot_key: "2" * 40},
        resolved_urls={snapshot_key: f"https://huggingface.co/org/model/tree/{'2' * 40}"},
    )
    assert [download["url"] for download in resolved] == [file_url, snapshot_url]
    assert [download["revision"] for download in resolved] == [revision, revision]

    arguments = _python_source_inventory_arguments(tmp_path, source)
    with pytest.raises(ParityError, match=f"missing offline input asset for {file_url}"):
        _source_inventory(**arguments)
    arguments["offline_assets"] = {
        file_url: _python_huggingface_file_asset(tmp_path / "weights.onnx", file_url, revision),
    }
    with pytest.raises(ParityError, match=f"missing offline input asset for {snapshot_url}"):
        _source_inventory(**arguments)
    arguments["offline_assets"][snapshot_url] = _snapshot_release_asset(
        "snapshot.py", tmp_path / "snapshot", {"config.json": b"{}\n"},
    )
    records = _source_inventory(**arguments)
    assert {
        record["origin"] for record in records
        if record["category"] == "release" and record["origin"].startswith("release:fetch.py:")
    } == {f"release:fetch.py:{file_url}", f"release:fetch.py:{snapshot_url}"}


def test_huggingface_repo_type_and_open_revision_conflicts_fail_closed():
    revision = "1" * 40
    repo_type_conflict = (
        f"snapshot_download(**{{'repo_id': 'org/model', 'repo_type': 'dataset' if flag else 'model', 'revision': '{revision}'}})\n"
    )
    with pytest.raises(ParityError, match="unresolved Hugging Face repository type"):
        _python_dynamic_inventory("repo-type.py", repo_type_conflict)

    revision_conflict = (
        f"options = {{'repo_id': 'org/model', 'revision': '{revision}', **extra}}\n"
        "snapshot_download(**options)\n"
    )
    with pytest.raises(ParityError, match="conflicting static and unresolved Hugging Face revision"):
        _python_dynamic_inventory("revision.py", revision_conflict)

    repo_type_open = (
        "options = {'repo_id': 'org/model', 'repo_type': 'model', **extra}\n"
        "snapshot_download(**options)\n"
    )
    with pytest.raises(ParityError, match="conflicting static and unresolved Hugging Face repository type"):
        _python_dynamic_inventory("open-repo-type.py", repo_type_open)


def test_huggingface_direct_call_results_and_assigned_aliases_require_typed_evidence(tmp_path):
    revision = "1" * 40
    getattr_url = f"https://huggingface.co/org/model/resolve/{revision}/getattr.onnx"
    factory_url = f"https://huggingface.co/org/model/resolve/{revision}/factory.onnx"
    snapshot_url = f"https://huggingface.co/org/snapshot/tree/{revision}"
    assigned_factory_url = f"https://huggingface.co/org/model/resolve/{revision}/assigned-factory.onnx"
    source = (
        "import huggingface_hub\n"
        "def file_factory():\n"
        "    return huggingface_hub.hf_hub_download\n"
        "def snapshot_factory():\n"
        "    return huggingface_hub.snapshot_download\n"
        f"getattr(huggingface_hub, 'hf_hub_download')(repo_id='org/model', filename='getattr.onnx', revision='{revision}')\n"
        f"file_factory()(repo_id='org/model', filename='factory.onnx', revision='{revision}')\n"
        "assigned_snapshot = getattr(huggingface_hub, 'snapshot_download')\n"
        f"assigned_snapshot(repo_id='org/snapshot', revision='{revision}')\n"
        "assigned_factory = file_factory()\n"
        f"assigned_factory(repo_id='org/model', filename='assigned-factory.onnx', revision='{revision}')\n"
    )
    _, downloads = _python_dynamic_inventory("fetch.py", source)
    assert [download["url"] for download in downloads] == [getattr_url, factory_url, snapshot_url, assigned_factory_url]
    assert [download["kind"] for download in downloads] == ["file", "file", "snapshot", "file"]

    arguments = _python_source_inventory_arguments(tmp_path, source)
    with pytest.raises(ParityError, match=f"missing offline input asset for {getattr_url}"):
        _source_inventory(**arguments)
    arguments["offline_assets"] = {
        getattr_url: _python_huggingface_file_asset(tmp_path / "getattr.onnx", getattr_url, revision),
        factory_url: _python_huggingface_file_asset(tmp_path / "factory.onnx", factory_url, revision),
        assigned_factory_url: _python_huggingface_file_asset(tmp_path / "assigned-factory.onnx", assigned_factory_url, revision),
        snapshot_url: _snapshot_release_asset("snapshot.py", tmp_path / "snapshot", {"config.json": b"{}\n"}),
    }
    records = _source_inventory(**arguments)
    assert {
        record["origin"] for record in records
        if record["category"] == "release" and record["origin"].startswith("release:fetch.py:")
    } == {f"release:fetch.py:{url}" for url in (getattr_url, factory_url, snapshot_url, assigned_factory_url)}


@pytest.mark.parametrize("source,expected", [
    (
        "import requests\nmethod = 'https://example.invalid/actual.onnx'\n"
        "fetch = requests.request if flag else requests.get\nfetch(method, timeout)\n",
        [("https://example.invalid/actual.onnx", "method")],
    ),
    (
        "class Wrapper:\n    pass\nclient = Wrapper()\n"
        "method = 'https://example.invalid/custom.onnx'\nclient.stream(method, timeout)\n",
        [("https://example.invalid/custom.onnx", "method")],
    ),
    (
        "import requests\nmethod = 'GET'\nfetch = requests.request if flag else requests.get\n"
        "fetch(method, PAYLOAD_URL)\n",
        [(None, "PAYLOAD_URL")],
    ),
])
def test_http_known_values_determine_method_and_url_arguments(source, expected):
    _, downloads = _python_dynamic_inventory("known_arguments.py", source)
    assert [(download["url"], download["expression"]) for download in downloads] == expected


def test_http_method_url_union_preserves_both_interpretations():
    source = (
        "import requests\n"
        "method = 'https://example.invalid/actual.onnx' if flag else 'GET'\n"
        "fetch = requests.request if other else requests.get\n"
        "fetch(method, PAYLOAD_URL)\n"
    )
    _, downloads = _python_dynamic_inventory("method_url_union.py", source)
    assert {(download["url"], download["expression"]) for download in downloads} == {
        ("https://example.invalid/actual.onnx", "method"), (None, "PAYLOAD_URL"),
    }


def test_http_known_url_source_requires_its_offline_payload(tmp_path):
    source = (
        "import requests\nmethod = 'https://example.invalid/actual.onnx'\n"
        "fetch = requests.request if flag else requests.get\nfetch(method, timeout)\n"
    )
    arguments = _python_source_inventory_arguments(tmp_path, source)
    with pytest.raises(ParityError, match="missing offline input asset for https://example.invalid/actual.onnx"):
        _source_inventory(**arguments)


def test_http_class_definition_expressions_require_offline_assets(tmp_path):
    urls = [
        "https://example.invalid/decorator",
        "https://example.invalid/base",
        "https://example.invalid/metaclass",
        "https://example.invalid/keyword",
        "https://example.invalid/body",
    ]
    source = (
        "import requests\n"
        "@requests.get('https://example.invalid/decorator')\n"
        "class C(requests.get('https://example.invalid/base'), metaclass=requests.get('https://example.invalid/metaclass'), option=requests.get('https://example.invalid/keyword')):\n"
        "    value = requests.get('https://example.invalid/body')\n"
    )
    _, downloads = _python_dynamic_inventory("class_expressions.py", source)
    assert [download["url"] for download in downloads] == urls
    arguments = _python_source_inventory_arguments(tmp_path, source)
    with pytest.raises(ParityError, match="missing offline input asset for https://example.invalid/decorator"):
        _source_inventory(**arguments)
    arguments["offline_assets"] = _python_offline_assets(tmp_path, urls)
    records = _source_inventory(**arguments)
    assert {
        record["origin"] for record in records
        if record["category"] == "release" and record["origin"].startswith("release:fetch.py:")
    } == {f"release:fetch.py:{url}" for url in urls}


def test_http_assignment_and_deletion_targets_require_offline_assets(tmp_path):
    urls = [
        "https://example.invalid/assign",
        "https://example.invalid/subscript",
        "https://example.invalid/index",
        "https://example.invalid/delete",
        "https://example.invalid/augmented",
        "https://example.invalid/annotated",
        "https://example.invalid/bare-annotated",
    ]
    source = (
        "import requests\n"
        "requests.get('https://example.invalid/assign').value = 1\n"
        "requests.get('https://example.invalid/subscript')[requests.get('https://example.invalid/index')] = 1\n"
        "del requests.get('https://example.invalid/delete').value\n"
        "requests.get('https://example.invalid/augmented').value += 1\n"
        "requests.get('https://example.invalid/annotated').value: int = 1\n"
        "requests.get('https://example.invalid/bare-annotated').value: int\n"
    )
    _, downloads = _python_dynamic_inventory("target_expressions.py", source)
    assert [download["url"] for download in downloads] == urls
    arguments = _python_source_inventory_arguments(tmp_path, source)
    with pytest.raises(ParityError, match="missing offline input asset for https://example.invalid/assign"):
        _source_inventory(**arguments)
    arguments["offline_assets"] = _python_offline_assets(tmp_path, urls)
    records = _source_inventory(**arguments)
    assert {
        record["origin"] for record in records
        if record["category"] == "release" and record["origin"].startswith("release:fetch.py:")
    } == {f"release:fetch.py:{url}" for url in urls}


def test_http_unproven_factory_stream_preserves_both_url_positions(tmp_path):
    first_url = "https://example.invalid/first.onnx"
    second_url = "https://example.invalid/second.onnx"
    source = f"def make(): pass\nmake().stream(U, '{second_url}')\n"
    _, downloads = _python_dynamic_inventory("unproven_factory.py", source)
    assert [(download["url"], download["expression"]) for download in downloads] == [
        (second_url, repr(second_url)), (None, "U"),
    ]
    arguments = _python_source_inventory_arguments(tmp_path, source)
    with pytest.raises(ParityError, match=f"missing offline input asset for {second_url}"):
        _source_inventory(**arguments)
    arguments["resolved_urls"] = {"fetch.py:U": first_url}
    arguments["offline_assets"] = _python_offline_assets(tmp_path, [first_url, second_url])
    records = _source_inventory(**arguments)
    assert {
        record["origin"] for record in records
        if record["category"] == "release" and record["origin"].startswith("release:fetch.py:")
    } == {f"release:fetch.py:{first_url}", f"release:fetch.py:{second_url}"}


def test_http_factory_method_only_semantics_require_proven_httpx():
    source = "import httpx\nhttpx.Client().stream(U, 'https://example.invalid/second.onnx')\n"
    _, downloads = _python_dynamic_inventory("proven_httpx_stream.py", source)
    assert [(download["url"], download["expression"]) for download in downloads] == [
        ("https://example.invalid/second.onnx", "'https://example.invalid/second.onnx'"),
    ]
    optional = "def make(): pass\nmake().stream(U, timeout)\n"
    _, downloads = _python_dynamic_inventory("unproven_factory_optional.py", optional)
    assert [(download["url"], download["expression"]) for download in downloads] == [(None, "U")]


def test_http_custom_url_first_factory_does_not_gain_method_semantics():
    source = (
        "class Wrapper:\n    pass\n"
        "def http_client_factory():\n    return Wrapper()\n"
        "bound = http_client_factory().stream\n"
        "bound(U, 'https://reviewed.example/optional')\n"
    )
    _, downloads = _python_dynamic_inventory("custom_factory.py", source)
    assert [(download["url"], download["expression"]) for download in downloads] == [(None, "U")]


@pytest.mark.parametrize("method_name", ["M", "method"])
def test_http_unresolved_stream_method_preserves_both_url_positions(method_name):
    source = (
        "class Wrapper:\n    pass\n"
        "client = Wrapper()\n"
        f"client.stream({method_name}, 'https://reviewed.example/payload')\n"
    )
    _, downloads = _python_dynamic_inventory("ambiguous_stream_url_positions.py", source)
    assert [(download["url"], download["expression"]) for download in downloads] == [
        ("https://reviewed.example/payload", "'https://reviewed.example/payload'"),
        (None, method_name),
    ]


def test_http_stream_fallback_does_not_invent_optional_or_url_only_downloads():
    optional = "class Wrapper:\n    pass\nclient = Wrapper()\nclient.stream(M, timeout)\n"
    _, downloads = _python_dynamic_inventory("stream_optional.py", optional)
    assert [(download["url"], download["expression"]) for download in downloads] == [(None, "M")]

    url_only = (
        "class Wrapper:\n    pass\nclient = Wrapper()\n"
        "client.stream('https://reviewed.example/first', 'https://reviewed.example/second')\n"
        "client.stream('GET', 'https://reviewed.example/payload')\n"
    )
    _, downloads = _python_dynamic_inventory("stream_url_only.py", url_only)
    assert [(download["url"], download["expression"]) for download in downloads] == [
        ("https://reviewed.example/first", "'https://reviewed.example/first'"),
        ("https://reviewed.example/payload", "'https://reviewed.example/payload'"),
    ]

    proven_url_only = (
        "class Wrapper:\n"
        "    def stream(self, url):\n"
        "        return url\n"
        "client = Wrapper()\n"
        "client.stream(M, 'https://reviewed.example/direct')\n"
        "bound = client.stream\n"
        "bound(N, 'https://reviewed.example/bound')\n"
    )
    _, downloads = _python_dynamic_inventory("proven_url_only.py", proven_url_only)
    assert [(download["url"], download["expression"]) for download in downloads] == [(None, "M"), (None, "N")]


def test_http_static_kwargs_map_method_and_url(tmp_path):
    source = (
        "import requests\n"
        "requests.get(**{'url': 'https://example.invalid/kwargs.onnx'})\n"
        "requests.request(**{'method': 'GET', 'url': REQUEST_URL})\n"
        "options = {'url': NAMED_OPTIONS_URL}\n"
        "requests.get(**options)\n"
    )
    _, downloads = _python_dynamic_inventory("static_kwargs.py", source)
    assert [(download["url"], download["expression"]) for download in downloads] == [
        ("https://example.invalid/kwargs.onnx", "'https://example.invalid/kwargs.onnx'"),
        (None, "REQUEST_URL"),
        (None, "NAMED_OPTIONS_URL"),
    ]
    arguments = _python_source_inventory_arguments(tmp_path, source)
    with pytest.raises(ParityError, match="missing offline input asset for https://example.invalid/kwargs.onnx"):
        _source_inventory(**arguments)


def test_http_dynamic_kwargs_require_typed_resolution(tmp_path):
    source = "import requests\nrequests.get(**options)\n"
    _, downloads = _python_dynamic_inventory("dynamic_kwargs.py", source)
    assert [(download["url"], download["expression"]) for download in downloads] == [(None, "**options")]
    arguments = _python_source_inventory_arguments(tmp_path, source)
    with pytest.raises(ParityError, match=r"unresolved Python download URL for fetch.py:\*\*options"):
        _source_inventory(**arguments)
    url = "https://example.invalid/options.bin"
    arguments["resolved_urls"] = {"fetch.py:**options": url}
    with pytest.raises(ParityError, match="missing offline input asset for https://example.invalid/options.bin"):
        _source_inventory(**arguments)
    payload = tmp_path / "options.bin"
    payload.write_bytes(b"resolved options\n")
    digest = "sha256:" + hashlib.sha256(payload.read_bytes()).hexdigest()
    arguments["offline_assets"] = {url: {
        "path": str(payload), "kind": "file", "digest": digest, "source_path": "fetch.py",
        "members": [{"path": "options.bin", "type": "file", "digest": digest, "exports": [], "dynamic": []}],
    }}
    records = _source_inventory(**arguments)
    assert any(record["category"] == "release" and record["origin"] == f"release:fetch.py:{url}" for record in records)


def test_http_try_handlers_merge_pre_try_and_body_state(tmp_path):
    source = (
        "import httpx\n"
        "c = None\n"
        "try:\n"
        "    c = httpx.Client()\n"
        "    raise RuntimeError()\n"
        "except RuntimeError:\n"
        "    c.get('https://example.invalid/except.onnx')\n"
    )
    _, downloads = _python_dynamic_inventory("try_handler.py", source)
    assert [(download["url"], download["expression"]) for download in downloads] == [
        ("https://example.invalid/except.onnx", "'https://example.invalid/except.onnx'"),
    ]
    arguments = _python_source_inventory_arguments(tmp_path, source)
    with pytest.raises(ParityError, match="missing offline input asset for https://example.invalid/except.onnx"):
        _source_inventory(**arguments)


def test_http_executable_annotations_and_future_semantics(tmp_path):
    source = (
        "import requests\n"
        "def fetch(arg: requests.get('https://example.invalid/parameter.onnx')) -> requests.get('https://example.invalid/return.onnx'):\n"
        "    pass\n"
        "value: requests.get('https://example.invalid/variable.onnx')\n"
        "class Container:\n"
        "    value: requests.get('https://example.invalid/class.onnx')\n"
        "def local():\n"
        "    value: requests.get('https://example.invalid/not-evaluated.onnx')\n"
        "    requests.get('https://example.invalid/local-ordinary.onnx')\n"
    )
    _, downloads = _python_dynamic_inventory("annotations.py", source)
    assert [download["url"] for download in downloads] == [
        "https://example.invalid/parameter.onnx",
        "https://example.invalid/return.onnx",
        "https://example.invalid/variable.onnx",
        "https://example.invalid/class.onnx",
        "https://example.invalid/local-ordinary.onnx",
    ]
    arguments = _python_source_inventory_arguments(tmp_path, source)
    with pytest.raises(ParityError, match="missing offline input asset for https://example.invalid/parameter.onnx"):
        _source_inventory(**arguments)

    future = (
        "from __future__ import annotations\n"
        "import requests\n"
        "def fetch(arg: requests.get('https://example.invalid/future-parameter.onnx')) -> requests.get('https://example.invalid/future-return.onnx'):\n"
        "    pass\n"
        "value: requests.get('https://example.invalid/future-variable.onnx')\n"
        "requests.get('https://example.invalid/ordinary.onnx')\n"
    )
    _, downloads = _python_dynamic_inventory("future_annotations.py", future)
    assert [download["url"] for download in downloads] == ["https://example.invalid/ordinary.onnx"]


def test_http_loop_iterables_transfer_element_markers():
    source = (
        "import httpx\n"
        "for c in [httpx.Client()]:\n"
        "    c.get('https://example.invalid/for-target.onnx')\n"
        "for c, other in [(httpx.Client(), {})]:\n"
        "    c.get('https://example.invalid/for-tuple.onnx')\n"
        "async def fetch():\n"
        "    async for c in [httpx.Client()]:\n"
        "        c.get('https://example.invalid/async-for.onnx')\n"
        "for client in clients:\n"
        "    client.get(UNKNOWN_URL)\n"
        "for client in [{}]:\n"
        "    client.get(MAPPING_URL)\n"
        "for client in {'key': httpx.Client()}:\n"
        "    client.get(DICTIONARY_KEY_URL)\n"
    )
    _, downloads = _python_dynamic_inventory("iterable_clients.py", source)
    assert [(download["url"], download["expression"]) for download in downloads] == [
        ("https://example.invalid/for-target.onnx", "'https://example.invalid/for-target.onnx'"),
        ("https://example.invalid/for-tuple.onnx", "'https://example.invalid/for-tuple.onnx'"),
        ("https://example.invalid/async-for.onnx", "'https://example.invalid/async-for.onnx'"),
        (None, "UNKNOWN_URL"),
    ]


def test_http_comprehension_iterables_require_client_assets_not_mapping_calls(tmp_path):
    url = "https://example.invalid/comprehension.onnx"
    source = f"import httpx\nvalues = [c.get('{url}') for c in [httpx.Client()]]\n"
    _, downloads = _python_dynamic_inventory("comprehension_client.py", source)
    assert [(download["url"], download["expression"]) for download in downloads] == [(url, repr(url))]
    (tmp_path / "client").mkdir()
    arguments = _python_source_inventory_arguments(tmp_path / "client", source)
    with pytest.raises(ParityError, match=f"missing offline input asset for {url}"):
        _source_inventory(**arguments)
    arguments["offline_assets"] = _python_offline_assets(tmp_path / "client", [url])
    records = _source_inventory(**arguments)
    assert any(record["category"] == "release" and record["origin"] == f"release:fetch.py:{url}" for record in records)

    mapping_url = "https://example.invalid/mapping.onnx"
    mapping = f"values = [client.get('{mapping_url}') for client in [{{}}]]\n"
    _, downloads = _python_dynamic_inventory("comprehension_mapping.py", mapping)
    assert downloads == []
    (tmp_path / "mapping").mkdir()
    arguments = _python_source_inventory_arguments(tmp_path / "mapping", mapping)
    records = _source_inventory(**arguments)
    assert not any(record["category"] == "release" and record["origin"] == f"release:fetch.py:{mapping_url}" for record in records)


def test_http_sequence_unpacking_nested_rest_and_zero_iteration(tmp_path):
    source = (
        "import httpx, requests\n"
        "c, other = [httpx.Client(), {}]\n"
        "c.get(PAYLOAD_URL)\n"
        "client, (mapping, *clients) = [httpx.Client(), [{}, requests.Session()]]\n"
        "client.get(ROOT_URL)\n"
        "mapping.get(MAPPING_URL)\n"
        "clients[0].get(REST_URL)\n"
        "client = httpx.Client()\n"
        "values = [client.get(EMPTY_URL) for client in []]\n"
        "client.get(AFTER_URL)\n"
    )
    _, downloads = _python_dynamic_inventory("sequence_unpacking.py", source)
    assert [(download["url"], download["expression"]) for download in downloads] == [
        (None, "PAYLOAD_URL"), (None, "ROOT_URL"), (None, "REST_URL"), (None, "EMPTY_URL"), (None, "AFTER_URL"),
    ]

    exact = "import httpx\nc, other = [httpx.Client(), {}]\nc.get(PAYLOAD_URL)\n"
    (tmp_path / "ordinary").mkdir()
    arguments = _python_source_inventory_arguments(tmp_path / "ordinary", exact)
    with pytest.raises(ParityError, match="unresolved Python download URL for fetch.py:PAYLOAD_URL"):
        _source_inventory(**arguments)
    url = "https://example.invalid/unpacked.onnx"
    arguments["resolved_urls"] = {"fetch.py:PAYLOAD_URL": url}
    arguments["offline_assets"] = _python_offline_assets(tmp_path / "ordinary", [url])
    records = _source_inventory(**arguments)
    assert any(record["category"] == "release" and record["origin"] == f"release:fetch.py:{url}" for record in records)


def test_http_builtin_non_http_classification_respects_shadowing():
    shadowed = (
        "import httpx\n"
        "def dict():\n    return httpx.Client()\n"
        "session = dict()\n"
        "session.get('https://example.invalid/shadowed-builtin.onnx')\n"
        "def fetch(dict):\n"
        "    session = dict()\n"
        "    session.get(PARAMETER_URL)\n"
    )
    _, downloads = _python_dynamic_inventory("shadowed_builtin.py", shadowed)
    assert [(download["url"], download["expression"]) for download in downloads] == [
        ("https://example.invalid/shadowed-builtin.onnx", "'https://example.invalid/shadowed-builtin.onnx'"),
        (None, "PARAMETER_URL"),
    ]
    _, downloads = _python_dynamic_inventory(
        "unshadowed_builtin.py", "def fetch():\n    session = dict()\n    session.get(MAPPING_URL)\n",
    )
    assert downloads == []


def test_http_nested_mappings_and_possible_clients(tmp_path):
    source = (
        "import httpx\n"
        "sessions = {'x': {}}\n"
        "sessions['x'].get('payload')\n"
        "clients = {'x': httpx.Client()}\n"
        "clients['x'].get(CLIENT_URL)\n"
        "possible = {'x': {} if flag else httpx.Client()}\n"
        "possible['x'].get(POSSIBLE_URL)\n"
        "possible['x'].stream('GET', STREAM_URL)\n"
        "sessions = get_sessions()\n"
        "sessions['x'].get(UNKNOWN_URL)\n"
    )
    _, downloads = _python_dynamic_inventory("nested_mappings.py", source)
    assert {(download["url"], download["expression"]) for download in downloads} == {
        (None, "CLIENT_URL"), (None, "POSSIBLE_URL"), (None, "STREAM_URL"), (None, "UNKNOWN_URL"),
    }
    arguments = _python_source_inventory_arguments(tmp_path, "sessions = {'x': {}}\nvalue = sessions['x'].get('payload')\n")
    _source_inventory(**arguments)


def test_http_mapping_alternatives_are_complete_and_hash_seed_stable(tmp_path):
    first = "https://example.invalid/first.onnx"
    second = "https://example.invalid/second.onnx"
    source = (
        "import requests\n"
        f"first = {{'url': {first!r}}}\n"
        f"second = {{'url': {second!r}}}\n"
        "options = first if flag else second\n"
        "requests.get(**{**options})\n"
    )
    expected = [[first, repr(first)], [second, repr(second)]]
    _, downloads = _python_dynamic_inventory("mapping_alternatives.py", source)
    assert [[download["url"], download["expression"]] for download in downloads] == expected

    arguments = _python_source_inventory_arguments(tmp_path, source)
    with pytest.raises(ParityError, match=f"missing offline input asset for {first}"):
        _source_inventory(**arguments)
    arguments["offline_assets"] = _python_offline_assets(tmp_path, [first])
    with pytest.raises(ParityError, match=f"missing offline input asset for {second}"):
        _source_inventory(**arguments)
    arguments["offline_assets"] = _python_offline_assets(tmp_path, [first, second])
    records = _source_inventory(**arguments)
    assert {
        record["origin"] for record in records
        if record["category"] == "release" and record["origin"].startswith("release:fetch.py:")
    } == {f"release:fetch.py:{first}", f"release:fetch.py:{second}"}

    probe = (
        "import json\n"
        "from scripts.validate_rocm_parity import _python_dynamic_inventory\n"
        f"source = {source!r}\n"
        "_, downloads = _python_dynamic_inventory('mapping_alternatives.py', source)\n"
        "print(json.dumps([[download['url'], download['expression']] for download in downloads]))\n"
    )
    outputs = []
    for seed in ("0", "1"):
        result = subprocess.run(
            [sys.executable, "-B", "-c", probe],
            cwd=Path(__file__).resolve().parents[2],
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": seed},
            check=True, capture_output=True, text=True,
        )
        outputs.append(json.loads(result.stdout))
    assert outputs == [expected, expected]


def test_http_open_expansions_preserve_unknown_urls_and_receivers(tmp_path):
    literal = "https://example.invalid/literal.onnx"
    resolved = "https://example.invalid/resolved.onnx"
    mapping = "https://example.invalid/mapping.onnx"
    sequence = "https://example.invalid/sequence.onnx"
    source = (
        "import httpx\n"
        "import requests\n"
        f"options = {{'url': {literal!r}, **extra}}\n"
        "requests.get(**options)\n"
        "sessions = {'x': {}, **clients}\n"
        "sessions['x'].get(MAPPING_URL)\n"
        "c = [httpx.Client(), *extra_clients]\n"
        "c[0].get(SEQUENCE_URL)\n"
        f"explicit = {{**extra, 'url': {literal!r}}}\n"
        "requests.get(**explicit)\n"
    )
    _, downloads = _python_dynamic_inventory("open_expansions.py", source)
    assert [(download["url"], download["expression"]) for download in downloads] == [
        (literal, repr(literal)),
        (None, "**options"),
        (None, "MAPPING_URL"),
        (None, "SEQUENCE_URL"),
        (literal, repr(literal)),
    ]

    arguments = _python_source_inventory_arguments(tmp_path, source)
    with pytest.raises(ParityError, match=f"missing offline input asset for {literal}"):
        _source_inventory(**arguments)
    arguments["offline_assets"] = _python_offline_assets(tmp_path, [literal])
    with pytest.raises(ParityError, match=r"unresolved Python download URL for fetch.py:\*\*options"):
        _source_inventory(**arguments)
    arguments["resolved_urls"] = {
        "fetch.py:**options": resolved,
        "fetch.py:MAPPING_URL": mapping,
        "fetch.py:SEQUENCE_URL": sequence,
    }
    with pytest.raises(ParityError, match=f"missing offline input asset for {resolved}"):
        _source_inventory(**arguments)
    arguments["offline_assets"] = _python_offline_assets(tmp_path, [literal, resolved, mapping, sequence])
    records = _source_inventory(**arguments)
    assert {
        record["origin"] for record in records
        if record["category"] == "release" and record["origin"].startswith("release:fetch.py:")
    } == {f"release:fetch.py:{url}" for url in (literal, resolved, mapping, sequence)}


def test_http_named_expressions_and_boolops_require_offline_assets(tmp_path):
    walrus = "https://example.invalid/walrus.onnx"
    boolean = "https://example.invalid/boolean.onnx"
    direct = "https://example.invalid/direct-boolean.onnx"
    zero_iteration = "https://example.invalid/zero-iteration.onnx"
    short_circuit = "https://example.invalid/short-circuit.onnx"
    conditional = "https://example.invalid/conditional.onnx"
    source = (
        "import httpx\n"
        "if (c := httpx.Client()):\n"
        f"    c.get({walrus!r})\n"
        "c = existing or httpx.Client()\n"
        f"c.get({boolean!r})\n"
        f"(existing or httpx.Client()).get({direct!r})\n"
        "c = None\n"
        "values = [(c := httpx.Client()) for item in [0]]\n"
        f"c.get({zero_iteration!r})\n"
        "c = httpx.Client()\n"
        "flag and (c := {})\n"
        f"c.get({short_circuit!r})\n"
        "(c := {}) if flag else None\n"
        f"c.get({conditional!r})\n"
        "if (client := {}):\n"
        "    client.get(MAPPING_URL)\n"
    )
    _, downloads = _python_dynamic_inventory("named_and_boolean.py", source)
    assert [download["url"] for download in downloads] == [walrus, boolean, direct, zero_iteration, short_circuit, conditional]
    arguments = _python_source_inventory_arguments(tmp_path, source)
    with pytest.raises(ParityError, match=f"missing offline input asset for {walrus}"):
        _source_inventory(**arguments)
    arguments["offline_assets"] = _python_offline_assets(tmp_path, [walrus, boolean, direct, zero_iteration, short_circuit, conditional])
    records = _source_inventory(**arguments)
    assert {
        record["origin"] for record in records
        if record["category"] == "release" and record["origin"].startswith("release:fetch.py:")
    } == {f"release:fetch.py:{url}" for url in (walrus, boolean, direct, zero_iteration, short_circuit, conditional)}


def test_http_supported_star_imports_preserve_exports_and_existing_clients(tmp_path):
    urls = [
        "https://example.invalid/star-get.onnx",
        "https://example.invalid/existing-client.onnx",
        "https://example.invalid/star-client.onnx",
    ]
    source = (
        "import httpx as hx\n"
        "from requests import *\n"
        f"get({urls[0]!r})\n"
        "c = hx.Client()\n"
        f"c.get({urls[1]!r})\n"
        "from httpx import *\n"
        "client = Client()\n"
        f"client.get({urls[2]!r})\n"
    )
    _, downloads = _python_dynamic_inventory("star_imports.py", source)
    assert [download["url"] for download in downloads] == urls
    arguments = _python_source_inventory_arguments(tmp_path, source)
    with pytest.raises(ParityError, match=f"missing offline input asset for {urls[0]}"):
        _source_inventory(**arguments)
    arguments["offline_assets"] = _python_offline_assets(tmp_path, urls)
    records = _source_inventory(**arguments)
    assert {
        record["origin"] for record in records
        if record["category"] == "release" and record["origin"].startswith("release:fetch.py:")
    } == {f"release:fetch.py:{url}" for url in urls}


def test_http_syntactic_shortcuts_respect_known_non_http_receivers(tmp_path):
    source = (
        "requests = {}\n"
        "session = requests.Session()\n"
        "session.get('https://example.invalid/shadowed-constructor.onnx')\n"
        "mapping = {}\n"
        "mapping.urlopen('https://example.invalid/mapping-urlopen.onnx')\n"
        "mapping.urlretrieve('https://example.invalid/mapping-urlretrieve.onnx')\n"
        "urlopen = {}\n"
        "urlopen('https://example.invalid/shadowed-urlopen.onnx')\n"
    )
    _, downloads = _python_dynamic_inventory("non_http_shortcuts.py", source)
    assert downloads == []
    arguments = _python_source_inventory_arguments(tmp_path, source)
    records = _source_inventory(**arguments)
    assert not any(
        record["category"] == "release" and record["origin"].startswith("release:fetch.py:")
        for record in records
    )


def test_http_aliased_call_result_does_not_retain_callable_marker(tmp_path):
    first = "https://example.invalid/first.onnx"
    response = "https://example.invalid/response-attribute.onnx"
    source = (
        "import requests\n"
        "fetch = requests.get\n"
        f"response = fetch({first!r})\n"
        f"response.get({response!r})\n"
    )
    _, downloads = _python_dynamic_inventory("aliased_response.py", source)
    assert [(download["url"], download["expression"]) for download in downloads] == [(first, repr(first))]
    arguments = _python_source_inventory_arguments(tmp_path, source)
    arguments["offline_assets"] = _python_offline_assets(tmp_path, [first])
    records = _source_inventory(**arguments)
    assert {
        record["origin"] for record in records
        if record["category"] == "release" and record["origin"].startswith("release:fetch.py:")
    } == {f"release:fetch.py:{first}"}


def test_http_attribute_and_subscript_locations(tmp_path):
    attribute_url = "https://example.invalid/attribute.onnx"
    source = (
        "import httpx\n"
        "class Config:\n"
        "    def run(self):\n"
        f"        self.c = httpx.Client()\n        self.c.get('{attribute_url}')\n"
        "        self.session = {}\n        self.session.get(MAPPING_URL)\n"
    )
    _, downloads = _python_dynamic_inventory("attribute_locations.py", source)
    assert [(download["url"], download["expression"]) for download in downloads] == [(attribute_url, repr(attribute_url))]
    arguments = _python_source_inventory_arguments(tmp_path, source)
    with pytest.raises(ParityError, match=f"missing offline input asset for {attribute_url}"):
        _source_inventory(**arguments)
    arguments["offline_assets"] = _python_offline_assets(tmp_path, [attribute_url])
    records = _source_inventory(**arguments)
    assert any(record["category"] == "release" and record["origin"] == f"release:fetch.py:{attribute_url}" for record in records)

    overwritten = (
        "import httpx\n"
        "clients = [httpx.Client()]\n"
        "clients[0] = {}\n"
        "clients[0].get(STALE_URL)\n"
        "for c in clients:\n"
        "    c.get(ITERATION_URL)\n"
    )
    _, downloads = _python_dynamic_inventory("overwritten_subscript.py", overwritten)
    assert downloads == []

    merged = (
        "import httpx\n"
        "clients = [httpx.Client()]\n"
        "other = clients\n"
        "if flag:\n"
        "    clients[0] = {}\n"
        "other[0].get(BRANCH_ALIAS_URL)\n"
        "def setup():\n"
        "    clients[0] = httpx.Client()\n"
        "setup()\n"
        "other[0].get(DEFERRED_URL)\n"
    )
    _, downloads = _python_dynamic_inventory("merged_locations.py", merged)
    assert {(download["url"], download["expression"]) for download in downloads} == {
        (None, "BRANCH_ALIAS_URL"), (None, "DEFERRED_URL"),
    }

    cross_method = (
        "import httpx\n"
        "class Config:\n"
        "    def setup(self):\n"
        "        self.c = httpx.Client()\n"
        "    def run(self):\n"
        "        self.c.get(CROSS_METHOD_URL)\n"
    )
    _, downloads = _python_dynamic_inventory("cross_method.py", cross_method)
    assert [(download["url"], download["expression"]) for download in downloads] == [(None, "CROSS_METHOD_URL")]


def test_http_class_outer_name_remains_bound_during_class_body(tmp_path):
    url = "https://example.invalid/class-outer.onnx"
    source = f"import httpx\nC = httpx.Client()\nclass C:\n    C.get('{url}')\n"
    _, downloads = _python_dynamic_inventory("class_outer.py", source)
    assert [(download["url"], download["expression"]) for download in downloads] == [(url, repr(url))]
    root = tmp_path / "class-outer"
    root.mkdir()
    arguments = _python_source_inventory_arguments(root, source)
    arguments["offline_assets"] = _python_offline_assets(root, [url])
    records = _source_inventory(**arguments)
    assert any(record["category"] == "release" and record["origin"] == f"release:fetch.py:{url}" for record in records)


def test_http_match_subject_values_reach_captures(tmp_path):
    source = (
        "import httpx, requests\n"
        "match [httpx.Client(), {}, requests.Session()]:\n"
        "    case [first, *rest]:\n"
        "        first.get(FIRST_URL)\n"
        "        rest[0].get(MAPPING_URL)\n"
        "        rest[1].get(REST_URL)\n"
        "match {'client': httpx.Client(), 'nested': {'session': requests.Session()}, 'mapping': {}, 'other': requests.Session()}:\n"
        "    case {'client': c, 'nested': {'session': session}, 'mapping': mapping, **rest}:\n"
        "        c.get(CLIENT_URL)\n"
        "        session.get(SESSION_URL)\n"
        "        mapping.get(MAPPING_URL)\n"
        "        rest['other'].get(REST_CLIENT_URL)\n"
        "match [httpx.Client()]:\n"
        "    case [c] | (c,):\n"
        "        c.get(OR_URL)\n"
    )
    _, downloads = _python_dynamic_inventory("match_subjects.py", source)
    assert [(download["url"], download["expression"]) for download in downloads] == [
        (None, "FIRST_URL"), (None, "REST_URL"), (None, "CLIENT_URL"),
        (None, "SESSION_URL"), (None, "REST_CLIENT_URL"), (None, "OR_URL"),
    ]

    url = "https://example.invalid/match.onnx"
    exact = f"import httpx\nmatch [httpx.Client(), {{}}]:\n    case [c, other]:\n        c.get('{url}')\n        other.get(MAPPING_URL)\n"
    root = tmp_path / "match"
    root.mkdir()
    arguments = _python_source_inventory_arguments(root, exact)
    with pytest.raises(ParityError, match=f"missing offline input asset for {url}"):
        _source_inventory(**arguments)
    arguments["offline_assets"] = _python_offline_assets(root, [url])
    records = _source_inventory(**arguments)
    assert any(record["category"] == "release" and record["origin"] == f"release:fetch.py:{url}" for record in records)


def test_http_local_urlopen_callables_do_not_inherit_urllib(tmp_path):
    local = (
        "def urlopen(url):\n"
        "    return url\n"
        "urlopen('https://example.invalid/local-open.onnx')\n"
        "urlretrieve = lambda url: url\n"
        "urlretrieve('https://example.invalid/local-retrieve.onnx')\n"
    )
    _, downloads = _python_dynamic_inventory("local_urlopen.py", local)
    assert downloads == []
    root = tmp_path / "local-callable"
    root.mkdir()
    arguments = _python_source_inventory_arguments(root, local)
    records = _source_inventory(**arguments)
    assert not any(record["category"] == "release" and "local-" in record["origin"] for record in records)

    unknown = (
        "urlopen('https://example.invalid/unknown-open.onnx')\n"
        "urlretrieve('https://example.invalid/unknown-retrieve.onnx')\n"
    )
    _, downloads = _python_dynamic_inventory("unknown_urlopen.py", unknown)
    assert [download["url"] for download in downloads] == [
        "https://example.invalid/unknown-open.onnx", "https://example.invalid/unknown-retrieve.onnx",
    ]
    imported = (
        "from urllib.request import urlopen, urlretrieve\n"
        "urlopen('https://example.invalid/urllib-open.onnx')\n"
        "urlretrieve('https://example.invalid/urllib-retrieve.onnx')\n"
    )
    _, downloads = _python_dynamic_inventory("imported_urlopen.py", imported)
    assert [download["url"] for download in downloads] == [
        "https://example.invalid/urllib-open.onnx", "https://example.invalid/urllib-retrieve.onnx",
    ]

    root = tmp_path / "unknown-callable"
    root.mkdir()
    arguments = _python_source_inventory_arguments(root, unknown)
    with pytest.raises(ParityError, match="missing offline input asset for https://example.invalid/unknown-open.onnx"):
        _source_inventory(**arguments)
    urls = ["https://example.invalid/unknown-open.onnx", "https://example.invalid/unknown-retrieve.onnx"]
    arguments["offline_assets"] = _python_offline_assets(root, urls)
    records = _source_inventory(**arguments)
    assert {
        record["origin"] for record in records
        if record["category"] == "release" and record["origin"].startswith("release:fetch.py:")
    } == {f"release:fetch.py:{url}" for url in urls}


def test_http_aliases_reanalyze_module_and_converge_competing_writers():
    source = (
        "import httpx\n"
        "c = None\n"
        "def setup():\n"
        "    global c\n"
        "    c = httpx.Client()\n"
        "setup()\n"
        "c.get('https://example.invalid/module-setup.bin')\n"
        "def outer():\n"
        "    c = None\n"
        "    def setup_inner():\n"
        "        nonlocal c\n"
        "        c = httpx.Client()\n"
        "    setup_inner()\n"
        "    c.get('https://example.invalid/active-nonlocal.bin')\n"
        "def outer_import():\n"
        "    import httpx as c\n"
        "    def fetch():\n"
        "        nonlocal c\n"
        "        c.get('https://example.invalid/import-nonlocal.bin')\n"
        "def outer_from_import():\n"
        "    from httpx import get as c\n"
        "    def fetch():\n"
        "        nonlocal c\n"
        "        c('https://example.invalid/from-import-nonlocal.bin')\n"
        "def cleanup():\n"
        "    global c\n"
        "    c = None\n"
        "def fetch():\n"
        "    c.get('https://example.invalid/competing-writers.bin')\n"
    )
    _, downloads = _python_dynamic_inventory("module_reanalysis.py", source)
    assert {download["url"] for download in downloads} == {
        "https://example.invalid/module-setup.bin",
        "https://example.invalid/active-nonlocal.bin",
        "https://example.invalid/import-nonlocal.bin",
        "https://example.invalid/from-import-nonlocal.bin",
        "https://example.invalid/competing-writers.bin",
    }
    assert len(downloads) == 5


def test_abbreviated_http_session_and_client_constructors_are_tracked():
    source = (
        "import requests\n"
        "import httpx\n"
        "import requests as rq\n"
        "import httpx as hx\n"
        "import urllib.request\n"
        "from requests import Session as S\n"
        "s = requests.Session()\n"
        "s.get('https://example.invalid/session.bin')\n"
        "x = S()\n"
        "x.get('https://example.invalid/imported-session.bin')\n"
        "c = httpx.Client()\n"
        "c.get('https://example.invalid/client.bin')\n"
        "r = rq.Session()\n"
        "r.get('https://example.invalid/alias-session.bin')\n"
        "with rq.Session() as context:\n"
        "    context.get('https://example.invalid/context-session.bin')\n"
        "with hx.Client() as client_context:\n"
        "    client_context.get('https://example.invalid/context-client.bin')\n"
        "fetch = requests.get\n"
        "fetch('https://example.invalid/function-alias.bin')\n"
        "bound = c.get\n"
        "bound('https://example.invalid/bound-alias.bin')\n"
        "fetch_url = urllib.request.urlretrieve\n"
        "fetch_url('https://example.invalid/urllib-alias.bin')\n"
        "async def direct_async():\n"
        "    async with httpx.AsyncClient() as async_client:\n"
        "        await async_client.get('https://example.invalid/async-client.bin')\n"
        "async def aliased_async():\n"
        "    async with hx.AsyncClient() as async_client:\n"
        "        await async_client.get('https://example.invalid/alias-async-client.bin')\n"
    )
    _, downloads = _python_dynamic_inventory("abbreviated.py", source)
    assert [download["url"] for download in downloads] == [
        "https://example.invalid/session.bin",
        "https://example.invalid/imported-session.bin",
        "https://example.invalid/client.bin",
        "https://example.invalid/alias-session.bin",
        "https://example.invalid/context-session.bin",
        "https://example.invalid/context-client.bin",
        "https://example.invalid/function-alias.bin",
        "https://example.invalid/bound-alias.bin",
        "https://example.invalid/urllib-alias.bin",
        "https://example.invalid/async-client.bin",
        "https://example.invalid/alias-async-client.bin",
    ]


def test_http_sequence_alternatives_open_and_unordered_unpacking(tmp_path):
    urls = [
        "https://example.invalid/open-unpack.onnx",
        "https://example.invalid/starred-alternative.onnx",
        "https://example.invalid/set-unpack.onnx",
    ]
    source = (
        "import httpx\n"
        "def fetch(others):\n"
        "    c, *rest = [httpx.Client(), *others]\n"
        f"    c.get({urls[0]!r})\n"
        "values = [*([{}] if flag else [httpx.Client()])]\n"
        f"values[0].get({urls[1]!r})\n"
        "first, second = {httpx.Client(), None}\n"
        f"second.get({urls[2]!r})\n"
    )
    _, downloads = _python_dynamic_inventory("fetch.py", source)
    assert [(download["url"], download["expression"]) for download in downloads] == [
        (url, repr(url)) for url in urls
    ]

    arguments = _python_source_inventory_arguments(tmp_path, source)
    with pytest.raises(ParityError, match=f"missing offline input asset for {urls[0]}"):
        _source_inventory(**arguments)
    arguments["offline_assets"] = _python_offline_assets(tmp_path, urls)
    records = _source_inventory(**arguments)
    assert {
        record["origin"] for record in records
        if record["category"] == "release" and record["origin"].startswith("release:fetch.py:")
    } == {f"release:fetch.py:{url}" for url in urls}

    probe = (
        "import json\n"
        "from scripts.validate_rocm_parity import _python_dynamic_inventory\n"
        f"source = {source!r}\n"
        "_, downloads = _python_dynamic_inventory('fetch.py', source)\n"
        "print(json.dumps([[download['url'], download['expression']] for download in downloads]))\n"
    )
    expected = [[url, repr(url)] for url in urls]
    for seed in ("0", "1", "12", "19"):
        result = subprocess.run(
            [sys.executable, "-B", "-c", probe],
            cwd=Path(__file__).resolve().parents[2],
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": seed},
            check=True, capture_output=True, text=True,
        )
        assert json.loads(result.stdout) == expected


def test_http_while_test_rejoins_loop_head_and_requires_offline_asset(tmp_path):
    url = "https://example.invalid/while-second-test.onnx"
    source = (
        "import httpx\n"
        "c = {}\n"
        "i = 0\n"
        f"while (not i) or c.get({url!r}):\n"
        "    if i:\n"
        "        break\n"
        "    c = httpx.Client()\n"
        "    i = 1\n"
    )
    _, downloads = _python_dynamic_inventory("fetch.py", source)
    assert [(download["url"], download["expression"]) for download in downloads] == [(url, repr(url))]
    arguments = _python_source_inventory_arguments(tmp_path, source)
    with pytest.raises(ParityError, match=f"missing offline input asset for {url}"):
        _source_inventory(**arguments)
    arguments["offline_assets"] = _python_offline_assets(tmp_path, [url])
    records = _source_inventory(**arguments)
    assert any(record["category"] == "release" and record["origin"] == f"release:fetch.py:{url}" for record in records)


def test_http_unions_preserve_structures_and_conditional_constructor_classes(tmp_path):
    container_url = "https://example.invalid/container-union.onnx"
    custom_url = "https://example.invalid/custom-stream.onnx"
    httpx_url = "https://example.invalid/httpx-stream.onnx"
    source = (
        "import requests, httpx\n"
        "class Wrapper:\n"
        "    def stream(self, url):\n"
        "        return url\n"
        "flag = True\n"
        "values = [requests.get] if flag else requests.get\n"
        f"values[0]({container_url!r})\n"
        "c = (httpx.Client if condition else Wrapper)()\n"
        f"c.stream(M, {httpx_url!r})\n"
    )
    _, downloads = _python_dynamic_inventory("fetch.py", source)
    assert {(download["url"], download["expression"]) for download in downloads} == {
        (container_url, repr(container_url)),
        (httpx_url, repr(httpx_url)),
        (None, "M"),
    }
    dynamic = next(download for download in downloads if download["expression"] == "M")
    arguments = _python_source_inventory_arguments(tmp_path, source)
    arguments["resolved_urls"] = {dynamic["resolution_key"]: custom_url}
    arguments["offline_assets"] = _python_offline_assets(tmp_path, [container_url, custom_url, httpx_url])
    records = _source_inventory(**arguments)
    assert {
        record["origin"] for record in records
        if record["category"] == "release" and record["origin"].startswith("release:fetch.py:")
    } == {f"release:fetch.py:{url}" for url in (container_url, custom_url, httpx_url)}


def test_http_expression_wrappers_preserve_static_markers_and_offline_assets(tmp_path):
    urls = [
        "https://example.invalid/getattr.onnx",
        "https://example.invalid/getattr-constructor.onnx",
        "https://example.invalid/import.onnx",
        "https://example.invalid/import-fromlist.onnx",
        "https://example.invalid/list-conversion.onnx",
        "https://example.invalid/tuple-conversion.onnx",
        "https://example.invalid/subscript-constructor.onnx",
        "https://example.invalid/mapping-constructor.onnx",
    ]
    source = (
        "import requests, httpx\n"
        "fetch = getattr(requests, 'get')\n"
        f"fetch({urls[0]!r})\n"
        "client = getattr(httpx, 'Client')()\n"
        f"client.get({urls[1]!r})\n"
        "fetch = __import__('requests').get\n"
        f"fetch({urls[2]!r})\n"
        "fetch = __import__('requests', fromlist=['get']).get\n"
        f"fetch({urls[3]!r})\n"
        "fetch = list([requests.get])[0]\n"
        f"fetch({urls[4]!r})\n"
        "fetch = tuple([requests.get])[0]\n"
        f"fetch({urls[5]!r})\n"
        "client = [httpx.Client][0]()\n"
        f"client.get({urls[6]!r})\n"
        "client = {'C': httpx.Client}['C']()\n"
        f"client.get({urls[7]!r})\n"
    )
    _, downloads = _python_dynamic_inventory("fetch.py", source)
    assert [download["url"] for download in downloads] == urls
    arguments = _python_source_inventory_arguments(tmp_path, source)
    with pytest.raises(ParityError, match=f"missing offline input asset for {urls[0]}"):
        _source_inventory(**arguments)
    arguments["offline_assets"] = _python_offline_assets(tmp_path, urls)
    records = _source_inventory(**arguments)
    assert {
        record["origin"] for record in records
        if record["category"] == "release" and record["origin"].startswith("release:fetch.py:")
    } == {f"release:fetch.py:{url}" for url in urls}


def test_http_urllib_request_urls_are_pinned_and_dynamic_keys_stable(tmp_path):
    actual = "https://example.invalid/request-actual.onnx"
    resolved = "https://example.invalid/request-dynamic.onnx"
    contradictory = "https://example.invalid/request-contradictory.onnx"
    source = (
        "import urllib.request\n"
        "from urllib.request import Request\n"
        f"urllib.request.urlopen(urllib.request.Request({actual!r}))\n"
        f"request = Request({actual!r})\n"
        "alias = request\n"
        "urllib.request.urlopen(alias)\n"
        "urllib.request.urlopen(urllib.request.Request(PAYLOAD_URL))\n"
    )
    _, downloads = _python_dynamic_inventory("fetch.py", source)
    assert [(download["url"], download["expression"]) for download in downloads] == [
        (actual, f"urllib.request.Request({actual!r})"),
        (actual, "alias"),
        (None, "urllib.request.Request(PAYLOAD_URL)"),
    ]
    static_key = downloads[0]["resolution_key"]
    dynamic_key = downloads[2]["resolution_key"]
    assert dynamic_key == "fetch.py:http:7:0:urllib.request.Request(PAYLOAD_URL)"

    arguments = _python_source_inventory_arguments(tmp_path, source)
    with pytest.raises(ParityError, match=f"missing offline input asset for {actual}"):
        _source_inventory(**arguments)
    arguments["offline_assets"] = _python_offline_assets(tmp_path, [actual, contradictory])
    with pytest.raises(ParityError, match="unresolved Python download URL.*PAYLOAD_URL"):
        _source_inventory(**arguments)
    arguments["resolved_urls"] = {dynamic_key: resolved}
    with pytest.raises(ParityError, match=f"missing offline input asset for {resolved}"):
        _source_inventory(**arguments)

    arguments["offline_assets"] = _python_offline_assets(tmp_path, [actual, resolved])
    arguments["resolved_urls"] = {static_key: actual, dynamic_key: resolved}
    records = _source_inventory(**arguments)
    assert {
        record["origin"] for record in records
        if record["category"] == "release" and record["origin"].startswith("release:fetch.py:")
    } == {f"release:fetch.py:{actual}", f"release:fetch.py:{resolved}"}

    arguments["resolved_urls"] = {static_key: contradictory, dynamic_key: resolved}
    with pytest.raises(ParityError, match="contradictory Python download URL resolver") as error:
        _source_inventory(**arguments)
    assert static_key in str(error.value)


def test_http_request_objects_and_client_send_require_origin_assets(tmp_path):
    urls = [
        "https://example.invalid/httpx-send.onnx",
        "https://example.invalid/httpx-async-send.onnx",
        "https://example.invalid/requests-send.onnx",
    ]
    resolved = "https://example.invalid/send-dynamic.onnx"
    source = (
        "import asyncio, httpx, requests\n"
        f"request = httpx.Request('GET', {urls[0]!r})\n"
        "request_alias = request\n"
        "client = httpx.Client()\n"
        "client.send(request_alias)\n"
        "async_client = httpx.AsyncClient()\n"
        "async def fetch():\n"
        "    await async_client.send(request=request_alias)\n"
        f"prepared = requests.Request(method='GET', url={urls[1]!r}).prepare()\n"
        "prepared_alias = prepared\n"
        "session = requests.Session()\n"
        "session.send(prepared_alias)\n"
        "requests.Session.send(session, prepared_alias)\n"
        f"async_request = httpx.Request('GET', {urls[2]!r})\n"
        "async def fetch_other():\n"
        "    await async_client.send(async_request)\n"
        "session.send({})\n"
        "dynamic_request = httpx.Request('GET', SEND_URL)\n"
        "client.send(dynamic_request)\n"
    )
    _, downloads = _python_dynamic_inventory("fetch.py", source)
    assert [download["url"] for download in downloads] == [urls[0], urls[0], urls[1], urls[1], urls[2], None]
    assert all(download["expression"] in {"request_alias", "prepared_alias", "async_request", "dynamic_request"} for download in downloads)
    dynamic_key = downloads[-1]["resolution_key"]
    assert dynamic_key.endswith(":dynamic_request")

    arguments = _python_source_inventory_arguments(tmp_path, source)
    arguments["resolved_urls"] = {dynamic_key: resolved}
    with pytest.raises(ParityError, match=f"missing offline input asset for {urls[0]}"):
        _source_inventory(**arguments)
    arguments["offline_assets"] = _python_offline_assets(tmp_path, [*urls, resolved])
    records = _source_inventory(**arguments)
    assert {
        record["origin"] for record in records
        if record["category"] == "release" and record["origin"].startswith("release:fetch.py:")
    } == {f"release:fetch.py:{url}" for url in [*urls, resolved]}


def test_http_partial_snapshots_bound_calls_and_zero_argument_urls(tmp_path):
    urls = [
        "https://example.invalid/partial-snapshot.onnx",
        "https://example.invalid/partial-later.onnx",
        "https://example.invalid/partial-request.onnx",
        "https://example.invalid/partial-unbound.onnx",
        "https://example.invalid/partial-keyword.onnx",
    ]
    resolved = "https://example.invalid/partial-dynamic.onnx"
    source = (
        "import functools, requests\n"
        "from functools import partial\n"
        "session = requests.Session()\n"
        f"url = {urls[0]!r}\n"
        "fetch = functools.partial(requests.get, url)\n"
        f"url = {urls[1]!r}\n"
        "fetch()\n"
        f"bound = partial(session.request, 'GET', url={urls[2]!r})\n"
        "bound()\n"
        f"unbound = partial(requests.Session.get, session, {urls[3]!r})\n"
        "unbound()\n"
        "get_alias = requests.get\n"
        f"keyword = partial(get_alias, url={urls[4]!r})\n"
        "keyword()\n"
        "dynamic = partial(session.get, PAYLOAD_URL)\n"
        "dynamic()\n"
        "known_non_http = partial(dict, url='https://example.invalid/not-a-request.onnx')\n"
        "known_non_http()\n"
    )
    _, downloads = _python_dynamic_inventory("fetch.py", source)
    assert [(download["url"], download["expression"]) for download in downloads] == [
        (urls[0], "url"),
        (urls[2], repr(urls[2])),
        (urls[3], repr(urls[3])),
        (urls[4], repr(urls[4])),
        (None, "PAYLOAD_URL"),
    ]
    dynamic_key = downloads[-1]["resolution_key"]
    assert dynamic_key.endswith(":PAYLOAD_URL")

    arguments = _python_source_inventory_arguments(tmp_path, source)
    arguments["resolved_urls"] = {dynamic_key: resolved}
    with pytest.raises(ParityError, match=f"missing offline input asset for {urls[0]}"):
        _source_inventory(**arguments)
    arguments["offline_assets"] = _python_offline_assets(tmp_path, [urls[0], *urls[2:], resolved])
    records = _source_inventory(**arguments)
    assert {
        record["origin"] for record in records
        if record["category"] == "release" and record["origin"].startswith("release:fetch.py:")
    } == {f"release:fetch.py:{url}" for url in [urls[0], *urls[2:], resolved]}


def test_http_importlib_static_modules_preserve_urls_and_non_http_modules(tmp_path):
    urls = [
        "https://example.invalid/importlib-requests.onnx",
        "https://example.invalid/importlib-httpx.onnx",
        "https://example.invalid/importlib-urllib.onnx",
    ]
    resolved = "https://example.invalid/importlib-dynamic.onnx"
    source = (
        "import importlib\n"
        "from importlib import import_module as load\n"
        f"importlib.import_module('requests').get({urls[0]!r})\n"
        f"load('httpx').get({urls[1]!r})\n"
        "module = importlib.import_module('urllib.request')\n"
        f"module.urlopen({urls[2]!r})\n"
        "load('requests').get(PAYLOAD_URL)\n"
        "importlib.import_module('json').get('https://example.invalid/not-http.onnx')\n"
    )
    _, downloads = _python_dynamic_inventory("fetch.py", source)
    assert [(download["url"], download["expression"]) for download in downloads] == [
        (urls[0], repr(urls[0])),
        (urls[1], repr(urls[1])),
        (urls[2], repr(urls[2])),
        (None, "PAYLOAD_URL"),
    ]
    dynamic_key = downloads[-1]["resolution_key"]
    assert dynamic_key.endswith(":PAYLOAD_URL")

    arguments = _python_source_inventory_arguments(tmp_path, source)
    arguments["resolved_urls"] = {dynamic_key: resolved}
    with pytest.raises(ParityError, match=f"missing offline input asset for {urls[0]}"):
        _source_inventory(**arguments)
    arguments["offline_assets"] = _python_offline_assets(tmp_path, [*urls, resolved])
    records = _source_inventory(**arguments)
    assert {
        record["origin"] for record in records
        if record["category"] == "release" and record["origin"].startswith("release:fetch.py:")
    } == {f"release:fetch.py:{url}" for url in [*urls, resolved]}


def test_http_value_copies_survive_rebinding_deletion_and_branches(tmp_path):
    urls = [
        "https://example.invalid/copied-rebind.onnx",
        "https://example.invalid/copied-delete.onnx",
        "https://example.invalid/copied-branch.onnx",
        "https://example.invalid/copied-attribute.onnx",
        "https://example.invalid/copied-subscript.onnx",
        "https://example.invalid/copied-container-rebind.onnx",
        "https://example.invalid/copied-object-rebind.onnx",
        "https://example.invalid/copied-alias-group.onnx",
        "https://example.invalid/copied-before-rebind.onnx",
    ]
    source = (
        "import requests\n"
        "class Box: pass\n"
        "box = Box()\n"
        "s = requests.Session()\n"
        "copied = s\n"
        "deleted = s\n"
        "s = {}\n"
        f"copied.get({urls[0]!r})\n"
        "del s\n"
        f"deleted.get({urls[1]!r})\n"
        "branch_source = requests.Session()\n"
        "if flag:\n"
        "    branch_copy = branch_source\n"
        "else:\n"
        "    branch_copy = requests.Session()\n"
        "branch_source = {}\n"
        f"branch_copy.get({urls[2]!r})\n"
        "box.session = requests.Session()\n"
        "attribute_copy = box.session\n"
        "box.session = {}\n"
        f"attribute_copy.get({urls[3]!r})\n"
        "clients = [requests.Session()]\n"
        "subscript_copy = clients[0]\n"
        "clients[0] = {}\n"
        f"subscript_copy.get({urls[4]!r})\n"
        "shared = [requests.Session()]\n"
        "shared_copy = shared\n"
        "shared = [{}]\n"
        "shared[0] = {}\n"
        f"shared_copy[0].get({urls[5]!r})\n"
        "shared_box = Box()\n"
        "shared_box.value = requests.Session()\n"
        "shared_box_copy = shared_box\n"
        "shared_box = Box()\n"
        "shared_box.value = {}\n"
        f"shared_box_copy.value.get({urls[6]!r})\n"
        "group = [{}]\n"
        "group_first = group\n"
        "group_second = group\n"
        "group = []\n"
        "group_first[0] = requests.Session()\n"
        f"group_second[0].get({urls[7]!r})\n"
        "before = [{}]\n"
        "before_copy = before\n"
        "before[0] = requests.Session()\n"
        "before = []\n"
        f"before_copy[0].get({urls[8]!r})\n"
        "non_http_group = [requests.Session()]\n"
        "non_http_first = non_http_group\n"
        "non_http_second = non_http_group\n"
        "non_http_group = []\n"
        "non_http_first[0] = {}\n"
        "non_http_second[0].get(MAPPING_URL)\n"
        "new_container = [requests.Session()]\n"
        "new_container_copy = new_container\n"
        "new_container = [{}]\n"
        "new_container[0].get(MAPPING_URL)\n"
        "plain = {}\n"
        "plain_copy = plain\n"
        "plain = requests.Session()\n"
        "plain_copy.get(MAPPING_URL)\n"
        "box.plain = {}\n"
        "plain_attribute = box.plain\n"
        "box.plain = requests.Session()\n"
        "plain_attribute.get(MAPPING_URL)\n"
        "plain_items = [{}]\n"
        "plain_item = plain_items[0]\n"
        "plain_items[0] = requests.Session()\n"
        "plain_item.get(MAPPING_URL)\n"
    )
    _, downloads = _python_dynamic_inventory("fetch.py", source)
    assert [download["url"] for download in downloads] == urls
    arguments = _python_source_inventory_arguments(tmp_path, source)
    with pytest.raises(ParityError, match=f"missing offline input asset for {urls[0]}"):
        _source_inventory(**arguments)
    arguments["offline_assets"] = _python_offline_assets(tmp_path, urls)
    records = _source_inventory(**arguments)
    assert {
        record["origin"] for record in records
        if record["category"] == "release" and record["origin"].startswith("release:fetch.py:")
    } == {f"release:fetch.py:{url}" for url in urls}


def test_http_function_defaults_explicit_arguments_and_local_returns(tmp_path):
    urls = [
        "https://example.invalid/default-function.onnx",
        "https://example.invalid/default-lambda.onnx",
        "https://example.invalid/default-async.onnx",
        "https://example.invalid/explicit-client.onnx",
        "https://example.invalid/local-factory.onnx",
        "https://example.invalid/conditional-factory.onnx",
        "https://example.invalid/multiple-callsites.onnx",
        "https://example.invalid/default-keyword.onnx",
    ]
    source = (
        "import asyncio, requests\n"
        "def fetch_default(s=requests.Session()):\n"
        f"    s.get({urls[0]!r})\n"
        "fetch_default()\n"
        "lambda_default = lambda s=requests.Session(): "
        f"s.get({urls[1]!r})\n"
        "lambda_default()\n"
        "async def async_default(s=requests.Session()):\n"
        f"    await s.get({urls[2]!r})\n"
        "asyncio.run(async_default())\n"
        "def explicit_default(s=requests.Session()):\n"
        "    s.get(EXPLICIT_MAPPING_URL)\n"
        "explicit_default({})\n"
        "async def async_explicit(s=requests.Session()):\n"
        "    await s.get(ASYNC_MAPPING_URL)\n"
        "asyncio.run(async_explicit({}))\n"
        "def explicit_client(s=requests.Session()):\n"
        f"    s.get({urls[3]!r})\n"
        "explicit_client(requests.Session())\n"
        "def make_client():\n"
        "    return requests.Session()\n"
        "made = make_client()\n"
        f"made.get({urls[4]!r})\n"
        "def choose_client():\n"
        "    return requests.Session() if flag else {}\n"
        "chosen = choose_client()\n"
        f"chosen.get({urls[5]!r})\n"
        "def multiple(s=requests.Session()):\n"
        f"    s.get({urls[6]!r})\n"
        "multiple({})\n"
        "multiple()\n"
        "def keyword_default(*, s=requests.Session()):\n"
        f"    s.get({urls[7]!r})\n"
        "keyword_default()\n"
        "def keyword_explicit(s=requests.Session()):\n"
        "    s.get(KEYWORD_MAPPING_URL)\n"
        "keyword_explicit(s={})\n"
        "def make_mapping():\n"
        "    return {}\n"
        "mapping = make_mapping()\n"
        "mapping.get(MAPPING_URL)\n"
    )
    _, downloads = _python_dynamic_inventory("fetch.py", source)
    assert [download["url"] for download in downloads] == urls
    arguments = _python_source_inventory_arguments(tmp_path, source)
    with pytest.raises(ParityError, match=f"missing offline input asset for {urls[0]}"):
        _source_inventory(**arguments)
    arguments["offline_assets"] = _python_offline_assets(tmp_path, urls)
    records = _source_inventory(**arguments)
    assert {
        record["origin"] for record in records
        if record["category"] == "release" and record["origin"].startswith("release:fetch.py:")
    } == {f"release:fetch.py:{url}" for url in urls}


def test_http_attribute_constructors_and_subclass_ancestry(tmp_path):
    urls = [
        "https://example.invalid/attribute-session.onnx",
        "https://example.invalid/attribute-client.onnx",
        "https://example.invalid/attribute-async-client.onnx",
        "https://example.invalid/attribute-alias.onnx",
        "https://example.invalid/subclass-session.onnx",
        "https://example.invalid/subclass-derived.onnx",
        "https://example.invalid/subclass-conditional-alias.onnx",
        "https://example.invalid/subclass-conditional-base.onnx",
    ]
    source = (
        "import asyncio, httpx, requests\n"
        "class NS: pass\n"
        "ns = NS()\n"
        "ns.session_factory = requests.Session\n"
        f"ns.session_factory().get({urls[0]!r})\n"
        "ns.client_factory = httpx.Client\n"
        "c = ns.client_factory()\n"
        f"c.get({urls[1]!r})\n"
        "ns.async_factory = httpx.AsyncClient\n"
        "async def use_attribute():\n"
        f"    await ns.async_factory().get({urls[2]!r})\n"
        "asyncio.run(use_attribute())\n"
        "Constructor = requests.Session\n"
        "ns.alias_factory = Constructor\n"
        f"ns.alias_factory().get({urls[3]!r})\n"
        "class MySession(requests.Session): pass\n"
        f"MySession().get({urls[4]!r})\n"
        "class DerivedSession(MySession): pass\n"
        f"DerivedSession().get({urls[5]!r})\n"
        "Base = requests.Session if flag else httpx.Client\n"
        "class ConditionalClient(Base): pass\n"
        f"ConditionalClient().get({urls[6]!r})\n"
        "class DirectConditional(httpx.AsyncClient if flag else requests.Session): pass\n"
        f"DirectConditional().get({urls[7]!r})\n"
        "class MappingSubclass(dict): pass\n"
        "MappingSubclass().get(MAPPING_URL)\n"
        "ns.mapping = {}\n"
        "ns.mapping.get(MAPPING_URL)\n"
    )
    _, downloads = _python_dynamic_inventory("fetch.py", source)
    assert [download["url"] for download in downloads] == urls
    arguments = _python_source_inventory_arguments(tmp_path, source)
    with pytest.raises(ParityError, match=f"missing offline input asset for {urls[0]}"):
        _source_inventory(**arguments)
    arguments["offline_assets"] = _python_offline_assets(tmp_path, urls)
    records = _source_inventory(**arguments)
    assert {
        record["origin"] for record in records
        if record["category"] == "release" and record["origin"].startswith("release:fetch.py:")
    } == {f"release:fetch.py:{url}" for url in urls}


def test_http_namedexpr_and_getattr_value_wrappers(tmp_path):
    urls = [
        "https://example.invalid/named-callee.onnx",
        "https://example.invalid/named-receiver.onnx",
        "https://example.invalid/named-constructor.onnx",
        "https://example.invalid/named-argument.onnx",
        "https://example.invalid/getattr-default.onnx",
        "https://example.invalid/getattr-constructor.onnx",
        "https://example.invalid/getattr-union.onnx",
        "https://example.invalid/getattr-fallback.onnx",
        "https://example.invalid/getattr-unknown.onnx",
        "https://example.invalid/getattr-unknown-method.onnx",
    ]
    source = (
        "import requests, httpx\n"
        f"(fetch := requests.get)({urls[0]!r})\n"
        f"(s := requests.Session()).get({urls[1]!r})\n"
        f"(C := httpx.Client)().get({urls[2]!r})\n"
        f"requests.get((argument := {urls[3]!r}))\n"
        "fetch_default = getattr(requests, 'get', None)\n"
        f"fetch_default({urls[4]!r})\n"
        "c = getattr(httpx, 'Client', None)()\n"
        f"c.get({urls[5]!r})\n"
        "name = 'request' if flag else 'post'\n"
        "fetch_union = getattr(requests, name)\n"
        f"fetch_union('GET', {urls[6]!r})\n"
        "fetch_missing = getattr(requests, 'missing', requests.get)\n"
        f"fetch_missing({urls[7]!r})\n"
        "fetch_unknown = getattr(requests, unknown_name)\n"
        f"fetch_unknown({urls[8]!r})\n"
        f"fetch_unknown('GET', {urls[9]!r})\n"
        "class NS: pass\n"
        "ns = NS()\n"
        "ns.value = {}\n"
        "non_http = getattr(ns, 'value', requests.get)\n"
        "non_http(MAPPING_URL)\n"
        "mapping_non_http = getattr({}, unknown_name)\n"
        "mapping_non_http(MAPPING_URL)\n"
    )
    _, downloads = _python_dynamic_inventory("fetch.py", source)
    assert [download["url"] for download in downloads] == urls
    arguments = _python_source_inventory_arguments(tmp_path, source)
    with pytest.raises(ParityError, match=f"missing offline input asset for {urls[0]}"):
        _source_inventory(**arguments)
    arguments["offline_assets"] = _python_offline_assets(tmp_path, urls)
    records = _source_inventory(**arguments)
    assert {
        record["origin"] for record in records
        if record["category"] == "release" and record["origin"].startswith("release:fetch.py:")
    } == {f"release:fetch.py:{url}" for url in urls}


def test_http_static_url_alternatives_each_require_offline_assets(tmp_path):
    first = "https://example.invalid/first.onnx"
    second = "https://example.invalid/second.onnx"
    source = (
        "import requests\n"
        "if flag:\n"
        f"    url = {first!r}\n"
        "else:\n"
        f"    url = {second!r}\n"
        "requests.get(url)\n"
        "requests.get(url=url)\n"
        "options = {'url': url}\n"
        "requests.get(**options)\n"
    )
    _, downloads = _python_dynamic_inventory("fetch.py", source)
    assert len(downloads) == 6
    assert {(download["url"], download["expression"]) for download in downloads} == {
        (first, "url"), (second, "url"),
    }
    assert len({download["resolution_key"] for download in downloads}) == 3
    arguments = _python_source_inventory_arguments(tmp_path, source)
    with pytest.raises(ParityError, match=f"missing offline input asset for {first}"):
        _source_inventory(**arguments)
    arguments["offline_assets"] = _python_offline_assets(tmp_path, [first])
    with pytest.raises(ParityError, match=f"missing offline input asset for {second}"):
        _source_inventory(**arguments)
    arguments["offline_assets"] = _python_offline_assets(tmp_path, [first, second])
    records = _source_inventory(**arguments)
    assert {
        record["origin"] for record in records
        if record["category"] == "release" and record["origin"].startswith("release:fetch.py:")
    } == {f"release:fetch.py:{first}", f"release:fetch.py:{second}"}


def test_http_dynamic_resolver_is_callsite_scoped_and_rejects_legacy_collision(tmp_path):
    first = "https://example.invalid/first-dynamic.onnx"
    second = "https://example.invalid/second-dynamic.onnx"
    source = (
        "import requests\n"
        "def first_fetch(url):\n"
        "    requests.get(url)\n"
        "def second_fetch(url):\n"
        "    requests.get(url)\n"
    )
    _, downloads = _python_dynamic_inventory("fetch.py", source)
    assert [download["url"] for download in downloads] == [None, None]
    keys = [download["resolution_key"] for download in downloads]
    assert len(set(keys)) == 2

    arguments = _python_source_inventory_arguments(tmp_path, source)
    arguments["resolved_urls"] = {"fetch.py:url": first}
    with pytest.raises(ParityError, match="legacy Python download URL resolver is ambiguous"):
        _source_inventory(**arguments)
    arguments["resolved_urls"] = dict(zip(keys, [first, second]))
    arguments["offline_assets"] = _python_offline_assets(tmp_path, [first, second])
    records = _source_inventory(**arguments)
    assert {
        record["origin"] for record in records
        if record["category"] == "release" and record["origin"].startswith("release:fetch.py:")
    } == {f"release:fetch.py:{first}", f"release:fetch.py:{second}"}


def test_http_unknown_star_import_invalidates_builtin_assumptions(tmp_path):
    url = "https://example.invalid/star-shadowed-dict.onnx"
    source = (
        "from external import *\n"
        "client = dict()\n"
        f"client.get({url!r})\n"
    )
    _, downloads = _python_dynamic_inventory("fetch.py", source)
    assert [(download["url"], download["expression"]) for download in downloads] == [(url, repr(url))]
    arguments = _python_source_inventory_arguments(tmp_path, source)
    with pytest.raises(ParityError, match=f"missing offline input asset for {url}"):
        _source_inventory(**arguments)
    arguments["offline_assets"] = _python_offline_assets(tmp_path, [url])
    records = _source_inventory(**arguments)
    assert any(record["category"] == "release" and record["origin"] == f"release:fetch.py:{url}" for record in records)


@pytest.mark.parametrize("binding", [
    "from config import revision\n",
    "del revision\n",
    "for item in []:\n    revision = 'main'\nelse:\n    snapshot_download(repo_id='org/model', revision=revision)\n",
    "[(revision := 'main') for item in [0]]\n",
    "for item in []:\n    snapshot_download(repo_id='org/model', revision=revision)\n    revision = 'main'\n",
])
def test_ambiguous_reaching_revisions_require_typed_resolver(binding):
    revision = "1" * 40
    source = f"revision = '{revision}'\n" + binding
    if "snapshot_download" not in binding:
        source += "snapshot_download(repo_id='org/model', revision=revision)\n"
    _, downloads = _python_dynamic_inventory("ambiguous.py", source)
    assert len(downloads) == 1 and downloads[0]["revision"] is None
    _, resolved = _python_dynamic_inventory(
        "ambiguous.py", source, resolved_revisions={downloads[0]["resolution_key"]: revision},
    )
    assert resolved[0]["revision"] == revision


def test_comprehension_target_does_not_leak_but_named_expression_is_ambiguous():
    revision = "1" * 40
    source = (
        f"revision = '{revision}'\n"
        "values = [revision for revision in ['main']]\n"
        "snapshot_download(repo_id='org/model', revision=revision)\n"
        "values = [(revision := 'main') for item in [0]]\n"
        "snapshot_download(repo_id='org/model', revision=revision)\n"
    )
    _, downloads = _python_dynamic_inventory("comprehension.py", source)
    assert [download["revision"] for download in downloads] == [revision, None]


def test_source_inventory_rejects_stale_import_without_typed_resolver(tmp_path):
    revision = "1" * 40
    source = (
        f"revision = '{revision}'\n"
        "from config import revision\n"
        "snapshot_download(repo_id='org/model', revision=revision)\n"
    )
    _test_git(tmp_path, "init", "-q")
    _test_git(tmp_path, "config", "user.name", "Parity Test")
    _test_git(tmp_path, "config", "user.email", "parity@example.invalid")
    (tmp_path / "fetch.py").write_text(source)
    _test_git(tmp_path, "add", "fetch.py")
    _test_git(tmp_path, "commit", "-q", "-m", "ambiguous import")
    commit = _test_git(tmp_path, "rev-parse", "HEAD")
    _, downloads = _python_dynamic_inventory("fetch.py", source)
    arguments = dict(
        repository=tmp_path, commit=commit, gitlink_roots={},
        owner_rules=[{"prefix": "", "component_id": "probe", "behavior_id": "probe/artifact"}],
        frontend={"path": shutil.which("clang") or "/usr/bin/clang", "arguments": []},
        dependency_locks={}, resolved_urls={}, runtime_inventory={}, offline_assets={},
    )
    with pytest.raises(ParityError, match="mutable or unresolved Hugging Face revision"):
        _source_inventory(**arguments)
    arguments["resolved_revisions"] = {downloads[0]["resolution_key"]: revision}
    with pytest.raises(ParityError, match="missing offline input asset"):
        _source_inventory(**arguments)


def test_junit_requires_exact_nonempty_testcase_ids(tmp_path):
    path = tmp_path / "result.xml"
    test = {
        "junit_path": path.name,
        "test_id": "selected",
        "testcase_ids": ["expected-case"],
        "expected": 1,
        "passed": 1,
        "failed": 0,
        "unverified": 0,
        "outcome": "passed",
    }

    def validate(case):
        path.write_text(f'<testsuite name="selected" component="probe" backend="amd" tests="1" failures="0" errors="0" skipped="0">{case}</testsuite>')
        test["junit_digest"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
        _check_junit(str(tmp_path), test, "probe", "amd")

    validate('<testcase id="expected-case" classname="probe" name="case"/>')
    with pytest.raises(ParityError, match="testcase identity coverage mismatch"):
        validate('<testcase id="unrelated-case" classname="probe" name="case"/>')
    with pytest.raises(ParityError, match="invalid or duplicate JUnit testcase"):
        validate("<testcase/>")


def test_host_bound_execution_checks_physical_host_and_pid(tmp_path):
    observation_path = tmp_path / "command-host.json"
    argv = ["/bin/sh", "-c", "printf host-bound"]
    execution = execute(
        ["/usr/bin/python3", "-I", "-S", "-B", "-c", _host_bound_execution_code(argv, str(observation_path))],
        cwd=tmp_path,
        evidence_root=tmp_path,
        execution_id="host-bound-command",
        acceptance_run_id="host-bound-test",
        environment={"PATH": "/usr/bin:/bin"},
    )
    evidence = validate_execution_record(execution, acceptance_run_id="host-bound-test")
    document = json.loads(observation_path.read_text())
    observation = _host_observation_reference(observation_path)
    platform = {"host": document["host"], "host_id": document["host_id"]}
    _check_host_bound_execution(evidence, observation, argv, {"PATH": "/usr/bin:/bin"}, platform, "host-bound test")
    with pytest.raises(ParityError, match="host/PID/target observation mismatch"):
        _check_host_bound_execution(evidence, observation, argv, {"PATH": "/usr/bin:/bin"}, {**platform, "host_id": "another-machine"}, "host-bound test")


def _raw_snapshot_fixture(root):
    revision = "1" * 40
    url = f"https://huggingface.co/org/model/tree/{revision}"
    snapshot = root / "snapshot"
    asset = _snapshot_release_asset("fetch.py", snapshot, {"config.json": b"{}\n", "weights.bin": b"weights\n"})
    normal = (snapshot / "config.json").read_bytes()
    lfs = (snapshot / "weights.bin").read_bytes()
    lfs_oid = hashlib.sha256(lfs).hexdigest()
    pointer = f"version https://git-lfs.github.com/spec/v1\noid sha256:{lfs_oid}\nsize {len(lfs)}\n".encode()
    api_members = [
        {"path": "config.json", "type": "file", "oid": _git_blob_oid(normal), "size": len(normal)},
        {"path": "weights.bin", "type": "file", "oid": _git_blob_oid(pointer), "size": len(pointer), "lfs": {"oid": lfs_oid, "size": len(lfs)}},
    ]
    response_directory = root / "api"
    response_directory.mkdir()
    first_url = _snapshot_api_url(url, "model")
    second_url = first_url + "&cursor=second"
    pages = []
    for index, (members, next_url) in enumerate(((api_members[:1], second_url), (api_members[1:], None))):
        response_path = response_directory / f"page-{index:06d}.json"
        response_path.write_bytes(json.dumps(members, sort_keys=True, separators=(",", ":")).encode())
        pages.append({
            "url": first_url if index == 0 else second_url,
            "response_path": str(response_path),
            "response_digest": "sha256:" + hashlib.sha256(response_path.read_bytes()).hexdigest(),
            "status": 200,
            "link_header": f'<{next_url}>; rel="next"' if next_url else "",
        })
    manifest_path = response_directory / "manifest.json"
    manifest = {"repo_type": "model", "repository": url.split("/tree/", 1)[0], "revision": revision, "pages": pages}
    manifest_path.write_bytes(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())
    request = {
        "url": first_url,
        "repo_type": "model",
        "repository": manifest["repository"],
        "revision": revision,
        "response_directory": str(response_directory),
        "manifest_path": str(manifest_path),
        "manifest_digest": "sha256:" + hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "fixture_replay": True,
    }
    execution = execute(
        ["/usr/bin/python3", "-I", "-S", "-B", "-c", _snapshot_tree_source_code(request)],
        cwd=root,
        evidence_root=root,
        execution_id="snapshot-source-test",
        acceptance_run_id="acceptance",
        parent_execution_id="driver",
        environment={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"},
    )
    tree = {
        "repository": manifest["repository"],
        "revision": revision,
        "repo_type": "model",
        "members": asset["members"],
        "source_request": request,
        "source_execution": execution,
    }
    data = {
        "acceptance_run": {
            "id": "acceptance",
            "evidence_mode": "validator-fixture",
            "driver_execution": {"execution_id": "driver"},
            "offline_assets": {url: asset},
        }
    }
    return data, url, tree


def test_snapshot_raw_pages_lfs_ids_and_repository_urls(tmp_path):
    revision = "1" * 40
    assert _snapshot_api_url(f"https://huggingface.co/datasets/org/data/tree/{revision}", "dataset") == f"https://huggingface.co/api/datasets/org/data/tree/{revision}?recursive=true"
    assert _snapshot_api_url(f"https://huggingface.co/spaces/org/demo/tree/{revision}", "space") == f"https://huggingface.co/api/spaces/org/demo/tree/{revision}?recursive=true"
    data, url, tree = _raw_snapshot_fixture(tmp_path)
    _check_snapshot_tree_source(data, url, tree)
    production = copy.deepcopy(data)
    production["acceptance_run"]["evidence_mode"] = "production"
    with pytest.raises(ParityError, match="fixture replay is not production evidence"):
        _check_snapshot_tree_source(production, url, tree)
    entries = {
        "config.json": {"path": "config.json", "type": "file", "oid": "0" * 40},
        "weights.bin": {"path": "weights.bin", "type": "file", "oid": "0" * 40},
    }
    with pytest.raises(ParityError, match="snapshot Git blob identity mismatch"):
        _check_snapshot_api_members(data["acceptance_run"]["offline_assets"][url], entries, url)


def test_oci_loader_symlinks_resolve_regular_content(tmp_path):
    layout = tmp_path / "preload-layout"
    manifest_digest, _, _, _ = _nested_zstd_oci_layout(layout, (
        {"path": "etc/ld.so.preload", "type": "symlink", "target": "../loader/preload-2"},
        {"path": "loader/preload-2", "type": "symlink", "target": "preload-1"},
        {"path": "loader/preload-1", "content": b"libcuda.so\n"},
    ))
    inspection = inspect_oci_layout(layout, expected_manifest_digest=manifest_digest)
    assert inspection["ld_preload"] == "libcuda.so\n"
    with pytest.raises(ParityError, match="OCI loader preload file"):
        _check_oci_native_closure(inspection)
    cache_root = tmp_path / "cache-layout"
    manifest_digest, _, _, _ = _nested_zstd_oci_layout(cache_root, (
        {"path": "etc/ld.so.cache", "type": "symlink", "target": "../loader/cache-2"},
        {"path": "loader/cache-2", "type": "symlink", "target": "cache-1"},
        {"path": "loader/cache-1", "content": b"cache"},
    ))
    inspection = inspect_oci_layout(cache_root, expected_manifest_digest=manifest_digest)
    assert inspection["loader_cache_present"] is True
    dangling = {
        "etc": {"type": "directory"},
        "etc/ld.so.preload": {"type": "symlink", "target": "missing"},
    }
    with pytest.raises(ValueError, match="dangling loader path"):
        _final_regular_content(dangling, "etc/ld.so.preload")


def test_oci_loader_missing_etc_is_absent_but_dangling_target_is_rejected():
    for rootfs in ({}, {"etc": {"type": "directory"}}):
        assert _final_regular_content(rootfs, "etc/ld.so.cache") is None
        assert _final_regular_content(rootfs, "etc/ld.so.preload") is None
    dangling = {"etc": {"type": "directory"}, "etc/ld.so.cache": {"type": "symlink", "target": "missing"}}
    with pytest.raises(ValueError, match="dangling loader path"):
        _final_regular_content(dangling, "etc/ld.so.cache")


def test_oci_producer_binds_daemon_image_container_and_cidfile(tmp_path):
    image = "sha256:" + "1" * 64
    container = "a" * 64
    cidfile = tmp_path / "container.cid"
    cidfile.write_text(container + "\n")
    inspection = {"Image": image, "Id": container}
    _verify_inspected_container_identity(inspection, container_id=container, resolved_image_id=image, cidfile=cidfile)
    with pytest.raises(ValueError, match="image identity mismatch"):
        _verify_inspected_container_identity({**inspection, "Image": "sha256:" + "2" * 64}, container_id=container, resolved_image_id=image, cidfile=cidfile)
    with pytest.raises(ValueError, match="container identity mismatch"):
        _verify_inspected_container_identity({**inspection, "Id": "b" * 64}, container_id=container, resolved_image_id=image, cidfile=cidfile)
    cidfile.write_text("c" * 64)
    with pytest.raises(ValueError, match="cidfile container identity mismatch"):
        _verify_inspected_container_identity(inspection, container_id=container, resolved_image_id=image, cidfile=cidfile)


def test_native_wheel_dependency_resolves_from_physical_extraction(tmp_path):
    package = tmp_path / "package"
    package.mkdir()
    dependency_source = tmp_path / "dependency.c"
    dependency_source.write_text("int bundle_value(void) { return 42; }\n")
    dependency = package / "libbundle.so"
    subprocess.run(["/usr/bin/cc", "-shared", "-fPIC", str(dependency_source), "-Wl,-soname,libbundle.so", "-o", str(dependency)], check=True, capture_output=True)
    suffix = subprocess.run(["python3-config", "--extension-suffix"], check=True, capture_output=True, text=True).stdout.strip()
    includes = subprocess.run(["python3-config", "--includes"], check=True, capture_output=True, text=True).stdout.split()
    initializer_source = tmp_path / "initializer.c"
    initializer_source.write_text(
        "#include <Python.h>\n"
        "extern int bundle_value(void);\n"
        "static struct PyModuleDef definition = {PyModuleDef_HEAD_INIT, \"_native\", NULL, -1, NULL};\n"
        "PyMODINIT_FUNC PyInit__native(void) { return bundle_value() == 42 ? PyModule_Create(&definition) : NULL; }\n"
    )
    initializer = package / f"_native{suffix}"
    subprocess.run(["/usr/bin/cc", "-shared", "-fPIC", *includes, str(initializer_source), f"-L{package}", "-lbundle", "-Wl,-rpath,$ORIGIN", "-o", str(initializer)], check=True, capture_output=True)
    members = {f"pkg/{dependency.name}": dependency.read_bytes(), f"pkg/{initializer.name}": initializer.read_bytes()}
    record_name = "native-0.0.dist-info/RECORD"
    rows = [f"{name},sha256={base64.urlsafe_b64encode(hashlib.sha256(content).digest()).rstrip(b'=').decode()},{len(content)}" for name, content in members.items()]
    rows.append(f"{record_name},,")
    members[record_name] = ("\n".join(rows) + "\n").encode()
    wheel_path = tmp_path / "native-0.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel_path, "w") as wheel:
        for name, content in members.items():
            wheel.writestr(name, content)
    wheel_root = tmp_path / "native-install"
    with zipfile.ZipFile(wheel_path) as wheel:
        wheel.extractall(wheel_root)
    _check_wheel_installation(wheel_path, wheel_root, wheel_path.name)
    extracted_dependency = wheel_root / "pkg" / dependency.name
    extracted_initializer = wheel_root / "pkg" / initializer.name
    dependency_inspection = inspect_elf_bytes(extracted_dependency.read_bytes(), "pkg/libbundle.so")
    initializer_inspection = inspect_elf_bytes(extracted_initializer.read_bytes(), f"pkg/{initializer.name}")
    assert "libbundle.so" in initializer_inspection["needed"]
    logical = f"{wheel_path.name}:pkg/libbundle.so"
    resolved = resolve_library(
        "libbundle.so",
        consumer=extracted_initializer,
        inspection=initializer_inspection,
        objects={logical: (extracted_dependency, dependency_inspection)},
        working_directory=wheel_root,
    )
    assert resolved == logical


def test_dependency_mirror_binds_nested_revision_license_and_lfs(tmp_path):
    nested = tmp_path / "nested"
    root = tmp_path / "root"
    for repository in (nested, root):
        repository.mkdir()
        _test_git(repository, "init", "-q")
        _test_git(repository, "config", "user.name", "Parity Test")
        _test_git(repository, "config", "user.email", "parity@example.invalid")
    (nested / "LICENSE").write_text("Nested independent license\n")
    (nested / "nested.c").write_text("int nested;\n")
    _test_git(nested, "add", ".")
    _test_git(nested, "commit", "-q", "-m", "nested")
    nested_revision = _test_git(nested, "rev-parse", "HEAD")
    _test_git(nested, "commit", "--allow-empty", "-q", "-m", "other nested revision")
    other_nested_revision = _test_git(nested, "rev-parse", "HEAD")
    (root / "LICENSE").write_text("Root license\n")
    payload = b"sealed LFS payload\n"
    oid = hashlib.sha256(payload).hexdigest()
    (root / "media.bin").write_text(f"version https://git-lfs.github.com/spec/v1\noid sha256:{oid}\nsize {len(payload)}\n")
    _test_git(root, "add", ".")
    _test_git(root, "update-index", "--add", "--cacheinfo", f"160000,{nested_revision},vendor")
    _test_git(root, "commit", "-q", "-m", "root")
    revision = _test_git(root, "rev-parse", "HEAD")
    (root / "media.bin").write_bytes(payload)
    mirror = tmp_path / "root.git"
    nested_mirror = tmp_path / "nested.git"
    _test_git(root, "clone", "--bare", "-q", str(root), str(mirror))
    _test_git(nested, "clone", "--bare", "-q", str(nested), str(nested_mirror))
    nested_declaration = {
        "path": str(nested_mirror),
        "digest": _digest(snapshot_tree(nested_mirror)["entries"]),
        "revision": nested_revision,
        "tree_id": _test_git(nested_mirror, "rev-parse", f"{nested_revision}^{{tree}}"),
        "checkout_digest": _source_tree_digest(_repository_entries(nested_mirror, nested_revision)),
        "license_path": str(nested / "LICENSE"),
        "license_member": "LICENSE",
        "license_evidence": "sha256:" + hashlib.sha256((nested / "LICENSE").read_bytes()).hexdigest(),
        "lfs_objects": {},
    }
    declarations = {"vendor": nested_declaration}
    roots = {"vendor": str(nested_mirror)}
    lock = {
        "repository": "https://example.invalid/dependency.git",
        "revision": revision,
        "mirror_path": str(mirror),
        "mirror_digest": _digest(snapshot_tree(mirror)["entries"]),
        "mirror_type": "bare-git",
        "tree_id": _test_git(mirror, "rev-parse", f"{revision}^{{tree}}"),
        "checkout_digest": _source_tree_digest(_repository_entries(mirror, revision), roots),
        "license_path": str(root / "LICENSE"),
        "license_member": "LICENSE",
        "license_evidence": "sha256:" + hashlib.sha256((root / "LICENSE").read_bytes()).hexdigest(),
        "gitlink_mirrors": declarations,
        "lfs_objects": {oid: {"path": str(root / "media.bin"), "digest": f"sha256:{oid}", "size": len(payload)}},
    }
    _dependency_mirror_digest(lock, "dependency")
    wrong_revision = copy.deepcopy(lock)
    wrong_revision["gitlink_mirrors"]["vendor"]["revision"] = other_nested_revision
    assert _dependency_lock_identity(wrong_revision) != _dependency_lock_identity(lock)
    with pytest.raises(ParityError, match="nested mirror revision mismatch"):
        _dependency_mirror_digest(wrong_revision, "dependency")
    wrong_license = copy.deepcopy(lock)
    wrong_license["gitlink_mirrors"]["vendor"]["license_evidence"] = lock["license_evidence"]
    with pytest.raises(ParityError, match="dependency licensed-member mismatch"):
        _dependency_mirror_digest(wrong_license, "dependency")
    missing_lfs = copy.deepcopy(lock)
    missing_lfs["lfs_objects"] = {}
    with pytest.raises(ParityError, match="missing sealed LFS object"):
        _dependency_mirror_digest(missing_lfs, "dependency")


def test_source_digest_excludes_generated_ledger_only_at_root(tmp_path):
    nested = tmp_path / "nested"
    root = tmp_path / "root"
    for repository in (nested, root):
        repository.mkdir()
        _test_git(repository, "init", "-q")
        _test_git(repository, "config", "user.name", "Parity Test")
        _test_git(repository, "config", "user.email", "parity@example.invalid")
    nested_catalog = nested / CATALOG_RELPATH
    nested_catalog.parent.mkdir(parents=True)
    nested_catalog.write_text('{"nested":true}\n')
    _test_git(nested, "add", ".")
    _test_git(nested, "commit", "-q", "-m", "nested catalog")
    nested_revision = _test_git(nested, "rev-parse", "HEAD")
    root_catalog = root / CATALOG_RELPATH
    root_catalog.parent.mkdir(parents=True)
    root_catalog.write_text('{"root":true}\n')
    _test_git(root, "add", ".")
    _test_git(root, "update-index", "--add", "--cacheinfo", f"160000,{nested_revision},vendor")
    _test_git(root, "commit", "-q", "-m", "root catalog and gitlink")
    root_revision = _test_git(root, "rev-parse", "HEAD")
    nested_entries = _repository_entries(nested, nested_revision)
    assert _source_tree_digest(nested_entries, prefix="vendor/") != _source_tree_digest(
        [entry for entry in nested_entries if entry["path"] != CATALOG_RELPATH], prefix="vendor/",
    )
    root_entries = _repository_entries(root, root_revision)
    mirrors = {"vendor": str(nested)}
    assert _source_tree_digest(root_entries, mirrors) == _source_tree_digest(
        [entry for entry in root_entries if entry["path"] != CATALOG_RELPATH], mirrors,
    )


def test_package_legal_manifest_generates_notice_license_and_offer(tmp_path):
    license_path = tmp_path / "LICENSE"
    license_path.write_text("Closure-specific license\n")
    revision = "1" * 40
    source_mirror = {
        "path": str(tmp_path / "source.git"),
        "digest": DIGEST,
        "revision": revision,
        "tree_id": "2" * 40,
        "checkout_digest": DIGEST,
        "license_path": str(license_path),
        "license_member": "LICENSE",
        "license_evidence": "sha256:" + hashlib.sha256(license_path.read_bytes()).hexdigest(),
        "lfs_objects": {},
    }
    data = {
        "evaluation_commit": revision,
        "acceptance_run": {
            "source_repository": "https://example.invalid/source.git",
            "source_mirror": source_mirror,
            "source_gitlink_mirrors": {},
            "dependency_locks": {},
        },
    }
    record = {
        "backend": "amd",
        "artifacts": [{"path": "libprobe.so", "digest": DIGEST, "component_id": "probe"}],
        "asset_payloads": [],
        "package_metadata": package_metadata_entries(),
        "symlinks": [],
        "debian_dependencies": [],
        "outputs": [],
    }
    manifest = _canonical_package_legal_manifest(record, data, {})
    record["legal_manifest"] = manifest
    notice = _package_notice_text(manifest)
    assert "libprobe.so" in notice and "Closure-specific license" not in notice
    assert "Closure-specific license" in _package_license_text(manifest)
    assert notice != "arbitrary notice\n"
    closure = _package_closure_digest(record)
    for entry in record["package_metadata"]:
        entry.update(
            closure_digest=closure,
            legal_manifest_digest=_digest(manifest),
            source_uri=data["acceptance_run"]["source_repository"],
            source_commit=revision,
            source_tree_digest=DIGEST,
        )
        if entry["metadata_kind"] == "license":
            entry["text"] = _package_license_text(manifest)
        elif entry["metadata_kind"] == "notice":
            entry["text"] = _package_notice_text(manifest)
        else:
            entry["text"] = _source_offer_text(entry)
        entry["digest"] = "sha256:" + hashlib.sha256(entry["text"].encode()).hexdigest()
    _check_package_legal_manifest(record, data, {})
    wrong_notice = copy.deepcopy(record)
    wrong_notice["package_metadata"][1]["text"] = "arbitrary notice\n"
    with pytest.raises(ParityError, match="package generated notice mismatch"):
        _check_package_legal_manifest(wrong_notice, data, {})
    changed = copy.deepcopy(record)
    changed["legal_manifest"]["source_trees"][0]["license_evidence"] = "sha256:" + "f" * 64
    assert _package_closure_digest(changed) != closure
    metadata = {
        "source_uri": "https://example.invalid/source.git",
        "source_commit": revision,
        "source_tree_digest": DIGEST,
        "closure_digest": closure,
        "legal_manifest_digest": _digest(manifest),
    }
    assert f"legal_manifest_digest: {_digest(manifest)}" in _source_offer_text(metadata)


def test_wheel_filename_expanded_tags_exactly_match_wheel_metadata(tmp_path):
    linux = "cp311-cp311-linux_x86_64"
    windows = "cp312-cp312-win_amd64"
    other_linux = "cp312-cp312-linux_x86_64"
    other_windows = "cp311-cp311-win_amd64"

    def build(tags):
        dist_info = "py-1.0.dist-info"
        members = {
            "py/__init__.py": b"",
            f"{dist_info}/METADATA": b"Metadata-Version: 2.1\nName: py\nVersion: 1.0\n",
            f"{dist_info}/WHEEL": ("Wheel-Version: 1.0\nRoot-Is-Purelib: true\n" + "".join(f"Tag: {tag}\n" for tag in tags)).encode(),
        }
        record_name = f"{dist_info}/RECORD"
        rows = []
        for name, content in members.items():
            digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).rstrip(b"=").decode()
            rows.append(f"{name},sha256={digest},{len(content)}")
        rows.append(f"{record_name},,")
        members[record_name] = ("\n".join(rows) + "\n").encode()
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as wheel:
            for name, content in members.items():
                wheel.writestr(name, content)
        return buffer.getvalue()

    artifact_path = "py-1.0-cp311.cp312-cp311.cp312-linux_x86_64.win_amd64.whl"
    path = tmp_path / artifact_path
    path.write_bytes(build([linux, windows]))
    artifact = {
        "path": artifact_path, "digest": "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest(), "component_id": "probe",
        "file_type": "wheel", "origin": "third-party", "wheel_name": "py", "wheel_version": "1.0",
        "wheel_tags": [linux, windows], "requires_dist": [], "native_members": [],
    }
    manifest = {"backend": "amd", "root": str(tmp_path)}
    with pytest.raises(ParityError, match="wheel filename expanded tag set mismatch"):
        _check_binary_artifact(manifest, artifact)
    tags = [
        linux, windows, other_linux, other_windows,
        "cp311-cp312-linux_x86_64", "cp311-cp312-win_amd64",
        "cp312-cp311-linux_x86_64", "cp312-cp311-win_amd64",
    ]
    path.write_bytes(build(tags))
    artifact.update(digest="sha256:" + hashlib.sha256(path.read_bytes()).hexdigest(), wheel_tags=tags)
    _check_binary_artifact(manifest, artifact)


@pytest.mark.parametrize("native", [False, True])
def test_third_party_stock_pure_and_native_wheel_versions_are_preserved(tmp_path, native):
    name = "PyYAML"
    version = "6.0.2"
    tag = "cp312-cp312-linux_x86_64" if native else "py3-none-any"
    native_content = _third_party_elf_fixture() if native else None
    content = _wheel_fixture("amd", native=native, name=name, version=version, tag=tag, native_content=native_content)
    artifact_path = f"{name}-{version}-{tag}.whl"
    (tmp_path / artifact_path).write_bytes(content)
    native_members = []
    if native:
        inspection = inspect_elf_bytes(native_content, "lib/libext.so")
        native_members.append({
            "path": "lib/libext.so", "digest": "sha256:" + hashlib.sha256(native_content).hexdigest(),
            "elf_needed": inspection["needed"], "rpath": inspection["rpath"], "runpath": inspection["runpath"],
        })
    artifact = {
        "path": artifact_path, "digest": "sha256:" + hashlib.sha256(content).hexdigest(), "component_id": "probe",
        "file_type": "wheel", "origin": "third-party", "wheel_name": name, "wheel_version": version,
        "wheel_tags": [tag], "requires_dist": [], "native_members": native_members,
    }
    manifest = {"backend": "amd", "root": str(tmp_path)}
    _check_binary_artifact(manifest, artifact)
    with pytest.raises(ParityError, match="wheel backend local-version mismatch"):
        _check_binary_artifact(manifest, {**artifact, "origin": "deepstream"})


def test_third_party_native_member_grants_are_signed_and_digest_bound(tmp_path):
    revision = "3" * 40
    license_path = tmp_path / "LICENSE"
    license_path.write_text("Proprietary vendor license and permitted AMD terms\n")
    lock = {
        "repository": "https://example.invalid/vendor.git", "revision": revision, "tree_id": "4" * 40,
        "checkout_digest": DIGEST, "license_path": str(license_path), "license_member": "LICENSE",
        "license_evidence": "sha256:" + hashlib.sha256(license_path.read_bytes()).hexdigest(), "lfs_objects": {},
    }
    artifact_path = "vendor-1.0-cp312-cp312-linux_x86_64.whl"
    artifact_digest = "sha256:" + hashlib.sha256(b"wheel").hexdigest()
    member_digest = "sha256:" + hashlib.sha256(b"vendor-native").hexdigest()
    artifact = {"path": artifact_path, "digest": artifact_digest, "file_type": "wheel", "origin": "third-party", "native_members": [{"path": "libvendor.so", "digest": member_digest}]}
    callsite = "wheelhouse:amd:vendor"
    uri = f"https://example.invalid/{artifact_path}"
    evidence = {
        "backend": "amd", "artifact_path": artifact_path, "path": str(tmp_path / artifact_path), "digest": artifact_digest,
        "uri": uri, "license": "LicenseRef-NVIDIA-Proprietary", "reviewer": "test",
        "source_lock": "vendor-lock", "source_callsite": callsite,
    }
    packaged = {
        "path": artifact_path, "digest": artifact_digest, "component_id": "probe", "source_repository": lock["repository"],
        "source_revision": revision, "source_lock": "vendor-lock", "source_callsite": callsite,
    }
    record = {"backend": "amd", "install_manifest_id": "amd-manifest", "artifacts": [packaged], "asset_payloads": [], "package_metadata": []}
    data = {
        "evaluation_commit": COMMIT,
        "baseline_catalog": {"source_tree_digest": DIGEST, "trusted_grant_fingerprints": {}},
        "components": [], "container_records": [], "package_records": [record],
        "install_manifests": [{"id": "amd-manifest", "backend": "amd", "artifacts": [artifact]}],
        "acceptance_run": {
            "id": "acceptance", "driver_execution": {"execution_id": "driver"},
            "source_repository": "https://example.invalid/root.git", "source_gitlink_mirrors": {},
            "dependency_locks": {"vendor-lock": lock}, "resolved_urls": {callsite: uri}, "wheelhouse": {"vendor": evidence},
        },
    }
    with pytest.raises(ParityError, match="third-party artifact lacks license_evidence permission evidence"):
        _canonical_package_legal_manifest(record, data, {})
    _refresh_asset_documents(data)
    grant_digest = evidence["amd_use_grant"]
    _refresh_asset_documents(data)
    assert evidence["amd_use_grant"] == grant_digest
    manifest = _canonical_package_legal_manifest(record, data, {})
    assert manifest["artifacts"][0]["license"] == "LicenseRef-NVIDIA-Proprietary"
    artifact["native_members"][0]["digest"] = DIGEST
    with pytest.raises(ParityError, match="third-party native-member grant scope mismatch"):
        _canonical_package_legal_manifest(record, data, {})


def test_standalone_third_party_elf_uses_independent_provenance(tmp_path, monkeypatch):
    content = _third_party_elf_fixture()
    artifact_path = "libext.so"
    (tmp_path / artifact_path).write_bytes(content)
    digest = "sha256:" + hashlib.sha256(content).hexdigest()
    manifest = {"backend": "amd", "root": str(tmp_path)}
    inspection = inspect_elf_bytes(content, artifact_path)
    artifact = {"path": artifact_path, "digest": digest, "component_id": "probe", "file_type": "elf", "origin": "third-party", "elf_needed": inspection["needed"], "rpath": inspection["rpath"], "runpath": inspection["runpath"]}
    _check_manifest_artifact_identity(manifest, artifact)
    _check_binary_artifact(manifest, artifact)
    with pytest.raises(ParityError, match="artifact backend note mismatch"):
        _check_manifest_artifact_identity(manifest, {**artifact, "origin": "deepstream"})
    license_path = tmp_path / "LICENSE"
    license_path.write_text("Third-party license\n")
    revision = "3" * 40
    lock = {
        "repository": "https://example.invalid/third-party.git", "revision": revision,
        "tree_id": "4" * 40, "checkout_digest": DIGEST,
        "license_path": str(license_path), "license_member": "LICENSE",
        "license_evidence": "sha256:" + hashlib.sha256(license_path.read_bytes()).hexdigest(), "lfs_objects": {},
    }
    data = {
        "evaluation_commit": COMMIT,
        "acceptance_run": {
            "source_repository": "https://example.invalid/root.git", "source_gitlink_mirrors": {},
            "dependency_locks": {"third-party-lock": lock}, "resolved_urls": {}, "wheelhouse": {},
        },
        "install_manifests": [{"id": "amd-manifest", "artifacts": [artifact]}],
    }
    record = {
        "backend": "amd", "install_manifest_id": "amd-manifest",
        "artifacts": [{**artifact, "source_repository": lock["repository"], "source_revision": revision, "source_lock": "third-party-lock"}],
        "asset_payloads": [], "package_metadata": [],
    }
    with pytest.raises(ParityError, match="third-party artifact lacks uri permission evidence"):
        _canonical_package_legal_manifest(record, data, {})
    record["artifacts"][0].update({
        "uri": "https://example.invalid/libext.so", "license": "LicenseRef-NVIDIA-Proprietary",
        "license_evidence": DIGEST, "amd_use_grant": DIGEST, "redistribution_grant": DIGEST, "reviewer": "test",
    })

    def permission_document(_data, _digest, _expected, document_type):
        if document_type == "license":
            return {"license_text": "Third-party license\n"}
        return {"amd_use": True, "redistribution": True, "member_digests": {}, "reviewers": ["test"], "redistribution_terms": "Permitted", "conditions": ["Notice"]}

    monkeypatch.setattr("scripts.validate_rocm_parity._permission_document", permission_document)
    legal = _canonical_package_legal_manifest(record, data, {})
    assert legal["artifacts"][0]["source_repository"] == lock["repository"]
    record["artifacts"][0].pop("source_lock")
    with pytest.raises(ParityError, match="third-party artifact lacks a source lock"):
        _canonical_package_legal_manifest(record, data, {})


def test_bare_nested_mirror_uses_sealed_lfs_payloads(tmp_path):
    nested = tmp_path / "nested"
    root = tmp_path / "root"
    for repository in (nested, root):
        repository.mkdir()
        _test_git(repository, "init", "-q")
        _test_git(repository, "config", "user.name", "Parity Test")
        _test_git(repository, "config", "user.email", "parity@example.invalid")
    payload = b"sealed nested LFS payload\n"
    oid = hashlib.sha256(payload).hexdigest()
    pointer = f"version https://git-lfs.github.com/spec/v1\noid sha256:{oid}\nsize {len(payload)}\n"
    (nested / "media.bin").write_text(pointer)
    _test_git(nested, "add", "media.bin")
    _test_git(nested, "commit", "-q", "-m", "nested LFS")
    nested_revision = _test_git(nested, "rev-parse", "HEAD")
    bare = tmp_path / "nested.git"
    _test_git(nested, "clone", "--bare", "-q", str(nested), str(bare))
    _test_git(root, "update-index", "--add", "--cacheinfo", f"160000,{nested_revision},vendor")
    _test_git(root, "commit", "-q", "-m", "root gitlink")
    root_revision = _test_git(root, "rev-parse", "HEAD")
    sealed_path = tmp_path / "sealed.bin"
    sealed_path.write_bytes(payload)
    mirror = {
        "path": str(bare), "revision": nested_revision,
        "lfs_objects": {oid: {"path": str(sealed_path), "digest": f"sha256:{oid}", "size": len(payload)}},
    }
    arguments = {
        "repository": root, "commit": root_revision, "gitlink_roots": {"vendor": str(bare)},
        "owner_rules": [{"prefix": "", "component_id": "probe", "behavior_id": "probe/artifact"}],
        "frontend": {"path": shutil.which("clang") or "/usr/bin/clang", "arguments": []},
        "dependency_locks": {}, "resolved_urls": {}, "runtime_inventory": {}, "offline_assets": {},
        "source_gitlink_mirrors": {"vendor": mirror},
    }
    records = _source_inventory(**arguments)
    target = next(record for record in records if record["id"] == "target/vendor/media.bin")
    assert target["digest"] == f"sha256:{oid}"
    mirror["lfs_objects"] = {}
    with pytest.raises(ParityError, match="missing LFS object for vendor/media.bin"):
        _source_inventory(**arguments)
    mirror["lfs_objects"] = {oid: {"path": str(sealed_path), "digest": f"sha256:{oid}", "size": len(payload)}}
    sealed_path.write_bytes(b"x" * len(payload))
    with pytest.raises(ParityError, match="LFS object digest mismatch for vendor/media.bin"):
        _source_inventory(**arguments)


def test_third_party_wheel_requires_independent_provenance(tmp_path, monkeypatch):
    license_path = tmp_path / "THIRD_PARTY_LICENSE"
    license_path.write_text("Independent third-party license\n")
    revision = "3" * 40
    lock = {
        "repository": "https://example.invalid/third-party.git",
        "revision": revision,
        "tree_id": "4" * 40,
        "checkout_digest": DIGEST,
        "license_path": str(license_path),
        "license_member": "THIRD_PARTY_LICENSE",
        "license_evidence": "sha256:" + hashlib.sha256(license_path.read_bytes()).hexdigest(),
        "lfs_objects": {},
    }
    wheel_path = "third-1.0-py3-none-any.whl"
    callsite = "wheelhouse:amd:third"
    uri = f"https://example.invalid/{wheel_path}"
    data = {
        "evaluation_commit": COMMIT,
        "acceptance_run": {
            "source_repository": "https://example.invalid/root.git",
            "source_gitlink_mirrors": {},
            "dependency_locks": {"third-party-lock": lock},
            "resolved_urls": {callsite: uri},
            "wheelhouse": {"third": {"backend": "amd", "artifact_path": wheel_path, "source_lock": "third-party-lock", "source_callsite": callsite, "uri": uri, "license": "LicenseRef-NVIDIA-Proprietary", "reviewer": "test"}},
        },
        "install_manifests": [{"id": "amd-manifest", "artifacts": [{"path": wheel_path, "file_type": "wheel", "origin": "third-party"}]}],
    }
    record = {
        "backend": "amd", "install_manifest_id": "amd-manifest",
        "artifacts": [{"path": wheel_path, "digest": DIGEST, "component_id": "probe", "source_lock": "third-party-lock"}],
        "asset_payloads": [], "package_metadata": [],
    }
    with pytest.raises(ParityError, match="third-party artifact lacks explicit source provenance"):
        _canonical_package_legal_manifest(record, data, {})
    packaged = record["artifacts"][0]
    packaged.update(source_repository=lock["repository"], source_revision=revision, source_lock="third-party-lock", source_callsite=callsite)
    with pytest.raises(ParityError, match="third-party artifact lacks license_evidence permission evidence"):
        _canonical_package_legal_manifest(record, data, {})
    evidence = data["acceptance_run"]["wheelhouse"]["third"]
    evidence.update(license_evidence=DIGEST, amd_use_grant=DIGEST, redistribution_grant=DIGEST)

    def permission_document(_data, _digest, _expected, document_type):
        if document_type == "license":
            return {"license_text": "Third-party license\n"}
        return {"amd_use": True, "redistribution": True, "member_digests": {}, "reviewers": ["test"], "redistribution_terms": "Permitted", "conditions": ["Notice"]}

    monkeypatch.setattr("scripts.validate_rocm_parity._permission_document", permission_document)
    manifest = _canonical_package_legal_manifest(record, data, {})
    assert manifest["artifacts"][0]["source_repository"] == lock["repository"]
    data["acceptance_run"]["resolved_urls"][callsite] = "https://example.invalid/substituted.whl"
    with pytest.raises(ParityError, match="not independently resolved"):
        _canonical_package_legal_manifest(record, data, {})
    data["acceptance_run"]["resolved_urls"][callsite] = uri
    data["install_manifests"][0]["artifacts"][0]["native_members"] = [{"path": "libvendor.so", "digest": DIGEST}]
    with pytest.raises(ParityError, match="third-party native-member grant scope mismatch"):
        _canonical_package_legal_manifest(record, data, {})


def test_packaged_asset_license_and_redistribution_text_are_emitted():
    data = ledger()
    asset = {
        "id": "private-asset", "uri": "https://example.invalid/private-asset", "revision": "v1.0",
        "digest": DIGEST, "license": "LicenseRef-Private", "license_evidence": DIGEST,
        "amd_use": {"allowed": True, "grant_evidence": DIGEST, "reviewer": "test"},
        "redistribution": {"allowed": True, "grant_evidence": DIGEST, "reviewer": "test"},
    }
    data["components"][0]["assets"].append(asset)
    mark_passing(data)
    license_path = Path(data["asset_documents"][asset["license_evidence"]])
    document = json.loads(license_path.read_text())
    document["license_text"] = "Private project license: AMD use and redistribution require this exact notice.\n"
    license_path.write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
    digest = "sha256:" + hashlib.sha256(license_path.read_bytes()).hexdigest()
    asset["license_evidence"] = digest
    data["asset_documents"][digest] = str(license_path)
    package = data["package_records"][0]
    package["asset_ids"] = [asset["id"]]
    package["asset_payloads"] = [{"asset_id": asset["id"], "path": "assets/private.bin", "digest": DIGEST}]
    assets = {asset["id"]: asset}
    manifest = _canonical_package_legal_manifest(package, data, assets)
    packaged = manifest["assets"][0]
    assert packaged["license_text"] == document["license_text"]
    assert document["license_text"] in _package_license_text(manifest)
    notice = _package_notice_text(manifest)
    assert packaged["redistribution_terms"] in notice
    assert all(condition in notice for condition in packaged["conditions"])
    document["license_text"] = "tampered\n"
    license_path.write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
    with pytest.raises(ParityError, match="unresolved license document"):
        _canonical_package_legal_manifest(package, data, assets)


def _archive_runtime_fixture(root, extra_members=(), include_payload=True):
    layout = root / "layout"
    manifest_digest, config_digest, _, _ = _nested_zstd_oci_layout(layout, extra_members, include_payload)
    inspection = inspect_oci_layout(layout, expected_manifest_digest=manifest_digest)
    document = {
        "record_type": "oci_load_inspection",
        "execution_id": "run",
        "acceptance_run_id": "acceptance",
        "inspection": inspection,
    }
    document["record_digest"] = _digest(document)
    document_path = root / "inspection.json"
    document_path.write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
    archive_path = root / "image.tar"
    with tarfile.open(archive_path, "w") as archive:
        for path in sorted(layout.iterdir(), key=lambda item: item.name):
            archive.add(path, arcname=path.name)
    archive = {
        "oci_layout_path": str(layout),
        "oci_inspection_path": str(document_path),
        "oci_inspection_digest": "sha256:" + hashlib.sha256(document_path.read_bytes()).hexdigest(),
        "image_manifest_digest": manifest_digest,
        "image_config_digest": config_digest,
        "layer_digests": inspection["layer_digests"],
        "diff_ids": inspection["diff_ids"],
        "inspection": inspection,
        "archive_format": "oci",
        "docker_archive": None,
    }
    runtime = {
        "execution": {"execution_id": "run", "acceptance_run_id": "acceptance"},
        "image_archive": {"path": str(archive_path), "digest": "sha256:" + hashlib.sha256(archive_path.read_bytes()).hexdigest()},
        "archive_inspection": archive,
        "image_manifest_digest": manifest_digest,
        "image_config_digest": config_digest,
        "layer_digests": inspection["layer_digests"],
        "diff_ids": inspection["diff_ids"],
        "image_reference": "example/nested:latest",
    }
    return runtime


def test_oci_archive_validator_accepts_empty_rootfs_without_etc(tmp_path):
    runtime = _archive_runtime_fixture(tmp_path, include_payload=False)
    _check_oci_archive_evidence(runtime)
    inspection = runtime["archive_inspection"]["inspection"]
    assert not inspection.get("loader_cache_present") and not inspection.get("ld_preload")


def _hybrid_archive_runtime_fixture(root):
    runtime = _archive_runtime_fixture(root)
    conversion = _docker_archive_from_oci(
        Path(runtime["image_archive"]["path"]),
        runtime["image_reference"],
        evidence_root=root / "conversion",
        execution_id="hybrid-fixture",
        acceptance_run_id="acceptance",
        expected_manifest_digest=runtime["image_manifest_digest"],
        expected_config_digest=runtime["image_config_digest"],
    )
    with tarfile.open(conversion["docker_archive_path"]) as docker_archive:
        entry = json.load(docker_archive.extractfile("manifest.json"))[0]
    entry["Config"] = f"blobs/sha256/{runtime['image_config_digest'].removeprefix('sha256:')}"
    layer_names = []
    hybrid_layout = root / "hybrid-layout"
    shutil.copytree(runtime["archive_inspection"]["oci_layout_path"], hybrid_layout)
    for layer in conversion["layers"]:
        digest = layer["diff_id"].removeprefix("sha256:")
        name = f"blobs/sha256/{digest}"
        (hybrid_layout / name).write_bytes(Path(layer["docker_layer_path"]).read_bytes())
        layer_names.append(name)
    entry["Layers"] = layer_names
    manifest_bytes = json.dumps([entry], sort_keys=True, separators=(",", ":")).encode()
    hybrid_path = root / "hybrid.tar"
    with tarfile.open(hybrid_path, "w") as archive:
        for path in sorted(hybrid_layout.rglob("*")):
            if path.is_file():
                archive.add(path, arcname=path.relative_to(hybrid_layout).as_posix(), recursive=False)
        info = tarfile.TarInfo("manifest.json")
        info.size = len(manifest_bytes)
        archive.addfile(info, io.BytesIO(manifest_bytes))
    runtime["image_archive"] = {"path": str(hybrid_path), "digest": "sha256:" + hashlib.sha256(hybrid_path.read_bytes()).hexdigest()}
    docker = _prepare_oci_archive_layout(hybrid_path, runtime["image_reference"], root / "normalized")
    runtime["archive_inspection"]["archive_format"] = "hybrid"
    runtime["archive_inspection"]["docker_archive"] = {
        key: value for key, value in docker.items() if key not in {"config_bytes", "layer_members"}
    }
    return runtime


def test_oci_archive_revalidates_pure_and_hybrid_normalized_layouts(tmp_path):
    for name, factory in (("pure", _archive_runtime_fixture), ("hybrid", _hybrid_archive_runtime_fixture)):
        root = tmp_path / name
        root.mkdir()
        runtime = factory(root)
        _check_oci_archive_evidence(runtime)
        _check_oci_archive_evidence(runtime)
        substituted = _archive_runtime_fixture(root / "substituted", ({"path": "substituted.txt", "content": b"substituted"},))
        replacement = copy.deepcopy(runtime)
        replacement["image_archive"] = copy.deepcopy(substituted["image_archive"])
        with pytest.raises(ParityError, match="normalized OCI|physical OCI|recorded inspection|manifest"):
            _check_oci_archive_evidence(replacement)


def test_oci_archive_recomputes_detached_inspection_and_native_closure(tmp_path):
    runtime = _archive_runtime_fixture(tmp_path)
    _check_oci_archive_evidence(runtime)
    substituted = copy.deepcopy(runtime)
    substituted["archive_inspection"]["inspection"] = {**runtime["archive_inspection"]["inspection"], "image_id": "other"}
    with pytest.raises(ParityError, match="embedded/detached inspection mismatch"):
        _check_oci_archive_evidence(substituted)
    preload_root = tmp_path / "preload"
    preload_root.mkdir()
    preload = _archive_runtime_fixture(preload_root, (
        {"path": "etc/ld.so.preload", "type": "symlink", "target": "../loader/preload-2"},
        {"path": "loader/preload-2", "type": "symlink", "target": "preload-1"},
        {"path": "loader/preload-1", "content": b"libcuda.so\n"},
    ))
    with pytest.raises(ParityError, match="OCI loader preload file"):
        _check_oci_archive_evidence(preload)


def test_successful_native_load_and_image_inspection_are_bound(tmp_path):
    config_digest = "sha256:" + "1" * 64
    image_inspection = {
        "Id": config_digest,
        "RootFS": {"Layers": []},
        "RepoDigests": [],
        "Config": {"Entrypoint": None, "Cmd": ["/bin/true"], "Env": ["PATH=/usr/bin:/bin"], "WorkingDir": "", "User": ""},
    }
    docker = tmp_path / "docker"
    docker.write_text(
        "#!/usr/bin/python3\n"
        "import json,sys\n"
        "arguments=sys.argv[1:]\n"
        "if arguments and arguments[0]=='load': raise SystemExit(0)\n"
        "if arguments[:2]==['image','inspect']:\n"
        f" print(json.dumps([{image_inspection!r}],sort_keys=True,separators=(',',':')))\n"
        " raise SystemExit(0)\n"
        "raise SystemExit(2)\n"
    )
    docker.chmod(0o755)
    archive_path = tmp_path / "native.tar"
    archive_path.write_bytes(b"native archive")
    common = {
        "cwd": tmp_path,
        "evidence_root": tmp_path,
        "acceptance_run_id": "acceptance",
        "parent_execution_id": "driver",
        "environment": {"PATH": "/usr/bin:/bin"},
    }
    load = execute([str(docker), "load", "--input", str(archive_path)], execution_id="native-load", **common)
    inspect_record = execute([str(docker), "image", "inspect", "example/native:latest"], execution_id="native-inspect", **common)
    runtime = {
        "runtime_identity": {"docker_cli_path": str(docker), "docker_cli_digest": "sha256:" + hashlib.sha256(docker.read_bytes()).hexdigest()},
        "native_oci_load_execution": None,
        "docker_load_conversion": None,
        "image_load_execution": load,
        "image_inspect_execution": inspect_record,
        "image_archive": {"path": str(archive_path), "digest": "sha256:" + hashlib.sha256(archive_path.read_bytes()).hexdigest()},
        "archive_inspection": {"inspection": {"config": {"config": image_inspection["Config"]}}},
        "execution": {"parent_execution_id": "driver"},
        "image_reference": "example/native:latest",
        "resolved_image_id": config_digest,
        "image_config_digest": config_digest,
        "image_manifest_digest": "sha256:" + "2" * 64,
        "diff_ids": [],
        "image_repository_digests": [],
        "image_inspection": image_inspection,
    }
    _check_native_oci_load_evidence(runtime, "acceptance", {str(docker)})
    substituted = copy.deepcopy(runtime)
    substituted["image_inspection"] = {**image_inspection, "Id": "sha256:" + "3" * 64}
    with pytest.raises(ParityError, match="image inspect stdout/content mismatch"):
        _check_native_oci_load_evidence(substituted, "acceptance", {str(docker)})
    wrong_load = copy.deepcopy(runtime)
    wrong_load["image_load_execution"] = execute(["/bin/sh", "-c", "true"], execution_id="substituted-load", **common)
    with pytest.raises(ParityError, match="native Docker image load command mismatch"):
        _check_native_oci_load_evidence(wrong_load, "acceptance", {str(docker), "/bin/sh"})


def test_post_hoc_command_observation_is_rejected():
    command = {"terminal": {"ended_monotonic_ns": 20}}
    observer = {"invocation": {"started_monotonic_ns": 20}}
    _check_completed_before([command], observer, "RDMA command")
    with pytest.raises(ParityError, match="completion ordering mismatch"):
        _check_completed_before([command], {"invocation": {"started_monotonic_ns": 19}}, "RDMA command")


def _oci_activity_fixture(root):
    context = root / "oci-activity-context"
    context.mkdir()
    source = context / "workload.c"
    source.write_text("#include <time.h>\nint main(void) { struct timespec delay = {20, 0}; return nanosleep(&delay, 0); }\n")
    subprocess.run(["/usr/bin/cc", "-static", "-O2", str(source), "-o", str(context / "workload")], check=True, capture_output=True)
    (context / "workload").chmod(0o755)
    (context / "Dockerfile").write_text("FROM scratch\nCOPY workload /bin/workload\n")
    image_reference = f"parity-oci-activity:{hashlib.sha256(str(root).encode()).hexdigest()[:16]}"
    build = build_image_classic(
        context_path=context,
        definition_path=context / "Dockerfile",
        output_archive=root / "oci-activity.tar",
        output_layout=root / "oci-activity-layout",
        evidence_root=root,
        execution_id="oci-activity-image",
        acceptance_run_id="acceptance",
        parent_execution_id="driver",
        environment={"PATH": "/usr/bin:/bin"},
        image_reference=image_reference,
        image_id="oci-activity",
        source_commit=COMMIT,
        source_tree_digest=DIGEST,
    )
    result_digest = _digest({"test": DIGEST})
    device = {
        "uuid": "GPU-01234567-89ab-cdef-0123-456789abcdef",
        "pci_bdf": "0000:01:00.0",
        "ordinal": 0,
        "architecture": "sm_86",
        "marketing_name": "NVIDIA Fixture GPU",
    }
    output = root / "oci-activity.json"
    runner = root / "cupti-oci-runner"
    runner.write_text(
        "#!/usr/bin/python3\n"
        "import json,socket,sys,time\n"
        "from pathlib import Path\n"
        "arguments=sys.argv[1:]\n"
        "pid=int(arguments[arguments.index('--pid')+1])\n"
        "output=arguments[arguments.index('--output-file')+1]\n"
        "started=time.monotonic_ns()\n"
        "time.sleep(0.05)\n"
        "ended=time.monotonic_ns()\n"
        f"device={device!r}\n"
        "document={'format':'cupti-activity-json-v1','metadata':{'hostname':socket.gethostname(),'machine_id':Path('/etc/machine-id').read_text().strip(),'pid':pid,'init_time':started,'fini_time':ended},'devices':[device],'records':[{'kind':'kernel','operation':'oci_fixture_kernel','process_id':pid,'thread_id':pid+1,'correlation_id':1,'start_timestamp':started,'end_timestamp':ended,'device_uuid':device['uuid']}]}\n"
        "Path(output).write_text(json.dumps(document,sort_keys=True,separators=(',',':')))\n"
    )
    runner.chmod(0o755)
    execution_id = "oci-workload"
    observation_id = "oci-workload-observation"
    terminal_path = root / (hashlib.sha256(execution_id.encode()).hexdigest()[:24] + ".terminal.json")
    observation_output = root / (hashlib.sha256(observation_id.encode()).hexdigest()[:24] + ".stdout")
    ready_path = Path(str(observation_output) + ".ready")
    observations = {}

    def on_inspect(info):
        code = _oci_workload_process_observation_code(
            execution_id, info["inspection_path"], info["inspection_digest"], result_digest, str(terminal_path), str(ready_path),
        )

        def monitor():
            observations["process"] = execute(
                ["/usr/bin/python3", "-I", "-S", "-B", "-c", code],
                cwd=root, evidence_root=root, execution_id=observation_id,
                acceptance_run_id="acceptance", parent_execution_id=execution_id,
                environment=_runtime_probe_environment(), source_commit=COMMIT, source_tree_digest=DIGEST,
            )

        thread = threading.Thread(target=monitor)
        thread.start()
        observations["thread"] = thread
        for _ in range(6000):
            if ready_path.exists():
                break
            if not thread.is_alive():
                thread.join()
                record = observations["process"]
                terminal = json.loads(Path(record["terminal_path"]).read_text())
                pytest.fail(f"OCI observation failed before readiness: {Path(terminal['stderr_path']).read_text(errors='replace')}")
            time.sleep(0.005)
        else:
            pytest.fail("OCI observation did not become ready")
        observations["profiler"] = execute(
            [str(runner), "--trace=cuda", "--output-file", str(output), "--pid", str(info["process_id"])],
            cwd=root, evidence_root=root, execution_id="oci-workload-profiler",
            acceptance_run_id="acceptance", parent_execution_id=execution_id,
            environment=_runtime_probe_environment(), source_commit=COMMIT, source_tree_digest=DIGEST,
        )

    runtime = run_container(
        image=image_reference,
        evidence_root=root,
        execution_id=execution_id,
        acceptance_run_id="acceptance",
        parent_execution_id="driver",
        command=["/bin/workload"],
        working_dir="/",
        user=f"{os.getuid()}:{os.getgid()}",
        image_manifest_digest=build["image_manifest_digest"],
        image_config_digest=build["image_config_digest"],
        image_archive=Path(build["oci_archive_path"]),
        environment={"PATH": "/usr/bin:/bin"},
        source_commit=COMMIT,
        source_tree_digest=DIGEST,
        inspect_timeout_seconds=60.0,
        on_inspect=on_inspect,
        require_success=True,
    )
    observations["thread"].join()
    observation_record = observations["process"]
    assert observation_record["exit_code"] == 0
    observation_terminal = json.loads(Path(observation_record["terminal_path"]).read_text())
    process = json.loads(Path(observation_terminal["stdout_path"]).read_text())
    document = json.loads(output.read_text())
    host = document["metadata"]["hostname"]
    host_id = document["metadata"]["machine_id"]
    metadata, records = _parse_cupti_activity(document, device, host, host_id)
    profiler_record = observations["profiler"]
    activity = {
        "path": str(output),
        "digest": "sha256:" + hashlib.sha256(output.read_bytes()).hexdigest(),
        "profiler": {
            "name": "cupti-oci-json-runner", "version": "1", "format": "cupti-activity-json-v1",
            "path": str(runner), "digest": "sha256:" + hashlib.sha256(runner.read_bytes()).hexdigest(),
        },
        "profiler_execution": profiler_record,
        "execution_id": execution_id,
        "process_id": process["process_id"],
        "device": device,
        "result_digest": result_digest,
        "workload_argv": ["/bin/workload"],
        "workload_process": process,
        "workload_process_observation": _host_observation_reference(Path(observation_terminal["stdout_path"])),
        "workload_process_observation_execution": observation_record,
        "records": records,
    }
    run = {
        "run_id": "oci-activity-run",
        "backend": "nvidia",
        "command": runtime["container_command"],
        "platform_id": "oci-activity-platform",
        "acceptance_run_id": "acceptance",
        "execution": runtime["execution"],
        "oci_runtime": runtime,
        "result_digests": {"test": DIGEST},
        "workload_gpu_activity": activity,
    }
    platform = {"id": "oci-activity-platform", "backend": "nvidia", "device": device, "host": host, "host_id": host_id}
    data = {"evaluation_platforms": [platform], "components": [{"node_type": "leaf", "children": [], "validation_runs": [run]}]}
    execution_evidence = validate_execution_record(runtime["execution"], acceptance_run_id="acceptance", parent_execution_id="driver")
    profiler_evidence = validate_execution_record(profiler_record, acceptance_run_id="acceptance", parent_execution_id=execution_id)
    return data, execution_evidence, profiler_evidence, metadata, platform


def _replace_oci_observation(activity, path, mutate):
    process = copy.deepcopy(activity["workload_process"])
    mutate(process)
    path.write_bytes(json.dumps(process, sort_keys=True, separators=(",", ":")).encode())
    activity["workload_process"] = process
    activity["workload_process_observation"] = _host_observation_reference(path)


def test_oci_workload_profiler_authenticates_real_container_observation(tmp_path):
    data, _, _, _, _ = _oci_activity_fixture(tmp_path)
    _check_workload_gpu_activity(data)
    activity = data["components"][0]["validation_runs"][0]["workload_gpu_activity"]
    process = activity["workload_process"]
    assert process["observation_kind"] == "oci-container"
    assert process["container_id"] == data["components"][0]["validation_runs"][0]["oci_runtime"]["container_id"]
    assert process["process_start_ticks"] > 0
    assert Path(activity["workload_process_observation"]["path"] + ".ready").read_bytes() == b"ready\n"


def test_oci_workload_observation_rejects_missing_posthoc_stale_and_invalid_evidence(tmp_path):
    data, execution, profiler, metadata, platform = _oci_activity_fixture(tmp_path)
    run = data["components"][0]["validation_runs"][0]

    def check(candidate):
        _check_workload_process(candidate, candidate["workload_gpu_activity"], execution, profiler, metadata, platform)

    missing = copy.deepcopy(run)
    missing["workload_gpu_activity"].pop("workload_process_observation_execution")
    with pytest.raises(ParityError, match="missing workload process observation execution"):
        check(missing)

    posthoc = copy.deepcopy(run)
    _replace_oci_observation(posthoc["workload_gpu_activity"], tmp_path / "posthoc.json", lambda _process: None)
    with pytest.raises(ParityError, match="OCI workload observation argv mismatch"):
        check(posthoc)

    stale = copy.deepcopy(run)
    _replace_oci_observation(stale["workload_gpu_activity"], tmp_path / "stale.json", lambda process: process.__setitem__("process_start_ticks", process["process_start_ticks"] + 1))
    with pytest.raises(ParityError, match="OCI workload stale process identity"):
        check(stale)

    ancestry = copy.deepcopy(run)
    _replace_oci_observation(ancestry["workload_gpu_activity"], tmp_path / "ancestry.json", lambda process: process.__setitem__("ancestor_process_ids", []))
    with pytest.raises(ParityError, match="OCI workload process ancestry mismatch"):
        check(ancestry)

    lifetime = copy.deepcopy(run)
    _replace_oci_observation(lifetime["workload_gpu_activity"], tmp_path / "lifetime.json", lambda process: process.__setitem__("started_monotonic_ns", metadata["init_time"] + 1))
    with pytest.raises(ParityError, match="workload process interval mismatch"):
        check(lifetime)

    result = copy.deepcopy(run)
    result["workload_gpu_activity"]["result_digest"] = DIGEST
    with pytest.raises(ParityError, match="workload GPU result binding mismatch"):
        check(result)

    observation_record = run["workload_gpu_activity"]["workload_process_observation_execution"]
    for field, value, message in (
        ("source_commit", "2" * 40, "OCI workload observation source identity mismatch"),
        ("environment", {}, "OCI workload observation environment mismatch"),
    ):
        originals = {}
        for kind in ("invocation", "terminal"):
            path = Path(observation_record[f"{kind}_path"])
            originals[kind] = (path.read_bytes(), observation_record[f"{kind}_digest"])
            document = json.loads(path.read_text())
            document[field] = value
            if field == "environment":
                document["environment_digest"] = canonical_digest(value)
            document["record_digest"] = _digest({key: item for key, item in document.items() if key != "record_digest"})
            path.write_bytes(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
            observation_record[f"{kind}_digest"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
        try:
            with pytest.raises(ParityError, match=message):
                check(run)
        finally:
            for kind, (content, digest) in originals.items():
                path = Path(observation_record[f"{kind}_path"])
                path.write_bytes(content)
                observation_record[f"{kind}_digest"] = digest

    observation_path = Path(run["workload_gpu_activity"]["workload_process_observation"]["path"])
    timestamps = observation_path.stat().st_atime_ns, observation_path.stat().st_mtime_ns
    observation_invocation = json.loads(Path(observation_record["invocation_path"]).read_text())
    os.utime(observation_path, ns=(timestamps[0], observation_invocation["started_wall_ns"] - 1))
    with pytest.raises(ParityError, match="OCI workload observation output freshness mismatch"):
        check(run)
    os.utime(observation_path, ns=timestamps)


def test_snapshot_https_client_executes_paginated_requests(tmp_path, monkeypatch):
    revision = "1" * 40
    first = _snapshot_api_url(f"https://huggingface.co/org/model/tree/{revision}", "model")
    second = first + "&cursor=next"

    class Headers:
        def __init__(self, link):
            self.link = link

        def get(self, _name, default=None):
            return self.link if _name == "Link" else default

        def get_content_type(self):
            return "application/json"

    class Response:
        status = 200

        def __init__(self, url, body, link=""):
            self.url = url
            self.body = body
            self.headers = Headers(link)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def geturl(self):
            return self.url

        def read(self, _limit):
            return self.body

    responses = [
        Response(first, b'[{"path":"one","type":"file"}]', f'<{second}>; rel="next"'),
        Response(second, b'[{"path":"two","type":"file"}]'),
    ]
    requested = []

    def open_url(request, timeout):
        assert timeout == 60
        requested.append(request.full_url)
        return responses[len(requested) - 1]

    monkeypatch.setattr("urllib.request.urlopen", open_url)
    request = {
        "url": first,
        "repo_type": "model",
        "repository": "https://huggingface.co/org/model",
        "revision": revision,
        "response_directory": str(tmp_path),
        "manifest_path": str(tmp_path / "manifest.json"),
    }
    exec(compile(_snapshot_tree_source_code(request), "<snapshot-test-client>", "exec"), {})
    assert requested == [first, second]
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert len(manifest["pages"]) == 2
    assert manifest["pages"][-1]["link_header"] == ""
    assert json.loads((tmp_path / "page-000000.json").read_text())[0]["path"] == "one"
    assert json.loads((tmp_path / "page-000001.json").read_text())[0]["path"] == "two"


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
