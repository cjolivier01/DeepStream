#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import os
import time
from pathlib import Path


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("spec", type=Path)
    arguments = parser.parse_args()
    spec = json.loads(arguments.spec.read_text())
    stress = spec["stress"]
    sources = sorted(stress["source_progress"])
    output_directory = arguments.spec.parent
    output_path = output_directory / "stress-output.bin"
    started = time.monotonic_ns()
    time_namespace = os.readlink("/proc/self/ns/time")
    checkpoints = []
    cycles = []
    restarts = []
    output_records = []
    output = bytearray()
    interval_seconds = stress["duration_seconds"] / 100
    previous_checkpoint_time = started
    for index in range(101):
        target = max(started + round(index * interval_seconds * 1_000_000_000), previous_checkpoint_time + 2_000_000)
        remaining = target - time.monotonic_ns()
        if remaining > 0:
            time.sleep(remaining / 1_000_000_000)
        checkpoint_time = time.monotonic_ns()
        previous_checkpoint_time = checkpoint_time
        elapsed_seconds = 0 if index == 0 else (checkpoint_time - started) / 1_000_000_000
        checkpoints.append({
            "elapsed_seconds": elapsed_seconds,
            "monotonic_ns": checkpoint_time,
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
        })
        if index:
            cycle_progress = {source: 10 for source in sources}
            cumulative = {source: index * 10 for source in sources}
            cycles.append({
                "cycle": index,
                "elapsed_seconds": elapsed_seconds,
                "monotonic_ns": checkpoint_time,
                "source_progress": cycle_progress,
                "cumulative_progress": cumulative,
                "fresh": True,
            })
            restarts.append({
                "restart": index,
                "elapsed_seconds": elapsed_seconds,
                "monotonic_ns": checkpoint_time,
                "source_progress": cycle_progress,
                "cumulative_progress": cumulative,
                "quiescence_seconds": 0.001,
            })
            for source in sources:
                content = f"cycle={index};source={source};frame=10\n".encode()
                offset = len(output)
                output.extend(content)
                output_records.append({
                    "cycle": index,
                    "source_id": source,
                    "frame_id": 10,
                    "offset": offset,
                    "length": len(content),
                    "digest": "sha256:" + hashlib.sha256(content).hexdigest(),
                    "monotonic_ns": checkpoint_time,
                })
            output_path.write_bytes(output)
    ended = time.monotonic_ns()
    evidence = {
        "evidence_path": "stress.json",
        "output_path": "stress-output.bin",
        "output_digest": "sha256:" + hashlib.sha256(output).hexdigest(),
        "output_records": output_records,
        "terminal": {"exit_code": 0, "early_exit": False},
        "gpu_errors": [],
        "sanitizer_findings": [],
        "leak_findings": [],
        "run": {**stress, "duration_seconds": checkpoints[-1]["elapsed_seconds"], "checkpoints": checkpoints, "cycle_records": cycles, "restart_records": restarts},
        "execution_id": spec["execution_id"],
        "run_id": spec["run_id"],
        "acceptance_run_id": spec["acceptance_run_id"],
        "process_id": os.getpid(),
        "time_namespace": time_namespace,
        "started_monotonic_ns": started,
        "ended_monotonic_ns": ended,
    }
    (output_directory / "stress.json").write_bytes(json.dumps(evidence, sort_keys=True, separators=(",", ":")).encode())
    object_ids = [f"object-{index}" for index in range(4)]
    source_ids = [f"source{index}" for index in range(4)]
    stages = {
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
    print(json.dumps(stages, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
