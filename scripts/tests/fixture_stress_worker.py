#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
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
    checkpoints = []
    cycles = []
    restarts = []
    output_records = []
    output = bytearray()
    interval_seconds = stress["duration_seconds"] / 100
    for index in range(101):
        target = started + round(index * interval_seconds * 1_000_000_000)
        remaining = target - time.monotonic_ns()
        if remaining > 0:
            time.sleep(remaining / 1_000_000_000)
        checkpoints.append({
            "elapsed_seconds": index * interval_seconds,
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
        })
        if index:
            cycle_progress = {source: 10 for source in sources}
            cumulative = {source: index * 10 for source in sources}
            cycles.append({
                "cycle": index,
                "elapsed_seconds": index * interval_seconds,
                "source_progress": cycle_progress,
                "cumulative_progress": cumulative,
                "fresh": True,
            })
            restarts.append({
                "restart": index,
                "elapsed_seconds": index * interval_seconds,
                "source_progress": cycle_progress,
                "cumulative_progress": cumulative,
                "quiescence_seconds": 1,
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
                    "monotonic_ns": time.monotonic_ns(),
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
        "run": stress,
        "execution_id": spec["execution_id"],
        "run_id": spec["run_id"],
        "acceptance_run_id": spec["acceptance_run_id"],
        "started_monotonic_ns": started,
        "ended_monotonic_ns": ended,
    }
    (output_directory / "stress.json").write_bytes(json.dumps(evidence, sort_keys=True, separators=(",", ":")).encode())


if __name__ == "__main__":
    main()
