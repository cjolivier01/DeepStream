#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from scripts.rocm_binary_evidence import snapshot_tree
from scripts.rocm_execution import canonical_digest, execute, validate_execution_record

_PRODUCTION_SCHEMA = "deepstream-rocm-acceptance-production-v1"


def _digest_file(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _entries(root: Path) -> list[dict[str, Any]]:
    return snapshot_tree(root)["entries"] if root.is_dir() else []


def _write_canonical(path: Path, document: dict[str, Any]) -> str:
    payload = dict(document)
    payload.pop("record_digest", None)
    payload["record_digest"] = canonical_digest(payload)
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded)
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def run_production(manifest_path: Path) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema") != _PRODUCTION_SCHEMA:
        raise ValueError("unsupported acceptance production manifest")
    repository = Path(manifest["repository_root"]).resolve(strict=True)
    evidence_root = Path(manifest["evidence_root"]).resolve(strict=True)
    methods = manifest["methods"]
    identities = [method["id"] for method in methods]
    if len(identities) != len(set(identities)):
        raise ValueError("duplicate acceptance method identity")
    completed: dict[str, dict[str, Any]] = {}
    records = []
    for method in methods:
        method_id = method["id"]
        missing = [dependency for dependency in method.get("depends_on", []) if dependency not in completed]
        if missing:
            raise ValueError(f"acceptance method {method_id} ran before prerequisites: {missing}")
        for dependency_id in method.get("depends_on", []):
            dependency = completed[dependency_id]
            if dependency["execution"]["exit_code"] != 0:
                raise ValueError(f"acceptance prerequisite {dependency_id} did not complete successfully")
        root = Path(method["root"]).resolve()
        source_inputs = method.get("source_inputs", {})
        if not source_inputs:
            raise ValueError(f"acceptance method {method_id} has no source input closure")
        for source_path, expected_digest in source_inputs.items():
            if _digest_file(Path(source_path)) != expected_digest:
                raise ValueError(f"acceptance method {method_id} source input digest mismatch for {source_path}")
        before = _entries(root)
        for output_path in [*method.get("outputs", {}), *method.get("links", {})]:
            (root / output_path).parent.mkdir(parents=True, exist_ok=True)
        environment = method["environment"]
        execution = execute(
            method["argv"],
            cwd=Path(method.get("cwd", str(repository))).resolve(strict=True),
            evidence_root=evidence_root,
            execution_id=method_id,
            acceptance_run_id=manifest["acceptance_run_id"],
            parent_execution_id=manifest["parent_execution_id"],
            environment=environment,
            source_commit=manifest["evaluation_commit"],
            source_tree_digest=manifest["source_tree_digest"],
        )
        if execution["exit_code"] != 0:
            terminal = json.loads(Path(execution["terminal_path"]).read_text())
            stderr = Path(terminal["stderr_path"]).read_text(errors="replace")
            raise ValueError(f"acceptance method {method_id} exited {execution['exit_code']}: {stderr}")
        evidence = validate_execution_record(
            execution,
            acceptance_run_id=manifest["acceptance_run_id"],
            expected_execution_id=method_id,
            parent_execution_id=manifest["parent_execution_id"],
            require_success=True,
        )
        after = _entries(root)
        expected_files = method.get("outputs", {})
        expected_links = method.get("links", {})
        actual_files = {entry["path"]: entry["digest"] for entry in after if entry["type"] == "file"}
        actual_links = {entry["path"]: entry["target"] for entry in after if entry["type"] == "symlink"}
        before_files = {entry["path"]: entry["digest"] for entry in before if entry["type"] == "file"}
        before_links = {entry["path"]: entry["target"] for entry in before if entry["type"] == "symlink"}
        unexpected_files = (set(actual_files) - set(before_files)) - set(expected_files)
        unexpected_links = (set(actual_links) - set(before_links)) - set(expected_links)
        if unexpected_files or unexpected_links:
            raise ValueError(f"acceptance method {method_id} produced undeclared outputs: {sorted(unexpected_files | unexpected_links)}")
        before_by_path = {entry["path"]: entry for entry in before}
        after_by_path = {entry["path"]: entry for entry in after}
        for path, previous in before_by_path.items():
            if path not in expected_files and path not in expected_links and after_by_path.get(path) != previous:
                raise ValueError(f"acceptance method {method_id} modified an earlier output: {path}")
        for path, digest in expected_files.items():
            if actual_files.get(path) != digest:
                raise ValueError(f"acceptance method {method_id} output digest mismatch for {path}: actual={actual_files.get(path)} expected={digest}")
        for path, target in expected_links.items():
            if actual_links.get(path) != target:
                raise ValueError(f"acceptance method {method_id} symlink mismatch for {path}")
        for path in expected_files:
            if before_by_path.get(path) == after_by_path.get(path):
                raise ValueError(f"acceptance method {method_id} did not produce {path}")
        for path, target in expected_links.items():
            if before_links.get(path) == target:
                raise ValueError(f"acceptance method {method_id} did not produce symlink {path}")
        record = {
            "id": method_id,
            "kind": method["kind"],
            "depends_on": method.get("depends_on", []),
            "root": str(root),
            "environment": method["environment"],
            "source_inputs": source_inputs,
            "before_entries": before,
            "after_entries": after,
            "outputs": expected_files,
            "links": expected_links,
            "execution": execution,
            "invocation_digest": evidence["invocation"]["record_digest"],
            "terminal_digest": evidence["terminal"]["record_digest"],
        }
        record["record_digest"] = canonical_digest(record)
        completed[method_id] = record
        records.append(record)
    generator_paths = [Path(__file__).resolve(), Path(execute.__code__.co_filename).resolve(), Path(snapshot_tree.__code__.co_filename).resolve()]
    production = {
        "schema": _PRODUCTION_SCHEMA,
        "evaluation_commit": manifest["evaluation_commit"],
        "source_tree_digest": manifest["source_tree_digest"],
        "acceptance_run_id": manifest["acceptance_run_id"],
        "parent_execution_id": manifest["parent_execution_id"],
        "repository_root": str(repository),
        "evidence_root": str(evidence_root),
        "generator": [{"path": str(path), "digest": _digest_file(path)} for path in generator_paths],
        "methods": records,
    }
    output_path = Path(manifest["production_path"])
    digest = _write_canonical(output_path, production)
    return {"path": str(output_path), "digest": digest, "methods": [record["id"] for record in records]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute typed DeepStream acceptance production methods")
    parser.add_argument("manifest", type=Path)
    arguments = parser.parse_args()
    result = run_production(arguments.manifest)
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
