#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import hashlib
import json
import re
import shlex
import sys
from pathlib import Path
from typing import Any, Iterable

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.rocm_binary_evidence import snapshot_tree, source_input_digest
from scripts.rocm_execution import activity_behavior_metadata_inputs, activity_search_paths, auxiliary_shell_commands, canonical_digest, compiler_argument_inputs, execute, read_activity_trace, validate_activity_executions, validate_execution_record

_PRODUCTION_SCHEMA = "deepstream-rocm-acceptance-production-v1"


def _digest_file(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _entries(root: Path) -> list[dict[str, Any]]:
    return snapshot_tree(root)["entries"] if root.is_dir() else []


def _root_metadata(root: Path) -> dict[str, int]:
    details = root.stat()
    return {"mode": details.st_mode & 0o7777, "uid": details.st_uid, "gid": details.st_gid}


def _dependency_file_inputs(path: Path) -> set[str]:
    text = re.sub(r"\\\r?\n", " ", path.read_text())
    inputs = set()
    for line in text.splitlines():
        _, separator, dependencies = line.partition(":")
        if not separator:
            raise ValueError(f"invalid compiler dependency file {path}")
        for value in shlex.split(dependencies):
            candidate = Path(value)
            if not candidate.is_absolute():
                raise ValueError(f"non-absolute compiler input in {path}: {value}")
            inputs.add(str(candidate))
    if not inputs:
        raise ValueError(f"empty compiler input closure in {path}")
    return inputs


def _validate_auxiliary_operation(method: dict[str, Any]) -> None:
    method_id = method["id"]
    method_type = method["method_type"]
    operation = method.get("operation")
    expected = {"native-finalize", "wheel-build", "install-assets", "link-assets", "metadata"} if method_type == "auxiliary" else {"archive-package"}
    if operation not in expected:
        raise ValueError(f"acceptance method {method_id} has an invalid auxiliary operation")
    argv = method["argv"]
    if operation == "metadata" and argv and argv[0] in {"/bin/chmod", "/bin/rmdir"}:
        return
    if operation in {"wheel-build", "archive-package"}:
        if len(argv) < 3 or argv[0] != "/usr/bin/python3" or argv[1] not in method["source_inputs"]:
            raise ValueError(f"acceptance method {method_id} must execute its declared tracked builder")
        return
    if len(argv) != 3 or argv[:2] != ["/bin/sh", "-c"]:
        raise ValueError(f"acceptance method {method_id} must use an explicit confined shell operation")
    if "`" in argv[2] or "$(" in argv[2]:
        raise ValueError(f"acceptance method {method_id} contains shell command substitution")
    try:
        commands = auxiliary_shell_commands(argv[2])
    except ValueError as error:
        raise ValueError(f"acceptance method {method_id} {error}") from error
    if any("$(" in argument for command in commands for argument in command):
        raise ValueError(f"acceptance method {method_id} contains shell command substitution")
    if operation == "native-finalize":
        allowed = {"/usr/bin/strip", "/bin/chmod"}
    elif operation == "link-assets":
        allowed = {"/bin/ln", "/usr/bin/true"}
    elif operation == "metadata":
        allowed = {"/bin/chmod", "/bin/rmdir"}
    else:
        allowed = {"/bin/cp", "/bin/chmod", "/usr/bin/python3"}
    for command in commands:
        if command[0] not in allowed:
            raise ValueError(f"acceptance method {method_id} has a disallowed {operation} command: {command[0]}")
        if command[0] == "/usr/bin/python3" and (len(command) < 3 or command[1] != "-c"):
            raise ValueError(f"acceptance method {method_id} must use inline reviewed installation logic")


def _validate_compilation_method(method: dict[str, Any], environment: dict[str, str]) -> None:
    method_type = method.get("method_type")
    if method_type not in {"compilation", "auxiliary", "package"}:
        raise ValueError(f"acceptance method {method['id']} has invalid method_type")
    argv = method["argv"]
    compiler = environment.get("CC", "")
    if method_type == "compilation":
        compiler_path = Path(compiler)
        if not compiler or not argv or argv[0] != compiler:
            raise ValueError(f"acceptance method {method['id']} must execute the manifested compiler directly")
        if not compiler_path.is_file() or compiler_path.read_bytes()[:4] != b"\x7fELF":
            raise ValueError(f"acceptance method {method['id']} requires a physical ELF compiler without a wrapper")
        dependency_file = Path(method.get("dependency_file", ""))
        if not dependency_file.is_absolute() or str(dependency_file.resolve()) != str(dependency_file):
            raise ValueError(f"acceptance method {method['id']} has a noncanonical dependency file")
    else:
        _validate_auxiliary_operation(method)


def _activity_inputs(trace_path: Path, cwd: Path, argv: list[str], preexisting_paths: set[str] | None = None, initial_symlinks: dict[str, str] | None = None, initial_symlink_inodes: dict[str, list[int]] | None = None, initial_non_symlinks: list[str] | None = None, initial_descriptors: dict | None = None, initial_sealed_directories: list[str] | None = None, evidence_paths: Iterable[Path] = (), search_paths: Iterable[Path] = ()) -> tuple[dict[str, list[str]], set[str], set[str]]:
    closure = read_activity_trace(trace_path, cwd, preexisting_paths, initial_symlinks, initial_symlink_inodes, initial_non_symlinks, initial_descriptors, initial_sealed_directories)
    trusted_roots = ("/bin", "/sbin", "/lib", "/lib64", "/usr", "/etc", "/proc", "/sys", "/dev")
    inputs = {
        value for value in closure["inputs"]
        if not any(Path(value).is_relative_to(root) for root in trusted_roots)
    }
    metadata_inputs = activity_behavior_metadata_inputs(closure, evidence_paths, search_paths)
    metadata_inputs = {
        value for value in metadata_inputs
        if not any(Path(value).is_relative_to(root) for root in trusted_roots)
    }
    for argument in argv[1:]:
        try:
            tokens = shlex.split(argument)
        except ValueError:
            tokens = [argument]
        for token in tokens:
            candidate = Path(token)
            resolved = str((candidate if candidate.is_absolute() else cwd / candidate).resolve(strict=False))
            if resolved in closure["inputs"]:
                inputs.add(resolved)
            if resolved in closure["metadata_inputs"]:
                metadata_inputs.add(resolved)
    return closure, inputs, metadata_inputs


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
        environment = method["environment"]
        _validate_compilation_method(method, environment)
        source_inputs = method.get("source_inputs", {})
        if not source_inputs and method.get("operation") not in {"link-assets", "metadata"}:
            raise ValueError(f"acceptance method {method_id} has no source input closure")
        source_roots = [repository, *(Path(value).resolve() for value in manifest.get("sealed_source_roots", []))]
        prior_outputs = {
            str(Path(record["root"]) / output_path): digest
            for record in completed.values()
            for output_path, digest in record["outputs"].items()
        }
        for source_path, expected_digest in source_inputs.items():
            candidate = Path(source_path)
            if prior_outputs.get(source_path) == expected_digest:
                continue
            if not candidate.is_absolute() or str(candidate.resolve()) != source_path or not any(candidate.is_relative_to(source_root) for source_root in source_roots):
                raise ValueError(f"acceptance method {method_id} source input is outside sealed roots: {source_path}")
            if source_input_digest(candidate) != expected_digest:
                raise ValueError(f"acceptance method {method_id} source input digest mismatch for {source_path}")
        before = _entries(root)
        root_metadata_before = _root_metadata(root)
        for output_path in [*method.get("outputs", {}), *method.get("links", {})]:
            (root / output_path).parent.mkdir(parents=True, exist_ok=True)
        dependency_file = Path(method["dependency_file"]) if method["method_type"] == "compilation" else None
        if dependency_file is not None and dependency_file.exists():
            dependency_file.unlink()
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
            activity_trace=True,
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
        invocation = evidence["invocation"]
        preexisting_paths = {str(root / entry["path"]) for entry in before}
        activity = invocation["activity_trace"]
        closure, activity_inputs, activity_metadata_inputs = _activity_inputs(
            Path(activity["path"]), Path(invocation["cwd"]), invocation["argv"], preexisting_paths,
            activity["symlinks"], activity["symlink_inodes"], activity["non_symlinks"], activity["inherited_descriptors"], activity.get("sealed_directories"),
            (Path(evidence["terminal"]["stdout_path"]), Path(evidence["terminal"]["stderr_path"])),
            activity_search_paths(Path(invocation["cwd"]), invocation["environment"]),
        )
        for value in [*closure["outputs"], *closure["mutations"]]:
            candidate = Path(value)
            if dependency_file is not None and candidate == dependency_file:
                continue
            if candidate.is_absolute() and candidate.is_relative_to(root):
                continue
            if candidate.parent == Path("/tmp") and value in closure["owned_temporary"] and not candidate.exists() and not candidate.is_symlink():
                continue
            raise ValueError(f"acceptance method {method_id} wrote outside its declared root: {value}")
        validate_activity_executions(method, invocation, closure["executions"], manifest.get("executable_allowlist"))
        activity_executions = [
            {"path": value, "digest": _digest_file(Path(value))}
            for value in closure["executions"]
        ]
        compiler_inputs = None
        expanded_link_inputs = []
        if dependency_file is not None:
            compiler_inputs = _dependency_file_inputs(dependency_file)
            arguments = compiler_argument_inputs(invocation["argv"], Path(invocation["cwd"]), closure["inputs"])
            compiler_inputs.update(activity_inputs)
            compiler_inputs.update(arguments["actual_inputs"])
            expanded_link_inputs = arguments["link_inputs"]
            if set(method.get("link_inputs", [])) != set(expanded_link_inputs):
                raise ValueError(f"acceptance method {method_id} compiler link-input declaration mismatch: actual={sorted(expanded_link_inputs)} declared={method.get('link_inputs', [])}")
        else:
            operation = method.get("operation")
            metadata_required = operation in {"metadata", "link-assets", "install-assets", "native-finalize"}
            actual_inputs = activity_inputs | activity_metadata_inputs if metadata_required else activity_inputs
            if actual_inputs != set(source_inputs):
                raise ValueError(f"acceptance method {method_id} auxiliary actual/declared input closure mismatch: actual={sorted(actual_inputs)} declared={sorted(source_inputs)}")
        if compiler_inputs is not None and compiler_inputs != set(source_inputs):
            raise ValueError(f"acceptance method {method_id} compiler input closure mismatch: actual={sorted(compiler_inputs)} declared={sorted(source_inputs)}")
        after = _entries(root)
        root_metadata_after = _root_metadata(root)
        if root_metadata_before != root_metadata_after:
            raise ValueError(f"acceptance method {method_id} modified root-directory metadata")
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
            "method_type": method["method_type"],
            "operation": method.get("operation"),
            "depends_on": method.get("depends_on", []),
            "root": str(root),
            "environment": method["environment"],
            "source_inputs": source_inputs,
            "activity_inputs": sorted(activity_inputs),
            "activity_metadata_inputs": sorted(activity_metadata_inputs),
            "activity_mutations": closure["mutations"],
            "activity_executions": activity_executions,
            "root_metadata_before": root_metadata_before,
            "root_metadata_after": root_metadata_after,
            "before_entries": before,
            "after_entries": after,
            "outputs": expected_files,
            "links": expected_links,
            "execution": execution,
            "invocation_digest": evidence["invocation"]["record_digest"],
            "terminal_digest": evidence["terminal"]["record_digest"],
        }
        if dependency_file is not None:
            record["dependency_file"] = str(dependency_file)
            record["dependency_file_digest"] = _digest_file(dependency_file)
            record["compiler_inputs"] = sorted(compiler_inputs)
            record["link_inputs"] = list(expanded_link_inputs)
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
