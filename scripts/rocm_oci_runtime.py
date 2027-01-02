#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Docker-backed OCI image builds and confined container execution evidence."""

import bz2
import copy
import ctypes
import fcntl
import gzip
import hashlib
import http.server
import io
import json
import lzma
import os
import posixpath
import re
import shlex
import shutil
import stat
import tarfile
import tempfile
import threading
import time
import uuid
import zstandard
from contextlib import contextmanager, nullcontext
from functools import wraps
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence

from scripts.rocm_binary_evidence import snapshot_tree
from scripts.rocm_execution import (
    canonical_digest,
    record_json_dumps,
    execute,
    file_digest,
    resolve_executable,
    validate_execution_record,
)
from scripts.rocm_oci_evidence import _BlobStore, _logical_layer_path, _resolved_link, _scan_layer, inspect_oci_layout

__all__ = ["build_image", "run_container", "run_host_driver_confinement"]

_OCI_RUNTIME_SCHEMA_VERSION = 1
_MEMFD_ALLOW_SEALING = 2
_F_ADD_SEALS = 1033
_F_GET_SEALS = 1034
_REQUIRED_SEALS = 1 | 2 | 4 | 8
_LIBC = ctypes.CDLL(None, use_errno=True)
_SAFE_ENVIRONMENT = (
    "PATH", "HOME", "XDG_RUNTIME_DIR", "DOCKER_CONFIG", "DOCKER_CONTEXT",
    "DOCKER_HOST", "DOCKER_CERT_PATH", "DOCKER_TLS_VERIFY", "DOCKER_API_VERSION",
    "BUILDX_CONFIG",
)
def _slug(value: str) -> str:
    result = re.sub(r"[^a-z0-9_.-]+", "-", value.lower()).strip("-.")
    return (result or "execution")[:64]


def _unique_execution_id(execution_id: str, suffix: str) -> str:
    return f"{execution_id}-{suffix}"


def _evidence_path(evidence_root: Path, execution_id: str, suffix: str) -> Path:
    identity = hashlib.sha256(execution_id.encode()).hexdigest()[:24]
    return evidence_root / f"{identity}.{suffix}.json"


def _write_record(path: Path, value: dict[str, Any]) -> dict[str, Any]:
    payload = dict(value)
    payload.pop("record_digest", None)
    payload["record_digest"] = canonical_digest(payload)
    path.write_text(record_json_dumps(payload) + "\n")
    return payload


def _docker_environment(environment: Mapping[str, str] | None) -> dict[str, str]:
    if environment is not None:
        return dict(environment)
    result = {name: os.environ[name] for name in _SAFE_ENVIRONMENT if name in os.environ}
    result.setdefault("PATH", os.defpath)
    return result


def _invoke(
    argv: Iterable[str],
    *,
    cwd: Path,
    evidence_root: Path,
    execution_id: str,
    acceptance_run_id: str,
    parent_execution_id: str | None,
    environment: dict[str, str],
    source_commit: str | None,
    source_tree_digest: str | None,
    require_success: bool = False,
    **execute_options: Any,
) -> tuple[dict[str, Any], dict[str, Any], bytes, bytes]:
    record = execute(
        list(argv),
        cwd=cwd,
        evidence_root=evidence_root,
        execution_id=execution_id,
        acceptance_run_id=acceptance_run_id,
        parent_execution_id=parent_execution_id,
        environment=environment,
        source_commit=source_commit,
        source_tree_digest=source_tree_digest,
        **execute_options,
    )
    evidence = validate_execution_record(
        record,
        acceptance_run_id=acceptance_run_id,
        expected_execution_id=execution_id,
        parent_execution_id=parent_execution_id,
        require_success=require_success,
    )
    stdout = Path(evidence["terminal"]["stdout_path"]).read_bytes()
    stderr = Path(evidence["terminal"]["stderr_path"]).read_bytes()
    return record, evidence, stdout, stderr


def _json_output(data: bytes, label: str) -> Any:
    try:
        return json.loads(data)
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid JSON from {label}") from error


def _runtime_identity(
    docker: str,
    *,
    buildx: bool,
    cwd: Path,
    evidence_root: Path,
    execution_id: str,
    acceptance_run_id: str,
    parent_execution_id: str | None,
    environment: dict[str, str],
    source_commit: str | None,
    source_tree_digest: str | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    executions = {}
    common = {
        "cwd": cwd,
        "evidence_root": evidence_root,
        "acceptance_run_id": acceptance_run_id,
        "parent_execution_id": parent_execution_id,
        "environment": environment,
        "source_commit": source_commit,
        "source_tree_digest": source_tree_digest,
        "require_success": True,
    }
    version_record, version_evidence, version_output, _ = _invoke(
        [docker, "version", "--format", "{{json .}}"],
        execution_id=_unique_execution_id(execution_id, "docker-version"),
        **common,
    )
    executions["version"] = version_record
    version = _json_output(version_output, "docker version")
    if not isinstance(version, dict):
        raise ValueError("docker version did not return an object")
    info_record, _, info_output, _ = _invoke(
        [docker, "info", "--format", "{{json .}}"],
        execution_id=_unique_execution_id(execution_id, "docker-info"),
        **common,
    )
    executions["info"] = info_record
    info = _json_output(info_output, "docker info")
    if not isinstance(info, dict):
        raise ValueError("docker info did not return an object")
    buildx_version = None
    if buildx:
        buildx_record, _, buildx_output, _ = _invoke(
            [docker, "buildx", "version"],
            execution_id=_unique_execution_id(execution_id, "buildx-version"),
            **common,
        )
        executions["buildx"] = buildx_record
        buildx_version = buildx_output.decode("utf-8").strip()

    server = version.get("Server") if isinstance(version.get("Server"), dict) else {}
    components = {
        component.get("Name"): component.get("Version")
        for component in server.get("Components", [])
        if isinstance(component, dict) and isinstance(component.get("Name"), str)
    }
    default_runtime = info.get("DefaultRuntime")
    runtimes = info.get("Runtimes") if isinstance(info.get("Runtimes"), dict) else {}
    runtime_details = runtimes.get(default_runtime) if isinstance(runtimes.get(default_runtime), dict) else {}
    low_level_path = runtime_details.get("path")
    low_level_resolved = None
    low_level_digest = None
    low_level_resolution_error = None
    if isinstance(low_level_path, str) and low_level_path:
        try:
            resolved = resolve_executable(low_level_path, cwd, environment)
            low_level_resolved = str(resolved)
            low_level_digest = file_digest(resolved)
        except (OSError, ValueError) as error:
            low_level_resolution_error = str(error)
    invocation = version_evidence["invocation"]
    client_info = info.get("ClientInfo") if isinstance(info.get("ClientInfo"), dict) else {}
    plugins = client_info.get("Plugins") if isinstance(client_info.get("Plugins"), list) else []
    buildx_plugin = next((plugin for plugin in plugins if isinstance(plugin, dict) and plugin.get("Name") == "buildx"), None)
    buildx_path = buildx_plugin.get("Path") if buildx_plugin else None
    buildx_digest = file_digest(Path(buildx_path)) if isinstance(buildx_path, str) and buildx_path else None
    low_level_version = components.get(default_runtime) or components.get("runc")
    identity = {
        "runtime_path": invocation["executable_path"],
        "runtime_digest": invocation["executable_digest"],
        "runtime_version": version.get("Client", {}).get("Version") if isinstance(version.get("Client"), dict) else None,
        "docker_cli_path": invocation["executable_path"],
        "docker_cli_digest": invocation["executable_digest"],
        "docker_cli_version": version.get("Client", {}).get("Version") if isinstance(version.get("Client"), dict) else None,
        "docker_client": version.get("Client"),
        "docker_server": version.get("Server"),
        "docker_info": info,
        "buildx_path": buildx_path,
        "buildx_digest": buildx_digest,
        "buildx_version": buildx_version or (buildx_plugin.get("Version") if buildx_plugin else None),
        "container_runtime_path": low_level_resolved,
        "container_runtime_digest": low_level_digest,
        "container_runtime_version": low_level_version,
        "low_level_runtime": {
            "name": default_runtime,
            "daemon_path": low_level_path,
            "daemon_version": components.get(default_runtime) or components.get("runc"),
            "host_resolved_path": low_level_resolved,
            "host_resolved_digest": low_level_digest,
            "host_resolution_error": low_level_resolution_error,
            "daemon_features": runtime_details.get("status"),
        },
    }
    return identity, executions


def _tree_canonical_digest(value: Any) -> str:
    return canonical_digest(value)


def _tree_identity(root: Path, *, image_root: bool = False) -> tuple[str, list[dict[str, Any]]]:
    def metadata(path: Path) -> dict[str, Any]:
        details = path.lstat()
        return {
            "mode": stat.S_IMODE(details.st_mode),
            "uid": details.st_uid,
            "gid": details.st_gid,
            "size": details.st_size,
            "mtime_ns": details.st_mtime_ns,
        }

    entries = []
    if image_root:
        def walk(directory: Path, prefix: str) -> None:
            for child in sorted(os.scandir(directory), key=lambda item: item.name):
                path = Path(child.path)
                relative = prefix + child.name
                if "\\" in relative:
                    raise ValueError(f"unsafe materialized OCI path: {relative!r}")
                details = path.lstat()
                if stat.S_ISDIR(details.st_mode):
                    entry = {"path": relative, "type": "directory"}
                    entries.append({**entry, **metadata(path)})
                    walk(path, relative + "/")
                elif stat.S_ISREG(details.st_mode):
                    entry = {"path": relative, "type": "file", "digest": file_digest(path)}
                    entries.append({**entry, **metadata(path)})
                elif stat.S_ISLNK(details.st_mode):
                    target = os.readlink(path)
                    _resolved_link(relative, target, "symlink", "materialized OCI rootfs")
                    entry = {"path": relative, "type": "symlink", "target": target}
                    entries.append({**entry, **metadata(path)})
                else:
                    raise ValueError(f"special file is not allowed in materialized OCI rootfs: {relative}")

        walk(root, "")
        entries.sort(key=lambda entry: entry["path"])
    else:
        for entry in snapshot_tree(root)["entries"]:
            path = root.joinpath(*entry["path"].split("/"))
            entries.append({**entry, **metadata(path)})
    hardlinks: dict[tuple[int, int], list[str]] = {}
    by_path = {entry["path"]: entry for entry in entries}
    for entry in entries:
        if entry["type"] != "file":
            continue
        details = root.joinpath(*entry["path"].split("/")).lstat()
        if details.st_nlink > 1:
            hardlinks.setdefault((details.st_dev, details.st_ino), []).append(entry["path"])
    for paths in hardlinks.values():
        if len(paths) < 2:
            continue
        paths.sort()
        for path in paths:
            by_path[path]["hardlink_group"] = list(paths)
    identity = {"root": metadata(root), "entries": entries}
    return _tree_canonical_digest(identity), entries


def _require_new_output(path: Path, label: str) -> Path:
    path = path.resolve(strict=False)
    if path.exists() or path.is_symlink():
        raise ValueError(f"{label} must not already exist: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _archive_member_name(name: str) -> str | None:
    if "\0" in name or "\\" in name:
        raise ValueError(f"unsafe OCI archive member {name!r}")
    parsed = PurePosixPath(name)
    if parsed.is_absolute() or any(part == ".." for part in parsed.parts):
        raise ValueError(f"escaping OCI archive member {name!r}")
    parts = [part for part in parsed.parts if part not in {"", "."}]
    return "/".join(parts) or None


def _extract_oci_archive(archive_path: Path, layout_path: Path) -> None:
    layout_path.mkdir()
    files: set[str] = set()
    directories: set[str] = set()
    try:
        with tarfile.open(archive_path, mode="r:*") as archive:
            for member in archive:
                name = _archive_member_name(member.name)
                if name is None:
                    if not member.isdir():
                        raise ValueError("OCI archive has a non-directory root member")
                    continue
                if name in files or name in directories:
                    raise ValueError(f"duplicate OCI archive member {name}")
                parent = PurePosixPath(name).parent
                ancestors = [*reversed(list(parent.parents)), parent]
                for ancestor in ancestors:
                    relative = ancestor.as_posix()
                    if relative in {"", "."}:
                        continue
                    if relative in files:
                        raise ValueError(f"file used as an OCI archive directory {relative}")
                    destination = layout_path.joinpath(*PurePosixPath(relative).parts)
                    destination.mkdir(exist_ok=True)
                    directories.add(relative)
                destination = layout_path.joinpath(*PurePosixPath(name).parts)
                if member.isdir():
                    destination.mkdir()
                    directories.add(name)
                    continue
                if not member.isfile():
                    raise ValueError(f"non-regular OCI archive member {name}")
                source = archive.extractfile(member)
                if source is None:
                    raise ValueError(f"cannot read OCI archive member {name}")
                with source, destination.open("xb") as output:
                    remaining = member.size
                    while remaining:
                        chunk = source.read(min(1024 * 1024, remaining))
                        if not chunk:
                            raise ValueError(f"truncated OCI archive member {name}")
                        output.write(chunk)
                        remaining -= len(chunk)
                    if source.read(1):
                        raise ValueError(f"oversized OCI archive member {name}")
                destination.chmod(member.mode & 0o777)
                files.add(name)
    except Exception:
        for path in sorted(layout_path.rglob("*"), key=lambda item: len(item.parts), reverse=True):
            if path.is_file():
                path.unlink()
            elif path.is_dir():
                path.rmdir()
        layout_path.rmdir()
        raise


def _image_reference_annotations(inspection: dict[str, Any]) -> list[str]:
    return inspection["image_reference_annotations"]


def _docker_heredocs(declaration: str) -> list[tuple[str, bool]]:
    markers = []
    quote = None
    escaped = False
    backtick = False
    command_parentheses = 0
    arithmetic_parentheses = 0
    arithmetic_brackets = 0
    parameter_braces = 0
    index = 0

    def delimiter_word(cursor: int) -> tuple[str, int, bool]:
        characters = []
        delimiter_quote = None
        dynamic = False
        present = False

        def expanding_dollar(position: int) -> bool:
            following = declaration[position + 1] if position + 1 < len(declaration) else ""
            return bool(following) and (following.isalpha() or following in "_{([0123456789?@#$*!-")

        while cursor < len(declaration):
            character = declaration[cursor]
            if delimiter_quote is None and (character.isspace() or character in ";|&<>"):
                break
            present = True
            if delimiter_quote is not None:
                if character == delimiter_quote:
                    delimiter_quote = None
                elif character == "\\" and delimiter_quote == '"':
                    cursor += 1
                    if cursor >= len(declaration):
                        raise ValueError("unterminated Docker heredoc delimiter")
                    following = declaration[cursor]
                    if following in {'$', '`', '"', "\\"}:
                        characters.append(following)
                    else:
                        characters.extend(["\\", following])
                else:
                    if character == "$" and delimiter_quote == '"' and expanding_dollar(cursor):
                        dynamic = True
                    characters.append(character)
            elif character in {"'", '"'}:
                delimiter_quote = character
            elif character == "\\":
                cursor += 1
                if cursor >= len(declaration):
                    raise ValueError("unterminated Docker heredoc delimiter")
                characters.append(declaration[cursor])
            else:
                if character == "$" and expanding_dollar(cursor):
                    dynamic = True
                characters.append(character)
            cursor += 1
        if delimiter_quote is not None:
            raise ValueError("unterminated Docker heredoc delimiter")
        if dynamic:
            raise ValueError("dynamic Docker heredoc delimiters are unsupported")
        return "".join(characters), cursor, present

    while index < len(declaration):
        character = declaration[index]
        if escaped:
            escaped = False
            index += 1
            continue
        if character == "\\" and quote != "'":
            escaped = True
            index += 1
            continue
        if backtick:
            if character == "`":
                backtick = False
            index += 1
            continue
        if quote is not None:
            if character == quote:
                quote = None
            index += 1
            continue
        if character == "`":
            backtick = True
            index += 1
            continue
        if character in {"'", '"'}:
            quote = character
            index += 1
            continue
        if command_parentheses:
            if character == "(":
                command_parentheses += 1
            elif character == ")":
                command_parentheses -= 1
            index += 1
            continue
        if arithmetic_parentheses:
            if declaration.startswith("$((", index):
                arithmetic_parentheses += 2
                index += 3
                continue
            if character == "(":
                arithmetic_parentheses += 1
            elif character == ")":
                arithmetic_parentheses -= 1
            index += 1
            continue
        if arithmetic_brackets:
            if character == "[":
                arithmetic_brackets += 1
            elif character == "]":
                arithmetic_brackets -= 1
            index += 1
            continue
        if declaration.startswith("$((", index):
            arithmetic_parentheses = 2
            index += 3
            continue
        if declaration.startswith("$[", index):
            arithmetic_brackets = 1
            index += 2
            continue
        if parameter_braces:
            if declaration.startswith("${", index):
                parameter_braces += 1
                index += 2
                continue
            if character == "}":
                parameter_braces -= 1
            index += 1
            continue
        if declaration.startswith("$(", index):
            command_parentheses = 1
            index += 2
            continue
        if declaration.startswith("${", index):
            parameter_braces = 1
            index += 2
            continue
        if not declaration.startswith("<<", index):
            index += 1
            continue
        cursor = index + 2
        strip_tabs = cursor < len(declaration) and declaration[cursor] == "-"
        cursor += int(strip_tabs)
        while cursor < len(declaration) and declaration[cursor].isspace():
            cursor += 1
        delimiter, cursor, present = delimiter_word(cursor)
        if present:
            markers.append((delimiter, strip_tabs))
        index = cursor
    return markers


def _docker_logical_instruction_spans(text: str) -> list[tuple[int, str, str, int]]:
    text = text.removeprefix("\ufeff")
    instructions = []
    pending = None
    heredocs = []
    escape = "\\"
    directives_enabled = True
    offset = 0
    for line in text.splitlines(keepends=True):
        line_offset = offset
        offset += len(line)
        content = line.rstrip("\r\n")
        if heredocs:
            delimiter, strip_tabs = heredocs[0]
            candidate = content.lstrip("\t") if strip_tabs else content
            if candidate == delimiter:
                heredocs.pop(0)
            continue
        stripped = content.strip()
        continuing = pending is not None
        if pending is None:
            if directives_enabled and line_offset == 0 and stripped.startswith("#!"):
                continue
            if directives_enabled:
                if not stripped:
                    directives_enabled = False
                    continue
                directive = re.fullmatch(r"(?i)#\s*escape\s*=\s*([\\`])", stripped)
                if directive is not None:
                    escape = directive.group(1)
                    continue
                if re.fullmatch(r"(?i)(?:#|//)\s*(?:syntax|escape|check)\s*=\s*.+", stripped):
                    continue
                directives_enabled = False
            if not stripped or stripped.startswith("#"):
                continue
            match = re.fullmatch(r"([A-Za-z]+)(?:\s+(.*))?", stripped)
            if match is None:
                continue
            instruction = match.group(1).upper()
            declaration = match.group(2) or ""
            start = line_offset + len(content) - len(content.lstrip())
        else:
            start, instruction, declaration = pending
            if not stripped or stripped.startswith("#"):
                continue
        fragment = content if continuing else declaration
        continuation_source = content if continuing else content.lstrip()
        continuation = re.search(rf"(?<!{re.escape(escape)}){re.escape(escape)}[ \t]*$", continuation_source)
        if continuation is not None:
            fragment = fragment[:continuation.start()] if continuing else fragment[:-1]
            declaration = declaration + fragment if continuing else fragment
            pending = start, instruction, declaration
            continue
        declaration = declaration + fragment if continuing else declaration
        pending = None
        instructions.append((start, instruction, declaration, offset))
        if instruction in {"ADD", "COPY", "RUN"}:
            heredocs.extend(_docker_heredocs(declaration))
    if pending is not None or heredocs:
        raise ValueError("unterminated Docker continuation or heredoc")
    return instructions


def docker_logical_instructions(text: str) -> list[tuple[int, str, str]]:
    return [(start, instruction, declaration) for start, instruction, declaration, _ in _docker_logical_instruction_spans(text)]


def _docker_literal_dollars(text: str) -> str:
    result = []
    quote = None
    escaped = False
    for character in text:
        if escaped:
            result.append("\0" if character == "$" else character)
            escaped = False
            continue
        if character == "\\" and quote != "'":
            result.append(character)
            escaped = True
            continue
        if character == "'" and quote != '"':
            quote = None if quote == "'" else "'"
            result.append(character)
            continue
        if character == '"' and quote != "'":
            quote = None if quote == '"' else '"'
            result.append(character)
            continue
        result.append("\0" if character == "$" and quote == "'" else character)
    return "".join(result)


def _docker_argument(declaration: str, current: dict[str, str | None], inherited: dict[str, str | None], build_args: Mapping[str, str]) -> tuple[str, str | None]:
    declaration = _docker_literal_dollars(declaration)
    try:
        tokens = shlex.split(declaration, comments=True, posix=True)
    except ValueError as error:
        raise ValueError(f"unsupported ARG declaration: {declaration!r}") from error
    if len(tokens) != 1:
        raise ValueError(f"unsupported ARG declaration: {declaration!r}")
    name, separator, default = tokens[0].partition("=")
    if re.fullmatch(r"[A-Za-z_]\w*", name) is None:
        raise ValueError(f"unsupported ARG declaration: {declaration!r}")
    if name in build_args:
        value = build_args[name]
    elif separator:
        value = default
    elif name in current:
        value = current[name]
    else:
        value = inherited.get(name)
    if value is not None and separator and name not in build_args:
        value = _docker_expand(value, current, False, "ARG", unset_value="")
    return name, value.replace("\0", "$") if value is not None else value


def _docker_expand(value: str, arguments: Mapping[str, str | None], require_resolved: bool, label: str, depth: int = 0, unset_value: str | None = None) -> str:
    literal_dollar = "\0"

    def literal(value: str) -> str:
        return value.replace("$", literal_dollar)

    def evaluate(name: str, operator: str | None, word: str | None, original: str) -> str:
        if re.fullmatch(r"[A-Za-z_]\w*", name) is None:
            raise ValueError(f"invalid {label} expansion: {original}")
        present = name in arguments and arguments[name] is not None
        nonempty = present and arguments[name] != ""
        selected = nonempty if operator in {":-", ":+"} else present
        if operator in {"-", ":-"}:
            return literal(arguments[name]) if selected else word
        if operator in {"+", ":+"}:
            return word if selected else ""
        if present:
            return literal(arguments[name])
        if require_resolved:
            raise ValueError(f"unresolved {label} expansion for {original}")
        return original if unset_value is None else unset_value

    def parameter(expression: str) -> tuple[str, str | None, str | None]:
        level = 0
        index = 0
        while index < len(expression):
            if expression.startswith("${", index):
                level += 1
                index += 2
                continue
            character = expression[index]
            if character == "}":
                level -= 1
            elif level == 0:
                if expression.startswith((":-", ":+"), index):
                    return expression[:index], expression[index:index + 2], expression[index + 2:]
                if character in "-+":
                    return expression[:index], character, expression[index + 1:]
            index += 1
        return expression, None, None

    expanded = []
    index = 0
    while index < len(value):
        if value.startswith("$$", index):
            index += 2
            continue
        if value.startswith("${", index):
            end = index + 2
            level = 1
            while end < len(value) and level:
                if value.startswith("${", end):
                    level += 1
                    end += 2
                    continue
                if value[end] == "}":
                    level -= 1
                end += 1
            if level:
                raise ValueError(f"unresolved {label} expansion for {value[index:]}")
            original = value[index:end]
            name, operator, word = parameter(value[index + 2:end - 1])
            expanded.append(evaluate(name, operator, word, original))
            index = end
            continue
        match = re.match(r"\$([A-Za-z_]\w*)", value[index:])
        if match is not None:
            expanded.append(evaluate(match.group(1), None, None, match.group(0)))
            index += len(match.group(0))
        else:
            expanded.append(value[index])
            index += 1
    expanded = "".join(expanded)
    if re.search(r"\$\{?[A-Za-z_]", expanded) and (require_resolved or unset_value is not None):
        if depth >= 32:
            raise ValueError(f"cyclic {label} expansion for {value}")
        return _docker_expand(expanded, arguments, require_resolved, label, depth + 1, unset_value)
    return expanded.replace(literal_dollar, "$")


def docker_stages(text: str, build_args: Mapping[str, str] | None = None, require_resolved: bool = False) -> list[dict[str, Any]]:
    build_args = build_args or {}
    global_arguments: dict[str, str | None] = {}
    stage_arguments: dict[str, str | None] = {}
    stages = []
    aliases = {}
    for offset, instruction, declaration in docker_logical_instructions(text):
        if instruction == "ARG":
            target = global_arguments if not stages else stage_arguments
            inherited = {} if not stages else global_arguments
            name, value = _docker_argument(declaration, target, inherited, build_args)
            target[name] = value
            continue
        if instruction != "FROM":
            continue
        try:
            tokens = shlex.split(declaration, comments=True, posix=True)
        except ValueError as error:
            raise ValueError(f"invalid FROM declaration at offset {offset}") from error
        while tokens and tokens[0].startswith("--"):
            flag = tokens.pop(0)
            if not (flag.startswith("--platform=") or flag == "--platform"):
                raise ValueError(f"unsupported FROM flag at offset {offset}")
            if flag == "--platform":
                if not tokens:
                    raise ValueError(f"missing FROM platform value at offset {offset}")
                tokens.pop(0)
        if not tokens:
            raise ValueError(f"missing FROM image at offset {offset}")

        arguments = dict(global_arguments)
        image = _docker_expand(tokens[0], arguments, require_resolved, "FROM")
        alias = tokens[2] if len(tokens) >= 3 and tokens[1].upper() == "AS" else None
        base = aliases.get(image.lower())
        stage_arguments = dict(base["final_arguments"]) if base is not None else {}
        stage = {"offset": offset, "image": image, "alias": alias, "base": base, "arguments": dict(stage_arguments), "final_arguments": stage_arguments}
        stages.append(stage)
        if alias:
            aliases[alias.lower()] = stage
    return stages


def docker_syntax_references(text: str) -> list[str]:
    text = text.lstrip("\ufeff")
    shebang = re.match(r"\A#![^\n]*(?:\r?\n|$)", text)
    if shebang is not None:
        text = text[shebang.end():]
    if text.lstrip().startswith("{"):
        try:
            document = json.loads(text)
        except json.JSONDecodeError as error:
            raise ValueError("invalid JSON frontend directive") from error
        if not isinstance(document, dict) or not isinstance(document.get("syntax"), str) or not document["syntax"]:
            raise ValueError("invalid JSON frontend directive")
        return [document["syntax"]]
    references = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            break
        match = re.fullmatch(r"(?i)(?:#|//)\s*syntax\s*=\s*(.+)", stripped)
        if match is not None:
            try:
                tokens = shlex.split(match.group(1), comments=True, posix=True)
            except ValueError as error:
                raise ValueError("invalid # syntax frontend reference") from error
            if len(tokens) != 1:
                raise ValueError("invalid # syntax frontend reference")
            references.append(tokens[0])
            continue
        if re.fullmatch(r"(?i)(?:#|//)\s*(?:escape|check)\s*=\s*.+", stripped):
            continue
        break
    return references


def _docker_bind_mount_options(value: str, offset: int) -> list[str]:
    options = value.split(",")
    mount_types = [option.removeprefix("type=") for option in options if option.startswith("type=")]
    if len(mount_types) > 1 or mount_types and mount_types[0] != "bind":
        channel = mount_types[0] if mount_types else "ambiguous"
        raise ValueError(f"unmodeled RUN mount input channel {channel!r} at offset {offset}; only bind mounts are permitted")
    return options


def docker_external_image_references(text: str, build_args: Mapping[str, str] | None = None, *, include_syntax: bool = True) -> list[str]:
    build_args = build_args or {}
    stages = docker_stages(text, build_args, require_resolved=True)
    stages_by_offset = {stage["offset"]: stage for stage in stages}
    references = [stage["image"] for stage in stages if stage["base"] is None and stage["image"] != "scratch"]
    if "BUILDKIT_SYNTAX" in build_args:
        syntax_references = [build_args["BUILDKIT_SYNTAX"]]
    else:
        syntax_references = docker_syntax_references(text)
    if include_syntax:
        references = [*syntax_references, *references]
    global_arguments: dict[str, str | None] = {}
    arguments: dict[str, str | None] = {}
    operands = []

    for offset, instruction, declaration in docker_logical_instructions(text):
        if instruction == "FROM":
            arguments = dict(stages_by_offset[offset]["arguments"])
            continue
        if instruction == "ARG":
            target = global_arguments if not stages or offset < stages[0]["offset"] else arguments
            inherited = {} if target is global_arguments else global_arguments
            name, value = _docker_argument(declaration, target, inherited, build_args)
            target[name] = value
            continue
        if instruction not in {"ADD", "COPY", "RUN"}:
            continue
        if instruction == "ADD":
            _docker_validate_add_sources(declaration, arguments, offset)
            continue
        if instruction == "RUN" and not declaration.lstrip().startswith("--"):
            continue
        try:
            tokens = shlex.split(declaration, posix=True)
        except ValueError as error:
            raise ValueError(f"invalid {instruction} declaration at offset {offset}") from error
        index = 0
        while index < len(tokens) and tokens[index].startswith("--"):
            flag, separator, value = tokens[index].partition("=")
            if not separator and flag in {"--from", "--mount"}:
                index += 1
                if index >= len(tokens):
                    raise ValueError(f"missing {flag} value at offset {offset}")
                value = tokens[index]
            if instruction == "COPY" and flag == "--from":
                operands.append((offset, _docker_expand(value, arguments, True, "external image")))
            if instruction == "RUN" and flag == "--mount":
                for option in _docker_bind_mount_options(value, offset):
                    if option.startswith("from="):
                        operands.append((offset, _docker_expand(option.removeprefix("from="), arguments, True, "external image")))
            index += 1
    for offset, image in operands:
        previous = [stage for stage in stages if stage["offset"] < offset]
        if any(stage["alias"] is not None and stage["alias"].lower() == image.lower() for stage in previous) or image == "scratch":
            continue
        if image.isdigit():
            if int(image) < len(previous):
                continue
            raise ValueError(f"unknown numeric Docker stage reference: {image}")
        references.append(image)
    return list(dict.fromkeys(references))


def _docker_declaration_tokens(declaration: str) -> list[tuple[int, int, str]]:
    spans = []
    start = None
    quote = None
    escaped = False

    def append(end: int) -> None:
        nonlocal start
        if start is None:
            return
        raw = declaration[start:end]
        try:
            tokens = shlex.split(raw, posix=True)
        except ValueError as error:
            raise ValueError(f"invalid Docker declaration token: {raw!r}") from error
        if len(tokens) != 1:
            raise ValueError(f"invalid Docker declaration token: {raw!r}")
        spans.append((start, end, tokens[0]))
        start = None

    for index, character in enumerate(declaration):
        if escaped:
            escaped = False
            continue
        if character == "\\" and quote != "'":
            escaped = True
            continue
        if quote is not None:
            if character == quote:
                quote = None
            continue
        if character in {"'", '"'}:
            quote = character
            if start is None:
                start = index
            continue
        if character.isspace():
            append(index)
        elif start is None:
            start = index
    append(len(declaration))
    return spans


def _docker_validate_add_sources(declaration: str, arguments: Mapping[str, str | None], offset: int) -> None:
    tokens = _docker_declaration_tokens(declaration)
    index = 0
    value_options = {"--checksum", "--chmod", "--chown", "--exclude"}
    while index < len(tokens) and tokens[index][2].startswith("--"):
        flag, separator, _ = tokens[index][2].partition("=")
        index += 2 if flag in value_options and not separator else 1
    if index >= len(tokens):
        raise ValueError(f"ADD has no sources at offset {offset}")
    if tokens[index][2].startswith("["):
        try:
            values = json.loads(declaration[tokens[index][0]:])
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid JSON ADD declaration at offset {offset}") from error
        if not isinstance(values, list) or len(values) < 2 or any(not isinstance(value, str) for value in values):
            raise ValueError(f"invalid JSON ADD declaration at offset {offset}")
        sources = values[:-1]
    else:
        if len(tokens) - index < 2:
            raise ValueError(f"ADD requires at least one source and a destination at offset {offset}")
        sources = [value for _, _, value in tokens[index:-1]]
    for source in sources:
        if source.startswith("<<"):
            continue
        resolved = _docker_expand(source, arguments, True, "ADD source")
        if re.match(r"(?i)(?:[a-z][a-z0-9+.-]*://|git@|//)", resolved):
            raise ValueError(f"nonlocal ADD source is not permitted at offset {offset}: {resolved}")


def _docker_syntax_and_build_args(text: str, build_args: Mapping[str, str], pinned: Mapping[str, str]) -> tuple[str, dict[str, str]]:
    sealed_args = dict(build_args)
    if "BUILDKIT_SYNTAX" in build_args:
        sealed_args["BUILDKIT_SYNTAX"] = pinned[build_args["BUILDKIT_SYNTAX"]]
        return text, sealed_args
    bom_length = len(text) - len(text.lstrip("\ufeff"))
    shebang = re.match(r"\A#![^\n]*(?:\r?\n|$)", text[bom_length:])
    prefix_length = bom_length + (shebang.end() if shebang is not None else 0)
    remainder = text[prefix_length:]
    if remainder.lstrip().startswith("{"):
        leading = len(remainder) - len(remainder.lstrip())
        document, end = json.JSONDecoder().raw_decode(remainder, leading)
        reference = document["syntax"]
        document["syntax"] = pinned[reference]
        encoded = json.dumps(document, sort_keys=True, separators=(",", ":"))
        return text[:prefix_length] + remainder[:leading] + encoded + remainder[end:], sealed_args
    lines = []
    original_consumed = 0
    for line_number, line in enumerate(text.splitlines(keepends=True)):
        original_consumed += len(line)
        stripped = line.strip()
        if line_number == 0 and re.match(r"^\ufeff?#!", stripped):
            lines.append(line)
            continue
        match_text = stripped.removeprefix("\ufeff") if line_number == 0 else stripped
        if not match_text:
            lines.append(line)
            break
        match = re.fullmatch(r"(?i)(?:#|//)\s*syntax\s*=\s*(.+)", match_text)
        if match is not None:
            reference = docker_syntax_references(line)[0]
            value_start = line.index(match.group(1))
            value_end = value_start + len(match.group(1))
            value = line[value_start:value_end]
            reference_start = value.index(reference)
            value = value[:reference_start] + pinned[reference] + value[reference_start + len(reference):]
            line = line[:value_start] + value + line[value_end:]
            lines.append(line)
            continue
        lines.append(line)
        if re.fullmatch(r"(?i)(?:#|//)\s*(?:escape|check)\s*=\s*.+", match_text):
            continue
        break
    consumed = "".join(lines)
    return consumed + text[original_consumed:], sealed_args


def _docker_digest_reference(reference: str) -> str | None:
    match = re.fullmatch(r"(?i)(.+)@sha256:([0-9a-f]{64})", reference)
    return match.group(0) if match else None


def _docker_base_inspection_matches(reference: str, local: Mapping[str, Any], inspection: Mapping[str, Any]) -> bool:
    config_digest = inspection.get("config_digest", inspection.get("image_config_digest"))
    diff_ids = inspection.get("diff_ids")
    if local.get("Id") != config_digest or local.get("RootFS", {}).get("Layers") != diff_ids:
        return False
    if _docker_digest_reference(reference) is None:
        return True
    expected_manifest = reference.split("@", 1)[1]
    index_digest = inspection.get("source_index_digest") or inspection.get("oci_index_digest", inspection.get("index_digest", inspection.get("manifest_digest")))
    if index_digest != expected_manifest:
        return False
    descriptor_digest = (local.get("Descriptor") or {}).get("digest")
    return reference in (local.get("RepoDigests") or []) or descriptor_digest == expected_manifest


def _docker_entry_build_reference(entries: Sequence[Mapping[str, Any]], index: int, execution_id: str | None = None) -> str:
    return entries[index]["reference"]


def docker_pin_build_definition(
    text: str,
    build_args: Mapping[str, str] | None,
    local_base_inputs: Iterable[Mapping[str, Any]],
    execution_id: str | None = None,
) -> tuple[str, dict[str, str]]:
    build_args = dict(build_args or {})
    entries = list(local_base_inputs)
    references = [entry["reference"] for entry in entries]
    if len(references) != len(set(references)):
        raise ValueError("duplicate container local base proof reference while pinning the definition")
    pinned = {}
    for index, entry in enumerate(entries):
        expected = _docker_entry_build_reference(entries, index, execution_id)
        if entry.get("build_reference", expected) != expected:
            raise ValueError(f"container base build reference mismatch for {entry['reference']}")
        pinned[entry["reference"]] = expected
    return _docker_syntax_and_build_args(text, build_args, pinned)


def docker_target_stage(text: str, build_args: Mapping[str, str] | None = None, target: str | None = None) -> dict[str, Any]:
    stages = docker_stages(text, build_args, require_resolved=True)
    if not stages:
        raise ValueError("container definition has no FROM stage")
    selected = None
    if target is None:
        selected = stages[-1]
    elif target.isdigit():
        index = int(target)
        if index < len(stages):
            selected = stages[index]
    else:
        selected = next((stage for stage in stages if stage["alias"] is not None and stage["alias"].lower() == target.lower()), None)
    if selected is None:
        raise ValueError(f"unknown Docker target stage: {target}")
    ancestors = []
    current = selected
    while current is not None:
        ancestors.append({"offset": current["offset"], "image": current["image"], "alias": current["alias"]})
        current = current["base"]
    return {"selected": ancestors[0], "ancestors": ancestors}


def _copytree_with_hardlinks(source: Path, destination: Path) -> None:
    hardlinks = {}

    def copy_file(source_path: str, destination_path: str) -> str:
        metadata = os.stat(source_path, follow_symlinks=False)
        identity = metadata.st_dev, metadata.st_ino
        if identity in hardlinks:
            os.link(hardlinks[identity], destination_path)
            shutil.copystat(source_path, destination_path, follow_symlinks=False)
        else:
            shutil.copy2(source_path, destination_path)
            hardlinks[identity] = destination_path
        return destination_path

    shutil.copytree(source, destination, symlinks=True, copy_function=copy_file)


def _seal_build_context(context: Path, evidence_root: Path, execution_id: str) -> tuple[Path, Path]:
    identity = hashlib.sha256(execution_id.encode()).hexdigest()[:24]
    sealed_root = evidence_root / f"{identity}.sealed-build-inputs"
    if sealed_root.is_relative_to(context):
        raise ValueError("build evidence root cannot be inside the source context when sealing build inputs")
    sealed_root.mkdir(parents=True, exist_ok=False)
    sealed_context = sealed_root / "context"
    _copytree_with_hardlinks(context, sealed_context)
    return sealed_root, sealed_context


def _materialize_oci_rootfs(layout: Path, inspection: Mapping[str, Any], destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=False)
    store = _BlobStore(layout)
    attributes: dict[str, Mapping[str, Any]] = {}

    def candidate(path: str, follow_final: bool = False) -> Path:
        pending = list(PurePosixPath(path).parts)
        resolved: list[str] = []
        followed = 0
        while pending:
            part = pending.pop(0)
            if part in {"", "/", "."}:
                continue
            if part == "..":
                if not resolved:
                    raise ValueError(f"materialized OCI path escapes its rootfs: {path}")
                resolved.pop()
                continue
            target = destination.joinpath(*resolved, part)
            if not pending and not follow_final:
                return target
            try:
                details = target.lstat()
            except FileNotFoundError:
                resolved.append(part)
                continue
            if stat.S_ISLNK(details.st_mode):
                followed += 1
                if followed > 40:
                    raise ValueError(f"materialized OCI symlink cycle while resolving: {path}")
                link = PurePosixPath(os.readlink(target))
                if link.is_absolute():
                    resolved = []
                pending = [*link.parts, *pending]
                continue
            if pending and not stat.S_ISDIR(details.st_mode):
                raise ValueError(f"materialized OCI path has a nondirectory parent: {path}")
            resolved.append(part)
        return destination.joinpath(*resolved)

    def forget(path: str) -> None:
        prefix = path + "/"
        for existing in list(attributes):
            if existing == path or existing.startswith(prefix):
                del attributes[existing]

    def remove_target(target: Path) -> None:
        try:
            details = target.lstat()
        except FileNotFoundError:
            return
        if stat.S_ISDIR(details.st_mode):
            shutil.rmtree(target)
        else:
            target.unlink()

    def remove(path: str, children_only: bool = False) -> None:
        target = candidate(path, follow_final=children_only)
        logical_path = target.relative_to(destination).as_posix()
        try:
            details = target.lstat()
        except FileNotFoundError:
            details = None
        if children_only and details is not None and stat.S_ISDIR(details.st_mode):
            for child in list(target.iterdir()):
                remove(child.relative_to(destination).as_posix())
            return
        forget(path)
        forget(logical_path)
        remove_target(target)

    for index, (descriptor, diff_id) in enumerate(zip(inspection["layer_descriptors"], inspection["diff_ids"], strict=True)):
        layer = {"descriptor": descriptor, "diff_id": diff_id, "index": index}
        operations, _ = _scan_layer(store, layer, index, materialization=True)
        wanted = {
            operation["_content"]["member"]: {"digest": operation["digest"], "size": operation["size"]}
            for operation in operations if operation["type"] == "file"
        }
        _, retrieved = _scan_layer(store, layer, index, wanted, materialization=True)
        for operation in operations:
            if operation["type"] == "whiteout":
                remove(operation["path"])
            elif operation["type"] == "opaque":
                remove(operation["path"], children_only=True)
        for operation in operations:
            kind = operation["type"]
            if kind in {"whiteout", "opaque"}:
                continue
            path = operation["path"]
            target = candidate(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            if kind == "directory":
                try:
                    details = target.lstat()
                except FileNotFoundError:
                    details = None
                if details is None or not stat.S_ISDIR(details.st_mode):
                    remove(path)
                    target.mkdir()
            else:
                remove(path)
                if kind == "file":
                    content = retrieved[operation["_content"]["member"]]
                    if content is None:
                        raise ValueError(f"missing materialized file content for {path}")
                    with target.open("xb") as output:
                        output.write(content)
                elif kind == "symlink":
                    target.symlink_to(operation["_materialize_target"])
                elif kind == "hardlink":
                    source = candidate(operation["target"])
                    if not stat.S_ISREG(source.lstat().st_mode):
                        raise ValueError(f"materialized hardlink target is not a regular file: {operation['target']}")
                    source_path = source.relative_to(destination).as_posix()
                    source_operation = attributes.get(source_path)
                    if source_operation is None or any(source_operation[key] != operation[key] for key in ("uid", "gid")):
                        raise ValueError(f"cannot preserve materialized hardlink ownership for {path}: source and link uid/gid differ")
                    os.link(source, target)
                else:
                    raise ValueError(f"unsupported materialized OCI entry type: {kind}")
            attributes[path] = operation

    ordered = sorted(attributes, key=lambda value: len(PurePosixPath(value).parts), reverse=True)
    for path in ordered:
        operation = attributes[path]
        target = candidate(path)
        uid, gid = operation["uid"], operation["gid"]
        try:
            details = target.lstat()
            if uid < 0 or gid < 0:
                raise ValueError("negative uid/gid")
            if (details.st_uid, details.st_gid) != (uid, gid):
                os.chown(target, uid, gid, follow_symlinks=False)
            details = target.lstat()
        except (OSError, OverflowError, ValueError) as error:
            raise ValueError(f"cannot preserve materialized OCI ownership for {path} ({uid}:{gid}): {error}") from error
        if (details.st_uid, details.st_gid) != (uid, gid):
            raise ValueError(f"cannot preserve materialized OCI ownership for {path}: found {details.st_uid}:{details.st_gid}, expected {uid}:{gid}")
    for path in ordered:
        operation = attributes[path]
        if operation["type"] != "symlink":
            os.chmod(candidate(path), operation["mode"], follow_symlinks=False)


def _docker_healthcheck_instruction(healthcheck: Mapping[str, Any]) -> str:
    test = healthcheck.get("Test") or ["NONE"]
    if test == ["NONE"]:
        return "HEALTHCHECK NONE"
    options = []
    for name, flag in (("Interval", "--interval"), ("Timeout", "--timeout"), ("StartPeriod", "--start-period"), ("StartInterval", "--start-interval")):
        if healthcheck.get(name) is not None:
            options.append(f"{flag}={healthcheck[name]}ns")
    if healthcheck.get("Retries") is not None:
        options.append(f"--retries={healthcheck['Retries']}")
    if not isinstance(test, list) or not test:
        raise ValueError("invalid OCI healthcheck Test")
    if test[0] == "CMD-SHELL" and len(test) == 2 and isinstance(test[1], str):
        command = test[1]
    elif test[0] == "CMD" and len(test) >= 2:
        command = json.dumps(test[1:], separators=(",", ":"))
    else:
        raise ValueError(f"unsupported OCI healthcheck Test form: {test!r}")
    return "HEALTHCHECK " + " ".join([*options, "CMD", command])


def _docker_config_instructions(config: Mapping[str, Any]) -> list[str]:
    runtime = config.get("config") or {}
    instructions = []
    for item in runtime.get("Env") or []:
        instructions.append(f"ENV {shlex.join([item])}")
    for key, value in sorted((runtime.get("Labels") or {}).items()):
        instructions.append(f"LABEL {shlex.join([f'{key}={value}'])}")
    if runtime.get("WorkingDir"):
        instructions.append(f"WORKDIR {runtime['WorkingDir']}")
    if runtime.get("User"):
        instructions.append(f"USER {runtime['User']}")
    for port in sorted(runtime.get("ExposedPorts") or {}):
        instructions.append(f"EXPOSE {port}")
    if runtime.get("Volumes"):
        instructions.append("VOLUME " + json.dumps(sorted(runtime["Volumes"]), separators=(",", ":")))
    if runtime.get("StopSignal"):
        instructions.append(f"STOPSIGNAL {runtime['StopSignal']}")
    if runtime.get("Shell") is not None:
        instructions.append("SHELL " + json.dumps(runtime["Shell"], separators=(",", ":")))
    healthcheck = runtime.get("Healthcheck")
    if healthcheck:
        instructions.append(_docker_healthcheck_instruction(healthcheck))
    if runtime.get("Entrypoint") is not None:
        instructions.append("ENTRYPOINT " + json.dumps(runtime["Entrypoint"], separators=(",", ":")))
    if runtime.get("Cmd") is not None:
        instructions.append("CMD " + json.dumps(runtime["Cmd"], separators=(",", ":")))
    for declaration in runtime.get("OnBuild") or []:
        if "\n" in declaration or "\r" in declaration:
            raise ValueError("unsupported multiline ONBUILD declaration in OCI config")
        tokens = declaration.lstrip().split(None, 1)
        if not tokens or tokens[0].upper() in {"FROM", "ONBUILD"}:
            raise ValueError(f"unsupported inherited ONBUILD declaration in OCI config: {declaration}")
        instructions.append(declaration)
    return instructions


def _docker_onbuild_external_references(text: str, build_args: Mapping[str, str], config: Mapping[str, Any], stage_offset: int | None = None) -> list[str]:
    runtime = config.get("config") or {}
    declarations = []
    for declaration in runtime.get("OnBuild") or []:
        if "\n" in declaration or "\r" in declaration:
            raise ValueError("unsupported multiline ONBUILD declaration in OCI config")
        tokens = declaration.lstrip().split(None, 1)
        if not tokens or tokens[0].upper() in {"FROM", "ONBUILD"}:
            raise ValueError(f"unsupported inherited ONBUILD declaration in OCI config: {declaration}")
        declarations.append(declaration)
    if not declarations:
        return []
    stages = docker_stages(text, build_args, require_resolved=True)
    aliases = {
        stage["alias"].lower()
        for stage in stages
        if stage["alias"] is not None and stage_offset is not None and stage["offset"] <= stage_offset
    }
    prefix = text[:stages[0]["offset"]] if stages else ""
    synthetic = prefix + "FROM scratch\n" + "\n".join(declarations) + "\n"
    references = docker_external_image_references(synthetic, build_args, include_syntax=False)
    return [reference for reference in references if reference.lower() not in aliases]


def _prove_local_base_layouts(
    *,
    definition: Path,
    build_args: Mapping[str, str] | None,
    local_base_layouts: Mapping[str, Path] | None,
    docker: str,
    cwd: Path,
    evidence_root: Path,
    execution_id: str,
    acceptance_run_id: str,
    parent_execution_id: str | None,
    environment: dict[str, str],
    runtime_identity: dict[str, Any],
    source_commit: str | None,
    source_tree_digest: str | None,
    definition_text: str | None = None,
    sealed_root: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    text = definition.read_text() if definition_text is None else definition_text
    syntax_references = [build_args["BUILDKIT_SYNTAX"]] if build_args and "BUILDKIT_SYNTAX" in build_args else docker_syntax_references(text)
    direct_references = docker_external_image_references(text, build_args, include_syntax=False)
    stages = docker_stages(text, build_args, require_resolved=True)
    direct_set = set(direct_references)
    syntax_set = set(syntax_references)
    references = list(dict.fromkeys([*syntax_references, *direct_references]))
    if sealed_root is None:
        sealed_root = evidence_root / f"{hashlib.sha256(execution_id.encode()).hexdigest()[:24]}.sealed-build-inputs"
    sealed_root.mkdir(parents=True, exist_ok=True)
    supplied = dict(local_base_layouts or {})
    inspections = {}
    onbuild_parents = {reference: set() for reference in references}
    recursive = set()
    queue = list(references)
    processed = set()
    while queue:
        reference = queue.pop(0)
        if reference in processed:
            continue
        if reference not in supplied:
            raise ValueError(f"local base layout coverage mismatch: recursive ONBUILD proof is missing {reference}; supplied={sorted(supplied)}")
        if reference not in inspections:
            layout = Path(supplied[reference]).resolve(strict=True)
            layout_digest, _ = _tree_identity(layout)
            inspection = inspect_oci_layout(layout)
            inspections[reference] = (layout, layout_digest, inspection)
        processed.add(reference)
        if reference not in direct_set and reference not in recursive:
            continue
        parent_offsets = [stage["offset"] for stage in stages if stage["base"] is None and stage["image"] == reference]
        for parent_offset in parent_offsets or [None]:
            for child in _docker_onbuild_external_references(text, build_args or {}, inspections[reference][2]["config"], parent_offset):
                onbuild_parents.setdefault(child, set()).add(reference)
                if child not in references:
                    references.append(child)
                newly_recursive = child not in recursive
                recursive.add(child)
                if newly_recursive and child not in direct_set:
                    processed.discard(child)
                queue.append(child)
    if set(supplied) != set(inspections):
        raise ValueError(f"local base layout coverage mismatch: required={references}, supplied={sorted(supplied)}")

    records = []
    executions = {}
    for index, reference in enumerate(references):
        layout, layout_digest, inspection = inspections[reference]
        inspection = inspect_oci_layout(layout, execution_context={
            "evidence_root": evidence_root,
            "execution_id": f"{execution_id}-base-{index}-layout",
            "acceptance_run_id": acceptance_run_id,
            "parent_execution_id": parent_execution_id,
            "environment": environment,
            "source_commit": source_commit,
            "source_tree_digest": source_tree_digest,
        })
        inspect_execution, evidence, output, _ = _invoke(
            [docker, "image", "inspect", "--format", "{{json .}}", reference],
            cwd=cwd,
            evidence_root=evidence_root,
            execution_id=f"{execution_id}-base-{index}-inspect",
            acceptance_run_id=acceptance_run_id,
            parent_execution_id=parent_execution_id,
            environment=environment,
            source_commit=source_commit,
            source_tree_digest=source_tree_digest,
            runtime_identity=runtime_identity,
            require_success=True,
        )
        local = _json_output(output, f"local Docker base {reference}")
        source_index_path = layout.parent / "source-index.json"
        source_index_digest = file_digest(source_index_path) if source_index_path.is_file() else None
        inspection_identity = {**inspection, "source_index_digest": source_index_digest}
        if not isinstance(local, dict) or not _docker_base_inspection_matches(reference, local, inspection_identity):
            raise ValueError(f"local Docker base identity mismatch for {reference}")
        build_reference = reference
        build_rootfs = sealed_root / f"base-{index}-rootfs"
        needs_context = reference in direct_set or reference in recursive
        frontend_pin_execution = None
        if _docker_digest_reference(reference) is None:
            frontend_pin_execution, _, _, _ = _invoke(
                [docker, "tag", inspection["config_digest"], build_reference],
                cwd=cwd,
                evidence_root=evidence_root,
                execution_id=f"{execution_id}-base-{index}-frontend-pin",
                acceptance_run_id=acceptance_run_id,
                parent_execution_id=parent_execution_id,
                environment=environment,
                source_commit=source_commit,
                source_tree_digest=source_tree_digest,
                runtime_identity=runtime_identity,
                require_success=True,
            )
            executions[f"base_frontend_pin_{index}"] = frontend_pin_execution
        if needs_context and _docker_digest_reference(reference) is None:
            _materialize_oci_rootfs(layout, inspection, build_rootfs)
            build_rootfs_digest, build_rootfs_entries = _tree_identity(build_rootfs, image_root=True)
        else:
            build_rootfs_digest, build_rootfs_entries = None, None
        loader_cache = inspection.get("loader_cache")
        if loader_cache is not None:
            executions[f"base_loader_cache_{index}"] = loader_cache["execution"]
        executions[f"base_inspect_{index}"] = inspect_execution
        records.append({
            "reference": reference,
            "proof_origin": "onbuild" if reference in recursive else "definition",
            "onbuild_parents": sorted(onbuild_parents.get(reference, set())),
            "build_reference": build_reference,
            "build_context": None,
            "build_rootfs_path": str(build_rootfs) if needs_context and _docker_digest_reference(reference) is None else None,
            "build_rootfs_digest": build_rootfs_digest,
            "build_rootfs_entries": build_rootfs_entries,
            "frontend": reference in syntax_set,
            "frontend_pin_execution": frontend_pin_execution,
            "config": inspection["config"],
            "oci_layout_path": str(layout),
            "oci_layout_digest": layout_digest,
            "image_manifest_digest": inspection["manifest_digest"],
            "oci_index_digest": inspection["index_digest"],
            "source_index_path": str(source_index_path) if source_index_digest is not None else None,
            "source_index_digest": source_index_digest,
            "image_config_digest": inspection["config_digest"],
            "diff_ids": inspection["diff_ids"],
            "loader_cache_present": inspection["loader_cache_present"],
            "loader_cache": loader_cache,
            "local_inspection": local,
            "inspection_execution": inspect_execution,
            "inspection_stdout_path": evidence["terminal"]["stdout_path"],
            "inspection_stdout_digest": evidence["terminal"]["stdout_digest"],
        })
    return records, executions


def _inspect_frontend_alias(
    *,
    entry: Mapping[str, Any],
    index: int,
    docker: str,
    cwd: Path,
    evidence_root: Path,
    execution_id: str,
    acceptance_run_id: str,
    environment: dict[str, str],
    runtime_identity: dict[str, Any],
    source_commit: str | None,
    source_tree_digest: str | None,
) -> dict[str, Any]:
    execution, evidence, output, _ = _invoke(
        [docker, "image", "inspect", "--format", "{{json .}}", entry["build_reference"]],
        cwd=cwd,
        evidence_root=evidence_root,
        execution_id=f"{execution_id}-base-{index}-frontend-inspect",
        acceptance_run_id=acceptance_run_id,
        parent_execution_id=execution_id,
        environment=environment,
        source_commit=source_commit,
        source_tree_digest=source_tree_digest,
        runtime_identity=runtime_identity,
        require_success=True,
    )
    local = _json_output(output, f"post-build frontend alias {entry['build_reference']}")
    if not isinstance(local, dict) or not _docker_base_inspection_matches(entry["build_reference"], local, entry):
        raise ValueError(f"post-build frontend alias identity mismatch for {entry['build_reference']}")
    return {
        "execution": execution,
        "stdout_path": evidence["terminal"]["stdout_path"],
        "stdout_digest": evidence["terminal"]["stdout_digest"],
        "local_inspection": local,
    }


def _verify_frontend_tag_events(
    *,
    entry: Mapping[str, Any],
    index: int,
    docker: str,
    cwd: Path,
    evidence_root: Path,
    execution_id: str,
    acceptance_run_id: str,
    environment: dict[str, str],
    runtime_identity: dict[str, Any],
    source_commit: str | None,
    source_tree_digest: str | None,
    build_execution: Mapping[str, Any],
) -> dict[str, Any]:
    def timestamp(value: int) -> str:
        return f"{value // 1_000_000_000}.{value % 1_000_000_000:09d}"

    pin_invocation = json.loads(Path(entry["frontend_pin_execution"]["invocation_path"]).read_text())
    execution, evidence, output, _ = _invoke(
        [
            docker, "events", "--since", timestamp(pin_invocation["started_wall_ns"]),
            "--until", timestamp(build_execution["terminal"]["ended_wall_ns"]),
            "--filter", "type=image", "--filter", "event=tag", "--format", "{{json .}}",
        ],
        cwd=cwd,
        evidence_root=evidence_root,
        execution_id=f"{execution_id}-base-{index}-frontend-events",
        acceptance_run_id=acceptance_run_id,
        parent_execution_id=execution_id,
        environment=environment,
        source_commit=source_commit,
        source_tree_digest=source_tree_digest,
        runtime_identity=runtime_identity,
        require_success=True,
    )
    events = [json.loads(line) for line in output.splitlines()]
    matching = [
        event for event in events
        if isinstance(event, dict)
        and (event.get("Actor") or {}).get("Attributes", {}).get("name") in {entry["build_reference"], entry["build_reference"] + ":latest"}
    ]
    if len(matching) != 1 or matching[0].get("Action") != "tag" or (matching[0].get("Actor") or {}).get("ID") != entry["image_config_digest"]:
        raise ValueError(f"generated frontend alias was retagged during the build: {entry['build_reference']}")
    return {
        "execution": execution,
        "stdout_path": evidence["terminal"]["stdout_path"],
        "stdout_digest": evidence["terminal"]["stdout_digest"],
        "events": matching,
    }


def _verify_local_builder(
    *,
    docker: str,
    builder: str | None,
    cwd: Path,
    evidence_root: Path,
    execution_id: str,
    acceptance_run_id: str,
    parent_execution_id: str | None,
    environment: dict[str, str],
    runtime_identity: dict[str, Any],
    source_commit: str | None,
    source_tree_digest: str | None,
) -> tuple[dict[str, Any], str]:
    if builder is not None and not builder:
        raise ValueError("buildx builder must be nonempty")
    execution, _, output, _ = _invoke(
        [docker, "buildx", "inspect", *([builder] if builder is not None else [])],
        cwd=cwd,
        evidence_root=evidence_root,
        execution_id=f"{execution_id}-builder-inspect",
        acceptance_run_id=acceptance_run_id,
        parent_execution_id=parent_execution_id,
        environment=environment,
        source_commit=source_commit,
        source_tree_digest=source_tree_digest,
        runtime_identity=runtime_identity,
        require_success=True,
    )
    inspection = output.decode("utf-8", errors="strict")
    name = re.search(r"(?m)^Name:\s*(\S+)\s*$", inspection)
    if name is None:
        raise ValueError("buildx inspection did not identify the effective builder")
    if re.search(r"(?m)^Driver:\s*docker\s*$", inspection) is None:
        raise ValueError(f"buildx builder {name.group(1)} does not use the verified local docker driver")
    return execution, name.group(1)


def _new_sealed_memfd(name: str) -> int:
    descriptor = _LIBC.memfd_create(name.encode(), _MEMFD_ALLOW_SEALING)
    if descriptor < 0:
        error_number = ctypes.get_errno()
        raise OSError(error_number, f"cannot create sealed memfd {name}: {os.strerror(error_number)}")
    return descriptor


def _seal_memfd(descriptor: int) -> None:
    fcntl.fcntl(descriptor, _F_ADD_SEALS, _REQUIRED_SEALS)
    seals = fcntl.fcntl(descriptor, _F_GET_SEALS)
    if seals & _REQUIRED_SEALS != _REQUIRED_SEALS:
        raise ValueError(f"cannot establish memfd write seals: {seals}")


def _memfd_digest(descriptor: int) -> str:
    digest = hashlib.sha256()
    offset = 0
    while True:
        chunk = os.pread(descriptor, 1024 * 1024, offset)
        if not chunk:
            break
        digest.update(chunk)
        offset += len(chunk)
    return "sha256:" + digest.hexdigest()


def _copy_memfd_to_path(descriptor: int, path: Path) -> None:
    offset = 0
    with path.open("xb") as output:
        while True:
            chunk = os.pread(descriptor, 1024 * 1024, offset)
            if not chunk:
                break
            output.write(chunk)
            offset += len(chunk)


def _sealed_context_tar_filter(member: tarfile.TarInfo, destination: str) -> tarfile.TarInfo:
    filtered = tarfile.tar_filter(member, destination)
    filtered.mode = member.mode
    return filtered


def _sealed_context_archive(context: Path, expected_entries: list[dict[str, Any]], archive_path: Path) -> tuple[int, str, list[dict[str, Any]]]:
    descriptor = _new_sealed_memfd("rocm-build-context")
    try:
        hardlink_targets = {
            path: entry["hardlink_group"][0]
            for entry in expected_entries if entry["type"] == "file" and "hardlink_group" in entry
            for path in entry["hardlink_group"]
        }
        with os.fdopen(descriptor, "w+b", closefd=False) as stream:
            with tarfile.open(fileobj=stream, mode="w", format=tarfile.PAX_FORMAT) as archive:
                for entry in sorted(expected_entries, key=lambda item: item["path"]):
                    path = entry["path"]
                    member = tarfile.TarInfo(path)
                    member.mode = entry["mode"]
                    member.uid = entry["uid"]
                    member.gid = entry["gid"]
                    member.mtime = entry["mtime_ns"] // 1_000_000_000
                    if entry["type"] == "directory":
                        member.type = tarfile.DIRTYPE
                        archive.addfile(member)
                    elif entry["type"] == "symlink":
                        member.type = tarfile.SYMTYPE
                        member.linkname = entry["target"]
                        archive.addfile(member)
                    elif entry["type"] == "file" and path in hardlink_targets and hardlink_targets[path] != path:
                        member.type = tarfile.LNKTYPE
                        member.linkname = hardlink_targets[path]
                        archive.addfile(member)
                    elif entry["type"] == "file":
                        content = context.joinpath(*path.split("/")).read_bytes()
                        if "sha256:" + hashlib.sha256(content).hexdigest() != entry["digest"] or len(content) != entry["size"]:
                            raise ValueError(f"sealed build context file changed while creating its archive: {path}")
                        member.size = len(content)
                        archive.addfile(member, io.BytesIO(content))
                    else:
                        raise ValueError(f"unsupported sealed build context entry type: {entry['type']}")
        _seal_memfd(descriptor)
        digest = _memfd_digest(descriptor)
        os.lseek(descriptor, 0, os.SEEK_SET)
        with tempfile.TemporaryDirectory(prefix="rocm-context-archive-") as temporary:
            extracted = Path(temporary) / "context"
            extracted.mkdir()
            with os.fdopen(os.dup(descriptor), "rb") as stream:
                with tarfile.open(fileobj=stream, mode="r") as archive:
                    archive.extractall(extracted, filter=_sealed_context_tar_filter)
            _, archive_entries = _tree_identity(extracted)
        stable = lambda entries: [{key: value for key, value in entry.items() if key != "mtime_ns"} for entry in entries]
        if stable(archive_entries) != stable(expected_entries):
            raise ValueError("sealed build context archive identity mismatch")
        _copy_memfd_to_path(descriptor, archive_path)
        if file_digest(archive_path) != digest:
            raise ValueError("sealed build context archive digest mismatch")
        return descriptor, digest, archive_entries
    except Exception:
        os.close(descriptor)
        raise


@contextmanager
def _immutable_build_delivery(
    context: Path,
    context_entries: list[dict[str, Any]],
    definition: Path,
    definition_text: str,
    sealed_root: Path,
):
    archive_path = sealed_root / "context.tar"
    archive_descriptor = None
    definition_descriptor = None
    server = None
    thread = None
    try:
        archive_descriptor, archive_digest, archive_entries = _sealed_context_archive(context, context_entries, archive_path)
        definition_descriptor = _new_sealed_memfd("rocm-build-definition")
        try:
            with os.fdopen(definition_descriptor, "wb", closefd=False) as stream:
                stream.write(definition_text.encode())
            _seal_memfd(definition_descriptor)
        except Exception:
            os.close(definition_descriptor)
            definition_descriptor = None
            raise
        if _memfd_digest(definition_descriptor) != file_digest(definition):
            raise ValueError("sealed build definition memfd identity mismatch")
        archive_request = "/context.tar"
        definition_request = "/definition.Dockerfile"
        requests = []
        definition_requests = []

        class Handler(http.server.SimpleHTTPRequestHandler):
            def translate_path(self, path):
                if path == archive_request:
                    return f"/proc/{os.getpid()}/fd/{archive_descriptor}"
                if path == definition_request:
                    return f"/proc/{os.getpid()}/fd/{definition_descriptor}"
                return "/nonexistent-rocm-build-input"

            def do_GET(self):
                if self.path == archive_request:
                    requests.append(self.path)
                elif self.path == definition_request:
                    definition_requests.append(self.path)
                super().do_GET()

            def end_headers(self):
                self.send_header("Cache-Control", "no-store, must-revalidate")
                self.send_header("Pragma", "no-cache")
                self.send_header("Expires", "0")
                super().end_headers()

            def log_message(self, _format, *args):
                return

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{server.server_port}"
        yield {
            "build_definition_argument": base_url + definition_request + "#" + file_digest(definition),
            "build_context_argument": base_url + archive_request + "#" + archive_digest,
            "sealed_context_archive_path": str(archive_path),
            "sealed_context_archive_digest": archive_digest,
            "sealed_context_archive_entries": archive_entries,
            "context_requests": requests,
            "definition_requests": definition_requests,
        }
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
        if thread is not None:
            thread.join()
        if archive_descriptor is not None:
            os.close(archive_descriptor)
        if definition_descriptor is not None:
            os.close(definition_descriptor)


def build_image(
    *,
    context_path: Path,
    definition_path: Path,
    output_archive: Path,
    output_layout: Path,
    evidence_root: Path,
    execution_id: str,
    acceptance_run_id: str,
    parent_execution_id: str | None = None,
    environment: Mapping[str, str] | None = None,
    docker: str = "docker",
    builder: str | None = None,
    image_reference: str | None = None,
    build_args: Mapping[str, str] | None = None,
    local_base_layouts: Mapping[str, Path] | None = None,
    target: str | None = None,
    platform: str | None = None,
    cwd: Path | None = None,
    source_commit: str | None = None,
    source_tree_digest: str | None = None,
) -> dict[str, Any]:
    """Build a physical OCI archive/layout without pulls or build networking."""
    context = Path(context_path).resolve(strict=True)
    definition = Path(definition_path).resolve(strict=True)
    if not context.is_dir() or not definition.is_file():
        raise ValueError("context_path must be a directory and definition_path a regular file")
    evidence_root = Path(evidence_root).resolve(strict=False)
    evidence_root.mkdir(parents=True, exist_ok=True)
    archive = _require_new_output(Path(output_archive), "output_archive")
    layout = _require_new_output(Path(output_layout), "output_layout")
    cwd = Path(cwd).resolve(strict=True) if cwd is not None else context
    environment_map = _docker_environment(environment)
    docker = str(resolve_executable(docker, cwd, environment_map))
    image_reference = image_reference or f"deepstream-rocm-evidence:{_slug(execution_id)}-{uuid.uuid4().hex}"
    definition_bytes = definition.read_bytes()
    definition_digest = "sha256:" + hashlib.sha256(definition_bytes).hexdigest()
    definition_text = definition_bytes.decode()
    docker_external_image_references(definition_text, build_args)
    context_digest, context_entries = _tree_identity(context)
    sealed_root, sealed_context = _seal_build_context(context, evidence_root, execution_id)
    sealed_context_digest, sealed_context_entries = _tree_identity(sealed_context)
    if sealed_context_digest != context_digest or sealed_context_entries != context_entries:
        raise ValueError("source context changed while sealing Docker build inputs")
    runtime_identity, runtime_executions = _runtime_identity(
        docker,
        buildx=True,
        cwd=cwd,
        evidence_root=evidence_root,
        execution_id=execution_id,
        acceptance_run_id=acceptance_run_id,
        parent_execution_id=parent_execution_id,
        environment=environment_map,
        source_commit=source_commit,
        source_tree_digest=source_tree_digest,
    )
    builder_execution, effective_builder = _verify_local_builder(
        docker=docker,
        builder=builder,
        cwd=cwd,
        evidence_root=evidence_root,
        execution_id=execution_id,
        acceptance_run_id=acceptance_run_id,
        parent_execution_id=parent_execution_id,
        environment=environment_map,
        runtime_identity=runtime_identity,
        source_commit=source_commit,
        source_tree_digest=source_tree_digest,
    )
    runtime_executions["builder_inspect"] = builder_execution
    local_base_inputs, base_executions = _prove_local_base_layouts(
        definition=definition,
        build_args=build_args,
        local_base_layouts=local_base_layouts,
        docker=docker,
        cwd=cwd,
        evidence_root=evidence_root,
        execution_id=execution_id,
        acceptance_run_id=acceptance_run_id,
        parent_execution_id=parent_execution_id,
        environment=environment_map,
        runtime_identity=runtime_identity,
        source_commit=source_commit,
        source_tree_digest=source_tree_digest,
        definition_text=definition_text,
        sealed_root=sealed_root,
    )
    runtime_executions.update(base_executions)
    target_stage = docker_target_stage(definition_text, build_args, target)
    sealed_definition_text, sealed_build_args = docker_pin_build_definition(definition_text, build_args, local_base_inputs, execution_id)
    sealed_definition = sealed_root / "definition.Dockerfile"
    sealed_definition.write_bytes(sealed_definition_text.encode())
    sealed_definition_digest = file_digest(sealed_definition)
    argv = [
        docker, "buildx", "build", "--network=none", "--pull=false",
        "--output", f"type=oci,dest={archive}", "--tag", image_reference,
        "--file", str(sealed_definition), "--provenance=false", "--progress=plain",
    ]
    if builder is not None:
        argv.extend(["--builder", builder])
    for entry in local_base_inputs:
        if entry["build_context"] is not None:
            argv.extend(["--build-context", entry["build_context"]])
    for key, value in sorted(sealed_build_args.items()):
        if not key or not isinstance(value, str):
            raise ValueError("build args require nonempty names and string values")
        argv.extend(["--build-arg", f"{key}={value}"])
    if target is not None:
        argv.extend(["--target", target])
    if platform is not None:
        argv.extend(["--platform", platform])
    with _immutable_build_delivery(sealed_context, sealed_context_entries, sealed_definition, sealed_definition_text, sealed_root) as delivery:
        argv[argv.index("--file") + 1] = delivery["build_definition_argument"]
        argv.append(delivery["build_context_argument"])
        build_execution, build_evidence, _, build_stderr = _invoke(
            argv,
            cwd=cwd,
            evidence_root=evidence_root,
            execution_id=execution_id,
            acceptance_run_id=acceptance_run_id,
            parent_execution_id=parent_execution_id,
            environment=environment_map,
            source_commit=source_commit,
            source_tree_digest=source_tree_digest,
            runtime_identity=runtime_identity,
            require_success=False,
        )
        expected_request = "/context.tar"
        if delivery["context_requests"] not in ([], [expected_request]):
            raise ValueError(f"immutable build context request census mismatch: {delivery['context_requests']}")
        expected_definition_request = "/definition.Dockerfile"
        if delivery["definition_requests"] != [expected_definition_request]:
            raise ValueError(f"immutable build definition request census mismatch: {delivery['definition_requests']} != {[expected_definition_request]}")
    if build_execution["exit_code"] != 0:
        raise RuntimeError(
            f"OCI build {execution_id} failed with exit {build_execution['exit_code']}; "
            f"stderr is bound by {build_execution['terminal_path']}: {build_stderr.decode('utf-8', errors='replace')[-4000:]}"
        )
    for index, entry in enumerate(local_base_inputs):
        if entry["build_context"] is not None and _tree_identity(Path(entry["build_rootfs_path"]), image_root=True)[0] != entry["build_rootfs_digest"]:
            raise ValueError(f"sealed build rootfs changed during the build: {entry['build_rootfs_path']}")
        entry["frontend_inspection"] = _inspect_frontend_alias(
            entry=entry, index=index, docker=docker, cwd=cwd, evidence_root=evidence_root,
            execution_id=execution_id, acceptance_run_id=acceptance_run_id, environment=environment_map,
            runtime_identity=runtime_identity, source_commit=source_commit, source_tree_digest=source_tree_digest,
        )
        runtime_executions[f"base_frontend_inspect_{index}"] = entry["frontend_inspection"]["execution"]
        if entry["frontend_pin_execution"] is not None:
            entry["frontend_events"] = _verify_frontend_tag_events(
                entry=entry, index=index, docker=docker, cwd=cwd, evidence_root=evidence_root,
                execution_id=execution_id, acceptance_run_id=acceptance_run_id, environment=environment_map,
                runtime_identity=runtime_identity, source_commit=source_commit, source_tree_digest=source_tree_digest,
                build_execution=build_evidence,
            )
            runtime_executions[f"base_frontend_events_{index}"] = entry["frontend_events"]["execution"]
        else:
            entry["frontend_events"] = None
    if _tree_identity(context)[0] != context_digest or file_digest(definition) != definition_digest:
        raise ValueError("OCI build context or definition changed during the build")
    if _tree_identity(sealed_context)[0] != sealed_context_digest or file_digest(sealed_definition) != sealed_definition_digest:
        raise ValueError("sealed OCI build inputs changed during the build")
    archive_digest = file_digest(archive)
    _extract_oci_archive(archive, layout)
    inspection = inspect_oci_layout(layout, execution_context={
        "evidence_root": evidence_root,
        "execution_id": f"{execution_id}-loader-cache",
        "acceptance_run_id": acceptance_run_id,
        "parent_execution_id": execution_id,
        "environment": environment_map,
        "source_commit": source_commit,
        "source_tree_digest": source_tree_digest,
    })
    layout_digest, _ = _tree_identity(layout)
    references = _image_reference_annotations(inspection)
    if references and image_reference not in references:
        raise ValueError(f"OCI output reference annotations do not include {image_reference}")

    inspection_document = _write_record(
        _evidence_path(evidence_root, execution_id, "oci-inspection"),
        {
            "schema_version": _OCI_RUNTIME_SCHEMA_VERSION,
            "record_type": "oci_layout_inspection",
            "execution_id": execution_id,
            "acceptance_run_id": acceptance_run_id,
            "image_reference": image_reference,
            "inspection": inspection,
        },
    )
    inspection_path = _evidence_path(evidence_root, execution_id, "oci-inspection")
    result = {
        "schema_version": _OCI_RUNTIME_SCHEMA_VERSION,
        "record_type": "oci_image_build",
        "execution_id": execution_id,
        "acceptance_run_id": acceptance_run_id,
        "parent_execution_id": parent_execution_id,
        "source_commit": source_commit,
        "source_tree_digest": source_tree_digest,
        "execution": build_execution,
        "runtime_executions": runtime_executions,
        "runtime_identity": runtime_identity,
        "builder": builder,
        "effective_builder": effective_builder,
        "builder_driver": "docker",
        "build_args": dict(sorted((build_args or {}).items())),
        "target": target,
        "target_stage": target_stage,
        "local_base_inputs": local_base_inputs,
        "image_reference": image_reference,
        "image_reference_annotations": references,
        "context_path": str(context),
        "context_digest": context_digest,
        "context_entries": context_entries,
        "sealed_context_path": str(sealed_context),
        "sealed_context_digest": sealed_context_digest,
        "sealed_context_entries": sealed_context_entries,
        "definition_path": str(definition),
        "definition_digest": definition_digest,
        "sealed_definition_path": str(sealed_definition),
        "sealed_definition_digest": sealed_definition_digest,
        "build_definition_argument": delivery["build_definition_argument"],
        "build_context_argument": delivery["build_context_argument"],
        "sealed_context_archive_path": delivery["sealed_context_archive_path"],
        "sealed_context_archive_digest": delivery["sealed_context_archive_digest"],
        "sealed_context_archive_entries": delivery["sealed_context_archive_entries"],
        "context_requests": list(delivery["context_requests"]),
        "definition_requests": list(delivery["definition_requests"]),
        "sealed_build_args": dict(sorted(sealed_build_args.items())),
        "oci_archive_path": str(archive),
        "oci_archive_digest": archive_digest,
        "oci_layout_path": str(layout),
        "oci_layout_digest": layout_digest,
        "oci_index_digest": inspection["index_digest"],
        "image_manifest_digest": inspection["manifest_digest"],
        "image_config_digest": inspection["config_digest"],
        "layer_digests": inspection["layer_digests"],
        "diff_ids": inspection["diff_ids"],
        "oci_inspection_path": str(inspection_path),
        "oci_inspection_digest": file_digest(inspection_path),
        "oci_inspection_record_digest": inspection_document["record_digest"],
        "record_path": str(_evidence_path(evidence_root, execution_id, "oci-build")),
    }
    return _write_record(Path(result["record_path"]), result)


def _container_path(value: str, label: str) -> str:
    path = PurePosixPath(value)
    if value.startswith("//") or not path.is_absolute() or value != path.as_posix() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"{label} must be a canonical absolute container path: {value!r}")
    if "," in value or "\0" in value:
        raise ValueError(f"{label} contains an unsupported delimiter")
    return value


def _mount_cache_path_present(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def _remove_mount_cache_path(path: Path) -> None:
    try:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()
    except FileNotFoundError:
        pass


@contextmanager
def _mount_cache_lock(snapshot_root: Path, cache_digest: str):
    snapshot_root.mkdir(parents=True, exist_ok=True)
    lock_path = snapshot_root / f".{cache_digest}.lock"
    descriptor = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        finally:
            os.close(descriptor)


def _validate_file_snapshot_independence(snapshot: Path, original: Path) -> None:
    try:
        details = snapshot.lstat()
        if not stat.S_ISREG(details.st_mode) or details.st_nlink != 1:
            raise ValueError("sealed file snapshot is not an independent regular file")
        descriptor = os.open(snapshot, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            opened = os.fstat(descriptor)
            if not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1 or (opened.st_dev, opened.st_ino) != (details.st_dev, details.st_ino):
                raise ValueError("sealed file snapshot is not an independent regular file")
        finally:
            os.close(descriptor)
        if snapshot.samefile(original):
            raise ValueError("sealed file snapshot aliases the original mutable source")
    except (OSError, ValueError) as error:
        raise ValueError(f"sealed file snapshot is not an independent regular file: {snapshot}") from error


def _validate_directory_snapshot_independence(snapshot: Path, original: Path, entries: list[dict[str, Any]]) -> None:
    try:
        if not snapshot.is_dir() or snapshot.is_symlink() or snapshot.samefile(original):
            raise ValueError("sealed directory snapshot is not independent of the original")
        for entry in entries:
            if entry["type"] != "file":
                continue
            path = snapshot.joinpath(*entry["path"].split("/"))
            details = path.lstat()
            expected_links = len(entry.get("hardlink_group") or [entry["path"]])
            if not stat.S_ISREG(details.st_mode) or details.st_nlink != expected_links:
                raise ValueError(f"sealed directory snapshot has an external hardlink: {path}")
    except (OSError, ValueError) as error:
        raise ValueError(f"sealed directory snapshot is not independent of the original: {snapshot}") from error


def _validate_mount_snapshot(source: Path, original_digest: str, snapshot: Path, identity_path: Path, source_is_directory: bool) -> None:
    if source_is_directory:
        _validate_directory_snapshot_independence(snapshot, source, _tree_identity(snapshot)[1])
    else:
        _validate_file_snapshot_independence(snapshot, source)
    try:
        identity = json.loads(identity_path.read_text())
        sealed_digest = _tree_identity(snapshot)[0] if source_is_directory else file_digest(snapshot)
    except (OSError, ValueError, TypeError) as error:
        raise ValueError(f"sealed mount cache integrity error for {source}") from error
    if identity != {
        "original_source": str(source),
        "original_source_digest": original_digest,
        "sealed_source_digest": sealed_digest,
    }:
        raise ValueError(f"sealed mount snapshot identity mismatch for {source}")


def _write_mount_snapshot_identity(identity_path: Path, identity: dict[str, str]) -> None:
    staging = identity_path.with_name(f".{uuid.uuid4().hex}.json.tmp")
    try:
        with staging.open("w", encoding="utf-8") as stream:
            json.dump(identity, stream, sort_keys=True, separators=(",", ":"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(staging, identity_path)
    finally:
        _remove_mount_cache_path(staging)


def _seal_directory_mounts(mounts: Iterable[Mapping[str, Any]], evidence_root: Path) -> list[Mapping[str, Any]]:
    result = []
    snapshot_root = evidence_root / ".sealed-mounts"
    for mount in mounts or []:
        source = Path(str(mount["source"])).resolve(strict=True)
        source_is_directory = source.is_dir()
        if mount.get("read_only", True) is False or not (source_is_directory or source.is_file()):
            result.append(mount)
            continue
        if source_is_directory and snapshot_root.is_relative_to(source):
            raise ValueError(f"sealed mount destination is inside the source directory: {source}")
        if source_is_directory:
            original_digest = _tree_identity(source)[0]
        else:
            original_digest = file_digest(source)
        cache_digest = hashlib.sha256(original_digest.encode("ascii") + b"\0" + os.fsencode(source)).hexdigest()
        snapshot = snapshot_root / cache_digest if source_is_directory else snapshot_root / f"{cache_digest}.file"
        identity_path = snapshot_root / f"{cache_digest}.json" if source_is_directory else snapshot_root / f"{cache_digest}.file.json"
        with _mount_cache_lock(snapshot_root, cache_digest):
            snapshot_present = _mount_cache_path_present(snapshot)
            identity_present = _mount_cache_path_present(identity_path)
            if snapshot_present != identity_present:
                _remove_mount_cache_path(snapshot)
                _remove_mount_cache_path(identity_path)
                snapshot_present = identity_present = False
            if snapshot_present and identity_present:
                _validate_mount_snapshot(source, original_digest, snapshot, identity_path, source_is_directory)
            else:
                staging = snapshot_root / f".{uuid.uuid4().hex}.tmp"
                published = False
                try:
                    if source_is_directory:
                        _copytree_with_hardlinks(source, staging)
                        sealed_digest = _tree_identity(staging)[0]
                    else:
                        shutil.copy2(source, staging)
                        sealed_digest = file_digest(staging)
                    if sealed_digest != original_digest:
                        raise ValueError(f"sealed mount snapshot identity changed during initial sealing for {source}")
                    staging.rename(snapshot)
                    published = True
                    _write_mount_snapshot_identity(identity_path, {
                        "original_source": str(source),
                        "original_source_digest": original_digest,
                        "sealed_source_digest": sealed_digest,
                    })
                    _validate_mount_snapshot(source, original_digest, snapshot, identity_path, source_is_directory)
                except Exception:
                    if published:
                        _remove_mount_cache_path(snapshot)
                        _remove_mount_cache_path(identity_path)
                    _remove_mount_cache_path(staging)
                    raise
        result.append({
            **mount,
            "source": str(snapshot),
            "original_source": str(source),
            "original_source_digest": original_digest,
            "sealed": True,
        })
    return result


def _validate_sealed_mount_provenance(mount: Mapping[str, Any]) -> None:
    if mount.get("sealed") is not True:
        return
    for field in ("original_source", "original_source_digest"):
        if not isinstance(mount.get(field), str) or not mount[field]:
            raise ValueError(f"sealed mount requires nonempty {field}")


def _normalize_mounts(
    mounts: Iterable[Mapping[str, Any]] | None,
    *,
    force_read_only: bool = False,
) -> list[dict[str, Any]]:
    result = []
    targets = set()
    for mount in mounts or []:
        unknown = set(mount) - {"source", "target", "read_only", "original_source", "original_source_digest", "sealed"}
        if unknown:
            raise ValueError(f"unknown bind mount fields: {sorted(unknown)}")
        _validate_sealed_mount_provenance(mount)
        candidate = Path(str(mount["source"]))
        if mount.get("sealed") is True and "original_source" in mount and candidate.is_file():
            _validate_file_snapshot_independence(candidate, Path(str(mount["original_source"])))
        source = candidate.resolve(strict=True)
        target = _container_path(str(mount["target"]), "bind mount target")
        read_only = mount.get("read_only", True)
        if not isinstance(read_only, bool):
            raise ValueError("bind mount read_only must be boolean")
        if force_read_only and not read_only:
            raise ValueError("host-driver bind mounts must be read-only")
        if target == "/" or target in targets:
            raise ValueError(f"duplicate or root bind mount target {target}")
        if "," in str(source):
            raise ValueError(f"bind mount source contains an unsupported delimiter: {source}")
        targets.add(target)
        if source.is_file():
            source_type = "file"
            source_digest = file_digest(source)
        elif source.is_dir():
            source_type = "directory"
            source_digest, source_entries = _tree_identity(source)
            if mount.get("sealed") is True and "original_source" in mount:
                _validate_directory_snapshot_independence(source, Path(str(mount["original_source"])), source_entries)
        else:
            raise ValueError(f"bind mount source must be a regular file or directory: {source}")
        if mount.get("sealed") is True and source_type == "file" and "original_source" in mount:
            _validate_file_snapshot_independence(source, Path(str(mount["original_source"])))
        result.append({
            **{key: mount[key] for key in ("original_source", "original_source_digest", "sealed") if key in mount},
            "source": str(source),
            "target": target,
            "read_only": read_only,
            "source_type": source_type,
            "source_digest": source_digest,
        })
    return result


def _original_directory_mount_entries_match(original_entries: list[dict[str, Any]], sealed_entries: list[dict[str, Any]], *, original_root: Path, sealed_root: Path) -> bool:
    def root_metadata(root: Path) -> dict[str, Any]:
        details = root.lstat()
        return {
            "mode": stat.S_IMODE(details.st_mode), "uid": details.st_uid, "gid": details.st_gid,
            "size": details.st_size, "mtime_ns": details.st_mtime_ns,
        }

    return root_metadata(original_root) == root_metadata(sealed_root) and original_entries == sealed_entries


def _assert_mounts_unchanged(mounts: Iterable[Mapping[str, Any]]) -> None:
    for mount in mounts:
        _validate_sealed_mount_provenance(mount)
        source = Path(str(mount["source"]))
        source_entries = None
        if mount["source_type"] == "file" and mount.get("sealed") is True and "original_source" in mount:
            _validate_file_snapshot_independence(source, Path(str(mount["original_source"])))
        if mount["source_type"] == "file":
            current = file_digest(source)
        else:
            current, source_entries = _tree_identity(source)
            if mount.get("sealed") is True and "original_source" in mount:
                _validate_directory_snapshot_independence(source, Path(str(mount["original_source"])), source_entries)
        if mount["read_only"] and current != mount["source_digest"]:
            raise ValueError(f"bind mount source changed during container execution: {source}")
        original = mount.get("original_source")
        if original is not None:
            original_path = Path(original)
            if mount["source_type"] == "file":
                unchanged = file_digest(original_path) == mount["original_source_digest"]
            elif mount["read_only"]:
                _, original_entries = _tree_identity(original_path)
                unchanged = mount["original_source_digest"] == current and _original_directory_mount_entries_match(original_entries, source_entries, original_root=original_path, sealed_root=source)
            else:
                original_current, _ = _tree_identity(original_path)
                unchanged = original_current == mount["original_source_digest"]
            if not unchanged:
                raise ValueError(f"original bind mount {mount['source_type']} changed during container execution: {original}")
        if not mount["read_only"]:
            continue


def _device_evidence(name: str, backend: str) -> dict[str, Any]:
    path = Path(name)
    metadata = path.stat()
    source_type = "character-device" if stat.S_ISCHR(metadata.st_mode) else "directory" if stat.S_ISDIR(metadata.st_mode) else "other"
    if source_type == "other":
        raise ValueError(f"unsupported {backend} device path type: {name}")
    entry = {"source": name, "target": name, "source_type": source_type}
    if source_type == "character-device":
        entry["major"] = os.major(metadata.st_rdev)
        entry["minor"] = os.minor(metadata.st_rdev)
    return entry


def _rocm_devices(requested: bool) -> list[dict[str, Any]]:
    if not requested:
        return []
    return [_device_evidence(name, "ROCm") for name in ("/dev/kfd", "/dev/dri")]


def _nvidia_devices(requested: bool) -> list[dict[str, Any]]:
    if not requested:
        return []
    numbered = sorted(
        (path for path in Path("/dev").iterdir() if re.fullmatch(r"nvidia[0-9]+", path.name)),
        key=lambda path: int(path.name.removeprefix("nvidia")),
    )
    if not numbered:
        raise ValueError("no numbered NVIDIA GPU device is available")
    names = ["/dev/nvidiactl", "/dev/nvidia-uvm", *(str(path) for path in numbered)]
    return [_device_evidence(name, "NVIDIA") for name in names]


def _image_environment(config: Mapping[str, Any]) -> dict[str, str]:
    result = {}
    for item in config.get("Env") or []:
        if not isinstance(item, str) or "=" not in item:
            raise ValueError(f"invalid image environment entry {item!r}")
        key, value = item.split("=", 1)
        result[key] = value
    return result


def _string_list(value: Any, label: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"{label} must be an array of strings")
    return list(value)


def _namespace_snapshot(inspection: dict[str, Any]) -> dict[str, Any]:
    host = inspection.get("HostConfig") or {}
    state = inspection.get("State") or {}
    result = {
        "network_mode": host.get("NetworkMode"),
        "pid_mode": host.get("PidMode"),
        "ipc_mode": host.get("IpcMode"),
        "uts_mode": host.get("UTSMode"),
        "userns_mode": host.get("UsernsMode"),
        "cgroupns_mode": host.get("CgroupnsMode"),
        "runtime": host.get("Runtime"),
        "readonly_rootfs": host.get("ReadonlyRootfs"),
        "cap_drop": host.get("CapDrop"),
        "security_opt": host.get("SecurityOpt"),
        "pid": state.get("Pid"),
        "proc_namespaces": None,
        "host_user_namespace": None,
    }
    try:
        result["host_user_namespace"] = os.readlink("/proc/self/ns/user")
    except OSError:
        pass
    pid = state.get("Pid")
    if isinstance(pid, int) and pid > 0:
        namespaces = {}
        errors = {}
        try:
            stat_text = Path(f"/proc/{pid}/stat").read_text()
            fields = stat_text[stat_text.rfind(") ") + 2:].split()
            result["process_start_ticks"] = int(fields[19])
            result["process_argv"] = [
                os.fsdecode(value)
                for value in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
                if value
            ]
            result["process_observed_monotonic_ns"] = time.monotonic_ns()
        except (OSError, IndexError, ValueError) as error:
            errors["process_identity"] = str(error)
        namespace_root = Path(f"/proc/{pid}/ns")
        for name in ("cgroup", "ipc", "mnt", "net", "pid", "pid_for_children", "time", "time_for_children", "user", "uts"):
            try:
                namespaces[name] = os.readlink(namespace_root / name)
            except OSError as error:
                errors[name] = str(error)
        result["proc_namespaces"] = namespaces or None
        if errors:
            result["proc_namespace_errors"] = errors
    return result


def _docker_userns_remapping(docker_info: Mapping[str, Any]) -> bool:
    if docker_info.get("UsernsRemap"):
        return True
    return any(str(option).strip().lower() in {"userns", "name=userns"} for option in docker_info.get("SecurityOptions") or [])


def _verify_userns_confinement(host: Mapping[str, Any], evidence: Mapping[str, Any] | None, daemon_remapping: bool, container_user: str = "") -> None:
    if str(host.get("UsernsMode") or "").strip():
        return
    namespaces = (evidence or {}).get("proc_namespaces") or {}
    actual = namespaces.get("user")
    host_namespace = (evidence or {}).get("host_user_namespace")
    if actual and host_namespace and actual != host_namespace:
        return
    if daemon_remapping:
        return
    user = container_user.split(":", 1)[0]
    if re.fullmatch(r"[0-9]+", user) is not None and int(user) > 0:
        return
    if not actual or not host_namespace:
        raise ValueError("default Docker user namespace lacks actual namespace evidence")
    raise ValueError("default Docker user namespace requires a non-root workload or daemon remapping")


def _verify_inspected_confinement(inspection: dict[str, Any], namespace_evidence: Mapping[str, Any] | None = None, daemon_remapping: bool = False) -> None:
    host = inspection.get("HostConfig") or {}
    if host.get("DeviceRequests"):
        raise ValueError("inspected container has CDI/device requests, which are not permitted")
    if host.get("Tmpfs"):
        raise ValueError("inspected container has tmpfs mounts, which are not permitted")
    if host.get("Privileged") is not False or host.get("CapAdd"):
        raise ValueError("inspected container has privileged mode or added capabilities")
    if host.get("NetworkMode") != "none" or host.get("ReadonlyRootfs") is not True:
        raise ValueError("inspected container does not have network=none and a read-only rootfs")
    for field in ("PidMode", "IpcMode", "UTSMode", "UsernsMode", "CgroupnsMode"):
        value = str(host.get(field) or "").lower()
        if value == "host" or value == "shared" or value.startswith(("container:", "ns:")):
            raise ValueError(f"inspected container has a host/shared namespace mode: {field}={host.get(field)}")
    _verify_userns_confinement(host, namespace_evidence, daemon_remapping, str((inspection.get("Config") or {}).get("User") or ""))
    if "ALL" not in (host.get("CapDrop") or []):
        raise ValueError("inspected container did not drop all capabilities")
    security_options = host.get("SecurityOpt") or []
    if any(str(option).lower().replace(":", "=") == "seccomp=unconfined" for option in security_options):
        raise ValueError("inspected container has seccomp=unconfined")
    if "no-new-privileges" not in security_options:
        raise ValueError("inspected container lacks exact enabled no-new-privileges")


def _verify_cidfile_container_id(cidfile: Path, container_id: str) -> None:
    try:
        cidfile_container_id = cidfile.read_text().strip()
    except OSError as error:
        raise ValueError(f"cannot read OCI cidfile {cidfile}: {error}") from error
    if cidfile_container_id != container_id:
        raise ValueError(f"OCI cidfile container identity mismatch: {cidfile_container_id!r} != {container_id!r}")


def _verify_inspected_container_identity(
    inspection: Mapping[str, Any],
    *,
    container_id: str,
    resolved_image_id: str,
    cidfile: Path,
) -> None:
    if inspection.get("Image") != resolved_image_id:
        raise ValueError(f"inspected container image identity mismatch: {inspection.get('Image')!r} != {resolved_image_id!r}")
    if inspection.get("Id") != container_id:
        raise ValueError(f"inspected container identity mismatch: {inspection.get('Id')!r} != {container_id!r}")
    _verify_cidfile_container_id(cidfile, container_id)


def _inspect_container_on_spawn(
    process: Any,
    *,
    docker: str,
    cidfile: Path,
    resolved_image_id: str,
    evidence_root: Path,
    execution_id: str,
    acceptance_run_id: str,
    environment: dict[str, str],
    source_commit: str | None,
    source_tree_digest: str | None,
    timeout_seconds: float,
    observed: dict[str, Any],
) -> None:
    deadline = time.monotonic() + timeout_seconds
    container_id = None
    while time.monotonic() <= deadline:
        try:
            container_id = cidfile.read_text().strip() or None
        except FileNotFoundError:
            container_id = None
        if container_id:
            break
        if process is not None and process.poll() is not None and time.monotonic() + 0.05 >= deadline:
            break
        time.sleep(0.01)
    if not container_id:
        observed["discovery_error"] = "docker run did not publish a container ID before its inspection deadline"
        return
    observed["container_id"] = container_id
    try:
        record, _, output, _ = _invoke(
            [docker, "container", "inspect", container_id],
            cwd=evidence_root,
            evidence_root=evidence_root,
            execution_id=_unique_execution_id(execution_id, "container-inspect"),
            acceptance_run_id=acceptance_run_id,
            parent_execution_id=execution_id,
            environment=environment,
            source_commit=source_commit,
            source_tree_digest=source_tree_digest,
            require_success=False,
        )
        observed["execution"] = record
        if record["exit_code"] != 0:
            observed["inspect_error"] = f"docker container inspect exited {record['exit_code']}"
            return
        values = _json_output(output, "docker container inspect")
        if not isinstance(values, list) or len(values) != 1 or not isinstance(values[0], dict):
            raise ValueError("docker container inspect did not return exactly one object")
        inspection = values[0]
        observed["inspection"] = inspection
        _verify_inspected_container_identity(
            inspection,
            container_id=container_id,
            resolved_image_id=resolved_image_id,
            cidfile=cidfile,
        )
        observed["namespaces"] = _namespace_snapshot(inspection)
        _verify_inspected_confinement(inspection, observed.get("namespaces"), observed.get("daemon_userns_remapping", False))
        observed["confinement_verified"] = True
    except Exception as error:
        observed["inspect_error"] = f"{type(error).__name__}: {error}"


def _manifest_from_image_inspection(inspection: Mapping[str, Any]) -> str | None:
    descriptor = inspection.get("Descriptor")
    manifest_media_types = {
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.docker.distribution.manifest.v2+json",
    }
    if (
        isinstance(descriptor, dict)
        and descriptor.get("mediaType") in manifest_media_types
        and isinstance(descriptor.get("digest"), str)
    ):
        return descriptor["digest"]
    return None


def _load_oci_descriptors(layout: Path, expected_manifest_digest: str | None, execution_context: dict[str, Any] | None = None, expected_image_id: str | None = None) -> dict[str, Any]:
    return inspect_oci_layout(layout, expected_image_id=expected_image_id, expected_manifest_digest=expected_manifest_digest, execution_context=execution_context)


def _read_docker_archive_entry(source: tarfile.TarFile, image: str) -> dict[str, Any] | None:
    members = {}
    for member in source.getmembers():
        name = _archive_member_name(member.name)
        if name is None:
            if not member.isdir():
                raise ValueError("Docker image archive has a non-directory root member")
            continue
        if name in members:
            raise ValueError(f"duplicate Docker archive member {name}")
        if not member.isfile() and not member.isdir():
            raise ValueError(f"non-regular Docker archive member {name}")
        members[name] = member
    if "manifest.json" not in members:
        return None

    def read(name: Any) -> bytes:
        if not isinstance(name, str):
            raise ValueError("Docker archive member names must be strings")
        member = members.get(name)
        if member is None or not member.isfile():
            raise ValueError(f"missing regular Docker archive member {name}")
        stream = source.extractfile(member)
        if stream is None:
            raise ValueError(f"cannot read Docker archive member {name}")
        with stream:
            content = stream.read()
        if len(content) != member.size:
            raise ValueError(f"truncated Docker archive member {name}")
        return content

    manifest_bytes = read("manifest.json")
    manifest_document = json.loads(manifest_bytes)
    if not isinstance(manifest_document, list) or len(manifest_document) != 1 or not isinstance(manifest_document[0], dict):
        raise ValueError("Docker image archive must contain exactly one image")
    entry = manifest_document[0]
    tags = entry.get("RepoTags")
    if tags is None:
        tags = []
    if not isinstance(tags, list) or any(not isinstance(tag, str) or not tag for tag in tags):
        raise ValueError("Docker archive has invalid repository tags")
    config_bytes = read(entry.get("Config"))
    config = json.loads(config_bytes)
    if not isinstance(config, dict) or config.get("architecture") != "amd64" or config.get("os") != "linux":
        raise ValueError("Docker image archive is not linux/amd64")
    config_digest = "sha256:" + hashlib.sha256(config_bytes).hexdigest()
    if image not in tags and image != config_digest:
        raise ValueError(f"Docker archive does not contain the selected image reference {image}")
    layers = entry.get("Layers")
    if not isinstance(layers, list) or any(not isinstance(layer, str) or not layer for layer in layers):
        raise ValueError("Docker image layers must be an array of member names")
    layer_digests = []
    for layer_name in layers:
        layer_bytes = read(layer_name)
        layer_digests.append("sha256:" + hashlib.sha256(layer_bytes).hexdigest())
    layer_members = [members[layer_name].name for layer_name in layers]
    if config.get("rootfs", {}).get("diff_ids") != layer_digests:
        raise ValueError("Docker image config diff IDs do not match physical layers")
    repository_tags = {}
    if "repositories" in members:
        repositories = json.loads(read("repositories"))
        if not isinstance(repositories, dict):
            raise ValueError("Docker repositories metadata must be an object")
        repository_tags = {
            f"{repository}:{tag}": image_id
            for repository, values in repositories.items()
            if isinstance(values, dict)
            for tag, image_id in values.items()
        }
        if set(repository_tags) != set(tags) or any(not isinstance(image_id, str) or not image_id for image_id in repository_tags.values()):
            raise ValueError("Docker repositories metadata does not cover the manifest tags")
    return {
        "manifest_digest": "sha256:" + hashlib.sha256(manifest_bytes).hexdigest(),
        "entry": entry,
        "config_bytes": config_bytes,
        "config_digest": config_digest,
        "layer_digests": layer_digests,
        "layer_members": layer_members,
        "repository_ids": repository_tags,
    }


def _discard_docker_legacy_blobs(layout: Path, docker_layers: list[str], selected_config: Mapping[str, Any]) -> list[dict[str, Any]]:
    blobs = layout / "blobs" / "sha256"
    index_bytes = (layout / "index.json").read_bytes()
    if len(index_bytes) > 16 * 1024 * 1024:
        raise ValueError("OCI index exceeds the archive-adaptation inspection limit")
    index = json.loads(index_bytes)
    if not isinstance(index, dict) or not isinstance(index.get("manifests"), list):
        raise ValueError("OCI archive index must contain a manifests array")
    pending = list(index["manifests"])
    referenced = set()
    visited = set()
    while pending:
        descriptor = pending.pop()
        if not isinstance(descriptor, dict) or not isinstance(descriptor.get("digest"), str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", descriptor["digest"]):
            raise ValueError("invalid descriptor in OCI archive adaptation")
        digest = descriptor["digest"]
        referenced.add(digest)
        if digest in visited:
            continue
        visited.add(digest)
        if len(visited) > 10000:
            raise ValueError("OCI archive descriptor graph exceeds the adaptation limit")
        media_type = descriptor.get("mediaType")
        if media_type not in {
            "application/vnd.oci.image.index.v1+json",
            "application/vnd.oci.image.manifest.v1+json",
            "application/vnd.docker.distribution.manifest.list.v2+json",
            "application/vnd.docker.distribution.manifest.v2+json",
        }:
            continue
        path = blobs / digest.removeprefix("sha256:")
        if not path.is_file() or path.stat().st_size > 16 * 1024 * 1024:
            raise ValueError(f"missing or oversized OCI descriptor {digest}")
        document = json.loads(path.read_bytes())
        if not isinstance(document, dict):
            raise ValueError(f"OCI descriptor {digest} must contain an object")
        if media_type in {"application/vnd.oci.image.index.v1+json", "application/vnd.docker.distribution.manifest.list.v2+json"}:
            children = document.get("manifests")
            if not isinstance(children, list):
                raise ValueError(f"OCI index {digest} lacks a manifests array")
            pending.extend(children)
        else:
            config = document.get("config")
            layers = document.get("layers")
            if not isinstance(config, dict) or not isinstance(layers, list):
                raise ValueError(f"OCI manifest {digest} lacks config or layers")
            pending.append(config)
            for layer in layers:
                if not isinstance(layer, dict) or not isinstance(layer.get("digest"), str):
                    raise ValueError(f"OCI manifest {digest} has an invalid layer descriptor")
                referenced.add(layer["digest"])
    discarded = []
    legacy_configs = {}
    for path in sorted(blobs.iterdir()):
        if not path.is_file() or not re.fullmatch(r"[0-9a-f]{64}", path.name):
            raise ValueError(f"invalid physical OCI blob name {path.name}")
        digest = "sha256:" + path.name
        if digest in referenced:
            continue
        size = path.stat().st_size
        if file_digest(path) != digest:
            raise ValueError(f"physical OCI blob digest mismatch: {digest}")
        if digest in docker_layers:
            kind = "docker-uncompressed-layer"
        else:
            if size > 16 * 1024 * 1024:
                raise ValueError(f"unreferenced Docker compatibility blob is too large: {digest}")
            content = path.read_bytes()
            try:
                document = json.loads(content)
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise ValueError(f"unrecognized unreferenced blob in hybrid archive: {digest}") from error
            common_legacy_config = (
                isinstance(document, dict)
                and isinstance(document.get("id"), str)
                and bool(document["id"])
                and isinstance(document.get("created"), str)
                and bool(document["created"])
                and isinstance(document.get("container_config"), dict)
                and document.get("os") == "linux"
                and ("parent" not in document or isinstance(document["parent"], str) and bool(document["parent"]))
                and "rootfs" not in document
            )
            legacy_config = (
                common_legacy_config
                and isinstance(document.get("config"), dict)
                and document.get("architecture") == "amd64"
            )
            empty_config = common_legacy_config and "config" not in document and "architecture" not in document
            scratch_config = empty_config and "parent" not in document
            legacy_manifest = (
                isinstance(document, dict)
                and document.get("schemaVersion") == 2
                and document.get("mediaType") == "application/vnd.docker.distribution.manifest.v2+json"
                and isinstance(document.get("config"), dict)
                and document["config"].get("digest") in referenced
                and isinstance(document.get("layers"), list)
                and all(isinstance(layer, dict) and layer.get("digest") in referenced for layer in document["layers"])
            )
            if legacy_config or empty_config:
                identity = document["id"]
                if identity in legacy_configs:
                    raise ValueError(f"duplicate legacy Docker config identity: {identity}")
                legacy_configs[identity] = {
                    "digest": digest,
                    "parent": document.get("parent"),
                    "scratch": empty_config,
                    "document": document,
                }
                kind = "legacy-docker-scratch-config" if scratch_config else "legacy-docker-empty-config" if empty_config else "legacy-docker-config"
            elif legacy_manifest:
                kind = "legacy-docker-manifest"
            else:
                raise ValueError(f"unrecognized unreferenced blob in hybrid archive: {digest}")
        discarded.append({"digest": digest, "size": size, "kind": kind, "path": path})
    for identity, record in legacy_configs.items():
        if record["scratch"] and not any(candidate["parent"] == identity for candidate in legacy_configs.values()):
            raise ValueError(f"unreferenced empty Docker scratch config: {record['digest']}")
        seen = set()
        current = identity
        while legacy_configs[current]["parent"] is not None:
            if current in seen:
                raise ValueError(f"cyclic legacy Docker config ancestry: {current}")
            seen.add(current)
            parent = legacy_configs[current]["parent"]
            if parent not in legacy_configs:
                raise ValueError(f"missing legacy Docker parent config {parent} for {current}")
            current = parent
    if legacy_configs:
        selected_created = selected_config.get("created")
        selected_runtime = selected_config.get("config")
        selected = []
        for identity, record in legacy_configs.items():
            document = record["document"]
            if record["scratch"] or document["created"] != selected_created or not isinstance(selected_runtime, dict):
                continue
            runtime = document["config"]
            if all(runtime.get(key) == value for key, value in selected_runtime.items()):
                selected.append(identity)
        if len(selected) != 1:
            raise ValueError("selected legacy Docker compatibility config is missing or ambiguous")
        selected_chain = set()
        current = selected[0]
        while True:
            selected_chain.add(current)
            parent = legacy_configs[current]["parent"]
            if parent is None:
                break
            current = parent
        if legacy_configs[selected[0]]["parent"] is None and len(docker_layers) != 1:
            raise ValueError(f"parentless legacy Docker compatibility config requires a single-layer selected image: {selected[0]}")
        if selected_chain != set(legacy_configs):
            raise ValueError("unrelated legacy Docker config ancestry in hybrid archive")
    for record in discarded:
        record.pop("path").unlink()
    return discarded


def _prepare_oci_archive_layout(archive: Path, image: str, layout: Path, *, selection_image: str | None = None, image_id: str | None = None) -> dict[str, Any] | None:
    with tarfile.open(archive, "r:*") as source:
        docker = _read_docker_archive_entry(source, selection_image or image)
        names = {_archive_member_name(member.name) for member in source.getmembers()}
        if "oci-layout" not in names:
            if docker is None:
                raise ValueError("image archive has neither OCI layout nor Docker manifest metadata")
            blobs = layout / "blobs" / "sha256"
            blobs.mkdir(parents=True)
            (blobs / docker["config_digest"].removeprefix("sha256:")).write_bytes(docker["config_bytes"])
            layer_descriptors = []
            for layer_name, layer_digest in zip(docker["layer_members"], docker["layer_digests"], strict=True):
                layer_bytes = source.extractfile(layer_name).read()
                if "sha256:" + hashlib.sha256(layer_bytes).hexdigest() != layer_digest:
                    raise ValueError("Docker image layer changed while normalizing the archive")
                (blobs / layer_digest.removeprefix("sha256:")).write_bytes(layer_bytes)
                layer_descriptors.append({
                    "mediaType": "application/vnd.oci.image.layer.v1.tar",
                    "digest": layer_digest,
                    "size": len(layer_bytes),
                })
            manifest = {
                "schemaVersion": 2,
                "mediaType": "application/vnd.oci.image.manifest.v1+json",
                "config": {
                    "mediaType": "application/vnd.oci.image.config.v1+json",
                    "digest": docker["config_digest"],
                    "size": len(docker["config_bytes"]),
                },
                "layers": layer_descriptors,
            }
            manifest_bytes = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
            manifest_digest = "sha256:" + hashlib.sha256(manifest_bytes).hexdigest()
            (blobs / manifest_digest.removeprefix("sha256:")).write_bytes(manifest_bytes)
            annotations = {"org.opencontainers.image.ref.name": image}
            if image_id is not None:
                annotations["org.deepstream.image.id"] = image_id
            index = {
                "schemaVersion": 2,
                "mediaType": "application/vnd.oci.image.index.v1+json",
                "manifests": [{
                    "mediaType": "application/vnd.oci.image.manifest.v1+json",
                    "digest": manifest_digest,
                    "size": len(manifest_bytes),
                    "platform": {"os": "linux", "architecture": "amd64"},
                    "annotations": annotations,
                }],
            }
            (layout / "index.json").write_bytes(json.dumps(index, sort_keys=True, separators=(",", ":")).encode())
            (layout / "oci-layout").write_text('{"imageLayoutVersion":"1.0.0"}')
            docker["archive_format"] = "docker"
            return docker
        _extract_oci_archive(archive, layout)
    if docker is not None:
        unexpected = {path.name for path in layout.iterdir()} - {"blobs", "index.json", "oci-layout", "manifest.json", "repositories"}
        if unexpected:
            raise ValueError(f"unexpected entries in hybrid Docker/OCI archive: {sorted(unexpected)}")
        (layout / "manifest.json").unlink()
        if (layout / "repositories").exists():
            (layout / "repositories").unlink()
        docker["legacy_blobs"] = _discard_docker_legacy_blobs(layout, docker["layer_digests"], json.loads(docker["config_bytes"]))
        index_path = layout / "index.json"
        docker["source_index_digest"] = file_digest(index_path)
        index = json.loads(index_path.read_bytes())
        manifests = index.get("manifests")
        if image_id is not None:
            if not isinstance(manifests, list) or len(manifests) != 1 or not isinstance(manifests[0], dict):
                raise ValueError("cannot bind image id to a non-singular Docker/OCI index")
            annotations = manifests[0].setdefault("annotations", {})
            if annotations.get("org.deepstream.image.id") not in {None, image_id}:
                raise ValueError("Docker/OCI image id annotation conflicts with the selected image id")
            annotations["org.deepstream.image.id"] = image_id
            index_path.write_bytes(json.dumps(index, sort_keys=True, separators=(",", ":")).encode())
        docker["index_platform_inferred"] = False
        if (
            isinstance(manifests, list)
            and len(manifests) == 1
            and isinstance(manifests[0], dict)
            and "platform" not in manifests[0]
        ):
            manifests[0]["platform"] = {"os": "linux", "architecture": "amd64"}
            index_path.write_bytes(json.dumps(index, sort_keys=True, separators=(",", ":")).encode())
            docker["index_platform_inferred"] = True
        docker["archive_format"] = "hybrid"
    return docker


def _validate_docker_oci_equivalence(inspection: dict[str, Any], docker: dict[str, Any] | None) -> None:
    if docker is None:
        return
    if inspection["config_digest"] != docker["config_digest"] or inspection["diff_ids"] != docker["layer_digests"]:
        raise ValueError("Docker and OCI archive representations select different image content")
    layer_sources = docker["entry"].get("LayerSources")
    if layer_sources is not None:
        expected_sources = {
            descriptor["digest"]: {
                "mediaType": descriptor["mediaType"],
                "size": descriptor["size"],
                "digest": descriptor["digest"],
            }
            for descriptor in inspection["layer_descriptors"]
        }
        if layer_sources != expected_sources:
            raise ValueError("Docker LayerSources do not match the selected OCI layer descriptors")


def _inspect_oci_archive(
    archive: Path,
    image: str,
    *,
    evidence_root: Path,
    execution_id: str,
    acceptance_run_id: str,
    expected_manifest_digest: str | None,
    expected_config_digest: str | None,
    execution_context: dict[str, Any] | None = None,
    output_layout: Path | None = None,
    image_id: str | None = None,
) -> dict[str, Any]:
    identity = hashlib.sha256(execution_id.encode()).hexdigest()[:24]
    layout = _require_new_output(output_layout or evidence_root / f"{identity}.oci-load-layout", "OCI load layout")
    docker = _prepare_oci_archive_layout(archive, image, layout, selection_image=expected_config_digest, image_id=image_id)
    inspection = _load_oci_descriptors(layout, expected_manifest_digest, execution_context, image_id)
    if expected_config_digest is not None and inspection["config_digest"] != expected_config_digest:
        raise ValueError("OCI load config digest does not match the selected run identity")
    _validate_docker_oci_equivalence(inspection, docker)
    references = _image_reference_annotations(inspection)
    if references and image not in references and docker is None:
        raise ValueError(f"OCI archive does not annotate the selected image reference {image}")
    inspection_path = evidence_root / f"{identity}.oci-load-inspection.json"
    _write_record(inspection_path, {
        "schema_version": _OCI_RUNTIME_SCHEMA_VERSION,
        "record_type": "oci_load_inspection",
        "execution_id": execution_id,
        "acceptance_run_id": acceptance_run_id,
        "inspection": inspection,
    })
    docker_evidence = None
    if docker is not None:
        docker_evidence = {
            key: value for key, value in docker.items()
            if key not in {"config_bytes", "layer_members"}
        }
    return {
        "oci_layout_path": str(layout),
        "oci_inspection_path": str(inspection_path),
        "oci_inspection_digest": file_digest(inspection_path),
        "image_manifest_digest": inspection["manifest_digest"],
        "image_config_digest": inspection["config_digest"],
        "layer_digests": inspection["layer_digests"],
        "diff_ids": inspection["diff_ids"],
        "archive_format": docker["archive_format"] if docker is not None else "oci",
        "docker_archive": docker_evidence,
        "inspection": inspection,
    }


def _reset_oci_load_outputs(evidence_root: Path, execution_id: str) -> None:
    identity = hashlib.sha256(execution_id.encode()).hexdigest()[:24]
    layout = evidence_root / f"{identity}.oci-load-layout"
    work = evidence_root / f"{identity}.docker-load-input"
    docker_archive = evidence_root / f"{identity}.docker-load.tar"
    inspection_path = evidence_root / f"{identity}.oci-load-inspection.json"
    outputs = (layout, work, docker_archive)
    if not any(path.exists() or path.is_symlink() for path in (*outputs, inspection_path)):
        return
    record_path = _evidence_path(evidence_root, execution_id, "oci-run")
    if not record_path.is_file():
        raise ValueError(f"cannot replace OCI load outputs without their owning runtime record: {record_path}")
    previous = json.loads(record_path.read_text())
    archive = previous.get("archive_inspection") or {}
    if (
        previous.get("record_type") != "oci_container_run"
        or previous.get("execution_id") != execution_id
        or archive.get("oci_layout_path") != str(layout)
        or archive.get("oci_inspection_path") != str(inspection_path)
    ):
        raise ValueError(f"existing OCI load outputs are not owned by execution {execution_id}")
    conversion = previous.get("docker_load_conversion") or {}
    if (work.exists() or work.is_symlink() or docker_archive.exists() or docker_archive.is_symlink()) and (
        conversion.get("docker_archive_path") != str(docker_archive)
        or any(layer.get("docker_layer_path") != str(work / f"{index}-{layer['source_digest'].removeprefix('sha256:')}.tar") for index, layer in enumerate(conversion.get("layers", [])))
    ):
        raise ValueError(f"existing Docker load outputs are not owned by execution {execution_id}")
    for path in (*outputs, inspection_path):
        if path.is_symlink() or (path.exists() and not path.is_dir() and not path.is_file()):
            raise ValueError(f"refusing to replace unexpected OCI evidence path: {path}")
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()


def _docker_archive_from_oci(
    archive: Path,
    image: str,
    *,
    evidence_root: Path,
    execution_id: str,
    acceptance_run_id: str,
    expected_manifest_digest: str | None,
    expected_config_digest: str | None,
    execution_context: dict[str, Any] | None = None,
    archive_evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    identity = hashlib.sha256(execution_id.encode()).hexdigest()[:24]
    if archive_evidence is None:
        archive_evidence = _inspect_oci_archive(
            archive,
            image,
            evidence_root=evidence_root,
            execution_id=execution_id,
            acceptance_run_id=acceptance_run_id,
            expected_manifest_digest=expected_manifest_digest,
            expected_config_digest=expected_config_digest,
            execution_context=execution_context,
        )
    layout = Path(archive_evidence["oci_layout_path"])
    inspection = archive_evidence["inspection"]
    work = _require_new_output(evidence_root / f"{identity}.docker-load-input", "Docker load input directory")
    work.mkdir()
    config_hex = inspection["config_digest"].removeprefix("sha256:")
    config_name = f"{config_hex}.json"
    config_source = layout / "blobs" / "sha256" / config_hex
    config_destination = work / config_name
    config_destination.write_bytes(config_source.read_bytes())
    if file_digest(config_destination) != inspection["config_digest"]:
        raise ValueError("OCI config changed while creating the Docker load archive")
    layer_names = []
    layer_evidence = []
    for index, descriptor in enumerate(inspection["layer_descriptors"]):
        layer_hex = descriptor["digest"].removeprefix("sha256:")
        source = layout / "blobs" / "sha256" / layer_hex
        layer_name = f"{index}-{layer_hex}.tar"
        destination = work / layer_name
        media_type = descriptor["mediaType"]
        compression = "gzip" if media_type.endswith("+gzip") else "bzip2" if media_type.endswith("+bzip2") else "xz" if media_type.endswith("+xz") else "zstd" if media_type.endswith("+zstd") else "none"
        uncompressed = hashlib.sha256()
        with source.open("rb") as raw:
            if compression == "none":
                context = nullcontext(raw)
            elif compression == "gzip":
                context = gzip.GzipFile(fileobj=raw, mode="rb")
            elif compression == "bzip2":
                context = bz2.BZ2File(raw, mode="rb")
            elif compression == "xz":
                context = lzma.LZMAFile(raw, mode="rb")
            else:
                context = zstandard.ZstdDecompressor().stream_reader(raw, read_across_frames=True)
            with context as stream, destination.open("xb") as output:
                while True:
                    chunk = stream.read(1024 * 1024)
                    if not chunk:
                        break
                    uncompressed.update(chunk)
                    output.write(chunk)
        diff_id = "sha256:" + uncompressed.hexdigest()
        if diff_id != inspection["diff_ids"][index]:
            raise ValueError(f"OCI layer {index} diff ID changed during Docker archive adaptation")
        physical_diff_id = file_digest(destination)
        if physical_diff_id != diff_id:
            raise ValueError(f"Docker layer {index} differs from the verified OCI diff ID")
        layer_names.append(layer_name)
        layer_evidence.append({
            "index": index,
            "source_digest": descriptor["digest"],
            "media_type": media_type,
            "diff_id": diff_id,
            "docker_layer_path": str(destination),
            "docker_layer_digest": physical_diff_id,
        })
    manifest = [{
        "Config": config_name,
        "RepoTags": [image],
        "Layers": layer_names,
    }]
    (work / "manifest.json").write_bytes(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())
    docker_archive = _require_new_output(evidence_root / f"{identity}.docker-load.tar", "Docker load archive")
    with tarfile.open(docker_archive, "w") as output:
        for path in sorted(work.iterdir(), key=lambda item: item.name):
            output.add(path, arcname=path.name, recursive=False)
    inspection_path = evidence_root / f"{identity}.oci-load-inspection.json"
    _write_record(inspection_path, {
        "schema_version": _OCI_RUNTIME_SCHEMA_VERSION,
        "record_type": "oci_load_inspection",
        "execution_id": execution_id,
        "acceptance_run_id": acceptance_run_id,
        "inspection": inspection,
    })
    return {
        "oci_layout_path": str(layout),
        "oci_inspection_path": str(inspection_path),
        "oci_inspection_digest": file_digest(inspection_path),
        "docker_archive_path": str(docker_archive),
        "docker_archive_digest": file_digest(docker_archive),
        "image_manifest_digest": inspection["manifest_digest"],
        "image_config_digest": inspection["config_digest"],
        "layers": layer_evidence,
    }


def _docker_import_changes(runtime: Mapping[str, Any]) -> list[str]:
    changes = []
    for item in runtime.get("Env") or []:
        key, value = item.split("=", 1)
        changes.extend(["--change", f"ENV {key}={shlex.join([value])}"])
    for key, value in sorted((runtime.get("Labels") or {}).items()):
        changes.extend(["--change", f"LABEL {key}={shlex.join([value])}"])
    if runtime.get("WorkingDir"):
        changes.extend(["--change", f"WORKDIR {runtime['WorkingDir']}"])
    if runtime.get("User"):
        changes.extend(["--change", f"USER {runtime['User']}"])
    for port in sorted(runtime.get("ExposedPorts") or {}):
        changes.extend(["--change", f"EXPOSE {port}"])
    if runtime.get("Volumes"):
        changes.extend(["--change", "VOLUME " + json.dumps(sorted(runtime["Volumes"]), separators=(",", ":"))])
    if runtime.get("StopSignal"):
        changes.extend(["--change", f"STOPSIGNAL {runtime['StopSignal']}"])
    for declaration in runtime.get("OnBuild") or []:
        changes.extend(["--change", f"ONBUILD {declaration}"])
    if runtime.get("Entrypoint") is not None:
        changes.extend(["--change", "ENTRYPOINT " + json.dumps(runtime["Entrypoint"], separators=(",", ":"))])
    if runtime.get("Cmd") is not None:
        changes.extend(["--change", "CMD " + json.dumps(runtime["Cmd"], separators=(",", ":"))])
    return changes


_MOUNT_PLATFORM_FIELDS = {
    "Architecture": "architecture",
    "Os": "os",
    "Variant": "variant",
    "OsVersion": "os.version",
}


def _mount_image_platform(inspection: Mapping[str, Any], saved_oci_config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    platform = {
        target: copy.deepcopy(inspection[source])
        for source, target in _MOUNT_PLATFORM_FIELDS.items()
        if source in inspection
    }
    for key in ("architecture", "os", "variant", "os.version", "os.features"):
        if key in inspection:
            platform[key] = copy.deepcopy(inspection[key])
        elif key in {"os.version", "os.features"} and saved_oci_config is not None and key in saved_oci_config:
            platform[key] = copy.deepcopy(saved_oci_config[key])
    return platform


def _docker_import_platform(inspection: Mapping[str, Any], original_oci_config: Mapping[str, Any] | None = None) -> list[str]:
    platform = _mount_image_platform(original_oci_config or inspection)
    architecture = platform.get("architecture")
    operating_system = platform.get("os")
    variant = platform.get("variant")
    if not isinstance(architecture, str) or not architecture or not isinstance(operating_system, str) or not operating_system:
        raise ValueError("original mount image requires nonempty architecture and os platform fields")
    if variant is not None and (not isinstance(variant, str) or not variant):
        raise ValueError("original mount image platform variant must be a nonempty string")
    value = f"{operating_system}/{architecture}" + (f"/{variant}" if variant is not None else "")
    return ["--platform", value]


def _validate_mount_import_platform(original_inspection: Mapping[str, Any], imported_inspection: Mapping[str, Any], original_oci_config: Mapping[str, Any] | None = None) -> None:
    original = _mount_image_platform(original_oci_config or original_inspection)
    imported = _mount_image_platform(imported_inspection)
    for key in ("architecture", "os", "variant"):
        if imported.get(key) != original.get(key):
            raise ValueError(f"imported mount image platform mismatch: {key} {original.get(key)!r} != {imported.get(key)!r}")
    if original_oci_config is not None:
        inspected_original = _mount_image_platform(original_inspection)
        for key in ("architecture", "os", "variant"):
            if inspected_original.get(key) != original.get(key):
                raise ValueError(f"original mount image platform mismatch: {key} {original.get(key)!r} != {inspected_original.get(key)!r}")


def _validate_mount_roundtrip_platform(original_oci_config: Mapping[str, Any], derived_inspection: Mapping[str, Any], saved_oci_config: Mapping[str, Any]) -> None:
    original = _mount_image_platform(original_oci_config)
    derived = _mount_image_platform(derived_inspection, saved_oci_config)
    for key in ("os.version", "os.features"):
        if key in original and saved_oci_config.get(key) != original[key]:
            raise ValueError(f"derived mount image saved platform mismatch: {key} {original[key]!r} != {saved_oci_config.get(key)!r}")
    if "os.version" in original and derived_inspection.get("OsVersion") != original["os.version"]:
        raise ValueError(f"derived mount image loaded os.version mismatch: {original['os.version']!r} != {derived_inspection.get('OsVersion')!r}")
    if derived != original:
        raise ValueError("derived mount image platform mismatch")


def _write_mount_config_image_archive(rootfs: Path, reference: str, imported_inspection: Mapping[str, Any], original_inspection: Mapping[str, Any], original_oci_config: Mapping[str, Any], original_config: Mapping[str, Any], output: Path) -> dict[str, Any]:
    diff_ids = imported_inspection.get("RootFS", {}).get("Layers")
    if not isinstance(diff_ids, list) or len(diff_ids) != 1 or file_digest(rootfs) != diff_ids[0]:
        raise ValueError("imported mount image rootfs identity mismatch")
    _docker_import_platform(original_inspection, original_oci_config)
    _validate_mount_import_platform(original_inspection, imported_inspection, original_oci_config)
    runtime = copy.deepcopy(dict(original_config))
    document = {
        **_mount_image_platform(original_oci_config),
        "config": runtime,
        "created": imported_inspection["Created"],
        "rootfs": {"type": "layers", "diff_ids": diff_ids},
    }
    config_bytes = json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
    config_digest = "sha256:" + hashlib.sha256(config_bytes).hexdigest()
    config_name = config_digest.removeprefix("sha256:") + ".json"
    manifest_bytes = json.dumps([{
        "Config": config_name,
        "RepoTags": [reference],
        "Layers": ["rootfs.tar"],
    }], sort_keys=True, separators=(",", ":")).encode()

    def add_bytes(archive: tarfile.TarFile, name: str, content: bytes) -> None:
        member = tarfile.TarInfo(name)
        member.mode = 0o600
        member.size = len(content)
        archive.addfile(member, io.BytesIO(content))

    with tarfile.open(output, "w", format=tarfile.PAX_FORMAT) as archive:
        add_bytes(archive, "manifest.json", manifest_bytes)
        add_bytes(archive, config_name, config_bytes)
        member = tarfile.TarInfo("rootfs.tar")
        member.mode = 0o600
        member.size = rootfs.stat().st_size
        with rootfs.open("rb") as stream:
            archive.addfile(member, stream)
    return {"path": str(output), "digest": file_digest(output), "config_digest": config_digest}


def _pax_mount_mtime(mtime_ns: int) -> tuple[int, str | None]:
    seconds, nanoseconds = divmod(abs(mtime_ns), 1_000_000_000)
    member_seconds = -seconds if mtime_ns < 0 else seconds
    if not nanoseconds:
        return member_seconds, str(member_seconds) if mtime_ns < 0 else None
    sign = "-" if mtime_ns < 0 else ""
    return member_seconds, f"{sign}{seconds}.{nanoseconds:09d}"


def _rebuild_mount_delivery_entries(mount: Mapping[str, Any]) -> list[dict[str, Any]]:
    source_root = Path(mount["source"])
    details = source_root.lstat()
    metadata = {
        "mode": stat.S_IMODE(details.st_mode), "uid": details.st_uid, "gid": details.st_gid,
        "size": details.st_size, "mtime_ns": details.st_mtime_ns,
    }
    if mount["source_type"] == "file":
        return [{
            "path": "", "type": "file", "digest": file_digest(source_root),
            **metadata,
        }]
    entries = [{"path": "", "type": "directory", **metadata}]
    _, mounted_entries = _tree_identity(source_root)
    entries.extend(mounted_entries)
    return entries


def _mount_hardlink_group(mount: Mapping[str, Any], entry: Mapping[str, Any]) -> tuple[str, str, tuple[str, ...]]:
    relative_group = tuple(entry.get("hardlink_group") or [entry["path"]])
    return mount.get("original_source") or mount["source"], mount["source_digest"], relative_group


def _write_mount_image_archive(original: Path, mounts: list[dict[str, Any]], inspection: Mapping[str, Any], output: Path) -> str:
    rootfs = {entry["path"]: entry for entry in inspection["rootfs_entries"]}
    targets = {
        mount["target"]: _logical_layer_path(rootfs, mount["target"].lstrip("/"), follow_final=True)
        for mount in mounts
    }

    def covered(path: str, target: str) -> bool:
        return path == target or path.startswith(target + "/")

    def excluded(path: str) -> bool:
        return any(covered(path, target) for target in targets.values())

    with tarfile.open(original, "r:*") as source, tarfile.open(output, "w", format=tarfile.PAX_FORMAT) as destination:
        members = source.getmembers()
        parents = {}

        def find(path: str) -> str:
            parents.setdefault(path, path)
            if parents[path] != path:
                parents[path] = find(parents[path])
            return parents[path]

        def union(first: str, second: str) -> None:
            parents[find(first)] = find(second)

        for member in members:
            name = _archive_member_name(member.name)
            if name is not None and member.islnk():
                target = posixpath.normpath(member.linkname).lstrip("/")
                union(name, target)
        groups = {}
        for name in parents:
            groups.setdefault(find(name), []).append(name)
        canonical = {}
        for paths in groups.values():
            if len(paths) < 2:
                continue
            kept = sorted(path for path in paths if not excluded(path))
            if kept:
                for path in paths:
                    canonical[path] = kept[0]

        for member in members:
            name = _archive_member_name(member.name)
            if name is None or excluded(name):
                continue
            member = copy.deepcopy(member)
            if name in canonical:
                target = canonical[name]
                if name == target:
                    content_source = source.extractfile(member)
                    if content_source is None:
                        raise ValueError(f"cannot read original hardlink content for {name}")
                    content = content_source.read()
                    member.type = tarfile.REGTYPE
                    member.linkname = ""
                    member.size = len(content)
                    destination.addfile(member, io.BytesIO(content))
                else:
                    member.type = tarfile.LNKTYPE
                    member.linkname = target
                    member.size = 0
                    destination.addfile(member)
            elif member.isfile():
                content_source = source.extractfile(member)
                if content_source is None:
                    raise ValueError(f"cannot read original rootfs member {name}")
                destination.addfile(member, content_source)
            else:
                destination.addfile(member)

        pending = {}
        group_content = {}
        for mount in mounts:
            target = targets[mount["target"]]
            source_root = Path(mount["source"])
            entries = _rebuild_mount_delivery_entries(mount)
            if "delivery_entries" in mount and mount["delivery_entries"] != entries:
                raise ValueError(f"sealed-source/construction-metadata mismatch for {mount['target']}")
            mount["delivery_entries"] = entries
            for path in list(pending):
                if covered(path, target):
                    del pending[path]
            for entry in entries:
                path = target if not entry["path"] else target + "/" + entry["path"]
                member = tarfile.TarInfo(path)
                member.mode = entry["mode"]
                member.uid = entry["uid"]
                member.gid = entry["gid"]
                member.mtime, pax_mtime = _pax_mount_mtime(entry["mtime_ns"])
                if pax_mtime is not None:
                    member.pax_headers["mtime"] = pax_mtime
                if entry["type"] == "directory":
                    member.type = tarfile.DIRTYPE
                    pending[path] = (member, None, None)
                elif entry["type"] == "symlink":
                    member.type = tarfile.SYMTYPE
                    member.linkname = entry["target"]
                    pending[path] = (member, None, None)
                elif entry["type"] == "file":
                    group = _mount_hardlink_group(mount, entry)
                    if group is not None and group not in group_content:
                        first_path = (entry.get("hardlink_group") or [entry["path"]])[0]
                        first = next(item for item in entries if item["path"] == first_path)
                        content_path = source_root.joinpath(*first["path"].split("/"))
                        content = content_path.read_bytes()
                        if "sha256:" + hashlib.sha256(content).hexdigest() != first["digest"] or len(content) != first["size"]:
                            raise ValueError(f"sealed mount file changed while constructing the run image: {content_path}")
                        group_content[group] = content
                    if group is None:
                        content_path = source_root if not entry["path"] else source_root.joinpath(*entry["path"].split("/"))
                        content = content_path.read_bytes()
                        if "sha256:" + hashlib.sha256(content).hexdigest() != entry["digest"] or len(content) != entry["size"]:
                            raise ValueError(f"sealed mount file changed while constructing the run image: {content_path}")
                        member.size = len(content)
                        pending[path] = (member, content, None)
                    else:
                        member.type = tarfile.LNKTYPE
                        pending[path] = (member, None, group)
                else:
                    raise ValueError(f"unsupported sealed mount entry type: {entry['type']}")
        groups = {}
        for path, (_, _, group) in pending.items():
            if group is not None:
                groups.setdefault(group, []).append(path)
        for group, paths in groups.items():
            canonical = sorted(paths)[0]
            content = group_content[group]
            for path in paths:
                member, _, _ = pending[path]
                if path == canonical:
                    member.type = tarfile.REGTYPE
                    member.linkname = ""
                    member.size = len(content)
                    pending[path] = (member, content, group)
                else:
                    member.type = tarfile.LNKTYPE
                    member.linkname = canonical
                    member.size = 0
                    pending[path] = (member, None, group)
        for path in sorted(pending):
            member, content, _ = pending[path]
            destination.addfile(member, io.BytesIO(content) if member.isfile() else None)
    return file_digest(output)


def _deliver_mount_image(
    *,
    docker: str,
    cwd: Path,
    evidence_root: Path,
    execution_id: str,
    acceptance_run_id: str,
    parent_execution_id: str | None,
    environment: dict[str, str],
    source_commit: str | None,
    source_tree_digest: str | None,
    runtime_identity: dict[str, Any],
    image_reference: str,
    image_inspection: dict[str, Any],
    archive_inspection: dict[str, Any],
    mounts: list[dict[str, Any]],
) -> dict[str, Any]:
    identity = hashlib.sha256(execution_id.encode()).hexdigest()[:24]
    helper_name = f"rocm-mount-export-{_slug(execution_id)}-{uuid.uuid4().hex[:16]}"
    derived_reference = f"rocm-mount-delivery-{_slug(execution_id)}:{uuid.uuid4().hex}"
    export_path = _require_new_output(evidence_root / f"{identity}.mount-rootfs-export.tar", "mount rootfs export")
    derived_path = _require_new_output(evidence_root / f"{identity}.mount-derived-rootfs.tar", "derived mount rootfs")
    saved_path = _require_new_output(evidence_root / f"{identity}.mount-derived-image.tar", "derived mount image archive")
    executions = {}

    def invoke(argv, suffix, require_success=True):
        record, evidence, stdout, stderr = _invoke(
            argv, cwd=cwd, evidence_root=evidence_root, execution_id=f"{execution_id}-mount-{suffix}",
            acceptance_run_id=acceptance_run_id, parent_execution_id=parent_execution_id,
            environment=environment, source_commit=source_commit, source_tree_digest=source_tree_digest,
            runtime_identity=runtime_identity, require_success=require_success,
        )
        executions[suffix] = record
        return record, evidence, stdout, stderr

    original_config_digest = image_inspection["Id"]
    invoke([docker, "create", "--name", helper_name, original_config_digest, "/bin/true"], "create")
    try:
        invoke([docker, "export", "--output", str(export_path), helper_name], "export")
    finally:
        invoke([docker, "rm", "--force", helper_name], "export-remove")
    derived_digest = _write_mount_image_archive(export_path, mounts, archive_inspection["inspection"], derived_path)
    original_config = image_inspection.get("Config") or {}
    original_oci_config = archive_inspection["inspection"]["config"]
    import_record, _, import_output, _ = invoke([
        docker, "import", *_docker_import_platform(image_inspection, original_oci_config), *_docker_import_changes(original_config), str(derived_path), derived_reference,
    ], "import")
    imported_config_digest = import_output.decode().strip().splitlines()[-1]
    if re.fullmatch(r"sha256:[0-9a-f]{64}", imported_config_digest) is None:
        raise ValueError(f"derived mount image import did not return a config digest: {import_output!r}")
    _, imported_inspect_evidence, imported_inspect_output, _ = invoke([
        docker, "image", "inspect", "--format", "{{json .}}", imported_config_digest,
    ], "import-inspect")
    imported_inspection = _json_output(imported_inspect_output, "imported mount image inspect")
    if not isinstance(imported_inspection, dict) or imported_inspection.get("Id") != imported_config_digest:
        raise ValueError("imported mount image identity mismatch")
    if imported_inspection.get("RootFS", {}).get("Layers") != [derived_digest]:
        raise ValueError("imported mount image does not have the authenticated flattened rootfs")
    config_path = _require_new_output(evidence_root / f"{identity}.mount-config-image.tar", "mount config image archive")
    config_archive = _write_mount_config_image_archive(
        derived_path, derived_reference, imported_inspection, image_inspection, original_oci_config, original_config, config_path,
    )
    derived_config_digest = config_archive["config_digest"]
    invoke([docker, "load", "--input", str(config_path)], "load")
    _, inspect_evidence, inspect_output, _ = invoke([
        docker, "image", "inspect", "--format", "{{json .}}", derived_config_digest,
    ], "inspect")
    derived_inspection = _json_output(inspect_output, "derived mount image inspect")
    if not isinstance(derived_inspection, dict) or derived_inspection.get("Id") != derived_config_digest:
        raise ValueError("derived mount image identity mismatch")
    if derived_inspection.get("RootFS", {}).get("Layers") != [derived_digest]:
        raise ValueError("derived mount image does not have the authenticated flattened rootfs")
    derived_config = derived_inspection.get("Config") or {}
    expected_config = copy.deepcopy(original_config)
    stop_timeout = expected_config.pop("StopTimeout", None)
    if stop_timeout is not None and (not isinstance(stop_timeout, int) or isinstance(stop_timeout, bool) or stop_timeout < 0):
        raise ValueError("original image Config.StopTimeout must be a nonnegative integer")
    if derived_config != expected_config:
        raise ValueError("derived mount image does not preserve the original container config, with only Docker's container-scoped StopTimeout delivered at run time")
    invoke([docker, "image", "save", "--output", str(saved_path), derived_config_digest], "save")
    saved_inspection = _inspect_oci_archive(
        saved_path,
        derived_reference,
        evidence_root=evidence_root,
        execution_id=f"{execution_id}-mount-delivery",
        acceptance_run_id=acceptance_run_id,
        expected_manifest_digest=None,
        expected_config_digest=derived_config_digest,
        execution_context={
            "evidence_root": evidence_root,
            "execution_id": f"{execution_id}-mount-delivery-loader-cache",
            "acceptance_run_id": acceptance_run_id,
            "parent_execution_id": parent_execution_id,
            "environment": environment,
            "source_commit": source_commit,
            "source_tree_digest": source_tree_digest,
        },
    )
    if saved_inspection["diff_ids"] != [derived_digest]:
        raise ValueError("saved derived mount image rootfs identity mismatch")
    _validate_mount_roundtrip_platform(original_oci_config, derived_inspection, saved_inspection["inspection"]["config"])
    return {
        "derived_reference": derived_reference,
        "derived_rootfs_path": str(derived_path),
        "derived_rootfs_digest": derived_digest,
        "rootfs_export_path": str(export_path),
        "rootfs_export_digest": file_digest(export_path),
        "image_archive": {"path": str(saved_path), "digest": file_digest(saved_path)},
        "archive_inspection": saved_inspection,
        "image_inspection": derived_inspection,
        "image_inspection_stdout_path": inspect_evidence["terminal"]["stdout_path"],
        "image_inspection_stdout_digest": inspect_evidence["terminal"]["stdout_digest"],
        "image_manifest_digest": saved_inspection["image_manifest_digest"],
        "image_config_digest": derived_config_digest,
        "imported_image_config_digest": imported_config_digest,
        "imported_image_inspection": imported_inspection,
        "imported_image_inspection_stdout_path": imported_inspect_evidence["terminal"]["stdout_path"] if imported_inspect_evidence else None,
        "imported_image_inspection_stdout_digest": imported_inspect_evidence["terminal"]["stdout_digest"] if imported_inspect_evidence else None,
        "config_image_archive": config_archive,
        "layer_digests": saved_inspection["layer_digests"],
        "diff_ids": saved_inspection["diff_ids"],
        "import_execution": import_record,
        "executions": executions,
    }


def _run_container(
    *,
    image: str,
    evidence_root: Path,
    execution_id: str,
    acceptance_run_id: str,
    command: Iterable[str] | None = None,
    entrypoint: str | None = None,
    container_environment: Mapping[str, str] | None = None,
    working_dir: str | None = None,
    user: str | None = None,
    stop_timeout: int | None = None,
    mounts: Iterable[Mapping[str, Any]] | None = None,
    rocm_devices: bool = False,
    nvidia_devices: bool = False,
    image_manifest_digest: str | None = None,
    image_config_digest: str | None = None,
    image_archive: Path | None = None,
    parent_execution_id: str | None = None,
    environment: Mapping[str, str] | None = None,
    docker: str = "docker",
    cwd: Path | None = None,
    source_commit: str | None = None,
    source_tree_digest: str | None = None,
    inspect_timeout_seconds: float = 10.0,
    on_inspect: Any = None,
    on_complete: Any = None,
    require_success: bool = False,
) -> dict[str, Any]:
    """Run one confined container and retain host and in-container evidence separately."""
    evidence_root = Path(evidence_root).resolve(strict=False)
    evidence_root.mkdir(parents=True, exist_ok=True)
    cwd = Path(cwd).resolve(strict=True) if cwd is not None else evidence_root
    environment_map = _docker_environment(environment)
    docker = str(resolve_executable(docker, cwd, environment_map))
    normalized_mounts = _normalize_mounts(_seal_directory_mounts(mounts, evidence_root))
    if rocm_devices and nvidia_devices:
        raise ValueError("AMD and NVIDIA device policies cannot be selected together")
    devices = [*_rocm_devices(rocm_devices), *_nvidia_devices(nvidia_devices)]
    command_arguments = None if command is None else [str(argument) for argument in command]
    if command_arguments is not None and any("\0" in argument for argument in command_arguments):
        raise ValueError("container command arguments must contain no NUL")
    runtime_identity, runtime_executions = _runtime_identity(
        docker,
        buildx=False,
        cwd=cwd,
        evidence_root=evidence_root,
        execution_id=execution_id,
        acceptance_run_id=acceptance_run_id,
        parent_execution_id=parent_execution_id,
        environment=environment_map,
        source_commit=source_commit,
        source_tree_digest=source_tree_digest,
    )
    docker = runtime_identity["docker_cli_path"]
    load_execution = None
    native_oci_load_execution = None
    image_export_execution = None
    load_conversion = None
    archive_identity = None
    archive_inspection = None
    if image_archive is not None:
        resolved_archive = Path(image_archive).resolve(strict=True)
        archive_identity = {"path": str(resolved_archive), "digest": file_digest(resolved_archive)}
        _reset_oci_load_outputs(evidence_root, execution_id)
        archive_inspection = _inspect_oci_archive(
            resolved_archive,
            image,
            evidence_root=evidence_root,
            execution_id=execution_id,
            acceptance_run_id=acceptance_run_id,
            expected_manifest_digest=image_manifest_digest,
            expected_config_digest=image_config_digest,
            execution_context={
                "evidence_root": evidence_root,
                "execution_id": f"{execution_id}-loader-cache",
                "acceptance_run_id": acceptance_run_id,
                "parent_execution_id": execution_id,
                "environment": environment_map,
                "source_commit": source_commit,
                "source_tree_digest": source_tree_digest,
            },
        )
        image_manifest_digest = image_manifest_digest or archive_inspection["image_manifest_digest"]
        image_config_digest = image_config_digest or archive_inspection["image_config_digest"]
        load_execution, _, _, load_stderr = _invoke(
            [docker, "load", "--input", str(resolved_archive)],
            cwd=cwd,
            evidence_root=evidence_root,
            execution_id=_unique_execution_id(execution_id, "image-load"),
            acceptance_run_id=acceptance_run_id,
            parent_execution_id=parent_execution_id,
            environment=environment_map,
            source_commit=source_commit,
            source_tree_digest=source_tree_digest,
            require_success=False,
        )
        if load_execution["exit_code"] != 0 and b"does not contain a manifest.json" in load_stderr:
            native_oci_load_execution = load_execution
            load_conversion = _docker_archive_from_oci(
                resolved_archive,
                image,
                evidence_root=evidence_root,
                execution_id=execution_id,
                acceptance_run_id=acceptance_run_id,
                expected_manifest_digest=image_manifest_digest,
                expected_config_digest=image_config_digest,
                execution_context={
                    "evidence_root": evidence_root,
                    "execution_id": f"{execution_id}-loader-cache",
                    "acceptance_run_id": acceptance_run_id,
                    "parent_execution_id": execution_id,
                    "environment": environment_map,
                    "source_commit": source_commit,
                    "source_tree_digest": source_tree_digest,
                },
                archive_evidence=archive_inspection,
            )
            image_manifest_digest = image_manifest_digest or load_conversion["image_manifest_digest"]
            image_config_digest = image_config_digest or load_conversion["image_config_digest"]
            load_execution, _, _, load_stderr = _invoke(
                [docker, "load", "--input", load_conversion["docker_archive_path"]],
                cwd=cwd,
                evidence_root=evidence_root,
                execution_id=_unique_execution_id(execution_id, "docker-image-load"),
                acceptance_run_id=acceptance_run_id,
                parent_execution_id=parent_execution_id,
                environment=environment_map,
                source_commit=source_commit,
                source_tree_digest=source_tree_digest,
                require_success=False,
            )
        if load_execution["exit_code"] != 0:
            raise RuntimeError(f"docker image load failed: {load_stderr.decode('utf-8', errors='replace')[-4000:]}")
        if file_digest(resolved_archive) != archive_identity["digest"]:
            raise ValueError("OCI image archive changed during docker image load")
    image_execution, _, image_output, image_stderr = _invoke(
        [docker, "image", "inspect", image],
        cwd=cwd,
        evidence_root=evidence_root,
        execution_id=_unique_execution_id(execution_id, "image-inspect"),
        acceptance_run_id=acceptance_run_id,
        parent_execution_id=parent_execution_id,
        environment=environment_map,
        source_commit=source_commit,
        source_tree_digest=source_tree_digest,
        require_success=False,
    )
    if image_execution["exit_code"] != 0:
        raise RuntimeError(f"selected image cannot be inspected: {image_stderr.decode('utf-8', errors='replace')[-4000:]}")
    image_values = _json_output(image_output, "docker image inspect")
    if not isinstance(image_values, list) or len(image_values) != 1 or not isinstance(image_values[0], dict):
        raise ValueError("docker image inspect did not select exactly one image")
    image_inspection = image_values[0]
    local_config_digest = image_inspection.get("Id")
    if not isinstance(local_config_digest, str) or not local_config_digest.startswith("sha256:"):
        raise ValueError("selected image lacks a local config digest")
    if image_config_digest is not None and image_config_digest != local_config_digest:
        raise ValueError(f"selected image config digest mismatch: {image_config_digest} != {local_config_digest}")
    image_config_digest = image_config_digest or local_config_digest
    local_manifest_digest = _manifest_from_image_inspection(image_inspection)
    if image_manifest_digest is None:
        image_manifest_digest = local_manifest_digest
    if image_manifest_digest is None:
        raise ValueError("image_manifest_digest is required when docker image inspect has no manifest-typed descriptor")
    if local_manifest_digest is not None and local_manifest_digest != image_manifest_digest:
        raise ValueError(f"selected image manifest digest mismatch: {image_manifest_digest} != {local_manifest_digest}")

    if archive_inspection is None:
        identity = hashlib.sha256(execution_id.encode()).hexdigest()[:24]
        exported_archive = _require_new_output(evidence_root / f"{identity}.daemon-image.tar", "daemon image archive")
        image_export_execution, _, _, _ = _invoke(
            [docker, "image", "save", "--output", str(exported_archive), image],
            cwd=cwd,
            evidence_root=evidence_root,
            execution_id=_unique_execution_id(execution_id, "image-export"),
            acceptance_run_id=acceptance_run_id,
            parent_execution_id=parent_execution_id,
            environment=environment_map,
            source_commit=source_commit,
            source_tree_digest=source_tree_digest,
            require_success=True,
        )
        archive_identity = {"path": str(exported_archive), "digest": file_digest(exported_archive)}
        archive_inspection = _inspect_oci_archive(
            exported_archive,
            image,
            evidence_root=evidence_root,
            execution_id=execution_id,
            acceptance_run_id=acceptance_run_id,
            expected_manifest_digest=image_manifest_digest,
            expected_config_digest=image_config_digest,
            execution_context={
                "evidence_root": evidence_root,
                "execution_id": f"{execution_id}-loader-cache",
                "acceptance_run_id": acceptance_run_id,
                "parent_execution_id": execution_id,
                "environment": environment_map,
                "source_commit": source_commit,
                "source_tree_digest": source_tree_digest,
            },
        )

    delivery = None
    execution_image_manifest_digest = image_manifest_digest
    execution_image_config_digest = local_config_digest
    execution_layer_digests = archive_inspection["layer_digests"] if archive_inspection else None
    execution_diff_ids = archive_inspection["diff_ids"] if archive_inspection else image_inspection.get("RootFS", {}).get("Layers")
    if any(mount.get("sealed") is True and mount["read_only"] for mount in normalized_mounts):
        delivery = _deliver_mount_image(
            docker=docker, cwd=cwd, evidence_root=evidence_root, execution_id=execution_id,
            acceptance_run_id=acceptance_run_id, parent_execution_id=parent_execution_id,
            environment=environment_map, source_commit=source_commit, source_tree_digest=source_tree_digest,
            runtime_identity=runtime_identity, image_reference=image, image_inspection=image_inspection,
            archive_inspection=archive_inspection,
            mounts=[mount for mount in normalized_mounts if mount.get("sealed") is True and mount["read_only"]],
        )
        local_config_digest = delivery["image_config_digest"]
        execution_image_manifest_digest = delivery["image_manifest_digest"]
        execution_image_config_digest = delivery["image_config_digest"]
        execution_layer_digests = delivery["layer_digests"]
        execution_diff_ids = delivery["diff_ids"]
        runtime_executions.update({f"mount_{key}": value for key, value in delivery["executions"].items()})

    image_config = image_inspection.get("Config") or {}
    effective_environment = _image_environment(image_config)
    for key, value in (container_environment or {}).items():
        if not isinstance(key, str) or not key or "=" in key or "\0" in key or not isinstance(value, str) or "\0" in value:
            raise ValueError("invalid container environment entry")
        effective_environment[key] = value
    image_entrypoint = _string_list(image_config.get("Entrypoint"), "image Entrypoint")
    image_cmd = _string_list(image_config.get("Cmd"), "image Cmd")
    if entrypoint is not None and (not isinstance(entrypoint, str) or "\0" in entrypoint):
        raise ValueError("container entrypoint override must be a string without NUL")
    effective_entrypoint = image_entrypoint if entrypoint is None else ([entrypoint] if entrypoint else [])
    effective_command = [*effective_entrypoint, *(image_cmd if command_arguments is None else command_arguments)]
    if not effective_command:
        raise ValueError("selected image and command provide no in-container executable")
    effective_working_dir = working_dir or image_config.get("WorkingDir") or "/"
    effective_working_dir = _container_path(effective_working_dir, "container working directory")
    effective_user = user if user is not None else image_config.get("User") or f"{os.getuid()}:{os.getgid()}"
    if not isinstance(effective_user, str) or "\0" in effective_user:
        raise ValueError("invalid container user")
    effective_groups = []
    if user is None and not image_config.get("User"):
        effective_groups = list(dict.fromkeys(str(group) for group in [os.getgid(), *os.getgroups()]))

    container_name = f"rocm-evidence-{_slug(execution_id)}-{uuid.uuid4().hex[:16]}"
    cidfile = evidence_root / f"{hashlib.sha256(execution_id.encode()).hexdigest()[:24]}.cid"
    if cidfile.exists():
        cidfile.unlink()
    argv = [
        docker, "run", "--network=none", "--read-only",
        "--ipc=private", "--cgroupns=private",
        "--cap-drop=ALL", "--security-opt=no-new-privileges",
        "--name", container_name, "--cidfile", str(cidfile),
    ]
    if entrypoint is not None:
        argv.extend(["--entrypoint", entrypoint])
    for mount in normalized_mounts:
        if mount.get("sealed") is True and mount["read_only"]:
            continue
        option = f"type=bind,source={mount['source']},target={mount['target']}"
        if mount["read_only"]:
            option += ",readonly"
        argv.extend(["--mount", option])
    for device in devices:
        argv.extend(["--device", f"{device['source']}:{device['target']}"])
    for key, value in sorted(effective_environment.items()):
        argv.extend(["--env", f"{key}={value}"])
    if working_dir is not None or image_config.get("WorkingDir"):
        argv.extend(["--workdir", effective_working_dir])
    if effective_user:
        argv.extend(["--user", effective_user])
    effective_stop_timeout = stop_timeout if stop_timeout is not None else image_config.get("StopTimeout")
    if effective_stop_timeout is not None:
        if not isinstance(effective_stop_timeout, int) or isinstance(effective_stop_timeout, bool) or effective_stop_timeout < 0:
            raise ValueError("container stop_timeout must be a nonnegative integer")
        argv.extend(["--stop-timeout", str(effective_stop_timeout)])
    for group in effective_groups:
        argv.extend(["--group-add", group])
    launch_image_index = len(argv)
    argv.append(local_config_digest)
    if command_arguments is not None:
        argv.extend(command_arguments)

    observed: dict[str, Any] = {
        "confinement_verified": False,
        "daemon_userns_remapping": _docker_userns_remapping(runtime_identity.get("docker_info") or {}),
    }

    def observe(process: Any) -> None:
        _inspect_container_on_spawn(
            process,
            docker=docker,
            cidfile=cidfile,
            resolved_image_id=local_config_digest,
            evidence_root=evidence_root,
            execution_id=execution_id,
            acceptance_run_id=acceptance_run_id,
            environment=environment_map,
            source_commit=source_commit,
            source_tree_digest=source_tree_digest,
            timeout_seconds=inspect_timeout_seconds,
            observed=observed,
        )
        if observed.get("confinement_verified") and observed.get("inspection") is not None:
            inspection_path = _evidence_path(evidence_root, execution_id, "container-inspection")
            _write_record(inspection_path, {
                "schema_version": _OCI_RUNTIME_SCHEMA_VERSION,
                "record_type": "oci_container_inspection",
                "execution_id": execution_id,
                "acceptance_run_id": acceptance_run_id,
                "container_id": observed.get("container_id"),
                "inspection": observed["inspection"],
                "namespace_evidence": observed.get("namespaces"),
            })
            observed["inspection_path"] = str(inspection_path)
            observed["inspection_digest"] = file_digest(inspection_path)
            if on_inspect is not None:
                on_inspect({
                    "container_id": observed["container_id"],
                    "process_id": observed["inspection"]["State"]["Pid"],
                    "inspection_path": observed["inspection_path"],
                    "inspection_digest": observed["inspection_digest"],
                    "inspection": observed["inspection"],
                    "namespace_evidence": observed.get("namespaces"),
                })

    launch_execution, launch_evidence, stdout, stderr = _invoke(
        argv,
        cwd=cwd,
        evidence_root=evidence_root,
        execution_id=execution_id,
        acceptance_run_id=acceptance_run_id,
        parent_execution_id=parent_execution_id,
        environment=environment_map,
        source_commit=source_commit,
        source_tree_digest=source_tree_digest,
        execution_backend="oci",
        image_manifest_digest=execution_image_manifest_digest,
        image_config_digest=execution_image_config_digest,
        container_command=effective_command,
        container_environment=effective_environment,
        container_working_dir=effective_working_dir,
        container_user=effective_user,
        runtime_identity=runtime_identity,
        mounts=normalized_mounts,
        devices=devices,
        on_spawn=observe,
        on_complete=on_complete,
        require_success=False,
    )
    terminal = launch_evidence["terminal"]
    if terminal["argv"][launch_image_index:launch_image_index + 1] != [local_config_digest]:
        raise ValueError("OCI launch image argument does not match the selected config digest")
    if not observed.get("container_id"):
        try:
            completed_container_id = cidfile.read_text().strip() or None
        except FileNotFoundError:
            completed_container_id = None
        if completed_container_id:
            observed.pop("discovery_error", None)
            _inspect_container_on_spawn(
                None,
                docker=docker,
                cidfile=cidfile,
                resolved_image_id=local_config_digest,
                evidence_root=evidence_root,
                execution_id=execution_id,
                acceptance_run_id=acceptance_run_id,
                environment=environment_map,
                source_commit=source_commit,
                source_tree_digest=source_tree_digest,
                timeout_seconds=inspect_timeout_seconds,
                observed=observed,
            )
    _assert_mounts_unchanged(normalized_mounts)
    inspection = observed.get("inspection")
    if not observed["confinement_verified"]:
        detail = observed.get("inspect_error") or observed.get("discovery_error") or "no verified container inspection"
        raise ValueError(f"inspected container failed confinement verification: {detail}")
    actual_command = effective_command
    actual_environment = effective_environment
    actual_working_dir = effective_working_dir
    actual_user = effective_user
    actual_groups = effective_groups
    actual_stop_timeout = effective_stop_timeout
    actual_mounts: Any = normalized_mounts
    actual_devices: Any = devices
    if inspection is not None:
        inspected_config = inspection.get("Config") or {}
        inspected_path = inspection.get("Path")
        inspected_args = inspection.get("Args") or []
        if isinstance(inspected_path, str) and isinstance(inspected_args, list):
            actual_command = [inspected_path, *inspected_args]
            if actual_command != effective_command:
                raise ValueError(f"inspected container command differs from the selected image/command: {actual_command} != {effective_command}")
        actual_environment = _image_environment(inspected_config)
        actual_working_dir = inspected_config.get("WorkingDir") or "/"
        actual_user = inspected_config.get("User") or ""
        actual_stop_timeout = inspected_config.get("StopTimeout")
        if actual_stop_timeout != effective_stop_timeout:
            raise ValueError(f"inspected container stop timeout differs from the selected value: {actual_stop_timeout!r} != {effective_stop_timeout!r}")
        actual_groups = (inspection.get("HostConfig") or {}).get("GroupAdd") or []
        if actual_groups != effective_groups:
            raise ValueError(f"inspected container supplementary groups differ from the selected identity: {actual_groups} != {effective_groups}")
        actual_mounts = inspection.get("Mounts") or []
        actual_devices = (inspection.get("HostConfig") or {}).get("Devices") or []
        actual_by_target = {
            mount.get("Destination"): mount
            for mount in actual_mounts
            if isinstance(mount, dict) and isinstance(mount.get("Destination"), str)
        }
        for requested in normalized_mounts:
            if requested.get("sealed") is True and requested["read_only"]:
                continue
            actual = actual_by_target.get(requested["target"])
            if actual is None or actual.get("RW") != (not requested["read_only"]):
                raise ValueError(f"inspected bind mount does not preserve requested read-only state: {requested['target']}")

    inspection_path = observed.get("inspection_path")
    inspection_digest = observed.get("inspection_digest")
    if inspection is not None and inspection_path is None:
        inspection_path = _evidence_path(evidence_root, execution_id, "container-inspection")
        _write_record(inspection_path, {
            "schema_version": _OCI_RUNTIME_SCHEMA_VERSION,
            "record_type": "oci_container_inspection",
            "execution_id": execution_id,
            "acceptance_run_id": acceptance_run_id,
            "container_id": observed.get("container_id"),
            "inspection": inspection,
            "namespace_evidence": observed.get("namespaces"),
        })
        inspection_digest = file_digest(inspection_path)
    container_id = observed.get("container_id")
    if not container_id:
        try:
            container_id = cidfile.read_text().strip() or None
        except FileNotFoundError:
            container_id = None
    if container_id:
        _verify_cidfile_container_id(cidfile, container_id)
    container_exit = launch_execution["exit_code"] if container_id else None
    result = {
        "schema_version": _OCI_RUNTIME_SCHEMA_VERSION,
        "record_type": "oci_container_run",
        "execution_id": execution_id,
        "acceptance_run_id": acceptance_run_id,
        "parent_execution_id": parent_execution_id,
        "source_commit": source_commit,
        "source_tree_digest": source_tree_digest,
        "execution": launch_execution,
        "runtime_executions": runtime_executions,
        "image_load_execution": load_execution,
        "native_oci_load_execution": native_oci_load_execution,
        "image_export_execution": image_export_execution,
        "docker_load_conversion": load_conversion,
        "archive_inspection": archive_inspection,
        "layer_digests": archive_inspection["layer_digests"] if archive_inspection else None,
        "diff_ids": archive_inspection["diff_ids"] if archive_inspection else image_inspection.get("RootFS", {}).get("Layers"),
        "image_archive": archive_identity,
        "image_inspect_execution": image_execution,
        "container_inspect_execution": observed.get("execution"),
        "runtime_identity": runtime_identity,
        "image_reference": image,
        "image_repository_digests": image_inspection.get("RepoDigests") or [],
        "resolved_image_id": local_config_digest,
        "image_manifest_digest": image_manifest_digest,
        "image_config_digest": image_config_digest,
        "execution_image_reference": delivery["derived_reference"] if delivery else None,
        "execution_image_manifest_digest": execution_image_manifest_digest,
        "execution_image_config_digest": execution_image_config_digest,
        "execution_layer_digests": execution_layer_digests,
        "execution_diff_ids": execution_diff_ids,
        "mount_delivery": delivery,
        "image_inspection": image_inspection,
        "container_name": container_name,
        "container_id": container_id,
        "cidfile_path": str(cidfile),
        "host_argv": terminal["argv"],
        "host_command": terminal["command"],
        "container_command": shlex.join(actual_command),
        "container_argv": actual_command,
        "entrypoint_override": entrypoint,
        "container_environment": dict(sorted(actual_environment.items())),
        "container_working_dir": actual_working_dir,
        "container_user": actual_user,
        "container_stop_timeout": actual_stop_timeout,
        "container_groups": actual_groups,
        "requested_mounts": normalized_mounts,
        "actual_mounts": actual_mounts,
        "devices": devices,
        "actual_devices": actual_devices,
        "namespace_evidence": observed.get("namespaces"),
        "confinement_verified": observed["confinement_verified"],
        "observation_error": observed.get("discovery_error") or observed.get("inspect_error") or terminal.get("observer_error"),
        "container_inspection_path": str(inspection_path) if inspection_path else None,
        "container_inspection_digest": inspection_digest,
        "docker_run_exit_code": launch_execution["exit_code"],
        "container_exit_code": container_exit,
        "exit_code": container_exit if container_exit is not None else launch_execution["exit_code"],
        "in_container_output": {
            "stdout_path": terminal["stdout_path"],
            "stdout_digest": terminal["stdout_digest"],
            "stdout_bytes": len(stdout),
            "stderr_path": terminal["stderr_path"],
            "stderr_digest": terminal["stderr_digest"],
            "stderr_bytes": len(stderr),
        },
        "measured_interval": {
            "started_wall_ns": terminal["started_wall_ns"],
            "ended_wall_ns": terminal["ended_wall_ns"],
            "wall_duration_ns": terminal["wall_duration_ns"],
            "started_monotonic_ns": terminal["started_monotonic_ns"],
            "ended_monotonic_ns": terminal["ended_monotonic_ns"],
            "monotonic_duration_ns": terminal["monotonic_duration_ns"],
        },
        "record_path": str(_evidence_path(evidence_root, execution_id, "oci-run")),
    }
    result = _write_record(Path(result["record_path"]), result)
    if require_success and result["exit_code"] != 0:
        raise RuntimeError(f"container {execution_id} exited {result['exit_code']}; evidence is {result['record_path']}")
    return result


def _docker_container_not_found(exit_code: int, stderr: bytes, container_id: str) -> bool:
    message = stderr.decode("utf-8", errors="replace")
    return exit_code != 0 and re.search(rf"No such container:\s*{re.escape(container_id)}(?:\s|$)", message) is not None


@wraps(_run_container)
def run_container(**kwargs: Any) -> dict[str, Any]:
    result = None
    original_error = None
    execution_id = kwargs["execution_id"]
    evidence_root = Path(kwargs["evidence_root"])
    identity = hashlib.sha256(execution_id.encode()).hexdigest()[:24]
    cidfile = evidence_root / f"{identity}.cid"
    try:
        result = _run_container(**kwargs)
    except Exception as error:
        original_error = error
        raise
    finally:
        container_id = None
        try:
            container_id = cidfile.read_text().strip() or None
        except FileNotFoundError:
            pass
        if container_id:
            docker_cli = result["runtime_identity"]["docker_cli_path"] if result is not None else kwargs.get("docker", "docker")
            cleanup = None
            absence = None
            cleanup_errors = []
            try:
                cleanup, _, _, _ = _invoke(
                    [docker_cli, "rm", "--force", container_id],
                    cwd=Path(kwargs["cwd"]).resolve(strict=True) if kwargs.get("cwd") is not None else evidence_root,
                    evidence_root=evidence_root,
                    execution_id=_unique_execution_id(execution_id, "container-remove"),
                    acceptance_run_id=kwargs["acceptance_run_id"],
                    parent_execution_id=execution_id,
                    environment=_docker_environment(kwargs.get("environment")),
                    source_commit=kwargs.get("source_commit"),
                    source_tree_digest=kwargs.get("source_tree_digest"),
                    require_success=True,
                )
            except Exception as error:
                cleanup_errors.append(error)
            cleanup_id = cleanup["execution_id"] if cleanup is not None else _unique_execution_id(execution_id, "container-remove")
            try:
                absence, _, _, absence_stderr = _invoke(
                    [docker_cli, "container", "inspect", container_id],
                    cwd=Path(kwargs["cwd"]).resolve(strict=True) if kwargs.get("cwd") is not None else evidence_root,
                    evidence_root=evidence_root,
                    execution_id=_unique_execution_id(execution_id, "container-absent"),
                    acceptance_run_id=kwargs["acceptance_run_id"],
                    parent_execution_id=cleanup_id,
                    environment=_docker_environment(kwargs.get("environment")),
                    source_commit=kwargs.get("source_commit"),
                    source_tree_digest=kwargs.get("source_tree_digest"),
                    require_success=False,
                )
                if not _docker_container_not_found(absence["exit_code"], absence_stderr, container_id):
                    raise RuntimeError(f"container {container_id} absence was not established after cleanup")
            except Exception as error:
                cleanup_errors.append(error)
            if result is not None:
                if cleanup is not None:
                    result["cleanup_execution"] = cleanup
                if absence is not None:
                    result["absence_execution"] = absence
                result = _write_record(Path(result["record_path"]), result)
            if cleanup_errors:
                if original_error is not None:
                    raise ExceptionGroup("OCI run and cleanup failed", [original_error, *cleanup_errors])
                if len(cleanup_errors) == 1:
                    raise cleanup_errors[0]
                raise ExceptionGroup("OCI cleanup failed", cleanup_errors)
    return result


def _probe_events(run: dict[str, Any], expected_kind: str) -> list[dict[str, Any]]:
    events = []
    for stream_name in ("stdout", "stderr"):
        output = run["in_container_output"]
        path = Path(output[f"{stream_name}_path"])
        for line_number, line in enumerate(path.read_bytes().splitlines(), 1):
            if b'"rocm_confinement_event"' not in line:
                continue
            try:
                event = json.loads(line)
            except (UnicodeError, json.JSONDecodeError) as error:
                raise ValueError(f"malformed JSON event in {path}:{line_number}") from error
            if not isinstance(event, dict):
                raise ValueError(f"non-object confinement event in {path}:{line_number}")
            if event.get("rocm_confinement_event") != 1 or event.get("kind") != expected_kind:
                raise ValueError(f"unexpected confinement event in {path}:{line_number}")
            events.append({
                "event": event,
                "source_path": str(path),
                "source_digest": output[f"{stream_name}_digest"],
                "stream": stream_name,
                "line": line_number,
            })
    return events


def _denial_observed(run: dict[str, Any], events: list[dict[str, Any]], *, manager: str | None = None) -> bool:
    if run["container_exit_code"] is None or run["container_exit_code"] == 0 or not events:
        return False
    for bound in events:
        event = bound["event"]
        if event.get("result") != "denied" or not isinstance(event.get("operation"), str) or not event["operation"]:
            return False
        if event.get("observed_exit") != run["container_exit_code"] or isinstance(event.get("observed_exit"), bool):
            return False
        if manager is not None and event.get("manager") != manager:
            return False
    return True


def run_host_driver_confinement(
    *,
    image: str,
    driver_command: Iterable[str],
    network_probe_command: Iterable[str],
    package_manager_probes: Mapping[str, Iterable[str]],
    sealed_dependencies: Iterable[Mapping[str, Any]],
    allowlisted_tools: Iterable[Mapping[str, Any]],
    evidence_root: Path,
    execution_id: str,
    acceptance_run_id: str,
    writable_mounts: Iterable[Mapping[str, Any]] = (),
    image_manifest_digest: str | None = None,
    image_config_digest: str | None = None,
    image_archive: Path | None = None,
    container_environment: Mapping[str, str] | None = None,
    working_dir: str | None = None,
    user: str | None = None,
    entrypoint: str | None = "",
    rocm_devices: bool = False,
    parent_execution_id: str | None = None,
    environment: Mapping[str, str] | None = None,
    docker: str = "docker",
    cwd: Path | None = None,
    source_commit: str | None = None,
    source_tree_digest: str | None = None,
) -> dict[str, Any]:
    """Run a host driver and derive denial only from observed in-container probe events."""
    sealed_dependencies = list(sealed_dependencies)
    allowlisted_tools = list(allowlisted_tools)
    sealed_mounts = _normalize_mounts(sealed_dependencies, force_read_only=True)
    tool_mounts = _normalize_mounts(allowlisted_tools, force_read_only=True)
    output_mounts = _normalize_mounts(writable_mounts)
    mounts = [*sealed_dependencies, *allowlisted_tools]
    common = {
        "image": image,
        "evidence_root": Path(evidence_root),
        "acceptance_run_id": acceptance_run_id,
        "image_manifest_digest": image_manifest_digest,
        "image_config_digest": image_config_digest,
        "image_archive": image_archive,
        "container_environment": container_environment,
        "working_dir": working_dir,
        "user": user,
        "entrypoint": entrypoint,
        "rocm_devices": rocm_devices,
        "environment": environment,
        "docker": docker,
        "cwd": cwd,
        "source_commit": source_commit,
        "source_tree_digest": source_tree_digest,
    }
    driver = run_container(
        **common,
        execution_id=execution_id,
        command=driver_command,
        mounts=[*mounts, *writable_mounts],
        parent_execution_id=parent_execution_id,
    )
    network_probe = run_container(
        **common,
        execution_id=_unique_execution_id(execution_id, "network-probe"),
        command=network_probe_command,
        mounts=mounts,
        parent_execution_id=execution_id,
    )
    network_events = _probe_events(network_probe, "network")
    network_denied = _denial_observed(network_probe, network_events)
    package_results = []
    for manager, probe_command in sorted(package_manager_probes.items()):
        if not isinstance(manager, str) or not manager:
            raise ValueError("package manager probe names must be nonempty strings")
        manager_identity = hashlib.sha256(manager.encode()).hexdigest()[:8]
        probe = run_container(
            **common,
            execution_id=_unique_execution_id(execution_id, f"package-{_slug(manager)}-{manager_identity}"),
            command=probe_command,
            mounts=mounts,
            parent_execution_id=execution_id,
        )
        events = _probe_events(probe, "package_manager")
        package_results.append({
            "manager": manager,
            "run": probe,
            "events": events,
            "denied": _denial_observed(probe, events, manager=manager),
        })
    result = {
        "schema_version": _OCI_RUNTIME_SCHEMA_VERSION,
        "record_type": "host_driver_confinement",
        "execution_id": execution_id,
        "acceptance_run_id": acceptance_run_id,
        "parent_execution_id": parent_execution_id,
        "driver": driver,
        "sealed_dependency_mounts": sealed_mounts,
        "allowlisted_tool_mounts": tool_mounts,
        "writable_mounts": output_mounts,
        "network_probe": network_probe,
        "network_events": network_events,
        "network_denied": network_denied,
        "network_disabled": network_denied,
        "package_manager_probes": package_results,
        "package_managers_denied": bool(package_results) and all(probe["denied"] for probe in package_results),
        "package_managers_disabled": bool(package_results) and all(probe["denied"] for probe in package_results),
        "record_path": str(_evidence_path(Path(evidence_root), execution_id, "host-driver-confinement")),
    }
    _assert_mounts_unchanged([*sealed_mounts, *tool_mounts])
    return _write_record(Path(result["record_path"]), result)


def build_image_classic(
    *,
    context_path: Path,
    definition_path: Path,
    output_archive: Path,
    output_layout: Path,
    evidence_root: Path,
    execution_id: str,
    acceptance_run_id: str,
    parent_execution_id: str | None = None,
    environment: Mapping[str, str] | None = None,
    docker: str = "docker",
    image_reference: str | None = None,
    image_id: str | None = None,
    local_base_layouts: Mapping[str, Path] | None = None,
    platform: str | None = None,
    cwd: Path | None = None,
    source_commit: str | None = None,
    source_tree_digest: str | None = None,
) -> dict[str, Any]:
    context = Path(context_path).resolve(strict=True)
    definition = Path(definition_path).resolve(strict=True)
    if not context.is_dir() or not definition.is_file():
        raise ValueError("context_path must be a directory and definition_path a regular file")
    evidence_root = Path(evidence_root).resolve(strict=False)
    evidence_root.mkdir(parents=True, exist_ok=True)
    archive = _require_new_output(Path(output_archive), "output_archive")
    layout = _require_new_output(Path(output_layout), "output_layout")
    cwd = Path(cwd).resolve(strict=True) if cwd is not None else context
    environment_map = _docker_environment(environment)
    docker = str(resolve_executable(docker, cwd, environment_map))
    image_reference = image_reference or f"deepstream-rocm-evidence:{_slug(execution_id)}-{uuid.uuid4().hex}"
    image_id = image_id or image_reference
    definition_bytes = definition.read_bytes()
    definition_digest = "sha256:" + hashlib.sha256(definition_bytes).hexdigest()
    definition_text = definition_bytes.decode()
    docker_external_image_references(definition_text, {})
    context_digest, context_entries = _tree_identity(context)
    sealed_root, sealed_context = _seal_build_context(context, evidence_root, execution_id)
    sealed_context_digest, sealed_context_entries = _tree_identity(sealed_context)
    if sealed_context_digest != context_digest or sealed_context_entries != context_entries:
        raise ValueError("source context changed while sealing Docker build inputs")
    runtime_identity, runtime_executions = _runtime_identity(
        docker,
        buildx=False,
        cwd=cwd,
        evidence_root=evidence_root,
        execution_id=execution_id,
        acceptance_run_id=acceptance_run_id,
        parent_execution_id=parent_execution_id,
        environment=environment_map,
        source_commit=source_commit,
        source_tree_digest=source_tree_digest,
    )
    local_base_inputs, base_executions = _prove_local_base_layouts(
        definition=definition,
        build_args={},
        local_base_layouts=local_base_layouts,
        docker=docker,
        cwd=cwd,
        evidence_root=evidence_root,
        execution_id=execution_id,
        acceptance_run_id=acceptance_run_id,
        parent_execution_id=parent_execution_id,
        environment=environment_map,
        runtime_identity=runtime_identity,
        source_commit=source_commit,
        source_tree_digest=source_tree_digest,
        definition_text=definition_text,
        sealed_root=sealed_root,
    )
    runtime_executions.update(base_executions)
    sealed_definition_text, sealed_build_args = docker_pin_build_definition(definition_text, {}, local_base_inputs, execution_id)
    sealed_definition = sealed_root / "definition.Dockerfile"
    sealed_definition.write_bytes(sealed_definition_text.encode())
    sealed_definition_digest = file_digest(sealed_definition)
    iid_path = _require_new_output(evidence_root / f"{hashlib.sha256(execution_id.encode()).hexdigest()[:24]}.iid", "classic image ID")
    argv = [docker, "build", "--network=none", "--pull=false", "--file", str(sealed_definition), "--tag", image_reference, "--iidfile", str(iid_path)]
    for entry in local_base_inputs:
        if entry["build_context"] is not None:
            argv.extend(["--build-context", entry["build_context"]])
    for key, value in sorted(sealed_build_args.items()):
        if not key or not isinstance(value, str):
            raise ValueError("build args require nonempty names and string values")
        argv.extend(["--build-arg", f"{key}={value}"])
    if platform is not None:
        argv.extend(["--platform", platform])
    with _immutable_build_delivery(sealed_context, sealed_context_entries, sealed_definition, sealed_definition_text, sealed_root) as delivery:
        argv[argv.index("--file") + 1] = delivery["build_definition_argument"]
        argv.append(delivery["build_context_argument"])
        build_execution, build_evidence, _, build_stderr = _invoke(
            argv,
            cwd=cwd,
            evidence_root=evidence_root,
            execution_id=execution_id,
            acceptance_run_id=acceptance_run_id,
            parent_execution_id=parent_execution_id,
            environment=environment_map,
            source_commit=source_commit,
            source_tree_digest=source_tree_digest,
            runtime_identity=runtime_identity,
            require_success=False,
        )
        expected_request = "/context.tar"
        if delivery["context_requests"] not in ([], [expected_request]):
            raise ValueError(f"immutable build context request census mismatch: {delivery['context_requests']}")
        expected_definition_request = "/definition.Dockerfile"
        if delivery["definition_requests"] != [expected_definition_request]:
            raise ValueError(f"immutable build definition request census mismatch: {delivery['definition_requests']} != {[expected_definition_request]}")
    if build_execution["exit_code"] != 0:
        raise RuntimeError(f"classic Docker build failed: {build_stderr.decode('utf-8', errors='replace')[-4000:]}")
    for index, entry in enumerate(local_base_inputs):
        if entry["build_context"] is not None and _tree_identity(Path(entry["build_rootfs_path"]), image_root=True)[0] != entry["build_rootfs_digest"]:
            raise ValueError(f"sealed build rootfs changed during the build: {entry['build_rootfs_path']}")
        entry["frontend_inspection"] = _inspect_frontend_alias(
            entry=entry, index=index, docker=docker, cwd=cwd, evidence_root=evidence_root,
            execution_id=execution_id, acceptance_run_id=acceptance_run_id, environment=environment_map,
            runtime_identity=runtime_identity, source_commit=source_commit, source_tree_digest=source_tree_digest,
        )
        runtime_executions[f"base_frontend_inspect_{index}"] = entry["frontend_inspection"]["execution"]
        if entry["frontend_pin_execution"] is not None:
            entry["frontend_events"] = _verify_frontend_tag_events(
                entry=entry, index=index, docker=docker, cwd=cwd, evidence_root=evidence_root,
                execution_id=execution_id, acceptance_run_id=acceptance_run_id, environment=environment_map,
                runtime_identity=runtime_identity, source_commit=source_commit, source_tree_digest=source_tree_digest,
                build_execution=build_evidence,
            )
            runtime_executions[f"base_frontend_events_{index}"] = entry["frontend_events"]["execution"]
        else:
            entry["frontend_events"] = None
    if _tree_identity(context)[0] != context_digest or file_digest(definition) != definition_digest:
        raise ValueError("OCI build context or definition changed during the build")
    if _tree_identity(sealed_context)[0] != sealed_context_digest or file_digest(sealed_definition) != sealed_definition_digest:
        raise ValueError("sealed OCI build inputs changed during the build")
    image_iid = iid_path.read_text().strip()
    if re.fullmatch(r"sha256:[0-9a-f]{64}", image_iid) is None:
        raise ValueError("classic build did not produce a valid immutable image ID")
    save_execution, _, _, save_stderr = _invoke(
        [docker, "save", "--output", str(archive), image_iid],
        cwd=cwd,
        evidence_root=evidence_root,
        execution_id=f"{execution_id}-save",
        acceptance_run_id=acceptance_run_id,
        parent_execution_id=execution_id,
        environment=environment_map,
        source_commit=source_commit,
        source_tree_digest=source_tree_digest,
        runtime_identity=runtime_identity,
        require_success=False,
    )
    if save_execution["exit_code"] != 0:
        raise RuntimeError(f"classic Docker save failed: {save_stderr.decode('utf-8', errors='replace')[-4000:]}")
    archive_digest = file_digest(archive)
    archive_evidence = _inspect_oci_archive(
        archive,
        image_reference,
        evidence_root=evidence_root,
        execution_id=execution_id,
        acceptance_run_id=acceptance_run_id,
        expected_manifest_digest=None,
        expected_config_digest=image_iid,
        execution_context={
            "evidence_root": evidence_root,
            "execution_id": f"{execution_id}-loader-cache",
            "acceptance_run_id": acceptance_run_id,
            "parent_execution_id": execution_id,
            "environment": environment_map,
            "source_commit": source_commit,
            "source_tree_digest": source_tree_digest,
        },
        output_layout=layout,
        image_id=image_id,
    )
    inspection = archive_evidence["inspection"]
    manifest_digest = archive_evidence["image_manifest_digest"]
    config_digest = archive_evidence["image_config_digest"]
    if config_digest != image_iid:
        raise ValueError(f"classic archive image identity mismatch: {config_digest} != {image_iid}")
    layer_digests = archive_evidence["layer_digests"]
    layout_digest, _ = _tree_identity(layout)
    inspection_path = _evidence_path(evidence_root, execution_id, "oci-inspection")
    inspection_document = _write_record(
        inspection_path,
        {
            "schema_version": _OCI_RUNTIME_SCHEMA_VERSION,
            "record_type": "oci_layout_inspection",
            "execution_id": execution_id,
            "acceptance_run_id": acceptance_run_id,
            "image_reference": image_reference,
            "inspection": inspection,
        },
    )
    runtime_executions["save"] = save_execution
    result = {
        "schema_version": _OCI_RUNTIME_SCHEMA_VERSION,
        "record_type": "oci_image_build",
        "execution_id": execution_id,
        "acceptance_run_id": acceptance_run_id,
        "parent_execution_id": parent_execution_id,
        "source_commit": source_commit,
        "source_tree_digest": source_tree_digest,
        "execution": build_execution,
        "runtime_executions": runtime_executions,
        "runtime_identity": runtime_identity,
        "builder": "docker",
        "build_args": {},
        "local_base_inputs": local_base_inputs,
        "image_iid": image_iid,
        "image_id": image_id,
        "iid_path": str(iid_path),
        "iid_digest": file_digest(iid_path),
        "image_reference": image_reference,
        "image_reference_annotations": [image_reference],
        "context_path": str(context),
        "context_digest": context_digest,
        "context_entries": context_entries,
        "sealed_context_path": str(sealed_context),
        "sealed_context_digest": sealed_context_digest,
        "sealed_context_entries": sealed_context_entries,
        "definition_path": str(definition),
        "definition_digest": definition_digest,
        "sealed_definition_path": str(sealed_definition),
        "sealed_definition_digest": sealed_definition_digest,
        "build_definition_argument": delivery["build_definition_argument"],
        "build_context_argument": delivery["build_context_argument"],
        "sealed_context_archive_path": delivery["sealed_context_archive_path"],
        "sealed_context_archive_digest": delivery["sealed_context_archive_digest"],
        "sealed_context_archive_entries": delivery["sealed_context_archive_entries"],
        "context_requests": list(delivery["context_requests"]),
        "definition_requests": list(delivery["definition_requests"]),
        "sealed_build_args": dict(sorted(sealed_build_args.items())),
        "oci_archive_path": str(archive),
        "oci_archive_digest": archive_digest,
        "oci_layout_path": str(layout),
        "oci_layout_digest": layout_digest,
        "archive_inspection": archive_evidence,
        "oci_index_digest": inspection["index_digest"],
        "image_manifest_digest": manifest_digest,
        "image_config_digest": config_digest,
        "layer_digests": layer_digests,
        "diff_ids": inspection["diff_ids"],
        "oci_inspection_path": str(inspection_path),
        "oci_inspection_digest": file_digest(inspection_path),
        "oci_inspection_record_digest": inspection_document["record_digest"],
        "record_path": str(_evidence_path(evidence_root, execution_id, "oci-build")),
    }
    return _write_record(Path(result["record_path"]), result)
