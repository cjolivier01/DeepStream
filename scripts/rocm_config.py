# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import configparser
import hashlib
import json
import math
import posixpath
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

__all__ = ["canonicalizer_digest", "canonicalize_configuration", "canonicalize_pair"]

_BACKENDS = ("amd", "nvidia")
_MAPPING_FIELDS = {
    "id",
    "semantic_group",
    "semantic_key",
    "semantic_value",
    "amd_group",
    "amd_key",
    "amd_value",
    "nvidia_group",
    "nvidia_key",
    "nvidia_value",
    "execution_only",
    "reviewers",
    "configuration_root",
    "backend_input_key",
    "backend_sidecar_key",
}
_INTEGER_RE = re.compile(r"[+-]?[0-9]+\Z")
_FLOAT_RE = re.compile(
    r"[+-]?(?:(?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|"
    r"[0-9]+[eE][+-]?[0-9]+)\Z"
)
_NONFINITE_RE = re.compile(r"[+-]?(?:nan|inf(?:inity)?)\Z", re.IGNORECASE)
_WINDOWS_ABSOLUTE_RE = re.compile(r"[A-Za-z]:[\\/]")
_FILE_ABSOLUTE_RE = re.compile(r"file:(?://)?/", re.IGNORECASE)
_BACKEND_NAME_RE = re.compile(r"(?<![A-Za-z0-9])(?:amd|nvidia)(?![A-Za-z0-9])", re.IGNORECASE)
_ENGINE_FILE_RE = re.compile(r"\.(?:engine|plan|trt)(?:$|[?#])", re.IGNORECASE)
_IDENTITY_KEY_RE = re.compile(
    r"(?:^|[/-])(?:"
    r"(?:model-)?engine-(?:file|path|cache|id|identity|digest)|"
    r"(?:engine-)?cache-(?:file|path|dir|directory|key|id|identity|digest|location)|"
    r"container-(?:image|cache|id|identity|digest)|"
    r"(?:container|image)-(?:cache|id|identity|digest)"
    r")(?:$|[/-])"
)

_Scalar = str | bool | int | float
_Location = tuple[str, str]


@dataclass(frozen=True)
class _Property:
    raw: str
    value: _Scalar
    source: str


@dataclass
class _ParsedConfiguration:
    properties: dict[_Location, _Property]
    raw: dict[str, dict[str, str]]
    source_files: dict[str, str]
    root_path: str


@dataclass(frozen=True)
class _Binding:
    group: str
    key: str
    expected: _Scalar


@dataclass(frozen=True)
class _Mapping:
    label: str
    semantic_group: str
    semantic_key: str
    semantic_value: _Scalar
    execution_only: bool
    bindings: tuple[tuple[str, _Binding], ...]
    configuration_root: str
    backend_input_key: str
    backend_sidecar_key: str

    def binding(self, backend: str) -> _Binding | None:
        for candidate, binding in self.bindings:
            if candidate == backend:
                return binding
        return None


def _fail(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _sha256(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def canonicalizer_digest() -> str:
    return _sha256(Path(__file__).resolve().read_bytes())


def _relative_path(value: Any, label: str) -> str:
    _fail(isinstance(value, str) and bool(value), f"{label} must be a nonempty relative POSIX path")
    _fail("\x00" not in value, f"{label} contains NUL")
    _fail("\\" not in value, f"{label} contains a backslash: {value!r}")
    _fail(not value.startswith("/"), f"{label} must be relative: {value!r}")
    _fail(not re.match(r"[A-Za-z]:", value), f"{label} must not have a drive prefix: {value!r}")
    parts = value.split("/")
    _fail(all(parts), f"{label} is not canonical: {value!r}")
    _fail(all(part not in (".", "..") for part in parts), f"{label} contains a dot path segment: {value!r}")
    _fail(not PurePosixPath(value).is_absolute(), f"{label} must be relative: {value!r}")
    return value


def _typed_value(value: _Scalar, label: str) -> _Scalar:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        _fail(math.isfinite(value), f"{label} must be finite")
        return value
    _fail(isinstance(value, str), f"{label} must be an immutable string, boolean, integer, or float")
    _fail("\x00" not in value, f"{label} contains NUL")
    _fail(bool(value), f"{label} must not be empty")
    lowered = value.lower()
    _fail(_NONFINITE_RE.fullmatch(value) is None, f"{label} must not be NaN or infinity")
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if _INTEGER_RE.fullmatch(value):
        return int(value, 10)
    if _FLOAT_RE.fullmatch(value):
        result = float(value)
        _fail(math.isfinite(result), f"{label} must be finite")
        return result
    return value


def _scalar_token(value: _Scalar) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


def _mapping_name(value: Any, label: str) -> str:
    _fail(isinstance(value, str) and bool(value), f"{label} must be a nonempty string")
    _fail(value == value.strip(), f"{label} has surrounding whitespace")
    _fail("\x00" not in value, f"{label} contains NUL")
    _fail(not any(character in value for character in "*?[]"), f"{label} must be exact, not a wildcard")
    return value


def _mapping_value(value: Any, label: str) -> _Scalar:
    if isinstance(value, str):
        _fail(bool(value) and value == value.strip(), f"{label} must be nonempty and free of surrounding whitespace")
        _fail("*" not in value, f"{label} must be exact, not a wildcard")
    _fail(not isinstance(value, (dict, list, set, tuple, bytearray)), f"{label} must be immutable")
    return _typed_value(value, label)


def _compile_mappings(mappings: list[dict]) -> tuple[_Mapping, ...]:
    _fail(isinstance(mappings, list), "mappings must be a list")
    compiled = []
    locations = {backend: {} for backend in _BACKENDS}
    semantic_locations = {}
    identifiers = set()
    for index, record in enumerate(mappings):
        path = f"mappings[{index}]"
        _fail(isinstance(record, dict), f"{path} must be an object")
        unknown = set(record) - _MAPPING_FIELDS
        _fail(not unknown, f"{path} has unsupported fields: {sorted(unknown)!r}")
        execution_only = record.get("execution_only", False)
        _fail(isinstance(execution_only, bool), f"{path}.execution_only must be a boolean")
        configuration_root = _relative_path(record.get("configuration_root", ""), f"{path}.configuration_root")
        backend_input_key = record.get("backend_input_key", "")
        _fail(isinstance(backend_input_key, str), f"{path}.backend_input_key must be a string")
        backend_sidecar_key = record.get("backend_sidecar_key", "")
        _fail(isinstance(backend_sidecar_key, str), f"{path}.backend_sidecar_key must be a string")
        if execution_only:
            _fail(bool(backend_input_key.strip()), f"{path}.backend_input_key is required for execution_only mappings")
        identifier = record.get("id", "")
        _fail(isinstance(identifier, str), f"{path}.id must be a string")
        if execution_only:
            _fail(bool(identifier.strip()), f"{path}.id is required for execution_only mappings")
        if identifier:
            _fail(identifier not in identifiers, f"duplicate mapping id {identifier!r}")
            identifiers.add(identifier)
        label = f"{path} ({identifier})" if identifier else path
        for field in ("semantic_group", "semantic_key", "semantic_value"):
            _fail(field in record, f"missing field {path}.{field}")
        semantic_group = _mapping_name(record["semantic_group"], f"{path}.semantic_group")
        semantic_key = _mapping_name(record["semantic_key"], f"{path}.semantic_key")
        semantic_value = _mapping_value(record["semantic_value"], f"{path}.semantic_value")
        semantic_location = (configuration_root, semantic_group, semantic_key)
        _fail(
            semantic_location not in semantic_locations,
            f"duplicate/overlapping semantic mapping {semantic_group}/{semantic_key}: "
            f"{semantic_locations.get(semantic_location)} and {label}",
        )
        semantic_locations[semantic_location] = label

        amd_explicit = any(field in record for field in ("amd_group", "amd_key", "amd_value"))
        nvidia_explicit = any(field in record for field in ("nvidia_group", "nvidia_key", "nvidia_value"))
        if execution_only:
            selected = []
            if amd_explicit or not nvidia_explicit:
                selected.append("amd")
            if nvidia_explicit or not amd_explicit:
                selected.append("nvidia")
        else:
            selected = list(_BACKENDS)
        bindings = []
        for backend in selected:
            group = _mapping_name(record.get(f"{backend}_group", semantic_group), f"{path}.{backend}_group")
            key = _mapping_name(record.get(f"{backend}_key", semantic_key), f"{path}.{backend}_key")
            _fail(key != "config-file", f"{label} must not map the structural config-file directive")
            expected = _mapping_value(record.get(f"{backend}_value", semantic_value), f"{path}.{backend}_value")
            location = (configuration_root, group, key)
            _fail(
                location not in locations[backend],
                f"duplicate/overlapping {backend} mapping {group}/{key}: "
                f"{locations[backend].get(location)} and {label}",
            )
            locations[backend][location] = label
            bindings.append((backend, _Binding(group, key, expected)))
        compiled.append(_Mapping(label, semantic_group, semantic_key, semantic_value, execution_only, tuple(bindings), configuration_root, backend_input_key, backend_sidecar_key))
    return tuple(compiled)


def _decode_source(path: str, data: bytes) -> str:
    _fail(isinstance(data, bytes), f"configuration {path} must be supplied as bytes")
    _fail(b"\x00" not in data, f"configuration {path} contains NUL")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"configuration {path} is not valid UTF-8") from error
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _read_configuration(root_path: str, files: dict[str, bytes], include_roots: dict[str, str] | None = None) -> _ParsedConfiguration:
    root_path = _relative_path(root_path, "root_path")
    include_roots = include_roots or {}
    _fail(isinstance(files, dict), "files must be an object mapping paths to bytes")
    for path in files:
        _relative_path(path, "configuration path")
    _fail(root_path in files, f"missing root configuration {root_path}")

    properties = {}
    raw = {}
    source_files = {}
    sections = {}
    seen = set()
    active = []

    def visit(path: str, parent_group: str | None = None) -> None:
        _fail(path in files, f"unresolved include {path}")
        _fail(path not in seen, f"duplicate inclusion of {path}")
        seen.add(path)
        active.append(path)
        data = files[path]
        source_files[path] = _sha256(data) if isinstance(data, bytes) else ""
        text = _decode_source(path, data)
        parser = configparser.ConfigParser(
            interpolation=None,
            strict=True,
            allow_no_value=False,
            delimiters=("=",),
            comment_prefixes=("#", ";"),
            inline_comment_prefixes=None,
            empty_lines_in_values=False,
            default_section="\x00",
        )
        parser.optionxform = str
        try:
            parser.read_string(text, source=path)
        except configparser.Error as error:
            raise ValueError(f"malformed INI configuration {path}: {error}") from error

        includes = []
        for parsed_group in parser.sections():
            group = parsed_group.strip()
            if parent_group:
                group = parent_group if group == "property" else f"{parent_group}/{group}"
            _fail(bool(group), f"empty section name in {path}")
            section_key = (path, group)
            _fail(
                section_key not in sections,
                f"duplicate section [{group}] in {path}; first defined in {sections.get(section_key)}",
            )
            sections[section_key] = path
            raw.setdefault(group, {})
            for parsed_key, parsed_value in parser.items(parsed_group, raw=True):
                key = parsed_key.strip()
                value = parsed_value.strip()
                _fail(bool(key), f"empty property key in {path} [{parsed_group}]")
                _fail(bool(value), f"empty value at {path} [{group}] {key}")
                location = (group, key)
                if key in raw[group]:
                    allow_override = path != root_path and location in properties and properties[location].source == root_path
                    _fail(allow_override, f"conflicting include override [{group}] {key} in {path}")
                    continue
                raw[group][key] = value
                if key == "config-file":
                    includes.append((group, value))
                    continue
                properties[location] = _Property(value, _typed_value(value, f"{path} [{group}] {key}"), path)
        for group, include_value in includes:
            if include_value.startswith("/"):
                include_path = None
                for prefix, target in sorted(include_roots.items(), key=lambda item: len(item[0]), reverse=True):
                    normalized_prefix = prefix.rstrip("/") + "/"
                    if include_value == prefix.rstrip("/") or include_value.startswith(normalized_prefix):
                        suffix = include_value[len(prefix.rstrip("/")):].lstrip("/")
                        include_path = posixpath.join(target, suffix) if target else suffix
                        break
                _fail(include_path is not None, f"unreviewed absolute include {include_value} referenced by {path} [{group}]")
            else:
                parent = PurePosixPath(path).parent
                include_text = _relative_path(include_value, f"include at {path} [{group}] config-file")
                include_path = str(parent / include_text) if str(parent) != "." else include_text
            include_path = _relative_path(include_path, f"resolved include at {path} [{group}] config-file")
            _fail(include_path in files, f"unresolved include {include_path} referenced by {path} [{group}]")
            if include_path in active:
                cycle = active[active.index(include_path):] + [include_path]
                raise ValueError("configuration include cycle: " + " -> ".join(cycle))
            _fail(include_path not in seen, f"duplicate inclusion of {include_path} referenced by {path} [{group}]")
            visit(include_path, group)
        active.pop()

    visit(root_path)
    ordered_raw = {group: dict(sorted(raw[group].items())) for group in sorted(raw)}
    return _ParsedConfiguration(properties, ordered_raw, dict(sorted(source_files.items())), root_path)


def _absolute_path(value: str) -> bool:
    return bool(
        value.startswith("/")
        or value.startswith("\\\\")
        or _WINDOWS_ABSOLUTE_RE.match(value)
        or _FILE_ABSOLUTE_RE.match(value)
    )


def _validate_semantic_property(group: str, key: str, value: _Scalar) -> None:
    location = f"{group}/{key}"
    _fail(_BACKEND_NAME_RE.search(location) is None, f"backend name in semantic location {location}")
    if isinstance(value, str):
        _fail(_BACKEND_NAME_RE.search(value) is None, f"backend name in semantic value at {location}")
        _fail(not _absolute_path(value), f"absolute path requires a reviewed mapping at {location}")
        _fail(_ENGINE_FILE_RE.search(value) is None, f"engine cache identity requires execution_only mapping at {location}")
    identity_location = location.lower().replace("_", "-").replace(" ", "-")
    _fail(
        _IDENTITY_KEY_RE.search(identity_location) is None,
        f"engine/container cache identity requires execution_only mapping at {location}",
    )


def _emit(
    semantic: dict[str, dict[str, _Scalar]],
    group: str,
    key: str,
    value: _Scalar,
    label: str,
) -> None:
    _validate_semantic_property(group, key, value)
    _fail(key not in semantic.get(group, {}), f"overlapping semantic property [{group}] {key} from {label}")
    semantic.setdefault(group, {})[key] = value


def _apply_mappings(
    configuration: _ParsedConfiguration,
    backend: str,
    mappings: tuple[_Mapping, ...],
) -> tuple[dict[str, dict[str, _Scalar]], set[_Location]]:
    semantic = {}
    covered = set()
    execution_bindings = []
    for mapping in mappings:
        if mapping.configuration_root != configuration.root_path:
            continue
        binding = mapping.binding(backend)
        if binding is None:
            continue
        location = (binding.group, binding.key)
        prop = configuration.properties.get(location)
        _fail(prop is not None, f"{mapping.label}: expected {backend} property [{binding.group}] {binding.key} is absent")
        _fail(
            _scalar_token(prop.value) == _scalar_token(binding.expected),
            f"{mapping.label}: wrong {backend} value at [{binding.group}] {binding.key}: "
            f"expected {binding.expected!r}, found {prop.raw!r}",
        )
        covered.add(location)
        if mapping.backend_input_key:
            execution_bindings.append({
                "group": binding.group,
                "key": binding.key,
                "value": prop.raw,
                "source": prop.source,
                "backend_input_key": mapping.backend_input_key,
                "backend_sidecar_key": mapping.backend_sidecar_key,
            })
        if not mapping.execution_only:
            _emit(semantic, mapping.semantic_group, mapping.semantic_key, mapping.semantic_value, mapping.label)
    for group, key in sorted(configuration.properties):
        location = (group, key)
        if location in covered:
            continue
        prop = configuration.properties[location]
        _emit(semantic, group, key, prop.value, f"unmapped property in {prop.source}")
    return {group: dict(sorted(values.items())) for group, values in sorted(semantic.items())}, covered, execution_bindings


def _canonical_bytes(semantic: dict[str, dict[str, _Scalar]]) -> bytes:
    return json.dumps(
        semantic,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _result(configuration: _ParsedConfiguration, semantic: dict[str, dict[str, _Scalar]], execution_bindings: list[dict] | None = None) -> dict:
    canonical_bytes = _canonical_bytes(semantic)
    return {
        "semantic": semantic,
        "canonical_bytes": canonical_bytes,
        "digest": _sha256(canonical_bytes),
        "source_files": configuration.source_files,
        "execution_bindings": execution_bindings or [],
    }


def canonicalize_configuration(root_path: str, files: dict[str, bytes], backend: str, mappings: list[dict], include_roots: dict[str, str] | None = None) -> dict:
    _fail(backend in _BACKENDS, "backend must be exactly 'amd' or 'nvidia'")
    compiled = _compile_mappings(mappings)
    configuration = _read_configuration(root_path, files, include_roots)
    semantic, _, execution_bindings = _apply_mappings(configuration, backend, compiled)
    return _result(configuration, semantic, execution_bindings)


def _validate_pair_coverage(
    amd: _ParsedConfiguration,
    nvidia: _ParsedConfiguration,
    mappings: tuple[_Mapping, ...],
) -> None:
    mapped = {backend: set() for backend in _BACKENDS}
    for backend, own, other in (("amd", amd, nvidia), ("nvidia", nvidia, amd)):
        for mapping in mappings:
            if mapping.configuration_root != own.root_path:
                continue
            for candidate, binding in mapping.bindings:
                if candidate == backend:
                    mapped[backend].add((binding.group, binding.key))
        for group, key in sorted(own.properties):
            location = (group, key)
            if location not in other.properties and location not in mapped[backend]:
                raise ValueError(f"unmapped {backend}-only property [{group}] {key}")


def _difference_value(semantic: dict[str, dict[str, _Scalar]], group: str, key: str) -> str:
    if group not in semantic or key not in semantic[group]:
        return "<absent>"
    return _scalar_token(semantic[group][key]).decode("utf-8")


def _raise_semantic_differences(
    amd: dict[str, dict[str, _Scalar]],
    nvidia: dict[str, dict[str, _Scalar]],
) -> None:
    amd_locations = {(group, key) for group, values in amd.items() for key in values}
    nvidia_locations = {(group, key) for group, values in nvidia.items() for key in values}
    differences = []
    for group, key in sorted(amd_locations | nvidia_locations):
        amd_value = _difference_value(amd, group, key)
        nvidia_value = _difference_value(nvidia, group, key)
        if amd_value != nvidia_value:
            differences.append(f"[{group}] {key}: amd={amd_value}, nvidia={nvidia_value}")
    _fail(bool(differences), "canonical bytes differ without a concrete semantic difference")
    raise ValueError("AMD/NVIDIA semantic configuration mismatch:\n" + "\n".join(differences))


def canonicalize_pair(
    amd_root: str,
    amd_files: dict[str, bytes],
    nvidia_root: str,
    nvidia_files: dict[str, bytes],
    mappings: list[dict],
    include_roots: dict[str, str] | None = None,
) -> dict:
    compiled = _compile_mappings(mappings)
    amd_configuration = _read_configuration(amd_root, amd_files, include_roots)
    nvidia_configuration = _read_configuration(nvidia_root, nvidia_files, include_roots)
    _validate_pair_coverage(amd_configuration, nvidia_configuration, compiled)
    amd_semantic, _, amd_bindings = _apply_mappings(amd_configuration, "amd", compiled)
    nvidia_semantic, _, nvidia_bindings = _apply_mappings(nvidia_configuration, "nvidia", compiled)
    amd_result = _result(amd_configuration, amd_semantic, amd_bindings)
    nvidia_result = _result(nvidia_configuration, nvidia_semantic, nvidia_bindings)
    if amd_result["canonical_bytes"] != nvidia_result["canonical_bytes"]:
        _raise_semantic_differences(amd_semantic, nvidia_semantic)
    amd_result["raw"] = amd_configuration.raw
    nvidia_result["raw"] = nvidia_configuration.raw
    return {
        "amd": amd_result,
        "nvidia": nvidia_result,
        "semantic": amd_semantic,
        "canonical_bytes": amd_result["canonical_bytes"],
        "digest": amd_result["digest"],
    }
