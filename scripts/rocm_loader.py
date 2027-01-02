# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from typing import Any, Iterable, Mapping

__all__ = ["DEFAULT_LIBRARY_PATHS", "loader_dependencies", "resolve_library"]

DEFAULT_LIBRARY_PATHS = (
    "/lib64",
    "/usr/lib64",
    "/lib/x86_64-linux-gnu",
    "/usr/lib/x86_64-linux-gnu",
    "/lib",
    "/usr/lib",
)


def loader_dependencies(inspection: Mapping[str, Any]) -> list[tuple[str, str]]:
    result = []
    if inspection.get("pt_interp"):
        result.append(("interpreter", inspection["pt_interp"]))
    for field in ("dt_audit", "dt_depaudit"):
        result.extend(("audit", value) for value in inspection.get(field, []))
    for field in ("dt_auxiliary", "dt_filter"):
        result.extend(("filter", value) for value in inspection.get(field, []))
    return result


def _search_directories(
    consumer: Path,
    inspection: Mapping[str, Any],
    library_path: Iterable[str],
    cache_entries: Iterable[str],
    working_directory: Path,
    default_library_paths: Iterable[str],
    cached_libraries: Iterable[str],
    inherited_rpaths: Iterable[tuple[Path, Mapping[str, Any]]],
) -> list[Path]:
    rpath = list(inspection.get("rpath", []))
    runpath = list(inspection.get("runpath", []))

    def expand(value: str, origin: Path) -> Path:
        value = value.replace("${ORIGIN}", "$ORIGIN")
        value = value.replace("$ORIGIN", str(origin))
        if "$" in value:
            raise ValueError(f"unsupported loader expansion in {value!r}")
        if not value:
            return working_directory
        path = Path(value)
        return path if path.is_absolute() else working_directory / path

    local_rpath = [] if runpath else [expand(value, consumer.parent) for value in rpath]
    ancestor_rpaths = [
        expand(value, ancestor.resolve(strict=True).parent)
        for ancestor, ancestor_inspection in inherited_rpaths
        if ancestor_inspection.get("rpath") and not ancestor_inspection.get("runpath")
        for value in ancestor_inspection["rpath"]
    ]
    local_runpath = [expand(value, consumer.parent) for value in runpath]
    ordered = [*local_rpath, *ancestor_rpaths, *library_path, *local_runpath]
    ordered.extend(cache_entries)
    ordered.extend(cached_libraries)
    ordered.extend(default_library_paths)
    result = []
    seen = set()
    for value in ordered:
        directory = (value if isinstance(value, Path) else expand(str(value), consumer.parent)).resolve(strict=False)
        if directory not in seen:
            seen.add(directory)
            result.append(directory)
    return result


def resolve_library(
    needed: str,
    *,
    consumer: Path,
    inspection: Mapping[str, Any],
    objects: Mapping[str, tuple[Path, Mapping[str, Any]]],
    library_path: Iterable[str] = (),
    cache_entries: Iterable[str] = (),
    working_directory: Path | None = None,
    default_library_paths: Iterable[str] = DEFAULT_LIBRARY_PATHS,
    cached_objects: Mapping[str, Iterable[str]] | None = None,
    inherited_rpaths: Iterable[tuple[Path, Mapping[str, Any]]] = (),
) -> str:
    if not needed or "\0" in needed:
        raise ValueError("invalid empty loader dependency")
    consumer = consumer.resolve(strict=True)
    working_directory = (working_directory or consumer.parent).resolve(strict=True)
    if "/" in needed:
        candidates = [Path(needed) if Path(needed).is_absolute() else working_directory / needed]
    else:
        cached_libraries = (cached_objects or {}).get(needed, ())
        cached_paths = {Path(value).resolve(strict=False) for value in cached_libraries}
        candidates = [
            directory if directory in cached_paths else directory / needed
            for directory in _search_directories(consumer, inspection, library_path, cache_entries, working_directory, default_library_paths, cached_libraries, inherited_rpaths)
        ]
    for candidate in candidates:
        if not candidate.is_file():
            continue
        canonical = candidate.resolve(strict=True)
        matches = [logical for logical, (path, _) in objects.items() if path.resolve(strict=True) == canonical]
        if len(matches) != 1:
            raise ValueError(f"loader selected {canonical} for {needed}, with {len(matches)} declared physical objects")
        logical = matches[0]
        _, selected = objects[logical]
        soname = selected.get("soname")
        if "/" not in needed and soname not in {None, needed}:
            raise ValueError(f"loader alias mismatch for {needed}: {logical} has SONAME {soname}")
        return logical
    raise ValueError(f"no physical loader match for {needed} needed by {consumer}")
