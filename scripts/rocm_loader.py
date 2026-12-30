# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from typing import Any, Iterable, Mapping

__all__ = ["loader_dependencies", "resolve_library"]

_DEFAULT_LIBRARY_PATHS = (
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
) -> list[Path]:
    origin = consumer.parent
    rpath = list(inspection.get("rpath", []))
    runpath = list(inspection.get("runpath", []))

    def expand(value: str) -> Path:
        value = value.replace("${ORIGIN}", "$ORIGIN")
        value = value.replace("$ORIGIN", str(origin))
        if "$" in value:
            raise ValueError(f"unsupported loader expansion in {value!r}")
        if not value:
            return working_directory
        path = Path(value)
        return path if path.is_absolute() else working_directory / path

    embedded = rpath if rpath and not runpath else runpath
    ordered = []
    if rpath and not runpath:
        ordered.extend(embedded)
        ordered.extend(library_path)
    else:
        ordered.extend(library_path)
        ordered.extend(embedded)
    ordered.extend(cache_entries)
    ordered.extend(_DEFAULT_LIBRARY_PATHS)
    result = []
    seen = set()
    for value in ordered:
        directory = expand(str(value)).resolve(strict=False)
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
) -> str:
    if not needed or "\0" in needed:
        raise ValueError("invalid empty loader dependency")
    consumer = consumer.resolve(strict=True)
    working_directory = (working_directory or consumer.parent).resolve(strict=True)
    if "/" in needed:
        candidates = [Path(needed) if Path(needed).is_absolute() else working_directory / needed]
    else:
        candidates = [
            directory / needed
            for directory in _search_directories(consumer, inspection, library_path, cache_entries, working_directory)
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
