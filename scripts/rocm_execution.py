#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ast
import ctypes
import errno
import fcntl
import hashlib
import json
import os
import re
import shlex
import signal
import stat
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from scripts.rocm_binary_evidence import inspect_elf_bytes

EXECUTION_SCHEMA_VERSION = 3
EXECUTION_IMAGE_SCHEMA = "deepstream-rocm-sealed-execution-v1"
SYSCALL_POLICY_SCHEMA = "deepstream-rocm-io-uring-seccomp-v1"
ACTIVITY_TRACE_SCHEMA = "deepstream-rocm-activity-trace-v2"
EXECUTION_SUPERVISOR_SCHEMA = "deepstream-rocm-execution-supervisor-v1"
EXECUTION_SUPERVISOR_OBSERVATION_SCHEMA = "deepstream-rocm-execution-supervision-observation-v1"
ACTIVITY_TRACE_SYSCALLS = "%file,process,unshare,fchdir,fchmod,fchown,ftruncate,fstat,getdents,getdents64,utimensat,futimesat,access,faccessat,faccessat2,readlink,readlinkat,close,close_range,dup,dup2,dup3,fcntl,pipe,pipe2,fsetxattr,fremovexattr"
ACTIVITY_DEVICE_SEARCH_PATHS = (
    Path("/sys/class/kfd"), Path("/sys/class/drm"), Path("/sys/dev/char"),
    Path("/sys/devices/system/cpu"), Path("/sys/devices/system/memory"), Path("/sys/devices/system/node"),
)
EXECUTION_SUPERVISOR_DELAY_US = 100000
EXECUTION_SUPERVISOR_READLINK_DELAY_US = 100000
EXECUTION_SUPERVISOR_EXEC_DELAY_US = 1000000
EXECUTION_SUPERVISOR_TIMEOUT_NS = 300_000_000_000
PROCESS_START_TIME_TOLERANCE_NS = 20_000_000
TARGET_PROCESS_OBSERVATION_SCHEMA = "deepstream-rocm-target-process-observation-v1"
EXECUTION_SUPERVISOR_SYSCALLS = {
    "x86_64": {"open": 2, "openat": 257, "openat2": 437},
    "amd64": {"open": 2, "openat": 257, "openat2": 437},
    "aarch64": {"open": 1025, "openat": 56, "openat2": 437},
    "arm64": {"open": 1025, "openat": 56, "openat2": 437},
}
EXECUTION_SUPERVISOR_READLINK_SYSCALLS = {
    "x86_64": {89: ("readlink", 1, 2, 3), 267: ("readlinkat", 2, 3, 4)},
    "amd64": {89: ("readlink", 1, 2, 3), 267: ("readlinkat", 2, 3, 4)},
    "aarch64": {78: ("readlinkat", 2, 3, 4)},
    "arm64": {78: ("readlinkat", 2, 3, 4)},
}
_IO_URING_SYSCALLS = ("io_uring_setup", "io_uring_enter", "io_uring_register")
_MFD_CLOEXEC = 0x0001
_MFD_ALLOW_SEALING = 0x0002
_F_ADD_SEALS = 1033
_F_GET_SEALS = 1034
_F_SEAL_SEAL = 0x0001
_F_SEAL_WRITE = 0x0002
_F_SEAL_GROW = 0x0004
_F_SEAL_SHRINK = 0x0008
_REQUIRED_SEALS = _F_SEAL_SEAL | _F_SEAL_WRITE | _F_SEAL_GROW | _F_SEAL_SHRINK


def _normalize_surrogate_pairs(text: str) -> str:
    normalized = []
    index = 0
    while index < len(text):
        high = ord(text[index])
        if 0xD800 <= high <= 0xDBFF and index + 1 < len(text):
            low = ord(text[index + 1])
            if 0xDC00 <= low <= 0xDFFF:
                normalized.append(chr(0x10000 + ((high - 0xD800) << 10) + low - 0xDC00))
                index += 2
                continue
        normalized.append(text[index])
        index += 1
    return "".join(normalized)


def _normalize_json_value(value: Any) -> Any:
    if isinstance(value, str):
        return _normalize_surrogate_pairs(value)
    if isinstance(value, dict):
        normalized = {}
        for key, item in value.items():
            normalized_key = _normalize_json_value(key)
            if normalized_key in normalized:
                raise ValueError(f"normalized JSON object key collision: {normalized_key!r}")
            normalized[normalized_key] = _normalize_json_value(item)
        return normalized
    if isinstance(value, list):
        return [_normalize_json_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_normalize_json_value(item) for item in value)
    return value


def canonical_json_bytes(value: Any) -> bytes:
    text = json.dumps(_normalize_json_value(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    escaped = []
    index = 0
    while index < len(text):
        codepoint = ord(text[index])
        if 0xD800 <= codepoint <= 0xDBFF and index + 1 < len(text):
            low = ord(text[index + 1])
            if 0xDC00 <= low <= 0xDFFF:
                escaped.append(chr(0x10000 + ((codepoint - 0xD800) << 10) + low - 0xDC00))
                index += 2
                continue
        if 0xD800 <= codepoint <= 0xDFFF and not 0xDC80 <= codepoint <= 0xDCFF:
            escaped.append(f"\\u{codepoint:04x}")
        else:
            escaped.append(text[index])
        index += 1
    return "".join(escaped).encode("utf-8", "surrogateescape")


def record_json_dumps(value: Any) -> str:
    return json.dumps(_normalize_json_value(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def canonical_digest(value: Any) -> str:
    return "sha256:" + hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def file_digest(path: Path) -> str:
    if not path.is_file():
        raise ValueError(f"missing execution evidence {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def _write_json(path: Path, value: dict[str, Any]) -> str:
    payload = dict(value)
    payload.pop("record_digest", None)
    payload["record_digest"] = canonical_digest(payload)
    path.write_text(record_json_dumps(payload) + "\n")
    return file_digest(path)


def resolve_executable(executable: str, cwd: Path, environment: dict[str, str]) -> Path:
    """Resolve an executable as execvp does after changing to cwd."""
    if not executable or "\0" in executable:
        raise ValueError("executable must be nonempty and contain no NUL")
    working_directory = Path(cwd).resolve(strict=True)
    if not working_directory.is_dir():
        raise NotADirectoryError(str(working_directory))
    if "/" in executable:
        candidates = [Path(executable)]
    else:
        candidates = [Path(directory or ".") / executable for directory in environment.get("PATH", os.defpath).split(os.pathsep)]
    permission_denied = False
    for candidate in candidates:
        if not candidate.is_absolute():
            candidate = working_directory / candidate
        try:
            resolved = candidate.resolve(strict=True)
        except FileNotFoundError:
            continue
        if not resolved.is_file() or not os.access(resolved, os.X_OK):
            permission_denied = True
            continue
        return resolved
    if permission_denied:
        raise PermissionError(errno.EACCES, "executable is not a regular executable file", executable)
    raise FileNotFoundError(errno.ENOENT, "executable not found using execvp PATH semantics", executable)


def _resolve_mount_aware_executable(executable: str, cwd: str, environment: dict[str, str], mapped_path: Callable[[str], Path]) -> tuple[Path, str]:
    if not executable or "\0" in executable or not Path(cwd).is_absolute():
        raise ValueError("invalid logical executable or working directory")
    if "/" in executable:
        candidates = [(executable, Path(executable) if Path(executable).is_absolute() else Path(cwd) / executable)]
    else:
        candidates = []
        for directory in environment.get("PATH", os.defpath).split(os.pathsep):
            candidate_text = f"{directory or '.'}/{executable}"
            candidate = Path(candidate_text)
            candidates.append((candidate_text, candidate if candidate.is_absolute() else Path(cwd) / candidate))
    permission_denied = False
    for candidate_text, logical_path in candidates:
        physical = mapped_path(os.path.normpath(str(logical_path)))
        try:
            resolved = physical.resolve(strict=True)
        except FileNotFoundError:
            continue
        if not resolved.is_file() or not os.access(resolved, os.X_OK):
            permission_denied = True
            continue
        return resolved, candidate_text
    if permission_denied:
        raise PermissionError(errno.EACCES, "executable is not a regular executable file", executable)
    raise FileNotFoundError(errno.ENOENT, "executable not found using mount-aware execvp PATH semantics", executable)


def logical_executable_candidate(executable: str, cwd: Path, environment: dict[str, str]) -> str:
    if "/" in executable:
        return executable
    working_directory = Path(cwd).resolve(strict=True)
    for directory in environment.get("PATH", os.defpath).split(os.pathsep):
        candidate_text = f"{directory or '.'}/{executable}"
        candidate = Path(candidate_text)
        resolved_candidate = candidate if candidate.is_absolute() else working_directory / candidate
        try:
            resolved = resolved_candidate.resolve(strict=True)
        except FileNotFoundError:
            continue
        if resolved.is_file() and os.access(resolved, os.X_OK):
            return candidate_text
    return executable


@dataclass
class _SealedImage:
    fd: int
    evidence: dict[str, Any]

    @property
    def descriptor_path(self) -> str:
        return self.evidence["memfd"]["descriptor_path"]

    @property
    def source_path(self) -> str:
        return self.evidence["source"]["path"]

    @property
    def exec_path(self) -> str:
        return self.evidence["source"]["exec_path"]


@dataclass
class _PreparedExecutionImage:
    images: list[_SealedImage]
    final_image: _SealedImage
    actual_argv: list[str]
    evidence: dict[str, Any]


def _fd_digest(descriptor: int) -> str:
    digest = hashlib.sha256()
    offset = 0
    while True:
        chunk = os.pread(descriptor, 1024 * 1024, offset)
        if not chunk:
            break
        digest.update(chunk)
        offset += len(chunk)
    return "sha256:" + digest.hexdigest()


def _memfd_name(role: str, source_path: Path) -> str:
    desired = len(str(source_path).encode()) - len("/memfd:") - len(" (deleted)")
    prefix = f"rocm-{role}-"
    if 0 <= desired <= 249:
        if len(prefix) <= desired:
            return prefix + "x" * (desired - len(prefix))
        return "x" * desired
    return f"rocm-{role}"


def _memfd_create(name: str) -> int:
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    try:
        create = libc.memfd_create
    except AttributeError as error:
        raise ValueError("memfd_create is required for sealed execution") from error
    create.argtypes = [ctypes.c_char_p, ctypes.c_uint]
    create.restype = ctypes.c_int
    encoded = name.encode()
    if len(encoded) > 249:
        raise ValueError("memfd name exceeds the kernel limit")
    descriptor = create(encoded, _MFD_CLOEXEC | _MFD_ALLOW_SEALING)
    if descriptor < 0:
        error_number = ctypes.get_errno()
        raise OSError(error_number, "memfd_create failed for sealed execution")
    return descriptor


def _seal_executable(path: Path, role: str, exec_path: str | None = None) -> _SealedImage:
    source_path = Path(path).resolve(strict=True)
    if not source_path.is_file() or not os.access(source_path, os.X_OK):
        raise PermissionError(errno.EACCES, "sealed execution source is not a regular executable", str(source_path))
    before = source_path.stat()
    source_fd = None
    memfd = None
    try:
        source_fd = os.open(source_path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
        source_stat = os.fstat(source_fd)
        if not stat.S_ISREG(source_stat.st_mode):
            raise ValueError(f"sealed execution source is not regular: {source_path}")
        if (source_stat.st_dev, source_stat.st_ino) != (before.st_dev, before.st_ino):
            raise ValueError(f"executable changed while opening for sealed execution: {source_path}")
        memfd = _memfd_create(_memfd_name(role, source_path))
        source_digest = hashlib.sha256()
        copied = 0
        while True:
            chunk = os.read(source_fd, 1024 * 1024)
            if not chunk:
                break
            source_digest.update(chunk)
            copied += len(chunk)
            remaining = memoryview(chunk)
            while remaining:
                written = os.write(memfd, remaining)
                remaining = remaining[written:]
        after_copy = os.fstat(source_fd)
        before_identity = (source_stat.st_dev, source_stat.st_ino, source_stat.st_size, source_stat.st_mtime_ns, source_stat.st_ctime_ns)
        after_identity = (after_copy.st_dev, after_copy.st_ino, after_copy.st_size, after_copy.st_mtime_ns, after_copy.st_ctime_ns)
        if copied != source_stat.st_size or before_identity != after_identity:
            raise ValueError(f"executable changed while copying for sealed execution: {source_path}")
        confirmed = source_path.stat()
        if (confirmed.st_dev, confirmed.st_ino) != (source_stat.st_dev, source_stat.st_ino):
            raise ValueError(f"executable path changed during sealed execution copy: {source_path}")
        mode = (stat.S_IMODE(source_stat.st_mode) & 0o777) | 0o500
        os.fchmod(memfd, mode)
        fcntl.fcntl(memfd, _F_ADD_SEALS, _REQUIRED_SEALS)
        seals = fcntl.fcntl(memfd, _F_GET_SEALS)
        if seals & _REQUIRED_SEALS != _REQUIRED_SEALS:
            raise ValueError(f"required memfd seals were not installed for {source_path}")
        sealed_stat = os.fstat(memfd)
        sealed_digest = _fd_digest(memfd)
        copied_digest = "sha256:" + source_digest.hexdigest()
        if sealed_stat.st_size != copied or sealed_digest != copied_digest:
            raise ValueError(f"sealed executable readback mismatch for {source_path}")
        prefix = os.pread(memfd, 4, 0)
        kind = "elf" if prefix == b"\x7fELF" else "shebang" if prefix.startswith(b"#!") else "unsupported"
        if kind == "unsupported":
            raise ValueError(f"unsupported executable image format for sealed execution: {source_path}")
        evidence = {
            "role": role,
            "kind": kind,
            "source": {
                "path": str(source_path),
                "exec_path": exec_path if exec_path is not None else str(source_path),
                "digest": copied_digest,
                "device": source_stat.st_dev,
                "inode": source_stat.st_ino,
                "mode": stat.S_IMODE(source_stat.st_mode),
                "size": source_stat.st_size,
            },
            "memfd": {
                "descriptor_path": f"/proc/self/fd/{memfd}",
                "proc_link": os.readlink(f"/proc/self/fd/{memfd}"),
                "digest": sealed_digest,
                "device": sealed_stat.st_dev,
                "inode": sealed_stat.st_ino,
                "mode": stat.S_IMODE(sealed_stat.st_mode),
                "size": sealed_stat.st_size,
                "seals": seals,
                "required_seals": _REQUIRED_SEALS,
                "seal_names": ["F_SEAL_SEAL", "F_SEAL_WRITE", "F_SEAL_GROW", "F_SEAL_SHRINK"],
            },
        }
        return _SealedImage(memfd, evidence)
    except Exception:
        if memfd is not None:
            os.close(memfd)
        raise
    finally:
        if source_fd is not None:
            os.close(source_fd)


def _shebang_declaration(image: _SealedImage) -> tuple[str, str | None]:
    data = os.pread(image.fd, 257, 0)
    newline = data.find(b"\n")
    if newline < 0:
        if len(data) > 256:
            raise ValueError(f"shebang declaration exceeds the kernel buffer: {image.source_path}")
        line = data[2:]
    else:
        if newline + 1 > 256:
            raise ValueError(f"shebang declaration exceeds the kernel buffer: {image.source_path}")
        line = data[2:newline]
    if b"\0" in line or b"\r" in line:
        raise ValueError(f"unsupported NUL or carriage return in shebang: {image.source_path}")
    try:
        declaration = line.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"non-UTF-8 shebang is unsupported: {image.source_path}") from error
    declaration = declaration.lstrip(" \t")
    match = re.match(r"([^ \t]+)(?:[ \t]+(.*))?$", declaration)
    if match is None:
        raise ValueError(f"empty shebang interpreter: {image.source_path}")
    interpreter = match.group(1)
    optional = match.group(2)
    optional = optional.strip(" \t") if optional is not None else None
    if not Path(interpreter).is_absolute():
        raise ValueError(f"shebang interpreter must be absolute: {image.source_path}")
    return interpreter, optional or None


def _image_reference(image: _SealedImage) -> dict[str, Any]:
    return {
        "role": image.evidence["role"],
        "kind": image.evidence["kind"],
        "source_path": image.source_path,
        "exec_path": image.exec_path,
        "source_digest": image.evidence["source"]["digest"],
        "sealed_digest": image.evidence["memfd"]["digest"],
        "sealed_device": image.evidence["memfd"]["device"],
        "sealed_inode": image.evidence["memfd"]["inode"],
        "descriptor_path": image.descriptor_path,
        "proc_link": image.evidence["memfd"]["proc_link"],
    }


def _sealed_elf_inspection(image: _SealedImage) -> dict[str, Any]:
    size = image.evidence["memfd"]["size"]
    chunks = []
    offset = 0
    while offset < size:
        chunk = os.pread(image.fd, min(1024 * 1024, size - offset), offset)
        if not chunk:
            raise ValueError(f"sealed ELF ended before its recorded size: {image.source_path}")
        chunks.append(chunk)
        offset += len(chunk)
    return inspect_elf_bytes(b"".join(chunks), image.source_path)


def _origin_execution_environment(source_path: str, environment: dict[str, str], inspection: dict[str, Any]) -> tuple[dict[str, str], dict[str, Any]]:
    origin = str(Path(source_path).parent)
    source_rpath = list(inspection["rpath"])
    source_runpath = list(inspection["runpath"])
    origin_rewritten = any("$ORIGIN" in entry or "${ORIGIN}" in entry for entry in [*source_rpath, *source_runpath])
    evidence = {
        "origin": origin,
        "origin_rewritten": origin_rewritten,
        "source_rpath": source_rpath,
        "source_runpath": source_runpath,
        "library_path_synthesized": False,
        "logical_library_path": environment.get("LD_LIBRARY_PATH"),
        "actual_library_path": environment.get("LD_LIBRARY_PATH"),
    }
    return dict(environment), evidence


def _env_runtime(optional: str | None, cwd: Path, environment: dict[str, str], executable_resolver: Callable[[str], tuple[Path, str]] | None = None) -> tuple[Path, str, list[str], dict[str, Any]]:
    if optional is None:
        raise ValueError("/usr/bin/env shebang requires a runtime command")
    form = "simple"
    short_split = re.fullmatch(r"-S[ \t]+(.*)", optional)
    long_split = re.fullmatch(r"--split-string[ \t]+(.*)", optional)
    if short_split is not None:
        form = "split-string"
        declaration = short_split.group(1).lstrip(" \t")
    elif long_split is not None:
        form = "split-string"
        declaration = long_split.group(1).lstrip(" \t")
    elif optional.startswith("--split-string="):
        form = "split-string"
        declaration = optional.removeprefix("--split-string=").lstrip(" \t")
    elif optional.startswith("--split-string") or optional.startswith("-S"):
        raise ValueError("unsupported env split-string form for sealed execution")
    else:
        declaration = optional
    if form == "split-string":
        if not declaration or any(character in declaration for character in ("'", '"', "\\")):
            raise ValueError("env -S quoting and escapes are unsupported for sealed execution")
        fields = declaration.split()
    else:
        if optional.startswith("--"):
            declaration = optional.removeprefix("--")
            if not declaration or any(character.isspace() for character in declaration):
                raise ValueError("unsupported env command after option delimiter")
            fields = [declaration]
        else:
            if optional.startswith("-") or any(character.isspace() for character in optional):
                raise ValueError("unsupported /usr/bin/env shebang options for sealed execution")
            fields = [optional]
    runtime = fields[0]
    if executable_resolver is None:
        runtime_path = resolve_executable(runtime, cwd, environment)
        exec_path = logical_executable_candidate(runtime, cwd, environment)
    else:
        runtime_path, exec_path = executable_resolver(runtime)
    return runtime_path, exec_path, fields[1:], {
        "form": form,
        "selected_runtime": runtime,
        "resolved_runtime_path": str(runtime_path),
        "runtime_exec_path": exec_path,
        "runtime_arguments": fields[1:],
    }


def _prepare_execution_image(executable_path: Path, arguments: list[str], cwd: Path, environment: dict[str, str], logical_exec_path: str, sealed_argv0: bool = False) -> _PreparedExecutionImage:
    images: list[_SealedImage] = []
    chain = []
    actual_argv = list(arguments)
    try:
        current = _seal_executable(executable_path, "logical_executable", logical_exec_path)
        images.append(current)
        while current.evidence["kind"] == "shebang":
            if len(chain) >= 4:
                raise ValueError("shebang interpreter recursion exceeds four scripts")
            interpreter, optional = _shebang_declaration(current)
            env_resolution = None
            runtime_arguments = []
            effective_interpreter = interpreter
            interpreter_exec_path = interpreter
            interpreter_path = resolve_executable(interpreter, cwd, environment)
            if interpreter_path == Path("/usr/bin/env"):
                interpreter_path, interpreter_exec_path, runtime_arguments, env_resolution = _env_runtime(optional, cwd, environment)
                effective_interpreter = env_resolution["selected_runtime"]
            following = _seal_executable(interpreter_path, "shebang_interpreter", interpreter_exec_path)
            images.append(following)
            chain.append({
                "script_path": current.source_path,
                "script_exec_path": current.exec_path,
                "script_digest": current.evidence["source"]["digest"],
                "script_sealed_digest": current.evidence["memfd"]["digest"],
                "interpreter_argument": interpreter,
                "effective_interpreter_argument": effective_interpreter,
                "interpreter_path": following.source_path,
                "interpreter_exec_path": following.exec_path,
                "interpreter_digest": following.evidence["source"]["digest"],
                "interpreter_sealed_digest": following.evidence["memfd"]["digest"],
                "optional_argument": optional,
                "runtime_arguments": runtime_arguments,
                "env_resolution": env_resolution,
            })
            actual_argv = [
                effective_interpreter,
                *runtime_arguments,
                *([] if env_resolution is not None else [optional] if optional is not None else []),
                current.exec_path,
                *actual_argv[1:],
            ]
            current = following
        if chain:
            if os.uname().machine.lower() not in EXECUTION_SUPERVISOR_SYSCALLS:
                raise ValueError("script supervision is unsupported on this architecture")
            for image in images[:-1]:
                if len(image.descriptor_path.encode()) > 4096:
                    raise ValueError(f"sealed script descriptor path is too long for supervision: {image.source_path}")
        if sealed_argv0:
            actual_argv[0] = current.descriptor_path
        actual_environment, loader = _origin_execution_environment(current.source_path, environment, _sealed_elf_inspection(current))
        if loader["origin_rewritten"] and len(current.evidence["memfd"]["proc_link"].encode()) != len(current.source_path.encode()):
            raise ValueError(f"original executable path is outside the supported proc-exe length range: {current.source_path}")
        evidence = {
            "schema": EXECUTION_IMAGE_SCHEMA,
            "mechanism": "memfd_create-copy-readback-F_ADD_SEALS-exec-by-inherited-descriptor",
            "images": [image.evidence for image in images],
            "shebang_chain": chain,
            "final_process_image": {
                **_image_reference(current),
                "process_image_role": "shebang_interpreter" if chain else "executable",
            },
            "actual_executable": current.descriptor_path,
            "actual_argv": actual_argv,
            "actual_environment": dict(sorted(actual_environment.items())),
            "actual_environment_digest": canonical_digest(dict(sorted(actual_environment.items()))),
            "loader": loader,
            "logical_argv": list(arguments),
            "logical_argv0": arguments[0],
            "actual_argv0": actual_argv[0],
            "actual_argv0_uses_sealed_descriptor": sealed_argv0,
            "inherited_image_descriptors": [image.fd for image in images],
        }
        return _PreparedExecutionImage(images, current, actual_argv, evidence)
    except Exception:
        for image in images:
            os.close(image.fd)
        raise


@dataclass
class _SeccompPolicy:
    library: Any
    libc: Any
    context: int | None
    evidence: dict[str, Any]

    def release(self) -> None:
        if self.context is not None:
            self.library.seccomp_release(self.context)
            self.context = None

    def install(self, report_descriptor: int) -> None:
        result = self.library.seccomp_load(self.context)
        if result != 0:
            error_number = -result if result < 0 else ctypes.get_errno()
            raise OSError(error_number, f"seccomp_load failed for {SYSCALL_POLICY_SCHEMA}")
        mode = self.libc.prctl(21, 0, 0, 0, 0)
        no_new_privs = self.libc.prctl(39, 0, 0, 0, 0)
        if mode != 2 or no_new_privs != 1:
            raise OSError(errno.EPERM, f"seccomp installation could not be confirmed: mode={mode} no_new_privs={no_new_privs}")
        report = {
            "schema": "deepstream-rocm-seccomp-child-report-v1",
            "pid": os.getpid(),
            "policy_digest": self.evidence["policy_digest"],
            "seccomp_mode": mode,
            "no_new_privs": no_new_privs,
        }
        payload = json.dumps(report, sort_keys=True, separators=(",", ":")).encode()
        remaining = memoryview(payload)
        while remaining:
            written = os.write(report_descriptor, remaining)
            remaining = remaining[written:]


def _seccomp_result(result: int, operation: str) -> None:
    if result != 0:
        error_number = -result if result < 0 else ctypes.get_errno()
        raise OSError(error_number, f"libseccomp {operation} failed")


def _prepare_seccomp_policy() -> _SeccompPolicy:
    machine = os.uname().machine.lower()
    architecture_names = {
        "x86_64": ("x86_64", "x86", "x32"),
        "amd64": ("x86_64", "x86", "x32"),
        "aarch64": ("aarch64", "arm"),
        "arm64": ("aarch64", "arm"),
    }.get(machine)
    if architecture_names is None:
        raise ValueError(f"no architecture-aware io_uring seccomp policy for {machine}")
    library = ctypes.CDLL("libseccomp.so.2", use_errno=True)
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    try:
        library.seccomp_init.argtypes = [ctypes.c_uint]
        library.seccomp_init.restype = ctypes.c_void_p
        library.seccomp_release.argtypes = [ctypes.c_void_p]
        library.seccomp_release.restype = None
        library.seccomp_load.argtypes = [ctypes.c_void_p]
        library.seccomp_load.restype = ctypes.c_int
        library.seccomp_arch_native.argtypes = []
        library.seccomp_arch_native.restype = ctypes.c_uint
        library.seccomp_arch_resolve_name.argtypes = [ctypes.c_char_p]
        library.seccomp_arch_resolve_name.restype = ctypes.c_uint
        library.seccomp_arch_add.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        library.seccomp_arch_add.restype = ctypes.c_int
        library.seccomp_syscall_resolve_name_arch.argtypes = [ctypes.c_uint, ctypes.c_char_p]
        library.seccomp_syscall_resolve_name_arch.restype = ctypes.c_int
        library.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_int, ctypes.c_uint]
        library.seccomp_rule_add.restype = ctypes.c_int
        library.seccomp_version.argtypes = []
        library.seccomp_version.restype = ctypes.POINTER(type("ScmpVersion", (ctypes.Structure,), {
            "_fields_": [("major", ctypes.c_uint), ("minor", ctypes.c_uint), ("micro", ctypes.c_uint)],
        }))
        libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
        libc.prctl.restype = ctypes.c_int
    except AttributeError as error:
        raise ValueError("the installed libseccomp lacks required APIs") from error

    class DlInfo(ctypes.Structure):
        _fields_ = [
            ("dli_fname", ctypes.c_char_p),
            ("dli_fbase", ctypes.c_void_p),
            ("dli_sname", ctypes.c_char_p),
            ("dli_saddr", ctypes.c_void_p),
        ]

    try:
        dladdr = libc.dladdr
    except AttributeError as error:
        raise ValueError("dladdr is required to identify libseccomp") from error
    dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(DlInfo)]
    dladdr.restype = ctypes.c_int
    details = DlInfo()
    if dladdr(ctypes.cast(library.seccomp_init, ctypes.c_void_p), ctypes.byref(details)) == 0 or not details.dli_fname:
        raise ValueError("could not establish the loaded libseccomp path")
    library_path = Path(os.fsdecode(details.dli_fname)).resolve(strict=True)
    version_pointer = library.seccomp_version()
    if not version_pointer:
        raise ValueError("could not establish the loaded libseccomp version")
    version = version_pointer.contents

    context = library.seccomp_init(0x7FFF0000)
    if not context:
        error_number = ctypes.get_errno()
        raise OSError(error_number, "libseccomp seccomp_init failed")
    policy = _SeccompPolicy(library, libc, context, {})
    try:
        native = library.seccomp_arch_native()
        architectures = []
        seen = set()
        for index, name in enumerate(architecture_names):
            token = library.seccomp_arch_resolve_name(name.encode())
            if token == 0 or token in seen:
                raise ValueError(f"libseccomp cannot resolve required architecture {name}")
            if index == 0 and token != native:
                raise ValueError(f"libseccomp native architecture mismatch: {name}")
            if index > 0:
                _seccomp_result(library.seccomp_arch_add(context, token), f"seccomp_arch_add({name})")
            seen.add(token)
            syscalls = []
            for syscall_name in _IO_URING_SYSCALLS:
                resolved_number = library.seccomp_syscall_resolve_name_arch(token, syscall_name.encode())
                if resolved_number < 0:
                    raise ValueError(f"libseccomp cannot resolve {syscall_name} for {name}")
                rule_number = resolved_number & ~0x40000000 if name == "x32" else resolved_number
                _seccomp_result(
                    library.seccomp_rule_add(context, 0x00050000 | errno.EPERM, rule_number, 0),
                    f"seccomp_rule_add({name}, {syscall_name})",
                )
                syscalls.append({
                    "name": syscall_name,
                    "resolved_number": resolved_number,
                    "rule_number": rule_number,
                })
            architectures.append({"name": name, "token": f"0x{token:08x}", "syscalls": syscalls})
        policy.evidence = {
            "schema": SYSCALL_POLICY_SCHEMA,
            "backend": "libseccomp",
            "default_action": "SCMP_ACT_ALLOW",
            "denial_action": "SCMP_ACT_ERRNO(EPERM)",
            "denied_errno": errno.EPERM,
            "denied_syscalls": list(_IO_URING_SYSCALLS),
            "architectures": architectures,
            "library": {
                "soname": "libseccomp.so.2",
                "path": str(library_path),
                "digest": file_digest(library_path),
                "version": {"major": version.major, "minor": version.minor, "micro": version.micro},
            },
            "load_api": "seccomp_load",
            "load_location": "Popen.preexec_fn before exec",
            "no_new_privs_required": True,
            "expected_seccomp_mode": 2,
            "inherited_by": "exec-and-all-descendants",
            "target_environment_can_disable": False,
        }
        policy.evidence["policy_digest"] = canonical_digest(policy.evidence)
        return policy
    except Exception:
        policy.release()
        raise


def _read_policy_report(descriptor: int, policy_digest: str, process_id: int) -> dict[str, Any]:
    chunks = []
    size = 0
    while True:
        chunk = os.read(descriptor, 4096)
        if not chunk:
            break
        chunks.append(chunk)
        size += len(chunk)
        if size > 16384:
            raise ValueError("oversized seccomp child report")
    try:
        report = json.loads(b"".join(chunks))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("invalid seccomp child report") from error
    expected = {
        "schema": "deepstream-rocm-seccomp-child-report-v1",
        "pid": process_id,
        "policy_digest": policy_digest,
        "seccomp_mode": 2,
        "no_new_privs": 1,
    }
    if report != expected:
        raise ValueError(f"seccomp child report mismatch: {report!r} != {expected!r}")
    return report


def _proc_policy_status(pid: int) -> dict[str, Any]:
    path = Path(f"/proc/{pid}/status")
    try:
        fields = {}
        for line in path.read_text().splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                fields[key] = value.strip()
        result = {
            "available": True,
            "seccomp_mode": int(fields["Seccomp"]),
            "no_new_privs": int(fields["NoNewPrivs"]),
            "filter_count": int(fields["Seccomp_filters"]) if "Seccomp_filters" in fields else None,
        }
        result["matches_policy"] = result["seccomp_mode"] == 2 and result["no_new_privs"] == 1
        return result
    except (OSError, KeyError, ValueError) as error:
        return {"available": False, "error": f"{type(error).__name__}: {error}", "matches_policy": None}


def _observe_process_image(pid: int, image: _SealedImage) -> dict[str, Any]:
    expected = _image_reference(image)
    path = f"/proc/{pid}/exe"
    observation = {
        "schema": "deepstream-rocm-process-image-observation-v1",
        "pid": pid,
        "proc_path": path,
        "expected": expected,
    }
    descriptor = None
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
        metadata = os.fstat(descriptor)
        observed = {
            "device": metadata.st_dev,
            "inode": metadata.st_ino,
            "size": metadata.st_size,
            "digest": _fd_digest(descriptor),
            "proc_link": os.readlink(path),
        }
        observation["available"] = True
        observation["observed"] = observed
        observation["matches_expected"] = (
            (metadata.st_dev, metadata.st_ino) == (expected["sealed_device"], expected["sealed_inode"])
            and observed["digest"] == expected["sealed_digest"]
            and observed["proc_link"] == expected["proc_link"]
        )
    except OSError as error:
        observation["available"] = False
        observation["matches_expected"] = None
        observation["error"] = f"{type(error).__name__}: {error}"
    finally:
        if descriptor is not None:
            os.close(descriptor)
    return observation


def _activity_initial_image(path: Path, expected_descriptor: str, expected_source: str) -> dict[str, Any]:
    pending = None
    for original_line in Path(path).read_text().splitlines():
        prefix = re.match(r"^\[pid\s+(\d+)\]\s+(.+)$", original_line)
        line = f"{prefix.group(1)} {prefix.group(2)}" if prefix else original_line
        unfinished = re.match(r'^(\d+)\s+execve\("((?:\\.|[^"\\])*)".*<unfinished \.\.\.>$', line)
        if unfinished is not None:
            if pending is not None:
                raise ValueError("interleaved initial activity execve")
            pending = (unfinished.group(1), _trace_string(unfinished.group(2)))
            if pending[1] != expected_descriptor:
                raise ValueError(f"activity initial executable mismatch: {pending[1]} != {expected_descriptor}")
            continue
        resumed = re.match(r"^(\d+)\s+<\.\.\.\s+execve\s+resumed>.*\s+=\s+(.+)$", line)
        if resumed is not None:
            if pending is None or pending[0] != resumed.group(1) or resumed.group(2) != "0":
                raise ValueError("initial activity execve did not complete successfully")
            observation = {
                "schema": "deepstream-rocm-activity-execution-identity-v1",
                "observed": True,
                "pid": int(pending[0]),
                "descriptor_path": pending[1],
                "source_path": expected_source,
            }
            return observation
        complete = re.match(r'^(\d+)\s+execve\("((?:\\.|[^"\\])*)".*\)\s+=\s+(.+)$', line)
        if complete is not None:
            if pending is not None or _trace_string(complete.group(2)) != expected_descriptor or complete.group(3) != "0":
                raise ValueError("activity initial executable identity or result mismatch")
            return {
                "schema": "deepstream-rocm-activity-execution-identity-v1",
                "observed": True,
                "pid": int(complete.group(1)),
                "descriptor_path": expected_descriptor,
                "source_path": expected_source,
            }
    raise ValueError("activity trace lacks a successful initial sealed execve")


def _container_command(value: Iterable[str] | str | None) -> tuple[str | None, list[str] | None]:
    if value is None:
        return None, None
    if isinstance(value, str):
        if not value:
            raise ValueError("container_command must not be empty")
        return value, None
    arguments = [str(argument) for argument in value]
    if not arguments:
        raise ValueError("container_command argv must not be empty")
    return shlex.join(arguments), arguments


def auxiliary_shell_commands(script: str) -> list[list[str]]:
    commands: list[list[str]] = []
    command: list[str] = []
    token: list[str] = []
    token_started = False
    quote = None
    index = 0

    def finish_token() -> None:
        nonlocal token, token_started
        if token_started:
            command.append("".join(token))
            token = []
            token_started = False

    while index < len(script):
        character = script[index]
        following = script[index + 1] if index + 1 < len(script) else ""
        if quote is not None:
            if character == quote:
                quote = None
                index += 1
                continue
            if character == "\\" and quote == '"':
                if not following:
                    raise ValueError("invalid shell quoting")
                if following in {'$', '`', '"', "\\"}:
                    token.append(following)
                    index += 2
                    continue
                if following in {"\n", "\r"}:
                    index += 2 + int(following == "\r" and script[index + 2:index + 3] == "\n")
                    continue
                token.extend(["\\", following])
                index += 2
                continue
            token.append(character)
            index += 1
            continue
        if character == "\\":
            if not following:
                raise ValueError("invalid shell quoting")
            if following in {"\n", "\r"}:
                index += 2 + int(following == "\r" and script[index + 2:index + 3] == "\n")
                continue
            token.append(following)
            token_started = True
            index += 2
            continue
        if character in {"'", '"'}:
            quote = character
            token_started = True
            index += 1
            continue
        if character in {"\n", "\r"}:
            raise ValueError("unsupported shell operator: unquoted newline")
        if character.isspace():
            finish_token()
            index += 1
            continue
        if character in ";&|<>()":
            if character == "&" and following == "&":
                finish_token()
                if not command:
                    raise ValueError("empty shell operation")
                commands.append(command)
                command = []
                index += 2
                continue
            raise ValueError(f"unsupported shell operator: {script[index:index + 2] if following else character}")
        token.append(character)
        token_started = True
        index += 1
    if quote is not None:
        raise ValueError("invalid shell quoting")
    finish_token()
    if command:
        commands.append(command)
    elif commands:
        raise ValueError("empty shell operation")
    if not commands:
        raise ValueError("no auxiliary commands")
    return commands


def _namespace_identities(pid: int | str) -> dict[str, str]:
    result = {}
    for name in ("uts", "mnt", "time"):
        try:
            result[name] = os.readlink(f"/proc/{pid}/ns/{name}")
        except OSError:
            continue
    return result


def _script_injection_arguments() -> list[str]:
    arguments = []
    for syscall in ("open", "openat", "openat2"):
        arguments.extend([
            "-e", f"inject={syscall}:delay_enter={EXECUTION_SUPERVISOR_DELAY_US}:delay_exit={EXECUTION_SUPERVISOR_DELAY_US}",
        ])
    return arguments


def _exec_injection_arguments() -> list[str]:
    arguments = []
    for syscall in ("execve", "execveat"):
        arguments.extend(["-e", f"inject={syscall}:delay_exit={EXECUTION_SUPERVISOR_EXEC_DELAY_US}"])
    return arguments


def _proc_readlink_injection_arguments() -> list[str]:
    arguments = []
    for syscall in ("readlink", "readlinkat"):
        arguments.extend([
            "-e", f"inject={syscall}:delay_enter={EXECUTION_SUPERVISOR_READLINK_DELAY_US}:delay_exit={EXECUTION_SUPERVISOR_READLINK_DELAY_US}",
        ])
    return arguments


def _attached_tracer_arguments(tool_path: str, trace_path: str, activity_trace: bool, proc_supervised: bool, workload_scripted: bool, pids: Iterable[int]) -> list[str]:
    arguments = [
        tool_path, "-f", "-q", "-s", "4096",
        "-e", f"trace={ACTIVITY_TRACE_SYSCALLS if activity_trace else 'open,openat,openat2,readlink,readlinkat,process'}",
    ]
    arguments.extend(_exec_injection_arguments())
    if workload_scripted:
        arguments.extend(_script_injection_arguments())
    if proc_supervised:
        arguments.extend(_proc_readlink_injection_arguments())
    arguments.extend(["-o", trace_path, "-A"])
    for pid in sorted(pids):
        arguments.extend(["-p", str(pid)])
    return arguments


def _proc_start_ticks(pid: int) -> int:
    status = Path(f"/proc/{pid}/stat").read_text()
    fields = status[status.rfind(") ") + 2:].split()
    return int(fields[19])


def _process_started_monotonic_ns(start_ticks: int) -> int:
    uptime = float(Path("/proc/uptime").read_text().split()[0])
    return time.monotonic_ns() - round(uptime * 1_000_000_000) + round(start_ticks * 1_000_000_000 / os.sysconf("SC_CLK_TCK"))


def _proc_children(pid: int) -> list[int]:
    try:
        return [int(value) for value in Path(f"/proc/{pid}/task/{pid}/children").read_text().split()]
    except (OSError, ValueError):
        return []


def _proc_descendants(pid: int) -> set[int]:
    result = set()
    pending = [pid]
    while pending:
        for child in _proc_children(pending.pop()):
            if child not in result:
                result.add(child)
                pending.append(child)
    return result


def _proc_path_read(pid: int, address: int, size: int) -> bytes:
    with open(f"/proc/{pid}/mem", "rb", buffering=0) as stream:
        return os.pread(stream.fileno(), size, address)


def _proc_path_write(pid: int, address: int, value: bytes) -> None:
    with open(f"/proc/{pid}/mem", "r+b", buffering=0) as stream:
        remaining = memoryview(value)
        offset = 0
        while remaining:
            written = os.pwrite(stream.fileno(), remaining, address + offset)
            remaining = remaining[written:]
            offset += written


def _proc_exe_trace_events(path: str, proc_link: str, source_path: str) -> int:
    count = 0
    pending = set()
    for original_line in Path(path).read_text().splitlines():
        pid_prefix = re.match(r"^\[pid\s+(\d+)\]\s+(.+)$", original_line)
        line = f"{pid_prefix.group(1)} {pid_prefix.group(2)}" if pid_prefix else original_line
        if "resumed>" not in line and not re.search(r"\breadlink(?:at)?\(", line):
            continue
        if "resumed>" not in line and '"/proc/self/exe"' not in line and '"/proc/thread-self/exe"' not in line:
            continue
        unfinished = re.match(r"^(\d+)\s+(readlink|readlinkat)\(.*<unfinished \.\.\.>$", line)
        if unfinished is not None:
            key = (unfinished.group(1), unfinished.group(2))
            if key in pending:
                raise ValueError(f"duplicate unfinished proc-exe readlink: {key}")
            pending.add(key)
            continue
        resumed = re.match(r"^(\d+)\s+<\.\.\.\s+(readlink|readlinkat)\s+resumed>.*\s+=\s+(.+)$", line)
        if resumed is not None:
            key = (resumed.group(1), resumed.group(2))
            if key in pending:
                pending.remove(key)
                count += 1
            continue
        if f'"{proc_link}"' in line or f'"{source_path}"' in line:
            count += 1
    if pending:
        raise ValueError("unfinished proc-exe readlink in activity trace")
    return count


def _workload_exit_status(path: str, pid: int) -> int | None:
    result = None
    for original_line in Path(path).read_text().splitlines():
        prefix = re.match(r"^\[pid\s+(\d+)\]\s+(.+)$", original_line)
        if prefix is not None and int(prefix.group(1)) != pid:
            continue
        line = f"{prefix.group(1)} {prefix.group(2)}" if prefix is not None else original_line
        status = None
        exited = re.fullmatch(rf"{pid}\s+\+\+\+ exited with (\d+) \+\+\+", line)
        if exited is not None:
            status = int(exited.group(1))
        killed = re.fullmatch(rf"{pid}\s+\+\+\+ killed by (SIG[A-Z0-9]+)(?:\s+\([^)]*\))? \+\+\+", line)
        if killed is not None:
            status = -int(getattr(signal, killed.group(1)))
        if status is not None:
            if result is not None:
                kind = "conflicting" if result != status else "duplicate"
                raise ValueError(f"{kind} exit records for PID {pid}")
            result = status
    return result


class _ExecutionSupervision:
    def __init__(self, process: subprocess.Popen, images: list[_SealedImage], required_source_path: str | None, required_exec_path: str | None, proc_image: _SealedImage | None, trace_path: str, handoff_config: dict[str, Any] | None = None, workload: _PreparedExecutionImage | None = None, workload_observation_path: Path | None = None, profiler: _PreparedExecutionImage | None = None) -> None:
        self.process = process
        self.images = images
        self.profiler = profiler
        self.required_source_path = required_source_path
        self.required_exec_path = required_exec_path
        self.proc_image = proc_image
        self.proc_images = [
            image for image in (
                proc_image,
                workload.final_image if workload is not None and workload.evidence["loader"]["origin_rewritten"] else None,
            ) if image is not None
        ]
        self.workload = workload
        self.workload_observation_path = workload_observation_path
        self.workload_exec_observation = None
        self.trace_path = trace_path
        self.handoff_config = handoff_config
        self.handoff_event = threading.Event()
        self.handoff_observation = None
        self.handoff_chain = []
        self.tracer_open_supervision = workload is not None and bool(workload.evidence["shebang_chain"])
        self.workload_pid = None
        self.workload_process_start_ticks = None
        self.workload_started_monotonic_ns = None
        self.workload_exit_observed_monotonic_ns = None
        self.root_profiler_pid = None
        self.root_profiler_process_start_ticks = None
        self.root_profiler_started_monotonic_ns = None
        self.root_profiler_exit_observed_monotonic_ns = None
        self.root_profiler_exec_observation = None
        self.handoff_policy_observation = None
        self.handoff_process_image_observation = None
        self.handoff_process_start_ticks = None
        self.handoff_process_started_monotonic_ns = None
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, name="rocm-execution-supervision", daemon=True)
        self.redirected = set()
        self.pending = {}
        self.redirects = []
        self.proc_exe_rewrites = []
        self.error = None
        self.known_pids = set()

    def start(self) -> None:
        self.thread.start()

    def _kill_tree(self) -> None:
        survivors = _proc_descendants(self.process.pid) | self.known_pids
        try:
            self.process.kill()
        except ProcessLookupError:
            pass
        for pid in survivors:
            try:
                os.kill(pid, 9)
            except ProcessLookupError:
                pass

    def _sealed_descriptor(self, pid: int, image: _SealedImage) -> dict[str, Any] | None:
        inherited = int(image.descriptor_path.rsplit("/", 1)[1])
        expected = image.evidence["memfd"]
        try:
            descriptors = os.listdir(f"/proc/{pid}/fd")
        except OSError:
            return None
        for value in descriptors:
            if not value.isdigit() or int(value) == inherited:
                continue
            path = f"/proc/{pid}/fd/{value}"
            try:
                if os.readlink(path) != expected["proc_link"]:
                    continue
                details = os.stat(path)
            except OSError:
                continue
            if (details.st_dev, details.st_ino) == (expected["device"], expected["inode"]):
                return {"fd": int(value), "device": details.st_dev, "inode": details.st_ino}
        return None

    @staticmethod
    def _redirect_key(pid: int, image: _SealedImage) -> tuple[int, str, str]:
        return pid, image.source_path, image.exec_path

    def _required_redirected(self, source_path: str, exec_path: str) -> bool:
        return any(source == source_path and executable == exec_path for _, source, executable in self.redirected)

    def _observe_workload_exec(self, pids: Iterable[int]) -> None:
        if self.workload is None or self.workload_exec_observation is not None:
            return
        expected_argv = self.workload.actual_argv
        for pid in sorted(pids):
            try:
                argv = [os.fsdecode(value) for value in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0") if value]
                if argv != expected_argv:
                    continue
                status = Path(f"/proc/{pid}/stat").read_text()
                fields = status[status.rfind(") ") + 2:].split()
                start_ticks = int(fields[19])
            except (OSError, ValueError, IndexError):
                continue
            process_image = _observe_process_image(pid, self.workload.final_image)
            if process_image["matches_expected"] is None:
                continue
            if process_image["matches_expected"] is not True:
                raise ValueError("actual wrapped workload /proc/PID/exe does not match the sealed target")
            observation = {
                "schema": "deepstream-rocm-workload-exec-observation-v1",
                "pid": pid,
                "process_start_ticks": start_ticks,
                "logical_exec_path": self.workload.images[0].exec_path,
                "logical_argv": self.workload.evidence["logical_argv"],
                "actual_argv": expected_argv,
                "process_image": process_image,
            }
            if self.workload_observation_path is None:
                raise ValueError("wrapped workload observation path is missing")
            _write_json(self.workload_observation_path, observation)
            self.workload_exec_observation = json.loads(self.workload_observation_path.read_text())
            self.workload_pid = pid
            self.workload_process_start_ticks = start_ticks
            self.workload_started_monotonic_ns = _process_started_monotonic_ns(start_ticks)
            return

    def _observe_root_profiler_exec(self, pids: Iterable[int]) -> None:
        if self.profiler is None or self.root_profiler_pid is not None:
            return
        expected_argv = (
            _sealed_workload_launch_argv(self.profiler.evidence, self.workload.evidence)
            if self.workload is not None else self.profiler.actual_argv
        )
        for pid in sorted(pids):
            try:
                argv = [os.fsdecode(value) for value in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0") if value]
                if argv != expected_argv:
                    continue
                status = Path(f"/proc/{pid}/stat").read_text()
                fields = status[status.rfind(") ") + 2:].split()
                start_ticks = int(fields[19])
            except (OSError, ValueError, IndexError):
                continue
            process_image = _observe_process_image(pid, self.profiler.final_image)
            if process_image["matches_expected"] is None:
                continue
            if process_image["matches_expected"] is not True:
                raise ValueError("actual root profiler /proc/PID/exe does not match the sealed profiler")
            self.root_profiler_pid = pid
            self.root_profiler_process_start_ticks = start_ticks
            self.root_profiler_started_monotonic_ns = _process_started_monotonic_ns(start_ticks)
            self.root_profiler_exec_observation = {
                "schema": "deepstream-rocm-workload-exec-observation-v1",
                "pid": pid,
                "process_start_ticks": start_ticks,
                "logical_exec_path": self.profiler.images[0].exec_path,
                "logical_argv": self.profiler.evidence["logical_argv"],
                "actual_argv": expected_argv,
                "process_image": process_image,
            }
            return

    @staticmethod
    def _process_exited(pid: int, start_ticks: int) -> bool:
        try:
            status = Path(f"/proc/{pid}/stat").read_text()
        except (FileNotFoundError, ProcessLookupError):
            return True
        fields = status[status.rfind(") ") + 2:].split()
        if int(fields[19]) != start_ticks:
            raise ValueError(f"observed process generation changed for PID {pid}")
        return fields[0] == "Z"

    def _observe_process_exits(self) -> None:
        observed = time.monotonic_ns()
        if (
            self.workload_pid is not None and self.workload_process_start_ticks is not None
            and self.workload_exit_observed_monotonic_ns is None
            and self._process_exited(self.workload_pid, self.workload_process_start_ticks)
        ):
            self.workload_exit_observed_monotonic_ns = observed
        if (
            self.root_profiler_pid is not None and self.root_profiler_process_start_ticks is not None
            and self.root_profiler_exit_observed_monotonic_ns is None
            and self._process_exited(self.root_profiler_pid, self.root_profiler_process_start_ticks)
        ):
            self.root_profiler_exit_observed_monotonic_ns = observed

    def _await_initial_trace(self) -> None:
        redirect = self.redirects[-1]
        deadline = time.monotonic() + 5.0
        prefix = f"{redirect['pid']} "
        pending = {}
        while time.monotonic() < deadline:
            try:
                lines = Path(self.trace_path).read_text().splitlines()
            except OSError:
                lines = []
            for original_line in lines:
                pid_prefix = re.match(r"^\[pid\s+(\d+)\]\s+(.+)$", original_line)
                line = f"{pid_prefix.group(1)} {pid_prefix.group(2)}" if pid_prefix else original_line
                if not line.startswith(prefix):
                    continue
                unfinished = re.match(r"^(\d+)\s+(open|openat|openat2)\(.*<unfinished \.\.\.>$", line)
                if unfinished is not None:
                    opened_path = _trace_open_path(line)
                    key = (unfinished.group(1), unfinished.group(2))
                    pending[key] = opened_path if opened_path in {redirect["matched_path"], redirect["descriptor_path"]} else None
                    continue
                resumed = re.match(r"^(\d+)\s+<\.\.\.\s+(open|openat|openat2)\s+resumed>.*\s+=\s+(.+)$", line)
                if resumed is not None:
                    key = (resumed.group(1), resumed.group(2))
                    if pending.pop(key, None) is not None and re.fullmatch(rf"{redirect['fd']}(?:\s+\(.*\))?", resumed.group(3).strip()):
                        return
                    continue
                opened_path = _trace_open_path(line)
                if opened_path not in {redirect["matched_path"], redirect["descriptor_path"]}:
                    continue
                if re.search(rf"=\s+{redirect['fd']}(?:\s|$)", line):
                    return
            time.sleep(0.001)
        raise TimeoutError("initial sealed script open was not present in the tracer output")

    def _stop_tree(self, pids: Iterable[int]) -> list[int]:
        stopped = sorted(pids)
        for pid in stopped:
            try:
                os.kill(pid, signal.SIGSTOP)
            except ProcessLookupError:
                continue
        deadline = time.monotonic() + 5.0
        for pid in stopped:
            while time.monotonic() < deadline:
                try:
                    status = Path(f"/proc/{pid}/stat").read_text()
                    state = status.rsplit(") ", 1)[1][:1]
                except OSError:
                    break
                if state in {"T", "t", "Z"}:
                    break
                time.sleep(0.001)
            else:
                raise TimeoutError(f"could not stop descendant {pid} for tracer handoff")
        return stopped

    def _start_attached_tracer(self, pids: list[int], workload_open_supervision: bool) -> None:
        if not pids:
            raise ValueError("script supervision handoff has no live tracee")
        config = self.handoff_config
        tracer = config["tracer_image"]
        arguments = _attached_tracer_arguments(
            tracer.source_path, self.trace_path, config["activity_trace"], bool(self.proc_images),
            workload_open_supervision, pids,
        )
        self.tracer_open_supervision = workload_open_supervision
        policy = _prepare_seccomp_policy()
        report_read, report_write = os.pipe()
        process = None
        try:
            def install_policy() -> None:
                try:
                    policy.install(report_write)
                finally:
                    os.close(report_write)
            try:
                process = subprocess.Popen(
                    arguments,
                    executable=tracer.descriptor_path,
                    cwd=config["cwd"],
                    env=config["environment"],
                    stdin=subprocess.DEVNULL,
                    stdout=config["stdout"],
                    stderr=config["stderr"],
                    pass_fds=(*[image.fd for image in config["images"]], report_write),
                    preexec_fn=install_policy,
                )
            finally:
                os.close(report_write)
                policy.release()
            self.handoff_process_start_ticks = _proc_start_ticks(process.pid)
            self.handoff_process_started_monotonic_ns = _process_started_monotonic_ns(self.handoff_process_start_ticks)
            report = _read_policy_report(report_read, policy.evidence["policy_digest"], process.pid)
            os.close(report_read)
            report_read = None
            status = _proc_policy_status(process.pid)
            if status["matches_policy"] is not True:
                raise ValueError("attached tracer seccomp status mismatch")
            self.handoff_policy_observation = {
                "schema": "deepstream-rocm-seccomp-observation-v1",
                "policy_digest": policy.evidence["policy_digest"],
                "child_report": report,
                "proc_status": status,
                "verified": True,
            }
            self.handoff_process_image_observation = _observe_process_image(process.pid, tracer)
            self.handoff_process_image_observation["initial_image_confirmed"] = True if self.handoff_process_image_observation["matches_expected"] is True else None
            if self.handoff_process_image_observation["matches_expected"] is not True:
                raise ValueError(f"attached tracer image mismatch: {self.handoff_process_image_observation}")
            deadline = time.monotonic() + 5.0
            for pid in pids:
                while time.monotonic() < deadline:
                    try:
                        fields = Path(f"/proc/{pid}/status").read_text().splitlines()
                        tracer_pid = next((int(line.split()[1]) for line in fields if line.startswith("TracerPid:")), 0)
                    except OSError:
                        break
                    if tracer_pid == process.pid:
                        break
                    time.sleep(0.001)
                else:
                    raise TimeoutError(f"attached tracer did not acquire descendant {pid}")
            for pid in pids:
                try:
                    os.kill(pid, signal.SIGCONT)
                except ProcessLookupError:
                    pass
            self.handoff_observation = {
                "completed": True,
                "attached": True,
                "previous_process_id": self.process.pid,
                "process_id": process.pid,
                "stopped_pids": pids,
                "argv": arguments,
                "trace_append": True,
            }
            self.process = process
            self.handoff_event.set()
        except Exception:
            if process is not None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
            self.handoff_event.set()
            raise
        finally:
            policy.release()
            if report_read is not None:
                os.close(report_read)

    def _handoff_tracer(self, workload_open_supervision: bool = False) -> None:
        if self.workload is None:
            self.workload_pid = self.redirects[-1]["pid"]
            try:
                self.workload_process_start_ticks = _proc_start_ticks(self.workload_pid)
                self.workload_started_monotonic_ns = _process_started_monotonic_ns(self.workload_process_start_ticks)
            except OSError:
                pass
        self._await_initial_trace()
        previous = self.process
        previous_handoff = self.handoff_observation
        chained = previous_handoff is not None
        if not chained and not _proc_children(previous.pid):
            deadline = time.monotonic() + 5.0
            while previous.poll() is None and time.monotonic() < deadline:
                time.sleep(0.0002)
        if previous.poll() is not None:
            if chained:
                return
            self.handoff_observation = {
                "completed": True,
                "attached": False,
                "previous_process_id": previous.pid,
                "process_id": previous.pid,
                "stopped_pids": [],
                "argv": [],
                "trace_append": False,
                "workload_exit_code": previous.returncode,
            }
            self.handoff_event.set()
            return
        traced = _proc_descendants(previous.pid)
        if chained:
            for pid in self.known_pids:
                try:
                    fields = Path(f"/proc/{pid}/status").read_text().splitlines()
                    tracer_pid = next((int(line.split()[1]) for line in fields if line.startswith("TracerPid:")), 0)
                except OSError:
                    continue
                if tracer_pid == previous.pid:
                    traced.add(pid)
        stopped = self._stop_tree(traced)
        if chained:
            self.handoff_event.clear()
            self.handoff_chain.append(previous_handoff)
        previous.kill()
        self._start_attached_tracer(stopped, workload_open_supervision)

    def _rewrite_script_open(self, pid: int, syscall: str, address: int) -> None:
        key = (pid, address)
        if key in self.pending:
            image, original_region, matched_path = self.pending[key]
            opened = self._sealed_descriptor(pid, image)
            if opened is None:
                return
            _proc_path_write(pid, address, original_region)
            if _proc_path_read(pid, address, len(original_region)) != original_region:
                raise ValueError("could not restore the original script pathname")
            self.redirected.add(self._redirect_key(pid, image))
            self.redirects.append({
                "pid": pid,
                "syscall": syscall,
                "source_path": image.source_path,
                "exec_path": image.exec_path,
                "matched_path": matched_path,
                "descriptor_path": image.descriptor_path,
                "sealed_digest": image.evidence["memfd"]["digest"],
                **opened,
                "original_path_restored": True,
            })
            del self.pending[key]
            return
        for image in self.images:
            if self._redirect_key(pid, image) in self.redirected:
                continue
            sealed = image.descriptor_path.encode()
            for candidate in dict.fromkeys((image.exec_path, image.source_path)):
                original = candidate.encode()
                try:
                    original_region = _proc_path_read(pid, address, max(len(original) + 1, len(sealed) + 1))
                except OSError:
                    continue
                if original_region[:len(original)] == original and original_region[len(original):len(original) + 1] == b"\0":
                    _proc_path_write(pid, address, sealed + b"\0")
                    self.pending[key] = (image, original_region, candidate)
                    break

    def _run(self) -> None:
        deadline = time.monotonic_ns() + EXECUTION_SUPERVISOR_TIMEOUT_NS
        syscall_numbers = EXECUTION_SUPERVISOR_SYSCALLS[os.uname().machine.lower()]
        try:
            while self.process.poll() is None and not self.stop_event.is_set():
                if time.monotonic_ns() > deadline:
                    raise TimeoutError("script supervision timed out before the required sealed read")
                descendants = _proc_descendants(self.process.pid)
                for known_pid in list(self.known_pids):
                    descendants.update(_proc_descendants(known_pid))
                self.known_pids.update(descendants)
                for pid in sorted(self.known_pids | descendants):
                    try:
                        fields = Path(f"/proc/{pid}/syscall").read_text().split()
                    except OSError:
                        continue
                    if not fields or not fields[0].lstrip("-").isdigit():
                        continue
                    number = int(fields[0])
                    if self.proc_images and number in EXECUTION_SUPERVISOR_READLINK_SYSCALLS[os.uname().machine.lower()]:
                        syscall, path_index, buffer_index, size_index = EXECUTION_SUPERVISOR_READLINK_SYSCALLS[os.uname().machine.lower()][number]
                        path_address = int(fields[path_index], 0)
                        try:
                            requested = _proc_path_read(pid, path_address, len("/proc/thread-self/exe")).split(b"\0", 1)[0]
                        except OSError:
                            continue
                        if requested not in {b"/proc/self/exe", b"/proc/thread-self/exe"}:
                            continue
                        buffer_address = int(fields[buffer_index], 0)
                        size = int(fields[size_index], 0)
                        if size == 0:
                            continue
                        for proc_image in self.proc_images:
                            expected_link = proc_image.evidence["memfd"]["proc_link"].encode()
                            original = proc_image.source_path.encode()
                            length = min(size, len(expected_link))
                            try:
                                current = _proc_path_read(pid, buffer_address, length)
                            except OSError:
                                continue
                            if current != expected_link[:length]:
                                continue
                            restored = original[:min(size, len(original))]
                            _proc_path_write(pid, buffer_address, restored)
                            if _proc_path_read(pid, buffer_address, len(restored)) != restored:
                                raise ValueError("could not restore the original proc-exe pathname")
                            self.proc_exe_rewrites.append({
                                "pid": pid,
                                "syscall": syscall,
                                "source_path": proc_image.source_path,
                                "sealed_proc_link": proc_image.evidence["memfd"]["proc_link"],
                                "returned_length": len(restored),
                                "original_path_restored": True,
                            })
                            break
                        continue
                    names = {value: key for key, value in syscall_numbers.items()}
                    if number not in names:
                        continue
                    syscall = names[number]
                    address = int(fields[1 if syscall == "open" else 2], 0)
                    self._rewrite_script_open(pid, syscall, address)
                observed_pids = self.known_pids | descendants
                self._observe_workload_exec(observed_pids)
                self._observe_root_profiler_exec(observed_pids)
                self._observe_process_exits()
                if self.handoff_config is not None and self.handoff_observation is None and self.required_exec_path is not None and self._required_redirected(self.required_source_path, self.required_exec_path) and not self.pending:
                    self._handoff_tracer()
                if (
                    self.handoff_config is not None and self.handoff_observation is not None
                    and self.workload is not None and self.workload.evidence["shebang_chain"]
                    and not self.pending and self.process.poll() is None
                ):
                    workload_read = self._required_redirected(self.workload.images[-2].source_path, self.workload.images[-2].exec_path)
                    open_supervision = self.workload_exec_observation is not None and not workload_read
                    if open_supervision != self.tracer_open_supervision:
                        self._handoff_tracer(open_supervision)
                time.sleep(0.0002)
            expected_rewrites = sum(
                _proc_exe_trace_events(self.trace_path, image.evidence["memfd"]["proc_link"], image.source_path)
                for image in self.proc_images
            )
            if expected_rewrites != len(self.proc_exe_rewrites):
                raise ValueError(f"proc-exe supervision missed {expected_rewrites - len(self.proc_exe_rewrites)} readlink results")
            if self.pending:
                raise ValueError("script supervision ended with an unrestored script pathname")
            if self.required_exec_path is not None and not self._required_redirected(self.required_source_path, self.required_exec_path):
                raise ValueError(f"script supervision did not seal the required initial read: {self.required_source_path}")
            if self.workload is not None and self.workload_exec_observation is None:
                raise ValueError("script supervision did not observe the sealed wrapped workload exec")
            if self.workload is not None and self.workload.evidence["shebang_chain"]:
                required_source = self.workload.images[-2].source_path
                required_exec = self.workload.images[-2].exec_path
                if not self._required_redirected(required_source, required_exec):
                    raise ValueError(f"script supervision did not seal the wrapped workload read: {required_source}")
        except Exception as error:
            if self.error is None:
                self.error = f"{type(error).__name__}: {error}"
            self.handoff_event.set()
            self._kill_tree()

    def _finished_exit_status(self, pid: int) -> int | None:
        deadline = time.monotonic() + 5.0
        while True:
            result = _workload_exit_status(self.trace_path, pid)
            if result is not None or time.monotonic() >= deadline:
                return result
            time.sleep(0.001)

    def finish(self) -> dict[str, Any]:
        self.stop_event.set()
        self.thread.join(timeout=5.0)
        if self.thread.is_alive():
            self.error = self.error or "TimeoutError: script supervision did not stop"
            self._kill_tree()
            self.thread.join(timeout=5.0)
        try:
            self._observe_process_exits()
        except Exception as error:
            self.error = self.error or f"{type(error).__name__}: {error}"
        workload_exit_code = None
        root_profiler_exit_code = None
        target_observation = None
        if self.root_profiler_pid is not None:
            root_profiler_exit_code = self._finished_exit_status(self.root_profiler_pid)
        if self.workload is not None:
            if self.workload_pid is not None:
                workload_exit_code = self._finished_exit_status(self.workload_pid)
            if (
                workload_exit_code is None or root_profiler_exit_code is None
                or self.workload_process_start_ticks is None or self.root_profiler_process_start_ticks is None
                or self.workload_exit_observed_monotonic_ns is None or self.root_profiler_exit_observed_monotonic_ns is None
            ):
                self.error = self.error or "ValueError: independent profiler/workload lifecycle evidence was not captured"
        else:
            if (
                root_profiler_exit_code is None or self.root_profiler_process_start_ticks is None
                or self.root_profiler_started_monotonic_ns is None or self.root_profiler_exit_observed_monotonic_ns is None
                or self.root_profiler_exec_observation is None
            ):
                missing = {
                    "exit": root_profiler_exit_code is None,
                    "ticks": self.root_profiler_process_start_ticks is None,
                    "started": self.root_profiler_started_monotonic_ns is None,
                    "exit_observed": self.root_profiler_exit_observed_monotonic_ns is None,
                    "exec": self.root_profiler_exec_observation is None,
                }
                self.error = self.error or f"ValueError: traced target lifecycle evidence was not captured: {missing}"
            else:
                target_observation = {
                    "schema": TARGET_PROCESS_OBSERVATION_SCHEMA,
                    "pid": self.root_profiler_pid,
                    "process_start_ticks": self.root_profiler_process_start_ticks,
                    "started_monotonic_ns": self.root_profiler_started_monotonic_ns,
                    "exit_observed_monotonic_ns": self.root_profiler_exit_observed_monotonic_ns,
                    "exit_code": root_profiler_exit_code,
                    "exec_observation": self.root_profiler_exec_observation,
                }
            if self.handoff_observation is not None:
                if self.handoff_observation.get("attached") is False:
                    workload_exit_code = self.handoff_observation["workload_exit_code"]
                else:
                    workload_exit_code = self._finished_exit_status(self.workload_pid)
                if workload_exit_code is None:
                    self.error = self.error or "ValueError: workload exit status was not captured"
        outer_completed = self.required_exec_path is None or (
            self._required_redirected(self.required_source_path, self.required_exec_path)
            and self.handoff_observation is not None
            and self.handoff_observation.get("completed") is True
            and workload_exit_code is not None
        )
        workload_completed = self.workload is None or (
            self.workload_exec_observation is not None and workload_exit_code is not None and root_profiler_exit_code is not None
        )
        if self.workload is not None and self.workload.evidence["shebang_chain"]:
            workload_completed = workload_completed and self._required_redirected(
                self.workload.images[-2].source_path, self.workload.images[-2].exec_path,
            )
        return {
            "schema": EXECUTION_SUPERVISOR_OBSERVATION_SCHEMA,
            "target_process_observation": target_observation,
            "root_profiler_pid": self.root_profiler_pid if self.workload is not None else None,
            "root_profiler_process_start_ticks": self.root_profiler_process_start_ticks if self.workload is not None else None,
            "root_profiler_started_monotonic_ns": self.root_profiler_started_monotonic_ns if self.workload is not None else None,
            "root_profiler_exit_code": root_profiler_exit_code if self.workload is not None else None,
            "root_profiler_exit_observed_monotonic_ns": self.root_profiler_exit_observed_monotonic_ns if self.workload is not None else None,
            "root_profiler_exec_observation": self.root_profiler_exec_observation if self.workload is not None else None,
            "workload_pid": self.workload_pid,
            "workload_process_start_ticks": self.workload_process_start_ticks,
            "workload_started_monotonic_ns": self.workload_started_monotonic_ns,
            "workload_exit_code": workload_exit_code,
            "workload_exit_observed_monotonic_ns": self.workload_exit_observed_monotonic_ns,
            "required_source_path": self.required_source_path,
            "required_exec_path": self.required_exec_path,
            "redirects": self.redirects,
            "proc_exe_rewrites": self.proc_exe_rewrites,
            "handoff": self.handoff_observation,
            "handoff_chain": self.handoff_chain,
            "pending_repairs": len(self.pending),
            "completed": self.error is None and outer_completed and workload_completed and not self.pending and not self.thread.is_alive(),
            "error": self.error,
            "open_event_limit": None,
            "timeout_ns": EXECUTION_SUPERVISOR_TIMEOUT_NS,
        }

    def abort(self) -> None:
        self.stop_event.set()
        self._kill_tree()
        self.thread.join(timeout=5.0)


def _terminate_observed_process(process: subprocess.Popen) -> None:
    try:
        process.terminate()
    except ProcessLookupError:
        pass
    except Exception:
        try:
            process.kill()
        except ProcessLookupError:
            pass
    try:
        process.wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        try:
            process.kill()
        except ProcessLookupError:
            pass
        process.wait()


def _activity_symlink_snapshot(cwd: Path, additional_paths: Iterable[Path] = (), search_paths: Iterable[Path] = (), shallow_paths: Iterable[Path] = ()) -> tuple[dict[str, str], dict[str, list[int]], list[str], list[str]]:
    symlinks: dict[str, str] = {}
    symlink_inodes: dict[str, list[int]] = {}
    non_symlinks: set[str] = set()
    sealed_directories: set[str] = set()
    target_chains: list[tuple[Path, str]] = []

    def capture(path: Path) -> str | None:
        try:
            metadata = path.lstat()
        except (FileNotFoundError, PermissionError):
            return None
        if not stat.S_ISLNK(metadata.st_mode):
            return None
        try:
            target = os.readlink(path)
            confirmed = path.lstat()
        except (FileNotFoundError, PermissionError):
            return None
        identity = [metadata.st_dev, metadata.st_ino]
        if not stat.S_ISLNK(confirmed.st_mode) or identity != [confirmed.st_dev, confirmed.st_ino]:
            raise ValueError(f"symlink changed during activity snapshot: {path}")
        key = str(path)
        if key in symlinks and (symlinks[key] != target or symlink_inodes[key] != identity):
            raise ValueError(f"symlink changed during activity snapshot: {path}")
        if key not in symlinks:
            target_chains.append((path, target))
        symlinks[key] = target
        symlink_inodes[key] = identity
        return target

    def capture_chain(candidate: Path, active: frozenset[str] = frozenset()) -> Path:
        current = Path(candidate.anchor)
        for part in candidate.parts[1:]:
            if part == "..":
                current = current.parent
                continue
            path = current / part
            if str(path) in active:
                return path
            target = capture(path)
            if target is None:
                try:
                    if stat.S_ISDIR(path.lstat().st_mode):
                        non_symlinks.add(str(path))
                except OSError:
                    pass
                current = path
                continue
            replacement = Path(target)
            if not replacement.is_absolute():
                replacement = path.parent / replacement
            current = capture_chain(replacement, active | {str(path)})
        return current

    scanned_directories: set[tuple[int, int]] = set()
    allowed_home_roots = {cwd.resolve(strict=False)}

    def scan(directory: Path, recurse: bool = True) -> None:
        details = None
        try:
            directory = directory.resolve(strict=True)
            details = directory.stat()
            identity = details.st_dev, details.st_ino
            if identity in scanned_directories:
                return
            scanned_directories.add(identity)
            entries = os.scandir(directory)
        except PermissionError as error:
            if (details is not None and details.st_uid == os.getuid()) or os.access(directory, os.W_OK) or os.access(directory.parent, os.W_OK):
                raise ValueError(f"cannot enumerate activity snapshot directory {directory}: {error}") from error
            return
        except (FileNotFoundError, NotADirectoryError):
            return
        except (OSError, RuntimeError) as error:
            raise ValueError(f"cannot enumerate activity snapshot directory {directory}: {error}") from error
        try:
            with entries:
                for entry in entries:
                    path = Path(entry.path)
                    if entry.is_symlink():
                        target = capture(path)
                        if target is not None:
                            replacement = Path(target)
                            if not replacement.is_absolute():
                                replacement = path.parent / replacement
                            try:
                                resolved = replacement.resolve(strict=False)
                            except (OSError, RuntimeError):
                                continue
                            if resolved == Path("/") or any(resolved.is_relative_to(root) for root in ("/proc", "/dev")):
                                continue
                            if resolved.is_relative_to("/sys"):
                                scan(resolved, recurse=False)
                                continue
                            if resolved.is_relative_to("/home") and not any(resolved.is_relative_to(root) for root in allowed_home_roots):
                                continue
                            scan(resolved)
                    elif entry.is_dir(follow_symlinks=False):
                        non_symlinks.add(str(path))
                        if recurse:
                            scan(path)
        except OSError as error:
            raise ValueError(f"cannot enumerate activity snapshot directory {directory}: {error}") from error
        sealed_directories.add(str(directory))

    capture_chain(cwd)
    scan(cwd)
    for candidate in additional_paths:
        capture_chain(candidate)
    system_directories = (
        "/bin", "/sbin", "/lib", "/lib64", "/usr/bin", "/usr/sbin", "/usr/lib",
        "/usr/lib64", "/usr/local/bin", "/usr/local/sbin", "/usr/local/lib", "/etc", "/etc/alternatives",
        "/usr/share/locale", "/usr/share/zoneinfo",
        *(str(path) for root in (Path("/lib"), Path("/usr/lib")) for path in root.glob("*-linux-gnu*") if path.is_dir()),
        *(str(path) for root in (Path("/usr/lib"), Path("/usr/local/lib")) for path in root.glob("python3*") if path.is_dir()),
    )
    for value in dict.fromkeys([*system_directories, *search_paths]):
        directory = Path(value)
        capture_chain(directory)
        try:
            allowed_home_roots.add(directory.resolve(strict=False))
        except (OSError, RuntimeError):
            pass
        scan(directory)
    for directory in dict.fromkeys(shallow_paths):
        directory = Path(directory)
        capture_chain(directory)
        try:
            allowed_home_roots.add(directory.resolve(strict=False))
        except (OSError, RuntimeError):
            pass
        scan(directory, recurse=False)
    index = 0
    while index < len(target_chains):
        path, target = target_chains[index]
        index += 1
        replacement = Path(target)
        if not replacement.is_absolute():
            replacement = path.parent / replacement
        capture_chain(replacement)
    return symlinks, symlink_inodes, sorted(non_symlinks), sorted(sealed_directories)


def _sealed_workload_launch_argv(execution_image: dict[str, Any], workload_image: dict[str, Any]) -> list[str]:
    logical = execution_image["logical_argv"]
    actual = execution_image["actual_argv"]
    workload_logical = workload_image["logical_argv"]
    logical_prefix = len(logical) - len(workload_logical)
    actual_prefix = len(actual) - len(workload_logical)
    if logical_prefix < 1 or actual_prefix < 0 or logical[logical_prefix - 1] != "--":
        raise ValueError("wrapped workload must follow the profiler -- separator")
    if logical[logical_prefix:] != workload_logical or actual[actual_prefix:] != workload_logical:
        raise ValueError("wrapped workload does not match the profiler target argv")
    return [*actual[:actual_prefix], *workload_image["actual_argv"]]


def execute(
    argv: Iterable[str],
    *,
    wrapped_argv: Iterable[str] | None = None,
    cwd: Path,
    evidence_root: Path,
    execution_id: str,
    acceptance_run_id: str,
    environment: dict[str, str],
    parent_execution_id: str | None = None,
    execution_backend: str = "host",
    image_manifest_digest: str | None = None,
    image_config_digest: str | None = None,
    source_commit: str | None = None,
    source_tree_digest: str | None = None,
    container_command: Iterable[str] | str | None = None,
    runtime_identity: dict[str, Any] | None = None,
    namespace_evidence: dict[str, Any] | None = None,
    mounts: list[dict[str, Any]] | None = None,
    devices: list[dict[str, Any]] | None = None,
    container_environment: dict[str, str] | None = None,
    container_working_dir: str | None = None,
    container_user: str | None = None,
    on_spawn: Callable[[subprocess.Popen], None] | None = None,
    on_complete: Callable[[subprocess.Popen], None] | None = None,
    activity_trace: bool = False,
) -> dict[str, Any]:
    arguments = [str(argument) for argument in argv]
    wrapped_arguments = [str(argument) for argument in wrapped_argv] if wrapped_argv is not None else None
    if not arguments or not execution_id or not acceptance_run_id:
        raise ValueError("execution identity and nonempty argv are required")
    if any(not isinstance(key, str) or not key or "=" in key or "\0" in key for key in environment):
        raise ValueError("execution environment keys must be nonempty strings without '=' or NUL")
    if any(not isinstance(value, str) or "\0" in value for value in environment.values()):
        raise ValueError("execution environment values must be strings without NUL")
    if any("\0" in argument for argument in arguments):
        raise ValueError("execution argv entries must contain no NUL")
    if wrapped_arguments is not None and (not wrapped_arguments or any("\0" in argument for argument in wrapped_arguments)):
        raise ValueError("wrapped workload argv must be nonempty and contain no NUL")
    if execution_backend not in {"host", "oci"}:
        raise ValueError("execution_backend must be host or oci")
    if execution_backend == "oci" and (not image_manifest_digest or not image_config_digest):
        raise ValueError("OCI execution requires manifest and config digests")
    if execution_backend == "host" and (image_manifest_digest is not None or image_config_digest is not None):
        raise ValueError("host execution cannot carry OCI identities")
    if execution_backend == "host" and any(name in environment for name in ("LD_PRELOAD", "LD_AUDIT")):
        raise ValueError("host execution cannot use LD_PRELOAD or LD_AUDIT")
    if wrapped_arguments is not None and execution_backend != "host":
        raise ValueError("wrapped workload sealing requires host execution")
    if container_environment is not None and any(not isinstance(value, str) for value in container_environment.values()):
        raise ValueError("container environment values must be strings")

    cwd = Path(cwd).resolve(strict=True)
    executable_path = resolve_executable(arguments[0], cwd, environment)
    resolved_container_command, container_argv = _container_command(container_command)
    evidence_root = Path(evidence_root).resolve(strict=False)
    evidence_root.mkdir(parents=True, exist_ok=True)
    file_identity = hashlib.sha256(execution_id.encode()).hexdigest()[:24]
    stdout_path = evidence_root / f"{file_identity}.stdout"
    stderr_path = evidence_root / f"{file_identity}.stderr"
    invocation_path = evidence_root / f"{file_identity}.invocation.json"
    terminal_path = evidence_root / f"{file_identity}.terminal.json"
    workload_exec_observation_path = evidence_root / f"{file_identity}.workload-exec.json" if wrapped_arguments is not None else None
    prepared = None
    prepared_workload = None
    tracer_image = None
    supervision = None
    policy = None
    report_read = None
    report_write = None
    images = []
    try:
        prepared = _prepare_execution_image(executable_path, arguments, cwd, environment, logical_executable_candidate(arguments[0], cwd, environment))
        images.extend(prepared.images)
        if wrapped_arguments is not None:
            wrapped_path = resolve_executable(wrapped_arguments[0], cwd, environment)
            prepared_workload = _prepare_execution_image(
                wrapped_path, wrapped_arguments, cwd, environment,
                logical_executable_candidate(wrapped_arguments[0], cwd, environment), sealed_argv0=True,
            )
            images.extend(prepared_workload.images)
            target_arguments = _sealed_workload_launch_argv(prepared.evidence, prepared_workload.evidence)
        else:
            target_arguments = prepared.actual_argv
        executable_digest = prepared.images[0].evidence["source"]["digest"]
        launch_arguments = target_arguments
        launch_executable = prepared.final_image.descriptor_path
        trace = None
        execution_supervisor = None
        scripted = bool(prepared.evidence["shebang_chain"])
        workload_scripted = prepared_workload is not None and bool(prepared_workload.evidence["shebang_chain"])
        proc_supervised = prepared.evidence["loader"]["origin_rewritten"]
        workload_proc_supervised = prepared_workload is not None and prepared_workload.evidence["loader"]["origin_rewritten"]
        supervised = activity_trace or scripted or proc_supervised or prepared_workload is not None
        if supervised:
            tracer = Path("/usr/bin/strace").resolve(strict=True)
            tracer_image = _seal_executable(tracer, "activity_tracer")
            if tracer_image.evidence["kind"] != "elf":
                raise ValueError("activity tracer must be a physical ELF")
            images.append(tracer_image)
            tracer_environment, tracer_loader = _origin_execution_environment(tracer_image.source_path, environment, _sealed_elf_inspection(tracer_image))
            target_library_path = prepared.evidence["actual_environment"].get("LD_LIBRARY_PATH")
            trace_path = evidence_root / f"{file_identity}.{'activity' if activity_trace else 'script'}.strace"
            trace_arguments = [
                str(tracer), "-f", "-q", "-s", "4096",
                "-e", f"trace={ACTIVITY_TRACE_SYSCALLS if activity_trace else 'open,openat,openat2,readlink,readlinkat,process'}",
            ]
            trace_arguments.extend(_exec_injection_arguments())
            if scripted or workload_scripted:
                trace_arguments.extend(_script_injection_arguments())
            if proc_supervised or workload_proc_supervised:
                trace_arguments.extend(_proc_readlink_injection_arguments())
            trace_arguments.extend([
                "-o", str(trace_path), "-E", f"LD_LIBRARY_PATH={target_library_path}" if target_library_path is not None else "LD_LIBRARY_PATH",
                f"--argv0={prepared.actual_argv[0]}", "--", prepared.final_image.descriptor_path, *target_arguments[1:],
            ])
            if activity_trace:
                snapshot_paths = [Path(image.source_path) for image in images]
                if "/" in arguments[0]:
                    invoked = Path(arguments[0])
                    snapshot_paths.append(invoked if invoked.is_absolute() else cwd / invoked)
                else:
                    snapshot_paths.extend(
                        Path(directory or ".") / arguments[0] if Path(directory or ".").is_absolute() else cwd / (directory or ".") / arguments[0]
                        for directory in environment.get("PATH", os.defpath).split(os.pathsep)
                    )
                snapshot_paths.extend(Path(argument) for argument in arguments[1:] if Path(argument).is_absolute() and os.path.lexists(argument))
                search_paths = list(dict.fromkeys([
                    *activity_search_paths(cwd, prepared.evidence["actual_environment"]),
                    *activity_search_paths(cwd, tracer_environment),
                    *script_activity_search_paths([
                        *prepared.evidence["images"],
                        *(prepared_workload.evidence["images"] if prepared_workload is not None else []),
                    ], cwd),
                    *ACTIVITY_DEVICE_SEARCH_PATHS,
                ]))
                symlinks, symlink_inodes, non_symlinks, sealed_directories = _activity_symlink_snapshot(
                    cwd, snapshot_paths, search_paths, script_activity_shallow_paths([
                        *prepared.evidence["images"],
                        *(prepared_workload.evidence["images"] if prepared_workload is not None else []),
                    ], cwd),
                )
                inherited_descriptors = {
                    "0": {"path": "/dev/null", "directory": False, "cloexec": False},
                    "1": {"path": str(stdout_path), "directory": False, "cloexec": False},
                    "2": {"path": str(stderr_path), "directory": False, "cloexec": False},
                }
                for image in images:
                    inherited_descriptors[str(image.fd)] = {
                        "path": image.source_path,
                        "directory": False,
                        "cloexec": False,
                        "sealed_digest": image.evidence["memfd"]["digest"],
                        "sealed_device": image.evidence["memfd"]["device"],
                        "sealed_inode": image.evidence["memfd"]["inode"],
                        "descriptor_path": image.descriptor_path,
                        "proc_link": image.evidence["memfd"]["proc_link"],
                    }
                trace = {
                    "schema": ACTIVITY_TRACE_SCHEMA,
                    "tool_path": str(tracer),
                    "tool_digest": tracer_image.evidence["source"]["digest"],
                    "tool_sealed_image": tracer_image.evidence,
                    "path": str(trace_path),
                    "argv": trace_arguments,
                    "logical_target_argv": arguments,
                    "target_environment": prepared.evidence["actual_environment"],
                    "tool_environment": dict(sorted(tracer_environment.items())),
                    "tool_loader": tracer_loader,
                    "target_executable": prepared.final_image.descriptor_path,
                    "target_argv": target_arguments,
                    "target_argv0_override": prepared.actual_argv[0],
                    "target_final_process_image": _image_reference(prepared.final_image),
                    "symlinks": symlinks,
                    "symlink_inodes": symlink_inodes,
                    "non_symlinks": non_symlinks,
                    "sealed_directories": sealed_directories,
                    "inherited_descriptors": inherited_descriptors,
                }
            if scripted or proc_supervised or prepared_workload is not None:
                execution_supervisor = {
                    "schema": EXECUTION_SUPERVISOR_SCHEMA,
                    "mechanism": "sealed-strace-delayed-open-readlink-proc-mem-rewrite-restore",
                    "tool_path": str(tracer),
                    "tool_digest": tracer_image.evidence["source"]["digest"],
                    "tool_sealed_image": tracer_image.evidence,
                    "tool_environment": dict(sorted(tracer_environment.items())),
                    "tool_loader": tracer_loader,
                    "path": str(trace_path),
                    "argv": trace_arguments,
                    "scripts": [
                        *([_image_reference(image) for image in prepared.images[:-1]] if scripted else []),
                        *([_image_reference(image) for image in prepared_workload.images[:-1]] if workload_scripted else []),
                    ],
                    "required_source_path": prepared.images[-2].source_path if scripted else None,
                    "required_exec_path": prepared.images[-2].exec_path if scripted else None,
                    "workload_required_source_path": prepared_workload.images[-2].source_path if workload_scripted else None,
                    "workload_required_exec_path": prepared_workload.images[-2].exec_path if workload_scripted else None,
                    "proc_image": _image_reference(prepared.final_image) if proc_supervised else None,
                    "workload_proc_image": _image_reference(prepared_workload.final_image) if workload_proc_supervised else None,
                    "handoff_required": scripted,
                    "handoff_mechanism": "stop-tree-append-attached-tracer-or-original-completion" if scripted else None,
                    "target_environment": prepared.evidence["actual_environment"],
                    "delay_enter_us": EXECUTION_SUPERVISOR_DELAY_US,
                    "delay_exit_us": EXECUTION_SUPERVISOR_DELAY_US,
                    "readlink_delay_enter_us": EXECUTION_SUPERVISOR_READLINK_DELAY_US,
                    "readlink_delay_exit_us": EXECUTION_SUPERVISOR_READLINK_DELAY_US,
                    "exec_delay_us": EXECUTION_SUPERVISOR_EXEC_DELAY_US,
                    "open_event_limit": None,
                    "timeout_ns": EXECUTION_SUPERVISOR_TIMEOUT_NS,
                }
            launch_arguments = trace_arguments
            launch_executable = tracer_image.descriptor_path

        policy = _prepare_seccomp_policy()
        launch_environment = dict(sorted((tracer_environment if supervised else prepared.evidence["actual_environment"]).items()))
        common = {
            "schema_version": EXECUTION_SCHEMA_VERSION,
            "execution_id": execution_id,
            "acceptance_run_id": acceptance_run_id,
            "parent_execution_id": parent_execution_id,
            "execution_backend": execution_backend,
            "image_manifest_digest": image_manifest_digest,
            "image_config_digest": image_config_digest,
            "source_commit": source_commit,
            "source_tree_digest": source_tree_digest,
            "runner_path": str(Path(__file__).resolve()),
            "runner_digest": file_digest(Path(__file__).resolve()),
            "argv": arguments,
            "command": shlex.join(arguments),
            "executable_path": str(executable_path),
            "executable_digest": executable_digest,
            "execution_image": prepared.evidence,
            "workload_execution_image": prepared_workload.evidence if prepared_workload is not None else None,
            "workload_exec_observation_path": str(workload_exec_observation_path) if workload_exec_observation_path is not None else None,
            "syscall_policy": policy.evidence,
            "launch_argv": launch_arguments,
            "launch_executable": launch_executable,
            "launch_image_descriptors": [image.fd for image in images],
            "launch_environment": launch_environment,
            "launch_environment_digest": canonical_digest(launch_environment),
            "cwd": str(cwd),
            "environment": dict(sorted(environment.items())),
            "environment_digest": canonical_digest(dict(sorted(environment.items()))),
            "container_command": resolved_container_command,
            "container_argv": container_argv,
            "container_environment": dict(sorted(container_environment.items())) if container_environment is not None else None,
            "container_working_dir": container_working_dir,
            "container_user": container_user,
            "runtime_identity": runtime_identity,
            "namespace_evidence": namespace_evidence,
            "mounts": mounts,
            "devices": devices,
            "stdout_path": str(stdout_path),
            "stderr_path": str(stderr_path),
            "activity_trace": trace,
            "execution_supervisor": execution_supervisor,
        }
        started_wall_ns = time.time_ns()
        started_monotonic_ns = time.monotonic_ns()
        invocation = {
            **common,
            "record_type": "invocation",
            "started_wall_ns": started_wall_ns,
            "started_monotonic_ns": started_monotonic_ns,
            "recorded_before_spawn": True,
            "stdout_digest": None,
            "stderr_digest": None,
        }

        with stdout_path.open("wb") as stdout_stream, stderr_path.open("wb") as stderr_stream:
            invocation_digest = _write_json(invocation_path, invocation)
            process = None
            process_namespaces = {}
            process_start_ticks = None
            process_started_monotonic_ns = None
            process_exit_monotonic_ns = None
            process_exit_wall_ns = None
            observer_error = None
            spawn_error = None
            identity_error = None
            process_image_observation = None
            activity_identity = None
            supervision = None
            supervision_observation = None
            target_process_observation = None
            script_trace_digest = None
            policy_observation = {
                "schema": "deepstream-rocm-seccomp-observation-v1",
                "policy_digest": policy.evidence["policy_digest"],
                "child_report": None,
                "proc_status": None,
                "verified": False,
            }
            try:
                report_read, report_write = os.pipe()

                def install_policy() -> None:
                    try:
                        policy.install(report_write)
                    finally:
                        os.close(report_write)

                try:
                    process = subprocess.Popen(
                        launch_arguments,
                        executable=launch_executable,
                        cwd=cwd,
                        env=launch_environment,
                        stdin=subprocess.DEVNULL,
                        stdout=stdout_stream,
                        stderr=stderr_stream,
                        pass_fds=(*[image.fd for image in images], report_write),
                        preexec_fn=install_policy,
                    )
                finally:
                    os.close(report_write)
                    report_write = None
                    policy.release()
                process_start_ticks = _proc_start_ticks(process.pid)
                process_started_monotonic_ns = _process_started_monotonic_ns(process_start_ticks)
                if supervised:
                    handoff_config = None
                    if scripted:
                        handoff_config = {
                            "tracer_image": tracer_image,
                            "images": images,
                            "environment": launch_environment,
                            "cwd": cwd,
                            "stdout": stdout_stream,
                            "stderr": stderr_stream,
                            "activity_trace": activity_trace,
                        }
                    supervision = _ExecutionSupervision(
                        process,
                        [
                            *(prepared.images[:-1] if scripted else []),
                            *(prepared_workload.images[:-1] if workload_scripted else []),
                        ],
                        execution_supervisor["required_source_path"] if execution_supervisor is not None else None,
                        execution_supervisor["required_exec_path"] if execution_supervisor is not None else None,
                        prepared.final_image if proc_supervised else None, str(trace_path), handoff_config,
                        prepared_workload, workload_exec_observation_path, profiler=prepared,
                    )
                    supervision.start()
                try:
                    policy_observation["child_report"] = _read_policy_report(
                        report_read, policy.evidence["policy_digest"], process.pid,
                    )
                    os.close(report_read)
                    report_read = None
                    policy_observation["proc_status"] = _proc_policy_status(process.pid)
                    if policy_observation["proc_status"]["matches_policy"] is False:
                        raise ValueError("process seccomp status does not confirm the installed policy")
                    policy_observation["verified"] = True
                    expected_root = tracer_image if tracer_image is not None else prepared.final_image
                    process_image_observation = _observe_process_image(process.pid, expected_root)
                    if process_image_observation["matches_expected"] is False:
                        process_image_observation["initial_image_confirmed"] = False
                        if tracer_image is not None:
                            raise ValueError("actual /proc/PID/exe does not match the sealed activity tracer")
                    elif process_image_observation["matches_expected"] is True:
                        process_image_observation["initial_image_confirmed"] = True
                    else:
                        process_image_observation["initial_image_confirmed"] = None
                except Exception as error:
                    identity_error = f"{type(error).__name__}: {error}"
                    if supervision is not None:
                        supervision.abort()
                    else:
                        _terminate_observed_process(process)
                if identity_error is None and on_spawn is not None:
                    try:
                        on_spawn(process)
                    except Exception as error:
                        observer_error = f"{type(error).__name__}: {error}"
                        if supervision is not None:
                            supervision.abort()
                        else:
                            _terminate_observed_process(process)
                process_namespaces = _namespace_identities(process.pid)
                while True:
                    returncode = process.wait()
                    if supervision is not None and supervision.handoff_config is not None and returncode == -9:
                        if not supervision.handoff_event.wait(5.0):
                            raise TimeoutError("tracer handoff did not complete")
                    if supervision is not None and supervision.process is not process:
                        process = supervision.process
                        process_start_ticks = supervision.handoff_process_start_ticks
                        process_started_monotonic_ns = supervision.handoff_process_started_monotonic_ns
                        policy_observation = supervision.handoff_policy_observation
                        process_image_observation = supervision.handoff_process_image_observation
                        process_namespaces = _namespace_identities(process.pid)
                        continue
                    break
                process_exit_monotonic_ns = time.monotonic_ns()
                process_exit_wall_ns = time.time_ns()
                if supervision is not None:
                    supervision_observation = supervision.finish()
                    target_process_observation = supervision_observation.pop("target_process_observation", None)
                    if prepared_workload is not None:
                        if supervision_observation["root_profiler_exit_code"] is not None:
                            returncode = supervision_observation["root_profiler_exit_code"]
                    elif supervision_observation["workload_exit_code"] is not None:
                        returncode = supervision_observation["workload_exit_code"]
                    if not supervision_observation["completed"]:
                        identity_error = identity_error or f"script supervision failed: {supervision_observation['error']}"
                    if execution_supervisor is None:
                        supervision_observation = None
                if (observer_error is not None or identity_error is not None) and returncode == 0:
                    returncode = 1
                if on_complete is not None:
                    try:
                        on_complete(process)
                    except Exception as error:
                        observer_error = f"{type(error).__name__}: {error}"
                        if returncode == 0:
                            returncode = 1
                if trace is not None and identity_error is None:
                    try:
                        activity_identity = _activity_initial_image(
                            Path(trace["path"]), prepared.final_image.descriptor_path, prepared.final_image.source_path,
                        )
                    except Exception as error:
                        identity_error = f"{type(error).__name__}: {error}"
                        if returncode == 0:
                            returncode = 1
            except Exception as error:
                if supervision is not None:
                    supervision.abort()
                elif process is not None and process.poll() is None:
                    _terminate_observed_process(process)
                spawn_error = f"{type(error).__name__}: {error}"
                returncode = None
            ended_monotonic_ns = time.monotonic_ns()
            ended_wall_ns = time.time_ns()
            activity_trace_digest = None
            if trace is not None:
                try:
                    activity_trace_digest = file_digest(Path(trace["path"]))
                except (OSError, ValueError) as error:
                    if identity_error is None:
                        identity_error = f"{type(error).__name__}: {error}"
                    if returncode == 0:
                        returncode = 1
            if execution_supervisor is not None:
                try:
                    script_trace_digest = file_digest(Path(execution_supervisor["path"]))
                except (OSError, ValueError) as error:
                    if identity_error is None:
                        identity_error = f"{type(error).__name__}: {error}"
                    if returncode == 0:
                        returncode = 1
            workload_exec_observation = supervision.workload_exec_observation if supervision is not None else None
            workload_exec_observation_digest = None
            if workload_exec_observation_path is not None and workload_exec_observation_path.exists():
                workload_exec_observation_digest = file_digest(workload_exec_observation_path)
            terminal = {
                **common,
                "record_type": "terminal",
                "started_wall_ns": started_wall_ns,
                "started_monotonic_ns": started_monotonic_ns,
                "ended_wall_ns": ended_wall_ns,
                "ended_monotonic_ns": ended_monotonic_ns,
                "wall_duration_ns": ended_wall_ns - started_wall_ns,
                "monotonic_duration_ns": ended_monotonic_ns - started_monotonic_ns,
                "spawned": process is not None,
                "process_id": process.pid if process is not None else None,
                "process_start_ticks": process_start_ticks,
                "process_started_monotonic_ns": process_started_monotonic_ns,
                "process_namespaces": process_namespaces,
                "process_exit_monotonic_ns": process_exit_monotonic_ns,
                "process_exit_wall_ns": process_exit_wall_ns,
                "runner_namespaces": _namespace_identities("self"),
                "spawn_error": spawn_error,
                "observer_error": observer_error,
                "execution_identity_error": identity_error,
                "process_image_observation": process_image_observation,
                "activity_execution_identity": activity_identity,
                "target_process_observation": target_process_observation,
                "execution_supervision_observation": supervision_observation,
                "execution_supervisor_trace_digest": script_trace_digest,
                "workload_exec_observation": workload_exec_observation,
                "workload_exec_observation_digest": workload_exec_observation_digest,
                "syscall_policy_observation": policy_observation,
                "exit_code": returncode,
                "signal": -returncode if returncode is not None and returncode < 0 else None,
                "stdout_digest": file_digest(stdout_path),
                "stderr_digest": file_digest(stderr_path),
                "activity_trace_digest": activity_trace_digest,
            }
            terminal_digest = _write_json(terminal_path, terminal)
            if spawn_error is not None:
                raise RuntimeError(f"execution {execution_id} could not spawn; terminal evidence is {terminal_path}: {spawn_error}")
            if identity_error is not None:
                raise RuntimeError(f"execution {execution_id} identity could not be established; terminal evidence is {terminal_path}: {identity_error}")

        return {
            "execution_id": execution_id,
            "acceptance_run_id": acceptance_run_id,
            "parent_execution_id": parent_execution_id,
            "invocation_path": str(invocation_path),
            "invocation_digest": invocation_digest,
            "terminal_path": str(terminal_path),
            "terminal_digest": terminal_digest,
            "exit_code": returncode,
        }
    finally:
        for descriptor in (report_read, report_write):
            if descriptor is not None:
                try:
                    os.close(descriptor)
                except OSError:
                    pass
        if policy is not None:
            policy.release()
        if supervision is not None and supervision.thread.is_alive():
            supervision.abort()
        for image in images:
            try:
                os.close(image.fd)
            except OSError:
                pass


def _trace_string(value: str) -> str:
    try:
        decoded = ast.literal_eval(f'"{value}"')
    except (SyntaxError, ValueError) as error:
        raise ValueError("invalid escaped path in activity trace") from error
    if not isinstance(decoded, str) or "\0" in decoded:
        raise ValueError("invalid path in activity trace")
    return decoded


def _trace_arguments(arguments: str) -> list[str]:
    fields = []
    current = []
    quote = None
    escaped = False
    depth = 0
    for character in arguments:
        if escaped:
            current.append(character)
            escaped = False
            continue
        if character == "\\":
            current.append(character)
            escaped = True
            continue
        if quote is not None:
            current.append(character)
            if character == quote:
                quote = None
            continue
        if character in {"'", '"'}:
            quote = character
            current.append(character)
        elif character in "{[(":
            depth += 1
            current.append(character)
        elif character in "}])":
            depth -= 1
            current.append(character)
        elif character == "," and depth == 0:
            fields.append("".join(current).strip())
            current = []
        else:
            current.append(character)
    fields.append("".join(current).strip())
    return fields


def _trace_open_path(line: str) -> str | None:
    match = re.match(r"^(\d+)\s+(open|openat|openat2)\((.*)$", line)
    if match is None:
        return None
    arguments = match.group(3)
    if arguments.endswith(" <unfinished ...>"):
        arguments = arguments.removesuffix(" <unfinished ...>")
    elif ") = " in arguments:
        arguments = arguments.rsplit(") = ", 1)[0]
    else:
        return None
    fields = _trace_arguments(arguments)
    path_index = 0 if match.group(2) == "open" else 1
    if len(fields) <= path_index:
        raise ValueError("missing pathname in traced open entry")
    pathname = re.fullmatch(r'"((?:\\.|[^"\\])*)"', fields[path_index])
    if pathname is None:
        raise ValueError("invalid pathname in traced open entry")
    return _trace_string(pathname.group(1))


def activity_search_paths(cwd: Path, environment: dict[str, str]) -> list[Path]:
    def rooted(value: str) -> Path:
        candidate = Path(value)
        return candidate if candidate.is_absolute() else cwd / candidate

    paths = [rooted(environment[name]) for name in ("ROCM_PATH", "CUDA_PATH", "DEPS_ROOT") if environment.get(name)]
    for name in ("PATH", "LD_LIBRARY_PATH", "LIBRARY_PATH", "CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH", "PKG_CONFIG_PATH"):
        paths.extend(rooted(value) for value in environment.get(name, "").split(os.pathsep) if value)
    return paths


def _script_exec_parent(image: dict[str, Any], cwd: Path | None) -> Path:
    parent = Path(image["source"]["exec_path"]).parent
    return parent if parent.is_absolute() or cwd is None else cwd / parent


def script_activity_search_paths(images: Iterable[dict[str, Any]], cwd: Path | None = None) -> list[Path]:
    paths = []
    for image in images:
        if image.get("kind") != "shebang":
            continue
        parent = _script_exec_parent(image, cwd)
        paths.extend([parent, parent / "../lib", parent / "../lib64", parent / "../llvm", parent / "../share", parent / "../libexec", parent / "../include", parent / "../etc"])
    return paths


def script_activity_shallow_paths(images: Iterable[dict[str, Any]], cwd: Path | None = None) -> list[Path]:
    return list(dict.fromkeys(_script_exec_parent(image, cwd).parent for image in images if image.get("kind") == "shebang"))


def activity_behavior_metadata_inputs(closure: dict[str, list[str]], evidence_paths: Iterable[Path] = (), search_paths: Iterable[Path] = ()) -> set[str]:
    excluded_paths = {
        *closure["inputs"], *closure["outputs"], *closure["mutations"], *closure["executions"],
        *(str(path) for path in evidence_paths),
        *(str(path) for path in search_paths),
        *closure["implicit_directories"],
    }
    implicit_paths = {
        *excluded_paths,
        *(value for value in closure["metadata_inputs"] if value not in closure["directory_metadata_inputs"]),
    }

    def implicit(directory: str) -> bool:
        path = Path(directory)
        return any(path == target or path in target.parents for target in (Path(value) for value in implicit_paths))

    return {
        value for value in closure["metadata_inputs"]
        if value not in excluded_paths and (value not in closure["directory_metadata_inputs"] or not implicit(value))
    }


def read_activity_trace(
    path: Path,
    cwd: Path,
    preexisting_paths: set[str] | None = None,
    initial_symlinks: dict[str, str] | None = None,
    initial_symlink_inodes: dict[str, Any] | None = None,
    initial_non_symlinks: Iterable[str] | None = None,
    initial_descriptors: dict[str, dict[str, Any]] | None = None,
    initial_sealed_directories: Iterable[str] | None = None,
) -> dict[str, list[str]]:
    trace_lines = Path(path).read_text().splitlines()
    proc_exec_state = {}
    proc_exec_links = {}
    resolved_descriptor_entry = None
    pending_exec_links = {}
    initial_cwd = Path(cwd).resolve(strict=True)
    working_directories: dict[str, dict[str, Path | None]] = {}
    descriptor_tables: dict[str, dict[int, dict[str, Any]]] = {}
    inherited_descriptors = {int(fd): dict(entry) for fd, entry in (initial_descriptors or {}).items()}
    pending: dict[tuple[str, str], str] = {}
    pending_close_generations = {}
    descriptor_generations = {}
    descriptor_table_identities = {}
    closed_descriptor_generations = set()
    closed_pending_generations = set()
    satisfied_closes = set()
    closed_pending_opens = {}
    reads: dict[str, int] = {}
    metadata_inputs: dict[str, int] = {}
    directory_metadata_inputs: set[str] = set()
    implicit_directories: set[str] = set()
    writes: dict[str, int] = {}
    mutations: dict[str, int] = {}
    owned_temporary: set[str] = set()
    first_write: set[str] = set()
    directories: set[str] = set()
    executions: dict[str, int] = {}
    sealed_symlinks = initial_symlinks is not None or initial_symlink_inodes is not None or initial_non_symlinks is not None or initial_sealed_directories is not None
    non_symlinks = set(initial_non_symlinks or ())
    sealed_directories = set(initial_sealed_directories or ())
    path_state: dict[str, str | None] = {filename: None for filename in non_symlinks}
    path_state.update(initial_symlinks or {})
    path_identities: dict[str, Any] = {}
    for filename, value in (initial_symlink_inodes or {}).items():
        if isinstance(value, dict):
            value = (value["device"], value["inode"])
        device, inode = value
        path_identities[filename] = (int(device), int(inode))
    if any(not Path(filename).is_absolute() for filename in [*path_state, *path_identities, *non_symlinks, *sealed_directories]):
        raise ValueError("initial activity symlink paths must be absolute")
    untracked = object()
    ordinal = 0
    pending_inheritance = {}
    proc_exec_inheritance = {}
    proc_exec_link_inheritance = {}
    pending_child_candidates = {}
    exited_pids = set()
    exec_unshared = set()
    cwd_unshared = set()
    unshared_tables = {}
    unshared_previous = {}

    def reset_reused_pid(pid: str) -> None:
        exited_pids.discard(pid)
        working_directories.pop(pid, None)
        descriptor_tables.pop(pid, None)
        proc_exec_state.pop(pid, None)
        proc_exec_links.pop(pid, None)
        pending_exec_links.pop(pid, None)
        cwd_unshared.discard(pid)
        exec_unshared.discard(pid)
        unshared_tables.pop(pid, None)
        unshared_previous.pop(pid, None)
        pending_inheritance.pop(pid, None)
        for key in list(pending):
            if key[0] == pid:
                pending.pop(key)
        for key in list(pending_close_generations):
            if key[0] == pid:
                pending_close_generations.pop(key)
        for key in list(satisfied_closes):
            if key[0] == pid:
                satisfied_closes.discard(key)
        closed_pending_opens.pop(pid, None)

    def note_pid(pid: str) -> None:
        if pid in exited_pids:
            if not pending_inheritance:
                raise ValueError(f"PID {pid} was reused without process creation evidence")
            reset_reused_pid(pid)
        if not working_directories:
            working_directories[pid] = {"cwd": initial_cwd}
            descriptor_tables[pid] = {fd: dict(entry) for fd, entry in inherited_descriptors.items()}
        if pid not in working_directories and pending_inheritance:
            if len(pending_inheritance) > 1:
                raise ValueError("ambiguous process inheritance in activity trace")
            parent_pid = next(reversed(pending_inheritance))
            if pending_child_candidates.setdefault(parent_pid, pid) != pid:
                raise ValueError("ambiguous process inheritance in activity trace")
            parent_context, parent_descriptors, arguments = pending_inheritance[parent_pid]
            working_directories[pid] = parent_context if "CLONE_FS" in arguments else {"cwd": parent_context["cwd"]}
            descriptor_tables[pid] = parent_descriptors if "CLONE_FILES" in arguments else dict(parent_descriptors)
            if pid not in proc_exec_state and proc_exec_inheritance.get(parent_pid) is not None:
                proc_exec_state[pid] = proc_exec_inheritance[parent_pid]
                if parent_pid in proc_exec_link_inheritance:
                    proc_exec_links[pid] = proc_exec_link_inheritance[parent_pid]
        descriptor_tables.setdefault(pid, {})

    def current_symlink_target(path: Path | str) -> str | None:
        try:
            return os.readlink(path)
        except OSError:
            return None

    def current_symlink_identity(path: Path | str) -> tuple[int, int] | None:
        try:
            metadata = os.lstat(path)
        except OSError:
            return None
        if not stat.S_ISLNK(metadata.st_mode):
            return None
        return metadata.st_dev, metadata.st_ino

    def symlink_target(path: Path, final_path: Path | None = None) -> str | None:
        target = path_state.get(str(path), untracked)
        if target is not untracked:
            return target
        if sealed_symlinks:
            for candidate in (path, final_path):
                if candidate is not None and any(str(parent) in sealed_directories for parent in (candidate, *candidate.parents)):
                    return None
            for candidate in (path, final_path):
                if candidate is None or str(candidate) in path_state:
                    continue
                try:
                    metadata = candidate.lstat()
                except FileNotFoundError:
                    continue
                if stat.S_ISLNK(metadata.st_mode):
                    raise ValueError(f"unsealed symlink state in activity trace: {candidate}")
            return None
        return current_symlink_target(final_path if final_path is not None else path)

    def resolve_filesystem_path(candidate: Path, preserve_final: bool, active: set[str] | None = None, root: Path | None = None, in_root: bool = False, no_symlinks: bool = False, no_magiclinks: bool = False) -> str:
        current = Path("/") if candidate.is_absolute() else Path(candidate.anchor)
        parts = candidate.parts[1:]
        active = set() if active is None else active

        def confined(filename: str) -> str:
            if root is not None and not Path(filename).is_relative_to(root):
                raise ValueError(f"path escapes openat2 directory root: {filename}")
            return filename

        for index, part in enumerate(parts):
            if part == "..":
                if root is not None:
                    if current == root:
                        continue
                    parent = current.parent
                    if not parent.is_relative_to(root):
                        raise ValueError(f"path escapes openat2 directory root: {current}")
                    current = parent
                else:
                    current = current.parent
                continue
            if preserve_final and index == len(parts) - 1:
                return confined(str(current / part))
            path = current / part
            target = symlink_target(path)
            if target is not None and no_symlinks:
                raise ValueError(f"symlink traversal is disabled by openat2: {path}")
            if target is not None and no_magiclinks and str(path).startswith("/proc/"):
                raise ValueError(f"magic-link traversal is disabled by openat2: {path}")
            if target is None:
                current = path
                continue
            if str(path) in active:
                raise ValueError(f"cyclic symlink state in activity trace: {path}")
            replacement = Path(target)
            if replacement.is_absolute() and in_root:
                replacement = root.joinpath(*replacement.parts[1:])
            elif not replacement.is_absolute():
                replacement = path.parent / replacement
            active.add(str(path))
            try:
                current = Path(resolve_filesystem_path(replacement, False, active, root, in_root, no_symlinks, no_magiclinks))
            finally:
                active.remove(str(path))
        return confined(str(current))

    def traced_descriptor_path(pid: str, dirfd: str) -> str:
        descriptor_match = re.fullmatch(r"(\d+)(?:<([^>]+)>)?", dirfd)
        if descriptor_match is None:
            raise ValueError(f"unresolved empty-path descriptor for PID {pid}: {dirfd}")
        entry = descriptor_tables[pid].get(int(descriptor_match.group(1)))
        if entry is not None and entry["path"] is not None:
            return entry["path"]
        if descriptor_match.group(2):
            return descriptor_match.group(2)
        raise ValueError(f"unresolved empty-path descriptor for PID {pid}: {dirfd}")

    def resolve(pid: str, value: str, dirfd: str = "AT_FDCWD", preserve_final: bool = False, in_root: bool = False, beneath: bool = False, no_symlinks: bool = False, no_magiclinks: bool = False, no_xdev: bool = False) -> str:
        nonlocal resolved_descriptor_entry
        resolved_descriptor_entry = None
        if in_root and beneath:
            raise ValueError("RESOLVE_IN_ROOT and RESOLVE_BENEATH are mutually exclusive")
        if no_xdev:
            raise ValueError("RESOLVE_NO_XDEV requires mount identity evidence")
        proc_descriptor_match = re.fullmatch(r"/proc/+(?:self|(\d+))/+fd/+(\d+)", value)
        if proc_descriptor_match:
            proc_pid = proc_descriptor_match.group(1) or pid
            descriptor_number = int(proc_descriptor_match.group(2))
            entry = descriptor_tables.get(proc_pid, {}).get(descriptor_number)
            if entry is None or entry["path"] is None:
                raise ValueError(f"unresolved proc descriptor target in activity trace: {value}")
            if syscall in {"readlink", "readlinkat"}:
                if len(strings) < 2 or not strings[1]:
                    raise ValueError(f"unresolved proc descriptor readlink target in activity trace: {value}")
                returned_target = _trace_string(strings[1])
                if entry.get("proc_link") is not None and returned_target != entry["proc_link"]:
                    raise ValueError(f"proc descriptor target changed unexpectedly in activity trace: {value}")
            elif no_magiclinks:
                raise ValueError("magic-link traversal is disabled by openat2")
            if syscall in {"execve", "execveat"}:
                pending_exec_links[pid] = entry.get("proc_link") or entry["path"]
            resolved_descriptor_entry = entry
            value = entry["path"]
        proc_match = re.fullmatch(r"/proc/+(?:self|(\d+))/+exe", value)
        if proc_match and (not preserve_final or syscall in {"readlink", "readlinkat"}):
            if no_magiclinks:
                raise ValueError("magic-link traversal is disabled by openat2")
            proc_pid = proc_match.group(1) or pid
            if proc_pid in proc_exec_state:
                value = proc_exec_state[proc_pid]
                expected_link = proc_exec_links.get(proc_pid, value)
            elif syscall in {"readlink", "readlinkat"} and len(strings) > 1 and strings[1]:
                value = _trace_string(strings[1])
                proc_exec_state[proc_pid] = value
                expected_link = value
                proc_exec_links[proc_pid] = value
            else:
                raise ValueError(f"unresolved proc executable target in activity trace: {value}")
            if syscall in {"readlink", "readlinkat"}:
                if len(strings) < 2 or not strings[1]:
                    raise ValueError(f"unresolved executable readlink target in activity trace: {value}")
                returned_target = _trace_string(strings[1])
                if returned_target != expected_link:
                    raise ValueError(f"proc executable target changed unexpectedly in activity trace: {expected_link} != {returned_target}")
        candidate = Path(value)
        follow_required = value.endswith(("/.", "/"))
        root = None
        if in_root or beneath:
            if dirfd == "AT_FDCWD":
                if pid not in working_directories or working_directories[pid]["cwd"] is None:
                    raise ValueError(f"cannot establish cwd ancestry for PID {pid}: {value}")
                root = working_directories[pid]["cwd"]
            else:
                descriptor_path = None
                descriptor = None
                descriptor_match = re.fullmatch(r"(\d+)(?:<([^>]+)>)?", dirfd)
                if descriptor_match and descriptor_match.group(2):
                    descriptor = descriptor_tables[pid].get(int(descriptor_match.group(1)))
                    descriptor_path = None if descriptor is not None and descriptor["path"] is None else descriptor_match.group(2)
                elif descriptor_match:
                    descriptor = descriptor_tables[pid].get(int(descriptor_match.group(1)))
                    descriptor_path = descriptor["path"] if descriptor is not None else None
                if descriptor_path is None:
                    raise ValueError(f"unresolved dirfd path in activity trace: {dirfd} {value}")
                root = Path(descriptor_path)
                directory_descriptor = descriptor is not None and descriptor.get("directory", False)
                if not directory_descriptor and str(root) not in directories and not root.is_dir():
                    raise ValueError(f"openat2 root is not a directory: {root}")
            if in_root:
                candidate = root.joinpath(*candidate.parts[1:]) if candidate.is_absolute() else root / candidate
            elif not candidate.is_absolute():
                candidate = root / candidate
        elif not candidate.is_absolute():
            if dirfd != "AT_FDCWD":
                descriptor_path = None
                descriptor = None
                descriptor_match = re.fullmatch(r"(\d+)(?:<([^>]+)>)?", dirfd)
                if descriptor_match and descriptor_match.group(2):
                    descriptor = descriptor_tables[pid].get(int(descriptor_match.group(1)))
                    descriptor_path = None if descriptor is not None and descriptor["path"] is None else descriptor_match.group(2)
                elif descriptor_match:
                    descriptor = descriptor_tables[pid].get(int(descriptor_match.group(1)))
                    descriptor_path = descriptor["path"] if descriptor is not None else None
                if descriptor_path is None:
                    raise ValueError(f"unresolved dirfd path in activity trace: {dirfd} {value}")
                base = Path(descriptor_path)
                directory_descriptor = descriptor is not None and descriptor.get("directory", False)
                if not directory_descriptor and str(base) not in directories and not base.is_dir():
                    base = base.parent
                candidate = base / candidate
            else:
                if pid not in working_directories or working_directories[pid]["cwd"] is None:
                    raise ValueError(f"cannot establish cwd ancestry for PID {pid}: {value}")
                candidate = working_directories[pid]["cwd"] / candidate
        return resolve_filesystem_path(candidate, preserve_final and not follow_required, root=root, in_root=in_root, no_symlinks=no_symlinks, no_magiclinks=no_magiclinks)

    def mutate(pid: str, value: str, dirfd: str = "AT_FDCWD", follow_final: bool = False) -> str:
        nonlocal ordinal
        filename = resolve(pid, value, dirfd, preserve_final=not follow_final)
        if filename not in mutations:
            mutations[filename] = ordinal
            ordinal += 1
        return filename

    def mutate_descriptor(pid: str, descriptor: str) -> None:
        if not descriptor.isdigit():
            raise ValueError(f"unresolved descriptor mutation for PID {pid}: {descriptor}")
        entry = descriptor_tables[pid].get(int(descriptor))
        if entry is None or entry["path"] is None:
            raise ValueError(f"unresolved descriptor mutation for PID {pid}: {descriptor}")
        implicit_directories.discard(entry["path"])
        mutate(pid, entry["path"])

    def update_location_state(source: str, destination: str, exchange: bool = False) -> None:
        if source == destination:
            return

        def contained(root: str, value: str) -> bool:
            return value == root or value.startswith(root + "/")

        def subtree(mapping: dict[str, Any], root: str) -> dict[str, Any]:
            return {key: value for key, value in mapping.items() if contained(root, key)}

        source_entries = subtree(path_state, source)
        destination_entries = subtree(path_state, destination)
        source_identity_entries = subtree(path_identities, source)
        destination_identity_entries = subtree(path_identities, destination)
        source_target = symlink_target(Path(source), Path(destination))
        source_identity = path_identities.get(source, untracked)
        destination_identity = path_identities.get(destination, untracked)
        if not sealed_symlinks:
            if source_identity is untracked:
                source_identity = current_symlink_identity(source)
                if source_identity is None:
                    source_identity = current_symlink_identity(destination)
            if destination_identity is untracked:
                if exchange:
                    destination_identity = current_symlink_identity(source)
                elif current_symlink_identity(source) is not None:
                    destination_identity = current_symlink_identity(destination)
        if source_identity is not untracked and source_identity is not None and source_identity == destination_identity:
            return
        destination_target = path_state.get(destination, untracked)
        if sealed_symlinks and source_target is not None and destination_target not in {untracked, None} and (
            source_identity is untracked or source_identity is None or destination_identity is untracked or destination_identity is None
        ):
            raise ValueError(f"cannot establish symlink inode identities for rename: {source} {destination}")
        if source_identity is untracked:
            source_identity = None
        if destination_identity is untracked:
            destination_identity = None
        if exchange:
            destination_target = symlink_target(Path(destination), Path(source))
        for mapping in (path_state, path_identities):
            for key in list(mapping):
                if contained(source, key) or contained(destination, key):
                    mapping.pop(key)

        def restore(mapping: dict[str, Any], root: str, previous: str, entries: dict[str, Any], target: Any) -> None:
            for key, value in entries.items():
                if key != previous:
                    mapping[root + key[len(previous):]] = value
            mapping[root] = target

        restore(path_state, destination, source, source_entries, source_target)
        restore(path_identities, destination, source, source_identity_entries, source_identity)
        if exchange:
            restore(path_state, source, destination, destination_entries, destination_target)
            restore(path_identities, source, destination, destination_identity_entries, destination_identity)
        else:
            path_state[source] = None
            path_identities[source] = None

        def rebase(value: str) -> str | None:
            if contained(source, value):
                return destination + value[len(source):]
            if contained(destination, value):
                return source + value[len(destination):] if exchange else None
            return value

        contexts = [*working_directories.values(), *(value[0] for value in pending_inheritance.values())]
        for context in {id(context): context for context in contexts}.values():
            if context["cwd"] is not None:
                context["cwd"] = Path(rebased) if (rebased := rebase(str(context["cwd"]))) is not None else None
        tables = [*descriptor_tables.values(), *(value[1] for value in pending_inheritance.values())]
        rebased_entries = set()
        for table in {id(table): table for table in tables}.values():
            for entry in table.values():
                if id(entry) in rebased_entries:
                    continue
                rebased_entries.add(id(entry))
                if entry["path"] is not None:
                    entry["path"] = rebase(entry["path"])
        for values in (directories, owned_temporary, sealed_directories):
            previous = list(values)
            values.clear()
            values.update(rebased for value in previous if (rebased := rebase(value)) is not None)

    def returned_descriptor(result: str) -> int:
        match = re.match(r"(\d+)", result)
        if match is None:
            raise ValueError(f"invalid descriptor result in activity trace: {result}")
        return int(match.group(1))

    process_syscalls = {"fork", "vfork", "clone", "clone3"}
    fatal_signals = {"SIGABRT", "SIGBUS", "SIGFPE", "SIGILL", "SIGKILL", "SIGQUIT", "SIGSEGV", "SIGSYS"}
    pending_syscalls = {
        "execve", "execveat", "open", "openat", "openat2", "creat", "chdir", "fchdir",
        "close", "close_range", "dup", "dup2", "dup3", "fcntl", "pipe", "pipe2", "rename", "renameat", "renameat2",
        "link", "linkat", "symlink", "symlinkat", "unlink", "unlinkat", "rmdir",
        "mkdir", "mkdirat", "mknod", "mknodat", "fchmod", "fchown", "ftruncate",
        "futimens", "futimes", "fsetxattr", "fremovexattr", "chmod", "chown", "lchown", "truncate", "fchmodat", "fchownat",
        "utimensat", "futimesat", "utimes", "utime", "setxattr", "lsetxattr", "removexattr", "lremovexattr",
        "access", "faccessat", "faccessat2", "readlink", "readlinkat", "getcwd",
        "stat", "lstat", "fstat", "statfs", "statfs64", "getdents", "getdents64", "newfstatat", "fstatat64", "statx", "fchmodat2", "unshare", *process_syscalls,
    }
    path_mutations = {"chdir", "fchdir", "unshare", "rename", "renameat", "renameat2", "link", "linkat", "symlink", "symlinkat", "unlink", "unlinkat", "rmdir", "mkdir", "mkdirat", "mknod", "mknodat", "utime", "fchmodat2", "futimesat"}
    path_resolution = {"open", "openat", "openat2", "creat", "execve", "execveat", "access", "faccessat", "faccessat2", "readlink", "readlinkat", "futimesat", "stat", "lstat", "fstat", "statfs", "statfs64", "newfstatat", "fstatat64", "statx", "chdir", "fchdir", "truncate", "chmod", "chown", "lchown", "fchmodat", "fchmodat2", "fchownat", "utimensat", "utimes", "utime", "setxattr", "lsetxattr", "removexattr", "lremovexattr"}
    descriptor_mutations = {"open", "openat", "openat2", "creat", "close", "close_range", "dup", "dup2", "dup3", "fcntl", "pipe", "pipe2", "fchmod", "fchown", "ftruncate", "futimens", "futimes", "fsetxattr", "fremovexattr", "utimensat", "execve", "execveat", "unshare", "getdents", "getdents64"}
    descriptor_opens = {"open", "openat", "openat2", "creat"}

    def copies_descriptors(syscall: str, arguments: str) -> bool:
        return syscall in {"fork", "vfork"} or syscall in {"clone", "clone3"} and "CLONE_FILES" not in arguments

    def copies_cwd(syscall: str, arguments: str) -> bool:
        return syscall in {"fork", "vfork"} or syscall in {"clone", "clone3"} and "CLONE_FS" not in arguments

    def related_descriptor_state(pid: str, key: tuple[str, str]) -> bool:
        parent, _ = key
        if pid == parent or pid not in descriptor_tables:
            return True
        table = descriptor_tables[pid]
        return table is descriptor_tables.get(parent) or table is unshared_tables.get(parent)

    def table_identity(table) -> int:
        key = id(table)
        if key not in descriptor_table_identities:
            descriptor_table_identities[key] = (len(descriptor_table_identities) + 1, table)
        return descriptor_table_identities[key][0]

    def descriptor_generation(table, number: int) -> int:
        return descriptor_generations.get(table_identity(table), {}).get(number, 0)

    def advance_descriptor_generation(table, number: int) -> None:
        generations = descriptor_generations.setdefault(table_identity(table), {})
        generations[number] = generations.get(number, 0) + 1

    for line in trace_lines:
        pid_prefix = re.match(r"^\[pid\s+(\d+)\]\s+(.+)$", line)
        if pid_prefix is not None:
            line = f"{pid_prefix.group(1)} {pid_prefix.group(2)}"
        delivered_signal = re.match(r"^(\d+)\s+---\s+(SIG[A-Z0-9]+)\b.*---$", line)
        if delivered_signal is not None:
            if delivered_signal.group(2) in fatal_signals:
                exited_pids.add(delivered_signal.group(1))
            continue
        killed = re.match(r"^(\d+)\s+\+\+\+\s+killed by SIG[A-Z0-9]+(?:\s+\([^)]*\))?\s+\+\+\+$", line)
        if killed is not None:
            exited_pids.add(killed.group(1))
            continue
        process = re.match(r"^(\d+)", line)
        operation = re.match(r"^\d+\s+(?:<\.\.\.\s+)?([A-Za-z0-9_]+)", line)
        resumed_key = re.match(r"^(\d+)\s+<\.\.\.\s+([A-Za-z0-9_]+)\s+resumed>", line)
        blocked_descriptors = {key for key in pending if key[1] in descriptor_mutations}
        if resumed_key is not None:
            blocked_descriptors.discard((resumed_key.group(1), resumed_key.group(2)))
        if process is not None and operation is not None and blocked_descriptors:
            pid = process.group(1)
            related = {key for key in blocked_descriptors if related_descriptor_state(pid, key)}
            ordered_open_close = related and operation.group(1) in {*descriptor_opens, "close"} and all(
                key[1] in {*descriptor_opens, "close"} for key in related
            )
            if related and not ordered_open_close and (
                operation.group(1) in descriptor_mutations
                or copies_descriptors(operation.group(1), line) and any(key[1] not in {"execve", "execveat"} for key in related)
            ):
                raise ValueError("interleaved unfinished descriptor mutation has ambiguous descriptor state")
        blocked_copies = {key for key, arguments in pending.items() if copies_descriptors(key[1], arguments)}
        if blocked_copies:
            if resumed_key is None or (resumed_key.group(1), resumed_key.group(2)) not in blocked_copies:
                if process is not None and operation is not None and operation.group(1) in descriptor_mutations:
                    pid = process.group(1)
                    if any(pid == parent or descriptor_tables.get(pid) is descriptor_tables.get(parent) for parent, _ in blocked_copies):
                        raise ValueError("interleaved unfinished descriptor mutation has ambiguous descriptor state")
        blocked_cwd_copies = {key for key, arguments in pending.items() if copies_cwd(key[1], arguments)}
        if blocked_cwd_copies:
            if resumed_key is None or (resumed_key.group(1), resumed_key.group(2)) not in blocked_cwd_copies:
                if process is not None and operation is not None and operation.group(1) in {"chdir", "fchdir"}:
                    pid = process.group(1)
                    if any(pid == parent or working_directories.get(pid) is working_directories.get(parent) for parent, _ in blocked_cwd_copies):
                        raise ValueError("interleaved unfinished cwd mutation has ambiguous process inheritance")
        blocked = {key for key in pending if key[1] in path_mutations}
        if blocked:
            resumed_key = re.match(r"^(\d+)\s+<\.\.\.\s+([A-Za-z0-9_]+)\s+resumed>", line)
            if resumed_key is None or (resumed_key.group(1), resumed_key.group(2)) not in blocked:
                raise ValueError("interleaved unfinished filesystem mutation has ambiguous path state")
        operation = re.match(r"^\d+\s+(?:<\.\.\.\s+)?([A-Za-z0-9_]+)", line)
        pending_resolution = {key for key in pending if key[1] in path_resolution}
        resumed_operation = re.match(r"^(\d+)\s+<\.\.\.\s+([A-Za-z0-9_]+)\s+resumed>", line)
        if resumed_operation is not None:
            pending_resolution.discard((resumed_operation.group(1), resumed_operation.group(2)))
        if operation is not None and operation.group(1) in path_mutations and pending_resolution:
            raise ValueError("interleaved unfinished filesystem mutation has ambiguous path state")
        unfinished = re.match(r"^(\d+)\s+([A-Za-z0-9_]+)\((.*)\s+<unfinished \.\.\.>$", line)
        if unfinished is not None:
            pid, syscall, arguments = unfinished.groups()
            note_pid(pid)
            if syscall in pending_syscalls:
                pending[(pid, syscall)] = arguments
                if syscall == "close":
                    descriptor_match = re.match(r"\s*(\d+)", arguments)
                    if descriptor_match is not None:
                        number = int(descriptor_match.group(1))
                        table = descriptor_tables[pid]
                        pending_close_generations[(pid, syscall)] = (table, number, descriptor_generation(table, number))
                if syscall in process_syscalls:
                    proc_exec_inheritance[pid] = proc_exec_state.get(pid)
                    proc_exec_link_inheritance[pid] = proc_exec_links.get(pid)
                    pending_inheritance[pid] = (
                        working_directories[pid] if "CLONE_FS" in arguments else {"cwd": working_directories[pid]["cwd"]},
                        descriptor_tables[pid] if "CLONE_FILES" in arguments else {fd: dict(entry) for fd, entry in descriptor_tables[pid].items()},
                        arguments,
                    )
                if syscall in {"execve", "execveat"} or (syscall == "close_range" and "CLOSE_RANGE_UNSHARE" in arguments):
                    unshared_previous[pid] = pid in exec_unshared
                    unshared_tables[pid] = descriptor_tables[pid]
                    exec_unshared.add(pid)
                    descriptor_tables[pid] = dict(unshared_tables[pid])
            continue
        resumed = re.match(r"^(\d+)\s+<\.\.\.\s+([A-Za-z0-9_]+)\s+resumed>.*\s+=\s+(.+)$", line)
        if resumed is not None:
            pid, syscall, result = resumed.groups()
            note_pid(pid)
            arguments = pending.pop((pid, syscall), None)
            if arguments is None:
                if syscall in pending_syscalls:
                    raise ValueError(f"unpaired resumed syscall in activity trace: {line}")
                continue
        else:
            complete = re.match(r"^(\d+)\s+([A-Za-z0-9_]+)\((.*)\)\s+=\s+(.+)$", line)
            if complete is None:
                continue
            pid, syscall, arguments, result = complete.groups()
            note_pid(pid)
        if syscall in {"exit", "exit_group"}:
            exited_pids.add(pid)
            continue
        closed_during_open = closed_pending_opens.pop((pid, syscall), set()) if syscall in descriptor_opens else set()
        close_generation = pending_close_generations.pop((pid, syscall), None) if syscall == "close" else None
        strings = re.findall(r'"((?:\\.|[^"\\])*)"', arguments)
        if result.startswith("-") or not result[:1].isdigit():
            if syscall in path_resolution and strings:
                dirfd = _trace_arguments(arguments)[0].strip() if syscall in {"openat", "openat2", "newfstatat", "fstatat64", "statx", "execveat", "faccessat", "faccessat2", "readlinkat", "futimesat"} else "AT_FDCWD"
                try:
                    implicit_directories.add(str(Path(resolve(pid, _trace_string(strings[0]), dirfd)).parent))
                except (OSError, ValueError):
                    pass
            satisfied_closes.discard((pid, syscall))
            if syscall in process_syscalls:
                pending_child_candidates.pop(pid, None)
                pending_inheritance.pop(pid, None)
                proc_exec_inheritance.pop(pid, None)
                proc_exec_link_inheritance.pop(pid, None)
            if syscall in {"execve", "execveat"}:
                pending_exec_links.pop(pid, None)
            if syscall in {"execve", "execveat", "close_range"} and pid in unshared_tables:
                descriptor_tables[pid] = unshared_tables.pop(pid)
                if not unshared_previous.pop(pid, False):
                    exec_unshared.discard(pid)
            continue
        if syscall == "unshare":
            if "CLONE_FS" in arguments or "CLONE_NEWNS" in arguments or "CLONE_NEWUSER" in arguments:
                if pid not in working_directories:
                    raise ValueError(f"cannot establish cwd ancestry for unshare PID {pid}")
                cwd_unshared.add(pid)
                working_directories[pid] = {"cwd": working_directories[pid]["cwd"]}
            if "CLONE_FILES" in arguments:
                exec_unshared.add(pid)
                descriptor_tables[pid] = dict(descriptor_tables[pid])
            continue
        if syscall in process_syscalls:
            if pid not in working_directories:
                raise ValueError(f"cannot establish process cwd ancestry for PID {pid}")
            child = result.split()[0]
            if not child.isdigit() or int(child) <= 0:
                raise ValueError(f"invalid child PID in activity trace: {line}")
            candidate = pending_child_candidates.pop(pid, None)
            if candidate is not None and candidate != child:
                raise ValueError(f"process child identity mismatch in activity trace: expected {candidate}, got {child}")
            if child in exited_pids and candidate is not None:
                pending_inheritance.pop(pid, None)
                proc_exec_inheritance.pop(pid, None)
                proc_exec_link_inheritance.pop(pid, None)
                continue
            if child in exited_pids:
                reset_reused_pid(child)
            inherited_target = proc_exec_inheritance.pop(pid, proc_exec_state.get(pid))
            inherited_link = proc_exec_link_inheritance.pop(pid, proc_exec_links.get(pid))
            if inherited_target is not None and child not in proc_exec_state:
                proc_exec_state[child] = inherited_target
            if inherited_link is not None:
                proc_exec_links.setdefault(child, inherited_link)
            pending_inheritance.pop(pid, None)
            if child in working_directories:
                if "CLONE_FS" in arguments and child not in cwd_unshared:
                    working_directories[pid] = working_directories[child]
            else:
                parent_context = working_directories[pid]
                working_directories[child] = parent_context if "CLONE_FS" in arguments else {"cwd": parent_context["cwd"]}
            if "CLONE_FILES" in arguments and child not in exec_unshared:
                descriptor_tables[child] = descriptor_tables.get(child, descriptor_tables[pid])
                descriptor_tables[pid] = descriptor_tables[child]
            else:
                descriptor_tables.setdefault(child, dict(descriptor_tables[pid]))
            continue
        if syscall in {"execve", "execveat"} and strings:
            dirfd = _trace_arguments(arguments)[0].strip() if syscall == "execveat" else "AT_FDCWD"
            if syscall == "execveat" and not _trace_string(strings[0]):
                if "AT_EMPTY_PATH" not in arguments:
                    raise ValueError("empty execveat path without AT_EMPTY_PATH")
                descriptor_path = traced_descriptor_path(pid, dirfd)
                if not Path(descriptor_path).is_absolute():
                    raise ValueError(f"noncanonical execveat descriptor path for PID {pid}: {descriptor_path}")
                entry = descriptor_tables[pid].get(int(dirfd.split("<", 1)[0]))
                if entry is not None and entry.get("proc_link") is not None:
                    pending_exec_links[pid] = entry["proc_link"]
                if (entry is not None and entry.get("directory", False)) or descriptor_path in directories or Path(descriptor_path).is_dir():
                    raise ValueError(f"cannot execute a directory or unresolved execveat descriptor for PID {pid}: {dirfd}")
                executable = resolve(pid, descriptor_path)
            else:
                executable = resolve(pid, _trace_string(strings[0]), dirfd)
            if executable in directories or Path(executable).is_dir():
                raise ValueError(f"cannot execute a directory for PID {pid}: {executable}")
            proc_exec_state[pid] = executable
            proc_exec_links[pid] = pending_exec_links.pop(pid, executable)
            exec_unshared.add(pid)
            unshared_previous.pop(pid, None)
            unshared_tables.pop(pid, None)
            descriptor_tables[pid] = dict(descriptor_tables[pid])
            for number, entry in list(descriptor_tables[pid].items()):
                if entry["cloexec"]:
                    del descriptor_tables[pid][number]
            if executable not in executions:
                executions[executable] = ordinal
                ordinal += 1
            continue
        if syscall in {"chdir", "fchdir"}:
            if syscall == "fchdir":
                fields = _trace_arguments(arguments)
                if not fields or not fields[0].isdigit():
                    raise ValueError(f"unresolved fchdir descriptor for PID {pid}: {arguments}")
                entry = descriptor_tables[pid].get(int(fields[0]))
                if entry is None or entry["path"] is None:
                    raise ValueError(f"unresolved fchdir descriptor for PID {pid}: {arguments}")
                entry["directory"] = True
                if pid in working_directories:
                    working_directories[pid]["cwd"] = Path(entry["path"])
                else:
                    working_directories[pid] = {"cwd": Path(entry["path"])}
                continue
            if strings:
                target = _trace_string(strings[0])
                resolved = Path(resolve(pid, target))
                if pid in working_directories:
                    working_directories[pid]["cwd"] = resolved
                else:
                    working_directories[pid] = {"cwd": resolved}
            continue
        if syscall in {"rename", "renameat", "renameat2", "link", "linkat"} and strings:
            fields = _trace_arguments(arguments)
            flags = arguments[arguments.rfind('"') + 1:]
            follow_source = syscall == "linkat" and "AT_SYMLINK_FOLLOW" in flags
            resolved = []
            for index, value in enumerate(strings):
                dirfd = fields[index * 2].strip() if syscall in {"renameat", "renameat2", "linkat"} and index * 2 < len(fields) else "AT_FDCWD"
                resolved.append(mutate(pid, _trace_string(value), dirfd, follow_final=follow_source and index == 0))
            if len(resolved) == 2:
                source, destination = resolved
                if syscall.startswith("rename"):
                    update_location_state(source, destination, "RENAME_EXCHANGE" in flags)
                else:
                    follow = "AT_SYMLINK_FOLLOW" in flags
                    target = None if follow else symlink_target(Path(source))
                    identity = None if follow else path_identities.get(source, untracked)
                    if identity is untracked:
                        identity = None if sealed_symlinks else current_symlink_identity(source)
                    if sealed_symlinks and target is not None and identity is None:
                        raise ValueError(f"missing sealed symlink inode identity for link: {source}")
                    path_state[destination] = target
                    path_identities[destination] = identity
            continue
        if syscall in {"symlink", "symlinkat"} and strings:
            dirfd = _trace_arguments(arguments)[1].strip() if syscall == "symlinkat" else "AT_FDCWD"
            link_path = mutate(pid, _trace_string(strings[-1]), dirfd)
            path_state[link_path] = _trace_string(strings[0])
            path_identities[link_path] = object()
            continue
        if syscall in {"fchmod", "fchown", "ftruncate", "futimens", "futimes", "fsetxattr", "fremovexattr"}:
            mutate_descriptor(pid, _trace_arguments(arguments)[0].strip())
            continue
        if syscall == "utimensat":
            fields = _trace_arguments(arguments)
            if fields and fields[0].isdigit() and len(fields) > 1 and fields[1] == "NULL":
                mutate_descriptor(pid, fields[0])
                continue
        if syscall in {"chmod", "chown", "lchown", "truncate", "fchmodat", "fchmodat2", "fchownat", "utimensat", "futimesat", "utimes", "utime", "unlink", "unlinkat", "rmdir", "mkdir", "mkdirat", "mknod", "mknodat", "setxattr", "lsetxattr", "removexattr", "lremovexattr"} and strings:
            dirfd = _trace_arguments(arguments)[0].strip() if syscall in {"fchmodat", "fchmodat2", "fchownat", "utimensat", "futimesat", "unlinkat", "mkdirat", "mknodat"} else "AT_FDCWD"
            flags = arguments[arguments.rfind('"') + 1:]
            follow_final = syscall in {"chmod", "chown", "truncate", "utime", "utimes", "futimesat", "setxattr", "removexattr"} or (syscall in {"fchmodat", "fchmodat2", "fchownat", "utimensat"} and "AT_SYMLINK_NOFOLLOW" not in flags)
            filename = mutate(pid, _trace_string(strings[0]), dirfd, follow_final=follow_final)
            if syscall in {"unlink", "unlinkat", "rmdir"}:
                path_state[filename] = None
                path_identities[filename] = None
            if syscall == "rmdir":
                directories.discard(filename)
                sealed_directories.discard(filename)
            if syscall in {"mkdir", "mkdirat", "mknod", "mknodat"}:
                path_state[filename] = None
                path_identities[filename] = None
            if syscall in {"mkdir", "mkdirat"}:
                directories.add(filename)
            continue
        if syscall == "readlinkat" and strings and not strings[0]:
            if len(strings) < 2 or not strings[1]:
                raise ValueError("unresolved empty-path readlinkat target in activity trace")
            link_path = traced_descriptor_path(pid, _trace_arguments(arguments)[0].strip())
            returned_target = _trace_string(strings[1])
            if not Path(link_path).is_absolute():
                raise ValueError(f"noncanonical readlinkat descriptor path for PID {pid}: {link_path}")
            filename = resolve(pid, returned_target if Path(returned_target).is_absolute() else str(Path(link_path).parent / returned_target))
            if filename not in reads and filename not in directories and not Path(filename).is_dir():
                metadata_inputs[filename] = ordinal
                ordinal += 1
            continue
        if syscall in {"getdents", "getdents64"}:
            fields = _trace_arguments(arguments)
            if not fields or not fields[0].isdigit():
                raise ValueError(f"unresolved directory enumeration descriptor for PID {pid}: {arguments}")
            entry = descriptor_tables[pid].get(int(fields[0]))
            if entry is None or entry["path"] is None:
                raise ValueError(f"unresolved directory enumeration descriptor for PID {pid}: {arguments}")
            entry["enumerated"] = True
            directories.add(entry["path"])
            implicit_directories.add(entry["path"])
            continue
        if syscall == "fstat":
            fields = _trace_arguments(arguments)
            if not fields or not fields[0].isdigit():
                raise ValueError(f"unresolved fstat descriptor for PID {pid}: {arguments}")
            entry = descriptor_tables[pid].get(int(fields[0]))
            if entry is None or (entry["path"] is None and not entry.get("anonymous", False)):
                raise ValueError(f"unresolved fstat descriptor for PID {pid}: {arguments}")
            if entry.get("anonymous", False):
                continue
            filename = entry["path"]
            if not entry.get("enumerated", False):
                implicit_directories.discard(filename)
            if filename not in reads:
                metadata_inputs[filename] = ordinal
                ordinal += 1
                if Path(filename).is_dir():
                    directory_metadata_inputs.add(filename)
            continue
        if syscall in {"access", "faccessat", "faccessat2", "readlink", "readlinkat", "stat", "lstat", "statfs", "statfs64", "newfstatat", "fstatat64", "statx"} and strings:
            dirfd = _trace_arguments(arguments)[0].strip() if syscall in {"faccessat", "faccessat2", "readlinkat", "newfstatat", "fstatat64", "statx"} else "AT_FDCWD"
            flags = arguments[arguments.rfind('"') + 1:]
            preserve_final = syscall in {"lstat", "readlink", "readlinkat"} or "AT_SYMLINK_NOFOLLOW" in flags
            filename = resolve(pid, _trace_string(strings[0]), dirfd, preserve_final=preserve_final)
            if filename not in reads and (syscall in {"stat", "lstat", "statfs", "statfs64", "newfstatat", "fstatat64", "statx"} or not Path(filename).is_dir()):
                metadata_inputs[filename] = ordinal
                ordinal += 1
                if Path(filename).is_dir():
                    directory_metadata_inputs.add(filename)
            continue
        if syscall in {"pipe", "pipe2"}:
            descriptors = re.search(r"\[(\d+),\s*(\d+)\]", arguments)
            if descriptors is None:
                raise ValueError(f"unresolved pipe descriptors for PID {pid}: {arguments}")
            for number in (int(descriptors.group(1)), int(descriptors.group(2))):
                advance_descriptor_generation(descriptor_tables[pid], number)
                descriptor_tables[pid][number] = {
                    "path": None,
                    "anonymous": True,
                    "cloexec": syscall == "pipe2" and "O_CLOEXEC" in arguments,
                    "directory": False,
                }
            continue
        if syscall in {"dup", "dup2", "dup3"}:
            fields = _trace_arguments(arguments)
            source_match = re.match(r"\s*(\d+)", fields[0])
            if source_match is None:
                raise ValueError(f"unresolved descriptor duplication for PID {pid}: {arguments}")
            entry = descriptor_tables[pid].get(int(source_match.group(1)))
            if entry is None:
                raise ValueError(f"unresolved descriptor duplication for PID {pid}: {arguments}")
            source_number = int(source_match.group(1))
            result_number = returned_descriptor(result)
            if syscall == "dup2" and len(fields) > 1 and fields[1].strip() == str(source_number):
                if result_number != source_number:
                    raise ValueError(f"dup2 returned an unexpected descriptor for PID {pid}: {arguments}")
                continue
            advance_descriptor_generation(descriptor_tables[pid], result_number)
            descriptor_tables[pid][result_number] = {
                **entry,
                "cloexec": syscall == "dup3" and len(fields) > 2 and "O_CLOEXEC" in fields[2],
            }
            continue
        if syscall == "fcntl":
            fields = _trace_arguments(arguments)
            command = fields[1].strip() if len(fields) > 1 else ""
            if command not in {"F_DUPFD", "F_DUPFD_CLOEXEC", "F_SETFD"}:
                continue
            source_match = re.match(r"\s*(\d+)", fields[0])
            if source_match is None:
                raise ValueError(f"unresolved descriptor fcntl for PID {pid}: {arguments}")
            number = int(source_match.group(1))
            entry = descriptor_tables[pid].get(number)
            if entry is None:
                raise ValueError(f"unresolved descriptor fcntl for PID {pid}: {arguments}")
            if command in {"F_DUPFD", "F_DUPFD_CLOEXEC"}:
                result_number = returned_descriptor(result)
                advance_descriptor_generation(descriptor_tables[pid], result_number)
                descriptor_tables[pid][result_number] = {**entry, "cloexec": command == "F_DUPFD_CLOEXEC"}
            elif command == "F_SETFD":
                descriptor_tables[pid][number] = {**entry, "cloexec": "FD_CLOEXEC" in arguments}
            continue
        if syscall == "close_range":
            fields = _trace_arguments(arguments)
            if len(fields) < 2 or not fields[0].isdigit() or not fields[1].isdigit():
                raise ValueError(f"unresolved close_range for PID {pid}: {arguments}")
            first, last = int(fields[0]), int(fields[1])
            if "CLOSE_RANGE_UNSHARE" in arguments:
                exec_unshared.add(pid)
                unshared_tables.pop(pid, None)
                descriptor_tables[pid] = dict(descriptor_tables[pid])
            table = descriptor_tables[pid]
            for descriptor in list(table):
                if first <= descriptor <= last:
                    if "CLOSE_RANGE_CLOEXEC" in arguments:
                        table[descriptor] = {**table[descriptor], "cloexec": True}
                    else:
                        table.pop(descriptor, None)
            continue
        if syscall == "close":
            descriptor_match = re.match(r"\s*(\d+)", arguments)
            if descriptor_match is None:
                raise ValueError(f"unresolved descriptor close for PID {pid}: {arguments}")
            number = int(descriptor_match.group(1))
            table = descriptor_tables[pid]
            if close_generation is not None:
                table, number, _ = close_generation
                if (pid, syscall) in satisfied_closes:
                    satisfied_closes.discard((pid, syscall))
                    continue
            generation = descriptor_generation(table, number)
            identity = (table_identity(table), number, generation)
            if close_generation is not None and identity in closed_pending_generations:
                raise ValueError("interleaved unfinished descriptor mutation has ambiguous descriptor state")
            if close_generation is not None:
                closed_pending_generations.add(identity)
            closed_descriptor_generations.add(identity)
            if number not in table:
                for key in pending:
                    if key[1] in descriptor_opens and related_descriptor_state(pid, key):
                        closed_pending_opens.setdefault(key, set()).add(number)
            table.pop(number, None)
            continue
        if syscall not in descriptor_opens and strings and syscall != "getcwd":
            raise ValueError(f"unsupported successful pathname syscall in activity trace: {syscall}")
        if syscall not in descriptor_opens or not strings or syscall == "getcwd":
            continue
        path_index = 0
        dirfd = _trace_arguments(arguments)[0].strip() if syscall in {"openat", "openat2"} else "AT_FDCWD"
        flags = "O_WRONLY|O_CREAT|O_TRUNC" if syscall == "creat" else arguments[arguments.rfind('"') + 1:]
        filename = resolve(
            pid, _trace_string(strings[path_index]), dirfd, preserve_final="O_NOFOLLOW" in flags,
            in_root=syscall == "openat2" and "RESOLVE_IN_ROOT" in flags,
            beneath=syscall == "openat2" and "RESOLVE_BENEATH" in flags,
            no_symlinks=syscall == "openat2" and "RESOLVE_NO_SYMLINKS" in flags,
            no_magiclinks=syscall == "openat2" and "RESOLVE_NO_MAGICLINKS" in flags,
            no_xdev=syscall == "openat2" and "RESOLVE_NO_XDEV" in flags,
        )
        directory_descriptor = "O_DIRECTORY" in flags or filename in directories
        result_number = returned_descriptor(result)
        reused_close = next((
            key for key, (close_table, number, generation) in pending_close_generations.items()
            if number == result_number
            and generation == descriptor_generation(descriptor_tables[pid], result_number)
            and (table_identity(close_table), number, generation) not in closed_descriptor_generations
            and related_descriptor_state(pid, key)
        ), None)
        if result_number in descriptor_tables[pid] and reused_close is None and (
            resumed is not None or any(related_descriptor_state(pid, key) for key in pending)
        ):
            raise ValueError("interleaved unfinished descriptor mutation has ambiguous descriptor state")
        if result_number in closed_during_open:
            descriptor_tables[pid].pop(result_number, None)
        else:
            if reused_close is not None:
                close_table, close_number, close_generation = pending_close_generations[reused_close]
                closed_descriptor_generations.add((table_identity(close_table), close_number, close_generation))
                satisfied_closes.add(reused_close)
            advance_descriptor_generation(descriptor_tables[pid], result_number)
            descriptor_tables[pid][result_number] = {
                **(resolved_descriptor_entry or {}),
                "path": filename, "cloexec": "O_CLOEXEC" in flags, "directory": directory_descriptor,
            }
        if "O_DIRECTORY" in flags:
            directories.add(filename)
        writing = any(flag in flags for flag in ("O_WRONLY", "O_RDWR", "O_CREAT", "O_TRUNC"))
        reading = "O_WRONLY" not in flags and filename not in directories
        exclusive_creation = "O_CREAT" in flags and "O_EXCL" in flags
        new_nontruncating_creation = "O_CREAT" in flags and preexisting_paths is not None and filename not in preexisting_paths
        creating = "O_TRUNC" in flags or exclusive_creation or new_nontruncating_creation
        if exclusive_creation:
            owned_temporary.add(filename)
        if reading and not creating and filename not in reads:
            reads[filename] = ordinal
            ordinal += 1
        if writing:
            if filename not in writes:
                writes[filename] = ordinal
                ordinal += 1
            if creating and filename not in reads:
                first_write.add(filename)
    if pending:
        raise ValueError("unfinished syscall in complete activity trace")
    inputs = sorted(path for path in reads if path not in first_write)
    return {
        "inputs": inputs,
        "metadata_inputs": sorted(path for path in metadata_inputs if path not in first_write),
        "directory_metadata_inputs": sorted(directory_metadata_inputs),
        "implicit_directories": sorted(implicit_directories),
        "owned_temporary": sorted(owned_temporary),
        "mutations": sorted(mutations, key=mutations.get),
        "outputs": sorted(writes),
        "executions": sorted(executions, key=executions.get),
    }


def _compiler_descendant_role(path: Path) -> bool:
    name = path.name
    if re.fullmatch(r"clang(?:\+\+|-cl|-cpp)?-\d+(?:\.\d+)*", name):
        return True
    roles = {
        "as", "cc1", "cc1plus", "cc1obj", "cc1objplus", "collect2", "cpp",
        "ld", "ld.bfd", "ld.gold", "ld.lld", "lld", "lld-link", "ld64.lld",
        "lto1", "lto-wrapper", "cicc", "cudafe++", "ptxas", "fatbinary",
        "nvlink", "nvdisasm", "gcc-ar", "gcc-nm", "gcc-ranlib", "ranlib",
        "llvm-offload-binary", "clang-linker-wrapper", "clang-offload-bundler",
        "clang-offload-packager", "clang-offload-deps", "clang-offload-extract",
        "clang-offload-wrapper", "llvm-objcopy", "llvm-readelf", "llvm-nm",
        "llvm-link", "llvm-ar", "llvm-ranlib", "llvm-strip", "opt", "llc",
    }
    return name in roles or any(name.endswith("-" + role) for role in roles)


def _physical_tool_allowed(executable: Path, executable_allowlist: dict[str, str] | None) -> bool:
    if not executable.is_file():
        return False
    try:
        with executable.open("rb") as stream:
            if stream.read(4) != b"\x7fELF":
                return False
    except OSError:
        return False
    if executable_allowlist is not None:
        expected = executable_allowlist.get(str(executable))
        return expected is not None and file_digest(executable) == expected
    toolchain_roots = ("/usr/bin", "/usr/lib/gcc", "/usr/libexec/gcc", "/usr/local/bin", "/usr/local/swift/usr/bin")
    return any(executable.is_relative_to(root) for root in toolchain_roots)


def _compiler_descendant_allowed(executable: Path, executable_allowlist: dict[str, str] | None) -> bool:
    return _compiler_descendant_role(executable) and _physical_tool_allowed(executable, executable_allowlist)


def validate_activity_executions(method: dict[str, Any], invocation: dict[str, Any], executions: list[str], executable_allowlist: dict[str, str] | None = None) -> None:
    method_id = method["id"]
    method_type = method["method_type"]
    operation = method.get("operation")
    argv = invocation["argv"]
    environment = invocation["environment"]
    cwd = Path(invocation["cwd"])
    try:
        logical_root = resolve_executable(argv[0], cwd, environment).resolve(strict=True)
        execution_image = invocation["execution_image"]
        root = Path(execution_image["final_process_image"]["source_path"]).resolve(strict=True)
        chain = execution_image["shebang_chain"]
        if chain and Path(chain[0]["script_path"]).resolve(strict=True) != logical_root:
            raise ValueError("sealed shebang root does not match the logical executable")
        if not chain and root != logical_root:
            raise ValueError("sealed final image does not match the logical executable")
    except (KeyError, TypeError, OSError, ValueError) as error:
        raise ValueError(f"cannot establish production executable identity for {method_id}") from error
    actual = [Path(value).resolve(strict=True) for value in executions]
    if not actual or actual[0] != root:
        raise ValueError(f"production root executable mismatch for {method_id}: {actual[0] if actual else None} != {root}")
    allowed = {root}
    compiler_roots = set()
    strip = None
    if method_type == "compilation" or operation == "wheel-build":
        compiler = resolve_executable(environment.get("CC", "cc"), cwd, environment).resolve(strict=True)
        compiler_roots.add(compiler)
        allowed.add(compiler)
        if operation == "wheel-build":
            strip = resolve_executable(environment.get("STRIP", "strip"), cwd, environment).resolve(strict=True)
    if method_type == "auxiliary":
        operation_paths = {
            "native-finalize": ("/usr/bin/strip", "/bin/chmod"),
            "install-assets": ("/bin/cp", "/bin/chmod", "/usr/bin/python3"),
            "link-assets": ("/bin/ln", "/usr/bin/true"),
            "metadata": ("/bin/chmod", "/bin/rmdir"),
            "wheel-build": ("/usr/bin/python3",),
            "archive-package": ("/usr/bin/python3",),
        }.get(operation, ())
        allowed.update(Path(value).resolve() for value in operation_paths)
    elif method_type == "package":
        allowed.add(Path("/usr/bin/python3").resolve())
    for executable in actual[1:]:
        physically_allowed = _physical_tool_allowed(executable, executable_allowlist)
        if strip is not None and executable == strip and physically_allowed:
            continue
        if executable in allowed and physically_allowed:
            continue
        if _compiler_descendant_allowed(executable, executable_allowlist) and (method_type == "compilation" or operation == "wheel-build"):
            continue
        if physically_allowed and any(compiler.name.startswith("nvcc") for compiler in compiler_roots) and executable in {
            Path("/usr/bin/cc").resolve(), Path("/usr/bin/gcc").resolve(),
            Path("/usr/bin/g++").resolve(), Path("/usr/bin/clang").resolve(),
            Path("/usr/bin/clang++").resolve(),
        }:
            continue
        raise ValueError(f"unexpected descendant executable for {method_id}: {executable}")


def compiler_argument_inputs(argv: list[str], cwd: Path, actual_inputs: list[str]) -> dict[str, list[str]]:
    working_directory = Path(cwd).resolve(strict=True)
    actual = {str(Path(value).resolve(strict=False)): value for value in actual_inputs}
    response_inputs: set[str] = set()

    def path_argument(value: str) -> str:
        candidate = Path(value)
        return str((candidate if candidate.is_absolute() else working_directory / candidate).resolve(strict=False))

    def expand(arguments: list[str], active: tuple[str, ...] = ()) -> list[str]:
        expanded = []
        for argument in arguments:
            if not argument.startswith("@") or argument == "@":
                expanded.append(argument)
                continue
            response = path_argument(argument[1:])
            if response in active:
                raise ValueError(f"recursive compiler response file: {response}")
            response_path = Path(response)
            if not response_path.is_file():
                raise ValueError(f"missing compiler response file: {response}")
            response_inputs.add(response)
            try:
                nested = shlex.split(response_path.read_text(), comments=False, posix=True)
            except (OSError, UnicodeError, ValueError) as error:
                raise ValueError(f"invalid compiler response file: {response}") from error
            expanded.extend(expand(nested, (*active, response)))
        return expanded

    expanded = expand(list(argv)[1:])
    linker_arguments = []
    for argument in expanded:
        if argument.startswith("-Wl,"):
            for linker_argument in argument[4:].split(","):
                linker_arguments.extend(expand([linker_argument]))
    index = 0
    while index < len(expanded):
        if expanded[index] == "-Xlinker" and index + 1 < len(expanded):
            linker_arguments.extend(expand([expanded[index + 1]]))
            index += 2
        else:
            index += 1

    explicit_inputs = set(response_inputs)
    link_inputs: set[str] = set()
    library_names = []

    def add_file(value: str, linker_input: bool = False, allow_unread: bool = False) -> None:
        resolved = path_argument(value)
        if resolved not in actual:
            if allow_unread and Path(resolved).is_file():
                explicit_inputs.add(resolved)
                link_inputs.add(resolved)
            return
        explicit_inputs.add(resolved)
        if linker_input:
            link_inputs.add(resolved)

    def parse_search_arguments(arguments: list[str]) -> None:
        index = 0
        while index < len(arguments):
            argument = arguments[index]
            if argument in {"-L", "-l", "-T", "-specs"} and index + 1 < len(arguments):
                value = arguments[index + 1]
                index += 2
            else:
                value = None
                index += 1
            if argument == "-L" and value is not None:
                continue
            if argument.startswith("-L"):
                continue
            if argument == "-l" and value is not None:
                library_names.append(value)
                continue
            if argument.startswith("-l") and argument != "-l":
                library_names.append(argument[2:])
                continue
            if argument == "-T" and value is not None:
                add_file(value, True)
                continue
            if argument.startswith("-T") and argument != "-T":
                add_file(argument[2:], True)
                continue
            if argument == "-specs" and value is not None:
                add_file(value, True)
                continue
            if argument.startswith("-specs="):
                add_file(argument.split("=", 1)[1], True)
                continue
            if argument in {"--audit", "--depaudit", "--filter", "--auxiliary"} and index < len(arguments):
                add_file(arguments[index], True, True)
                index += 1
                continue
            if argument.startswith(("--audit=", "--depaudit=", "--filter=", "--auxiliary=")):
                add_file(argument.split("=", 1)[1], True, True)

    parse_search_arguments(expanded)
    parse_search_arguments(linker_arguments)
    build_suffixes = (".o", ".a", ".so", ".ld", ".s", ".S", ".c", ".cc", ".cpp", ".cxx", ".hip", ".cu")
    for argument in expanded:
        if argument.startswith("-") or argument.startswith("@"):
            continue
        if argument.endswith(build_suffixes) or ".so." in argument:
            add_file(argument, argument.endswith((".o", ".a", ".so", ".ld")) or ".so." in argument)
    for argument in linker_arguments:
        if argument.startswith("-"):
            continue
        if argument.endswith((".o", ".a", ".so", ".ld")) or ".so." in argument:
            add_file(argument, True)
    for library in library_names:
        expected = {library.removeprefix(":")} if library.startswith(":") else {f"lib{library}.so", f"lib{library}.a"}
        matches = [path for path in actual if Path(path).name in expected]
        if not matches:
            raise ValueError(f"compiler linker input was not observed for -l{library}")
        explicit_inputs.update(matches)
        link_inputs.update(matches)
    return {
        "arguments": expanded,
        "actual_inputs": sorted(explicit_inputs),
        "link_inputs": sorted(link_inputs),
        "response_inputs": sorted(response_inputs),
    }


def _load_json(path: Path, expected_digest: str, label: str) -> dict[str, Any]:
    if file_digest(path) != expected_digest:
        raise ValueError(f"{label} digest mismatch")
    try:
        value = json.loads(path.read_text())
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid {label}") from error
    if not isinstance(value, dict):
        raise ValueError(f"invalid {label} type")
    if value.get("record_digest") != canonical_digest({key: item for key, item in value.items() if key != "record_digest"}):
        raise ValueError(f"{label} content digest mismatch")
    return value


def _evidence_integer(value: Any, label: str, minimum: int = 0) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"invalid {label}: {value!r}")
    return value


def _evidence_digest(value: Any, label: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"sha256:[0-9a-f]{64}", value) is None:
        raise ValueError(f"invalid {label}: {value!r}")
    return value


def _historical_image_reference(image: dict[str, Any]) -> dict[str, Any]:
    source = image["source"]
    memfd = image["memfd"]
    return {
        "role": image["role"],
        "kind": image["kind"],
        "source_path": source["path"],
        "exec_path": source["exec_path"],
        "source_digest": source["digest"],
        "sealed_digest": memfd["digest"],
        "sealed_device": memfd["device"],
        "sealed_inode": memfd["inode"],
        "descriptor_path": memfd["descriptor_path"],
        "proc_link": memfd["proc_link"],
    }


def _sealed_execution_mounts(invocation: dict[str, Any], mount_records: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    external = mount_records is not None and invocation.get("mounts") is None
    if not external:
        if invocation["execution_backend"] != "oci":
            return []
        container_argv = invocation.get("container_argv")
        if container_argv is None:
            if invocation.get("container_command") != invocation["command"]:
                return []
        elif container_argv != invocation["argv"]:
            return []
    records = mount_records if external else invocation.get("mounts")
    if records is None:
        return []
    if not isinstance(records, list):
        raise ValueError("invalid OCI execution mount census")
    mounts = []
    targets = set()
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("invalid OCI execution mount record")
        if record.get("sealed") is not True:
            continue
        if record.get("read_only") is not True:
            raise ValueError("sealed execution mounts must be read-only")
        target = record.get("target")
        if not isinstance(target, str) or target.startswith("//") or not Path(target).is_absolute() or (target == "/" and not external) or Path(target).as_posix() != target or any(part in {"", ".", ".."} for part in Path(target).parts):
            raise ValueError(f"invalid sealed execution mount target: {target!r}")
        if target in targets:
            raise ValueError(f"duplicate sealed execution mount target: {target}")
        source = record.get("source")
        if not isinstance(source, str) or not Path(source).is_absolute() or Path(source).as_posix() != source or ".." in Path(source).parts:
            raise ValueError(f"invalid sealed execution mount source: {source!r}")
        source_type = record.get("source_type")
        if source_type not in {"file", "directory"}:
            raise ValueError(f"invalid sealed execution mount source type: {source_type!r}")
        _evidence_digest(record.get("source_digest"), "sealed mount source digest")
        targets.add(target)
        mounts.append(record)
    return mounts


def _validated_sealed_mount_source(mount: dict[str, Any]) -> Path:
    source = Path(mount["source"]).resolve(strict=True)
    if str(source) != mount["source"]:
        raise ValueError(f"non-canonical sealed mount source root: {mount['source']}")
    if mount["source_type"] == "file":
        if not source.is_file():
            raise ValueError(f"sealed mount file source is not regular: {source}")
        identity = file_digest(source)
    else:
        if not source.is_dir():
            raise ValueError(f"sealed mount directory source is not a directory: {source}")
        from scripts.rocm_oci_runtime import _tree_identity
        identity = _tree_identity(source)[0]
    if identity != mount["source_digest"]:
        raise ValueError(f"sealed mount source identity mismatch: {source}")
    return source


def _mount_aware_execution_paths(invocation: dict[str, Any], path_mappings: dict[str, str] | None, fallback: Callable[[str], Path], mount_records: list[dict[str, Any]] | None = None, mount_copy_relocation: bool = False) -> Callable[[str], Path]:
    mounts = _sealed_execution_mounts(invocation, mount_records)
    if not mounts:
        return fallback
    mount_sources = set()
    mount_relocations = set()
    validated_sources = {}

    def resolve(value: str) -> Path:
        explicit = None
        for prefix, target in sorted((path_mappings or {}).items(), key=lambda item: len(item[0]), reverse=True):
            if value == prefix or value.startswith(prefix.rstrip("/") + "/"):
                explicit = (prefix, Path(target) / value.removeprefix(prefix).lstrip("/"))
                break
        candidates = []
        for mount in mounts:
            target = mount["target"]
            if mount["source_type"] == "file" and value == target:
                candidates.append(mount)
            elif mount["source_type"] == "directory" and (value == target or value.startswith(target.rstrip("/") + "/")):
                candidates.append(mount)
        if candidates:
            mount = max(candidates, key=lambda record: len(record["target"]))
            if explicit is None or len(mount["target"]) > len(explicit[0]):
                identity = id(mount)
                if identity not in validated_sources:
                    validated_sources[identity] = _validated_sealed_mount_source(mount)
                source = validated_sources[identity]
                if mount["source_type"] == "file":
                    physical = source
                else:
                    relative = value.removeprefix(mount["target"]).lstrip("/")
                    physical = (source / relative).resolve(strict=False)
                    if physical != source and source not in physical.parents:
                        raise ValueError(f"sealed mount source resolution escapes its root: {value}")
                if mount_copy_relocation and mount_records is not None and invocation.get("mounts") is None and not physical.exists():
                    return explicit[1] if explicit is not None else Path(value)
                if mount_copy_relocation and mount_records is not None and invocation.get("mounts") is None:
                    mount_relocations.add(value)
                else:
                    mount_sources.add(value)
                return physical
        return explicit[1] if explicit is not None else Path(value)

    resolve.sealed_mount_sources = mount_sources
    resolve.sealed_mount_relocations = mount_relocations
    resolve.host_path = fallback
    return resolve


def _validate_sealed_image(image: dict[str, Any], mapped_path: Callable[[str], Path], label: str, expected_role: str, expected_kind: str | None = None) -> dict[str, Any]:
    if not isinstance(image, dict) or image.get("role") != expected_role or image.get("kind") not in {"elf", "shebang"}:
        raise ValueError(f"invalid {label} role or kind")
    if expected_kind is not None and image["kind"] != expected_kind:
        raise ValueError(f"invalid {label} kind: {image['kind']}")
    source = image.get("source")
    memfd = image.get("memfd")
    if not isinstance(source, dict) or not isinstance(memfd, dict):
        raise ValueError(f"invalid {label} source/memfd evidence")
    source_path = source.get("path")
    if not isinstance(source_path, str) or not Path(source_path).is_absolute():
        raise ValueError(f"invalid {label} source path")
    if not isinstance(source.get("exec_path"), str) or not source["exec_path"] or "\0" in source["exec_path"]:
        raise ValueError(f"invalid {label} exec path")
    source_digest = _evidence_digest(source.get("digest"), f"{label} source digest")
    sealed_digest = _evidence_digest(memfd.get("digest"), f"{label} sealed digest")
    if source_digest != sealed_digest:
        raise ValueError(f"{label} source/sealed digest mismatch")
    source_size = _evidence_integer(source.get("size"), f"{label} source size")
    sealed_size = _evidence_integer(memfd.get("size"), f"{label} sealed size")
    if source_size != sealed_size:
        raise ValueError(f"{label} source/sealed size mismatch")
    _evidence_integer(source.get("device"), f"{label} source device")
    _evidence_integer(source.get("inode"), f"{label} source inode", 1)
    _evidence_integer(source.get("mode"), f"{label} source mode")
    _evidence_integer(memfd.get("device"), f"{label} sealed device")
    _evidence_integer(memfd.get("inode"), f"{label} sealed inode", 1)
    _evidence_integer(memfd.get("mode"), f"{label} sealed mode")
    required_seals = _evidence_integer(memfd.get("required_seals"), f"{label} required seals")
    seals = _evidence_integer(memfd.get("seals"), f"{label} seals")
    if required_seals != _REQUIRED_SEALS or seals & _REQUIRED_SEALS != _REQUIRED_SEALS:
        raise ValueError(f"{label} required memfd seals are missing")
    if memfd.get("seal_names") != ["F_SEAL_SEAL", "F_SEAL_WRITE", "F_SEAL_GROW", "F_SEAL_SHRINK"]:
        raise ValueError(f"{label} seal names mismatch")
    descriptor_path = memfd.get("descriptor_path")
    descriptor_match = re.fullmatch(r"/proc/self/fd/(\d+)", descriptor_path) if isinstance(descriptor_path, str) else None
    if descriptor_match is None:
        raise ValueError(f"invalid {label} historical descriptor path")
    proc_link = memfd.get("proc_link")
    if not isinstance(proc_link, str) or not proc_link.startswith("/memfd:") or not proc_link.endswith(" (deleted)"):
        raise ValueError(f"invalid {label} memfd proc link")
    physical = mapped_path(source_path)
    mount_relocation = source_path in getattr(mapped_path, "sealed_mount_relocations", set())
    host_identity = False
    if mount_relocation:
        direct = getattr(mapped_path, "host_path", mapped_path)(source_path)
        try:
            direct_details = direct.stat()
            host_identity = (
                direct.is_file() and os.access(direct, os.X_OK) and file_digest(direct) == source_digest
                and direct_details.st_size == source_size
                and (direct_details.st_dev, direct_details.st_ino) == (source["device"], source["inode"])
                and stat.S_IMODE(direct_details.st_mode) == source["mode"]
            )
        except (OSError, ValueError):
            host_identity = False
        if host_identity:
            physical = direct
    if not physical.is_file() or not os.access(physical, os.X_OK) or file_digest(physical) != source_digest:
        raise ValueError(f"{label} source identity mismatch: {source_path}")
    details = physical.stat()
    if details.st_size != source_size:
        raise ValueError(f"{label} source size changed: {source_path}")
    mount_validated = source_path in getattr(mapped_path, "sealed_mount_sources", set())
    if (str(physical) == source_path or mount_validated or host_identity) and (
        (details.st_dev, details.st_ino) != (source["device"], source["inode"])
        or stat.S_IMODE(details.st_mode) != source["mode"]
    ):
        raise ValueError(f"{label} source filesystem identity mismatch: {source_path}")
    if mount_relocation and not host_identity and stat.S_IMODE(details.st_mode) != source["mode"]:
        raise ValueError(f"{label} source filesystem identity mismatch: {source_path}")
    with physical.open("rb") as stream:
        prefix = stream.read(4)
    actual_kind = "elf" if prefix == b"\x7fELF" else "shebang" if prefix.startswith(b"#!") else "unsupported"
    if actual_kind != image["kind"]:
        raise ValueError(f"{label} source image kind mismatch")
    return {
        "image": image,
        "fd": int(descriptor_match.group(1)),
        "physical": physical,
        "reference": _historical_image_reference(image),
    }


def _read_source_shebang(path: Path) -> tuple[str, str | None]:
    with path.open("rb") as stream:
        data = stream.read(257)
    newline = data.find(b"\n")
    if newline < 0:
        if len(data) > 256:
            raise ValueError(f"shebang declaration exceeds the kernel buffer: {path}")
        line = data[2:]
    else:
        if newline + 1 > 256:
            raise ValueError(f"shebang declaration exceeds the kernel buffer: {path}")
        line = data[2:newline]
    if b"\0" in line or b"\r" in line:
        raise ValueError(f"unsupported NUL or carriage return in shebang: {path}")
    try:
        declaration = line.decode("utf-8").lstrip(" \t")
    except UnicodeDecodeError as error:
        raise ValueError(f"non-UTF-8 shebang is unsupported: {path}") from error
    match = re.match(r"([^ \t]+)(?:[ \t]+(.*))?$", declaration)
    if match is None:
        raise ValueError(f"empty shebang interpreter: {path}")
    interpreter = match.group(1)
    optional = match.group(2)
    optional = optional.strip(" \t") if optional is not None else None
    if not Path(interpreter).is_absolute():
        raise ValueError(f"shebang interpreter must be absolute: {path}")
    return interpreter, optional or None


def _validate_execution_image_evidence(invocation: dict[str, Any], mapped_path: Callable[[str], Path]) -> dict[str, Any]:
    image = invocation.get("execution_image")
    if not isinstance(image, dict) or image.get("schema") != EXECUTION_IMAGE_SCHEMA:
        raise ValueError("invalid sealed execution image schema")
    if image.get("mechanism") != "memfd_create-copy-readback-F_ADD_SEALS-exec-by-inherited-descriptor":
        raise ValueError("invalid sealed execution mechanism")
    records = image.get("images")
    chain = image.get("shebang_chain")
    if not isinstance(records, list) or not records or not isinstance(chain, list) or len(chain) > 4 or len(records) != len(chain) + 1:
        raise ValueError("invalid sealed execution image/shebang chain length")
    validated = [
        _validate_sealed_image(record, mapped_path, f"sealed execution image {index}", "logical_executable" if index == 0 else "shebang_interpreter")
        for index, record in enumerate(records)
    ]
    descriptors = [entry["fd"] for entry in validated]
    if len(descriptors) != len(set(descriptors)) or image.get("inherited_image_descriptors") != descriptors:
        raise ValueError("sealed execution descriptor census mismatch")
    identities = [(entry["image"]["memfd"]["device"], entry["image"]["memfd"]["inode"]) for entry in validated]
    if len(identities) != len(set(identities)):
        raise ValueError("duplicate sealed execution memfd identity")
    if image.get("logical_argv") != invocation["argv"] or image.get("logical_argv0") != invocation["argv"][0]:
        raise ValueError("sealed execution logical argv mismatch")
    if records[0]["source"]["path"] != invocation["executable_path"] or records[0]["source"]["digest"] != invocation["executable_digest"]:
        raise ValueError("sealed execution root identity mismatch")
    cwd = mapped_path(invocation["cwd"])
    _, logical_exec_path = _resolve_mount_aware_executable(invocation["argv"][0], invocation["cwd"], invocation["environment"], mapped_path)
    if records[0]["source"]["exec_path"] != logical_exec_path:
        raise ValueError("sealed execution logical exec path mismatch")
    actual_argv = list(invocation["argv"])
    for index, transition in enumerate(chain):
        current = records[index]
        following = records[index + 1]
        if current["kind"] != "shebang":
            raise ValueError(f"shebang chain source has a non-script kind at level {index}")
        if not isinstance(transition, dict):
            raise ValueError("invalid shebang transition")
        expected_script = (current["source"]["path"], current["source"]["digest"], current["memfd"]["digest"])
        if (transition.get("script_path"), transition.get("script_digest"), transition.get("script_sealed_digest")) != expected_script:
            raise ValueError(f"shebang script identity mismatch at level {index}")
        if transition.get("script_exec_path") != current["source"]["exec_path"]:
            raise ValueError(f"shebang script exec path mismatch at level {index}")
        interpreter, optional = _read_source_shebang(validated[index]["physical"])
        if transition.get("interpreter_argument") != interpreter or transition.get("optional_argument") != optional:
            raise ValueError(f"shebang declaration mismatch at level {index}")
        expected_interpreter = (following["source"]["path"], following["source"]["digest"], following["memfd"]["digest"])
        if (transition.get("interpreter_path"), transition.get("interpreter_digest"), transition.get("interpreter_sealed_digest")) != expected_interpreter:
            raise ValueError(f"shebang interpreter identity mismatch at level {index}")
        effective_interpreter = interpreter
        runtime_arguments = []
        if interpreter == "/usr/bin/env":
            expected_path, expected_exec_path, runtime_arguments, expected_env = _env_runtime(
                optional, cwd, invocation["environment"],
                lambda selected: _resolve_mount_aware_executable(selected, invocation["cwd"], invocation["environment"], mapped_path),
            )
            effective_interpreter = expected_env["selected_runtime"]
            if transition.get("env_resolution") != expected_env:
                raise ValueError(f"env runtime evidence mismatch at level {index}")
            resolved = expected_path
        else:
            if transition.get("env_resolution") is not None:
                raise ValueError(f"unexpected env runtime evidence at level {index}")
            expected_exec_path = interpreter
            resolved = resolve_executable(str(mapped_path(interpreter)), cwd, invocation["environment"])
        if transition.get("effective_interpreter_argument") != effective_interpreter or transition.get("runtime_arguments") != runtime_arguments:
            raise ValueError(f"effective interpreter argv mismatch at level {index}")
        if transition.get("interpreter_exec_path") != following["source"]["exec_path"] or following["source"]["exec_path"] != expected_exec_path:
            raise ValueError(f"interpreter exec path mismatch at level {index}")
        following_physical = validated[index + 1]["physical"]
        if resolved != following_physical and not resolved.samefile(following_physical):
            raise ValueError(f"shebang interpreter path mismatch at level {index}")
        actual_argv = [effective_interpreter, *runtime_arguments, *([] if interpreter == "/usr/bin/env" else [optional] if optional is not None else []), current["source"]["exec_path"], *actual_argv[1:]]
    final = validated[-1]
    if final["image"]["kind"] != "elf":
        raise ValueError("shebang chain does not terminate in an ELF interpreter")
    inspection = inspect_elf_bytes(final["physical"].read_bytes(), final["image"]["source"]["path"])
    expected_environment, expected_loader = _origin_execution_environment(final["image"]["source"]["path"], invocation["environment"], inspection)
    expected_environment = dict(sorted(expected_environment.items()))
    if image.get("actual_environment") != expected_environment or image.get("actual_environment_digest") != canonical_digest(expected_environment):
        raise ValueError("sealed execution actual environment mismatch")
    if image.get("loader") != expected_loader:
        raise ValueError("sealed execution ORIGIN loader evidence mismatch")
    expected_final = {
        **final["reference"],
        "process_image_role": "shebang_interpreter" if chain else "executable",
    }
    if image.get("final_process_image") != expected_final:
        raise ValueError("sealed final process image mismatch")
    sealed_argv0 = image.get("actual_argv0_uses_sealed_descriptor")
    if not isinstance(sealed_argv0, bool):
        raise ValueError("sealed execution argv0 descriptor marker mismatch")
    if sealed_argv0:
        actual_argv[0] = final["image"]["memfd"]["descriptor_path"]
    if image.get("actual_argv") != actual_argv or image.get("actual_argv0") != actual_argv[0]:
        raise ValueError("sealed execution actual argv mismatch")
    if image.get("actual_executable") != final["image"]["memfd"]["descriptor_path"]:
        raise ValueError("sealed execution actual executable mismatch")
    return {**image, "validated_images": validated, "validated_final": final, "expected_final": expected_final}


def _validate_syscall_policy_evidence(invocation: dict[str, Any], terminal: dict[str, Any], mapped_path: Callable[[str], Path]) -> None:
    policy = invocation.get("syscall_policy")
    if not isinstance(policy, dict) or policy.get("schema") != SYSCALL_POLICY_SCHEMA:
        raise ValueError("invalid io_uring seccomp policy schema")
    expected_policy = _prepare_seccomp_policy()
    try:
        expected = expected_policy.evidence
    finally:
        expected_policy.release()
    library = policy.get("library")
    if not isinstance(library, dict) or not isinstance(library.get("path"), str) or not Path(library["path"]).is_absolute():
        raise ValueError("invalid libseccomp identity")
    library_path = mapped_path(library["path"])
    library_digest = _evidence_digest(library.get("digest"), "libseccomp digest")
    if file_digest(library_path) != library_digest or expected["library"]["digest"] != library_digest:
        raise ValueError("libseccomp path/digest mismatch")
    mount_mapped = library["path"] in getattr(mapped_path, "sealed_mount_sources", set()) or library["path"] in getattr(mapped_path, "sealed_mount_relocations", set())
    expected_library_path = mapped_path(expected["library"]["path"])
    if library_path.resolve(strict=True) != expected_library_path.resolve(strict=True):
        same_logical_path = library["path"] == expected["library"]["path"]
        if mount_mapped and not same_logical_path:
            try:
                same_logical_path = Path(library["path"]).resolve(strict=True) == Path(expected["library"]["path"]).resolve(strict=True)
            except OSError:
                pass
        if not mount_mapped or not same_logical_path:
            raise ValueError("libseccomp loaded path mismatch")
    expected["library"]["path"] = library["path"]
    expected["policy_digest"] = canonical_digest({key: value for key, value in expected.items() if key != "policy_digest"})
    if policy != expected:
        raise ValueError("io_uring seccomp policy descriptor mismatch")
    if policy["denied_syscalls"] != list(_IO_URING_SYSCALLS) or policy["denied_errno"] != errno.EPERM or policy["denial_action"] != "SCMP_ACT_ERRNO(EPERM)":
        raise ValueError("io_uring seccomp denial mismatch")
    observation = terminal.get("syscall_policy_observation")
    if not isinstance(observation, dict) or observation.get("schema") != "deepstream-rocm-seccomp-observation-v1":
        raise ValueError("invalid seccomp observation schema")
    if observation.get("verified") is not True or observation.get("policy_digest") != policy["policy_digest"]:
        raise ValueError("seccomp policy was not verified")
    expected_report = {
        "schema": "deepstream-rocm-seccomp-child-report-v1",
        "pid": terminal["process_id"],
        "policy_digest": policy["policy_digest"],
        "seccomp_mode": 2,
        "no_new_privs": 1,
    }
    if observation.get("child_report") != expected_report:
        raise ValueError("seccomp child report mismatch")
    status = observation.get("proc_status")
    if not isinstance(status, dict) or status.get("available") is not True or status.get("matches_policy") is not True:
        raise ValueError("missing process seccomp status evidence")
    if status.get("seccomp_mode") != 2 or status.get("no_new_privs") != 1:
        raise ValueError("process seccomp mode/no-new-privileges mismatch")
    filter_count = status.get("filter_count")
    if filter_count is not None:
        _evidence_integer(filter_count, "seccomp filter count", 1)


def _validate_process_image_observation(terminal: dict[str, Any], expected: dict[str, Any], expected_size: int, tracer: bool) -> None:
    observation = terminal.get("process_image_observation")
    if not isinstance(observation, dict) or observation.get("schema") != "deepstream-rocm-process-image-observation-v1":
        raise ValueError("invalid process image observation schema")
    process_id = terminal["process_id"]
    if observation.get("pid") != process_id or observation.get("proc_path") != f"/proc/{process_id}/exe":
        raise ValueError("process image observation PID mismatch")
    if observation.get("expected") != expected:
        raise ValueError("process image observation expected identity mismatch")
    available = observation.get("available")
    matches = observation.get("matches_expected")
    confirmed = observation.get("initial_image_confirmed")
    if available is False:
        if matches is not None or confirmed is not None or not isinstance(observation.get("error"), str):
            raise ValueError("invalid unavailable process image observation")
        return
    if available is not True or not isinstance(observation.get("observed"), dict):
        raise ValueError("invalid process image observation availability")
    observed = observation["observed"]
    _evidence_integer(observed.get("device"), "observed process image device")
    _evidence_integer(observed.get("inode"), "observed process image inode", 1)
    _evidence_integer(observed.get("size"), "observed process image size")
    _evidence_digest(observed.get("digest"), "observed process image digest")
    if not isinstance(observed.get("proc_link"), str) or not observed["proc_link"]:
        raise ValueError("invalid observed process image proc link")
    expected_observed = {
        "device": expected["sealed_device"],
        "inode": expected["sealed_inode"],
        "size": expected_size,
        "digest": expected["sealed_digest"],
        "proc_link": expected["proc_link"],
    }
    if matches is True:
        if observed != expected_observed or confirmed is not True:
            raise ValueError("confirmed process image observation mismatch")
        return
    if matches is not False or confirmed is not False or tracer or observed == expected_observed:
        raise ValueError("process image observation does not match the sealed launch image")


def _validate_activity_execution_identity(terminal: dict[str, Any], final_reference: dict[str, Any]) -> None:
    identity = terminal.get("activity_execution_identity")
    if not isinstance(identity, dict) or identity.get("schema") != "deepstream-rocm-activity-execution-identity-v1" or identity.get("observed") is not True:
        raise ValueError("missing activity sealed-exec identity")
    _evidence_integer(identity.get("pid"), "activity target PID", 1)
    if identity.get("descriptor_path") != final_reference["descriptor_path"] or identity.get("source_path") != final_reference["source_path"]:
        raise ValueError("activity final process image identity mismatch")


def _validate_sealed_exec_observation(
    observation: Any,
    image: dict[str, Any],
    actual_argv: list[str],
    pid: int,
    start_ticks: int,
    trace_path: Path,
    label: str,
) -> None:
    if not isinstance(observation, dict) or observation.get("schema") != "deepstream-rocm-workload-exec-observation-v1":
        raise ValueError(f"invalid {label} exec observation")
    if observation.get("pid") != pid or observation.get("process_start_ticks") != start_ticks:
        raise ValueError(f"{label} exec PID/generation mismatch")
    if observation.get("logical_exec_path") != image["images"][0]["source"]["exec_path"] or observation.get("logical_argv") != image["logical_argv"]:
        raise ValueError(f"{label} logical exec identity mismatch")
    if observation.get("actual_argv") != actual_argv:
        raise ValueError(f"{label} actual argv mismatch")
    final = image["validated_final"]
    reference = final["reference"]
    expected_process_image = {
        "schema": "deepstream-rocm-process-image-observation-v1",
        "pid": pid,
        "proc_path": f"/proc/{pid}/exe",
        "expected": reference,
        "available": True,
        "observed": {
            "device": reference["sealed_device"],
            "inode": reference["sealed_inode"],
            "size": final["image"]["memfd"]["size"],
            "digest": reference["sealed_digest"],
            "proc_link": reference["proc_link"],
        },
        "matches_expected": True,
    }
    if observation.get("process_image") != expected_process_image:
        raise ValueError(f"{label} final process image mismatch")
    if not _sealed_workload_exec_in_trace(trace_path, reference["descriptor_path"], pid):
        raise ValueError(f"{label} sealed exec is missing from the supervisor trace")


def _validate_target_process_observation(invocation: dict[str, Any], terminal: dict[str, Any], execution_image: dict[str, Any], mapped_path: Callable[[str], Path]) -> None:
    observation = terminal.get("target_process_observation")
    traced = invocation.get("activity_trace") is not None or invocation.get("execution_supervisor") is not None
    wrapped = invocation.get("workload_execution_image") is not None
    if not traced or wrapped:
        if observation is not None:
            raise ValueError("unexpected target process observation")
        return
    if not isinstance(observation, dict) or observation.get("schema") != TARGET_PROCESS_OBSERVATION_SCHEMA:
        raise ValueError("missing traced target process observation")
    pid = _evidence_integer(observation.get("pid"), "traced target PID", 1)
    start_ticks = _evidence_integer(observation.get("process_start_ticks"), "traced target process start ticks", 1)
    trace = invocation.get("activity_trace") or invocation["execution_supervisor"]
    trace_path = mapped_path(trace["path"])
    _validate_sealed_exec_observation(
        observation.get("exec_observation"), execution_image, execution_image["actual_argv"], pid, start_ticks, trace_path, "traced target",
    )
    exit_code = observation.get("exit_code")
    if not isinstance(exit_code, int) or isinstance(exit_code, bool) or exit_code != terminal["exit_code"]:
        raise ValueError("traced target wait status mismatch")
    if _workload_exit_status(str(trace_path), pid) != exit_code:
        raise ValueError("missing, duplicate, or forged traced target exit record")
    started = _evidence_integer(observation.get("started_monotonic_ns"), "traced target start", 1)
    exited = _evidence_integer(observation.get("exit_observed_monotonic_ns"), "traced target exit observation", 1)
    if not invocation["started_monotonic_ns"] <= exited <= terminal["ended_monotonic_ns"]:
        raise ValueError("traced target exit observation is outside the invocation interval")
    if started < invocation["started_monotonic_ns"] - PROCESS_START_TIME_TOLERANCE_NS:
        raise ValueError("traced target start predates the invocation")
    if started > exited + PROCESS_START_TIME_TOLERANCE_NS:
        raise ValueError("traced target start/exit ordering mismatch")
    activity_identity = terminal.get("activity_execution_identity")
    if activity_identity is not None and activity_identity.get("pid") != pid:
        raise ValueError("activity target/traced target PID mismatch")


def _validate_execution_supervision_observation(invocation: dict[str, Any], terminal: dict[str, Any], images: list[dict[str, Any]], required_source_path: str | None, required_exec_path: str | None, proc_image: dict[str, Any] | None, mapped_path: Callable[[str], Path], workload_required_source_path: str | None = None, workload_required_exec_path: str | None = None, workload_proc_image: dict[str, Any] | None = None, workload_scripted: bool = False, root_execution_image: dict[str, Any] | None = None) -> None:
    observation = terminal.get("execution_supervision_observation")
    if not isinstance(observation, dict) or observation.get("schema") != EXECUTION_SUPERVISOR_OBSERVATION_SCHEMA:
        raise ValueError("invalid script supervision observation schema")
    if observation.get("required_source_path") != required_source_path or observation.get("required_exec_path") != required_exec_path or observation.get("completed") is not True or observation.get("error") is not None:
        raise ValueError("script supervision did not complete")
    if observation.get("pending_repairs") != 0 or observation.get("open_event_limit") is not None or observation.get("timeout_ns") != EXECUTION_SUPERVISOR_TIMEOUT_NS:
        raise ValueError("script supervision limits or repairs mismatch")
    wrapped = invocation.get("workload_execution_image") is not None
    if wrapped:
        root_pid = _evidence_integer(observation.get("root_profiler_pid"), "root profiler PID", 1)
        workload_pid = _evidence_integer(observation.get("workload_pid"), "wrapped workload PID", 1)
        root_ticks = _evidence_integer(observation.get("root_profiler_process_start_ticks"), "root profiler process start ticks", 1)
        root_started = _evidence_integer(observation.get("root_profiler_started_monotonic_ns"), "root profiler start", 1)
        workload_ticks = _evidence_integer(observation.get("workload_process_start_ticks"), "wrapped workload process start ticks", 1)
        workload_started = _evidence_integer(observation.get("workload_started_monotonic_ns"), "wrapped workload start", 1)
        if root_execution_image is None:
            raise ValueError("missing root profiler execution image")
        root_argv = _sealed_workload_launch_argv(root_execution_image, invocation["workload_execution_image"])
        _validate_sealed_exec_observation(
            observation.get("root_profiler_exec_observation"), root_execution_image, root_argv, root_pid, root_ticks,
            mapped_path(invocation["execution_supervisor"]["path"]), "root profiler",
        )
        activity_identity = terminal.get("activity_execution_identity")
        if activity_identity is not None and activity_identity.get("pid") != root_pid:
            raise ValueError("activity target/root profiler PID mismatch")
        root_exit = observation.get("root_profiler_exit_code")
        workload_exit = observation.get("workload_exit_code")
        if any(not isinstance(value, int) or isinstance(value, bool) for value in (root_exit, workload_exit)):
            raise ValueError("invalid independent profiler/workload exit status")
        if root_pid == workload_pid and (root_ticks != workload_ticks or root_exit != workload_exit):
            raise ValueError("shared exec-style profiler/workload lifecycle mismatch")
        if root_exit != terminal["exit_code"]:
            raise ValueError("root profiler wait status does not match the execution result")
        trace_path = str(mapped_path(invocation["execution_supervisor"]["path"]))
        if _workload_exit_status(trace_path, root_pid) != root_exit:
            raise ValueError("missing or forged root profiler exit record")
        if _workload_exit_status(trace_path, workload_pid) != workload_exit:
            raise ValueError("missing or forged wrapped workload exit record")
        exec_observation = terminal.get("workload_exec_observation") or {}
        if exec_observation.get("pid") != workload_pid or exec_observation.get("process_start_ticks") != workload_ticks:
            raise ValueError("wrapped workload generation does not match its exec observation")
        root_exit_observed = _evidence_integer(observation.get("root_profiler_exit_observed_monotonic_ns"), "root profiler exit observation", 1)
        workload_exit_observed = _evidence_integer(observation.get("workload_exit_observed_monotonic_ns"), "wrapped workload exit observation", 1)
        for started, exited, label in (
            (root_started, root_exit_observed, "root profiler"),
            (workload_started, workload_exit_observed, "wrapped workload"),
        ):
            if not invocation["started_monotonic_ns"] <= exited <= terminal["ended_monotonic_ns"]:
                raise ValueError(f"{label} exit observation is outside the invocation interval")
            if started < invocation["started_monotonic_ns"] - PROCESS_START_TIME_TOLERANCE_NS:
                raise ValueError(f"{label} start predates the invocation")
            if started > exited + PROCESS_START_TIME_TOLERANCE_NS:
                raise ValueError(f"{label} start follows its observed exit")
    elif any(observation.get(field) is not None for field in (
        "root_profiler_pid", "root_profiler_process_start_ticks", "root_profiler_started_monotonic_ns",
        "root_profiler_exit_code", "root_profiler_exit_observed_monotonic_ns", "root_profiler_exec_observation",
    )):
        raise ValueError("unexpected root profiler lifecycle evidence")
    redirects = observation.get("redirects")
    if not isinstance(redirects, list) or (required_source_path is not None or workload_required_source_path is not None) and not redirects:
        raise ValueError("script supervision has no sealed-read redirect")
    by_source = {image["source_path"]: image for image in images}
    required_observed = required_source_path is None and required_exec_path is None
    workload_required_observed = workload_required_source_path is None and workload_required_exec_path is None
    for redirect in redirects:
        if not isinstance(redirect, dict) or redirect.get("source_path") not in by_source:
            raise ValueError("invalid script supervision redirect")
        image = by_source[redirect["source_path"]]
        if redirect.get("exec_path") != image["exec_path"]:
            raise ValueError("script supervision redirect exec path mismatch")
        if redirect.get("matched_path") not in {image["exec_path"], image["source_path"]}:
            raise ValueError("script supervision matched path mismatch")
        if redirect.get("descriptor_path") != image["descriptor_path"] or redirect.get("sealed_digest") != image["sealed_digest"]:
            raise ValueError("script supervision redirect image mismatch")
        if redirect.get("syscall") not in EXECUTION_SUPERVISOR_SYSCALLS[os.uname().machine.lower()]:
            raise ValueError("script supervision redirect syscall mismatch")
        _evidence_integer(redirect.get("pid"), "script supervision redirect PID", 1)
        _evidence_integer(redirect.get("fd"), "script supervision redirect fd")
        if redirect.get("fd") == int(image["descriptor_path"].rsplit("/", 1)[1]):
            raise ValueError("script supervision reused the inherited memfd instead of a new open")
        if (redirect.get("device"), redirect.get("inode")) != (image["sealed_device"], image["sealed_inode"]):
            raise ValueError("script supervision sealed descriptor identity mismatch")
        if redirect.get("original_path_restored") is not True:
            raise ValueError("script supervision did not restore the original path")
        required_observed = required_observed or (redirect["source_path"] == required_source_path and redirect["exec_path"] == required_exec_path)
        workload_required_observed = workload_required_observed or (redirect["source_path"] == workload_required_source_path and redirect["exec_path"] == workload_required_exec_path)
    if not required_observed or not workload_required_observed:
        raise ValueError("script supervision missed the required initial read")
    rewrites = observation.get("proc_exe_rewrites")
    proc_images = [image for image in (proc_image, workload_proc_image) if image is not None]
    if not isinstance(rewrites, list) or not proc_images and rewrites:
        raise ValueError("invalid proc-exe rewrite evidence")
    readlink_syscalls = {entry[0] for entry in EXECUTION_SUPERVISOR_READLINK_SYSCALLS[os.uname().machine.lower()].values()}
    for rewrite in rewrites:
        if not isinstance(rewrite, dict):
            raise ValueError("proc-exe rewrite image mismatch")
        candidates = [image for image in proc_images if rewrite.get("source_path") == image["source_path"]]
        if len(candidates) != 1:
            raise ValueError("proc-exe rewrite image mismatch")
        rewrite_image = candidates[0]
        if rewrite.get("sealed_proc_link") != rewrite_image["proc_link"] or rewrite.get("original_path_restored") is not True:
            raise ValueError("proc-exe rewrite restoration mismatch")
        if rewrite.get("syscall") not in readlink_syscalls:
            raise ValueError("proc-exe rewrite syscall mismatch")
        _evidence_integer(rewrite.get("pid"), "proc-exe rewrite PID", 1)
        returned_length = _evidence_integer(rewrite.get("returned_length"), "proc-exe rewrite length")
        if returned_length > len(rewrite_image["source_path"].encode()):
            raise ValueError("proc-exe rewrite return length mismatch")
    supervisor = invocation["execution_supervisor"]
    handoff = observation.get("handoff")
    handoff_chain = observation.get("handoff_chain")
    if not isinstance(handoff_chain, list) or any(not isinstance(record, dict) for record in handoff_chain):
        raise ValueError("invalid execution supervision handoff chain")
    if required_source_path is None:
        if handoff is not None or handoff_chain:
            raise ValueError("unexpected execution supervision handoff")
    else:
        if not isinstance(handoff, dict) or handoff.get("completed") is not True:
            raise ValueError("script supervision handoff did not complete")
        records = [*handoff_chain, handoff]
        attached = handoff.get("attached")
        if attached is False:
            if handoff_chain:
                raise ValueError("chained tracer handoff cannot use original-tracer completion")
            if handoff.get("previous_process_id") != terminal["process_id"] or handoff.get("process_id") != terminal["process_id"]:
                raise ValueError("original-tracer completion PID mismatch")
            if handoff.get("stopped_pids") != [] or handoff.get("argv") != [] or handoff.get("trace_append") is not False:
                raise ValueError("invalid original-tracer completion evidence")
            if handoff.get("workload_exit_code") != observation.get("workload_exit_code"):
                raise ValueError("original-tracer workload exit status mismatch")
        elif attached is True:
            if workload_scripted:
                if len(records) < 2:
                    raise ValueError("wrapped workload lacks an exec-time open-supervision handoff")
                open_supervision = [False, True, *([False] * (len(records) - 2))]
            else:
                open_supervision = [False] * len(records)
            for index, record in enumerate(records):
                if record.get("completed") is not True or record.get("attached") is not True or record.get("trace_append") is not True:
                    raise ValueError("script supervision handoff chain is incomplete")
                _evidence_integer(record.get("previous_process_id"), "script supervision previous tracer PID", 1)
                _evidence_integer(record.get("process_id"), "script supervision attached tracer PID", 1)
                if index + 1 < len(records) and record.get("process_id") != records[index + 1].get("previous_process_id"):
                    raise ValueError("script supervision handoff chain PID mismatch")
                stopped = record.get("stopped_pids")
                if not isinstance(stopped, list) or not stopped or len(stopped) != len(set(stopped)):
                    raise ValueError("script supervision stopped PID census mismatch")
                for pid in stopped:
                    _evidence_integer(pid, "script supervision stopped PID", 1)
                expected_argv = _attached_tracer_arguments(
                    supervisor["tool_path"], supervisor["path"], invocation.get("activity_trace") is not None,
                    bool(proc_images), open_supervision[index], stopped,
                )
                if record.get("argv") != expected_argv:
                    raise ValueError("script supervision attached tracer argv mismatch")
            if handoff.get("process_id") != terminal["process_id"]:
                raise ValueError("script supervision final tracer PID mismatch")
            if wrapped:
                stopped_pids = {pid for record in records for pid in record.get("stopped_pids", [])}
                if root_pid not in stopped_pids or workload_scripted and observation.get("workload_pid") not in handoff.get("stopped_pids", []):
                    raise ValueError("script supervision profiler/workload handoff identity mismatch")
            elif observation.get("workload_pid") not in handoff.get("stopped_pids", []) or observation.get("workload_exit_code") != terminal["exit_code"]:
                raise ValueError("script supervision workload identity or exit status mismatch")
        else:
            raise ValueError("missing execution supervision attachment state")
    expected_rewrites = sum(
        _proc_exe_trace_events(str(mapped_path(supervisor["path"])), image["proc_link"], image["source_path"])
        for image in proc_images
    )
    if expected_rewrites != len(rewrites):
        raise ValueError("proc-exe trace/rewrite census mismatch")
    if file_digest(mapped_path(supervisor["path"])) != terminal.get("execution_supervisor_trace_digest"):
        raise ValueError("script supervisor trace digest mismatch")


def _sealed_workload_exec_in_trace(path: Path, descriptor_path: str, pid: int) -> bool:
    pending = False
    for original_line in path.read_text().splitlines():
        prefix = re.match(r"^\[pid\s+(\d+)\]\s+(.+)$", original_line)
        line = f"{prefix.group(1)} {prefix.group(2)}" if prefix else original_line
        unfinished = re.match(r'^(\d+)\s+execve\("((?:\\.|[^"\\])*)".*<unfinished \.\.\.>$', line)
        if unfinished is not None and int(unfinished.group(1)) == pid:
            pending = _trace_string(unfinished.group(2)) == descriptor_path
            continue
        resumed = re.match(r"^(\d+)\s+<\.\.\.\s+execve\s+resumed>.*\s+=\s+(-?\d+)(?:\s+\(.*\))?$", line)
        if resumed is not None and int(resumed.group(1)) == pid:
            if pending and resumed.group(2) == "0":
                return True
            pending = False
            continue
        complete = re.match(r'^(\d+)\s+execve\("((?:\\.|[^"\\])*)".*\)\s+=\s+(-?\d+)(?:\s+\(.*\))?$', line)
        if complete is not None and int(complete.group(1)) == pid and _trace_string(complete.group(2)) == descriptor_path and complete.group(3) == "0":
            return True
    return False


def _validate_workload_exec_observation(invocation: dict[str, Any], terminal: dict[str, Any], workload_image: dict[str, Any] | None, mapped_path: Callable[[str], Path]) -> None:
    observation = terminal.get("workload_exec_observation")
    digest = terminal.get("workload_exec_observation_digest")
    if workload_image is None:
        if observation is not None or digest is not None:
            raise ValueError("unexpected wrapped workload exec observation")
        return
    if not isinstance(observation, dict) or observation.get("schema") != "deepstream-rocm-workload-exec-observation-v1":
        raise ValueError("invalid wrapped workload exec observation schema")
    path = invocation.get("workload_exec_observation_path")
    if not isinstance(path, str) or not Path(path).is_absolute() or digest is None:
        raise ValueError("invalid wrapped workload exec observation reference")
    if _load_json(mapped_path(path), digest, "wrapped workload exec observation") != observation:
        raise ValueError("wrapped workload exec observation content mismatch")
    pid = _evidence_integer(observation.get("pid"), "wrapped workload exec PID", 1)
    _evidence_integer(observation.get("process_start_ticks"), "wrapped workload process start ticks", 1)
    if observation.get("logical_exec_path") != workload_image["images"][0]["source"]["exec_path"] or observation.get("logical_argv") != workload_image["logical_argv"]:
        raise ValueError("wrapped workload logical exec identity mismatch")
    if observation.get("actual_argv") != workload_image["actual_argv"]:
        raise ValueError("wrapped workload actual argv mismatch")
    final = workload_image["validated_final"]
    reference = final["reference"]
    expected_process_image = {
        "schema": "deepstream-rocm-process-image-observation-v1",
        "pid": pid,
        "proc_path": f"/proc/{pid}/exe",
        "expected": reference,
        "available": True,
        "observed": {
            "device": reference["sealed_device"],
            "inode": reference["sealed_inode"],
            "size": final["image"]["memfd"]["size"],
            "digest": reference["sealed_digest"],
            "proc_link": reference["proc_link"],
        },
        "matches_expected": True,
    }
    if observation.get("process_image") != expected_process_image:
        raise ValueError("wrapped workload final process image mismatch")
    supervisor = invocation["execution_supervisor"]
    if not _sealed_workload_exec_in_trace(mapped_path(supervisor["path"]), reference["descriptor_path"], pid):
        raise ValueError("wrapped workload sealed exec is missing from the supervisor trace")
    if workload_image["shebang_chain"]:
        required_source = workload_image["images"][-2]["source"]["path"]
        required_exec = workload_image["images"][-2]["source"]["exec_path"]
        redirects = terminal["execution_supervision_observation"]["redirects"]
        if not any(redirect["pid"] == pid and redirect["source_path"] == required_source and redirect["exec_path"] == required_exec for redirect in redirects):
            raise ValueError("wrapped workload sealed script read PID mismatch")


def validate_execution_record(
    record: dict[str, Any],
    *,
    acceptance_run_id: str,
    expected_execution_id: str | None = None,
    parent_execution_id: str | None = None,
    require_success: bool = True,
    path_mappings: dict[str, str] | None = None,
    mounts: list[dict[str, Any]] | None = None,
    mount_copy_relocation: bool = False,
) -> dict[str, Any]:
    execution_id = record["execution_id"]
    for key in ("invocation_path", "terminal_path"):
        if not Path(record[key]).is_absolute():
            raise ValueError(f"relative execution {key} for {execution_id}")
    if not isinstance(acceptance_run_id, str) or not acceptance_run_id:
        raise ValueError("expected acceptance_run_id must be a nonempty string")
    if expected_execution_id is not None and execution_id != expected_execution_id:
        raise ValueError(f"unexpected execution identity {execution_id}")
    if record["acceptance_run_id"] != acceptance_run_id:
        raise ValueError(f"execution acceptance identity mismatch for {execution_id}")
    if record["parent_execution_id"] != parent_execution_id:
        raise ValueError(f"execution parent mismatch for {execution_id}")
    for prefix, target in (path_mappings or {}).items():
        for value in (prefix, target):
            if not isinstance(value, str) or not value:
                raise ValueError(f"invalid execution path mapping: {prefix!r} -> {target!r}")
            path = Path(value)
            if path.as_posix() != value or not path.is_absolute() or value == "/" or ".." in path.parts:
                raise ValueError(f"invalid execution path mapping: {prefix!r} -> {target!r}")

    def mapped_path(value: str) -> Path:
        for prefix, target in sorted((path_mappings or {}).items(), key=lambda item: len(item[0]), reverse=True):
            if value == prefix or value.startswith(prefix.rstrip("/") + "/"):
                return Path(target) / value.removeprefix(prefix).lstrip("/")
        return Path(value)

    invocation = _load_json(mapped_path(record["invocation_path"]), record["invocation_digest"], "execution invocation")
    terminal = _load_json(mapped_path(record["terminal_path"]), record["terminal_digest"], "execution terminal")
    common_fields = (
        "schema_version", "execution_id", "acceptance_run_id", "parent_execution_id",
        "execution_backend", "image_manifest_digest", "image_config_digest",
        "source_commit", "source_tree_digest", "runner_path", "runner_digest",
        "argv", "command", "executable_path", "executable_digest", "cwd",
        "execution_image", "workload_execution_image", "workload_exec_observation_path", "syscall_policy", "launch_argv", "launch_executable", "launch_image_descriptors",
        "launch_environment", "launch_environment_digest",
        "environment", "environment_digest", "container_command", "container_argv",
        "container_environment", "container_working_dir", "container_user",
        "runtime_identity", "namespace_evidence", "mounts", "devices",
        "stdout_path", "stderr_path", "started_wall_ns", "started_monotonic_ns",
        "activity_trace", "execution_supervisor",
    )
    if any(invocation.get(field) != terminal.get(field) for field in common_fields):
        raise ValueError(f"invocation/terminal identity mismatch for {execution_id}")
    if invocation["schema_version"] != EXECUTION_SCHEMA_VERSION:
        raise ValueError(f"unsupported execution schema version for {execution_id}: {invocation['schema_version']!r}")
    if invocation["record_type"] != "invocation" or terminal["record_type"] != "terminal":
        raise ValueError(f"invalid execution record types for {execution_id}")
    if invocation.get("recorded_before_spawn") is not True:
        raise ValueError(f"invocation was not captured before spawn for {execution_id}")
    for label, envelope in (("invocation", invocation), ("terminal", terminal)):
        if envelope["execution_id"] != execution_id:
            raise ValueError(f"physical {label} execution identity mismatch for {execution_id}")
        if expected_execution_id is not None and envelope["execution_id"] != expected_execution_id:
            raise ValueError(f"physical {label} expected execution identity mismatch for {execution_id}")
        if envelope["acceptance_run_id"] != acceptance_run_id:
            raise ValueError(f"physical {label} acceptance identity mismatch for {execution_id}")
        if envelope["parent_execution_id"] != record["parent_execution_id"] or envelope["parent_execution_id"] != parent_execution_id:
            raise ValueError(f"physical {label} parent mismatch for {execution_id}")
    for key in ("cwd", "stdout_path", "stderr_path"):
        if not Path(invocation[key]).is_absolute():
            raise ValueError(f"relative execution {key} for {execution_id}")
    if invocation["execution_backend"] not in {"host", "oci"}:
        raise ValueError(f"invalid execution backend for {execution_id}")
    if invocation["execution_backend"] == "oci" and (not invocation["image_manifest_digest"] or not invocation["image_config_digest"]):
        raise ValueError(f"missing OCI execution identities for {execution_id}")
    if invocation["execution_backend"] == "host" and (invocation["image_manifest_digest"] is not None or invocation["image_config_digest"] is not None):
        raise ValueError(f"host execution carries OCI identities for {execution_id}")
    if invocation["execution_backend"] == "host" and any(name in {*invocation["environment"], *invocation["launch_environment"]} for name in ("LD_PRELOAD", "LD_AUDIT")):
        raise ValueError(f"host execution uses a loader hook for {execution_id}")
    mapped_path = _mount_aware_execution_paths(invocation, path_mappings, mapped_path, mounts, mount_copy_relocation)
    runner_path = mapped_path(invocation["runner_path"])
    if file_digest(runner_path) != invocation["runner_digest"]:
        raise ValueError(f"execution runner digest mismatch for {execution_id}")
    if not invocation["argv"] or invocation["command"] != shlex.join(invocation["argv"]):
        raise ValueError(f"execution argv mismatch for {execution_id}")
    executable = invocation["argv"][0]
    resolved, _ = _resolve_mount_aware_executable(executable, invocation["cwd"], invocation["environment"], mapped_path)
    captured = mapped_path(invocation["executable_path"])
    if resolved != captured and not resolved.samefile(captured):
        raise ValueError(f"resolved executable path mismatch for {execution_id}: {resolved} != {captured}")
    if file_digest(resolved) != invocation["executable_digest"]:
        raise ValueError(f"resolved executable identity mismatch for {execution_id}")
    if not Path(invocation["executable_path"]).is_absolute():
        raise ValueError(f"resolved executable path mismatch for {execution_id}")
    execution_image = _validate_execution_image_evidence(invocation, mapped_path)
    final = execution_image["validated_final"]
    final_reference = final["reference"]
    expected_root_reference = final_reference
    expected_root_size = final["image"]["memfd"]["size"]
    target_descriptors = [entry["fd"] for entry in execution_image["validated_images"]]
    workload_execution_image = None
    workload_image_record = invocation.get("workload_execution_image")
    if workload_image_record is not None:
        if not isinstance(workload_image_record, dict):
            raise ValueError(f"invalid wrapped workload execution image for {execution_id}")
        workload_records = workload_image_record.get("images")
        workload_root = workload_records[0] if isinstance(workload_records, list) and workload_records and isinstance(workload_records[0], dict) else {}
        workload_source = workload_root.get("source", {})
        if not isinstance(workload_source, dict):
            workload_source = {}
        workload_invocation = {
            **invocation,
            "argv": workload_image_record.get("logical_argv"),
            "executable_path": workload_source.get("path"),
            "executable_digest": workload_source.get("digest"),
            "execution_image": workload_image_record,
        }
        workload_execution_image = _validate_execution_image_evidence(workload_invocation, mapped_path)
        target_descriptors.extend(entry["fd"] for entry in workload_execution_image["validated_images"])
        if invocation.get("workload_exec_observation_path") is None:
            raise ValueError(f"missing wrapped workload observation path for {execution_id}")
        target_arguments = _sealed_workload_launch_argv(execution_image, workload_execution_image)
    else:
        if invocation.get("workload_exec_observation_path") is not None:
            raise ValueError(f"unexpected wrapped workload observation path for {execution_id}")
        target_arguments = execution_image["actual_argv"]
    trace = invocation.get("activity_trace")
    execution_supervisor = invocation.get("execution_supervisor")
    supervisor_validated = None
    scripted = bool(execution_image["shebang_chain"])
    workload_scripted = workload_execution_image is not None and bool(workload_execution_image["shebang_chain"])
    proc_supervised = execution_image["loader"]["origin_rewritten"]
    workload_proc_supervised = workload_execution_image is not None and workload_execution_image["loader"]["origin_rewritten"]
    if not scripted and not proc_supervised and workload_execution_image is None and execution_supervisor is not None:
        raise ValueError(f"unexpected execution supervisor for {execution_id}")
    if scripted or proc_supervised or workload_execution_image is not None:
        if not isinstance(execution_supervisor, dict) or execution_supervisor.get("schema") != EXECUTION_SUPERVISOR_SCHEMA:
            raise ValueError(f"invalid script supervisor schema for {execution_id}")
        if execution_supervisor.get("mechanism") != "sealed-strace-delayed-open-readlink-proc-mem-rewrite-restore":
            raise ValueError(f"invalid script supervision mechanism for {execution_id}")
        supervisor_validated = _validate_sealed_image(execution_supervisor.get("tool_sealed_image"), mapped_path, "script supervisor", "activity_tracer", "elf")
        supervisor_record = supervisor_validated["image"]
        if execution_supervisor.get("tool_path") != supervisor_record["source"]["path"] or execution_supervisor.get("tool_digest") != supervisor_record["source"]["digest"]:
            raise ValueError(f"script supervisor tool identity mismatch for {execution_id}")
        expected_tool_environment, expected_tool_loader = _origin_execution_environment(
            supervisor_record["source"]["path"], invocation["environment"], inspect_elf_bytes(supervisor_validated["physical"].read_bytes(), supervisor_record["source"]["path"]),
        )
        expected_tool_environment = dict(sorted(expected_tool_environment.items()))
        if execution_supervisor.get("tool_environment") != expected_tool_environment or execution_supervisor.get("tool_loader") != expected_tool_loader:
            raise ValueError(f"script supervisor environment mismatch for {execution_id}")
        if execution_supervisor.get("target_environment") != execution_image["actual_environment"]:
            raise ValueError(f"script supervisor target environment mismatch for {execution_id}")
        expected_scripts = [entry["reference"] for entry in execution_image["validated_images"][:-1]] if scripted else []
        if workload_scripted:
            expected_scripts.extend(entry["reference"] for entry in workload_execution_image["validated_images"][:-1])
        required_source_path = execution_image["images"][-2]["source"]["path"] if scripted else None
        if execution_supervisor.get("scripts") != expected_scripts or execution_supervisor.get("required_source_path") != required_source_path:
            raise ValueError(f"script supervisor image chain mismatch for {execution_id}")
        expected_exec_path = execution_image["images"][-2]["source"]["exec_path"] if scripted else None
        if execution_supervisor.get("required_exec_path") != expected_exec_path:
            raise ValueError(f"script supervisor required exec path mismatch for {execution_id}")
        workload_required_source = workload_execution_image["images"][-2]["source"]["path"] if workload_scripted else None
        workload_required_exec = workload_execution_image["images"][-2]["source"]["exec_path"] if workload_scripted else None
        if execution_supervisor.get("workload_required_source_path") != workload_required_source or execution_supervisor.get("workload_required_exec_path") != workload_required_exec:
            raise ValueError(f"wrapped workload supervisor image chain mismatch for {execution_id}")
        expected_proc_image = final_reference if proc_supervised else None
        expected_workload_proc_image = workload_execution_image["expected_final"] if workload_proc_supervised else None
        if execution_supervisor.get("proc_image") != expected_proc_image or execution_supervisor.get("workload_proc_image") != expected_workload_proc_image:
            raise ValueError(f"execution supervisor proc image mismatch for {execution_id}")
        expected_handoff_mechanism = "stop-tree-append-attached-tracer-or-original-completion" if scripted else None
        if execution_supervisor.get("handoff_required") is not scripted or execution_supervisor.get("handoff_mechanism") != expected_handoff_mechanism:
            raise ValueError(f"execution supervisor handoff descriptor mismatch for {execution_id}")
        for proc_reference in (expected_proc_image, expected_workload_proc_image):
            if proc_reference is not None and len(proc_reference["proc_link"].encode()) != len(proc_reference["source_path"].encode()):
                raise ValueError(f"execution supervisor proc-exe path length mismatch for {execution_id}")
        if execution_supervisor.get("delay_enter_us") != EXECUTION_SUPERVISOR_DELAY_US or execution_supervisor.get("delay_exit_us") != EXECUTION_SUPERVISOR_DELAY_US:
            raise ValueError(f"script supervisor delay mismatch for {execution_id}")
        if execution_supervisor.get("readlink_delay_enter_us") != EXECUTION_SUPERVISOR_READLINK_DELAY_US or execution_supervisor.get("readlink_delay_exit_us") != EXECUTION_SUPERVISOR_READLINK_DELAY_US:
            raise ValueError(f"script supervisor readlink delay mismatch for {execution_id}")
        if execution_supervisor.get("exec_delay_us") != EXECUTION_SUPERVISOR_EXEC_DELAY_US:
            raise ValueError(f"script supervisor exec delay mismatch for {execution_id}")
        if execution_supervisor.get("open_event_limit") is not None or execution_supervisor.get("timeout_ns") != EXECUTION_SUPERVISOR_TIMEOUT_NS:
            raise ValueError(f"script supervisor limits mismatch for {execution_id}")
        if not isinstance(execution_supervisor.get("path"), str) or not Path(execution_supervisor["path"]).is_absolute():
            raise ValueError(f"invalid script supervisor trace path for {execution_id}")
        target_library_path = execution_image["actual_environment"].get("LD_LIBRARY_PATH")
        expected_supervisor_argv = [
            execution_supervisor["tool_path"], "-f", "-q", "-s", "4096",
            "-e", f"trace={ACTIVITY_TRACE_SYSCALLS if trace is not None else 'open,openat,openat2,readlink,readlinkat,process'}",
        ]
        expected_supervisor_argv.extend(_exec_injection_arguments())
        if scripted or workload_scripted:
            expected_supervisor_argv.extend(_script_injection_arguments())
        if proc_supervised or workload_proc_supervised:
            expected_supervisor_argv.extend(_proc_readlink_injection_arguments())
        expected_supervisor_argv.extend([
            "-o", execution_supervisor["path"], "-E", f"LD_LIBRARY_PATH={target_library_path}" if target_library_path is not None else "LD_LIBRARY_PATH",
            f"--argv0={execution_image['actual_argv0']}", "--", execution_image["actual_executable"], *target_arguments[1:],
        ])
        if execution_supervisor.get("argv") != expected_supervisor_argv:
            raise ValueError(f"script supervisor argv mismatch for {execution_id}")
        if trace is None:
            launch_descriptors = [*target_descriptors, supervisor_validated["fd"]]
            if len(launch_descriptors) != len(set(launch_descriptors)) or invocation["launch_image_descriptors"] != launch_descriptors:
                raise ValueError(f"script supervisor launch descriptor census mismatch for {execution_id}")
            if invocation["launch_executable"] != supervisor_record["memfd"]["descriptor_path"] or invocation["launch_argv"] != expected_supervisor_argv:
                raise ValueError(f"script supervisor launch mismatch for {execution_id}")
            if invocation["launch_environment"] != expected_tool_environment or invocation["launch_environment_digest"] != canonical_digest(expected_tool_environment):
                raise ValueError(f"script supervisor root environment mismatch for {execution_id}")
        expected_root_reference = supervisor_validated["reference"]
        expected_root_size = supervisor_record["memfd"]["size"]
    elif terminal.get("execution_supervision_observation") is not None or terminal.get("execution_supervisor_trace_digest") is not None:
        raise ValueError(f"unexpected script supervision evidence for {execution_id}")
    tracer_validated = supervisor_validated
    if trace is not None:
        if not isinstance(trace, dict) or trace.get("schema") != ACTIVITY_TRACE_SCHEMA:
            raise ValueError(f"invalid activity trace identity for {execution_id}")
        if tracer_validated is None:
            tracer_validated = _validate_sealed_image(trace.get("tool_sealed_image"), mapped_path, "activity tracer", "activity_tracer", "elf")
        elif trace.get("tool_sealed_image") != tracer_validated["image"]:
            raise ValueError(f"activity/script supervisor tracer mismatch for {execution_id}")
        tracer_record = tracer_validated["image"]
        if trace.get("tool_path") != tracer_record["source"]["path"] or trace.get("tool_digest") != tracer_record["source"]["digest"]:
            raise ValueError(f"activity tracer identity mismatch for {execution_id}")
        if not isinstance(trace.get("path"), str) or not Path(trace["path"]).is_absolute():
            raise ValueError(f"invalid activity trace path for {execution_id}")
        trace_path = mapped_path(trace["path"])
        target_library_path = execution_image["actual_environment"].get("LD_LIBRARY_PATH")
        expected_trace_argv = [trace["tool_path"], "-f", "-q", "-s", "4096", "-e", f"trace={ACTIVITY_TRACE_SYSCALLS}"]
        expected_trace_argv.extend(_exec_injection_arguments())
        if scripted or workload_scripted:
            expected_trace_argv.extend(_script_injection_arguments())
        if proc_supervised or workload_proc_supervised:
            expected_trace_argv.extend(_proc_readlink_injection_arguments())
        expected_trace_argv.extend([
            "-o", trace["path"], "-E", f"LD_LIBRARY_PATH={target_library_path}" if target_library_path is not None else "LD_LIBRARY_PATH",
            f"--argv0={execution_image['actual_argv0']}", "--", execution_image["actual_executable"], *target_arguments[1:],
        ])
        if trace.get("argv") != expected_trace_argv:
            raise ValueError(f"activity trace argv mismatch for {execution_id}")
        if execution_supervisor is not None and (trace["argv"] != execution_supervisor["argv"] or trace["path"] != execution_supervisor["path"]):
            raise ValueError(f"activity/script supervisor launch mismatch for {execution_id}")
        if trace.get("logical_target_argv") != invocation["argv"] or trace.get("target_argv") != target_arguments:
            raise ValueError(f"activity logical/actual target argv mismatch for {execution_id}")
        if trace.get("target_executable") != execution_image["actual_executable"] or trace.get("target_argv0_override") != execution_image["actual_argv0"]:
            raise ValueError(f"activity target launch mismatch for {execution_id}")
        if trace.get("target_final_process_image") != final_reference:
            raise ValueError(f"activity target final image mismatch for {execution_id}")
        expected_tool_environment, expected_tool_loader = _origin_execution_environment(
            tracer_record["source"]["path"], invocation["environment"], inspect_elf_bytes(tracer_validated["physical"].read_bytes(), tracer_record["source"]["path"]),
        )
        expected_tool_environment = dict(sorted(expected_tool_environment.items()))
        if trace.get("target_environment") != execution_image["actual_environment"]:
            raise ValueError(f"activity target environment mismatch for {execution_id}")
        if trace.get("tool_environment") != expected_tool_environment or trace.get("tool_loader") != expected_tool_loader:
            raise ValueError(f"activity tracer environment mismatch for {execution_id}")
        if invocation["launch_environment"] != expected_tool_environment or invocation["launch_environment_digest"] != canonical_digest(expected_tool_environment):
            raise ValueError(f"activity root environment mismatch for {execution_id}")
        launch_descriptors = [*target_descriptors, tracer_validated["fd"]]
        if len(launch_descriptors) != len(set(launch_descriptors)) or invocation["launch_image_descriptors"] != launch_descriptors:
            raise ValueError(f"activity launch descriptor census mismatch for {execution_id}")
        if invocation["launch_executable"] != tracer_record["memfd"]["descriptor_path"] or invocation["launch_argv"] != expected_trace_argv:
            raise ValueError(f"activity root launch mismatch for {execution_id}")
        expected_inherited = {
            "0": {"path": "/dev/null", "directory": False, "cloexec": False},
            "1": {"path": invocation["stdout_path"], "directory": False, "cloexec": False},
            "2": {"path": invocation["stderr_path"], "directory": False, "cloexec": False},
        }
        for entry in [
            *execution_image["validated_images"],
            *(workload_execution_image["validated_images"] if workload_execution_image is not None else []),
            tracer_validated,
        ]:
            record_image = entry["image"]
            expected_inherited[str(entry["fd"])] = {
                "path": record_image["source"]["path"],
                "directory": False,
                "cloexec": False,
                "sealed_digest": record_image["memfd"]["digest"],
                "sealed_device": record_image["memfd"]["device"],
                "sealed_inode": record_image["memfd"]["inode"],
                "descriptor_path": record_image["memfd"]["descriptor_path"],
                "proc_link": record_image["memfd"]["proc_link"],
            }
        if trace.get("inherited_descriptors") != expected_inherited:
            raise ValueError(f"activity inherited descriptor mismatch for {execution_id}")
        if file_digest(trace_path) != terminal.get("activity_trace_digest"):
            raise ValueError(f"activity trace digest mismatch for {execution_id}")
        expected_root_reference = tracer_validated["reference"]
        expected_root_size = tracer_record["memfd"]["size"]
    elif execution_supervisor is None:
        if invocation["launch_image_descriptors"] != target_descriptors:
            raise ValueError(f"direct launch descriptor census mismatch for {execution_id}")
        if invocation["launch_executable"] != execution_image["actual_executable"] or invocation["launch_argv"] != execution_image["actual_argv"]:
            raise ValueError(f"direct sealed launch mismatch for {execution_id}")
        if invocation["launch_environment"] != execution_image["actual_environment"] or invocation["launch_environment_digest"] != execution_image["actual_environment_digest"]:
            raise ValueError(f"direct sealed environment mismatch for {execution_id}")
    if trace is None and (terminal.get("activity_trace_digest") is not None or terminal.get("activity_execution_identity") is not None):
        raise ValueError(f"unexpected activity evidence for {execution_id}")
    if invocation["environment_digest"] != canonical_digest(invocation["environment"]):
        raise ValueError(f"execution environment digest mismatch for {execution_id}")
    if invocation["container_argv"] is not None and invocation["container_command"] != shlex.join(invocation["container_argv"]):
        raise ValueError(f"container argv mismatch for {execution_id}")
    if invocation["source_commit"] is not None and (not isinstance(invocation["source_commit"], str) or not invocation["source_commit"]):
        raise ValueError(f"invalid source commit for {execution_id}")
    if invocation["source_tree_digest"] is not None and (
        not isinstance(invocation["source_tree_digest"], str) or not invocation["source_tree_digest"].startswith("sha256:")
    ):
        raise ValueError(f"invalid source tree digest for {execution_id}")
    if invocation["stdout_digest"] is not None or invocation["stderr_digest"] is not None:
        raise ValueError(f"pre-spawn invocation unexpectedly contains output digests for {execution_id}")
    if file_digest(mapped_path(terminal["stdout_path"])) != terminal["stdout_digest"]:
        raise ValueError(f"execution stdout digest mismatch for {execution_id}")
    if file_digest(mapped_path(terminal["stderr_path"])) != terminal["stderr_digest"]:
        raise ValueError(f"execution stderr digest mismatch for {execution_id}")
    if invocation["started_wall_ns"] > terminal["ended_wall_ns"] or invocation["started_monotonic_ns"] > terminal["ended_monotonic_ns"]:
        raise ValueError(f"execution time ordering mismatch for {execution_id}")
    if terminal.get("process_exit_monotonic_ns") is not None and not invocation["started_monotonic_ns"] <= terminal["process_exit_monotonic_ns"] <= terminal["ended_monotonic_ns"]:
        raise ValueError(f"execution process-exit interval mismatch for {execution_id}")
    if terminal["wall_duration_ns"] != terminal["ended_wall_ns"] - invocation["started_wall_ns"]:
        raise ValueError(f"execution wall interval mismatch for {execution_id}")
    if terminal["monotonic_duration_ns"] != terminal["ended_monotonic_ns"] - invocation["started_monotonic_ns"]:
        raise ValueError(f"execution monotonic interval mismatch for {execution_id}")
    if not isinstance(terminal["exit_code"], int) or isinstance(terminal["exit_code"], bool):
        raise ValueError(f"invalid execution exit status for {execution_id}")
    if not isinstance(record["exit_code"], int) or isinstance(record["exit_code"], bool):
        raise ValueError(f"invalid outer execution exit status for {execution_id}")
    if terminal["spawned"] is True and (not isinstance(terminal.get("process_id"), int) or isinstance(terminal["process_id"], bool) or terminal["process_id"] <= 0):
        raise ValueError(f"invalid execution process identity for {execution_id}")
    if terminal["spawned"] is True:
        _evidence_integer(terminal.get("process_start_ticks"), "execution process start ticks", 1)
        process_started = _evidence_integer(terminal.get("process_started_monotonic_ns"), "execution process start", 1)
        if process_started < invocation["started_monotonic_ns"] - PROCESS_START_TIME_TOLERANCE_NS:
            raise ValueError(f"execution process start predates the invocation for {execution_id}")
        if process_started > terminal["process_exit_monotonic_ns"] + PROCESS_START_TIME_TOLERANCE_NS:
            raise ValueError(f"execution process lifetime mismatch for {execution_id}")
    if record["exit_code"] != terminal["exit_code"] or terminal["spawn_error"] is not None or terminal["spawned"] is not True:
        raise ValueError(f"execution terminal status mismatch for {execution_id}")
    if terminal.get("observer_error") is not None:
        raise ValueError(f"execution observer failure for {execution_id}: {terminal['observer_error']}")
    if terminal.get("execution_identity_error") is not None:
        raise ValueError(f"execution identity failure for {execution_id}: {terminal['execution_identity_error']}")
    _validate_syscall_policy_evidence(invocation, terminal, mapped_path)
    _validate_process_image_observation(terminal, expected_root_reference, expected_root_size, tracer_validated is not None)
    if trace is not None:
        _validate_activity_execution_identity(terminal, final_reference)
    if supervisor_validated is not None:
        _validate_execution_supervision_observation(
            invocation, terminal,
            [
                *[entry["reference"] for entry in execution_image["validated_images"][:-1]],
                *([entry["reference"] for entry in workload_execution_image["validated_images"][:-1]] if workload_execution_image is not None else []),
            ],
            execution_supervisor["required_source_path"], execution_supervisor["required_exec_path"], execution_supervisor["proc_image"], mapped_path,
            execution_supervisor["workload_required_source_path"], execution_supervisor["workload_required_exec_path"], execution_supervisor["workload_proc_image"], workload_scripted,
            root_execution_image=execution_image,
        )
    _validate_target_process_observation(invocation, terminal, execution_image, mapped_path)
    _validate_workload_exec_observation(invocation, terminal, workload_execution_image, mapped_path)
    if require_success and terminal["exit_code"] != 0:
        detail = f": {terminal['observer_error']}" if terminal.get("observer_error") else ""
        raise ValueError(f"unsuccessful execution for {execution_id}{detail}")
    if terminal["exit_code"] < 0 and terminal["signal"] != -terminal["exit_code"]:
        raise ValueError(f"execution signal mismatch for {execution_id}")
    if terminal["exit_code"] >= 0 and terminal["signal"] is not None:
        raise ValueError(f"unexpected execution signal for {execution_id}")
    return {"invocation": invocation, "terminal": terminal}
