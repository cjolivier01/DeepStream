# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Physical OCI image-layout and final-rootfs evidence.

Paths in rootfs entries and expected payloads are canonical POSIX paths relative
to the image root, without a leading slash. Regular files and hardlinks have
SHA-256 digests of their logical file bytes. Symlinks may dangle, but every link
must remain inside the rootfs and symlink cycles are rejected.

When expected_payload is supplied, every listed path must be a final regular
file or hardlink with exactly the listed sha256 digest. Every final regular file
and hardlink, including every physical ELF, must be listed. Base-image payloads
require the same explicit provenance as package payloads.
"""

import base64
import binascii
import bz2
import datetime
import gzip
import hashlib
import json
import lzma
import os
import posixpath
import re
import stat
import tarfile
import zlib
import zstandard
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO

from scripts.rocm_binary_evidence import inspect_elf_bytes
from scripts.rocm_execution import execute

__all__ = ["inspect_oci_layout"]

_READ_CHUNK = 1024 * 1024
_MAX_JSON_BYTES = 64 * 1024 * 1024
_MAX_ELF_BYTES = 2 * 1024 * 1024 * 1024
_SHA256_RE = re.compile(r"sha256:[0-9a-f]{64}\Z")
_BLOB_NAME_RE = re.compile(r"[0-9a-f]{64}\Z")
_CREATED_RE = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
    r"(?:\.[0-9]+)?(?:Z|[+-][0-9]{2}:[0-9]{2})\Z"
)
_IMAGE_ID_ANNOTATION = "org.deepstream.image.id"
_INDEX_MEDIA_TYPE = "application/vnd.oci.image.index.v1+json"
_MANIFEST_MEDIA_TYPE = "application/vnd.oci.image.manifest.v1+json"
_CONFIG_MEDIA_TYPE = "application/vnd.oci.image.config.v1+json"
_LAYER_MEDIA_TYPES = {
    prefix + suffix: compression
    for prefix in (
        "application/vnd.oci.image.layer.v1.tar",
        "application/vnd.oci.image.layer.nondistributable.v1.tar",
    )
    for suffix, compression in (
        ("", "none"),
        ("+gzip", "gzip"),
        ("+bzip2", "bzip2"),
        ("+xz", "xz"),
        ("+zstd", "zstd"),
    )
}


def _fail(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _mapping(value: Any, label: str) -> dict[str, Any]:
    _fail(isinstance(value, dict), f"{label} must be a JSON object")
    return value


def _list(value: Any, label: str) -> list[Any]:
    _fail(isinstance(value, list), f"{label} must be an array")
    return value


def _digest_bytes(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _sha256(value: Any, label: str) -> str:
    _fail(isinstance(value, str) and bool(_SHA256_RE.fullmatch(value)), f"{label} must be a canonical sha256 digest")
    return value


def _string_map(value: Any, label: str) -> dict[str, str]:
    value = _mapping(value, label)
    for key, item in value.items():
        _fail(isinstance(key, str) and bool(key), f"{label} has an empty or nonstring key")
        _fail(isinstance(item, str), f"{label}.{key} must be a string")
    return value


def _json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        _fail(key not in result, f"duplicate JSON object key {key!r}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"nonfinite JSON number {value} is not allowed")


def _parse_json(data: bytes, label: str) -> dict[str, Any]:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"invalid UTF-8 in {label}") from error
    try:
        value = json.loads(text, object_pairs_hook=_json_object, parse_constant=_reject_json_constant)
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid JSON in {label}: {error}") from error
    return _mapping(value, label)


def _validate_descriptor(value: Any, label: str, media_types: set[str]) -> dict[str, Any]:
    descriptor = _mapping(value, label)
    _fail(descriptor.get("mediaType") in media_types, f"unsupported mediaType for {label}: {descriptor.get('mediaType')!r}")
    digest = _sha256(descriptor.get("digest"), f"{label}.digest")
    size = descriptor.get("size")
    _fail(isinstance(size, int) and not isinstance(size, bool) and size >= 0, f"{label}.size must be a nonnegative integer")
    if "annotations" in descriptor:
        _string_map(descriptor["annotations"], f"{label}.annotations")
    if "platform" in descriptor:
        platform = _mapping(descriptor["platform"], f"{label}.platform")
        _fail(isinstance(platform.get("os"), str) and bool(platform["os"]), f"{label}.platform.os must be a nonempty string")
        _fail(
            isinstance(platform.get("architecture"), str) and bool(platform["architecture"]),
            f"{label}.platform.architecture must be a nonempty string",
        )
        if "variant" in platform:
            _fail(
                isinstance(platform["variant"], str) and bool(platform["variant"]),
                f"{label}.platform.variant must be a nonempty string",
            )
    if "data" in descriptor:
        encoded = descriptor["data"]
        _fail(isinstance(encoded, str), f"{label}.data must be base64 text")
        try:
            embedded = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as error:
            raise ValueError(f"invalid base64 descriptor data in {label}") from error
        _fail(len(embedded) == size, f"embedded data size mismatch for {label}")
        _fail(_digest_bytes(embedded) == digest, f"embedded data digest mismatch for {label}")
    return descriptor


def _scan_layout(root: Path) -> dict[str, Any]:
    try:
        root_metadata = os.lstat(root)
    except OSError as error:
        raise ValueError(f"cannot lstat OCI layout root {root}: {error}") from error
    _fail(stat.S_ISDIR(root_metadata.st_mode), f"OCI layout root is not a physical directory: {root}")
    entries: dict[str, dict[str, Any]] = {}

    def walk(directory: Path, prefix: str) -> None:
        try:
            with os.scandir(directory) as children:
                names = sorted(child.name for child in children)
        except OSError as error:
            raise ValueError(f"cannot enumerate OCI layout directory {directory}: {error}") from error
        for name in names:
            _fail(name not in {"", ".", ".."} and "/" not in name and "\0" not in name, f"unsafe OCI layout name: {name!r}")
            relative = prefix + name
            path = directory / name
            try:
                metadata = os.lstat(path)
            except OSError as error:
                raise ValueError(f"cannot lstat OCI layout entry {path}: {error}") from error
            if stat.S_ISDIR(metadata.st_mode):
                kind = "directory"
            elif stat.S_ISREG(metadata.st_mode):
                kind = "file"
            elif stat.S_ISLNK(metadata.st_mode):
                raise ValueError(f"symlink is not allowed in OCI layout: {relative}")
            else:
                raise ValueError(f"special file is not allowed in OCI layout: {relative}")
            entries[relative] = {
                "type": kind,
                "device": metadata.st_dev,
                "inode": metadata.st_ino,
                "size": metadata.st_size,
                "mtime_ns": metadata.st_mtime_ns,
            }
            if kind == "directory":
                walk(path, relative + "/")

    walk(root, "")
    directories = {path for path, entry in entries.items() if entry["type"] == "directory"}
    _fail(directories == {"blobs", "blobs/sha256"}, f"OCI layout must contain exactly the blobs/sha256 directory hierarchy: {root}")
    blobs = {}
    for relative, entry in entries.items():
        if entry["type"] != "file":
            continue
        if relative in {"oci-layout", "index.json"}:
            continue
        parts = relative.split("/")
        _fail(
            len(parts) == 3 and parts[:2] == ["blobs", "sha256"] and bool(_BLOB_NAME_RE.fullmatch(parts[2])),
            f"unexpected regular file in OCI layout: {relative}",
        )
        blobs[parts[2]] = relative
    return {"entries": entries, "blobs": blobs}


def _open_physical(root: Path, snapshot: dict[str, Any], relative: str) -> BinaryIO:
    entry = snapshot["entries"].get(relative)
    _fail(entry is not None and entry["type"] == "file", f"missing physical OCI file: {relative}")
    path = root.joinpath(*relative.split("/"))
    try:
        metadata = os.lstat(path)
        _fail(stat.S_ISREG(metadata.st_mode), f"OCI layout entry changed type: {relative}")
        _fail(
            (metadata.st_dev, metadata.st_ino) == (entry["device"], entry["inode"]),
            f"OCI layout entry changed identity: {relative}",
        )
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        try:
            opened = os.fstat(descriptor)
            _fail(stat.S_ISREG(opened.st_mode), f"OCI layout entry is not a regular file: {relative}")
            _fail(
                (opened.st_dev, opened.st_ino) == (entry["device"], entry["inode"]),
                f"OCI layout entry changed while opening: {relative}",
            )
            stream = os.fdopen(descriptor, "rb")
        except BaseException:
            os.close(descriptor)
            raise
        return stream
    except OSError as error:
        raise ValueError(f"cannot open physical OCI file {path}: {error}") from error


class _HashingReader:
    def __init__(self, stream: BinaryIO) -> None:
        self.stream = stream
        self.hash = hashlib.sha256()
        self.total = 0

    @property
    def digest(self) -> str:
        return "sha256:" + self.hash.hexdigest()

    def read(self, size: int = -1) -> bytes:
        chunk = self.stream.read(size)
        if chunk:
            self.total += len(chunk)
            self.hash.update(chunk)
        return chunk

    def readable(self) -> bool:
        return True

    def writable(self) -> bool:
        return False

    def seekable(self) -> bool:
        return False

    def drain(self) -> None:
        while self.read(_READ_CHUNK):
            pass


def _read_limited(stream: _HashingReader, limit: int, label: str) -> bytes:
    result = bytearray()
    while True:
        chunk = stream.read(min(_READ_CHUNK, limit + 1 - len(result)))
        if not chunk:
            break
        result.extend(chunk)
        _fail(len(result) <= limit, f"{label} exceeds the {limit}-byte JSON inspection limit")
    return bytes(result)


class _BlobStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.snapshot = _scan_layout(root)
        self.references: dict[str, dict[str, Any]] = {}
        self.verified: set[str] = set()
        self.byte_cache: dict[str, bytes] = {}

    def register(self, descriptor: dict[str, Any], label: str) -> dict[str, Any]:
        digest = descriptor["digest"]
        hexadecimal = digest.removeprefix("sha256:")
        relative = f"blobs/sha256/{hexadecimal}"
        entry = self.snapshot["entries"].get(relative)
        _fail(entry is not None and entry["type"] == "file", f"missing physical blob for {label}: {digest}")
        _fail(entry["size"] == descriptor["size"], f"physical size mismatch for {label}: {digest}")
        previous = self.references.get(digest)
        if previous is not None:
            _fail(previous["size"] == descriptor["size"], f"conflicting descriptor sizes for {digest}")
        else:
            self.references[digest] = descriptor
        return descriptor

    def open(self, descriptor: dict[str, Any]) -> BinaryIO:
        digest = descriptor["digest"]
        return _open_physical(self.root, self.snapshot, f"blobs/sha256/{digest.removeprefix('sha256:')}")

    def finish(self, descriptor: dict[str, Any], reader: _HashingReader, label: str) -> None:
        _fail(reader.total == descriptor["size"], f"physical size changed while reading {label}")
        _fail(reader.digest == descriptor["digest"], f"physical digest mismatch for {label}")
        self.verified.add(descriptor["digest"])

    def read_json_bytes(self, descriptor: dict[str, Any], label: str) -> bytes:
        digest = descriptor["digest"]
        cached = self.byte_cache.get(digest)
        if cached is not None:
            return cached
        try:
            with self.open(descriptor) as stream:
                reader = _HashingReader(stream)
                data = _read_limited(reader, _MAX_JSON_BYTES, label)
                reader.drain()
                self.finish(descriptor, reader, label)
        except OSError as error:
            raise ValueError(f"cannot read {label}: {error}") from error
        self.byte_cache[digest] = data
        return data

    def verify(self, descriptor: dict[str, Any], label: str) -> None:
        if descriptor["digest"] in self.verified:
            return
        try:
            with self.open(descriptor) as stream:
                reader = _HashingReader(stream)
                reader.drain()
                self.finish(descriptor, reader, label)
        except OSError as error:
            raise ValueError(f"cannot read {label}: {error}") from error

    def assert_closure(self) -> None:
        physical = {"sha256:" + name for name in self.snapshot["blobs"]}
        referenced = set(self.references)
        _fail(physical == referenced, f"OCI blob closure mismatch: unmanifested={sorted(physical - referenced)}, missing={sorted(referenced - physical)}")

    def verify_remaining(self) -> None:
        for digest, descriptor in self.references.items():
            self.verify(descriptor, f"descriptor {digest}")

    def assert_unchanged(self) -> None:
        current = _scan_layout(self.root)
        _fail(current == self.snapshot, "OCI layout changed during inspection")


def _member_path(name: Any, directory: bool, label: str) -> str | None:
    _fail(isinstance(name, str) and bool(name), f"empty tar member name in {label}")
    _fail("\0" not in name and "\\" not in name, f"unsafe tar member name in {label}: {name!r}")
    parsed = PurePosixPath(name)
    _fail(not parsed.is_absolute(), f"absolute tar member path in {label}: {name!r}")
    _fail(all(part != ".." for part in parsed.parts), f"escaping tar member path in {label}: {name!r}")
    path = "/".join(parsed.parts)
    if path in {"", "."}:
        _fail(directory, f"non-directory tar member has an empty root path in {label}")
        return None
    return path


def _canonical_payload_path(value: Any, label: str) -> str:
    _fail(isinstance(value, str) and bool(value), f"{label} must be a nonempty root-relative path")
    _fail("\0" not in value and "\\" not in value, f"unsafe {label}: {value!r}")
    parsed = PurePosixPath(value)
    _fail(not parsed.is_absolute(), f"absolute {label}: {value!r}")
    _fail(
        value == parsed.as_posix() and all(part not in {"", ".", ".."} for part in parsed.parts),
        f"noncanonical or escaping {label}: {value!r}",
    )
    return value


def _canonical_container_working_dir(value: Any) -> str:
    if value in {None, ""}:
        return "/"
    _fail(isinstance(value, str) and bool(value), "config.config.WorkingDir must be a canonical absolute container path")
    _fail("\0" not in value and "\\" not in value, f"unsafe config.config.WorkingDir: {value!r}")
    _fail(value.startswith("/") and not value.startswith("//"), f"nonabsolute config.config.WorkingDir: {value!r}")
    _fail(posixpath.normpath(value) == value and all(part not in {"", ".", ".."} for part in PurePosixPath(value).parts), f"noncanonical or escaping config.config.WorkingDir: {value!r}")
    return value


def _resolved_link(path: str, target: Any, kind: str, label: str) -> str:
    _fail(isinstance(target, str) and bool(target), f"empty {kind} target in {label}: {path}")
    _fail("\0" not in target and "\\" not in target, f"unsafe {kind} target in {label}: {path}")
    absolute = PurePosixPath(target).is_absolute()
    _fail(kind == "symlink" or not absolute, f"absolute {kind} target in {label}: {path}")
    base = "" if kind == "hardlink" or absolute else posixpath.dirname(path)
    resolved = posixpath.normpath(posixpath.join(base, target))
    if absolute:
        resolved = resolved.lstrip("/")
    _fail(resolved not in {"", ".", ".."} and not resolved.startswith("../"), f"escaping {kind} target in {label}: {path}")
    return resolved


def _parent_paths(path: str) -> list[str]:
    parts = path.split("/")
    return ["/".join(parts[:index]) for index in range(1, len(parts))]


def _read_regular_member(
    archive: tarfile.TarFile,
    member: tarfile.TarInfo,
    label: str,
    capture_elf: bool,
    capture_bytes: bool = False,
) -> tuple[str, bytes | None]:
    stream = archive.extractfile(member)
    _fail(stream is not None, f"cannot open physical tar member {label}")
    digest = hashlib.sha256()
    total = 0
    captured = None
    try:
        with stream:
            initial = bytearray()
            while len(initial) < 4:
                chunk = stream.read(4 - len(initial))
                if not chunk:
                    break
                initial.extend(chunk)
            if initial:
                digest.update(initial)
                total += len(initial)
            is_elf = bytes(initial) == b"\x7fELF"
            if (capture_elf and is_elf) or capture_bytes:
                if capture_elf and is_elf:
                    _fail(member.size <= _MAX_ELF_BYTES, f"final ELF exceeds the {_MAX_ELF_BYTES}-byte inspection limit: {label}")
                captured = bytearray(initial)
            while True:
                chunk = stream.read(_READ_CHUNK)
                if not chunk:
                    break
                total += len(chunk)
                _fail(total <= member.size, f"oversized tar member payload in {label}")
                digest.update(chunk)
                if captured is not None:
                    captured.extend(chunk)
    except (tarfile.TarError, EOFError, OSError) as error:
        raise ValueError(f"cannot read tar member {label}: {error}") from error
    _fail(total == member.size, f"tar member size mismatch in {label}: {total} != {member.size}")
    return "sha256:" + digest.hexdigest(), bytes(captured) if captured is not None else None


def _decompress(stream: _HashingReader, compression: str, label: str) -> BinaryIO:
    if compression == "none":
        return stream
    if compression == "gzip":
        return gzip.GzipFile(fileobj=stream, mode="rb")
    if compression == "bzip2":
        return bz2.BZ2File(stream, mode="rb")
    if compression == "xz":
        return lzma.LZMAFile(stream, mode="rb")
    if compression == "zstd":
        return zstandard.ZstdDecompressor().stream_reader(stream, read_across_frames=True)
    raise ValueError(f"unsupported layer compression {compression!r} for {label}")


def _scan_layer(
    store: _BlobStore,
    layer: dict[str, Any],
    layer_index: int,
    wanted_members: dict[int, dict[str, Any]] | None = None,
    loader_content: set[tuple[int, int]] | None = None,
    materialization: bool = False,
) -> tuple[list[dict[str, Any]], dict[int, bytes | None]]:
    descriptor = layer["descriptor"]
    digest = descriptor["digest"]
    label = f"OCI layer {layer_index} ({digest})"
    compression = _LAYER_MEDIA_TYPES[descriptor["mediaType"]]
    wanted_members = wanted_members or {}
    loader_content = loader_content or set()
    operations: list[dict[str, Any]] = []
    retrieved: dict[int, bytes | None] = {}
    seen_paths: set[str] = set()
    try:
        with store.open(descriptor) as raw_stream:
            compressed = _HashingReader(raw_stream)
            decompressed = _decompress(compressed, compression, label)
            try:
                uncompressed = decompressed if compression == "none" else _HashingReader(decompressed)
                with tarfile.open(fileobj=uncompressed, mode="r|") as archive:
                    for ordinal, member in enumerate(archive):
                        member_label = f"{label}, member {ordinal} ({member.name!r})"
                        _fail(member.size >= 0, f"negative tar member size in {member_label}")
                        directory = member.isdir()
                        path = _member_path(member.name, directory, label)
                        if path is None:
                            _fail(member.size == 0, f"root directory member has payload data in {member_label}")
                            continue
                        _fail(path not in seen_paths, f"duplicate or cross-type tar path in {label}: {path}")
                        seen_paths.add(path)
                        basename = posixpath.basename(path)
                        parent = posixpath.dirname(path)
                        if basename.startswith(".wh."):
                            _fail(member.isfile() and member.size == 0, f"whiteout must be an empty regular file in {member_label}")
                            if basename == ".wh..wh..opq":
                                operations.append({"type": "opaque", "path": parent, "member": ordinal})
                                continue
                            target_name = basename.removeprefix(".wh.")
                            _fail(
                                bool(target_name) and not target_name.startswith(".wh.") and target_name not in {".", ".."},
                                f"invalid whiteout target in {member_label}",
                            )
                            target = posixpath.join(parent, target_name) if parent else target_name
                            operations.append({"type": "whiteout", "path": target, "member": ordinal})
                            continue
                        _fail(member.mode >= 0, f"negative tar member mode in {member_label}")
                        if member.isfile():
                            content_digest, content = _read_regular_member(
                                archive,
                                member,
                                member_label,
                                ordinal in wanted_members,
                                ordinal in wanted_members or path in {"etc/ld.so.cache", "etc/ld.so.preload"} or (layer_index, ordinal) in loader_content,
                            )
                            operation = {
                                "path": path,
                                "type": "file",
                                "mode": member.mode & 0o7777,
                                "digest": content_digest,
                                "size": member.size,
                                "_content": {
                                    "digest": content_digest,
                                    "size": member.size,
                                    "layer": layer_index,
                                    "member": ordinal,
                                },
                            }
                            if ordinal in wanted_members or path in {"etc/ld.so.cache", "etc/ld.so.preload"}:
                                if ordinal in wanted_members:
                                    wanted = wanted_members[ordinal]
                                    _fail(
                                        wanted["digest"] == content_digest and wanted["size"] == member.size,
                                        f"final file source changed in {member_label}",
                                    )
                                retrieved[ordinal] = content
                        elif directory:
                            _fail(member.size == 0, f"directory tar member has payload data in {member_label}")
                            operation = {"path": path, "type": "directory", "mode": member.mode & 0o7777}
                        elif member.issym() or member.islnk():
                            _fail(member.size == 0, f"link tar member has payload data in {member_label}")
                            kind = "symlink" if member.issym() else "hardlink"
                            resolved = _resolved_link(path, member.linkname, kind, member_label)
                            operation = {
                                "path": path,
                                "type": kind,
                                "mode": member.mode & 0o7777,
                                "target": resolved,
                            }
                            if kind == "hardlink":
                                operation["_content"] = None
                        else:
                            raise ValueError(f"special or unsupported tar member in {member_label}")
                        if materialization:
                            operation["uid"] = member.uid
                            operation["gid"] = member.gid
                            if operation["type"] == "symlink":
                                operation["_materialize_target"] = member.linkname
                        operations.append(operation)
                uncompressed.drain()
                _fail(
                    uncompressed.digest == layer["diff_id"],
                    f"uncompressed diff_id mismatch for {label}: {uncompressed.digest} != {layer['diff_id']}",
                )
            finally:
                if decompressed is not compressed:
                    decompressed.close()
            compressed.drain()
            store.finish(descriptor, compressed, label)
    except ValueError:
        raise
    except (tarfile.TarError, EOFError, OSError, zlib.error, lzma.LZMAError, zstandard.ZstdError) as error:
        raise ValueError(f"invalid or unsupported {label}: {error}") from error
    _fail(set(wanted_members).issubset(retrieved), f"missing final file source members while rereading {label}")
    return operations, retrieved


def _remove_path(rootfs: dict[str, dict[str, Any]], path: str) -> None:
    prefix = path + "/"
    for candidate in list(rootfs):
        if candidate == path or candidate.startswith(prefix):
            del rootfs[candidate]


def _remove_children(rootfs: dict[str, dict[str, Any]], path: str) -> None:
    if not path:
        rootfs.clear()
        return
    prefix = path + "/"
    for candidate in list(rootfs):
        if candidate.startswith(prefix):
            del rootfs[candidate]


def _ensure_parents(rootfs: dict[str, dict[str, Any]], path: str, label: str) -> None:
    for parent in _parent_paths(path):
        entry = rootfs.get(parent)
        if entry is None:
            rootfs[parent] = {"path": parent, "type": "directory"}
        else:
            _fail(entry["type"] == "directory", f"nondirectory parent {parent} while applying {label}: {path}")


def _logical_layer_path(rootfs: dict[str, dict[str, Any]], path: str, follow_final: bool) -> str:
    pending = path.split("/") if path else []
    resolved: list[str] = []
    seen = set()
    while pending:
        part = pending.pop(0)
        if part in {"", "."}:
            continue
        if part == "..":
            _fail(bool(resolved), f"escaping logical whiteout path: {path}")
            resolved.pop()
            continue
        current = "/".join([*resolved, part])
        entry = rootfs.get(current)
        if entry is not None and entry["type"] == "symlink" and (pending or follow_final):
            _fail(current not in seen, f"symlink cycle in logical whiteout path: {path}")
            seen.add(current)
            pending = [*entry["target"].split("/"), *pending]
            resolved = []
            continue
        if pending and entry is not None:
            _fail(entry["type"] == "directory", f"nondirectory parent {current} in logical whiteout path: {path}")
        resolved.append(part)
    return "/".join(resolved)


def _bind_hardlink(rootfs: dict[str, dict[str, Any]], path: str, visiting: set[str], label: str) -> dict[str, Any]:
    entry = rootfs.get(path)
    _fail(entry is not None, f"missing hardlink target in {label}: {path}")
    if entry["type"] == "file":
        return entry["_content"]
    _fail(entry["type"] == "hardlink", f"hardlink does not target a regular file in {label}: {path}")
    if entry["_content"] is not None:
        return entry["_content"]
    _fail(path not in visiting, f"hardlink cycle in {label}: {path}")
    visiting.add(path)
    content = _bind_hardlink(rootfs, entry["target"], visiting, label)
    visiting.remove(path)
    entry["_content"] = content
    entry["digest"] = content["digest"]
    entry["size"] = content["size"]
    return content


def _apply_layer(rootfs: dict[str, dict[str, Any]], operations: list[dict[str, Any]], layer_index: int) -> None:
    label = f"OCI layer {layer_index}"
    for operation in operations:
        if operation["type"] == "whiteout":
            _remove_path(rootfs, _logical_layer_path(rootfs, operation["path"], follow_final=False))
        elif operation["type"] == "opaque":
            _remove_children(rootfs, _logical_layer_path(rootfs, operation["path"], follow_final=True))
    for operation in operations:
        if operation["type"] in {"whiteout", "opaque"}:
            continue
        path = operation["path"]
        _ensure_parents(rootfs, path, label)
        previous = rootfs.get(path)
        if operation["type"] == "directory" and previous is not None and previous["type"] == "directory":
            rootfs[path] = dict(operation)
        else:
            _remove_path(rootfs, path)
            rootfs[path] = dict(operation)
            if operation["type"] == "hardlink":
                _bind_hardlink(rootfs, path, set(), label)


def _validate_final_symlinks(rootfs: dict[str, dict[str, Any]]) -> None:
    for origin, entry in rootfs.items():
        if entry["type"] != "symlink":
            continue
        pending = entry["target"]
        seen = {origin}
        while pending != ".":
            parts = pending.split("/")
            restarted = False
            for index in range(len(parts)):
                prefix = "/".join(parts[: index + 1])
                remainder = "/".join(parts[index + 1 :])
                target = rootfs.get(prefix)
                if target is None:
                    restarted = False
                    break
                if target["type"] == "symlink":
                    _fail(prefix not in seen, f"symlink cycle in final rootfs: {origin}")
                    seen.add(prefix)
                    resolved = target["target"]
                    if remainder:
                        combined = remainder if resolved == "." else posixpath.join(resolved, remainder)
                    else:
                        combined = resolved
                    pending = posixpath.normpath(combined)
                    _fail(pending != ".." and not pending.startswith("../"), f"escaping symlink chain in final rootfs: {origin}")
                    restarted = True
                    break
                if remainder:
                    _fail(target["type"] == "directory", f"nondirectory symlink path component in final rootfs: {prefix}")
                break
            if restarted:
                continue
            break


def _final_regular_content(rootfs: dict[str, dict[str, Any]], path: str) -> tuple[tuple[int, int], str] | None:
    pending = path
    followed = False
    seen = set()
    while True:
        parts = pending.split("/")
        current = ""
        restarted = False
        for index, part in enumerate(parts):
            current = part if not current else f"{current}/{part}"
            entry = rootfs.get(current)
            if entry is None:
                if followed:
                    raise ValueError(f"dangling loader path in final rootfs: {path}")
                return None
            if entry["type"] == "symlink":
                _fail(current not in seen, f"loader-path symlink cycle in final rootfs: {path}")
                seen.add(current)
                target = entry["target"]
                remainder = parts[index + 1:]
                pending = posixpath.join(target, *remainder) if remainder else target
                followed = True
                restarted = True
                break
            if index < len(parts) - 1:
                _fail(entry["type"] == "directory", f"nondirectory loader path component in final rootfs: {current}")
            else:
                _fail(entry["type"] in {"file", "hardlink"}, f"loader path is not a regular file in final rootfs: {path}")
                content = entry["_content"]
                return (content["layer"], content["member"]), current
        if not restarted:
            raise AssertionError("loader path resolution did not advance")


def _validate_created(value: Any) -> str:
    _fail(isinstance(value, str) and bool(_CREATED_RE.fullmatch(value)), "config.created must be an RFC3339 timestamp")
    try:
        parsed = datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(f"invalid config.created timestamp: {value!r}") from error
    _fail(parsed.tzinfo is not None, "config.created must include a timezone")
    return value


def _string_array_or_null(value: Any, label: str) -> list[str] | None:
    if value is None:
        return None
    values = _list(value, label)
    _fail(all(isinstance(item, str) for item in values), f"{label} entries must be strings")
    return list(values)


def _inspect_loader_cache(data: bytes, execution_context: dict[str, Any] | None = None) -> dict[str, Any]:
    tool = Path("/sbin/ldconfig").resolve(strict=True)
    cache_digest = "sha256:" + hashlib.sha256(data).hexdigest()
    _fail(execution_context is not None, "loader cache execution context required")
    execution = execution_context.get("execution")
    if execution is not None:
        returncode = execution["exit_code"]
        terminal = json.loads(Path(execution["terminal_path"]).read_text())
        stdout = Path(terminal["stdout_path"]).read_text()
        stderr = Path(terminal["stderr_path"]).read_text()
        invocation = json.loads(Path(execution["invocation_path"]).read_text())
        cache_path = Path(invocation["argv"][invocation["argv"].index("-C") + 1])
        _fail("sha256:" + hashlib.sha256(cache_path.read_bytes()).hexdigest() == cache_digest, "loader cache content digest mismatch")
    else:
        evidence_root = Path(execution_context["evidence_root"])
        cache = evidence_root / f"{hashlib.sha256(execution_context['execution_id'].encode()).hexdigest()[:24]}.ld.so.cache"
        cache.write_bytes(data)
        execution = execute(
            [str(tool), "-p", "-C", str(cache)],
            cwd=evidence_root,
            evidence_root=evidence_root,
            execution_id=execution_context["execution_id"],
            acceptance_run_id=execution_context["acceptance_run_id"],
            parent_execution_id=execution_context["parent_execution_id"],
            environment=execution_context["environment"],
            source_commit=execution_context.get("source_commit"),
            source_tree_digest=execution_context.get("source_tree_digest"),
        )
        returncode = execution["exit_code"]
        terminal = json.loads(Path(execution["terminal_path"]).read_text())
        stdout = Path(terminal["stdout_path"]).read_text()
        stderr = Path(terminal["stderr_path"]).read_text()
    _fail(returncode == 0, f"cannot parse OCI loader cache: {stderr.strip()}")
    objects = {}
    for line in stdout.splitlines():
        soname = line.partition("(")[0].strip()
        target = line.partition(" => ")[2]
        if target:
            path = PurePosixPath(target)
            _fail(soname and path.is_absolute() and ".." not in path.parts, f"invalid OCI loader cache target: {target!r}")
            objects.setdefault(soname, []).append(path.as_posix().lstrip("/"))
    return {
        "tool_path": str(tool),
        "tool_digest": "sha256:" + hashlib.sha256(tool.read_bytes()).hexdigest(),
        "objects": objects,
        "cache_digest": cache_digest,
        "execution": execution,
    }


def inspect_oci_layout(
    root: Path,
    expected_image_id: str | None = None,
    expected_manifest_digest: str | None = None,
    *,
    expected_payload: dict[str, str] | None = None,
    optional_payload: dict[str, str] | None = None,
    execution_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Inspect an OCI layout without extraction or network access.

    Root and nested indexes are recursively resolved; exactly one manifest must
    satisfy linux/amd64 and any supplied image-id or manifest-digest constraint.
    All reachable index, manifest, config, and layer blobs are physically verified.
    The selected config and layers are semantically validated and all
    selected layers are applied in order.

    Nested OCI indexes are supported, with platform and annotations inherited by
    their children. OCI tar, gzip, bzip2, xz, and zstd layer media types are
    supported. Returned environment is a key/value map; environment_list preserves
    the original OCI entry order. native_elf_members contains path, digest, source
    identity, flattened ELF evidence, and the complete inspection object.
    expected_payload is exact; optional_payload entries are digest-checked when
    present without being required in the rootfs.
    """
    root = Path(root)
    if expected_image_id is not None:
        _fail(isinstance(expected_image_id, str) and bool(expected_image_id), "expected_image_id must be a nonempty string")
    if expected_manifest_digest is not None:
        _sha256(expected_manifest_digest, "expected_manifest_digest")
    normalized_payload = None
    if expected_payload is not None:
        _fail(isinstance(expected_payload, dict), "expected_payload must be a dict of root-relative paths to sha256 digests")
        normalized_payload = {}
        for path, digest in expected_payload.items():
            canonical = _canonical_payload_path(path, "expected_payload path")
            normalized_payload[canonical] = _sha256(digest, f"expected_payload[{path!r}]")
    normalized_optional_payload = {}
    if optional_payload is not None:
        _fail(isinstance(optional_payload, dict), "optional_payload must be a dict of root-relative paths to sha256 digests")
        for path, digest in optional_payload.items():
            canonical = _canonical_payload_path(path, "optional_payload path")
            normalized_optional_payload[canonical] = _sha256(digest, f"optional_payload[{path!r}]")

    store = _BlobStore(root)
    layout_bytes_reader = _HashingReader(_open_physical(root, store.snapshot, "oci-layout"))
    with layout_bytes_reader.stream:
        layout_bytes = _read_limited(layout_bytes_reader, _MAX_JSON_BYTES, "oci-layout")
        layout_bytes_reader.drain()
    layout = _parse_json(layout_bytes, "oci-layout")
    _fail(layout.get("imageLayoutVersion") == "1.0.0", "oci-layout.imageLayoutVersion must be '1.0.0'")

    index_reader = _HashingReader(_open_physical(root, store.snapshot, "index.json"))
    with index_reader.stream:
        index_bytes = _read_limited(index_reader, _MAX_JSON_BYTES, "index.json")
        index_reader.drain()
    index = _parse_json(index_bytes, "index.json")
    _fail(index.get("schemaVersion") == 2 and not isinstance(index.get("schemaVersion"), bool), "index.json.schemaVersion must be 2")
    _fail(index.get("mediaType") == _INDEX_MEDIA_TYPE, f"index.json.mediaType must be {_INDEX_MEDIA_TYPE}")
    if "annotations" in index:
        _string_map(index["annotations"], "index.json.annotations")
    manifest_values = _list(index.get("manifests"), "index.json.manifests")
    _fail(bool(manifest_values), "index.json.manifests must not be empty")

    reference_annotations = set()

    def collect_references(document=None, descriptor=None):
        for candidate in (document or {}, descriptor or {}):
            annotations = candidate.get("annotations", {})
            reference = annotations.get("org.opencontainers.image.ref.name")
            if reference is not None:
                reference_annotations.add(reference)

    def read_index(index_document, values, inherited_platform=None, inherited_annotations=None, ancestors=frozenset()):
        collect_references(index_document)
        records = []
        for manifest_index, value in enumerate(values):
            label = f"index.json.manifests[{manifest_index}]"
            descriptor = store.register(_validate_descriptor(value, label, {_INDEX_MEDIA_TYPE, _MANIFEST_MEDIA_TYPE}), label)
            collect_references(descriptor=descriptor)
            platform = descriptor.get("platform", inherited_platform)
            annotations = {**(inherited_annotations or {}), **descriptor.get("annotations", {})}
            if descriptor["mediaType"] == _INDEX_MEDIA_TYPE:
                _fail(descriptor["digest"] not in ancestors, f"recursive OCI index at {descriptor['digest']}")
                nested = _parse_json(store.read_json_bytes(descriptor, label), f"nested index {descriptor['digest']}")
                _fail(nested.get("schemaVersion") == 2 and not isinstance(nested.get("schemaVersion"), bool), f"nested index schemaVersion must be 2 for {descriptor['digest']}")
                _fail(nested.get("mediaType") == _INDEX_MEDIA_TYPE, f"nested index mediaType must be {_INDEX_MEDIA_TYPE} for {descriptor['digest']}")
                if "annotations" in nested:
                    _string_map(nested["annotations"], f"nested index {descriptor['digest']}.annotations")
                nested_values = _list(nested.get("manifests"), f"nested index {descriptor['digest']}.manifests")
                _fail(bool(nested_values), f"nested index manifests must not be empty for {descriptor['digest']}")
                records.extend(read_index(nested, nested_values, platform, annotations, ancestors | {descriptor["digest"]}))
                continue
            manifest = _parse_json(store.read_json_bytes(descriptor, label), f"manifest {descriptor['digest']}")
            _fail(
                manifest.get("schemaVersion") == 2 and not isinstance(manifest.get("schemaVersion"), bool),
                f"manifest schemaVersion must be 2 for {descriptor['digest']}",
            )
            _fail(
                manifest.get("mediaType") == _MANIFEST_MEDIA_TYPE,
                f"manifest mediaType must be {_MANIFEST_MEDIA_TYPE} for {descriptor['digest']}",
            )
            if "annotations" in manifest:
                _string_map(manifest["annotations"], f"manifest {descriptor['digest']}.annotations")
            config_label = f"manifest {descriptor['digest']}.config"
            config_descriptor = store.register(
                _validate_descriptor(manifest.get("config"), config_label, {_CONFIG_MEDIA_TYPE}),
                config_label,
            )
            layer_values = _list(manifest.get("layers"), f"manifest {descriptor['digest']}.layers")
            layer_descriptors = []
            for layer_index, layer_value in enumerate(layer_values):
                layer_label = f"manifest {descriptor['digest']}.layers[{layer_index}]"
                layer_descriptor = _validate_descriptor(layer_value, layer_label, set(_LAYER_MEDIA_TYPES))
                layer_descriptors.append(store.register(layer_descriptor, layer_label))
            if "subject" in manifest:
                subject_label = f"manifest {descriptor['digest']}.subject"
                subject = _validate_descriptor(manifest["subject"], subject_label, {_INDEX_MEDIA_TYPE, _MANIFEST_MEDIA_TYPE})
                store.register(subject, subject_label)
            records.append({
                "descriptor": descriptor,
                "manifest": manifest,
                "config_descriptor": config_descriptor,
                "layer_descriptors": layer_descriptors,
                "platform": platform,
                "annotations": annotations,
            })
        return records

    records = read_index(index, manifest_values, ancestors={index_reader.digest})

    store.assert_closure()
    candidates = []
    for record in records:
        descriptor = record["descriptor"]
        platform = record["platform"]
        if not isinstance(platform, dict):
            continue
        if platform.get("os") != "linux" or platform.get("architecture") != "amd64":
            continue
        annotations = record["annotations"]
        if expected_image_id is not None and annotations.get(_IMAGE_ID_ANNOTATION) != expected_image_id:
            continue
        if expected_manifest_digest is not None and descriptor["digest"] != expected_manifest_digest:
            continue
        candidates.append(record)
    _fail(len(candidates) == 1, f"expected exactly one selected linux/amd64 OCI manifest, found {len(candidates)}")
    selected = candidates[0]
    manifest_descriptor = {
        **selected["descriptor"],
        "platform": selected["platform"],
        "annotations": selected["annotations"],
    }
    manifest = selected["manifest"]
    annotations = selected["annotations"]
    image_id = annotations.get(_IMAGE_ID_ANNOTATION)
    if image_id is not None:
        _fail(isinstance(image_id, str) and bool(image_id), f"selected {_IMAGE_ID_ANNOTATION} annotation must be nonempty")
    if expected_image_id is not None:
        _fail(image_id == expected_image_id, f"selected image id mismatch: {image_id!r} != {expected_image_id!r}")
    if expected_manifest_digest is not None:
        _fail(manifest_descriptor["digest"] == expected_manifest_digest, "selected manifest digest mismatch")

    config_descriptor = selected["config_descriptor"]
    config = _parse_json(
        store.read_json_bytes(config_descriptor, f"config {config_descriptor['digest']}"),
        f"config {config_descriptor['digest']}",
    )
    _fail(config.get("os") == "linux", "config.os must be 'linux'")
    _fail(config.get("architecture") == "amd64", "config.architecture must be 'amd64'")
    if "variant" in config:
        _fail(isinstance(config["variant"], str) and bool(config["variant"]), "config.variant must be a nonempty string")
    _validate_created(config.get("created"))
    rootfs_config = _mapping(config.get("rootfs"), "config.rootfs")
    _fail(rootfs_config.get("type") == "layers", "config.rootfs.type must be 'layers'")
    diff_values = _list(rootfs_config.get("diff_ids"), "config.rootfs.diff_ids")
    diff_ids = [_sha256(value, f"config.rootfs.diff_ids[{index}]") for index, value in enumerate(diff_values)]
    layer_descriptors = selected["layer_descriptors"]
    _fail(len(diff_ids) == len(layer_descriptors), "config diff_ids count does not match selected manifest layer count")

    runtime_config = config.get("config")
    if runtime_config is None:
        runtime_config = {}
    runtime_config = _mapping(runtime_config, "config.config")
    _canonical_container_working_dir(runtime_config.get("WorkingDir"))
    entrypoint = _string_array_or_null(runtime_config.get("Entrypoint"), "config.config.Entrypoint")
    cmd = _string_array_or_null(runtime_config.get("Cmd"), "config.config.Cmd")
    environment_list = _string_array_or_null(runtime_config.get("Env"), "config.config.Env") or []
    environment: dict[str, str] = {}
    for item in environment_list:
        _fail("=" in item and item.split("=", 1)[0], f"invalid config.config.Env entry: {item!r}")
        key, value = item.split("=", 1)
        _fail("\0" not in key and "\0" not in value, f"NUL in config.config.Env entry: {item!r}")
        environment[key] = value

    layers = [
        {"descriptor": descriptor, "diff_id": diff_ids[index], "index": index}
        for index, descriptor in enumerate(layer_descriptors)
    ]
    rootfs: dict[str, dict[str, Any]] = {}
    for layer in layers:
        operations, _ = _scan_layer(store, layer, layer["index"])
        _apply_layer(rootfs, operations, layer["index"])
    _validate_final_symlinks(rootfs)
    cache_content = _final_regular_content(rootfs, "etc/ld.so.cache")
    preload_content = _final_regular_content(rootfs, "etc/ld.so.preload")
    loader_content = {content[0] for content in (cache_content, preload_content) if content is not None}

    content_paths: dict[tuple[int, int], list[str]] = {}
    contents: dict[tuple[int, int], dict[str, Any]] = {}
    for path, entry in rootfs.items():
        if entry["type"] not in {"file", "hardlink"}:
            continue
        content = entry["_content"]
        key = (content["layer"], content["member"])
        content_paths.setdefault(key, []).append(path)
        previous = contents.get(key)
        if previous is not None:
            _fail(previous["digest"] == content["digest"], f"conflicting final content source for {path}")
        contents[key] = content
    final_bytes: dict[tuple[int, int], bytes | None] = {}
    for layer in layers:
        wanted = {
            member: contents[(layer["index"], member)]
            for source_layer, member in contents
            if source_layer == layer["index"]
        }
        if not wanted:
            continue
        _, retrieved = _scan_layer(store, layer, layer["index"], wanted, loader_content)
        for member, data in retrieved.items():
            final_bytes[(layer["index"], member)] = data

    native_elf_members = []
    for key in sorted(content_paths, key=lambda item: min(content_paths[item])):
        data = final_bytes.get(key)
        if data is None:
            continue
        content = contents[key]
        _fail(_digest_bytes(data) == content["digest"], f"final content digest changed during inspection: {content_paths[key]}")
        if not data.startswith(b"\x7fELF"):
            continue
        layer = layers[key[0]]
        for path in sorted(content_paths[key]):
            inspection_path = (
                f"blobs/sha256/{layer['descriptor']['digest'].removeprefix('sha256:')}"
                f"#member={key[1]}:{path}"
            )
            inspection = inspect_elf_bytes(data, inspection_path)
            native_elf_members.append({
                "path": path,
                "digest": content["digest"],
                "inspection_path": inspection_path,
                "source_layer_index": key[0],
                "source_layer_digest": layer["descriptor"]["digest"],
                "source_member_index": key[1],
                "needed": inspection["needed"],
                "rpath": inspection["rpath"],
                "runpath": inspection["runpath"],
                "exports": inspection["exported_symbols"],
                "exported_symbols": inspection["exported_symbols"],
                "backend_notes": inspection["backend_notes"],
                "inspection": inspection,
            })
    native_elf_members.sort(key=lambda member: member["path"])

    payload_closure = None
    if normalized_payload is not None or normalized_optional_payload:
        normalized_payload = normalized_payload or {}
        actual_payload = {}
        payload_entries = []
        for path, expected_digest in sorted(normalized_payload.items()):
            entry = rootfs.get(path)
            _fail(entry is not None and entry["type"] in {"file", "hardlink"}, f"expected payload is not a final regular file or hardlink: {path}")
            _fail(entry["digest"] == expected_digest, f"expected payload digest mismatch: {path}")
            actual_payload[path] = entry["digest"]
            payload_entries.append({"path": path, "type": entry["type"], "digest": entry["digest"]})
        for path, expected_digest in sorted(normalized_optional_payload.items()):
            entry = rootfs.get(path)
            if entry is not None:
                _fail(entry["type"] in {"file", "hardlink"}, f"optional payload is not a final regular file or hardlink: {path}")
                _fail(entry["digest"] == expected_digest, f"optional payload digest mismatch: {path}")
        allowed_payload = set(normalized_payload or {}) | set(normalized_optional_payload)
        unexpected_payload = [
            path for path, entry in rootfs.items()
            if entry["type"] in {"file", "hardlink"} and path not in allowed_payload
        ]
        _fail(not unexpected_payload, f"unexpected final payload paths outside expected_payload: {unexpected_payload}")
        unexpected_elfs = [member["path"] for member in native_elf_members if member["path"] not in allowed_payload]
        payload_closure = {
            "file_digests": actual_payload,
            "entries": payload_entries,
            "unexpected_elfs": unexpected_elfs,
        }

    store.verify_remaining()
    store.assert_unchanged()
    rootfs_entries = []
    file_digests = {}
    for path in sorted(rootfs):
        entry = {key: value for key, value in rootfs[path].items() if not key.startswith("_")}
        rootfs_entries.append(entry)
        if entry["type"] in {"file", "hardlink"}:
            file_digests[path] = entry["digest"]

    cache_bytes = final_bytes.get(cache_content[0]) if cache_content is not None else None
    preload_bytes = final_bytes.get(preload_content[0]) if preload_content is not None else None
    _fail(cache_content is None or cache_bytes is not None, "failed to retrieve resolved loader cache")
    _fail(preload_content is None or preload_bytes is not None, "failed to retrieve resolved loader preload")

    return {
        "image_id": image_id,
        "manifest_digest": manifest_descriptor["digest"],
        "config_digest": config_descriptor["digest"],
        "layer_digests": [descriptor["digest"] for descriptor in layer_descriptors],
        "diff_ids": diff_ids,
        "index_digest": index_reader.digest,
        "oci_layout": layout,
        "index": index,
        "image_reference_annotations": sorted(reference_annotations),
        "manifest_descriptor": manifest_descriptor,
        "manifest": manifest,
        "config_descriptor": config_descriptor,
        "config": config,
        "layer_descriptors": layer_descriptors,
        "layers": [
            {
                "digest": layer["descriptor"]["digest"],
                "diff_id": layer["diff_id"],
                "media_type": layer["descriptor"]["mediaType"],
                "size": layer["descriptor"]["size"],
            }
            for layer in layers
        ],
        "rootfs_entries": rootfs_entries,
        "file_digests": file_digests,
        "loader_cache_present": cache_content is not None,
        "loader_cache": _inspect_loader_cache(cache_bytes, execution_context) if execution_context is not None and cache_bytes is not None else None,
        "ld_preload": preload_bytes.decode() if preload_bytes is not None else None,
        "entrypoint": entrypoint,
        "cmd": cmd,
        "environment": environment,
        "environment_list": environment_list,
        "native_elf_members": native_elf_members,
        "payload_closure": payload_closure,
    }
