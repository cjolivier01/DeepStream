# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import base64
import binascii
import csv
import hashlib
import io
import os
import posixpath
import re
import stat
import struct
import tarfile
import zipfile
import zlib
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO

_READ_CHUNK = 1024 * 1024
_MAX_TEXT_BYTES = 64 * 1024 * 1024
_MAX_SYMLINK_BYTES = 1024 * 1024
_MAX_DEB_BYTES = 2 * 1024 * 1024 * 1024
_MAX_ELF_BYTES = 2 * 1024 * 1024 * 1024
_SHA256_PREFIX = "sha256:"
_AR_MAGIC = b"!<arch>\n"
_THIN_AR_MAGIC = b"!<thin>\n"
_MAINTAINER_SCRIPTS = {"preinst", "postinst", "prerm", "postrm"}
_FIELD_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*\Z")
_SHA256_B64 = re.compile(r"[A-Za-z0-9_-]{43}\Z")


def _fail(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _digest_bytes(data: bytes) -> str:
    return _SHA256_PREFIX + hashlib.sha256(data).hexdigest()


def _hash_stream(stream: BinaryIO, label: str, expected_size: int | None = None) -> str:
    digest = hashlib.sha256()
    total = 0
    while True:
        chunk = stream.read(_READ_CHUNK)
        if not chunk:
            break
        total += len(chunk)
        if expected_size is not None:
            _fail(total <= expected_size, f"truncated size metadata for {label}")
        digest.update(chunk)
    if expected_size is not None:
        _fail(total == expected_size, f"size mismatch while reading {label}")
    return _SHA256_PREFIX + digest.hexdigest()


def _checked_range(offset: int, size: int, available: int, label: str) -> tuple[int, int]:
    _fail(isinstance(offset, int) and isinstance(size, int), f"noninteger range for {label}")
    _fail(offset >= 0 and size >= 0, f"negative range for {label}")
    _fail(offset <= available and size <= available - offset, f"out-of-bounds {label}: offset {offset}, size {size}, available {available}")
    return offset, offset + size


def _slice(data: bytes, offset: int, size: int, label: str) -> bytes:
    start, end = _checked_range(offset, size, len(data), label)
    return data[start:end]


def _unpack(fmt: str, data: bytes, offset: int, label: str) -> tuple[Any, ...]:
    try:
        return struct.unpack_from(fmt, data, offset)
    except struct.error as error:
        raise ValueError(f"truncated {label} at offset {offset}") from error


def _decode(data: bytes, label: str, errors: str = "strict") -> str:
    try:
        return data.decode("utf-8", errors=errors)
    except UnicodeDecodeError as error:
        raise ValueError(f"invalid UTF-8 in {label}") from error


def _cstring(table: bytes, offset: int, label: str) -> str:
    _fail(0 <= offset < len(table), f"string offset {offset} outside {label}")
    end = table.find(b"\0", offset)
    _fail(end >= 0, f"unterminated string at offset {offset} in {label}")
    return _decode(table[offset:end], label, errors="surrogateescape")


def _canonical_path(path: str, label: str) -> str:
    _fail(isinstance(path, str) and bool(path), f"empty path for {label}")
    _fail("\0" not in path, f"NUL in path for {label}")
    _fail("\\" not in path, f"backslash in path for {label}: {path!r}")
    parsed = PurePosixPath(path)
    _fail(not parsed.is_absolute(), f"absolute path for {label}: {path!r}")
    _fail(path == parsed.as_posix(), f"noncanonical path for {label}: {path!r}")
    _fail(all(part not in {"", ".", ".."} for part in parsed.parts), f"unsafe path for {label}: {path!r}")
    return path


def _archive_member_path(path: str, directory: bool, label: str) -> str:
    if directory and path.endswith("/") and not path.endswith("//"):
        path = path[:-1]
    return _canonical_path(path, label)


def _resolved_link(path: str, target: str, kind: str, label: str) -> str:
    _fail(isinstance(target, str) and bool(target), f"empty link target for {label}:{path}")
    _fail("\0" not in target and "\\" not in target, f"unsafe link target for {label}:{path}")
    _fail(not PurePosixPath(target).is_absolute(), f"absolute link target for {label}:{path}")
    base = "" if kind == "hardlink" else posixpath.dirname(path)
    resolved = posixpath.normpath(posixpath.join(base, target))
    _fail(resolved != ".." and not resolved.startswith("../"), f"escaping link target for {label}:{path}")
    return resolved


def _parent_paths(path: str) -> list[str]:
    parts = path.split("/")
    return ["/".join(parts[:index]) for index in range(1, len(parts))]


def _validate_entries(entries: list[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
    by_path: dict[str, dict[str, Any]] = {}
    for entry in entries:
        path = entry["path"]
        _fail(path not in by_path, f"duplicate or cross-type path in {label}: {path}")
        _fail(entry["type"] in {"file", "directory", "symlink", "hardlink"}, f"unsupported entry type in {label}: {path}")
        by_path[path] = entry
    required_directories = {parent for path in by_path for parent in _parent_paths(path)}
    for path in sorted(required_directories):
        if path in by_path:
            _fail(by_path[path]["type"] == "directory", f"nondirectory path has children in {label}: {path}")
    for entry in entries:
        if entry["type"] not in {"symlink", "hardlink"}:
            continue
        pending = _resolved_link(entry["path"], entry["target"], entry["type"], label)
        seen = {entry["path"]}
        while True:
            if pending == ".":
                terminal = "directory"
                break
            parts = pending.split("/")
            restarted = False
            for index, part in enumerate(parts):
                prefix = "/".join(parts[:index + 1])
                remainder = "/".join(parts[index + 1:])
                target = by_path.get(prefix)
                if target is not None and target["type"] in {"symlink", "hardlink"}:
                    _fail(not remainder or target["type"] != "hardlink", f"hardlink used as a directory in {label}: {prefix}")
                    _fail(prefix not in seen, f"link cycle in {label}: {entry['path']}")
                    seen.add(prefix)
                    resolved = _resolved_link(prefix, target["target"], target["type"], label)
                    combined = resolved if not remainder else remainder if resolved == "." else posixpath.join(resolved, remainder)
                    pending = posixpath.normpath(combined)
                    _fail(pending != ".." and not pending.startswith("../"), f"escaping link chain in {label}: {entry['path']}")
                    restarted = True
                    break
                if target is None:
                    _fail(prefix in required_directories, f"dangling link in {label}: {entry['path']} (missing {prefix})")
                    if not remainder:
                        terminal = "directory"
                        break
                    continue
                if not remainder:
                    terminal = target["type"]
                    break
                _fail(target["type"] == "directory", f"nondirectory link path component in {label}: {prefix}")
            if restarted:
                continue
            break
        _fail(entry["type"] != "hardlink" or terminal == "file", f"hardlink does not end in a file in {label}: {entry['path']}")
    return by_path


def _read_path_bounded(path: Path, limit: int, label: str) -> bytes:
    try:
        size = path.stat().st_size
        _fail(0 <= size <= limit, f"{label} is too large for bounded in-memory inspection: {size} bytes")
        result = bytearray()
        with path.open("rb") as stream:
            while True:
                chunk = stream.read(min(_READ_CHUNK, limit + 1 - len(result)))
                if not chunk:
                    break
                result.extend(chunk)
                _fail(len(result) <= limit, f"{label} exceeds the {limit}-byte inspection limit")
        return bytes(result)
    except OSError as error:
        raise ValueError(f"cannot read {label}: {error}") from error


def _read_zip_bytes(archive: zipfile.ZipFile, info: zipfile.ZipInfo, limit: int, label: str) -> bytes:
    _fail(0 <= info.file_size <= limit, f"ZIP member is too large for bounded reading: {label} ({info.file_size} bytes)")
    result = bytearray()
    try:
        with archive.open(info, "r") as stream:
            while True:
                chunk = stream.read(min(_READ_CHUNK, limit + 1 - len(result)))
                if not chunk:
                    break
                result.extend(chunk)
                _fail(len(result) <= limit, f"ZIP member exceeds its inspection limit: {label}")
    except (zipfile.BadZipFile, RuntimeError, NotImplementedError, EOFError, OSError, zlib.error) as error:
        raise ValueError(f"cannot read ZIP member {label}: {error}") from error
    _fail(len(result) == info.file_size, f"ZIP member size mismatch for {label}")
    return bytes(result)


class _ELFImage:
    def __init__(self, data: bytes, label: str) -> None:
        self.data = data
        self.label = label
        _fail(isinstance(data, bytes), f"{label} input must be bytes")
        _fail(len(data) >= 16, f"truncated ELF identification in {label}")
        _fail(data[:4] == b"\x7fELF", f"invalid ELF magic in {label}")
        self.ei_class = data[4]
        self.ei_data = data[5]
        _fail(self.ei_class in {1, 2}, f"unsupported ELF class {self.ei_class} in {label}")
        _fail(self.ei_data in {1, 2}, f"unsupported ELF data encoding {self.ei_data} in {label}")
        _fail(data[6] == 1, f"unsupported ELF identification version in {label}")
        self.is64 = self.ei_class == 2
        self.endian = "<" if self.ei_data == 1 else ">"
        self.section_struct = struct.Struct(self.endian + ("IIQQQQIIQQ" if self.is64 else "IIIIIIIIII"))
        self.program_struct = struct.Struct(self.endian + ("IIQQQQQQ" if self.is64 else "IIIIIIII"))
        self.symbol_struct = struct.Struct(self.endian + ("IBBHQQ" if self.is64 else "IIIBBH"))
        self.dynamic_struct = struct.Struct(self.endian + ("qQ" if self.is64 else "iI"))
        header_fmt = self.endian + ("HHIQQQIHHHHHH" if self.is64 else "HHIIIIIHHHHHH")
        values = _unpack(header_fmt, data, 16, f"ELF header in {label}")
        (
            self.e_type, self.e_machine, self.e_version, self.e_entry, self.phoff, self.shoff,
            self.e_flags, self.ehsize, self.phentsize, self.phnum,
            self.shentsize, self.shnum, self.shstrndx,
        ) = values
        expected_header = 64 if self.is64 else 52
        _fail(self.e_version == 1, f"unsupported ELF header version in {label}")
        _fail(self.ehsize == expected_header, f"invalid ELF header size {self.ehsize} in {label}")
        self.sections: list[dict[str, Any]] = []
        self.segments: list[dict[str, Any]] = []
        self.section_zero: dict[str, Any] | None = None
        self._parse_sections()
        self._parse_segments()

    def _raw_section(self, offset: int, index: int) -> dict[str, Any]:
        values = self.section_struct.unpack_from(self.data, offset)
        keys = ("name_offset", "type", "flags", "address", "offset", "size", "link", "info", "alignment", "entry_size")
        section = dict(zip(keys, values))
        section["index"] = index
        return section

    def _parse_sections(self) -> None:
        expected_size = self.section_struct.size
        if self.shoff == 0:
            _fail(self.shnum == 0, f"section count without a section table in {self.label}")
            _fail(self.shstrndx == 0, f"section-name index without a section table in {self.label}")
            _fail(self.phnum != 0xFFFF, f"extended program count without section zero in {self.label}")
            return
        _fail(self.shentsize >= expected_size, f"short section entries in {self.label}")
        _checked_range(self.shoff, self.shentsize, len(self.data), f"section zero in {self.label}")
        self.section_zero = self._raw_section(self.shoff, 0)
        _fail(self.section_zero["type"] == 0, f"section zero is not SHT_NULL in {self.label}")
        count = self.section_zero["size"] if self.shnum == 0 else self.shnum
        _fail(count > 0, f"empty extended section table in {self.label}")
        table_size = count * self.shentsize
        _checked_range(self.shoff, table_size, len(self.data), f"section table in {self.label}")
        for index in range(count):
            self.sections.append(self._raw_section(self.shoff + index * self.shentsize, index))
        shstrndx = self.section_zero["link"] if self.shstrndx == 0xFFFF else self.shstrndx
        _fail(shstrndx < count, f"section-name string index outside section table in {self.label}")
        for section in self.sections:
            if section["type"] != 8:
                _checked_range(section["offset"], section["size"], len(self.data), f"section {section['index']} in {self.label}")
        if shstrndx:
            shstr = self.sections[shstrndx]
            _fail(shstr["type"] == 3, f"section-name reference is not a string table in {self.label}")
            table = self.section_data(shstr)
            for section in self.sections:
                section["name"] = _cstring(table, section["name_offset"], f"section-name table in {self.label}")
        else:
            for section in self.sections:
                section["name"] = ""

    def _parse_segments(self) -> None:
        expected_size = self.program_struct.size
        count = self.section_zero["info"] if self.phnum == 0xFFFF else self.phnum
        if self.phnum == 0xFFFF:
            _fail(self.section_zero is not None, f"extended program count without section zero in {self.label}")
        if not count:
            return
        _fail(self.phoff != 0, f"program count without a program table in {self.label}")
        _fail(self.phentsize >= expected_size, f"short program entries in {self.label}")
        _checked_range(self.phoff, count * self.phentsize, len(self.data), f"program table in {self.label}")
        for index in range(count):
            values = self.program_struct.unpack_from(self.data, self.phoff + index * self.phentsize)
            if self.is64:
                kind, flags, offset, address, physical, file_size, memory_size, alignment = values
            else:
                kind, offset, address, physical, file_size, memory_size, flags, alignment = values
            _fail(file_size <= memory_size, f"program segment {index} has filesz larger than memsz in {self.label}")
            _checked_range(offset, file_size, len(self.data), f"program segment {index} in {self.label}")
            self.segments.append({
                "index": index, "type": kind, "flags": flags, "offset": offset,
                "address": address, "physical_address": physical, "file_size": file_size,
                "memory_size": memory_size, "alignment": alignment,
            })

    def section_data(self, section: dict[str, Any]) -> bytes:
        _fail(section["type"] != 8, f"NOBITS section has no physical bytes in {self.label}: {section['index']}")
        return _slice(self.data, section["offset"], section["size"], f"section {section['index']} in {self.label}")

    def linked_strings(self, section: dict[str, Any]) -> bytes:
        link = section["link"]
        _fail(0 < link < len(self.sections), f"cross-section string reference outside section table in {self.label}: section {section['index']}")
        strings = self.sections[link]
        _fail(strings["type"] == 3, f"cross-section reference is not a string table in {self.label}: section {section['index']} -> {link}")
        return self.section_data(strings)

    def segment_data(self, segment: dict[str, Any]) -> bytes:
        return _slice(self.data, segment["offset"], segment["file_size"], f"program segment {segment['index']} in {self.label}")

    def _va_candidates(self, address: int) -> list[tuple[int, dict[str, Any]]]:
        result = []
        for segment in self.segments:
            if segment["type"] != 1:
                continue
            relative = address - segment["address"]
            if 0 <= relative <= segment["file_size"]:
                result.append((segment["offset"] + relative, segment))
        return result

    def va_location(self, address: int, size: int, label: str) -> int:
        _fail(address >= 0 and size >= 0, f"negative virtual-address range for {label} in {self.label}")
        candidates = []
        for offset, segment in self._va_candidates(address):
            relative = address - segment["address"]
            if size <= segment["file_size"] - relative:
                candidates.append(offset)
        _fail(bool(candidates), f"unmapped or truncated virtual-address range for {label} in {self.label}")
        _fail(all(offset == candidates[0] for offset in candidates), f"ambiguous virtual-address mapping for {label} in {self.label}")
        _checked_range(candidates[0], size, len(self.data), f"virtual-address range for {label} in {self.label}")
        return candidates[0]

    def va_read(self, address: int, size: int, label: str) -> bytes:
        offset = self.va_location(address, size, label)
        return _slice(self.data, offset, size, label)

    def va_available(self, address: int, label: str) -> int:
        candidates = []
        for offset, segment in self._va_candidates(address):
            relative = address - segment["address"]
            available = segment["file_size"] - relative
            candidates.append((offset, available))
        _fail(bool(candidates), f"unmapped virtual address for {label} in {self.label}")
        _fail(all(item[0] == candidates[0][0] for item in candidates), f"ambiguous virtual address for {label} in {self.label}")
        return min(item[1] for item in candidates)

    def dynamic_tags(self, data: bytes, origin: str) -> list[tuple[int, int]]:
        size = self.dynamic_struct.size
        _fail(len(data) % size == 0, f"partial dynamic entry in {self.label}:{origin}")
        tags = []
        terminated = False
        for offset in range(0, len(data), size):
            tag, value = self.dynamic_struct.unpack_from(data, offset)
            if tag == 0:
                terminated = True
                trailing = data[offset + size:]
                _fail(all(byte == 0 for byte in trailing), f"nonzero data after DT_NULL in {self.label}:{origin}")
                break
            tags.append((tag, value))
        _fail(terminated, f"unterminated dynamic table in {self.label}:{origin}")
        return tags

    @staticmethod
    def one_tag(tags: list[tuple[int, int]], wanted: int) -> int | None:
        values = [value for tag, value in tags if tag == wanted]
        _fail(len(set(values)) <= 1, f"conflicting dynamic tag {wanted}")
        return values[0] if values else None

    def consume_dynamic(self, tags: list[tuple[int, int]], strings: bytes, result: dict[str, Any]) -> None:
        for tag, value in tags:
            if tag not in {1, 14, 15, 29}:
                continue
            text = _cstring(strings, value, f"dynamic string table in {self.label}")
            if tag == 1:
                result["needed"].append(text)
            elif tag == 14:
                _fail(result["soname"] in {None, text}, f"conflicting SONAME values in {self.label}")
                result["soname"] = text
            else:
                key = "rpath" if tag == 15 else "runpath"
                if text:
                    result[key].extend(text.split(":"))

    def extended_symbol_indexes(self, section_index: int, count: int) -> bytes | None:
        matches = [section for section in self.sections if section["type"] == 18 and section["link"] == section_index]
        _fail(len(matches) <= 1, f"multiple extended-index tables for dynamic symbols in {self.label}:{section_index}")
        if not matches:
            return None
        table = matches[0]
        _fail(table["entry_size"] in {0, 4}, f"invalid extended-index entry size in {self.label}:{table['index']}")
        data = self.section_data(table)
        _fail(len(data) % 4 == 0 and len(data) >= count * 4, f"short extended-index table in {self.label}:{table['index']}")
        return data

    def symbol_name_and_export(self, data: bytes, offset: int, strings: bytes, extended: bytes | None, symbol_index: int) -> str | None:
        values = self.symbol_struct.unpack_from(data, offset)
        if self.is64:
            name_offset, info, other, section_index, value, size = values
        else:
            name_offset, value, size, info, other, section_index = values
        if section_index == 0xFFFF:
            _fail(extended is not None, f"missing extended section index for symbol {symbol_index} in {self.label}")
            section_index = _unpack(self.endian + "I", extended, symbol_index * 4, f"extended symbol index in {self.label}")[0]
        name = _cstring(strings, name_offset, f"dynamic symbol string table in {self.label}")
        if self.sections and 0 < section_index < 0xFF00:
            _fail(section_index < len(self.sections), f"symbol {symbol_index} has an out-of-range section index in {self.label}")
        if section_index == 0 or info >> 4 not in {1, 2}:
            return None
        return name or None

    def section_exports(self, section: dict[str, Any]) -> list[str]:
        strings = self.linked_strings(section)
        stride = section["entry_size"] or self.symbol_struct.size
        _fail(stride >= self.symbol_struct.size, f"short dynamic symbol entries in {self.label}:{section['index']}")
        data = self.section_data(section)
        _fail(len(data) % stride == 0, f"partial dynamic symbol in {self.label}:{section['index']}")
        count = len(data) // stride
        extended = self.extended_symbol_indexes(section["index"], count)
        exports = []
        for index in range(count):
            name = self.symbol_name_and_export(data, index * stride, strings, extended, index)
            if name is not None:
                exports.append(name)
        return exports

    def gnu_symbol_count(self, address: int) -> int:
        header = self.va_read(address, 16, "GNU hash header")
        buckets, symbol_offset, bloom_size, bloom_shift = struct.unpack(self.endian + "IIII", header)
        word_size = 8 if self.is64 else 4
        buckets_address = address + 16 + bloom_size * word_size
        _checked_range(0, 16 + bloom_size * word_size + buckets * 4, self.va_available(address, "GNU hash table"), f"GNU hash table in {self.label}")
        maximum = None
        chain_cache: dict[int, int] = {}
        for bucket_index in range(buckets):
            bucket = _unpack(self.endian + "I", self.data, self.va_location(buckets_address + bucket_index * 4, 4, "GNU hash bucket"), "GNU hash bucket")[0]
            if bucket == 0:
                continue
            _fail(bucket >= symbol_offset, f"GNU hash bucket precedes symbol offset in {self.label}")
            index = bucket
            visited = set()
            while True:
                if index in chain_cache:
                    end = chain_cache[index]
                    maximum = max(maximum or end, end)
                    break
                _fail(index not in visited, f"GNU hash chain cycle in {self.label}")
                visited.add(index)
                chain_index = index - symbol_offset
                chain_address = buckets_address + buckets * 4 + chain_index * 4
                available = self.va_available(chain_address, "GNU hash chain")
                _fail(available >= 4, f"unterminated GNU hash chain in {self.label}")
                value = self.va_read(chain_address, 4, "GNU hash chain")
                chain = struct.unpack(self.endian + "I", value)[0]
                maximum = max(maximum or index, index)
                if chain & 1:
                    for visited_index in visited:
                        chain_cache[visited_index] = index
                    break
                index += 1
                _fail(index - symbol_offset <= len(self.data) // 4, f"GNU hash chain exceeds physical file in {self.label}")
        return max(symbol_offset, (maximum + 1) if maximum is not None else symbol_offset)

    def segment_exports(self, tags: list[tuple[int, int]], strings: bytes) -> list[str]:
        symbol_address = self.one_tag(tags, 6)
        if symbol_address is None:
            return []
        entry_size = self.one_tag(tags, 11)
        _fail(entry_size is not None and entry_size >= self.symbol_struct.size, f"invalid DT_SYMENT in {self.label}")
        hash_address = self.one_tag(tags, 4)
        gnu_address = self.one_tag(tags, 0x6FFFFEF5)
        string_address = self.one_tag(tags, 5)
        if hash_address is not None:
            header = self.va_read(hash_address, 8, "ELF hash header")
            _, count = struct.unpack(self.endian + "II", header)
        elif gnu_address is not None:
            count = self.gnu_symbol_count(gnu_address)
        else:
            _fail(string_address is not None and string_address > symbol_address, f"cannot bound sectionless dynamic symbol table in {self.label}")
            distance = string_address - symbol_address
            _fail(distance % entry_size == 0, f"unaligned sectionless dynamic symbol table in {self.label}")
            count = distance // entry_size
        available = self.va_available(symbol_address, "dynamic symbol table")
        _fail(count <= available // entry_size, f"dynamic symbol count exceeds physical segment in {self.label}")
        exports = []
        for index in range(count):
            data = self.va_read(symbol_address + index * entry_size, self.symbol_struct.size, "dynamic symbol")
            name = self.symbol_name_and_export(data, 0, strings, None, index)
            if name is not None:
                exports.append(name)
        return exports

    def note_backends(self, data: bytes, origin: str) -> list[tuple[int, int, bytes]]:
        errors = []
        for alignment in (4, 8):
            parsed = []
            try:
                offset = 0
                while offset < len(data):
                    remaining = data[offset:]
                    if len(remaining) < 12:
                        _fail(all(byte == 0 for byte in remaining), f"truncated note header in {self.label}:{origin}")
                        break
                    namesz, descsz, note_type = _unpack(self.endian + "III", data, offset, f"note in {self.label}:{origin}")
                    name_start = offset + 12
                    name_end = name_start + namesz
                    desc_start = name_start + ((namesz + alignment - 1) // alignment) * alignment
                    desc_end = desc_start + descsz
                    _checked_range(name_start, namesz, len(data), f"note name in {self.label}:{origin}")
                    _checked_range(desc_start, descsz, len(data), f"note descriptor in {self.label}:{origin}")
                    next_offset = desc_start + ((descsz + alignment - 1) // alignment) * alignment
                    if next_offset > len(data) and desc_end == len(data):
                        next_offset = desc_end
                    _fail(next_offset <= len(data), f"truncated note padding in {self.label}:{origin}")
                    raw_name = data[name_start:name_end]
                    name = raw_name[:-1] if raw_name.endswith(b"\0") else raw_name
                    if name == b"DEEPSTREAM":
                        descriptor = data[desc_start:desc_end]
                        unterminated = descriptor[:-1] if descriptor.endswith(b"\0") else descriptor
                        for backend in (b"amd", b"nvidia"):
                            if unterminated == backend:
                                parsed.append((offset, note_type, backend))
                    _fail(next_offset > offset, f"nonadvancing note parser in {self.label}:{origin}")
                    offset = next_offset
            except ValueError as error:
                errors.append(error)
            else:
                return parsed
        raise ValueError(f"invalid note records in {self.label}:{origin}: {errors[0]}") from errors[0]

    def inspect(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "class": self.ei_class,
            "data": self.ei_data,
            "machine": self.e_machine,
            "elf_class": "ELF64" if self.is64 else "ELF32",
            "class_name": "ELF64" if self.is64 else "ELF32",
            "endianness": "little" if self.ei_data == 1 else "big",
            "backend_notes": [],
            "exported_symbols": [],
            "needed": [],
            "rpath": [],
            "runpath": [],
            "soname": None,
        }
        backend_notes = []
        seen_notes = set()
        note_regions = []
        for section in self.sections:
            if section["type"] == 7:
                note_regions.append((section["offset"], self.section_data(section), f"section {section['index']}"))
        for segment in self.segments:
            if segment["type"] == 4:
                note_regions.append((segment["offset"], self.segment_data(segment), f"segment {segment['index']}"))
        for base, data, origin in note_regions:
            for offset, note_type, backend in self.note_backends(data, origin):
                identity = (base + offset, note_type, backend)
                if identity not in seen_notes:
                    seen_notes.add(identity)
                    backend_notes.append(backend.decode("ascii"))
        result["backend_notes"] = list(dict.fromkeys(backend_notes))
        dynamic_sections = [section for section in self.sections if section["type"] == 6]
        symbol_sections = [section for section in self.sections if section["type"] == 11]
        exports = []
        if dynamic_sections:
            for section in dynamic_sections:
                _fail(section["entry_size"] in {0, self.dynamic_struct.size}, f"invalid dynamic entry size in {self.label}:{section['index']}")
                strings = self.linked_strings(section)
                tags = self.dynamic_tags(self.section_data(section), f"section {section['index']}")
                string_address = self.one_tag(tags, 5)
                string_size = self.one_tag(tags, 10)
                _fail((string_address is None) == (string_size is None), f"unpaired DT_STRTAB/DT_STRSZ in {self.label}:{section['index']}")
                if string_address is not None and string_size is not None:
                    string_section = self.sections[section["link"]]
                    _fail(string_address == string_section["address"], f"DT_STRTAB does not reference its linked string section in {self.label}:{section['index']}")
                    _fail(string_size <= len(strings), f"DT_STRSZ exceeds its linked string section in {self.label}:{section['index']}")
                    strings = strings[:string_size]
                self.consume_dynamic(tags, strings, result)
            for section in symbol_sections:
                exports.extend(self.section_exports(section))
        else:
            dynamic_segments = [segment for segment in self.segments if segment["type"] == 2]
            for segment in dynamic_segments:
                tags = self.dynamic_tags(self.segment_data(segment), f"segment {segment['index']}")
                string_tags = [tag for tag, _ in tags if tag in {1, 14, 15, 29}]
                string_address = self.one_tag(tags, 5)
                string_size = self.one_tag(tags, 10)
                if string_tags or self.one_tag(tags, 6) is not None:
                    _fail(string_address is not None and string_size is not None, f"missing DT_STRTAB/DT_STRSZ in {self.label}")
                    strings = self.va_read(string_address, string_size, "dynamic string table")
                    self.consume_dynamic(tags, strings, result)
                    exports.extend(self.segment_exports(tags, strings))
        result["exported_symbols"] = sorted(set(exports))
        return result


def inspect_elf_bytes(data: bytes, label: str = "ELF") -> dict[str, Any]:
    return _ELFImage(data, label).inspect()


def snapshot_tree(root: Path) -> dict[str, Any]:
    root = Path(root)
    label = str(root)
    try:
        root_stat = os.lstat(root)
    except OSError as error:
        raise ValueError(f"cannot lstat snapshot root {label}: {error}") from error
    _fail(stat.S_ISDIR(root_stat.st_mode), f"snapshot root is not a physical directory: {label}")
    entries: list[dict[str, Any]] = []

    def walk(directory: Path, prefix: str) -> None:
        try:
            with os.scandir(directory) as children:
                names = sorted(child.name for child in children)
        except OSError as error:
            raise ValueError(f"cannot enumerate snapshot directory {directory}: {error}") from error
        for name in names:
            path = directory / name
            relative = _canonical_path(prefix + name, f"snapshot tree {label}")
            try:
                metadata = os.lstat(path)
            except OSError as error:
                raise ValueError(f"cannot lstat snapshot entry {path}: {error}") from error
            mode = metadata.st_mode
            if stat.S_ISDIR(mode):
                entries.append({"path": relative, "type": "directory"})
                walk(path, relative + "/")
            elif stat.S_ISREG(mode):
                try:
                    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                    descriptor = os.open(path, flags)
                    try:
                        opened = os.fstat(descriptor)
                        _fail(stat.S_ISREG(opened.st_mode), f"snapshot entry changed type while reading: {relative}")
                        _fail((opened.st_dev, opened.st_ino) == (metadata.st_dev, metadata.st_ino), f"snapshot entry changed identity while reading: {relative}")
                        with os.fdopen(descriptor, "rb", closefd=False) as stream:
                            digest = _hash_stream(stream, f"snapshot file {relative}", metadata.st_size)
                    finally:
                        os.close(descriptor)
                except OSError as error:
                    raise ValueError(f"cannot read snapshot file {path}: {error}") from error
                entries.append({"path": relative, "type": "file", "digest": digest})
            elif stat.S_ISLNK(mode):
                try:
                    target = os.readlink(path)
                except OSError as error:
                    raise ValueError(f"cannot read snapshot symlink {path}: {error}") from error
                _resolved_link(relative, target, "symlink", f"snapshot tree {label}")
                entries.append({"path": relative, "type": "symlink", "target": target})
            else:
                raise ValueError(f"special file is not allowed in snapshot tree: {relative}")

    walk(root, "")
    entries.sort(key=lambda entry: entry["path"])
    _validate_entries(entries, f"snapshot tree {label}")
    return {"entries": entries}


def debian_ar_members(data: bytes, label: str = "deb") -> dict[str, bytes]:
    _fail(isinstance(data, bytes), f"{label} input must be bytes")
    _fail(not data.startswith(_THIN_AR_MAGIC), f"thin Debian archives are unsupported for {label}")
    _fail(data.startswith(_AR_MAGIC), f"invalid Debian ar magic in {label}")
    raw_members = []
    offset = len(_AR_MAGIC)
    while offset < len(data):
        _fail(len(data) - offset >= 60, f"truncated ar header in {label} at offset {offset}")
        header = data[offset:offset + 60]
        _fail(header[58:] == b"`\n", f"invalid ar header terminator in {label} at offset {offset}")
        name_field = _decode(header[:16], f"ar member name in {label}").rstrip()
        try:
            size_field = header[48:58].decode("ascii").strip()
        except UnicodeDecodeError as error:
            raise ValueError(f"non-ASCII ar member size in {label} at offset {offset}") from error
        _fail(size_field.isdigit() and len(size_field) <= 20, f"invalid ar member size in {label} at offset {offset}")
        size = int(size_field)
        content_start = offset + 60
        content = _slice(data, content_start, size, f"ar member {name_field!r} in {label}")
        raw_members.append((name_field, content, offset))
        offset = content_start + size
        if size & 1:
            _fail(offset < len(data) and data[offset] == 0x0A, f"missing ar padding byte in {label} after {name_field!r}")
            offset += 1
    gnu_table = None
    for name, content, _ in raw_members:
        if name == "//":
            _fail(gnu_table is None, f"duplicate GNU ar name table in {label}")
            gnu_table = content
    result: dict[str, bytes] = {}
    for name, content, member_offset in raw_members:
        if name in {"/", "//", "/SYM64/"}:
            continue
        if name.startswith("#1/"):
            length_text = name[3:]
            _fail(length_text.isdigit(), f"invalid BSD extended ar name in {label} at offset {member_offset}")
            name_length = int(length_text)
            _fail(name_length <= len(content), f"truncated BSD extended ar name in {label}")
            name_bytes = content[:name_length].rstrip(b"\0")
            content = content[name_length:]
            name = _decode(name_bytes, f"BSD ar member name in {label}", errors="surrogateescape")
        elif re.fullmatch(r"/[0-9]+", name):
            _fail(gnu_table is not None, f"GNU ar long name without a name table in {label}")
            name_offset = int(name[1:])
            _fail(name_offset < len(gnu_table), f"GNU ar name offset outside name table in {label}")
            _fail(name_offset == 0 or gnu_table[name_offset - 1] in {0x0A, 0x00}, f"GNU ar name offset is not an entry boundary in {label}")
            remainder = gnu_table[name_offset:]
            delimiter = remainder.find(b"/\n")
            if delimiter < 0:
                delimiter = remainder.find(b"\n")
            if delimiter < 0:
                nul = remainder.find(b"\0")
                delimiter = nul if nul >= 0 else len(remainder)
            name = _decode(remainder[:delimiter], f"GNU ar long member name in {label}", errors="surrogateescape")
        else:
            if name.endswith("/"):
                name = name[:-1]
        name = _canonical_path(name, f"ar member in {label}")
        _fail(name not in result, f"duplicate ar member in {label}: {name}")
        result[name] = content
    return result


def _inspect_tar_open(archive: tarfile.TarFile, label: str) -> dict[str, Any]:
    entries = []
    try:
        for member in archive:
            _fail(member.size >= 0, f"negative tar member size in {label}: {member.name}")
            if member.isfile():
                kind = "file"
            elif member.isdir():
                kind = "directory"
            elif member.issym():
                kind = "symlink"
            elif member.islnk():
                kind = "hardlink"
            else:
                raise ValueError(f"special or unsupported tar member in {label}: {member.name}")
            path = _archive_member_path(member.name, kind == "directory", label)
            entry: dict[str, Any] = {"path": path, "type": kind}
            if kind == "file":
                stream = archive.extractfile(member)
                _fail(stream is not None, f"cannot open physical tar member in {label}: {path}")
                with stream:
                    entry["digest"] = _hash_stream(stream, f"{label}:{path}", member.size)
            elif kind in {"symlink", "hardlink"}:
                entry["target"] = member.linkname
                _resolved_link(path, member.linkname, kind, label)
            elif member.size:
                raise ValueError(f"directory tar member has payload data in {label}: {path}")
            entries.append(entry)
    except (tarfile.TarError, EOFError, OSError, zlib.error) as error:
        raise ValueError(f"invalid tar archive {label}: {error}") from error
    _validate_entries(entries, label)
    return {"format": "tar", "entries": entries}


def _inspect_tar_bytes(data: bytes, label: str) -> dict[str, Any]:
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as archive:
            return _inspect_tar_open(archive, label)
    except tarfile.TarError as error:
        raise ValueError(f"unsupported or malformed nested tar archive {label}: {error}") from error


def _zip_kind(info: zipfile.ZipInfo, label: str) -> str:
    mode = (info.external_attr >> 16) & 0xFFFF
    file_type = stat.S_IFMT(mode)
    if stat.S_ISLNK(mode):
        _fail(info.create_system == 3, f"unsupported non-Unix ZIP symlink encoding in {label}: {info.filename}")
        return "symlink"
    if info.create_system != 3 and file_type == stat.S_IFLNK:
        raise ValueError(f"unsupported ZIP symlink encoding in {label}: {info.filename}")
    if info.create_system == 0 and info.external_attr & 0x400:
        raise ValueError(f"unsupported ZIP reparse-point member in {label}: {info.filename}")
    directory = info.is_dir() or (info.create_system == 0 and bool(info.external_attr & 0x10))
    if file_type == stat.S_IFDIR or directory:
        return "directory"
    if file_type in {0, stat.S_IFREG}:
        return "file"
    raise ValueError(f"special or unsupported ZIP member in {label}: {info.filename}")


def _inspect_zip(path: Path) -> tuple[dict[str, Any], dict[str, zipfile.ZipInfo]]:
    label = str(path)
    entries = []
    infos = {}
    try:
        with zipfile.ZipFile(path, "r") as archive:
            for info in archive.infolist():
                _fail(not info.flag_bits & 0x1, f"encrypted ZIP member in {label}: {info.filename}")
                kind = _zip_kind(info, label)
                member_path = _archive_member_path(info.filename, kind == "directory", label)
                _fail(member_path not in infos, f"duplicate or cross-type ZIP path in {label}: {member_path}")
                infos[member_path] = info
                entry: dict[str, Any] = {"path": member_path, "type": kind}
                if kind == "file":
                    with archive.open(info, "r") as stream:
                        entry["digest"] = _hash_stream(stream, f"{label}:{member_path}", info.file_size)
                elif kind == "symlink":
                    target_bytes = _read_zip_bytes(archive, info, _MAX_SYMLINK_BYTES, f"{label}:{member_path}")
                    entry["target"] = _decode(target_bytes, f"ZIP symlink target {label}:{member_path}", errors="surrogateescape")
                    _resolved_link(member_path, entry["target"], "symlink", label)
                elif info.file_size:
                    raise ValueError(f"directory ZIP member has payload data in {label}: {member_path}")
                entries.append(entry)
    except (zipfile.BadZipFile, RuntimeError, NotImplementedError, EOFError, OSError, zlib.error) as error:
        raise ValueError(f"invalid ZIP archive {label}: {error}") from error
    _validate_entries(entries, label)
    return {"format": "zip", "entries": entries}, infos


def _parse_control_fields(text: str, label: str) -> dict[str, str]:
    _fail("\0" not in text, f"NUL in Debian control text {label}")
    fields: dict[str, str] = {}
    canonical_names = {}
    current = None
    paragraph_ended = False
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line:
            paragraph_ended = True
            current = None
            continue
        _fail(not paragraph_ended, f"multiple paragraphs in Debian control text {label}")
        if line.startswith((" ", "\t")):
            _fail(current is not None, f"continuation without a field in {label}:{line_number}")
            continuation = line.strip()
            if continuation:
                fields[current] += (" " if fields[current] else "") + continuation
            continue
        _fail(":" in line, f"invalid Debian control field in {label}:{line_number}")
        name, value = line.split(":", 1)
        _fail(bool(_FIELD_NAME.fullmatch(name)), f"invalid Debian control field name in {label}:{line_number}")
        folded = name.casefold()
        _fail(folded not in canonical_names, f"duplicate singleton Debian control field in {label}: {name}")
        canonical_names[folded] = name
        fields[name] = value.strip()
        current = name
    _fail(bool(fields), f"empty Debian control fields in {label}")
    return fields


def _inspect_debian(path: Path) -> dict[str, Any]:
    label = str(path)
    data = _read_path_bounded(path, _MAX_DEB_BYTES, f"Debian archive {label}")
    members = debian_ar_members(data, label)
    _fail("debian-binary" in members, f"missing debian-binary member in {label}")
    _fail(members["debian-binary"] in {b"2.0", b"2.0\n"}, f"unsupported Debian binary format in {label}")
    controls = [name for name in members if re.fullmatch(r"control\.tar(?:\.[A-Za-z0-9]+)?", name)]
    payloads = [name for name in members if re.fullmatch(r"data\.tar(?:\.[A-Za-z0-9]+)?", name)]
    _fail(len(controls) == 1, f"Debian archive must have one control.tar member in {label}")
    _fail(len(payloads) == 1, f"Debian archive must have one data.tar member in {label}")
    control = _inspect_tar_bytes(members[controls[0]], f"{label}:{controls[0]}")
    payload = _inspect_tar_bytes(members[payloads[0]], f"{label}:{payloads[0]}")
    control_by_path = {entry["path"]: entry for entry in control["entries"]}
    control_entry = control_by_path.get("control")
    _fail(control_entry is not None and control_entry["type"] == "file", f"missing physical Debian control file in {label}")
    try:
        control_tar = tarfile.open(fileobj=io.BytesIO(members[controls[0]]), mode="r:*")
    except tarfile.TarError as error:
        raise ValueError(f"cannot reopen Debian control archive in {label}: {error}") from error
    scripts = {}
    with control_tar:
        control_member = control_tar.getmember("control")
        stream = control_tar.extractfile(control_member)
        _fail(stream is not None, f"cannot read Debian control file in {label}")
        with stream:
            control_bytes = stream.read(_MAX_TEXT_BYTES + 1)
            _fail(len(control_bytes) <= _MAX_TEXT_BYTES and len(control_bytes) == control_member.size, f"oversized or truncated Debian control file in {label}")
        for name in sorted(_MAINTAINER_SCRIPTS):
            entry = control_by_path.get(name)
            if entry is None:
                continue
            _fail(entry["type"] == "file", f"Debian maintainer script is not a file in {label}: {name}")
            member = control_tar.getmember(name)
            stream = control_tar.extractfile(member)
            _fail(stream is not None, f"cannot read Debian maintainer script in {label}: {name}")
            with stream:
                script_bytes = stream.read(_MAX_TEXT_BYTES + 1)
                _fail(len(script_bytes) <= _MAX_TEXT_BYTES and len(script_bytes) == member.size, f"oversized or truncated Debian maintainer script in {label}: {name}")
            scripts[name] = _decode(script_bytes, f"Debian maintainer script {label}:{name}")
    control_text = _decode(control_bytes, f"Debian control file {label}")
    ar_entries = [{"path": name, "type": "file", "digest": _digest_bytes(content)} for name, content in members.items()]
    return {
        "format": "debian",
        "entries": payload["entries"],
        "payload_entries": payload["entries"],
        "control_entries": control["entries"],
        "ar_entries": ar_entries,
        "control_text": control_text,
        "control_fields": _parse_control_fields(control_text, f"{label}:control"),
        "maintainer_scripts": scripts,
    }


def inspect_archive(path: Path) -> dict[str, Any]:
    path = Path(path)
    try:
        _fail(path.is_file(), f"archive is not a regular file: {path}")
        with path.open("rb") as stream:
            magic = stream.read(8)
    except OSError as error:
        raise ValueError(f"cannot open archive {path}: {error}") from error
    if magic == _AR_MAGIC or magic == _THIN_AR_MAGIC:
        return _inspect_debian(path)
    if magic[:4] in {b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"}:
        result, _ = _inspect_zip(path)
        return result
    try:
        archive = tarfile.open(path, mode="r:*")
    except (tarfile.TarError, EOFError, OSError) as error:
        raise ValueError(f"unrecognized or unsupported archive format for {path}") from error
    with archive:
        return _inspect_tar_open(archive, str(path))


def _record_hash_matches(encoded: str, digest: str, label: str) -> None:
    _fail(encoded.startswith("sha256="), f"RECORD row must use sha256 for {label}")
    value = encoded.removeprefix("sha256=")
    _fail(bool(_SHA256_B64.fullmatch(value)), f"RECORD sha256 is not canonical urlsafe base64 for {label}")
    try:
        decoded = base64.urlsafe_b64decode(value + "=")
    except (binascii.Error, ValueError) as error:
        raise ValueError(f"invalid RECORD sha256 for {label}") from error
    _fail(len(decoded) == 32, f"invalid RECORD sha256 length for {label}")
    expected = _SHA256_PREFIX + decoded.hex()
    _fail(digest == expected, f"RECORD hash mismatch for {label}")


def inspect_wheel(path: Path) -> dict[str, Any]:
    path = Path(path)
    base, infos = _inspect_zip(path)
    _fail(base["format"] == "zip", f"wheel is not physically a ZIP archive: {path}")
    entries_by_path = {entry["path"]: entry for entry in base["entries"]}
    dist_info_names = set()
    for member_path, entry in entries_by_path.items():
        parts = member_path.split("/")
        first = parts[0]
        if first.endswith(".dist-info"):
            _fail(first != ".dist-info", f"empty dist-info distribution name in {path}: {member_path}")
            if len(parts) == 1:
                _fail(entry["type"] == "directory", f"dist-info path is not a directory in {path}: {member_path}")
            dist_info_names.add(first)
        for part in parts[1:]:
            _fail(not part.endswith(".dist-info"), f"nested dist-info directory in {path}: {member_path}")
    _fail(len(dist_info_names) == 1, f"wheel must have exactly one top-level dist-info directory: {path}")
    dist_info = next(iter(dist_info_names))
    metadata_path = f"{dist_info}/METADATA"
    wheel_path = f"{dist_info}/WHEEL"
    record_path = f"{dist_info}/RECORD"
    for required in (metadata_path, wheel_path, record_path):
        _fail(entries_by_path.get(required, {}).get("type") == "file", f"missing physical wheel member {required} in {path}")
    try:
        with zipfile.ZipFile(path, "r") as archive:
            metadata_bytes = _read_zip_bytes(archive, infos[metadata_path], _MAX_TEXT_BYTES, f"{path}:{metadata_path}")
            wheel_bytes = _read_zip_bytes(archive, infos[wheel_path], _MAX_TEXT_BYTES, f"{path}:{wheel_path}")
            record_bytes = _read_zip_bytes(archive, infos[record_path], _MAX_TEXT_BYTES, f"{path}:{record_path}")
    except (zipfile.BadZipFile, OSError) as error:
        raise ValueError(f"cannot reopen wheel {path}: {error}") from error
    metadata_text = _decode(metadata_bytes, f"wheel METADATA {path}")
    wheel_text = _decode(wheel_bytes, f"wheel WHEEL {path}")
    record_text = _decode(record_bytes, f"wheel RECORD {path}")
    try:
        rows = list(csv.reader(io.StringIO(record_text, newline=""), strict=True))
    except csv.Error as error:
        raise ValueError(f"invalid wheel RECORD CSV in {path}: {error}") from error
    recorded = set()
    for row_number, row in enumerate(rows, 1):
        _fail(len(row) == 3, f"wheel RECORD row {row_number} does not have three fields in {path}")
        member_path, encoded_hash, size_text = row
        member_path = _canonical_path(member_path, f"wheel RECORD row {row_number} in {path}")
        _fail(member_path not in recorded, f"duplicate wheel RECORD path in {path}: {member_path}")
        recorded.add(member_path)
        entry = entries_by_path.get(member_path)
        _fail(entry is not None, f"wheel RECORD references missing member in {path}: {member_path}")
        _fail(entry["type"] in {"file", "symlink"}, f"wheel RECORD path is not a byte-bearing member in {path}: {member_path}")
        if member_path == record_path and not encoded_hash and not size_text:
            continue
        _fail(bool(encoded_hash) and bool(size_text), f"wheel RECORD row lacks hash/size in {path}: {member_path}")
        _fail(size_text.isdigit() and len(size_text) <= 20, f"invalid wheel RECORD size in {path}: {member_path}")
        _fail(int(size_text) == infos[member_path].file_size, f"wheel RECORD size mismatch in {path}: {member_path}")
        if entry["type"] == "file":
            _record_hash_matches(encoded_hash, entry["digest"], f"{path}:{member_path}")
        else:
            with zipfile.ZipFile(path, "r") as archive:
                target = _read_zip_bytes(archive, infos[member_path], _MAX_SYMLINK_BYTES, f"{path}:{member_path}")
            _record_hash_matches(encoded_hash, _digest_bytes(target), f"{path}:{member_path}")
    byte_members = {member_path for member_path, entry in entries_by_path.items() if entry["type"] in {"file", "symlink"}}
    _fail(recorded == byte_members, f"wheel RECORD does not cover every physical byte-bearing member in {path}")
    native_elf_members = []
    try:
        with zipfile.ZipFile(path, "r") as archive:
            for member_path, entry in entries_by_path.items():
                if entry["type"] != "file":
                    continue
                info = infos[member_path]
                if info.file_size < 4:
                    continue
                try:
                    with archive.open(info, "r") as stream:
                        magic = stream.read(4)
                except (zipfile.BadZipFile, RuntimeError, NotImplementedError, EOFError, OSError, zlib.error) as error:
                    raise ValueError(f"cannot probe wheel member {path}:{member_path}: {error}") from error
                if magic != b"\x7fELF":
                    continue
                elf_bytes = _read_zip_bytes(archive, info, _MAX_ELF_BYTES, f"{path}:{member_path}")
                _fail(_digest_bytes(elf_bytes) == entry["digest"], f"wheel ELF digest changed during inspection: {member_path}")
                native_elf_members.append({
                    "path": member_path,
                    "digest": entry["digest"],
                    "inspection": inspect_elf_bytes(elf_bytes, f"{path}:{member_path}"),
                })
    except (zipfile.BadZipFile, OSError) as error:
        raise ValueError(f"cannot inspect native wheel members in {path}: {error}") from error
    base.update({
        "metadata_text": metadata_text,
        "wheel_text": wheel_text,
        "record_rows": rows,
        "native_elf_members": native_elf_members,
        "dist_info": dist_info,
    })
    return base
