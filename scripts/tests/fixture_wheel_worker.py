#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import base64
import hashlib
import io
import os
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path


def native_payload(work: Path, backend: str, third_party: bool) -> bytes:
    if third_party:
        source = work / "third-party.s"
        output = work / "libext.so"
        source.write_text(
            ".section .text\n"
            ".globl third_party_entry\n"
            ".type third_party_entry,@function\n"
            "third_party_entry:\nxor %eax, %eax\nret\n"
        )
        subprocess.run(
            [os.environ.get("CC", "cc"), "-shared", "-nostdlib", "-Wl,--build-id=none", "-Wl,-rpath,$ORIGIN", "-Wl,-soname,libext.so", "-x", "assembler", str(source), "-o", str(output)],
            check=True,
        )
    else:
        source = work / "probe.s"
        output = work / "libprobe.so"
        source.write_text(
            '.section .note.deepstream,"a",@note\n'
            ".balign 4\n"
            f".long 11\n.long {len(backend)}\n.long 1\n"
            '.ascii "DEEPSTREAM\\0"\n.byte 0\n'
            f'.ascii "{backend}"\n.balign 4\n'
            ".section .text\n"
            f".globl ds_gpu_backend_{backend}\n"
            f".type ds_gpu_backend_{backend},@function\n"
            f"ds_gpu_backend_{backend}:\n"
            "xor %eax, %eax\nret\n"
            f".size ds_gpu_backend_{backend}, .-ds_gpu_backend_{backend}\n"
        )
        subprocess.run(
            [os.environ.get("CC", "cc"), "-shared", "-nostdlib", "-Wl,--build-id=none", "-Wl,-rpath,$ORIGIN", "-Wl,-soname,libprobe.so", "-x", "assembler", str(source), "-o", str(output)],
            check=True,
        )
        subprocess.run([os.environ.get("STRIP", "strip"), "--strip-all", str(output)], check=True)
    return output.read_bytes()


def build_wheel(arguments: argparse.Namespace) -> None:
    distribution = re.sub(r"[-_.]+", "_", arguments.name)
    dist_info = f"{distribution}-{arguments.version}.dist-info"
    requirement_metadata = "".join(f"Requires-Dist: {requirement}\n" for requirement in arguments.require)
    members = {
        f"{distribution}/__init__.py": b"",
        f"{dist_info}/METADATA": f"Metadata-Version: 2.1\nName: {arguments.name}\nVersion: {arguments.version}\n{requirement_metadata}".encode(),
        f"{dist_info}/WHEEL": f"Wheel-Version: 1.0\nGenerator: parity-fixture\nRoot-Is-Purelib: {'false' if arguments.native else 'true'}\nTag: {arguments.tag}\n".encode(),
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=arguments.output.parent) as temporary:
        if arguments.native:
            members["lib/libext.so" if arguments.third_party else "lib/libprobe.so"] = native_payload(Path(temporary), arguments.backend, arguments.third_party)
        record_path = f"{dist_info}/RECORD"
        rows = []
        for path, content in members.items():
            digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).rstrip(b"=").decode()
            rows.append(f"{path},sha256={digest},{len(content)}")
        rows.append(f"{record_path},,")
        members[record_path] = ("\n".join(rows) + "\n").encode()
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for path, content in members.items():
                info = zipfile.ZipInfo(path, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(info, content)
        arguments.output.write_bytes(buffer.getvalue())
        arguments.output.chmod(0o666)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--require", action="append", default=[])
    parser.add_argument("--backend", choices=["amd", "nvidia"], required=True)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--third-party", action="store_true")
    arguments = parser.parse_args()
    build_wheel(arguments)


if __name__ == "__main__":
    main()
