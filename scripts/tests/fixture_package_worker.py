#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import io
import json
import tarfile
from pathlib import Path


def tar_bytes(entries):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for path, content in entries.items():
            info = tarfile.TarInfo(path)
            if isinstance(content, tuple) and content[0] == "symlink":
                info.type = tarfile.SYMTYPE
                info.linkname = content[1]
                info.size = 0
                info.mode = 0o777
                archive.addfile(info)
            elif isinstance(content, tuple) and content[0] == "directory":
                info.type = tarfile.DIRTYPE
                info.mode = content[1]
                info.size = 0
                archive.addfile(info)
            elif isinstance(content, tuple) and content[0] == "file":
                info.size = len(content[1])
                info.mode = content[2]
                archive.addfile(info, io.BytesIO(content[1]))
            else:
                info.size = len(content)
                archive.addfile(info, io.BytesIO(content))
    return buffer.getvalue()


def write_debian_archive(path, control_text, scripts, data_entries):
    members = {
        "debian-binary": b"2.0\n",
        "control.tar": tar_bytes({"control": control_text.encode(), **{name: ("file", text.encode(), 0o755) for name, text in scripts.items()}}),
        "data.tar": tar_bytes(data_entries),
    }
    with path.open("wb") as stream:
        stream.write(b"!<arch>\n")
        for name, content in members.items():
            header = f"{name:<16}{0:<12}{0:<6}{0:<6}{0o100644:<8o}{len(content):<10}`\n".encode()
            if len(header) != 60:
                raise AssertionError("invalid fixture ar header")
            stream.write(header)
            stream.write(content)
            if len(content) % 2:
                stream.write(b"\n")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("spec", type=Path)
    arguments = parser.parse_args()
    spec = json.loads(arguments.spec.read_text())
    root = Path(spec["install_root"])
    for output in spec["outputs"]:
        entries = {}
        for item in output["payload_entries"]:
            source = root / item["path"]
            entries[item["path"]] = ("file", source.read_bytes(), source.lstat().st_mode & 0o777)
        for item in output["symlinks"]:
            entries[item["path"]] = ("symlink", item["target"])
        for directory in output.get("directories", []):
            entries[directory] = ("directory", 0o755)
        archive_path = Path(output["archive_path"])
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        if output["archive_format"] == "deb":
            fields = [
                f"Package: {output['package_name']}",
                f"Version: {output['package_version']}",
                f"Architecture: {output['architecture']}",
                "Maintainer: DeepStream Maintainers <deepstream@example.invalid>",
                f"Description: DeepStream {spec['backend']} {output['group_id']} package",
            ]
            for control_name, output_name in (
                ("Depends", "debian_dependencies"),
                ("Conflicts", "debian_conflicts"),
                ("Provides", "debian_provides"),
                ("Replaces", "debian_replaces"),
                ("Breaks", "debian_breaks"),
                ("Pre-Depends", "debian_predepends"),
            ):
                if output[output_name]:
                    fields.append(f"{control_name}: {', '.join(output[output_name])}")
            control_text = "\n".join(fields) + "\n"
            write_debian_archive(archive_path, control_text, output["maintainer_scripts"], entries)
        else:
            archive_path.write_bytes(tar_bytes(entries))


if __name__ == "__main__":
    main()
