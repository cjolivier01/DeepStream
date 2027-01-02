# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from pathlib import PurePosixPath
from typing import Any

from scripts.rocm_numerical import _reid_embedding_scope_key

__all__ = [
    "build_result_artifact",
    "build_result_manifest",
    "validate_result_artifact",
    "validate_result_manifest",
    "validate_coverage",
    "validate_class_scopes",
]

_PROFILES = {
    "tensor", "image", "detector", "classifier", "segmentation", "tracker",
    "codec", "audio", "other",
}
_ARRAY_PROFILES = {"tensor", "image", "segmentation", "codec", "audio"}
_CLASS_PROFILES = {"detector", "classifier", "segmentation"}
_INSTANCE_COMPARATORS = {"instance-ap-v1", "instance-pq-v1"}
_REID_COMPARATORS = {"reid-rank1-v1"}
_REID_EMBEDDING_COMPARATORS = {"reid-embedding-v1"}
_OCR_COMPARATORS = {"ocr-cer-v1", "ocr-wer-v1"}
_VECTOR_COMPARATORS = {"optical-flow-epe-v1", "reprojection-error-v1", "trajectory-error-v1"}
_SPECIALIZED_CLASS_COMPARATORS = {*_INSTANCE_COMPARATORS, *_REID_COMPARATORS}
_BACKENDS = {"reference", "amd"}
_DIGEST_RE = re.compile(r"sha256:[0-9a-f]{64}\Z")
_DATATYPE_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z")
_IDENTITY_ALIASES = {
    "sample_id": ("sample_id",),
    "frame_id": ("frame_id",),
    "sequence_id": ("sequence_id",),
    "source_id": ("source_id",),
    "binding_id": ("binding_id", "output_binding_id", "binding", "output_binding"),
    "plane_id": ("plane_id", "plane"),
}
_DATATYPE_FIELDS = ("binding_datatype", "output_binding_datatype", "datatype")
_EXPECTED_DIGEST_FIELDS = ("manifest_digest", "evaluation_manifest_digest", "digest")
_COUNT_FIELDS = ("sample_counts", "scope_sample_counts", "per_scope_sample_counts")
_CLASS_FIELDS = ("classes", "declared_classes")
_MISSING = object()


def _fail(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _mapping(value: Any, path: str) -> dict[str, Any]:
    _fail(isinstance(value, dict), f"{path} must be an object")
    return value


def _list(value: Any, path: str, *, nonempty: bool = False) -> list[Any]:
    _fail(isinstance(value, list), f"{path} must be a list")
    _fail(not nonempty or bool(value), f"{path} must not be empty")
    return value


def _field(value: dict[str, Any], name: str, path: str) -> Any:
    _fail(name in value, f"missing field {path}.{name}")
    return value[name]


def _text(value: Any, path: str) -> str:
    _fail(isinstance(value, str) and bool(value), f"{path} must be a nonempty string")
    return value


def _profile(value: Any) -> str:
    _text(value, "profile")
    _fail(value in _PROFILES, f"unsupported numerical profile {value!r}")
    return value


def _backend(value: Any) -> str:
    _text(value, "backend")
    _fail(value in _BACKENDS, "backend must be exactly 'reference' or 'amd'")
    return value


def _validate_json(value: Any, path: str, active: set[int] | None = None) -> None:
    if active is None:
        active = set()
    if value is None or isinstance(value, (str, bool)):
        return
    if isinstance(value, int):
        return
    if isinstance(value, float):
        _fail(math.isfinite(value), f"{path} contains a nonfinite JSON number")
        return
    _fail(isinstance(value, (dict, list)), f"{path} is not a JSON value")
    identity = id(value)
    _fail(identity not in active, f"{path} contains a container cycle")
    active.add(identity)
    try:
        if isinstance(value, dict):
            for key, item in value.items():
                _fail(isinstance(key, str), f"{path} has a non-string object key")
                _validate_json(item, f"{path}.{key}", active)
        else:
            for index, item in enumerate(value):
                _validate_json(item, f"{path}[{index}]", active)
    finally:
        active.remove(identity)


def _canonical_bytes(value: Any, path: str = "document") -> bytes:
    try:
        _validate_json(value, path)
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    except RecursionError as error:
        raise ValueError(f"{path} is nested too deeply") from error


def _sha256(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _digest(value: Any, path: str = "document") -> str:
    return _sha256(_canonical_bytes(value, path))


def _envelope(document: dict[str, Any]) -> dict[str, Any]:
    canonical_bytes = _canonical_bytes(document)
    return {**document, "canonical_bytes": canonical_bytes, "digest": _sha256(canonical_bytes)}


def _pairs_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        _fail(key not in result, f"duplicate JSON object key {key!r}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"nonstandard JSON numeric constant {value}")


def _decode_canonical(data: Any, label: str) -> dict[str, Any]:
    _fail(isinstance(data, bytes), f"{label} must be bytes")
    try:
        text = data.decode("utf-8")
        value = json.loads(text, object_pairs_hook=_pairs_object, parse_constant=_reject_constant)
    except (UnicodeError, json.JSONDecodeError, ValueError) as error:
        raise ValueError(f"invalid {label} JSON: {error}") from error
    document = _mapping(value, label)
    _fail(_canonical_bytes(document, label) == data, f"{label} is not canonical JSON")
    return document


def _relative_path(value: Any, path: str) -> str:
    _text(value, path)
    _fail("\x00" not in value and "\\" not in value, f"{path} must be a portable POSIX path")
    parsed = PurePosixPath(value)
    _fail(not parsed.is_absolute(), f"{path} must be relative")
    _fail(value == parsed.as_posix(), f"{path} is not canonical")
    _fail(bool(parsed.parts) and all(part not in {"", ".", ".."} for part in parsed.parts), f"{path} contains a dot path segment")
    return value


def _identifier(value: Any, path: str, *, stringify: bool = False) -> str | int:
    if isinstance(value, str):
        _fail(bool(value) and value == value.strip() and "\x00" not in value, f"{path} must be a nonempty canonical identifier")
        return value
    _fail(isinstance(value, int) and not isinstance(value, bool), f"{path} must be a string or integer")
    return str(value) if stringify else value


def _shape(value: Any, path: str) -> list[int]:
    raw_shape = _list(value, path, nonempty=True)
    shape = []
    for index, extent in enumerate(raw_shape):
        _fail(isinstance(extent, int) and not isinstance(extent, bool) and extent > 0, f"{path}[{index}] must be a positive integer")
        shape.append(extent)
    return shape


def _datatype(value: Any, path: str) -> str:
    _text(value, path)
    _fail(value == value.strip() and _DATATYPE_RE.fullmatch(value) is not None, f"{path} is not a canonical datatype identifier")
    return value.upper()


def _joined_records(collection: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    collection = _mapping(collection, "collection")
    _canonical_bytes(collection, "collection")
    for field in ("collection_id", "dataset_digest", "annotation_digest", "reference_result_digest", "amd_result_digest"):
        _text(_field(collection, field, "collection"), f"collection.{field}")
    _fail(not any(key in collection for key in ("reference_records", "amd_records", "annotation_records")), "collection must contain one joined records list")
    raw_records = _list(_field(collection, "records", "collection"), "collection.records", nonempty=True)
    records = []
    identities = set()
    for index, raw_record in enumerate(raw_records):
        path = f"collection.records[{index}]"
        record = copy.deepcopy(_mapping(raw_record, path))
        identity = _identifier(_field(record, "id", path), f"{path}.id", stringify=True)
        _fail(identity not in identities, f"duplicate record identity {identity!r}")
        identities.add(identity)
        record["id"] = identity
        records.append(record)
    return collection, records


def _alias_value(record: dict[str, Any], names: tuple[str, ...], path: str) -> Any:
    present = [(name, record[name]) for name in names if name in record]
    if not present:
        return _MISSING
    first_name, first = present[0]
    for name, value in present[1:]:
        _fail(type(value) is type(first) and value == first, f"conflicting {path}.{first_name} and {path}.{name}")
    return first


def _identity_metadata(record: dict[str, Any], path: str) -> dict[str, Any]:
    result = {}
    for canonical_name, aliases in _IDENTITY_ALIASES.items():
        value = _alias_value(record, aliases, path)
        if value is not _MISSING:
            result[canonical_name] = _identifier(value, f"{path}.{canonical_name}")
    return result


def _record_datatype(record: dict[str, Any], collection: dict[str, Any], backend: str, path: str) -> str:
    declarations = []
    names = (*_DATATYPE_FIELDS, f"{backend}_binding_datatype")
    for source, source_path in ((collection, "collection"), (record, path)):
        for name in names:
            if name in source:
                declarations.append((f"{source_path}.{name}", _datatype(source[name], f"{source_path}.{name}")))
    _fail(bool(declarations), f"missing actual output binding datatype at {path}.binding_datatype")
    datatype = declarations[0][1]
    for declaration_path, candidate in declarations[1:]:
        _fail(candidate == datatype, f"conflicting output binding datatype at {declaration_path}")
    return datatype


def _extract_records(profile: str, collection: dict[str, Any], backend: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    collection, records = _joined_records(collection)
    extracted = []
    datatypes = set()
    for index, record in enumerate(records):
        path = f"collection.records[{index}]"
        output_field = f"{backend}_top1" if profile == "classifier" else backend
        output = _field(record, output_field, path)
        shape = None
        if profile in _ARRAY_PROFILES or "shape" in record:
            shape = _shape(_field(record, "shape", path), f"{path}.shape")
        if profile in _ARRAY_PROFILES:
            values = _list(output, f"{path}.{output_field}", nonempty=True)
            _fail(len(values) == math.prod(shape), f"shape/value count mismatch at {path}.{output_field}")
        elif profile in {"detector", "tracker"}:
            _list(output, f"{path}.{output_field}")
        datatype = _record_datatype(record, collection, backend, path)
        datatypes.add(datatype)
        typed_record = {
            "record_type": profile,
            "id": record["id"],
            **_identity_metadata(record, path),
            "binding_datatype": datatype,
            "output": copy.deepcopy(output),
        }
        if shape is not None:
            typed_record["shape"] = shape
        extracted.append(typed_record)
    _fail(len(datatypes) == 1, "one raw collection must have exactly one actual output binding datatype")
    document = {
        "schema": "deepstream-rocm-raw-result-v1",
        "schema_version": 1,
        "profile": profile,
        "collection_id": collection["collection_id"],
        "backend": backend,
        "output_binding_datatype": next(iter(datatypes)),
        "records": extracted,
    }
    return document, records


def build_result_artifact(profile: str, collection: dict, backend: str) -> dict:
    """Build a canonical per-backend artifact without embedding a collection or self digest."""
    profile = _profile(profile)
    backend = _backend(backend)
    document, _ = _extract_records(profile, collection, backend)
    return _envelope(document)


def build_result_manifest(
    profile: str,
    collection: dict,
    backend: str,
    artifact_path: str,
    producer_execution_id: str | None = None,
    producer_result_digest: str | None = None,
) -> dict:
    """Bind canonical collection bytes and the reconstructed result artifact by separate digests."""
    profile = _profile(profile)
    backend = _backend(backend)
    artifact_path = _relative_path(artifact_path, "artifact_path")
    artifact = build_result_artifact(profile, collection, backend)
    document = {
        "schema": "deepstream-rocm-raw-result-manifest-v1",
        "schema_version": 1,
        "profile": profile,
        "collection_id": collection["collection_id"],
        "backend": backend,
        "output_binding_datatype": artifact["output_binding_datatype"],
        "raw_collection_digest": _digest(collection, "collection"),
        "raw_result_digest": artifact["digest"],
        "raw_result_path": artifact_path,
    }
    if producer_execution_id is not None:
        document["producer_execution_id"] = producer_execution_id
    if producer_result_digest is not None:
        document["producer_result_digest"] = producer_result_digest
    return _envelope(document)


def validate_result_artifact(profile: str, collection: dict, backend: str, artifact_bytes: bytes) -> None:
    """Reconstruct the selected output records and require canonical byte-for-byte equality."""
    expected = build_result_artifact(profile, collection, backend)
    _fail(isinstance(artifact_bytes, bytes), "artifact_bytes must be bytes")
    _fail(artifact_bytes == expected["canonical_bytes"], "raw result artifact does not match reconstructed output records byte-for-byte")


def validate_result_manifest(
    profile: str,
    collection: dict,
    backend: str,
    manifest_bytes: bytes,
    artifact_bytes: bytes,
    producer_execution_id: str | None = None,
    producer_result_digest: str | None = None,
) -> None:
    """Validate the exact collection/artifact binding and derive datatype from the raw records."""
    validate_result_artifact(profile, collection, backend, artifact_bytes)
    manifest = _decode_canonical(manifest_bytes, "raw result manifest")
    artifact_path = _relative_path(_field(manifest, "raw_result_path", "manifest"), "manifest.raw_result_path")
    expected = build_result_manifest(profile, collection, backend, artifact_path, producer_execution_id, producer_result_digest)
    _fail(manifest.get("raw_collection_digest") == _digest(collection, "collection"), "manifest raw collection digest mismatch")
    _fail(manifest.get("raw_result_digest") == _sha256(artifact_bytes), "manifest raw result digest mismatch")
    _fail(manifest.get("output_binding_datatype") == expected["output_binding_datatype"], "manifest output binding datatype mismatch")
    if producer_execution_id is not None:
        _fail(manifest.get("producer_execution_id") == producer_execution_id, "producer execution identity mismatch")
    if producer_result_digest is not None:
        _fail(manifest.get("producer_result_digest") == producer_result_digest, "producer result digest mismatch")
    _fail(manifest_bytes == expected["canonical_bytes"], "raw result manifest does not match the reconstructed manifest byte-for-byte")


def _validate_expected_digest(expected: Any) -> dict[str, Any]:
    expected = _mapping(expected, "expected")
    present = [name for name in _EXPECTED_DIGEST_FIELDS if name in expected]
    _fail(len(present) == 1, "expected evaluation manifest must contain exactly one content digest field")
    digest_field = present[0]
    digest = _text(expected[digest_field], f"expected.{digest_field}")
    _fail(_DIGEST_RE.fullmatch(digest) is not None, f"expected.{digest_field} must be a sha256 digest")
    content = {key: value for key, value in expected.items() if key != digest_field}
    _fail(_digest(content, "expected") == digest, "expected evaluation manifest content digest mismatch")
    if "schema" in expected:
        _fail(expected["schema"] == "deepstream-rocm-evaluation-coverage-v1", "unsupported expected evaluation manifest schema")
    if "schema_version" in expected:
        _fail(expected["schema_version"] == 1 and not isinstance(expected["schema_version"], bool), "unsupported expected evaluation manifest schema_version")
    return expected


def _expected_datatype_declaration(expected: dict[str, Any]) -> str | None:
    values = []
    for name in ("output_binding_datatype", "binding_datatype", "datatype"):
        if name in expected:
            values.append(_datatype(expected[name], f"expected.{name}"))
    _fail(not values or all(value == values[0] for value in values), "conflicting expected output binding datatypes")
    return values[0] if values else None


def _expected_record_descriptors(expected: dict[str, Any], profile: str) -> list[dict[str, Any]]:
    raw_records = _list(_field(expected, "records", "expected"), "expected.records", nonempty=True)
    common_datatype = _expected_datatype_declaration(expected)
    descriptors = []
    identities = set()
    allowed = {
        "id", "record_type", "shape", *_DATATYPE_FIELDS,
        *(name for aliases in _IDENTITY_ALIASES.values() for name in aliases),
    }
    for index, raw_record in enumerate(raw_records):
        path = f"expected.records[{index}]"
        record = _mapping(raw_record, path)
        unknown = set(record) - allowed
        _fail(not unknown, f"{path} has unsupported fields: {sorted(unknown)!r}")
        identity = _identifier(_field(record, "id", path), f"{path}.id", stringify=True)
        _fail(identity not in identities, f"duplicate expected record identity {identity!r}")
        identities.add(identity)
        if "record_type" in record:
            _fail(record["record_type"] == profile, f"{path}.record_type must be {profile!r}")
        datatype_values = [
            _datatype(record[name], f"{path}.{name}")
            for name in _DATATYPE_FIELDS
            if name in record
        ]
        _fail(not datatype_values or all(value == datatype_values[0] for value in datatype_values), f"conflicting datatypes at {path}")
        if datatype_values:
            datatype = datatype_values[0]
            if common_datatype is not None:
                _fail(datatype == common_datatype, f"{path} datatype differs from expected output binding datatype")
        else:
            datatype = common_datatype
        _fail(datatype is not None, f"missing actual output datatype at {path}.binding_datatype")
        descriptor = {
            "id": identity,
            **_identity_metadata(record, path),
            "binding_datatype": datatype,
        }
        if profile in _ARRAY_PROFILES or "shape" in record:
            descriptor["shape"] = _shape(_field(record, "shape", path), f"{path}.shape")
        descriptors.append(descriptor)
    if profile == "tensor":
        _fail(all("binding_id" in record for record in descriptors), "expected tensor records must declare every output binding_id")
    if profile == "image":
        _fail(all("plane_id" in record for record in descriptors), "expected image records must declare every output plane_id, including NV12 UV")
    if profile == "segmentation":
        _fail(all("binding_id" in record for record in descriptors), "expected segmentation records must declare every output binding_id")
    return descriptors


def _actual_record_descriptors(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {key: copy.deepcopy(value) for key, value in record.items() if key not in {"record_type", "output"}}
        for record in records
    ]


def _compare_record_descriptors(actual: list[dict[str, Any]], expected: list[dict[str, Any]], label: str) -> None:
    actual_by_id = {record["id"]: record for record in actual}
    expected_by_id = {record["id"]: record for record in expected}
    missing = sorted(set(expected_by_id) - set(actual_by_id))
    unexpected = sorted(set(actual_by_id) - set(expected_by_id))
    _fail(not missing and not unexpected, f"{label} record key-set mismatch; missing={missing!r}, unexpected={unexpected!r}")
    for identity in sorted(actual_by_id):
        _fail(actual_by_id[identity] == expected_by_id[identity], f"{label} identity/shape/datatype mismatch for record {identity!r}")


def _declared_classes(expected: dict[str, Any], profile: str | None = None) -> list[str]:
    present = [name for name in _CLASS_FIELDS if name in expected]
    _fail(len(present) <= 1, "expected evaluation manifest has conflicting class declarations")
    raw_classes = expected[present[0]] if present else []
    raw_classes = _list(raw_classes, f"expected.{present[0] if present else 'classes'}")
    classes = []
    seen = set()
    for index, value in enumerate(raw_classes):
        name = _identifier(value, f"expected.classes[{index}]", stringify=True)
        if profile == "segmentation":
            _fail(name.isdigit() and (name == "0" or not name.startswith("0")), f"invalid segmentation class ID {name!r}")
        _fail(name not in seen, f"duplicate declared class {name!r}")
        seen.add(name)
        classes.append(name)
    return sorted(classes)


def _validate_scope(profile: str, metric: str, scope: str, classes: list[str], comparator: str | None = None) -> None:
    _text(metric, "metric")
    _text(scope, "scope")
    class_scopes = profile in _CLASS_PROFILES or comparator in _SPECIALIZED_CLASS_COMPARATORS
    if class_scopes:
        _fail(scope == "overall" or (scope.startswith("class:") and scope[6:] in classes), f"undeclared or unsupported {profile} scope {scope!r}")
        return
    _fail(not scope.startswith("class:"), f"class scope is unsupported for {profile}")
    if profile == "tracker" or comparator in _OCR_COMPARATORS:
        _fail(scope == "overall", f"unsupported {profile} scope {scope!r}")
    elif comparator in _VECTOR_COMPARATORS:
        _fail(scope in {"overall", "per-sequence"}, f"unsupported {profile} scope {scope!r}")
    elif comparator in _REID_EMBEDDING_COMPARATORS:
        _fail(scope == "per-element", f"unsupported ReID embedding scope {scope!r}")
    elif profile == "image" and metric == "psnr":
        _fail(scope in {"overall", "per-plane"}, f"unsupported image PSNR scope {scope!r}")
    elif profile == "image":
        _fail(scope in {"overall", "per-element", "per-plane", "per-plane-per-pixel"}, f"unsupported image scope {scope!r}")
    else:
        _fail(scope in {"overall", "per-element", "per-sequence"}, f"unsupported {profile} scope {scope!r}")


def _expected_sample_counts(expected: dict[str, Any], scope: str) -> tuple[dict[str, int], int]:
    present = [name for name in _COUNT_FIELDS if name in expected]
    _fail(len(present) <= 1 and not (present and "sample_count" in expected), "conflicting expected per-scope sample count declarations")
    if present:
        raw_counts = _mapping(expected[present[0]], f"expected.{present[0]}")
        _fail(bool(raw_counts), "expected sample_counts must not be empty")
    else:
        _fail("sample_count" in expected, "expected evaluation manifest must declare independent per-scope sample counts")
        raw_counts = {scope: expected["sample_count"]}
    counts = {}
    for key, value in raw_counts.items():
        _text(key, "expected sample-count scope")
        _fail(isinstance(value, int) and not isinstance(value, bool) and value >= 1, f"expected sample count for {key!r} must be a positive integer")
        counts[key] = value
    _fail(scope in counts, f"expected evaluation manifest has no independently declared sample count for {scope!r}")
    return counts, counts[scope]


def _class_id(value: Any, path: str) -> str:
    if isinstance(value, dict):
        value = _field(value, "class_id", path)
    return _identifier(value, path, stringify=True)


def _actual_classes(profile: str, records: list[dict[str, Any]], comparator: str | None = None) -> set[str]:
    if profile not in _CLASS_PROFILES and comparator not in _SPECIALIZED_CLASS_COMPARATORS:
        return set()
    classes = set()
    for index, record in enumerate(records):
        path = f"collection.records[{index}]"
        if comparator in _INSTANCE_COMPARATORS:
            for side in ("reference", "amd", "annotation"):
                instances = _list(_field(record, side, path), f"{path}.{side}")
                for instance_index, instance in enumerate(instances):
                    classes.add(_class_id(instance, f"{path}.{side}[{instance_index}]"))
        elif comparator in _REID_COMPARATORS:
            annotation = _mapping(_field(record, "annotation", path), f"{path}.annotation")
            classes.add(_identifier(_field(annotation, "identity" if "identity" in annotation else "class_id", path), f"{path}.annotation", stringify=True))
        elif profile == "detector":
            for side in ("reference", "amd", "annotation"):
                predictions = _list(_field(record, side, path), f"{path}.{side}")
                for prediction_index, prediction in enumerate(predictions):
                    classes.add(_class_id(prediction, f"{path}.{side}[{prediction_index}]"))
        elif profile == "classifier":
            for field in ("reference_top1", "amd_top1", "annotation"):
                classes.add(_class_id(_field(record, field, path), f"{path}.{field}"))
        else:
            for side in ("reference", "amd", "annotation"):
                values = _list(_field(record, side, path), f"{path}.{side}", nonempty=True)
                for value_index, value in enumerate(values):
                    _fail(isinstance(value, int) and not isinstance(value, bool) and value >= 0, f"{path}.{side}[{value_index}] must be a nonnegative class ID")
                    classes.add(str(value))
    _fail(bool(classes), f"{profile} collection has no classes")
    return classes


def _finite_float(value: Any, path: str) -> float:
    _fail(isinstance(value, (int, float)) and not isinstance(value, bool), f"{path} must be numeric")
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError(f"{path} is not FP64-representable") from error
    _fail(math.isfinite(result), f"{path} must be finite")
    return result


def _computed_values(computed: Any) -> tuple[dict[str, Any], dict[str, float], int, float]:
    computed = _mapping(computed, "computed")
    scope_values = _mapping(_field(computed, "scope_values", "computed"), "computed.scope_values")
    _fail(bool(scope_values), "computed.scope_values must not be empty")
    values = {}
    for key, value in scope_values.items():
        _text(key, "computed scope key")
        values[key] = _finite_float(value, f"computed scope value {key!r}")
    sample_count = _field(computed, "sample_count", "computed")
    _fail(isinstance(sample_count, int) and not isinstance(sample_count, bool) and sample_count >= 1, "computed.sample_count must be a positive integer")
    value = _finite_float(_field(computed, "value", "computed"), "computed.value")
    return computed, values, sample_count, value


def _element_count(records: list[dict[str, Any]]) -> int:
    return sum(math.prod(record["shape"]) for record in records)


def _derived_sample_count(
    profile: str,
    scope: str,
    records: list[dict[str, Any]],
    result_records: list[dict[str, Any]],
    expected: dict[str, Any],
) -> int:
    if profile in {"tensor", "image", "segmentation"}:
        return _element_count(result_records)
    if profile in {"codec", "audio", "other"}:
        comparator = expected.get("comparator")
        if comparator is not None:
            _text(comparator, "expected.comparator")
        if comparator == "exact-sequence-v1" or comparator in _OCR_COMPARATORS:
            return len(records)
        if comparator in _INSTANCE_COMPARATORS:
            if scope == "overall":
                return len(records)
            class_name = scope[6:]
            ground_truth = sum(
                sum(_class_id(annotation, "instance annotation") == class_name for annotation in record["annotation"])
                for record in records
            )
            if ground_truth:
                return ground_truth
            return sum(
                any(
                    _class_id(item, "instance output") == class_name
                    for side in ("reference", "amd", "annotation")
                    for item in record[side]
                )
                for record in records
            )
        if comparator in _REID_EMBEDDING_COMPARATORS:
            return sum(math.prod(_shape(record["shape"], "ReID embedding shape")) for record in records)
        if comparator in _REID_COMPARATORS:
            if scope == "overall":
                return len(records)
            class_name = scope[6:]
            total = 0
            for record in records:
                annotation = record["annotation"]
                identity = annotation.get("identity", annotation.get("class_id")) if isinstance(annotation, dict) else annotation
                total += _identifier(identity, "ReID annotation", stringify=True) == class_name
            return total
        if comparator in _VECTOR_COMPARATORS:
            total = 0
            for record in records:
                shape = _shape(record["shape"], "vector record shape")
                count = math.prod(shape) // shape[-1]
                valid = record.get("valid", [True] * count)
                _fail(isinstance(valid, list) and len(valid) == count and all(isinstance(item, bool) for item in valid), "vector validity coverage mismatch")
                total += sum(valid)
            return total
        return _element_count(result_records)
    if profile == "tracker":
        return len(records)
    if profile == "detector":
        if scope == "overall":
            return len(records)
        class_name = scope[6:]
        ground_truth = sum(
            sum(_class_id(annotation, "detector annotation") == class_name for annotation in record["annotation"])
            for record in records
        )
        if ground_truth:
            return ground_truth
        return sum(
            any(
                _class_id(item, "detector output") == class_name
                for side in ("reference", "amd", "annotation")
                for item in record[side]
            )
            for record in records
        )
    if profile == "classifier":
        if scope == "overall":
            return len(records)
        class_name = scope[6:]
        return sum(_class_id(record["annotation"], "classifier annotation") == class_name for record in records)
    raise ValueError(f"unsupported profile {profile!r}")


def _expected_scope_keys(profile: str, scope: str, records: list[dict[str, Any]], classes: list[str], comparator: str | None = None) -> set[str]:
    if comparator in _REID_EMBEDDING_COMPARATORS:
        return {
            _reid_embedding_scope_key(
                record["id"],
                _identifier(candidate["gallery_id"], "ReID gallery identity", stringify=True),
                axis,
            )
            for record in records
            for candidate in record["output"]
            for axis in range(record["shape"][1])
        }
    if scope == "overall":
        class_scopes = profile in _CLASS_PROFILES or comparator in _SPECIALIZED_CLASS_COMPARATORS
        return {"overall", *("class:" + name for name in classes)} if class_scopes else {"overall"}
    if scope.startswith("class:"):
        return {scope}
    if scope in {"per-element", "per-plane-per-pixel"}:
        return {
            f"{record['id']}[{index}]"
            for record in records
            for index in range(math.prod(record["shape"]))
        }
    return {record["id"] for record in records}


def validate_coverage(collection: dict, expected: dict, profile: str, metric: str, scope: str, computed: dict) -> None:
    """Check raw records and freshly computed metric metadata against independent evaluation coverage."""
    profile = _profile(profile)
    collection = _mapping(collection, "collection")
    expected = _validate_expected_digest(expected)
    _fail(expected.get("profile") == profile, "expected evaluation manifest profile mismatch")
    _fail(expected.get("metric") == metric, "expected evaluation manifest metric mismatch")
    if "scope" in expected:
        _fail(expected["scope"] == scope, "expected evaluation manifest scope mismatch")
    if "collection_id" in expected:
        _fail(expected["collection_id"] == collection.get("collection_id"), "expected evaluation manifest collection identity mismatch")
    for field in ("dataset_digest", "annotation_digest"):
        if field in expected:
            _fail(expected[field] == collection.get(field), f"expected evaluation manifest {field} mismatch")
    comparator = expected.get("comparator")
    classes = _declared_classes(expected, profile)
    _validate_scope(profile, metric, scope, classes, comparator)
    counts, expected_count = _expected_sample_counts(expected, scope)
    for declared_scope in counts:
        _validate_scope(profile, metric, declared_scope, classes, comparator)

    reference_artifact = build_result_artifact(profile, collection, "reference")
    amd_artifact = build_result_artifact(profile, collection, "amd")
    _, raw_records = _extract_records(profile, collection, "reference")
    reference_records = reference_artifact["records"]
    amd_records = amd_artifact["records"]
    expected_records = _expected_record_descriptors(expected, profile)
    reference_descriptors = _actual_record_descriptors(reference_records)
    amd_descriptors = _actual_record_descriptors(amd_records)
    _compare_record_descriptors(reference_descriptors, amd_descriptors, "reference/AMD")
    _compare_record_descriptors(reference_descriptors, expected_records, "evaluation coverage")

    actual_classes = _actual_classes(profile, raw_records, comparator)
    if profile in _CLASS_PROFILES or comparator in _SPECIALIZED_CLASS_COMPARATORS:
        _fail(set(classes) == actual_classes, f"declared/actual {profile} class-set mismatch; undeclared={sorted(actual_classes - set(classes))!r}, missing={sorted(set(classes) - actual_classes)!r}")
    else:
        _fail(not classes, f"{profile} evaluation manifest must not declare classes")

    derived_count = _derived_sample_count(profile, scope, raw_records, reference_records, expected)
    _fail(expected_count == derived_count, f"expected {scope!r} sample count {expected_count} does not match raw record count {derived_count}")
    _, scope_values, actual_count, value = _computed_values(computed)
    _fail(actual_count == expected_count, f"computed/expected {scope!r} sample count mismatch: {actual_count} != {expected_count}")
    if comparator in _REID_EMBEDDING_COMPARATORS:
        _fail(len(scope_values) == actual_count, "computed ReID embedding scope-value count must equal sample_count")
    expected_scope_keys = _expected_scope_keys(profile, scope, reference_records, classes, comparator)
    _fail(set(scope_values) == expected_scope_keys, f"computed/expected {scope!r} scope-value key-set mismatch")
    if scope == "overall" or scope.startswith("class:"):
        _fail(value == scope_values[scope], f"computed value does not match its {scope!r} scope value")


def _threshold_number(value: Any, path: str, *, nonnegative: bool = False) -> float:
    result = _finite_float(value, path)
    if nonnegative:
        _fail(result >= 0, f"{path} must be nonnegative")
    return result


def validate_class_scopes(expected: dict, computed: dict, threshold: dict, scope: str | None = None) -> None:
    """Reject undeclared classes and apply max/min thresholds to every selected class value."""
    expected = _validate_expected_digest(expected)
    profile = expected.get("profile") if expected.get("profile") in _CLASS_PROFILES else None
    comparator = expected.get("comparator")
    _fail(profile is not None or comparator in _SPECIALIZED_CLASS_COMPARATORS, "class thresholds require a class-aware comparator")
    classes = _declared_classes(expected, profile)
    _fail(bool(classes), "expected evaluation manifest declares no classes")
    _, values, _, value = _computed_values(computed)
    class_values = {key: item for key, item in values.items() if key.startswith("class:")}
    undeclared = sorted(key for key in class_values if key[6:] not in classes)
    _fail(not undeclared, f"computed values contain undeclared class scopes: {undeclared!r}")
    if scope is None or scope == "overall":
        selected = {"class:" + name for name in classes}
        _fail(set(class_values) == selected, "computed overall scope_values must contain exactly every declared class")
    else:
        _text(scope, "scope")
        _fail(scope.startswith("class:") and scope[6:] in classes, f"undeclared class scope {scope!r}")
        selected = {scope}
        _fail(set(values) == selected, f"class-specific computed scope_values must contain exactly {scope!r}")
        _fail(value == values[scope], "computed value does not match its class scope value")

    threshold = _mapping(threshold, "threshold")
    for name in ("atol", "rtol", "max_error", "max_normalized_error"):
        if name in threshold:
            _threshold_number(threshold[name], f"threshold.{name}", nonnegative=True)
    for name in ("min_value", "max_value"):
        if name in threshold:
            _threshold_number(threshold[name], f"threshold.{name}")
    enforced = {"max_error", "max_normalized_error", "min_value", "max_value"}
    _fail(any(name in threshold for name in enforced), "class threshold must declare an enforced max/min value")
    for class_scope in sorted(selected):
        class_value = class_values[class_scope]
        if "max_error" in threshold:
            _fail(class_value <= threshold["max_error"], f"class scope {class_scope!r} exceeds max_error")
        if "max_normalized_error" in threshold:
            _fail(class_value <= threshold["max_normalized_error"], f"class scope {class_scope!r} exceeds max_normalized_error")
        if "min_value" in threshold:
            _fail(class_value >= threshold["min_value"], f"class scope {class_scope!r} is below min_value")
        if "max_value" in threshold:
            _fail(class_value <= threshold["max_value"], f"class scope {class_scope!r} exceeds max_value")
