# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import math
import struct
from typing import Any, Callable, Iterable, Sequence

__all__ = ["compute_metric", "normalized_elementwise_error", "validate_tensor_datatype"]

_SPECIAL_VALUES = {
    "NaN": "nan",
    "Infinity": "positive_infinity",
    "-Infinity": "negative_infinity",
}
_NONFINITE_POLICIES = {"error", "classify"}
_INTEGER_RANGES = {
    "INT8": (-128, 127),
    "UINT8": (0, 255),
    "INT16": (-32768, 32767),
    "UINT16": (0, 65535),
    "INT32": (-2147483648, 2147483647),
    "UINT32": (0, 4294967295),
    "INT64": (-9223372036854775808, 9223372036854775807),
    "UINT64": (0, 18446744073709551615),
}
_Number = int | float
_Pair = tuple[_Number, _Number] | None
_DEFAULT_FIELD_DATATYPES = {
    "box": "FP32",
    "score": "FP32",
    "class_id": "INT64",
    "track_id": "INT64",
    "mask": "INT64",
    "embedding": "FP32",
}
_FIELD_DATATYPE_ALIASES = {
    "boxes": "box",
    "scores": "score",
    "class": "class_id",
    "track": "track_id",
    "masks": "mask",
    "embeddings": "embedding",
}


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


def _identifier(value: Any, path: str) -> str:
    if isinstance(value, str):
        _fail(bool(value), f"{path} must not be empty")
        return value
    _fail(isinstance(value, int) and not isinstance(value, bool), f"{path} must be a string or integer")
    return str(value)


def _reid_embedding_scope_key(record_id: str, gallery_id: str, axis: int) -> str:
    return json.dumps([record_id, gallery_id, axis], ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def _shape(record: dict[str, Any], path: str) -> tuple[int, ...]:
    raw_shape = _list(_field(record, "shape", path), f"{path}.shape", nonempty=True)
    shape = []
    for index, extent in enumerate(raw_shape):
        _fail(isinstance(extent, int) and not isinstance(extent, bool) and extent > 0, f"{path}.shape[{index}] must be a positive integer")
        shape.append(extent)
    return tuple(shape)


def _nan_inf_policy(policy: dict[str, Any]) -> str:
    value = policy.get("nan_inf_policy", "error")
    _fail(value in _NONFINITE_POLICIES, f"unsupported nan_inf_policy {value!r}")
    return value


def _classifications() -> dict[str, dict[str, int]]:
    return {
        "reference": {"nan": 0, "positive_infinity": 0, "negative_infinity": 0},
        "amd": {"nan": 0, "positive_infinity": 0, "negative_infinity": 0},
    }


def _number(value: Any, path: str) -> tuple[_Number | None, str | None]:
    _fail(not isinstance(value, bool), f"boolean numeric value at {path}")
    if isinstance(value, int):
        return value, None
    if isinstance(value, float):
        if math.isnan(value):
            return None, "nan"
        if math.isinf(value):
            return None, "positive_infinity" if value > 0 else "negative_infinity"
        return value, None
    if isinstance(value, str) and value in _SPECIAL_VALUES:
        return None, _SPECIAL_VALUES[value]
    raise ValueError(f"invalid numeric value at {path}: {value!r}")


def _record_classification(
    value: Any,
    path: str,
    side: str,
    classifications: dict[str, dict[str, int]],
) -> tuple[_Number | None, str | None]:
    number, classification = _number(value, path)
    if classification is not None:
        classifications[side][classification] += 1
    return number, classification


def _paired_values(
    reference: list[Any],
    amd: list[Any],
    path: str,
    nan_inf_policy: str,
    classifications: dict[str, dict[str, int]],
) -> list[_Pair]:
    _fail(len(reference) == len(amd), f"reference/AMD value count mismatch at {path}")
    _fail(bool(reference), f"empty reference/AMD values at {path}")
    pairs = []
    for index, (reference_value, amd_value) in enumerate(zip(reference, amd)):
        item_path = f"{path}[{index}]"
        reference_number, reference_class = _record_classification(reference_value, f"{item_path}.reference", "reference", classifications)
        amd_number, amd_class = _record_classification(amd_value, f"{item_path}.amd", "amd", classifications)
        if reference_class is not None or amd_class is not None:
            _fail(nan_inf_policy != "error", f"nonfinite numeric value at {item_path}")
            _fail(reference_class == amd_class and reference_class is not None, f"nonfinite reference/AMD mismatch at {item_path}")
            pairs.append(None)
        else:
            pairs.append((reference_number, amd_number))
    return pairs


def _structured_number(
    value: Any,
    path: str,
    side: str | None,
    classifications: dict[str, dict[str, int]],
    nan_inf_policy: str,
) -> float:
    if side is None:
        number, classification = _number(value, path)
    else:
        number, classification = _record_classification(value, path, side, classifications)
    _fail(classification is None, f"nonfinite structured numeric value at {path} under {nan_inf_policy} policy")
    try:
        return float(number)
    except OverflowError as error:
        raise ValueError(f"numeric value is not FP64-representable at {path}") from error


def _float(value: _Number, path: str = "result") -> float:
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError(f"{path} is not FP64-representable") from error
    _fail(not math.isnan(result), f"{path} is NaN")
    return result


def _result(
    value: _Number,
    sample_count: int,
    scope_values: dict[str, _Number],
    classifications: dict[str, dict[str, int]],
    counts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    _fail(isinstance(sample_count, int) and not isinstance(sample_count, bool) and sample_count >= 1, "sample_count must be at least one")
    result = {
        "value": _float(value),
        "sample_count": sample_count,
        "scope_values": {_text(key, "scope key"): _float(item, f"scope value {key}") for key, item in scope_values.items()},
        "classifications": classifications,
    }
    if counts is not None:
        result["counts"] = counts
    return result


def _records(collection: dict[str, Any]) -> list[dict[str, Any]]:
    for field in ("collection_id", "dataset_digest", "annotation_digest", "reference_result_digest", "amd_result_digest"):
        _text(_field(collection, field, "collection"), f"collection.{field}")
    _fail(not any(key in collection for key in ("reference_records", "amd_records", "annotation_records")), "collection must contain one joined records list")
    raw_records = _list(_field(collection, "records", "collection"), "collection.records", nonempty=True)
    records = []
    identities = set()
    for index, raw_record in enumerate(raw_records):
        path = f"collection.records[{index}]"
        record = dict(_mapping(raw_record, path))
        identity = _identifier(_field(record, "id", path), f"{path}.id")
        _fail(identity not in identities, f"duplicate record identity {identity!r}")
        identities.add(identity)
        record["id"] = identity
        records.append(record)
    return records


def _special_string(value: Any) -> bool:
    return isinstance(value, str) and value in _SPECIAL_VALUES


def validate_tensor_datatype(values: Iterable[Any], datatype: str) -> None:
    datatype = _text(datatype, "datatype").upper()
    _fail(datatype in {*_INTEGER_RANGES, "FP16", "FP32"}, f"unsupported tensor datatype {datatype!r}")
    _fail(not isinstance(values, (str, bytes, dict)), "values must be an iterable of scalars")
    try:
        iterator = iter(values)
    except TypeError as error:
        raise ValueError("values must be an iterable of scalars") from error
    for index, value in enumerate(iterator):
        path = f"values[{index}]"
        _fail(not isinstance(value, bool), f"boolean {datatype} value at {path}")
        if datatype in {"FP16", "FP32"} and (_special_string(value) or (isinstance(value, float) and not math.isfinite(value))):
            continue
        if datatype in _INTEGER_RANGES:
            minimum, maximum = _INTEGER_RANGES[datatype]
            _fail(isinstance(value, int) and not isinstance(value, bool), f"{datatype} value at {path} must be an integer")
            _fail(minimum <= value <= maximum, f"{datatype} value out of range at {path}")
            continue
        _fail(isinstance(value, (int, float)) and not isinstance(value, bool), f"{datatype} value at {path} must be numeric")
        try:
            number = float(value)
        except OverflowError as error:
            raise ValueError(f"{datatype} value is not representable at {path}") from error
        if not math.isfinite(number):
            continue
        try:
            restored = struct.unpack("e" if datatype == "FP16" else "f", struct.pack("e" if datatype == "FP16" else "f", number))[0]
        except (OverflowError, struct.error) as error:
            raise ValueError(f"{datatype} value is not representable at {path}") from error
        _fail(restored == value, f"{datatype} value does not round-trip exactly at {path}")
        if number == 0 and isinstance(value, float):
            _fail(math.copysign(1.0, restored) == math.copysign(1.0, value), f"{datatype} signed zero does not round-trip at {path}")


def _structured_field_datatypes(policy: dict[str, Any]) -> dict[str, Any]:
    raw = _mapping(policy.get("field_datatypes", {}), "policy.field_datatypes")
    datatypes = dict(_DEFAULT_FIELD_DATATYPES)
    explicit = set()
    for raw_name, raw_datatype in raw.items():
        _fail(isinstance(raw_name, str), "policy.field_datatypes keys must be strings")
        name = _FIELD_DATATYPE_ALIASES.get(raw_name, raw_name)
        _fail(name in datatypes, f"unsupported structured field datatype {raw_name!r}")
        datatype = _text(raw_datatype, f"policy.field_datatypes.{raw_name}").upper()
        validate_tensor_datatype([], datatype)
        datatypes[name] = datatype
        explicit.add(name)
    return {"values": datatypes, "explicit": explicit}


def _validate_structured_values(values: Iterable[Any], field: str, path: str, fields: dict[str, Any]) -> None:
    datatype = fields["values"][field]
    for index, value in enumerate(values):
        try:
            validate_tensor_datatype([value], datatype)
        except ValueError as error:
            legacy_field = field not in fields["explicit"]
            if legacy_field and field in {"class_id", "track_id"} and isinstance(value, str) and value:
                continue
            raise ValueError(f"{path}[{index}] does not satisfy {datatype}: {error}") from error


def _structured_identifier(value: Any, field: str, path: str, fields: dict[str, Any]) -> str:
    _validate_structured_values([value], field, path, fields)
    return _identifier(value, path)


def _tolerance(value: Any, path: str) -> float:
    _fail(isinstance(value, (int, float)) and not isinstance(value, bool), f"{path} must be numeric")
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError(f"{path} must be finite and nonnegative") from error
    _fail(math.isfinite(result) and result >= 0, f"{path} must be finite and nonnegative")
    return result


def _policy_tolerances(policy: dict[str, Any]) -> tuple[float, float]:
    threshold = policy.get("threshold", {})
    _fail(isinstance(threshold, dict), "policy.threshold must be an object")
    _fail("atol" in policy or "atol" in threshold, "missing elementwise atol policy")
    _fail("rtol" in policy or "rtol" in threshold, "missing elementwise rtol policy")
    return (
        _tolerance(policy.get("atol", threshold.get("atol")), "policy atol"),
        _tolerance(policy.get("rtol", threshold.get("rtol")), "policy rtol"),
    )


def _normalized_errors(pairs: list[_Pair], atol: float, rtol: float, path: str) -> list[float]:
    errors = []
    for index, pair in enumerate(pairs):
        if pair is None:
            errors.append(0.0)
            continue
        reference, amd = pair
        denominator = atol + rtol * abs(reference)
        difference = abs(amd - reference)
        if denominator == 0:
            _fail(difference == 0, f"zero-tolerance mismatch at {path}[{index}]")
            errors.append(0.0)
            continue
        try:
            errors.append(_float(difference / denominator, f"normalized error at {path}[{index}]"))
        except OverflowError as error:
            raise ValueError(f"normalized error overflow at {path}[{index}]") from error
    return errors


def _absolute_errors(pairs: list[_Pair], path: str) -> list[float]:
    return [
        0.0 if pair is None else _float(abs(pair[1] - pair[0]), f"absolute error at {path}[{index}]")
        for index, pair in enumerate(pairs)
    ]


def normalized_elementwise_error(
    reference: Sequence[Any],
    amd: Sequence[Any],
    atol: float,
    rtol: float,
    nan_inf_policy: str = "error",
) -> float:
    _fail(nan_inf_policy in _NONFINITE_POLICIES, f"unsupported nan_inf_policy {nan_inf_policy!r}")
    _fail(not isinstance(reference, (str, bytes, dict)) and not isinstance(amd, (str, bytes, dict)), "reference and amd must be scalar sequences")
    try:
        reference_values = list(reference)
        amd_values = list(amd)
    except TypeError as error:
        raise ValueError("reference and amd must be scalar sequences") from error
    pairs = _paired_values(reference_values, amd_values, "values", nan_inf_policy, _classifications())
    errors = _normalized_errors(pairs, _tolerance(atol, "atol"), _tolerance(rtol, "rtol"), "values")
    return max(errors)


def _array_record(
    record: dict[str, Any],
    index: int,
    nan_inf_policy: str,
    classifications: dict[str, dict[str, int]],
) -> dict[str, Any]:
    path = f"collection.records[{index}]"
    shape = _shape(record, path)
    reference = _list(_field(record, "reference", path), f"{path}.reference", nonempty=True)
    amd = _list(_field(record, "amd", path), f"{path}.amd", nonempty=True)
    expected = math.prod(shape)
    _fail(len(reference) == expected and len(amd) == expected, f"shape/value count mismatch at {path}")
    return {
        "id": record["id"],
        "shape": shape,
        "reference": reference,
        "amd": amd,
        "pairs": _paired_values(reference, amd, path, nan_inf_policy, classifications),
        "record_index": index,
        "plane_role": record.get("plane_role", record.get("plane")),
        "plane_index": record.get("plane_index"),
    }


def _array_records(
    records: list[dict[str, Any]],
    nan_inf_policy: str,
    classifications: dict[str, dict[str, int]],
) -> list[dict[str, Any]]:
    return [_array_record(record, index, nan_inf_policy, classifications) for index, record in enumerate(records)]


def _validate_array_datatypes(records: list[dict[str, Any]], datatype: Any) -> None:
    if datatype is None:
        return
    for record in records:
        validate_tensor_datatype(record["reference"], datatype)
        validate_tensor_datatype(record["amd"], datatype)


def _elementwise_array_result(
    records: list[dict[str, Any]],
    scope: str,
    classifications: dict[str, dict[str, int]],
    error_function: Callable[[list[_Pair], str], list[float]],
    detailed_scope: str = "per-sequence",
) -> dict[str, Any]:
    _fail(scope in {"overall", "per-element", detailed_scope}, f"unsupported elementwise scope {scope!r}")
    per_record = {}
    per_element = {}
    sample_count = 0
    for record in records:
        identity = record["id"]
        errors = error_function(record["pairs"], f"record {identity}")
        per_record[identity] = max(errors)
        sample_count += len(errors)
        if scope in {"per-element", "per-plane-per-pixel"}:
            for index, error in enumerate(errors):
                per_element[f"{identity}[{index}]"] = error
    value = max(per_record.values())
    if scope == "overall":
        scope_values = {"overall": value}
    elif scope in {"per-element", "per-plane-per-pixel"}:
        scope_values = per_element
    else:
        scope_values = per_record
    return _result(value, sample_count, scope_values, classifications)


def _exact_sequence_result(
    records: list[dict[str, Any]],
    scope: str,
    classifications: dict[str, dict[str, int]],
) -> dict[str, Any]:
    _fail(scope in {"overall", "per-sequence"}, f"unsupported exact-sequence scope {scope!r}")
    values = {}
    for record in records:
        equal = all(pair is None or pair[0] == pair[1] for pair in record["pairs"])
        values[record["id"]] = 0.0 if equal else 1.0
    value = max(values.values())
    return _result(value, len(records), {"overall": value} if scope == "overall" else values, classifications)


def _finite_pairs(record: dict[str, Any]) -> list[tuple[float, float]]:
    pairs = []
    for pair in record["pairs"]:
        if pair is None:
            continue
        try:
            pairs.append((float(pair[0]), float(pair[1])))
        except OverflowError as error:
            raise ValueError(f"array value is not FP64-representable in record {record['id']}") from error
    _fail(bool(pairs), f"record {record['id']} has no finite paired values")
    return pairs


def _format_policy(policy: dict[str, Any]) -> dict[str, Any]:
    merged = dict(policy)
    pixel_format = merged.get("pixel_format")
    if isinstance(pixel_format, dict):
        merged.update(pixel_format)
        name = pixel_format.get("name", pixel_format.get("format"))
        merged["pixel_format"] = name
    packed_format = merged.get("packed_format")
    if isinstance(packed_format, str):
        merged["pixel_format"] = merged.get("pixel_format") or _text(packed_format, "policy.packed_format")
        merged["packed_format"] = True
    elif isinstance(packed_format, dict):
        merged.update(packed_format)
        name = packed_format.get("name", packed_format.get("format"))
        if merged.get("pixel_format") is None and name is not None:
            merged["pixel_format"] = name
        merged["packed_format"] = True
    return merged


def _pixel_descriptor(policy: dict[str, Any], *, image: bool) -> dict[str, Any]:
    policy = _format_policy(policy)
    datatype_value = policy.get("binding_datatype", policy.get("datatype"))
    datatype = _text(datatype_value, "policy.datatype").upper() if datatype_value is not None else None
    pixel_format_value = policy.get("pixel_format")
    pixel_format = _text(pixel_format_value, "policy.pixel_format").upper() if pixel_format_value is not None else None
    if image:
        _fail(pixel_format is not None or datatype is not None, "missing image pixel_format/datatype policy")
    floating = datatype in {"FP16", "FP32"} or pixel_format in {"FP16", "FP32"}
    if floating:
        floating_datatype = pixel_format if pixel_format in {"FP16", "FP32"} else datatype
        _fail(datatype is None or pixel_format not in {"FP16", "FP32"} or datatype == pixel_format, "conflicting image pixel_format and datatype")
        return {"peak": 1.0, "datatype": floating_datatype, "container_bits": None, "significant_bits": None, "significant_shift": None}
    if image:
        _fail(pixel_format is not None, "missing integer image pixel_format policy")
    if datatype_value is not None:
        _fail(datatype in _INTEGER_RANGES, f"unsupported numeric datatype {datatype_value!r}")
    bits = policy.get("significant_bits")
    _fail(isinstance(bits, int) and not isinstance(bits, bool) and 1 <= bits <= 64, "policy.significant_bits must be an integer from 1 through 64")
    container_bits = policy.get("container_bits")
    if container_bits is None and datatype in _INTEGER_RANGES:
        minimum, maximum = _INTEGER_RANGES[datatype]
        container_bits = max(abs(minimum), maximum).bit_length()
    if container_bits is None:
        container_bits = 16 if pixel_format in {"P010", "P016"} else bits
    _fail(isinstance(container_bits, int) and not isinstance(container_bits, bool) and bits <= container_bits <= 64, "policy.container_bits must be an integer from significant_bits through 64")
    shift = policy.get("significant_shift", container_bits - bits)
    _fail(isinstance(shift, int) and not isinstance(shift, bool) and 0 <= shift <= container_bits - bits, "policy.significant_shift must place significant_bits inside container_bits")
    return {
        "peak": float((1 << bits) - 1),
        "datatype": datatype,
        "container_bits": container_bits,
        "significant_bits": bits,
        "significant_shift": shift,
    }


def _pixel_peak(policy: dict[str, Any], *, image: bool) -> tuple[float, str | None]:
    descriptor = _pixel_descriptor(policy, image=image)
    return descriptor["peak"], descriptor["datatype"]


def _psnr(record: dict[str, Any], peak: float) -> float:
    pairs = _finite_pairs(record)
    try:
        mse = math.fsum((amd - reference) ** 2 for reference, amd in pairs) / len(pairs)
    except OverflowError as error:
        raise ValueError(f"PSNR overflow in record {record['id']}") from error
    if mse == 0:
        return 1_000_000.0
    value = 20.0 * math.log10(peak) - 10.0 * math.log10(mse)
    return _float(value, f"PSNR for record {record['id']}")


def _ssim(record: dict[str, Any], peak: float) -> float:
    pairs = _finite_pairs(record)
    count = len(pairs)
    try:
        reference_mean = math.fsum(reference for reference, _ in pairs) / count
        amd_mean = math.fsum(amd for _, amd in pairs) / count
        reference_variance = math.fsum((reference - reference_mean) ** 2 for reference, _ in pairs) / count
        amd_variance = math.fsum((amd - amd_mean) ** 2 for _, amd in pairs) / count
        covariance = math.fsum((reference - reference_mean) * (amd - amd_mean) for reference, amd in pairs) / count
    except OverflowError as error:
        raise ValueError(f"SSIM overflow in record {record['id']}") from error
    c1 = (0.01 * peak) ** 2
    c2 = (0.03 * peak) ** 2
    numerator = (2 * reference_mean * amd_mean + c1) * (2 * covariance + c2)
    denominator = (reference_mean**2 + amd_mean**2 + c1) * (reference_variance + amd_variance + c2)
    _fail(denominator != 0, f"undefined SSIM denominator in record {record['id']}")
    return _float(numerator / denominator, f"SSIM for record {record['id']}")


def _quality_array_result(
    records: list[dict[str, Any]],
    scope: str,
    classifications: dict[str, dict[str, int]],
    quality_function: Callable[[dict[str, Any], float], float],
    peak: float | dict[str, float],
    detailed_scope: str,
) -> dict[str, Any]:
    _fail(scope in {"overall", detailed_scope}, f"unsupported quality scope {scope!r}")
    values = {record["id"]: quality_function(record, peak[record["id"]] if isinstance(peak, dict) else peak) for record in records}
    value = min(values.values())
    sample_count = sum(len(record["pairs"]) for record in records)
    return _result(value, sample_count, {"overall": value} if scope == "overall" else values, classifications)


def _plane_configuration(base: dict[str, Any], configuration: Any) -> dict[str, Any]:
    merged = dict(base)
    if isinstance(configuration, str):
        planes = base.get("planes")
        if isinstance(planes, dict) and configuration in planes:
            role_configuration = planes[configuration]
            _fail(isinstance(role_configuration, dict), f"plane {configuration!r} descriptor must be an object")
            merged.update(role_configuration)
        elif isinstance(planes, list):
            matches = [plane for plane in planes if isinstance(plane, dict) and plane.get("role", plane.get("name")) == configuration]
            _fail(len(matches) <= 1, f"ambiguous plane role {configuration!r}")
            if matches:
                merged.update(matches[0])
    elif isinstance(configuration, dict):
        merged.update(configuration)
    else:
        raise ValueError("plane roles must be nonempty strings or descriptor objects")
    return merged


def _image_descriptor_pattern(policy: dict[str, Any], record: dict[str, Any]) -> list[dict[str, Any]]:
    base = _format_policy(policy)
    role = record["plane_role"]
    if role is not None:
        role = _text(role, f"record {record['id']}.plane_role")
    plane_index = record["plane_index"]
    _fail(plane_index is None or (isinstance(plane_index, int) and not isinstance(plane_index, bool) and plane_index >= 0), f"record {record['id']}.plane_index must be a nonnegative integer")
    planes = base.get("planes")
    roles = base.get("plane_roles")
    packed = base.get("packed_format", False)
    _fail(isinstance(packed, bool), "policy.packed_format must be a boolean or descriptor object")
    _fail(roles is None or isinstance(roles, (list, dict)), "policy.plane_roles must be a list or object")
    _fail(planes is None or isinstance(planes, (list, dict)), "policy.planes must be a list or object")
    if packed and isinstance(roles, list) and roles and role is None and plane_index is None:
        return [_pixel_descriptor(_plane_configuration(base, configuration), image=True) for configuration in roles]
    configuration: Any = {}
    if isinstance(planes, dict):
        if role is not None:
            _fail(role in planes, f"unknown plane role {role!r} in record {record['id']}")
            configuration = role
        elif plane_index is not None or len(planes) > 1:
            keys = list(planes)
            index = plane_index if plane_index is not None else record["record_index"]
            _fail(index < len(keys), f"missing plane descriptor for record {record['id']}")
            configuration = keys[index]
        elif len(planes) == 1:
            configuration = next(iter(planes))
    elif isinstance(planes, list):
        _fail(bool(planes), "policy.planes must not be empty")
        if role is not None:
            matches = [plane for plane in planes if (isinstance(plane, str) and plane == role) or (isinstance(plane, dict) and plane.get("role", plane.get("name")) == role)]
            _fail(len(matches) == 1, f"unknown or ambiguous plane role {role!r} in record {record['id']}")
            configuration = matches[0]
        else:
            index = plane_index if plane_index is not None else (record["record_index"] if len(planes) > 1 else 0)
            _fail(index < len(planes), f"missing plane descriptor for record {record['id']}")
            configuration = planes[index]
    if isinstance(roles, dict):
        role_name = role
        if role_name is None and isinstance(configuration, str) and configuration in roles:
            role_name = configuration
        if role_name is None and plane_index is not None and not configuration:
            _fail(plane_index < len(roles), f"missing plane role for record {record['id']}")
            role_name = list(roles)[plane_index]
        if role_name is None and not configuration and len(roles) == 1:
            role_name = next(iter(roles))
        if role_name is not None:
            _fail(role_name in roles, f"unknown plane role {role_name!r} in record {record['id']}")
            role_configuration = _mapping(roles[role_name], f"policy.plane_roles.{role_name}")
            plane_configuration = configuration
            if isinstance(configuration, str):
                plane_configuration = planes.get(configuration, {}) if isinstance(planes, dict) else {}
            _fail(isinstance(plane_configuration, dict), f"plane descriptor for {role_name!r} must be an object")
            configuration = {**plane_configuration, **role_configuration}
        elif not configuration and len(roles) > 1:
            raise ValueError(f"record {record['id']} requires plane_role or plane_index")
    elif isinstance(roles, list) and not packed:
        _fail(all(isinstance(item, (str, dict)) for item in roles), "policy.plane_roles entries must be strings or objects")
        if role is not None:
            names = [item if isinstance(item, str) else item.get("role", item.get("name")) for item in roles]
            _fail(role in names, f"unknown plane role {role!r} in record {record['id']}")
            if not configuration:
                configuration = roles[names.index(role)]
        elif plane_index is not None and not configuration:
            _fail(plane_index < len(roles), f"missing plane role for record {record['id']}")
            configuration = roles[plane_index]
    return [_pixel_descriptor(_plane_configuration(base, configuration), image=True)]


def _unpack_integer_record(record: dict[str, Any], descriptors: list[dict[str, Any]]) -> None:
    for side in ("reference", "amd"):
        unpacked = list(record[side])
        for index, value in enumerate(unpacked):
            if _special_string(value) or (isinstance(value, float) and not math.isfinite(value)):
                continue
            descriptor = descriptors[index % len(descriptors)]
            container_bits = descriptor["container_bits"]
            _fail(isinstance(value, int) and not isinstance(value, bool), f"integer image value required at {record['id']}.{side}[{index}]")
            _fail(0 <= value < (1 << container_bits), f"image container value out of range at {record['id']}.{side}[{index}]")
            unpacked[index] = (value >> descriptor["significant_shift"]) & ((1 << descriptor["significant_bits"]) - 1)
        record[side] = unpacked
    record["pairs"] = [None if pair is None else (record["reference"][index], record["amd"][index]) for index, pair in enumerate(record["pairs"])]


def _image_metric(
    metric: str,
    scope: str,
    records: list[dict[str, Any]],
    policy: dict[str, Any],
    nan_inf_policy: str,
) -> dict[str, Any]:
    _fail(metric in {"pixel-max-abs-error", "psnr"}, f"unsupported image metric {metric!r}")
    classifications = _classifications()
    arrays = _array_records(records, nan_inf_policy, classifications)
    patterns = {record["id"]: _image_descriptor_pattern(policy, record) for record in arrays}
    descriptors = [descriptor for pattern in patterns.values() for descriptor in pattern]
    datatypes = {descriptor["datatype"] for descriptor in descriptors}
    floating = any(datatype in {"FP16", "FP32"} for datatype in datatypes)
    _fail(not floating or datatypes in ({"FP16"}, {"FP32"}), "image records must use one consistent floating-point datatype")
    peaks = {}
    for record in arrays:
        pattern = patterns[record["id"]]
        if floating:
            _validate_array_datatypes([record], next(iter(datatypes)))
        else:
            _unpack_integer_record(record, pattern)
        record_peaks = {descriptor["peak"] for descriptor in pattern}
        _fail(len(record_peaks) == 1 or metric != "psnr", f"packed PSNR requires one significant range in record {record['id']}")
        peaks[record["id"]] = pattern[0]["peak"]
    if metric == "psnr":
        _fail(scope in {"overall", "per-plane"}, f"unsupported image PSNR scope {scope!r}")
        return _quality_array_result(arrays, scope, classifications, _psnr, peaks, "per-plane")
    _fail(scope in {"overall", "per-element", "per-plane", "per-plane-per-pixel"}, f"unsupported image error scope {scope!r}")
    detailed_scope = "per-plane-per-pixel" if scope == "per-plane-per-pixel" else "per-plane"
    if floating and policy.get("comparator") == "paired-element-v1":
        atol, rtol = _policy_tolerances(policy)
        error_function = lambda pairs, path: _normalized_errors(pairs, atol, rtol, path)
    else:
        error_function = _absolute_errors
    return _elementwise_array_result(arrays, scope, classifications, error_function, detailed_scope)


def _box(
    value: Any,
    path: str,
    side: str | None,
    classifications: dict[str, dict[str, int]],
    nan_inf_policy: str,
    fields: dict[str, Any],
) -> tuple[float, float, float, float]:
    coordinates = _list(value, path)
    _fail(len(coordinates) == 4, f"{path} must contain four xyxy coordinates")
    _validate_structured_values(coordinates, "box", path, fields)
    box = tuple(
        _structured_number(coordinate, f"{path}[{index}]", side, classifications, nan_inf_policy)
        for index, coordinate in enumerate(coordinates)
    )
    _fail(box[2] > box[0] and box[3] > box[1], f"{path} must have positive xyxy area")
    return box


def _iou(first: tuple[float, float, float, float], second: tuple[float, float, float, float]) -> float:
    width = max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
    height = max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
    intersection = width * height
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    union = first_area + second_area - intersection
    _fail(math.isfinite(union) and union > 0, "invalid or overflowing box geometry")
    if intersection == 0:
        return 0.0
    result = intersection / union
    _fail(math.isfinite(result), "nonfinite IoU")
    return result


def _prediction(
    value: Any,
    path: str,
    side: str,
    classifications: dict[str, dict[str, int]],
    nan_inf_policy: str,
    fields: dict[str, Any],
) -> dict[str, Any]:
    prediction = _mapping(value, path)
    class_id = _field(prediction, "class_id", path)
    score = _field(prediction, "score", path)
    _validate_structured_values([score], "score", f"{path}.score", fields)
    return {
        "class_id": _structured_identifier(class_id, "class_id", f"{path}.class_id", fields),
        "score": _structured_number(score, f"{path}.score", side, classifications, nan_inf_policy),
        "box": _box(_field(prediction, "box", path), f"{path}.box", side, classifications, nan_inf_policy, fields),
    }


def _annotation_box(
    value: Any,
    path: str,
    classifications: dict[str, dict[str, int]],
    nan_inf_policy: str,
    fields: dict[str, Any],
) -> dict[str, Any]:
    annotation = _mapping(value, path)
    return {
        "class_id": _structured_identifier(_field(annotation, "class_id", path), "class_id", f"{path}.class_id", fields),
        "box": _box(_field(annotation, "box", path), f"{path}.box", None, classifications, nan_inf_policy, fields),
    }


def _policy_threshold(policy: dict[str, Any], names: tuple[str, ...]) -> float:
    present = [name for name in names if name in policy]
    _fail(bool(present), f"missing policy threshold {names[0]}")
    values = [_tolerance(policy[name], f"policy.{name}") for name in present]
    _fail(all(value == values[0] for value in values), f"conflicting policy thresholds {present}")
    return values[0]


def _detector_records(
    records: list[dict[str, Any]],
    classifications: dict[str, dict[str, int]],
    nan_inf_policy: str,
    fields: dict[str, Any],
) -> list[dict[str, Any]]:
    frames = []
    for index, record in enumerate(records):
        path = f"collection.records[{index}]"
        frame = {"id": record["id"]}
        for side in ("reference", "amd"):
            predictions = _list(_field(record, side, path), f"{path}.{side}")
            frame[side] = [
                _prediction(prediction, f"{path}.{side}[{prediction_index}]", side, classifications, nan_inf_policy, fields)
                for prediction_index, prediction in enumerate(predictions)
            ]
        annotations = _list(_field(record, "annotation", path), f"{path}.annotation")
        frame["annotation"] = [
            _annotation_box(annotation, f"{path}.annotation[{annotation_index}]", classifications, nan_inf_policy, fields)
            for annotation_index, annotation in enumerate(annotations)
        ]
        frames.append(frame)
    _fail(sum(len(frame["annotation"]) for frame in frames) > 0, "detector collection has no ground-truth annotations")
    return frames


def _average_precision(recalls: list[float], precisions: list[float]) -> float:
    return math.fsum(
        max((precision for recall, precision in zip(recalls, precisions) if recall >= threshold), default=0.0)
        for threshold in (index / 100 for index in range(101))
    ) / 101


def _detector_backend(
    frames: list[dict[str, Any]],
    side: str,
    class_names: list[str],
    iou_threshold: float,
    confidence_threshold: float,
) -> dict[str, dict[str, Any]]:
    output = {}
    for class_name in class_names:
        ground_truth = sum(sum(annotation["class_id"] == class_name for annotation in frame["annotation"]) for frame in frames)
        predictions = []
        for frame_index, frame in enumerate(frames):
            for prediction_index, prediction in enumerate(frame[side]):
                if prediction["class_id"] == class_name and prediction["score"] >= confidence_threshold:
                    predictions.append((prediction["score"], frame_index, prediction_index, prediction["box"]))
        predictions.sort(key=lambda item: (-item[0], item[1], item[2]))
        matched = [set() for _ in frames]
        true_positives = []
        false_positives = []
        for _, frame_index, _, box in predictions:
            candidates = []
            for annotation_index, annotation in enumerate(frames[frame_index]["annotation"]):
                if annotation["class_id"] != class_name or annotation_index in matched[frame_index]:
                    continue
                overlap = _iou(box, annotation["box"])
                if overlap >= iou_threshold:
                    candidates.append((-overlap, annotation_index))
            if candidates:
                _, annotation_index = min(candidates)
                matched[frame_index].add(annotation_index)
                true_positives.append(1)
                false_positives.append(0)
            else:
                true_positives.append(0)
                false_positives.append(1)
        cumulative_tp = 0
        cumulative_fp = 0
        recalls = []
        precisions = []
        for true_positive, false_positive in zip(true_positives, false_positives):
            cumulative_tp += true_positive
            cumulative_fp += false_positive
            recalls.append(cumulative_tp / ground_truth if ground_truth else 0.0)
            precisions.append(cumulative_tp / (cumulative_tp + cumulative_fp))
        total_tp = sum(true_positives)
        output[class_name] = {
            "ap": _average_precision(recalls, precisions) if ground_truth else None,
            "recall": total_tp / ground_truth if ground_truth else None,
            "counts": {
                "ground_truth": ground_truth,
                "predictions": len(predictions),
                "true_positives": total_tp,
                "false_positives": len(predictions) - total_tp,
            },
        }
    return output


def _detector_metric(
    metric: str,
    scope: str,
    records: list[dict[str, Any]],
    policy: dict[str, Any],
    nan_inf_policy: str,
) -> dict[str, Any]:
    _fail(metric in {"mAP", "recall"}, f"unsupported detector metric {metric!r}")
    iou_threshold = _policy_threshold(policy, ("detector_iou_threshold", "iou_threshold"))
    confidence_threshold = _policy_threshold(policy, ("detector_confidence_threshold", "confidence_threshold"))
    _fail(iou_threshold <= 1, "detector IoU threshold must not exceed one")
    classifications = _classifications()
    fields = _structured_field_datatypes(policy)
    frames = _detector_records(records, classifications, nan_inf_policy, fields)
    class_names = sorted({
        item["class_id"]
        for frame in frames
        for side in ("reference", "amd", "annotation")
        for item in frame[side]
    })
    _fail(bool(class_names), "detector collection has no classes")
    reference = _detector_backend(frames, "reference", class_names, iou_threshold, confidence_threshold)
    amd = _detector_backend(frames, "amd", class_names, iou_threshold, confidence_threshold)
    quality_key = "ap" if metric == "mAP" else "recall"
    differences = {}
    for name in class_names:
        ground_truth = reference[name]["counts"]["ground_truth"]
        _fail(ground_truth > 0, f"undefined zero-ground-truth detector {quality_key} for class {name!r}")
        differences[name] = 100 * abs(reference[name][quality_key] - amd[name][quality_key])
    defined_classes = [name for name in class_names if reference[name]["counts"]["ground_truth"] > 0]
    _fail(bool(defined_classes), "detector collection has no defined per-class metrics")
    if scope == "overall":
        reference_macro = math.fsum(reference[name][quality_key] for name in defined_classes) / len(defined_classes)
        amd_macro = math.fsum(amd[name][quality_key] for name in defined_classes) / len(defined_classes)
        value = 100 * abs(reference_macro - amd_macro)
        scope_values = {"overall": value, **{f"class:{name}": differences[name] for name in class_names}}
        sample_count = len(frames)
        counts = {}
        for side, values in (("reference", reference), ("amd", amd)):
            counts[side] = {
                key: sum(values[name]["counts"][key] for name in class_names)
                for key in ("ground_truth", "predictions", "true_positives", "false_positives")
            }
    else:
        _fail(scope.startswith("class:") and bool(scope[6:]), f"unsupported detector scope {scope!r}")
        class_name = scope[6:]
        _fail(class_name in class_names, f"unknown detector class scope {scope!r}")
        value = differences[class_name]
        scope_values = {scope: value}
        ground_truth = reference[class_name]["counts"]["ground_truth"]
        sample_count = ground_truth or sum(
            any(item["class_id"] == class_name for side in ("reference", "amd", "annotation") for item in frame[side])
            for frame in frames
        )
        counts = {"reference": reference[class_name]["counts"], "amd": amd[class_name]["counts"]}
    return _result(value, sample_count, scope_values, classifications, counts)


def _top1_class(value: Any, path: str, fields: dict[str, Any]) -> str:
    if isinstance(value, dict):
        value = _field(value, "class_id", path)
        path = f"{path}.class_id"
    return _structured_identifier(value, "class_id", path, fields)


def _classifier_metric(
    scope: str,
    records: list[dict[str, Any]],
    policy: dict[str, Any],
    nan_inf_policy: str,
) -> dict[str, Any]:
    classifications = _classifications()
    fields = _structured_field_datatypes(policy)
    parsed = []
    for index, record in enumerate(records):
        path = f"collection.records[{index}]"
        item = {"id": record["id"]}
        for side, field in (("reference", "reference_top1"), ("amd", "amd_top1")):
            prediction = _field(record, field, path)
            item[side] = _top1_class(prediction, f"{path}.{field}", fields)
            if isinstance(prediction, dict) and "score" in prediction:
                _validate_structured_values([prediction["score"]], "score", f"{path}.{field}.score", fields)
                _structured_number(prediction["score"], f"{path}.{field}.score", side, classifications, nan_inf_policy)
        annotation = _mapping(_field(record, "annotation", path), f"{path}.annotation")
        item["annotation"] = _structured_identifier(_field(annotation, "class_id", path), "class_id", f"{path}.annotation.class_id", fields)
        parsed.append(item)
    class_names = sorted({item["annotation"] for item in parsed})
    _fail(bool(class_names), "classifier collection has no annotation classes")

    def accuracy(class_name: str | None) -> tuple[float, float, int, int, int]:
        selected = [item for item in parsed if class_name is None or item["annotation"] == class_name]
        total = len(selected)
        reference_correct = sum(item["reference"] == item["annotation"] for item in selected)
        amd_correct = sum(item["amd"] == item["annotation"] for item in selected)
        _fail(total > 0, f"undefined classifier accuracy for {class_name or 'overall'} scope with zero annotations")
        return reference_correct / total, amd_correct / total, total, reference_correct, amd_correct

    if scope == "overall":
        reference_accuracy, amd_accuracy, total, reference_correct, amd_correct = accuracy(None)
        scope_values = {"overall": 100 * abs(reference_accuracy - amd_accuracy)}
        for class_name in class_names:
            reference_class, amd_class, _, _, _ = accuracy(class_name)
            scope_values[f"class:{class_name}"] = 100 * abs(reference_class - amd_class)
        sample_count = total
    else:
        _fail(scope.startswith("class:") and bool(scope[6:]), f"unsupported classifier scope {scope!r}")
        class_name = scope[6:]
        _fail(class_name in class_names, f"unknown classifier class scope {scope!r}")
        reference_accuracy, amd_accuracy, total, reference_correct, amd_correct = accuracy(class_name)
        scope_values = {scope: 100 * abs(reference_accuracy - amd_accuracy)}
        sample_count = total
    value = 100 * abs(reference_accuracy - amd_accuracy)
    counts = {"total": total, "reference_correct": reference_correct, "amd_correct": amd_correct}
    return _result(value, sample_count, scope_values, classifications, counts)


def _mask(record: dict[str, Any], field: str, path: str, expected: int, fields: dict[str, Any]) -> list[int]:
    values = _list(_field(record, field, path), f"{path}.{field}", nonempty=True)
    _fail(len(values) == expected, f"shape/value count mismatch at {path}.{field}")
    _validate_structured_values(values, "mask", f"{path}.{field}", fields)
    for index, value in enumerate(values):
        _fail(isinstance(value, int) and not isinstance(value, bool) and value >= 0, f"{path}.{field}[{index}] must be a nonnegative integer class ID")
    return values


def _segmentation_counts(frames: list[dict[str, Any]], side: str) -> dict[int, dict[str, int]]:
    counts = {}
    for frame in frames:
        for prediction, ground_truth in zip(frame[side], frame["annotation"]):
            prediction_counts = counts.setdefault(prediction, {"predictions": 0, "ground_truth": 0, "intersection": 0})
            prediction_counts["predictions"] += 1
            ground_truth_counts = counts.setdefault(ground_truth, {"predictions": 0, "ground_truth": 0, "intersection": 0})
            ground_truth_counts["ground_truth"] += 1
            if prediction == ground_truth:
                ground_truth_counts["intersection"] += 1
    return counts


def _segmentation_ious(counts: dict[int, dict[str, int]], class_names: list[int]) -> dict[int, float | None]:
    output = {}
    for class_name in class_names:
        values = counts.get(class_name, {"predictions": 0, "ground_truth": 0, "intersection": 0})
        union = values["predictions"] + values["ground_truth"] - values["intersection"]
        output[class_name] = values["intersection"] / union if union else None
    return output


def _segmentation_metric(
    scope: str,
    records: list[dict[str, Any]],
    policy: dict[str, Any],
    nan_inf_policy: str,
) -> dict[str, Any]:
    fields = _structured_field_datatypes(policy)
    frames = []
    sample_count = 0
    for index, record in enumerate(records):
        path = f"collection.records[{index}]"
        shape = _shape(record, path)
        expected = math.prod(shape)
        frame = {"id": record["id"]}
        for side in ("reference", "amd", "annotation"):
            frame[side] = _mask(record, side, path, expected, fields)
        sample_count += expected
        frames.append(frame)
    class_names = {class_name for frame in frames for side in ("reference", "amd", "annotation") for class_name in frame[side]}
    declared_classes = _list(policy.get("numerical_classes", []), "policy.numerical_classes")
    for index, class_name in enumerate(declared_classes):
        if isinstance(class_name, str):
            _fail(class_name.isdigit(), f"policy.numerical_classes[{index}] must be a nonnegative integer class ID")
            class_name = int(class_name)
        _fail(isinstance(class_name, int) and not isinstance(class_name, bool) and class_name >= 0, f"policy.numerical_classes[{index}] must be a nonnegative integer class ID")
        class_names.add(class_name)
    class_names = sorted(class_names)
    _fail(bool(class_names), "segmentation collection has no classes")
    reference = _segmentation_ious(_segmentation_counts(frames, "reference"), class_names)
    amd = _segmentation_ious(_segmentation_counts(frames, "amd"), class_names)
    differences = {}
    for class_name in class_names:
        _fail((reference[class_name] is None) == (amd[class_name] is None), f"one-sided empty segmentation union for class {class_name}")
        differences[class_name] = 0.0 if reference[class_name] is None else 100 * abs(reference[class_name] - amd[class_name])
    defined_classes = [class_name for class_name in class_names if reference[class_name] is not None]
    _fail(bool(defined_classes), "segmentation collection has no nonempty class unions")
    if scope == "overall":
        reference_macro = math.fsum(reference[class_name] for class_name in defined_classes) / len(defined_classes)
        amd_macro = math.fsum(amd[class_name] for class_name in defined_classes) / len(defined_classes)
        value = 100 * abs(reference_macro - amd_macro)
        scope_values = {"overall": value, **{f"class:{class_name}": differences[class_name] for class_name in class_names}}
    else:
        _fail(scope.startswith("class:") and scope[6:].isdigit(), f"unsupported segmentation scope {scope!r}")
        class_name = int(scope[6:])
        _fail(class_name in class_names, f"unknown segmentation class scope {scope!r}")
        value = differences[class_name]
        scope_values = {scope: value}
    return _result(value, sample_count, scope_values, _classifications())


def _track(
    value: Any,
    path: str,
    side: str | None,
    classifications: dict[str, dict[str, int]],
    nan_inf_policy: str,
    fields: dict[str, Any],
) -> dict[str, Any]:
    track = _mapping(value, path)
    return {
        "track_id": _structured_identifier(_field(track, "track_id", path), "track_id", f"{path}.track_id", fields),
        "box": _box(_field(track, "box", path), f"{path}.box", side, classifications, nan_inf_policy, fields),
    }


def _frame_id(value: Any, path: str) -> int | str:
    if isinstance(value, str):
        _fail(bool(value), f"{path} must not be empty")
        return value
    _fail(isinstance(value, int) and not isinstance(value, bool), f"{path} must be a string or integer")
    return value


def _frame_sort_key(frame_id: int | str) -> tuple[int, Any]:
    return (0, frame_id) if isinstance(frame_id, int) else (1, frame_id)


def _tracker_identity(frame: dict[str, Any], track: dict[str, Any]) -> tuple[Any, Any]:
    return frame["sequence_id"], track["track_id"]


def _tracker_records(
    records: list[dict[str, Any]],
    classifications: dict[str, dict[str, int]],
    nan_inf_policy: str,
    fields: dict[str, Any],
) -> list[dict[str, Any]]:
    frames = []
    frame_ids = set()
    for index, record in enumerate(records):
        path = f"collection.records[{index}]"
        sequence_id = _frame_id(record.get("sequence_id", record.get("source_id", "default")), f"{path}.sequence_id")
        frame_id = _frame_id(_field(record, "frame_id", path), f"{path}.frame_id")
        frame_key = (sequence_id, type(frame_id), frame_id)
        _fail(frame_key not in frame_ids, f"duplicate tracker frame_id {frame_id!r} in sequence {sequence_id!r}")
        frame_ids.add(frame_key)
        frame = {"id": record["id"], "sequence_id": sequence_id, "frame_id": frame_id}
        for side in ("reference", "amd", "annotation"):
            tracks = _list(_field(record, side, path), f"{path}.{side}")
            frame[side] = [
                _track(track, f"{path}.{side}[{track_index}]", side if side != "annotation" else None, classifications, nan_inf_policy, fields)
                for track_index, track in enumerate(tracks)
            ]
            identities = [track["track_id"] for track in frame[side]]
            _fail(len(identities) == len(set(identities)), f"duplicate track identity at {path}.{side}")
        frames.append(frame)
    frames.sort(key=lambda frame: (_frame_sort_key(frame["sequence_id"]), _frame_sort_key(frame["frame_id"])))
    _fail(sum(len(frame["annotation"]) for frame in frames) > 0, "tracker collection has no ground-truth trajectories")
    return frames


def _match_frame(
    ground_truth: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    threshold: float,
    previous_matches: dict[tuple[Any, Any], tuple[Any, Any]] | None = None,
    sequence_id: Any = "default",
) -> list[tuple[int, int, float]]:
    if not ground_truth or not predictions:
        return []
    previous_matches = previous_matches or {}
    ordered_ground_truth = sorted(enumerate(ground_truth), key=lambda item: (item[1]["track_id"], item[0]))
    ordered_predictions = sorted(enumerate(predictions), key=lambda item: (item[1]["track_id"], item[0]))
    size = len(ground_truth) + len(predictions)
    continuity_bonus = float(size + 1)
    cost = [[0.0] * size for _ in range(size)]
    eligible = {}
    for row, (ground_truth_index, ground_truth_track) in enumerate(ordered_ground_truth):
        ground_truth_id = ground_truth_track["track_id"]
        for column, (prediction_index, prediction_track) in enumerate(ordered_predictions):
            overlap = _iou(ground_truth_track["box"], prediction_track["box"])
            if overlap < threshold:
                continue
            prediction_id = prediction_track["track_id"]
            continuity = previous_matches.get((sequence_id, ground_truth_id)) == (sequence_id, prediction_id)
            cost[row][column] = -(overlap + (continuity_bonus if continuity else 0.0))
            eligible[(row, column)] = (ground_truth_index, prediction_index, overlap)
    assignment = _hungarian(cost)
    matches = [eligible[(row, column)] for row, column in enumerate(assignment) if (row, column) in eligible]
    matches.sort()
    return matches


def _hungarian(cost: list[list[_Number]]) -> list[int]:
    size = len(cost)
    _fail(size > 0 and all(len(row) == size for row in cost), "Hungarian assignment requires a nonempty square matrix")
    u = [0] * (size + 1)
    v = [0] * (size + 1)
    p = [0] * (size + 1)
    way = [0] * (size + 1)
    for row in range(1, size + 1):
        p[0] = row
        column0 = 0
        minimum = [math.inf] * (size + 1)
        used = [False] * (size + 1)
        while True:
            used[column0] = True
            row0 = p[column0]
            delta = math.inf
            column1 = 0
            for column in range(1, size + 1):
                if used[column]:
                    continue
                current = cost[row0 - 1][column - 1] - u[row0] - v[column]
                if current < minimum[column]:
                    minimum[column] = current
                    way[column] = column0
                if minimum[column] < delta:
                    delta = minimum[column]
                    column1 = column
            for column in range(size + 1):
                if used[column]:
                    u[p[column]] += delta
                    v[column] -= delta
                else:
                    minimum[column] -= delta
            column0 = column1
            if p[column0] == 0:
                break
        while True:
            column1 = way[column0]
            p[column0] = p[column1]
            column0 = column1
            if column0 == 0:
                break
    assignment = [-1] * size
    for column in range(1, size + 1):
        assignment[p[column] - 1] = column - 1
    return assignment


def _identity_counts(
    ground_truth_ids: list[str],
    prediction_ids: list[str],
    overlaps: dict[tuple[str, str], int],
) -> int:
    if not prediction_ids:
        return 0
    ground_truth_index = {identity: index for index, identity in enumerate(ground_truth_ids)}
    prediction_index = {identity: index for index, identity in enumerate(prediction_ids)}
    ground_truth_count = len(ground_truth_ids)
    prediction_count = len(prediction_ids)
    size = ground_truth_count + prediction_count
    cost = [[0] * size for _ in range(size)]
    for ground_truth, row in ground_truth_index.items():
        for prediction, column in prediction_index.items():
            cost[row][column] = -overlaps.get((ground_truth, prediction), 0)
    assignment = _hungarian(cost)
    identity_tp = 0
    for ground_truth, row in ground_truth_index.items():
        column = assignment[row]
        if column < prediction_count:
            identity_tp += overlaps.get((ground_truth, prediction_ids[column]), 0)
    return identity_tp


def _hota_assignments(
    frame: dict[str, Any],
    side: str,
    global_alignment: dict[tuple[str, str], float],
    alpha: float,
) -> list[tuple[int, int, float]]:
    ground_truth = frame["annotation"]
    predictions = frame[side]
    if not ground_truth or not predictions:
        return []
    ordered_ground_truth = sorted(enumerate(ground_truth), key=lambda item: (item[1]["track_id"], item[0]))
    ordered_predictions = sorted(enumerate(predictions), key=lambda item: (item[1]["track_id"], item[0]))
    size = len(ground_truth) + len(predictions)
    cost = [[0.0] * size for _ in range(size)]
    similarities = {}
    for row, (ground_truth_index, ground_truth_track) in enumerate(ordered_ground_truth):
        for column, (prediction_index, prediction_track) in enumerate(ordered_predictions):
            similarity = _iou(ground_truth_track["box"], prediction_track["box"])
            key = (_tracker_identity(frame, ground_truth_track), _tracker_identity(frame, prediction_track))
            cost[row][column] = -global_alignment.get(key, 0.0) * similarity if similarity >= alpha else 0.0
            similarities[(row, column)] = (ground_truth_index, prediction_index, similarity)
    assignment = _hungarian(cost)
    return [
        similarities[(row, assignment[row])]
        for row in range(len(ground_truth))
        if assignment[row] < len(predictions) and similarities[(row, assignment[row])][2] >= alpha
    ]


def _hota(
    frames: list[dict[str, Any]],
    side: str,
    ground_truth_occurrences: dict[str, int],
    prediction_occurrences: dict[str, int],
) -> float:
    ground_truth_total = sum(ground_truth_occurrences.values())
    prediction_total = sum(prediction_occurrences.values())
    potential_matches = {}
    for frame in frames:
        ground_truth = frame["annotation"]
        predictions = frame[side]
        similarities = [[_iou(track["box"], prediction["box"]) for prediction in predictions] for track in ground_truth]
        row_sums = [math.fsum(row) for row in similarities]
        column_sums = [math.fsum(similarities[row][column] for row in range(len(ground_truth))) for column in range(len(predictions))]
        for ground_truth_index, ground_truth_track in enumerate(ground_truth):
            for prediction_index, prediction_track in enumerate(predictions):
                similarity = similarities[ground_truth_index][prediction_index]
                denominator = row_sums[ground_truth_index] + column_sums[prediction_index] - similarity
                if denominator > 0 and similarity > 0:
                    key = (_tracker_identity(frame, ground_truth_track), _tracker_identity(frame, prediction_track))
                    potential_matches[key] = potential_matches.get(key, 0.0) + similarity / denominator
    global_alignment = {}
    for (ground_truth_id, prediction_id), potential in potential_matches.items():
        denominator = ground_truth_occurrences[ground_truth_id] + prediction_occurrences[prediction_id] - potential
        _fail(denominator > 0, "invalid HOTA global alignment denominator")
        global_alignment[(ground_truth_id, prediction_id)] = potential / denominator
    alpha_values = []
    for alpha_index in range(5, 100, 5):
        alpha = alpha_index / 100
        matches_by_frame = [_hota_assignments(frame, side, global_alignment, alpha) for frame in frames]
        association_counts = {}
        matched_total = 0
        for frame, assignments in zip(frames, matches_by_frame):
            matches = assignments
            matched_total += len(matches)
            for ground_truth_index, prediction_index, _ in matches:
                key = (_tracker_identity(frame, frame["annotation"][ground_truth_index]), _tracker_identity(frame, frame[side][prediction_index]))
                association_counts[key] = association_counts.get(key, 0) + 1
        misses = ground_truth_total - matched_total
        false_positives = prediction_total - matched_total
        detection_denominator = matched_total + misses + false_positives
        deta = matched_total / detection_denominator if detection_denominator else 0.0
        association_total = 0.0
        for (ground_truth_id, prediction_id), true_positive in association_counts.items():
            denominator = ground_truth_occurrences[ground_truth_id] + prediction_occurrences[prediction_id] - true_positive
            _fail(denominator > 0, "invalid HOTA association denominator")
            association_total += true_positive * (true_positive / denominator)
        assa = association_total / matched_total if matched_total else 0.0
        alpha_values.append(math.sqrt(deta * assa))
    return 100 * math.fsum(alpha_values) / len(alpha_values)


def _tracker_backend(
    frames: list[dict[str, Any]],
    side: str,
    threshold: float,
) -> dict[str, Any]:
    ground_truth_total = sum(len(frame["annotation"]) for frame in frames)
    prediction_total = sum(len(frame[side]) for frame in frames)
    ground_truth_occurrences = {}
    prediction_occurrences = {}
    identity_overlaps = {}
    matched_total = 0
    id_switches = 0
    previous_matches = {}
    last_matched = {}
    for frame in frames:
        ground_truth = frame["annotation"]
        predictions = frame[side]
        for track in ground_truth:
            identity = _tracker_identity(frame, track)
            ground_truth_occurrences[identity] = ground_truth_occurrences.get(identity, 0) + 1
        for track in predictions:
            identity = _tracker_identity(frame, track)
            prediction_occurrences[identity] = prediction_occurrences.get(identity, 0) + 1
        for ground_truth_track in ground_truth:
            for prediction_track in predictions:
                if _iou(ground_truth_track["box"], prediction_track["box"]) >= threshold:
                    key = (_tracker_identity(frame, ground_truth_track), _tracker_identity(frame, prediction_track))
                    identity_overlaps[key] = identity_overlaps.get(key, 0) + 1
        if not ground_truth or not predictions:
            continue
        matches = _match_frame(ground_truth, predictions, threshold, previous_matches, frame["sequence_id"])
        matched_total += len(matches)
        current_matches = {}
        for ground_truth_index, prediction_index, _ in matches:
            ground_truth_id = _tracker_identity(frame, ground_truth[ground_truth_index])
            prediction_id = _tracker_identity(frame, predictions[prediction_index])
            if ground_truth_id in last_matched and last_matched[ground_truth_id] != prediction_id:
                id_switches += 1
            current_matches[ground_truth_id] = prediction_id
            last_matched[ground_truth_id] = prediction_id
        previous_matches = current_matches
    misses = ground_truth_total - matched_total
    false_positives = prediction_total - matched_total
    identity_sort = lambda identity: (_frame_sort_key(identity[0]), _frame_sort_key(identity[1]))
    ground_truth_ids = sorted(ground_truth_occurrences, key=identity_sort)
    prediction_ids = sorted(prediction_occurrences, key=identity_sort)
    identity_tp = _identity_counts(ground_truth_ids, prediction_ids, identity_overlaps)
    identity_fp = prediction_total - identity_tp
    identity_fn = ground_truth_total - identity_tp
    mota = 100 * (1 - (misses + false_positives + id_switches) / ground_truth_total)
    idf1_denominator = 2 * identity_tp + identity_fp + identity_fn
    idf1 = 100 * 2 * identity_tp / idf1_denominator if idf1_denominator else 0.0
    hota = _hota(frames, side, ground_truth_occurrences, prediction_occurrences)
    return {
        "MOTA": mota,
        "IDF1": idf1,
        "HOTA": hota,
        "counts": {
            "ground_truth": ground_truth_total,
            "predictions": prediction_total,
            "matched": matched_total,
            "misses": misses,
            "false_positives": false_positives,
            "id_switches": id_switches,
            "idtp": identity_tp,
            "idfp": identity_fp,
            "idfn": identity_fn,
        },
    }


def _tracker_metric(
    metric: str,
    scope: str,
    records: list[dict[str, Any]],
    policy: dict[str, Any],
    nan_inf_policy: str,
) -> dict[str, Any]:
    _fail(metric in {"MOTA", "IDF1", "HOTA", "ID-switches-relative-increase"}, f"unsupported tracker metric {metric!r}")
    _fail(scope == "overall", f"unsupported tracker scope {scope!r}")
    threshold = _policy_threshold(policy, ("tracker_iou_threshold",))
    _fail(threshold <= 1, "tracker IoU threshold must not exceed one")
    classifications = _classifications()
    fields = _structured_field_datatypes(policy)
    frames = _tracker_records(records, classifications, nan_inf_policy, fields)
    reference = _tracker_backend(frames, "reference", threshold)
    amd = _tracker_backend(frames, "amd", threshold)
    if metric == "ID-switches-relative-increase":
        cuda_switches = reference["counts"]["id_switches"]
        amd_switches = amd["counts"]["id_switches"]
        _fail(cuda_switches != 0 or amd_switches == 0, "zero-baseline tracker switches with nonzero AMD switches")
        value = (amd_switches - cuda_switches) / max(1, cuda_switches)
        counts = {"cuda_switches": cuda_switches, "amd_switches": amd_switches}
    else:
        value = abs(reference[metric] - amd[metric])
        counts = {"reference": reference["counts"], "amd": amd["counts"]}
    return _result(value, len(frames), {"overall": value}, classifications, counts)


def _array_comparator(
    profile: str,
    metric: str,
    scope: str,
    records: list[dict[str, Any]],
    policy: dict[str, Any],
    nan_inf_policy: str,
) -> dict[str, Any]:
    comparator = _text(policy.get("comparator"), "policy.comparator")
    if profile == "tensor":
        _fail(metric in {"elementwise-error", "calibration-scale", "scale", "zero-point"}, f"unsupported tensor metric {metric!r}")
        _fail(comparator in {"elementwise-error", "paired-element-v1", "integer-code-v1", "absolute-difference-v1", "exact-scalar-v1"}, f"unsupported tensor comparator {comparator!r}")
    else:
        _fail(comparator in {"elementwise-error", "absolute-difference-v1", "exact-sequence-v1", "psnr-v1", "ssim-v1"}, f"unsupported {profile} comparator {comparator!r} for metric {metric!r}")
    classifications = _classifications()
    arrays = _array_records(records, nan_inf_policy, classifications)
    datatype = policy.get("binding_datatype", policy.get("datatype"))
    datatype_name = datatype.upper() if isinstance(datatype, str) else None
    _validate_array_datatypes(arrays, datatype)
    if comparator == "exact-sequence-v1":
        return _exact_sequence_result(arrays, scope, classifications)
    if comparator in {"psnr-v1", "ssim-v1"}:
        peak, _ = _pixel_peak(policy, image=False)
        quality_function = _psnr if comparator == "psnr-v1" else _ssim
        detailed_scope = scope if scope in {"per-plane", "per-sequence"} else "per-sequence"
        return _quality_array_result(arrays, scope, classifications, quality_function, peak, detailed_scope)
    direct = comparator in {"absolute-difference-v1", "exact-scalar-v1"} or metric in {"scale", "zero-point"}
    if datatype_name == "INT8" or comparator == "integer-code-v1":
        direct = True
    if direct:
        error_function = _absolute_errors
    else:
        atol, rtol = _policy_tolerances(policy)
        error_function = lambda pairs, path: _normalized_errors(pairs, atol, rtol, path)
    return _elementwise_array_result(arrays, scope, classifications, error_function)


def compute_metric(profile: str, metric: str, scope: str, collection: dict, policy: dict) -> dict:
    profile = _text(profile, "profile")
    metric = _text(metric, "metric")
    scope = _text(scope, "scope")
    collection = _mapping(collection, "collection")
    policy = _mapping(policy, "policy")
    _fail(profile in {"tensor", "image", "detector", "classifier", "segmentation", "tracker", "codec", "audio", "other"}, f"unsupported numerical profile {profile!r}")
    nan_inf_policy = _nan_inf_policy(policy)
    records = _records(collection)
    if profile == "image":
        return _image_metric(metric, scope, records, policy, nan_inf_policy)
    if profile == "detector":
        return _detector_metric(metric, scope, records, policy, nan_inf_policy)
    if profile == "classifier":
        _fail(metric == "top-1", f"unsupported classifier metric {metric!r}")
        return _classifier_metric(scope, records, policy, nan_inf_policy)
    if profile == "segmentation":
        _fail(metric == "mIoU", f"unsupported segmentation metric {metric!r}")
        return _segmentation_metric(scope, records, policy, nan_inf_policy)
    if profile == "tracker":
        return _tracker_metric(metric, scope, records, policy, nan_inf_policy)
    if profile == "other" and policy.get("comparator") in {
        "instance-ap-v1",
        "instance-pq-v1",
        "reid-rank1-v1",
        "reid-embedding-v1",
        "ocr-cer-v1",
        "ocr-wer-v1",
        "optical-flow-epe-v1",
        "reprojection-error-v1",
        "trajectory-error-v1",
    }:
        from scripts.rocm_specialized import compute_specialized_metric
        return compute_specialized_metric(metric, scope, collection, policy)
    return _array_comparator(profile, metric, scope, records, policy, nan_inf_policy)
