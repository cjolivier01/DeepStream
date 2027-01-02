# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from typing import Any, Sequence

from scripts.rocm_numerical import (
    _classifications,
    _fail,
    _field,
    _hungarian,
    _identifier,
    _list,
    _mapping,
    _nan_inf_policy,
    _normalized_errors,
    _paired_values,
    _policy_tolerances,
    _records,
    _reid_embedding_scope_key,
    _result,
    _shape,
    _structured_field_datatypes,
    _structured_identifier,
    _text,
    _validate_structured_values,
    validate_tensor_datatype,
)

__all__ = ["compute_specialized_metric"]


def _finite(value: Any, path: str) -> float:
    _fail(isinstance(value, (int, float)) and not isinstance(value, bool), f"{path} must be numeric")
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError(f"{path} must be finite") from error
    _fail(math.isfinite(result), f"{path} must be finite")
    return result


def _typed_identifier(value: Any, path: str) -> str:
    if not isinstance(value, str):
        validate_tensor_datatype([value], "INT64")
    return _identifier(value, path)


def _threshold(policy: dict[str, Any], names: tuple[str, ...], default: float) -> float:
    present = [name for name in names if name in policy]
    values = [_finite(policy[name], f"policy.{name}") for name in present] or [_finite(default, f"policy.{names[0]}")]
    _fail(all(value == values[0] for value in values), f"conflicting policy thresholds {present}")
    _fail(0 <= values[0] <= 1, f"policy.{names[0]} must be between zero and one")
    return values[0]


def _mask_iou(first: list[int], second: list[int]) -> float:
    intersection = sum(left == 1 and right == 1 for left, right in zip(first, second))
    union = sum(left == 1 or right == 1 for left, right in zip(first, second))
    _fail(union > 0, "instance mask union must not be empty")
    return intersection / union


def _instance(value: Any, path: str, expected: int, predicted: bool, fields: dict[str, Any]) -> dict[str, Any]:
    item = _mapping(value, path)
    instance_id = _typed_identifier(_field(item, "instance_id", path), f"{path}.instance_id")
    class_id = _structured_identifier(_field(item, "class_id", path), "class_id", f"{path}.class_id", fields)
    mask = _list(_field(item, "mask", path), f"{path}.mask", nonempty=True)
    _fail(len(mask) == expected, f"instance mask shape mismatch at {path}")
    _validate_structured_values(mask, "mask", f"{path}.mask", fields)
    validate_tensor_datatype(mask, "UINT8")
    _fail(all(value in {0, 1} for value in mask), f"{path}.mask must be a binary instance mask")
    _fail(any(mask), f"{path}.mask must not be empty")
    score = None
    if predicted:
        raw_score = _field(item, "score", path)
        _validate_structured_values([raw_score], "score", f"{path}.score", fields)
        score = _finite(raw_score, f"{path}.score")
    return {"instance_id": instance_id, "class_id": class_id, "mask": mask, "score": score}


def _instance_records(records: list[dict[str, Any]], fields: dict[str, Any]) -> list[dict[str, Any]]:
    frames = []
    for index, record in enumerate(records):
        path = f"collection.records[{index}]"
        expected = math.prod(_shape(record, path))
        frame = {"id": record["id"]}
        for side in ("reference", "amd", "annotation"):
            raw_instances = _list(_field(record, side, path), f"{path}.{side}")
            instances = [_instance(value, f"{path}.{side}[{item_index}]", expected, side != "annotation", fields) for item_index, value in enumerate(raw_instances)]
            identities = [item["instance_id"] for item in instances]
            _fail(len(identities) == len(set(identities)), f"duplicate instance identity at {path}.{side}")
            frame[side] = instances
        frames.append(frame)
    _fail(sum(len(frame["annotation"]) for frame in frames) > 0, "instance collection has no ground-truth instances")
    return frames


def _average_precision(recalls: list[float], precisions: list[float]) -> float:
    return math.fsum(
        max((precision for recall, precision in zip(recalls, precisions) if recall >= threshold), default=0.0)
        for threshold in (index / 100 for index in range(101))
    ) / 101


def _instance_ap(frames: list[dict[str, Any]], side: str, class_names: list[str], iou_threshold: float, confidence_threshold: float) -> dict[str, dict[str, Any]]:
    output = {}
    for class_name in class_names:
        ground_truth = sum(sum(item["class_id"] == class_name for item in frame["annotation"]) for frame in frames)
        predictions = []
        for frame_index, frame in enumerate(frames):
            for instance_index, item in enumerate(frame[side]):
                if item["class_id"] == class_name and item["score"] >= confidence_threshold:
                    predictions.append((item["score"], frame_index, instance_index, item["mask"]))
        predictions.sort(key=lambda item: (-item[0], item[1], item[2]))
        matched = [set() for _ in frames]
        true_positives = []
        for _, frame_index, _, mask in predictions:
            candidates = []
            for annotation_index, annotation in enumerate(frames[frame_index]["annotation"]):
                if annotation["class_id"] != class_name or annotation_index in matched[frame_index]:
                    continue
                overlap = _mask_iou(mask, annotation["mask"])
                if overlap >= iou_threshold:
                    candidates.append((-overlap, annotation_index))
            is_true_positive = bool(candidates)
            if is_true_positive:
                _, annotation_index = min(candidates)
                matched[frame_index].add(annotation_index)
            true_positives.append(is_true_positive)
        cumulative_tp = 0
        cumulative_fp = 0
        recalls = []
        precisions = []
        for is_true_positive in true_positives:
            cumulative_tp += int(is_true_positive)
            cumulative_fp += int(not is_true_positive)
            if ground_truth:
                recalls.append(cumulative_tp / ground_truth)
            precisions.append(cumulative_tp / (cumulative_tp + cumulative_fp))
        total_tp = sum(true_positives)
        output[class_name] = {
            "ap": _average_precision(recalls, precisions) if ground_truth else None,
            "counts": {
                "ground_truth": ground_truth,
                "predictions": len(predictions),
                "true_positives": total_tp,
                "false_positives": len(predictions) - total_tp,
            },
        }
    return output


def _match_instances(ground_truth: list[dict[str, Any]], predictions: list[dict[str, Any]], threshold: float) -> list[tuple[int, int, float]]:
    if not ground_truth or not predictions:
        return []
    ordered_ground_truth = sorted(enumerate(ground_truth), key=lambda item: (item[1]["instance_id"], item[0]))
    ordered_predictions = sorted(enumerate(predictions), key=lambda item: (item[1]["instance_id"], item[0]))
    size = len(ground_truth) + len(predictions)
    cost = [[0.0] * size for _ in range(size)]
    eligible = {}
    for row, (ground_truth_index, annotation) in enumerate(ordered_ground_truth):
        for column, (prediction_index, prediction) in enumerate(ordered_predictions):
            overlap = _mask_iou(annotation["mask"], prediction["mask"])
            if overlap > threshold:
                cost[row][column] = -overlap
                eligible[(row, column)] = (ground_truth_index, prediction_index, overlap)
    assignment = _hungarian(cost)
    matches = [eligible[(row, column)] for row, column in enumerate(assignment) if (row, column) in eligible]
    matches.sort()
    return matches


def _instance_pq(frames: list[dict[str, Any]], side: str, class_names: list[str], threshold: float) -> dict[str, dict[str, Any]]:
    output = {}
    for class_name in class_names:
        true_positives = 0
        prediction_count = 0
        ground_truth_count = 0
        overlap_sum = 0.0
        for frame in frames:
            annotations = [item for item in frame["annotation"] if item["class_id"] == class_name]
            predictions = [item for item in frame[side] if item["class_id"] == class_name]
            matches = _match_instances(annotations, predictions, threshold)
            true_positives += len(matches)
            prediction_count += len(predictions)
            ground_truth_count += len(annotations)
            overlap_sum = math.fsum([overlap_sum, *(overlap for _, _, overlap in matches)])
        false_positives = prediction_count - true_positives
        false_negatives = ground_truth_count - true_positives
        denominator = true_positives + 0.5 * false_positives + 0.5 * false_negatives
        output[class_name] = {
            "pq": overlap_sum / denominator if denominator else None,
            "counts": {
                "ground_truth": ground_truth_count,
                "predictions": prediction_count,
                "true_positives": true_positives,
                "false_positives": false_positives,
                "false_negatives": false_negatives,
            },
        }
    return output


def _instance_metric(kind: str, scope: str, records: list[dict[str, Any]], policy: dict[str, Any]) -> dict[str, Any]:
    frames = _instance_records(records, _structured_field_datatypes(policy))
    class_names = sorted({item["class_id"] for frame in frames for side in ("reference", "amd", "annotation") for item in frame[side]})
    _fail(bool(class_names), "instance collection has no classes")
    confidence_threshold = _threshold(policy, ("instance_confidence_threshold", "confidence_threshold"), 0.0)
    if kind == "AP":
        threshold = _threshold(policy, ("instance_iou_threshold", "iou_threshold"), 0.5)
        reference = _instance_ap(frames, "reference", class_names, threshold, confidence_threshold)
        amd = _instance_ap(frames, "amd", class_names, threshold, confidence_threshold)
        quality_key = "ap"
    else:
        threshold = _threshold(policy, ("pq_iou_threshold",), 0.5)
        reference = _instance_pq(frames, "reference", class_names, threshold)
        amd = _instance_pq(frames, "amd", class_names, threshold)
        quality_key = "pq"
    differences = {}
    defined_classes = []
    for class_name in class_names:
        counts = reference[class_name]["counts"]
        _fail(counts["ground_truth"] == amd[class_name]["counts"]["ground_truth"], "instance ground-truth count mismatch")
        _fail(counts["ground_truth"] > 0, f"undefined zero-ground-truth instance {kind} for class {class_name!r}")
        reference_quality = reference[class_name][quality_key]
        amd_quality = amd[class_name][quality_key]
        _fail(reference_quality is not None and amd_quality is not None, f"undefined instance {kind} for class {class_name}")
        differences[class_name] = 100 * abs(reference_quality - amd_quality)
        defined_classes.append(class_name)
    _fail(bool(defined_classes), f"instance collection has no defined {kind} classes")
    if scope == "overall":
        reference_macro = math.fsum(reference[name][quality_key] for name in defined_classes) / len(defined_classes)
        amd_macro = math.fsum(amd[name][quality_key] for name in defined_classes) / len(defined_classes)
        value = 100 * abs(reference_macro - amd_macro)
        scope_values = {"overall": value, **{f"class:{name}": differences[name] for name in class_names}}
        sample_count = len(frames)
        counts = {}
        for side, values in (("reference", reference), ("amd", amd)):
            count_keys = values[class_names[0]]["counts"]
            counts[side] = {key: sum(values[name]["counts"][key] for name in class_names) for key in count_keys}
    else:
        _fail(scope.startswith("class:") and bool(scope[6:]), f"unsupported instance scope {scope!r}")
        class_name = scope[6:]
        _fail(class_name in class_names, f"unknown instance class scope {scope!r}")
        value = differences[class_name]
        scope_values = {scope: value}
        ground_truth = reference[class_name]["counts"]["ground_truth"]
        sample_count = ground_truth or sum(any(item["class_id"] == class_name for side in ("reference", "amd", "annotation") for item in frame[side]) for frame in frames)
        _fail(sample_count > 0, f"undefined empty instance class scope {scope!r}")
        counts = {"reference": reference[class_name]["counts"], "amd": amd[class_name]["counts"]}
    return _result(value, sample_count, scope_values, _classifications(), counts)


def _identity_field(value: dict[str, Any], path: str, fields: dict[str, Any]) -> str:
    if "identity" in value:
        return _typed_identifier(value["identity"], f"{path}.identity")
    return _structured_identifier(_field(value, "class_id", path), "class_id", f"{path}.class_id", fields)


def _reid_metric(scope: str, records: list[dict[str, Any]], policy: dict[str, Any]) -> dict[str, Any]:
    fields = _structured_field_datatypes(policy)
    ranking = policy.get("reid_ranking", "score")
    _fail(ranking in {"score", "distance"}, "policy.reid_ranking must be score or distance")
    parsed = []
    for index, record in enumerate(records):
        path = f"collection.records[{index}]"
        annotation = _mapping(_field(record, "annotation", path), f"{path}.annotation")
        item = {"id": record["id"], "annotation": _identity_field(annotation, f"{path}.annotation", fields)}
        for side in ("reference", "amd"):
            candidates = _list(_field(record, side, path), f"{path}.{side}", nonempty=True)
            parsed_candidates = []
            gallery_ids = set()
            for candidate_index, raw_candidate in enumerate(candidates):
                candidate_path = f"{path}.{side}[{candidate_index}]"
                candidate = _mapping(raw_candidate, candidate_path)
                gallery_id = _typed_identifier(_field(candidate, "gallery_id", candidate_path), f"{candidate_path}.gallery_id")
                _fail(gallery_id not in gallery_ids, f"duplicate gallery identity at {candidate_path}")
                gallery_ids.add(gallery_id)
                raw_ranking = _field(candidate, ranking, candidate_path)
                _validate_structured_values([raw_ranking], "score", f"{candidate_path}.{ranking}", fields)
                parsed_candidates.append({
                    "gallery_id": gallery_id,
                    "identity": _identity_field(candidate, candidate_path, fields),
                    "ranking": _finite(raw_ranking, f"{candidate_path}.{ranking}"),
                })
            parsed_candidates.sort(key=lambda candidate: ((-candidate["ranking"] if ranking == "score" else candidate["ranking"]), candidate["gallery_id"]))
            item[side] = parsed_candidates[0]["identity"]
        parsed.append(item)
    class_names = sorted({item["annotation"] for item in parsed})

    def accuracy(class_name: str | None) -> tuple[float, float, int, int, int]:
        selected = [item for item in parsed if class_name is None or item["annotation"] == class_name]
        total = len(selected)
        reference_correct = sum(item["reference"] == item["annotation"] for item in selected)
        amd_correct = sum(item["amd"] == item["annotation"] for item in selected)
        return reference_correct / total, amd_correct / total, total, reference_correct, amd_correct

    if scope == "overall":
        reference_accuracy, amd_accuracy, total, reference_correct, amd_correct = accuracy(None)
        scope_values = {"overall": 100 * abs(reference_accuracy - amd_accuracy)}
        for class_name in class_names:
            reference_class, amd_class, _, _, _ = accuracy(class_name)
            scope_values[f"class:{class_name}"] = 100 * abs(reference_class - amd_class)
    else:
        _fail(scope.startswith("class:") and bool(scope[6:]), f"unsupported ReID scope {scope!r}")
        class_name = scope[6:]
        _fail(class_name in class_names, f"unknown ReID class scope {scope!r}")
        reference_accuracy, amd_accuracy, total, reference_correct, amd_correct = accuracy(class_name)
        scope_values = {scope: 100 * abs(reference_accuracy - amd_accuracy)}
    value = 100 * abs(reference_accuracy - amd_accuracy)
    counts = {"total": total, "reference_correct": reference_correct, "amd_correct": amd_correct}
    return _result(value, total, scope_values, _classifications(), counts)


def _reid_embedding_metric(scope: str, records: list[dict[str, Any]], policy: dict[str, Any]) -> dict[str, Any]:
    _fail(scope == "per-element", f"unsupported ReID embedding scope {scope!r}")
    fields = _structured_field_datatypes(policy)
    datatype = policy.get("binding_datatype")
    _fail(isinstance(datatype, str) and bool(datatype), "ReID embedding binding_datatype is required")
    atol, rtol = _policy_tolerances(policy)
    nan_inf_policy = _nan_inf_policy(policy)
    classifications = _classifications()
    scope_values = {}
    sample_count = 0
    for index, record in enumerate(records):
        path = f"collection.records[{index}]"
        shape = _shape(record, path)
        _fail(len(shape) == 2, f"{path}.shape must be [gallery-count, embedding-dimension]")
        embeddings = {}
        for side in ("reference", "amd"):
            candidates = _list(_field(record, side, path), f"{path}.{side}", nonempty=True)
            _fail(shape[0] == len(candidates), f"{path}.shape gallery-count mismatch for {side}")
            by_identity = {}
            for candidate_index, raw_candidate in enumerate(candidates):
                candidate_path = f"{path}.{side}[{candidate_index}]"
                candidate = _mapping(raw_candidate, candidate_path)
                gallery_id = _typed_identifier(_field(candidate, "gallery_id", candidate_path), f"{candidate_path}.gallery_id")
                _fail(gallery_id not in by_identity, f"duplicate gallery identity at {candidate_path}")
                embedding = _list(_field(candidate, "embedding", candidate_path), f"{candidate_path}.embedding", nonempty=True)
                _fail(len(embedding) == shape[1], f"{candidate_path}.embedding dimension mismatch")
                _validate_structured_values(embedding, "embedding", f"{candidate_path}.embedding", fields)
                validate_tensor_datatype(embedding, datatype)
                by_identity[gallery_id] = embedding
            embeddings[side] = by_identity
        _fail(set(embeddings["reference"]) == set(embeddings["amd"]), f"{path} gallery identities differ between backends")
        for gallery_id in sorted(embeddings["reference"]):
            pairs = _paired_values(embeddings["reference"][gallery_id], embeddings["amd"][gallery_id], f"{path} gallery {gallery_id!r}", nan_inf_policy, classifications)
            errors = _normalized_errors(pairs, atol, rtol, f"{path} gallery {gallery_id!r}")
            for axis, error in enumerate(errors):
                key = _reid_embedding_scope_key(record["id"], gallery_id, axis)
                _fail(key not in scope_values, f"duplicate ReID embedding scope key {key!r}")
                scope_values[key] = error
            sample_count += len(errors)
    _fail(len(scope_values) == sample_count, "ReID embedding scope-value count must equal sample_count")
    value = max(scope_values.values())
    return _result(value, sample_count, scope_values, classifications, {"embedding_elements": sample_count})


def _edit_distance(reference: Sequence[Any], candidate: Sequence[Any]) -> int:
    if len(candidate) > len(reference):
        reference, candidate = candidate, reference
    previous = list(range(len(candidate) + 1))
    for reference_index, reference_item in enumerate(reference, 1):
        current = [reference_index]
        for candidate_index, candidate_item in enumerate(candidate, 1):
            substitution = previous[candidate_index - 1] + int(reference_item != candidate_item)
            insertion = current[candidate_index - 1] + 1
            deletion = previous[candidate_index] + 1
            current.append(min(substitution, insertion, deletion))
        previous = current
    return previous[-1]


def _ocr_metric(kind: str, scope: str, records: list[dict[str, Any]], policy: dict[str, Any]) -> dict[str, Any]:
    _fail(scope == "overall", f"unsupported OCR scope {scope!r}")
    case_sensitive = policy.get("ocr_case_sensitive", True)
    _fail(isinstance(case_sensitive, bool), "policy.ocr_case_sensitive must be boolean")
    edits = {"reference": 0, "amd": 0}
    annotation_units = 0
    for index, record in enumerate(records):
        path = f"collection.records[{index}]"
        values = {}
        for side in ("reference", "amd", "annotation"):
            value = _field(record, side, path)
            _fail(isinstance(value, str), f"{path}.{side} must be a string")
            values[side] = value if case_sensitive else value.casefold()
        units = {side: (list(value) if kind == "CER" else value.split()) for side, value in values.items()}
        annotation_units += len(units["annotation"])
        for side in ("reference", "amd"):
            edits[side] += _edit_distance(units["annotation"], units[side])
    if annotation_units == 0:
        _fail(edits["reference"] == 0 and edits["amd"] == 0, f"undefined zero-reference OCR {kind} with nonempty output")
    reference_error = edits["reference"] / annotation_units if annotation_units else 0.0
    amd_error = edits["amd"] / annotation_units if annotation_units else 0.0
    value = 100 * abs(reference_error - amd_error)
    counts = {
        "annotation_units": annotation_units,
        "reference": {"edits": edits["reference"], "error_rate": reference_error},
        "amd": {"edits": edits["amd"], "error_rate": amd_error},
    }
    return _result(value, len(records), {"overall": value}, _classifications(), counts)


def _vector_records(records: list[dict[str, Any]], dimensions: set[int]) -> list[dict[str, Any]]:
    parsed = []
    for index, record in enumerate(records):
        path = f"collection.records[{index}]"
        shape = _shape(record, path)
        dimension = shape[-1]
        _fail(dimension in dimensions, f"{path}.shape last dimension must be one of {sorted(dimensions)}")
        expected = math.prod(shape)
        count = expected // dimension
        item = {"id": record["id"], "dimension": dimension, "count": count}
        for side in ("reference", "amd", "annotation"):
            values = _list(_field(record, side, path), f"{path}.{side}", nonempty=True)
            _fail(len(values) == expected, f"shape/value count mismatch at {path}.{side}")
            item[side] = [_finite(value, f"{path}.{side}[{value_index}]") for value_index, value in enumerate(values)]
        valid = record.get("valid", [True] * count)
        valid = _list(valid, f"{path}.valid")
        _fail(len(valid) == count and all(isinstance(value, bool) for value in valid), f"{path}.valid must contain one boolean per vector")
        _fail(any(valid), f"{path}.valid must select at least one vector")
        item["valid"] = valid
        parsed.append(item)
    return parsed


def _squared_distance(record: dict[str, Any], side: str, index: int, offset: list[float] | None = None) -> float:
    dimension = record["dimension"]
    start = index * dimension
    total = 0.0
    for axis in range(dimension):
        prediction = record[side][start + axis] + (offset[axis] if offset is not None else 0.0)
        difference = prediction - record["annotation"][start + axis]
        total += difference * difference
    return total


def _flow_metric(scope: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    _fail(scope in {"overall", "per-sequence"}, f"unsupported optical-flow scope {scope!r}")
    parsed = _vector_records(records, {2})
    totals = {"reference": 0.0, "amd": 0.0}
    sample_count = 0
    per_record = {}
    for record in parsed:
        indices = [index for index, valid in enumerate(record["valid"]) if valid]
        sample_count += len(indices)
        errors = {side: [math.sqrt(_squared_distance(record, side, index)) for index in indices] for side in ("reference", "amd")}
        reference_mean = math.fsum(errors["reference"]) / len(indices)
        amd_mean = math.fsum(errors["amd"]) / len(indices)
        totals["reference"] = math.fsum([totals["reference"], *errors["reference"]])
        totals["amd"] = math.fsum([totals["amd"], *errors["amd"]])
        per_record[record["id"]] = abs(reference_mean - amd_mean)
    reference_epe = totals["reference"] / sample_count
    amd_epe = totals["amd"] / sample_count
    value = abs(reference_epe - amd_epe)
    return _result(value, sample_count, {"overall": value} if scope == "overall" else per_record, _classifications(), {"valid_vectors": sample_count})


def _geometry_metric(kind: str, scope: str, records: list[dict[str, Any]], policy: dict[str, Any]) -> dict[str, Any]:
    _fail(scope in {"overall", "per-sequence"}, f"unsupported {kind} scope {scope!r}")
    parsed = _vector_records(records, {2} if kind == "reprojection-error" else {2, 3})
    aggregation = policy.get(f"{kind.split('-')[0]}_aggregation", policy.get("point_aggregation", "rmse"))
    _fail(aggregation in {"mean", "rmse"}, f"policy.{kind.split('-')[0]}_aggregation must be mean or rmse")
    alignment = policy.get("trajectory_alignment", "none") if kind == "trajectory-error" else "none"
    _fail(alignment in {"none", "translation"}, "policy.trajectory_alignment must be none or translation")
    distances = {"reference": [], "amd": []}
    sample_count = 0
    per_record = {}
    for record in parsed:
        indices = [index for index, valid in enumerate(record["valid"]) if valid]
        sample_count += len(indices)
        record_distances = {}
        for side in ("reference", "amd"):
            offset = None
            if alignment == "translation":
                dimension = record["dimension"]
                offset = []
                for axis in range(dimension):
                    offset.append(math.fsum(record["annotation"][index * dimension + axis] - record[side][index * dimension + axis] for index in indices) / len(indices))
            record_distances[side] = [math.sqrt(_squared_distance(record, side, index, offset)) for index in indices]
            distances[side].extend(record_distances[side])
        reference_value = _aggregate_points(record_distances["reference"], aggregation)
        amd_value = _aggregate_points(record_distances["amd"], aggregation)
        per_record[record["id"]] = abs(reference_value - amd_value)
    reference_value = _aggregate_points(distances["reference"], aggregation)
    amd_value = _aggregate_points(distances["amd"], aggregation)
    value = abs(reference_value - amd_value)
    counts = {"valid_points": sample_count, "aggregation": aggregation, "alignment": alignment}
    return _result(value, sample_count, {"overall": value} if scope == "overall" else per_record, _classifications(), counts)


def _aggregate_points(distances: list[float], aggregation: str) -> float:
    _fail(bool(distances), "point aggregate requires at least one vector")
    if aggregation == "mean":
        return math.fsum(distances) / len(distances)
    return math.sqrt(math.fsum(distance * distance for distance in distances) / len(distances))


def _expect_metric(metric: str, aliases: set[str], comparator: str) -> None:
    _fail(metric in aliases, f"metric {metric!r} does not match specialized comparator {comparator!r}")


def compute_specialized_metric(metric: str, scope: str, collection: dict, policy: dict) -> dict:
    metric = _text(metric, "metric")
    scope = _text(scope, "scope")
    collection = _mapping(collection, "collection")
    policy = _mapping(policy, "policy")
    comparator = _text(_field(policy, "comparator", "policy"), "policy.comparator")
    _nan_inf_policy(policy)
    records = _records(collection)
    if comparator in {"instance-ap-v1", "instance-pq-v1"}:
        kind = "AP" if comparator == "instance-ap-v1" else "PQ"
        _expect_metric(metric, {"AP", "mAP", "instance-AP", "instance-ap"} if kind == "AP" else {"PQ", "instance-PQ", "instance-pq"}, comparator)
        return _instance_metric(kind, scope, records, policy)
    if comparator == "reid-rank1-v1":
        _expect_metric(metric, {"Rank-1", "rank-1", "reid-rank-1"}, comparator)
        return _reid_metric(scope, records, policy)
    if comparator == "reid-embedding-v1":
        _expect_metric(metric, {"embedding-error", "elementwise-error", "ReID-embedding"}, comparator)
        return _reid_embedding_metric(scope, records, policy)
    if comparator in {"ocr-cer-v1", "ocr-wer-v1"}:
        kind = "CER" if comparator == "ocr-cer-v1" else "WER"
        _expect_metric(metric, {kind, kind.lower(), f"ocr-{kind.lower()}"}, comparator)
        return _ocr_metric(kind, scope, records, policy)
    if comparator == "optical-flow-epe-v1":
        _expect_metric(metric, {"EPE", "epe", "endpoint-error", "optical-flow-epe"}, comparator)
        return _flow_metric(scope, records)
    if comparator in {"reprojection-error-v1", "trajectory-error-v1"}:
        kind = "reprojection-error" if comparator == "reprojection-error-v1" else "trajectory-error"
        aliases = {"reprojection-error", "reprojection"} if kind == "reprojection-error" else {"trajectory-error", "trajectory", "ATE", "ate"}
        _expect_metric(metric, aliases, comparator)
        return _geometry_metric(kind, scope, records, policy)
    raise ValueError(f"unsupported specialized comparator {comparator!r}")
