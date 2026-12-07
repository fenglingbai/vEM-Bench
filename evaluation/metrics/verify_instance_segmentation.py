"""Score any private task declared with instance-segmentation metrics."""
from __future__ import annotations
import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np
import yaml
import zarr
UINT64_SENTINEL_MIN = np.uint64(np.iinfo(np.uint64).max - 15)

def _is_lazy(array: np.ndarray) -> bool:
    return hasattr(array, 'dtype') and hasattr(array, 'shape') and (not isinstance(array, np.ndarray))

def _exclude_uint64_sentinels(values: np.ndarray) -> np.ndarray:
    """Drop Hemibrain's high uint64 sentinel labels without float upcasting."""
    if values.dtype == np.uint64:
        return np.where(values >= UINT64_SENTINEL_MIN, np.zeros((), dtype=np.uint64), values)
    return values

def _apply_validity_mask(values: np.ndarray, validity_mask: np.ndarray | None) -> np.ndarray:
    if validity_mask is None:
        return values
    valid = np.asarray(validity_mask).astype(bool)
    return np.where(valid, values, np.zeros((), dtype=values.dtype))

def _label_slice(array: np.ndarray, z_index: int, validity_mask: np.ndarray | None=None) -> np.ndarray:
    values = np.asarray(array[z_index])
    if validity_mask is not None:
        values = _apply_validity_mask(values, np.asarray(validity_mask[z_index]))
    return _exclude_uint64_sentinels(values)

def _validity_mask_is_binary(validity_mask: np.ndarray) -> bool:
    if _is_lazy(validity_mask):
        return all((bool(np.isin(np.asarray(validity_mask[z_index]), [0, 1]).all()) for z_index in range(validity_mask.shape[0])))
    return bool(np.isin(validity_mask, [0, 1]).all())

def instance_sizes(labels: np.ndarray, validity_mask: np.ndarray | None=None) -> dict[int, int]:
    """Count voxels per instance slice-wise to bound memory on lazy arrays."""
    if _is_lazy(labels):
        counts: Counter[int] = Counter()
        for z_index in range(labels.shape[0]):
            plane = _label_slice(labels, z_index, validity_mask)
            (ids, plane_counts) = np.unique(plane[plane > 0], return_counts=True)
            for (label_id, count) in zip(ids, plane_counts):
                counts[int(label_id)] += int(count)
        return dict(counts)
    labels = _exclude_uint64_sentinels(np.asarray(labels))
    labels = _apply_validity_mask(labels, validity_mask)
    (ids, counts) = np.unique(labels[labels > 0], return_counts=True)
    return {int(label_id): int(count) for (label_id, count) in zip(ids, counts)}

def intersections(gt: np.ndarray, prediction: np.ndarray, validity_mask: np.ndarray | None=None) -> Counter[tuple[int, int]]:
    """Count foreground GT/prediction intersections slice-wise to limit memory."""
    counts: Counter[tuple[int, int]] = Counter()
    for z_index in range(gt.shape[0]):
        gt_slice = _label_slice(gt, z_index, validity_mask)
        pred_slice = np.asarray(prediction[z_index])
        if validity_mask is not None:
            pred_slice = _apply_validity_mask(pred_slice, np.asarray(validity_mask[z_index]))
        if gt_slice.dtype == np.uint64 and np.issubdtype(pred_slice.dtype, np.integer):
            pred_slice = pred_slice.astype(np.uint64, copy=False)
        mask = (gt_slice > 0) & (pred_slice > 0)
        if not np.any(mask):
            continue
        pairs = np.stack((gt_slice[mask], pred_slice[mask]), axis=1)
        (unique_pairs, pair_counts) = np.unique(pairs, axis=0, return_counts=True)
        for (pair, count) in zip(unique_pairs, pair_counts):
            counts[int(pair[0]), int(pair[1])] += int(count)
    return counts

def match_instances(gt_sizes: dict[int, int], pred_sizes: dict[int, int], overlap: Counter[tuple[int, int]], threshold: float) -> list[tuple[int, int, float, int, int]]:
    candidates = []
    for ((gt_id, pred_id), intersection) in overlap.items():
        union = gt_sizes[gt_id] + pred_sizes[pred_id] - intersection
        iou = intersection / union
        if iou >= threshold:
            candidates.append((iou, gt_id, pred_id, intersection, union))
    candidates.sort(reverse=True)
    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    matches = []
    for (iou, gt_id, pred_id, intersection, union) in candidates:
        if gt_id not in matched_gt and pred_id not in matched_pred:
            matches.append((gt_id, pred_id, iou, intersection, union))
            matched_gt.add(gt_id)
            matched_pred.add(pred_id)
    return matches

def variation_of_information_bits(gt: np.ndarray, prediction: np.ndarray, validity_mask: np.ndarray | None=None) -> dict[str, float]:
    """Return split and merge VI over the foreground union; background is retained as label 0."""
    pair_counts: Counter[tuple[int, int]] = Counter()
    for z_index in range(gt.shape[0]):
        gt_slice = _label_slice(gt, z_index, validity_mask)
        pred_slice = np.asarray(prediction[z_index])
        if validity_mask is not None:
            pred_slice = _apply_validity_mask(pred_slice, np.asarray(validity_mask[z_index]))
        if gt_slice.dtype == np.uint64 and np.issubdtype(pred_slice.dtype, np.integer):
            pred_slice = pred_slice.astype(np.uint64, copy=False)
        mask = (gt_slice > 0) | (pred_slice > 0)
        if not np.any(mask):
            continue
        pairs = np.stack((gt_slice[mask], pred_slice[mask]), axis=1)
        (unique_pairs, counts) = np.unique(pairs, axis=0, return_counts=True)
        for (pair, count) in zip(unique_pairs, counts):
            pair_counts[int(pair[0]), int(pair[1])] += int(count)
    total = sum(pair_counts.values())
    if total == 0:
        return {'vi_split_bits': 0.0, 'vi_merge_bits': 0.0}
    gt_counts: Counter[int] = Counter()
    pred_counts: Counter[int] = Counter()
    for ((gt_id, pred_id), count) in pair_counts.items():
        gt_counts[gt_id] += count
        pred_counts[pred_id] += count
    split = 0.0
    merge = 0.0
    for ((gt_id, pred_id), count) in pair_counts.items():
        probability = count / total
        split -= probability * np.log2(count / gt_counts[gt_id])
        merge -= probability * np.log2(count / pred_counts[pred_id])
    return {'vi_split_bits': float(split), 'vi_merge_bits': float(merge)}

def score_pair(ground_truth: np.ndarray, prediction: np.ndarray, task: dict, validity_mask: np.ndarray | None=None) -> dict:
    if prediction.shape != ground_truth.shape:
        raise ValueError(f'shape mismatch: {prediction.shape} != {ground_truth.shape}')
    if not np.issubdtype(prediction.dtype, np.integer):
        raise ValueError('instance prediction must use non-negative integer labels')
    if np.issubdtype(prediction.dtype, np.signedinteger):
        if isinstance(prediction, np.ndarray):
            if np.any(prediction < 0):
                raise ValueError('instance prediction must use non-negative integer labels')
        else:
            for z_index in range(prediction.shape[0]):
                if np.any(np.asarray(prediction[z_index]) < 0):
                    raise ValueError('instance prediction must use non-negative integer labels')
    if validity_mask is not None:
        if validity_mask.shape != ground_truth.shape:
            raise ValueError(f'validity-mask shape mismatch: {validity_mask.shape} != {ground_truth.shape}')
        if not _validity_mask_is_binary(validity_mask):
            raise ValueError('validity mask must be binary')
    gt_sizes = instance_sizes(ground_truth, validity_mask)
    pred_sizes = instance_sizes(prediction, validity_mask)
    matches = match_instances(gt_sizes, pred_sizes, intersections(ground_truth, prediction, validity_mask), float(task['evaluation']['matching_iou_threshold']))
    true_positive = len(matches)
    false_positive = len(pred_sizes) - true_positive
    false_negative = len(gt_sizes) - true_positive
    sum_iou = sum((match[2] for match in matches))
    pq_denominator = true_positive + 0.5 * false_positive + 0.5 * false_negative
    matched_gt_voxels = sum((gt_sizes[match[0]] for match in matches))
    volume_weighted_iou = sum((gt_sizes[match[0]] * match[2] for match in matches)) / matched_gt_voxels if matched_gt_voxels else 0.0
    metrics = {'panoptic_quality': sum_iou / pq_denominator if pq_denominator else 1.0, 'instance_f1': 2 * true_positive / (2 * true_positive + false_positive + false_negative) if 2 * true_positive + false_positive + false_negative else 1.0, 'volume_weighted_iou': volume_weighted_iou, **variation_of_information_bits(ground_truth, prediction, validity_mask)}
    requested_metrics = {}
    for metric in task['evaluation']['metrics']:
        if metric == 'variation_of_information':
            requested_metrics[metric] = {'split_bits': metrics['vi_split_bits'], 'merge_bits': metrics['vi_merge_bits']}
        elif metric in metrics:
            requested_metrics[metric] = metrics[metric]
    return {'requested_metrics': requested_metrics, 'matching_iou_threshold': task['evaluation']['matching_iou_threshold'], 'counts': {'gt_instances': len(gt_sizes), 'predicted_instances': len(pred_sizes), 'true_positive': true_positive, 'false_positive': false_positive, 'false_negative': false_negative}, 'all_computed_metrics': metrics}
