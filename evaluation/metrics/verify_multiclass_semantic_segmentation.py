"""Score a private task declared with ``multiclass_semantic_dice``.

The task card selects the private reference volume and scored foreground class
IDs.  The prediction must be a spatially aligned integer Zarr array whose IDs
are declared by that task's private class mapping.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import yaml
import zarr

def score_class(prediction: np.ndarray, ground_truth: np.ndarray, class_id: int) -> dict[str, float]:
    """Return overlap metrics for one semantic class."""
    predicted = prediction == class_id
    expected = ground_truth == class_id
    true_positive = int(np.count_nonzero(predicted & expected))
    false_positive = int(np.count_nonzero(predicted & ~expected))
    false_negative = int(np.count_nonzero(~predicted & expected))
    dice_denominator = 2 * true_positive + false_positive + false_negative
    iou_denominator = true_positive + false_positive + false_negative
    return {'dice': 1.0 if dice_denominator == 0 else 2 * true_positive / dice_denominator, 'iou': 1.0 if iou_denominator == 0 else true_positive / iou_denominator, 'tp': true_positive, 'fp': false_positive, 'fn': false_negative}

def score_volume(prediction: np.ndarray, ground_truth: np.ndarray, task: dict) -> dict:
    """Score one semantic prediction in bounded-memory chunks."""
    evaluation = task['evaluation']
    if prediction.shape != ground_truth.shape:
        raise ValueError(f'shape mismatch: {prediction.shape} != {ground_truth.shape}')
    if not np.issubdtype(prediction.dtype, np.integer):
        raise ValueError('prediction must be an integer semantic-label volume')
    allowed_class_ids = sorted((int(class_id) for class_id in task['ground_truth']['classes']))
    scored_class_ids = [int(class_id) for class_id in evaluation['scored_class_ids']]
    counts = {class_id: {'tp': 0, 'fp': 0, 'fn': 0} for class_id in scored_class_ids}
    source_chunks = getattr(prediction, 'chunks', None) or getattr(ground_truth, 'chunks', None)
    if not source_chunks:
        source_chunks = tuple((min(size, limit) for (size, limit) in zip(prediction.shape, (16, 256, 256))))
    chunk_shape = tuple((min(int(chunk), int(size)) for (chunk, size) in zip(source_chunks, prediction.shape)))
    invalid_values: set[int] = set()
    for z0 in range(0, prediction.shape[0], chunk_shape[0]):
        for y0 in range(0, prediction.shape[1], chunk_shape[1]):
            for x0 in range(0, prediction.shape[2], chunk_shape[2]):
                selection = (slice(z0, min(z0 + chunk_shape[0], prediction.shape[0])), slice(y0, min(y0 + chunk_shape[1], prediction.shape[1])), slice(x0, min(x0 + chunk_shape[2], prediction.shape[2])))
                predicted_chunk = np.asarray(prediction[selection])
                expected_chunk = np.asarray(ground_truth[selection])
                invalid_values.update((int(value) for value in np.setdiff1d(np.unique(predicted_chunk), allowed_class_ids)))
                for class_id in scored_class_ids:
                    predicted = predicted_chunk == class_id
                    expected = expected_chunk == class_id
                    counts[class_id]['tp'] += int(np.count_nonzero(predicted & expected))
                    counts[class_id]['fp'] += int(np.count_nonzero(predicted & ~expected))
                    counts[class_id]['fn'] += int(np.count_nonzero(~predicted & expected))
    if invalid_values:
        raise ValueError(f'prediction contains undeclared class IDs: {sorted(invalid_values)}')
    per_class = {}
    for (class_id, class_counts) in counts.items():
        true_positive = class_counts['tp']
        false_positive = class_counts['fp']
        false_negative = class_counts['fn']
        dice_denominator = 2 * true_positive + false_positive + false_negative
        iou_denominator = true_positive + false_positive + false_negative
        per_class[str(class_id)] = {'dice': 1.0 if dice_denominator == 0 else 2 * true_positive / dice_denominator, 'iou': 1.0 if iou_denominator == 0 else true_positive / iou_denominator, **class_counts}
    return {'macro_dice': float(np.mean([result['dice'] for result in per_class.values()])), 'macro_iou': float(np.mean([result['iou'] for result in per_class.values()])), 'per_class': per_class}
