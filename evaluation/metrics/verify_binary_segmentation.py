"""Score any private task declared with the ``binary_dice`` method.

The task card, not a hard-coded dataset name, selects the private ground-truth
volume. Predictions must be spatially aligned binary Zarr arrays.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import yaml
import zarr

def score_pair(ground_truth: np.ndarray, prediction: np.ndarray) -> dict:
    """Score one spatially aligned binary prediction without writing output."""
    if prediction.shape != ground_truth.shape:
        raise ValueError(f'shape mismatch: {prediction.shape} != {ground_truth.shape}')
    if not np.issubdtype(prediction.dtype, np.integer) or not np.isin(prediction, [0, 1]).all():
        raise ValueError('prediction must be a binary integer volume: 0=background, 1=foreground')
    prediction = prediction.astype(bool)
    ground_truth = ground_truth.astype(bool)
    true_positive = int(np.count_nonzero(prediction & ground_truth))
    false_positive = int(np.count_nonzero(prediction & ~ground_truth))
    false_negative = int(np.count_nonzero(~prediction & ground_truth))
    dice_denominator = 2 * true_positive + false_positive + false_negative
    iou_denominator = true_positive + false_positive + false_negative
    return {'dice': 1.0 if dice_denominator == 0 else 2 * true_positive / dice_denominator, 'iou': 1.0 if iou_denominator == 0 else true_positive / iou_denominator, 'precision': 1.0 if true_positive + false_positive == 0 else true_positive / (true_positive + false_positive), 'recall': 1.0 if true_positive + false_negative == 0 else true_positive / (true_positive + false_negative), 'confusion_matrix': {'tp': true_positive, 'fp': false_positive, 'fn': false_negative}}
