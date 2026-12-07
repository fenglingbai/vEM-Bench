"""WASPSYN23 matching: Hungarian distance assignment, then 80 nm cutoff.

Version 1.0.0. Coordinates and spacing use ZYX; scipy float64.
Reference: Yicong-Li/WASPSYN23 scoring_program/evaluate.py.
"""
import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

def region_centroids(mask):
    a = np.asarray(mask)
    if a.ndim != 3 or a.dtype.kind not in 'biu' or (not np.isin(a, [0, 1]).all()):
        raise ValueError('point-region predictions must be 3D binary integer arrays')
    (labels, count) = ndimage.label(a, structure=np.ones((3, 3, 3), dtype=np.uint8))
    if count == 0:
        return np.empty((0, 3), dtype=np.float64)
    return np.asarray(ndimage.center_of_mass(a, labels, range(1, count + 1)), dtype=np.float64)

def match_points(predicted_zyx, truth_zyx, spacing_nm_zyx, radius_nm=80):
    pred = np.asarray(predicted_zyx, dtype=float).reshape(-1, 3)
    true = np.asarray(truth_zyx, dtype=float).reshape(-1, 3)
    spacing = np.asarray(spacing_nm_zyx, dtype=float)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError('spacing must contain three positive finite values')
    if not np.isfinite(pred).all() or not np.isfinite(true).all():
        raise ValueError('point coordinates must be finite')
    tp = 0
    if len(pred) and len(true):
        distances = cdist(pred * spacing, true * spacing)
        (rows, cols) = linear_sum_assignment(distances)
        tp = int(np.count_nonzero(distances[rows, cols] <= radius_nm))
    (fp, fn) = (len(pred) - tp, len(true) - tp)
    precision = tp / len(pred) if len(pred) else float(not len(true))
    recall = tp / len(true) if len(true) else float(not len(pred))
    return {'point_precision': precision, 'point_recall': recall, 'point_f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0, 'true_positive': tp, 'false_positive': fp, 'false_negative': fn}
