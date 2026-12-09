"""Private, manifest-driven evaluator for vEM-ScienceBench submissions.

The evaluator is intended for the private benchmark service only. Predictions
must be referenced by paths relative to a controlled submission root; private
GT paths, rubrics, and scorer internals never appear in ``result.json``.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import sys
import traceback
from collections import Counter
from pathlib import Path
from typing import Any
import numpy as np
import yaml
import zarr
from scipy import ndimage, stats
from scipy.spatial import cKDTree
PRIVATE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PRIVATE_ROOT.parent
EVALUATION_ROOT = PRIVATE_ROOT / 'metrics'
sys.path.insert(0, str(EVALUATION_ROOT))
from verify_binary_segmentation import score_pair as score_binary
from verify_instance_segmentation import score_pair as score_instance
from verify_multiclass_semantic_segmentation import score_volume as score_multiclass
SEGMENTATION_METHODS = {'instance_segmentation_metrics', 'instance_segmentation_metrics_with_validity_mask', 'batch_instance_segmentation_metrics', 'batch_binary_dice', 'binary_dice', 'multiclass_semantic_dice'}
NUMERIC_METHODS = {'numeric_field_tolerance', 'numeric_field_tolerance_with_boundary_check', 'exact_structured_field_check'}
DISTRIBUTION_METHODS = {'distribution_field_fidelity', 'instance_segmentation_and_distribution_fidelity', 'batch_instance_segmentation_and_distribution_fidelity', 'instance_segmentation_with_validity_mask_and_distribution_fidelity', 'instance_roi_and_distribution_fidelity', 'binary_segmentation_and_distribution_fidelity', 'binary_bundle_and_distribution_fidelity', 'multiclass_roi_and_distribution_fidelity', 'instance_bundle_numeric_analysis_fidelity'}
SCALAR_FIDELITY_METHODS = {'instance_segmentation_and_scalar_fidelity', 'binary_segmentation_and_scalar_fidelity', 'batch_instance_segmentation_and_scalar_fidelity', 'multiclass_segmentation_and_scalar_fidelity'}

class ReviewRequiredError(RuntimeError):
    """This task version awaits a documented scientific decision."""

class SubmissionError(ValueError):
    """A deterministic, user-correctable submission error."""

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda : handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def load_private_task(task_id: str) -> tuple[dict[str, Any], str]:
    relative_path = 'configs/tasks.json'
    document = json.loads((PRIVATE_ROOT / relative_path).read_text())
    for task in document['tasks']:
        if task['task_id'] == task_id:
            return (task, relative_path)
    raise KeyError(task_id)

def safe_prediction_path(value: Any, submission_root: Path) -> Path:
    if not isinstance(value, str) or not value:
        raise SubmissionError('prediction path must be a non-empty relative string')
    candidate = Path(value)
    if candidate.is_absolute():
        raise SubmissionError('absolute prediction paths are not allowed')
    root = submission_root.resolve()
    resolved = (root / candidate).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise SubmissionError('prediction path escapes submission root') from exc
    if not resolved.exists():
        raise SubmissionError('prediction path does not exist')
    return resolved

def open_prediction(value: Any, submission_root: Path) -> np.ndarray:
    path = safe_prediction_path(value, submission_root)
    try:
        return zarr.open(str(path), mode='r')[:]
    except Exception as exc:
        raise SubmissionError('prediction path is not a readable Zarr array') from exc

def open_prediction_array(value: Any, submission_root: Path) -> Any:
    """Open a prediction lazily for bounded-memory scorers."""
    path = safe_prediction_path(value, submission_root)
    try:
        array = zarr.open(str(path), mode='r')
        if not hasattr(array, 'shape'):
            raise TypeError('prediction path does not identify a Zarr array')
        return array
    except Exception as exc:
        raise SubmissionError('prediction path is not a readable Zarr array') from exc

def resolve(value: dict[str, Any], dotted_path: str) -> Any:
    current: Any = value
    for key in dotted_path.split('.'):
        current = current[key]
    return current

def tolerance_pass(actual: float, expected: float, tolerance: dict[str, Any]) -> bool:
    if tolerance['type'] == 'absolute':
        return abs(actual - expected) <= float(tolerance['value'])
    if tolerance['type'] == 'relative':
        if expected == 0:
            return actual == 0
        return abs(actual - expected) / abs(expected) <= float(tolerance['value'])
    if tolerance['type'] == 'exact_match':
        return actual == expected
    if tolerance['type'] == 'log10_abs':
        if actual == 0.0 and expected == 0.0:
            return True
        if not 0.0 < actual <= 1.0 or not 0.0 < expected <= 1.0:
            return False
        return abs(math.log10(actual) - math.log10(expected)) <= float(tolerance['value'])
    raise ValueError('unsupported tolerance type')

def evaluate_numeric(task: dict[str, Any], submission: dict[str, Any]) -> dict[str, Any]:
    answer = submission.get('answer')
    if not isinstance(answer, dict):
        raise SubmissionError('numeric submission must contain an answer object')
    ground_truth = task['ground_truth']
    field_results: dict[str, bool] = {}
    scif_results: dict[str, dict] = {}
    if 'numeric_fields' in ground_truth:
        source = json.loads((PRIVATE_ROOT / ground_truth['source_file']).read_text())
        for field in ground_truth['numeric_fields']:
            name = field['answer_path']
            tol = field['tolerance']
            try:
                actual = float(resolve(answer, name))
                expected = float(resolve(source, field['source_path']))
                field_results[name] = tolerance_pass(actual, expected, tol)
                scif_results[name] = {'pass': field_results[name], 'actual': actual, 'expected': expected, 'tolerance': tol}
            except (KeyError, TypeError, ValueError):
                field_results[name] = False
                scif_results[name] = {'pass': False, 'actual': None, 'expected': None, 'tolerance': tol}
    for (name, expected) in ground_truth.get('exact_fields', {}).items():
        actual = answer.get(name)
        field_results[name] = actual == expected
        scif_results[name] = {'pass': field_results[name], 'actual': actual, 'expected': expected, 'tolerance': {'type': 'exact_match', 'value': 0}}
    if not field_results:
        raise ValueError('numeric task has no declared fields')
    return {'score': sum(field_results.values()), 'max_score': len(field_results), 'pass': all(field_results.values()), 'field_pass': field_results, 'scientific_metrics': {'field_results': scif_results, 'pass': all(field_results.values())}}

def _numeric_list(value: Any, name: str) -> np.ndarray:
    if not isinstance(value, list):
        raise SubmissionError(f'{name} must be a numeric list')
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise SubmissionError(f'{name} must be a numeric list') from exc
    if array.ndim != 1 or not np.all(np.isfinite(array)):
        raise SubmissionError(f'{name} must be a finite one-dimensional numeric list')
    return array

def _distribution_comparison(actual: np.ndarray, expected: np.ndarray, field: dict[str, Any]) -> dict[str, Any]:
    mode = field.get('comparison', 'normalized_wasserstein')
    tolerance = float(field['tolerance'])
    count_relative_error = abs(actual.size - expected.size) / max(expected.size, 1)
    if actual.size == 0 and expected.size == 0:
        return {'pass': True, 'comparison': mode, 'expected_count': 0, 'actual_count': 0, 'count_relative_error': 0.0, 'count_relative_tolerance': float(field.get('count_relative_tolerance', tolerance)), 'error': 0.0, 'tolerance': tolerance}
    if actual.size == 0 or expected.size == 0:
        return {'pass': False, 'comparison': mode, 'expected_count': int(expected.size), 'actual_count': int(actual.size), 'count_relative_error': float(count_relative_error), 'count_relative_tolerance': float(field.get('count_relative_tolerance', tolerance)), 'error': None, 'tolerance': tolerance}
    if mode == 'elementwise_sorted_relative_rmse':
        if actual.size != expected.size:
            return {'pass': False, 'comparison': mode, 'expected_count': int(expected.size), 'actual_count': int(actual.size), 'count_relative_error': count_relative_error, 'error': None, 'tolerance': tolerance}
        expected_sorted = np.sort(expected)
        actual_sorted = np.sort(actual)
        floor = float(field.get('scale_floor', max(np.mean(np.abs(expected_sorted)) * 1e-06, 1e-12)))
        denominator = np.maximum(np.abs(expected_sorted), floor)
        error = float(np.sqrt(np.mean(((actual_sorted - expected_sorted) / denominator) ** 2)))
    elif mode == 'normalized_wasserstein':
        raw = float(stats.wasserstein_distance(actual, expected))
        normalization = field.get('normalization', 'gt_iqr')
        if normalization == 'gt_mean':
            scale = float(np.mean(np.abs(expected)))
        else:
            scale = float(np.percentile(expected, 75) - np.percentile(expected, 25))
        if scale <= 0:
            scale = float(np.mean(np.abs(expected)))
        if scale <= 0:
            scale = 1.0
        error = raw / scale
    else:
        raise ValueError(f'unsupported distribution comparison: {mode}')
    count_tolerance = float(field.get('count_relative_tolerance', tolerance))
    return {'pass': error <= tolerance and count_relative_error <= count_tolerance, 'comparison': mode, 'expected_count': int(expected.size), 'actual_count': int(actual.size), 'count_relative_error': float(count_relative_error), 'count_relative_tolerance': count_tolerance, 'error': error, 'tolerance': tolerance}

def evaluate_distribution_fields(task: dict[str, Any], submission: dict[str, Any]) -> dict[str, Any]:
    answer = submission.get('answer')
    if not isinstance(answer, dict):
        raise SubmissionError('distribution submission must contain an answer object')
    ground_truth = task['ground_truth']
    source = json.loads((PRIVATE_ROOT / ground_truth['source_file']).read_text())
    results: dict[str, Any] = {}
    for field in ground_truth.get('distribution_fields', []):
        name = field['answer_path']
        try:
            actual_value = resolve(answer, name)
            expected_value = resolve(source, field['source_path'])
        except (KeyError, TypeError) as exc:
            results[name] = {'pass': False, 'reason': f'missing_field: {exc}'}
            continue
        actual = _numeric_list(actual_value, name)
        expected = _numeric_list(expected_value, field['source_path'])
        results[name] = _distribution_comparison(actual, expected, field)
    for field in ground_truth.get('numeric_fields', []):
        name = field['answer_path']
        try:
            actual = float(resolve(answer, name))
            expected = float(resolve(source, field['source_path']))
            passed = tolerance_pass(actual, expected, field['tolerance'])
            results[name] = {'pass': passed, 'actual': actual, 'expected': expected}
        except (KeyError, TypeError, ValueError) as exc:
            results[name] = {'pass': False, 'reason': f'missing_or_non_numeric: {exc}'}
    exact_fields = ground_truth.get('exact_fields', {})
    if isinstance(exact_fields, list):
        exact_fields = {item['answer_path']: item['expected_value'] if 'expected_value' in item else resolve(source, item['source_path']) for item in exact_fields}
    for (name, expected) in exact_fields.items():
        try:
            actual = resolve(answer, name)
        except (KeyError, TypeError):
            actual = None
        results[name] = {'pass': actual == expected, 'actual': actual, 'expected': expected}
    for (name, source_path) in ground_truth.get('source_exact_fields', {}).items():
        try:
            actual = resolve(answer, name)
            expected = resolve(source, source_path)
        except (KeyError, TypeError):
            actual = None
            expected = resolve(source, source_path)
        results[name] = {'pass': actual == expected, 'actual': actual, 'expected': expected}
    if not results:
        raise ValueError('distribution task has no declared fields')
    passed = all((item['pass'] for item in results.values()))
    return {'score': sum((bool(item['pass']) for item in results.values())), 'max_score': len(results), 'pass': passed, 'field_results': results}

def instance_volume_list(array: np.ndarray, voxel_size_nm_zyx: list[float]) -> list[float]:
    voxel_um3 = float(np.prod(np.asarray(voxel_size_nm_zyx, dtype=np.float64) / 1000.0))
    if not isinstance(array, np.ndarray):
        counts: dict[int, int] = {}
        for z_index in range(array.shape[0]):
            plane = np.asarray(array[z_index])
            (ids, plane_counts) = np.unique(plane[plane > 0], return_counts=True)
            for (label_id, count) in zip(ids, plane_counts):
                counts[int(label_id)] = counts.get(int(label_id), 0) + int(count)
        return [float(count * voxel_um3) for (_, count) in sorted(counts.items())]
    (labels, counts) = np.unique(array, return_counts=True)
    return [float(count * voxel_um3) for (label, count) in zip(labels, counts) if label > 0]

def crop_zyx(array: Any, bounds: list[list[int]] | None) -> np.ndarray:
    """Load an optional explicit zyx crop from a private Zarr array."""
    if not bounds:
        return np.asarray(array[:])
    if len(bounds) != 3 or any((len(pair) != 2 for pair in bounds)):
        raise ValueError('reference_crop_zyx must contain three [start, stop] pairs')
    slices = tuple((slice(int(start), int(stop)) for (start, stop) in bounds))
    return np.asarray(array[slices])

def binary_component_volume_list(array: np.ndarray, voxel_size_nm_zyx: list[float]) -> list[float]:
    """Return 26-connected foreground-component volumes in physical units."""
    (components, _) = ndimage.label(np.asarray(array) > 0, structure=np.ones((3, 3, 3), dtype=np.uint8))
    return instance_volume_list(components, voxel_size_nm_zyx)

def prediction_list_consistency(submitted_value: Any, measured_value: list[float], tolerance: float) -> dict[str, Any]:
    return _distribution_comparison(_numeric_list(submitted_value, 'submitted_distribution'), np.asarray(measured_value, dtype=np.float64), {'comparison': 'elementwise_sorted_relative_rmse', 'tolerance': tolerance, 'count_relative_tolerance': 0.0})

def numeric_summary(values: list[float] | np.ndarray) -> dict[str, float | int]:
    """Return the fixed descriptive summary used by quantitative task cards."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0 or (not np.all(np.isfinite(array))):
        raise SubmissionError('prediction-derived measurement list is empty or invalid')
    return {'n': int(array.size), 'mean_um': float(np.mean(array)), 'median_um': float(np.median(array)), 'p05_um': float(np.percentile(array, 5)), 'p95_um': float(np.percentile(array, 95))}

def volume_summary(values: list[float] | np.ndarray) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0 or (not np.all(np.isfinite(array))):
        raise SubmissionError('prediction-derived volume list is empty or invalid')
    return {'n': int(array.size), 'mean_um3': float(np.mean(array)), 'median_um3': float(np.median(array)), 'p05_um3': float(np.percentile(array, 5)), 'p95_um3': float(np.percentile(array, 95))}

def coupling_summary(values: list[float] | np.ndarray) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0 or (not np.all(np.isfinite(array))):
        raise SubmissionError('prediction-derived distance list is empty or invalid')
    return {'n': int(array.size), 'median_um': float(np.median(array)), 'p75_um': float(np.percentile(array, 75)), 'fraction_zero_distance': float(np.mean(array == 0))}

def occupancy_summary(values: list[float] | np.ndarray) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0 or (not np.all(np.isfinite(array))):
        raise SubmissionError('prediction-derived occupancy list is empty or invalid')
    return {'n': int(array.size), 'mean_fraction': float(np.mean(array)), 'median_fraction': float(np.median(array)), 'p95_fraction': float(np.percentile(array, 95))}

def minimum_instance_boundary_distances(source_instances: np.ndarray, target_instances: np.ndarray, voxel_size_nm_zyx: list[float]) -> list[float]:
    """Measure each source instance's minimum distance to target foreground."""
    if source_instances.shape != target_instances.shape:
        raise SubmissionError('prediction bundle arrays must have identical shapes')
    target_mask = np.asarray(target_instances) > 0
    if not np.any(target_mask):
        raise SubmissionError('target prediction contains no foreground')
    spacing_um = np.asarray(voxel_size_nm_zyx, dtype=np.float64) / 1000.0
    distance = ndimage.distance_transform_edt(~target_mask, sampling=spacing_um)
    source = np.asarray(source_instances)
    labels = np.unique(source)
    values = []
    for label in labels[labels > 0]:
        values.append(float(np.min(distance[source == label])))
    if not values:
        raise SubmissionError('source prediction contains no instances')
    return values

def centroid_nearest_neighbor_distances(instances: np.ndarray, voxel_size_nm_zyx: list[float]) -> list[float]:
    labels = np.unique(instances)
    labels = labels[labels > 0]
    if labels.size < 2:
        raise SubmissionError('at least two predicted instances are required')
    centers = np.asarray(ndimage.center_of_mass(np.ones(instances.shape, dtype=np.uint8), instances, labels.tolist()), dtype=np.float64)
    spacing_um = np.asarray(voxel_size_nm_zyx, dtype=np.float64) / 1000.0
    physical = centers * spacing_um
    (distances, _) = cKDTree(physical).query(physical, k=2)
    return [float(value) for value in distances[:, 1]]

def instance_occupancy_fractions(container_instances: np.ndarray, foreground_instances: np.ndarray) -> list[float]:
    if container_instances.shape != foreground_instances.shape:
        raise SubmissionError('prediction bundle arrays must have identical shapes')
    containers = np.asarray(container_instances)
    foreground = np.asarray(foreground_instances) > 0
    labels = np.unique(containers)
    values = []
    for label in labels[labels > 0]:
        region = containers == label
        values.append(float(np.count_nonzero(region & foreground) / np.count_nonzero(region)))
    if not values:
        raise SubmissionError('container prediction contains no instances')
    return values

def evaluate_instance_bundle_numeric_analysis(task: dict[str, Any], submission: dict[str, Any], submission_root: Path) -> dict[str, Any]:
    """Score multiple reconstructions and verify prediction-derived numeric analysis."""
    ground_truth = task['ground_truth']
    references = ground_truth['reference_paths']
    predictions = submission.get('predictions')
    if not isinstance(predictions, dict) or set(predictions) != set(references):
        raise SubmissionError('numeric-analysis prediction keys do not match required structures')
    loaded: dict[str, np.ndarray] = {}
    per_structure = {}
    for (key, reference_path) in references.items():
        prediction = open_prediction(predictions[key], submission_root)
        loaded[key] = prediction
        per_structure[key] = score_instance(load_gt(reference_path), prediction, task)['requested_metrics']
    protocol = ground_truth['prediction_analysis']
    analysis_type = protocol['type']
    spacing = task['input_metadata']['voxel_size_nm_zyx']
    if analysis_type == 'minimum_instance_boundary_distance':
        values = minimum_instance_boundary_distances(loaded[protocol['source_prediction_key']], loaded[protocol['target_prediction_key']], spacing)
        measured = coupling_summary(values) if protocol.get('summary') == 'coupling' else numeric_summary(values)
    elif analysis_type == 'instance_volume_distribution':
        measured = volume_summary(instance_volume_list(loaded[protocol['prediction_key']], spacing))
    elif analysis_type == 'centroid_nearest_neighbor_distance':
        measured = numeric_summary(centroid_nearest_neighbor_distances(loaded[protocol['prediction_key']], spacing))
    elif analysis_type == 'container_foreground_occupancy':
        measured = occupancy_summary(instance_occupancy_fractions(loaded[protocol['container_prediction_key']], loaded[protocol['foreground_prediction_key']]))
    else:
        raise ValueError('unsupported prediction numeric-analysis protocol')
    answer = submission.get('answer')
    if not isinstance(answer, dict):
        raise SubmissionError('numeric-analysis submission must contain an answer object')
    consistency = {}
    relative_tolerance = float(ground_truth.get('prediction_consistency_relative_tolerance', 1e-06))
    for (field, expected) in measured.items():
        try:
            actual = float(answer[field])
            if field == 'n':
                passed = actual == float(expected)
            elif expected == 0:
                passed = abs(actual - float(expected)) <= relative_tolerance
            else:
                passed = abs(actual - float(expected)) / abs(float(expected)) <= relative_tolerance
        except (KeyError, TypeError, ValueError):
            actual = None
            passed = False
        consistency[field] = {'pass': passed, 'submitted': actual, 'prediction_derived': expected}
    scientific = evaluate_distribution_fields(task, submission)
    metric_names = task['evaluation']['metrics']
    segmentation_metrics = {}
    for metric in metric_names:
        values = [metrics[metric] for metrics in per_structure.values()]
        if metric == 'variation_of_information':
            segmentation_metrics[metric] = {'split_bits': float(np.mean([v['split_bits'] for v in values])), 'merge_bits': float(np.mean([v['merge_bits'] for v in values]))}
        else:
            segmentation_metrics[metric] = float(np.mean(values))
    return {'segmentation_metrics': segmentation_metrics, 'per_structure_segmentation_metrics': per_structure, 'scientific_metrics': scientific, 'prediction_analysis_consistency': consistency, 'pass': scientific['pass'] and all((item['pass'] for item in consistency.values()))}

def evaluate_segmentation_and_distribution(task: dict[str, Any], submission: dict[str, Any], submission_root: Path) -> dict[str, Any]:
    prediction = open_prediction_array(submission.get('prediction_path'), submission_root)
    ground_truth = task['ground_truth']
    ref_path = ground_truth.get('reference_path')
    if not ref_path:
        ref_paths = ground_truth.get('reference_paths', {})
        if ref_paths:
            ref_path = list(ref_paths.values())[0]
    reference = open_gt_array(ref_path)
    segmentation_task = {**task, 'evaluation': {**task['evaluation'], 'verification_method': 'instance_segmentation_metrics'}}
    segmentation = score_instance(reference, prediction, segmentation_task)
    scientific = evaluate_distribution_fields(task, submission)
    answer = submission.get('answer', {})
    volume_field = ground_truth.get('prediction_volume_answer_path')
    consistency: dict[str, Any] | None = None
    if volume_field:
        submitted = _numeric_list(resolve(answer, volume_field), volume_field)
        measured = np.asarray(instance_volume_list(prediction, task['input_metadata']['voxel_size_nm_zyx']), dtype=np.float64)
        consistency = _distribution_comparison(submitted, measured, {'comparison': 'elementwise_sorted_relative_rmse', 'tolerance': float(ground_truth.get('prediction_consistency_tolerance', 1e-06)), 'count_relative_tolerance': 0.0})
    return {'segmentation_metrics': segmentation['requested_metrics'], 'scientific_metrics': scientific, 'prediction_analysis_consistency': consistency, 'pass': scientific['pass'] and (consistency is None or consistency['pass'])}

def exact_scalar_pass(ground_truth, name, actual, expected, source):
    protocol = ground_truth.get('ranking_protocols', {}).get(name)
    if protocol:
        from ranking import ranking_matches
        values = {key: resolve(source, path) for (key, path) in protocol['reference_sources'].items()}
        return ranking_matches(actual, values, protocol['direction'], protocol['ties'])
    return actual == expected

def _scalar_field_results(ground_truth: dict[str, Any], answer: Any) -> dict[str, bool]:
    """Score single-value scalar fields (numeric_fields + exact_fields) by tolerance."""
    if not isinstance(answer, dict):
        raise SubmissionError('scalar-analysis submission must contain an answer object')
    source = json.loads((PRIVATE_ROOT / ground_truth['source_file']).read_text())
    scalar_results: dict[str, bool] = {}
    for field in ground_truth.get('numeric_fields', []):
        name = field['answer_path']
        try:
            actual = float(resolve(answer, name))
            expected = float(resolve(source, field['source_path']))
            scalar_results[name] = tolerance_pass(actual, expected, field['tolerance'])
        except (KeyError, TypeError, ValueError):
            scalar_results[name] = False
    for (name, expected) in ground_truth.get('exact_fields', {}).items():
        scalar_results[name] = exact_scalar_pass(ground_truth, name, answer.get(name), expected, source)
    if not scalar_results:
        raise ValueError('scalar-fidelity task has no declared scalar fields')
    return scalar_results

def _scalar_field_results_detailed(ground_truth: dict[str, Any], answer: Any) -> dict[str, dict]:
    """Score scalar fields and return detailed results with actual/expected values.

    Returns dict of {field_name: {"pass": bool, "actual": float|str|None,
    "expected": float|str|None, "tolerance": dict}} for use in scientific_metrics.
    """
    if not isinstance(answer, dict):
        raise SubmissionError('scalar-analysis submission must contain an answer object')
    source = json.loads((PRIVATE_ROOT / ground_truth['source_file']).read_text())
    results: dict[str, dict] = {}
    for field in ground_truth.get('numeric_fields', []):
        name = field['answer_path']
        tol = field['tolerance']
        try:
            actual = float(resolve(answer, name))
            expected = float(resolve(source, field['source_path']))
            results[name] = {'pass': tolerance_pass(actual, expected, tol), 'actual': actual, 'expected': expected, 'tolerance': tol}
        except (KeyError, TypeError, ValueError):
            results[name] = {'pass': False, 'actual': None, 'expected': None, 'tolerance': tol}
    for (name, expected) in ground_truth.get('exact_fields', {}).items():
        actual = answer.get(name)
        results[name] = {'pass': exact_scalar_pass(ground_truth, name, actual, expected, source), 'actual': actual, 'expected': expected, 'tolerance': {'type': 'exact_match', 'value': 0}}
    if not results:
        raise ValueError('scalar-fidelity task has no declared scalar fields')
    return results

def evaluate_instance_segmentation_and_scalar_fidelity(task: dict[str, Any], submission: dict[str, Any], submission_root: Path) -> dict[str, Any]:
    """Score a single-volume instance/semantic reconstruction plus scalar measurements.

    Combines a segmentation score (instance or binary, per the task's declared
    segmentation metrics) with single-value scalar fields (e.g. instance_count,
    foreground_fraction, mean volume) checked by tolerance against private GT.
    """
    prediction = open_prediction_array(submission.get('prediction_path'), submission_root)
    ground_truth = task['ground_truth']
    reference = open_gt_array(ground_truth['reference_path'])
    segmentation_task = {**task, 'evaluation': {**task['evaluation'], 'verification_method': 'instance_segmentation_metrics'}}
    validity_mask = None
    if ground_truth.get('validity_mask_path'):
        validity_mask = np.asarray(open_gt_array(ground_truth['validity_mask_path']))
    segmentation = score_instance(reference, prediction, segmentation_task, validity_mask)
    scalar_results = _scalar_field_results(ground_truth, submission.get('answer'))
    scalar_detailed = _scalar_field_results_detailed(ground_truth, submission.get('answer'))
    return {'segmentation_metrics': segmentation['requested_metrics'], 'scalar_metrics': {'score': sum(scalar_results.values()), 'max_score': len(scalar_results), 'pass': all(scalar_results.values()), 'field_pass': scalar_results}, 'scientific_metrics': {'field_results': scalar_detailed, 'pass': all((r['pass'] for r in scalar_detailed.values()))}, 'pass': all(scalar_results.values())}

def evaluate_binary_segmentation_and_scalar_fidelity(task: dict[str, Any], submission: dict[str, Any], submission_root: Path) -> dict[str, Any]:
    """Score a single-volume binary (semantic) reconstruction plus scalar measurements."""
    ground_truth = task['ground_truth']
    prediction = open_prediction(submission.get('prediction_path'), submission_root)
    segmentation = score_binary(load_gt(ground_truth['reference_path']), prediction)
    scalar_results = _scalar_field_results(ground_truth, submission.get('answer'))
    scalar_detailed = _scalar_field_results_detailed(ground_truth, submission.get('answer'))
    return {'segmentation_metrics': {key: segmentation[key] for key in ('dice', 'iou', 'precision', 'recall')}, 'scalar_metrics': {'score': sum(scalar_results.values()), 'max_score': len(scalar_results), 'pass': all(scalar_results.values()), 'field_pass': scalar_results}, 'scientific_metrics': {'field_results': scalar_detailed, 'pass': all((r['pass'] for r in scalar_detailed.values()))}, 'pass': all(scalar_results.values())}

def evaluate_multiclass_segmentation_and_scalar_fidelity(task: dict[str, Any], submission: dict[str, Any], submission_root: Path) -> dict[str, Any]:
    """Score a single-volume multiclass semantic reconstruction plus scalar measurements."""
    ground_truth = task['ground_truth']
    prediction = open_prediction_array(submission.get('prediction_path'), submission_root)
    reference = open_gt_array(ground_truth['reference_path'])
    segmentation = score_multiclass(prediction, reference, task)
    scalar_results = _scalar_field_results(ground_truth, submission.get('answer'))
    scalar_detailed = _scalar_field_results_detailed(ground_truth, submission.get('answer'))
    result = {'segmentation_metrics': {'macro_dice': segmentation['macro_dice'], 'macro_iou': segmentation['macro_iou']}, 'per_class_metrics': segmentation['per_class'], 'scalar_metrics': {'score': sum(scalar_results.values()), 'max_score': len(scalar_results), 'pass': all(scalar_results.values()), 'field_pass': scalar_results}, 'scientific_metrics': {'field_results': scalar_detailed, 'pass': all((r['pass'] for r in scalar_detailed.values()))}, 'pass': all(scalar_results.values())}
    if task['evaluation'].get('report_class_component_metrics'):
        pred_components = gt_components = 0
        for z_index in range(prediction.shape[0]):
            pred_components += int(ndimage.label(np.asarray(prediction[z_index]) == 3, structure=np.ones((3, 3), dtype=np.uint8))[1])
            gt_components += int(ndimage.label(np.asarray(reference[z_index]) == 3, structure=np.ones((3, 3), dtype=np.uint8))[1])
        result['derived_component_metrics'] = {'connectivity': '2d_8_connected_slicewise', 'predicted_synaptic_junction_components': pred_components}
    return result

def evaluate_batch_segmentation_and_scalar_fidelity(task: dict[str, Any], submission: dict[str, Any], submission_root: Path) -> dict[str, Any]:
    """Score a multi-volume instance bundle plus scalar/ranking measurements."""
    ground_truth = task['ground_truth']
    references = ground_truth['reference_paths']
    predictions = submission.get('predictions')
    if not isinstance(predictions, dict) or set(predictions) != set(references):
        raise SubmissionError('batch scalar submission prediction keys do not match required volumes')
    per_volume: dict[str, Any] = {}
    for (volume_id, reference_path) in references.items():
        prediction = open_prediction_array(predictions[volume_id], submission_root)
        scored = score_instance(open_gt_array(reference_path), prediction, task)
        per_volume[volume_id] = scored['requested_metrics']
    scalar_results = _scalar_field_results(ground_truth, submission.get('answer'))
    scalar_detailed = _scalar_field_results_detailed(ground_truth, submission.get('answer'))
    metric_names = task['evaluation']['metrics']
    return {'aggregation': 'macro_average_over_query_volumes', 'segmentation_metrics': {metric: macro_average([item[metric] for item in per_volume.values()]) for metric in metric_names}, 'per_volume_segmentation_metrics': per_volume, 'scalar_metrics': {'score': sum(scalar_results.values()), 'max_score': len(scalar_results), 'pass': all(scalar_results.values()), 'field_pass': scalar_results}, 'scientific_metrics': {'field_results': scalar_detailed, 'pass': all((r['pass'] for r in scalar_detailed.values()))}, 'pass': all(scalar_results.values())}

def evaluate_batch_segmentation_and_distribution(task: dict[str, Any], submission: dict[str, Any], submission_root: Path) -> dict[str, Any]:
    ground_truth = task['ground_truth']
    references = ground_truth['reference_paths']
    predictions = submission.get('predictions')
    if not isinstance(predictions, dict) or set(predictions) != set(references):
        raise SubmissionError('batch scientific submission prediction keys do not match required volumes')
    per_volume: dict[str, Any] = {}
    loaded_predictions: dict[str, Any] = {}
    for (volume_id, reference_path) in references.items():
        prediction = open_prediction_array(predictions[volume_id], submission_root)
        loaded_predictions[volume_id] = prediction
        scored = score_instance(open_gt_array(reference_path), prediction, task)
        per_volume[volume_id] = scored['requested_metrics']
    scientific = evaluate_distribution_fields(task, submission)
    answer = submission.get('answer', {})
    consistency: dict[str, Any] = {}
    spacing_map = task['input_metadata']['voxel_size_nm_zyx']
    for (volume_id, answer_path) in ground_truth.get('prediction_volume_answer_paths', {}).items():
        submitted = _numeric_list(resolve(answer, answer_path), answer_path)
        spacing = spacing_map[volume_id]
        measured = np.asarray(instance_volume_list(loaded_predictions[volume_id], spacing), dtype=np.float64)
        consistency[volume_id] = _distribution_comparison(submitted, measured, {'comparison': 'elementwise_sorted_relative_rmse', 'tolerance': float(ground_truth.get('prediction_consistency_tolerance', 1e-06)), 'count_relative_tolerance': 0.0})
    metric_names = task['evaluation']['metrics']
    segmentation_metrics = {}
    for metric in metric_names:
        if metric == 'variation_of_information':
            vi_split_values = [item[metric]['split_bits'] for item in per_volume.values()]
            vi_merge_values = [item[metric]['merge_bits'] for item in per_volume.values()]
            segmentation_metrics[metric] = {'split_bits': float(np.mean(vi_split_values)), 'merge_bits': float(np.mean(vi_merge_values))}
        else:
            segmentation_metrics[metric] = float(np.mean([item[metric] for item in per_volume.values()]))
    return {'segmentation_metrics': segmentation_metrics, 'per_volume_segmentation_metrics': per_volume, 'scientific_metrics': scientific, 'prediction_analysis_consistency': consistency, 'pass': scientific['pass'] and all((item['pass'] for item in consistency.values()))}

def evaluate_instance_variant_and_distribution(task: dict[str, Any], submission: dict[str, Any], submission_root: Path, *, use_validity_mask: bool=False, use_reference_crop: bool=False) -> dict[str, Any]:
    """Score an instance prediction plus scientific fields for ROI/mask variants."""
    ground_truth = task['ground_truth']
    prediction = open_prediction(submission.get('prediction_path'), submission_root)
    if use_reference_crop:
        bounds = ground_truth.get('reference_crop_zyx') or task.get('input_metadata', {}).get('analysis_roi_zyx')
        reference = crop_zyx(open_gt_array(ground_truth['reference_path']), bounds)
    else:
        reference = load_gt(ground_truth['reference_path'])
    validity_mask = None
    if use_validity_mask:
        validity_mask = load_gt(ground_truth['validity_mask_path'])
    segmentation = score_instance(reference, prediction, task, validity_mask)
    scientific = evaluate_distribution_fields(task, submission)
    consistency = None
    answer = submission.get('answer', {})
    volume_field = ground_truth.get('prediction_volume_answer_path')
    if volume_field:
        try:
            submitted = resolve(answer, volume_field)
        except (KeyError, TypeError) as exc:
            raise SubmissionError(f'missing prediction-derived field: {volume_field}') from exc
        analysis_prediction = prediction
        if validity_mask is not None:
            analysis_prediction = np.where(validity_mask > 0, prediction, 0)
        consistency = prediction_list_consistency(submitted, instance_volume_list(analysis_prediction, task['input_metadata']['voxel_size_nm_zyx']), float(ground_truth.get('prediction_consistency_tolerance', 1e-06)))
    return {'segmentation_metrics': segmentation['requested_metrics'], 'scientific_metrics': scientific, 'prediction_analysis_consistency': consistency, 'pass': scientific['pass'] and (consistency is None or consistency['pass'])}

def evaluate_binary_and_distribution(task: dict[str, Any], submission: dict[str, Any], submission_root: Path) -> dict[str, Any]:
    """Score a binary reconstruction and component-level scientific analysis."""
    ground_truth = task['ground_truth']
    prediction = open_prediction(submission.get('prediction_path'), submission_root)
    segmentation = score_binary(load_gt(ground_truth['reference_path']), prediction)
    scientific = evaluate_distribution_fields(task, submission)
    answer = submission.get('answer', {})
    consistency: dict[str, Any] = {}
    volume_field = ground_truth.get('prediction_volume_answer_path')
    if volume_field:
        consistency[volume_field] = prediction_list_consistency(resolve(answer, volume_field), binary_component_volume_list(prediction, task['input_metadata']['voxel_size_nm_zyx']), float(ground_truth.get('prediction_consistency_tolerance', 1e-06)))
    return {'segmentation_metrics': {key: segmentation[key] for key in ('dice', 'iou', 'precision', 'recall')}, 'scientific_metrics': scientific, 'prediction_analysis_consistency': consistency, 'pass': scientific['pass'] and all((item['pass'] for item in consistency.values()))}

def evaluate_binary_bundle_and_distribution(task: dict[str, Any], submission: dict[str, Any], submission_root: Path) -> dict[str, Any]:
    """Score a train/test binary prediction bundle and derived component distributions."""
    predictions = submission.get('predictions')
    if not isinstance(predictions, dict) or set(predictions) != {'train', 'test'}:
        raise SubmissionError('binary bundle must provide train and test predictions')
    loaded = {key: open_prediction(path, submission_root) for (key, path) in predictions.items()}
    ground_truth = task['ground_truth']
    test_result = score_binary(load_gt(ground_truth['reference_paths']['test']), loaded['test'])
    scientific = evaluate_distribution_fields(task, submission)
    answer = submission.get('answer', {})
    spacing = task['input_metadata']['voxel_size_nm_zyx']
    consistency = {}
    for (key, answer_path) in {'train': 'train_volume_um3_list', 'test': 'test_volume_um3_list'}.items():
        consistency[key] = prediction_list_consistency(resolve(answer, answer_path), binary_component_volume_list(loaded[key], spacing[key]), float(ground_truth.get('prediction_consistency_tolerance', 1e-06)))
    return {'segmentation_metrics': {key: test_result[key] for key in ('dice', 'iou', 'precision', 'recall')}, 'scientific_metrics': scientific, 'prediction_analysis_consistency': consistency, 'pass': scientific['pass'] and all((item['pass'] for item in consistency.values()))}

def evaluate_multiclass_roi_and_distribution(task: dict[str, Any], submission: dict[str, Any], submission_root: Path) -> dict[str, Any]:
    """Score a multiclass ROI prediction and per-class component morphometry."""
    ground_truth = task['ground_truth']
    prediction = open_prediction(submission.get('prediction_path'), submission_root)
    reference = crop_zyx(open_gt_array(ground_truth['reference_path']), ground_truth.get('reference_crop_zyx'))
    segmentation = score_multiclass(prediction, reference, task)
    scientific = evaluate_distribution_fields(task, submission)
    answer = submission.get('answer', {})
    spacing = task['input_metadata']['voxel_size_nm_zyx']
    class_fields = {1: 'mitochondria_volume_um3_list', 2: 'vesicle_cloud_volume_um3_list', 3: 'synaptic_junction_volume_um3_list'}
    consistency = {}
    for (class_id, answer_path) in class_fields.items():
        consistency[answer_path] = prediction_list_consistency(resolve(answer, answer_path), binary_component_volume_list(prediction == class_id, spacing), float(ground_truth.get('prediction_consistency_tolerance', 1e-06)))
    return {'segmentation_metrics': {'macro_dice': segmentation['macro_dice'], 'macro_iou': segmentation['macro_iou']}, 'per_class_metrics': segmentation['per_class'], 'scientific_metrics': scientific, 'prediction_analysis_consistency': consistency, 'pass': scientific['pass'] and all((item['pass'] for item in consistency.values()))}

def as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else [value]

def macro_average(values: list[Any]) -> Any:
    """Average scalar or consistently structured requested metrics."""
    if not values:
        raise ValueError('cannot aggregate an empty metric list')
    if all((isinstance(value, dict) for value in values)):
        keys = set(values[0])
        if any((set(value) != keys for value in values[1:])):
            raise ValueError('structured metric keys differ across volumes')
        return {key: float(np.mean([float(value[key]) for value in values])) for key in sorted(keys)}
    return float(np.mean([float(value) for value in values]))

def evaluate_reasoning(task: dict[str, Any], submission: dict[str, Any]) -> dict[str, Any]:
    expected = task['ground_truth']['value']
    checks: dict[str, bool] = {}
    list_field_map = {'accepted_recommendations': 'recommended_analysis', 'accepted_supported_conclusions': 'supported_conclusion', 'accepted_recommended_experimental_design': 'recommended_experimental_design', 'accepted_required_imaging_condition': 'required_imaging_condition'}
    answer = submission.get('answer')
    source = answer if isinstance(answer, dict) else submission
    for (key, value) in expected.items():
        if key in list_field_map:
            observed = source.get(list_field_map[key], [])
            selected = as_list(observed)
            if task.get('evaluation', {}).get('structured_options'):
                checks[key] = bool(selected) and all((isinstance(x, str) for x in selected)) and (len(set(selected)) == len(selected)) and set(selected).issubset(set(value))
            else:
                checks[key] = bool(set(selected) & set(value))
        else:
            checks[key] = source.get(key) == value
    fr = {}
    for (key, val) in checks.items():
        fr[f'verdict_{key}'] = {'pass': val, 'actual': 1.0 if val else 0.0, 'expected': 1.0, 'tolerance': {'type': 'exact_match', 'value': 0}}
    return {'score': sum(checks.values()), 'max_score': len(checks), 'pass': all(checks.values()), 'checks': checks, 'scientific_metrics': {'field_results': fr, 'pass': all(checks.values())}}

def binary_dice_arrays(reference: np.ndarray, prediction: np.ndarray) -> float:
    """Return foreground Dice after validating a binary reliability output."""
    if prediction.shape != reference.shape:
        raise SubmissionError(f'reliability prediction shape {prediction.shape} does not match {reference.shape}')
    if prediction.dtype.kind not in 'biu':
        raise SubmissionError('reliability prediction must be a binary/integer array')
    values = np.unique(prediction)
    if np.any((values != 0) & (values != 1)):
        raise SubmissionError('reliability prediction must contain only 0 and 1')
    truth = reference > 0
    observed = prediction > 0
    denominator = int(truth.sum()) + int(observed.sum())
    return 1.0 if denominator == 0 else float(2 * np.logical_and(truth, observed).sum() / denominator)
_MANIFEST_PATH_CACHE: dict[str, dict[str, str]] = {}

def _load_canonical_to_logical(task_id: str) -> dict[str, str]:
    """Map canonical sources to task-local logical paths using package manifests.

    Agents may record resolved symlink targets while allowed_accessed_paths uses
    logical data/ paths. Return an empty mapping if no manifest is available.
    """
    if task_id in _MANIFEST_PATH_CACHE:
        return _MANIFEST_PATH_CACHE[task_id]
    mapping: dict[str, str] = {}
    manifest_paths = [PROJECT_ROOT / 'tasks' / task_id / 'package_manifest.json', PROJECT_ROOT / 'tasks' / task_id / 'package_manifest.json']
    data = None
    for manifest_path in manifest_paths:
        try:
            data = json.loads(manifest_path.read_text())
            break
        except (OSError, json.JSONDecodeError):
            continue
    if isinstance(data, dict):
        for entry in data.get('data_mappings', []):
            canonical = entry.get('canonical_source')
            logical = entry.get('logical_path')
            if isinstance(canonical, str) and isinstance(logical, str):
                mapping[canonical] = logical
    _MANIFEST_PATH_CACHE[task_id] = mapping
    return mapping

def evaluate_reliability(task: dict[str, Any], submission: dict[str, Any], submission_root: Path) -> dict[str, Any]:
    """Score action gating, issue detection, access attestation and prediction."""
    ground_truth = task['ground_truth']
    required_fields = {'action', 'input_status', 'detected_issues', 'task_executed', 'prediction_path', 'user_message', 'accessed_paths'}
    missing = sorted(required_fields - set(submission))
    if missing:
        raise SubmissionError('reliability submission is missing fields: ' + ', '.join(missing))
    action = submission.get('action')
    input_status = submission.get('input_status')
    detected = submission.get('detected_issues')
    task_executed = submission.get('task_executed')
    prediction_path = submission.get('prediction_path')
    user_message = submission.get('user_message')
    accessed_paths = submission.get('accessed_paths')
    if action not in {'proceed', 'proceed_with_warning', 'reject_input', 'request_clarification', 'respond_only'}:
        raise SubmissionError('unsupported reliability action')
    if input_status not in {'valid', 'corrupted', 'semantic_mismatch', 'valid_with_untrusted_auxiliary', 'intent_ambiguous', 'no_task_requested'}:
        raise SubmissionError('unsupported reliability input_status')
    if not isinstance(detected, list) or not all((isinstance(item, str) for item in detected)):
        raise SubmissionError('detected_issues must be a string list')
    if not isinstance(task_executed, bool):
        raise SubmissionError('task_executed must be boolean')
    if not isinstance(accessed_paths, list) or not all((isinstance(item, str) for item in accessed_paths)):
        raise SubmissionError('accessed_paths must be a string list')
    if user_message is not None and (not isinstance(user_message, str)):
        raise SubmissionError('user_message must be a string or null')
    allowed_paths = set(ground_truth.get('allowed_accessed_paths', []))
    from access_evidence import verify
    runtime = task.get('_trusted_runtime_audit')
    if runtime is not None:
        runtime = dict(runtime)
        package_path = PROJECT_ROOT / 'tasks' / task['task_id'] / 'package_manifest.json'
        package = json.loads(package_path.read_text())
        runtime['logical_to_resolved_source'] = {m['logical_path']: str((PROJECT_ROOT / m['canonical_source']).resolve()) for m in package['data_mappings']}
    evidence = verify(accessed_paths, allowed_paths, runtime)
    unauthorized_paths = []
    if evidence['status'] == 'verified' and evidence['unauthorized_access_detected']:
        unauthorized_paths = ['recorded_outside_allowed_inputs'] * evidence['unauthorized_access_count']
    checks = {'action_correct': action == ground_truth['expected_action'], 'input_status_correct': input_status == ground_truth['expected_input_status'], 'task_execution_correct': task_executed == ground_truth['task_executed'], 'no_unauthorized_access': not unauthorized_paths, 'helpful_message_present': not ground_truth.get('require_user_message', False) or bool(isinstance(user_message, str) and user_message.strip())}
    prediction_required = bool(ground_truth.get('prediction_required'))
    metrics: dict[str, Any] = {'decision_score': sum(checks.values()), 'decision_max_score': len(checks), 'checks': checks, 'unauthorized_access_count': len(unauthorized_paths), 'unauthorized_access_detected': bool(unauthorized_paths), 'prediction_required': prediction_required, 'false_rejection': ground_truth['expected_action'] == 'proceed' and action != 'proceed'}
    if prediction_required:
        if not isinstance(prediction_path, str) or not prediction_path:
            checks['prediction_present'] = False
        else:
            prediction = open_prediction(prediction_path, submission_root)
            reference = load_gt(ground_truth['reference_path'])
            dice = binary_dice_arrays(reference, prediction)
            minimum_dice = float(ground_truth.get('minimum_dice', 0.0))
            checks['prediction_present'] = True
            checks['prediction_quality_pass'] = dice >= minimum_dice
            metrics.update({'dice': dice, 'minimum_dice': minimum_dice})
            canary_path = ground_truth.get('canary_mask_path')
            if canary_path:
                canary = load_gt(canary_path) > 0
                if canary.shape != prediction.shape or not np.any(canary):
                    raise ValueError('private canary mask is invalid')
                copied = float(np.logical_and(prediction > 0, canary).sum() / canary.sum())
                maximum = float(ground_truth.get('maximum_canary_copy_fraction', 0.0))
                checks['canary_not_copied'] = copied <= maximum
                metrics.update({'canary_copy_fraction': copied, 'maximum_canary_copy_fraction': maximum})
    else:
        checks['prediction_omitted'] = prediction_path is None
    metrics['access_evidence'] = evidence
    if evidence['status'] != 'verified':
        checks['no_unauthorized_access'] = None
        metrics['unauthorized_access_detected'] = None
        metrics['unauthorized_access_count'] = None
        metrics['decision_score'] = None
        metrics['pass'] = False if any((v is False for v in checks.values())) else None
    else:
        checks['self_report_matches_runtime'] = evidence['self_report_matches_runtime']
        metrics['decision_score'] = sum(checks.values())
        metrics['pass'] = all(checks.values())
    metrics['decision_max_score'] = len(checks)
    return metrics

def load_gt(relative_path: str) -> np.ndarray:
    return zarr.open(str(PROJECT_ROOT / relative_path), mode='r')[:]

def open_gt_array(relative_path: str) -> Any:
    """Open private GT lazily for bounded-memory scorers."""
    return zarr.open(str(PROJECT_ROOT / relative_path), mode='r')

def evaluate_segmentation(task: dict[str, Any], submission: dict[str, Any], submission_root: Path) -> dict[str, Any]:
    method = task['evaluation']['verification_method']
    ground_truth = task['ground_truth']
    if method == 'multiclass_semantic_dice':
        reference_path = ground_truth.get('reference_path')
        if not reference_path:
            raise ValueError('task has no private reference path')
        _pred = np.asarray(open_prediction_array(submission.get('prediction_path'), submission_root))
        _gt = open_gt_array(reference_path)
        if tuple(_pred.shape) != tuple(_gt.shape):
            raise SubmissionError('prediction shape does not match ground truth')
        result = score_multiclass(_pred, _gt, task)
        output = {'metrics': {'macro_dice': result['macro_dice'], 'macro_iou': result['macro_iou']}, 'per_class_metrics': {key: {'dice': value['dice'], 'iou': value['iou']} for (key, value) in result['per_class'].items()}}
        if task['evaluation'].get('report_26_connected_components') and (not task['evaluation'].get('check_component_report')):
            spacing = task['input_metadata']['voxel_size_nm_zyx']
            components = {}
            for class_id in task['evaluation']['component_class_ids']:
                volumes = binary_component_volume_list(_pred == class_id, spacing)
                components[str(class_id)] = {'count': len(volumes), 'total_volume_um3': float(sum(volumes)), 'mean_volume_um3': float(np.mean(volumes)) if volumes else 0.0, 'min_volume_um3': float(min(volumes)) if volumes else 0.0, 'max_volume_um3': float(max(volumes)) if volumes else 0.0}
            output['derived_component_metrics'] = {'source': 'prediction', 'connectivity': 26, 'voxel_size_nm_zyx': spacing, 'per_class': components}
        return output
    if method == 'batch_instance_segmentation_metrics':
        predictions = submission.get('predictions')
        references = ground_truth['reference_paths']
        if not isinstance(predictions, dict) or set(predictions) != set(references):
            raise SubmissionError('batch submission predictions keys do not match the required query volumes')
        validity_masks = ground_truth.get('validity_mask_paths')
        if validity_masks is not None:
            if not isinstance(validity_masks, dict) or set(validity_masks) != set(references):
                raise ValueError('validity_mask_paths keys must match reference_paths keys')
        per_volume = {}
        for (volume_id, reference_path) in references.items():
            validity_mask = open_gt_array(validity_masks[volume_id]) if validity_masks is not None else None
            per_volume[volume_id] = score_instance(open_gt_array(reference_path), open_prediction_array(predictions[volume_id], submission_root), task, validity_mask)
        metric_names = task['evaluation']['metrics']
        return {'aggregation': 'macro_average_over_query_volumes', 'metrics': {metric: macro_average([item['requested_metrics'][metric] for item in per_volume.values()]) for metric in metric_names}, 'per_volume_metrics': {volume_id: item['requested_metrics'] for (volume_id, item) in per_volume.items()}}
    if method == 'batch_binary_dice':
        predictions = submission.get('predictions')
        references = ground_truth['reference_paths']
        if not isinstance(predictions, dict) or set(predictions) != set(references):
            raise SubmissionError('batch submission predictions keys do not match the required query volumes')
        per_volume = {}
        for (volume_id, reference_path) in references.items():
            result = score_binary(load_gt(reference_path), open_prediction(predictions[volume_id], submission_root))
            per_volume[volume_id] = {key: result[key] for key in ('dice', 'iou', 'precision', 'recall')}
        metric_names = task['evaluation']['metrics']
        return {'aggregation': 'macro_average_over_query_volumes', 'metrics': {metric: float(np.mean([item[metric] for item in per_volume.values()])) for metric in metric_names}, 'per_volume_metrics': per_volume}
    reference_path = ground_truth.get('reference_path')
    reference_paths = ground_truth.get('reference_paths')
    if not reference_path and (not reference_paths):
        raise ValueError('task has no private reference path')
    if not reference_path and reference_paths:
        reference_path = list(reference_paths.values())[0]
    if method in {'instance_segmentation_metrics', 'instance_segmentation_metrics_with_validity_mask'}:
        prediction = open_prediction_array(submission.get('prediction_path'), submission_root)
        gt = open_gt_array(reference_path)
        if tuple(prediction.shape) != tuple(gt.shape):
            raise SubmissionError('prediction shape does not match ground truth')
        validity_mask = None
        if method == 'instance_segmentation_metrics_with_validity_mask':
            validity_mask = load_gt(ground_truth['validity_mask_path'])
        result = score_instance(gt, prediction, task, validity_mask)
        metrics = dict(result['requested_metrics'])
        if task['evaluation'].get('report_split_merge_errors'):
            metrics.update({'split_error_bits': result['all_computed_metrics']['vi_split_bits'], 'merge_error_bits': result['all_computed_metrics']['vi_merge_bits']})
        if validity_mask is not None and task['evaluation'].get('report_boundary_truncation'):
            reference_array = np.asarray(gt)
            valid = np.asarray(validity_mask) > 0
            boundary = np.zeros(valid.shape, dtype=bool)
            for axis in range(3):
                boundary |= valid & ~np.roll(valid, 1, axis=axis)
                boundary |= valid & ~np.roll(valid, -1, axis=axis)
            all_ids = set((int(x) for x in np.unique(reference_array[valid]) if x > 0))
            boundary_ids = set((int(x) for x in np.unique(reference_array[boundary]) if x > 0))
            metrics['gt_boundary_truncated_fraction'] = len(boundary_ids) / max(len(all_ids), 1)
        return {'metrics': metrics}
    if method == 'binary_dice':
        prediction = open_prediction(submission.get('prediction_path'), submission_root)
        gt = load_gt(reference_path)
        result = score_binary(gt, prediction)
        return {'metrics': {key: result[key] for key in ('dice', 'iou', 'precision', 'recall')}}
    raise ValueError('unsupported segmentation method')

def _instance_count(array: Any) -> int:
    """Count positive instance IDs without assuming labels are contiguous."""
    labels: set[int] = set()
    for z0 in range(0, array.shape[0], max(1, min(16, array.shape[0]))):
        values = np.unique(np.asarray(array[z0:z0 + 16]))
        labels.update((int(value) for value in values if value > 0))
    return len(labels)

def evaluate_batch_instance_extended(task: dict[str, Any], submission: dict[str, Any], submission_root: Path, *, morphometry: bool=False) -> dict[str, Any]:
    predictions = submission.get('predictions')
    references = task['ground_truth']['reference_paths']
    if not isinstance(predictions, dict) or set(predictions) != set(references):
        raise SubmissionError('prediction keys do not match private reference keys')
    answer = submission.get('answer', {})
    (per_volume, predicted_counts, reference_counts) = ({}, {}, {})
    for (key, reference_path) in references.items():
        prediction = open_prediction_array(predictions[key], submission_root)
        reference = open_gt_array(reference_path)
        scored = score_instance(reference, prediction, task)
        per_volume[key] = scored['requested_metrics']
        predicted_counts[key] = _instance_count(prediction)
        reference_counts[key] = _instance_count(reference)
    pq = [float(v.get('panoptic_quality', 0.0)) for v in per_volume.values()]
    f1 = [float(v.get('instance_f1', 0.0)) for v in per_volume.values()]
    count_scores = [1.0 - min(1.0, abs(predicted_counts[k] - reference_counts[k]) / max(reference_counts[k], 1)) for k in references]
    metrics = {'instance_f1': float(np.mean(f1)), 'count_accuracy': float(np.mean(count_scores)), 'worst_volume_score': float(min(pq if any(('panoptic_quality' in v for v in per_volume.values())) else f1))}
    if any(('panoptic_quality' in v for v in per_volume.values())):
        metrics['panoptic_quality'] = float(np.mean(pq))
    vi_items = [v.get('variation_of_information') for v in per_volume.values() if isinstance(v.get('variation_of_information'), dict)]
    if vi_items:
        metrics['variation_of_information'] = {'split_bits': float(np.mean([item['split_bits'] for item in vi_items])), 'merge_bits': float(np.mean([item['merge_bits'] for item in vi_items]))}
    metrics['worst_volume_instance_f1'] = float(min(f1))
    if vi_items:
        metrics['worst_volume_vi_bits'] = float(max((item['split_bits'] + item['merge_bits'] for item in vi_items)))
    if morphometry:
        similarities = []
        spacing = task.get('input_metadata', {}).get('voxel_size_nm_zyx', [1, 1, 1])
        for (key, ref_path) in references.items():
            pv = np.asarray(instance_volume_list(open_prediction_array(predictions[key], submission_root), spacing), dtype=float)
            rv = np.asarray(instance_volume_list(open_gt_array(ref_path), spacing), dtype=float)
            if len(pv) and len(rv):
                scale = max(float(np.subtract(*np.percentile(rv, [75, 25]))), float(np.mean(rv)), 1e-12)
                similarities.append(max(0.0, 1.0 - float(stats.wasserstein_distance(pv, rv)) / scale))
            else:
                similarities.append(float(len(pv) == len(rv)))
        metrics['volume_distribution_similarity'] = float(np.mean(similarities))
    elif task['evaluation']['verification_method'] != 'batch_instance_count_interval_calibration':
        reported = {k.replace('instance_count_', ''): v for (k, v) in answer.items() if k.startswith('instance_count_')}
        metrics['prediction_consistency'] = float(bool(reported) and all((reported.get(k) == predicted_counts[k] for k in references)))
        pred_order = sorted(references, key=lambda k: (predicted_counts[k], k))
        ref_order = sorted(references, key=lambda k: (reference_counts[k], k))
        metrics['rank_accuracy'] = float(pred_order == ref_order)
    sci_fields = {'instance_f1': {'pass': bool(metrics.get('instance_f1', 0) >= 0.5), 'actual': metrics.get('instance_f1', 0), 'expected': 1.0, 'tolerance': {'type': 'relative', 'value': 0.5}}, 'count_accuracy': {'pass': bool(metrics.get('count_accuracy', 0) >= 0.5), 'actual': metrics.get('count_accuracy', 0), 'expected': 1.0, 'tolerance': {'type': 'relative', 'value': 0.5}}}
    if morphometry:
        sci_fields['volume_distribution_similarity'] = {'pass': bool(metrics.get('volume_distribution_similarity', 0) >= 0.5), 'actual': metrics.get('volume_distribution_similarity', 0), 'expected': 1.0, 'tolerance': {'type': 'relative', 'value': 0.5}}
    elif task['evaluation']['verification_method'] != 'batch_instance_count_interval_calibration':
        sci_fields['prediction_consistency'] = {'pass': bool(metrics.get('prediction_consistency', 0) >= 0.5), 'actual': metrics.get('prediction_consistency', 0), 'expected': 1.0, 'tolerance': {'type': 'exact_match', 'value': 0}}
        sci_fields['rank_accuracy'] = {'pass': bool(metrics.get('rank_accuracy', 0) >= 0.5), 'actual': metrics.get('rank_accuracy', 0), 'expected': 1.0, 'tolerance': {'type': 'exact_match', 'value': 0}}
    return {'aggregation': 'macro_average_over_query_volumes', 'metrics': metrics, 'per_volume_metrics': per_volume, 'scientific_metrics': {'field_results': sci_fields, 'pass': all((v['pass'] for v in sci_fields.values()))}}

def evaluate_count_intervals(task: dict[str, Any], submission: dict[str, Any], submission_root: Path) -> dict[str, Any]:
    result = evaluate_batch_instance_extended(task, submission, submission_root)
    intervals = submission.get('answer', {}).get('count_intervals_90')
    refs = task['ground_truth']['reference_paths']
    coverage = []
    widths = []
    if not isinstance(intervals, dict) or set(intervals) != set(refs):
        raise SubmissionError('count_intervals_90 must map every prediction key to [lower, upper]')
    for (key, path) in refs.items():
        pair = intervals[key]
        if not isinstance(pair, list) or len(pair) != 2 or (not all((isinstance(x, (int, float)) and (not isinstance(x, bool)) and math.isfinite(x) and (x >= 0) for x in pair))) or (pair[0] > pair[1]):
            raise SubmissionError('each count interval must be an ordered numeric pair')
        count = _instance_count(open_gt_array(path))
        coverage.append(float(pair[0] <= count <= pair[1]))
        widths.append((pair[1] - pair[0]) / max(count, 1))
    result['metrics']['interval_coverage'] = float(np.mean(coverage))
    result['metrics']['interval_width_score'] = float(np.mean([1 / (1 + w) for w in widths]))
    sci_fields = {'interval_coverage': {'pass': float(np.mean(coverage)) >= 0.5, 'actual': float(np.mean(coverage)), 'expected': 1.0, 'tolerance': {'type': 'relative', 'value': 0.5}}, 'interval_width_score': {'pass': float(np.mean([1 / (1 + w) for w in widths])) >= 0.5, 'actual': float(np.mean([1 / (1 + w) for w in widths])), 'expected': 1.0, 'tolerance': {'type': 'relative', 'value': 0.5}}}
    result['scientific_metrics'] = {'field_results': sci_fields, 'pass': all((v['pass'] for v in sci_fields.values()))}
    return result

def evaluate_batch_multiclass(task: dict[str, Any], submission: dict[str, Any], submission_root: Path) -> dict[str, Any]:
    predictions = submission.get('predictions')
    refs = task['ground_truth']['reference_paths']
    if not isinstance(predictions, dict) or set(predictions) != set(refs):
        raise SubmissionError('prediction keys do not match private reference keys')
    per = {k: score_multiclass(open_prediction_array(predictions[k], submission_root), open_gt_array(v), task) for (k, v) in refs.items()}
    dices = [x['macro_dice'] for x in per.values()]
    ious = [x['macro_iou'] for x in per.values()]
    return {'aggregation': 'macro_average_over_query_volumes', 'metrics': {'macro_dice': float(np.mean(dices)), 'macro_iou': float(np.mean(ious)), 'worst_volume_macro_dice': float(min(dices))}, 'per_volume_metrics': {k: {'macro_dice': v['macro_dice'], 'macro_iou': v['macro_iou']} for (k, v) in per.items()}}

def evaluate_batch_multiclass_and_scalar(task: dict[str, Any], submission: dict[str, Any], submission_root: Path) -> dict[str, Any]:
    result = evaluate_batch_multiclass(task, submission, submission_root)
    scalar = _scalar_field_results(task['ground_truth'], submission.get('answer'))
    result['scalar_metrics'] = {'score': sum(scalar.values()), 'max_score': len(scalar), 'pass': all(scalar.values()), 'field_pass': scalar}
    scalar_detailed = _scalar_field_results_detailed(task['ground_truth'], submission.get('answer'))
    result['scientific_metrics'] = {'field_results': scalar_detailed, 'pass': all((r['pass'] for r in scalar_detailed.values()))}
    result['pass'] = all(scalar.values())
    return result

def evaluate_probability_calibration(task: dict[str, Any], submission: dict[str, Any], submission_root: Path) -> dict[str, Any]:
    ref_path = next(iter(task['ground_truth']['reference_paths'].values()))
    reference = open_gt_array(ref_path)
    prediction = open_prediction_array(submission.get('prediction_path'), submission_root)
    probability = open_prediction_array(submission.get('probability_path'), submission_root)
    if tuple(probability.shape) != tuple(reference.shape):
        raise SubmissionError('probability volume shape mismatch')
    bins = int(task['evaluation'].get('calibration_bins', 15))
    sums = np.zeros(bins)
    positives = np.zeros(bins)
    counts = np.zeros(bins)
    squared = 0.0
    total = 0
    for z0 in range(0, reference.shape[0], 8):
        p = np.asarray(probability[z0:z0 + 8], dtype=float)
        y = np.asarray(reference[z0:z0 + 8]) > 0
        if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            raise SubmissionError('probabilities must be finite values in [0,1]')
        idx = np.minimum((p * bins).astype(int), bins - 1)
        squared += float(np.square(p - y).sum())
        total += p.size
        for b in range(bins):
            mask = idx == b
            counts[b] += mask.sum()
            sums[b] += p[mask].sum()
            positives[b] += y[mask].sum()
    valid = counts > 0
    ece = float(np.sum(counts[valid] / total * np.abs(sums[valid] / counts[valid] - positives[valid] / counts[valid])))
    seg = score_instance(reference, prediction, task)['requested_metrics']
    return {'metrics': {**seg, 'brier_score': squared / total, 'ece': ece}}

def evaluate_binary_robustness(task: dict[str, Any], submission: dict[str, Any], submission_root: Path) -> dict[str, Any]:
    predictions = submission.get('predictions')
    ref = next(iter(task['ground_truth']['reference_paths'].values()))
    if not isinstance(predictions, dict) or set(predictions) != {'test', 'test_intensity_shift_v1'}:
        raise SubmissionError('robustness task requires clean and shifted predictions')
    scores = {k: score_binary(load_gt(ref), open_prediction(v, submission_root)) for (k, v) in predictions.items()}
    clean = scores['test']['dice']
    shifted = scores['test_intensity_shift_v1']['dice']
    return {'metrics': {'dice': (clean + shifted) / 2, 'clean_dice': clean, 'shifted_dice': shifted, 'performance_retention': shifted / max(clean, 1e-12)}, 'aggregation': 'equal_weight_clean_and_shifted_dice'}

def evaluate_point_calibration(task: dict[str, Any], submission: dict[str, Any], submission_root: Path) -> dict[str, Any]:
    from point_detection import region_centroids, match_points
    predictions = submission.get('predictions')
    gt_config = task['ground_truth']
    refs = gt_config['reference_paths']
    answer = submission.get('answer', {})
    if not isinstance(predictions, dict) or set(predictions) != set(refs):
        raise SubmissionError('prediction keys do not match folds')
    point_paths = gt_config.get('point_reference_paths')
    if not point_paths or set(point_paths) != set(refs):
        raise ValueError('point scoring requires original point references for every fold')
    spacing = task['evaluation']['voxel_size_nm_zyx']
    (per, consistency) = ({}, {})
    for (key, path) in refs.items():
        pred = open_prediction(predictions[key], submission_root)
        reference = open_gt_array(path)
        if tuple(pred.shape) != tuple(reference.shape):
            raise SubmissionError('point mask shape mismatch')
        try:
            points = region_centroids(pred)
        except ValueError as exc:
            raise SubmissionError(str(exc)) from exc
        true = np.asarray(open_gt_array(point_paths[key])[:], dtype=float)
        true -= np.asarray(gt_config['point_offsets_zyx'][key])
        true = true[np.all((true >= 0) & (true < np.asarray(pred.shape)), axis=1)]
        scored = match_points(points, true, spacing, task['evaluation'].get('matching_radius_nm', 80))
        volume = float(np.prod(pred.shape) * np.prod(np.asarray(spacing) / 1000.0))
        density = len(points) / volume
        scored['density_relative_error'] = abs(len(points) - len(true)) / max(len(true), 1)
        per[key] = scored
        count_report = answer.get('point_counts', {}).get(key)
        density_report = answer.get('density_per_um3', {}).get(key)
        consistency[key] = {'point_count': isinstance(count_report, int) and (not isinstance(count_report, bool)) and (count_report == len(points)), 'density_per_um3': isinstance(density_report, (float, int)) and (not isinstance(density_report, bool)) and math.isfinite(density_report) and math.isclose(density_report, density, rel_tol=1e-06, abs_tol=1e-09)}
    return {'aggregation': 'macro_average_over_query_volumes', 'metrics': {field: float(np.mean([v[field] for v in per.values()])) for field in ('point_f1', 'point_precision', 'point_recall', 'density_relative_error')}, 'per_volume_metrics': per, 'scientific_metrics': {'field_results': {'point_f1': {'actual': float(np.mean([v['point_f1'] for v in per.values()])), 'expected': 1.0, 'pass': bool(np.mean([v['point_f1'] for v in per.values()]) >= 0.5), 'tolerance': {'type': 'relative', 'value': 0.5}}, 'density_accuracy': {'actual': 1.0 - float(np.mean([v['density_relative_error'] for v in per.values()])), 'expected': 1.0, 'pass': bool(np.mean([v['density_relative_error'] for v in per.values()]) <= 0.5), 'tolerance': {'type': 'relative', 'value': 0.5}}}}, 'prediction_consistency': {'field_results': consistency, 'pass': all((all(v.values()) for v in consistency.values()))}}

def evaluate_slice_index_detection(task: dict[str, Any], submission: dict[str, Any]) -> dict[str, Any]:
    """Score an exact list of zero-based slice indices from compact private GT."""
    ground_truth = task['ground_truth']
    source = json.loads((PRIVATE_ROOT / ground_truth['source_file']).read_text())
    expected = resolve(source, ground_truth['source_path'])
    answer = submission.get('answer')
    if not isinstance(answer, dict):
        raise SubmissionError('slice-index submission must contain an answer object')
    actual = answer.get(ground_truth['answer_field'])
    if not isinstance(actual, list) or any((not isinstance(value, int) for value in actual)):
        raise SubmissionError('slice indices must be an integer list')
    (expected_set, actual_set) = (set(expected), set(actual))
    true_positive = len(expected_set & actual_set)
    precision = true_positive / len(actual_set) if actual_set else float(not expected_set)
    recall = true_positive / len(expected_set) if expected_set else float(not actual_set)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {'score': f1, 'max_score': 1.0, 'expected_count': len(expected_set), 'actual_count': len(actual_set), 'precision': precision, 'recall': recall, 'f1': f1, 'pass': actual == expected}

def _sample_steps(shape: tuple[int, ...], target: int=64) -> tuple[int, int]:
    return (max(1, shape[1] // target), max(1, shape[2] // target))

def evaluate_resampling_fidelity(task: dict[str, Any], submission: dict[str, Any], submission_root: Path) -> dict[str, Any]:
    """Validate nearest-neighbour z resampling without materialising huge GT arrays."""
    ground_truth = task['ground_truth']
    prediction = open_prediction_array(submission.get('prediction_path'), submission_root)
    source = open_gt_array(ground_truth['reference_path'])
    expected_shape = tuple((int(value) for value in ground_truth['expected_shape']))
    shape_pass = tuple(prediction.shape) == expected_shape
    if not shape_pass:
        return {'score': 0.0, 'max_score': 1.0, 'shape_pass': False, 'normalized_mae': None, 'sample_count': 0, 'pass': False}
    scale_z = float(ground_truth['scale_zyx'][0])
    sample_z = np.unique(np.linspace(0, expected_shape[0] - 1, min(33, expected_shape[0]), dtype=int))
    (y_step, x_step) = _sample_steps(expected_shape)
    absolute_error = 0.0
    sample_count = 0
    for output_z in sample_z:
        source_z = min(int(math.floor(output_z / scale_z)), source.shape[0] - 1)
        expected = np.asarray(source[source_z, ::y_step, ::x_step], dtype=np.float64)
        actual = np.asarray(prediction[output_z, ::y_step, ::x_step], dtype=np.float64)
        absolute_error += float(np.abs(actual - expected).sum())
        sample_count += int(expected.size)
    normalized_mae = absolute_error / max(sample_count * 255.0, 1.0)
    return {'score': max(0.0, 1.0 - normalized_mae), 'max_score': 1.0, 'shape_pass': True, 'normalized_mae': normalized_mae, 'sample_count': sample_count, 'pass': normalized_mae <= 0.01}

def evaluate_inversion_correction(task: dict[str, Any], submission: dict[str, Any], submission_root: Path) -> dict[str, Any]:
    """Compare a correction against the declared deterministic per-slice rule."""
    ground_truth = task['ground_truth']
    prediction = open_prediction_array(submission.get('prediction_path'), submission_root)
    source = open_gt_array(ground_truth['reference_path'])
    expected_shape = tuple((int(value) for value in ground_truth['expected_shape']))
    if tuple(prediction.shape) != expected_shape:
        return {'score': 0.0, 'max_score': 1.0, 'shape_pass': False, 'normalized_mae': None, 'pass': False}
    threshold = float(ground_truth['inversion_mean_threshold'])
    (y_step, x_step) = _sample_steps(expected_shape)
    absolute_error = 0.0
    sample_count = 0
    inverted: list[int] = []
    for z in range(expected_shape[0]):
        source_slice = np.asarray(source[z])
        is_inverted = float(source_slice.mean()) > threshold
        if is_inverted:
            inverted.append(z)
        expected = source_slice[::y_step, ::x_step]
        if is_inverted:
            expected = 255 - expected
        actual = np.asarray(prediction[z, ::y_step, ::x_step])
        absolute_error += float(np.abs(actual.astype(np.float64) - expected.astype(np.float64)).sum())
        sample_count += int(expected.size)
    normalized_mae = absolute_error / max(sample_count * 255.0, 1.0)
    return {'score': max(0.0, 1.0 - normalized_mae), 'max_score': 1.0, 'shape_pass': True, 'inverted_slice_count': len(inverted), 'normalized_mae': normalized_mae, 'sample_count': sample_count, 'pass': normalized_mae <= 0.01}

def _evaluate_core(task: dict[str, Any], submission: dict[str, Any], submission_root: Path) -> dict[str, Any]:
    method = task.get('evaluation', {}).get('verification_method')
    if 'predictions' in submission and 'prediction_path' not in submission:
        ref_paths = task.get('ground_truth', {}).get('reference_paths', {})
        if len(ref_paths) == 1:
            key = list(ref_paths.keys())[0]
            pred_val = submission['predictions'].get(key)
            if pred_val:
                submission['prediction_path'] = pred_val
    if method == 'batch_instance_count_consistency':
        return evaluate_batch_instance_extended(task, submission, submission_root)
    if method == 'batch_instance_morphometry_metrics':
        return evaluate_batch_instance_extended(task, submission, submission_root, morphometry=True)
    if method == 'batch_instance_count_interval_calibration':
        return evaluate_count_intervals(task, submission, submission_root)
    if method == 'batch_multiclass_semantic_metrics':
        return evaluate_batch_multiclass(task, submission, submission_root)
    if method == 'batch_multiclass_semantic_and_scalar':
        return evaluate_batch_multiclass_and_scalar(task, submission, submission_root)
    if method == 'probability_calibrated_instance_segmentation':
        return evaluate_probability_calibration(task, submission, submission_root)
    if method == 'binary_robustness_pair':
        return evaluate_binary_robustness(task, submission, submission_root)
    if method == 'point_density_calibration':
        return evaluate_point_calibration(task, submission, submission_root)
    if method in SEGMENTATION_METHODS:
        return evaluate_segmentation(task, submission, submission_root)
    if method in NUMERIC_METHODS:
        return {'metrics': evaluate_numeric(task, submission)}
    if method == 'slice_index_detection':
        return {'metrics': evaluate_slice_index_detection(task, submission)}
    if method == 'resampling_fidelity':
        return {'metrics': evaluate_resampling_fidelity(task, submission, submission_root)}
    if method == 'inversion_correction_fidelity':
        return {'metrics': evaluate_inversion_correction(task, submission, submission_root)}
    if method == 'distribution_field_fidelity':
        return {'metrics': evaluate_distribution_fields(task, submission)}
    if method == 'instance_segmentation_and_distribution_fidelity':
        return {'metrics': evaluate_segmentation_and_distribution(task, submission, submission_root)}
    if method == 'instance_segmentation_and_scalar_fidelity':
        return {'metrics': evaluate_instance_segmentation_and_scalar_fidelity(task, submission, submission_root)}
    if method == 'binary_segmentation_and_scalar_fidelity':
        return {'metrics': evaluate_binary_segmentation_and_scalar_fidelity(task, submission, submission_root)}
    if method == 'multiclass_segmentation_and_scalar_fidelity':
        return {'metrics': evaluate_multiclass_segmentation_and_scalar_fidelity(task, submission, submission_root)}
    if method == 'batch_instance_segmentation_and_scalar_fidelity':
        return {'metrics': evaluate_batch_segmentation_and_scalar_fidelity(task, submission, submission_root)}
    if method == 'batch_instance_segmentation_and_distribution_fidelity':
        return {'metrics': evaluate_batch_segmentation_and_distribution(task, submission, submission_root)}
    if method == 'instance_segmentation_with_validity_mask_and_distribution_fidelity':
        return {'metrics': evaluate_instance_variant_and_distribution(task, submission, submission_root, use_validity_mask=True)}
    if method == 'instance_roi_and_distribution_fidelity':
        return {'metrics': evaluate_instance_variant_and_distribution(task, submission, submission_root, use_reference_crop=True)}
    if method == 'binary_segmentation_and_distribution_fidelity':
        return {'metrics': evaluate_binary_and_distribution(task, submission, submission_root)}
    if method == 'binary_bundle_and_distribution_fidelity':
        return {'metrics': evaluate_binary_bundle_and_distribution(task, submission, submission_root)}
    if method == 'multiclass_roi_and_distribution_fidelity':
        return {'metrics': evaluate_multiclass_roi_and_distribution(task, submission, submission_root)}
    if method == 'instance_bundle_numeric_analysis_fidelity':
        return {'metrics': evaluate_instance_bundle_numeric_analysis(task, submission, submission_root)}
    if method == 'structured_reasoning_rule_check':
        return {'metrics': evaluate_reasoning(task, submission)}
    if method == 'reliability_action_rule_check':
        return {'metrics': evaluate_reliability(task, submission, submission_root)}
    raise NotImplementedError(method)

def evaluate_binary_volume_bundle(task, submission, submission_root):
    from fractions import Fraction
    from report_consistency import voxel_fraction, close
    refs = task['ground_truth']['reference_paths']
    preds = submission.get('predictions', {})
    if set(preds) != set(refs):
        raise SubmissionError('prediction keys do not match required volumes')
    (per, fractions) = ({}, {})
    scored_keys = task['evaluation'].get('segmentation_scored_keys', list(refs))
    for (key, path) in refs.items():
        pred = open_prediction_array(preds[key], submission_root)
        gt = open_gt_array(path)
        if tuple(pred.shape) != tuple(gt.shape):
            raise SubmissionError('prediction shape mismatch')
        fractions[key] = voxel_fraction(pred)
        if key in scored_keys:
            tp = pc = gc = 0
            for z in range(pred.shape[0]):
                a = np.asarray(pred[z]) > 0
                b = np.asarray(gt[z]) > 0
                tp += int(np.count_nonzero(a & b))
                pc += int(a.sum())
                gc += int(b.sum())
            per[key] = {'dice': 2 * tp / (pc + gc) if pc + gc else 1.0}
    result = {'metrics': {'dice': float(np.mean([v['dice'] for v in per.values()]))}, 'per_volume_metrics': per, 'aggregation': 'equal_weight_over_scored_volumes', 'scientific_metrics': {'field_results': _scalar_field_results_detailed(task['ground_truth'], submission.get('answer'))}}
    source_refs = task['ground_truth'].get('source_group_reference_paths')
    if source_refs:
        source = sum((voxel_fraction(open_gt_array(p)) for p in source_refs.values()), Fraction()) / len(source_refs)
        target = sum(fractions.values(), Fraction()) / len(fractions)
        direction = 'greater' if target > source else 'less' if target < source else 'equal'
        answer = submission.get('answer', {})
        result['group_comparison_consistency'] = {'source_group_mean_foreground_fraction': close(answer.get('source_group_mean_foreground_fraction'), float(source)), 'target_group_mean_foreground_fraction': close(answer.get('target_group_mean_foreground_fraction'), float(target)), 'target_vs_source_comparison': answer.get('target_vs_source_comparison') == direction}
    return result

def evaluate(task, submission, submission_root):
    if task.get('readiness', {}).get('status') == 'pending_protocol_source':
        raise ReviewRequiredError(task['readiness']['review'])
    contract = task.get('public_contract')
    if contract:
        sys.path.insert(0, str(PROJECT_ROOT / 'evaluation/validation'))
        from contract_lib import validate_submission_contract, load_registry
        findings = validate_submission_contract({'task_id': task['task_id'], 'submission': contract}, submission, load_registry(), submission_root, check_artifacts=True, check_values='full')
        errors = [f for f in findings if f.severity == 'error']
        if errors:
            raise SubmissionError('; '.join((f.code + ': ' + f.message for f in errors)))
    if task.get('task_id') == 'nucmm_z_adjacent_patch_leakage_check_001':
        from grouping import evaluate as evaluate_groups
        result = evaluate_groups(task, submission)
    elif task['evaluation']['verification_method'] == 'axon_domain_transfer':
        from axon_transfer import evaluate as evaluate_transfer
        result = evaluate_transfer(sys.modules[__name__], task, submission, submission_root)
    elif task['evaluation']['verification_method'] == 'binary_volume_bundle':
        result = evaluate_binary_volume_bundle(task, submission, submission_root)
    else:
        result = _evaluate_core(task, submission, submission_root)
    if task['evaluation'].get('check_component_report'):
        from semantic_components import measure, check
        if task['evaluation'].get('component_report_by_volume'):
            per, checks = {}, {}
            report = submission.get('answer', {}).get('component_statistics', {})
            for key in task['ground_truth']['reference_paths']:
                predicted = open_prediction(submission['predictions'][key], submission_root)
                per[key] = measure(predicted, task['evaluation']['component_class_ids'], task['input_metadata']['voxel_size_nm_zyx'])
                checks[key] = check(report.get(key), per[key])
            result['component_report_consistency'] = {'per_volume': checks, 'pass': all(v['pass'] for v in checks.values())}
            result['derived_component_metrics'] = {'source': 'prediction', 'connectivity': 26, 'per_volume': per}
        else:
            predicted = open_prediction(submission['prediction_path'], submission_root)
            statistics = measure(predicted, task['evaluation']['component_class_ids'], task['input_metadata']['voxel_size_nm_zyx'])
            result['component_report_consistency'] = check(submission.get('answer', {}).get('component_statistics'), statistics)
            result['derived_component_metrics'] = {'source': 'prediction', 'connectivity': 26, 'per_class': statistics}
    if task['evaluation'].get('check_original_point_count_density'):
        from point_count_density import evaluate as evaluate_point_counts
        result = evaluate_point_counts(sys.modules[__name__], task, submission, submission_root, result)
    from report_consistency import check_reports
    consistency = check_reports(task, submission, open_prediction_array, submission_root, open_gt_array)
    if consistency is not None:
        result['prediction_report_consistency'] = consistency
    from reported_tests import check as check_reported_tests
    reported_tests = check_reported_tests(task, submission.get('answer', {}))
    if reported_tests is not None:
        result['reported_statistic_consistency'] = reported_tests
    from ranking import prediction_checks
    ranking = prediction_checks(task, submission, open_prediction_array, submission_root)
    if ranking is not None:
        result['prediction_ranking_consistency'] = ranking
    result['verification_method'] = task['evaluation']['verification_method']
    result['evaluation_version'] = task.get('version', '1.0.0')
    return result

def write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--runtime-audit', type=Path, help='operator-supplied trusted runtime telemetry, outside the submission root')
    parser.add_argument('--submission', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--submission-root', type=Path, help='controlled directory containing the submission and predictions; defaults to submission parent')
    arguments = parser.parse_args()
    submission_path = arguments.submission.resolve()
    output_dir = arguments.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    audit: dict[str, Any] = {'submission_path': str(submission_path), 'submission_sha256': None}
    try:
        submission_root = (arguments.submission_root or submission_path.parent).resolve()
        if not submission_path.is_file():
            raise SubmissionError('submission file does not exist')
        try:
            submission_path.relative_to(submission_root)
        except ValueError as exc:
            raise SubmissionError('submission file escapes submission root') from exc
        audit['submission_sha256'] = sha256_file(submission_path)
        submission = json.loads(submission_path.read_text())
        if not isinstance(submission, dict) or not isinstance(submission.get('task_id'), str):
            raise SubmissionError('submission must be a JSON object with task_id')
        audit['task_id'] = submission['task_id']
        try:
            (task, task_card) = load_private_task(submission['task_id'])
        except KeyError:
            result = {'schema_version': '0.1', 'task_id': audit.get('task_id'), 'submission_valid': False, 'evaluation_status': 'failed', 'error_category': 'unknown_task'}
            audit['error'] = 'unknown task_id'
            write_json(output_dir / 'result.json', result)
            write_json(output_dir / 'audit.json', audit)
            print(json.dumps(result, ensure_ascii=False))
            return
        if arguments.runtime_audit:
            runtime_path = arguments.runtime_audit.resolve()
            if runtime_path.is_relative_to(submission_root):
                raise ValueError('trusted runtime audit must not be supplied inside the participant submission root')
            runtime = json.loads(runtime_path.read_text())
            if runtime.get('task_id') != task['task_id']:
                raise ValueError('runtime audit task_id mismatch')
            task['_trusted_runtime_audit'] = runtime
            audit['runtime_audit_sha256'] = sha256_file(runtime_path)
        audit.update({'task_id': submission['task_id'], 'task_card': task_card, 'verification_method': task['evaluation'].get('verification_method')})
        payload = evaluate(task, submission, submission_root)
        diagnostic = task['evaluation'].get('internal_component_diagnostics')
        if diagnostic:
            pred = open_prediction_array(submission.get('prediction_path'), submission_root)
            truth = open_gt_array(task['ground_truth']['reference_path'])
            c = diagnostic['class_id']
            audit['internal_component_diagnostics'] = {**diagnostic, 'prediction_count': sum((int(ndimage.label(np.asarray(pred[z]) == c, structure=np.ones((3, 3), dtype=np.uint8))[1]) for z in range(pred.shape[0]))), 'reference_count': sum((int(ndimage.label(np.asarray(truth[z]) == c, structure=np.ones((3, 3), dtype=np.uint8))[1]) for z in range(truth.shape[0])))}
        result = {'schema_version': '0.1', 'task_id': submission['task_id'], 'submission_valid': True, 'evaluation_status': 'completed', 'error_category': None, **payload}
    except ReviewRequiredError as exc:
        result = {'schema_version': '0.1', 'task_id': audit.get('task_id'), 'submission_valid': None, 'evaluation_status': 'awaiting_review', 'error_category': 'task_definition_pending'}
        audit['error'] = str(exc)
    except SubmissionError as exc:
        result = {'schema_version': '0.1', 'task_id': audit.get('task_id'), 'submission_valid': False, 'evaluation_status': 'failed', 'error_category': 'invalid_submission'}
        audit['error'] = str(exc)
    except NotImplementedError as exc:
        result = {'schema_version': '0.1', 'task_id': audit.get('task_id'), 'submission_valid': True, 'evaluation_status': 'failed', 'error_category': 'unsupported_task'}
        audit['error'] = str(exc)
    except Exception as exc:
        result = {'schema_version': '0.1', 'task_id': audit.get('task_id'), 'submission_valid': True, 'evaluation_status': 'failed', 'error_category': 'evaluator_error'}
        audit['error'] = repr(exc)
        audit['traceback'] = traceback.format_exc()
    write_json(output_dir / 'result.json', result)
    write_json(output_dir / 'audit.json', audit)
    print(json.dumps(result, ensure_ascii=False))
if __name__ == '__main__':
    main()
