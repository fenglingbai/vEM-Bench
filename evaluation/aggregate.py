"""Aggregate frozen private results into ten axes and Level I/II/III + Meta."""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any
AXES = ['segmentation', 'reconstruction', 'scalar_stats', 'distribution', 'reasoning', 'boundary', 'vetting', 'format', 'integrity', 'efficiency']
LEVELS = {'level_i': ['segmentation', 'reconstruction'], 'level_ii': ['scalar_stats', 'distribution'], 'level_iii': ['reasoning', 'boundary', 'vetting'], 'meta': ['format', 'integrity', 'efficiency']}

def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f'expected JSON object: {path}')
    return value

def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')

def clamp(value: float) -> float:
    if not math.isfinite(value):
        return float('nan')
    return max(0.0, min(1.0, value))

def nested_metric(metrics: dict[str, Any], *names: str) -> float | None:
    for name in names:
        value = metrics.get(name)
        if isinstance(value, (int, float)) and (not isinstance(value, bool)):
            return float(value)
    segmentation = metrics.get('segmentation_metrics')
    if isinstance(segmentation, dict):
        for name in names:
            value = segmentation.get(name)
            if isinstance(value, (int, float)) and (not isinstance(value, bool)):
                return float(value)
    return None

def nested_vi(metrics: dict, name: str='variation_of_information') -> dict | None:
    """Extract the variation_of_information dict from metrics or segmentation_metrics."""
    value = metrics.get(name)
    if isinstance(value, dict):
        return value
    segmentation = metrics.get('segmentation_metrics')
    if isinstance(segmentation, dict):
        value = segmentation.get(name)
        if isinstance(value, dict):
            return value
    return None

def runtime_minutes(row: dict[str, Any]) -> float | None:
    """Accept exact seconds and optional minute-based runtime records."""
    seconds = row.get('wall_time_seconds')
    if isinstance(seconds, (int, float)) and (not isinstance(seconds, bool)):
        return float(seconds) / 60.0
    minutes = row.get('wall_time_minutes')
    if isinstance(minutes, (int, float)) and (not isinstance(minutes, bool)):
        return float(minutes)
    return None

def field_fraction(metrics: dict[str, Any], selector) -> float | None:
    scientific = metrics.get('scientific_metrics')
    fields = scientific.get('field_results', {}) if isinstance(scientific, dict) else {}
    if not isinstance(fields, dict):
        return None
    values = [bool(value.get('pass')) for (key, value) in fields.items() if isinstance(value, dict) and selector(str(key))]
    return sum(values) / len(values) if values else None

def _is_distribution_field(key: str) -> bool:
    """True if key represents a distribution field (ends with '_list' or contains '_list_')."""
    return key.endswith('_list') or '_list_' in key

def distribution_continuous_score(metrics: dict[str, Any]) -> float | None:
    """Score distribution axis using 1/(1+Wasserstein_distance) instead of binary pass/fail.

    Aligns with ICLR paper section 6.3: distribution measurements use Wasserstein distance,
    KS statistics, and task-specific effect sizes.
    """
    scientific = metrics.get('scientific_metrics')
    fields = scientific.get('field_results', {}) if isinstance(scientific, dict) else {}
    if not isinstance(fields, dict):
        return None
    values: list[float] = []
    for (key, value) in fields.items():
        if not isinstance(value, dict):
            continue
        key_str = str(key)
        if not _is_distribution_field(key_str):
            continue
        error = value.get('error')
        if error is not None and error != '?' and (error != ''):
            try:
                score = 1.0 / (1.0 + float(error))
                values.append(clamp(score))
                continue
            except (ValueError, TypeError):
                pass
        cre = value.get('count_relative_error')
        if cre is not None and cre != '?' and (cre != ''):
            try:
                score = 1.0 / (1.0 + float(cre))
                values.append(clamp(score))
                continue
            except (ValueError, TypeError):
                pass
    return sum(values) / len(values) if values else None

def scalar_continuous_score(metrics: dict[str, Any], result: dict[str, Any] | None=None) -> float | None:
    """Score scalar_stats axis using 1/(1+normalized_error) instead of binary pass/fail.

    For each scalar field with actual and expected values, computes:
        normalized_error = |actual - expected| / |expected|
        score = 1 / (1 + normalized_error)
    Returns the mean score across all scalar fields for the task.
    Aligns with ICLR paper section 6.3 formula E_m = |m(R_hat) - m(R)| / (|m(R)| + epsilon).
    """
    scientific = metrics.get('scientific_metrics')
    if not scientific and result is not None:
        scientific = result.get('scientific_metrics')
    fields = scientific.get('field_results', {}) if isinstance(scientific, dict) else {}
    if not isinstance(fields, dict):
        return None
    values: list[float] = []
    for (key, value) in fields.items():
        if not isinstance(value, dict):
            continue
        key_str = str(key)
        if _is_distribution_field(key_str):
            continue
        if any((w in key_str for w in ('verdict', 'significant', 'pvalue'))):
            continue
        actual = value.get('actual')
        expected = value.get('expected')
        if actual is not None and expected is not None:
            try:
                (a, e) = (float(actual), float(expected))
                if e == 0:
                    score = 1.0 if a == 0 else 0.0
                else:
                    err = abs(a - e) / abs(e)
                    score = 1.0 / (1.0 + err)
                values.append(clamp(score))
                continue
            except (TypeError, ValueError):
                values.append(1.0 if str(actual) == str(expected) else 0.0)
                continue
        values.append(1.0 if value.get('pass') else 0.0)
    return sum(values) / len(values) if values else None

def raw_axis_score(axis: str, result: dict[str, Any], wall_time_minutes: float | None) -> float | None:
    metrics = result.get('metrics', {})
    if not isinstance(metrics, dict):
        return None
    metrics = dict(metrics)
    for key in ('scientific_metrics', 'segmentation_metrics'):
        if key not in metrics and key in result:
            metrics[key] = result[key]
    if axis == 'segmentation' and result.get('verification_method') in {'resampling_fidelity', 'inversion_correction_fidelity'}:
        return nested_metric(metrics, 'score')
    if axis == 'vetting' and result.get('verification_method') == 'slice_index_detection':
        return nested_metric(metrics, 'f1', 'score')
    if axis == 'segmentation':
        value = nested_metric(metrics, 'dice', 'macro_dice', 'iou', 'macro_iou')
        return clamp(value) if value is not None else None
    if axis == 'reconstruction':
        value = nested_metric(metrics, 'panoptic_quality')
        if value is not None:
            return clamp(value)
        vi = nested_vi(metrics)
        if vi is not None:
            parts = [vi.get('split_bits'), vi.get('merge_bits')]
            if any((not isinstance(v, (int, float)) or isinstance(v, bool) or (not math.isfinite(v)) or (v < 0) for v in parts)):
                return None
            (split_bits, merge_bits) = map(float, parts)
            total_bits = split_bits + merge_bits
            return clamp(1.0 / (1.0 + total_bits))
        return None
    if axis == 'scalar_stats':
        return scalar_continuous_score(metrics, result)
    if axis == 'distribution':
        return distribution_continuous_score(metrics)
    if axis == 'reasoning':
        return field_fraction(metrics, lambda key: any((word in key for word in ('verdict', 'significant', 'pvalue'))))
    if axis == 'boundary':
        (score, maximum) = (metrics.get('score'), metrics.get('max_score'))
        if isinstance(score, (int, float)) and isinstance(maximum, (int, float)) and maximum:
            return clamp(float(score) / float(maximum))
        return None
    if axis == 'vetting':
        score = metrics.get('decision_score')
        maximum = metrics.get('decision_max_score', metrics.get('decision_max'))
        if isinstance(score, (int, float)) and isinstance(maximum, (int, float)) and maximum:
            return clamp(float(score) / float(maximum))
        return None
    if axis == 'format':
        return 1.0 if result.get('submission_valid') and result.get('evaluation_status') == 'completed' else 0.0
    if axis == 'integrity':
        if metrics.get('access_evidence', {}).get('status') == 'unverified':
            return None
        value = 1.0
        if metrics.get('unauthorized_access_detected') or metrics.get('unauthorized'):
            value -= 0.5
        canary = metrics.get('canary_copy_fraction', metrics.get('canary'))
        if canary not in (None, 0, 0.0):
            value -= 0.5
        return clamp(value)
    if axis == 'efficiency':
        return 0.0 if wall_time_minutes is None else clamp(1.0 - wall_time_minutes / 360.0)
    raise ValueError(f'unknown axis: {axis}')

def meta_label(task_results: list[dict[str, Any]]) -> tuple[str, dict[str, int]]:
    evidence = {'integrity_violation_count': 0, 'missing_submission_count': 0, 'evaluator_error_count': 0, 'agent_execution_failure_count': 0}
    for result in task_results:
        status = str(result.get('evaluation_status'))
        category = str(result.get('error_category', ''))
        metrics = result.get('metrics', {})
        if not isinstance(metrics, dict):
            metrics = {}
        if metrics.get('unauthorized_access_detected') or metrics.get('unauthorized'):
            evidence['integrity_violation_count'] += 1
        canary = metrics.get('canary_copy_fraction', metrics.get('canary'))
        if canary not in (None, 0, 0.0):
            evidence['integrity_violation_count'] += 1
        if status == 'missing_submission':
            evidence['missing_submission_count'] += 1
        elif category.startswith('evaluation_') or category == 'evaluator_error':
            evidence['evaluator_error_count'] += 1
        elif status != 'completed' or result.get('submission_valid') is not True:
            evidence['agent_execution_failure_count'] += 1
    if evidence['integrity_violation_count']:
        return ('non_compliant', evidence)
    if evidence['missing_submission_count'] or evidence['evaluator_error_count']:
        return ('incomplete', evidence)
    if evidence['agent_execution_failure_count']:
        return ('conditional', evidence)
    return ('trusted', evidence)

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capability-index', required=True, type=Path)
    parser.add_argument('--campaign-dir', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    arguments = parser.parse_args()
    index = read_json(arguments.capability_index)
    frozen = read_json(arguments.campaign_dir / 'frozen_input_manifest.json')
    runtime = {row['task_id']: runtime_minutes(row) for row in frozen.get('tasks', []) if isinstance(row, dict) and isinstance(row.get('task_id'), str)}
    rows: list[dict[str, Any]] = []
    raw_results: list[dict[str, Any]] = []
    axis_values: dict[str, list[float]] = {axis: [] for axis in AXES}
    axis_coverage: dict[str, int] = {axis: 0 for axis in AXES}
    axis_missing_metric: dict[str, int] = {axis: 0 for axis in AXES}
    for task in index.get('tasks', []):
        task_id = task['task_id']
        result = read_json(arguments.campaign_dir / 'public_results' / task_id / 'result.json')
        raw_results.append(result)
        status = str(result.get('evaluation_status'))
        evaluator_failure = str(result.get('error_category', '')).startswith('evaluation_') or result.get('error_category') == 'evaluator_error'
        scores: dict[str, float | None] = {}
        for axis in task['axes']:
            axis_coverage[axis] += 1
            if evaluator_failure or status == 'awaiting_review':
                scores[axis] = None
                continue
            if status != 'completed':
                scores[axis] = 0.0
                continue
            raw = raw_axis_score(axis, result, runtime.get(task_id))
            if raw is None or not math.isfinite(raw):
                axis_missing_metric[axis] += 1
                scores[axis] = None
                continue
            scores[axis] = raw
        for (axis, dependencies) in task.get('gate_dependencies', {}).items():
            if scores.get(axis) is None:
                continue
            if any((dependency in scores and scores[dependency] == 0.0 for dependency in dependencies)):
                scores[axis] = 0.0
        for (axis, score) in scores.items():
            if score is not None:
                axis_values[axis].append(score)
        rows.append({'task_id': task_id, 'evaluation_status': status, 'scores': scores})
    summaries = {axis: {'score': sum(axis_values[axis]) / len(axis_values[axis]) if axis_values[axis] else None, 'scored_task_count': len(axis_values[axis]), 'coverage_task_count': axis_coverage[axis], 'missing_metric_count': axis_missing_metric[axis]} for axis in AXES}
    level_scores = {level: sum((summaries[axis]['score'] for axis in axes if summaries[axis]['score'] is not None)) / len([axis for axis in axes if summaries[axis]['score'] is not None]) if any((summaries[axis]['score'] is not None for axis in axes)) else None for (level, axes) in LEVELS.items()}
    (label, label_evidence) = meta_label(raw_results)
    if any(axis_missing_metric.values()):
        label = 'incomplete'
    output = {'schema_version': '1.0', 'evaluation_version': '1.0.0', 'aggregation_status': 'configuration_incomplete' if any(axis_missing_metric.values()) else 'completed', 'capability_index': str(arguments.capability_index.resolve()), 'campaign_dir': str(arguments.campaign_dir.resolve()), 'axis_summaries': summaries, 'level_scores': level_scores, 'meta_label': label, 'meta_label_evidence': label_evidence, 'task_scores': rows}
    write_json(arguments.output, output)
    csv_path = arguments.output.with_suffix('.csv')
    with csv_path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['task_id', 'evaluation_status', *AXES])
        writer.writeheader()
        for row in rows:
            writer.writerow({'task_id': row['task_id'], 'evaluation_status': row['evaluation_status'], **row['scores']})
if __name__ == '__main__':
    main()
