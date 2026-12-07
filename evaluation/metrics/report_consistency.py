"""Prediction-derived report checks, separated from segmentation/GT fidelity."""
import math
from fractions import Fraction
import numpy as np
from scientific_morphometry import measure_instances, connected_components

def close(actual, expected, integer=False):
    if integer:
        return isinstance(actual, (int, np.integer)) and (not isinstance(actual, (bool, np.bool_))) and (actual == expected)
    if isinstance(expected, (bool, np.bool_)):
        return isinstance(actual, bool) and actual == expected
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return False
        return all((close(a, b, integer=isinstance(b, int) and (not isinstance(b, bool))) for (a, b) in zip(actual, expected)))
    return isinstance(actual, (int, float)) and (not isinstance(actual, bool)) and math.isfinite(actual) and math.isclose(actual, expected, rel_tol=1e-06, abs_tol=1e-09)

def voxel_fraction(array, class_id=None):
    count = 0
    for z in range(array.shape[0]):
        plane = np.asarray(array[z])
        count += int(np.count_nonzero(plane > 0 if class_id is None else plane == class_id))
    return Fraction(count, int(np.prod(array.shape)))

class MaskedArray:

    def __init__(self, source, valid):
        if tuple(source.shape) != tuple(valid.shape):
            raise ValueError('validity mask shape mismatch')
        self.source = source
        self.valid = valid
        self.shape = source.shape

    def __getitem__(self, key):
        return np.where(np.asarray(self.valid[key]) > 0, np.asarray(self.source[key]), 0)

def check_reports(task, submission, open_prediction, root, open_reference=None):
    bindings = task.get('prediction_stat_bindings', [])
    if not bindings:
        return None
    answer = submission.get('answer', {})
    arrays = {}
    measurements = {}
    checks = {}
    for bind in bindings:
        if 'prediction_keys' in bind:
            values = []
            for volume_key in bind['prediction_keys']:
                array = open_prediction(submission['predictions'][volume_key], root)
                metric = bind['metric']
                spacing = bind['voxel_size_nm_zyx']
                if metric == 'density_per_um3':
                    ids = set()
                    for z in range(array.shape[0]):
                        ids.update((int(i) for i in np.unique(array[z]) if i > 0))
                    values.append(len(ids) / (int(np.prod(array.shape)) * float(np.prod(np.asarray(spacing) / 1000))))
                else:
                    if volume_key not in measurements:
                        measurements[volume_key] = measure_instances(array, spacing)
                    m = measurements[volume_key]
                    if metric == 'mean_volume_um3':
                        v = m['distributions']['volume_um3']
                        values.append(float(np.mean(v)) if v else 0.0)
                    else:
                        values.extend(m['distributions'][metric])
            expected = float(np.mean(values)) if bind['aggregation'] == 'equal_volume_mean' else values
            checks[bind['answer_path']] = {'pass': bool(close(answer.get(bind['answer_path']), expected)), 'source': 'prediction'}
            continue
        key = bind.get('prediction_key')
        path = submission.get('predictions', {}).get(key) if key is not None else submission.get('prediction_path')
        if key not in arrays:
            arrays[key] = open_prediction(path, root)
        array = arrays[key]
        metric = bind['metric']
        name = bind['answer_path']
        valid = open_reference(bind['validity_mask_path']) if bind.get('validity_mask_path') and open_reference else None
        if bind.get('validity_mask_path') and open_reference is None:
            raise ValueError('validity reference loader required')
        measurement_source = array
        if valid is not None:
            array = MaskedArray(array, valid)
        cache_key = (key, bind.get('components', False), bind.get('class_id'))
        if bind.get('components') and metric != 'foreground_fraction':
            raw = np.asarray(array[:])
            array = connected_components(raw == bind['class_id'] if 'class_id' in bind else raw > 0)
        if metric == 'foreground_fraction':
            expected = float(voxel_fraction(array, bind.get('class_id')))
        elif metric in ['instance_count', 'density_per_um3']:
            ids = set()
            for z in range(array.shape[0]):
                ids.update((int(i) for i in np.unique(array[z]) if i > 0))
            expected = len(ids) if metric == 'instance_count' else len(ids) / (int(np.prod(array.shape)) * float(np.prod(np.asarray(bind['voxel_size_nm_zyx']) / 1000)))
        else:
            if cache_key not in measurements:
                spacing = bind['voxel_size_nm_zyx']
                skeleton = any((b.get('prediction_key') == key and b['metric'].startswith('skeleton_') for b in bindings))
                measurements[cache_key] = measure_instances(measurement_source if valid is not None else array, spacing, valid_mask=valid, include_skeleton=skeleton)
            m = measurements[cache_key]
            if metric.startswith('median_'):
                values = m['distributions'][metric[len('median_'):]]
                expected = float(np.median(values)) if values else 0.0
            elif metric.startswith('mean_'):
                values = m['distributions'][metric[len('mean_'):]]
                expected = float(np.mean(values)) if values else 0.0
            else:
                expected = m['distributions'][metric] if metric in m['distributions'] else m['summary'][metric]
        actual = answer
        for part in name.split('.'):
            actual = actual.get(part) if isinstance(actual, dict) else None
        checks[name] = {'pass': bool(close(actual, expected, integer=metric in ['instance_count', 'complete_instance_count'])), 'source': 'prediction'}
    return {'field_results': checks, 'pass': all((v['pass'] for v in checks.values()))}
