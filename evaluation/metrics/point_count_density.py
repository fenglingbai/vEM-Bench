"""Point-count fidelity against original in-bounds annotations (protocol 1.0.1)."""
import numpy as np
from scipy import ndimage
from report_consistency import close


def in_bounds_points(points, offset, shape):
    local = np.asarray(points, dtype=np.float64) - np.asarray(offset, dtype=np.float64)
    if local.ndim != 2 or local.shape[1] != 3:
        raise ValueError('point references must have shape (N, 3) in ZYX order')
    return local[np.all(np.isfinite(local) & (local >= 0) & (local < np.asarray(shape)), axis=1)]


def evaluate(api, task, submission, root, result):
    gt = task['ground_truth']
    refs = gt.get('reference_paths') or {task['evaluation']['point_volume_key']: gt['reference_path']}
    answer = submission.get('answer', {})
    per, consistency, fields = {}, {}, {}
    for key, ref_path in refs.items():
        path = submission['predictions'][key] if 'reference_paths' in gt else submission['prediction_path']
        pred = np.asarray(api.open_prediction_array(path, root))
        shape = api.open_gt_array(ref_path).shape
        if tuple(pred.shape) != tuple(shape):
            raise api.SubmissionError('point mask shape mismatch')
        _, count = ndimage.label(pred > 0, structure=np.ones((3, 3, 3), dtype=np.uint8))
        points = api.open_gt_array(gt['point_reference_paths'][key])[:]
        reference_count = len(in_bounds_points(points, gt['point_offsets_zyx'][key], shape))
        volume = float(np.prod(shape) * np.prod(np.asarray(task['input_metadata']['voxel_size_nm_zyx']) / 1000.0))
        density, true_density = count / volume, reference_count / volume
        error = abs(count - reference_count) / max(reference_count, 1)
        per[key] = {'prediction_point_count': int(count), 'reference_point_count': reference_count,
                    'prediction_density_per_um3': density, 'reference_density_per_um3': true_density,
                    'count_relative_error': error, 'density_relative_error': error,
                    'full_volume_um3': volume}
        consistency[key] = {
            'point_count': close(answer.get('point_counts', {}).get(key), int(count), integer=True),
            'density_per_um3': close(answer.get('density_per_um3', {}).get(key), density)}
        # Count and density have identical relative error; aggregate only one per volume.
        fields['point_count_' + key] = {'actual': int(count), 'expected': reference_count,
                                       'normalized_error': error}
    result['point_count_density'] = {'per_volume': per, 'aggregation': 'equal_weight_over_volumes',
                                    'count_and_density_share_one_scalar_score': True}
    result['scientific_metrics'] = {'field_results': fields}
    result['point_report_consistency'] = {'per_volume': consistency,
        'pass': all(all(v.values()) for v in consistency.values()),
        'policy': 'fail_only_corresponding_consistency_item; retain_segmentation_results'}
    return result
