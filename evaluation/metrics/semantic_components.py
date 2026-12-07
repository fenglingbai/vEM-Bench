"""Class-specific 3D 26-connected reports; derived components are not biological instances."""
import numpy as np
from scipy import ndimage
from report_consistency import close
FIELDS = ('count', 'density_per_um3', 'total_volume_um3', 'mean_volume_um3', 'min_volume_um3', 'max_volume_um3')

def measure(array, class_ids, spacing_nm_zyx):
    a = np.asarray(array)
    voxel = float(np.prod(np.asarray(spacing_nm_zyx, dtype=float) / 1000))
    volume = a.size * voxel
    result = {}
    for c in class_ids:
        (labels, n) = ndimage.label(a == c, structure=np.ones((3, 3, 3), dtype=np.uint8))
        sizes = np.bincount(labels.ravel(), minlength=n + 1)[1:] * voxel
        result[str(c)] = {'count': int(n), 'density_per_um3': n / volume, 'total_volume_um3': float(sizes.sum()), 'mean_volume_um3': float(sizes.mean()) if n else 0.0, 'min_volume_um3': float(sizes.min()) if n else 0.0, 'max_volume_um3': float(sizes.max()) if n else 0.0}
    return result

def check(actual, expected):
    checks = {}
    exact_classes = isinstance(actual, dict) and set(actual) == set(expected)
    for (c, values) in expected.items():
        report = actual.get(c, {}) if isinstance(actual, dict) else {}
        for (field, value) in values.items():
            checks[f'{c}.{field}'] = {'pass': isinstance(report, dict) and close(report.get(field), value, integer=field == 'count')}
    return {'class_keys_pass': exact_classes, 'field_results': checks, 'pass': exact_classes and all((v['pass'] for v in checks.values()))}
