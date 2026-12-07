"""prediction ranking consistency is distinct from reference ranking fidelity."""
from fractions import Fraction
import numpy as np

def ranking_matches(order, values, direction='descending', ties='any'):
    if not isinstance(order, list) or any((not isinstance(k, str) for k in order)):
        return False
    if len(order) != len(values) or len(set(order)) != len(order) or set(order) != set(values):
        return False
    if ties == 'key':
        return order == sorted(values, key=lambda k: (values[k], k), reverse=direction == 'descending')
    pairs = zip(order, order[1:])
    return all((values[a] >= values[b] if direction == 'descending' else values[a] <= values[b] for (a, b) in pairs))

def statistic(array, metric, spacing=None):
    if metric == 'foreground_fraction':
        count = sum((int(np.count_nonzero(array[z])) for z in range(array.shape[0])))
        return Fraction(count, int(np.prod(array.shape)))
    ids = set()
    for z in range(array.shape[0]):
        ids.update((int(i) for i in np.unique(array[z]) if i > 0))
    if metric == 'instance_count':
        return len(ids)
    if metric == 'density_per_um3':
        return Fraction(len(ids) * 10 ** 9, int(np.prod(array.shape)) * int(np.prod(spacing)))
    raise ValueError(metric)

def prediction_checks(task, submission, open_prediction, root):
    protocols = task.get('ground_truth', {}).get('ranking_protocols', {})
    checks = {}
    for (name, p) in protocols.items():
        values = {key: statistic(open_prediction(submission['predictions'][key], root), p['metric'], p['spacing_nm_zyx']) for key in p['reference_sources']}
        checks[name] = {'pass': ranking_matches(submission.get('answer', {}).get(name), values, p['direction'], p['ties']), 'source': 'prediction'}
    return {'field_results': checks, 'pass': all((v['pass'] for v in checks.values()))} if checks else None
