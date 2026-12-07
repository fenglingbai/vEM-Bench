"""fixed-role, order-independent groups with half-open 64-cube geometry."""
from itertools import combinations

def evaluate(task, submission):
    expected = task['ground_truth']['exact_fields']
    answer = submission.get('answer', {})
    fields = ['train_group', 'validation_group', 'test_group', 'excluded_volumes']
    all_values = []
    checks = {}
    for field in fields:
        value = answer.get(field)
        valid = isinstance(value, list) and all((isinstance(v, str) for v in value))
        checks[field] = valid and len(set(value)) == len(value) and (set(value) == set(expected[field]))
        if valid:
            all_values.extend(value)
    checks['no_cross_group_duplicates'] = len(set(all_values)) == len(all_values)
    overlap = False
    for (first, second) in combinations(fields[:3], 2):
        for a in expected[first]:
            for b in expected[second]:
                lo = [int(x) for x in a.split('_')[1:]]
                hi = [int(x) for x in b.split('_')[1:]]
                overlap |= all((max(x, y) < min(x + 64, y + 64) for (x, y) in zip(lo, hi)))
    checks['overlap_free'] = isinstance(answer.get('overlap_free'), bool) and answer['overlap_free'] == (not overlap)
    return {'metrics': {'score': sum(checks.values()), 'max_score': len(checks), 'pass': all(checks.values()), 'field_pass': checks}, 'geometric_protocol': 'half_open_64_cubes_minimum_gap_0; boundary_contact_allowed'}
