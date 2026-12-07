"""Recompute existing reported tests from submitted lists; do not replace GT fidelity."""
import warnings
import numpy as np
from scipy import stats
from report_consistency import close

def check(task, answer):
    results = {}
    for b in task.get('reported_statistic_bindings', []):
        a = np.asarray(answer.get(b['first_list'], []), dtype=float)
        stat = b['statistic']
        value = None
        if a.ndim != 1 or not np.isfinite(a).all():
            raise ValueError('invalid submitted statistic list')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            if stat in ['mean', 'median']:
                if len(a):
                    value = float(np.mean(a) if stat == 'mean' else np.median(a))
            else:
                second = np.asarray(answer.get(b['second_list'], []), dtype=float)
                if second.ndim != 1 or not np.isfinite(second).all():
                    raise ValueError('invalid submitted statistic list')
                if len(a) and len(second):
                    if stat.startswith('ks_'):
                        r = stats.ks_2samp(a, second, alternative='two-sided', method='auto')
                    elif stat.startswith('mannwhitney_'):
                        r = stats.mannwhitneyu(a, second, alternative='two-sided', method='auto', use_continuity=True)
                    elif stat.startswith('ttest_') and len(a) >= 2 and (len(second) >= 2):
                        r = stats.ttest_ind(a, second, equal_var=False, alternative='two-sided')
                    else:
                        r = None
                    if r is not None:
                        value = float(r.pvalue if stat.endswith('pvalue') else r.statistic)
        if value is not None and (not np.isfinite(value)):
            value = None
        name = b['answer_path']
        actual = answer.get(name)
        results[name] = {'pass': name in answer and (actual is None if value is None else close(actual, value)), 'applicable': value is not None}
    return {'field_results': results, 'pass': all((v['pass'] for v in results.values()))} if results else None
