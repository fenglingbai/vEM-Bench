"""Source-label versus target-prediction instance volume comparisons ()."""
import numpy as np
from scipy import stats
from report_consistency import close

def evaluate(api, task, submission, root):
    gt = task['ground_truth']
    predictions = submission['predictions']
    answer = submission.get('answer', {})
    source = []
    target = []
    reference = []
    per = {}
    for (key, path) in gt['source_reference_paths'].items():
        spacing = [30, 8, 8] if key.startswith('human_') else [40, 8, 8]
        source.extend(api.instance_volume_list(api.open_gt_array(path), spacing))
    for (key, path) in gt['reference_paths'].items():
        spacing = [30, 8, 8] if key.startswith('human_') else [40, 8, 8]
        pred = api.open_prediction_array(predictions[key], root)
        truth = api.open_gt_array(path)
        scoring = {**task, 'evaluation': {**task['evaluation'], 'metrics': ['instance_f1', 'variation_of_information']}}
        per[key] = api.score_instance(truth, pred, scoring)['requested_metrics']
        target.extend(api.instance_volume_list(pred, spacing))
        reference.extend(api.instance_volume_list(truth, spacing))
    applicable = len(source) >= 2 and len(target) >= 2
    statistic = pvalue = significant = None
    if applicable:
        result = stats.ttest_ind(source, target, equal_var=False, alternative='two-sided')
        if np.isfinite(result.statistic) and np.isfinite(result.pvalue):
            statistic = float(result.statistic)
            pvalue = float(result.pvalue)
            significant = pvalue < 0.05
        else:
            applicable = False
    checks = {'source_crop_volume_um3_list': close(answer.get('source_crop_volume_um3_list'), source), 'test_crop_volume_um3_list': close(answer.get('test_crop_volume_um3_list'), target)}
    for (k, v) in [('volume_ttest_statistic', statistic), ('volume_ttest_pvalue', pvalue), ('volume_significant', significant)]:
        checks[k] = k in answer and answer[k] is None if v is None else close(answer.get(k), v)
    checks['species_difference_verdict'] = answer.get('species_difference_verdict') == 'species_difference_not_supported'
    dist = api._distribution_comparison(np.asarray(target), np.asarray(reference), {'comparison': 'normalized_wasserstein', 'normalization': 'gt_iqr', 'tolerance': 0.35, 'count_relative_tolerance': 0.35})
    return {'metrics': {name: api.macro_average([v[name] for v in per.values()]) for name in ['instance_f1', 'variation_of_information']}, 'per_volume_metrics': per, 'aggregation': 'equal_weight_over_target_crops', 'prediction_report_consistency': {'field_results': checks, 'pass': all(checks.values())}, 'scientific_metrics': {'field_results': {'test_crop_volume_um3_list': dist}, 'pass': dist['pass']}, 'comparison_status': 'applicable' if applicable else 'not_applicable_insufficient_or_degenerate_samples'}
