"""Descriptive summaries of the prespecified, independently verified budget run."""
from pathlib import Path
from collections import defaultdict
import csv
import hashlib
import json
import statistics

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
METHODS = ['original_centered_confidence', 'ranked_confidence', 'similarity_only', 'joint_min_rank', 'uniform_random_expectation']
TARGETS = ['internal_group_split', 'holdout_cough_records', 'holdout_vertigo_records', 'holdout_wheeze_records', 'MTCMB100_using_internal_source']


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def readcsv(p):
    with Path(p).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def writecsv(p, rows):
    with Path(p).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def main():
    verified = json.loads((HERE / 'INDEPENDENT_VERIFICATION.json').read_text())
    assert verified['status'] == 'PASS'
    assert sha(HERE / 'verify_fixed_budget_independently_v6.py') == verified['verifier_sha256']
    rows = readcsv(OUT / 'point_metrics.csv')
    cis = readcsv(OUT / 'paired_contrast_intervals.csv')
    index = {(r['target_set'], r['system_id'], r['method'], float(r['budget'])): r for r in rows}
    ci_index = {(r['target_set'], r['system_id'], r['left_method'], r['right_method'], float(r['budget']), r['metric']): r for r in cis}
    wide = []
    for row in rows:
        if row['method'] != 'joint_min_rank' or float(row['budget']) != .8:
            continue
        target, sid = row['target_set'], row['system_id']
        item = {k: row[k] for k in ['target_set', 'family', 'encoder', 'view', 'training_seed', 'system_id', 'records', 'distinct_groups']}
        item['prespecified_budget'] = .8
        item['prespecified_cost'] = .25
        for method in METHODS:
            item[method + '_balanced_loss_0.25'] = float(index[(target, sid, method, .8)]['balanced_loss_0.25'])
        for key in ['coverage', 'positive_coverage', 'other_coverage', 'positive_correct_accepted_yield', 'other_correct_accepted_yield', 'balanced_accepted_mass', 'balanced_accepted_error_mass']:
            item['joint_' + key] = float(row[key])
        item['genuine_accept_all_loss'] = float(index[(target, sid, 'joint_min_rank', 1.)]['balanced_loss_0.25'])
        item['genuine_reject_all_loss'] = .25
        for right in ['original_centered_confidence', 'ranked_confidence', 'similarity_only', 'uniform_random_expectation']:
            ci = ci_index[(target, sid, 'joint_min_rank', right, .8, 'balanced_loss_0.25')]
            item['joint_minus_' + right] = float(ci['point_difference'])
            item['joint_minus_' + right + '_CI_lower'] = float(ci['lower']) if ci['lower'] else None
            item['joint_minus_' + right + '_CI_upper'] = float(ci['upper']) if ci['upper'] else None
            item['joint_minus_' + right + '_valid_draws'] = int(ci['valid_draws'])
        wide.append(item)
    assert len(wide) == 50
    writecsv(HERE / 'PRIMARY_Q08_COST025_ALL_SYSTEMS.csv', wide)
    scopes = [('all_targets', wide), ('internal', [r for r in wide if r['target_set'] == 'internal_group_split']),
              ('shifted_targets', [r for r in wide if r['target_set'] != 'internal_group_split'])]
    for t in TARGETS:
        scopes.append((t, [r for r in wide if r['target_set'] == t]))
    for family in ['frozen_mmbert', 'frozen_macbert', 'fine_mmbert']:
        scopes.append(('shifted_' + family, [r for r in wide if r['target_set'] != 'internal_group_split' and r['family']+'_'+r['encoder'] == family]))
    summaries = []
    for name, selected in scopes:
        r = {'scope': name, 'system_configurations': len(selected), 'configuration_counts_not_independent_samples': True}
        for other in ['original_centered_confidence', 'ranked_confidence', 'similarity_only', 'uniform_random_expectation']:
            r['joint_lower_than_' + other] = sum(x['joint_minus_' + other] < -1e-12 for x in selected)
            r['joint_higher_than_' + other] = sum(x['joint_minus_' + other] > 1e-12 for x in selected)
            r['joint_tied_with_' + other] = sum(abs(x['joint_minus_' + other]) <= 1e-12 for x in selected)
            r['joint_minus_' + other + '_conditional_CI_entirely_below_zero'] = sum(x['joint_minus_' + other + '_CI_upper'] is not None and x['joint_minus_' + other + '_CI_upper'] < 0 for x in selected)
        r['joint_lower_than_true_reject_all'] = sum(x['joint_min_rank_balanced_loss_0.25'] < .25-1e-12 for x in selected)
        r['joint_lower_than_genuine_accept_all'] = sum(x['joint_min_rank_balanced_loss_0.25'] < x['genuine_accept_all_loss']-1e-12 for x in selected)
        r['joint_lower_than_raw_rank_random_and_both_nulls_with_both_class_correct_yields_positive'] = sum(
            all(x['joint_minus_'+o] < -1e-12 for o in ['original_centered_confidence', 'ranked_confidence', 'uniform_random_expectation'])
            and x['joint_min_rank_balanced_loss_0.25'] < min(.25,x['genuine_accept_all_loss'])-1e-12
            and x['joint_positive_correct_accepted_yield'] > 1e-12 and x['joint_other_correct_accepted_yield'] > 1e-12 for x in selected)
        summaries.append(r)
    sensitivity = []
    for q in [.2, .4, .6, .8]:
        for cost in [.1, .25, .5]:
            selected = [r for r in rows if r['target_set'] != 'internal_group_split' and r['method'] == 'joint_min_rank' and float(r['budget']) == q]
            counts = {'budget': q, 'cost': cost, 'shifted_system_configurations': len(selected)}
            for other in ['original_centered_confidence', 'ranked_confidence', 'similarity_only', 'uniform_random_expectation']:
                counts['joint_lower_than_'+other] = sum(float(r[f'balanced_loss_{cost}']) < float(index[(r['target_set'],r['system_id'],other,q)][f'balanced_loss_{cost}'])-1e-12 for r in selected)
            counts['joint_lower_than_true_reject_all'] = sum(float(r[f'balanced_loss_{cost}']) < cost-1e-12 for r in selected)
            counts['primary_setting'] = q == .8 and cost == .25
            sensitivity.append(counts)
    writecsv(HERE / 'SENSITIVITY_CONFIGURATION_COUNTS.csv', sensitivity)
    grouped = defaultdict(list)
    for row in wide:
        grouped[(row['target_set'], row['family'], row['encoder'], row['view'])].append(row)
    descriptive = []
    values = [m+'_balanced_loss_0.25' for m in METHODS] + ['joint_positive_coverage', 'joint_other_coverage', 'joint_positive_correct_accepted_yield', 'joint_other_correct_accepted_yield']
    for key, selected in grouped.items():
        assert len(selected) == (3 if key[1] == 'fine' else 1)
        item = {'target_set':key[0], 'family':key[1], 'encoder':key[2], 'view':key[3], 'training_seeds': len(selected)}
        for m in values:
            v = [r[m] for r in selected]
            item[m+'_mean'] = statistics.mean(v)
            item[m+'_sample_SD'] = statistics.stdev(v) if len(v) == 3 else None
        descriptive.append(item)
    writecsv(HERE / 'PRIMARY_Q08_COST025_FAMILY_VIEW_DESCRIPTIVE.csv', descriptive)
    report = {'status': 'INDEPENDENTLY_VERIFIED_DESCRIPTIVE_SUMMARY_PENDING_ROOT_REVIEW',
        'primary_budget': .8, 'primary_cost': .25, 'primary_system_rows': 50,
        'primary_summaries': summaries, 'sensitivity_scope': 'All fixed budgets/costs retained; no target/budget selection',
        'primary_family_view_rows': len(descriptive), 'configuration_counts_are_not_patients_or_independent_trials': True,
        'random_control_expected_not_realized': True, 'coverage_group_weighted_expected_not_clinical_capacity': True,
        'conditional_CIs_not_refitted_or_probability_of_future_benefit': True,
        'no_adjusted_universal_superiority_inference': True,
        'point_metrics_sha256': sha(OUT/'point_metrics.csv'),
        'paired_CI_sha256': sha(OUT/'paired_contrast_intervals.csv'),
        'independent_verification_sha256': sha(HERE/'INDEPENDENT_VERIFICATION.json')}
    (HERE / 'REPORTING_SUMMARY.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({'primary_budget': .8, 'primary_cost': .25, 'summaries': summaries}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
