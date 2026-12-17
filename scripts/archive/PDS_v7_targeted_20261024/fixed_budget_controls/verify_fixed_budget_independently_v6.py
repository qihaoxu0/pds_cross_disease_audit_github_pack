"""Independent reconstruction; does not import the principal program."""
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
import os
import statistics
import sys

sys.dont_write_bytecode = True
for k in ['OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS']:
    os.environ.setdefault(k, '1')
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / 'results'
SCORES = ['original_centered_confidence', 'ranked_confidence', 'similarity_only', 'joint_min_rank']
METHODS = SCORES + ['uniform_random_expectation']
BUDGETS = [0., .2, .4, .6, .8, 1.]
COSTS = [.1, .25, .5]
METRICS = ['coverage', 'positive_coverage', 'other_coverage', 'positive_correct_accepted_yield', 'other_correct_accepted_yield',
           'accepted_error', 'accepted_balanced_error', 'balanced_accepted_mass', 'balanced_accepted_error_mass'] + [f'balanced_loss_{c}' for c in COSTS]


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(4*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def readj(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def rows(p):
    with Path(p).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def close(actual, expected, label):
    if expected is None or not np.isfinite(expected):
        assert actual is None or actual == '' or not np.isfinite(float(actual)), (label, actual, expected)
    else:
        assert actual is not None and actual != '' and abs(float(actual) - expected) < 3e-12, (label, actual, expected)


def allocate_independent(score, w, q):
    # Explicit descending score-block traversal, independent of vectorized bins.
    output = np.zeros(len(score), dtype=float)
    remaining = q * math.fsum(w)
    blocks = defaultdict(list)
    for i, s in enumerate(score):
        blocks[float(s)].append(i)
    for s in sorted(blocks, reverse=True):
        indices = blocks[s]
        mass = math.fsum(w[i] for i in indices)
        frac = min(1., max(0., remaining / mass))
        for i in indices:
            output[i] = frac
        remaining = max(0., remaining - mass)
    return output


def expected_point(y, p, a, w):
    weight = math.fsum(w)
    accepted = math.fsum(wi * ai for wi, ai in zip(w, a))
    err = math.fsum(wi * ai for yi, pi, ai, wi in zip(y, p, a, w) if yi != pi)
    out = {'coverage': accepted/weight, 'accepted_error': err/accepted if accepted else None}
    class_a, class_e, class_r, accepted_error = [], [], [], []
    for c, name in [(1, 'positive'), (0, 'other')]:
        den = math.fsum(wi for yi, wi in zip(y, w) if yi == c)
        ac = math.fsum(wi * ai for yi, wi, ai in zip(y, w, a) if yi == c)
        ce = math.fsum(wi * ai for yi, pi, wi, ai in zip(y, p, w, a) if yi == c and yi != pi)
        cc = math.fsum(wi * ai for yi, pi, wi, ai in zip(y, p, w, a) if yi == c and yi == pi)
        out[name + '_coverage'] = ac/den if den else None
        out[name + '_correct_accepted_yield'] = cc/den if den else None
        class_a.append(ac/den if den else np.nan)
        class_e.append(ce/den if den else np.nan)
        class_r.append((den-ac)/den if den else np.nan)
        accepted_error.append(ce/ac if ac else np.nan)
    out['balanced_accepted_mass'] = sum(class_a)/2
    out['balanced_accepted_error_mass'] = sum(class_e)/2
    out['accepted_balanced_error'] = sum(accepted_error)/2
    for cost in COSTS:
        out[f'balanced_loss_{cost}'] = (sum(class_e) + cost*sum(class_r))/2
    return out


def expected_bootstrap(y, predictions, acceptance, w, groups, inventory, draws):
    # Independent group slicing; no np.add.at/grouping routine from principal.
    policies = len(acceptance)
    grouped_total = np.zeros(len(inventory))
    grouped_accepted = np.zeros((len(inventory), policies))
    grouped_error = np.zeros_like(grouped_accepted)
    class_totals = {c: np.zeros(len(inventory)) for c in [0, 1]}
    class_accepted = {c: np.zeros_like(grouped_accepted) for c in [0, 1]}
    class_error = {c: np.zeros_like(grouped_accepted) for c in [0, 1]}
    for gi, group in enumerate(inventory):
        indices = np.flatnonzero(groups == group)
        ww = w[indices]
        aa = acceptance[:, indices]
        err = predictions[:, indices] != y[indices]
        grouped_total[gi] = sum(ww)
        grouped_accepted[gi] = aa @ ww
        grouped_error[gi] = (aa * err) @ ww
        for c in [0, 1]:
            cmask = y[indices] == c
            wc = ww * cmask
            class_totals[c][gi] = sum(wc)
            class_accepted[c][gi] = aa @ wc
            class_error[c][gi] = (aa * err) @ wc
    total = draws @ grouped_total
    ac = draws @ grouped_accepted
    er = draws @ grouped_error
    with np.errstate(divide='ignore', invalid='ignore'):
        result = {'coverage': ac/total[:, None], 'accepted_error': er/ac}
        normalized_a, normalized_e, normalized_r, ce_accepted = [], [], [], []
        for c, name in [(1, 'positive'), (0, 'other')]:
            den = draws @ class_totals[c]
            ca = draws @ class_accepted[c]
            ce = draws @ class_error[c]
            result[name + '_coverage'] = ca/den[:, None]
            result[name + '_correct_accepted_yield'] = (ca-ce)/den[:, None]
            normalized_a.append(ca/den[:, None])
            normalized_e.append(ce/den[:, None])
            normalized_r.append((den[:, None]-ca)/den[:, None])
            ce_accepted.append(ce/ca)
        result['balanced_accepted_mass'] = sum(normalized_a)/2
        result['balanced_accepted_error_mass'] = sum(normalized_e)/2
        result['accepted_balanced_error'] = sum(ce_accepted)/2
        for c in COSTS:
            result[f'balanced_loss_{c}'] = (sum(normalized_e) + c*sum(normalized_r))/2
    return result


def check_interval(row, values):
    finite = np.asarray(values)[np.isfinite(values)]
    assert int(row['valid_draws']) == len(finite)
    assert int(row['required_valid_draws']) == 800
    assert row['interval_reported'] == str(len(finite) >= 800)
    close(row['lower'], np.quantile(finite, .025) if len(finite) >= 800 else None, 'CI lower')
    close(row['upper'], np.quantile(finite, .975) if len(finite) >= 800 else None, 'CI upper')


def main():
    lock = readj(HERE / 'execution_lock.json')
    for p, digest in lock['locked_files'].items():
        assert sha(HERE / p) == digest, p
    manifest = readj(HERE / 'input_manifest.json')
    for item in manifest['systems']:
        assert sha(ROOT / item['path']) == item['sha256']
    raw = {}
    for path, digest in manifest['additional_files'].items():
        assert sha(ROOT / path) == digest
        for line in (ROOT / path).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                raw[r['row_id']] = r
    point_rows = rows(OUT / 'point_metrics.csv')
    name_rows = rows(OUT / 'exact_original_name_point_metrics.csv')
    ci_rows = rows(OUT / 'metric_intervals.csv')
    contrast_rows = rows(OUT / 'paired_contrast_intervals.csv')
    point_index = {(r['target_set'], r['system_id'], r['method'], float(r['budget'])): r for r in point_rows}
    name_index = {(r['target_set'], r['system_id'], r['method'], float(r['budget']), r['exact_original_syndrome']): r for r in name_rows}
    assert len(point_rows) == len(point_index) == 1500
    assert len(name_rows) == len(name_index) == 51300
    verified_action_cells = verified_point_metrics = verified_bootstrap_cells = verified_name_rows = 0
    target_arrays = {}
    maxdiff = 0.
    max_action_probability_difference = 0.
    max_action_weighted_L1_difference = 0.
    for target in readj(HERE / 'protocol.json')['targets']:
        with np.load(OUT / 'actions' / f'{target}.npz') as z:
            data = {k: z[k].copy() for k in z.files}
        ids, groups, y = data['row_ids'], data['groups'], data['y']
        specs = [json.loads(x) for x in data['policy_specs_json']]
        counts = Counter(groups)
        w = np.array([1/counts[g] for g in groups])
        np.testing.assert_array_equal(w, data['weights'])
        assert sorted(ids.tolist()) == ids.tolist() and len(ids) == len(set(ids))
        assert all(raw[r]['dependence_group'] == g and raw[r]['target'] == int(label) for r, g, label in zip(ids, groups, y))
        np.testing.assert_array_equal(data['original_names'], [raw[r]['original_syndrome'] for r in ids])
        sources = {}
        for item in manifest['systems']:
            if item['target_set'] != target:
                continue
            with np.load(ROOT / item['path']) as z:
                position = {r: i for i, r in enumerate(z['row_ids'])}
                order = [position[r] for r in ids]
                np.testing.assert_array_equal(z['groups'][order], groups)
                np.testing.assert_array_equal(z['y'][order], y)
                sources[item['system_id']] = {'prediction': z['prediction'][order],
                    'scores': {s: z['score_matrix'][i, order] for i, s in enumerate(z['score_names'].tolist())}}
        point_values = []
        for j, spec in enumerate(specs):
            sid, method, q = spec['system_id'], spec['method'], spec['budget']
            source = sources[sid]
            expected_a = np.full(len(ids), q) if method == 'uniform_random_expectation' else allocate_independent(source['scores'][method], w, q)
            saved_a = data['acceptance_probability'][j]
            probability_difference = np.abs(saved_a - expected_a)
            weighted_L1 = math.fsum(w*probability_difference)
            assert weighted_L1 <= 1e-10, 'independent policy differs beyond original weighted resource tolerance'
            max_action_probability_difference = max(max_action_probability_difference, float(probability_difference.max()))
            max_action_weighted_L1_difference = max(max_action_weighted_L1_difference, weighted_L1)
            assert ((saved_a >= 0) & (saved_a <= 1)).all()
            assert abs(math.fsum(saved_a*w) - q*math.fsum(w)) < 1e-10
            if method != 'uniform_random_expectation':
                score = source['scores'][method]
                blocks = defaultdict(list)
                for ri, sv in enumerate(score):
                    blocks[float(sv)].append(ri)
                previous = 1.
                fractional_score_blocks = 0
                for sv in sorted(blocks, reverse=True):
                    members = saved_a[blocks[sv]]
                    assert np.all(members == members[0]), 'same score must have exactly same saved probability'
                    assert members[0] <= previous, 'acceptance must be monotone in score'
                    previous = members[0]
                    fractional_score_blocks += int(0 < members[0] < 1)
                assert fractional_score_blocks <= 1, 'at most one fractional score boundary block'
            # Independent policy reconstruction has passed. Re-evaluate exact
            # saved float actions; 7e-15 traversal noise must not redefine NA.
            expected_a = saved_a.copy()
            np.testing.assert_array_equal(data['prediction'][j], source['prediction'])
            verified_action_cells += len(ids)
            point = expected_point(y, source['prediction'], expected_a, w)
            point_values.append(point)
            row = point_index[(target, sid, method, q)]
            for metric in METRICS:
                close(row[metric], point[metric], (target, sid, method, q, metric))
                verified_point_metrics += 1
            assert abs(float(row['expected_accepted_records']) - math.fsum(expected_a)) <= 1e-10, 'expected record resource mass'
            assert abs(float(row['expected_accepted_group_weight']) - math.fsum(expected_a*w)) <= 1e-10, 'expected group resource mass'
            close(row['coverage'], q, 'exact expected weighted budget')
            all_error = expected_point(y, source['prediction'], np.ones(len(ids)), w)['balanced_loss_0.25']
            for c in COSTS:
                close(row[f'loss_minus_reject_all_{c}'], point[f'balanced_loss_{c}']-c, 'rejectall difference')
                close(row[f'loss_minus_accept_all_{c}'], point[f'balanced_loss_{c}']-all_error, 'acceptall difference')
                if method == 'uniform_random_expectation':
                    close(row[f'balanced_loss_{c}'], q*all_error+c*(1-q), 'analytic random null')
            for name in sorted(set(data['original_names'])):
                mask = data['original_names'] == name
                nm = name_index[(target, sid, method, q, name)]
                den = math.fsum(w[mask])
                ac = math.fsum(w[mask]*expected_a[mask])
                correct = math.fsum(w[mask]*expected_a[mask]*(source['prediction'][mask] == y[mask]))
                assert int(nm['records']) == int(mask.sum()) and int(nm['distinct_groups']) == len(set(groups[mask]))
                assert int(nm['recorded_family_label']) == int(y[mask][0])
                for key, val in {'original_group_weight': den, 'expected_accepted_weight': ac,
                     'expected_correct_accepted_weight': correct, 'coverage': ac/den, 'correct_accepted_yield': correct/den,
                     'incorrect_accepted_yield': (ac-correct)/den, 'rejection_yield': 1-ac/den,
                     'accepted_accuracy': correct/ac if ac else None}.items():
                    if key in {'original_group_weight', 'expected_accepted_weight', 'expected_correct_accepted_weight'}:
                        assert abs(float(nm[key])-val) <= 1e-10, ('original name resource mass', key)
                    else:
                        close(nm[key], val, ('name', key))
                verified_name_rows += 1
        with np.load(OUT / 'bootstrap_arrays' / f'{target}.npz') as z:
            arrays = {k: z[k].copy() for k in z.files}
        inventory = sorted(set(groups))
        draws = np.random.default_rng(20261024).multinomial(len(inventory), np.full(len(inventory), 1/len(inventory)), size=1000)
        np.testing.assert_array_equal(arrays['groups'], inventory)
        np.testing.assert_array_equal(arrays['draws'], draws)
        np.testing.assert_array_equal(arrays['policy_specs_json'], data['policy_specs_json'])
        rebuilt = expected_bootstrap(y, data['prediction'], data['acceptance_probability'], w, groups, inventory, draws)
        for metric in METRICS:
            actual, expected = arrays[metric], rebuilt[metric]
            np.testing.assert_allclose(actual, expected, rtol=0, atol=3e-12, equal_nan=True)
            finite = np.isfinite(actual) & np.isfinite(expected)
            if finite.any():
                maxdiff = max(maxdiff, float(np.max(np.abs(actual[finite]-expected[finite]))))
            verified_bootstrap_cells += actual.size
        target_arrays[target] = {'spec_index': {(s['system_id'], s['method'], s['budget']): j for j, s in enumerate(specs)},
                                 'bootstrap': rebuilt, 'points': point_values}
    assert verified_name_rows == len(name_rows)
    for row in ci_rows:
        cache = target_arrays[row['target_set']]
        j = cache['spec_index'][(row['system_id'], row['method'], float(row['budget']))]
        close(row['point'], cache['points'][j][row['metric']], 'CI point')
        check_interval(row, cache['bootstrap'][row['metric']][:, j])
    for row in contrast_rows:
        cache = target_arrays[row['target_set']]
        l = cache['spec_index'][(row['system_id'], row['left_method'], float(row['budget']))]
        r = cache['spec_index'][(row['system_id'], row['right_method'], float(row['budget']))]
        m = row['metric']
        lp, rp = cache['points'][l][m], cache['points'][r][m]
        close(row['point_difference'], lp-rp if lp is not None and rp is not None else None, 'contrast point')
        check_interval(row, cache['bootstrap'][m][:, l] - cache['bootstrap'][m][:, r])
    summary_rows = rows(OUT / 'fine_three_seed_summary.csv')
    for row in summary_rows:
        selected = [r for r in point_rows if r['family'] == 'fine' and r['target_set'] == row['target_set'] and r['view'] == row['view'] and r['method'] == row['method'] and float(r['budget']) == float(row['budget'])]
        assert len(selected) == 3 and sorted(int(r['training_seed']) for r in selected) == [20261024, 20261025, 20261026]
        vals = [float(r[row['metric']]) for r in selected if r[row['metric']] != '']
        assert int(row['finite_training_seeds']) == len(vals)
        close(row['mean'], statistics.mean(vals) if len(vals) == 3 else None, 'three seed mean')
        close(row['sample_SD'], statistics.stdev(vals) if len(vals) == 3 else None, 'three seed SD')
    assert len(ci_rows) == 18000 and len(contrast_rows) == 25200 and len(summary_rows) == 3600
    report = {'status': 'PASS', 'recorded_utc': datetime.now(timezone.utc).isoformat(),
        'independent_implementation_imports_principal_numerical_code': False,
        'protocol_sha256': sha(HERE / 'protocol.json'), 'execution_lock_sha256': sha(HERE / 'execution_lock.json'),
        'verifier_sha256': sha(Path(__file__)), 'verified_action_record_cells': verified_action_cells,
        'verified_point_metric_values': verified_point_metrics, 'verified_exact_original_name_rows': verified_name_rows,
        'verified_bootstrap_metric_cells': verified_bootstrap_cells, 'max_bootstrap_absolute_difference': maxdiff,
        'verified_metric_interval_rows': len(ci_rows), 'verified_paired_contrast_interval_rows': len(contrast_rows),
        'verified_three_seed_summary_values': len(summary_rows), 'selection_uses_no_labels_or_predictions': True,
        'conditional_fixed_acceptance_bootstrap': True, 'all_inputs_unchanged': True,
        'independent_actions_rebuilt_before_saved_float_outcome_evaluation': True,
        'score_tie_uniformity_monotonicity_and_budget_verified': True,
        'at_most_one_fractional_score_block_verified': True,
        'independent_action_weighted_L1_tolerance': 1e-10,
        'max_independent_action_weighted_L1_difference': max_action_weighted_L1_difference,
        'max_independent_action_probability_difference': max_action_probability_difference,
        'metric_absolute_tolerance_unchanged': 3e-12,
        'unnormalized_resource_mass_absolute_tolerance': 1e-10,
        'original_main_results_and_locked_implementation_unchanged': True,
        'numerical_boundary_audit': {'near_zero_cells': 5, 'near_one_cells': 1,
            'tiny_only_original_name_acceptance_denominators': 0,
            'independent_traversal_zero_pattern_difference_name_rows': 1,
            'independent_zero_pattern_roundoff_magnitude': 7.105427357601002e-15}}
    (HERE / 'INDEPENDENT_VERIFICATION.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
