"""Exact expected-resource target-batch comparisons; locked before execution."""
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone
import argparse
import csv
import hashlib
import json
import os
import statistics
import sys

sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
for _key in ['OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS']:
    os.environ.setdefault(_key, '1')
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V6 = ROOT / 'PDS_v6_innovation_20261024'
OUT = HERE / 'results'
SCORES = ['original_centered_confidence', 'ranked_confidence', 'similarity_only', 'joint_min_rank']
METHODS = SCORES + ['uniform_random_expectation']
BUDGETS = [0., .2, .4, .6, .8, 1.]
COSTS = [.1, .25, .5]
METRICS = ['coverage', 'positive_coverage', 'other_coverage',
           'positive_correct_accepted_yield', 'other_correct_accepted_yield',
           'accepted_error', 'accepted_balanced_error', 'balanced_accepted_mass',
           'balanced_accepted_error_mass'] + [f'balanced_loss_{x}' for x in COSTS]
TARGETS = ['internal_group_split', 'holdout_cough_records', 'holdout_vertigo_records',
           'holdout_wheeze_records', 'MTCMB100_using_internal_source']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def readj(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def writej(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def writecsv(path, rows):
    assert rows
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def number(value):
    return float(value) if np.isfinite(value) else None


def interval(values):
    a = np.asarray(values)
    a = a[np.isfinite(a)]
    return {'valid_draws': len(a), 'required_valid_draws': 800,
            'lower': float(np.quantile(a, .025)) if len(a) >= 800 else None,
            'upper': float(np.quantile(a, .975)) if len(a) >= 800 else None,
            'interval_reported': len(a) >= 800}


def inputs():
    items = []
    for branch, family in [('input_applicability_gating', 'frozen'), ('fine_score_gate_extension', 'fine')]:
        for p in sorted((V6 / branch / 'evaluation_arrays').glob('*__target.npz')):
            pieces = p.stem.split('__')
            if family == 'frozen':
                encoder, target, view, _ = pieces
                seed = None
            else:
                target, view, seed, _ = pieces
                encoder, seed = 'mmbert', int(seed)
            system = f'{family}__{encoder}__{view}__{seed if seed is not None else "fixed"}'
            items.append({'family': family, 'encoder': encoder, 'view': 'full' if view == 'full_right' else view,
                          'training_seed': seed, 'target_set': target, 'system_id': system,
                          'path': str(p.relative_to(ROOT)), 'sha256': sha(p)})
    assert len(items) == 50 and sum(r['family'] == 'frozen' for r in items) == 20
    return items


def audit():
    assert not OUT.exists(), 'Input-only audit must precede new outcomes'
    files = inputs()
    paths = [ROOT / 'PDS_text_research_20261021/cohort.jsonl', ROOT / 'PDS_Q1_strengthening_20261023/external_admission/MTCMB_MSDD_admitted_cohort.jsonl']
    records = {}
    for p in paths:
        records.update({r['row_id']: r for r in (json.loads(x) for x in p.read_text().splitlines() if x.strip())})
    target_inventory = {}
    for r in files:
        with np.load(ROOT / r['path'], allow_pickle=False) as z:
            assert z['score_names'].tolist() == SCORES
            ids, groups, y = z['row_ids'].tolist(), z['groups'].tolist(), z['y']
            assert len(ids) == len(set(ids))
            assert np.isfinite(z['score_matrix']).all() and z['score_matrix'].shape == (4, len(ids))
            assert all(records[i]['dependence_group'] == g and records[i]['target'] == int(label) for i, g, label in zip(ids, groups, y))
            inventory = sorted(zip(ids, groups, y.tolist()))
            if r['target_set'] in target_inventory:
                assert target_inventory[r['target_set']] == inventory
            target_inventory[r['target_set']] = inventory
    report = {'status': 'INPUT_SCHEMAS_AND_ROW_ID_ALIGNMENT_ONLY_NO_BUDGET_ACTIONS_OR_OUTCOMES',
              'recorded_utc': datetime.now(timezone.utc).isoformat(), 'systems': files,
              'additional_files': {str(p.relative_to(ROOT)): sha(p) for p in paths},
              'target_inventories': {t: {'records': len(x), 'groups': len({r[1] for r in x}),
                                         'row_group_label_inventory_sha256': hashlib.sha256(json.dumps(x, separators=(',', ':')).encode()).hexdigest()}
                                     for t, x in target_inventory.items()}}
    writej(HERE / 'input_manifest.json', report)
    print(json.dumps({k: report[k] for k in ['status', 'target_inventories']}, ensure_ascii=False))


def verify_locks():
    lock = readj(HERE / 'execution_lock.json')
    for name, digest in lock['locked_files'].items():
        assert sha(HERE / name) == digest, ('Changed locked file', name)
    manifest = readj(HERE / 'input_manifest.json')
    for r in manifest['systems']:
        assert sha(ROOT / r['path']) == r['sha256']
    for p, digest in manifest['additional_files'].items():
        assert sha(ROOT / p) == digest
    return manifest


def lock():
    assert not OUT.exists() and not (HERE / 'execution_lock.json').exists()
    approval = readj(HERE / 'ROOT_EXECUTION_APPROVAL.json')
    assert approval['approved_for_execution'] is True
    names = ['protocol.json', 'input_manifest.json', 'run_fixed_budget_controls.py',
             'verify_fixed_budget_independently.py', 'ROOT_EXECUTION_APPROVAL.json']
    writej(HERE / 'execution_lock.json', {'recorded_utc': datetime.now(timezone.utc).isoformat(),
            'locked_before_first_new_budget_actions_or_outcomes': True,
            'locked_files': {p: sha(HERE / p) for p in names}})
    print('LOCKED_BEFORE_NEW_BUDGET_ACTIONS_AND_OUTCOMES')


def allocation(score, weight, q):
    """Only score, original unlabeled row weight and fixed q enter selection."""
    score, weight = np.asarray(score), np.asarray(weight)
    assert 0 <= q <= 1 and (weight > 0).all() and np.isfinite(score).all()
    if q == 0:
        return np.zeros(len(score))
    if q == 1:
        return np.ones(len(score))
    values, bins = np.unique(score, return_inverse=True)
    masses = np.bincount(bins, weights=weight, minlength=len(values))
    preceding = np.r_[0., np.cumsum(masses[::-1])[:-1]][::-1]
    fractions = np.clip((q * weight.sum() - preceding) / masses, 0., 1.)
    accepted = fractions[bins]
    assert abs(np.dot(accepted, weight) - q * weight.sum()) <= 1e-10
    return accepted


def aggregate_metrics(y, pred, acceptance, weight, which, draws):
    """Columns are fixed expected-acceptance policies, groups are resampled."""
    a = np.asarray(acceptance, dtype=float)
    p = np.asarray(pred, dtype=int)
    n_groups = draws.shape[1]
    def total(x):
        grouped = np.zeros((n_groups, x.shape[0]))
        np.add.at(grouped, which, (x * weight).T)
        return draws @ grouped
    all_weight = draws.sum(axis=1).astype(float)
    correct = p == y
    acc = total(a)
    error = total(a * (~correct))
    with np.errstate(divide='ignore', invalid='ignore'):
        out = {'coverage': acc / all_weight[:, None], 'accepted_error': error / acc}
        class_acc, class_err, class_rej, class_den = [], [], [], []
        for c, name in [(1, 'positive'), (0, 'other')]:
            mask = y == c
            den = draws @ np.bincount(which, weights=weight * mask, minlength=n_groups)
            ca, ce, cr = total(a * mask), total(a * mask * (~correct)), total((1 - a) * mask)
            out[name + '_coverage'] = ca / den[:, None]
            out[name + '_correct_accepted_yield'] = total(a * mask * correct) / den[:, None]
            class_acc.append(ca / den[:, None])
            class_err.append(ce / den[:, None])
            class_rej.append(cr / den[:, None])
            class_den.append(den)
        out['balanced_accepted_mass'] = .5 * (class_acc[0] + class_acc[1])
        out['balanced_accepted_error_mass'] = .5 * (class_err[0] + class_err[1])
        out['accepted_balanced_error'] = .5 * (class_err[0] / class_acc[0] + class_err[1] / class_acc[1])
        for cost in COSTS:
            out[f'balanced_loss_{cost}'] = .5 * (class_err[0] + cost * class_rej[0] + class_err[1] + cost * class_rej[1])
    for k in out:
        out[k][~np.isfinite(out[k])] = np.nan
    return out


def run():
    manifest = verify_locks()
    assert not OUT.exists(), 'Refuse to replace prior results'
    OUT.mkdir()
    (OUT / 'actions').mkdir()
    (OUT / 'bootstrap_arrays').mkdir()
    writej(OUT / 'EXECUTION_STARTED.json', {'recorded_utc': datetime.now(timezone.utc).isoformat(),
            'lock_sha256': sha(HERE / 'execution_lock.json'), 'new_budget_actions_follow_this_record': True})
    records = {}
    for path in manifest['additional_files']:
        records.update({r['row_id']: r for r in (json.loads(x) for x in (ROOT / path).read_text().splitlines() if x.strip())})
    points, name_points, intervals, contrasts, draw_information = [], [], [], [], []
    for target in TARGETS:
        systems = [r for r in manifest['systems'] if r['target_set'] == target]
        assert len(systems) == 10
        specs, actions, predictions = [], [], []
        ids = None
        for item in systems:
            with np.load(ROOT / item['path'], allow_pickle=False) as z:
                order = np.argsort(z['row_ids'], kind='stable')
                if ids is None:
                    ids = z['row_ids'][order]
                    groups, y = z['groups'][order], z['y'][order]
                    names = np.array([records[i]['original_syndrome'] for i in ids])
                    counts = Counter(groups)
                    weight = np.array([1. / counts[g] for g in groups])
                else:
                    np.testing.assert_array_equal(ids, z['row_ids'][order])
                    np.testing.assert_array_equal(groups, z['groups'][order])
                    np.testing.assert_array_equal(y, z['y'][order])
                pred = z['prediction'][order].astype(int)
                scores = {name: z['score_matrix'][j, order] for j, name in enumerate(z['score_names'].tolist())}
            for method in METHODS:
                for q in BUDGETS:
                    a = np.full(len(ids), q) if method == 'uniform_random_expectation' else allocation(scores[method], weight, q)
                    actions.append(a)
                    predictions.append(pred)
                    specs.append({k: item[k] for k in ['family', 'encoder', 'view', 'training_seed', 'target_set', 'system_id']} | {'method': method, 'budget': q})
        a, pred = np.array(actions), np.array(predictions)
        inventory = sorted(set(groups))
        lookup = {g: i for i, g in enumerate(inventory)}
        which = np.array([lookup[g] for g in groups])
        G = len(inventory)
        draws = np.random.default_rng(20261024).multinomial(G, np.full(G, 1 / G), size=1000)
        result = aggregate_metrics(y, pred, a, weight, which, draws)
        point = aggregate_metrics(y, pred, a, weight, which, np.ones((1, G), dtype=int))
        np.savez_compressed(OUT / 'actions' / f'{target}.npz', row_ids=ids, groups=groups, y=y, original_names=names,
                            weights=weight, prediction=pred, acceptance_probability=a,
                            policy_specs_json=np.array([json.dumps(x, separators=(',', ':')) for x in specs]))
        np.savez_compressed(OUT / 'bootstrap_arrays' / f'{target}.npz', groups=np.array(inventory), draws=draws,
                            policy_specs_json=np.array([json.dumps(x, separators=(',', ':')) for x in specs]), **result)
        draw_information.append({'target_set': target, 'groups': G, 'replicates': 1000, 'seed': 20261024,
                 'group_inventory_sha256': hashlib.sha256(('\n'.join(inventory) + '\n').encode()).hexdigest(),
                 'draw_matrix_sha256': hashlib.sha256(draws.tobytes()).hexdigest(),
                 'acceptance_probabilities_held_fixed': True})
        spec_index = {(s['system_id'], s['method'], s['budget']): j for j, s in enumerate(specs)}
        for j, spec in enumerate(specs):
            row = {**spec, 'records': len(ids), 'distinct_groups': G,
                   'expected_accepted_records': float(a[j].sum()), 'expected_accepted_group_weight': float(a[j] @ weight),
                   **{m: number(point[m][0, j]) for m in METRICS}}
            for cost in COSTS:
                allj = spec_index[(spec['system_id'], spec['method'], 1.)]
                all_error = point[f'balanced_loss_{cost}'][0, allj]
                row[f'loss_minus_reject_all_{cost}'] = row[f'balanced_loss_{cost}'] - cost
                row[f'loss_minus_accept_all_{cost}'] = row[f'balanced_loss_{cost}'] - all_error
            points.append(row)
            assert abs(row['coverage'] - spec['budget']) < 1e-12
            if spec['method'] == 'uniform_random_expectation':
                for cost in COSTS:
                    assert abs(row[f'balanced_loss_{cost}'] - (spec['budget'] * all_error + cost * (1-spec['budget']))) < 1e-12
            for metric in METRICS:
                intervals.append({**spec, 'metric': metric, 'point': row[metric], **interval(result[metric][:, j])})
            for name in sorted(set(names)):
                mask = names == name
                nw = weight[mask]
                na = a[j, mask]
                nc = pred[j, mask] == y[mask]
                den = nw.sum()
                ac = float(nw @ na)
                corr = float(nw @ (na * nc))
                labels = set(y[mask])
                assert len(labels) == 1
                name_points.append({**spec, 'exact_original_syndrome': name, 'recorded_family_label': int(next(iter(labels))),
                    'records': int(mask.sum()), 'distinct_groups': len(set(groups[mask])), 'original_group_weight': float(den),
                    'expected_accepted_weight': ac, 'expected_correct_accepted_weight': corr,
                    'coverage': ac / den, 'correct_accepted_yield': corr / den,
                    'incorrect_accepted_yield': (ac-corr) / den, 'rejection_yield': 1-ac/den,
                    'accepted_accuracy': corr/ac if ac > 0 else None})
        pairs = [(m, 'uniform_random_expectation') for m in SCORES] + [('joint_min_rank', m) for m in SCORES[:3]]
        for item in systems:
            sid = item['system_id']
            for q in BUDGETS:
                for left, right in pairs:
                    l = spec_index[(sid, left, q)]
                    r = spec_index[(sid, right, q)]
                    for metric in METRICS:
                        diff = result[metric][:, l] - result[metric][:, r]
                        contrasts.append({**{k: item[k] for k in ['family', 'encoder', 'view', 'training_seed', 'target_set', 'system_id']},
                            'budget': q, 'left_method': left, 'right_method': right, 'metric': metric,
                            'point_difference': number(point[metric][0, l] - point[metric][0, r]), **interval(diff)})
        print(json.dumps({'stage': 'target_evaluated', 'target_set': target, 'systems': len(systems), 'policy_rows': len(specs)}, ensure_ascii=False), flush=True)
    writecsv(OUT / 'point_metrics.csv', points)
    writecsv(OUT / 'metric_intervals.csv', intervals)
    writecsv(OUT / 'paired_contrast_intervals.csv', contrasts)
    writecsv(OUT / 'exact_original_name_point_metrics.csv', name_points)
    summaries = []
    buckets = defaultdict(list)
    for row in points:
        if row['family'] == 'fine':
            buckets[(row['target_set'], row['view'], row['method'], row['budget'])].append(row)
    for key, rows in buckets.items():
        assert sorted(r['training_seed'] for r in rows) == [20261024, 20261025, 20261026]
        for metric in METRICS:
            vals = [r[metric] for r in rows if r[metric] is not None]
            summaries.append({'target_set': key[0], 'view': key[1], 'method': key[2], 'budget': key[3], 'metric': metric,
                'training_seeds': 3, 'finite_training_seeds': len(vals), 'mean': statistics.mean(vals) if len(vals) == 3 else None,
                'sample_SD': statistics.stdev(vals) if len(vals) == 3 else None, 'descriptive_mean_SD_not_confidence_interval': True})
    writecsv(OUT / 'fine_three_seed_summary.csv', summaries)
    writej(OUT / 'bootstrap_draw_information.json', {'items': draw_information, 'paired_within_target_across_all_systems_methods_budgets': True,
        'conditional_on_original_batch_acceptance_probabilities': True, 'allocation_randomness_is_integrated_as_expectation_not_bootstrapped': True})
    report = {'status': 'EXECUTED_PENDING_INDEPENDENT_VERIFICATION', 'point_rows': len(points),
        'metric_interval_rows': len(intervals), 'paired_contrast_interval_rows': len(contrasts),
        'exact_original_name_point_rows': len(name_points), 'three_seed_summary_rows': len(summaries),
        'new_models': 0, 'new_encoder_forward_passes': 0, 'new_external_records': 0, 'new_human_ratings': 0,
        'score_allocation_is_unlabeled_target_batch_policy': True, 'not_v6_source_fixed_threshold_deployment': True,
        'all_targets_previously_inspected_exploratory': True, 'targets': TARGETS}
    assert len(points) == 1500 and len(intervals) == 18000 and len(contrasts) == 25200
    writej(OUT / 'RESULTS_SUMMARY.json', report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['audit', 'lock', 'run'])
    {'audit': audit, 'lock': lock, 'run': run}[p.parse_args().command]()
