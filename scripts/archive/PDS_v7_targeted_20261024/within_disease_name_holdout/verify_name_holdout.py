"""Independent partitions, 48 CPU head refits, metrics, draws and CI checks.

Does not import the analysis script or its metric/partition functions.
"""
from pathlib import Path
import collections
import csv
import hashlib
import json
import sys

sys.dont_write_bytecode = True
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'PDS_Q1_strengthening_20261023'))
from analysis_common import load_data, sha, writej

NAMES = ['痰湿中阻证', '痰湿蒙窍证']
SEEDS = [20261024, 20261025, 20261026]
METRICS = ['AUROC', 'BER', 'positive_correct_yield', 'other_name_correct_yield', 'AP', 'macro_F1']


def readj(path):
    return json.loads(Path(path).read_text())


def readcsv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def ordered(values, text):
    return sorted(values, key=lambda value: (hashlib.sha256((text + '|' + value).encode()).hexdigest(), value))


def rebuild_partitions(rows):
    grouped = collections.defaultdict(list)
    for row in rows:
        grouped[row['dependence_group']].append(row)
    pure = {g: rr for g, rr in grouped.items() if {r['domain'] for r in rr} == {'vertigo_records'}
            and len({r['original_syndrome'] for r in rr}) == 1
            and {r['source_disease_code'] for r in rr} == {'BNG070'}
            and {r['source_disease_name'] for r in rr} == {'眩晕病'}}
    pools = {n: {g: rr for g, rr in pure.items() if rr[0]['original_syndrome'] == n} for n in NAMES}
    negative = {g: rr for g, rr in pure.items() if rr[0]['target'] == 0}
    negative_target = ordered(negative, '20261024|v7-name-target-negative')[:160]
    cases = []
    for name in NAMES:
        other = NAMES[1 - NAMES.index(name)]
        target_positive = ordered(pools[name], '20261024|v7-name-target-positive|' + name)[:40]
        forbidden = set(target_positive + negative_target)
        target = {'positive_groups': target_positive, 'negative_groups': negative_target,
                  'row_ids': sorted(r['row_id'] for g in target_positive + negative_target for r in pure[g])}
        available_h = [g for g, rr in pools[name].items() if len(rr) == 1 and g not in forbidden]
        available_o = [g for g, rr in pools[other].items() if len(rr) == 1 and g not in forbidden]
        available_n = [g for g, rr in negative.items() if len(rr) == 1 and g not in forbidden]
        for seed in SEEDS:
            salt = str(seed) + '|v7-name-source|'
            h = ordered(available_h, salt + name + '|held')[:60]
            o = ordered(available_o, salt + name + '|other')[:120]
            n = ordered(available_n, salt + 'shared-negative')[:120]
            arms = {}
            for arm in ['seen', 'unseen']:
                roles = {}
                for role, a, b in [('train', 0, 40), ('D_select', 40, 50), ('D_gate', 50, 60)]:
                    positive = o[a:b] + (h[a:b] if arm == 'seen' else o[60 + a:60 + b])
                    neg = n[2 * a:2 * b]
                    groups = positive + neg
                    roles[role] = {'groups': groups, 'positive_groups': positive, 'negative_groups': neg,
                                   'row_ids': sorted(pure[g][0]['row_id'] for g in groups)}
                    assert all(len(pure[g]) == 1 for g in groups)
                    assert not set(groups) & forbidden
                    assert len(positive) == len(neg) == 2 * (b - a)
                    if arm == 'unseen':
                        assert all(pure[g][0]['original_syndrome'] != name for g in groups)
                sets = [set(roles[role]['groups']) for role in ['train', 'D_select', 'D_gate']]
                assert all(not sets[i] & sets[j] for i in range(3) for j in range(i))
                arms[arm] = roles
            for role in ['train', 'D_select', 'D_gate']:
                assert arms['seen'][role]['negative_groups'] == arms['unseen'][role]['negative_groups']
                assert len(set(arms['seen'][role]['positive_groups']) & set(arms['unseen'][role]['positive_groups'])) == {'train':40, 'D_select':10, 'D_gate':10}[role]
            cases.append({'held_name': name, 'other_positive_name': other, 'seed': seed, 'target': target, 'arms': arms})
    return cases


def independent_metrics(y, score, threshold, weights):
    """Vectorized pairwise AUC; separate descending-bin AP; direct confusion counts."""
    weights = np.atleast_2d(weights)
    positive = y == 1
    negative = y == 0
    wp, wn = weights[:, positive], weights[:, negative]
    pm, nm = wp.sum(axis=1), wn.sum(axis=1)
    greater = (score[positive, None] > score[None, negative]).astype(float)
    greater += .5 * (score[positive, None] == score[None, negative])
    auc = np.einsum('bi,ij,bj->b', wp, greater, wn, optimize=True) / (pm * nm)
    prediction = score >= threshold
    tp = weights[:, positive & prediction].sum(axis=1)
    tn = weights[:, negative & ~prediction].sum(axis=1)
    fp, fn = nm - tn, pm - tp
    sensitivity, specificity = tp / pm, tn / nm
    f1p = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp), where=(2 * tp + fp + fn) != 0)
    f1n = np.divide(2 * tn, 2 * tn + fp + fn, out=np.zeros_like(tn), where=(2 * tn + fp + fn) != 0)
    order = np.argsort(-score, kind='stable')
    sorted_score = score[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_score) != 0) + 1]
    pos_bin = np.add.reduceat(weights[:, order] * y[order], starts, axis=1)
    total_bin = np.add.reduceat(weights[:, order], starts, axis=1)
    cumulative_pos = np.cumsum(pos_bin, axis=1)
    cumulative_all = np.cumsum(total_bin, axis=1)
    precision = np.divide(cumulative_pos, cumulative_all, out=np.zeros_like(cumulative_pos), where=cumulative_all != 0)
    ap = (pos_bin * precision).sum(axis=1) / pm
    return np.column_stack([auc, .5 * ((1 - sensitivity) + (1 - specificity)), sensitivity, specificity, ap, .5 * (f1p + f1n)])


def independently_select_threshold(y, score):
    candidates = sorted(set(np.quantile(score, np.linspace(0, 1, 101)).tolist() + [float(np.nextafter(score.max(), np.inf))]))
    best_key, result = None, None
    for value in candidates:
        p = score >= value
        tp = float(np.sum(p & (y == 1)))
        fp = float(np.sum(p & (y == 0)))
        fn = float(np.sum(~p & (y == 1)))
        tn = float(np.sum(~p & (y == 0)))
        f1p = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.
        f1n = 2 * tn / (2 * tn + fp + fn) if 2 * tn + fp + fn else 0.
        key = (.5 * (f1p + f1n), -abs(value - float(np.median(score))))
        if best_key is None or key > best_key:
            best_key, result = key, value
    return result


def close(actual, expected, label, tolerance=2e-12):
    a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    assert a.shape == b.shape, (label, a.shape, b.shape)
    difference = np.abs(a - b)
    maximum = float(difference.max(initial=0))
    assert maximum <= tolerance, (label, maximum)
    return maximum


def verify():
    lock = readj(HERE / 'PROTOCOL_LOCK.json')
    for item in lock['locked_files'] + readj(HERE / 'INPUT_HASHES.json'):
        assert sha(item['path']) == item['sha256'], item['path']
    assert sha(HERE / 'ROOT_CODE_REVIEW.json') == lock['root_code_review_sha256']
    source_lock = readj(HERE / 'SOURCE_POLICY_LOCK.json')
    assert source_lock['protocol_lock_sha256'] == sha(HERE / 'PROTOCOL_LOCK.json')
    assert source_lock['reserved_D_gate_unused']
    for item in source_lock['files']:
        assert sha(item['path']) == item['sha256'], item['path']
    rows = load_data()
    index = {r['row_id']: i for i, r in enumerate(rows)}
    independent = rebuild_partitions(rows)
    assert independent == readj(HERE / 'PARTITIONS.json')['cases']
    parts = {(p['held_name'], p['seed']): p for p in independent}
    features = {}
    order_sha = hashlib.sha256('\n'.join(r['row_id'] for r in rows).encode()).hexdigest()
    for encoder in ['mmbert', 'macbert']:
        for view in ['full_right', 'exam']:
            folder = ROOT / 'PDS_Q1_strengthening_20261023/encoder_controls' / encoder
            metadata = readj(folder / ('features_' + view + '_metadata.json'))
            assert metadata['row_order_sha256'] == order_sha
            features[encoder, view] = np.load(folder / ('features_' + view + '.npy'), mmap_mode='r')
    models = source_lock['models']
    assert len(models) == len({m['case_id'] for m in models}) == 48
    max_refit_diff = 0.
    with threadpool_limits(limits=2):
        for number, model in enumerate(models, 1):
            part = parts[model['held_name'], model['seed']]['arms'][model['arm']]
            metadata = readj(HERE / 'models' / model['case_id'] / 'metadata.json')
            assert metadata['train_row_ids'] == part['train']['row_ids']
            assert metadata['D_select_row_ids'] == part['D_select']['row_ids']
            assert metadata['reserved_unused_D_gate_row_ids'] == part['D_gate']['row_ids']
            assert not metadata['reserved_D_gate_used_in_fit_threshold_or_any_gate']
            train = np.array([index[row_id] for row_id in part['train']['row_ids']])
            select = np.array([index[row_id] for row_id in part['D_select']['row_ids']])
            y = np.array([rows[i]['target'] for i in train])
            ys = np.array([rows[i]['target'] for i in select])
            assert len(y) == 160 and np.bincount(y).tolist() == [80, 80]
            x = features[model['encoder'], model['view']]
            scaler = StandardScaler().fit(x[train], sample_weight=np.ones(len(train)))
            head = LogisticRegression(C=1., solver='liblinear', max_iter=1500, random_state=20261023)
            head.fit(scaler.transform(x[train]), y, sample_weight=np.ones(len(train)))
            score = head.predict_proba(scaler.transform(x[select]))[:, 1]
            threshold = independently_select_threshold(ys, score)
            bundle = joblib.load(HERE / 'models' / model['case_id'] / 'head.joblib')
            source = np.load(HERE / 'models' / model['case_id'] / 'source_D_select.npz')
            assert source['row_ids'].tolist() == part['D_select']['row_ids']
            assert source['y'].tolist() == ys.tolist()
            assert threshold == bundle['threshold'] == float(source['threshold']) == metadata['source_threshold']
            for a, b, label in [(scaler.mean_, bundle['scaler'].mean_, 'scaler_mean'),
                                (scaler.scale_, bundle['scaler'].scale_, 'scaler_scale'),
                                (head.coef_, bundle['classifier'].coef_, 'LR_coef'),
                                (head.intercept_, bundle['classifier'].intercept_, 'LR_intercept'),
                                (score, source['score'], 'source_D_select_score')]:
                max_refit_diff = max(max_refit_diff, close(a, b, label))
            print(f'INDEPENDENT REFIT {number}/48 {model["case_id"]}', flush=True)
    output = HERE / 'results'
    points = readcsv(output / 'target_metrics.csv')
    intervals = readcsv(output / 'target_conditional_intervals.csv')
    paired = readcsv(output / 'paired_seen_minus_unseen.csv')
    paired_ci = readcsv(output / 'paired_conditional_intervals.csv')
    allocation = readcsv(output / 'source_allocation_descriptive_summary.csv')
    scores_csv = readcsv(output / 'target_scores.csv')
    point_lookup = {r['case_id']: r for r in points}
    interval_lookup = {(r['case_id'], r['metric']): r for r in intervals}
    score_lookup = collections.defaultdict(list)
    for r in scores_csv:
        score_lookup[r['case_id']].append(r)
    paired_lookup = {(r['held_name'], int(r['seed']), r['encoder'], r['view']): r for r in paired}
    paired_ci_lookup = {(r['held_name'], int(r['seed']), r['encoder'], r['view'], r['metric']): r for r in paired_ci}
    full_results = {}
    max_metric_diff = 0.
    point_cells = bootstrap_cells = contrast_cells = ci_cells = record_scores = 0
    with threadpool_limits(limits=2):
        for name, short in zip(NAMES, ['zhongzu', 'mengqiao']):
            target = parts[name, SEEDS[0]]['target']
            array = np.load(output / (short + '__target_arrays.npz'))
            assert array['row_ids'].tolist() == target['row_ids']
            assert array['metrics'].tolist() == METRICS
            target_rows = [rows[index[row_id]] for row_id in target['row_ids']]
            y = np.array([r['target'] for r in target_rows])
            groups = np.array([r['dependence_group'] for r in target_rows])
            assert array['y'].tolist() == y.tolist() and array['groups'].tolist() == groups.tolist()
            inventory = sorted(set(groups))
            lookup = {g: i for i, g in enumerate(inventory)}
            group_indices = np.array([lookup[g] for g in groups])
            counts = collections.Counter(groups)
            base = np.array([1 / counts[g] for g in groups])
            seed = int(hashlib.sha256(('20261024|v7-name-holdout|' + name).encode()).hexdigest()[:16], 16)
            draws = np.random.default_rng(seed).multinomial(200, np.repeat(1 / 200, 200), size=1000)
            saved_draws = np.load(output / (short + '__group_draws.npz'))
            assert saved_draws['groups'].tolist() == inventory
            assert np.array_equal(draws, saved_draws['counts']) and str(seed) == str(saved_draws['seed'])
            weights = base[None, :] * draws[:, group_indices]
            for k, identifier in enumerate(array['system_ids']):
                identifier = str(identifier)
                model = next(m for m in models if m['case_id'] == identifier)
                bundle = joblib.load(HERE / 'models' / identifier / 'head.joblib')
                target_indices = np.array([index[row_id] for row_id in target['row_ids']])
                x = features[model['encoder'], model['view']][target_indices]
                score = bundle['classifier'].predict_proba(bundle['scaler'].transform(x))[:, 1]
                max_refit_diff = max(max_refit_diff, close(score, array['score'][k], 'target_score_replay'))
                assert bundle['threshold'] == array['thresholds'][k]
                records = score_lookup[identifier]
                assert [r['row_id'] for r in records] == target['row_ids']
                for row, truth, probability in zip(records, target_rows, score):
                    assert row['dependence_group'] == truth['dependence_group'] and row['original_syndrome'] == truth['original_syndrome']
                    assert int(row['target']) == truth['target'] and int(row['prediction']) == int(probability >= bundle['threshold'])
                    assert float(row['score']) == probability and float(row['threshold']) == bundle['threshold']
                record_scores += len(records)
                point = independent_metrics(y, score, bundle['threshold'], base)[0]
                boot = independent_metrics(y, score, bundle['threshold'], weights)
                full_results[name, model['seed'], model['encoder'], model['view'], model['arm']] = (point, boot)
                max_metric_diff = max(max_metric_diff, close(point, array['point'][k], 'point_npz'),
                                      close(boot, array['bootstrap'][k], 'bootstrap_npz'))
                point_cells += len(METRICS)
                bootstrap_cells += boot.size
                for j, metric in enumerate(METRICS):
                    close(float(point_lookup[identifier][metric]), point[j], 'point_csv')
                    entry = interval_lookup[identifier, metric]
                    valid = boot[:, j][np.isfinite(boot[:, j])]
                    assert int(entry['valid_draws']) == len(valid)
                    if len(valid) >= 800:
                        close([float(entry['ci_low']), float(entry['ci_high'])], np.quantile(valid, [.025, .975]), 'point_CI')
                    else:
                        assert entry['ci_low'] == entry['ci_high'] == ''
                    ci_cells += 2
            print(f'INDEPENDENT METRICS {name}: all24models/all1000draws verified', flush=True)
    for name in NAMES:
        for seed in SEEDS:
            for encoder in ['mmbert', 'macbert']:
                for view in ['full_right', 'exam']:
                    seen, sb = full_results[name, seed, encoder, view, 'seen']
                    unseen, ub = full_results[name, seed, encoder, view, 'unseen']
                    point_delta, bootstrap_delta = seen - unseen, sb - ub
                    record = paired_lookup[name, seed, encoder, view]
                    for j, metric in enumerate(METRICS):
                        close(float(record[metric]), point_delta[j], 'contrast_point')
                        entry = paired_ci_lookup[name, seed, encoder, view, metric]
                        good = bootstrap_delta[:, j][np.isfinite(bootstrap_delta[:, j])]
                        assert int(entry['valid_draws']) == len(good)
                        close([float(entry['ci_low']), float(entry['ci_high'])], np.quantile(good, [.025, .975]), 'paired_CI')
                        contrast_cells += 1
                        ci_cells += 2
    for record in allocation:
        name, encoder, view, metric = [record[k] for k in ['held_name', 'encoder', 'view', 'metric']]
        j = METRICS.index(metric)
        seen = np.array([full_results[name, s, encoder, view, 'seen'][0][j] for s in SEEDS])
        unseen = np.array([full_results[name, s, encoder, view, 'unseen'][0][j] for s in SEEDS])
        for key, value in [('seen_mean', seen.mean()), ('seen_SD', seen.std(ddof=1)),
                           ('unseen_mean', unseen.mean()), ('unseen_SD', unseen.std(ddof=1)),
                           ('paired_delta_mean', (seen - unseen).mean()), ('paired_delta_SD', (seen - unseen).std(ddof=1))]:
            close(float(record[key]), value, 'allocation_summary')
    assert len(points) == 48 and len(paired) == 24 and len(intervals) == 288 and len(paired_ci) == 144 and len(allocation) == 48
    summary = readj(output / 'RESULTS_SUMMARY.json')
    checks = {'models': 48, 'paired_contrasts': 24, 'record_scores': record_scores,
              'target_interval_rows': 288, 'contrast_interval_rows': 144, 'allocation_summary_rows': 48,
              'seen_AUROC_larger_point_pairs': sum(float(r['AUROC']) > 1e-12 for r in paired),
              'seen_AUROC_smaller_point_pairs': sum(float(r['AUROC']) < -1e-12 for r in paired),
              'seen_BER_smaller_point_pairs': sum(float(r['BER']) < -1e-12 for r in paired),
              'seen_BER_larger_point_pairs': sum(float(r['BER']) > 1e-12 for r in paired),
              'both_AUROC_larger_BER_smaller_point_pairs': sum(float(r['AUROC']) > 1e-12 and float(r['BER']) < -1e-12 for r in paired)}
    assert all(summary[key] == value for key, value in checks.items())
    writej(HERE / 'INDEPENDENT_VERIFICATION.json', {
        'status': 'PASS', 'partition_cases_independently_rebuilt': 6, 'source_models_independently_refit': 48,
        'all_source_thresholds_independently_reselected': 48, 'source_D_gate_unused': True,
        'target_record_scores_replayed': record_scores, 'target_point_metric_cells': point_cells,
        'target_bootstrap_metric_cells': bootstrap_cells, 'paired_contrast_metric_cells': contrast_cells,
        'CI_endpoint_cells_checked': ci_cells, 'allocation_summary_value_cells': len(allocation) * 6,
        'max_source_refit_or_target_replay_abs_difference': max_refit_diff,
        'max_independent_metric_abs_difference': max_metric_diff,
        'all_old_targets_previously_seen': True, 'clinical_reviewers': 0,
        'protocol_sha256': sha(HERE / 'PROTOCOL.json'), 'code_sha256': sha(HERE / 'run_name_holdout.py'),
        'verifier_sha256': sha(Path(__file__)), 'source_policy_lock_sha256': sha(HERE / 'SOURCE_POLICY_LOCK.json'),
        'results_summary_sha256': sha(output / 'RESULTS_SUMMARY.json'), 'verified_summary': checks})
    print('PASS: partitions, all48 independent CPU refits, all target records, all1000draws, contrasts/CIs verified.', flush=True)


if __name__ == '__main__':
    verify()
