"""Locked staged same-disease, exact-original-name source-exposure experiment.

Stages are deliberately separate: lock -> fit-source -> evaluate-target.
No target feature is transformed or scored during fit-source.
"""
from pathlib import Path
import argparse
import collections
import csv
import datetime
import hashlib
import importlib.metadata
import json
import platform
import sys
import warnings

sys.dont_write_bytecode = True
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'PDS_Q1_strengthening_20261023'))
from analysis_common import (COHORT_SHA, FixedScoreMetrics, balanced_training_weights,
                             dev_threshold, group_weights, load_data, sha, writej)

METRICS = ['AUROC', 'BER', 'positive_correct_yield', 'other_name_correct_yield', 'AP', 'macro_F1']
ENCODERS = ['mmbert', 'macbert']
VIEWS = ['full_right', 'exam']


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def readj(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_csv(path, records):
    assert records
    with Path(path).open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def case_id(name, seed, encoder, view, arm):
    short = {'痰湿中阻证': 'zhongzu', '痰湿蒙窍证': 'mengqiao'}[name]
    return f'{short}__{seed}__{encoder}__{view}__{arm}'


def lock_paths():
    return [HERE / name for name in ['PROTOCOL.json', 'PARTITIONS.json', 'FEATURE_INPUT_AUDIT.json',
                                     'prepare_support_proposal.py', 'run_name_holdout.py',
                                     'verify_name_holdout.py', 'INPUT_HASHES.json']]


def verify_lock():
    lock = readj(HERE / 'PROTOCOL_LOCK.json')
    for record in lock['locked_files']:
        assert sha(record['path']) == record['sha256'], record['path']
    for record in readj(HERE / 'INPUT_HASHES.json'):
        assert sha(record['path']) == record['sha256'], record['path']
    return lock


def load_checked_partitions(rows):
    """Validate locked support inventories; does not compute any prediction."""
    partitions = readj(HERE / 'PARTITIONS.json')['cases']
    grouped = collections.defaultdict(list)
    for row in rows:
        grouped[row['dependence_group']].append(row)
    targets = {}
    for part in partitions:
        target = part['target']
        target_groups = target['positive_groups'] + target['negative_groups']
        assert len(target['positive_groups']) == 40 and len(target['negative_groups']) == 160
        assert len(set(target_groups)) == 200
        targets.setdefault(part['held_name'], target)
        assert targets[part['held_name']] == target
        specifications = [target] + [spec for roles in part['arms'].values() for spec in roles.values()]
        for spec in specifications:
            groups = spec['positive_groups'] + spec['negative_groups']
            actual = [row for group in groups for row in grouped[group]]
            assert sorted(row['row_id'] for row in actual) == spec['row_ids']
            assert all(row['domain'] == 'vertigo_records' and row['source_disease_code'] == 'BNG070'
                       and row['source_disease_name'] == '眩晕病' for row in actual)
            assert all(len({row['original_syndrome'] for row in grouped[group]}) == 1 for group in groups)
        for arm, roles in part['arms'].items():
            role_groups = [set(target_groups)]
            for role, count in [('train', 80), ('D_select', 20), ('D_gate', 20)]:
                spec = roles[role]
                assert len(spec['positive_groups']) == len(spec['negative_groups']) == count
                assert all(len(grouped[group]) == 1 for group in spec['groups'])
                assert all(grouped[group][0]['target'] == 1 for group in spec['positive_groups'])
                assert all(grouped[group][0]['target'] == 0 for group in spec['negative_groups'])
                if arm == 'unseen':
                    assert all(grouped[group][0]['original_syndrome'] != part['held_name'] for group in spec['groups'])
                role_groups.append(set(spec['groups']))
            assert all(not role_groups[i] & role_groups[j] for i in range(4) for j in range(i))
    assert len(partitions) == 6 and len(targets) == 2
    return partitions


def lock():
    assert not (HERE / 'PROTOCOL_LOCK.json').exists(), 'Do not overwrite a lock.'
    assert not (HERE / 'models').exists() and not (HERE / 'results').exists()
    review = readj(HERE / 'ROOT_CODE_REVIEW.json')
    assert review['status'] == 'APPROVED_FOR_LOCK_AND_RUN'
    for item in review['reviewed_files']:
        assert sha(item['path']) == item['sha256'], item['path']
    files = [{'path': str(path), 'sha256': sha(path)} for path in lock_paths()]
    inputs = readj(HERE / 'INPUT_HASHES.json')
    for record in inputs:
        assert sha(record['path']) == record['sha256']
    writej(HERE / 'PROTOCOL_LOCK.json', {
        'status': 'LOCKED_BEFORE_NEW_FITS_AND_TARGET_OUTCOMES', 'created_utc': utc_now(),
        'locked_files': files, 'root_code_review_sha256': sha(HERE / 'ROOT_CODE_REVIEW.json'),
        'input_files': len(inputs), 'all_old_targets_previously_seen': True,
        'preregistration': False, 'environment': {
            'python': platform.python_version(), 'platform': platform.platform(),
            **{name: importlib.metadata.version(name) for name in ['numpy', 'scikit-learn', 'scipy', 'joblib']}}})
    print('Protocol, code, partitions, and inputs locked before fitting.', flush=True)


def source_fit():
    verify_lock()
    destination = HERE / 'models'
    assert not destination.exists(), 'A source-fit attempt exists; preserve it and review before any retry.'
    rows = load_data()
    partitions = load_checked_partitions(rows)
    index = {row['row_id']: i for i, row in enumerate(rows)}
    features = {(encoder, view): np.load(ROOT / 'PDS_Q1_strengthening_20261023/encoder_controls' /
                  encoder / f'features_{view}.npy', mmap_mode='r') for encoder in ENCODERS for view in VIEWS}
    destination.mkdir()
    models = []
    with threadpool_limits(limits=2):
        for part in partitions:
            name, seed = part['held_name'], part['seed']
            for encoder in ENCODERS:
                for view in VIEWS:
                    for arm in ['seen', 'unseen']:
                        roles = part['arms'][arm]
                        train_ids, select_ids = roles['train']['row_ids'], roles['D_select']['row_ids']
                        train_idx = np.array([index[row_id] for row_id in train_ids])
                        select_idx = np.array([index[row_id] for row_id in select_ids])
                        train = [rows[i] for i in train_idx]
                        select = [rows[i] for i in select_idx]
                        y = np.array([row['target'] for row in train])
                        ys = np.array([row['target'] for row in select])
                        scaler = StandardScaler().fit(features[encoder, view][train_idx], sample_weight=group_weights(train))
                        head = LogisticRegression(C=1., solver='liblinear', max_iter=1500, random_state=20261023)
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter('always')
                            head.fit(scaler.transform(features[encoder, view][train_idx]), y,
                                     sample_weight=balanced_training_weights(train))
                        select_score = head.predict_proba(scaler.transform(features[encoder, view][select_idx]))[:, 1]
                        threshold = dev_threshold(ys, select_score, group_weights(select))
                        identifier = case_id(name, seed, encoder, view, arm)
                        folder = destination / identifier
                        folder.mkdir()
                        model_path = folder / 'head.joblib'
                        joblib.dump({'scaler': scaler, 'classifier': head, 'threshold': threshold,
                                     'cohort_sha256': COHORT_SHA, 'case_id': identifier}, model_path, compress=3)
                        np.savez_compressed(folder / 'source_D_select.npz', row_ids=np.array(select_ids),
                                            y=ys, score=select_score, threshold=threshold)
                        metadata = {'case_id': identifier, 'held_name': name, 'seed': seed,
                                    'encoder': encoder, 'view': view, 'arm': arm,
                                    'train_row_ids': train_ids, 'D_select_row_ids': select_ids,
                                    'reserved_unused_D_gate_row_ids': roles['D_gate']['row_ids'],
                                    'train_records': len(train), 'D_select_records': len(select),
                                    'source_threshold': threshold, 'n_iter': head.n_iter_.tolist(),
                                    'warnings': [str(item.message) for item in caught],
                                    'train_feature_sha256': sha(ROOT / 'PDS_Q1_strengthening_20261023/encoder_controls' /
                                                                  encoder / f'features_{view}.npy'),
                                    'source_only': True, 'target_scored': False,
                                    'reserved_D_gate_used_in_fit_threshold_or_any_gate': False}
                        writej(folder / 'metadata.json', metadata)
                        models.append({key: metadata[key] for key in ['case_id', 'held_name', 'seed', 'encoder', 'view', 'arm']})
                        print(f'SOURCE {len(models)}/48 {identifier}', flush=True)
    assert len(models) == 48
    files = sorted(path for path in destination.rglob('*') if path.is_file())
    writej(HERE / 'SOURCE_POLICY_LOCK.json', {
        'status': '48_SOURCE_MODELS_AND_THRESHOLDS_LOCKED_BEFORE_TARGET_SCORING',
        'created_utc': utc_now(), 'protocol_lock_sha256': sha(HERE / 'PROTOCOL_LOCK.json'),
        'models': models, 'files': [{'path': str(p), 'sha256': sha(p)} for p in files],
        'reserved_D_gate_unused': True, 'target_predictions_so_far': 0})
    print('48 source models and thresholds locked; evaluate-target is a separate stage.', flush=True)


def metrics(y, score, threshold, weight):
    values = FixedScoreMetrics(y, score, threshold)(weight)
    recall, specificity = values['PDS_recall'], values['specificity']
    error = .5 * (2 - recall - specificity) if recall is not None and specificity is not None else np.nan
    return np.array([values['AUROC'], error, recall, specificity,
                     values['AP'], values['macro_F1']], dtype=float)


def percentile(values):
    good = values[np.isfinite(values)]
    return {'valid_draws': len(good), 'ci_low': float(np.quantile(good, .025)) if len(good) >= 800 else None,
            'ci_high': float(np.quantile(good, .975)) if len(good) >= 800 else None}


def evaluate_target():
    verify_lock()
    source_lock = readj(HERE / 'SOURCE_POLICY_LOCK.json')
    assert source_lock['protocol_lock_sha256'] == sha(HERE / 'PROTOCOL_LOCK.json')
    for record in source_lock['files']:
        assert sha(record['path']) == record['sha256'], record['path']
    output = HERE / 'results'
    assert not output.exists(), 'An evaluation attempt exists; do not overwrite it.'
    output.mkdir()
    rows = load_data()
    index = {r['row_id']: i for i, r in enumerate(rows)}
    features = {(encoder, view): np.load(ROOT / 'PDS_Q1_strengthening_20261023/encoder_controls' /
                  encoder / f'features_{view}.npy', mmap_mode='r') for encoder in ENCODERS for view in VIEWS}
    partitions = load_checked_partitions(rows)
    unique_targets = {part['held_name']: part['target'] for part in partitions}
    points, prediction_records, point_intervals, contrast_records, contrast_intervals = [], [], [], [], []
    bootstrap_provenance = []
    result_by_key = {}
    for name, target in unique_targets.items():
        ids = target['row_ids']
        indices = np.array([index[row_id] for row_id in ids])
        records = [rows[i] for i in indices]
        y = np.array([r['target'] for r in records])
        record_groups = np.array([r['dependence_group'] for r in records])
        groups = np.array(sorted(set(record_groups)))
        lookup = {g: i for i, g in enumerate(groups)}
        group_index = np.array([lookup[g] for g in record_groups])
        base_weight = group_weights(records)
        seed = int(hashlib.sha256(('20261024|v7-name-holdout|' + name).encode()).hexdigest()[:16], 16)
        draw_counts = np.random.default_rng(seed).multinomial(len(groups), np.repeat(1 / len(groups), len(groups)), size=1000)
        short = {'痰湿中阻证': 'zhongzu', '痰湿蒙窍证': 'mengqiao'}[name]
        draw_path = output / (short + '__group_draws.npz')
        np.savez_compressed(draw_path, groups=groups, counts=draw_counts, seed=np.array(str(seed)))
        bootstrap_provenance.append({'held_name': name, 'seed_decimal': str(seed), 'draws': 1000,
                                     'groups': len(groups), 'path': str(draw_path), 'sha256': sha(draw_path)})
        matching = [item for item in source_lock['models'] if item['held_name'] == name]
        system_ids, bootstrap_values, scores, thresholds, point_values = [], [], [], [], []
        for model in matching:
            identifier = model['case_id']
            bundle = joblib.load(HERE / 'models' / identifier / 'head.joblib')
            x = features[model['encoder'], model['view']][indices]
            score = bundle['classifier'].predict_proba(bundle['scaler'].transform(x))[:, 1]
            threshold = bundle['threshold']
            point = metrics(y, score, threshold, base_weight)
            boot = np.array([metrics(y, score, threshold, base_weight * counts[group_index]) for counts in draw_counts])
            system_ids.append(identifier)
            bootstrap_values.append(boot)
            scores.append(score)
            thresholds.append(threshold)
            point_values.append(point)
            point_record = {**model, 'target_records': len(records), 'target_groups': len(groups),
                            'positive_groups': len(target['positive_groups']), 'other_name_groups': len(target['negative_groups']),
                            'threshold': threshold, **dict(zip(METRICS, point.tolist()))}
            points.append(point_record)
            result_by_key[name, model['seed'], model['encoder'], model['view'], model['arm']] = (point, boot)
            for metric, values in zip(METRICS, boot.T):
                point_intervals.append({**model, 'metric': metric, **percentile(values)})
            for row, probability in zip(records, score):
                prediction_records.append({**model, 'row_id': row['row_id'], 'dependence_group': row['dependence_group'],
                                           'original_syndrome': row['original_syndrome'], 'target': row['target'],
                                           'score': float(probability), 'threshold': threshold,
                                           'prediction': int(probability >= threshold)})
            print(f'TARGET {len(points)}/48 {identifier}', flush=True)
        np.savez_compressed(output / (short + '__target_arrays.npz'), system_ids=np.array(system_ids),
                            row_ids=np.array(ids), groups=record_groups, y=y, score=np.array(scores),
                            thresholds=np.array(thresholds), point=np.array(point_values),
                            bootstrap=np.array(bootstrap_values), metrics=np.array(METRICS))
    for name in unique_targets:
        for seed in [20261024, 20261025, 20261026]:
            for encoder in ENCODERS:
                for view in VIEWS:
                    seen, seen_boot = result_by_key[name, seed, encoder, view, 'seen']
                    unseen, unseen_boot = result_by_key[name, seed, encoder, view, 'unseen']
                    delta = seen - unseen
                    keys = {'held_name': name, 'seed': seed, 'encoder': encoder, 'view': view,
                            'contrast': 'seen_minus_unseen'}
                    contrast_records.append({**keys, **dict(zip(METRICS, delta.tolist()))})
                    for metric, values in zip(METRICS, (seen_boot - unseen_boot).T):
                        contrast_intervals.append({**keys, 'metric': metric, **percentile(values)})
    allocation_summaries = []
    for name in unique_targets:
        for encoder in ENCODERS:
            for view in VIEWS:
                seen = np.array([result_by_key[name, seed, encoder, view, 'seen'][0] for seed in [20261024, 20261025, 20261026]])
                unseen = np.array([result_by_key[name, seed, encoder, view, 'unseen'][0] for seed in [20261024, 20261025, 20261026]])
                for j, metric in enumerate(METRICS):
                    allocation_summaries.append({'held_name': name, 'encoder': encoder, 'view': view, 'metric': metric,
                                                  'source_allocations': 3, 'seen_mean': float(seen[:, j].mean()),
                                                  'seen_SD': float(seen[:, j].std(ddof=1)),
                                                  'unseen_mean': float(unseen[:, j].mean()),
                                                  'unseen_SD': float(unseen[:, j].std(ddof=1)),
                                                  'paired_delta_mean': float((seen[:, j] - unseen[:, j]).mean()),
                                                  'paired_delta_SD': float((seen[:, j] - unseen[:, j]).std(ddof=1))})
    write_csv(output / 'target_metrics.csv', points)
    write_csv(output / 'target_scores.csv', prediction_records)
    write_csv(output / 'target_conditional_intervals.csv', point_intervals)
    write_csv(output / 'paired_seen_minus_unseen.csv', contrast_records)
    write_csv(output / 'paired_conditional_intervals.csv', contrast_intervals)
    write_csv(output / 'source_allocation_descriptive_summary.csv', allocation_summaries)
    writej(output / 'BOOTSTRAP_PROVENANCE.json', bootstrap_provenance)
    writej(output / 'RESULTS_SUMMARY.json', {
        'status': 'COMPUTED_PENDING_INDEPENDENT_VERIFICATION', 'created_utc': utc_now(),
        'models': len(points), 'paired_contrasts': len(contrast_records), 'record_scores': len(prediction_records),
        'target_interval_rows': len(point_intervals), 'contrast_interval_rows': len(contrast_intervals),
        'allocation_summary_rows': len(allocation_summaries),
        'seen_AUROC_larger_point_pairs': sum(row['AUROC'] > 1e-12 for row in contrast_records),
        'seen_AUROC_smaller_point_pairs': sum(row['AUROC'] < -1e-12 for row in contrast_records),
        'seen_BER_smaller_point_pairs': sum(row['BER'] < -1e-12 for row in contrast_records),
        'seen_BER_larger_point_pairs': sum(row['BER'] > 1e-12 for row in contrast_records),
        'both_AUROC_larger_BER_smaller_point_pairs': sum(row['AUROC'] > 1e-12 and row['BER'] < -1e-12 for row in contrast_records),
        'reserved_D_gate_unused': True, 'new_deep_fits': 0, 'new_encoder_forwards': 0,
        'source_policy_lock_sha256': sha(HERE / 'SOURCE_POLICY_LOCK.json'),
        'interpretation': 'Exploratory restricted same-recorded-disease replacement contrast; not causal, clinical validation, or pretraining-unseen evidence.'})
    print('All 48 targets and 24 paired contrasts computed; independent verification still required.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['lock', 'fit-source', 'evaluate-target'])
    args = parser.parse_args()
    {'lock': lock, 'fit-source': source_fit, 'evaluate-target': evaluate_target}[args.stage]()
