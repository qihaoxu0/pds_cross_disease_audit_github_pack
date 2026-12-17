"""Matched frozen-encoder input controls. No target adaptation or old-output writes."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import sys
import time
import warnings

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
ROOT = WORK.parent
sys.path.insert(0, str(WORK))
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['HF_HUB_OFFLINE'] = '1'
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import joblib
from analysis_common import (BASE, COHORT_SHA, FixedScoreMetrics, balanced_training_weights,
    dev_threshold, group_bootstrap, group_weights, load_data, readj, scenarios, sha, writej)
from input_coverage.coverage_control import detection_preserved_full

VIEWS = ['full_right', 'exam', 'full_exam_preserved']
THREADS, BATCH, MAXLEN = 4, 8, 512


def lock_protocol():
    protocol_path = HERE / 'protocol.json'
    if protocol_path.exists():
        protocol = readj(protocol_path)
        assert protocol['coverage_control_sha256'] == sha(WORK / 'input_coverage/coverage_control.py')
        return protocol
    model_meta = readj(WORK / 'model_admission/macbert_official_metadata.json')
    protocol = {
        'date_local': '2026-10-23',
        'status': 'fixed before new frozen-encoder predictions; exploratory after old target results',
        'dataset_sha256': COHORT_SHA,
        'models': {
            'mmbert': {'model_id': 'jhu-clsp/mmBERT-small', 'revision': 'abc32620dd4f6ab06f5fbe905dc25f310618e09f'},
            'macbert': {'model_id': 'hfl/chinese-macbert-base', 'revision': model_meta['sha']},
        },
        'encoder_trainable_parameters': 0,
        'model_representations': 'Frozen pretrained encoders, not historical fine-tuned checkpoints',
        'views': VIEWS,
        'max_length_including_special_tokens': MAXLEN,
        'coverage_control_sha256': sha(WORK / 'input_coverage/coverage_control.py'),
        'preservation_rule': 'Original-order background prefix plus unchanged detection, re-tokenized as one string; unchanged if full input already fits. Tokenizer-specific standalone representable detection characters must remain visible.',
        'pooling': 'Mean nonpadding/nonspecial final hidden states, per-record L2 norm; empty-field fallback all attended states.',
        'scaler': 'Source-training dependence-group-weighted mean and variance; no dev/test fitting',
        'classifier': {'name': 'LogisticRegression', 'C': 1., 'solver': 'liblinear', 'max_iter': 1500, 'random_state': 20261023},
        'training_weights': 'Group-total1 then globally class balanced and record-mean1',
        'threshold': 'Source-dev group-weighted macroF1 on101 quantiles plus above max; ties nearest median',
        'hyperparameter_search': False,
        'conditions': [item[0] for item in scenarios(load_data())],
        'planned_LR_fits': 24,
        'planned_encoder_finetuning_fits': 0,
        'inference': {'device': 'cpu', 'dtype': 'float32', 'threads': THREADS, 'batch': BATCH, 'length_sorted': True},
        'bootstrap': {'replicates': 1000, 'unit': 'dependence group', 'source_heads_and_encoders_fixed': True, 'seed': 20261023},
        'contrasts': ['exam-minus-full_right', 'full_exam_preserved-minus-full_right'],
        'all_comparisons_exploratory': True,
        'external_labels_not_used_for_any_selection': True,
        'no_claims': ['new architecture', 'clinical PDS diagnosis', 'independent patient identities', 'end-to-end cross-encoder replication', 'pretraining overlap absent'],
    }
    writej(protocol_path, protocol)
    writej(HERE / 'protocol_lock.json', {'sha256': sha(protocol_path), 'before_first_new_feature_inference_or_LR_fit': True})
    return protocol


def progress(**values):
    values.update({'pid': os.getpid(), 'device': 'cpu'})
    writej(HERE / 'progress.json', values)
    print(json.dumps(values), flush=True)


def load_encoder(model_name):
    if model_name == 'mmbert':
        directory = BASE / 'mmBERT_admission/model'
        kwargs = {'reference_compile': False}
    else:
        directory = WORK / 'model_admission/macbert_model'
        if not (WORK / 'model_admission/macbert_source_admission.json').exists():
            raise RuntimeError('Official Chinese encoder download/admission not complete')
        kwargs = {'add_pooling_layer': False}
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    model, loading = AutoModel.from_pretrained(directory, local_files_only=True, trust_remote_code=False,
        use_safetensors=(directory / 'model.safetensors').exists(), weights_only=True,
        attn_implementation='sdpa', dtype=torch.float32, output_loading_info=True, **kwargs)
    assert not loading.get('missing_keys') and not loading.get('mismatched_keys'), loading
    model.eval().requires_grad_(False)
    return directory, tokenizer, model, loading


def encode_batch(model, tokenizer, encodings, indices):
    batch = tokenizer.pad({key: [encodings[key][i] for i in indices] for key in ['input_ids', 'attention_mask']},
                          padding=True, return_tensors='pt')
    with torch.inference_mode():
        hidden = model(**batch).last_hidden_state
        mask = batch['attention_mask'].bool()
        for special in tokenizer.all_special_ids:
            mask &= batch['input_ids'] != special
        empty = ~mask.any(dim=1)
        mask[empty] = batch['attention_mask'][empty].bool()
        mean = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1).clamp_min(1).unsqueeze(-1)
        mean = torch.nn.functional.normalize(mean, dim=1)
    return mean.cpu().numpy().astype(np.float32)


def features(model_name, rows, protocol):
    folder = HERE / model_name
    folder.mkdir(parents=True, exist_ok=True)
    directory, tokenizer, model, loading = load_encoder(model_name)
    writej(folder / 'loading.json', {'loading': loading, 'parameters': sum(p.numel() for p in model.parameters()),
                                  'trainable_parameters': 0, 'model_directory': str(directory.relative_to(ROOT))})
    caches = {}
    full = tokenizer([r['text'] for r in rows], padding=False, truncation=True, max_length=MAXLEN)
    for view in VIEWS:
        started = time.perf_counter()
        audit = []
        if view == 'full_right':
            enc = full
        elif view == 'exam':
            enc = tokenizer([r['exam'] for r in rows], padding=False, truncation=True, max_length=MAXLEN)
        else:
            enc = {'input_ids': [], 'attention_mask': []}
            for row in rows:
                _, encoded, item = detection_preserved_full(tokenizer, row['text'], row['exam'], MAXLEN)
                for key in enc:
                    enc[key].append(encoded[key])
                audit.append({'row_id': row['row_id'], **item})
            writej(folder / 'preserved_input_audit.json', {'rows': audit, 'contains_individual_text': False})
        key = {'cohort_sha256': COHORT_SHA, 'model_revision': protocol['models'][model_name]['revision'],
               'view': view, 'coverage_control_sha256': protocol['coverage_control_sha256'],
               'row_order_sha256': hashlib.sha256('\n'.join(r['row_id'] for r in rows).encode()).hexdigest(),
               'token_ids_sha256': hashlib.sha256(json.dumps(enc['input_ids'], separators=(',', ':')).encode()).hexdigest()}
        path = folder / ('features_' + view + '.npy')
        meta_path = folder / ('features_' + view + '_metadata.json')
        if path.exists():
            assert readj(meta_path) == key
            array = np.lib.format.open_memmap(path, mode='r+')
        else:
            writej(meta_path, key)
            array = np.lib.format.open_memmap(path, mode='w+', dtype='float32', shape=(len(rows), model.config.hidden_size))
            array[:] = np.nan
        reused = []
        if view == 'full_exam_preserved':
            reused = [i for i in range(len(rows)) if enc['input_ids'][i] == full['input_ids'][i]]
            array[reused] = caches['full_right'][reused]
        remaining = np.flatnonzero(~np.isfinite(array).all(axis=1)).tolist()
        remaining.sort(key=lambda i: len(enc['input_ids'][i]))
        initial_done = len(rows) - len(remaining)
        last = started
        for start in range(0, len(remaining), BATCH):
            indices = remaining[start:start + BATCH]
            array[indices] = encode_batch(model, tokenizer, enc, indices)
            if time.perf_counter() - last >= 20 or start + BATCH >= len(remaining):
                array.flush()
                progress(stage='encoding', model=model_name, view=view,
                         done=initial_done + min(start + BATCH, len(remaining)), total=len(rows),
                         reused_identical_full_features=len(reused), seconds=round(time.perf_counter()-started, 1))
                last = time.perf_counter()
        array.flush()
        assert np.isfinite(array).all()
        caches[view] = np.array(array)
        writej(folder / (view + '_encoding_summary.json'), {'records': len(rows), 'features_reused_from_identical_full': len(reused),
               'seconds_this_invocation': round(time.perf_counter()-started, 2), 'feature_sha256': sha(path)})
    del model
    return caches


def fit_heads(model_name, rows, caches):
    folder = HERE / model_name
    if (folder / 'results.json').exists():
        progress(stage='already_complete', model=model_name)
        return
    results, predictions, dev_predictions = [], [], []
    with threadpool_limits(limits=THREADS):
        for condition, tr, dv, te in scenarios(rows):
            train, dev, test = [[rows[i] for i in indices] for indices in [tr, dv, te]]
            y, yd, yt = [np.array([r['target'] for r in part]) for part in [train, dev, test]]
            wt, wd, we = [group_weights(part) for part in [train, dev, test]]
            systems = {}
            for view in VIEWS:
                scaler = StandardScaler().fit(caches[view][tr], sample_weight=wt)
                classifier = LogisticRegression(C=1., solver='liblinear', max_iter=1500, random_state=20261023)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    classifier.fit(scaler.transform(caches[view][tr]), y, sample_weight=balanced_training_weights(train))
                dev_score = classifier.predict_proba(scaler.transform(caches[view][dv]))[:, 1]
                threshold = dev_threshold(yd, dev_score, wd)
                score = classifier.predict_proba(scaler.transform(caches[view][te]))[:, 1]
                systems[view] = FixedScoreMetrics(yt, score, threshold)
                record = {'model': model_name, 'view': view, 'condition': condition, 'train_records': len(tr),
                    'dev_records': len(dv), 'test_records': len(te), 'threshold': threshold,
                    'source_dev': FixedScoreMetrics(yd, dev_score, threshold)(wd),
                    'group_balanced': systems[view](we), 'record_weighted': systems[view](np.ones(len(test))),
                    'training_warnings': [str(item.message) for item in caught]}
                results.append(record)
                for split_name, part, scores, weight, destination in [('test', test, score, we, predictions), ('source_dev', dev, dev_score, wd, dev_predictions)]:
                    for row, value, row_weight in zip(part, scores, weight):
                        destination.append({'model': model_name, 'view': view, 'condition': condition, 'split': split_name,
                            'row_id': row['row_id'], 'dependence_group': row['dependence_group'], 'target': row['target'],
                            'score': float(value), 'threshold': threshold, 'group_evaluation_weight': float(row_weight)})
                path = folder / condition
                path.mkdir(exist_ok=True)
                joblib.dump({'scaler': scaler, 'classifier': classifier, 'threshold': threshold,
                             'dataset_sha256': COHORT_SHA, 'model': model_name, 'view': view},
                            path / (view + '_head.joblib'), compress=3)
                progress(stage='LR_fit_complete', model=model_name, view=view, condition=condition, fits_completed=len(results))
            intervals, arrays = group_bootstrap(test, systems)
            contrasts = {}
            for view in ['exam', 'full_exam_preserved']:
                contrasts[view + '_minus_full_right'] = {}
                for metric in ['AUROC', 'AP', 'macro_F1', 'PDS_precision', 'PDS_recall', 'specificity']:
                    difference = np.array(arrays[view][metric]) - np.array(arrays['full_right'][metric])
                    valid = difference[np.isfinite(difference)]
                    contrasts[view + '_minus_full_right'][metric] = {'difference': systems[view](we)[metric] - systems['full_right'](we)[metric],
                        'conditional_percentile_95': np.quantile(valid, [.025, .975]).tolist() if len(valid) else None,
                        'valid_replicates': len(valid)}
            writej(folder / condition / 'conditional_intervals.json', {'fixed_source_and_heads': True, 'replicates': 1000,
                'group_unit_not_verified_patient': True, 'model_intervals': intervals, 'paired_contrasts': contrasts})
    for name, values in [('test_predictions.csv', predictions), ('source_dev_predictions.csv', dev_predictions)]:
        with (folder / name).open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0])); writer.writeheader(); writer.writerows(values)
    writej(folder / 'results.json', {'model': model_name, 'encoder_finetuning_fits': 0, 'LR_fits': len(results),
        'all_results_exploratory': True, 'results': results, 'protocol_sha256': sha(HERE / 'protocol.json')})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['mmbert', 'macbert'], required=True)
    args = parser.parse_args()
    HERE.mkdir(parents=True, exist_ok=True)
    protocol = lock_protocol()
    torch.set_num_threads(THREADS); torch.set_num_interop_threads(1); torch.manual_seed(20261023)
    rows = load_data()
    caches = features(args.model, rows, protocol)
    fit_heads(args.model, rows, caches)
    progress(stage='model_completed', model=args.model, fits_completed=12)


if __name__ == '__main__':
    main()
