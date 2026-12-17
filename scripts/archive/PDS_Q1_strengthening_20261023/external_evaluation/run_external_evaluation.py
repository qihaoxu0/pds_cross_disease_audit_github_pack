"""Evaluate preselected source models on the newly frozen public100-record check."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import sys

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
ROOT = WORK.parent
sys.path.insert(0, str(WORK))
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['HF_HUB_OFFLINE'] = '1'
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import joblib
from analysis_common import BASE, FixedScoreMetrics, group_bootstrap, group_weights, readj, sha, writej
from encoder_controls.run_encoder_controls import load_encoder, encode_batch
from input_coverage.coverage_control import detection_preserved_full

EXTERNAL = WORK / 'external_admission/MTCMB_MSDD_admitted_cohort.jsonl'
EXTERNAL_SHA = '204ced1f3616fb54bd05657016649f252d9d708f9ff12be1aa32330538e32110'


def load_rows():
    assert sha(EXTERNAL) == EXTERNAL_SHA
    rows = [json.loads(line) for line in EXTERNAL.read_text().splitlines() if line]
    assert len(rows) == 100 and sum(row['target'] for row in rows) == 17
    for row in rows:
        row['exam'] = row['exam_text']
    return rows


def lock():
    path = HERE / 'protocol.json'
    if path.exists():
        assert readj(HERE / 'protocol_lock.json')['sha256'] == sha(path)
        return readj(path)
    fine = {}
    for view, directory in [('full_right', 'mmBERT_finetune_v1'), ('exam', 'mmBERT_exam_finetune_v1')]:
        checkpoint = BASE / directory / 'internal_group_split/best_model.pt'
        result_path = BASE / directory / 'internal_group_split/result.json'
        result = readj(result_path)
        fine[view] = {'checkpoint': str(checkpoint.relative_to(ROOT)), 'checkpoint_sha256': sha(checkpoint),
            'source_result_sha256': sha(result_path), 'source_dev_threshold': result['threshold_fixed_on_source_dev'],
            'selected_epoch': result['selected_epoch'], 'seed': 20261021}
    protocol = {
        'date_local': '2026-10-23', 'status': 'locked before any classifier inference on new100-record cohort',
        'cohort_sha256': EXTERNAL_SHA, 'endpoint': 'Publisher original syndrome string contains 痰湿|湿痰',
        'evaluation_records': 100, 'positive_records': 17, 'dependence_groups': 100,
        'model_choice': 'Prespecified existing internal source-training20261021 full and exam checkpoints; no target seed/model selection',
        'primary_models': fine,
        'primary_metrics': ['AUROC', 'AP', 'PDS_recall', 'specificity', 'PDS_precision', 'macro_F1'],
        'primary_contrast': 'Fine-tuned examination minus full input, paired fixed-prediction difference; exploratory small cross-corpus check',
        'secondary_models': {'encoders': ['mmbert', 'macbert'], 'source_condition': 'internal_group_split',
            'views': ['full_right', 'exam', 'full_exam_preserved'],
            'heads': 'Prelocked same frozen-encoder meanpool plus source-only LR experiment; all six source heads, none selected on external performance'},
        'full_field_mapping': ['disease_case.主诉', 'disease_case.症状', 'disease_case.中医望闻切诊'],
        'exam_mapping': 'disease_case.中医望闻切诊',
        'target_fits': 0, 'target_calibration': False, 'target_threshold_selection': False,
        'uncertainty': {'unit': 'text dependence group, not verified patient', 'replicates': 1000,
            'seed': 20261023, 'method': 'paired percentile bootstrap with models/thresholds/source fixed',
            'does_not_cover': ['source training', 'pretraining contamination', 'clinical label validity', 'source independence uncertainty']},
        'all17_positive_labels_contain_new_subtype': '痰湿痹阻证',
        'source_provenance': 'Publisher documents retained CCL25 competition answers, random100 sampling and doctor review; not independent clinical readjudication here',
        'interpretation_limits': ['small positive denominator', 'publisher labels not unified clinical PDS gold standard',
            'cross-corpus and unseen-positive-subtype shifts coincide', 'no verified disjoint patients', 'some released disease labels incongruent with complaints'],
        'source_candidate_or_results_not_selected_by_new_model_scores': True,
        'no_exclusion_after_prediction': True,
    }
    HERE.mkdir(parents=True, exist_ok=True)
    writej(path, protocol)
    writej(HERE / 'protocol_lock.json', {'sha256': sha(path), 'before_classifier_inference': True,
                                       'cohort_sha256': EXTERNAL_SHA, 'script_sha256': sha(Path(__file__))})
    return protocol


def infer_fine(rows, protocol):
    output = HERE / 'fine_tuned_scores.npz'
    if output.exists():
        return
    directory = BASE / 'mmBERT_admission/model'
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    scores = {}
    for view, spec in protocol['primary_models'].items():
        checkpoint = ROOT / spec['checkpoint']
        assert sha(checkpoint) == spec['checkpoint_sha256']
        model = AutoModelForSequenceClassification.from_pretrained(directory, local_files_only=True,
            trust_remote_code=False, num_labels=2, use_safetensors=False, weights_only=True,
            reference_compile=False, attn_implementation='sdpa', dtype=torch.float32)
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
        model.eval().requires_grad_(False)
        enc = tokenizer([row['text'] if view == 'full_right' else row['exam'] for row in rows],
                        padding=False, truncation=True, max_length=512)
        values = np.zeros(len(rows))
        order = sorted(range(len(rows)), key=lambda i: len(enc['input_ids'][i]))
        with torch.inference_mode():
            for start in range(0, len(order), 8):
                ix = order[start:start + 8]
                batch = tokenizer.pad({key: [enc[key][i] for i in ix] for key in ['input_ids', 'attention_mask']}, padding=True, return_tensors='pt')
                values[ix] = torch.softmax(model(**batch).logits, dim=-1)[:, 1].cpu().numpy()
        assert np.isfinite(values).all()
        scores[view] = values
        del model
    np.savez(output, **scores)
    writej(HERE / 'fine_tuned_inference_record.json', {'cohort_sha256': EXTERNAL_SHA,
        'protocol_sha256': sha(HERE / 'protocol.json'), 'score_file_sha256': sha(output), 'source_fit': 0, 'target_fit': 0,
        'score_rows_each': 100, 'selected_on_external_outcomes': False})


def infer_frozen(rows, model_name):
    output = HERE / (model_name + '_frozen_scores.npz')
    if output.exists():
        return
    results_path = WORK / 'encoder_controls' / model_name / 'results.json'
    if not results_path.exists():
        raise RuntimeError('Source-only frozen-encoder controls not yet complete: ' + model_name)
    _, tokenizer, model, loading = load_encoder(model_name)
    scores = {}
    for view in ['full_right', 'exam', 'full_exam_preserved']:
        if view == 'full_exam_preserved':
            enc = {'input_ids': [], 'attention_mask': []}
            for row in rows:
                _, item, _ = detection_preserved_full(tokenizer, row['text'], row['exam'])
                for key in enc:
                    enc[key].append(item[key])
        else:
            enc = tokenizer([r['text'] if view == 'full_right' else r['exam'] for r in rows], padding=False, truncation=True, max_length=512)
        array = np.zeros((len(rows), model.config.hidden_size), dtype=np.float32)
        order = sorted(range(len(rows)), key=lambda i: len(enc['input_ids'][i]))
        for start in range(0, len(order), 8):
            ix = order[start:start + 8]
            array[ix] = encode_batch(model, tokenizer, enc, ix)
        artifact = WORK / 'encoder_controls' / model_name / 'internal_group_split' / (view + '_head.joblib')
        head = joblib.load(artifact)
        scores[view] = head['classifier'].predict_proba(head['scaler'].transform(array))[:, 1]
        np.save(HERE / (model_name + '_' + view + '_external_features.npy'), array)
    np.savez(output, **scores)
    writej(HERE / (model_name + '_frozen_inference_record.json'), {'cohort_sha256': EXTERNAL_SHA,
        'protocol_sha256': sha(HERE / 'protocol.json'), 'source_results_sha256': sha(results_path),
        'score_file_sha256': sha(output), 'encoder_load': loading, 'target_fits': 0})


def report(rows, protocol):
    fine = np.load(HERE / 'fine_tuned_scores.npz')
    records, systems, predictions = [], {}, []
    y = np.array([r['target'] for r in rows]); weight = group_weights(rows)
    for view, spec in protocol['primary_models'].items():
        name = 'fine_tuned_' + view
        systems[name] = FixedScoreMetrics(y, fine[view], spec['source_dev_threshold'])
        records.append({'name': name, 'role': 'primary', 'threshold': spec['source_dev_threshold'], 'group_balanced': systems[name](weight)})
    for model_name in ['mmbert', 'macbert']:
        path = HERE / (model_name + '_frozen_scores.npz')
        if not path.exists():
            continue
        values = np.load(path)
        for view in values.files:
            head = joblib.load(WORK / 'encoder_controls' / model_name / 'internal_group_split' / (view + '_head.joblib'))
            name = model_name + '_frozen_' + view
            systems[name] = FixedScoreMetrics(y, values[view], head['threshold'])
            records.append({'name': name, 'role': 'secondary', 'threshold': head['threshold'], 'group_balanced': systems[name](weight)})
    intervals, arrays = group_bootstrap(rows, systems)
    for record in records:
        name = record['name']
        record['conditional_intervals'] = intervals[name]
        for row, value, w in zip(rows, systems[name].score, weight):
            predictions.append({'method': name, 'row_id': row['row_id'], 'dependence_group': row['dependence_group'],
                'target': row['target'], 'score': float(value), 'threshold': record['threshold'], 'group_evaluation_weight': float(w)})
    contrasts = {}
    for key in ['AUROC', 'AP', 'macro_F1', 'PDS_precision', 'PDS_recall', 'specificity']:
        diff = np.array(arrays['fine_tuned_exam'][key]) - np.array(arrays['fine_tuned_full_right'][key])
        finite = diff[np.isfinite(diff)]
        contrasts[key] = {'difference': systems['fine_tuned_exam'](weight)[key] - systems['fine_tuned_full_right'](weight)[key],
                         'conditional_percentile_95': np.quantile(finite, [.025, .975]).tolist(), 'valid_replicates': len(finite)}
    with (HERE / 'predictions.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(predictions[0])); writer.writeheader(); writer.writerows(predictions)
    value = {'status': 'all_eight_preselected_models_completed' if len(records) == 8 else 'primary_completed_secondary_pending',
        'source_cohort_sha256': '4109962f0869de404526b6d50671d520754900ac5fc2ade93119b4d5eee6b03d',
        'external_cohort_sha256': EXTERNAL_SHA, 'protocol_sha256': sha(HERE / 'protocol.json'),
        'records': 100, 'positive_records': 17, 'text_dependence_groups': 100,
        'source_or_target_fits': 0, 'new_clinical_adjudication': False, 'results': records,
        'primary_paired_exam_minus_full': contrasts,
        'interpretation': 'Small released-label cross-corpus check. All17 positives carry an unseen subtype; no independent clinical-PDS validation.'}
    writej(HERE / 'results.json', value)
    print(json.dumps({'status': value['status'], 'primary': records[:2]}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--stage', choices=['lock', 'primary', 'mmbert', 'macbert', 'report'], required=True)
    args = parser.parse_args(); HERE.mkdir(parents=True, exist_ok=True)
    protocol = lock()
    if args.stage == 'lock':
        print('EXTERNAL_PROTOCOL_LOCKED', sha(HERE / 'protocol.json')); return
    rows = load_rows()
    torch.set_num_threads(4); torch.set_num_interop_threads(1)
    if args.stage == 'primary': infer_fine(rows, protocol)
    elif args.stage in ['mmbert', 'macbert']: infer_frozen(rows, args.stage)
    if (HERE / 'fine_tuned_scores.npz').exists(): report(rows, protocol)


if __name__ == '__main__':
    main()
