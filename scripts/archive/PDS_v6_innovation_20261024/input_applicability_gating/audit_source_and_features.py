"""Read-only v6 feasibility audit. No new target scores, distances or metrics."""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import os
import sys
sys.dont_write_bytecode=True
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import numpy as np
import joblib

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OLD=ROOT/'PDS_Q1_strengthening_20261023'
V5=ROOT/'PDS_v5_robustness_20261024/source_policy_stability'
ENCODERS=['mmbert','macbert']
VIEWS=['full_right','exam']
CONDITIONS=['internal_group_split','holdout_cough_records','holdout_vertigo_records','holdout_wheeze_records']
COHORT=ROOT/'PDS_text_research_20261021/cohort.jsonl'
COHORT_SHA='4109962f0869de404526b6d50671d520754900ac5fc2ade93119b4d5eee6b03d'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def readj(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def readcsv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))
def writej(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def writecsv(path,rows):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def gatepart(group):return int(hashlib.sha256(f'20261024|gate-split|{group}'.encode()).hexdigest()[:16],16)%2


def scenarios(rows):
    result={}
    for condition in CONDITIONS:
        if condition=='internal_group_split':
            target=[i for i,r in enumerate(rows) if r['group_split']=='test']
            train=[i for i,r in enumerate(rows) if r['group_split']=='train']
            dev=[i for i,r in enumerate(rows) if r['group_split']=='dev']
        else:
            domain=condition.removeprefix('holdout_')
            target=[i for i,r in enumerate(rows) if r['domain']==domain]
            forbidden={rows[i]['dependence_group'] for i in target}
            source=[i for i,r in enumerate(rows) if r['domain']!=domain and r['dependence_group'] not in forbidden]
            train=[i for i in source if rows[i]['group_split']=='train']
            dev=[i for i in source if rows[i]['group_split']=='dev']
        used={rows[i]['dependence_group'] for i in train+dev+target}
        source_validation=[i for i,r in enumerate(rows) if r['group_split']=='test' and r['dependence_group'] not in used]
        result[condition]={'source_train':train,'D_select':[i for i in dev if gatepart(rows[i]['dependence_group'])==0],
                           'D_gate':[i for i in dev if gatepart(rows[i]['dependence_group'])==1],
                           'source_validation':source_validation,'target':target}
        group_sets=[{rows[i]['dependence_group'] for i in indices} for indices in result[condition].values()]
        assert all(not a&b for k,a in enumerate(group_sets) for b in group_sets[k+1:])
    return result


def summary(rows,indices):
    selected=[rows[i] for i in indices];groups=Counter(r['dependence_group'] for r in selected)
    y=np.array([r['target'] for r in selected]);w=np.array([1/groups[r['dependence_group']] for r in selected])
    return {'records':len(selected),'dependence_groups':len(groups),'positive_records':int(y.sum()),
            'other_records':int(len(y)-y.sum()),'positive_groups':len({r['dependence_group'] for r in selected if r['target']==1}),
            'other_groups':len({r['dependence_group'] for r in selected if r['target']==0}),
            'mixed_label_groups':sum(len({r['target'] for r in selected if r['dependence_group']==g})>1 for g in groups),
            'full_group_positive_weight':float(w[y==1].sum()) if len(y) else 0.,
            'full_group_other_weight':float(w[y==0].sum()) if len(y) else 0.}


def main():
    assert sha(COHORT)==COHORT_SHA
    rows=[json.loads(line) for line in COHORT.read_text().splitlines() if line]
    order=hashlib.sha256('\n'.join(r['row_id'] for r in rows).encode()).hexdigest()
    parts=scenarios(rows);manifest=[];roles=[];inputs=[COHORT,V5/'policies.json',V5/'policies_lock.json',V5/'source_dev_partition_manifest.csv',OLD/'encoder_controls/protocol.json']
    for condition,part in parts.items():
        for role,indices in part.items():
            roles.append({'condition':condition,'role':role,**summary(rows,indices)})
            for i in indices:
                r=rows[i];manifest.append({'condition':condition,'role':role,'cohort_index':i,'row_id':r['row_id'],
                    'dependence_group':r['dependence_group'],'target':r['target'],'domain':r['domain'],'original_syndrome':r['original_syndrome']})
    policies=readj(V5/'policies.json')['policies'];plock=readj(V5/'policies_lock.json')
    assert sha(V5/'policies.json')==plock['policies_sha256']
    v5membership=readcsv(V5/'source_dev_partition_manifest.csv')
    metadata=[];heads=[];source_score_errors=[]
    for encoder in ENCODERS:
        directory=OLD/'encoder_controls'/encoder
        devpath=directory/'source_dev_predictions.csv';devpred=readcsv(devpath);inputs.append(devpath)
        for condition,part in parts.items():
            expected={rows[i]['row_id']:('D_select' if gatepart(rows[i]['dependence_group'])==0 else 'D_gate') for i in part['D_select']+part['D_gate']}
            observed={r['row_id']:r['partition'] for r in v5membership if r['model']==encoder and r['condition']==condition and int(r['seed'])==20261024}
            assert expected==observed
        for view in VIEWS:
            path=directory/f'features_{view}.npy';metapath=directory/f'features_{view}_metadata.json';array=np.load(path,mmap_mode='r');meta=readj(metapath)
            inputs += [path,metapath]
            assert meta['cohort_sha256']==COHORT_SHA and meta['row_order_sha256']==order
            assert array.shape==(len(rows),384 if encoder=='mmbert' else 768) and array.dtype==np.float32
            reference=parts['internal_group_split']['source_train'];norms=np.linalg.norm(np.asarray(array[reference],dtype=np.float64),axis=1)
            assert np.isfinite(norms).all() and (norms>0).all() and np.max(np.abs(norms-1))<1e-5
            metadata.append({'encoder':encoder,'view':view,'shape':list(array.shape),'dtype':str(array.dtype),
                             'source_train_norm_min':float(norms.min()),'source_train_norm_max':float(norms.max()),
                             'feature_sha256':sha(path),'metadata_sha256':sha(metapath),**meta})
            external=OLD/'external_evaluation'/f'{encoder}_{view}_external_features.npy'
            ext=np.load(external,mmap_mode='r');assert ext.shape==(100,array.shape[1]) and ext.dtype==np.float32
            inputs.append(external);metadata[-1]['external_cached_features']={'shape':list(ext.shape),'dtype':str(ext.dtype),'sha256':sha(external),'new_external_distance_or_score_computed':False}
            for condition,part in parts.items():
                headpath=directory/condition/f'{view}_head.joblib';head=joblib.load(headpath);inputs.append(headpath)
                assert head['dataset_sha256']==COHORT_SHA and head['model']==encoder and head['view']==view
                assert head['classifier'].n_features_in_==array.shape[1] and head['scaler'].n_features_in_==array.shape[1]
                assert list(head['classifier'].classes_)==[0,1]
                available={r['row_id']:r for r in devpred if r['condition']==condition and r['view']==view}
                indices=part['D_select']+part['D_gate'];assert set(available)=={rows[i]['row_id'] for i in indices}
                scored=head['classifier'].predict_proba(head['scaler'].transform(array[indices]))[:,1]
                err=float(max(abs(float(available[rows[i]['row_id']]['score'])-v) for i,v in zip(indices,scored)))
                assert err<1e-12;source_score_errors.append(err)
                selected=[p for p in policies if p['model']==encoder and p['condition']==condition and p['seed']==20261024]
                thresholds={p['classification_thresholds']['full' if view=='full_right' else 'exam'] for p in selected};assert len(thresholds)==1
                heads.append({'encoder':encoder,'condition':condition,'view':view,'head_sha256':sha(headpath),
                    'source_dev_score_replay_max_abs_error':err,'legacy_full_dev_threshold':float(head['threshold']),
                    'fixed_v5_first_split_Dselect_threshold':next(iter(thresholds)),
                    'API':'head[classifier].predict_proba(head[scaler].transform(saved_raw_L2_features))[:,1]',
                    'no_new_classifier_fit':True})
    writecsv(HERE/'source_role_manifest.csv',manifest);writecsv(HERE/'source_role_counts.csv',roles)
    report={'status':'SOURCE_AND_FEATURE_FEASIBILITY_VERIFIED_NO_NEW_TARGET_RESULTS','endpoint':'痰湿|湿痰 original-name recognition, not clinical diagnosis',
        'cohort_records':len(rows),'cohort_sha256':COHORT_SHA,'cohort_row_order_sha256':order,'planned_base_systems':16,
        'encoders':ENCODERS,'views':VIEWS,'source_roles':roles,'feature_metadata':metadata,'fixed_heads':heads,
        'maximum_saved_source_dev_score_replay_error':max(source_score_errors),
        'source_validation_eligibility':'Original internal-test records outside actual source train/dev/target dependence groups; source domains only. Empty for internal condition.',
        'all_five_role_group_sets_disjoint_within_each_condition':True,'source_Dselect_Dgate_match_v5_first_split':True,
        'new_deep_encoder_forward':0,'new_classifier_fits':0,'new_target_scores':0,'new_target_neighborhoods':0,'new_target_metrics':0,
        'all_project_data_previously_inspected':True,'source_validation_not_untouched_confirmation':True,
        'issues':['No separate source-heldout validation exists for internal condition without reusing its target','Source-only neighbor and rank gates need not detect mistakes or protect unseen clinical syndromes','Midrank CDF saturates outside Dselect range and may alter tie capacities; retain ranked-confidence ablation','External100 cached features are available but remain the same already evaluated collection'],
        'input_hashes':{str(p.relative_to(ROOT)):sha(p) for p in sorted(set(inputs))},'audit_script_sha256':sha(Path(__file__))}
    writej(HERE/'SOURCE_FEATURE_FEASIBILITY.json',report)
    print(json.dumps({k:report[k] for k in ['status','planned_base_systems','maximum_saved_source_dev_score_replay_error','source_roles','issues']},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
