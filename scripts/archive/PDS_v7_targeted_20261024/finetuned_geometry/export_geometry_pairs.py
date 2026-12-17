"""Export all predeclared same-predictor geometry pairs and conditional CIs.

This is a principal reporting step, not the independent numerical verifier.
Its code must be bound in the analysis protocol before source gate outcomes.
"""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
BASE=ROOT/'PDS_v6_innovation_20261024/fine_score_gate_extension'
METRICS=['balanced_loss_0.1','balanced_loss_0.25','balanced_loss_0.5','coverage',
         'positive_coverage','other_coverage','positive_correct_accepted_yield','other_correct_accepted_yield']


def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for b in iter(lambda:stream.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def readcsv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def writecsv(path,values):
    assert values
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in values for k in r)))
        w.writeheader();w.writerows(values)
def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def load(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def interval(values):
    finite=values[np.isfinite(values)]
    if len(finite):lo,hi=np.quantile(finite,[.025,.975]);return {'valid_draws':len(finite),'lower':float(lo),'upper':float(hi)}
    return {'valid_draws':0,'lower':None,'upper':None}
def signs(values):return {'lower':sum(v< -1e-12 for v in values),'equal':sum(abs(v)<=1e-12 for v in values),'higher':sum(v>1e-12 for v in values)}


def main():
    assert not (HERE/'geometry_paired_comparisons.csv').exists(), 'Preserve completed exports'
    protocol=read(HERE/'protocol.json');lock=read(HERE/'protocol_lock.json')
    assert lock['protocol_sha256']==sha(HERE/'protocol.json')
    assert protocol['input_sha256'][str(Path(__file__).resolve().relative_to(ROOT))]==sha(Path(__file__))
    assert read(HERE/'EXECUTION_STATUS.json')['status']=='COMPUTED_PENDING_INDEPENDENT_VERIFICATION'
    source=readcsv(HERE/'all_point_metrics.csv')
    old=readcsv(BASE/'target_metrics.csv')+readcsv(BASE/'D_gate_metrics.csv')
    lookup={(r['case_id'],r['policy_id']):r for r in old}
    assert len(source)==len(lookup)==1080
    newcase={r['case_id']:r for r in read(HERE/'case_index.json')['cases']}
    oldcase={r['case_id']:r for r in read(BASE/'case_index.json')['cases']}
    assert len(newcase)==54 and set(newcase)==set(oldcase)
    newproof={r['case']:r for r in read(HERE/'bootstrap_draw_information.json')['items']}
    oldproof={r['case']:r for r in read(BASE/'bootstrap_draw_information.json')['items']}
    for name in newcase:
        for field in ['seed','inventory_sha256','count_matrix_sha256','valid_both_class_draws']:
            assert newproof[name][field]==oldproof[name][field],('Draws unpaired',name,field)
    bycase={name:[r for r in source if r['case_id']==name] for name in newcase}
    points=[];intervals=[];invariant_action_cells=0;invariant_bootstrap_cells=0
    max_control_bootstrap_difference=0.
    for name,item in newcase.items():
        previous=oldcase[name]
        newpacket=load(HERE/item['packet']);oldpacket=load(BASE/previous['packet'])
        for field in ['row_ids','groups','y','raw_probability','prediction','classification_threshold']:
            np.testing.assert_array_equal(newpacket[field],oldpacket[field],err_msg=name+' '+field)
        for score in ['original_centered_confidence','ranked_confidence']:
            a=newpacket['score_names'].tolist().index(score);b=oldpacket['score_names'].tolist().index(score)
            np.testing.assert_array_equal(newpacket['score_matrix'][a],oldpacket['score_matrix'][b])
        newaction=load(HERE/item['action']);oldaction=load(BASE/previous['action'])
        for field in ['row_ids','groups','y','weight']:
            np.testing.assert_array_equal(newaction[field],oldaction[field])
        nb=load(HERE/item['bootstrap']);ob=load(BASE/previous['bootstrap'])
        ni={str(p):i for i,p in enumerate(nb['policy_ids'])};oi={str(p):i for i,p in enumerate(ob['policy_ids'])}
        nai={str(p):i for i,p in enumerate(newaction['policy_ids'])};oai={str(p):i for i,p in enumerate(oldaction['policy_ids'])}
        assert set(ni)==set(oi)==set(nai)==set(oai) and len(ni)==20
        for row in bycase[name]:
            policy=row['policy_id'];base=lookup[(name,policy)]
            assert row['dataset_role']==base['dataset_role'] and row['score_name']==base['score_name'] and row['rule']==base['rule']
            for field in ['prediction']:
                np.testing.assert_array_equal(newaction[field][nai[policy]],oldaction[field][oai[policy]])
            invariant=row['score_name'] in ['original_centered_confidence','ranked_confidence'] or row['rule']=='accept_all'
            if invariant:
                np.testing.assert_array_equal(newaction['accepted'][nai[policy]],oldaction['accepted'][oai[policy]])
                invariant_action_cells+=len(newaction['row_ids'])
            meta={k:row[k] for k in ['dataset','dataset_role','condition','view','training_seed','case_id','policy_id','score_name','rule']}
            point=dict(meta)
            for metric in METRICS:
                taskvalue=float(row[metric]);basevalue=float(base[metric]);delta=taskvalue-basevalue
                point['base_geometry_'+metric]=basevalue
                point['finetuned_geometry_'+metric]=taskvalue
                point['paired_delta_'+metric]=delta
                newvalues=nb[metric][:,ni[policy]];oldvalues=ob[metric][:,oi[policy]]
                np.testing.assert_array_equal(np.isfinite(newvalues),np.isfinite(oldvalues))
                if invariant:
                    assert abs(delta)<3e-12,(name,policy,metric,delta)
                    np.testing.assert_allclose(newvalues,oldvalues,rtol=0,atol=3e-12,equal_nan=True)
                    invariant_bootstrap_cells+=len(newvalues)
                    finite=np.abs(newvalues-oldvalues);finite=finite[np.isfinite(finite)]
                    if len(finite):max_control_bootstrap_difference=max(max_control_bootstrap_difference,float(finite.max()))
                differences=newvalues-oldvalues
                intervals.append({**meta,'contrast':'finetuned_geometry_minus_frozen_base_geometry',
                    'metric':metric,'base_geometry_point':basevalue,'finetuned_geometry_point':taskvalue,
                    'paired_delta_point':delta,**interval(differences)})
            points.append(point)
    targetpoints=[r for r in points if r['dataset_role']=='target']
    sourcepoints=[r for r in points if r['dataset_role']=='D_gate']
    targetci=[r for r in intervals if r['dataset_role']=='target'];sourceci=[r for r in intervals if r['dataset_role']=='D_gate']
    assert (len(targetpoints),len(sourcepoints),len(targetci),len(sourceci))==(600,480,4800,3840)
    writecsv(HERE/'geometry_paired_comparisons.csv',targetpoints)
    writecsv(HERE/'source_geometry_paired_comparisons.csv',sourcepoints)
    writecsv(HERE/'paired_geometry_bootstrap_contrasts.csv',targetci)
    writecsv(HERE/'source_paired_geometry_bootstrap_contrasts.csv',sourceci)
    primary=[r for r in targetpoints if r['score_name']=='joint_min_rank' and r['rule']=='cost:0.25']
    assert len(primary)==30
    summary=[]
    for scope in ['all','internal','shifted']:
        subset=[r for r in primary if scope=='all' or (r['dataset']=='internal_group_split')==(scope=='internal')]
        summary.append({'scope':scope,'configurations':len(subset),
            'task_minus_base_joint_loss':signs([r['paired_delta_balanced_loss_0.25'] for r in subset]),
            'task_minus_reject_all':signs([r['finetuned_geometry_balanced_loss_0.25']-.25 for r in subset]),
            'task_zero_acceptance':sum(r['finetuned_geometry_coverage']==0 for r in subset),
            'base_zero_acceptance':sum(r['base_geometry_coverage']==0 for r in subset),
            'dependent_configurations_not_independent_trials':True})
    exports=['geometry_paired_comparisons.csv','source_geometry_paired_comparisons.csv','paired_geometry_bootstrap_contrasts.csv','source_paired_geometry_bootstrap_contrasts.csv']
    report={'status':'PRINCIPAL_PAIRED_EXPORT_AND_INVARIANT_CONTROLS_COMPLETE_PENDING_INDEPENDENT_REVIEW',
        'target_pair_points':600,'source_pair_points':480,'target_paired_intervals':4800,'source_paired_intervals':3840,
        'same_classifier_probabilities_predictions_and_classification_thresholds_exact':True,'all_draws_hash_paired_with_base':True,
        'confidence_and_accept_all_action_cells_equal':invariant_action_cells,
        'confidence_and_accept_all_bootstrap_cells_checked':invariant_bootstrap_cells,
        'max_invariant_bootstrap_abs_difference':max_control_bootstrap_difference,
        'primary_cost025_descriptive_counts':summary,
        'protocol_sha256':sha(HERE/'protocol.json'),'exporter_script_sha256':sha(Path(__file__)),
        'export_sha256':{p:sha(HERE/p) for p in exports},'not_independent_verification':True}
    write(HERE/'PAIRED_REPORTING_SUMMARY.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
