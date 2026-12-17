"""Descriptive all-policy/all-seed summaries, without policy selection."""
from pathlib import Path
from collections import defaultdict
import csv,hashlib,json,platform,statistics,sys
import numpy as np

HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(name):
    with (HERE/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def js(name):return json.loads((HERE/name).read_text())
def save(name,obj):(HERE/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def writecsv(name,data):
    with (HERE/name).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
def comparison(v):return {'lower':sum(x < -1e-12 for x in v),'equal':sum(abs(x)<=1e-12 for x in v),'higher':sum(x>1e-12 for x in v)}

def main():
    verify=js('INDEPENDENT_VERIFICATION.json');assert verify['status']=='PASS'
    point=rows('all_point_metrics.csv');assert len(point)==1080
    exclude={'dataset','dataset_role','condition','view','training_seed','case_id','policy_id','score_name','rule'}
    metrics=[k for k in point[0] if k not in exclude];buckets=defaultdict(list)
    for row in point:buckets[tuple(row[k] for k in ['dataset','dataset_role','condition','view','policy_id','score_name','rule'])].append(row)
    summary=[]
    for key,data in buckets.items():
        assert sorted(int(r['training_seed']) for r in data)==[20261024,20261025,20261026]
        for metric in metrics:
            values=[float(r[metric]) for r in data if r[metric]!=''];complete=len(values)==3
            summary.append({**dict(zip(['dataset','dataset_role','condition','view','policy_id','score_name','rule'],key)),
                            'metric':metric,'training_seeds':3,'finite_training_seeds':len(values),
                            'mean':statistics.mean(values) if complete else None,'sample_SD':statistics.stdev(values) if complete else None})
    writecsv('three_training_seed_summary.csv',summary)
    groups=[]
    for role,scope in [('D_gate','all'),('target','all'),('target','internal'),('target','shifted')]:
        subset=[r for r in point if r['dataset_role']==role and (scope=='all' or (r['dataset']=='internal_group_split')==(scope=='internal'))]
        index={(r['case_id'],r['policy_id']):r for r in subset}
        for score in ['original_centered_confidence','ranked_confidence','similarity_only','joint_min_rank']:
            z=[r for r in subset if r['score_name']==score and r['rule']=='cost:0.25']
            all_error=[float(index[(r['case_id'],'original_centered_confidence|accept_all')]['balanced_loss_0.25']) for r in z]
            loss=[float(r['balanced_loss_0.25']) for r in z]
            groups.append({'dataset_role':role,'scope':scope,'score_name':score,'fixed_source_rule':'cost:0.25','rows':len(z),
                           'loss_minus_reject_all_0.25':comparison([x-.25 for x in loss]),
                           'loss_minus_same_prediction_true_accept_all':comparison([x-y for x,y in zip(loss,all_error)]),
                           'strictly_better_than_both_references':sum(x<.25-1e-12 and x<y-1e-12 for x,y in zip(loss,all_error)),
                           'zero_target_acceptance_rows':sum(float(r['coverage'])<=1e-12 for r in z)})
    contrasts=[]
    for scope in ['all','internal','shifted']:
        subset=[r for r in point if r['dataset_role']=='target' and r['rule']=='cost:0.25' and
                (scope=='all' or (r['dataset']=='internal_group_split')==(scope=='internal'))]
        index={(r['case_id'],r['score_name']):r for r in subset};joint=[r for r in subset if r['score_name']=='joint_min_rank']
        for reference in ['ranked_confidence','original_centered_confidence']:
            diff=[float(r['balanced_loss_0.25'])-float(index[(r['case_id'],reference)]['balanced_loss_0.25']) for r in joint]
            contrasts.append({'scope':scope,'contrast':'joint_cost0.25_minus_'+reference+'_cost0.25','systems':len(diff),'point_loss_difference_counts':comparison(diff)})
    save('REPORTING_SUMMARY.json',{'status':'PASS_WITH_EXPLICIT_LIMITS','same_prediction_source_cost0.25_counts':groups,'joint_ablation_counts':contrasts,
       'three_training_seed_summary_rows':len(summary),'all_seeds_and_policies_retained':True,'counts_are_dependent_point_comparisons_not_significance_tests':True,
       'similarity_is_frozen_base_mmbert_geometry_not_finetuned_hidden_states':True,'source_Dgate_selected_in_sample':True,
       'fine_source_validation_rows':0,'new_forward_passes':0,'new_predictor_fits':0,'verification_sha256':sha(HERE/'INDEPENDENT_VERIFICATION.json')})
    save('runtime.json',{'python':sys.version,'numpy':np.__version__,'platform':platform.platform(),'protocol_sha256':sha(HERE/'protocol.json')})
    status=js('EXECUTION_STATUS.json');status['status']='COMPUTED_AND_INDEPENDENT_ARITHMETIC_PASS_PENDING_ROOT_REVIEW';status['verification_sha256']=sha(HERE/'INDEPENDENT_VERIFICATION.json');save('EXECUTION_STATUS.json',status)
    save('OUTPUT_MANIFEST.json',{str(p.relative_to(HERE)):sha(p) for p in sorted(HERE.rglob('*')) if p.is_file() and p.name!='OUTPUT_MANIFEST.json'})
    print(json.dumps({'status':status['status'],'three_training_seed_summary_rows':len(summary),'reporting_summary_sha256':sha(HERE/'REPORTING_SUMMARY.json')}))

if __name__=='__main__':main()
