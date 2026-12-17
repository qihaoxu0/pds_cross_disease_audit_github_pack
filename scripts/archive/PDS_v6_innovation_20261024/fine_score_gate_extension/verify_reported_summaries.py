"""Independent reporting-only check from complete saved point tables."""
from pathlib import Path
from collections import defaultdict
import csv,hashlib,json
import numpy as np
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(n):
    with (HERE/n).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def compare(x,y):
    if x=='':assert y is None
    else:assert y is not None and abs(float(x)-y)<1e-12
def counts(v):return {'lower':sum(x<-1e-12 for x in v),'equal':sum(abs(x)<=1e-12 for x in v),'higher':sum(x>1e-12 for x in v)}

def main():
    point=rows('all_point_metrics.csv');summary=rows('three_training_seed_summary.csv');report=json.loads((HERE/'REPORTING_SUMMARY.json').read_text())
    by=defaultdict(list);keys=['dataset','dataset_role','condition','view','policy_id','score_name','rule']
    for r in point:by[tuple(r[k] for k in keys)].append(r)
    for r in summary:
        data=by[tuple(r[k] for k in keys)];assert sorted(int(x['training_seed']) for x in data)==[20261024,20261025,20261026]
        v=[float(x[r['metric']]) for x in data if x[r['metric']]!=''];assert int(r['finite_training_seeds'])==len(v)
        compare(r['mean'],float(np.mean(v)) if len(v)==3 else None);compare(r['sample_SD'],float(np.std(v,ddof=1)) if len(v)==3 else None)
    for r in report['same_prediction_source_cost0.25_counts']:
        z=[x for x in point if x['dataset_role']==r['dataset_role'] and x['score_name']==r['score_name'] and x['rule']=='cost:0.25'
           and (r['scope']=='all' or (x['dataset']=='internal_group_split')==(r['scope']=='internal'))]
        lookup={(x['case_id'],x['policy_id']):x for x in point};assert r['rows']==len(z)
        loss=[float(x['balanced_loss_0.25']) for x in z]
        auto=[float(lookup[(x['case_id'],'original_centered_confidence|accept_all')]['balanced_loss_0.25']) for x in z]
        assert r['loss_minus_reject_all_0.25']==counts([v-.25 for v in loss])
        assert r['loss_minus_same_prediction_true_accept_all']==counts([v-e for v,e in zip(loss,auto)])
        assert r['strictly_better_than_both_references']==sum(v<.25-1e-12 and v<e-1e-12 for v,e in zip(loss,auto))
        assert r['zero_target_acceptance_rows']==sum(float(x['coverage'])<=1e-12 for x in z)
    for r in report['joint_ablation_counts']:
        z=[x for x in point if x['dataset_role']=='target' and x['score_name']=='joint_min_rank' and x['rule']=='cost:0.25'
           and (r['scope']=='all' or (x['dataset']=='internal_group_split')==(r['scope']=='internal'))]
        ref=r['contrast'].replace('joint_cost0.25_minus_','').replace('_cost0.25','')
        lookup={(x['case_id'],x['score_name']):x for x in point if x['rule']=='cost:0.25'}
        diff=[float(x['balanced_loss_0.25'])-float(lookup[(x['case_id'],ref)]['balanced_loss_0.25']) for x in z]
        assert r['systems']==len(z) and r['point_loss_difference_counts']==counts(diff)
    result={'status':'PASS','summary_rows_independently_recomputed':len(summary),'cost_count_strata_checked':len(report['same_prediction_source_cost0.25_counts']),
      'joint_contrasts_checked':len(report['joint_ablation_counts']),'all3seeds_required_for_mean_SD':True,
      'reporting_summary_sha256':sha(HERE/'REPORTING_SUMMARY.json'),'summary_csv_sha256':sha(HERE/'three_training_seed_summary.csv'),
      'point_csv_sha256':sha(HERE/'all_point_metrics.csv'),'verification_script_sha256':sha(Path(__file__))}
    (HERE/'REPORTING_SUMMARY_VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))

if __name__=='__main__':main()
