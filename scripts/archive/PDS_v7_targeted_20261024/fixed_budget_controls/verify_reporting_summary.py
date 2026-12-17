"""Verify display summaries directly against fixed raw CSVs; no builder import."""
from pathlib import Path
from collections import defaultdict
import csv
import hashlib
import json
import math

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
METHODS = ['original_centered_confidence', 'ranked_confidence', 'similarity_only', 'joint_min_rank', 'uniform_random_expectation']


def rows(p):
    with Path(p).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    raw = rows(OUT / 'point_metrics.csv')
    ci = rows(OUT / 'paired_contrast_intervals.csv')
    wide = rows(HERE / 'PRIMARY_Q08_COST025_ALL_SYSTEMS.csv')
    report = json.loads((HERE / 'REPORTING_SUMMARY.json').read_text())
    assert len(raw) == 1500 and len(wide) == 50
    p = {(r['target_set'],r['system_id'],r['method'],float(r['budget'])):r for r in raw}
    c = {(r['target_set'],r['system_id'],r['left_method'],r['right_method'],float(r['budget']),r['metric']):r for r in ci}
    for row in wide:
        target,sid = row['target_set'],row['system_id']
        joint = p[(target,sid,'joint_min_rank',.8)]
        for m in METHODS:
            assert float(row[m+'_balanced_loss_0.25']) == float(p[(target,sid,m,.8)]['balanced_loss_0.25'])
        for key in ['coverage','positive_coverage','other_coverage','positive_correct_accepted_yield','other_correct_accepted_yield','balanced_accepted_mass','balanced_accepted_error_mass']:
            assert float(row['joint_'+key]) == float(joint[key])
        assert float(row['genuine_accept_all_loss']) == float(p[(target,sid,'joint_min_rank',1.)]['balanced_loss_0.25'])
        for m in [x for x in METHODS if x!='joint_min_rank']:
            interval=c[(target,sid,'joint_min_rank',m,.8,'balanced_loss_0.25')]
            for left,right in [('','point_difference'),('_CI_lower','lower'),('_CI_upper','upper'),('_valid_draws','valid_draws')]:
                a,b=row['joint_minus_'+m+left],interval[right]
                assert (a=='' and b=='') or float(a)==float(b)
    for item in report['primary_summaries']:
        scope=item['scope']
        if scope=='all_targets':selected=wide
        elif scope in ['internal','internal_group_split']:selected=[r for r in wide if r['target_set']=='internal_group_split']
        elif scope=='shifted_targets':selected=[r for r in wide if r['target_set']!='internal_group_split']
        elif scope.startswith('shifted_'):selected=[r for r in wide if r['target_set']!='internal_group_split' and r['family']+'_'+r['encoder']==scope[len('shifted_'):]]
        else:selected=[r for r in wide if r['target_set']==scope]
        assert item['system_configurations']==len(selected)
        for other in [x for x in METHODS if x!='joint_min_rank']:
            differences=[float(r['joint_minus_'+other]) for r in selected]
            assert item['joint_lower_than_'+other]==sum(d < -1e-12 for d in differences)
            assert item['joint_higher_than_'+other]==sum(d > 1e-12 for d in differences)
            assert item['joint_tied_with_'+other]==sum(abs(d)<=1e-12 for d in differences)
            assert item['joint_minus_'+other+'_conditional_CI_entirely_below_zero']==sum(r['joint_minus_'+other+'_CI_upper']!='' and float(r['joint_minus_'+other+'_CI_upper'])<0 for r in selected)
        assert item['joint_lower_than_true_reject_all']==sum(float(r['joint_min_rank_balanced_loss_0.25'])<.25-1e-12 for r in selected)
        assert item['joint_lower_than_genuine_accept_all']==sum(float(r['joint_min_rank_balanced_loss_0.25'])<float(r['genuine_accept_all_loss'])-1e-12 for r in selected)
        useful=0
        for r in selected:
            lowerall=all(float(r['joint_minus_'+m])<-1e-12 for m in ['original_centered_confidence','ranked_confidence','uniform_random_expectation'])
            better_null=float(r['joint_min_rank_balanced_loss_0.25'])<min(.25,float(r['genuine_accept_all_loss']))-1e-12
            yield_ok=min(float(r['joint_positive_correct_accepted_yield']),float(r['joint_other_correct_accepted_yield']))>1e-12
            useful+=int(lowerall and better_null and yield_ok)
        assert item['joint_lower_than_raw_rank_random_and_both_nulls_with_both_class_correct_yields_positive']==useful
    sensitivities=rows(HERE/'SENSITIVITY_CONFIGURATION_COUNTS.csv')
    for row in sensitivities:
        q,cost=float(row['budget']),float(row['cost'])
        selected=[r for r in raw if r['target_set']!='internal_group_split' and r['method']=='joint_min_rank' and float(r['budget'])==q]
        assert int(row['shifted_system_configurations'])==len(selected)==40
        for m in [x for x in METHODS if x!='joint_min_rank']:
            actual=sum(float(r[f'balanced_loss_{cost}'])<float(p[(r['target_set'],r['system_id'],m,q)][f'balanced_loss_{cost}'])-1e-12 for r in selected)
            assert int(row['joint_lower_than_'+m])==actual
        assert int(row['joint_lower_than_true_reject_all'])==sum(float(r[f'balanced_loss_{cost}'])<cost-1e-12 for r in selected)
    descriptives=rows(HERE/'PRIMARY_Q08_COST025_FAMILY_VIEW_DESCRIPTIVE.csv')
    grouped=defaultdict(list)
    for row in wide:grouped[(row['target_set'],row['family'],row['encoder'],row['view'])].append(row)
    mean_fields=[m+'_balanced_loss_0.25' for m in METHODS]+['joint_positive_coverage','joint_other_coverage','joint_positive_correct_accepted_yield','joint_other_correct_accepted_yield']
    for row in descriptives:
        selected=grouped[(row['target_set'],row['family'],row['encoder'],row['view'])]
        assert int(row['training_seeds'])==len(selected)
        for m in mean_fields:
            v=[float(r[m]) for r in selected];average=math.fsum(v)/len(v)
            assert abs(float(row[m+'_mean'])-average)<1e-15
            if len(v)==3:
                sd=math.sqrt(math.fsum((x-average)**2 for x in v)/2)
                assert abs(float(row[m+'_sample_SD'])-sd)<1e-15
            else:assert row[m+'_sample_SD']==''
    original=json.loads((HERE/'ATTEMPT01_MAIN_OUTPUT_HASHES.json').read_text())
    for path,info in original['files'].items():
        assert sha(HERE/path)==info['sha256'],('Original main output changed',path)
    locked=json.loads((HERE/'execution_lock.json').read_text())
    for path,digest in locked['locked_files'].items():assert sha(HERE/path)==digest
    # Bind every postexecution correction to its actual preserved checker.
    for version,key in [(2,'new_verifier_sha256'),(3,'v3_checker_sha256'),(4,'v4_checker_sha256'),(5,'v5_verifier_sha256'),(6,'v6_verifier_sha256')]:
        amendment=HERE/('VERIFICATION_AMENDMENT.json' if version==2 else f'VERIFICATION_AMENDMENT_V{version}.json')
        spec=json.loads(amendment.read_text())
        assert sha(HERE/f'verify_fixed_budget_independently_v{version}.py')==spec[key]
    r={'status':'PASS','primary_system_rows':len(wide),'scope_summaries':len(report['primary_summaries']),
       'sensitivity_rows':len(sensitivities),'family_view_descriptive_rows':len(descriptives),
       'original_main_result_files_unchanged':len(original['files']),
       'original_principal_protocol_inputs_and_execution_lock_unchanged':True,
       'every_postexecution_verification_amendment_actual_sha_bound':True,
       'reporting_summary_sha256':sha(HERE/'REPORTING_SUMMARY.json'),
       'reporting_builder_sha256':sha(HERE/'build_reporting_summary.py'),
       'reporting_verifier_sha256':sha(Path(__file__)),
       'checked_reporting_files':{n:sha(HERE/n) for n in ['PRIMARY_Q08_COST025_ALL_SYSTEMS.csv','SENSITIVITY_CONFIGURATION_COUNTS.csv','PRIMARY_Q08_COST025_FAMILY_VIEW_DESCRIPTIVE.csv']}}
    (HERE/'REPORTING_SUMMARY_VERIFICATION.json').write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(r,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
