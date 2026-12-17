"""Root result and execution recount; no principal numerical imports."""
from pathlib import Path
import csv
import datetime
import hashlib
import json

HERE=Path(__file__).resolve().parent
BRANCHES=['fixed_budget_controls','within_disease_name_holdout','finetuned_geometry']


def read(path): return json.loads(path.read_text(encoding='utf-8-sig'))
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for b in iter(lambda:stream.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))
def signs(values):
    return {'lower':sum(x < -1e-12 for x in values),'equal':sum(abs(x)<=1e-12 for x in values),'higher':sum(x>1e-12 for x in values)}


def main():
    assert not (HERE/'artifact_manifest.json').exists()
    first=read(HERE/'ROOT_TWO_BRANCH_REVIEW.json')
    assert first['status']=='PASS_TWO_BRANCHES_GEOMETRY_AND_MANUSCRIPT_PENDING'
    for path,digest in first['independent_reports_and_reporting_inputs'].items():assert sha(HERE/path)==digest,path
    reports={branch:read(HERE/branch/'INDEPENDENT_VERIFICATION.json') for branch in BRANCHES}
    assert all(r['status']=='PASS' for r in reports.values())
    name_intervals=rows(HERE/'within_disease_name_holdout/results/paired_conditional_intervals.csv')
    name_ci_counts={}
    for name in ['痰湿中阻证','痰湿蒙窍证']:
        rr=[r for r in name_intervals if r['held_name']==name and r['metric']=='AUROC']
        assert len(rr)==12 and all(int(r['valid_draws'])==1000 for r in rr)
        name_ci_counts[name]={'AUROC_conditional_intervals':12,'lower_endpoint_above_zero':sum(float(r['ci_low'])>0 for r in rr)}
    assert [name_ci_counts[n]['lower_endpoint_above_zero'] for n in ['痰湿中阻证','痰湿蒙窍证']]==[12,7]
    g=HERE/'finetuned_geometry'
    pp=rows(g/'geometry_paired_comparisons.csv')
    assert len(pp)==600
    primary=[r for r in pp if r['score_name']=='joint_min_rank' and r['rule']=='cost:0.25']
    assert len(primary)==30
    def key(r):return (r['dataset'],r['view'],int(r['training_seed']))
    assert len({key(r) for r in primary})==30
    lookup={(key(r),r['score_name'],r['rule']):r for r in pp}
    assert len(lookup)==600
    target=rows(g/'target_metrics.csv')
    assert len(target)==600
    for r in pp:
        for metric in ['balanced_loss_0.25','coverage','positive_correct_accepted_yield','other_correct_accepted_yield']:
            assert abs(float(r['finetuned_geometry_'+metric])-float(r['base_geometry_'+metric])-float(r['paired_delta_'+metric]))<1e-12
    def summary(subset):
        out={'configurations':len(subset),'configuration_counts_are_dependent':True,
             'task_minus_base_loss':signs([float(r['paired_delta_balanced_loss_0.25']) for r in subset]),
             'task_minus_reject_all':signs([float(r['finetuned_geometry_balanced_loss_0.25'])-.25 for r in subset]),
             'base_zero_acceptance':sum(float(r['base_geometry_coverage'])==0 for r in subset),
             'task_zero_acceptance':sum(float(r['finetuned_geometry_coverage'])==0 for r in subset)}
        taskminus={}
        for name in ['original_centered_confidence','ranked_confidence']:
            taskminus[name]=signs([float(r['finetuned_geometry_balanced_loss_0.25'])-float(lookup[(key(r),name,'cost:0.25')]['finetuned_geometry_balanced_loss_0.25']) for r in subset])
        out['task_joint_minus_confidence_loss']=taskminus
        out['task_below_both_confidence']=sum(all(float(r['finetuned_geometry_balanced_loss_0.25']) < float(lookup[(key(r),s,'cost:0.25')]['finetuned_geometry_balanced_loss_0.25'])-1e-12 for s in ['original_centered_confidence','ranked_confidence']) for r in subset)
        out['task_below_true_accept_all']=sum(float(r['finetuned_geometry_balanced_loss_0.25']) < float(lookup[(key(r),'original_centered_confidence','accept_all')]['finetuned_geometry_balanced_loss_0.25'])-1e-12 for r in subset)
        out['task_qualified_point']=sum(
            float(r['finetuned_geometry_balanced_loss_0.25']) < .25-1e-12
            and all(float(r['finetuned_geometry_balanced_loss_0.25']) < float(lookup[(key(r),s,'cost:0.25')]['finetuned_geometry_balanced_loss_0.25'])-1e-12 for s in ['original_centered_confidence','ranked_confidence'])
            and float(r['finetuned_geometry_balanced_loss_0.25']) < float(lookup[(key(r),'original_centered_confidence','accept_all')]['finetuned_geometry_balanced_loss_0.25'])-1e-12
            and all(float(r['finetuned_geometry_'+m])>0 for m in ['positive_correct_accepted_yield','other_correct_accepted_yield']) for r in subset)
        return out
    scopes={'all':summary(primary),'internal':summary([r for r in primary if r['dataset']=='internal_group_split']),
            'shifted':summary([r for r in primary if r['dataset']!='internal_group_split'])}
    for r in pp:
        if r['score_name'] in ['original_centered_confidence','ranked_confidence'] or r['rule']=='accept_all':
            for metric in ['balanced_loss_0.25','coverage','positive_correct_accepted_yield','other_correct_accepted_yield']:
                assert float(r['paired_delta_'+metric])==0,('Invariant control',r['dataset'],metric)
    ledgers=[read(p) for p in (g/'forward_ledgers').glob('*.json')]
    assert len(ledgers)==48 and all(r['status']=='COMPLETED' for r in ledgers)
    assert sum(r['phase']=='source' for r in ledgers)==24 and sum(r['phase']=='target' for r in ledgers)==24
    completed={'encoder_forward_batches':sum(r['completed_encoder_forward_batches'] for r in ledgers),
        'encoder_forward_record_processing_count':sum(r['completed_encoder_forward_record_processing_count'] for r in ledgers),
        'source_encoder_forward_batches':sum(r['completed_source_encoder_forward_batches'] for r in ledgers),
        'source_encoder_forward_record_processing_count':sum(r['completed_source_encoder_forward_record_processing_count'] for r in ledgers),
        'target_encoder_forward_batches':sum(r['completed_target_encoder_forward_batches'] for r in ledgers),
        'target_encoder_forward_record_processing_count':sum(r['completed_target_encoder_forward_record_processing_count'] for r in ledgers)}
    s=read(g/'SOURCE_API_STRESS_RESULT.json');p=read(g/'SOURCE_BATCH_PROFILE_RESULT.json')
    f=read(g/'attempt_history/source_stress01_sandbox_MPS_unavailable/FAILURE_RECORD.json')
    overhead_batches=s['new_encoder_forward_batches']+p['new_encoder_forward_batches']+f['completed_CPU_encoder_forward_batches']
    overhead_records=s['new_encoder_forward_record_processing_count']+p['new_encoder_forward_record_processing_count']+f['completed_CPU_encoder_forward_record_processing_count']
    assert overhead_batches==20 and overhead_records==117
    completed.update(source_only_stress_profile_batches_including_failed_attempt=overhead_batches,
        source_only_stress_profile_record_processing_count_including_failed_attempt=overhead_records,
        all_encoder_forward_batches=completed['encoder_forward_batches']+overhead_batches,
        all_encoder_forward_record_processing_count=completed['encoder_forward_record_processing_count']+overhead_records,
        feature_source_record_processing_count=81654,feature_target_record_processing_count=35340,
        CPU_MPS_unique_source_row_run_replay_checks=72,CPU_MPS_source_replay_record_processing_count=144,
        new_encoder_training_runs=0,processing_repeats_are_not_distinct_patients=True)
    assert completed['encoder_forward_record_processing_count']==81654+35340+144
    assert completed['target_encoder_forward_record_processing_count']==35340
    feature_records=[read(p) for p in (g/'feature_records').glob('*.json')]
    assert len(feature_records)==102 and sum(r['rows'] for r in feature_records)==81654+35340
    replay=[read(p) for p in (g/'source_replays').glob('*.json')]
    assert len(replay)==24 and all(r['status']=='PASS_SOURCE_REPLAY_CPU_MPS' for r in replay)
    maxcpu=max(r['maxabs_CPU_saved_logit_difference'] for r in replay)
    maxmps=max(r['maxabs_MPS_saved_logit_difference'] for r in replay)
    maxfeature=max(r['maxabs_CPU_MPS_L2_feature_difference'] for r in replay)
    assert maxcpu<.01 and maxmps<.01 and maxfeature<.001
    shifted=scopes['shifted'];d=shifted['task_minus_base_loss'];z=shifted['task_zero_acceptance'];n=shifted['task_minus_reject_all']['lower']
    below='None improved over genuine reject-all at cost 0.25.' if n==0 else f'{n}/24 had lower loss than genuine reject-all at cost 0.25; these are dependent exploratory configurations.'
    discussion=('Using each task-trained encoder changed neighbor geometry without changing classifier decisions. '
        f'Joint task-geometry loss decreased relative to frozen-base geometry in {d["lower"]}/24 shifted configurations, while {z}/24 accepted no records. '
        +('It did not recover a shifted primary-cost policy better than reject-all. ' if n==0 else f'Only {shifted["task_qualified_point"]}/24 met the descriptive point criterion requiring lower loss than both confidence gates and both null decisions with positive correct output in both classes. ')
        +'Changes in source-selected thresholds and acceptance are part of this sensitivity, so lower loss alone cannot establish better input ranking. The matched post-normalization mean pooling, cosine metric and ten-group reference rule were fixed rather than optimized across layers or pooling choices. Proximity in a task-tuned representation does not provide a general transfer or clinical-validity guarantee.')
    reporting={
        'abstract_result':f'Task-tuned geometry lowered joint loss relative to frozen-base geometry in {d["lower"]}/24 shifted configurations; {z}/24 accepted none.',
        'results_paragraphs':[
            f'All 24 actual task-tuned checkpoints supplied source and target embeddings. The 72 fixed source row–run checks passed CPU and MPS raw-logit replay; maximum absolute differences were {maxcpu:.3g} and {maxmps:.3g}, with CPU–MPS pooled-feature difference {maxfeature:.3g}. The source, target and repeated verification calls are counted as record-processing events rather than independent records or patients.',
            f'At each geometry’s source-selected cost-0.25 gate, task-tuned joint loss was lower than frozen-base loss in {d["lower"]}/24 shifted configurations, higher in {d["higher"]} and equal in {d["equal"]}. Task geometry accepted no target records in {z}/24, compared with {shifted["base_zero_acceptance"]}/24 under frozen-base geometry. '+below+' All thirty internal/shifted target-view-seed comparisons and both class yields are shown in Table 5 and Figure 4.',
            f'Task-geometry joint gates improved over both confidence gates in {shifted["task_below_both_confidence"]}/24 shifted configurations. The stricter descriptive useful-point criterion—lower loss than both confidence gates and both nulls, with positive correct accepted yield in each class—was met in {shifted["task_qualified_point"]}/24. Original-confidence, ranked-confidence and all accept-all controls stayed invariant between representations. Full source and target ablations, paired conditional intervals and all zero-output cases remain in the computational files.'
        ],
        'discussion_paragraph':discussion,
        'supplementary_paragraphs':[
            'Feature extraction used all 24 retained checkpoints with exact pinned inputs and strict full state loading. The first default-sandbox source stress call completed one CPU batch/three source records, then stopped because MPS was unavailable inside that sandbox. The failed attempt, code and lock were retained. An approved local runtime-access amendment allowed the same source-only check on MPS. Successful stress and the prelocked batch profile selected batch sixteen under correctness and eight-GiB driver-memory limits; neither used target records or new gate outcomes. The post-final-normalization API choice was checked against installed model code.',
            f'All 24 source replay and source-feature stages completed before source-neighbor/CDF/policy estimation; source policies were locked before any target encoding. Target feature hashes were locked before target neighbor calculations. There were 102 role-specific feature files, with 81,654 source and 35,340 target feature record-processing events across models. CPU and MPS replay added 144 source record-processing events for 72 unique source row–run checks. Including 117 additional source-only stress/profile processing events (including the initial failed attempt’s completed CPU call), the full branch completed {completed["all_encoder_forward_batches"]:,} forward batches and {completed["all_encoder_forward_record_processing_count"]:,} record-processing events. These repeats are not distinct records or verified patients. Every completed forward was logged durably; no encoder training occurred.',
            'Source references contained actual purged training groups only. Query features were aligned by a bijective row-ID mapping and checked against group and label fields. Weighted confidence and distance midranks were fitted on D_select; D_gate selected the complete four-score/five-rule policy grid. Principal brute-force checks used 144 source and sixty target queries; an independently locked query list and separate numerical implementation checked additional source/target neighborhoods. Independent reconstruction checked all policies, source/target points, saved bootstrap cells, interval/contrast endpoints, matching frozen-base comparisons and geometry-invariant confidence/accept-all controls. Fixed group draws, predictors and policies define the conditional intervals; source-rule and clinical-label uncertainty are excluded.'
        ],
        'chinese_result':f'第三项已从全部24个真实微调检查点抽取表征，保持预测固定。主代价下，任务表征联合门控较冻结基础表征在外移24个配置中{d["lower"]}个损失更低、{d["higher"]}个更高、{d["equal"]}个相同；{z}/24完全拒识，严格的双置信门控/双空策略加两类正确产出条件仅{shifted["task_qualified_point"]}/24满足。结果不能据此概括为普遍恢复泛化。',
    }
    value={'status':'PASS_WITH_EXPLICIT_LIMITS','recorded_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'root_checker_sha256':sha(Path(__file__)),'principal_numerical_runners_imported':False,
        'branch_independent_reports':{b:sha(HERE/b/'INDEPENDENT_VERIFICATION.json') for b in BRANCHES},
        'two_branch_reporting_review_sha256':sha(HERE/'ROOT_TWO_BRANCH_REVIEW.json'),
        'fixed_budget_primary':first['budget_primary_shifted_40_configuration_comparisons'],
        'name_primary':first['name_pairs'],'name_conditional_interval_counts':name_ci_counts,'geometry_primary_cost025':scopes,
        'actual_encoder_execution_counts':completed,'geometry_author_reporting':reporting,
        'geometry_reporting_csv_sha256':{str(p.relative_to(HERE)):sha(p) for p in [g/'geometry_paired_comparisons.csv',g/'target_metrics.csv']},
        'geometry_execution_locks_and_reporting_sha256':{name:sha(g/name) for name in [
            'EXTRACTION_PROTOCOL.json','EXTRACTION_PROTOCOL_LOCK.json','ROOT_EXTRACTION_REVIEW.json',
            'SOURCE_FEATURES_COMPLETE.json','protocol.json','protocol_lock.json','ROOT_ANALYSIS_REVIEW.json',
            'policies_lock.json','SOURCE_POLICY_NEGATIVE_CONTROLS.json','TARGET_FEATURES_COMPLETE.json',
            'TARGET_FEATURES_LOCK_BEFORE_GEOMETRY.json','PAIRED_REPORTING_SUMMARY.json','FORWARD_COUNTS.json']},
        'clinical_or_new_external_validation':False,'human_completed_ratings':0,
        'all_targets_previously_inspected':True,'configuration_counts_not_independent_trials':True,
        'manuscript_scientific_and_presentation_review_remain_separate':True}
    (HERE/'ROOT_RESULTS_REVIEW.json').write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'status':value['status'],'geometry_primary_cost025':scopes,'actual_encoder_execution_counts':completed},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
