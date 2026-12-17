"""Secondary source-only gates: saved fine probabilities + frozen-base geometry."""
from pathlib import Path
import argparse, hashlib, importlib.util, json, os, sys
from datetime import datetime, timezone
sys.dont_write_bytecode=True
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import numpy as np
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
PRIMARY=HERE.parent/'input_applicability_gating'
FINE=ROOT/'PDS_v5_robustness_20261024/finetuned_replication'
spec=importlib.util.spec_from_file_location('fixed_primary_gate_helpers',PRIMARY/'applicability_common.py')
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
SEEDS=[20261024,20261025,20261026]
TARGETS=c.CONDITIONS+['MTCMB100_using_internal_source']
VIEWS=['full','exam'];RULES=['coverage:0.8','accept_all','cost:0.1','cost:0.25','cost:0.5']

def geometry_view(view):return 'full_right' if view=='full' else 'exam'
def load_np(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def system_id(condition,view,seed):return f'{condition}__{view}__{seed}'
def geompath(condition,view,role):
    return PRIMARY/('source_arrays' if role in ['D_select','D_gate'] else 'evaluation_arrays')/f'mmbert__{condition}__{geometry_view(view)}__{role}.npz'
def paths():
    out=[HERE.parent/'SECONDARY_FINE_SCORE_EXTENSION_PLAN.json',PRIMARY/'protocol.json',PRIMARY/'protocol_lock.json',PRIMARY/'policies_lock.json',
         PRIMARY/'applicability_common.py',PRIMARY/'run_input_applicability_gating.py',FINE/'policy_evaluation/policies.json',FINE/'policy_evaluation/INDEPENDENT_VERIFICATION.json',
         FINE/'protocol.json',FINE/'partition_manifest.csv']
    for condition in c.CONDITIONS:
        for view in VIEWS:
            for seed in SEEDS:out.append(FINE/'fits'/system_id(condition,view,seed)/'scores.csv')
            for role in ['D_select','D_gate']:out.append(geompath(condition,view,role))
            for folder in ['cdf','source_reference']:out.append(PRIMARY/folder/f'mmbert__{condition}__{geometry_view(view)}.npz')
    for target in TARGETS:
        for view in VIEWS:out.append(geompath(target,view,'target'))
    return sorted(set(out))

def lock():
    assert not (HERE/'protocol.json').exists() and not (HERE/'policies.json').exists()
    assert all(p.exists() for p in paths()),{'missing':[str(p) for p in paths() if not p.exists()]}
    primary=c.readj(PRIMARY/'protocol_lock.json');assert primary['protocol_sha256']==c.sha(PRIMARY/'protocol.json')
    plock=c.readj(PRIMARY/'policies_lock.json')
    for name,digest in plock['source_artifacts_sha256'].items():assert c.sha(PRIMARY/name)==digest
    protocol={'status':'SECONDARY_EXPLORATORY_LOCKED_BEFORE_THIS_BRANCH_SOURCE_POLICIES_OR_TARGET_METRICS',
      'locked_utc':datetime.now(timezone.utc).isoformat(),'predeclared_plan_sha256':c.sha(HERE.parent/'SECONDARY_FINE_SCORE_EXTENSION_PLAN.json'),
      'scope':'All24 saved v5 fully fine-tuned mmBERT predictors; same-view frozen-base mmBERT source geometry; all3training seeds retained',
      'endpoint':'Original syndrome-name contains痰湿|湿痰; other recorded names are not clinically adjudicated negatives',
      'new_predictor_fits':0,'new_encoder_forward_passes':0,'new_empirical_confidence_CDFs':24,
      'geometry':'Reuse primary k10 distinct-group cosine mean distances and Dselect-only similarity midranks from frozen-base mmBERT. Not fine-tuned embeddings. No neighbor, feature, k or encoder selection.',
      'row_alignment':'Map by exact row_id; enforce bijection and original group/target equality for every source/target packet and saved fine-score row. Never assume array order.',
      'classification':'Preserve each fine predictor own saved Dselect macroF1 threshold and score>=threshold predictions; unchanged across scores/rules',
      'confidence_CDF':'Each fine predictor own Dselect absolute centered confidence, full-group total1 weights, weighted midrank with half tie mass. No class balancing in empirical CDF.',
      'scores':c.SCORES,'joint':'min(own fine confidence midrank, matching-view frozen-base similarity midrank)',
      'operating_rules':RULES,'source_partition':'Exact saved Dselect/Dgate, source split identifier20261024; gates only Dgate; no new source-validation logits',
      'gate_selection':'Exactly locked primary coverage and cost helpers; true acceptall/rejectall candidates; cost ties<=1e-12 choose lower coverage then higher cutoff',
      'primary_contrasts':['joint_min_rank|cost:0.25 minus ranked_confidence|cost:0.25','joint_min_rank|cost:0.25 minus original_centered_confidence|cost:0.25'],
      'planned_counts':{'source_policies':480,'D_gate_rows':480,'target_rows':600,'fine_source_validation_rows':0,'base_predictors':24},
      'true_all':'Every one-view fixed predictor defines predictions on every row. Genuine acceptall and rejectall nulls retained; four repeated acceptall score-family rows are duplicates, not independent evidence.',
      'bootstrap':{'replicates':1000,'unit':'whole evaluation dependence group','target_seed':20261024,'D_gate_seed':20261025,
        'algorithm':'numpy.default_rng(seed).multinomial(G,[1/G]*G,1000), lexicographically sorted groups',
        'pairing':'Same cohort/role draws across score/rule/view/trainingseed; matches primary/v5 target draw interface; source and target streams independent',
        'weights':'Full evaluation-group original1/n row weights multiplied by drawcount; whole-class denominators for balanced losses',
        'metrics':c.METRICS,'interpretation':'Conditional fixed predictor/reference/CDF/gates, no refits. Dgate is additionally in-sample after policy selection.'},
      'target_selection':False,'confirmatory':False,
      'limits':['All target cohorts already inspected; secondary gate extension predeclared before root read primary gate outcomes, not a new untouched validation',
        'Similarity geometry is frozen-base mmBERT, not fine-tuned hidden representation', 'No fine-predictor independent source validation; no new forward passes fabricated',
        'Dselect reused historically for epoch/threshold and now empirical confidenceCDF, not independent calibration',
        'No new external cohort, human rating, verified patient independence or clinical safety claim','Costs hypothetical; retain all null/adverse policies; no target-optimal deployment choice'],
      'input_sha256':{str(p.relative_to(ROOT)):c.sha(p) for p in paths()}}
    c.writej(HERE/'protocol.json',protocol)
    c.writej(HERE/'protocol_lock.json',{'protocol_sha256':c.sha(HERE/'protocol.json'),'analysis_script_sha256':c.sha(Path(__file__)),
      'verification_script_sha256':c.sha(HERE/'verify_fine_score_gates.py'),'before_secondary_policy_and_metric_calculation':True})
    print(json.dumps({'stage':'locked','protocol_sha256':c.sha(HERE/'protocol.json'),'input_files':len(protocol['input_sha256'])}),flush=True)

def verify_lock():
    lock=c.readj(HERE/'protocol_lock.json');assert lock['protocol_sha256']==c.sha(HERE/'protocol.json')
    assert lock['analysis_script_sha256']==c.sha(Path(__file__)) and lock['verification_script_sha256']==c.sha(HERE/'verify_fine_score_gates.py')
    for p,digest in c.readj(HERE/'protocol.json')['input_sha256'].items():assert c.sha(ROOT/p)==digest,p

def packet(condition,view,seed,role,target=None,confidence_cdf=None):
    geo=load_np(geompath(target if target is not None else condition,view,'target' if target is not None else role))
    split='MTCMB100' if target and target.startswith('MTCMB') else ('target' if target else role)
    rr=[r for r in c.readcsv(FINE/'fits'/system_id(condition,view,seed)/'scores.csv') if r['split']==split]
    lookup={r['row_id']:r for r in rr};assert len(lookup)==len(rr)==len(geo['row_ids']) and set(lookup)==set(geo['row_ids'])
    aligned=[lookup[i] for i in geo['row_ids']]
    assert all(r['dependence_group']==g and int(r['target'])==y for r,g,y in zip(aligned,geo['groups'],geo['y']))
    thresholds={float(r['threshold']) for r in aligned};assert len(thresholds)==1;threshold=thresholds.pop()
    probability=np.array([float(r['score']) for r in aligned]);prediction=probability>=threshold
    w=c.weights(geo['groups']);np.testing.assert_allclose(w,[float(r['group_evaluation_weight']) for r in aligned],rtol=0,atol=1e-14)
    raw=c.centered_confidence(probability,threshold)
    if confidence_cdf is None:confidence_cdf=c.fit_cdf(raw,w)
    rank=c.midrank(raw,confidence_cdf)
    si=geo['score_names'].tolist().index('similarity_only');similarity=geo['score_matrix'][si]
    scores={'original_centered_confidence':raw,'ranked_confidence':rank,'similarity_only':similarity,'joint_min_rank':np.minimum(rank,similarity)}
    out={key:geo[key].copy() for key in ['row_ids','groups','y','mean_distance']}
    out.update({'raw_probability':probability,'prediction':prediction,'classification_threshold':threshold,
                'score_names':np.array(c.SCORES),'score_matrix':np.array([scores[n] for n in c.SCORES])})
    return out,confidence_cdf

def source():
    verify_lock();assert not (HERE/'policies.json').exists()
    for name in ['source_arrays','confidence_cdf']:(HERE/name).mkdir(exist_ok=True)
    policies=[];artifacts=[]
    for seed in SEEDS:
        for condition in c.CONDITIONS:
            for view in VIEWS:
                sid=system_id(condition,view,seed);ds,cdf=packet(condition,view,seed,'D_select');dg,_=packet(condition,view,seed,'D_gate',confidence_cdf=cdf)
                assert not set(ds['groups'])&set(dg['groups'])
                for role,data in [('D_select',ds),('D_gate',dg)]:
                    p=HERE/'source_arrays'/f'{sid}__{role}.npz';np.savez_compressed(p,**data);artifacts.append(p)
                p=HERE/'confidence_cdf'/f'{sid}.npz';np.savez_compressed(p,**cdf);artifacts.append(p)
                w=c.weights(dg['groups'])
                for j,score_name in enumerate(c.SCORES):
                    score=dg['score_matrix'][j]
                    for rule in RULES:
                        if rule=='coverage:0.8':gate=c.coverage_gate(score,w,.8)
                        elif rule=='accept_all':gate={'gate_mode':'accept_all','cutoff':None,'D_gate_realized_coverage':1.,'D_gate_optimized_loss':None,'candidate_count':1}
                        else:gate=c.cost_gate(dg['y'],dg['prediction'],score,w,float(rule.split(':')[1]))
                        policies.append({'condition':condition,'view':view,'training_seed':seed,'score_name':score_name,'rule':rule,
                                         'policy_id':score_name+'|'+rule,'classification_threshold':float(dg['classification_threshold']),**gate})
                print(json.dumps({'stage':'source_fixed','system':sid,'policies':len(policies)}),flush=True)
    assert len(policies)==480;c.writej(HERE/'policies.json',{'policies':policies})
    c.writej(HERE/'policies_lock.json',{'protocol_sha256':c.sha(HERE/'protocol.json'),'policies_sha256':c.sha(HERE/'policies.json'),
                                     'source_artifact_sha256':{str(p.relative_to(HERE)):c.sha(p) for p in artifacts},'before_secondary_target_metrics':True})

def evaluate():
    verify_lock();plock=c.readj(HERE/'policies_lock.json');assert c.sha(HERE/'policies.json')==plock['policies_sha256']
    for p,digest in plock['source_artifact_sha256'].items():assert c.sha(HERE/p)==digest
    assert not (HERE/'all_point_metrics.csv').exists()
    for name in ['evaluation_arrays','actions','bootstrap_arrays','bootstrap_draws']:(HERE/name).mkdir(exist_ok=True)
    policies=c.readj(HERE/'policies.json')['policies'];points=[];intervals=[];contrasts=[];nulls=[];index=[];drawproof=[]
    for seed in SEEDS:
        for view in VIEWS:
            for dataset,role in [(x,'D_gate') for x in c.CONDITIONS]+[(x,'target') for x in TARGETS]:
                condition='internal_group_split' if dataset.startswith('MTCMB') else dataset;sid=system_id(condition,view,seed)
                if role=='D_gate':data=load_np(HERE/'source_arrays'/f'{sid}__D_gate.npz')
                else:
                    cdf=load_np(HERE/'confidence_cdf'/f'{sid}.npz');data,_=packet(condition,view,seed,'target',dataset,cdf)
                    np.savez_compressed(HERE/'evaluation_arrays'/f'{dataset}__{view}__{seed}__target.npz',**data)
                ps=[p for p in policies if p['condition']==condition and p['view']==view and p['training_seed']==seed];assert len(ps)==20
                acts=np.array([c.accept(data['score_matrix'][data['score_names'].tolist().index(p['score_name'])],p) for p in ps]);pred=np.broadcast_to(data['prediction'],acts.shape)
                w=c.weights(data['groups']);arrays,proof=c.bootstrap(data['y'],pred,acts,data['groups'],20261024 if role=='target' else 20261025)
                name=f'{dataset}__{view}__{seed}__{role}';ids=[p['policy_id'] for p in ps]
                np.savez_compressed(HERE/'actions'/f'{name}.npz',row_ids=data['row_ids'],groups=data['groups'],y=data['y'],weight=w,prediction=pred,accepted=acts,policy_ids=np.array(ids))
                np.savez_compressed(HERE/'bootstrap_arrays'/f'{name}.npz',policy_ids=np.array(ids),**arrays)
                dp=HERE/'bootstrap_draws'/f'{dataset}__{role}.npz'
                if dp.exists():
                    previous=load_np(dp);np.testing.assert_array_equal(previous['groups'],proof['inventory']);np.testing.assert_array_equal(previous['counts'],proof['draws'])
                else:np.savez_compressed(dp,groups=np.array(proof['inventory']),counts=proof['draws'])
                drawproof.append({'case':name,**{k:v for k,v in proof.items() if k not in ['draws','inventory']}})
                meta={'dataset':dataset,'dataset_role':role,'condition':condition,'view':view,'training_seed':seed,'case_id':name}
                index.append({**meta,'packet':f'source_arrays/{sid}__D_gate.npz' if role=='D_gate' else f'evaluation_arrays/{dataset}__{view}__{seed}__target.npz',
                              'action':f'actions/{name}.npz','bootstrap':f'bootstrap_arrays/{name}.npz'})
                values=[]
                for j,p in enumerate(ps):
                    met=c.metrics(data['y'],data['prediction'],acts[j],w);values.append(met);points.append({**meta,'policy_id':p['policy_id'],'score_name':p['score_name'],'rule':p['rule'],**met})
                    for metric in c.METRICS:intervals.append({**meta,'policy_id':p['policy_id'],'metric':metric,'point':met[metric],**c.interval(arrays[metric][:,j])})
                    for metric in [f'balanced_loss_{v}' for v in c.COSTS]:
                        cost=float(metric.split('_')[-1]);contrasts.append({**meta,'contrast':'policy_minus_reject_all','policy_id':p['policy_id'],'metric':metric,'point':met[metric]-cost,**c.interval(arrays[metric][:,j]-cost)})
                allidx=ids.index('original_centered_confidence|accept_all')
                for j,p in enumerate(ps):
                    for metric in c.METRICS:contrasts.append({**meta,'contrast':'policy_minus_same_prediction_true_accept_all','policy_id':p['policy_id'],'metric':metric,'point':values[j][metric]-values[allidx][metric],**c.interval(arrays[metric][:,j]-arrays[metric][:,allidx])})
                left=ids.index('joint_min_rank|cost:0.25')
                for score_name in ['ranked_confidence','original_centered_confidence']:
                    right=ids.index(score_name+'|cost:0.25')
                    for metric in c.METRICS:contrasts.append({**meta,'contrast':'joint_cost0.25_minus_'+score_name+'_cost0.25','policy_id':ids[left],'metric':metric,'point':values[left][metric]-values[right][metric],**c.interval(arrays[metric][:,left]-arrays[metric][:,right])})
                for mode,a in [('true_accept_all',np.ones(len(w),bool)),('true_reject_all',np.zeros(len(w),bool))]:nulls.append({**meta,'null':mode,**c.metrics(data['y'],data['prediction'],a,w)})
                print(json.dumps({'stage':'evaluated','case':name,'point_rows':len(points)}),flush=True)
    assert len(points)==1080 and sum(r['dataset_role']=='target' for r in points)==600 and len(intervals)==8640
    c.writecsv(HERE/'all_point_metrics.csv',points)
    for role in ['target','D_gate']:c.writecsv(HERE/f'{role}_metrics.csv',[r for r in points if r['dataset_role']==role])
    c.writecsv(HERE/'bootstrap_intervals.csv',intervals);c.writecsv(HERE/'bootstrap_contrasts.csv',contrasts);c.writecsv(HERE/'null_baseline_metrics.csv',nulls)
    c.writej(HERE/'case_index.json',{'cases':index});c.writej(HERE/'bootstrap_draw_information.json',{'items':drawproof})
    c.writej(HERE/'EXECUTION_STATUS.json',{'status':'COMPUTED_PENDING_INDEPENDENT_VERIFICATION','source_policies':480,'D_gate_rows':480,'target_rows':600,
      'source_validation_rows':0,'new_encoder_forward':0,'new_predictor_fits':0,'new_empirical_confidence_CDFs':24,'all3trainingseeds_retained':True,
      'bootstrap_intervals':len(intervals),'bootstrap_contrasts':len(contrasts),'new_external_or_human_ratings':0})

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['lock','source','evaluate']);args=parser.parse_args()
    with threadpool_limits(limits=4):{'lock':lock,'source':source,'evaluate':evaluate}[args.stage]()
