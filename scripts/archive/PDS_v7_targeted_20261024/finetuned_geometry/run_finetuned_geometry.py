"""Retained fine-checkpoint geometry gates with unchanged saved predictions."""
from pathlib import Path
import argparse, hashlib, importlib.util, json, os, sys
from datetime import datetime, timezone
sys.dont_write_bytecode=True
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import numpy as np
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
PRIMARY=ROOT/'PDS_v6_innovation_20261024/input_applicability_gating'
BASE=ROOT/'PDS_v6_innovation_20261024/fine_score_gate_extension'
FINE=ROOT/'PDS_v5_robustness_20261024/finetuned_replication'
spec=importlib.util.spec_from_file_location('fixed_primary_gate_helpers',PRIMARY/'applicability_common.py')
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
SEEDS=[20261024,20261025,20261026]
TARGETS=c.CONDITIONS+['MTCMB100_using_internal_source']
VIEWS=['full','exam'];RULES=['coverage:0.8','accept_all','cost:0.1','cost:0.25','cost:0.5']

def load_np(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def system_id(condition,view,seed):return f'{condition}__{view}__{seed}'
def feature_path(condition,view,seed,role):return HERE/'features'/f'{system_id(condition,view,seed)}__{role}.npz'
def basepath(condition,view,seed,role,target=None):
    if target is not None:return BASE/'evaluation_arrays'/f'{target}__{view}__{seed}__target.npz'
    return BASE/'source_arrays'/f'{system_id(condition,view,seed)}__{role}.npz'
def paths():
    out=[HERE.parent/'ROUND_PROTOCOL.json',HERE/'EXTRACTION_PROTOCOL.json',HERE/'EXTRACTION_PROTOCOL_LOCK.json',HERE/'extract_finetuned_features.py',
         HERE/'SOURCE_FEATURES_COMPLETE.json',HERE/'FEATURE_ROLE_MANIFEST.json',HERE/'export_geometry_pairs.py',PRIMARY/'applicability_common.py',BASE/'protocol.json',BASE/'protocol_lock.json',
         BASE/'policies.json',BASE/'case_index.json',BASE/'bootstrap_draw_information.json',BASE/'target_metrics.csv',BASE/'D_gate_metrics.csv',
         FINE/'partition_manifest.csv',FINE/'policy_evaluation/policies.json']
    for condition in c.CONDITIONS:
        for view in VIEWS:
            for seed in SEEDS:
                sid=system_id(condition,view,seed)
                out += [FINE/'fits'/sid/'scores.csv',HERE/'source_replays'/f'{sid}.json']
                out += [feature_path(condition,view,seed,r) for r in ['source_train','D_select','D_gate']]
                out += [basepath(condition,view,seed,r) for r in ['D_select','D_gate']]
    for x in c.readj(BASE/'case_index.json')['cases']:
        out += [BASE/x[k] for k in ['packet','action','bootstrap']]
    return sorted(set(out))

def lock():
    assert not (HERE/'protocol.json').exists() and not (HERE/'policies.json').exists()
    assert c.readj(HERE/'SOURCE_FEATURES_COMPLETE.json')['status']=='PASS_ALL24_SOURCE_REPLAYS_AND_FEATURE_EXTRACTION'
    assert not list((HERE/'features').glob('*__target.npz')) and not list((HERE/'features').glob('*__MTCMB100.npz'))
    assert all(p.exists() for p in paths()), {'missing':[str(p) for p in paths() if not p.exists()]}
    audit=[]
    for condition in c.CONDITIONS:
        for view in VIEWS:
            for seed in SEEDS:
                sid=system_id(condition,view,seed)
                for role in ['D_select','D_gate']:
                    ids=load_np(basepath(condition,view,seed,role))['row_ids']
                    selected=sorted(ids,key=lambda x:hashlib.sha256(f'20261024|fine-geometry-audit|{sid}|{role}|{x}'.encode()).hexdigest())[:3]
                    audit.append({'condition':condition,'view':view,'training_seed':seed,'role':role,'dataset':condition,'row_ids':selected})
    for dataset in TARGETS:
        condition='internal_group_split' if dataset.startswith('MTCMB') else dataset
        for view in VIEWS:
            for seed in SEEDS:
                sid=system_id(condition,view,seed);ids=load_np(basepath(condition,view,seed,'target',dataset))['row_ids']
                selected=sorted(ids,key=lambda x:hashlib.sha256(f'20261024|fine-geometry-audit|{sid}|{dataset}|{x}'.encode()).hexdigest())[:2]
                audit.append({'condition':condition,'view':view,'training_seed':seed,'role':'target','dataset':dataset,'row_ids':selected})
    c.writej(HERE/'NN_AUDIT_MANIFEST.json',{'hash_rule':'sha256(20261024|fine-geometry-audit|system|role-or-target|rowid)','items':audit,'source_queries':144,'target_queries':60})
    protocol={'status':'LOCKED_AFTER_SOURCE_FEATURE_EXTRACTION_BEFORE_ANY_NEW_NEIGHBOR_CDF_POLICY_OR_TARGET_FEATURE_OUTCOME',
      'locked_utc':datetime.now(timezone.utc).isoformat(),'scope':'All24 own retained fine-tuned checkpoints; post-final_norm mean/L2 source and target geometry; same saved classifiers as v6',
      'endpoint':'Exact original name contains痰湿|湿痰; other recorded names are not clinically adjudicated negatives',
      'new_predictor_fits':0,'encoder_forward_passes':'New, actual retained-checkpoint CPU/MPS passes; counters include failed attempts and repeated source checks',
      'geometry':'float64 cosine clip[0,2]; min per actual source_train dependence group; mean k10 groups; stable groupID then within-group rowID ties. No target reference/fitting.',
      'row_alignment':'Output packet order exactly old v6 fine packet; align own features and saved CSV bijectively by row_id and assert group/y; references actual source_train only',
      'classification':'Preserve saved probability/prediction/threshold exactly; raw and ranked confidence score arrays and every corresponding source policy/action are geometry-invariant negative controls',
      'CDF':'Own fixed classifier Dselect confidence plus own checkpoint Dselect distance weighted midrank, full-group-total-one weights, half tie mass; same empirical equations as v6',
      'scores':c.SCORES,'operating_rules':RULES,'primary_cost':.25,
      'gate_selection':'Same v6 coverage and cost selectors; true accept-all/reject-all candidates; loss ties within1e-12 prefer lower source coverage then higher cutoff',
      'planned_counts':{'source_policies':480,'D_gate_rows':480,'target_rows':600,'source_validation_rows':0,'base_predictors':24},
      'primary_contrasts':['task geometry minus frozen-base geometry at same joint cost.25','joint minus ranked confidence at cost.25','joint minus original confidence at cost.25'],
      'bootstrap':{'replicates':1000,'target_seed':20261024,'D_gate_seed':20261025,'algorithm':'np.default_rng(seed).multinomial(G,full(G,1/G),1000); sorted full-group inventory; same arrays as v6',
        'metrics':c.METRICS,'pairing':'Same case and draw across geometries, scores, views, seeds; independent source and target streams','conditional':True},
      'negative_controls':['raw/ranked scores array_equal to v6 on all packets','all raw/ranked 5-rule gates/actions unchanged','genuine accept-all actions/predictions/metrics/bootstrap unchanged across all4 repeated score rows'],
      'NN_brute_audit':'fixed hash source144/target60 queries in principal checks plus independent reviewer separately locked156 queries',
      'target_encoding_guard':'all24 source replay+features complete, then source policies locked, then target extraction; target feature hashes locked before neighbor calculation',
      'all_targets_previously_inspected':True,'all_results_exploratory':True,'no_target_or_cost_selection':True,'no_new_external_or_human_or_clinical_validation':True,
      'input_sha256':{str(p.relative_to(ROOT)):c.sha(p) for p in paths()},'NN_manifest_sha256':c.sha(HERE/'NN_AUDIT_MANIFEST.json')}
    c.writej(HERE/'protocol.json',protocol);c.writej(HERE/'protocol_lock.json',{'protocol_sha256':c.sha(HERE/'protocol.json'),'analysis_script_sha256':c.sha(Path(__file__)),
        'before_source_neighbor_CDF_gate_and_target_feature_calculation':True})
    print(json.dumps({'stage':'locked','protocol_sha256':c.sha(HERE/'protocol.json'),'input_files':len(protocol['input_sha256'])}),flush=True)

def verify_lock():
    lock=c.readj(HERE/'protocol_lock.json');assert lock['protocol_sha256']==c.sha(HERE/'protocol.json')
    assert lock['analysis_script_sha256']==c.sha(Path(__file__))
    protocol=c.readj(HERE/'protocol.json');assert protocol['NN_manifest_sha256']==c.sha(HERE/'NN_AUDIT_MANIFEST.json')
    for path,digest in protocol['input_sha256'].items():assert c.sha(ROOT/path)==digest,path

def packet(condition,view,seed,role,target=None,confidence_cdf=None):
    base=load_np(basepath(condition,view,seed,role,target));sid=system_id(condition,view,seed)
    frole='MTCMB100' if target and target.startswith('MTCMB') else ('target' if target else role)
    own=load_np(feature_path(condition,view,seed,frole));ref=load_np(feature_path(condition,view,seed,'source_train'))
    ix={r:i for i,r in enumerate(own['row_ids'])};assert len(ix)==len(own['row_ids'])==len(base['row_ids']) and set(ix)==set(base['row_ids'])
    order=[ix[r] for r in base['row_ids']]
    np.testing.assert_array_equal(own['groups'][order],base['groups']);np.testing.assert_array_equal(own['y'][order],base['y'])
    assert not set(base['groups'])&set(ref['groups'])
    query=own['features'][order];neighbors=c.nearest_groups(query,ref['features'],ref['groups'],ref['row_ids'],k=10)
    split='MTCMB100' if target and target.startswith('MTCMB') else ('target' if target else role)
    rr=[r for r in c.readcsv(FINE/'fits'/sid/'scores.csv') if r['split']==split];lookup={r['row_id']:r for r in rr}
    assert len(lookup)==len(rr)==len(base['row_ids']) and set(lookup)==set(base['row_ids'])
    aligned=[lookup[r] for r in base['row_ids']];probability=np.array([float(r['score']) for r in aligned])
    threshold=float(base['classification_threshold']);prediction=probability>=threshold
    assert all(float(r['threshold'])==threshold and r['dependence_group']==g and int(r['target'])==y for r,g,y in zip(aligned,base['groups'],base['y']))
    np.testing.assert_array_equal(probability,base['raw_probability']);np.testing.assert_array_equal(prediction,base['prediction'])
    raw=c.centered_confidence(probability,threshold);w=c.weights(base['groups'])
    if confidence_cdf is None:
        cc=c.fit_cdf(raw,w);dd=c.fit_cdf(neighbors['mean_distance'],w)
        confidence_cdf={**{'confidence_'+k:v for k,v in cc.items()},**{'distance_'+k:v for k,v in dd.items()}}
    cc={k:confidence_cdf['confidence_'+k] for k in ['values','masses','prefix','total']};dd={k:confidence_cdf['distance_'+k] for k in ['values','masses','prefix','total']}
    scores=c.score_components(probability,threshold,neighbors['mean_distance'],cc,dd)
    for name in ['original_centered_confidence','ranked_confidence']:
        np.testing.assert_array_equal(scores[name],base['score_matrix'][base['score_names'].tolist().index(name)])
    out={k:base[k].copy() for k in ['row_ids','groups','y']}
    out.update({'raw_probability':probability,'prediction':prediction,'classification_threshold':threshold,'score_names':np.array(c.SCORES),'score_matrix':np.array([scores[n] for n in c.SCORES]),**neighbors})
    item=next(r for r in c.readj(HERE/'NN_AUDIT_MANIFEST.json')['items'] if r['condition']==condition and r['view']==view and r['training_seed']==seed and r['role']==('target' if target else role) and r['dataset']==(target or condition))
    audit=[]
    for rid in item['row_ids']:
        i=out['row_ids'].tolist().index(rid);brute=c.brute_neighbors(query[i],ref['features'],ref['groups'],ref['row_ids'],10)
        np.testing.assert_allclose(brute['neighbor_distances'],out['neighbor_distances'][i],rtol=0,atol=1e-12)
        assert brute['neighbor_groups']==out['neighbor_groups'][i].tolist() and brute['neighbor_row_ids']==out['neighbor_row_ids'][i].tolist()
        assert abs(brute['mean_distance']-out['mean_distance'][i])<1e-12
        audit.append({'row_id':rid,'distance_maxabs_difference':float(np.max(abs(np.array(brute['neighbor_distances'])-out['neighbor_distances'][i]))),'status':'PASS'})
    folder=HERE/'NN_audits';folder.mkdir(exist_ok=True)
    c.writej(folder/f'{sid}__{target or role}.json',{'status':'PASS_FIXED_QUERY_EXPLICIT_GROUP_BRUTE','queries':audit,'source_reference_path':str(feature_path(condition,view,seed,'source_train').relative_to(HERE))})
    return out,confidence_cdf

def source():
    verify_lock();assert not (HERE/'policies.json').exists()
    for name in ['source_arrays','cdf']:(HERE/name).mkdir(exist_ok=True)
    policies=[];artifacts=[]
    for seed in SEEDS:
        for condition in c.CONDITIONS:
            for view in VIEWS:
                sid=system_id(condition,view,seed);ds,cdf=packet(condition,view,seed,'D_select');dg,_=packet(condition,view,seed,'D_gate',confidence_cdf=cdf)
                assert not set(ds['groups'])&set(dg['groups'])
                for role,data in [('D_select',ds),('D_gate',dg)]:
                    p=HERE/'source_arrays'/f'{sid}__{role}.npz';np.savez_compressed(p,**data);artifacts.append(p)
                p=HERE/'cdf'/f'{sid}.npz';np.savez_compressed(p,**cdf);artifacts.append(p)
                w=c.weights(dg['groups'])
                for j,score_name in enumerate(c.SCORES):
                    score=dg['score_matrix'][j]
                    for rule in RULES:
                        if rule=='coverage:0.8':gate=c.coverage_gate(score,w,.8)
                        elif rule=='accept_all':gate={'gate_mode':'accept_all','cutoff':None,'D_gate_realized_coverage':1.,'D_gate_optimized_loss':None,'candidate_count':1}
                        else:gate=c.cost_gate(dg['y'],dg['prediction'],score,w,float(rule.split(':')[1]))
                        policies.append({'condition':condition,'view':view,'training_seed':seed,'score_name':score_name,'rule':rule,
                                         'policy_id':score_name+'|'+rule,'classification_threshold':float(dg['classification_threshold']),**gate})
                print(json.dumps({'stage':'fine_geometry_source_fixed','system':sid,'policies':len(policies)}),flush=True)
    assert len(policies)==480;c.writej(HERE/'policies.json',{'policies':policies})
    baseline=c.readj(BASE/'policies.json')['policies']
    def pkey(p):return p['condition'],p['view'],p['training_seed'],p['score_name'],p['rule']
    old={pkey(p):p for p in baseline};checked=0
    for p in policies:
        if p['score_name'] in ['original_centered_confidence','ranked_confidence'] or p['rule']=='accept_all':
            assert p==old[pkey(p)],('Geometry-invariant source policy changed',pkey(p));checked+=1
    c.writej(HERE/'SOURCE_POLICY_NEGATIVE_CONTROLS.json',{'status':'PASS_UNCHANGED_CONFIDENCE_AND_ACCEPT_ALL_POLICIES','checked_policy_rows':checked,'raw_rank_policy_rows':240,'allscore_accept_all_policy_rows':96,'rows_overlap_not_independent':True})
    c.writej(HERE/'policies_lock.json',{'protocol_sha256':c.sha(HERE/'protocol.json'),'policies_sha256':c.sha(HERE/'policies.json'),
                                     'source_artifact_sha256':{str(p.relative_to(HERE)):c.sha(p) for p in artifacts},'source_features_complete_sha256':c.sha(HERE/'SOURCE_FEATURES_COMPLETE.json'),'before_any_target_encoder_features':True})

def reporting_summary():
    rows=c.readcsv(HERE/'geometry_paired_comparisons.csv');assert len(rows)==600
    primary=[r for r in rows if r['score_name']=='joint_min_rank' and r['rule']=='cost:0.25'];assert len(primary)==30
    target=c.readcsv(HERE/'target_metrics.csv');lookup={(r['case_id'],r['policy_id']):r for r in target}
    def summarize(items):
        risks=np.array([float(r['finetuned_geometry_balanced_loss_0.25']) for r in items]);d=np.array([float(r['paired_delta_balanced_loss_0.25']) for r in items])
        better_confidence=0;useful=0
        for r in items:
            own=lookup[r['case_id'],'joint_min_rank|cost:0.25'];raw=lookup[r['case_id'],'original_centered_confidence|cost:0.25'];rank=lookup[r['case_id'],'ranked_confidence|cost:0.25']
            risk=float(own['balanced_loss_0.25']);bc=risk<min(float(raw['balanced_loss_0.25']),float(rank['balanced_loss_0.25']))-1e-12
            better_confidence+=int(bc)
            useful+=int(bc and risk<.25-1e-12 and risk<float(lookup[r['case_id'],'original_centered_confidence|accept_all']['balanced_loss_0.25'])-1e-12 and float(own['positive_correct_accepted_yield'])>0 and float(own['other_correct_accepted_yield'])>0)
        return {'evaluation_configurations':len(items),'task_loss_lower_than_base':int((d < -1e-12).sum()),'task_loss_equal_base':int((abs(d)<=1e-12).sum()),'task_loss_higher_than_base':int((d>1e-12).sum()),
                'task_joint_loss_below_reject_all':int((risks<.25-1e-12).sum()),'task_joint_loss_equal_reject_all':int((abs(risks-.25)<=1e-12).sum()),'task_joint_loss_above_reject_all':int((risks>.25+1e-12).sum()),
                'task_joint_zero_acceptance':sum(float(r['finetuned_geometry_coverage'])==0 for r in items),'task_joint_better_than_both_confidence_gates':better_confidence,'qualified_useful_point_cells':useful}
    ledger_paths=sorted((HERE/'forward_ledgers').glob('*.json'));assert len(ledger_paths)==48
    ledgers=[c.readj(p) for p in ledger_paths];assert all(r['status']=='COMPLETED' for r in ledgers)
    failed=c.readj(HERE/'attempt_history/source_stress01_sandbox_MPS_unavailable/FAILURE_RECORD.json')
    stress=c.readj(HERE/'SOURCE_API_STRESS_RESULT.json');profile=c.readj(HERE/'SOURCE_BATCH_PROFILE_RESULT.json')
    prior_batches=failed['completed_CPU_encoder_forward_batches']+stress['new_encoder_forward_batches']+profile['new_encoder_forward_batches']
    prior_records=failed['completed_CPU_encoder_forward_record_processing_count']+stress['new_encoder_forward_record_processing_count']+profile['new_encoder_forward_record_processing_count']
    counts={'completed_encoder_forward_batches':sum(r['completed_encoder_forward_batches'] for r in ledgers)+prior_batches,
            'completed_encoder_forward_record_processing_count':sum(r['completed_encoder_forward_record_processing_count'] for r in ledgers)+prior_records,
            'completed_source_encoder_forward_batches':sum(r['completed_source_encoder_forward_batches'] for r in ledgers)+prior_batches,
            'completed_source_encoder_forward_record_processing_count':sum(r['completed_source_encoder_forward_record_processing_count'] for r in ledgers)+prior_records,
            'completed_target_encoder_forward_batches':sum(r['completed_target_encoder_forward_batches'] for r in ledgers),
            'completed_target_encoder_forward_record_processing_count':sum(r['completed_target_encoder_forward_record_processing_count'] for r in ledgers),
            'preformal_source_stress_and_failed_attempt_batches':prior_batches,'preformal_source_stress_and_failed_attempt_records':prior_records,
            'source_CPU_MPS_replay_unique_row_run_checks':72,'source_CPU_MPS_replay_encoder_record_processing_count':144,
            'source_feature_encoder_record_processing_count':81654,'target_feature_encoder_record_processing_count':35340,
            'source_failed_initial_sandbox_attempt_records':3,'new_training':0,'counts_are_repeated_model_processing_not_patients':True}
    assert counts['completed_encoder_forward_record_processing_count']==117255
    c.writej(HERE/'FORWARD_COUNTS.json',counts)
    summary={'status':'COMPUTED_PENDING_INDEPENDENT_VERIFICATION','scope':'All24 retained fine checkpoint own post-final_norm geometry; no new training; all previously inspected targets exploratory',
             'all30_primary':summarize(primary),'internal6_primary':summarize([r for r in primary if r['dataset']=='internal_group_split']),
             'shifted24_primary':summarize([r for r in primary if r['dataset']!='internal_group_split']),
             'all30_primary_rows':primary,'forward_counts':counts,'complete_source_policies':480,'complete_target_rows':600,
             'complete_D_gate_rows':480,'target_geometry_paired_CI_rows':4800,'metrics':c.METRICS,'negative_controls':c.readj(HERE/'PAIRED_REPORTING_SUMMARY.json'),
             'interpretation':'Configuration counts are dependent summaries, not patients/trials/significance. All costs hypothetical; intervals conditional on fixed models/references/CDFs/gates. No geometry or cost selected by target outcomes.'}
    c.writej(HERE/'REPORTING_SUMMARY.json',summary)

def evaluate():
    verify_lock();plock=c.readj(HERE/'policies_lock.json');assert c.sha(HERE/'policies.json')==plock['policies_sha256']
    assert c.readj(HERE/'TARGET_FEATURES_COMPLETE.json')['status']=='COMPLETED_TARGET_FEATURE_EXTRACTION_PENDING_NUMERIC_VERIFICATION'
    target_features=sorted(list((HERE/'features').glob('*__target.npz'))+list((HERE/'features').glob('*__MTCMB100.npz')))
    assert len(target_features)==30 and not (HERE/'TARGET_FEATURES_LOCK_BEFORE_GEOMETRY.json').exists()
    c.writej(HERE/'TARGET_FEATURES_LOCK_BEFORE_GEOMETRY.json',{'target_feature_sha256':{str(p.relative_to(HERE)):c.sha(p) for p in target_features},'completion_sha256':c.sha(HERE/'TARGET_FEATURES_COMPLETE.json'),'source_policies_sha256':c.sha(HERE/'policies.json'),'analysis_protocol_sha256':c.sha(HERE/'protocol.json'),'before_target_neighbor_or_gate_outcome':True})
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
                    cdf=load_np(HERE/'cdf'/f'{sid}.npz');data,_=packet(condition,view,seed,'target',dataset,cdf)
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
      'source_validation_rows':0,'new_encoder_forward':'see exact forward ledgers and counts','new_predictor_fits':0,'new_empirical_confidence_CDFs':24,'all3trainingseeds_retained':True,
      'bootstrap_intervals':len(intervals),'bootstrap_contrasts':len(contrasts),'new_external_or_human_ratings':0})

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['lock','source','evaluate','report']);args=parser.parse_args()
    with threadpool_limits(limits=4):{'lock':lock,'source':source,'evaluate':evaluate,'report':reporting_summary}[args.stage]()
