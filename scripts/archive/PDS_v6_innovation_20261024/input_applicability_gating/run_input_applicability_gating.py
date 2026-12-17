"""Locked v6 stages: source reference/CDF/gates first, then fixed-policy evaluation."""
from pathlib import Path
import argparse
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
from threadpoolctl import threadpool_limits
import applicability_common as c
from audit_source_and_features import scenarios,summary

HERE=c.HERE;ROOT=c.ROOT;OLD=c.OLD;V5=c.V5
SEED=20261024
TARGETS=c.CONDITIONS+['MTCMB100_using_internal_source']


def source_rows():return [json.loads(s) for s in (ROOT/'PDS_text_research_20261021/cohort.jsonl').read_text().splitlines() if s]
def system_id(encoder,condition,view):return f'{encoder}__{condition}__{view}'
def subset_order(rows,indices):return sorted(indices,key=lambda i:rows[i]['row_id'])
def data_fields(rows,indices):
    return {'row_ids':np.array([rows[i]['row_id'] for i in indices]),'groups':np.array([rows[i]['dependence_group'] for i in indices]),
            'y':np.array([rows[i]['target'] for i in indices]),'feature_row_indices':np.array(indices)}
def fixed_threshold(encoder,condition,view):
    audit=c.readj(HERE/'SOURCE_FEATURE_FEASIBILITY.json')
    found=[r for r in audit['fixed_heads'] if (r['encoder'],r['condition'],r['view'])==(encoder,condition,view)]
    assert len(found)==1;return found[0]['fixed_v5_first_split_Dselect_threshold']
def load_arrays(path):
    with np.load(path) as z:return {k:z[k].copy() for k in z.files}
def cdf_read(path):
    data=load_arrays(path)
    return [{k:data[f'{prefix}_{k}'] if k!='total' else float(data[f'{prefix}_{k}']) for k in ['values','masses','prefix','total']} for prefix in ['confidence','distance']]
def neighbors(rows,indices,features,reference_indices):
    assert not {rows[i]['dependence_group'] for i in indices}&{rows[i]['dependence_group'] for i in reference_indices}
    return c.nearest_groups(features[indices],features[reference_indices],
        [rows[i]['dependence_group'] for i in reference_indices],[rows[i]['row_id'] for i in reference_indices])
def make_packet(rows,indices,features,reference_indices,probability,threshold,cdfs=None):
    near=neighbors(rows,indices,features,reference_indices)
    data={**data_fields(rows,indices),**near,'raw_probability':np.asarray(probability),'prediction':np.asarray(probability)>=threshold}
    if cdfs is not None:
        score=c.score_components(probability,threshold,near['mean_distance'],*cdfs)
        data.update({'score_names':np.array(c.SCORES),'score_matrix':np.array([score[s] for s in c.SCORES])})
    return data


def prepare():
    assert not (HERE/'protocol.json').exists(),'Do not replace a frozen design'
    audit=c.readj(HERE/'SOURCE_FEATURE_FEASIBILITY.json');rows=source_rows();parts=scenarios(rows)
    manifest=[]
    for encoder in c.ENCODERS:
        for condition in c.CONDITIONS:
            for view in c.VIEWS:
                for role in ['D_select','D_gate','source_validation']:
                    ranked=sorted(parts[condition][role],key=lambda i:hashlib.sha256(f'20261024|neighbor-proof|{encoder}|{condition}|{view}|{role}|{rows[i]["row_id"]}'.encode()).hexdigest())[:3]
                    manifest.extend({'encoder':encoder,'condition':condition,'view':view,'role':role,'cohort_index':i,'row_id':rows[i]['row_id']} for i in ranked)
    assert len(manifest)==132
    c.writej(HERE/'source_neighbor_proof_manifest.json',manifest)
    inputs={ROOT/p for p in audit['input_hashes']}
    inputs.update([ROOT/'PDS_v6_innovation_20261024/ROUND_PROTOCOL.json',HERE/'SOURCE_FEATURE_FEASIBILITY.json',HERE/'source_role_manifest.csv',HERE/'source_role_counts.csv',HERE/'source_neighbor_proof_manifest.json',V5/'target_metrics.csv'])
    for encoder in c.ENCODERS:
        inputs.update([OLD/'encoder_controls'/encoder/'test_predictions.csv',OLD/'external_evaluation'/f'{encoder}_frozen_scores.npz'])
    inputs.add(OLD/'external_admission/MTCMB_MSDD_admitted_cohort.jsonl')
    protocol={'status':'DRAFT_FOR_ROOT_REVIEW_BEFORE_SOURCE_POLICY_AND_NEW_TARGET_CALCULATIONS','date_local':'2026-10-24','confirmatory':False,
      'authorization':'Root explicitly approved exact320source/400target/240source-validation scope before new outcomes; all historical data inspected',
      'encoders':c.ENCODERS,'conditions':c.CONDITIONS,'views':c.VIEWS,'new_encoder_or_base_classifier_fits':0,'new_deep_encoder_forward':0,
      'endpoint':'Original recorded syndrome string contains痰湿|湿痰; other recorded names are not clinically verified negatives',
      'classification':'Preserve the v5 firstsplit raw full/exam decisions at frozen Dselect thresholds; same prediction for all4gate scores and5rules',
      'source_split':'Whole groups SHA256(20261024|gate-split|group) first16hex modulo2;0Dselect/1Dgate; exact v5 firstsplit',
      'reference':'Only actual purged source-training rawL2 features, before training StandardScaler; every query group disjoint from reference',
      'neighbor':{'k_distinct_groups':10,'record_distance':'float64 1-dot/(normquery*normreference), clipped[0,2]',
        'group_distance':'minimum record cosine distance within that source group','query_distance':'arithmetic mean10closest distinct group distances',
        'ties':'ascending exact computed distance, then lexical groupID; representative record tie by lexical rowID','batch':128},
      'CDF':{'role':'Dselect only','weights':'each full Dselect dependence group total1, not class balanced','confidence':'absolute centered raw margin at fixed v5Dselect threshold',
        'midrank':'(weighted mass strictly below query+half equal mass)/total; numeric clamp[0,1]','similarity':'1-midrank(mean neighbor distance)',
        'tail_saturation':'preserved; ranked-confidence ablation controls tie effects; no target quantiles or refitting'},
      'score_families':c.SCORES,'joint_score':'min(confidence_midrank,similarity_midrank)',
      'operating_rules':['coverage:0.8','accept_all','cost:0.1','cost:0.25','cost:0.5'],
      'coverage_gate':'Dgate maximum weighted acceptance<=.8 without splitting ties; tie lowest cutoff; true rejectall if no positive feasible acceptance',
      'cost_gate':'Dgate class-balanced error+cost rejection; include trueacceptall, unique score thresholds and truerejectall; within1e-12 minimum choose lower source coverage then higher threshold',
      'shared_nulls':'acceptall repeated for each4score in core output to retain full requested grid; alltrue/allfalse action masks and constant rejection losses saved separately',
      'primary_operating_rule':'source cost0.25','primary_cost':.25,'cost_sensitivities':[.1,.5],'nominal0_8_secondary':True,
      'primary_contrasts':['joint_min_rank-cost0.25 minus ranked_confidence-cost0.25','joint_min_rank-cost0.25 minus original_centered_confidence-cost0.25'],
      'all_unfavorable_and_undefined_results_retained':True,'target_fitting_or_selection':False,
      'source_validation':'For three disease holdouts only, original internal-test records in source domains not connected to any actualtrain/dev/target group; not used by gates or CDF; all project data previously inspected, not untouched validation',
      'source_validation_counts':{co:summary(rows,parts[co]['source_validation']) for co in c.CONDITIONS},
      'planned_counts':{'base_systems':16,'source_policies':320,'D_gate_point_rows':320,'target_point_rows':400,'source_validation_point_rows':240,'empirical_CDFs':32,'new_predictor_fits':0},
      'weights':'Every entire current evaluation group total1; no accepted-subset renormalization; mixed-label group counts are not independent class samples',
      'bootstrap':{'replicates':1000,'unit':'whole dependence groups; original record weights multiplied by sampled groupcounts','target_seed':20261024,'D_gate_seed':20261025,'source_validation_seed':20261026,
        'interface':'sorted full groupinventory; np.default_rng(seed).multinomial(G,np.full(G,1/G),size1000); save inventory and countmatrix SHA; shared across scores/encoders/views',
        'metrics':c.METRICS,'interpretation':'fixed classifier/reference/CDF/policy conditional percentiles; no refitting, not full-pipeline uncertainty; Dgate estimates additionally in-sample after gate optimization'},
      'old_Platt_context':'Only copy existing v5 seed20261024 saved corresponding-view Platt80/cost.1/.25/.5 target rows; changed q>=.5 predictions make these context, not same-prediction ablations',
      'source_neighbor_proof':'132sourcequery IDs preselected by hash,3pernonempty system/role; DS/DG96checked before targets, sourcevalidation36before target cohort evaluation; brute groupminimum+top10 independently',
      'limitations':['No new external cohort or clinician ratings','Source feature proximity does not guarantee correctness or clinical applicability','Sourcevalidation absent internally; available sourcevalidation collections dependent across conditions','All cohorts previously inspected; no whole-study preregistration','Full-pipeline sampling/source uncertainty omitted','Costs hypothetical; no finite target-risk or clinical safety guarantee','Established nearest-neighbor/empirical-CDF/gating concepts applied to this task, not new estimator priority'],
      'inputs_sha256':{str(p.relative_to(ROOT)):c.sha(p) for p in sorted(inputs)}}
    c.writej(HERE/'protocol_draft.json',protocol)


def lock():
    if (HERE/'protocol.json').exists():return verify_lock()
    p=c.readj(HERE/'protocol_draft.json');p['status']='LOCKED_BEFORE_NEW_SOURCE_POLICY_AND_TARGET_CALCULATIONS'
    p['implementation_files']={name:c.sha(HERE/name) for name in ['applicability_common.py','run_input_applicability_gating.py','audit_source_and_features.py','verify_synthetic_applicability.py']}
    assert c.readj(HERE/'SYNTHETIC_VERIFICATION.json')['status']=='PASS'
    c.writej(HERE/'protocol.json',p);c.writej(HERE/'protocol_lock.json',{'protocol_sha256':c.sha(HERE/'protocol.json'),'before_new_neighbor_source_fitting_and_target_results':True,'implementation_files':p['implementation_files']})
    verify_lock()
def verify_lock():
    p=c.readj(HERE/'protocol.json');lock=c.readj(HERE/'protocol_lock.json');assert c.sha(HERE/'protocol.json')==lock['protocol_sha256']
    for name,digest in p['implementation_files'].items():assert c.sha(HERE/name)==digest,name
    for name,digest in p['inputs_sha256'].items():assert c.sha(ROOT/name)==digest,name
    return p


def brute_packet(encoder,condition,view,role,packet,features,reference,rows):
    selected=[r for r in c.readj(HERE/'source_neighbor_proof_manifest.json') if (r['encoder'],r['condition'],r['view'],r['role'])==(encoder,condition,view,role)]
    lookup={v:i for i,v in enumerate(packet['row_ids'])};errors=[]
    for record in selected:
        i=lookup[record['row_id']];result=c.brute_neighbors(features[record['cohort_index']],features[reference],
            [rows[j]['dependence_group'] for j in reference],[rows[j]['row_id'] for j in reference])
        difference=max(abs(np.array(result['neighbor_distances'])-packet['neighbor_distances'][i]))
        assert difference<1e-12
        assert list(packet['neighbor_groups'][i])==result['neighbor_groups']
        assert list(packet['neighbor_row_ids'][i])==result['neighbor_row_ids']
        assert abs(result['mean_distance']-packet['mean_distance'][i])<1e-12
        errors.append({**record,'max_distance_error':float(difference),'mean_distance_error':abs(result['mean_distance']-float(packet['mean_distance'][i])),'neighbor_group_and_record_IDs_exact':True})
    return errors


def source():
    verify_lock();assert not (HERE/'policies.json').exists(),'No overwrite of fitted source rules'
    for name in ['source_arrays','source_reference','cdf']: (HERE/name).mkdir(exist_ok=True)
    rows=source_rows();parts=scenarios(rows);policies=[];proof=[];reproduced=[];artifact_paths=[]
    oldpolicies=c.readj(V5/'policies.json')['policies']
    for encoder in c.ENCODERS:
        saved=c.readcsv(OLD/'encoder_controls'/encoder/'source_dev_predictions.csv')
        for condition in c.CONDITIONS:
            for view in c.VIEWS:
                sid=system_id(encoder,condition,view);features=np.load(OLD/'encoder_controls'/encoder/f'features_{view}.npy',mmap_mode='r')
                reference=subset_order(rows,parts[condition]['source_train']);threshold=fixed_threshold(encoder,condition,view)
                refpath=HERE/'source_reference'/f'{sid}.npz';np.savez_compressed(refpath,**data_fields(rows,reference));artifact_paths.append(refpath)
                score_lookup={r['row_id']:float(r['score']) for r in saved if r['condition']==condition and r['view']==view}
                packets={}
                for role in ['D_select','D_gate']:
                    indices=subset_order(rows,parts[condition][role]);prob=np.array([score_lookup[rows[i]['row_id']] for i in indices])
                    packet=make_packet(rows,indices,features,reference,prob,threshold)
                    if role=='D_select':
                        w=c.weights(packet['groups']);cdf_conf=c.fit_cdf(c.centered_confidence(prob,threshold),w);cdf_dist=c.fit_cdf(packet['mean_distance'],w)
                        cdfpath=HERE/'cdf'/f'{sid}.npz'
                        np.savez_compressed(cdfpath,classification_threshold=threshold,**{f'{prefix}_{k}':v for prefix,d in [('confidence',cdf_conf),('distance',cdf_dist)] for k,v in d.items()});artifact_paths.append(cdfpath)
                    components=c.score_components(prob,threshold,packet['mean_distance'],cdf_conf,cdf_dist)
                    packet.update({'score_names':np.array(c.SCORES),'score_matrix':np.array([components[s] for s in c.SCORES])})
                    packetpath=HERE/'source_arrays'/f'{sid}__{role}.npz';np.savez_compressed(packetpath,**packet);artifact_paths.append(packetpath);packets[role]=packet
                    proof.extend(brute_packet(encoder,condition,view,role,packet,features,reference,rows))
                dg=packets['D_gate'];w=c.weights(dg['groups'])
                for j,name in enumerate(c.SCORES):
                    score=dg['score_matrix'][j]
                    for rule in ['coverage:0.8','accept_all','cost:0.1','cost:0.25','cost:0.5']:
                        gate=c.coverage_gate(score,w) if rule.startswith('coverage') else ({'gate_mode':'accept_all','cutoff':None,'D_gate_realized_coverage':1.,'D_gate_optimized_loss':None,'candidate_count':1} if rule=='accept_all' else c.cost_gate(dg['y'],dg['prediction'],score,w,float(rule.split(':')[1])))
                        policies.append({'encoder':encoder,'condition':condition,'view':view,'score_family':name,'operating_rule':rule,'policy_id':f'{name}|{rule}','classification_threshold':threshold,**gate})
                        if name==c.SCORES[0] and rule=='coverage:0.8':
                            old=[p for p in oldpolicies if p['model']==encoder and p['condition']==condition and p['seed']==SEED and p['method']==('full' if view=='full_right' else 'exam') and p['nominal_source_coverage']==.8]
                            assert len(old)==1;old=old[0];assert old['gate_mode']==gate['gate_mode'] and abs(old['confidence_cutoff']-gate['cutoff'])<1e-12
                            values=c.metrics(dg['y'],dg['prediction'],c.accept(score,gate),w)
                            error=max(abs(values[k]-old['D_gate_descriptive_metrics'][k]) for k in c.METRICS)
                            assert error<1e-12;reproduced.append({'system':sid,'cutoff_error':abs(old['confidence_cutoff']-gate['cutoff']),'max_source_point_metric_error':error})
                print(json.dumps({'stage':'source_reference_CDF_gates','system':sid,'policies':len(policies),'brute_source_queries':len(proof)}),flush=True)
    assert len(policies)==320 and len(proof)==96
    c.writej(HERE/'SOURCE_NEIGHBOR_BRUTE_VERIFICATION.json',{'status':'PASS_SOURCE_DS_DG_BEFORE_TARGET','checks':proof,'source_queries':96,'target_queries':0})
    c.writej(HERE/'RAW_BASELINE_SOURCE_REPRODUCTION.json',{'status':'PASS_ALL16','checks':reproduced})
    c.writej(HERE/'policies.json',{'policies':policies,'source_only':True,'new_base_predictor_fits':0})
    c.writej(HERE/'policies_lock.json',{'policies_sha256':c.sha(HERE/'policies.json'),'protocol_sha256':c.sha(HERE/'protocol.json'),'source_artifacts_sha256':{str(p.relative_to(HERE)):c.sha(p) for p in artifact_paths},'before_any_target_neighborhood_or_new_target_metric':True})


def eval_packet(encoder,condition,view,dataset,role,packet,policies,interval_rows,contrasts,null_rows,draw_proofs):
    name=f'{encoder}__{dataset}__{view}__{role}';w=c.weights(packet['groups']);point=[];actions=[];ids=[]
    for policy in policies:
        score=packet['score_matrix'][c.SCORES.index(policy['score_family'])];ac=c.accept(score,policy);values=c.metrics(packet['y'],packet['prediction'],ac,w)
        point.append({'encoder':encoder,'condition':condition,'view':view,'target_set':dataset,'dataset_role':role,'policy_id':policy['policy_id'],'score_family':policy['score_family'],'operating_rule':policy['operating_rule'],'gate_mode':policy['gate_mode'],'cutoff':policy['cutoff'],'classification_threshold':policy['classification_threshold'],'records':len(w),'groups':len(set(packet['groups'])),**values})
        actions.append(ac);ids.append(policy['policy_id'])
    actions=np.array(actions);seed={'target':20261024,'D_gate':20261025,'source_validation':20261026}[role]
    arrays,info=c.bootstrap(packet['y'],packet['prediction'],actions,list(packet['groups']),seed)
    drawpath=HERE/'draws'/f'{dataset}__{role}.npz'
    if drawpath.exists():
        previous=load_arrays(drawpath);np.testing.assert_array_equal(previous['groups'],info['inventory']);np.testing.assert_array_equal(previous['counts'],info['draws'])
    else:np.savez_compressed(drawpath,groups=np.array(info['inventory']),counts=info['draws'])
    draw_proofs.append({'encoder':encoder,'view':view,'dataset':dataset,'role':role,**{k:v for k,v in info.items() if k not in ['draws','inventory']}})
    np.savez_compressed(HERE/'actions'/f'{name}.npz',policy_ids=np.array(ids),accepted=actions,prediction=np.broadcast_to(packet['prediction'],actions.shape),row_ids=packet['row_ids'],groups=packet['groups'],y=packet['y'],weight=w,all_true=np.ones(len(w),dtype=bool),all_false=np.zeros(len(w),dtype=bool))
    np.savez_compressed(HERE/'bootstrap_arrays'/f'{name}.npz',policy_ids=np.array(ids),**arrays)
    common={'encoder':encoder,'condition':condition,'view':view,'target_set':dataset,'dataset_role':role}
    for j,row in enumerate(point):
        for metric in c.METRICS:interval_rows.append({**common,'policy_id':ids[j],'metric':metric,'point':row[metric],**c.interval(arrays[metric][:,j])})
    lookup={pid:j for j,pid in enumerate(ids)}
    for rule in ['coverage:0.8','cost:0.1','cost:0.25','cost:0.5']:
        for reference in [c.SCORES[0],c.SCORES[1]]:
            left=f'joint_min_rank|{rule}';right=f'{reference}|{rule}';a,b=lookup[left],lookup[right]
            for metric in c.METRICS:contrasts.append({**common,'left_policy':left,'right_policy':right,'metric':metric,'point':point[a][metric]-point[b][metric],'primary':rule=='cost:0.25',**c.interval(arrays[metric][:,a]-arrays[metric][:,b])})
    for j,row in enumerate(point):
        rule=row['operating_rule']
        if rule=='accept_all':continue
        cost=.25 if rule=='coverage:0.8' else float(rule.split(':')[1]);metric=f'balanced_loss_{cost}';base=lookup[f'{row["score_family"]}|accept_all']
        for reference,values,delta in [('reject_all',arrays[metric][:,j]-cost,row[metric]-cost),('same_prediction_true_accept_all',arrays[metric][:,j]-arrays[metric][:,base],row[metric]-point[base][metric])]:
            contrasts.append({**common,'left_policy':ids[j],'right_policy':reference,'metric':metric,'point':delta,'primary':rule=='cost:0.25',**c.interval(values)})
    for baseline,a in [('true_accept_all',np.ones(len(w),dtype=bool)),('true_reject_all',np.zeros(len(w),dtype=bool))]:
        null_rows.append({**common,'baseline':baseline,**c.metrics(packet['y'],packet['prediction'],a,w)})
    return point


def evaluate():
    verify_lock();plock=c.readj(HERE/'policies_lock.json');assert c.sha(HERE/'policies.json')==plock['policies_sha256']
    for name,digest in plock['source_artifacts_sha256'].items():assert c.sha(HERE/name)==digest
    assert not (HERE/'EXECUTION_STATUS.json').exists(),'Do not overwrite completed evaluation'
    for name in ['evaluation_arrays','actions','bootstrap_arrays','draws']: (HERE/name).mkdir(exist_ok=True)
    rows=source_rows();parts=scenarios(rows);policies=c.readj(HERE/'policies.json')['policies'];intervals=[];contrasts=[];nulls=[];draw_proofs=[];results=[];proof=[]
    # Source validation comes after source gates are locked; before shifted-target evaluation.
    for encoder in c.ENCODERS:
        for condition in c.CONDITIONS:
            for view in c.VIEWS:
                sid=system_id(encoder,condition,view);these=[p for p in policies if (p['encoder'],p['condition'],p['view'])==(encoder,condition,view)];assert len(these)==20
                dg=load_arrays(HERE/'source_arrays'/f'{sid}__D_gate.npz')
                results.extend(eval_packet(encoder,condition,view,condition,'D_gate',dg,these,intervals,contrasts,nulls,draw_proofs))
                indices=subset_order(rows,parts[condition]['source_validation'])
                if not indices:continue
                features=np.load(OLD/'encoder_controls'/encoder/f'features_{view}.npy',mmap_mode='r');reference=subset_order(rows,parts[condition]['source_train']);head=joblib.load(OLD/'encoder_controls'/encoder/condition/f'{view}_head.joblib')
                probability=head['classifier'].predict_proba(head['scaler'].transform(features[indices]))[:,1]
                packet=make_packet(rows,indices,features,reference,probability,these[0]['classification_threshold'],cdf_read(HERE/'cdf'/f'{sid}.npz'))
                np.savez_compressed(HERE/'evaluation_arrays'/f'{encoder}__{condition}__{view}__source_validation.npz',**packet)
                proof.extend(brute_packet(encoder,condition,view,'source_validation',packet,features,reference,rows))
                results.extend(eval_packet(encoder,condition,view,condition,'source_validation',packet,these,intervals,contrasts,nulls,draw_proofs))
    assert len(proof)==36;c.writej(HERE/'SOURCE_VALIDATION_NEIGHBOR_BRUTE_VERIFICATION.json',{'status':'PASS_ALL36','checks':proof,'source_queries':36,'target_queries':0})
    for encoder in c.ENCODERS:
        saved=c.readcsv(OLD/'encoder_controls'/encoder/'test_predictions.csv')
        for dataset in TARGETS:
            external=dataset.startswith('MTCMB');condition='internal_group_split' if external else dataset
            selected_rows=[json.loads(s) for s in (OLD/'external_admission/MTCMB_MSDD_admitted_cohort.jsonl').read_text().splitlines() if s] if external else rows
            for view in c.VIEWS:
                sid=system_id(encoder,condition,view);these=[p for p in policies if (p['encoder'],p['condition'],p['view'])==(encoder,condition,view)]
                reference=subset_order(rows,parts[condition]['source_train']);features=np.load(OLD/'encoder_controls'/encoder/f'features_{view}.npy',mmap_mode='r')
                if external:
                    indices=subset_order(selected_rows,list(range(len(selected_rows))));external_features=np.load(OLD/'external_evaluation'/f'{encoder}_{view}_external_features.npy',mmap_mode='r')
                    assert not {selected_rows[i]['dependence_group'] for i in indices}&{rows[i]['dependence_group'] for i in reference}
                    near=c.nearest_groups(external_features[indices],features[reference],[rows[i]['dependence_group'] for i in reference],[rows[i]['row_id'] for i in reference])
                    with np.load(OLD/'external_evaluation'/f'{encoder}_frozen_scores.npz') as z:probability=z[view][indices]
                    packet={**data_fields(selected_rows,indices),**near,'raw_probability':probability,'prediction':probability>=these[0]['classification_threshold']}
                    components=c.score_components(probability,these[0]['classification_threshold'],packet['mean_distance'],*cdf_read(HERE/'cdf'/f'{sid}.npz'))
                    packet.update({'score_names':np.array(c.SCORES),'score_matrix':np.array([components[s] for s in c.SCORES])})
                else:
                    indices=subset_order(rows,parts[condition]['target']);lookup={r['row_id']:float(r['score']) for r in saved if r['condition']==condition and r['view']==view}
                    assert set(lookup)=={rows[i]['row_id'] for i in indices}
                    packet=make_packet(rows,indices,features,reference,np.array([lookup[rows[i]['row_id']] for i in indices]),these[0]['classification_threshold'],cdf_read(HERE/'cdf'/f'{sid}.npz'))
                np.savez_compressed(HERE/'evaluation_arrays'/f'{encoder}__{dataset}__{view}__target.npz',**packet)
                results.extend(eval_packet(encoder,condition,view,dataset,'target',packet,these,intervals,contrasts,nulls,draw_proofs))
                print(json.dumps({'stage':'fixed_policy_target_evaluation','system':sid,'dataset':dataset,'total_point_rows':len(results)}),flush=True)
    for role,expected in [('target',400),('D_gate',320),('source_validation',240)]:
        selected=[r for r in results if r['dataset_role']==role];assert len(selected)==expected;c.writecsv(HERE/f'{role}_metrics.csv',selected)
    assert len(results)==960 and len(intervals)==7680
    c.writecsv(HERE/'all_point_metrics.csv',results);c.writecsv(HERE/'bootstrap_intervals.csv',intervals);c.writecsv(HERE/'bootstrap_contrasts.csv',contrasts);c.writecsv(HERE/'null_baseline_metrics.csv',nulls)
    c.writej(HERE/'bootstrap_draw_information.json',{'items':draw_proofs,'target_seed':20261024,'Dgate_seed':20261025,'source_validation_seed':20261026,'counts_paired_across_encoders_views_scores':True})
    previous=c.readcsv(V5/'target_metrics.csv');context=[{**r,'context_only':'OldPlatt changes decision toq>=.5; not same-prediction gate ablation'} for r in previous if r['seed']=='20261024' and r['method'] in ['platt_full','platt_exam'] and (r['nominal_source_coverage']=='0.8' or r['objective_cost'] in ['0.1','0.25','0.5'])]
    assert len(context)==80;c.writecsv(HERE/'old_Platt_saved_target_context.csv',context)
    c.writej(HERE/'EXECUTION_STATUS.json',{'status':'COMPUTED_PENDING_ROOT_INDEPENDENT_REVIEW','source_policies':320,'target_rows':400,'D_gate_rows':320,'source_validation_rows':240,'bootstrap_interval_rows':len(intervals),'bootstrap_contrast_rows':len(contrasts),'null_baseline_rows':len(nulls),'new_encoder_forward':0,'new_base_classifier_fits':0,'new_CDFs':32,'neighbor_source_proof_queries':132,'target_fitting_or_selection':False,'no_new_external_or_human_ratings':True})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','lock','source','evaluate','all']);args=parser.parse_args()
    with threadpool_limits(limits=4):
        if args.stage=='all':lock();source();evaluate()
        else:{'prepare':prepare,'lock':lock,'source':source,'evaluate':evaluate}[args.stage]()


if __name__=='__main__':main()
