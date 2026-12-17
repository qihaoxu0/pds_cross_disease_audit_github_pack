"""Locked source-only policy replication for all 24 end-to-end model fits.

Reads score CSVs; does not train an encoder or choose a target-favorable model.
"""
from pathlib import Path
from collections import Counter
import argparse
import csv
import hashlib
import importlib.util
import json
import sys
import numpy as np
from scipy.special import expit

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
OUT=HERE/'policy_evaluation'
SOURCE=HERE.parent/'source_policy_stability'
spec=importlib.util.spec_from_file_location('locked_policy_functions',SOURCE/'run_source_policy_stability.py')
policy=importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)
SEEDS=[20261024,20261025,20261026]
CONDITIONS=policy.CONDITIONS
TARGETS=policy.TARGETS
METRICS=['balanced_loss_0.1','balanced_loss_0.25','balanced_loss_0.5','coverage',
         'positive_coverage','other_coverage','positive_correct_accepted_yield','other_correct_accepted_yield']


def readj(path): return policy.readj(path)
def writej(path,obj): return policy.writej(path,obj)
def sha(path): return policy.sha(path)


def csvread(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def input_paths():
    return [HERE/'fits'/f'{condition}__{view}__{seed}'/'scores.csv'
            for seed in SEEDS for condition in CONDITIONS for view in ('full','exam')]


def verify_protocol():
    assert sha(OUT/'protocol.json')==readj(OUT/'protocol_lock.json')['protocol_sha256']
    protocol=readj(OUT/'protocol.json')
    assert sha(SOURCE/'protocol.json')==protocol['policy_specification_sha256']
    assert sha(SOURCE/'run_source_policy_stability.py')==protocol['policy_implementation_sha256']
    assert sha(HERE/'protocol.json')==protocol['training_protocol_sha256']
    if (OUT/'implementation_lock.json').exists():
        assert sha(Path(__file__))==readj(OUT/'implementation_lock.json')['script_sha256']
    return protocol


def prepare():
    verify_protocol()
    path=OUT/'implementation_lock.json'
    if path.exists():
        print('Implementation lock already present and verified.'); return
    writej(path,{'script_sha256':sha(Path(__file__)),'policy_protocol_sha256':sha(OUT/'protocol.json'),
                 'scores_files_present_at_implementation_lock':[str(p.relative_to(HERE)) for p in input_paths() if p.exists()],
                 'policy_protocol_already_locked_before_any_scores':True})
    print(json.dumps({'stage':'implementation_locked','script_sha256':sha(Path(__file__))}),flush=True)


def load_pair(condition,seed,split):
    byview={}
    for view in ('full','exam'):
        path=HERE/'fits'/f'{condition}__{view}__{seed}'/'scores.csv'
        rows=[r for r in csvread(path) if r['split']==split]
        assert rows, (condition,seed,view,split)
        assert len(rows)==len({r['row_id'] for r in rows})
        assert {r['model'] for r in rows}=={'mmbert_finetuned'}
        assert {int(r['training_seed']) for r in rows}=={seed}
        assert {r['condition'] for r in rows}=={condition}
        assert {r['view'] for r in rows}=={view}
        byview[view]={r['row_id']:r for r in rows}
    assert set(byview['full'])==set(byview['exam'])
    ids=sorted(byview['full'])
    full=[byview['full'][i] for i in ids]; exam=[byview['exam'][i] for i in ids]
    assert all((f['target'],f['dependence_group'])==(e['target'],e['dependence_group']) for f,e in zip(full,exam))
    groups=[r['dependence_group'] for r in full]
    expected=policy.old.weights(groups)
    for rows in (full,exam):
        supplied=np.array([float(r['group_evaluation_weight']) for r in rows])
        np.testing.assert_allclose(supplied,expected,rtol=0,atol=1e-14)
        logits=np.array([[float(r['logit0']),float(r['logit1'])] for r in rows])
        np.testing.assert_allclose(expit(logits[:,1]-logits[:,0]),[float(r['score']) for r in rows],rtol=0,atol=1e-6)
    return {'ids':ids,'groups':groups,'y':np.array([int(r['target']) for r in full]),
            'full':np.array([float(r['score']) for r in full]),'exam':np.array([float(r['score']) for r in exam])}, \
           {v:float(next(iter(byview[v].values()))['threshold']) for v in ('full','exam')}


def calibrate():
    prepare()
    assert not (OUT/'policies.json').exists(), 'Refuse to overwrite source policies'
    missing=[str(p) for p in input_paths() if not p.exists()]
    assert not missing, {'missing_required_scores':missing}
    policies=[]; fits=[]; calmetrics=[]; isolation=[]
    manifest=csvread(HERE/'partition_manifest.csv')
    for seed in SEEDS:
        for condition in CONDITIONS:
            ds,recorded=load_pair(condition,seed,'D_select')
            dg,_=load_pair(condition,seed,'D_gate')
            train_groups={r['dependence_group'] for r in manifest if r['condition']==condition and r['split']=='source_train'}
            target_groups={r['dependence_group'] for r in manifest if r['condition']==condition and r['split']=='target'}
            gs,gg=set(ds['groups']),set(dg['groups'])
            assert not gs&gg and not(gs|gg)&train_groups and not(gs|gg)&target_groups
            for label,data in [('D_select',ds),('D_gate',dg)]:
                expected={r['row_id'] for r in manifest if r['condition']==condition and r['split']==label}
                assert set(data['ids'])==expected
                flags=policy.partition(data['groups'],20261024)
                assert np.all(flags==(0 if label=='D_select' else 1))
            assert set(ds['y'])=={0,1} and set(dg['y'])=={0,1}
            ws,wg=policy.old.weights(ds['groups']),policy.old.weights(dg['groups'])
            thresholds={v:policy.old.dev_threshold(ds['y'],ds[v],ws) for v in ('full','exam')}
            for view in ('full','exam'):
                assert abs(thresholds[view]-recorded[view])<1e-12
            calibrators={}
            for view in ('full','exam'):
                fit=policy.fit_platt(ds,view,ws)
                fit.update({'model':'mmbert_finetuned','condition':condition,'training_seed':seed,'view':view})
                fits.append(fit); calibrators[view]=fit
            acts,qs=policy.actions(dg,thresholds,calibrators)
            for view in ('full','exam'):
                for kind,score in [('raw',dg[view]),('balanced_risk_Platt',qs[view])]:
                    calmetrics.append({'condition':condition,'training_seed':seed,'view':view,'score_kind':kind,
                                       'evaluation':'D_gate',**policy.probability_metrics(dg['y'],score,wg)})
            common={'model':'mmbert_finetuned','condition':condition,'training_seed':seed,
                    'classification_thresholds':thresholds,
                    'calibrators':{v:{'slope':f['slope'],'intercept':f['intercept']} for v,f in calibrators.items()},
                    'D_select_records':len(ds['y']),'D_gate_records':len(dg['y']),
                    'D_select_row_ids_sha256':policy.digest_ids(ds['ids']),
                    'D_gate_row_ids_sha256':policy.digest_ids(dg['ids'])}
            for method,(prediction,confidence,eligible) in acts.items():
                for coverage in policy.COVERAGES:
                    cutoff,realized=policy.old.cutoff_for(confidence,eligible,wg,coverage)
                    gate={'gate_mode':'accept_all' if cutoff==0 else 'threshold',
                          'confidence_cutoff':None if cutoff==0 else cutoff}
                    accepted=policy.accept(confidence,eligible,gate)
                    policies.append({**common,'method':method,'policy_id':f'{method}|coverage:{coverage}',
                                     'selection_rule':'nominal_source_coverage','nominal_source_coverage':coverage,
                                     'objective_cost':None,**gate,'D_gate_realized_coverage':realized,
                                     'D_gate_descriptive_metrics':policy.old.metric(dg['y'],prediction,accepted,wg)})
            for method in policy.CAL_METHODS:
                prediction,confidence,eligible=acts[method]
                for cost in policy.COSTS:
                    gate=policy.cost_gate(dg['y'],prediction,confidence,wg,cost)
                    accepted=policy.accept(confidence,eligible,gate)
                    policies.append({**common,'method':method,'policy_id':f'{method}|cost:{cost}',
                                     'selection_rule':'source_balanced_loss','nominal_source_coverage':None,
                                     'objective_cost':cost,**gate,
                                     'D_gate_descriptive_metrics':policy.old.metric(dg['y'],prediction,accepted,wg)})
            isolation.append({'condition':condition,'training_seed':seed,'D_select_D_gate_train_target_disjoint':True,
                              'threshold_recomputed_matches_training_csv':True})
            print(json.dumps({'stage':'calibrated','condition':condition,'training_seed':seed,'cumulative_Platt_fits':len(fits)}),flush=True)
    assert len(fits)==24 and len(policies)==576
    writej(OUT/'calibrators.json',{'fits':fits})
    writej(OUT/'policies.json',{'policies':policies})
    writej(OUT/'source_isolation_checks.json',{'checks':isolation})
    policy.csvwrite(OUT/'source_calibration_metrics.csv',calmetrics)
    writej(OUT/'policies_lock.json',{'policies_sha256':sha(OUT/'policies.json'),
                                    'calibrators_sha256':sha(OUT/'calibrators.json'),
                                    'input_score_hashes':{str(p.relative_to(HERE)):sha(p) for p in input_paths()},
                                    'all_source_parameters_frozen_before_policy_target_evaluation':True})


def bootstrap_metrics(data,predictions,acceptance):
    groups=sorted(set(data['groups'])); lookup={g:i for i,g in enumerate(groups)}
    which=np.array([lookup[g] for g in data['groups']]); n=len(groups)
    weight=policy.old.weights(data['groups'])
    y=data['y']; k=len(predictions)
    rng=np.random.default_rng(20261024)
    draws=rng.multinomial(n,np.full(n,1/n),size=1000)
    denominators=[]; accepted=[]; errors=[]
    for label in (0,1):
        w=weight*(y==label)
        total=np.bincount(which,weights=w,minlength=n)
        ac=np.array([np.bincount(which,weights=w*a,minlength=n) for a in acceptance])
        er=np.array([np.bincount(which,weights=w*a*(p!=y),minlength=n) for p,a in zip(predictions,acceptance)])
        denominators.append(draws@total)
        accepted.append(draws@ac.T)
        errors.append(draws@er.T)
    d0,d1=denominators
    with np.errstate(divide='ignore',invalid='ignore'):
        c0=accepted[0]/d0[:,None]; c1=accepted[1]/d1[:,None]
        e0=errors[0]/d0[:,None]; e1=errors[1]/d1[:,None]
        result={'coverage':(accepted[0]+accepted[1])/(d0+d1)[:,None],
                'positive_coverage':c1,'other_coverage':c0,
                'positive_correct_accepted_yield':c1-e1,'other_correct_accepted_yield':c0-e0}
        for cost in policy.COSTS:
            result[f'balanced_loss_{cost}']=.5*(e0+e1+cost*(2-c0-c1))
    bad=(d0<=0)|(d1<=0)
    for key in result:
        result[key][bad,:]=np.nan
    info={'group_count':n,'group_inventory_sha256':policy.digest_ids(groups),
          'paired_draws_sha256':hashlib.sha256(draws.tobytes()).hexdigest(),
          'valid_both_class_draws':int(sum(~bad)), 'reps':1000}
    return result,info


def interval(values):
    valid=np.asarray(values)[np.isfinite(values)]
    return {'valid_draws':len(valid),'lower':float(np.quantile(valid,.025)) if len(valid) else None,
            'upper':float(np.quantile(valid,.975)) if len(valid) else None}


def evaluate():
    verify_protocol()
    assert not (OUT/'target_metrics.csv').exists(), 'Refuse to overwrite policy evaluation'
    locked=readj(OUT/'policies_lock.json')
    assert sha(OUT/'policies.json')==locked['policies_sha256']
    assert sha(OUT/'calibrators.json')==locked['calibrators_sha256']
    for name,digest in locked['input_score_hashes'].items(): assert sha(HERE/name)==digest
    ps=readj(OUT/'policies.json')['policies']; index={}
    for p in ps: index.setdefault((p['condition'],p['training_seed']),[]).append(p)
    results=[]; calibration=[]; cirows=[]; contrasts=[]; bootinfo=[]; groupdrawhash={}
    for name in ('base_scores','primary_actions','bootstrap_arrays'): (OUT/name).mkdir(exist_ok=True)
    for seed in SEEDS:
        for target in TARGETS:
            source='internal_group_split' if target.startswith('MTCMB') else target
            split='MTCMB100' if target.startswith('MTCMB') else 'target'
            data,_=load_pair(source,seed,split)
            weight=policy.old.weights(data['groups']); these=index[(source,seed)]
            acts,qs=policy.actions(data,these[0]['classification_thresholds'],these[0]['calibrators'])
            np.savez_compressed(OUT/'base_scores'/f'{target}__{seed}.npz',
                                ids=np.array(data['ids']),groups=np.array(data['groups']),y=data['y'],weight=weight,
                                full=data['full'],exam=data['exam'])
            primary=[]; predlist=[]; acclist=[]; primaryrows=[]
            for p in these:
                pred,confidence,eligible=acts[p['method']]
                ac=policy.accept(confidence,eligible,p)
                values=policy.old.metric(data['y'],pred,ac,weight)
                row={'model':'mmbert_finetuned','training_seed':seed,'target_set':target,'source_condition':source,
                     'method':p['method'],'policy_id':p['policy_id'],'selection_rule':p['selection_rule'],
                     'nominal_source_coverage':p['nominal_source_coverage'],'objective_cost':p['objective_cost'],
                     'source_gate_coverage':p['D_gate_realized_coverage'],'gate_mode':p['gate_mode'],
                     'confidence_cutoff':p['confidence_cutoff'],'records':len(data['y']),
                     'positive_records':int(data['y'].sum()),'groups':len(set(data['groups'])),**values}
                for cost in policy.COSTS: row[f'loss_minus_reject_all_{cost}']=values[f'balanced_loss_{cost}']-cost
                results.append(row)
                if p['nominal_source_coverage'] in (.8,1.) or p['selection_rule']=='source_balanced_loss':
                    primary.append(p['policy_id']);predlist.append(pred);acclist.append(ac);primaryrows.append(row)
            assert len(primary)==18
            predmat=np.array(predlist);acmat=np.array(acclist)
            np.savez_compressed(OUT/'primary_actions'/f'{target}__{seed}.npz',
                                policy_ids=np.array(primary),prediction=predmat,accepted=acmat,methods=np.array(policy.METHODS),
                                confidence=np.array([acts[m][1] for m in policy.METHODS]),
                                eligible=np.array([acts[m][2] for m in policy.METHODS]),
                                calibrated_full=qs['full'],calibrated_exam=qs['exam'])
            for view in ('full','exam'):
                for kind,score in [('raw',data[view]),('balanced_risk_Platt',qs[view])]:
                    calibration.append({'training_seed':seed,'target_set':target,'view':view,'score_kind':kind,
                                        **policy.probability_metrics(data['y'],score,weight)})
            arrays,info=bootstrap_metrics(data,predmat,acmat)
            if target in groupdrawhash:
                assert groupdrawhash[target]==(info['group_inventory_sha256'],info['paired_draws_sha256'])
            groupdrawhash[target]=(info['group_inventory_sha256'],info['paired_draws_sha256'])
            bootinfo.append({'training_seed':seed,'target_set':target,**info})
            np.savez_compressed(OUT/'bootstrap_arrays'/f'{target}__{seed}.npz',policy_ids=np.array(primary),**arrays)
            for j,row in enumerate(primaryrows):
                common={k:row[k] for k in ('training_seed','target_set','method','policy_id','selection_rule','nominal_source_coverage','objective_cost')}
                for metric in METRICS:
                    cirows.append({**common,'metric':metric,'point':row[metric],**interval(arrays[metric][:,j]),
                                   'interpretation':'conditional fixed-model/group bootstrap; not retraining or source-selection uncertainty'})
                for cost in policy.COSTS:
                    metric=f'balanced_loss_{cost}'
                    contrasts.append({**common,'contrast':f'policy_minus_reject_all_cost{cost}','metric':metric,
                                      'point':row[metric]-cost,**interval(arrays[metric][:,j]-cost)})
            pairindex={p:i for i,p in enumerate(primary)}
            pairs=[(f'agreement_min_margin|coverage:0.8',f'{m}|coverage:0.8') for m in ('full','exam','mean_margin')]
            pairs += [(f'{m}|coverage:0.8',f'{m}|coverage:1.0') for m in policy.METHODS]
            for left,right in pairs:
                a,b=pairindex[left],pairindex[right]
                for metric in METRICS:
                    contrasts.append({'training_seed':seed,'target_set':target,'contrast':left+' minus '+right,
                                      'metric':metric,'point':primaryrows[a][metric]-primaryrows[b][metric],
                                      **interval(arrays[metric][:,a]-arrays[metric][:,b])})
            print(json.dumps({'stage':'evaluated_with_bootstrap','training_seed':seed,'target':target,
                              'rows':len(results),'valid_draws':info['valid_both_class_draws']}),flush=True)
    assert len(results)==720 and len(cirows)==2160
    policy.csvwrite(OUT/'target_metrics.csv',results)
    policy.csvwrite(OUT/'target_calibration_metrics.csv',calibration)
    policy.csvwrite(OUT/'bootstrap_intervals.csv',cirows)
    policy.csvwrite(OUT/'bootstrap_contrasts.csv',contrasts)
    writej(OUT/'bootstrap_draw_information.json',{'target_draws_paired_across_policies_and_training_seeds':True,'items':bootinfo})
    buckets={}
    for r in results:
        key=(r['target_set'],r['policy_id'])
        buckets.setdefault(key,[]).append(r)
    summary=[]
    for (target,pid),rows in buckets.items():
        for metric in METRICS+['accepted_error','accepted_balanced_error']:
            values=[r[metric] for r in rows if r[metric] is not None]
            summary.append({'target_set':target,'policy_id':pid,'metric':metric,'training_seed_count':len(values),
                            'mean':float(np.mean(values)) if values else None,
                            'sample_SD':float(np.std(values,ddof=1)) if len(values)>1 else None,
                            'minimum':float(min(values)) if values else None,'maximum':float(max(values)) if values else None,
                            'interpretation':'3-training-seed descriptive mean/SD; not CI and not source-split variation'})
    policy.csvwrite(OUT/'three_training_seed_summary.csv',summary)
    fits=readj(OUT/'calibrators.json')['fits']
    writej(OUT/'RESULTS_STATUS.json',{'status':'COMPUTED_PENDING_INDEPENDENT_ARITHMETIC_REVIEW',
                                     'Platt_fits':len(fits),'source_policies':len(ps),'target_rows':len(results),
                                     'conditional_bootstrap_interval_rows':len(cirows),'bootstrap_contrast_rows':len(contrasts),
                                     'negative_Platt_slopes_retained':sum(f['negative_slope_retained'] for f in fits),
                                     'Platt_fits_with_warnings':sum(bool(f['warnings']) for f in fits),
                                     'new_encoder_or_classifier_fits_in_this_evaluator':0,
                                     'target_fitting_or_model_selection':False})


def preflight_bootstrap():
    verify_protocol()
    data={'groups':['a','a','b','c','c','d'],'y':np.array([1,0,1,0,0,1])}
    pred=np.array([[1,0,0,0,1,1],[0,0,1,1,0,1]],dtype=bool)
    accepted=np.array([[1,0,1,1,1,0],[0,0,0,0,0,0]],dtype=bool)
    values,info=bootstrap_metrics(data,pred,accepted)
    groups=sorted(set(data['groups']));rng=np.random.default_rng(20261024)
    draws=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=1000)
    lookup={g:i for i,g in enumerate(groups)};which=np.array([lookup[g] for g in data['groups']])
    base=policy.old.weights(data['groups']);maximum=0.
    for rep in range(1000):
        w=base*draws[rep,which]
        for j in range(2):
            expected=policy.old.metric(data['y'],pred[j],accepted[j],w)
            for metric in METRICS:
                v=expected[metric];actual=values[metric][rep,j]
                if v is None:
                    assert np.isnan(actual)
                elif np.isfinite(actual):
                    maximum=max(maximum,abs(actual-v))
    assert maximum<1e-12
    report={'status':'PASS','synthetic_bootstrap_draws':1000,'policies':2,
            'maximum_aggregated_vs_recordwise_metric_difference':maximum,
            'mixed_label_groups_and_full_target_weight_preservation_verified':True,
            'zero_coverage_reject_all_preserved':True,'target_scores_loaded':False,'new_predictor_fits':0}
    writej(OUT/'PRE_EVALUATION_BOOTSTRAP_VERIFICATION.json',report)
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['prepare','preflight','calibrate','evaluate','all'])
    args=parser.parse_args()
    if args.stage=='all':
        calibrate();evaluate()
    else:
        {'prepare':prepare,'preflight':preflight_bootstrap,'calibrate':calibrate,'evaluate':evaluate}[args.stage]()
