"""Read-only independent arithmetic and source-isolation audit after evaluation."""
from pathlib import Path
from collections import Counter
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
spec=importlib.util.spec_from_file_location('independent_source_arithmetic',SOURCE/'verify_source_policy_stability.py')
ind=importlib.util.module_from_spec(spec);spec.loader.exec_module(ind)
SEEDS=[20261024,20261025,20261026]
CONDITIONS=['internal_group_split','holdout_cough_records','holdout_vertigo_records','holdout_wheeze_records']
TARGETS=CONDITIONS+['MTCMB100_using_internal_source']
METRICS=['balanced_loss_0.1','balanced_loss_0.25','balanced_loss_0.5','coverage',
         'positive_coverage','other_coverage','positive_correct_accepted_yield','other_correct_accepted_yield']


def csvread(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))
def readj(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def loadpair(condition,seed,split):
    result={}
    for view in ('full','exam'):
        rows=[r for r in csvread(HERE/'fits'/f'{condition}__{view}__{seed}'/'scores.csv') if r['split']==split]
        assert rows
        result[view]={r['row_id']:r for r in rows}
    assert set(result['full'])==set(result['exam'])
    ids=sorted(result['full'])
    data={'ids':ids,'groups':[result['full'][i]['dependence_group'] for i in ids],
          'y':np.array([int(result['full'][i]['target']) for i in ids])}
    for view in ('full','exam'):
        data[view]=np.array([float(result[view][i]['score']) for i in ids])
        assert all((result[view][i]['dependence_group'],result[view][i]['target'])==
                   (result['full'][i]['dependence_group'],result['full'][i]['target']) for i in ids)
    return data


def conf_and_pred(data,thresholds,calibrators):
    z={}
    for view in ('full','exam'):
        p=data[view];t=thresholds[view];eps=np.finfo(float).eps
        z[view]=np.where(p>=t,(p-t)/max(1-t,eps),(p-t)/max(t,eps))
    mean=(z['full']+z['exam'])/2
    pred={'full':z['full']>=0,'exam':z['exam']>=0,'mean_margin':mean>=0,'agreement_min_margin':mean>=0}
    confidence={'full':abs(z['full']),'exam':abs(z['exam']),'mean_margin':abs(mean),
                'agreement_min_margin':np.minimum(abs(z['full']),abs(z['exam']))}
    eligible={m:np.ones(len(data['y']),dtype=bool) for m in pred}
    eligible['agreement_min_margin']=pred['full']==pred['exam']
    qs={}
    for view in ('full','exam'):
        f=calibrators[view];p=np.clip(data[view],1e-12,1-1e-12)
        q=expit(f['slope']*(np.log(p)-np.log1p(-p))+f['intercept'])
        qs[view]=q;method='platt_'+view
        pred[method]=q>=.5;confidence[method]=abs(2*q-1);eligible[method]=np.ones(len(q),dtype=bool)
    return pred,confidence,eligible,qs


def accepted(confidence,eligible,p):
    if p['gate_mode']=='reject_all':return np.zeros(len(confidence),dtype=bool)
    if p['gate_mode']=='accept_all':return eligible.copy()
    return eligible&(confidence>=p['confidence_cutoff'])


def main():
    proto=readj(OUT/'protocol.json')
    assert sha(OUT/'protocol.json')==readj(OUT/'protocol_lock.json')['protocol_sha256']
    assert sha(HERE/'evaluate_finetuned_policies.py')==readj(OUT/'implementation_lock.json')['script_sha256']
    assert sha(SOURCE/'run_source_policy_stability.py')==proto['policy_implementation_sha256']
    locked=readj(OUT/'policies_lock.json')
    for name,digest in locked['input_score_hashes'].items():assert sha(HERE/name)==digest
    assert sha(OUT/'policies.json')==locked['policies_sha256']
    assert sha(OUT/'calibrators.json')==locked['calibrators_sha256']
    ps=readj(OUT/'policies.json')['policies'];fits=readj(OUT/'calibrators.json')['fits']
    assert len(ps)==576 and len(fits)==24
    pindex={}
    for p in ps:pindex.setdefault((p['condition'],p['training_seed']),[]).append(p)
    findex={(f['condition'],f['training_seed'],f['view']):f for f in fits}
    manifest=csvread(HERE/'partition_manifest.csv')
    source_error=0.;gradient_max=0.;source_checked=0
    for seed in SEEDS:
        for condition in CONDITIONS:
            ds=loadpair(condition,seed,'D_select');dg=loadpair(condition,seed,'D_gate')
            train={r['dependence_group'] for r in manifest if r['condition']==condition and r['split']=='source_train'}
            target={r['dependence_group'] for r in manifest if r['condition']==condition and r['split']=='target'}
            assert not set(ds['groups'])&set(dg['groups'])
            assert not(set(ds['groups'])|set(dg['groups']))&(train|target)
            for data,split,part in ((ds,'D_select',0),(dg,'D_gate',1)):
                expected={r['row_id'] for r in manifest if r['condition']==condition and r['split']==split}
                assert set(data['ids'])==expected
                assert all(int(hashlib.sha256(f'20261024|gate-split|{g}'.encode()).hexdigest()[:16],16)%2==part for g in data['groups'])
            for view in ('full','exam'):
                f=findex[(condition,seed,view)]
                assert f['D_select_row_ids_sha256']==hashlib.sha256(('\n'.join(sorted(ds['ids']))+'\n').encode()).hexdigest()
                w=ind.weights(ds['groups']);y=ds['y'];fw=np.empty(len(y))
                for c in (0,1):fw[y==c]=len(y)*.5*w[y==c]/w[y==c].sum()
                raw=np.clip(ds[view],1e-12,1-1e-12);x=np.log(raw)-np.log1p(-raw)
                q=expit(f['slope']*x+f['intercept'])
                grad=np.array([np.sum(fw*(q-y)*x)+f['slope'],np.sum(fw*(q-y))])
                gradient_max=max(gradient_max,float(max(abs(grad))))
            these=pindex[(condition,seed)]
            pred,confidence,eligible,qs=conf_and_pred(dg,these[0]['classification_thresholds'],these[0]['calibrators'])
            wg=ind.weights(dg['groups'])
            for p in these:
                for view in ('full','exam'):
                    f=findex[(condition,seed,view)]
                    assert p['calibrators'][view]=={'slope':f['slope'],'intercept':f['intercept']}
                if p['selection_rule']=='source_balanced_loss':
                    expected=ind.reference_cost_gate(dg['y'],pred[p['method']],confidence[p['method']],wg,p['objective_cost'])
                    ac=accepted(confidence[p['method']],eligible[p['method']],p)
                    observed=ind.loss(dg['y'],pred[p['method']],ac,wg,p['objective_cost'])
                    source_error=max(source_error,abs(observed-expected[0]))
                    assert abs(observed-expected[0])<1e-12
                    assert abs(float(wg[ac].sum()/wg.sum())-expected[1])<1e-12
                source_checked+=1
    results=csvread(OUT/'target_metrics.csv');assert len(results)==720
    rindex={(int(r['training_seed']),r['target_set'],r['policy_id']):r for r in results}
    ci=csvread(OUT/'bootstrap_intervals.csv');assert len(ci)==2160
    cindex={(int(r['training_seed']),r['target_set'],r['policy_id'],r['metric']):r for r in ci}
    contrast_rows=csvread(OUT/'bootstrap_contrasts.csv')
    target_error=0.;confidence_error=0.;bootstrap_error=0.;interval_error=0.;draw_hashes={}
    bootstrap_recordwise_checks=0;primary_action_checks=0
    for seed in SEEDS:
        for target in TARGETS:
            source='internal_group_split' if target.startswith('MTCMB') else target
            split='MTCMB100' if target.startswith('MTCMB') else 'target'
            data=loadpair(source,seed,split)
            with np.load(OUT/'base_scores'/f'{target}__{seed}.npz') as z:base={k:z[k].copy() for k in z.files}
            for key in ('ids','groups','y','full','exam'):np.testing.assert_array_equal(base[key],data[key])
            w=ind.weights(data['groups']);np.testing.assert_array_equal(w,base['weight'])
            these=pindex[(source,seed)]
            pred,confidence,eligible,qs=conf_and_pred(data,these[0]['classification_thresholds'],these[0]['calibrators'])
            with np.load(OUT/'primary_actions'/f'{target}__{seed}.npz') as z:actions={k:z[k].copy() for k in z.files}
            savedindex={pid:j for j,pid in enumerate(actions['policy_ids'])}
            for view in ('full','exam'):np.testing.assert_array_equal(qs[view],actions['calibrated_'+view])
            for j,m in enumerate(actions['methods']):
                confidence_error=max(confidence_error,float(max(abs(confidence[m]-actions['confidence'][j]))))
                np.testing.assert_array_equal(eligible[m],actions['eligible'][j])
            for p in these:
                ac=accepted(confidence[p['method']],eligible[p['method']],p)
                vals=ind.independent_metrics(data['y'],pred[p['method']],ac,w)
                row=rindex[(seed,target,p['policy_id'])]
                for key,val in vals.items():
                    if val is None:assert row[key]==''
                    else:target_error=max(target_error,abs(float(row[key])-val))
                if p['policy_id'] in savedindex:
                    j=savedindex[p['policy_id']]
                    np.testing.assert_array_equal(ac,actions['accepted'][j])
                    np.testing.assert_array_equal(pred[p['method']],actions['prediction'][j])
                    primary_action_checks+=1
            with np.load(OUT/'bootstrap_arrays'/f'{target}__{seed}.npz') as z:boot={k:z[k].copy() for k in z.files}
            np.testing.assert_array_equal(boot['policy_ids'],actions['policy_ids'])
            groups=sorted(set(data['groups']));n=len(groups)
            lookup={g:i for i,g in enumerate(groups)};which=np.array([lookup[g] for g in data['groups']])
            rng=np.random.default_rng(20261024);draws=rng.multinomial(n,np.full(n,1/n),size=1000)
            pair=(hashlib.sha256(('\n'.join(groups)+'\n').encode()).hexdigest(),hashlib.sha256(draws.tobytes()).hexdigest())
            if target in draw_hashes:assert draw_hashes[target]==pair
            draw_hashes[target]=pair
            audited_draws=list(range(10))+[101,201,301,401,501,601,701,801,901,999]
            for rep in audited_draws:
                ww=w*draws[rep,which]
                if any(ww[data['y']==c].sum()<=0 for c in (0,1)):
                    for metric in METRICS:assert np.isnan(boot[metric][rep]).all()
                    continue
                for j in range(18):
                    vals=ind.independent_metrics(data['y'],actions['prediction'][j],actions['accepted'][j],ww)
                    for metric in METRICS:
                        actual=boot[metric][rep,j]
                        if np.isfinite(actual) and vals[metric] is not None:
                            bootstrap_error=max(bootstrap_error,abs(actual-vals[metric]))
                    bootstrap_recordwise_checks+=1
            for j,pid in enumerate(actions['policy_ids']):
                for metric in METRICS:
                    arr=boot[metric][:,j];valid=arr[np.isfinite(arr)]
                    row=cindex[(seed,target,pid,metric)]
                    assert int(row['valid_draws'])==len(valid)
                    if len(valid):
                        bounds=np.quantile(valid,[.025,.975])
                        interval_error=max(interval_error,abs(float(row['lower'])-bounds[0]),abs(float(row['upper'])-bounds[1]))
                    assert abs(float(row['point'])-float(rindex[(seed,target,pid)][metric]))<1e-12
            for row in [r for r in contrast_rows if int(r['training_seed'])==seed and r['target_set']==target]:
                metric=row['metric'];name=row['contrast']
                if name.startswith('policy_minus_reject_all_cost'):
                    cost=float(name.split('cost')[-1]);j=savedindex[row['policy_id']]
                    arr=boot[metric][:,j]-cost
                else:
                    left,right=name.split(' minus ')
                    arr=boot[metric][:,savedindex[left]]-boot[metric][:,savedindex[right]]
                valid=arr[np.isfinite(arr)]
                assert int(row['valid_draws'])==len(valid)
                if len(valid):
                    bounds=np.quantile(valid,[.025,.975])
                    interval_error=max(interval_error,abs(float(row['lower'])-bounds[0]),abs(float(row['upper'])-bounds[1]))
    assert target_error<1e-12 and confidence_error<1e-12 and bootstrap_error<1e-12 and interval_error<1e-12
    report={'status':'PASS','Platt_fits':len(fits),'new_independent_verifier_fits':0,'source_policies_checked':source_checked,
            'source_D_select_D_gate_train_target_group_isolation_verified':True,
            'maximum_regularized_Platt_gradient_absolute':gradient_max,
            'maximum_source_cost_optimum_loss_difference':source_error,
            'all_target_rows_independently_recomputed':len(results),'primary_policy_actions_checked':primary_action_checks,
            'maximum_target_metric_difference':target_error,'maximum_confidence_difference':confidence_error,
            'recordwise_bootstrap_action_draws_audited':bootstrap_recordwise_checks,
            'maximum_group_aggregated_vs_recordwise_bootstrap_metric_difference':bootstrap_error,
            'all_bootstrap_interval_rows_recomputed':len(ci),'all_bootstrap_contrast_rows_recomputed':len(contrast_rows),
            'maximum_interval_bound_difference':interval_error,'target_draws_paired_across_all_training_seeds':True,
            'training_seed_SD_not_a_CI':True,'fixed_bootstrap_excludes_retraining_source_selection_and_label_uncertainty':True}
    (OUT/'INDEPENDENT_VERIFICATION.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
