"""Positive group-weight sensitivity; no model fitting or encoder forward.

prepare locks the code, inputs, estimands and weighting mechanism before run.
Only this new directory is written. Old side-effect-free AUC is imported with
bytecode writes disabled; a separate verifier uses sklearn instead.
"""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import sys
import time

sys.dont_write_bytecode=True
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
V4=ROOT/'PDS_v4_innovation_20261024/support_standardization'
V3=ROOT/'PDS_Q1_strengthening_20261023/encoder_controls'
BASE=ROOT/'PDS_text_research_20261021'
sys.path.insert(0,str(V4))
from support_core import WeightedAUC

CONDITIONS=['internal_group_split','holdout_cough_records','holdout_vertigo_records','holdout_wheeze_records']
VIEWS=['full_right','exam','full_exam_preserved']
SUPPORTS=['strict_train_dev_target','dev_target_common','strict_min5groups_each_name_each_side']
REFERENCES=['source_dev','equal_name','symmetric']
REPS=1000
SELECTED=[0,1,2,9,99,499,999]


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rj(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def wj(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def rc(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def wc(name,rows):
    if not rows:return
    columns=list(dict.fromkeys(k for r in rows for k in r))
    with (HERE/name).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader()
        for row in rows:writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})
def base_weights(rows):
    c=Counter(r['dependence_group'] for r in rows)
    return np.array([1/c[r['dependence_group']] for r in rows])
def percentile(values):
    vals=np.asarray(values,dtype=float);valid=vals[np.isfinite(vals)]
    return {'requested':REPS,'valid':len(valid),'percentile_95':np.quantile(valid,[.025,.975]).tolist() if len(valid) else None,
        'median':float(np.median(valid)) if len(valid) else None,
        'interval_type':'Bayesian-bootstrap-type positive-group-reweighting percentile sensitivity interval; NOT frequentist confidence interval'}


def inputs():
    files=[BASE/'cohort.jsonl']+[V4/name for name in ['results_exact.json','protocol.json','protocol_lock.json','support_core.py','original_name_support_each_side.csv','fixed_reference_original_name_weights.csv']]
    files += [V3/model/file for model in ['mmbert','macbert'] for file in ['results.json','source_dev_predictions.csv','test_predictions.csv']]
    return files


def prepare():
    if (HERE/'protocol_lock.json').exists():raise RuntimeError('Protocol already locked')
    protocol={
        'date_local':'2026-10-24','status':'locked before new positive-weight outcomes, after v4 outcomes inspected',
        'purpose':'Assess sensitivity to an empirical uncertainty weighting mechanism; cannot repair sparse original-name support or establish sample adequacy',
        'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in inputs()},
        'script_sha256':sha(Path(__file__)),
        'models':'Same24 frozen source-trained encoder+LR model conditions from v4, two encoders times3 views times4 scenarios',
        'fixed_q_comparisons':216,'source_dev_reestimated_q_comparisons':72,
        'supports':SUPPORTS,'fixed_q_references':REFERENCES,
        'support_reselection':False,'fixed_support':'Identical original-name sets from v4; do not alter after seeing intervals',
        'base_weights':'Original full-partition dependence-group-total-one record weights; do not regroup retained fragments',
        'positive_weighting':{
            'group_multiplier':'Independent Exp(1) draws normalized to group mean1; all records in a group share the same multiplier',
            'equivalence':'After dividing group multipliers by their sum, the observed-group mass vector is Dirichlet(1,...,1). This is a group Bayesian-bootstrap-type sensitivity conditional on empirical group atoms.',
            'replicates':REPS,'seeds':{c:{'dev':2026102401+10*i,'target':2026102402+10*i} for i,c in enumerate(CONDITIONS)},
            'dev_and_target_independent':True,
            'same_draws_across':'Both encoders, all3 views, all support sets, fixed references and source-dev-only reestimated reference',
            'positive_by_construction':'Names observed in a side retain positive mass in every numerical draw.1000 valid draws must not be interpreted as added data, a solved positivity problem, or sufficient sample size.',
            'zero_or_nonfinite_multiplier':'Stop; do not add epsilon or impute missing names'},
        'reference_modes':{
            'fixed_q':'Freeze each of v4 source_dev/equal_name/symmetric references;216 rows. The existing symmetric reference uses target labels retrospectively and is not source-only deployment.',
            'source_dev_reestimated_q':'Only for the source_dev reference: re-estimate within-class original-name fractions from reweighted SOURCE DEV records on the SAME fixed support for each draw; apply same q to both sides;72 rows. Target scores and masses never estimate this q.',
            'point_estimates':'Both modes evaluated at all group multipliers1 must reproduce v4 point estimates',
            'missing_true_class_in_fixed_support':'Not evaluable in both mechanisms; leave AUC/interval NA, even though individual group multipliers positive'},
        'uncertainty_interpretation':'2.5/97.5 percentiles are positive-weight/Bayesian-bootstrap-type sensitivity summaries, not frequentist confidence intervals or guarantees of population/posterior calibration under unknown grouping assumptions.',
        'v4_comparison':'Preserve all v4 multinomial bootstrap point values, valid counts/NA intervals, all supports including min5, all three references alongside new summaries; no method chosen because its interval looks favorable',
        'concentration_reporting':['Every retained original name: records, unique groups, singleton flag, within-name effective groups and maximum group share',
            'Each side/class/reference: standardized group ESS, maximum group share, q mass on singleton/at-most3-group names; point and draw summaries',
            'For reestimated q: source-only name-reference distribution summaries'],
        'singleton_limit':'One observed group per original name cannot estimate between-group heterogeneity. Positive reweighting can leave its normalized within-name score distribution fixed; narrow/degenerate intervals are not evidence of stability.',
        'small_support_flags':'Retain v4 <20 class-group flags and explicit count<=3/singleton diagnostics; thresholds are descriptive, not power calculations.',
        'independent_verification':'Recompute all point estimates with sklearn; selected draws0,1,2,9,99,499,999 including source-only q; all stored percentile summaries from full draw arrays; hashes before/after',
        'no_new_fits':True,'no_encoder_forward':True,'no_new_target_thresholds':True,'no_new_clinical_reference_labels':True,
        'methods_reference':{'citation':'Rubin DB. The Bayesian Bootstrap. Annals of Statistics.1981;9(1):130–134.','doi':'10.1214/aos/1176345338','primary_URL':'https://people.eecs.berkeley.edu/~jordan/sail/readings/rubin.pdf',
            'boundary':'Extension from observed independent atoms to conservative text groups is an empirical sensitivity construction; unknown patient independence and unobserved heterogeneity are not established.'}}
    wj(HERE/'protocol.json',protocol)
    wj(HERE/'protocol_lock.json',{'protocol_sha256':sha(HERE/'protocol.json'),'before_new_weighted_outcomes':True,'new_fits':0,'new_forward_passes':0})
    print(json.dumps({'locked':True,'fixed_q_rows':216,'reestimated_source_dev_q_rows':72,'draws_per_condition':REPS}),flush=True)


def cases():
    rows=[json.loads(l) for l in (BASE/'cohort.jsonl').read_text().splitlines()]
    out={'internal_group_split':{k:[r for r in rows if r['group_split']==k] for k in ['train','dev','test']}}
    for d in sorted({r['domain'] for r in rows}):
        test=[r for r in rows if r['domain']==d];banned={r['dependence_group'] for r in test}
        source=[r for r in rows if r['domain']!=d and r['dependence_group'] not in banned]
        out['holdout_'+d]={'train':[r for r in source if r['group_split']=='train'],'dev':[r for r in source if r['group_split']=='dev'],'test':test}
    for p in out.values():
        g=[{r['dependence_group'] for r in p[k]} for k in ['train','dev','test']]
        assert not any(g[a]&g[b] for a,b in [(0,1),(0,2),(1,2)])
    return out


class Policy:
    def __init__(self,dev,target,name_set,q):
        self.names=sorted({r['original_syndrome'] for r in dev+target});index={n:i for i,n in enumerate(self.names)}
        self.codes={side:np.array([index[r['original_syndrome']] for r in rows]) for side,rows in [('dev',dev),('target',target)]}
        self.y=np.array([next(r['target'] for r in dev+target if r['original_syndrome']==n) for n in self.names])
        self.keep=np.array([n in name_set for n in self.names]);self.q=np.array([q.get(n,0.) for n in self.names])
        self.evaluable=all(np.any(self.keep&(self.y==z)) for z in [0,1])
        self.group_codes={};self.groups={};self.row_y={};self.name_group_count={}
        for side,rows in [('dev',dev),('target',target)]:
            self.groups[side]=sorted({r['dependence_group'] for r in rows});lookup={g:i for i,g in enumerate(self.groups[side])}
            self.group_codes[side]=np.array([lookup[r['dependence_group']] for r in rows]);self.row_y[side]=np.array([r['target'] for r in rows])
            self.name_group_count[side]=np.array([len({r['dependence_group'] for r in rows if r['original_syndrome']==n}) for n in self.names])

    def weights(self,w,side,q):
        if not self.evaluable:return None
        mass=np.bincount(self.codes[side],weights=w,minlength=len(self.names))
        assert np.all(mass[q>0]>0)
        factors=np.divide(q,mass,out=np.zeros_like(q),where=mass>0)
        return w*factors[self.codes[side]]

    def source_q(self,dev_weight):
        mass=np.bincount(self.codes['dev'],weights=dev_weight,minlength=len(self.names));q=np.zeros_like(mass)
        for z in [0,1]:
            k=self.keep&(self.y==z)
            if k.any():q[k]=mass[k]/mass[k].sum()
        return q

    def concentration(self,w,side,q,z):
        if w is None:return [np.nan]*4
        rowmask=self.row_y[side]==z
        groupmass=np.bincount(self.group_codes[side][rowmask],weights=w[rowmask],minlength=len(self.groups[side]))
        total=groupmass.sum()
        if total<=0:return [np.nan]*4
        ess=total**2/np.square(groupmass).sum();largest=groupmass.max()/total
        selected=self.keep&(self.y==z)
        singleton=q[selected&(self.name_group_count[side]==1)].sum()
        upto3=q[selected&(self.name_group_count[side]<=3)].sum()
        return [float(ess),float(largest),float(singleton),float(upto3)]


def run():
    lock=rj(HERE/'protocol_lock.json');protocol=rj(HERE/'protocol.json')
    assert sha(HERE/'protocol.json')==lock['protocol_sha256'] and sha(Path(__file__))==protocol['script_sha256']
    for path,digest in protocol['source_sha256'].items():assert sha(ROOT/path)==digest
    if (HERE/'analysis_complete.json').exists():raise RuntimeError('Completed analysis exists')
    old=rj(V4/'results_exact.json');partitions=cases()
    preds={model:{side:rc(V3/model/file) for side,file in [('dev','source_dev_predictions.csv'),('target','test_predictions.csv')]} for model in ['mmbert','macbert']}
    qlookup={}
    for r in old['reference_weights']:qlookup.setdefault((r['condition'],r['support'],r['reference']),{})[r['original_syndrome']]=r['reference_weight_within_class']
    result_rows=[];concentration=[];name_support=[];qsummary=[];all_values=[];all_ids=[];draw_checks=[];point_max=0.;all_policy_values=[];all_policy_ids=[]
    for ci,condition in enumerate(CONDITIONS):
        started=time.perf_counter();p=partitions[condition];dev,target=p['dev'],p['test'];base={'dev':base_weights(dev),'target':base_weights(target)}
        policies=[]
        for support in SUPPORTS:
            for reference in REFERENCES:
                key=condition,support,reference;q=qlookup.get(key,{})
                policy=Policy(dev,target,set(q),q)
                policies.append({'support':support,'reference':reference,'reference_mode':'fixed_q','policy':policy})
            q=qlookup.get((condition,support,'source_dev'),{})
            policies.append({'support':support,'reference':'source_dev','reference_mode':'source_dev_reestimated_q','policy':Policy(dev,target,set(q),q)})
        reference_draws={i:np.full((REPS,len(info['policy'].names)),np.nan) for i,info in enumerate(policies) if info['reference_mode']=='source_dev_reestimated_q'}
        metrics=np.full((6,len(policies),REPS,3),np.nan)
        concentrations=np.full((len(policies),REPS,2,2,4),np.nan)
        points=np.full((len(policies),2,2,4),np.nan)
        models=[]
        for model in ['mmbert','macbert']:
            for view in VIEWS:
                systems={}
                for side,rows in [('dev',dev),('target',target)]:
                    selected=[r for r in preds[model][side] if r['condition']==condition and r['view']==view]
                    lookup={r['row_id']:r for r in selected};assert set(lookup)=={r['row_id'] for r in rows}
                    y=np.array([r['target'] for r in rows]);score=np.array([float(lookup[r['row_id']]['score']) for r in rows])
                    assert all(int(lookup[r['row_id']]['target'])==r['target'] for r in rows)
                    systems[side]=WeightedAUC(y,score)
                models.append({'model':model,'view':view,'systems':systems})
        helper=policies[0]['policy'];group_count={side:len(helper.groups[side]) for side in ['dev','target']}
        group_index=helper.group_codes
        rng={side:np.random.default_rng(protocol['positive_weighting']['seeds'][condition][side]) for side in ['dev','target']}
        for pi,info in enumerate(policies):
            policy=info['policy'];q=policy.q
            for si,side in enumerate(['dev','target']):
                std=policy.weights(base[side],side,q)
                for z in [0,1]:points[pi,si,z]=policy.concentration(std,side,q,z)
            if info['reference_mode']=='fixed_q' and info['reference']=='source_dev':
                for side,rows in [('dev',dev),('target',target)]:
                    for ni,name in enumerate(policy.names):
                        if not policy.keep[ni]:continue
                        mask=np.array([r['original_syndrome']==name for r in rows]);sub=[r for r,k in zip(rows,mask) if k]
                        groupmass=Counter()
                        for row,w in zip(rows,base[side]):
                            if row['original_syndrome']==name:groupmass[row['dependence_group']]+=float(w)
                        g=np.array(list(groupmass.values()));ng=len(g)
                        name_support.append({'condition':condition,'support':info['support'],'side':side,'original_syndrome':name,'target_class':int(policy.y[ni]),
                            'records':len(sub),'groups':ng,'within_name_effective_groups':float(g.sum()**2/np.square(g).sum()) if ng else None,
                            'within_name_maximum_group_share':float(g.max()/g.sum()) if ng else None,
                            'singleton':ng==1,'cannot_estimate_between_group_heterogeneity':ng==1,
                            'singleton_normalized_within_name_empirical_distribution_fixed':ng==1})
        for rep in range(REPS):
            multipliers={side:rng[side].exponential(size=group_count[side]) for side in ['dev','target']}
            for side in multipliers:
                assert np.isfinite(multipliers[side]).all() and np.all(multipliers[side]>0)
                multipliers[side]*=group_count[side]/multipliers[side].sum()
            weight={side:base[side]*multipliers[side][group_index[side]] for side in ['dev','target']}
            if rep in SELECTED:
                draw_checks.append({'condition':condition,'draw':rep,'dev_multiplier_sha256':hashlib.sha256(multipliers['dev'].tobytes()).hexdigest(),
                    'target_multiplier_sha256':hashlib.sha256(multipliers['target'].tobytes()).hexdigest()})
            for pi,info in enumerate(policies):
                policy=info['policy'];q=policy.q if info['reference_mode']=='fixed_q' else policy.source_q(weight['dev'])
                if info['reference_mode']=='source_dev_reestimated_q':reference_draws[pi][rep]=q
                if not policy.evaluable:continue
                std={side:policy.weights(weight[side],side,q) for side in ['dev','target']}
                for si,side in enumerate(['dev','target']):
                    for z in [0,1]:concentrations[pi,rep,si,z]=policy.concentration(std[side],side,q,z)
                for mi,model in enumerate(models):
                    a=model['systems']['dev'](std['dev']);b=model['systems']['target'](std['target'])
                    metrics[mi,pi,rep]=[a,b,b-a]
        for mi,model in enumerate(models):
            for pi,info in enumerate(policies):
                policy=info['policy'];oldrow=next(r for r in old['standardized_comparisons'] if r['condition']==condition and r['encoder']==model['model'] and r['view']==model['view'] and r['support']==info['support'] and r['reference']==info['reference'])
                row={k:oldrow[k] for k in ['model','encoder','view','condition','support','reference','role','evaluable','small_class_group_support_under20']}
                row.update({'reference_mode':info['reference_mode'],'method':'positive_Exp1_group_reweighting','not_frequentist_confidence_interval':True,
                    'v4_multinomial_valid_draws':oldrow['target_minus_dev_interval']['valid'],'v4_multinomial_target_minus_dev_interval':oldrow['target_minus_dev_interval']['percentile_95'],
                    'original_point_estimator_unchanged':True,'all_observed_groups_positive_by_construction':True})
                point=[]
                for side in ['dev','target']:
                    std=policy.weights(base[side],side,policy.q);point.append(model['systems'][side](std) if std is not None else None)
                if all(v is not None for v in point):point.append(point[1]-point[0])
                else:point.append(None)
                for ki,key in enumerate(['dev_standardized_AUROC','target_standardized_AUROC','target_minus_dev']):
                    row[key]=point[ki];row[key+'_sensitivity']=percentile(metrics[mi,pi,:,ki])
                    row['v4_'+key+'_interval']=oldrow[key+'_interval']['percentile_95']
                    if point[ki] is not None:point_max=max(point_max,abs(point[ki]-oldrow[key]))
                result_rows.append(row);all_ids.append('|'.join([row['model'],info['support'],info['reference'],info['reference_mode']]))
                all_values.append(metrics[mi,pi])
        concentration_keys=['effective_class_groups','maximum_class_group_share','reference_mass_on_singleton_names','reference_mass_on_at_most3_group_names']
        for pi,info in enumerate(policies):
            policy=info['policy']
            for si,side in enumerate(['dev','target']):
                for z in [0,1]:
                    n=policy.name_group_count[side][policy.keep&(policy.y==z)]
                    row={'condition':condition,'support':info['support'],'reference':info['reference'],'reference_mode':info['reference_mode'],'side':side,'target_class':z,
                        'retained_names':int(len(n)),'minimum_name_groups':int(n.min()) if len(n) else None,'singleton_names':int((n==1).sum()),'at_most3_group_names':int((n<=3).sum()),
                        'singleton_heterogeneity_not_estimable':bool((n==1).any()),'small_support_not_fixed_by_positive_weights':True}
                    for ki,key in enumerate(concentration_keys):
                        row[key+'_point']=None if np.isnan(points[pi,si,z,ki]) else float(points[pi,si,z,ki])
                        row[key+'_draw_summary']=percentile(concentrations[pi,:,si,z,ki])
                    concentration.append(row)
            if info['reference_mode']=='source_dev_reestimated_q':
                for ni,name in enumerate(policy.names):
                    if not policy.keep[ni]:continue
                    qsummary.append({'condition':condition,'support':info['support'],'original_syndrome':name,'target_class':int(policy.y[ni]),
                        'source_q_point':float(policy.q[ni]),'source_q_sensitivity':percentile(reference_draws[pi][:,ni]),
                        'source_name_groups':int(policy.name_group_count['dev'][ni]),'target_name_groups':int(policy.name_group_count['target'][ni]),
                        'estimated_from_source_dev_only':True})
            all_policy_ids.append('|'.join([condition,info['support'],info['reference'],info['reference_mode']]))
            all_policy_values.append(concentrations[pi])
        print(json.dumps({'condition_complete':condition,'seconds':round(time.perf_counter()-started,2),'fixed_and_reestimated_policy_settings':len(policies)}),flush=True)
    assert point_max<1e-12 and len(result_rows)==288
    wc('positive_weight_comparisons.csv',result_rows);wc('name_group_support_and_singletons.csv',name_support);wc('weight_concentration.csv',concentration)
    wc('reestimated_source_reference_weights.csv',qsummary)
    np.savez_compressed(HERE/'positive_weight_metric_draws.npz',row_ids=np.array(all_ids),metric_names=np.array(['dev_standardized_AUROC','target_standardized_AUROC','target_minus_dev']),values=np.array(all_values))
    np.savez_compressed(HERE/'weight_concentration_draws.npz',policy_ids=np.array(all_policy_ids),side_names=np.array(['dev','target']),class_names=np.array([0,1]),metric_names=np.array(concentration_keys),values=np.array(all_policy_values))
    wj(HERE/'selected_draw_multiplier_checks.json',draw_checks)
    wj(HERE/'results.json',{'status':'completed_positive_weight_sensitivity','comparisons':result_rows,'weight_concentration':concentration,'name_support':name_support,'reestimated_source_q':qsummary,
        'protocol_sha256':lock['protocol_sha256'],'maximum_point_error_against_v4':point_max,
        'warning':'Positive weights preserve existing names by construction; they do not supply new groups or resolve singleton/unobserved heterogeneity. Percentile summaries are NOT frequentist CIs.',
        'new_fits':0,'new_encoder_forward':0})
    for path,digest in protocol['source_sha256'].items():assert sha(ROOT/path)==digest
    wj(HERE/'analysis_complete.json',{'status':'PASS','fixed_q_rows':216,'source_dev_reestimated_q_rows':72,'replicates_per_condition':REPS,
        'maximum_point_error_against_v4':point_max,'old_files_unchanged':True,'new_fits':0,'new_encoder_forward':0})
    print(json.dumps({'status':'PASS','rows':len(result_rows),'point_max_error':point_max}),flush=True)


if __name__=='__main__':
    if len(sys.argv)!=2 or sys.argv[1] not in ['prepare','run']:raise SystemExit('prepare|run')
    prepare() if sys.argv[1]=='prepare' else run()
