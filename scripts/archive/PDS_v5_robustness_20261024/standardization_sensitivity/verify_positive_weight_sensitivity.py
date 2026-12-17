"""Independent sklearn audit, no main/old metric helper import or fitting."""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import sys
sys.dont_write_bytecode=True
import numpy as np
from sklearn.metrics import roc_auc_score

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
V4=ROOT/'PDS_v4_innovation_20261024/support_standardization'
V3=ROOT/'PDS_Q1_strengthening_20261023/encoder_controls'
BASE=ROOT/'PDS_text_research_20261021'
CONDITIONS=['internal_group_split','holdout_cough_records','holdout_vertigo_records','holdout_wheeze_records']


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rj(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def rc(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def gw(rows):
    c=Counter(r['dependence_group'] for r in rows)
    return np.array([1/c[r['dependence_group']] for r in rows])
def reweight(rows,w,q):
    mass=Counter()
    for r,a in zip(rows,w):mass[r['original_syndrome']]+=float(a)
    return np.array([a*q.get(r['original_syndrome'],0)/mass[r['original_syndrome']] for r,a in zip(rows,w)])
def source_q(rows,w,names):
    masses=Counter();labels={r['original_syndrome']:r['target'] for r in rows}
    for r,a in zip(rows,w):
        if r['original_syndrome'] in names:masses[r['original_syndrome']]+=float(a)
    return {name:masses[name]/sum(masses[n] for n in names if labels[n]==labels[name]) for name in names}
def auc(y,score,w):
    return float(roc_auc_score(y,score,sample_weight=w)) if len(set(y[w>0]))==2 else None
def concentration(rows,std,q,z):
    mass=Counter();namegroups={n:{r['dependence_group'] for r in rows if r['original_syndrome']==n} for n in q}
    labels={r['original_syndrome']:r['target'] for r in rows}
    for r,a in zip(rows,std):
        if r['target']==z:mass[r['dependence_group']]+=float(a)
    v=np.array(list(mass.values()));total=v.sum()
    return [float(total**2/np.square(v).sum()),float(v.max()/total),
        sum(a for n,a in q.items() if labels[n]==z and len(namegroups[n])==1),
        sum(a for n,a in q.items() if labels[n]==z and len(namegroups[n])<=3)]


def main():
    protocol=rj(HERE/'protocol.json');assert sha(HERE/'protocol.json')==rj(HERE/'protocol_lock.json')['protocol_sha256']
    assert sha(HERE/'run_positive_weight_sensitivity.py')==protocol['script_sha256']
    for f,h in protocol['source_sha256'].items():assert sha(ROOT/f)==h
    result=rj(HERE/'results.json');old=rj(V4/'results_exact.json')
    metric_arrays=np.load(HERE/'positive_weight_metric_draws.npz');conc_arrays=np.load(HERE/'weight_concentration_draws.npz')
    cohort=[json.loads(l) for l in (BASE/'cohort.jsonl').read_text().splitlines()]
    cases={'internal_group_split':{k:[r for r in cohort if r['group_split']==k] for k in ['train','dev','test']}}
    for d in sorted({r['domain'] for r in cohort}):
        target=[r for r in cohort if r['domain']==d];blocked={r['dependence_group'] for r in target}
        source=[r for r in cohort if r['domain']!=d and r['dependence_group'] not in blocked]
        cases['holdout_'+d]={'train':[r for r in source if r['group_split']=='train'],'dev':[r for r in source if r['group_split']=='dev'],'test':target}
    qs={}
    for r in old['reference_weights']:qs.setdefault((r['condition'],r['support'],r['reference']),{})[r['original_syndrome']]=r['reference_weight_within_class']
    model_data={}
    raw={model:{side:rc(V3/model/file) for side,file in [('dev','source_dev_predictions.csv'),('target','test_predictions.csv')]} for model in ['mmbert','macbert']}
    for c,p in cases.items():
        for model in ['mmbert','macbert']:
            for view in ['full_right','exam','full_exam_preserved']:
                data={}
                for side,key in [('dev','dev'),('target','test')]:
                    rows=p[key];lookup={r['row_id']:r for r in raw[model][side] if r['condition']==c and r['view']==view}
                    assert set(lookup)=={r['row_id'] for r in rows}
                    data[side]=(rows,np.array([r['target'] for r in rows]),np.array([float(lookup[r['row_id']]['score']) for r in rows]),gw(rows))
                model_data[c,model,view]=data
    row_lookup={('|'.join([r['model'],r['support'],r['reference'],r['reference_mode']])):r for r in result['comparisons']}
    assert set(row_lookup)==set(metric_arrays['row_ids']) and len(row_lookup)==288
    point_max=0.;point_cells=0
    for row in result['comparisons']:
        data=model_data[row['condition'],row['encoder'],row['view']];q=qs.get((row['condition'],row['support'],row['reference']),{})
        oldrow=next(r for r in old['standardized_comparisons'] if r['model']==row['model'] and r['support']==row['support'] and r['reference']==row['reference'])
        assert row['v4_multinomial_valid_draws']==oldrow['target_minus_dev_interval']['valid']
        assert row['v4_multinomial_target_minus_dev_interval']==oldrow['target_minus_dev_interval']['percentile_95']
        if not row['evaluable']:
            assert row['dev_standardized_AUROC'] is row['target_standardized_AUROC'] is row['target_minus_dev'] is None
            continue
        qpoint=source_q(data['dev'][0],data['dev'][3],set(q)) if row['reference_mode']=='source_dev_reestimated_q' else q
        vals=[]
        for side in ['dev','target']:
            rows,y,s,w=data[side];std=reweight(rows,w,qpoint);vals.append(auc(y,s,std))
        vals.append(vals[1]-vals[0])
        for key,value in zip(metric_arrays['metric_names'],vals):point_max=max(point_max,abs(row[str(key)]-value));point_cells+=1
    interval_max=0.;interval_cells=0
    for i,rid in enumerate(metric_arrays['row_ids']):
        row=row_lookup[str(rid)]
        for k,key in enumerate(metric_arrays['metric_names']):
            array=metric_arrays['values'][i,:,k];values=array[np.isfinite(array)];summary=row[str(key)+'_sensitivity']
            assert len(values)==summary['valid'];assert 'NOT frequentist' in summary['interval_type'];interval_cells+=1
            if len(values):
                interval_max=max(interval_max,float(np.max(np.abs(np.quantile(values,[.025,.975])-summary['percentile_95']))))
                assert len(values)==1000
            else:assert not row['evaluable'] and summary['percentile_95'] is None
    concentrations={(r['condition'],r['support'],r['reference'],r['reference_mode'],r['side'],r['target_class']):r for r in result['weight_concentration']}
    for pi,pid in enumerate(conc_arrays['policy_ids']):
        c,support,reference,mode=str(pid).split('|')
        for si,side in enumerate(conc_arrays['side_names']):
            for zi,z in enumerate(conc_arrays['class_names']):
                row=concentrations[c,support,reference,mode,str(side),int(z)]
                for ki,key in enumerate(conc_arrays['metric_names']):
                    a=conc_arrays['values'][pi,:,si,zi,ki];valid=a[np.isfinite(a)];summ=row[str(key)+'_draw_summary'];assert len(valid)==summ['valid'];interval_cells+=1
                    if len(valid):interval_max=max(interval_max,float(np.max(np.abs(np.quantile(valid,[.025,.975])-summ['percentile_95']))))
    # Name count/singleton audit and its inability to vary normalized name atoms.
    name_checks=0;singleton_count=0;singleton_invariance_error=0.
    for r in result['name_support']:
        rows=cases[r['condition']]['dev' if r['side']=='dev' else 'test'];sub=[x for x in rows if x['original_syndrome']==r['original_syndrome']]
        ng=len({x['dependence_group'] for x in sub});assert len(sub)==r['records'] and ng==r['groups'] and r['singleton']==(ng==1)
        name_checks+=1
        if ng==1:singleton_count+=1;assert r['cannot_estimate_between_group_heterogeneity']
    checks={(r['condition'],r['draw']):r for r in rj(HERE/'selected_draw_multiplier_checks.json')}
    selected=set(protocol['independent_verification'].split('draws')[-1].split(';')[0].split(',')) if False else {0,1,2,9,99,499,999}
    draw_max=0.;draw_cells=0;concentration_max=0.;positive_min=1.;q_draws={}
    for c,p in cases.items():
        parts={'dev':p['dev'],'target':p['test']};meta={}
        for side,rows in parts.items():
            groups=sorted({r['dependence_group'] for r in rows});index={g:i for i,g in enumerate(groups)}
            meta[side]=(len(groups),np.array([index[r['dependence_group']] for r in rows]))
        rng={side:np.random.default_rng(protocol['positive_weighting']['seeds'][c][side]) for side in ['dev','target']}
        dev_base=gw(parts['dev'])
        for rep in range(1000):
            g={side:rng[side].exponential(size=meta[side][0]) for side in ['dev','target']}
            for side in g:
                assert np.all(g[side]>0);g[side]*=meta[side][0]/g[side].sum();positive_min=min(positive_min,float(g[side].min()))
            # Source reference uncertainty is independently reconstructed for all
            # draws, including those not selected for score-metric replay.
            dw=dev_base*g['dev'][meta['dev'][1]]
            for support in ['strict_train_dev_target','dev_target_common','strict_min5groups_each_name_each_side']:
                q0=qs.get((c,support,'source_dev'),{})
                if not q0:continue
                current=source_q(parts['dev'],dw,set(q0))
                for name,value in current.items():q_draws.setdefault((c,support,name),[]).append(value)
            if rep not in selected:continue
            for side in g:assert hashlib.sha256(g[side].tobytes()).hexdigest()==checks[c,rep][side+'_multiplier_sha256']
            weight={side:gw(parts[side])*g[side][meta[side][1]] for side in g}
            for i,rid in enumerate(metric_arrays['row_ids']):
                row=row_lookup[str(rid)]
                if row['condition']!=c:continue
                if not row['evaluable']:assert np.isnan(metric_arrays['values'][i,rep]).all();continue
                data=model_data[c,row['encoder'],row['view']];q=qs[c,row['support'],row['reference']]
                if row['reference_mode']=='source_dev_reestimated_q':q=source_q(parts['dev'],weight['dev'],set(q))
                vals=[]
                for side in ['dev','target']:
                    rows,y,s,w=data[side];std=reweight(rows,weight[side],q);vals.append(auc(y,s,std))
                vals.append(vals[1]-vals[0]);draw_max=max(draw_max,float(np.max(np.abs(np.array(vals)-metric_arrays['values'][i,rep]))));draw_cells+=3
            for pi,pid in enumerate(conc_arrays['policy_ids']):
                cc,support,reference,mode=str(pid).split('|')
                if cc!=c:continue
                q=qs.get((c,support,reference),{});labels={r['original_syndrome']:r['target'] for r in parts['dev']}
                if len({labels[n] for n in q})<2:continue
                if mode=='source_dev_reestimated_q':q=source_q(parts['dev'],weight['dev'],set(q))
                for si,side in enumerate(['dev','target']):
                    std=reweight(parts[side],weight[side],q)
                    for z in [0,1]:
                        values=concentration(parts[side],std,q,z)
                        concentration_max=max(concentration_max,float(np.max(np.abs(np.array(values)-conc_arrays['values'][pi,rep,si,z]))))
                # A sole observed group within a name has fixed normalized records.
                for side in ['dev','target']:
                    rows=parts[side];base=gw(rows)
                    for name in q:
                        indices=np.array([r['original_syndrome']==name for r in rows])
                        if len({r['dependence_group'] for r,k in zip(rows,indices) if k})==1:
                            a=base[indices]/base[indices].sum();b=weight[side][indices]/weight[side][indices].sum()
                            singleton_invariance_error=max(singleton_invariance_error,float(np.max(np.abs(a-b))))
    reference_interval_error=0.
    for row in result['reestimated_source_q']:
        key=row['condition'],row['support'],row['original_syndrome']
        values=np.asarray(q_draws[key]);summary=row['source_q_sensitivity']
        assert len(values)==summary['valid']==1000
        reference_interval_error=max(reference_interval_error,float(np.max(np.abs(np.quantile(values,[.025,.975])-summary['percentile_95']))))
    for error in [point_max,interval_max,draw_max,concentration_max,singleton_invariance_error,reference_interval_error]:assert error<1e-10
    for f,h in protocol['source_sha256'].items():assert sha(ROOT/f)==h
    report={'status':'PASS','point_comparison_rows':288,'point_metric_cells':point_cells,'maximum_point_sklearn_error':point_max,
        'interval_summary_cells':interval_cells,'maximum_interval_quantile_error':interval_max,
        'representative_draws':sorted(selected),'representative_draw_metric_cells':draw_cells,'maximum_draw_sklearn_error':draw_max,
        'maximum_representative_concentration_error':concentration_max,'name_support_rows_verified':name_checks,'singleton_name_side_rows':singleton_count,
        'source_only_reference_interval_rows_verified':len(result['reestimated_source_q']),'maximum_source_only_reference_interval_error':reference_interval_error,
        'singleton_normalized_within_name_distribution_invariance_max_error':singleton_invariance_error,
        'minimum_normalized_positive_group_multiplier_all_draws':positive_min,
        'old_source_files_unchanged':True,'new_fits':0,'new_encoder_forward':0,'extra_inferential_draws':0,
        'cannot_infer_sample_adequacy_from_positive_weight_validity':True,'not_frequentist_confidence_intervals':True,'script_sha256':sha(Path(__file__))}
    (HERE/'independent_verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':main()
