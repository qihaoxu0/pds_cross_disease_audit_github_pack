"""Independent fine-score arithmetic and source-only provenance checks."""
from pathlib import Path
from collections import Counter
import csv,hashlib,json,sys
sys.dont_write_bytecode=True
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];PRIMARY=HERE.parent/'input_applicability_gating'
FINE=ROOT/'PDS_v5_robustness_20261024/finetuned_replication'
METRICS=['balanced_loss_0.1','balanced_loss_0.25','balanced_loss_0.5','coverage','positive_coverage','other_coverage','positive_correct_accepted_yield','other_correct_accepted_yield']
AUDIT=list(range(10))+[101,201,301,401,501,601,701,801,901,999]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def rows(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def nz(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def num(x):return float(x) if x not in ['',None] else np.nan
def equal(a,b):
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float);np.testing.assert_array_equal(np.isnan(a),np.isnan(b));valid=np.isfinite(b)
    if valid.any():assert np.max(abs(a[valid]-b[valid]))<1e-11
def weights(group):
    n=Counter(group);return np.array([1/n[g] for g in group])
def arithmetic(y,pr,ac,w):
    out={'coverage':w[ac].sum()/w.sum()};er=pr!=y;aw=w[ac].sum()
    out['accepted_error']=w[ac&er].sum()/aw if aw>0 else np.nan;ber=[]
    losses={v:[] for v in [.1,.25,.5]}
    for c,name in [(1,'positive'),(0,'other')]:
        mask=y==c;den=w[mask].sum()
        if den<=0:return {k:np.nan for k in METRICS}
        a=w[mask&ac].sum();e=w[mask&ac&er].sum();r=w[mask&~ac].sum()
        out[name+'_coverage']=a/den;out[name+'_correct_accepted_yield']=w[mask&ac&~er].sum()/den
        ber.append(e/a if a>0 else np.nan)
        for v in losses:losses[v].append((e+v*r)/den)
    out['accepted_balanced_error']=np.mean(ber) if all(np.isfinite(ber)) else np.nan
    for v in losses:
        out[f'balanced_loss_{v}']=sum(losses[v])/2;out[f'loss_minus_reject_all_{v}']=out[f'balanced_loss_{v}']-v
    return out
def accepted(score,gate):
    return np.ones(len(score),bool) if gate['gate_mode']=='accept_all' else np.zeros(len(score),bool) if gate['gate_mode']=='reject_all' else score>=gate['cutoff']
def cdf_score(value,base,w):
    unique=np.unique(base);mass=np.array([w[base==v].sum() for v in unique]);prefix=np.r_[0,np.cumsum(mass)]
    left=np.searchsorted(unique,value,side='left');right=np.searchsorted(unique,value,side='right')
    return np.clip((prefix[left]+.5*(prefix[right]-prefix[left]))/w.sum(),0,1),{'values':unique,'masses':mass,'prefix':prefix,'total':w.sum()}
def raw_conf(p,t):return abs(np.where(p>=t,(p-t)/max(1-t,np.finfo(float).eps),(p-t)/max(t,np.finfo(float).eps)))

def verify_packet(meta,data,cdfs):
    condition=meta['condition'];view=meta['view'];seed=meta['training_seed'];role=meta['dataset_role'];dataset=meta['dataset']
    split=('MTCMB100' if dataset.startswith('MTCMB') else 'target') if role=='target' else role
    rr=[r for r in rows(FINE/'fits'/f'{condition}__{view}__{seed}'/'scores.csv') if r['split']==split]
    lookup={r['row_id']:r for r in rr};assert len(lookup)==len(rr)==len(data['row_ids']) and set(lookup)==set(data['row_ids'])
    aligned=[lookup[i] for i in data['row_ids']]
    np.testing.assert_array_equal(data['groups'],[r['dependence_group'] for r in aligned]);np.testing.assert_array_equal(data['y'],[int(r['target']) for r in aligned])
    p=np.array([float(r['score']) for r in aligned]);t={float(r['threshold']) for r in aligned};assert len(t)==1;t=t.pop()
    equal(data['raw_probability'],p);equal(data['classification_threshold'],t);np.testing.assert_array_equal(data['prediction'],p>=t)
    sid=f'{condition}__{view}__{seed}'
    if sid not in cdfs:
        sr=[r for r in rows(FINE/'fits'/sid/'scores.csv') if r['split']=='D_select'];base=np.array([float(r['score']) for r in sr]);wg=weights([r['dependence_group'] for r in sr]);base=raw_conf(base,t)
        _,cdf=cdf_score(base,base,wg);actual=nz(HERE/'confidence_cdf'/f'{sid}.npz')
        for k in cdf:equal(actual[k],cdf[k])
        cdfs[sid]=(base,wg)
    base,wg=cdfs[sid];raw=raw_conf(p,t);rank,_=cdf_score(raw,base,wg)
    gv='full_right' if view=='full' else 'exam'
    gp=PRIMARY/('evaluation_arrays' if role=='target' else 'source_arrays')/f'mmbert__{dataset if role=="target" else condition}__{gv}__{role}.npz'
    geo=nz(gp);mapping={i:j for j,i in enumerate(geo['row_ids'])};order=[mapping[i] for i in data['row_ids']]
    np.testing.assert_array_equal(data['groups'],geo['groups'][order]);np.testing.assert_array_equal(data['y'],geo['y'][order]);equal(data['mean_distance'],geo['mean_distance'][order])
    similar=geo['score_matrix'][geo['score_names'].tolist().index('similarity_only'),order]
    expect={'original_centered_confidence':raw,'ranked_confidence':rank,'similarity_only':similar,'joint_min_rank':np.minimum(rank,similar)}
    for name,a in expect.items():equal(data['score_matrix'][data['score_names'].tolist().index(name)],a)

def source_gate_check(p,data):
    j=data['score_names'].tolist().index(p['score_name']);score=data['score_matrix'][j];w=weights(data['groups'])
    a=accepted(score,p);coverage=w[a].sum()/w.sum()
    equal(coverage,p['D_gate_realized_coverage'])
    if p['rule']=='accept_all':assert a.all();return
    candidates=[('threshold',float(t)) for t in np.unique(score)]+[('reject_all',None)]
    def ac(x):return np.zeros(len(score),bool) if x[0]=='reject_all' else np.ones(len(score),bool) if x[0]=='accept_all' else score>=x[1]
    if p['rule']=='coverage:0.8':
        feasible=[(w[ac(g)].sum()/w.sum(),-g[1] if g[1] is not None else -np.inf,g) for g in candidates if w[ac(g)].sum()/w.sum()<=.8+1e-12]
        expected=max(feasible,key=lambda x:(x[0],x[1]))[2]
    else:
        cost=float(p['rule'].split(':')[1]);candidates=[('accept_all',None)]+candidates
        observed=[(arithmetic(data['y'],data['prediction'],ac(g),w)[f'balanced_loss_{cost}'],w[ac(g)].sum()/w.sum(),g) for g in candidates]
        best=min(r[0] for r in observed);tied=[r for r in observed if r[0]<=best+1e-12]
        def key(r):
            mode,cut=r[2];return (r[1],-(np.inf if mode=='reject_all' else -np.inf if mode=='accept_all' else cut))
        selected=min(tied,key=key);expected=selected[2];equal(p['D_gate_optimized_loss'],selected[0])
    assert p['gate_mode']==expected[0] and p['cutoff']==expected[1]
    np.testing.assert_array_equal(a,ac(expected))

def interval_check(row,arr):
    good=arr[np.isfinite(arr)];assert int(row['valid_draws'])==len(good)
    q=np.quantile(good,[.025,.975]) if len(good) else [np.nan,np.nan];equal([num(row['lower']),num(row['upper'])],q)

def main():
    protocol=js(HERE/'protocol.json');lock=js(HERE/'protocol_lock.json')
    assert sha(HERE/'protocol.json')==lock['protocol_sha256'] and sha(HERE/'run_fine_score_gates.py')==lock['analysis_script_sha256'] and sha(Path(__file__))==lock['verification_script_sha256']
    for p,digest in protocol['input_sha256'].items():assert sha(ROOT/p)==digest
    plock=js(HERE/'policies_lock.json');assert sha(HERE/'policies.json')==plock['policies_sha256']
    for p,digest in plock['source_artifact_sha256'].items():assert sha(HERE/p)==digest
    ps=js(HERE/'policies.json')['policies'];assert len(ps)==480
    points=rows(HERE/'all_point_metrics.csv');assert len(points)==1080
    pointindex={(r['case_id'],r['policy_id']):r for r in points}
    ci=rows(HERE/'bootstrap_intervals.csv');cindex={(r['case_id'],r['policy_id'],r['metric']):r for r in ci}
    ctr=rows(HERE/'bootstrap_contrasts.csv');nulls=rows(HERE/'null_baseline_metrics.csv');ni={(r['case_id'],r['null']):r for r in nulls}
    cdfs={};proofs={};record_checks=0;source_checks=0
    for meta in js(HERE/'case_index.json')['cases']:
        d=nz(HERE/meta['packet']);verify_packet(meta,d,cdfs);a=nz(HERE/meta['action']);b=nz(HERE/meta['bootstrap'])
        for key in ['row_ids','groups','y']:np.testing.assert_array_equal(a[key],d[key])
        w=weights(d['groups']);equal(a['weight'],w)
        these={p['policy_id']:p for p in ps if p['condition']==meta['condition'] and p['view']==meta['view'] and p['training_seed']==meta['training_seed']}
        vals=[]
        for j,pid in enumerate(a['policy_ids']):
            p=these[pid];score=d['score_matrix'][d['score_names'].tolist().index(p['score_name'])]
            np.testing.assert_array_equal(a['accepted'][j],accepted(score,p));np.testing.assert_array_equal(a['prediction'][j],d['prediction'])
            expected=arithmetic(d['y'],d['prediction'],a['accepted'][j],w);vals.append(expected)
            row=pointindex[(meta['case_id'],pid)]
            for key,value in expected.items():equal(num(row[key]),value)
            if meta['dataset_role']=='D_gate':source_gate_check(p,d);source_checks+=1
            for metric in METRICS:
                r=cindex[(meta['case_id'],pid,metric)];interval_check(r,b[metric][:,j]);equal(num(r['point']),expected[metric])
        seed=20261024 if meta['dataset_role']=='target' else 20261025;groups=sorted(set(d['groups']));G=len(groups)
        draw=np.random.default_rng(seed).multinomial(G,np.full(G,1/G),size=1000)
        stored=nz(HERE/'bootstrap_draws'/f"{meta['dataset']}__{meta['dataset_role']}.npz");np.testing.assert_array_equal(stored['groups'],groups);np.testing.assert_array_equal(stored['counts'],draw)
        proof=(tuple(groups),hashlib.sha256(draw.tobytes()).hexdigest());key=(meta['dataset'],meta['dataset_role'])
        if key in proofs:assert proofs[key]==proof
        proofs[key]=proof;lookup={g:i for i,g in enumerate(groups)};which=np.array([lookup[g] for g in d['groups']])
        for rep in AUDIT:
            ww=w*draw[rep,which]
            for j in range(len(a['policy_ids'])):
                expected=arithmetic(d['y'],d['prediction'],a['accepted'][j],ww)
                for metric in METRICS:equal(b[metric][rep,j],expected[metric])
                record_checks+=1
        allidx=a['policy_ids'].tolist().index('original_centered_confidence|accept_all')
        for row in [r for r in ctr if r['case_id']==meta['case_id']]:
            j=a['policy_ids'].tolist().index(row['policy_id']);metric=row['metric'];contrast=row['contrast']
            if contrast=='policy_minus_reject_all':arr=b[metric][:,j]-float(metric.split('_')[-1]);point=vals[j][metric]-float(metric.split('_')[-1])
            elif contrast=='policy_minus_same_prediction_true_accept_all':arr=b[metric][:,j]-b[metric][:,allidx];point=vals[j][metric]-vals[allidx][metric]
            else:
                score_name=contrast.replace('joint_cost0.25_minus_','').replace('_cost0.25','');right=a['policy_ids'].tolist().index(score_name+'|cost:0.25')
                arr=b[metric][:,j]-b[metric][:,right];point=vals[j][metric]-vals[right][metric]
            equal(num(row['point']),point);interval_check(row,arr)
        for name,ac in [('true_accept_all',np.ones(len(w),bool)),('true_reject_all',np.zeros(len(w),bool))]:
            expected=arithmetic(d['y'],d['prediction'],ac,w);row=ni[(meta['case_id'],name)]
            for key,value in expected.items():equal(num(row[key]),value)
    assert len(cdfs)==24 and source_checks==480 and len(proofs)==9 and len(ci)==8640
    report={'status':'PASS','protocol_sha256':sha(HERE/'protocol.json'),'analysis_script_sha256':sha(HERE/'run_fine_score_gates.py'),'verification_script_sha256':sha(Path(__file__)),
      'independent_arithmetic_no_import_of_main_or_primary_metrics':True,'input_sha_files_verified':len(protocol['input_sha256']),
      'source_policies_independently_reselected_and_compared':source_checks,'own_Dselect_confidence_CDFs_recomputed':len(cdfs),
      'point_rows_recomputed':len(points),'bootstrap_interval_rows_recomputed':len(ci),'bootstrap_contrast_rows_recomputed':len(ctr),
      'selected_recordwise_bootstrap_policy_checks':record_checks,'audited_draws':AUDIT,'draw_streams_recomputed':len(proofs),
      'all_packets_row_id_group_label_aligned_to_original_fine_scores_and_frozen_geometry':True,
      'new_predictor_fits':0,'new_forward_passes':0,'fine_source_validation_rows':0,'no_target_fitting_or_selection':True}
    (HERE/'INDEPENDENT_VERIFICATION.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(report),flush=True)

if __name__=='__main__':main()
