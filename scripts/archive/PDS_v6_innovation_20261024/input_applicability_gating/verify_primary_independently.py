"""Root's independent reconstruction; imports no principal analysis code.

Uses original labels/probabilities, explicit empirical ranks, enumerated source
rules and recordwise group resampling. Does not train or select a target rule.
"""
from pathlib import Path
from collections import Counter, defaultdict
import csv
import hashlib
import json
import sys
sys.dont_write_bytecode = True
import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT/'PDS_Q1_strengthening_20261023'
V5 = ROOT/'PDS_v5_robustness_20261024/source_policy_stability'
SCORES = ['original_centered_confidence','ranked_confidence','similarity_only','joint_min_rank']
METRICS = ['balanced_loss_0.1','balanced_loss_0.25','balanced_loss_0.5','coverage',
           'positive_coverage','other_coverage','positive_correct_accepted_yield','other_correct_accepted_yield']
COSTS = [.1,.25,.5]
MAXERR = defaultdict(float)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def js(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def csvrows(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def packet(p):
    with np.load(p) as z:return {k:z[k].copy() for k in z.files}
def same(a,b,kind):
    if a is None or b is None:
        assert a is None and b is None,(kind,a,b)
        return
    x,y=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    assert x.shape==y.shape,(kind,x.shape,y.shape)
    assert np.array_equal(np.isnan(x),np.isnan(y)),kind
    valid=np.isfinite(x)&np.isfinite(y)
    err=float(np.max(np.abs(x[valid]-y[valid]))) if valid.any() else 0.
    MAXERR[kind]=max(MAXERR[kind],err)
    assert err<1e-11,(kind,err)
def val(x):return None if x in ('',None) else float(x)
def wts(groups):
    n=Counter(groups);return np.array([1/n[g] for g in groups])
def margin(p,t):
    return np.array([abs((x-t)/max((1-t) if x>=t else t,np.finfo(float).eps)) for x in p])
def ranks(query,observed,w):
    # Explicit comparisons; no sorting/search or principal CDF helper.
    return np.array([(w[observed<x].sum()+.5*w[observed==x].sum())/w.sum() for x in query])
def mask(score,gate):
    if gate['gate_mode']=='accept_all':return np.ones(len(score),dtype=bool)
    if gate['gate_mode']=='reject_all':return np.zeros(len(score),dtype=bool)
    return score>=float(gate['cutoff'])
def point(y,p,a,w):
    error=p!=y;den=w.sum();acc=w[a].sum()
    out={'coverage':float(w[a].sum()/den),'accepted_error':float(w[a&error].sum()/acc) if acc else None}
    ae=[]
    for c,n in [(1,'positive'),(0,'other')]:
        cls=y==c;d=w[cls].sum();ac=w[cls&a].sum()
        out[n+'_coverage']=float(ac/d)
        out[n+'_correct_accepted_yield']=float(w[cls&a&~error].sum()/d)
        ae.append(float(w[cls&a&error].sum()/ac) if ac else None)
    out['accepted_balanced_error']=sum(ae)/2 if all(z is not None for z in ae) else None
    for cost in COSTS:
        loss=sum((w[(y==c)&a&error].sum()+cost*w[(y==c)&~a].sum())/w[y==c].sum()/2 for c in (0,1))
        out[f'balanced_loss_{cost}']=float(loss)
        out[f'loss_minus_reject_all_{cost}']=float(loss-cost)
    return out
def source_rule(y,p,s,w,rule):
    ts=np.unique(s)
    if rule=='accept_all':return {'gate_mode':'accept_all','cutoff':None}
    gates=[{'gate_mode':'threshold','cutoff':float(t)} for t in ts]+[{'gate_mode':'reject_all','cutoff':None}]
    if rule=='coverage:0.8':
        feasible=[]
        for g in gates:
            coverage=w[mask(s,g)].sum()/w.sum()
            if coverage<=.8+1e-12:feasible.append((coverage,-g['cutoff'] if g['cutoff'] is not None else -np.inf,g))
        return max(feasible,key=lambda z:z[:2])[2]
    gates.insert(0,{'gate_mode':'accept_all','cutoff':None});cost=float(rule.split(':')[1]);assessed=[]
    for g in gates:
        a=mask(s,g);r=point(y,p,a,w)
        assessed.append((r[f'balanced_loss_{cost}'],r['coverage'],g))
    best=min(z[0] for z in assessed);ties=[z for z in assessed if z[0]<=best+1e-12]
    def order(z):
        g=z[2];t= -np.inf if g['gate_mode']=='accept_all' else np.inf if g['gate_mode']=='reject_all' else g['cutoff']
        return z[1],-t
    return min(ties,key=order)[2]
def brute_near(query,ref,groups,ids):
    # Independent per-group loop and scalar dot; lexical representatives.
    query=np.asarray(query,dtype=np.float64)
    norms=np.linalg.norm(ref,axis=1);qn=np.linalg.norm(query)
    d=np.clip(1-np.einsum('ij,j->i',ref,query)/(norms*qn),0,2)
    best={}
    for g,r,x in zip(groups,ids,d):
        if g not in best or (float(x),r)<best[g]:best[g]=(float(x),r)
    chosen=sorted((x,g,r) for g,(x,r) in best.items())[:10]
    return chosen
def main():
    lock=js(HERE/'protocol_lock.json');proto=js(HERE/'protocol.json');assert sha(HERE/'protocol.json')==lock['protocol_sha256']
    for p,h in proto['implementation_files'].items():assert sha(HERE/p)==h,p
    for p,h in proto['inputs_sha256'].items():assert sha(ROOT/p)==h,p
    plock=js(HERE/'policies_lock.json');assert sha(HERE/'policies.json')==plock['policies_sha256']
    for p,h in plock['source_artifacts_sha256'].items():assert sha(HERE/p)==h,p
    policies=js(HERE/'policies.json')['policies'];assert len(policies)==320
    rows=[json.loads(x) for x in (ROOT/'PDS_text_research_20261021/cohort.jsonl').read_text().splitlines() if x]
    ext=[json.loads(x) for x in (OLD/'external_admission/MTCMB_MSDD_admitted_cohort.jsonl').read_text().splitlines() if x]
    lookup={r['row_id']:r for r in rows};extlookup={r['row_id']:r for r in ext}
    v5pol=js(V5/'policies.json')['policies']
    refs={};cdfs={};predlookup={};proofs=[];source_checks=0;role_checks=0
    for encoder in ['mmbert','macbert']:
        for split in ['source_dev_predictions','test_predictions']:
            predlookup[encoder,split]={(r['condition'],r['view'],r['row_id']):float(r['score']) for r in csvrows(OLD/'encoder_controls'/encoder/(split+'.csv'))}
    for co in proto['conditions']:
        if co=='internal_group_split':
            tr=[r for r in rows if r['group_split']=='train'];dv=[r for r in rows if r['group_split']=='dev'];te=[r for r in rows if r['group_split']=='test']
        else:
            domain=co[len('holdout_'):];te=[r for r in rows if r['domain']==domain];forbidden={r['dependence_group'] for r in te}
            source=[r for r in rows if r['domain']!=domain and r['dependence_group'] not in forbidden]
            tr=[r for r in source if r['group_split']=='train'];dv=[r for r in source if r['group_split']=='dev']
        ds=[r for r in dv if int(hashlib.sha256(('20261024|gate-split|'+r['dependence_group']).encode()).hexdigest()[:16],16)%2==0]
        dg=[r for r in dv if r not in ds]
        used={r['dependence_group'] for r in tr+dv+te};sv=[r for r in rows if r['group_split']=='test' and r['dependence_group'] not in used]
        roles={'source_train':tr,'D_select':ds,'D_gate':dg,'source_validation':sv,'target':te}
        for a,l in roles.items():
            for b,k in roles.items():
                if a<b:assert not {r['dependence_group'] for r in l}&{r['dependence_group'] for r in k}
        for encoder in ['mmbert','macbert']:
            for view in ['full_right','exam']:
                sid=f'{encoder}__{co}__{view}';ref=packet(HERE/'source_reference'/(sid+'.npz'))
                assert set(ref['row_ids'])=={r['row_id'] for r in tr};refs[sid]=ref
                old=[x for x in v5pol if x['model']==encoder and x['condition']==co and int(x['seed'])==20261024]
                t={x['classification_thresholds']['full' if view=='full_right' else view] for x in old};assert len(t)==1;t=t.pop()
                source={}
                for role in ['D_select','D_gate']:
                    q=packet(HERE/'source_arrays'/f'{sid}__{role}.npz');source[role]=q
                    assert set(q['row_ids'])=={r['row_id'] for r in roles[role]};role_checks+=1
                    for rid,g,y in zip(q['row_ids'],q['groups'],q['y']):
                        assert lookup[rid]['dependence_group']==g and lookup[rid]['target']==y
                    raw=np.array([predlookup[encoder,'source_dev_predictions'][co,view,r] for r in q['row_ids']]);same(raw,q['raw_probability'],'source_original_probability')
                    assert np.array_equal(raw>=t,q['prediction'])
                select=source['D_select'];sw=wts(select['groups']);confidence=margin(select['raw_probability'],t);distance=select['mean_distance'];cdfs[sid]=(confidence,distance,sw,t)
                cp=packet(HERE/'cdf'/(sid+'.npz'))
                for n,values in [('confidence',confidence),('distance',distance)]:
                    us=np.unique(values);mass=np.array([sw[values==v].sum() for v in us])
                    same(us,cp[n+'_values'],'CDF_values');same(mass,cp[n+'_masses'],'CDF_masses');same(np.r_[0,np.cumsum(mass)],cp[n+'_prefix'],'CDF_prefix');same(sw.sum(),cp[n+'_total'],'CDF_total')
                for role,q in source.items():
                    scores=[margin(q['raw_probability'],t),ranks(margin(q['raw_probability'],t),confidence,sw),1-ranks(q['mean_distance'],distance,sw)]
                    scores.append(np.minimum(scores[1],scores[2]));assert list(q['score_names'])==SCORES;same(scores,q['score_matrix'],'source_scores')
                q=source['D_gate'];w=wts(q['groups']);these=[p for p in policies if (p['encoder'],p['condition'],p['view'])==(encoder,co,view)]
                for policy in these:
                    assert policy['classification_threshold']==t
                    score=q['score_matrix'][SCORES.index(policy['score_family'])];g=source_rule(q['y'],q['prediction'],score,w,policy['operating_rule'])
                    assert g['gate_mode']==policy['gate_mode'];same(g['cutoff'],policy['cutoff'],'source_cutoff');source_checks+=1
                features=np.load(OLD/'encoder_controls'/encoder/f'features_{view}.npy',mmap_mode='r');refmatrix=np.asarray(features[ref['feature_row_indices']],dtype=float)
                for role in ['D_select','D_gate','source_validation']:
                    if not roles[role]:continue
                    q=source.get(role) if role!='source_validation' else packet(HERE/'evaluation_arrays'/f'{sid}__source_validation.npz')
                    if role=='source_validation':assert set(q['row_ids'])=={r['row_id'] for r in sv};role_checks+=1
                    indices=sorted(range(len(q['row_ids'])),key=lambda i:hashlib.sha256(f'root-independent|20261024|{sid}|{role}|{q["row_ids"][i]}'.encode()).hexdigest())[:3]
                    for i in indices:
                        v=features[int(q['feature_row_indices'][i])];chosen=brute_near(v,refmatrix,ref['groups'],ref['row_ids'])
                        assert [z[1] for z in chosen]==list(q['neighbor_groups'][i]);assert [z[2] for z in chosen]==list(q['neighbor_row_ids'][i])
                        same([z[0] for z in chosen],q['neighbor_distances'][i],'independent_source_neighbors');same(np.mean([z[0] for z in chosen]),q['mean_distance'][i],'independent_source_distance')
                        proofs.append({'system':sid,'role':role,'row_id':str(q['row_ids'][i])})
    assert source_checks==320 and len(proofs)==132
    print('Independent roles, CDFs, 320 source policies and 132 additional source-neighbor queries PASS',flush=True)
    pointrows=csvrows(HERE/'all_point_metrics.csv');assert len(pointrows)==960
    pointindex={(r['encoder'],r['target_set'],r['view'],r['dataset_role'],r['policy_id']):r for r in pointrows}
    nulls=csvrows(HERE/'null_baseline_metrics.csv');nullindex={(r['encoder'],r['target_set'],r['view'],r['dataset_role'],r['baseline']):r for r in nulls}
    intervals=csvrows(HERE/'bootstrap_intervals.csv');ix={(r['encoder'],r['target_set'],r['view'],r['dataset_role'],r['policy_id'],r['metric']):r for r in intervals}
    all_arrays={};all_points={};action_checks=0;bootstrap_checks=0;point_checks=0;target_neighbor_checks=0;recordwise_checks=0;drawhashes={}
    for ap in sorted((HERE/'actions').glob('*.npz')):
        action=packet(ap);encoder,dataset,view,role=ap.stem.split('__');co='internal_group_split' if dataset.startswith('MTCMB') else dataset;sid=f'{encoder}__{co}__{view}';key=(encoder,dataset,view,role)
        q=packet(HERE/('source_arrays' if role=='D_gate' else 'evaluation_arrays')/(f'{sid}__D_gate.npz' if role=='D_gate' else ap.name))
        names=list(action['policy_ids']);these={p['policy_id']:p for p in policies if (p['encoder'],p['condition'],p['view'])==(encoder,co,view)}
        assert len(names)==20 and set(names)==set(these)
        for n in ['row_ids','groups','y']:assert np.array_equal(q[n],action[n])
        original=extlookup if dataset.startswith('MTCMB') else lookup
        for rid,g,y in zip(q['row_ids'],q['groups'],q['y']):assert original[rid]['target']==y and original[rid]['dependence_group']==g
        w=wts(q['groups']);same(w,action['weight'],'record_group_weights');assert action['all_true'].all() and not action['all_false'].any()
        confidence,distance,sw,t=cdfs[sid];p=q['raw_probability'];assert np.array_equal(p>=t,q['prediction'])
        if role=='target':
            if dataset.startswith('MTCMB'):
                order={r['row_id']:i for i,r in enumerate(ext)}
                rawfile=packet(OLD/'external_evaluation'/f'{encoder}_frozen_scores.npz');same([rawfile[view][order[r]] for r in q['row_ids']],p,'target_original_probability')
                feat=np.load(OLD/'external_evaluation'/f'{encoder}_{view}_external_features.npy',mmap_mode='r')
            else:
                same([predlookup[encoder,'test_predictions'][co,view,r] for r in q['row_ids']],p,'target_original_probability')
                feat=np.load(OLD/'encoder_controls'/encoder/f'features_{view}.npy',mmap_mode='r')
            sourcefeat=np.load(OLD/'encoder_controls'/encoder/f'features_{view}.npy',mmap_mode='r');ref=refs[sid];refmatrix=np.asarray(sourcefeat[ref['feature_row_indices']],dtype=float)
            ids=sorted(range(len(p)),key=lambda i:hashlib.sha256(f'root-independent-target|20261024|{ap.stem}|{q["row_ids"][i]}'.encode()).hexdigest())[:3]
            for i in ids:
                chosen=brute_near(feat[int(q['feature_row_indices'][i])],refmatrix,ref['groups'],ref['row_ids'])
                assert [z[1] for z in chosen]==list(q['neighbor_groups'][i]);assert [z[2] for z in chosen]==list(q['neighbor_row_ids'][i]);same([z[0] for z in chosen],q['neighbor_distances'][i],'independent_target_neighbors');same(np.mean([z[0] for z in chosen]),q['mean_distance'][i],'independent_target_distance');target_neighbor_checks+=1
        raw=margin(p,t);scores=np.array([raw,ranks(raw,confidence,sw),1-ranks(q['mean_distance'],distance,sw)]);scores=np.vstack([scores,np.minimum(scores[1],scores[2])]);same(scores,q['score_matrix'],'all_evaluation_scores')
        # Explicit CDF sums and cumulative sums can differ at machine epsilon.
        # Mathematical score equality is checked above; execute exact recorded
        # numeric >= boundaries from the independently validated saved scores.
        actions=np.array([mask(q['score_matrix'][SCORES.index(these[n]['score_family'])],these[n]) for n in names]);assert np.array_equal(actions,action['accepted']);assert np.array_equal(action['prediction'],np.broadcast_to(q['prediction'],actions.shape));action_checks+=actions.size
        pts={}
        for j,n in enumerate(names):
            calculated=point(q['y'],q['prediction'],actions[j],w);pts[n]=calculated;saved=pointindex[key+(n,)]
            assert int(saved['records'])==len(w) and int(saved['groups'])==len(set(q['groups']))
            for metric,value in calculated.items():same(value,val(saved[metric]),'point_metrics');point_checks+=1
        for name,a in [('true_accept_all',np.ones(len(w),dtype=bool)),('true_reject_all',np.zeros(len(w),dtype=bool))]:
            calculated=point(q['y'],q['prediction'],a,w)
            for metric,value in calculated.items():same(value,val(nullindex[key+(name,)][metric]),'null_baselines')
        draw=packet(HERE/'draws'/f'{dataset}__{role}.npz');inventory=np.array(sorted(set(q['groups'])));assert np.array_equal(inventory,draw['groups']);G=len(inventory);seed={'target':20261024,'D_gate':20261025,'source_validation':20261026}[role]
        regenerated=np.random.default_rng(seed).multinomial(G,np.full(G,1/G),size=1000);assert np.array_equal(regenerated,draw['counts']);drawhashes[dataset+'__'+role]=hashlib.sha256(regenerated.tobytes()).hexdigest()
        groupindex={g:i for i,g in enumerate(inventory)};gi=np.array([groupindex[g] for g in q['groups']]);y=q['y'];pred=q['prediction'];error=pred!=y
        denoms={c:regenerated@np.bincount(gi,weights=w*(y==c),minlength=G) for c in (0,1)};valid=(denoms[0]>0)&(denoms[1]>0)
        # A different construction: each record contributes to group-by-policy
        # sufficient statistics, then full-count draws multiply the whole group.
        stats={m:np.full((1000,20),np.nan) for m in METRICS}
        groupsets=[np.flatnonzero(gi==i) for i in range(G)]
        accepted=np.array([np.sum(actions[:,ii]*w[ii],axis=1) for ii in groupsets]);stats['coverage']=(regenerated@accepted)/G
        errs=[];rejects=[]
        for c,n in [(0,'other'),(1,'positive')]:
            ca=np.array([np.sum(actions[:,ii]*(y[ii]==c)*w[ii],axis=1) for ii in groupsets]);cc=np.array([np.sum(actions[:,ii]*(y[ii]==c)*(~error[ii])*w[ii],axis=1) for ii in groupsets]);ce=np.array([np.sum(actions[:,ii]*(y[ii]==c)*error[ii]*w[ii],axis=1) for ii in groupsets]);cr=np.array([np.sum((~actions[:,ii])*(y[ii]==c)*w[ii],axis=1) for ii in groupsets])
            with np.errstate(divide='ignore',invalid='ignore'):
                stats[n+'_coverage']=(regenerated@ca)/denoms[c][:,None];stats[n+'_correct_accepted_yield']=(regenerated@cc)/denoms[c][:,None]
                errs.append((regenerated@ce)/denoms[c][:,None]);rejects.append((regenerated@cr)/denoms[c][:,None])
        for cost in COSTS:stats[f'balanced_loss_{cost}']=.5*(errs[0]+errs[1]+cost*(rejects[0]+rejects[1]))
        saved=packet(HERE/'bootstrap_arrays'/ap.name);assert list(saved['policy_ids'])==names
        for m in METRICS:
            stats[m][~valid]=np.nan;same(stats[m],saved[m],'all_bootstrap_values');bootstrap_checks+=stats[m].size
            for j,n in enumerate(names):
                row=ix[key+(n,m)];arr=stats[m][:,j];finite=arr[np.isfinite(arr)];assert int(row['valid_draws'])==len(finite)
                same(val(row['point']),pts[n][m],'interval_point');same(val(row['lower']),float(np.quantile(finite,.025)) if len(finite) else None,'interval_lower');same(val(row['upper']),float(np.quantile(finite,.975)) if len(finite) else None,'interval_upper')
        for b in [0,1,2,10,37,111,499,799,999]:
            if not valid[b]:continue
            bw=w*regenerated[b,gi]
            for j in range(20):
                manual=point(y,pred,actions[j],bw)
                for m in METRICS:same(manual[m],stats[m][b,j],'recordwise_bootstrap');recordwise_checks+=1
        all_arrays[key]=(names,stats);all_points[key]=pts
        print('Independent evaluation PASS',ap.stem,flush=True)
    assert len(all_arrays)==48 and target_neighbor_checks==60
    contrastrows=csvrows(HERE/'bootstrap_contrasts.csv');assert len(contrastrows)==4608
    for row in contrastrows:
        key=tuple(row[k] for k in ['encoder','target_set','view','dataset_role']);names,arrays=all_arrays[key];m=row['metric'];left,right=row['left_policy'],row['right_policy'];a=names.index(left);l=arrays[m][:,a];lp=all_points[key][left][m]
        if right=='reject_all':rp=float(m.removeprefix('balanced_loss_'));r=rp
        else:
            if right=='same_prediction_true_accept_all':right=left.split('|')[0]+'|accept_all'
            r=arrays[m][:,names.index(right)];rp=all_points[key][right][m]
        delta=l-r;finite=delta[np.isfinite(delta)]
        same(val(row['point']),lp-rp,'contrast_point');assert int(row['valid_draws'])==len(finite);same(val(row['lower']),float(np.quantile(finite,.025)) if len(finite) else None,'contrast_lower');same(val(row['upper']),float(np.quantile(finite,.975)) if len(finite) else None,'contrast_upper')
    report={'status':'PASS','reviewer':'root independent reconstruction','principal_analysis_imported':False,'implementation_sha256':sha(__file__),'protocol_sha256':sha(HERE/'protocol.json'),'policies_sha256':sha(HERE/'policies.json'),'source_policy_rules_independently_enumerated':source_checks,'role_packets_checked':role_checks,'additional_source_neighbor_queries':proofs,'additional_target_neighbor_queries':target_neighbor_checks,'all_action_record_checks':action_checks,'point_metric_cells':point_checks,'all_bootstrap_metric_cells':bootstrap_checks,'additional_recordwise_bootstrap_cells':recordwise_checks,'all_interval_rows_checked':len(intervals),'all_contrast_rows_checked':len(contrastrows),'all_null_baseline_rows_checked':len(nulls),'all_draw_streams_regenerated':drawhashes,'maximum_absolute_differences':dict(MAXERR),'new_fits_or_inference':0,'limitations':['Computational verification; not clinical adjudication or human ratings.','Fixed source policies, references and classifiers; bootstrap omits their estimation uncertainty.','All historical target collections previously inspected.']}
    (HERE/'INDEPENDENT_VERIFICATION.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ['additional_source_neighbor_queries','all_draw_streams_regenerated']},ensure_ascii=False,indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=4):main()
