"""Independent v6 frozen-input gates; no encoder training or target fitting."""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import os
import sys
sys.dont_write_bytecode=True
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OLD=ROOT/'PDS_Q1_strengthening_20261023'
V5=ROOT/'PDS_v5_robustness_20261024/source_policy_stability'
ENCODERS=['mmbert','macbert']
CONDITIONS=['internal_group_split','holdout_cough_records','holdout_vertigo_records','holdout_wheeze_records']
VIEWS=['full_right','exam']
SCORES=['original_centered_confidence','ranked_confidence','similarity_only','joint_min_rank']
COSTS=[.1,.25,.5]
METRICS=['balanced_loss_0.1','balanced_loss_0.25','balanced_loss_0.5','coverage',
         'positive_coverage','other_coverage','positive_correct_accepted_yield','other_correct_accepted_yield']


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def readj(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def writej(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);temp=p.with_suffix(p.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');temp.replace(p)
def readcsv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def writecsv(path,rows):
    assert rows
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def weights(groups):
    counts=Counter(groups);return np.array([1./counts[g] for g in groups],dtype=np.float64)
def digest_ids(ids):return hashlib.sha256(('\n'.join(sorted(ids))+'\n').encode()).hexdigest()
def centered_confidence(probability,threshold):
    p=np.asarray(probability,dtype=np.float64);eps=np.finfo(float).eps
    z=np.where(p>=threshold,(p-threshold)/max(1-threshold,eps),(p-threshold)/max(threshold,eps))
    return abs(z)


def nearest_groups(query,reference,reference_groups,reference_ids,k=10,batch=128):
    """Cosine per record -> minimum per source group -> stable closest k groups."""
    x=np.asarray(reference,dtype=np.float64);q=np.asarray(query,dtype=np.float64)
    assert x.ndim==q.ndim==2 and x.shape[1]==q.shape[1] and np.isfinite(x).all() and np.isfinite(q).all()
    order=sorted(range(len(x)),key=lambda i:(reference_groups[i],reference_ids[i]))
    x=x[order];groups=np.array(reference_groups)[order];ids=np.array(reference_ids)[order]
    unique,starts=np.unique(groups,return_index=True);ends=np.r_[starts[1:],len(x)]
    assert len(unique)>=k
    xn=np.linalg.norm(x,axis=1);qn=np.linalg.norm(q,axis=1);assert (xn>0).all() and (qn>0).all()
    means=[];neighbor_groups=[];neighbor_ids=[];neighbor_distances=[]
    for start in range(0,len(q),batch):
        cos=q[start:start+batch]@x.T/(qn[start:start+batch,None]*xn[None,:])
        distances=np.clip(1-cos,0.,2.)
        gd=np.minimum.reduceat(distances,starts,axis=1)
        chosen=np.argsort(gd,axis=1,kind='stable')[:,:k]
        top=np.take_along_axis(gd,chosen,axis=1)
        nearest_record=[]
        for i,selected in enumerate(chosen):
            nearest_record.append([ids[starts[g]+int(np.argmin(distances[i,starts[g]:ends[g]]))] for g in selected])
        means.append(top.mean(axis=1));neighbor_groups.append(unique[chosen]);neighbor_ids.extend(nearest_record);neighbor_distances.append(top)
    return {'mean_distance':np.concatenate(means),'neighbor_groups':np.concatenate(neighbor_groups),
            'neighbor_row_ids':np.asarray(neighbor_ids),'neighbor_distances':np.concatenate(neighbor_distances)}


def brute_neighbors(query,reference,groups,ids,k=10):
    """Independent explicit Python group accumulation for the fixed audit rows."""
    q=np.asarray(query,dtype=np.float64);ref=np.asarray(reference,dtype=np.float64)
    d=np.clip(1-(q[None,:]@ref.T)[0]/(np.linalg.norm(q)*np.linalg.norm(ref,axis=1)),0.,2.)
    best={}
    for distance,g,row_id in zip(d,groups,ids):
        item=(float(distance),row_id)
        if g not in best or item<best[g]:best[g]=item
    ranked=sorted(((v[0],g,v[1]) for g,v in best.items()))[:k]
    return {'mean_distance':sum(r[0] for r in ranked)/k,'neighbor_groups':[r[1] for r in ranked],
            'neighbor_row_ids':[r[2] for r in ranked],'neighbor_distances':[r[0] for r in ranked]}


def fit_cdf(value,weight):
    value=np.asarray(value,dtype=float);weight=np.asarray(weight,dtype=float)
    unique,which=np.unique(value,return_inverse=True);mass=np.bincount(which,weights=weight,minlength=len(unique))
    return {'values':unique,'masses':mass,'prefix':np.r_[0.,np.cumsum(mass)],'total':float(weight.sum())}
def midrank(value,cdf):
    value=np.asarray(value,dtype=float);left=np.searchsorted(cdf['values'],value,side='left');right=np.searchsorted(cdf['values'],value,side='right')
    return np.clip((cdf['prefix'][left]+.5*(cdf['prefix'][right]-cdf['prefix'][left]))/cdf['total'],0.,1.)
def score_components(probability,threshold,distance,cdf_confidence,cdf_distance):
    raw=centered_confidence(probability,threshold);rank=midrank(raw,cdf_confidence);similarity=1-midrank(distance,cdf_distance)
    return {'original_centered_confidence':raw,'ranked_confidence':rank,'similarity_only':similarity,'joint_min_rank':np.minimum(rank,similarity)}


def accept(score,gate):
    if gate['gate_mode']=='accept_all':return np.ones(len(score),dtype=bool)
    if gate['gate_mode']=='reject_all':return np.zeros(len(score),dtype=bool)
    return np.asarray(score)>=gate['cutoff']
def class_balanced_weights(y,w):
    out=np.empty(len(y),dtype=float)
    for c in (0,1):
        selected=y==c;assert w[selected].sum()>0
        out[selected]=.5*w[selected]/w[selected].sum()
    return out
def loss(y,prediction,accepted,w,cost):return float(np.sum(class_balanced_weights(y,w)*(accepted*(prediction!=y)+cost*(~accepted))))
def coverage_gate(score,w,coverage=.8):
    candidates=[{'gate_mode':'threshold','cutoff':float(t)} for t in np.unique(score)]+[{'gate_mode':'reject_all','cutoff':None}]
    assessed=[]
    for gate in candidates:
        a=accept(score,gate);fraction=float(w[a].sum()/w.sum())
        if fraction<=coverage+1e-12:assessed.append((fraction,-gate['cutoff'] if gate['cutoff'] is not None else -np.inf,gate))
    fraction,_,gate=max(assessed,key=lambda r:(r[0],r[1]))
    return {**gate,'D_gate_realized_coverage':fraction,'D_gate_optimized_loss':None,'candidate_count':len(candidates)}
def cost_gate(y,prediction,score,w,cost):
    candidates=[{'gate_mode':'accept_all','cutoff':None}]+[{'gate_mode':'threshold','cutoff':float(t)} for t in np.unique(score)]+[{'gate_mode':'reject_all','cutoff':None}]
    evaluated=[]
    for gate in candidates:
        a=accept(score,gate);evaluated.append((loss(y,prediction,a,w,cost),float(w[a].sum()/w.sum()),gate))
    minimum=min(r[0] for r in evaluated);tied=[r for r in evaluated if r[0]<=minimum+1e-12]
    def key(r):
        g=r[2];cutoff=np.inf if g['gate_mode']=='reject_all' else (-np.inf if g['gate_mode']=='accept_all' else g['cutoff'])
        return r[1],-cutoff
    selected=min(tied,key=key)
    return {**selected[2],'D_gate_realized_coverage':selected[1],'D_gate_optimized_loss':selected[0],'candidate_count':len(candidates)}


def metrics(y,prediction,accepted,w):
    y=np.asarray(y);prediction=np.asarray(prediction);accepted=np.asarray(accepted);w=np.asarray(w)
    assert all(w[y==c].sum()>0 for c in (0,1))
    result={'coverage':float(w[accepted].sum()/w.sum())};error=prediction!=y;accepted_weight=w[accepted].sum()
    result['accepted_error']=float(w[accepted&error].sum()/accepted_weight) if accepted_weight>0 else None
    class_errors=[]
    for c,name in [(1,'positive'),(0,'other')]:
        mask=y==c;denom=w[mask].sum();accepted_class=w[mask&accepted].sum()
        result[name+'_coverage']=float(accepted_class/denom)
        result[name+'_correct_accepted_yield']=float(w[mask&accepted&(~error)].sum()/denom)
        class_errors.append(float(w[mask&accepted&error].sum()/accepted_class) if accepted_class>0 else None)
    result['accepted_balanced_error']=float(np.mean(class_errors)) if all(v is not None for v in class_errors) else None
    for cost in COSTS:
        result[f'balanced_loss_{cost}']=loss(y,prediction,accepted,w,cost)
        result[f'loss_minus_reject_all_{cost}']=result[f'balanced_loss_{cost}']-cost
    return result


def bootstrap(y,prediction,accepted,groups,seed,replicates=1000):
    """Fixed action, whole full-partition group counts; paired 20-policy arrays."""
    inventory=sorted(set(groups));lookup={g:i for i,g in enumerate(inventory)};which=np.array([lookup[g] for g in groups]);G=len(inventory)
    draws=np.random.default_rng(seed).multinomial(G,np.full(G,1/G),size=replicates)
    w=weights(groups);a=np.asarray(accepted,dtype=bool);pred=np.asarray(prediction,dtype=bool)
    if pred.ndim==1:pred=np.broadcast_to(pred,a.shape)
    def aggregate(values):
        values=np.asarray(values);result=np.zeros((G,values.shape[0]),dtype=float)
        np.add.at(result,which,(values*w).T)
        return draws@result
    numerator=aggregate(a);denominator=np.full(replicates,float(G));results={'coverage':numerator/denominator[:,None]}
    class_denoms=[];class_error=[];class_reject=[]
    for c,name in [(1,'positive'),(0,'other')]:
        mask=np.asarray(y)==c;denom=draws@np.bincount(which,weights=w*mask,minlength=G);class_denoms.append(denom)
        ac=aggregate(a&mask);correct=aggregate(a&mask&(pred==y));err=aggregate(a&mask&(pred!=y));rejected=aggregate((~a)&mask)
        results[name+'_coverage']=np.divide(ac,denom[:,None],out=np.full_like(ac,np.nan),where=denom[:,None]>0)
        results[name+'_correct_accepted_yield']=np.divide(correct,denom[:,None],out=np.full_like(correct,np.nan),where=denom[:,None]>0)
        class_error.append(err);class_reject.append(rejected)
    valid=(class_denoms[0]>0)&(class_denoms[1]>0)
    for cost in COSTS:
        value=np.zeros_like(class_error[0])
        for err,rej,denom in zip(class_error,class_reject,class_denoms):
            value+=.5*np.divide(err+cost*rej,denom[:,None],out=np.full_like(err,np.nan),where=denom[:,None]>0)
        results[f'balanced_loss_{cost}']=value
    for metric in METRICS:results[metric][~valid]=np.nan
    return results,{'seed':seed,'inventory':inventory,'inventory_sha256':digest_ids(inventory),'count_matrix_sha256':hashlib.sha256(draws.tobytes()).hexdigest(),'draws':draws,'valid_both_class_draws':int(valid.sum())}
def interval(array):
    valid=np.asarray(array)[np.isfinite(array)]
    return {'valid_draws':len(valid),'lower':float(np.quantile(valid,.025)) if len(valid) else None,
            'upper':float(np.quantile(valid,.975)) if len(valid) else None}
