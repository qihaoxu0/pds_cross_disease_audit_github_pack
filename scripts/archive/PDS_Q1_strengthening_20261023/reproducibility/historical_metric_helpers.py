"""Verbatim historical pure metric helpers; no runner import or top-level mutation.
No fitting or bootstrap function is included. Threshold helper is provided only
for explicit source-development use, not retrospective target optimization.
"""
from collections import Counter
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, confusion_matrix

def gweights(rows):
    c=Counter(r['dependence_group'] for r in rows)
    return np.array([1.0/c[r['dependence_group']] for r in rows],dtype=np.float64)

def outcome(y,s,threshold,w):
    pred=(np.asarray(s)>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1],sample_weight=w).ravel()
    return {'AUROC':float(roc_auc_score(y,s,sample_weight=w)) if len(np.unique(y[w>0]))==2 else None,
      'AP':float(average_precision_score(y,s,sample_weight=w)) if np.sum(w*y)>0 else None,
      'macro_F1':float(f1_score(y,pred,labels=[0,1],average='macro',sample_weight=w,zero_division=0)),
      'PDS_precision':float(tp/(tp+fp)) if tp+fp else 0.,
      'PDS_recall':float(tp/(tp+fn)) if tp+fn else None,
      'specificity':float(tn/(tn+fp)) if tn+fp else None,
      'prevalence':float(np.sum(w*y)/sum(w)),
      'confusion_weighted':{'tn':float(tn),'fp':float(fp),'fn':float(fn),'tp':float(tp)}}

def dev_threshold(y,s,w):
    candidates=np.unique(np.r_[np.quantile(s,np.linspace(0,1,101)),np.nextafter(max(s),np.inf)])
    best=None
    for t in candidates:
        score=f1_score(y,np.asarray(s)>=t,labels=[0,1],average='macro',sample_weight=w,zero_division=0)
        # Deterministic ties; no test outcomes used.
        key=(float(score),-abs(float(t)-float(np.median(s))))
        if best is None or key>best[0]:best=(key,float(t))
    return best[1]
