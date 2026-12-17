"""Separate class allocation and within-class ranking for frozen JMS actions."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import os

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = (Path(os.environ["PDS_ESSENTIAL"]).resolve() / "PDS_v7_targeted_20261024")
RESULTS = BASE/'fixed_budget_controls/results'
COST, TOL = .25, 1e-12
CLASSES = (1,0)
UNIFORM = 'uniform_random_expectation'
JOINT = 'joint_min_rank'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def class_random_loss(acceptance_by_class, error_by_class):
    return np.mean(acceptance_by_class*error_by_class + COST*(1-acceptance_by_class),axis=-1)


def read_rows(path):
    with path.open(newline='',encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def spec_key(row):
    return row['target_set'],row['system_id'],row['method'],float(row['budget'])


def classification(value):
    return 'lower' if value>TOL else 'higher' if value< -TOL else 'equal'


def get_interval(values):
    values=values[np.isfinite(values)]
    bounds=np.quantile(values,[.025,.975]).tolist() if len(values)>=800 else [None,None]
    return (*bounds,len(values))


def evaluate(target, prior, draws_audit):
    actions = RESULTS/'actions'/f'{target}.npz'
    boot = RESULTS/'bootstrap_arrays'/f'{target}.npz'
    with np.load(actions,allow_pickle=False) as a, np.load(boot,allow_pickle=False) as b:
        ids,groups,y,weights,pred,acc=(a[key] for key in ['row_ids','groups','y','weights','prediction','acceptance_probability'])
        assert len(set(ids))==len(ids) and set(y)=={0,1}
        assert np.isfinite(weights).all() and (weights>0).all() and np.isfinite(acc).all()
        assert np.isin(pred,[0,1]).all() and (acc>=0).all() and (acc<=1).all()
        np.testing.assert_array_equal(a['policy_specs_json'],b['policy_specs_json'])
        assert hashlib.sha256(b['draws'].tobytes()).hexdigest()==draws_audit['draw_matrix_sha256']
        np.testing.assert_array_equal(np.unique(groups),b['groups'])
        assert b['draws'].shape==(1000,len(np.unique(groups))) and np.all(b['draws'].sum(axis=1)==len(b['groups']))
        specs = [json.loads(x) for x in a['policy_specs_json']]
        keys = [spec_key(item) for item in specs]
        lookup = {key:i for i,key in enumerate(keys)}
        assert len(keys)==len(lookup) and all(key[0]==target for key in keys)
        accepted_class_boot=np.stack([b['positive_coverage'],b['other_coverage']],axis=-1)
        correct_class_boot=np.stack([b['positive_correct_accepted_yield'],b['other_correct_accepted_yield']],axis=-1)
        actual_boot=b['balanced_loss_0.25']
        np.testing.assert_allclose(class_random_loss(accepted_class_boot,1-correct_class_boot/np.where(
            accepted_class_boot>0,accepted_class_boot,1)),actual_boot,rtol=0,atol=TOL,equal_nan=True)
    rows=[]
    for j, spec in enumerate(specs):
        key = keys[j]
        base_j=lookup[(target,key[1],UNIFORM,key[3])]
        all_j=lookup[(target,key[1],UNIFORM,1.)]
        np.testing.assert_array_equal(pred[j],pred[base_j])
        np.testing.assert_array_equal(pred[j],pred[all_j])
        mistakes=(pred[j]!=y).astype(float)
        class_q=[]; class_error=[]; class_accepted_error=[]
        for label in CLASSES:
            mask=y==label
            w=weights[mask]
            class_q.append(float(w@acc[j,mask]/w.sum()))
            class_error.append(float(w@mistakes[mask]/w.sum()))
            class_accepted_error.append(float(w@(acc[j,mask]*mistakes[mask])/w.sum()))
        qa,err,ea=map(np.asarray,(class_q,class_error,class_accepted_error))
        observed=class_random_loss(qa,ea/np.where(qa>0,qa,1))
        class_null=class_random_loss(qa,err)
        uniform=class_random_loss(np.full(2,key[3]),err)
        archived=prior[key]
        np.testing.assert_allclose(
            [weights@acc[j]/weights.sum(),*qa,*list(qa-ea),observed,uniform],
            [float(archived['coverage']),float(archived['positive_coverage']),float(archived['other_coverage']),
             float(archived['positive_correct_accepted_yield']),float(archived['other_correct_accepted_yield']),
             float(archived['balanced_loss_0.25']),float(prior[keys[base_j]]['balanced_loss_0.25'])],
            rtol=0,atol=TOL,
        )
        baseline_draws=class_random_loss(accepted_class_boot[:,j],1-correct_class_boot[:,all_j])
        within=class_null-observed
        realloc=uniform-class_null
        gain=uniform-observed
        boot_within=baseline_draws-actual_boot[:,j]
        boot_realloc=actual_boot[:,base_j]-baseline_draws
        boot_gain=actual_boot[:,base_j]-actual_boot[:,j]
        np.testing.assert_allclose(boot_realloc+boot_within,boot_gain,rtol=0,atol=TOL,equal_nan=True)
        wlo,whi,valid=get_interval(boot_within)
        alo,ahi,valid_a=get_interval(boot_realloc)
        assert valid==valid_a and abs(realloc+within-gain)<=TOL
        per_class=qa*err-ea
        rows.append(spec | dict(
            positive_coverage=qa[0],other_coverage=qa[1],
            accept_all_positive_error=err[0],accept_all_other_error=err[1],
            actual_loss=observed,global_random_loss=uniform,class_matched_random_loss=class_null,
            gain_vs_global_random=gain,class_allocation_gain=realloc,within_class_ordering_gain=within,
            positive_within_class_gain=per_class[0],other_within_class_gain=per_class[1],
            ordering_low95=wlo,ordering_high95=whi,allocation_low95=alo,allocation_high95=ahi,
            paired_valid_draws=valid,global_random_outcome=classification(gain),
            class_matched_random_outcome=classification(within),beats_reject_all=observed<COST-TOL,
        ))
    return rows


def write_rows(path,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    old_manifest=json.loads((BASE/'artifact_manifest.json').read_text())['files']
    prior_path=RESULTS/'point_metrics.csv'
    old=read_rows(prior_path)
    prior={spec_key(row):row for row in old}
    assert len(old)==len(prior)==1500
    targets=sorted({r['target_set'] for r in old})
    draw_path=RESULTS/'bootstrap_draw_information.json'
    sources=[prior_path,draw_path,BASE/'artifact_manifest.json']
    sources += [RESULTS/folder/f'{target}.npz' for target in targets for folder in ('actions','bootstrap_arrays')]
    before={path:sha(path) for path in sources}
    for path in sources:
        if path != BASE/'artifact_manifest.json':
            assert before[path]==old_manifest[str(path.relative_to(BASE))]
    draw_audits={r['target_set']:r for r in json.loads(draw_path.read_text())['items']}
    rows=[row for target in targets for row in evaluate(target,prior,draw_audits[target])]
    assert len(rows)==1500 and before=={path:sha(path) for path in sources}
    primary=[r for r in rows if r['method']==JOINT and r['budget']==.8 and r['target_set']!='internal_group_split']
    original_counts=Counter(r['global_random_outcome'] for r in primary)
    assert original_counts=={'lower':21,'higher':10,'equal':9}
    assert not any(r['beats_reject_all'] for r in primary)
    summary=[]
    for target in ['All shifted',*sorted({r['target_set'] for r in primary})]:
        part=primary if target=='All shifted' else [r for r in primary if r['target_set']==target]
        inside=Counter(r['class_matched_random_outcome'] for r in part)
        overview = dict(target=target,n=len(part),lower_vs_global=sum(r['global_random_outcome']=='lower' for r in part),
                        lower_vs_class_random=inside['lower'],tie_vs_class_random=inside['equal'],
                        higher_vs_class_random=inside['higher'],
                        class_ordering_ci_lower_above_zero=sum(r['ordering_low95']>TOL for r in part),
                        mean_within_class_gain=float(np.mean([r['within_class_ordering_gain'] for r in part])),
                        mean_class_allocation_gain=float(np.mean([r['class_allocation_gain'] for r in part])))
        summary.append(overview)
    out=HERE/'拒识分解'
    out.mkdir(exist_ok=False)
    write_rows(out/'全预算分类别分解.csv',rows)
    write_rows(out/'主设定40配置.csv',primary)
    write_rows(out/'主设定按目标汇总.csv',summary)
    digest={'configurations':50,'point_rows':len(rows),'primary_shifted':len(primary),
            'original_joint_counts':dict(original_counts),'bootstrap_draws_per_target':1000,
            'input_sha256':{str(path):value for path,value in before.items()},
            'output_sha256':{path.name:sha(path) for path in sorted(out.glob('*.csv'))}}
    (out/'核验.json').write_text(json.dumps(digest,indent=2,ensure_ascii=False)+'\n')
    for row in summary:
        print(row)


if __name__=='__main__':
    main()
