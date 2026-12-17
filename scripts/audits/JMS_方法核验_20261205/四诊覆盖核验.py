"""Count eligible independent-group pairs without fitting or exporting patient text."""
import csv
import hashlib
from itertools import combinations
import json
from collections import defaultdict
from pathlib import Path
import os
from zipfile import ZipFile

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

BASE = Path(os.environ["PDS_ESSENTIAL"]).resolve()
HERE = Path(__file__).resolve().parent
V7 = BASE/'PDS_v7_targeted_20261024'
BRANCH = V7/'within_disease_name_holdout'
SOURCE = BASE/'sources/training_search_20261021/downloaded_records'
COHORT = BASE/'PDS_text_research_20261021/cohort.jsonl'
DIMENSIONS = ({'苔白','苔腻'}, {'脉滑'}, {'痰多','胸闷'})
LEXICON = set().union(*DIMENSIONS)
HELD = ('痰湿中阻证','痰湿蒙窍证')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def raw_json(blob):
    raw = blob.decode('utf-8-sig')
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return [json.loads(line) for line in raw.splitlines() if line.strip()]


def eligible_pair(first, second):
    shared = first & second
    return sum(bool(shared & slot) for slot in DIMENSIONS) >= 2


def count_dimensions(terms):
    return sum(bool(terms & slot) for slot in DIMENSIONS)


def group_terms(rows, exam_features):
    return set().union(*(exam_features[row['row_id']] for row in rows))


def summaries(census, exam_features, sample, extras):
    by_name = defaultdict(list)
    for group in sample:
        data = census[group]
        assert set(r['target'] for r in data) == {1}
        assert len({r['original_syndrome'] for r in data}) == 1
        by_name[data[0]['original_syndrome']].append(group_terms(data, exam_features))
    coverage = []
    for name, evidence in sorted(by_name.items()):
        row = extras | {'original_syndrome':name, 'groups':len(evidence),
                        'any_evidence_groups':sum(bool(item) for item in evidence),
                        'two_or_more_dimensions_groups':sum(count_dimensions(item)>=2 for item in evidence)}
        coverage.append(row | {f'groups_with_{word}':sum(word in item for item in evidence)
                               for word in sorted(LEXICON)})
    pairs = []
    for name_a,name_b in combinations(sorted(by_name),2):
        left,right = by_name[name_a],by_name[name_b]
        eligible = np.asarray([[eligible_pair(a,b) for b in right] for a in left],dtype=int)
        maximum = int((maximum_bipartite_matching(csr_matrix(eligible),perm_type='column') != -1).sum())
        assert maximum <= min(eligible.any(axis=0).sum(),eligible.any(axis=1).sum())
        pairs.append(extras | {'name_a':name_a,'name_b':name_b,'groups_a':len(left),'groups_b':len(right),
                              'all_pairs':len(left)*len(right),'evidence_pairs':int(eligible.sum()),
                              'groups_a_with_match':int(eligible.any(axis=1).sum()),
                              'groups_b_with_match':int(eligible.any(axis=0).sum()),
                              'maximum_disjoint_pairs':maximum})
    return coverage,pairs,len(by_name)


def output_rows(path, rows):
    with path.open('x',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    frozen = json.loads(COHORT.with_name('frozen_protocol.json').read_text())
    file_list = ['TCM_SD_TCM_SD_train_dev.zip','TCM_SD_test.json']
    paths = [COHORT,*(SOURCE/name for name in file_list),BRANCH/'PARTITIONS.json',
             BRANCH/'INPUT_HASHES.json',V7/'artifact_manifest.json',HERE/'分析方案.md']
    initial = {path:sha(path) for path in paths}
    assert initial[COHORT]==frozen['dataset_sha256']
    inputs = {Path(r['path']).name:r['sha256'] for r in json.loads((BRANCH/'INPUT_HASHES.json').read_text())}
    for name in file_list:
        assert initial[SOURCE/name]==inputs[name]
    manifest=json.loads((V7/'artifact_manifest.json').read_text())['files']
    assert initial[BRANCH/'PARTITIONS.json']==manifest['within_disease_name_holdout/PARTITIONS.json']

    records = [json.loads(line) for line in COHORT.read_bytes().splitlines()]
    assert len(records)==5184 and sum(r['target'] for r in records)==2180
    originals = {'test':raw_json((SOURCE/'TCM_SD_test.json').read_bytes())}
    with ZipFile(SOURCE/'TCM_SD_TCM_SD_train_dev.zip') as archive:
        originals.update({role:raw_json(archive.read(role+'.json')) for role in ('train','dev')})
    groups = defaultdict(list)
    exam_features = {}
    for r in records:
        rowid = r['row_id']
        role,seq = rowid.split(':')
        raw = originals[role][int(seq)]
        assert raw['syndrome']==r['original_syndrome'] and rowid not in exam_features
        groups[r['dependence_group']].append(r)
        detection = str(raw.get('detection') or '')
        exam_features[rowid] = {word for word in LEXICON if word in detection}
    assert len(groups)==4359

    eligible_bng = {gid:group for gid,group in groups.items() if
                    all((r['domain'],r['source_disease_name'],r['source_disease_code'])
                        == ('vertigo_records','眩晕病','BNG070') for r in group)
                    and len({r['original_syndrome'] for r in group})==1}
    cases = json.loads((BRANCH/'PARTITIONS.json').read_text())['cases']
    assert len(cases)==6 and {r['held_name'] for r in cases}==set(HELD)
    all_coverage,all_pairs,all_conditions = [],[],[]
    for case in sorted(cases,key=lambda r:(r['held_name'],r['seed'])):
        held,seed=case['held_name'],case['seed']
        target=set(case['target']['positive_groups']) | set(case['target']['negative_groups'])
        assert len(target)==200 and len(case['target']['positive_groups'])==40
        extras={'held_name':held,'source_seed':seed}
        for arm,roles in case['arms'].items():
            source_train=set(roles['train']['groups'])
            source_select=set(roles['D_select']['groups'])
            source_gate=set(roles['D_gate']['groups'])
            assert len(source_train)==160 and len(source_select)==len(source_gate)==40
            assert len(source_train | source_select | source_gate | target)==440
            assert all(len(eligible_bng[gid])==1 for gid in source_train|source_select|source_gate)
            if arm=='unseen':
                assert all(eligible_bng[gid][0]['original_syndrome']!=held for gid in source_train|source_select|source_gate)
            positive=roles['train']['positive_groups']
            assert len(positive)==80
            scope=extras | {'scope':f'frozen_train_{arm}'}
            coverage,pair_rows,num_names=summaries(eligible_bng, exam_features, positive, scope)
            all_coverage.extend(coverage)
            all_pairs.extend(pair_rows)
            all_conditions.append(scope | {'positive_groups':len(positive),'complete_names':num_names,
                'name_pair_cells':len(pair_rows),'nonempty_evidence_pair_cells':sum(row['evidence_pairs']>0 for row in pair_rows)})
            if arm=='unseen':
                # Eligibility inventory only. Do not move held-out/development groups or amend old training.
                available=[gid for gid,rs in eligible_bng.items() if
                           len(rs)==1 and rs[0]['target']==1 and rs[0]['original_syndrome']!=held
                           and gid not in target|source_select|source_gate]
                inventory=extras | {'scope':'eligible_training_inventory_held_name_unseen'}
                coverage,pair_rows,num_names=summaries(eligible_bng,exam_features,available,inventory)
                all_coverage.extend(coverage)
                all_pairs.extend(pair_rows)
                all_conditions.append(inventory | {'positive_groups':len(available),'complete_names':num_names,
                    'name_pair_cells':len(pair_rows),'nonempty_evidence_pair_cells':sum(row['evidence_pairs']>0 for row in pair_rows)})

    unseen=[r for r in all_conditions if r['scope']=='frozen_train_unseen']
    assert len(unseen)==6
    can_fit=all(r['nonempty_evidence_pair_cells']>0 for r in unseen)
    assert initial=={path:sha(path) for path in paths}
    out=HERE/'配对覆盖'
    out.mkdir(exist_ok=False)
    output_rows(out/'按证名证据覆盖.csv',all_coverage)
    output_rows(out/'条件及来源组数.csv',all_conditions)
    output_rows(out/'跨证名配对覆盖.csv',all_pairs)
    audit={'records_checked':len(records),'dependence_groups_checked':len(groups),
           'frozen_unseen_training_splits':6,'can_fit_proposed_model_on_frozen_splits':can_fit,
           'input_sha256':{str(path):value for path,value in initial.items()},
           'output_sha256':{path.name:sha(path) for path in sorted(out.glob('*.csv'))}}
    (out/'核验.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({key:audit[key] for key in ['records_checked','dependence_groups_checked',
          'can_fit_proposed_model_on_frozen_splits']},ensure_ascii=False))
    for item in all_conditions:
        if item['scope']=='eligible_training_inventory_held_name_unseen':
            hit=[r for r in all_pairs if all(r[k]==item[k] for k in ('scope','held_name','source_seed'))]
            print(item['held_name'],item['source_seed'],item['positive_groups'],item['complete_names'],
                  'best disjoint by name pair',max((r['maximum_disjoint_pairs'] for r in hit),default=0))


if __name__=='__main__':
    main()
