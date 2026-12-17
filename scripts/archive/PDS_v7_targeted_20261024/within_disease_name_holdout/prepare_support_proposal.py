"""Support-only design audit. This file does not fit a model or inspect scores."""
from pathlib import Path
import collections
import hashlib
import json
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'PDS_Q1_strengthening_20261023'))
from analysis_common import COHORT_SHA, load_data, sha, writej

NAMES = ['痰湿中阻证', '痰湿蒙窍证']
SEEDS = [20261024, 20261025, 20261026]
DOMAIN = 'vertigo_records'
DISEASE_CODE = 'BNG070'
DISEASE_NAME = '眩晕病'


def priority(value, salt):
    return hashlib.sha256((salt + '|' + value).encode()).hexdigest(), value


def prepare():
    rows = load_data()
    grouped = collections.defaultdict(list)
    for index, row in enumerate(rows):
        grouped[row['dependence_group']].append(index)
    pure = {group: indices for group, indices in grouped.items()
            if {rows[i]['domain'] for i in indices} == {DOMAIN}
            and len({rows[i]['original_syndrome'] for i in indices}) == 1
            and {rows[i]['source_disease_code'] for i in indices} == {DISEASE_CODE}
            and {rows[i]['source_disease_name'] for i in indices} == {DISEASE_NAME}}
    name_groups = {name: {group: indices for group, indices in pure.items()
                         if rows[indices[0]]['original_syndrome'] == name}
                   for name in NAMES}
    negatives = {group: indices for group, indices in pure.items()
                 if rows[indices[0]]['target'] == 0}
    target_negative = sorted(negatives, key=lambda g: priority(g, '20261024|v7-name-target-negative'))[:160]
    targets = {}
    for name in NAMES:
        positive = sorted(name_groups[name], key=lambda g: priority(g, '20261024|v7-name-target-positive|' + name))[:40]
        targets[name] = {'positive_groups': positive, 'negative_groups': target_negative,
                         'row_ids': sorted(rows[i]['row_id'] for g in positive + target_negative for i in pure[g])}
    partitions = []
    role_slices = {'train': (0, 40), 'D_select': (40, 50), 'D_gate': (50, 60)}
    for name in NAMES:
        other = next(n for n in NAMES if n != name)
        forbidden = set(targets[name]['positive_groups'] + target_negative)
        held = [g for g, ids in name_groups[name].items() if len(ids) == 1 and g not in forbidden]
        other_pool = [g for g, ids in name_groups[other].items() if len(ids) == 1 and g not in forbidden]
        neg_pool = [g for g, ids in negatives.items() if len(ids) == 1 and g not in forbidden]
        assert len(held) >= 60 and len(other_pool) >= 120 and len(neg_pool) >= 120
        for seed in SEEDS:
            salt = str(seed) + '|v7-name-source|'
            held_selected = sorted(held, key=lambda g: priority(g, salt + name + '|held'))[:60]
            other_selected = sorted(other_pool, key=lambda g: priority(g, salt + name + '|other'))[:120]
            neg_selected = sorted(neg_pool, key=lambda g: priority(g, salt + 'shared-negative'))[:120]
            common, replacement = other_selected[:60], other_selected[60:]
            arms = {}
            for arm in ['seen', 'unseen']:
                arms[arm] = {}
                for role, (lo, hi) in role_slices.items():
                    positive_groups = common[lo:hi] + (held_selected if arm == 'seen' else replacement)[lo:hi]
                    # Both source negative roles contain twice as many groups as each half-positive role.
                    negative_groups = neg_selected[2 * lo:2 * hi]
                    groups = positive_groups + negative_groups
                    role_rows = sorted(rows[pure[g][0]]['row_id'] for g in groups)
                    arms[arm][role] = {'groups': groups, 'positive_groups': positive_groups,
                                       'negative_groups': negative_groups, 'row_ids': role_rows}
            partitions.append({'held_name': name, 'other_positive_name': other, 'seed': seed,
                               'target': targets[name], 'arms': arms})
    proposal = {
        'status': 'SUPPORT_ONLY_PROPOSAL_REQUIRES_ROOT_REVIEW_BEFORE_ANY_FIT',
        'cohort_sha256': COHORT_SHA,
        'endpoint': 'Exact original-name lexical-family recognition; other names are not adjudicated clinical negatives.',
        'domain': DOMAIN, 'source_disease_code': DISEASE_CODE, 'source_disease_name': DISEASE_NAME,
        'whole_group_disease_code_and_name_purity_required': True,
        'held_names': NAMES, 'source_allocation_seeds': SEEDS,
        'target': {'held_positive_groups_each': 40, 'shared_nonfamily_control_groups': 160,
                   'hash_seed': 20261024, 'retain_all_records_in_selected_groups': True,
                   'identical_across_arms_models_views_allocation_seeds': True},
        'source': {'single_original_name_single_domain_groups_only': True,
                   'singleton_groups_only': True, 'positive_groups_each_arm': 120,
                   'negative_groups_each_arm': 120,
                   'role_class_counts': {'train': [80, 80], 'D_select': [20, 20], 'D_gate': [20, 20]},
                   'seen_positive_composition': {'held_name': 60, 'other_name': 60},
                   'unseen_positive_composition': {'held_name': 0, 'other_name': 120},
                   'shared_positive_groups_role_identical': 60,
                   'shared_negative_groups_role_identical': 120,
                   'precise_source_matching': 'Both class record counts and dependence-group counts match in every role.',
                   'restriction_reason': 'Singleton source groups allow exact record/group matching of the replacement contrast; target retains multi-record groups.'},
        'fits_proposed': {'total': 48, 'encoders': ['mmbert', 'macbert'], 'views': ['full_right', 'exam'],
                          'classifier': {'name': 'LogisticRegression', 'C': 1.0, 'solver': 'liblinear',
                                         'max_iter': 1500, 'random_state': 20261024},
                          'scaler': 'StandardScaler fit only source train',
                          'training_weights': 'Existing balanced_training_weights on source train only',
                          'encoder_training': 'No new deep fit or encoder forward; cached frozen features'},
        'outcomes_proposed': {'primary': ['group-weighted AUROC', 'class-balanced error at D_select macroF1 threshold'],
                              'secondary': ['positive correct yield / recall', 'other-name correct yield / specificity',
                                            'AP', 'macro_F1'],
                              'optional_pending_root_decision': 'Confidence-only source-cost gate lambda .25 fitted only D_gate'},
        'contrasts_proposed': 'Seen minus unseen, paired by name/seed/encoder/view on identical target; all 24 pairs shown.',
        'bootstrap_proposed': {'draws': 1000, 'sampling_unit': 'dependence group',
                                'paired_across_arms_models_views_seeds': True,
                                'conditional_only': 'Targets and fitted models fixed; not source-allocation population uncertainty.',
                                'minimum_valid_for_interval': 800},
        'interpretation_limits': ['All historical records have already been examined; exploratory controlled analysis, not pristine confirmation.',
                                  'The two target tests share control groups and may use one another\'s target-positive groups as source in the other experiment; not independent cohorts.',
                                  'A seen/unseen contrast changes positive source-name composition; it does not identify a causal effect of name absence.',
                                  'Same recorded disease reduces one source of mixing but cannot establish patient-level comparability or causally isolate wording.',
                                  'Frozen encoder pretraining exposure is unknown; unseen means absent from actual source train/D_select/D_gate only.',
                                  '120 source-positive groups are a fixed feasibility choice, not a power calculation; only 20 positive groups per threshold/gate role.',
                                  'Only two exact names and one disease are supported; other positive original names excluded from the source in both arms.'],
    }
    audit = {'status': 'SUPPORT_ONLY_NO_NEW_SCORE_ACCESS_NO_FIT', 'cohort_sha256': COHORT_SHA,
             'domain_records': sum(r['domain'] == DOMAIN for r in rows),
             'domain_groups': len({r['dependence_group'] for r in rows if r['domain'] == DOMAIN}),
             'restricted_disease_code': DISEASE_CODE, 'restricted_disease_name': DISEASE_NAME,
             'all_records_in_any_selected_group_meet_code_name_restriction': True,
             'mixed_name_domain_groups_excluded': sum(any(rows[i]['domain'] == DOMAIN for i in ids) and
                                                       len({rows[i]['original_syndrome'] for i in ids}) > 1
                                                       for ids in grouped.values()),
             'cross_domain_groups_touching_domain': sum(any(rows[i]['domain'] == DOMAIN for i in ids) and
                                                         len({rows[i]['domain'] for i in ids}) > 1
                                                         for ids in grouped.values()),
             'pure_names': {name: {'groups': len(pool), 'records': sum(map(len, pool.values())),
                                  'group_size_histogram': dict(collections.Counter(map(len, pool.values())))}
                            for name, pool in name_groups.items()},
             'pure_other_name_controls': {'groups': len(negatives), 'records': sum(map(len, negatives.values())),
                                          'singleton_groups': sum(len(ids) == 1 for ids in negatives.values())},
             'target_support': {name: {'rows': len(spec['row_ids']), 'groups': 200,
                                       'positive_records': sum(len(pure[g]) for g in spec['positive_groups']),
                                       'other_name_records': sum(len(pure[g]) for g in spec['negative_groups'])}
                                for name, spec in targets.items()},
             'all_partition_role_counts': []}
    for case in partitions:
        for arm, roles in case['arms'].items():
            source_sets = []
            for role, spec in roles.items():
                source_sets.append(set(spec['groups']))
                assert not set(spec['groups']) & set(case['target']['positive_groups'] + case['target']['negative_groups'])
                if arm == 'unseen':
                    assert all(rows[pure[g][0]]['original_syndrome'] != case['held_name'] for g in spec['groups'])
                audit['all_partition_role_counts'].append({'held_name': case['held_name'], 'seed': case['seed'],
                    'arm': arm, 'role': role, 'groups': len(spec['groups']), 'records': len(spec['row_ids']),
                    'positive': len(spec['positive_groups']), 'other': len(spec['negative_groups'])})
            assert all(not source_sets[i] & source_sets[j] for i in range(3) for j in range(i))
    inputs = [{'path': str(ROOT / 'PDS_text_research_20261021/cohort.jsonl'), 'sha256': COHORT_SHA},
              {'path': str(ROOT / 'PDS_Q1_strengthening_20261023/analysis_common.py'),
               'sha256': sha(ROOT / 'PDS_Q1_strengthening_20261023/analysis_common.py')}]
    for encoder in ['mmbert', 'macbert']:
        for view in ['full_right', 'exam']:
            path = ROOT / 'PDS_Q1_strengthening_20261023/encoder_controls' / encoder / ('features_' + view + '.npy')
            inputs.append({'path': str(path), 'sha256': sha(path)})
    writej(HERE / 'SUPPORT_ONLY_AUDIT.json', audit)
    writej(HERE / 'PROTOCOL_PROPOSAL.json', proposal)
    writej(HERE / 'PROPOSED_PARTITIONS.json', {'status': 'PROPOSED_NO_FIT', 'cases': partitions})
    writej(HERE / 'PROPOSED_INPUT_HASHES.json', inputs)
    print(json.dumps({'audit_status': audit['status'], 'targets': audit['target_support'],
                      'partitions': len(partitions), 'fits_proposed': 48}, ensure_ascii=False))


if __name__ == '__main__':
    prepare()
