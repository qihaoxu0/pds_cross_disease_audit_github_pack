# Evaluation tables

The CSVs are projections of the locked study results. Numeric strings retain the stored precision. Empty fields represent unavailable values, including undefined quantities or a training seed that does not apply to a fixed encoder. Do not replace missing fields with zero.

## How to read these tables

- **Stage 1** combines 48 model summaries, 10,392 record-level score rows, conditional group-bootstrap intervals and 24 paired comparisons. `held_code` uses the two public codes in [the inventory](../data/README.md). Join `target_scores.csv` to `target_metrics.csv` by `case_id`. The same target records are evaluated repeatedly.
- **Stage 2** contains 50 classifier–target configurations, five policies including uniform random deferral and six coverage values from 0 to 1. The primary operating point is 0.80 with relative review cost 0.25. Both classes receive equal weight in loss. `stage2/strata` contains 51,300 aggregate rows partitioned by target. The same stratum identifier denotes the same original label within these five files. The label strings themselves are omitted.
- **Stage 3** contains gate and target metrics, interval summaries, paired geometry comparisons and null baselines. The 30 model–target comparisons include six internal and 24 shifted evaluations. Filter `policy_id` to `joint_min_rank|cost:0.25` in the geometry comparisons to recover the primary transported-threshold policy.
- **Extensions** contain Stage 1 equal-coverage estimates, Stage 3 matched-coverage and transported-threshold comparisons, and the 40 shifted configurations classified into the three feasibility regimes. A negative fine-tuned minus frozen loss difference indicates lower loss after replacing the embedding. The score contribution in the Shapley analysis is distinct from within-class ordering gain.
- **Sensitivity** contains the class-matched decomposition, the frozen-model lower bounds, ranking comparisons, lexical pairing counts and positive group reweighting results. The lexical pair codes are local to the pairing table. The group reweighting file contains JSON-encoded numeric summaries and an interval-type label. Its positive-weight sensitivity intervals have a different interpretation from frequentist confidence intervals.
- **Exception audit** lists the 11 shifted policy configurations with loss below 0.25 among the 640 nontrivial budget comparisons of the four active scores. Four use joint scoring. All occur below the primary coverage level.

The public package contains no record narratives, original syndrome strings or measurement text. The numeric targets and coded row keys remain linkable to the upstream benchmark records. See [the verification instructions](../scripts/README.md) for reproducible checks.

## Files and row counts

### `exception_audit`

| CSV | Data rows |
|---|---:|
| [`all_exceptions.csv`](exception_audit/all_exceptions.csv) | 11 |

### `extensions`

| CSV | Data rows |
|---|---:|
| [`expA_stage1_24pairs_q80.csv`](extensions/expA_stage1_24pairs_q80.csv) | 24 |
| [`expA_stage1_48models_q80.csv`](extensions/expA_stage1_48models_q80.csv) | 48 |
| [`expB_cross_coverage_shapley_30pairs.csv`](extensions/expB_cross_coverage_shapley_30pairs.csv) | 30 |
| [`expB_equal_coverage_30pairs.csv`](extensions/expB_equal_coverage_30pairs.csv) | 240 |
| [`expC_40configs_three_regimes.csv`](extensions/expC_40configs_three_regimes.csv) | 40 |

### `sensitivity`

| CSV | Data rows |
|---|---:|
| [`class_matched_40configs.csv`](sensitivity/class_matched_40configs.csv) | 40 |
| [`class_matched_all_budgets.csv`](sensitivity/class_matched_all_budgets.csv) | 1,500 |
| [`class_matched_by_target.csv`](sensitivity/class_matched_by_target.csv) | 5 |
| [`class_neighbor_paired_q080.csv`](sensitivity/class_neighbor_paired_q080.csv) | 100 |
| [`class_neighbor_point_metrics.csv`](sensitivity/class_neighbor_point_metrics.csv) | 1,080 |
| [`fixed_classifier_floor.csv`](sensitivity/fixed_classifier_floor.csv) | 120 |
| [`four_diag_pair_coverage.csv`](sensitivity/four_diag_pair_coverage.csv) | 42 |
| [`four_diag_source_groups.csv`](sensitivity/four_diag_source_groups.csv) | 18 |
| [`positive_weight_comparisons.csv`](sensitivity/positive_weight_comparisons.csv) | 288 |
| [`source_benefit_paired_q080.csv`](sensitivity/source_benefit_paired_q080.csv) | 180 |
| [`source_benefit_point_metrics.csv`](sensitivity/source_benefit_point_metrics.csv) | 1,560 |

### `stage1`

| CSV | Data rows |
|---|---:|
| [`paired_conditional_intervals.csv`](stage1/paired_conditional_intervals.csv) | 144 |
| [`paired_seen_minus_unseen.csv`](stage1/paired_seen_minus_unseen.csv) | 24 |
| [`source_allocation_descriptive_summary.csv`](stage1/source_allocation_descriptive_summary.csv) | 48 |
| [`target_conditional_intervals.csv`](stage1/target_conditional_intervals.csv) | 288 |
| [`target_metrics.csv`](stage1/target_metrics.csv) | 48 |
| [`target_scores.csv`](stage1/target_scores.csv) | 10,392 |

### `stage2`

| CSV | Data rows |
|---|---:|
| [`fine_three_seed_summary.csv`](stage2/fine_three_seed_summary.csv) | 3,600 |
| [`metric_intervals.csv`](stage2/metric_intervals.csv) | 18,000 |
| [`paired_contrast_intervals.csv`](stage2/paired_contrast_intervals.csv) | 25,200 |
| [`point_metrics.csv`](stage2/point_metrics.csv) | 1,500 |

### `stage2/strata`

| CSV | Data rows |
|---|---:|
| [`holdout_cough_records.csv`](stage2/strata/holdout_cough_records.csv) | 9,000 |
| [`holdout_vertigo_records.csv`](stage2/strata/holdout_vertigo_records.csv) | 14,100 |
| [`holdout_wheeze_records.csv`](stage2/strata/holdout_wheeze_records.csv) | 11,100 |
| [`internal_group_split.csv`](stage2/strata/internal_group_split.csv) | 11,400 |
| [`MTCMB100_using_internal_source.csv`](stage2/strata/MTCMB100_using_internal_source.csv) | 5,700 |

### `stage3`

| CSV | Data rows |
|---|---:|
| [`all_point_metrics.csv`](stage3/all_point_metrics.csv) | 1,080 |
| [`bootstrap_contrasts.csv`](stage3/bootstrap_contrasts.csv) | 12,744 |
| [`bootstrap_intervals.csv`](stage3/bootstrap_intervals.csv) | 8,640 |
| [`D_gate_metrics.csv`](stage3/D_gate_metrics.csv) | 480 |
| [`geometry_paired_comparisons.csv`](stage3/geometry_paired_comparisons.csv) | 600 |
| [`null_baseline_metrics.csv`](stage3/null_baseline_metrics.csv) | 108 |
| [`paired_geometry_bootstrap_contrasts.csv`](stage3/paired_geometry_bootstrap_contrasts.csv) | 4,800 |
| [`source_geometry_paired_comparisons.csv`](stage3/source_geometry_paired_comparisons.csv) | 480 |
| [`source_paired_geometry_bootstrap_contrasts.csv`](stage3/source_paired_geometry_bootstrap_contrasts.csv) | 3,840 |
| [`target_metrics.csv`](stage3/target_metrics.csv) | 600 |
