# Evaluation and verification code

## Run with the published data

Use Python 3.10 or later. Run the following from the repository root.

```bash
python scripts/verify_release.py
python scripts/reproduce_regimes.py
```

- `verify_release.py` uses the standard library. It verifies all SHA-256 entries before checking the released indices, held-out target membership and decision thresholds. It recomputes 48 weighted AUROCs and balanced error rates, checks all 1,500 Stage 2 additive decompositions, identifies the 11 low-loss exceptions, recomputes the 40 fixed-classifier loss bounds and checks the equal-coverage and Shapley tables.
- `reproduce_regimes.py` needs NumPy. It combines the five coded stratum tables in a temporary directory and runs the original Experiment C calculation. It compares every output field with the released 40-row reference table. To retain a new CSV, add `--save ../recovered_regimes.csv` with a fresh path outside this checkout.
- Both entry points were added for this release. They can run offline with the files in this repository. They do not train classifiers, reconstruct raw records or reproduce all bootstrap draws.

## Original analyses and additional inputs

The source tree under `archive/` keeps the study's relative project layout. Some programs verify original input or protocol hashes, use local model assets, write intermediate files, or expect a particular hardware backend. Use a **separate working copy** with the required original inputs to run those branches. Do not write sensitive intermediates into a public checkout. Installing the Python packages alone does not restore the research archive.

- `PDS_Q1_strengthening_20261023` contains the shared scorer, encoder controls, input handling and external evaluation routines.
- `PDS_v5_robustness_20261024` contains fine-tuned policy comparisons and independent checks for positive exponential group weights. Upon normalization, these weights yield the Dirichlet sensitivity analysis. The historical generator references a prior `support_core.py` and protocol/input locks that are absent from the distributed archive. The original verifier and the tabulated sensitivity results are included.
- `PDS_v6_innovation_20261024` contains the shared distance, scoring, threshold and bootstrap routines, the frozen analysis, and the fine-tuned score-gate evaluation used as the reference in Stage 3.
- `PDS_v7_targeted_20261024` contains the matched replacement, tied-block budget and embedding branches. The final fixed-budget verifier is `verify_fixed_budget_independently_v6.py`. The representation extractor expects pre-existing local checkpoints. Original protocols, draw matrices, feature caches and weights are not distributed here.
- `audits/` contains the lexical pairing, class-matched decomposition, alternative ranking and linear-programming routines. Their original workstation roots were replaced with environment variables. Set `PDS_ESSENTIAL` to the essential archive root and `PDS_BACKUP` to the backup project directory. The scripts may also need the original study manifests, plan files and source archives. Fixed lexical rules and field names in the source are part of the algorithm.
- `extensions/run_exp_A.py` computes 48 model summaries and 24 paired contrasts at 80% coverage, using the original features, held-out scores and paired draw matrices. `extensions/run_exp_B_and_C.py` evaluates four matched coverage levels, cross-coverage Shapley effects and the three failure regimes. Both use `PDS_PROJECT` for the original project root and `PDS_RESULTS` for a separate writable results directory. The input layout includes `_v15_exp_cache`, `_source_data` and `CNS_Figure_Reconstruction_Pack/02_Source_Data_CSVs`.
- All five extension CSVs matched their original values in a replay using the author's cached inputs with the default numerical backend. In a separate single-thread run, two similarity-only losses in the Stage 1 MacBERT examination-only branch differed by at most 0.00124. The joint-score estimates and all 24 paired contrasts were unchanged. Near ties can make thresholded results sensitive to numerical settings. The release uses the original stored results.

## File inventory

Paths below are relative to this directory.

### `archive/PDS_Q1_strengthening_20261023`

- [`analysis_common.py`](archive/PDS_Q1_strengthening_20261023/analysis_common.py)

### `archive/PDS_Q1_strengthening_20261023/encoder_controls`

- [`run_encoder_controls.py`](archive/PDS_Q1_strengthening_20261023/encoder_controls/run_encoder_controls.py)
- [`verify_encoder_results.py`](archive/PDS_Q1_strengthening_20261023/encoder_controls/verify_encoder_results.py)

### `archive/PDS_Q1_strengthening_20261023/external_evaluation`

- [`run_external_evaluation.py`](archive/PDS_Q1_strengthening_20261023/external_evaluation/run_external_evaluation.py)

### `archive/PDS_Q1_strengthening_20261023/input_coverage`

- [`coverage_control.py`](archive/PDS_Q1_strengthening_20261023/input_coverage/coverage_control.py)

### `archive/PDS_Q1_strengthening_20261023/reproducibility`

- [`historical_metric_helpers.py`](archive/PDS_Q1_strengthening_20261023/reproducibility/historical_metric_helpers.py)

### `archive/PDS_v5_robustness_20261024/finetuned_replication`

- [`evaluate_finetuned_policies.py`](archive/PDS_v5_robustness_20261024/finetuned_replication/evaluate_finetuned_policies.py)
- [`verify_finetuned_policy_evaluation.py`](archive/PDS_v5_robustness_20261024/finetuned_replication/verify_finetuned_policy_evaluation.py)

### `archive/PDS_v5_robustness_20261024/standardization_sensitivity`

- [`run_positive_weight_sensitivity.py`](archive/PDS_v5_robustness_20261024/standardization_sensitivity/run_positive_weight_sensitivity.py)
- [`verify_positive_weight_sensitivity.py`](archive/PDS_v5_robustness_20261024/standardization_sensitivity/verify_positive_weight_sensitivity.py)

### `archive/PDS_v6_innovation_20261024/fine_score_gate_extension`

- [`run_fine_score_gates.py`](archive/PDS_v6_innovation_20261024/fine_score_gate_extension/run_fine_score_gates.py)
- [`summarize_fine_score_gates.py`](archive/PDS_v6_innovation_20261024/fine_score_gate_extension/summarize_fine_score_gates.py)
- [`verify_fine_score_gates.py`](archive/PDS_v6_innovation_20261024/fine_score_gate_extension/verify_fine_score_gates.py)
- [`verify_reported_summaries.py`](archive/PDS_v6_innovation_20261024/fine_score_gate_extension/verify_reported_summaries.py)

### `archive/PDS_v6_innovation_20261024/input_applicability_gating`

- [`applicability_common.py`](archive/PDS_v6_innovation_20261024/input_applicability_gating/applicability_common.py)
- [`audit_source_and_features.py`](archive/PDS_v6_innovation_20261024/input_applicability_gating/audit_source_and_features.py)
- [`run_input_applicability_gating.py`](archive/PDS_v6_innovation_20261024/input_applicability_gating/run_input_applicability_gating.py)
- [`verify_frozen_primary.py`](archive/PDS_v6_innovation_20261024/input_applicability_gating/verify_frozen_primary.py)
- [`verify_primary_independently.py`](archive/PDS_v6_innovation_20261024/input_applicability_gating/verify_primary_independently.py)

### `archive/PDS_v7_targeted_20261024/finetuned_geometry`

- [`export_geometry_pairs.py`](archive/PDS_v7_targeted_20261024/finetuned_geometry/export_geometry_pairs.py)
- [`extract_finetuned_features.py`](archive/PDS_v7_targeted_20261024/finetuned_geometry/extract_finetuned_features.py)
- [`run_finetuned_geometry.py`](archive/PDS_v7_targeted_20261024/finetuned_geometry/run_finetuned_geometry.py)
- [`source_api_stress.py`](archive/PDS_v7_targeted_20261024/finetuned_geometry/source_api_stress.py)
- [`source_batch_profile.py`](archive/PDS_v7_targeted_20261024/finetuned_geometry/source_batch_profile.py)

### `archive/PDS_v7_targeted_20261024/fixed_budget_controls`

- [`build_reporting_summary.py`](archive/PDS_v7_targeted_20261024/fixed_budget_controls/build_reporting_summary.py)
- [`run_fixed_budget_controls.py`](archive/PDS_v7_targeted_20261024/fixed_budget_controls/run_fixed_budget_controls.py)
- [`verify_fixed_budget_independently_v6.py`](archive/PDS_v7_targeted_20261024/fixed_budget_controls/verify_fixed_budget_independently_v6.py)
- [`verify_reporting_summary.py`](archive/PDS_v7_targeted_20261024/fixed_budget_controls/verify_reporting_summary.py)

### `archive/PDS_v7_targeted_20261024`

- [`review_all_results_v7.py`](archive/PDS_v7_targeted_20261024/review_all_results_v7.py)

### `archive/PDS_v7_targeted_20261024/within_disease_name_holdout`

- [`prepare_support_proposal.py`](archive/PDS_v7_targeted_20261024/within_disease_name_holdout/prepare_support_proposal.py)
- [`run_name_holdout.py`](archive/PDS_v7_targeted_20261024/within_disease_name_holdout/run_name_holdout.py)
- [`verify_name_holdout.py`](archive/PDS_v7_targeted_20261024/within_disease_name_holdout/verify_name_holdout.py)

### `audits/JMS_方法核验_20261205`

- [`四诊覆盖核验.py`](audits/JMS_%E6%96%B9%E6%B3%95%E6%A0%B8%E9%AA%8C_20261205/%E5%9B%9B%E8%AF%8A%E8%A6%86%E7%9B%96%E6%A0%B8%E9%AA%8C.py)
- [`拒识损失分解.py`](audits/JMS_%E6%96%B9%E6%B3%95%E6%A0%B8%E9%AA%8C_20261205/%E6%8B%92%E8%AF%86%E6%8D%9F%E5%A4%B1%E5%88%86%E8%A7%A3.py)

### `audits/JMS_源端收益排序_20261205`

- [`benefit.py`](audits/JMS_%E6%BA%90%E7%AB%AF%E6%94%B6%E7%9B%8A%E6%8E%92%E5%BA%8F_20261205/benefit.py)
- [`固定分类器损失下界.py`](audits/JMS_%E6%BA%90%E7%AB%AF%E6%94%B6%E7%9B%8A%E6%8E%92%E5%BA%8F_20261205/%E5%9B%BA%E5%AE%9A%E5%88%86%E7%B1%BB%E5%99%A8%E6%8D%9F%E5%A4%B1%E4%B8%8B%E7%95%8C.py)

### `audits/JMS_邻域类别支持_20261205`

- [`run.py`](audits/JMS_%E9%82%BB%E5%9F%9F%E7%B1%BB%E5%88%AB%E6%94%AF%E6%8C%81_20261205/run.py)
- [`复核低接受率.py`](audits/JMS_%E9%82%BB%E5%9F%9F%E7%B1%BB%E5%88%AB%E6%94%AF%E6%8C%81_20261205/%E5%A4%8D%E6%A0%B8%E4%BD%8E%E6%8E%A5%E5%8F%97%E7%8E%87.py)

### `extensions`

- [`run_exp_A.py`](extensions/run_exp_A.py)
- [`run_exp_B_and_C.py`](extensions/run_exp_B_and_C.py)

### Entry points

- [`reproduce_regimes.py`](reproduce_regimes.py)
- [`verify_release.py`](verify_release.py)
