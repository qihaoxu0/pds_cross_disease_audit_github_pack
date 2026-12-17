# Derived cohort indices and splits

Each file contains only the fields needed to reconstruct the study inventory or verify its grouping. Source record keys refer to the released benchmarks. They do not identify verified patients. The data are cross-linkable to those benchmarks. Respect their access and reuse terms.

| File | Rows | Contents |
|---|---:|---|
| [tcm_sd_index.csv](tcm_sd_index.csv) | 5,184 | Locked cohort order, public split and row index, disease-domain code, group split and binary target. The original source split and the study split can differ. |
| [mtcmb_index.csv](mtcmb_index.csv) | 100 | Admitted MTCMB-MSDD benchmark keys and binary targets. This exploratory sample contains 17 positives. |
| [dependence_groups.csv](dependence_groups.csv) | 5,284 | Join on `row_id` for 4,359 TCM-SD groups and 100 MTCMB groups. A group can contain multiple rows. |
| [partition_manifest.csv](partition_manifest.csv) | 19,399 | One row for each included condition and record, with group, binary target and role. Roles comprise source training, source selection, source gate calibration and target evaluation. |
| [gate_split.csv](gate_split.csv) | 1,212 | One row per condition and source development group, with the complete SHA-256 digest and assigned role. Groups can appear in several conditions. |
| [bng070_inventory.csv](bng070_inventory.csv) | 5,478 | Record-level membership in both arms of six Stage 1 comparisons. Group by held subtype, allocation seed, exposure arm and split. Targets are repeated across the paired arms by design. |

## Interpretation

- `target=1` identifies documented phlegm-dampness syndrome. The comparison class contains other recorded labels. The TCM-SD cohort has 2,180 positive records. The index preserves the original split and numeric suffix of each released row key. The original screening manifest is incomplete, so the final inclusion list cannot recover each exclusion reason.
- For each condition, the first 16 hex digits of `SHA256("20261024|gate-split|" + dependence_group)`, interpreted as an integer modulo two, assign 0 to `D_select` and 1 to `D_gate`. The manifest includes 578 selection and 634 gate assignments. This rule applies to the development partitions in `partition_manifest.csv`.
- The separate BNG070 design uses matched source allocations. Each arm has 160 training, 40 selection and 40 reserved source groups, plus a target set of 40 positive and 160 control groups. `zhongzu` denotes middle-jiao obstruction and `mengqiao` denotes clouding of the orifices. `seen` and `unseen` specify the presence of that subtype in the source arm.
- Clinical narratives, internal user identifiers, per-record diagnosis strings, raw record digests and free-text fields were excluded. Distinguish the designated public row keys from any patient identifier. Do not use these files for reidentification.

From the repository root, run `python scripts/verify_release.py` to check row counts, group membership, split hashes and the consistency of the target score table.
