# Auditing Cross-Disease Transfer and Selective Abstention in Clinical Text Classifiers for Phlegm-Dampness Syndrome

Repository: https://github.com/qihaoxu0/pds_cross_disease_audit_github_pack

Companion repository for the study

> **Auditing Cross-Disease Transfer and Selective Abstention in Clinical Text Classifiers for Phlegm-Dampness Syndrome**<br>
> Weiwei Fang¹² (ORCID: 0000-0003-4176-7075), Qihao Xu¹² (ORCID: 0000-0002-2786-1113)<br>
> ¹ College of Information Engineering, Hubei University of Chinese Medicine, Wuhan 430000, China<br>
> ² Hubei Shizhen Laboratory, Wuhan 430000, China<br>
> Corresponding author — xuqihao@hbucm.edu.cn

---

## Overview

The three stages examine how classification and selective deferral change across disease domains.

1. **Stage 1 — Subtype Coverage (`BNG070` vertigo disorder):** Matched within-disease subtype replacement, three-dimension lexical pairing audit, and post hoc equal-coverage selective deferral (`q = 0.80`, `lambda = 0.25`).
2. **Stage 2 — Feasibility Analysis (40 shifted evaluations):** Equal-coverage tied-block allocation, exact class-matched loss decomposition (`Delta_alloc + Delta_order`), and fixed-classifier linear-programming lower bounds (`L_floor`, `L_min(a1, a0)`, `L_min(0.80, 0.80)`) partitioning failures into predictor-infeasible (R1), allocation-locked (R2), and ranking-limited (R3) regimes.
3. **Stage 3 — Representation Sensitivity:** Fixed-prediction frozen vs. task-fine-tuned embedding comparison under `D_gate` threshold transport, equal-coverage controls (`q in {0.20, 0.40, 0.60, 0.80}`), and symmetric 2x2 cross-coverage Shapley decomposition (`Delta_cov + Delta_rank`).

---

## Public Source Datasets (Not Redistributed Here)

Raw clinical text records are **not** redistributed in this repository. Download the original public benchmarks directly from their official sources under their respective licenses:

| Benchmark | Official Source | License | Role in Study |
| :--- | :--- | :--- | :--- |
| **TCM-SD** | https://github.com/Borororo/ZY-BERT | CC BY-NC-SA 4.0 | Primary cohort (`5,184` records; `2,180` PDS; `G = 4,359` dependence groups across cough, vertigo disorder, wheeze) |
| **MTCMB** | https://zenodo.org/records/20465629 | CC BY 4.0 | Exploratory cross-corpus stress test (`n = 100`; `17` PDS) |

> **Pre-freeze screening note:** Public source records combined with the cohort index in `data/` reconstruct the final `5,184`-record TCM-SD cohort (`4,359` dependence groups). Because complete pre-freeze initial screening logs were not preserved, individual exclusion reasons for the net `163` records removed from the `5,347` raw domain records cannot be reconstructed.

---

## Pinned Pretrained Encoders

- **mmBERT-small:** revision `abc32620dd4f6ab06f5fbe905dc25f310618e09f`
- **MacBERT-base:** revision `a986e004d2a7f2a1c2f5a3edef4e20604a974ed1`
- **Fixed training / allocation seeds:** `20261024`, `20261025`, `20261026`
- **Development partition hash:** `int(SHA256("20261024|gate-split|" + group_id)[:16], 16) % 2` (`0` = `D_select`, `1` = `D_gate`)

---

## Verify the release

Use Python 3.10 or later. The first command needs only the standard library. The second uses NumPy and runs the original Experiment C calculation using the coded public stratum summaries.

```bash
python scripts/verify_release.py
python scripts/reproduce_regimes.py
```

Expected results include 48 Stage 1 AUROC and balanced error rate checks, 11 low-budget exceptions and three groups of **14, 14 and 12** shifted evaluations. The checks also cover 30 paired embedding comparisons. The primary comparison uses 80% group-weighted coverage, relative review cost 0.25 and equal class weighting in the loss.

| Directory | Contents |
|---|---|
| [data](data/README.md) | Six index, grouping and allocation tables. Public row keys remain linkable to the licensed sources. |
| [outputs](outputs/README.md) | Stored numeric results, coded stratum summaries, uncertainty estimates, coverage grids and exception audit. |
| [scripts](scripts/README.md) | Offline release checks, original analysis code, required inputs and reproducibility limitations. |
| [checksums](checksums/README.md) | SHA-256 inventory of the released data and output files. |

### Scope of reproduction

The release supports independent numerical checks from the published projections. Full training, feature extraction and rerunning every bootstrap analysis also require the upstream records, local weights, feature matrices, original analysis locks and saved intermediates. These materials are excluded from the repository. See [script prerequisites](scripts/README.md) before using the historical programs. The lower bounds use known outcomes for retrospective evaluation. They are not deployable referral policies.

### Environment

For additional analyses, create an isolated Python environment and install the dependencies with `python -m pip install -r requirements.txt`. Keep all clinical inputs, generated intermediate files and model weights outside the public checkout.

## License

The [MIT License](LICENSE) covers the authors' original code. Reuse of source-derived data remains subject to applicable upstream terms, including the licenses linked above. This software license does not replace those terms.

## Citation

See [CITATION.cff](CITATION.cff) for the authors and repository citation.
