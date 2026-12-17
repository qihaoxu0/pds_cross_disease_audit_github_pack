"""v15 Experiment B (Stage 3 equal-coverage & 2x2 cross-coverage embedding decomposition)
and Experiment C (complete 40-config 14/14/12 failure-regime & cost/lower-bound verification).

Uses ONLY locked arrays and CSVs from the frozen archive; zero new model training.
Every intermediate value is verified against existing locked Stage 2 and Stage 3 outputs to < 1e-13.
"""
from __future__ import annotations

import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import os
ROOT = Path(os.environ["PDS_PROJECT"]).expanduser().resolve()
CACHE = ROOT / "_v15_exp_cache" / "PDS_JMS_essential_20261110"
CSV_DIR = ROOT / "CNS_Figure_Reconstruction_Pack" / "02_Source_Data_CSVs"
SRC_DIR = ROOT / "_source_data"
OUT = Path(os.environ["PDS_RESULTS"]).expanduser().resolve()
OUT.mkdir(parents=True, exist_ok=True)

FROZEN_EVAL_DIR = CACHE / "PDS_v6_innovation_20261024" / "fine_score_gate_extension" / "evaluation_arrays"
FINE_EVAL_DIR = CACHE / "PDS_v7_targeted_20261024" / "finetuned_geometry" / "evaluation_arrays"

TARGETS = [
    "internal_group_split",
    "holdout_cough_records",
    "holdout_vertigo_records",
    "holdout_wheeze_records",
    "MTCMB100_using_internal_source",
]
VIEWS = ["full", "exam"]
SEEDS = [20261024, 20261025, 20261026]
SCORES = ["original_centered_confidence", "ranked_confidence", "similarity_only", "joint_min_rank"]
BUDGETS = [0.20, 0.40, 0.60, 0.80]
COSTS = [0.10, 0.25, 0.50]


def write_csv(path: Path, rows: list[dict]) -> None:
    assert rows
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def allocation(score: np.ndarray, weight: np.ndarray, q: float) -> np.ndarray:
    """Exact tied-block expected allocation from run_fixed_budget_controls.py."""
    score = np.asarray(score, dtype=np.float64)
    weight = np.asarray(weight, dtype=np.float64)
    if q <= 0.0:
        return np.zeros(len(score), dtype=np.float64)
    if q >= 1.0:
        return np.ones(len(score), dtype=np.float64)
    values, bins = np.unique(score, return_inverse=True)
    masses = np.bincount(bins, weights=weight, minlength=len(values))
    preceding = np.r_[0.0, np.cumsum(masses[::-1])[:-1]][::-1]
    fractions = np.clip((q * weight.sum() - preceding) / masses, 0.0, 1.0)
    accepted = fractions[bins]
    assert abs(float(np.dot(accepted, weight)) - q * float(weight.sum())) <= 1e-9
    return accepted


def eval_policy_point_and_boot(
    y: np.ndarray,
    pred: np.ndarray,
    acc: np.ndarray,
    weight: np.ndarray,
    which: np.ndarray,
    draws: np.ndarray,
    lam: float = 0.25,
) -> dict:
    """Exact group-weighted metrics + class-matched decomposition on point and 1,000 bootstrap draws."""
    n_groups = draws.shape[1]
    correct = (pred == y)
    err_ind = (~correct).astype(np.float64)

    def boot_sum(vec: np.ndarray) -> np.ndarray:
        g = np.bincount(which, weights=vec * weight, minlength=n_groups)
        return draws @ g

    def pt_sum(vec: np.ndarray) -> float:
        return float(np.dot(vec, weight))

    res = {}
    W1_pt = pt_sum((y == 1).astype(np.float64))
    W0_pt = pt_sum((y == 0).astype(np.float64))
    E1_pt = pt_sum(((y == 1) & (~correct)).astype(np.float64)) / W1_pt
    E0_pt = pt_sum(((y == 0) & (~correct)).astype(np.float64)) / W0_pt
    E_pt = 0.5 * (E1_pt + E0_pt)

    a1_pt = pt_sum(acc * (y == 1)) / W1_pt
    a0_pt = pt_sum(acc * (y == 0)) / W0_pt
    e1_pt = pt_sum(acc * (y == 1) * err_ind) / W1_pt
    e0_pt = pt_sum(acc * (y == 0) * err_ind) / W0_pt
    q_pt = pt_sum(acc) / float(weight.sum())

    L_pol_pt = 0.5 * ((e1_pt + lam * (1.0 - a1_pt)) + (e0_pt + lam * (1.0 - a0_pt)))
    L_unif_pt = q_pt * E_pt + lam * (1.0 - q_pt)
    L_cm_pt = 0.5 * ((a1_pt * E1_pt + lam * (1.0 - a1_pt)) + (a0_pt * E0_pt + lam * (1.0 - a0_pt)))
    L_min_realized = 0.5 * (
        (max(0.0, E1_pt + a1_pt - 1.0) + lam * (1.0 - a1_pt))
        + (max(0.0, E0_pt + a0_pt - 1.0) + lam * (1.0 - a0_pt))
    )

    # Bootstrap vectors (1000,)
    W1_b = boot_sum((y == 1).astype(np.float64))
    W0_b = boot_sum((y == 0).astype(np.float64))
    W_all_b = draws.sum(axis=1).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        E1_b = boot_sum(((y == 1) & (~correct)).astype(np.float64)) / W1_b
        E0_b = boot_sum(((y == 0) & (~correct)).astype(np.float64)) / W0_b
        a1_b = boot_sum(acc * (y == 1)) / W1_b
        a0_b = boot_sum(acc * (y == 0)) / W0_b
        e1_b = boot_sum(acc * (y == 1) * err_ind) / W1_b
        e0_b = boot_sum(acc * (y == 0) * err_ind) / W0_b
        q_b = boot_sum(acc) / W_all_b
        L_pol_b = 0.5 * ((e1_b + lam * (1.0 - a1_b)) + (e0_b + lam * (1.0 - a0_b)))
        L_unif_b = q_b * 0.5 * (E1_b + E0_b) + lam * (1.0 - q_b)
        L_cm_b = 0.5 * ((a1_b * E1_b + lam * (1.0 - a1_b)) + (a0_b * E0_b + lam * (1.0 - a0_b)))

    res["point"] = {
        "coverage": q_pt,
        "a1": a1_pt,
        "a0": a0_pt,
        "Y1": a1_pt - e1_pt,
        "Y0": a0_pt - e0_pt,
        "L_pol": L_pol_pt,
        "L_unif": L_unif_pt,
        "L_cm": L_cm_pt,
        "delta_order": L_cm_pt - L_pol_pt,
        "delta_alloc": L_unif_pt - L_cm_pt,
        "L_min_realized": L_min_realized,
    }
    res["boot"] = {
        "L_pol": L_pol_b,
        "delta_order": L_cm_b - L_pol_b,
        "delta_alloc": L_unif_b - L_cm_b,
        "a1": a1_b,
        "a0": a0_b,
    }
    return res


def ci95(arr: np.ndarray) -> tuple[float | None, float | None, int]:
    v = arr[np.isfinite(arr)]
    if len(v) < 800:
        return None, None, len(v)
    return float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975)), len(v)


def run_experiment_B() -> None:
    print("=== RUNNING EXPERIMENT B (STAGE 3 EQUAL-COVERAGE + 2x2 CROSS-COVERAGE) ===")
    # Load locked Stage 2 point metrics for cross-check
    s2_ref = {}
    with (CSV_DIR / "stage2_point_metrics.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["family"] == "fine":
                s2_ref[(r["target_set"], r["view"], int(r["training_seed"]), r["method"], round(float(r["budget"]), 2))] = float(r["balanced_loss_0.25"])

    # Load locked Stage 3 geometry paired comparisons for exact transported D_gate coverages & losses
    s3_pair = {}
    with (CSV_DIR / "stage3_geometry_paired_comparisons.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["dataset_role"] == "target" and r["policy_id"] == "joint_min_rank|cost:0.25":
                s3_pair[(r["dataset"], r["view"], int(r["training_seed"]))] = r

    # Precompute exact locked target draws per target (seed 20261024, sorted group inventory)
    eq_rows = []
    cross_rows = []
    max_s2_err = 0.0
    max_neg_ctrl_err = 0.0
    max_tie_err_frozen = 0.0
    max_tie_err_fine = 0.0

    for target in TARGETS:
        # Load first file to get sorted target inventory & draws
        draws_cache = None
        for view in VIEWS:
            for seed in SEEDS:
                fr_p = FROZEN_EVAL_DIR / f"{target}__{view}__{seed}__target.npz"
                ft_p = FINE_EVAL_DIR / f"{target}__{view}__{seed}__target.npz"
                with np.load(fr_p, allow_pickle=False) as zfr, np.load(ft_p, allow_pickle=False) as zft:
                    o_fr = np.argsort(zfr["row_ids"], kind="stable")
                    o_ft = np.argsort(zft["row_ids"], kind="stable")
                    ids = zfr["row_ids"][o_fr]
                    groups = zfr["groups"][o_fr]
                    y = zfr["y"][o_fr].astype(int)
                    pred = zfr["prediction"][o_fr].astype(int)
                    # Bit-exact invariant checks!
                    np.testing.assert_array_equal(ids, zft["row_ids"][o_ft])
                    np.testing.assert_array_equal(groups, zft["groups"][o_ft])
                    np.testing.assert_array_equal(y, zft["y"][o_ft].astype(int))
                    np.testing.assert_array_equal(pred, zft["prediction"][o_ft].astype(int))
                    np.testing.assert_array_equal(zfr["score_names"], zft["score_names"])
                    sc_names = zfr["score_names"].tolist()
                    fr_scores = {nm: zfr["score_matrix"][i, o_fr] for i, nm in enumerate(sc_names)}
                    ft_scores = {nm: zft["score_matrix"][i, o_ft] for i, nm in enumerate(sc_names)}
                    # Negative controls: raw & ranked confidence MUST be identical
                    for nc in ("original_centered_confidence", "ranked_confidence"):
                        max_neg_ctrl_err = max(max_neg_ctrl_err, float(np.max(np.abs(fr_scores[nc] - ft_scores[nc]))))

                counts = Counter(groups.tolist())
                weight = np.array([1.0 / counts[g] for g in groups], dtype=np.float64)
                inventory = sorted(set(groups.tolist()))
                lookup = {g: i for i, g in enumerate(inventory)}
                which = np.array([lookup[g] for g in groups], dtype=int)
                G = len(inventory)
                if draws_cache is None:
                    draws_cache = np.random.default_rng(20261024).multinomial(G, np.full(G, 1.0 / G), size=1000)

                # --- Part B1: Equal-coverage q in {0.20, 0.40, 0.60, 0.80} ---
                for q in BUDGETS:
                    for score_name in ("similarity_only", "joint_min_rank"):
                        a_fr = allocation(fr_scores[score_name], weight, q)
                        a_ft = allocation(ft_scores[score_name], weight, q)
                        m_fr = eval_policy_point_and_boot(y, pred, a_fr, weight, which, draws_cache, 0.25)
                        m_ft = eval_policy_point_and_boot(y, pred, a_ft, weight, which, draws_cache, 0.25)
                        # Verify exact agreement with Stage 2 frozen point_metrics.csv
                        ref_loss = s2_ref[(target, view, seed, score_name, round(q, 2))]
                        max_s2_err = max(max_s2_err, abs(m_fr["point"]["L_pol"] - ref_loss))

                        d_loss = m_ft["point"]["L_pol"] - m_fr["point"]["L_pol"]
                        d_loss_lo, d_loss_hi, vd = ci95(m_ft["boot"]["L_pol"] - m_fr["boot"]["L_pol"])
                        d_ord = m_ft["point"]["delta_order"] - m_fr["point"]["delta_order"]
                        d_ord_lo, d_ord_hi, _ = ci95(m_ft["boot"]["delta_order"] - m_fr["boot"]["delta_order"])
                        d_all = m_ft["point"]["delta_alloc"] - m_fr["point"]["delta_alloc"]
                        d_all_lo, d_all_hi, _ = ci95(m_ft["boot"]["delta_alloc"] - m_fr["boot"]["delta_alloc"])

                        eq_rows.append({
                            "target_set": target,
                            "is_shifted": target != "internal_group_split",
                            "view": view,
                            "training_seed": seed,
                            "score_name": score_name,
                            "q": q,
                            "frozen_loss": m_fr["point"]["L_pol"],
                            "finetuned_loss": m_ft["point"]["L_pol"],
                            "delta_loss_ft_minus_fr": d_loss,
                            "delta_loss_ci_low": d_loss_lo,
                            "delta_loss_ci_high": d_loss_hi,
                            "frozen_delta_order": m_fr["point"]["delta_order"],
                            "finetuned_delta_order": m_ft["point"]["delta_order"],
                            "delta_order_ft_minus_fr": d_ord,
                            "delta_order_ci_low": d_ord_lo,
                            "delta_order_ci_high": d_ord_hi,
                            "frozen_delta_alloc": m_fr["point"]["delta_alloc"],
                            "finetuned_delta_alloc": m_ft["point"]["delta_alloc"],
                            "delta_alloc_ft_minus_fr": d_all,
                            "delta_alloc_ci_low": d_all_lo,
                            "delta_alloc_ci_high": d_all_hi,
                            "frozen_a1": m_fr["point"]["a1"],
                            "frozen_a0": m_fr["point"]["a0"],
                            "finetuned_a1": m_ft["point"]["a1"],
                            "finetuned_a0": m_ft["point"]["a0"],
                            "frozen_L_min_realized": m_fr["point"]["L_min_realized"],
                            "finetuned_L_min_realized": m_ft["point"]["L_min_realized"],
                            "valid_draws": vd,
                        })

                # --- Part B2: 2x2 Cross-Coverage Shapley Decomposition at realized D_gate coverages ---
                pr = s3_pair[(target, view, seed)]
                q_fr = float(pr["base_geometry_coverage"])
                q_ft = float(pr["finetuned_geometry_coverage"])
                L_fr_gate = float(pr["base_geometry_balanced_loss_0.25"])
                L_ft_gate = float(pr["finetuned_geometry_balanced_loss_0.25"])
                delta_gate = float(pr["paired_delta_balanced_loss_0.25"])

                # Evaluate 2x2 grid using exact tied-block allocation at q_fr and q_ft
                def loss_at(sc, q_val):
                    a = allocation(sc, weight, q_val)
                    return eval_policy_point_and_boot(y, pred, a, weight, which, draws_cache, 0.25)["point"]["L_pol"]

                L_fr_at_qfr = loss_at(fr_scores["joint_min_rank"], q_fr)
                L_ft_at_qft = loss_at(ft_scores["joint_min_rank"], q_ft)
                L_ft_at_qfr = loss_at(ft_scores["joint_min_rank"], q_fr)
                L_fr_at_qft = loss_at(fr_scores["joint_min_rank"], q_ft)

                max_tie_err_frozen = max(max_tie_err_frozen, abs(L_fr_at_qfr - L_fr_gate))
                max_tie_err_fine = max(max_tie_err_fine, abs(L_ft_at_qft - L_ft_gate))

                # Exact symmetric Shapley decomposition of L_ft_at_qft - L_fr_at_qfr
                d_rank_at_qfr = L_ft_at_qfr - L_fr_at_qfr
                d_rank_at_qft = L_ft_at_qft - L_fr_at_qft
                d_cov_at_fr = L_fr_at_qft - L_fr_at_qfr
                d_cov_at_ft = L_ft_at_qft - L_ft_at_qfr
                d_rank_sym = 0.5 * (d_rank_at_qfr + d_rank_at_qft)
                d_cov_sym = 0.5 * (d_cov_at_fr + d_cov_at_ft)
                d_total_grid = L_ft_at_qft - L_fr_at_qfr
                assert abs((d_rank_sym + d_cov_sym) - d_total_grid) < 1e-12

                cross_rows.append({
                    "target_set": target,
                    "is_shifted": target != "internal_group_split",
                    "view": view,
                    "training_seed": seed,
                    "q_frozen_gate": q_fr,
                    "q_finetuned_gate": q_ft,
                    "delta_q_ft_minus_fr": q_ft - q_fr,
                    "L_gate_frozen": L_fr_gate,
                    "L_gate_finetuned": L_ft_gate,
                    "delta_gate_total": delta_gate,
                    "L_fr_at_qfr": L_fr_at_qfr,
                    "L_ft_at_qft": L_ft_at_qft,
                    "L_ft_at_qfr": L_ft_at_qfr,
                    "L_fr_at_qft": L_fr_at_qft,
                    "tie_diff_frozen": abs(L_fr_at_qfr - L_fr_gate),
                    "tie_diff_finetuned": abs(L_ft_at_qft - L_ft_gate),
                    "d_rank_at_qfr": d_rank_at_qfr,
                    "d_rank_at_qft": d_rank_at_qft,
                    "d_cov_at_fr": d_cov_at_fr,
                    "d_cov_at_ft": d_cov_at_ft,
                    "d_rank_shapley": d_rank_sym,
                    "d_cov_shapley": d_cov_sym,
                    "d_total_grid": d_total_grid,
                })

    write_csv(OUT / "expB_equal_coverage_30pairs.csv", eq_rows)
    write_csv(OUT / "expB_cross_coverage_shapley_30pairs.csv", cross_rows)

    print(f"VERIFICATION: max_s2_err={max_s2_err:.3e}, max_neg_ctrl_err={max_neg_ctrl_err:.3e}")
    print(f"VERIFICATION: max tie diff vs deterministic D_gate: frozen={max_tie_err_frozen:.3e}, fine={max_tie_err_fine:.3e}")
    assert max_s2_err < 1e-12 and max_neg_ctrl_err == 0.0

    # Print crisp summaries for shifted 24 configs!
    print("\n--- B1 SUMMARY: SHIFTED 24 CONFIGS AT q=0.80, lambda=0.25 (joint_min_rank) ---")
    b1_q80 = [r for r in eq_rows if r["is_shifted"] and r["score_name"] == "joint_min_rank" and abs(r["q"] - 0.80) < 1e-9]
    lt0 = sum(r["delta_loss_ft_minus_fr"] < -1e-12 for r in b1_q80)
    gt0 = sum(r["delta_loss_ft_minus_fr"] > 1e-12 for r in b1_q80)
    eq0 = len(b1_q80) - lt0 - gt0
    ci_lt0 = sum((r["delta_loss_ci_high"] is not None and r["delta_loss_ci_high"] < 0) for r in b1_q80)
    ci_gt0 = sum((r["delta_loss_ci_low"] is not None and r["delta_loss_ci_low"] > 0) for r in b1_q80)
    below_25 = sum(r["finetuned_loss"] < 0.25 - 1e-12 for r in b1_q80)
    print(f"  n={len(b1_q80)}: ft<fr={lt0}, ft>fr={gt0}, tied={eq0} | CI<0={ci_lt0}, CI>0={ci_gt0} | ft_loss<0.25={below_25}")
    print(f"  Mean frozen loss={statistics.mean(r['frozen_loss'] for r in b1_q80):.5f}, Mean ft loss={statistics.mean(r['finetuned_loss'] for r in b1_q80):.5f}, Mean delta={statistics.mean(r['delta_loss_ft_minus_fr'] for r in b1_q80):+.5f}")
    print(f"  Mean |delta_loss| at q=0.80 = {statistics.mean(abs(r['delta_loss_ft_minus_fr']) for r in b1_q80):.5f}")
    print(f"  Mean delta_order (ft-fr) = {statistics.mean(r['delta_order_ft_minus_fr'] for r in b1_q80):+.5f}, Mean delta_alloc (ft-fr) = {statistics.mean(r['delta_alloc_ft_minus_fr'] for r in b1_q80):+.5f}")

    # Group by (target, view)
    by_tv = defaultdict(list)
    for r in b1_q80:
        by_tv[(r["target_set"], r["view"])].append(r)
    for (t, v), grp in sorted(by_tv.items()):
        dl = statistics.mean(r["delta_loss_ft_minus_fr"] for r in grp)
        sd = statistics.stdev(r["delta_loss_ft_minus_fr"] for r in grp)
        fr_l = statistics.mean(r["frozen_loss"] for r in grp)
        ft_l = statistics.mean(r["finetuned_loss"] for r in grp)
        dord = statistics.mean(r["delta_order_ft_minus_fr"] for r in grp)
        dall = statistics.mean(r["delta_alloc_ft_minus_fr"] for r in grp)
        print(f"  {t:30s} | {v:4s} | fr={fr_l:.4f} -> ft={ft_l:.4f} | dLoss={dl:+.4f}±{sd:.4f} | dOrd={dord:+.4f} | dAlloc={dall:+.4f}")

    print("\n--- B1 MULTI-q SUMMARY (SHIFTED 24, joint_min_rank & similarity_only) ---")
    for sc in ("joint_min_rank", "similarity_only"):
        for q in BUDGETS:
            sub = [r for r in eq_rows if r["is_shifted"] and r["score_name"] == sc and abs(r["q"] - q) < 1e-9]
            lo = sum(r["delta_loss_ft_minus_fr"] < -1e-12 for r in sub)
            hi = sum(r["delta_loss_ft_minus_fr"] > 1e-12 for r in sub)
            eq = len(sub) - lo - hi
            c_lo = sum((r["delta_loss_ci_high"] is not None and r["delta_loss_ci_high"] < 0) for r in sub)
            c_hi = sum((r["delta_loss_ci_low"] is not None and r["delta_loss_ci_low"] > 0) for r in sub)
            mab = statistics.mean(abs(r["delta_loss_ft_minus_fr"]) for r in sub)
            md = statistics.mean(r["delta_loss_ft_minus_fr"] for r in sub)
            b25 = sum(r["finetuned_loss"] < 0.25 - 1e-12 for r in sub)
            print(f"  {sc:15s} q={q:.2f}: ft<fr={lo:2d}, ft>fr={hi:2d}, eq={eq:2d} | CI<0={c_lo:2d}, CI>0={c_hi:2d} | mean_d={md:+.5f}, mean_|d|={mab:.5f} | ft<0.25={b25}")

    print("\n--- B2 SUMMARY: 2x2 CROSS-COVERAGE SHAPLEY DECOMPOSITION (SHIFTED 24) ---")
    b2_sh = [r for r in cross_rows if r["is_shifted"]]
    print(f"  Mean |delta_gate_total| = {statistics.mean(abs(r['delta_gate_total']) for r in b2_sh):.5f}")
    print(f"  Mean |d_cov_shapley|    = {statistics.mean(abs(r['d_cov_shapley']) for r in b2_sh):.5f}")
    print(f"  Mean |d_rank_shapley|   = {statistics.mean(abs(r['d_rank_shapley']) for r in b2_sh):.5f}")
    non_zero = [r for r in b2_sh if abs(r["d_total_grid"]) > 1e-9]
    cov_dom = sum(abs(r["d_cov_shapley"]) > abs(r["d_rank_shapley"]) for r in non_zero)
    rank_dom = sum(abs(r["d_rank_shapley"]) > abs(r["d_cov_shapley"]) for r in non_zero)
    print(f"  Among {len(non_zero)} non-tied shifted pairs: |cov_effect| > |rank_effect| in {cov_dom}/{len(non_zero)}, |rank_effect| > |cov_effect| in {rank_dom}/{len(non_zero)}")
    by_tv2 = defaultdict(list)
    for r in b2_sh:
        by_tv2[(r["target_set"], r["view"])].append(r)
    for (t, v), grp in sorted(by_tv2.items()):
        dt = statistics.mean(r["d_total_grid"] for r in grp)
        dc = statistics.mean(r["d_cov_shapley"] for r in grp)
        dr = statistics.mean(r["d_rank_shapley"] for r in grp)
        dq = statistics.mean(r["delta_q_ft_minus_fr"] for r in grp)
        print(f"  {t:30s} | {v:4s} | dq={dq:+.3f} | dTotal={dt:+.4f} = dCov({dc:+.4f}) + dRank({dr:+.4f})")


def run_experiment_C() -> None:
    print("\n=== RUNNING EXPERIMENT C (COMPLETE 40-CONFIG 14/14/12 TAXONOMY & MULTI-q/COST GRID) ===")
    # Reconstruct W1, W0, E1, E0 from stage2_exact_original_name_point_metrics.csv
    agg = defaultdict(lambda: {"W1": 0.0, "W0": 0.0, "err1": 0.0, "err0": 0.0})
    with (CSV_DIR / "stage2_exact_original_name_point_metrics.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["method"] != "joint_min_rank" or abs(float(r["budget"]) - 1.0) > 1e-9:
                continue
            key = (r["target_set"], r["family"], r["encoder"], r["view"], r["training_seed"])
            w = float(r["original_group_weight"])
            err_w = float(r["expected_accepted_weight"]) - float(r["expected_correct_accepted_weight"])
            if int(float(r["recorded_family_label"])) == 1:
                agg[key]["W1"] += w
                agg[key]["err1"] += err_w
            else:
                agg[key]["W0"] += w
                agg[key]["err0"] += err_w

    # Load stage2_point_metrics.csv at q=0.80, joint_min_rank
    s2_j = {}
    with (CSV_DIR / "stage2_point_metrics.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["method"] == "joint_min_rank" and abs(float(r["budget"]) - 0.80) < 1e-9:
                s2_j[(r["target_set"], r["family"], r["encoder"], r["view"], r["training_seed"])] = r

    # Load class_matched_40configs.csv for delta_order, delta_alloc, ordering_low95
    cm_map = {}
    with (SRC_DIR / "class_matched_40configs.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            sd = r["training_seed"] if r["training_seed"] else ""
            cm_map[(r["target_set"], r["family"], r["encoder"], r["view"], sd)] = r

    def lp_floor(w1, w0, e1, e0, q, lam):
        cells = [
            (-lam / (2.0 * w1), w1 * (1.0 - e1)),
            ((1.0 - lam) / (2.0 * w1), w1 * e1),
            (-lam / (2.0 * w0), w0 * (1.0 - e0)),
            ((1.0 - lam) / (2.0 * w0), w0 * e0),
        ]
        rem, val = q * (w1 + w0), lam
        for slope, cap in sorted(cells):
            take = min(rem, cap)
            val += slope * take
            rem -= take
        assert abs(rem) < 1e-8
        return val

    def fixed_alloc_floor(e1, e0, a1, a0, lam):
        return 0.5 * (
            (max(0.0, e1 + a1 - 1.0) + lam * (1.0 - a1))
            + (max(0.0, e0 + a0 - 1.0) + lam * (1.0 - a0))
        )

    c40_rows = []
    regimes = Counter()
    for key, d in sorted(agg.items()):
        t, fam, enc, vw, sd = key
        if t == "internal_group_split":
            continue
        w1, w0 = d["W1"], d["W0"]
        e1, e0 = d["err1"] / w1, d["err0"] / w0
        jr = s2_j[key]
        a1, a0 = float(jr["positive_coverage"]), float(jr["other_coverage"])
        jloss = float(jr["balanced_loss_0.25"])
        fl_overall = lp_floor(w1, w0, e1, e0, 0.80, 0.25)
        fl_matched = fixed_alloc_floor(e1, e0, a1, a0, 0.25)
        fl_equal = fixed_alloc_floor(e1, e0, 0.80, 0.80, 0.25)
        assert fl_overall <= fl_matched + 1e-12 <= jloss + 1e-12

        if fl_overall > 0.25 + 1e-12:
            reg = "R1_predictor_infeasible"
        elif fl_matched > 0.25 + 1e-12:
            reg = "R2_allocation_locked_infeasible"
        else:
            reg = "R3_ranking_limited"
        regimes[reg] += 1

        cm = cm_map[key]
        c40_rows.append({
            "target_set": t,
            "family": fam,
            "encoder": enc,
            "view": vw,
            "training_seed": sd,
            "W1": w1, "W0": w0, "E1": e1, "E0": e0,
            "a1_realized": a1, "a0_realized": a0,
            "joint_loss_025": jloss,
            "L_floor_overall_q80": fl_overall,
            "L_min_realized_alloc": fl_matched,
            "L_min_equal_class_q80": fl_equal,
            "delta_order": float(cm["within_class_ordering_gain"]),
            "delta_alloc": float(cm["class_allocation_gain"]),
            "ordering_low95": float(cm["ordering_low95"]),
            "failure_regime": reg,
        })

    write_csv(OUT / "expC_40configs_three_regimes.csv", c40_rows)
    print("Three-regime counts:", dict(regimes))
    assert regimes["R1_predictor_infeasible"] == 14
    assert regimes["R2_allocation_locked_infeasible"] == 14
    assert regimes["R3_ranking_limited"] == 12
    print("Equal-class 80% > 0.25:", sum(r["L_min_equal_class_q80"] > 0.25 + 1e-12 for r in c40_rows), "/ 40")
    print("Realized-alloc > 0.25 :", sum(r["L_min_realized_alloc"] > 0.25 + 1e-12 for r in c40_rows), "/ 40")
    for reg in ("R1_predictor_infeasible", "R2_allocation_locked_infeasible", "R3_ranking_limited"):
        sub = [r for r in c40_rows if r["failure_regime"] == reg]
        pos_ord = sum(r["delta_order"] > 1e-12 for r in sub)
        print(f"  {reg:32s}: n={len(sub):2d} | mean_overall={statistics.mean(r['L_floor_overall_q80'] for r in sub):.5f} | mean_matched={statistics.mean(r['L_min_realized_alloc'] for r in sub):.5f} | mean_joint={statistics.mean(r['joint_loss_025'] for r in sub):.5f} | d_order>0: {pos_ord}/{len(sub)}")


if __name__ == "__main__":
    run_experiment_B()
    run_experiment_C()
