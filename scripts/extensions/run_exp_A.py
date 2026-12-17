"""v15 Experiment A (A1 verification + A2 Stage 1 per-record equal-coverage selective deferral).

Traces the exact locked Stage 1 matched within-disease subtype replacement (48 models, 24 paired
seen-vs-unseen contrasts in vertigo disorder BNG070) forward into equal-coverage selective
classification (q = 0.80, lambda = 0.25), class-matched additive decomposition, fixed-classifier
lower bounds (overall, realized-allocation, equal-class), and exact 1,000-draw paired bootstrap CIs.

Zero new model training; reuses locked target_scores.csv, source_D_select.npz, frozen embeddings,
and locked Stage 1 bootstrap draw matrices.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import os
ROOT = Path(os.environ["PDS_PROJECT"]).expanduser().resolve()
CACHE = ROOT / "_v15_exp_cache"
ESS = CACHE / "PDS_JMS_essential_20261110"
BAK = CACHE / "PDS_JMS_research_backup_20261110" / "project"
S1 = ESS / "PDS_v7_targeted_20261024" / "within_disease_name_holdout"
OUT = Path(os.environ["PDS_RESULTS"]).expanduser().resolve()
OUT.mkdir(parents=True, exist_ok=True)

# Import bit-exact helpers from locked applicability_common.py
spec = importlib.util.spec_from_file_location(
    "app_common",
    ESS / "PDS_v6_innovation_20261024" / "input_applicability_gating" / "applicability_common.py",
)
ac = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ac)

COHORT_SHA = "4109962f0869de404526b6d50671d520754900ac5fc2ade93119b4d5eee6b03d"
ENCODERS = ["mmbert", "macbert"]
VIEWS = ["full_right", "exam"]
SEEDS = [20261024, 20261025, 20261026]
SCORES = ["original_centered_confidence", "ranked_confidence", "similarity_only", "joint_min_rank"]
SHORT = {"痰湿中阻证": "zhongzu", "痰湿蒙窍证": "mengqiao"}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    assert rows
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def allocation(score: np.ndarray, weight: np.ndarray, q: float) -> np.ndarray:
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


def lp_floor(w1: float, w0: float, e1: float, e0: float, q: float, lam: float) -> float:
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


def fixed_alloc_floor(e1: float, e0: float, a1: float, a0: float, lam: float) -> float:
    return 0.5 * (
        (max(0.0, e1 + a1 - 1.0) + lam * (1.0 - a1))
        + (max(0.0, e0 + a0 - 1.0) + lam * (1.0 - a0))
    )


def eval_point_and_boot(y, pred, acc, weight, which, draws, lam=0.25):
    n_groups = draws.shape[1]
    correct = (pred == y)
    err_ind = (~correct).astype(np.float64)

    def pt_sum(v):
        return float(np.dot(v, weight))

    def boot_sum(v):
        g = np.bincount(which, weights=v * weight, minlength=n_groups)
        return draws @ g

    W1 = pt_sum((y == 1).astype(np.float64))
    W0 = pt_sum((y == 0).astype(np.float64))
    E1 = pt_sum(((y == 1) & (~correct)).astype(np.float64)) / W1
    E0 = pt_sum(((y == 0) & (~correct)).astype(np.float64)) / W0
    E = 0.5 * (E1 + E0)
    a1 = pt_sum(acc * (y == 1)) / W1
    a0 = pt_sum(acc * (y == 0)) / W0
    e1 = pt_sum(acc * (y == 1) * err_ind) / W1
    e0 = pt_sum(acc * (y == 0) * err_ind) / W0
    q = pt_sum(acc) / float(weight.sum())

    L_pol = 0.5 * ((e1 + lam * (1.0 - a1)) + (e0 + lam * (1.0 - a0)))
    L_unif = q * E + lam * (1.0 - q)
    L_cm = 0.5 * ((a1 * E1 + lam * (1.0 - a1)) + (a0 * E0 + lam * (1.0 - a0)))
    L_fl_ov = lp_floor(W1, W0, E1, E0, q, lam)
    L_fl_ma = fixed_alloc_floor(E1, E0, a1, a0, lam)
    L_fl_eq = fixed_alloc_floor(E1, E0, q, q, lam)

    # Bootstrap vectors (1000,)
    W1_b = boot_sum((y == 1).astype(np.float64))
    W0_b = boot_sum((y == 0).astype(np.float64))
    Wall_b = draws.sum(axis=1).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        E1_b = boot_sum(((y == 1) & (~correct)).astype(np.float64)) / W1_b
        E0_b = boot_sum(((y == 0) & (~correct)).astype(np.float64)) / W0_b
        a1_b = boot_sum(acc * (y == 1)) / W1_b
        a0_b = boot_sum(acc * (y == 0)) / W0_b
        e1_b = boot_sum(acc * (y == 1) * err_ind) / W1_b
        e0_b = boot_sum(acc * (y == 0) * err_ind) / W0_b
        q_b = boot_sum(acc) / Wall_b
        L_pol_b = 0.5 * ((e1_b + lam * (1.0 - a1_b)) + (e0_b + lam * (1.0 - a0_b)))
        L_unif_b = q_b * 0.5 * (E1_b + E0_b) + lam * (1.0 - q_b)
        L_cm_b = 0.5 * ((a1_b * E1_b + lam * (1.0 - a1_b)) + (a0_b * E0_b + lam * (1.0 - a0_b)))

    return (
        {
            "W1": W1, "W0": W0, "E1": E1, "E0": E0, "BER": E,
            "q": q, "a1": a1, "a0": a0, "Y1": a1 - e1, "Y0": a0 - e0,
            "L_pol": L_pol, "L_unif": L_unif, "L_cm": L_cm,
            "delta_order": L_cm - L_pol, "delta_alloc": L_unif - L_cm,
            "L_floor_overall": L_fl_ov, "L_min_realized": L_fl_ma, "L_min_equal": L_fl_eq,
        },
        {
            "L_pol": L_pol_b, "L_unif": L_unif_b,
            "delta_order": L_cm_b - L_pol_b, "delta_alloc": L_unif_b - L_cm_b,
        },
    )


def ci95(arr: np.ndarray) -> tuple[float | None, float | None]:
    v = arr[np.isfinite(arr)]
    if len(v) < 800:
        return None, None
    return float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))


def main() -> None:
    cohort_p = ESS / "PDS_text_research_20261021" / "cohort.jsonl"
    assert sha256_file(cohort_p) == COHORT_SHA
    cohort = [json.loads(line) for line in cohort_p.read_text(encoding="utf-8").splitlines() if line.strip()]
    row_index = {r["row_id"]: i for i, r in enumerate(cohort)}
    row_group = {r["row_id"]: r["dependence_group"] for r in cohort}

    # Load frozen embeddings
    feat_root = BAK / "PDS_Q1_strengthening_20261023" / "encoder_controls"
    features = {
        (enc, vw): np.load(feat_root / enc / f"features_{vw}.npy", mmap_mode="r")
        for enc in ENCODERS for vw in VIEWS
    }
    for k, arr in features.items():
        assert arr.shape[0] == len(cohort), f"Row count mismatch for {k}: {arr.shape}"

    # Load locked Stage 1 partitions, target_metrics, and target_scores
    parts = json.loads((S1 / "PARTITIONS.json").read_text(encoding="utf-8"))["cases"]
    part_map = {(c["held_name"], int(c["seed"])): c for c in parts}

    ref_metrics = {}
    with (S1 / "results" / "target_metrics.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            ref_metrics[r["case_id"]] = r

    t_scores = defaultdict(list)
    with (S1 / "results" / "target_scores.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            t_scores[r["case_id"]].append(r)

    # Load exact locked Stage 1 group bootstrap draws
    draws_by_name = {}
    for nm, sh in SHORT.items():
        with np.load(S1 / "results" / f"{sh}__group_draws.npz", allow_pickle=False) as z:
            draws_by_name[nm] = (z["groups"].tolist(), z["counts"].copy())

    model_rows = []
    boot_store = {}
    max_ber_err = 0.0

    for held_name in ["痰湿中阻证", "痰湿蒙窍证"]:
        sh = SHORT[held_name]
        draw_groups, draw_counts = draws_by_name[held_name]
        g_lookup = {g: i for i, g in enumerate(draw_groups)}

        for seed in SEEDS:
            part = part_map[(held_name, seed)]
            for enc in ENCODERS:
                for vw in VIEWS:
                    feat = features[(enc, vw)]
                    for arm in ["seen", "unseen"]:
                        cid = f"{sh}__{seed}__{enc}__{vw}__{arm}"
                        roles = part["arms"][arm]
                        tr_ids = roles["train"]["row_ids"]
                        ds_ids = roles["D_select"]["row_ids"]

                        # Load D_select predictions & threshold
                        with np.load(S1 / "models" / cid / "source_D_select.npz", allow_pickle=False) as zds:
                            ds_rids = zds["row_ids"].tolist()
                            ds_prob = zds["score"].astype(np.float64)
                            thr = float(zds["threshold"])
                        assert ds_rids == ds_ids

                        # Align target predictions
                        recs = t_scores[cid]
                        t_ids = [r["row_id"] for r in recs]
                        t_groups = [r["dependence_group"] for r in recs]
                        t_y = np.array([int(r["target"]) for r in recs], dtype=int)
                        t_prob = np.array([float(r["score"]) for r in recs], dtype=np.float64)
                        t_pred = np.array([int(r["prediction"]) for r in recs], dtype=int)
                        assert all(abs(float(r["threshold"]) - thr) < 1e-14 for r in recs)

                        # Weights & bootstrap group mapping
                        t_w = ac.weights(t_groups)
                        which = np.array([g_lookup[g] for g in t_groups], dtype=int)

                        # Purged 10-NN cosine distances against D_train (singleton groups disjoint from D_select & target)
                        tr_idx = np.array([row_index[rid] for rid in tr_ids])
                        ds_idx = np.array([row_index[rid] for rid in ds_ids])
                        t_idx = np.array([row_index[rid] for rid in t_ids])
                        tr_groups = [row_group[rid] for rid in tr_ids]
                        ds_groups = [row_group[rid] for rid in ds_ids]
                        assert not (set(tr_groups) & set(ds_groups))
                        assert not (set(tr_groups) & set(t_groups))

                        tr_X = np.asarray(feat[tr_idx], dtype=np.float64)
                        ds_X = np.asarray(feat[ds_idx], dtype=np.float64)
                        t_X = np.asarray(feat[t_idx], dtype=np.float64)

                        nn_ds = ac.nearest_groups(ds_X, tr_X, tr_groups, tr_ids, k=10)
                        nn_t = ac.nearest_groups(t_X, tr_X, tr_groups, tr_ids, k=10)

                        # Fit midrank ECDFs on D_select (exact applicability_common.py)
                        ds_w = ac.weights(ds_groups)
                        ds_raw = ac.centered_confidence(ds_prob, thr)
                        cdf_conf = ac.fit_cdf(ds_raw, ds_w)
                        cdf_dist = ac.fit_cdf(nn_ds["mean_distance"], ds_w)
                        scores_t = ac.score_components(t_prob, thr, nn_t["mean_distance"], cdf_conf, cdf_dist)

                        # Evaluate all 4 scores at q=0.80, lambda=0.25
                        per_score = {}
                        for sc_name in SCORES:
                            acc = allocation(scores_t[sc_name], t_w, 0.80)
                            pt, bt = eval_point_and_boot(t_y, t_pred, acc, t_w, which, draw_counts, lam=0.25)
                            per_score[sc_name] = (pt, bt)

                        j_pt, j_bt = per_score["joint_min_rank"]
                        ref_ber = float(ref_metrics[cid]["BER"])
                        max_ber_err = max(max_ber_err, abs(j_pt["BER"] - ref_ber))

                        row = {
                            "case_id": cid,
                            "held_name": held_name,
                            "seed": seed,
                            "encoder": enc,
                            "view": vw,
                            "arm": arm,
                            "BER": j_pt["BER"],
                            "E1": j_pt["E1"],
                            "E0": j_pt["E0"],
                            "L_unif_q80": j_pt["L_unif"],
                            "raw_conf_loss": per_score["original_centered_confidence"][0]["L_pol"],
                            "ranked_conf_loss": per_score["ranked_confidence"][0]["L_pol"],
                            "similarity_loss": per_score["similarity_only"][0]["L_pol"],
                            "joint_loss": j_pt["L_pol"],
                            "L_cm_joint": j_pt["L_cm"],
                            "joint_minus_unif": j_pt["L_pol"] - j_pt["L_unif"],
                            "delta_order": j_pt["delta_order"],
                            "delta_alloc": j_pt["delta_alloc"],
                            "a1_joint": j_pt["a1"],
                            "a0_joint": j_pt["a0"],
                            "Y1_joint": j_pt["Y1"],
                            "Y0_joint": j_pt["Y0"],
                            "L_floor_overall": j_pt["L_floor_overall"],
                            "L_min_realized_joint": j_pt["L_min_realized"],
                            "L_min_equal_q80": j_pt["L_min_equal"],
                        }
                        model_rows.append(row)
                        boot_store[(held_name, seed, enc, vw, arm)] = (row, j_bt)

    assert max_ber_err < 1e-13, f"BER mismatch {max_ber_err}"
    print(f"VERIFICATION: 48 Stage 1 models matched locked target_metrics.csv BER within {max_ber_err:.3e}")

    # Build 24 paired seen - unseen contrasts with exact 1,000-draw paired CIs
    pair_rows = []
    for held_name in ["痰湿中阻证", "痰湿蒙窍证"]:
        for seed in SEEDS:
            for enc in ENCODERS:
                for vw in VIEWS:
                    s_r, s_b = boot_store[(held_name, seed, enc, vw, "seen")]
                    u_r, u_b = boot_store[(held_name, seed, enc, vw, "unseen")]
                    d_j = s_r["joint_loss"] - u_r["joint_loss"]
                    d_j_lo, d_j_hi = ci95(s_b["L_pol"] - u_b["L_pol"])
                    d_u = s_r["L_unif_q80"] - u_r["L_unif_q80"]
                    d_ord = s_r["delta_order"] - u_r["delta_order"]
                    d_ord_lo, d_ord_hi = ci95(s_b["delta_order"] - u_b["delta_order"])
                    d_all = s_r["delta_alloc"] - u_r["delta_alloc"]
                    # Incremental selective gain beyond random deferral: (L_unif - L_joint) = delta_order + delta_alloc
                    s_net = s_r["L_unif_q80"] - s_r["joint_loss"]
                    u_net = u_r["L_unif_q80"] - u_r["joint_loss"]
                    d_net = s_net - u_net
                    d_net_lo, d_net_hi = ci95((s_b["L_unif"] - s_b["L_pol"]) - (u_b["L_unif"] - u_b["L_pol"]))
                    pair_rows.append({
                        "held_name": held_name,
                        "seed": seed,
                        "encoder": enc,
                        "view": vw,
                        "unseen_BER": u_r["BER"],
                        "seen_BER": s_r["BER"],
                        "unseen_L_unif": u_r["L_unif_q80"],
                        "seen_L_unif": s_r["L_unif_q80"],
                        "unseen_joint_loss": u_r["joint_loss"],
                        "seen_joint_loss": s_r["joint_loss"],
                        "delta_joint_loss_seen_minus_unseen": d_j,
                        "delta_joint_ci_low": d_j_lo,
                        "delta_joint_ci_high": d_j_hi,
                        "unseen_L_floor_overall": u_r["L_floor_overall"],
                        "seen_L_floor_overall": s_r["L_floor_overall"],
                        "delta_L_floor_overall": s_r["L_floor_overall"] - u_r["L_floor_overall"],
                        "unseen_L_min_realized": u_r["L_min_realized_joint"],
                        "seen_L_min_realized": s_r["L_min_realized_joint"],
                        "delta_L_min_realized": s_r["L_min_realized_joint"] - u_r["L_min_realized_joint"],
                        "unseen_L_min_equal": u_r["L_min_equal_q80"],
                        "seen_L_min_equal": s_r["L_min_equal_q80"],
                        "unseen_delta_order": u_r["delta_order"],
                        "seen_delta_order": s_r["delta_order"],
                        "delta_order_seen_minus_unseen": d_ord,
                        "delta_order_ci_low": d_ord_lo,
                        "delta_order_ci_high": d_ord_hi,
                        "unseen_delta_alloc": u_r["delta_alloc"],
                        "seen_delta_alloc": s_r["delta_alloc"],
                        "unseen_net_vs_unif": u_net,
                        "seen_net_vs_unif": s_net,
                        "delta_net_vs_unif": d_net,
                        "delta_net_ci_low": d_net_lo,
                        "delta_net_ci_high": d_net_hi,
                    })

    write_csv(OUT / "expA_stage1_48models_q80.csv", model_rows)
    write_csv(OUT / "expA_stage1_24pairs_q80.csv", pair_rows)

    print("\n=== EXPERIMENT A1 + A2 SUMMARY (24 PAIRED CONTRASTS, q=0.80, lambda=0.25) ===")
    for held_name in ["痰湿中阻证", "痰湿蒙窍证"]:
        sub = [r for r in pair_rows if r["held_name"] == held_name]
        print(f"\n--- Subtype: {held_name} (n={len(sub)} pairs) ---")
        print(f"  BER                 : {statistics.mean(r['unseen_BER'] for r in sub):.5f} -> {statistics.mean(r['seen_BER'] for r in sub):.5f}")
        print(f"  Uniform random loss : {statistics.mean(r['unseen_L_unif'] for r in sub):.5f} -> {statistics.mean(r['seen_L_unif'] for r in sub):.5f} | >0.25: {sum(r['unseen_L_unif']>0.25 for r in sub)}/12 -> {sum(r['seen_L_unif']>0.25 for r in sub)}/12")
        print(f"  Joint loss (q=0.80) : {statistics.mean(r['unseen_joint_loss'] for r in sub):.5f} -> {statistics.mean(r['seen_joint_loss'] for r in sub):.5f} | delta={statistics.mean(r['delta_joint_loss_seen_minus_unseen'] for r in sub):+.5f}")
        print(f"  Joint < 0.250       : {sum(r['unseen_joint_loss']<0.25 for r in sub)}/12 -> {sum(r['seen_joint_loss']<0.25 for r in sub)}/12")
        print(f"  Joint improved pairs: {sum(r['delta_joint_loss_seen_minus_unseen']<0 for r in sub)}/12 | 95% CI < 0: {sum(r['delta_joint_ci_high']<0 for r in sub)}/12 | 95% CI > 0: {sum(r['delta_joint_ci_low']>0 for r in sub)}/12")
        print(f"  Overall LP floor    : {statistics.mean(r['unseen_L_floor_overall'] for r in sub):.5f} -> {statistics.mean(r['seen_L_floor_overall'] for r in sub):.5f} | >0.25: {sum(r['unseen_L_floor_overall']>0.25 for r in sub)}/12 -> {sum(r['seen_L_floor_overall']>0.25 for r in sub)}/12")
        print(f"  Realized-alloc floor: {statistics.mean(r['unseen_L_min_realized'] for r in sub):.5f} -> {statistics.mean(r['seen_L_min_realized'] for r in sub):.5f} | >0.25: {sum(r['unseen_L_min_realized']>0.25 for r in sub)}/12 -> {sum(r['seen_L_min_realized']>0.25 for r in sub)}/12")
        print(f"  Equal-class 80% flr : {statistics.mean(r['unseen_L_min_equal'] for r in sub):.5f} -> {statistics.mean(r['seen_L_min_equal'] for r in sub):.5f} | >0.25: {sum(r['unseen_L_min_equal']>0.25 for r in sub)}/12 -> {sum(r['seen_L_min_equal']>0.25 for r in sub)}/12")
        print(f"  Delta_order (within): {statistics.mean(r['unseen_delta_order'] for r in sub):+.5f} -> {statistics.mean(r['seen_delta_order'] for r in sub):+.5f} | >0: {sum(r['unseen_delta_order']>0 for r in sub)}/12 -> {sum(r['seen_delta_order']>0 for r in sub)}/12")
        print(f"  Delta_alloc (imbal) : {statistics.mean(r['unseen_delta_alloc'] for r in sub):+.5f} -> {statistics.mean(r['seen_delta_alloc'] for r in sub):+.5f}")
        print(f"  Net gain vs unif    : {statistics.mean(r['unseen_net_vs_unif'] for r in sub):+.5f} -> {statistics.mean(r['seen_net_vs_unif'] for r in sub):+.5f} | seen>unseen: {sum(r['delta_net_vs_unif']>0 for r in sub)}/12")

        # Breakdown by encoder x view
        for enc in ENCODERS:
            for vw in VIEWS:
                g = [r for r in sub if r["encoder"] == enc and r["view"] == vw]
                print(
                    f"    {enc:7s} {vw:10s}: joint {statistics.mean(r['unseen_joint_loss'] for r in g):.4f}->{statistics.mean(r['seen_joint_loss'] for r in g):.4f} "
                    f"(d={statistics.mean(r['delta_joint_loss_seen_minus_unseen'] for r in g):+.4f}), "
                    f"L_min_real {statistics.mean(r['unseen_L_min_realized'] for r in g):.4f}->{statistics.mean(r['seen_L_min_realized'] for r in g):.4f}, "
                    f"dOrd {statistics.mean(r['unseen_delta_order'] for r in g):+.4f}->{statistics.mean(r['seen_delta_order'] for r in g):+.4f}"
                )


if __name__ == "__main__":
    main()
