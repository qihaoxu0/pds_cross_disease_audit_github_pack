"""Verify frozen-encoder LR results from saved features only; never fit/forward.

Rerunning after the second encoder completes extends the combined verification.
Bootstrap recomputation duplicates the predeclared draws to verify saved CIs; it
does not add inferential replicates or select a model by the resulting interval.
"""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import sys
import zipfile

import joblib
import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
ROOT = WORK.parent
BASE = ROOT / "PDS_text_research_20261021"
sys.path.insert(0, str(WORK))
from input_coverage.coverage_control import detection_preserved_full

KEYS = ["AUROC", "AP", "macro_F1", "PDS_precision", "PDS_recall", "specificity"]
VIEWS = ["full_right", "exam", "full_exam_preserved"]


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def readj(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def readcsv(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_rows():
    rows = [json.loads(l) for l in (BASE / "cohort.jsonl").read_text().splitlines() if l]
    def rawload(raw):
        s = raw.decode("utf-8-sig")
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            return [json.loads(l) for l in s.splitlines() if l.strip()]
    rawdir = ROOT / "sources/training_search_20261021/downloaded_records"
    raw = {"test": rawload((rawdir / "TCM_SD_test.json").read_bytes())}
    with zipfile.ZipFile(rawdir / "TCM_SD_TCM_SD_train_dev.zip") as z:
        raw.update({k: rawload(z.read(k + ".json")) for k in ["train", "dev"]})
    for r in rows:
        k, i = r["row_id"].split(":")
        r["exam"] = str(raw[k][int(i)].get("detection", "") or "")
    return rows


def gweights(rows):
    c = Counter(r["dependence_group"] for r in rows)
    return np.array([1 / c[r["dependence_group"]] for r in rows], dtype=float)


def build_scenarios(rows):
    cases = {"internal_group_split": {k: [i for i, r in enumerate(rows) if r["group_split"] == k] for k in ["train", "dev", "test"]}}
    for domain in sorted({r["domain"] for r in rows}):
        target = [i for i, r in enumerate(rows) if r["domain"] == domain]
        forbidden = {rows[i]["dependence_group"] for i in target}
        source = [i for i, r in enumerate(rows) if r["domain"] != domain and r["dependence_group"] not in forbidden]
        cases["holdout_" + domain] = {
            "train": [i for i in source if rows[i]["group_split"] == "train"],
            "dev": [i for i in source if rows[i]["group_split"] == "dev"], "test": target}
    for parts in cases.values():
        groups = [{rows[i]["dependence_group"] for i in parts[k]} for k in ["train", "dev", "test"]]
        assert not any(groups[a] & groups[b] for a, b in [(0, 1), (0, 2), (1, 2)])
    return cases


class IndependentMetric:
    """Descending weighted ROC/PR path, separate from source bincount formula."""
    def __init__(self, y, score, threshold):
        self.y = np.asarray(y, dtype=int)
        self.score = np.asarray(score, dtype=float)
        self.order = np.argsort(-self.score, kind="stable")
        descending = self.score[self.order]
        self.ends = np.r_[np.flatnonzero(descending[1:] != descending[:-1]), len(descending) - 1]
        self.pred = self.score >= threshold

    def __call__(self, w):
        w = np.asarray(w, dtype=float)
        cumpos = np.cumsum((w * self.y)[self.order])[self.ends]
        cumneg = np.cumsum((w * (1 - self.y))[self.order])[self.ends]
        pos = float(w[self.y == 1].sum())
        neg = float(w[self.y == 0].sum())
        if pos and neg:
            auc = float(np.trapz(np.r_[0.0, cumpos / pos], np.r_[0.0, cumneg / neg]))
        else:
            auc = None
        if pos:
            precision = np.divide(cumpos, cumpos + cumneg, out=np.zeros_like(cumpos), where=(cumpos + cumneg) > 0)
            ap = float(np.sum(np.diff(np.r_[0.0, cumpos]) * precision) / pos)
        else:
            ap = None
        tp = float(w[(self.y == 1) & self.pred].sum())
        fn = float(w[(self.y == 1) & ~self.pred].sum())
        tn = float(w[(self.y == 0) & ~self.pred].sum())
        fp = float(w[(self.y == 0) & self.pred].sum())
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        f0 = 2 * tn / (2 * tn + fp + fn) if 2 * tn + fp + fn else 0.0
        return {"AUROC": auc, "AP": ap, "macro_F1": (f1 + f0) / 2,
            "PDS_precision": tp / (tp + fp) if tp + fp else 0.0,
            "PDS_recall": tp / (tp + fn) if tp + fn else None,
            "specificity": tn / (tn + fp) if tn + fp else None,
            "prevalence": pos / (pos + neg),
            "confusion_weighted": {"tn": tn, "fp": fp, "fn": fn, "tp": tp}}


def threshold(y, score, weights):
    score = np.asarray(score)
    grid = np.unique(np.r_[np.quantile(score, np.linspace(0, 1, 101)), np.nextafter(max(score), np.inf)])
    return float(max(grid, key=lambda t: (IndependentMetric(y, score, t)(weights)["macro_F1"], -abs(t - np.median(score)))))


def error(a, b):
    values = []
    for k, v in a.items():
        if isinstance(v, dict):
            values.append(error(v, b[k]))
        elif isinstance(v, list):
            assert len(v) == len(b[k])
            values.extend(abs(x - y) for x, y in zip(v, b[k]))
        elif v is None or b[k] is None:
            assert v is b[k]
        else:
            values.append(abs(v - b[k]))
    return max(values, default=0.0)


def verify_model(name, rows, cases, protocol):
    folder = HERE / name
    results = readj(folder / "results.json")
    assert results["LR_fits"] == 12 and results["encoder_finetuning_fits"] == 0
    assert results["protocol_sha256"] == sha(HERE / "protocol.json")
    predictions = readcsv(folder / "test_predictions.csv")
    dev_predictions = readcsv(folder / "source_dev_predictions.csv")
    index = {r["row_id"]: i for i, r in enumerate(rows)}
    arrays = {v: np.load(folder / ("features_" + v + ".npy"), mmap_mode="r") for v in VIEWS}
    for v, a in arrays.items():
        assert a.shape[0] == len(rows) and a.dtype == np.float32 and np.isfinite(a).all()
        assert sha(folder / ("features_" + v + ".npy")) == readj(folder / (v + "_encoding_summary.json"))["feature_sha256"]
    directory = BASE / "mmBERT_admission/model" if name == "mmbert" else WORK / "model_admission/macbert_model"
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    full = tokenizer([r["text"] for r in rows], padding=False, truncation=True, max_length=512)
    preserved_ids = []
    for r in rows:
        _, enc, _ = detection_preserved_full(tokenizer, r["text"], r["exam"], 512)
        preserved_ids.append(enc["input_ids"])
    identical = [i for i in range(len(rows)) if full["input_ids"][i] == preserved_ids[i]]
    expected_reuse = readj(folder / "full_exam_preserved_encoding_summary.json")["features_reused_from_identical_full"]
    assert len(identical) == expected_reuse
    assert np.array_equal(arrays["full_right"][identical], arrays["full_exam_preserved"][identical])
    for view, token_ids in [("full_right", full["input_ids"]), ("full_exam_preserved", preserved_ids),
                            ("exam", tokenizer([r["exam"] for r in rows], padding=False, truncation=True, max_length=512)["input_ids"])]:
        metadata = readj(folder / ("features_" + view + "_metadata.json"))
        tokenhash = hashlib.sha256(json.dumps(token_ids, separators=(",", ":")).encode()).hexdigest()
        assert tokenhash == metadata["token_ids_sha256"]
        assert metadata["row_order_sha256"] == hashlib.sha256("\n".join(r["row_id"] for r in rows).encode()).hexdigest()
    del tokenizer
    details = []
    max_mean_error = max_var_error = max_replay_error = max_threshold_error = max_point_error = 0.0
    per_condition_systems = {}
    for record in results["results"]:
        condition, view = record["condition"], record["view"]
        part = cases[condition]
        headpath = folder / condition / (view + "_head.joblib")
        head = joblib.load(headpath)
        assert head["dataset_sha256"] == protocol["dataset_sha256"]
        assert head["model"] == name and head["view"] == view
        assert head["classifier"].get_params()["C"] == 1.0
        train = [rows[i] for i in part["train"]]
        # StandardScaler validates sample_weight against float32 feature dtype;
        # verify the exact rounded weights used by sklearn, without fitting.
        w = gweights(train).astype(np.float32).astype(np.float64)
        X = np.asarray(arrays[view][part["train"]], dtype=np.float64)
        mean = np.average(X, axis=0, weights=w)
        var = np.average((X - mean) ** 2, axis=0, weights=w)
        me = float(np.max(np.abs(mean - head["scaler"].mean_)))
        ve = float(np.max(np.abs(var - head["scaler"].var_)))
        assert me < 1e-12 and ve < 1e-12
        assert abs(float(head["scaler"].n_samples_seen_) - w.sum()) < 1e-9
        max_mean_error, max_var_error = max(max_mean_error, me), max(max_var_error, ve)
        for split, source, key in [("dev", dev_predictions, "source_dev"), ("test", predictions, "group_balanced")]:
            pred = [p for p in source if p["condition"] == condition and p["view"] == view]
            assert len(pred) == len(part[split])
            assert {p["row_id"] for p in pred} == {rows[i]["row_id"] for i in part[split]}
            ordered_indices = [index[p["row_id"]] for p in pred]
            ordered_rows = [rows[i] for i in ordered_indices]
            assert [int(p["target"]) for p in pred] == [r["target"] for r in ordered_rows]
            assert all(p["dependence_group"] == r["dependence_group"] for p, r in zip(pred, ordered_rows))
            weights = np.array([float(p["group_evaluation_weight"]) for p in pred])
            assert np.max(np.abs(weights - gweights(ordered_rows))) < 1e-12
            scores = np.array([float(p["score"]) for p in pred])
            replay = head["classifier"].predict_proba(head["scaler"].transform(arrays[view][ordered_indices]))[:, 1]
            re = float(np.max(np.abs(replay - scores)))
            assert re < 1e-12
            max_replay_error = max(max_replay_error, re)
            y = np.array([r["target"] for r in ordered_rows])
            m = IndependentMetric(y, scores, head["threshold"])
            point = m(weights)
            pe = error(point, record[key])
            assert pe < 1e-9
            sk = {"AUROC": roc_auc_score(y, scores, sample_weight=weights),
                "AP": average_precision_score(y, scores, sample_weight=weights),
                "macro_F1": f1_score(y, scores >= head["threshold"], labels=[0, 1], average="macro", sample_weight=weights, zero_division=0)}
            pe = max(pe, error(sk, point))
            max_point_error = max(max_point_error, pe)
            if split == "dev":
                threshold_error = abs(threshold(y, scores, weights) - record["threshold"])
                assert threshold_error < 1e-12
                max_threshold_error = max(max_threshold_error, threshold_error)
            else:
                record_error = error(m(np.ones(len(y))), record["record_weighted"])
                max_point_error = max(max_point_error, record_error)
                assert record_error < 1e-9
                per_condition_systems.setdefault(condition, {})[view] = (ordered_rows, m)
        details.append({"condition": condition, "view": view, "head_sha256": sha(headpath),
            "scaler_mean_max_error": me, "scaler_variance_max_error": ve, "status": "PASS"})
    max_ci_error = 0.0
    bootstrap_checks = []
    for condition, systems in per_condition_systems.items():
        original = readj(folder / condition / "conditional_intervals.json")
        testrows = systems["full_right"][0]
        assert all([r["row_id"] for r in value[0]] == [r["row_id"] for r in testrows] for value in systems.values())
        groups = sorted({r["dependence_group"] for r in testrows})
        lookup = {g: i for i, g in enumerate(groups)}
        group_index = np.array([lookup[r["dependence_group"]] for r in testrows])
        base = gweights(testrows)
        rng = np.random.default_rng(20261023)
        bootstrap = {v: {k: [] for k in KEYS} for v in VIEWS}
        for _ in range(1000):
            counts = np.bincount(rng.integers(len(groups), size=len(groups)), minlength=len(groups))
            bw = base * counts[group_index]
            for view, (_, metric) in systems.items():
                values = metric(bw)
                for k in KEYS:
                    bootstrap[view][k].append(np.nan if values[k] is None else values[k])
        cells = 0
        for view in VIEWS:
            for k in KEYS:
                vals = np.asarray(bootstrap[view][k])
                valid = vals[np.isfinite(vals)]
                ci = np.quantile(valid, [.025, .975]).tolist() if len(valid) else None
                obs = original["model_intervals"][view][k]
                assert obs["valid"] == len(valid)
                if ci is None:
                    assert obs["percentile_95"] is None
                else:
                    max_ci_error = max(max_ci_error, max(abs(x-y) for x, y in zip(ci, obs["percentile_95"])))
                cells += 1
        for view in ["exam", "full_exam_preserved"]:
            for k in KEYS:
                delta = np.asarray(bootstrap[view][k]) - np.asarray(bootstrap["full_right"][k])
                valid = delta[np.isfinite(delta)]
                ci = np.quantile(valid, [.025, .975]).tolist() if len(valid) else None
                obs = original["paired_contrasts"][view + "_minus_full_right"][k]
                assert obs["valid_replicates"] == len(valid)
                if ci is None:
                    assert obs["conditional_percentile_95"] is None
                else:
                    max_ci_error = max(max_ci_error, max(abs(x-y) for x, y in zip(ci, obs["conditional_percentile_95"])))
                pointdelta = systems[view][1](base)[k] - systems["full_right"][1](base)[k]
                max_ci_error = max(max_ci_error, abs(pointdelta - obs["difference"]))
                cells += 1
        bootstrap_checks.append({"condition": condition, "verified_draws": 1000, "interval_cells": cells,
            "same_groups_and_multiplicities_across_views": True, "not_additional_inferential_replicates": True})
    assert max_ci_error < 1e-9
    return {"status": "PASS", "LR_heads_verified": 12, "encoder_forward_passes": 0, "new_fits": 0,
        "source_scalers_verified": 12,
        "scaler_weight_numerics": "sklearn StandardScaler casts sample weights to float32 feature dtype before weighted moments; independent moments use those float32-rounded weights promoted to float64, without refitting.",
        "features_reused_for_identical_token_inputs": len(identical),
        "identical_input_feature_reuse_exact": True, "token_metadata_recomputed": 3,
        "maximum_source_mean_error": max_mean_error, "maximum_source_variance_error": max_var_error,
        "maximum_saved_head_score_replay_error": max_replay_error,
        "maximum_source_threshold_error": max_threshold_error,
        "maximum_point_metric_error": max_point_error, "maximum_conditional_interval_error": max_ci_error,
        "head_checks": details, "bootstrap_checks": bootstrap_checks,
        "point_results_sha256": sha(folder / "results.json"),
        "interpretation": "Conditional fixed-source/scaler/head/threshold target-group bootstrap only; no total training uncertainty, independent clinical validation, or interval-driven model selection."}


def main():
    fixed = readj(WORK / "ROOT_FIXED_EXECUTION_FILES.json")
    assert all(sha(WORK / p) == h for p, h in fixed["files"].items())
    protocol = readj(HERE / "protocol.json")
    assert sha(HERE / "protocol.json") == readj(HERE / "protocol_lock.json")["sha256"]
    assert sha(BASE / "cohort.jsonl") == protocol["dataset_sha256"]
    rows = load_rows()
    cases = build_scenarios(rows)
    verified = {}
    for name in ["mmbert", "macbert"]:
        if (HERE / name / "results.json").exists():
            verified[name] = verify_model(name, rows, cases, protocol)
        else:
            verified[name] = {"status": "PENDING_source_results_not_complete"}
    assert all(sha(WORK / p) == h for p, h in fixed["files"].items())
    report = {"status": "PASS_all24_heads" if all(v["status"] == "PASS" for v in verified.values()) else "PASS_available_encoder_pending_second",
        "date_local": "2026-10-23", "models": verified,
        "root_fixed_execution_files_unchanged": True, "protocol_hash_unchanged": True,
        "original_cohort_hash_unchanged": True, "new_fits_by_verifier": 0, "encoder_forward_passes_by_verifier": 0,
        "bootstrap_verification": "Recomputed the same predeclared1000 draws per condition with independent weighted ROC/PR/threshold code; no added inferential replicates.",
        "no_interval_used_for_model_selection": True, "verification_script_sha256": sha(Path(__file__))}
    (HERE / "INDEPENDENT_RESULT_VERIFICATION.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": report["status"], "models": {n: {k:v for k,v in result.items() if k not in ["head_checks", "bootstrap_checks"]} for n, result in verified.items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
