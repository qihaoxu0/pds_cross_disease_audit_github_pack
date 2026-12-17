"""Fit a source-only expected acceptance-benefit ranking for JMS."""

import argparse
from pathlib import Path
import os
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "JMS_邻域类别支持_20261205"))
import run as r

import numpy as np
from sklearn.linear_model import Ridge

SIMILARITY = "similarity_only"
FULL_FEATURES = (r.CONFIDENCE, SIMILARITY, r.MARGIN)
BENEFIT = "benefit_all"
BENEFIT_CONF = "benefit_confidence"
BENEFIT_NO_CLASS = "benefit_no_class_support"
CORRECTNESS = "correctness_all"
COMPARATORS = (
    r.OLD_JOINT, r.CONFIDENCE, r.RATIO_JOINT, r.MARGIN_JOINT, r.RANDOM,
    BENEFIT_CONF, BENEFIT_NO_CLASS, CORRECTNESS, "reject_all",
)
FIT_SPECS = (
    (BENEFIT, FULL_FEATURES, True),
    (BENEFIT_CONF, (r.CONFIDENCE,), True),
    (BENEFIT_NO_CLASS, (r.CONFIDENCE, SIMILARITY), True),
    (CORRECTNESS, FULL_FEATURES, False),
)


def source_benefit(y, predictions, weights, cost):
    class_mass = np.bincount(y, weights=weights, minlength=2)
    assert len(class_mass) == 2 and np.all(class_mass > 0)
    prevalence = class_mass / class_mass.sum()
    benefit = (cost - (predictions != y).astype(float)) / (2 * prevalence[y])
    return benefit, prevalence


def design(predictions, scores, features):
    predictions = predictions.astype(float)
    ranks = np.column_stack([scores[name] for name in features])
    return np.column_stack([predictions, ranks, predictions[:, None] * ranks])


def score_config(ref, selection, gate, query, features, query_features):
    assert not np.intersect1d(gate["groups"], query["groups"]).size
    source_scores, _ = r.score_target(ref, selection, gate, features, features)
    labels = gate["y"]
    prediction = gate["prediction"]
    weight = r.c.weights(gate["groups"])
    benefit, prevalence = source_benefit(labels, prediction, weight, r.COST)
    expected_base_loss = np.mean([
        np.average(prediction[labels == label] != label, weights=weight[labels == label])
        for label in (0, 1)
    ])
    np.testing.assert_allclose(np.average(benefit, weights=weight), r.COST - expected_base_loss,
                               atol=r.TOL, rtol=0)

    targets = (labels == prediction).astype(float)
    models = {}
    for name, columns, predict_benefit in FIT_SPECS:
        model = Ridge(alpha=1.)
        model.fit(design(prediction, source_scores, columns),
                  benefit if predict_benefit else targets, sample_weight=weight)
        models[name] = model

    target_scores, _ = r.score_target(ref, selection, query, features, query_features)
    coefficients = {}
    for name, columns, _ in FIT_SPECS:
        model = models[name]
        target_scores[name] = model.predict(design(query["prediction"], target_scores, columns))
        coefficients[name] = [float(model.intercept_), *model.coef_.tolist()]
    audit = {
        "source_gate_records": len(labels), "source_gate_groups": len(set(gate["groups"])),
        "source_gate_positive_fraction": float(prevalence[1]),
        "source_gate_errors": int((labels != prediction).sum()),
        "coefficients": coefficients,
    }
    return target_scores, audit


def main(out):
    assert all(not out.resolve().is_relative_to(Path(os.environ[k]).resolve()) for k in ("PDS_ESSENTIAL", "PDS_BACKUP"))
    manifests = r.json_file(r.V7 / "artifact_manifest.json")["files"]
    features_manifest = r.json_file(r.GATE / "protocol.json")["inputs_sha256"]
    engine_rel = "fixed_budget_controls/run_fixed_budget_controls.py"
    point_rel = "fixed_budget_controls/results/point_metrics.csv"
    engine = r.load_helper(r.V7 / engine_rel, manifests[engine_rel])
    hashes = {
        str(r.V7 / engine_rel): manifests[engine_rel],
        str(r.V7 / point_rel): r.verify_hash(r.V7 / point_rel, manifests[point_rel]),
    }
    saved_points = {
        (row["target_set"], row["system_id"], row["method"], float(row["budget"])):
        float(row[r.ABSOLUTE_LOSS])
        for row in r.c.readcsv(r.V7 / point_rel)
        if row["family"] == "frozen"
    }
    archive = Path("PDS_Q1_strengthening_20261023")
    point_rows, paired_rows, fits = [], [], {}
    for dataset in engine.TARGETS:
        external = dataset.startswith("MTCMB")
        condition = "internal_group_split" if external else dataset
        scored = []
        for encoder in r.c.ENCODERS:
            for view in r.c.VIEWS:
                sid = f"{encoder}__{condition}__{view}"
                target_sid = f"{encoder}__{dataset}__{view}"
                feature_rel = str(archive / f"encoder_controls/{encoder}/features_{view}.npy")
                features = r.checked_load(r.FULL, feature_rel, features_manifest, hashes)
                query_features = features
                if external:
                    query_rel = str(archive / f"external_evaluation/{encoder}_{view}_external_features.npy")
                    query_features = r.checked_load(r.FULL, query_rel, features_manifest, hashes)
                target_path = f"evaluation_arrays/{target_sid}__target.npz"
                with (
                    r.checked_load(r.GATE, f"source_reference/{sid}.npz", r.gate_files, hashes) as ref,
                    r.checked_load(r.GATE, f"source_arrays/{sid}__D_select.npz", r.gate_files, hashes) as sel,
                    r.checked_load(r.GATE, f"source_arrays/{sid}__D_gate.npz", r.gate_files, hashes) as gate,
                    r.checked_load(r.GATE, target_path, r.gate_files, hashes) as query,
                ):
                    scores, audit = score_config(ref, sel, gate, query, features, query_features)
                assert audit == fits.setdefault(sid, audit)
                scored.append((encoder, view, target_path, scores))
        with (
            r.checked_load(r.V7, f"fixed_budget_controls/results/actions/{dataset}.npz",
                           manifests, hashes) as actions,
            r.checked_load(r.V7, f"fixed_budget_controls/results/bootstrap_arrays/{dataset}.npz",
                           manifests, hashes) as draws,
        ):
            for encoder, view, target_path, scores in scored:
                with np.load(r.GATE / target_path, allow_pickle=False) as target:
                    points, contrasts = r.evaluate_config(
                        engine, target, actions, draws, scores, (encoder, view, dataset), saved_points,
                        candidate_method=BENEFIT, comparators=COMPARATORS,
                    )
                point_rows.extend(points)
                paired_rows.extend(contrasts)
        print(f"PASS {dataset}: source fits locked, four target configurations evaluated", flush=True)
    assert len(fits) == 16
    assert len(point_rows) == 20 * 6 * 13
    assert len(paired_rows) == 20 * len(COMPARATORS)
    out.mkdir(parents=True, exist_ok=True)
    r.c.writecsv(out / "point_metrics.csv", point_rows)
    r.c.writecsv(out / "paired_q080.csv", paired_rows)
    r.c.writej(out / "source_fits.json", fits)
    r.c.writej(out / "verification.json", {
        "archive_sha256": hashes, "source_fit_designs": len(fits), "point_rows": len(point_rows),
        "paired_rows": len(paired_rows), "tolerance": r.TOL, "base_classifier_refits": 0,
        "fit_role": "source D_gate", "target_labels_used_for_fitting": False,
        "historical_policy_acceptances_and_point_losses_reproduced": 600,
        "historical_bootstrap_columns_reproduced": 100,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
