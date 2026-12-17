"""Read frozen JMS backups, evaluate new rankings, and write aggregate results only."""

import argparse
import importlib.util
import json
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import numpy as np

ESSENTIAL = Path(os.environ["PDS_ESSENTIAL"]).resolve()
FULL = Path(os.environ["PDS_BACKUP"]).resolve()
GATE = ESSENTIAL / "PDS_v6_innovation_20261024/input_applicability_gating"
V7 = ESSENTIAL / "PDS_v7_targeted_20261024"
BUDGET = V7 / "fixed_budget_controls"
K = 10
COST = .25
PRIMARY_Q = .8
TOL = 1e-12
OLD_JOINT = "joint_min_rank"
RATIO = "distance_ratio"
MARGIN = "class_support_margin"
RATIO_JOINT = "distance_ratio_joint"
MARGIN_JOINT = "class_support_joint"
CONFIDENCE = "ranked_confidence"
RANDOM = "uniform_random_expectation"
ABSOLUTE_LOSS = "balanced_loss_0.25"
LOSS_COMPARATORS = (OLD_JOINT, RATIO_JOINT, CONFIDENCE, RANDOM, "reject_all")
REPORT_METRICS = (
    "coverage", "positive_coverage", "other_coverage", "positive_correct_accepted_yield",
    "other_correct_accepted_yield", ABSOLUTE_LOSS,
)


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify_hash(path, expected):
    from hashlib import sha256

    actual = sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"Archive hash differs: {path.name}")
    return actual


def load_helper(path, expected):
    verify_hash(path, expected)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gate_files = json_file(GATE / "FROZEN_ARTIFACT_MANIFEST.json")["files"]
c = load_helper(GATE / "applicability_common.py", gate_files["applicability_common.py"]["sha256"])
nearest_groups = c.nearest_groups


def competing_distances(query, reference, groups, ids, labels, nearest, k=K):
    by_class = [np.unique(groups[labels == label]) for label in (0, 1)]
    mixed = np.intersect1d(*by_class)
    pure = ~np.isin(groups, mixed)
    distances, counts = [], []
    for label in (0, 1):
        selected = pure & (labels == label)
        counts.append(len(np.unique(groups[selected])))
        result = nearest(query, reference[selected], groups[selected], ids[selected], k=k)
        distances.append(result["mean_distance"])
    return np.column_stack(distances), counts + [len(mixed)]


def fit_support(distances, labels, weights):
    cdfs = []
    for label in (0, 1):
        rows = labels == label
        assert rows.any()
        cdfs.append(c.fit_cdf(distances[rows, label], weights[rows]))
    return cdfs


def raw_scores(distances, predictions, cdfs):
    assert np.isin(predictions, [0, 1]).all()
    rows = np.arange(len(predictions))
    predictions = predictions.astype(int)
    other = 1 - predictions
    support = 1 - np.column_stack([
        c.midrank(distances[:, label], cdfs[label]) for label in (0, 1)
    ])
    ratio = distances[rows, other] / np.maximum(distances[rows, predictions], TOL)
    margin = support[rows, predictions] - support[rows, other]
    return ratio, margin


def score_target(reference, source, target, features, query_features):
    ref_groups, ids, labels = (reference[k] for k in ("groups", "row_ids", "y"))
    ref = features[reference["feature_row_indices"]]
    assert np.isin(labels, [0, 1]).all()
    assert not np.intersect1d(ref_groups, source["groups"]).size
    assert not np.intersect1d(ref_groups, target["groups"]).size
    assert not np.intersect1d(source["groups"], target["groups"]).size

    source_vectors = features[source["feature_row_indices"]]
    target_vectors = query_features[target["feature_row_indices"]]
    for packet, vectors in ((source, source_vectors), (target, target_vectors)):
        # Reproduce original full-bank geometry on evenly spaced archived rows.
        check = np.linspace(0, len(vectors) - 1, 5, dtype=int)
        original_distance = nearest_groups(vectors[check], ref, ref_groups, ids)["mean_distance"]
        np.testing.assert_allclose(original_distance, packet["mean_distance"][check], atol=TOL, rtol=0)

    paired_vectors = np.concatenate([source_vectors, target_vectors])
    distances, counts = competing_distances(paired_vectors, ref, ref_groups, ids, labels, nearest_groups)
    source_distance, target_distance = np.split(distances, [len(source_vectors)])
    weights = c.weights(source["groups"])
    cdfs = fit_support(source_distance, source["y"], weights)
    source_raw = raw_scores(source_distance, source["prediction"], cdfs)
    target_raw = raw_scores(target_distance, target["prediction"], cdfs)
    scores = dict(zip(target["score_names"], target["score_matrix"]))
    for method, source_score, target_score in zip((RATIO, MARGIN), source_raw, target_raw):
        scores[method] = c.midrank(target_score, c.fit_cdf(source_score, weights))
    scores[RATIO_JOINT] = np.minimum(scores[CONFIDENCE], scores[RATIO])
    scores[MARGIN_JOINT] = np.minimum(scores[CONFIDENCE], scores[MARGIN])
    return scores, counts


def checked_load(root, relative_path, manifest, hashes):
    expected = manifest[relative_path]
    if isinstance(expected, dict):
        expected = expected["sha256"]
    path = root / relative_path
    hashes[str(path)] = verify_hash(path, expected)
    return np.load(path, allow_pickle=False)


def class_matched_random_loss(y, prediction, weights, accept):
    losses = []
    for label in (0, 1):
        rows = y == label
        error = np.average(prediction[rows] != y[rows], weights=weights[rows])
        coverage = np.average(accept[rows], weights=weights[rows])
        losses.append(coverage * error + COST * (1 - coverage))
    return float(np.mean(losses))


def evaluate_config(
    engine, target, actions, bootstrap, scores, setup, saved_points,
    candidate_method=MARGIN_JOINT, comparators=LOSS_COMPARATORS,
):
    encoder, view, dataset = setup
    ids = actions["row_ids"]
    order = np.argsort(target["row_ids"])
    positions = np.searchsorted(target["row_ids"][order], ids)
    order = order[positions]
    assert len(np.unique(ids)) == len(ids) == len(target["row_ids"])
    np.testing.assert_array_equal(target["row_ids"][order], ids)
    np.testing.assert_array_equal(target["groups"][order], actions["groups"])
    np.testing.assert_array_equal(target["y"][order], actions["y"])
    y, weights, groups = (actions[k] for k in ("y", "weights", "groups"))
    np.testing.assert_array_equal(c.weights(groups), weights)
    prediction = target["prediction"][order].astype(int)
    inventory, which = np.unique(groups, return_inverse=True)
    np.testing.assert_array_equal(inventory, bootstrap["groups"])
    np.testing.assert_array_equal(actions["policy_specs_json"], bootstrap["policy_specs_json"])
    system = f"frozen__{encoder}__{view}__fixed"
    archived = {
        (spec["method"], spec["budget"]): i
        for i, spec in enumerate(map(json.loads, actions["policy_specs_json"]))
        if spec["system_id"] == system
    }
    base_fields = {"target_set": dataset, "encoder": encoder, "view": view}
    methods, acceptances, old_columns = [], [], []
    for q in engine.BUDGETS:
        for method in [*scores, RANDOM]:
            accept = (np.full(len(y), q) if method == RANDOM
                      else engine.allocation(scores[method][order], weights, q))
            if (method, q) in archived:
                old = archived[method, q]
                np.testing.assert_array_equal(prediction, actions["prediction"][old])
                np.testing.assert_allclose(accept, actions["acceptance_probability"][old], atol=TOL, rtol=0)
                old_columns.append((len(methods), old))
            acceptances.append(accept)
            methods.append((method, q))

    acceptances = np.array(acceptances)
    predictions = np.broadcast_to(prediction, acceptances.shape)
    metrics = engine.aggregate_metrics(
        y, predictions, acceptances, weights, which, np.ones((1, len(inventory)), dtype=int)
    )
    accept_all_loss = metrics[ABSOLUTE_LOSS][0, methods.index((OLD_JOINT, 1.))]
    points = []
    for i, (method, q) in enumerate(methods):
        row = {**base_fields, "method": method, "q": q}
        row.update({metric: float(metrics[metric][0, i]) for metric in REPORT_METRICS})
        loss = row[ABSOLUTE_LOSS]
        row["loss_minus_reject_all"] = loss - COST
        row["class_matched_random_loss"] = class_matched_random_loss(
            y, prediction, weights, acceptances[i]
        )
        assert abs(row["coverage"] - q) <= TOL
        if q in (0., 1.):
            expected = COST if q == 0. else accept_all_loss
            assert abs(loss - expected) <= TOL
        if method == RANDOM:
            assert abs(loss - (q * accept_all_loss + (1 - q) * COST)) <= TOL
        if (method, q) in archived:
            old_loss = saved_points[dataset, system, method, q]
            assert abs(loss - old_loss) <= TOL
        points.append(row)

    primary = [i for i, (_, q) in enumerate(methods) if q == PRIMARY_Q]
    resampled = engine.aggregate_metrics(
        y, predictions[primary], acceptances[primary], weights, which, bootstrap["draws"]
    )[ABSOLUTE_LOSS]
    for i, old in old_columns:
        if i in primary:
            np.testing.assert_allclose(
                resampled[:, primary.index(i)], bootstrap[ABSOLUTE_LOSS][:, old], atol=TOL, rtol=0
            )
    point_at_q = {points[i]["method"]: points[i] for i in primary}
    candidate = point_at_q[candidate_method]
    draws = {methods[i][0]: resampled[:, j] for j, i in enumerate(primary)}
    contrasts = []
    for baseline in comparators:
        reject = baseline == "reject_all"
        base_loss = COST if reject else point_at_q[baseline][ABSOLUTE_LOSS]
        reference_draws = COST if reject else draws[baseline]
        differences = draws[candidate_method] - reference_draws
        valid = differences[np.isfinite(differences)]
        interval = np.quantile(valid, [.025, .975])
        contrasts.append({
            **base_fields, "baseline": baseline, "candidate_loss": candidate[ABSOLUTE_LOSS],
            "baseline_loss": base_loss, "candidate_minus_baseline": candidate[ABSOLUTE_LOSS] - base_loss,
            "loss_delta_ci_2.5_pct": float(interval[0]), "loss_delta_ci_97.5_pct": float(interval[1]),
            "valid_draws": len(valid),
            "candidate_positive_coverage": candidate["positive_coverage"],
            "baseline_positive_coverage": 0. if reject else point_at_q[baseline]["positive_coverage"],
            "candidate_positive_correct_yield": candidate["positive_correct_accepted_yield"],
            "baseline_positive_correct_yield": 0. if reject else point_at_q[baseline]["positive_correct_accepted_yield"],
        })
    return points, contrasts


def main(out):
    assert all(not out.resolve().is_relative_to(Path(os.environ[k]).resolve()) for k in ("PDS_ESSENTIAL", "PDS_BACKUP"))
    v7_hashes = json_file(V7 / "artifact_manifest.json")["files"]
    features_hashes = json_file(GATE / "protocol.json")["inputs_sha256"]
    budget_script = "fixed_budget_controls/run_fixed_budget_controls.py"
    engine = load_helper(V7 / budget_script, v7_hashes[budget_script])
    hashes = {str(V7 / budget_script): v7_hashes[budget_script]}
    point_path = "fixed_budget_controls/results/point_metrics.csv"
    hashes[str(V7 / point_path)] = verify_hash(V7 / point_path, v7_hashes[point_path])
    saved_points = {
        (r["target_set"], r["system_id"], r["method"], float(r["budget"])): float(r[ABSOLUTE_LOSS])
        for r in c.readcsv(V7 / point_path)
        if r["family"] == "frozen"
    }
    point_rows, contrast_rows, bank_rows = [], [], []
    for dataset in engine.TARGETS:
        external = dataset.startswith("MTCMB")
        condition = "internal_group_split" if external else dataset
        scored = []
        for encoder in c.ENCODERS:
            for view in c.VIEWS:
                sid = f"{encoder}__{condition}__{view}"
                files_root = "PDS_Q1_strengthening_20261023"
                target_rel = f"evaluation_arrays/{encoder}__{dataset}__{view}__target.npz"
                with (
                    checked_load(GATE, f"source_reference/{sid}.npz", gate_files, hashes) as ref,
                    checked_load(GATE, f"source_arrays/{sid}__D_select.npz", gate_files, hashes) as source,
                    checked_load(GATE, target_rel, gate_files, hashes) as target,
                ):
                    features = checked_load(
                        FULL, f"{files_root}/encoder_controls/{encoder}/features_{view}.npy",
                        features_hashes, hashes
                    )
                    query_features = features
                    if external:
                        query_features = checked_load(
                            FULL, f"{files_root}/external_evaluation/{encoder}_{view}_external_features.npy",
                            features_hashes, hashes
                        )
                    scores, counts = score_target(ref, source, target, features, query_features)
                    scored.append((encoder, view, scores, GATE / target_rel))
                    bank_rows.append({
                        "target_set": dataset, "encoder": encoder, "view": view,
                        "pure_other_groups": counts[0], "pure_positive_groups": counts[1],
                        "mixed_groups_excluded": counts[2],
                        "source_select_positive_records": int(source["y"].sum()),
                        "source_select_other_records": int((source["y"] == 0).sum()),
                    })
        with (
            checked_load(
                V7, f"fixed_budget_controls/results/actions/{dataset}.npz", v7_hashes, hashes
            ) as actions,
            checked_load(
                V7, f"fixed_budget_controls/results/bootstrap_arrays/{dataset}.npz", v7_hashes, hashes
            ) as bootstrap,
        ):
            # Target labels and the historical outcome table enter only evaluation.
            for encoder, view, scores, target_path in scored:
                with np.load(target_path, allow_pickle=False) as target:
                    points, contrasts = evaluate_config(
                        engine, target, actions, bootstrap, scores, (encoder, view, dataset), saved_points
                    )
                point_rows.extend(points)
                contrast_rows.extend(contrasts)
        print(f"Verified and evaluated {dataset} (4 configurations)", flush=True)
    assert len(point_rows) == 20 * 6 * 9
    assert len(contrast_rows) == 20 * len(LOSS_COMPARATORS)
    assert len(bank_rows) == 20
    out.mkdir(parents=True, exist_ok=True)
    c.writecsv(out / "point_metrics.csv", point_rows)
    c.writecsv(out / "paired_q080.csv", contrast_rows)
    c.writecsv(out / "source_bank_counts.csv", bank_rows)
    c.writej(out / "verification.json", {
        "archive_inputs_sha256": hashes, "geometry_samples_verified": 200,
        "original_point_and_acceptance_checks": 20 * 6 * 5,
        "original_paired_bootstrap_checks": 20 * 5,
        "expected_coverage_checks": len(point_rows), "endpoint_checks": 20 * 2 * 9,
        "absolute_tolerance": TOL,
        "bootstrap_replicates": 1000, "base_classifier_refits": 0,
        "target_parameters_fitted": False,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
