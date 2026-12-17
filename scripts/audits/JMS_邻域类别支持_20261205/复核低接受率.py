"""Describe the low-acceptance exception selected after viewing the point results."""

import numpy as np

import run as r

target = "holdout_vertigo_records"
sid = f"mmbert__{target}__exam"
manifest = r.json_file(r.V7 / "artifact_manifest.json")["files"]
engine_path = "fixed_budget_controls/run_fixed_budget_controls.py"
engine = r.load_helper(r.V7 / engine_path, manifest[engine_path])
features = np.load(
    r.FULL / "PDS_Q1_strengthening_20261023/encoder_controls/mmbert/features_exam.npy",
    allow_pickle=False,
)
with (
    np.load(r.GATE / f"source_reference/{sid}.npz", allow_pickle=False) as reference,
    np.load(r.GATE / f"source_arrays/{sid}__D_select.npz", allow_pickle=False) as source,
    np.load(r.GATE / f"evaluation_arrays/{sid}__target.npz", allow_pickle=False) as query,
    np.load(r.BUDGET / f"results/actions/{target}.npz", allow_pickle=False) as actions,
    np.load(r.BUDGET / f"results/bootstrap_arrays/{target}.npz", allow_pickle=False) as bootstrap,
):
    scores, _ = r.score_target(reference, source, query, features, features)
    indices = {row: i for i, row in enumerate(query["row_ids"])}
    order = np.array([indices[row] for row in actions["row_ids"]])
    y, weights, groups = (actions[k] for k in ("y", "weights", "groups"))
    np.testing.assert_array_equal(query["y"][order], y)
    np.testing.assert_array_equal(query["groups"][order], groups)
    inventory, which = np.unique(groups, return_inverse=True)
    np.testing.assert_array_equal(inventory, bootstrap["groups"])
    methods = [r.RATIO, r.RATIO_JOINT, r.OLD_JOINT]
    accept = np.array([engine.allocation(scores[m][order], weights, .2) for m in methods])
    prediction = query["prediction"][order]
    predictions = np.broadcast_to(prediction, accept.shape)
    arguments = (y, predictions, accept, weights, which)
    point = engine.aggregate_metrics(*arguments, np.ones((1, len(inventory)), dtype=int))
    boot = engine.aggregate_metrics(*arguments, bootstrap["draws"])[r.ABSOLUTE_LOSS]

records = []
for i, method in enumerate(methods):
    compare_reject = boot[:, i] - r.COST
    compare_old = boot[:, i] - boot[:, methods.index(r.OLD_JOINT)]
    records.append({
        "target_set": target, "encoder": "mmbert", "view": "exam",
        "q": .2, "lambda": r.COST, "method": method,
        **{metric: float(point[metric][0, i]) for metric in r.REPORT_METRICS},
        "class_matched_random_loss": r.class_matched_random_loss(y, prediction, weights, accept[i]),
        "descriptive_ci_vs_reject_all": np.nanquantile(compare_reject, [.025, .975]).tolist(),
        "descriptive_ci_vs_original_joint": np.nanquantile(compare_old, [.025, .975]).tolist(),
        "valid_replicates": int(np.isfinite(compare_reject).sum()),
    })
r.c.writej(r.Path(__file__).parent / "结果/low_q_posthoc.json", records)
