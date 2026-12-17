"""Compute the retrospective fixed-classifier loss floor without fitting a policy."""

import argparse
import json
from pathlib import Path
import os

from benefit import r, source_benefit

import numpy as np
from scipy.optimize import linprog


def main(out):
    assert all(not out.resolve().is_relative_to(Path(os.environ[k]).resolve()) for k in ("PDS_ESSENTIAL", "PDS_BACKUP"))
    out.mkdir(parents=True, exist_ok=True)
    manifest = r.json_file(r.V7 / "artifact_manifest.json")["files"]
    engine_rel = "fixed_budget_controls/run_fixed_budget_controls.py"
    engine = r.load_helper(r.V7 / engine_rel, manifest[engine_rel])
    points = []
    for dataset in engine.TARGETS:
        action_rel = f"fixed_budget_controls/results/actions/{dataset}.npz"
        with r.checked_load(r.V7, action_rel, manifest, {}) as archived:
            y, weights = archived["y"], archived["weights"]
            for i, spec in enumerate(map(json.loads, archived["policy_specs_json"])):
                if (spec["family"], spec["method"], spec["budget"]) != ("frozen", r.OLD_JOINT, .8):
                    continue
                prediction = archived["prediction"][i]
                gain, prevalence = source_benefit(y, prediction, weights, r.COST)
                # With known losses, a cell is defined by recorded class and prediction error.
                cells = 2 * y + (prediction != y)
                cell_mass = np.bincount(cells, weights=weights, minlength=4) / weights.sum()
                unit_loss = (np.tile([0., 1.], 2) - r.COST) / (2 * np.repeat(prevalence, 2))
                for q in engine.BUDGETS:
                    accept = engine.allocation(gain, weights, q)
                    floor = r.COST - np.average(accept * gain, weights=weights)
                    lp = linprog(unit_loss, A_eq=np.ones((1, 4)), b_eq=[q],
                                 bounds=list(zip(np.zeros(4), cell_mass)), method="highs")
                    assert lp.success, lp.message
                    np.testing.assert_allclose(floor, r.COST + lp.fun, atol=r.TOL, rtol=0)
                    points.append({
                        "target_set": dataset, "encoder": spec["encoder"], "view": spec["view"],
                        "q": q, "balanced_loss_floor": float(floor),
                        "floor_minus_reject_all": float(floor - r.COST),
                    })
    assert len(points) == 20 * 6
    r.c.writecsv(out / "fixed_classifier_floor.csv", points)
    print("PASS: greedy allocation and four-cell linear programming agree at all 120 points")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
