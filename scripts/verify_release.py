"""Check the released data, cohort membership, scores and published contrasts offline.
Run with Python 3.10+ from any working directory. No raw records or model weights needed.
"""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DATA = ROOT / "data"
if not __debug__:
    raise SystemExit("Run without -O so all validation checks execute.")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def close(a, b):
    assert isclose(float(a), float(b), rel_tol=0, abs_tol=1e-10), (a, b)


def verify_hashes():
    manifest = (ROOT / "checksums/SHA256SUMS.txt").read_text(encoding="utf8")
    seen = set()
    expected = {f.relative_to(ROOT).as_posix() for d in (DATA, OUT)
                for f in d.rglob("*") if f.is_file() and f.name != "README.md"}
    for row in manifest.splitlines():
        digest, name = row.split("  ", 1)
        assert name in expected and name not in seen, name
        assert sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
        seen.add(name)
    assert seen == expected, seen ^ expected
    print(f"Verified SHA-256 for all {len(seen)} released data and output files.")


def check_cohort():
    primary = read(DATA / "tcm_sd_index.csv")
    external = read(DATA / "mtcmb_index.csv")
    assert (len(primary), sum(int(r["target"]) for r in primary)) == (5184, 2180)
    assert (len(external), sum(int(r["target"]) for r in external)) == (100, 17)
    labels = {r["row_id"]: r["target"] for r in primary + external}
    groups = {r["row_id"]: r["dependence_group"] for r in read(DATA / "dependence_groups.csv")}
    assert len(groups) == len(labels) == 5284 and labels.keys() == groups.keys()
    assert len({groups[r["row_id"]] for r in primary}) == 4359
    assert len({groups[r["row_id"]] for r in external}) == 100
    split = {}
    for r in read(DATA / "partition_manifest.csv"):
        rid = r["row_id"]
        assert groups[rid] == r["dependence_group"] and labels[rid] == r["target"]
        key = (r["condition"], groups[rid])
        assert split.setdefault(key, r["split"]) == r["split"]
    gate = read(DATA / "gate_split.csv")
    keys = {(r["condition"], r["dependence_group"]) for r in gate}
    assert len(gate) == len(keys) == 1212
    assert keys == {k for k, v in split.items() if v in ("D_select", "D_gate")}
    for condition, group in keys:
        digest = sha256(("20261024|gate-split|" + group).encode()).hexdigest()
        assert split[condition, group] == ("D_select", "D_gate")[int(digest[:16], 16) % 2]
    for r in gate:
        g = r["dependence_group"]
        assert r["gate_sha256"] == sha256(("20261024|gate-split|" + g).encode()).hexdigest()
        assert r["split"] == split[r["condition"], g]
    bags = defaultdict(dict)
    targets = defaultdict(set)
    for r in read(DATA / "bng070_inventory.csv"):
        rid, g = r["row_id"], r["dependence_group"]
        assert labels[rid] == r["target"] and groups[rid] == g
        key = (r["held_code"], r["seed"], r["arm"])
        assert bags[key].setdefault(g, r["split"]) == r["split"]
        if r["split"] == "target":
            targets[key].add(rid)
    assert len(bags) == 12
    for key, roles in bags.items():
        assert Counter(roles.values()) == {"train": 160, "D_select": 40, "D_gate": 40, "target": 200}
        assert targets[key] == targets[key[0], key[1], "seen"]
    print("Cohorts, groups, hash assignments and Stage 1 inventories verified.")
    return groups, labels, targets


def check_stage1(groups, labels, targets):
    scores = defaultdict(list)
    for r in read(OUT / "stage1/target_scores.csv"):
        rid = r["row_id"]
        assert groups[rid] == r["dependence_group"] and labels[rid] == r["target"]
        assert int(r["prediction"]) == int(float(r["score"]) >= float(r["threshold"]))
        scores[r["case_id"]].append(r)
    metrics = read(OUT / "stage1/target_metrics.csv")
    assert len(scores) == len(metrics) == 48
    for m in metrics:
        rows = scores[m["case_id"]]
        assert len(rows) == int(m["target_records"])
        assert {r["row_id"] for r in rows} == targets[m["held_code"], m["seed"], m["arm"]]
        sizes = Counter(r["dependence_group"] for r in rows)
        assert len(sizes) == 200
        # Use group-total-one weights. A tied score receives half concordance.
        total, wrong = [0.0, 0.0], [0.0, 0.0]
        bins = defaultdict(lambda: [0.0, 0.0])
        for r in rows:
            y = int(r["target"])
            weight = 1 / sizes[r["dependence_group"]]
            total[y] += weight
            wrong[y] += weight * (int(r["prediction"]) != y)
            bins[float(r["score"])][y] += weight
        pairs, previous = 0.0, 0.0
        for score in sorted(bins):
            neg, pos = bins[score]
            pairs += pos * (previous + neg / 2)
            previous += neg
        close(m["AUROC"], pairs / (total[0] * total[1]))
        close(m["BER"], 0.5 * sum(w / n for w, n in zip(wrong, total)))
    print("Recomputed AUROC and balanced error rate in 48 Stage 1 models.")


def key(r):
    return tuple(r[k] for k in ("target_set", "family", "encoder", "view", "training_seed"))


def check_stage2():
    grid = read(OUT / "stage2/point_metrics.csv")
    assert len(grid) == 1500
    assert Counter(float(r["budget"]) for r in grid) == dict.fromkeys([0, .2, .4, .6, .8, 1], 250)
    relevant = [r for r in grid if r["target_set"] != "internal_group_split"
                and r["method"] != "uniform_random_expectation" and 0 < float(r["budget"]) < 1]
    assert len(relevant) == 640
    def axis(r):
        return key(r) + (r["method"], float(r["budget"]))
    hits = {axis(r): float(r["balanced_loss_0.25"]) for r in relevant
            if float(r["balanced_loss_0.25"]) < .25 - 1e-12}
    reported = read(OUT / "exception_audit/all_exceptions.csv")
    assert len(reported) == len(hits) == 11
    for r in reported:
        close(hits[axis(r)], r["balanced_loss_0.25"])
        close(hits[axis(r)] - .25, r["delta_vs_reject_all"])
    by_axis = {axis(r): r for r in grid}
    decomposition = read(OUT / "sensitivity/class_matched_all_budgets.csv")
    assert len(decomposition) == len(by_axis)
    for r in decomposition:
        close(r["actual_loss"], by_axis[axis(r)]["balanced_loss_0.25"])
        close(float(r["class_allocation_gain"]) + float(r["within_class_ordering_gain"]),
              float(r["global_random_loss"]) - float(r["actual_loss"]))
    regimes = Counter()
    for r in read(OUT / "extensions/expC_40configs_three_regimes.csv"):
        v = float(r["joint_loss_025"])
        close(by_axis[key(r) + ("joint_min_rank", .8)]["balanced_loss_0.25"], v)
        assert v >= .25
        # Exact optimum of the four-cell linear program by increasing marginal cost.
        w1, w0, err1, err0 = (float(r[k]) for k in ("W1", "W0", "E1", "E0"))
        cells = [(slope / (2 * w), cap * w) for w, e in ((w1, err1), (w0, err0))
                 for slope, cap in ((-.25, 1 - e), (.75, e))]
        remain, floor = .8 * (w1 + w0), .25
        for cost, cap in sorted(cells):
            take = min(remain, cap)
            floor += cost * take
            remain -= take
        close(floor, r["L_floor_overall_q80"])
        a, b = float(r["a1_realized"]), float(r["a0_realized"])
        bound = (max(0, err1 + a - 1) + max(0, err0 + b - 1) + .25 * (2 - a - b)) / 2
        close(bound, r["L_min_realized_alloc"])
        label = "R1" if floor > .25 + 1e-12 else "R2" if bound > .25 + 1e-12 else "R3"
        assert r["failure_regime"].startswith(label)
        regimes[label] += 1
    assert regimes == {"R1": 14, "R2": 14, "R3": 12}
    print("Stage 2 grids, 11 exceptions, additive decomposition and 14/14/12 bounds verified.")


def check_stage3():
    equal = read(OUT / "extensions/expB_equal_coverage_30pairs.csv")
    assert Counter(float(r["q"]) for r in equal) == dict.fromkeys([.2, .4, .6, .8], 60)
    for r in equal:
        close(float(r["finetuned_loss"]) - float(r["frozen_loss"]), r["delta_loss_ft_minus_fr"])
    rows = read(OUT / "extensions/expB_cross_coverage_shapley_30pairs.csv")
    gate = {(r["dataset"], r["view"], r["training_seed"]): r
            for r in read(OUT / "stage3/geometry_paired_comparisons.csv")
            if r["policy_id"] == "joint_min_rank|cost:0.25"}
    assert len(rows) == len(gate) == 30 and sum(r["is_shifted"] == "True" for r in rows) == 24
    for r in rows:
        g = gate[r["target_set"], r["view"], r["training_seed"]]
        close(g["paired_delta_balanced_loss_0.25"], r["delta_gate_total"])
        ff, tt, ft, tf = (float(r[k]) for k in
                          ("L_fr_at_qfr", "L_ft_at_qft", "L_ft_at_qfr", "L_fr_at_qft"))
        close(((ft - ff) + (tt - tf)) / 2, r["d_rank_shapley"])
        close(((tf - ff) + (tt - ft)) / 2, r["d_cov_shapley"])
        close(tt - ff, r["d_total_grid"])
    print("Stage 3 matched coverage and 30 two-factor Shapley contrasts verified.")


if __name__ == "__main__":
    verify_hashes()
    check_stage1(*check_cohort())
    check_stage2()
    check_stage3()
