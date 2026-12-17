"""Regenerate Experiment C from the public tables, using the archived calculation."""
import argparse
import csv
from math import isclose
import os
from pathlib import Path
import runpy
from shutil import copyfile
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs"
NAME = "expC_40configs_three_regimes.csv"


def compare(a, b):
    if a == b:
        return True
    try:
        return isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-10)
    except ValueError:
        return False


def main():
    if not __debug__:
        raise SystemExit("Please run without -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", type=Path, help="Optional new CSV outside the repository")
    args = parser.parse_args()
    if args.save and args.save.resolve().is_relative_to(ROOT):
        parser.error("Choose a new file outside the repository.")
    with TemporaryDirectory(prefix="pds-regimes-") as work:
        # This temporary layout matches the original analysis paths. Experiment C
        # uses numeric weights and class assignments, never the original label names.
        stage = Path(work) / "CNS_Figure_Reconstruction_Pack/02_Source_Data_CSVs"
        stage.mkdir(parents=True)
        source = Path(work) / "_source_data"
        source.mkdir()
        copyfile(TABLES / "stage2/point_metrics.csv", stage / "stage2_point_metrics.csv")
        copyfile(TABLES / "sensitivity/class_matched_40configs.csv", source / "class_matched_40configs.csv")
        with (stage / "stage2_exact_original_name_point_metrics.csv").open(
                "w", encoding="utf8", newline="") as out:
            writer = csv.writer(out)
            for n, part in enumerate(sorted((TABLES / "stage2/strata").glob("*.csv"))):
                with part.open(encoding="utf8", newline="") as f:
                    rows = csv.reader(f)
                    header = next(rows)
                    if n == 0:
                        writer.writerow(header)
                    writer.writerows(rows)
        os.environ["PDS_PROJECT"] = work
        os.environ["PDS_RESULTS"] = work
        module = runpy.run_path(str(ROOT / "scripts/extensions/run_exp_B_and_C.py"))
        module["run_experiment_C"]()
        with (Path(work) / NAME).open(encoding="utf-8-sig") as f:
            actual = list(csv.DictReader(f))
        with (TABLES / "extensions" / NAME).open(encoding="utf8") as f:
            expected = list(csv.DictReader(f))
        assert len(actual) == len(expected) == 40
        for i, (x, y) in enumerate(zip(actual, expected)):
            assert x.keys() == y.keys()
            for k in x:
                assert compare(x[k], y[k]), (i, k, x[k], y[k])
        if args.save:
            with args.save.open("xb") as out:
                out.write((Path(work) / NAME).read_bytes())
        print("All 40 configurations match the released reference table.")


if __name__ == "__main__":
    main()
