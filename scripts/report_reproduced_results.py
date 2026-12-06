"""Summarize newly reproduced runs without overwriting the submitted CSVs."""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", type=Path, default=Path("result_reproduction"))
    args = parser.parse_args()
    import report_nilmformer_results as report
    root = args.result_root.resolve()
    original_cwd = Path.cwd()
    if root == original_cwd.resolve():
        parser.error("Use a separate results directory to protect the submitted CSVs.")
    missing = []
    for appliance in report.APPLIANCES:
        variants = tuple(report.FOLDERS) if appliance == "Fridge" else ("Original", "NoInputNorm")
        for variant in variants:
            folder = (report.DISHWASHER_FIXED_FOLDERS if appliance == "Dishwasher" else report.FOLDERS)[variant]
            for seed in report.SEEDS:
                path = root / report.checkpoint_path(folder, appliance, seed)
                if not path.is_file():
                    missing.append(path)
    if missing:
        print("Missing checkpoints (no CSV written):")
        for path in missing:
            print(path)
        raise SystemExit(f"Expected all 36 report runs; {len(missing)} missing.")
    try:
        os.chdir(root)
        report.main()
        with open(report.SUMMARY_CSV, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        good = {(r["appliance"], r["variant"], r["split"], r["metric"]) for r in rows
                if int(r["n"]) == 3 and not r["data_quality"].startswith("INVALID")}
        expected = {(a, v, split, metric) for a in report.APPLIANCES
                    for v in (tuple(report.FOLDERS) if a == "Fridge" else ("Original", "NoInputNorm"))
                    for split in ("Test", "Validation") for metric in ("MAE", "MR")}
        if expected - good:
            raise SystemExit(f"CSV written, but {len(expected - good)} expected three-seed MAE/MR groups are incomplete. Inspect checkpoint errors.")
        print(f"Reproduced CSV files saved under {root}")
    finally:
        os.chdir(original_cwd)


if __name__ == "__main__":
    main()
