"""Compare NILMFormer UKDALE checkpoint metrics without re-training.

Run from the NILMFormer repository root:
    uv run python report_nilmformer_results.py

The program reports all available numeric per-seed Test/Validation metrics,
mean +/- sample standard deviation, and writes long-form CSV files.
"""

from __future__ import annotations

import csv
from pathlib import Path
import math
import statistics

import torch

DATASET = "UKDALE"
SAMPLING_RATE = "1min"
WINDOW_SIZE = 128
SEEDS = (0, 1, 2)
APPLIANCES = ("Fridge", "Kettle", "Dishwasher", "Microwave", "WashingMachine")

# Change these folder names only if your local result_path is different.
FOLDERS = {
    "Original": "result_baseline_seeded",
    "NoInputNorm": "result_noinputnorm",
    "NoOutputDenorm": "result_nooutputdenorm",
    "NoInstanceNorm": "result_nonorm",
}
DISHWASHER_FIXED_FOLDERS = {
    "Original": "result_dishwasher_fixed_original",
    "NoInputNorm": "result_dishwasher_fixed_noinputnorm",
}

CONFIG = {
    "Original": ("ON", "ON"),
    "NoInputNorm": ("OFF", "ON"),
    "NoOutputDenorm": ("ON", "OFF"),
    "NoInstanceNorm": ("OFF", "OFF"),
}
METRIC_ORDER = (
    "MAE", "MSE", "RMSE", "TECA", "NDE", "SAE", "MR",
    "ACCURACY", "BALANCED_ACCURACY", "PRECISION", "RECALL", "F1_SCORE",
)
SPLITS = (
    ("Test", "test_metrics_timestamp"),
    ("Validation", "valid_metrics_timestamp"),
)
DETAIL_CSV = "nilmformer_metrics_by_seed.csv"
SUMMARY_CSV = "nilmformer_metrics_summary.csv"


def checkpoint_path(folder: str, appliance: str, seed: int) -> Path:
    return (
        Path(folder)
        / f"{DATASET}_{appliance}_{SAMPLING_RATE}"
        / str(WINDOW_SIZE)
        / f"NILMFormer_{seed}.pt"
    )


def folder_and_status(appliance: str, variant: str) -> tuple[str, str]:
    if appliance != "Dishwasher":
        return FOLDERS[variant], "NORMAL"

    fixed = DISHWASHER_FIXED_FOLDERS[variant]
    n_fixed = sum(checkpoint_path(fixed, appliance, seed).exists() for seed in SEEDS)
    if n_fixed == len(SEEDS):
        return fixed, "FIXED_LABELS"
    if n_fixed > 0:
        return fixed, "FIXED_LABELS_INCOMPLETE"
    # These earlier Dishwasher checkpoints used House 2 targets that were all zero.
    return FOLDERS[variant], "INVALID_OLD_DISHWASHER_LABELS"


def number(value):
    """Accept Python / NumPy scalar numbers; skip tensors and arrays."""
    if hasattr(value, "item"):
        try:
            value = value.item()
        except (ValueError, TypeError, RuntimeError):
            return None
    if isinstance(value, bool):
        return None
    try:
        x = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return x if math.isfinite(x) else None


def ordered_keys(metrics: dict) -> list[str]:
    return [m for m in METRIC_ORDER if m in metrics] + sorted(
        m for m in metrics if m not in METRIC_ORDER
    )


def fmt(value):
    return "N/A" if value is None else f"{value:.3f}"


def write_csv(path: str, rows: list[dict], columns: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    detail_rows: list[dict] = []
    summary_rows: list[dict] = []
    mean_mae: dict[tuple[str, str], float] = {}
    invalid_sections: list[str] = []
    missing_count = 0

    print(f"NILMFormer checkpoint comparison | {DATASET} | {SAMPLING_RATE} | window {WINDOW_SIZE}")
    print("Only existing .pt checkpoints are read; no training is performed.")
    print("Mean +/- SD uses sample standard deviation (ddof=1).\n")

    for appliance in APPLIANCES:
        variants = ("Original", "NoInputNorm", "NoOutputDenorm", "NoInstanceNorm") if appliance == "Fridge" else ("Original", "NoInputNorm")
        print("\n" + "=" * 78)
        print(f"APPLIANCE: {appliance}")
        print("=" * 78)

        for variant in variants:
            folder, quality = folder_and_status(appliance, variant)
            z_norm, proj_stats = CONFIG[variant]
            title = f"{variant} [ZNorm={z_norm}; ProjStats={proj_stats}]"
            print(f"\n--- {title} ---")
            print(f"Folder: {folder}/")
            if quality.startswith("INVALID"):
                print("!!! WARNING: OLD DISHWASHER DATA: House 2 true labels were ALL ZERO.")
                print("!!! Metrics shown for record-keeping ONLY, not valid for comparing disaggregation.")
                invalid_sections.append(title)
            elif quality == "FIXED_LABELS_INCOMPLETE":
                print("! Corrected Dishwasher run is incomplete: absent seeds will NOT be replaced by old checkpoints.")

            by_split: dict[str, dict[str, list[float]]] = {s[0]: {} for s in SPLITS}
            for seed in SEEDS:
                path = checkpoint_path(folder, appliance, seed)
                print(f"\n  Seed {seed}:")
                if not path.is_file():
                    missing_count += 1
                    print(f"    [MISSING] {path}")
                    continue
                try:
                    # Read only checkpoints generated locally / from a trusted source.
                    ckpt = torch.load(path, map_location="cpu", weights_only=False)
                except Exception as exc:
                    missing_count += 1
                    print(f"    [FAILED TO LOAD] {type(exc).__name__}: {exc}")
                    continue

                epoch = number(ckpt.get("epoch_best_loss"))
                best_epoch = int(epoch) + 1 if epoch is not None else None
                print(f"    Best epoch: {best_epoch if best_epoch is not None else 'N/A'}")
                loss = number(ckpt.get("value_best_loss"))
                if loss is not None:
                    print(f"    Best validation loss: {loss:.8g}")

                for split_name, field in SPLITS:
                    raw_metrics = ckpt.get(field)
                    if not isinstance(raw_metrics, dict):
                        print(f"    {split_name}: [NO METRICS] key={field}")
                        continue
                    metrics = {str(k): number(v) for k, v in raw_metrics.items()}
                    print(f"    {split_name} metrics:")
                    for key in ordered_keys(metrics):
                        value = metrics[key]
                        print(f"      {key:<22} {fmt(value):>10}")
                        if value is None:
                            continue
                        by_split[split_name].setdefault(key, []).append(value)
                        detail_rows.append({
                            "appliance": appliance, "variant": variant,
                            "z_norm": z_norm, "proj_stats": proj_stats,
                            "data_quality": quality, "seed": seed,
                            "best_epoch": best_epoch if best_epoch is not None else "",
                            "split": split_name, "metric": key,
                            "value": value, "checkpoint": str(path),
                        })

            print("\n  === Three-seed summaries ===")
            for split_name, metric_groups in by_split.items():
                print(f"  {split_name}:")
                if not metric_groups:
                    print("    [No valid results]")
                for key in ordered_keys(metric_groups):
                    values = metric_groups[key]
                    avg = statistics.mean(values)
                    sd = statistics.stdev(values) if len(values) > 1 else None
                    sd_str = f" +/- {sd:.3f}" if sd is not None else " (SD N/A)"
                    print(f"    {key:<22} {avg:.3f}{sd_str}  [n={len(values)}]")
                    summary_rows.append({
                        "appliance": appliance, "variant": variant,
                        "z_norm": z_norm, "proj_stats": proj_stats,
                        "data_quality": quality, "split": split_name,
                        "metric": key, "n": len(values),
                        "mean": avg, "sample_sd": sd if sd is not None else "",
                    })
                    if split_name == "Test" and key == "MAE" and len(values) == len(SEEDS) and not quality.startswith("INVALID"):
                        mean_mae[(appliance, variant)] = avg

    print("\n" + "=" * 78)
    print("COMPACT TEST MAE SUMMARY (three seeds; lower is better)")
    print("=" * 78)
    for appliance in APPLIANCES:
        print(f"{appliance}:")
        variants = ("Original", "NoInputNorm", "NoOutputDenorm", "NoInstanceNorm") if appliance == "Fridge" else ("Original", "NoInputNorm")
        for variant in variants:
            x = mean_mae.get((appliance, variant))
            print(f"  {variant:<20}: {fmt(x)} W" + (" [OLD DISHWASHER METRICS EXCLUDED]" if x is None and appliance == "Dishwasher" else ""))
        baseline = mean_mae.get((appliance, "Original"))
        modified = mean_mae.get((appliance, "NoInputNorm"))
        if baseline is not None and modified is not None and baseline != 0:
            print(f"  NoInputNorm improvement vs Original: {(baseline-modified)/baseline*100:+.2f}%")

    write_csv(DETAIL_CSV, detail_rows, [
        "appliance", "variant", "z_norm", "proj_stats", "data_quality", "seed",
        "best_epoch", "split", "metric", "value", "checkpoint",
    ])
    write_csv(SUMMARY_CSV, summary_rows, [
        "appliance", "variant", "z_norm", "proj_stats", "data_quality",
        "split", "metric", "n", "mean", "sample_sd",
    ])
    print(f"\nSaved: {DETAIL_CSV} ({len(detail_rows)} metric rows)")
    print(f"Saved: {SUMMARY_CSV} ({len(summary_rows)} summary rows)")
    if missing_count:
        print(f"NOTE: {missing_count} checkpoint(s) were missing or unreadable; check 'n' in summaries.")
    if invalid_sections:
        print("WARNING: Old Dishwasher metrics were printed but excluded from compact comparison.")
        print("Re-train corrected Dishwasher experiments in result_dishwasher_fixed_* folders.")


if __name__ == "__main__":
    main()
