"""NILMFormer EDA 01: duration and power stability on valid model windows.
Run from the repository root: uv run -m scripts.eda01_appliance_features
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.helpers.preprocessing import UKDALE_DataBuilder

APPLIANCES = ["Fridge", "Microwave", "Kettle", "WashingMachine", "Dishwasher"]
WINDOW = 128
FREQ = "1min"
STEP = pd.Timedelta(FREQ)


def cv(values):
    if len(values) == 0 or values.mean() <= 0:
        return np.nan
    return float(values.std(ddof=0) / values.mean())


def events(mask, power, starts, appliance, house, definition):
    """Return complete on-runs; never connect across missing windows."""
    flat_mask = mask.ravel()
    flat_power = power.ravel()
    block_start = np.r_[0, np.flatnonzero((starts[1:] - starts[:-1]) != WINDOW * STEP) + 1]
    boundaries = np.r_[block_start * WINDOW, flat_mask.size]
    rows = []
    censored = 0
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        edges = np.diff(np.r_[False, flat_mask[lo:hi], False].astype(np.int8))
        for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            # Cannot tell whether these runs started/ended outside the observed block.
            if a == 0 or b == hi - lo:
                censored += 1
                continue
            i, j = lo + a, lo + b
            p = flat_power[i:j]
            rows.append({
                "appliance": appliance,
                "house": house,
                "definition": definition,
                "start_time": starts[i // WINDOW] + (i % WINDOW) * STEP,
                "duration_min": (j - i) * STEP.total_seconds() / 60,
                "mean_power_w": p.mean(),
                "cv": cv(p),
            })
    return rows, censored


def median_of(rows, field):
    vals = [r[field] for r in rows if np.isfinite(r[field])]
    return float(np.median(vals)) if vals else np.nan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--house", type=int, default=2, choices=range(1, 6))
    parser.add_argument("--out", type=Path, default=None, help="Optional separate output directory")
    args = parser.parse_args()
    house = args.house
    root = Path(__file__).resolve().parents[1]
    with (root / "configs/datasets.yaml").open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["UKDALE"]
    data_path = root / "data/UKDALE"
    labels_path = data_path / f"House{house}" / "labels.dat"
    if not labels_path.is_file():
        raise FileNotFoundError(labels_path)
    labels = pd.read_csv(labels_path, sep=r"\s+", header=None, names=["id", "name"])
    # Match the alias normalization already used in UKDALE_DataBuilder.
    labels["name"] = labels["name"].str.strip().replace({"dish_washer": "dishwasher"})
    out = args.out or root / "eda_results" / f"exp01_house{house}"
    out.mkdir(parents=True, exist_ok=True)

    summary, all_events, inventory = [], [], []
    fig, axes = plt.subplots(len(APPLIANCES), 1, figsize=(11, 12), sharex=True)
    for app, ax in zip(APPLIANCES, axes):
        key = cfg[app]["app"]
        channels = labels.loc[labels["name"] == key, "id"].tolist()
        inventory.append({"appliance": app, "local_label": key,
                          "matching_channels": ";".join(map(str, channels)),
                          "n_matching_channels": len(channels)})
        print(f"{app}: label={key}, channels={channels}", flush=True)
        ax.set_title(app, loc="left")
        ax.set_ylabel("Power (W)")
        if not channels:
            print("  SKIP: label not found; inspect local mapping.", flush=True)
            ax.text(.5, .5, "No matching label", transform=ax.transAxes, ha="center")
            continue
        if len(channels) > 1:
            print("  WARNING: multiple labels; upstream builder uses the first.", flush=True)
        builder = UKDALE_DataBuilder(data_path=str(data_path) + "/", mask_app=key,
                                     sampling_rate=FREQ, window_size=WINDOW)
        data, dates = builder.get_nilm_dataset(house_indicies=[house])
        if data.ndim != 4 or not len(data):
            print("  SKIP: no valid windows.", flush=True)
            ax.text(.5, .5, "No valid windows", transform=ax.transAxes, ha="center")
            continue
        if data.shape[1:] != (2, 2, WINDOW):
            raise ValueError(f"Unexpected dataset shape for {app}: {data.shape}")
        starts = pd.DatetimeIndex(pd.to_datetime(dates["start_date"]))
        order = np.argsort(starts.asi8)
        starts = starts[order]
        if starts.hasnans or starts.has_duplicates:
            raise ValueError(f"Invalid or duplicate window starts for {app}")
        power = data[order, 1, 0, :]
        status = data[order, 1, 1, :] > 0
        if not np.isfinite(power).all():
            raise ValueError(f"Nonfinite power in valid windows: {app}")
        threshold = builder.appliance_param[key]["min_threshold"]
        # Different from upstream filtered labels computed before 1-min resampling.
        # This is a simple amplitude-based sensitivity check, not new ground truth.
        power_active = power >= threshold
        ev, cens = events(status, power, starts, app, house, "builder_status")
        pev, pcens = events(power_active, power, starts, app, house, "1min_power_threshold")
        all_events.extend(ev + pev)
        on = power[status]
        high = power[power_active]
        counts = status.sum(axis=1)
        summary.append({
            "appliance": app, "house": house, "n_valid_windows": len(power),
            "valid_minutes": power.size,
            "status_on_duty_pct": 100 * status.mean(),
            "active_window_pct": 100 * (counts > 0).mean(),
            "n_complete_status_runs": len(ev), "n_censored_status_runs": cens,
            "median_status_duration_min": median_of(ev, "duration_min"),
            "mean_status_duration_min": np.mean([r["duration_min"] for r in ev]) if ev else np.nan,
            "mean_status_on_power_w": on.mean() if on.size else np.nan,
            "p99_status_on_power_w": np.quantile(on, .99) if on.size else np.nan,
            "status_on_power_cv": cv(on),
            "median_within_status_run_cv": median_of(ev, "cv"),
            "min_threshold_w": threshold,
            "threshold_on_duty_pct": 100 * power_active.mean(),
            "n_complete_threshold_runs": len(pev), "n_censored_threshold_runs": pcens,
            "median_threshold_duration_min": median_of(pev, "duration_min"),
            "threshold_on_power_cv": cv(high),
            "median_within_threshold_run_cv": median_of(pev, "cv"),
        })
        # Reproducible descriptive example: among active windows, choose nearest
        # to the median number of labelled-on minutes (earliest on ties).
        active = np.flatnonzero(counts > 0)
        if active.size:
            i = active[np.argmin(np.abs(counts[active] - np.median(counts[active])))]
        else:
            i = 0
        ax.step(np.arange(WINDOW), power[i], where="post", label="Appliance power")
        ax.fill_between(np.arange(WINDOW), 0, 1, where=status[i], step="post",
                        transform=ax.get_xaxis_transform(), alpha=.12,
                        label="Builder ON label")
        ax.set_xlim(0, WINDOW)
        ax.set_ylim(bottom=0)
        ax.set_title(f"{app} | {starts[i]} | ON: {counts[i]}/{WINDOW} min", loc="left", fontsize=10)
        ax.legend(loc="upper right", fontsize=8)
        print(f"  windows={len(power)}, complete ON runs={len(ev)}, "
              f"duty={100 * status.mean():.2f}%, CV={cv(on):.3f}", flush=True)
        del data, dates, power, status, power_active, on, high

    axes[-1].set_xlabel("Minute within model window")
    fig.tight_layout()
    fig.savefig(out / "01_power_waveforms.png", dpi=180)
    plt.close(fig)

    pd.DataFrame(inventory).to_csv(out / "label_inventory.csv", index=False, encoding="utf-8-sig")
    if not summary:
        raise RuntimeError(f"No data analyzed. See {out / 'label_inventory.csv'}")
    s = pd.DataFrame(summary)
    s.to_csv(out / "appliance_features.csv", index=False, encoding="utf-8-sig")
    e = pd.DataFrame(all_events, columns=["appliance", "house", "definition", "start_time", "duration_min", "mean_power_w", "cv"])
    e.to_csv(out / "activation_runs.csv", index=False, encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    groups, names = [], []
    for app in APPLIANCES:
        vals = e.loc[(e.appliance == app) & (e.definition == "builder_status"), "duration_min"].to_numpy()
        if len(vals):
            groups.append(vals)
            names.append(app)
    if groups:
        ax.boxplot(groups, showfliers=False)
        ax.set_xticks(np.arange(1, len(names) + 1), labels=names, rotation=15)
        ax.set_yscale("log")
    else:
        ax.text(.5, .5, "No complete labelled ON runs", transform=ax.transAxes, ha="center")
    ax.set_ylabel("Complete labelled ON run (min)")
    ax.set_title(f"House {house}: activation duration (log scale; outliers hidden)")
    fig.tight_layout()
    fig.savefig(out / "02_activation_durations.png", dpi=180)
    plt.close(fig)
    cols = ["appliance", "n_valid_windows", "status_on_duty_pct", "median_status_duration_min",
            "mean_status_on_power_w", "status_on_power_cv", "median_within_status_run_cv"]
    print("\n", s[cols].round(3).to_string(index=False))
    print(f"\nSaved results to: {out}")


if __name__ == "__main__":
    main()
