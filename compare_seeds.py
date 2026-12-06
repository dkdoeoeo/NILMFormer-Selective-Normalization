
from pathlib import Path
from statistics import mean, stdev
import torch

folder = Path("result/UKDALE_WashingMachine_1min/128")

files = {
    0: "NILMFormer_0_50epochs.pt",
    1: "NILMFormer_1.pt",
    2: "NILMFormer_2.pt",
}

results = []

for seed, filename in files.items():
    path = folder / filename

    if not path.exists():
        print(f"找不到檔案: {path}")
        continue

    data = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    metrics = data["test_metrics_timestamp"]

    mae = float(metrics["MAE"])
    mr = float(metrics["MR"])
    best_epoch = int(data["epoch_best_loss"]) + 1

    results.append((seed, best_epoch, mae, mr))

    print(f"\n===== Seed {seed} =====")
    print(f"Best epoch: {best_epoch}")
    print(f"MAE: {mae:.3f} W")
    print(f"MR: {mr:.3f}")

if len(results) == 3:
    maes = [r[2] for r in results]
    mrs = [r[3] for r in results]

    avg_mae = mean(maes)
    avg_mr = mean(mrs)

    print("\n===== Three Seeds Average =====")
    print(f"Average MAE: {avg_mae:.3f} W")
    print(f"Average MR: {avg_mr:.3f}")
    print(f"MAE standard deviation: {stdev(maes):.3f}")
    print(f"MR standard deviation: {stdev(mrs):.3f}")

    print("\n===== Paper Comparison =====")
    print("Paper MAE: 12.400 W")
    print("Paper MR: 0.247")
    print(f"MAE difference: {avg_mae - 12.4:+.3f} W")
    print(f"MR difference: {avg_mr - 0.247:+.3f}")
