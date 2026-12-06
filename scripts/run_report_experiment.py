"""Course-project entry point for the exact four historical NILMFormer variants.

Keeps the original training pipeline and model source files intact. Run with
python -m scripts.run_report_experiment from the repository root.
"""
from __future__ import annotations

import argparse
import importlib
import logging
from pathlib import Path

import yaml

APPLIANCES = ("Fridge", "Microwave", "Kettle", "WashingMachine", "Dishwasher")
MODELS = {
    "original": ("model_original", "result_baseline_seeded"),
    "noinputnorm": ("model_noinputnorm", "result_noinputnorm"),
    "nooutputdenorm": ("model_nooutputdenorm", "result_nooutputdenorm"),
    "nonorm": ("model_nonorm", "result_nonorm"),
}
FIXED = {
    "original": "result_dishwasher_fixed_original",
    "noinputnorm": "result_dishwasher_fixed_noinputnorm",
}


def build_config(appliance, variant, seed, result_root):
    """Merge the same three YAML files as scripts.run_one_expe.main."""
    with open("configs/expes.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open("configs/models.yaml", encoding="utf-8") as f:
        cfg.update(yaml.safe_load(f)["NILMFormer"])
    with open("configs/datasets.yaml", encoding="utf-8") as f:
        cfg.update(yaml.safe_load(f)["UKDALE"][appliance])
    module, folder = MODELS[variant]
    if appliance == "Dishwasher":
        folder = FIXED[variant]
    path = result_root / folder / f"UKDALE_{appliance}_1min" / "128" / f"NILMFormer_{seed}"
    cfg.update(dataset="UKDALE", appliance=appliance, window_size=128,
               sampling_rate="1min", seed=seed, name_model="NILMFormer",
               result_path=str(path))
    return cfg, module, path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--appliance", required=True, choices=APPLIANCES)
    p.add_argument("--variant", required=True, choices=tuple(MODELS))
    p.add_argument("--seed", required=True, type=int, choices=(0, 1, 2))
    p.add_argument("--result-root", type=Path, default=Path("result_reproduction"))
    p.add_argument("--dry-run", action="store_true", help="Show config and paths only; do not import training modules, read data or write files.")
    args = p.parse_args()
    if args.appliance != "Fridge" and args.variant in ("nooutputdenorm", "nonorm"):
        p.error("The report uses these two variants only for Fridge.")
    if not Path("configs/expes.yaml").is_file():
        p.error("Run from the NILMFormer repository root.")
    cfg, module, path = build_config(args.appliance, args.variant, args.seed, args.result_root)
    source = Path("baseline_backup") / f"{module}.py"
    if not source.is_file():
        raise FileNotFoundError(source)
    checkpoint = path.with_suffix(".pt")
    print(f"Variant: {args.variant}\nModel source: {source}\nCheckpoint: {checkpoint}")
    for key in ("dataset", "appliance", "sampling_rate", "window_size", "seed", "epochs",
                "batch_size", "p_es", "p_rlr", "n_warmup_epochs", "device", "all_gpu",
                "power_scaling_type", "appliance_scaling_type", "ind_house_train", "ind_house_test"):
        print(f"  {key}: {cfg.get(key)}")
    if args.dry_run:
        if checkpoint.exists():
            print("NOTE: checkpoint already exists; actual training would refuse to overwrite it.")
        print("Dry run complete. No training or files written.")
        return
    if checkpoint.exists():
        raise FileExistsError(f"Refusing to overwrite {checkpoint}. Choose a new --result-root or move the checkpoint manually.")
    # Import the exact historical variant class; only this process is affected.
    # The original model factory (src/helpers/expes.py) resolves its NILMFormer
    # global when get_model_instance() runs. Keep all other training logic intact.
    from omegaconf import OmegaConf
    import src.helpers.expes as helpers
    from scripts.run_one_expe import launch_one_experiment
    variant_cls = importlib.import_module(f"baseline_backup.{module}").NILMFormer
    helpers.NILMFormer = variant_cls
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    path.parent.mkdir(parents=True, exist_ok=True)
    launch_one_experiment(OmegaConf.create(cfg))


if __name__ == "__main__":
    main()
