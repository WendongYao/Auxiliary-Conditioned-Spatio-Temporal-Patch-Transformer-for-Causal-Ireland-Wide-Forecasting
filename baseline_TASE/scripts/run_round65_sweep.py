from __future__ import annotations

import argparse
import csv
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from baseline_TASE.constants import DEFAULT_DATASET_ROOT, PROJECT_ROOT
from baseline_TASE.registry import build_default_experiment_config
from baseline_TASE.training import run_deep_experiment
from baseline_TASE.utils import ensure_dir, write_csv, write_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Round 6.5 APT hyperparameter sweep.")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--experiments-root", type=Path, default=PROJECT_ROOT / "experiments_round65")
    parser.add_argument("--seed", type=int, default=20260407)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--alpha", type=float, default=0.3, help="Weight on val RMSE@t+10 for config ranking.")
    parser.add_argument("--max-runs", type=int, default=None, help="Optional cap for debugging.")
    return parser


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _best_epoch(train_log_path: Path) -> int | None:
    if not train_log_path.exists():
        return None
    with train_log_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return None
    best = min(rows, key=lambda row: float(row["val_loss"]))
    return int(best["epoch"])


def build_search_space() -> list[dict[str, Any]]:
    return [
        {
            "run_id": "r65_01_baseline_plateau_eff4_lr1e4",
            "batch_size": 4,
            "grad_accum_steps": 1,
            "learning_rate": 1e-4,
            "scheduler_name": "plateau",
            "warmup_epochs": 0,
            "dropout": 0.1,
            "weight_decay": 1e-5,
            "dim": 512,
            "depth": 6,
            "heads": 8,
        },
        {
            "run_id": "r65_02_plateau_eff8_lr1e4",
            "batch_size": 4,
            "grad_accum_steps": 2,
            "learning_rate": 1e-4,
            "scheduler_name": "plateau",
            "warmup_epochs": 0,
            "dropout": 0.1,
            "weight_decay": 1e-5,
            "dim": 512,
            "depth": 6,
            "heads": 8,
        },
        {
            "run_id": "r65_03_plateau_eff8_lr1p5e4",
            "batch_size": 4,
            "grad_accum_steps": 2,
            "learning_rate": 1.5e-4,
            "scheduler_name": "plateau",
            "warmup_epochs": 0,
            "dropout": 0.1,
            "weight_decay": 1e-5,
            "dim": 512,
            "depth": 6,
            "heads": 8,
        },
        {
            "run_id": "r65_04_warmcos_eff8_lr1e4",
            "batch_size": 4,
            "grad_accum_steps": 2,
            "learning_rate": 1e-4,
            "scheduler_name": "warmup_cosine",
            "warmup_epochs": 5,
            "dropout": 0.1,
            "weight_decay": 1e-5,
            "dim": 512,
            "depth": 6,
            "heads": 8,
        },
        {
            "run_id": "r65_05_warmcos_eff16_lr1p5e4",
            "batch_size": 4,
            "grad_accum_steps": 4,
            "learning_rate": 1.5e-4,
            "scheduler_name": "warmup_cosine",
            "warmup_epochs": 5,
            "dropout": 0.1,
            "weight_decay": 1e-5,
            "dim": 512,
            "depth": 6,
            "heads": 8,
        },
        {
            "run_id": "r65_06_warmcos_eff8_lr1e4_drop005",
            "batch_size": 4,
            "grad_accum_steps": 2,
            "learning_rate": 1e-4,
            "scheduler_name": "warmup_cosine",
            "warmup_epochs": 5,
            "dropout": 0.05,
            "weight_decay": 1e-5,
            "dim": 512,
            "depth": 6,
            "heads": 8,
        },
        {
            "run_id": "r65_07_warmcos_eff16_lr2e4",
            "batch_size": 4,
            "grad_accum_steps": 4,
            "learning_rate": 2e-4,
            "scheduler_name": "warmup_cosine",
            "warmup_epochs": 5,
            "dropout": 0.1,
            "weight_decay": 1e-5,
            "dim": 512,
            "depth": 6,
            "heads": 8,
        },
        {
            "run_id": "r65_08_warmcos_eff8_lr5e5",
            "batch_size": 4,
            "grad_accum_steps": 2,
            "learning_rate": 5e-5,
            "scheduler_name": "warmup_cosine",
            "warmup_epochs": 5,
            "dropout": 0.1,
            "weight_decay": 1e-5,
            "dim": 512,
            "depth": 6,
            "heads": 8,
        },
        {
            "run_id": "r65_09_warmcos_eff8_lr1p5e4",
            "batch_size": 4,
            "grad_accum_steps": 2,
            "learning_rate": 1.5e-4,
            "scheduler_name": "warmup_cosine",
            "warmup_epochs": 5,
            "dropout": 0.1,
            "weight_decay": 1e-5,
            "dim": 512,
            "depth": 6,
            "heads": 8,
        },
        {
            "run_id": "r65_10_warmcos_eff16_lr1e4",
            "batch_size": 4,
            "grad_accum_steps": 4,
            "learning_rate": 1e-4,
            "scheduler_name": "warmup_cosine",
            "warmup_epochs": 5,
            "dropout": 0.1,
            "weight_decay": 1e-5,
            "dim": 512,
            "depth": 6,
            "heads": 8,
        },
        {
            "run_id": "r65_11_warmcos_eff8_lr1e4_drop0",
            "batch_size": 4,
            "grad_accum_steps": 2,
            "learning_rate": 1e-4,
            "scheduler_name": "warmup_cosine",
            "warmup_epochs": 5,
            "dropout": 0.0,
            "weight_decay": 1e-5,
            "dim": 512,
            "depth": 6,
            "heads": 8,
        },
        {
            "run_id": "r65_12_warmcos_eff8_lr1e4_wd5e6",
            "batch_size": 4,
            "grad_accum_steps": 2,
            "learning_rate": 1e-4,
            "scheduler_name": "warmup_cosine",
            "warmup_epochs": 5,
            "dropout": 0.1,
            "weight_decay": 5e-6,
            "dim": 512,
            "depth": 6,
            "heads": 8,
        },
        {
            "run_id": "r65_13_warmcos_eff8_lr1e4_wd5e5",
            "batch_size": 4,
            "grad_accum_steps": 2,
            "learning_rate": 1e-4,
            "scheduler_name": "warmup_cosine",
            "warmup_epochs": 5,
            "dropout": 0.1,
            "weight_decay": 5e-5,
            "dim": 512,
            "depth": 6,
            "heads": 8,
        },
        {
            "run_id": "r65_14_warmcos_eff8_lr1e4_warm10",
            "batch_size": 4,
            "grad_accum_steps": 2,
            "learning_rate": 1e-4,
            "scheduler_name": "warmup_cosine",
            "warmup_epochs": 10,
            "dropout": 0.1,
            "weight_decay": 1e-5,
            "dim": 512,
            "depth": 6,
            "heads": 8,
        },
        {
            "run_id": "r65_15_warmcos_eff8_lr1e4_dim384_depth8",
            "batch_size": 4,
            "grad_accum_steps": 2,
            "learning_rate": 1e-4,
            "scheduler_name": "warmup_cosine",
            "warmup_epochs": 5,
            "dropout": 0.1,
            "weight_decay": 1e-5,
            "dim": 384,
            "depth": 8,
            "heads": 6,
        },
    ]


def build_config(run: dict[str, Any], dataset_root: Path, experiments_root: Path, seed: int, device: str):
    config = deepcopy(build_default_experiment_config("apt_multiscale_decoder_p4_5ch"))
    config.dataset.root = dataset_root
    config.experiments_root = experiments_root / run["run_id"]
    config.training.seed = seed
    config.training.device = device
    config.training.batch_size = int(run["batch_size"])
    config.training.grad_accum_steps = int(run["grad_accum_steps"])
    config.training.learning_rate = float(run["learning_rate"])
    config.training.weight_decay = float(run["weight_decay"])
    config.training.scheduler_name = str(run["scheduler_name"])
    config.training.warmup_epochs = int(run["warmup_epochs"])
    config.model_kwargs["dropout"] = float(run["dropout"])
    config.model_kwargs["dim"] = int(run["dim"])
    config.model_kwargs["depth"] = int(run["depth"])
    config.model_kwargs["heads"] = int(run["heads"])
    config.notes = (
        "Round-6.5 parameter-first sweep on APT-MultiScaleDenseDecoder-P4: "
        f"eff_batch={run['batch_size'] * run['grad_accum_steps']}, "
        f"lr={run['learning_rate']}, scheduler={run['scheduler_name']}, "
        f"warmup={run['warmup_epochs']}, dropout={run['dropout']}, "
        f"weight_decay={run['weight_decay']}, dim={run['dim']}, depth={run['depth']}, heads={run['heads']}."
    )
    return config


def collect_anchor_metrics(seed: int) -> dict[str, Any]:
    base = PROJECT_ROOT / "experiments_round5_screen" / f"seed_{seed}" / "apt_multiscale_decoder_p4_5ch"
    metrics_val = _load_json(base / "metrics_val.json")
    metrics_test = _load_json(base / "metrics_test.json")
    return {
        "run_id": "anchor_round5_multiscale",
        "val_rmse": metrics_val["rmse"],
        "val_rmse_t+10": metrics_val["rmse_t+10"],
        "test_rmse": metrics_test["rmse"],
        "test_rmse_t+10": metrics_test["rmse_t+10"],
    }


def main() -> None:
    args = build_parser().parse_args()
    sweep_root = Path(args.experiments_root).resolve() / f"seed_{args.seed}"
    ensure_dir(sweep_root)
    runs = build_search_space()
    if args.max_runs is not None:
        runs = runs[: args.max_runs]

    summary_rows: list[dict[str, Any]] = []
    anchor = collect_anchor_metrics(args.seed)

    for run in runs:
        config = build_config(
            run=run,
            dataset_root=Path(args.dataset_root).resolve(),
            experiments_root=sweep_root,
            seed=args.seed,
            device=args.device,
        )
        experiment_dir = config.experiment_dir
        metrics_val_path = experiment_dir / "metrics_val.json"
        metrics_test_path = experiment_dir / "metrics_test.json"

        if metrics_val_path.exists() and metrics_test_path.exists():
            metrics_val = _load_json(metrics_val_path)
            metrics_test = _load_json(metrics_test_path)
        else:
            result = run_deep_experiment(config)
            metrics_val = result["metrics_val"]
            metrics_test = result["metrics_test"]

        score = float(metrics_val["rmse"] + args.alpha * metrics_val["rmse_t+10"])
        summary_rows.append(
            {
                "run_id": run["run_id"],
                "batch_size": run["batch_size"],
                "grad_accum_steps": run["grad_accum_steps"],
                "effective_batch": run["batch_size"] * run["grad_accum_steps"],
                "learning_rate": run["learning_rate"],
                "scheduler_name": run["scheduler_name"],
                "warmup_epochs": run["warmup_epochs"],
                "dropout": run["dropout"],
                "weight_decay": run["weight_decay"],
                "dim": run["dim"],
                "depth": run["depth"],
                "heads": run["heads"],
                "val_rmse": metrics_val["rmse"],
                "val_mae": metrics_val["mae"],
                "val_r2": metrics_val["r2"],
                "val_rmse_t+10": metrics_val["rmse_t+10"],
                "test_rmse": metrics_test["rmse"],
                "test_mae": metrics_test["mae"],
                "test_r2": metrics_test["r2"],
                "test_rmse_t+10": metrics_test["rmse_t+10"],
                "residual_variance_compression": metrics_test.get("residual_variance_compression"),
                "best_epoch": _best_epoch(experiment_dir / "train_log.csv"),
                "score": score,
            }
        )

    summary_rows.sort(key=lambda row: (row["score"], row["val_rmse"], row["val_rmse_t+10"]))
    for rank, row in enumerate(summary_rows, start=1):
        row["rank"] = rank
        row["delta_vs_anchor_test_rmse"] = float(row["test_rmse"] - anchor["test_rmse"])
        row["delta_vs_anchor_test_t10"] = float(row["test_rmse_t+10"] - anchor["test_rmse_t+10"])

    write_csv(sweep_root / "round65_summary.csv", summary_rows)
    write_json(
        sweep_root / "round65_summary.json",
        {
            "alpha": args.alpha,
            "anchor": anchor,
            "results": summary_rows,
        },
    )

    lines = [
        "# Round 6.5 Sweep Summary",
        "",
        f"- Anchor test RMSE: `{anchor['test_rmse']:.4f}`",
        f"- Anchor test RMSE@t+10: `{anchor['test_rmse_t+10']:.4f}`",
        f"- Ranking score: `val_RMSE + {args.alpha:.2f} * val_RMSE@t+10`",
        "",
        "| Rank | Run ID | Eff batch | LR | Scheduler | Warmup | Dropout | WD | Dim | Depth | Heads | Val RMSE | Val RMSE@t+10 | Test RMSE | Test RMSE@t+10 | Δ Test RMSE vs anchor |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['rank']} | {row['run_id']} | {row['effective_batch']} | {row['learning_rate']:.1e} | "
            f"{row['scheduler_name']} | {row['warmup_epochs']} | {row['dropout']:.2f} | {row['weight_decay']:.1e} | "
            f"{row['dim']} | {row['depth']} | {row['heads']} | {row['val_rmse']:.4f} | {row['val_rmse_t+10']:.4f} | "
            f"{row['test_rmse']:.4f} | {row['test_rmse_t+10']:.4f} | {row['delta_vs_anchor_test_rmse']:+.4f} |"
        )
    (sweep_root / "round65_summary.md").write_text("\n".join(lines), encoding="utf-8")

    best = summary_rows[0]
    print("Best run by validation score:")
    print(best["run_id"])
    print(f"  val_rmse={best['val_rmse']:.6f}")
    print(f"  val_rmse_t+10={best['val_rmse_t+10']:.6f}")
    print(f"  test_rmse={best['test_rmse']:.6f}")
    print(f"  test_rmse_t+10={best['test_rmse_t+10']:.6f}")


if __name__ == "__main__":
    main()
