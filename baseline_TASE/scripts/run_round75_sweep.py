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
    parser = argparse.ArgumentParser(description="Run the controlled Round 7.5 capacity scaling sweep.")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--experiments-root", type=Path, default=PROJECT_ROOT / "experiments_round75")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=20260407)
    parser.add_argument("--alpha", type=float, default=0.3)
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


def _anchor_metrics(seed: int, alpha: float) -> dict[str, Any]:
    base = PROJECT_ROOT / "experiments_round5_screen" / f"seed_{seed}" / "apt_multiscale_decoder_p4_5ch"
    metrics_val = _load_json(base / "metrics_val.json")
    metrics_test = _load_json(base / "metrics_test.json")
    return {
        "run_id": "anchor_round5_multiscale",
        "val_rmse": metrics_val["rmse"],
        "val_rmse_t+10": metrics_val["rmse_t+10"],
        "test_rmse": metrics_test["rmse"],
        "test_rmse_t+10": metrics_test["rmse_t+10"],
        "score": metrics_val["rmse"] + alpha * metrics_val["rmse_t+10"],
    }


def _build_base_config(dataset_root: Path, experiments_root: Path, seed: int, device: str):
    config = deepcopy(build_default_experiment_config("apt_multiscale_decoder_p4_5ch"))
    config.dataset.root = dataset_root
    config.experiments_root = experiments_root
    config.training.seed = seed
    config.training.device = device
    config.training.batch_size = 16
    config.training.max_epochs = 800
    config.training.early_stopping_patience = 50
    config.training.scheduler_name = "warmup_cosine"
    config.training.warmup_epochs = 10
    config.training.grad_accum_steps = 1
    return config


def _round75_runs() -> list[dict[str, Any]]:
    return [
        {
            "run_id": "r75_a1_depth8_layerscale",
            "stage": "A",
            "dim": 512,
            "depth": 8,
            "heads": 8,
            "decoder_width_mult": 1.0,
            "use_layerscale": True,
            "layerscale_init": 1e-5,
        },
        {
            "run_id": "r75_a2_depth10_layerscale",
            "stage": "A",
            "dim": 512,
            "depth": 10,
            "heads": 8,
            "decoder_width_mult": 1.0,
            "use_layerscale": True,
            "layerscale_init": 1e-5,
        },
        {
            "run_id": "r75_b1_decoder125",
            "stage": "B",
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "decoder_width_mult": 1.25,
            "use_layerscale": False,
            "layerscale_init": 1e-5,
        },
        {
            "run_id": "r75_b2_decoder150",
            "stage": "B",
            "dim": 512,
            "depth": 6,
            "heads": 8,
            "decoder_width_mult": 1.50,
            "use_layerscale": False,
            "layerscale_init": 1e-5,
        },
        {
            "run_id": "r75_c1_balanced640x8",
            "stage": "C",
            "dim": 640,
            "depth": 8,
            "heads": 10,
            "decoder_width_mult": 1.25,
            "use_layerscale": True,
            "layerscale_init": 1e-5,
        },
    ]


def _apply_run_overrides(config, run: dict[str, Any], sweep_root: Path):
    config = deepcopy(config)
    config.experiments_root = sweep_root / run["run_id"]
    config.model_kwargs.update(
        {
            "dim": run["dim"],
            "depth": run["depth"],
            "heads": run["heads"],
            "decoder_width_mult": run["decoder_width_mult"],
            "use_layerscale": run["use_layerscale"],
            "layerscale_init": run["layerscale_init"],
        }
    )
    return config


def _run_config(config) -> dict[str, Any]:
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
    return {
        "metrics_val": metrics_val,
        "metrics_test": metrics_test,
        "best_epoch": _best_epoch(experiment_dir / "train_log.csv"),
        "experiment_dir": str(experiment_dir),
    }


def _row_from_result(run: dict[str, Any], config, result: dict[str, Any], alpha: float) -> dict[str, Any]:
    metrics_val = result["metrics_val"]
    metrics_test = result["metrics_test"]
    return {
        "stage": run["stage"],
        "run_id": run["run_id"],
        "dim": run["dim"],
        "depth": run["depth"],
        "heads": run["heads"],
        "decoder_width_mult": run["decoder_width_mult"],
        "use_layerscale": run["use_layerscale"],
        "layerscale_init": run["layerscale_init"],
        "batch_size": config.training.batch_size,
        "learning_rate": config.training.learning_rate,
        "scheduler_name": config.training.scheduler_name,
        "warmup_epochs": config.training.warmup_epochs,
        "max_epochs": config.training.max_epochs,
        "patience": config.training.early_stopping_patience,
        "val_rmse": metrics_val["rmse"],
        "val_rmse_t+10": metrics_val["rmse_t+10"],
        "test_rmse": metrics_test["rmse"],
        "test_rmse_t+10": metrics_test["rmse_t+10"],
        "best_epoch": result["best_epoch"],
        "score": float(metrics_val["rmse"] + alpha * metrics_val["rmse_t+10"]),
        "experiment_dir": result["experiment_dir"],
        "status": "ok",
    }


def _row_from_error(run: dict[str, Any], config, error: Exception) -> dict[str, Any]:
    return {
        "stage": run["stage"],
        "run_id": run["run_id"],
        "dim": run["dim"],
        "depth": run["depth"],
        "heads": run["heads"],
        "decoder_width_mult": run["decoder_width_mult"],
        "use_layerscale": run["use_layerscale"],
        "layerscale_init": run["layerscale_init"],
        "batch_size": config.training.batch_size,
        "learning_rate": config.training.learning_rate,
        "scheduler_name": config.training.scheduler_name,
        "warmup_epochs": config.training.warmup_epochs,
        "max_epochs": config.training.max_epochs,
        "patience": config.training.early_stopping_patience,
        "val_rmse": None,
        "val_rmse_t+10": None,
        "test_rmse": None,
        "test_rmse_t+10": None,
        "best_epoch": None,
        "score": None,
        "experiment_dir": str(config.experiment_dir),
        "status": f"failed: {type(error).__name__}: {error}",
    }


def _qualifies_for_multiseed(row: dict[str, Any], anchor: dict[str, Any]) -> bool:
    if row["status"] != "ok":
        return False
    better_rmse = row["test_rmse"] < anchor["test_rmse"]
    near_tie_rmse = row["test_rmse"] <= anchor["test_rmse"] + 0.01
    clearly_better_t10 = row["test_rmse_t+10"] <= anchor["test_rmse_t+10"] - 0.01
    return bool(better_rmse or (near_tie_rmse and clearly_better_t10))


def _write_markdown(path: Path, anchor: dict[str, Any], rows: list[dict[str, Any]], alpha: float) -> None:
    lines = [
        "# Round 7.5 Summary",
        "",
        f"- Anchor test RMSE: `{anchor['test_rmse']:.4f}`",
        f"- Anchor test RMSE@t+10: `{anchor['test_rmse_t+10']:.4f}`",
        f"- Ranking score: `val_RMSE + {alpha:.2f} * val_RMSE@t+10`",
        "- Multi-seed trigger: `test_RMSE < anchor`, or `test_RMSE <= anchor + 0.01` with `test_RMSE@t+10 <= anchor_t10 - 0.01`.",
        "",
        "| Stage | Run ID | Dim | Depth | Heads | Decoder width | LayerScale | Val RMSE | Val RMSE@t+10 | Test RMSE | Test RMSE@t+10 | Status |",
        "|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        if row["status"] == "ok":
            lines.append(
                f"| {row['stage']} | {row['run_id']} | {row['dim']} | {row['depth']} | {row['heads']} | "
                f"{row['decoder_width_mult']:.2f} | {row['use_layerscale']} | "
                f"{row['val_rmse']:.4f} | {row['val_rmse_t+10']:.4f} | {row['test_rmse']:.4f} | {row['test_rmse_t+10']:.4f} | ok |"
            )
        else:
            lines.append(
                f"| {row['stage']} | {row['run_id']} | {row['dim']} | {row['depth']} | {row['heads']} | "
                f"{row['decoder_width_mult']:.2f} | {row['use_layerscale']} | - | - | - | - | {row['status']} |"
            )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = build_parser().parse_args()
    sweep_root = Path(args.experiments_root).resolve() / f"seed_{args.seed}"
    ensure_dir(sweep_root)

    anchor = _anchor_metrics(args.seed, args.alpha)
    base_config = _build_base_config(Path(args.dataset_root).resolve(), sweep_root, args.seed, args.device)

    rows: list[dict[str, Any]] = []
    for run in _round75_runs():
        config = _apply_run_overrides(base_config, run, sweep_root)
        try:
            result = _run_config(config)
            row = _row_from_result(run, config, result, args.alpha)
        except Exception as error:
            row = _row_from_error(run, config, error)
        rows.append(row)

    ok_rows = [row for row in rows if row["status"] == "ok"]
    ok_rows.sort(key=lambda row: (row["score"], row["val_rmse"], row["val_rmse_t+10"]))
    ranked_run_ids = {row["run_id"]: rank for rank, row in enumerate(ok_rows, start=1)}

    for row in rows:
        row["rank"] = ranked_run_ids.get(row["run_id"])
        if row["status"] == "ok":
            row["delta_vs_anchor_test_rmse"] = float(row["test_rmse"] - anchor["test_rmse"])
            row["delta_vs_anchor_test_t10"] = float(row["test_rmse_t+10"] - anchor["test_rmse_t+10"])
            row["qualifies_for_multiseed"] = _qualifies_for_multiseed(row, anchor)
        else:
            row["delta_vs_anchor_test_rmse"] = None
            row["delta_vs_anchor_test_t10"] = None
            row["qualifies_for_multiseed"] = False

    best_row = ok_rows[0] if ok_rows else None
    qualifying_rows = [row for row in ok_rows if row["qualifies_for_multiseed"]]
    best_qualifier = min(qualifying_rows, key=lambda row: (row["score"], row["val_rmse"], row["val_rmse_t+10"])) if qualifying_rows else None

    payload: dict[str, Any] = {
        "alpha": args.alpha,
        "anchor": anchor,
        "results": rows,
        "best_run": best_row,
        "best_qualifier": best_qualifier,
        "should_expand_multiseed": bool(best_qualifier is not None),
    }

    write_json(sweep_root / "round75_summary.json", payload)
    write_csv(sweep_root / "round75_summary.csv", rows)
    _write_markdown(sweep_root / "round75_summary.md", anchor, rows, args.alpha)

    if best_qualifier is not None:
        multiseed_rows: list[dict[str, Any]] = []
        seed_overrides = {
            "dim": best_qualifier["dim"],
            "depth": best_qualifier["depth"],
            "heads": best_qualifier["heads"],
            "decoder_width_mult": best_qualifier["decoder_width_mult"],
            "use_layerscale": best_qualifier["use_layerscale"],
            "layerscale_init": best_qualifier["layerscale_init"],
        }
        for seed in (20260407, 20260417, 20260427):
            seed_root = Path(args.experiments_root).resolve() / f"seed_{seed}"
            seed_base = _build_base_config(Path(args.dataset_root).resolve(), seed_root, seed, args.device)
            seed_run = {
                "run_id": f"best_round75_multiseed_{best_qualifier['run_id']}",
                "stage": "M",
                **seed_overrides,
            }
            multiseed_config = _apply_run_overrides(seed_base, seed_run, seed_root)
            result = _run_config(multiseed_config)
            multiseed_rows.append(
                {
                    "seed": seed,
                    "val_rmse": result["metrics_val"]["rmse"],
                    "val_rmse_t+10": result["metrics_val"]["rmse_t+10"],
                    "test_rmse": result["metrics_test"]["rmse"],
                    "test_rmse_t+10": result["metrics_test"]["rmse_t+10"],
                    "best_epoch": result["best_epoch"],
                    "experiment_dir": result["experiment_dir"],
                }
            )
        write_csv(Path(args.experiments_root).resolve() / "round75_multiseed_summary.csv", multiseed_rows)
        payload["multiseed_results"] = multiseed_rows
        write_json(sweep_root / "round75_summary.json", payload)

    if best_row is None:
        print("No successful Round 7.5 runs.")
        return

    print("Best Round 7.5 run:")
    print(best_row["run_id"])
    print(f"  val_rmse={best_row['val_rmse']:.6f}")
    print(f"  val_rmse_t+10={best_row['val_rmse_t+10']:.6f}")
    print(f"  test_rmse={best_row['test_rmse']:.6f}")
    print(f"  test_rmse_t+10={best_row['test_rmse_t+10']:.6f}")
    print(f"  qualifies_for_multiseed={best_row['qualifies_for_multiseed']}")
    print(f"  should_expand_multiseed={best_qualifier is not None}")


if __name__ == "__main__":
    main()
