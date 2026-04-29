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
    parser = argparse.ArgumentParser(description="Run the staged Round 7 APT sweep.")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--experiments-root", type=Path, default=PROJECT_ROOT / "experiments_round7")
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


def _anchor_metrics(seed: int) -> dict[str, Any]:
    base = PROJECT_ROOT / "experiments_round5_screen" / f"seed_{seed}" / "apt_multiscale_decoder_p4_5ch"
    metrics_val = _load_json(base / "metrics_val.json")
    metrics_test = _load_json(base / "metrics_test.json")
    return {
        "run_id": "anchor_round5_multiscale",
        "val_rmse": metrics_val["rmse"],
        "val_rmse_t+10": metrics_val["rmse_t+10"],
        "test_rmse": metrics_test["rmse"],
        "test_rmse_t+10": metrics_test["rmse_t+10"],
        "score": metrics_val["rmse"] + 0.3 * metrics_val["rmse_t+10"],
    }


def _build_base_config(dataset_root: Path, experiments_root: Path, seed: int, device: str):
    config = deepcopy(build_default_experiment_config("apt_msd_ssm_p4_5ch"))
    config.dataset.root = dataset_root
    config.experiments_root = experiments_root
    config.training.seed = seed
    config.training.device = device
    return config


def _stage_a_runs() -> list[dict[str, Any]]:
    return [
        {"run_id": "r7a_ssm_s16_e1", "ssm_state_dim": 16, "ssm_expand": 1},
        {"run_id": "r7a_ssm_s16_e2", "ssm_state_dim": 16, "ssm_expand": 2},
        {"run_id": "r7a_ssm_s32_e1", "ssm_state_dim": 32, "ssm_expand": 1},
        {"run_id": "r7a_ssm_s32_e2", "ssm_state_dim": 32, "ssm_expand": 2},
    ]


def _apply_run_overrides(config, run_id: str, kwargs: dict[str, Any], sweep_root: Path):
    config = deepcopy(config)
    config.experiments_root = sweep_root / run_id
    config.model_kwargs.update(kwargs)
    return config


def _row_from_result(run_id: str, stage: str, config, result: dict[str, Any], alpha: float) -> dict[str, Any]:
    metrics_val = result["metrics_val"]
    metrics_test = result["metrics_test"]
    return {
        "stage": stage,
        "run_id": run_id,
        "batch_size": config.training.batch_size,
        "grad_accum_steps": config.training.grad_accum_steps,
        "effective_batch": config.training.batch_size * config.training.grad_accum_steps,
        "learning_rate": config.training.learning_rate,
        "scheduler_name": config.training.scheduler_name,
        "warmup_epochs": config.training.warmup_epochs,
        "dropout": config.model_kwargs["dropout"],
        "ssm_state_dim": config.model_kwargs.get("ssm_state_dim"),
        "ssm_expand": config.model_kwargs.get("ssm_expand"),
        "use_tail_refinement": config.model_kwargs.get("use_tail_refinement", False),
        "use_differential_loss": config.model_kwargs.get("use_differential_loss", False),
        "diff_lambda_d1": config.model_kwargs.get("diff_lambda_d1", 0.0),
        "diff_lambda_d2": config.model_kwargs.get("diff_lambda_d2", 0.0),
        "val_rmse": metrics_val["rmse"],
        "val_rmse_t+10": metrics_val["rmse_t+10"],
        "test_rmse": metrics_test["rmse"],
        "test_rmse_t+10": metrics_test["rmse_t+10"],
        "best_epoch": result["best_epoch"],
        "residual_variance_compression": metrics_test.get("residual_variance_compression"),
        "score": float(metrics_val["rmse"] + alpha * metrics_val["rmse_t+10"]),
        "experiment_dir": result["experiment_dir"],
    }


def _write_markdown(path: Path, anchor: dict[str, Any], rows: list[dict[str, Any]], alpha: float) -> None:
    lines = [
        "# Round 7 Summary",
        "",
        f"- Anchor test RMSE: `{anchor['test_rmse']:.4f}`",
        f"- Anchor test RMSE@t+10: `{anchor['test_rmse_t+10']:.4f}`",
        f"- Ranking score: `val_RMSE + {alpha:.2f} * val_RMSE@t+10`",
        "",
        "| Stage | Run ID | SSM state | Expand | TailRefine | DiffLoss | Val RMSE | Val RMSE@t+10 | Test RMSE | Test RMSE@t+10 |",
        "|---|---|---:|---:|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['stage']} | {row['run_id']} | {row['ssm_state_dim']} | {row['ssm_expand']} | "
            f"{row['use_tail_refinement']} | {row['use_differential_loss']} | "
            f"{row['val_rmse']:.4f} | {row['val_rmse_t+10']:.4f} | {row['test_rmse']:.4f} | {row['test_rmse_t+10']:.4f} |"
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = build_parser().parse_args()
    sweep_root = Path(args.experiments_root).resolve() / f"seed_{args.seed}"
    ensure_dir(sweep_root)

    anchor = _anchor_metrics(args.seed)
    base_config = _build_base_config(Path(args.dataset_root).resolve(), sweep_root, args.seed, args.device)

    rows: list[dict[str, Any]] = []

    stage_a_rows: list[dict[str, Any]] = []
    for run in _stage_a_runs():
        config = _apply_run_overrides(
            base_config,
            run["run_id"],
            {
                "ssm_state_dim": run["ssm_state_dim"],
                "ssm_expand": run["ssm_expand"],
                "use_tail_refinement": False,
                "use_differential_loss": False,
            },
            sweep_root,
        )
        result = _run_config(config)
        row = _row_from_result(run["run_id"], "A", config, result, args.alpha)
        rows.append(row)
        stage_a_rows.append(row)

    stage_a_rows.sort(key=lambda row: (row["score"], row["val_rmse"], row["val_rmse_t+10"]))
    best_stage_a = stage_a_rows[0]

    tail_config = _apply_run_overrides(
        base_config,
        "r7b_tail_refine",
        {
            "ssm_state_dim": best_stage_a["ssm_state_dim"],
            "ssm_expand": best_stage_a["ssm_expand"],
            "use_tail_refinement": True,
            "use_differential_loss": False,
            "stage1_loss_weight": 0.25,
            "refinement_tail_weight": 0.5,
            "tail_refine_hidden_dim": 32,
        },
        sweep_root,
    )
    tail_result = _run_config(tail_config)
    tail_row = _row_from_result("r7b_tail_refine", "B", tail_config, tail_result, args.alpha)
    rows.append(tail_row)

    best_before_diff = min([best_stage_a, tail_row], key=lambda row: (row["score"], row["val_rmse"], row["val_rmse_t+10"]))

    diff_config = _apply_run_overrides(
        base_config,
        "r7c_diff_loss",
        {
            "ssm_state_dim": best_before_diff["ssm_state_dim"],
            "ssm_expand": best_before_diff["ssm_expand"],
            "use_tail_refinement": best_before_diff["use_tail_refinement"],
            "use_differential_loss": True,
            "diff_lambda_d1": 0.2,
            "diff_lambda_d2": 0.1,
            "stage1_loss_weight": 0.25,
            "refinement_tail_weight": 0.5,
            "tail_refine_hidden_dim": 32,
        },
        sweep_root,
    )
    diff_result = _run_config(diff_config)
    diff_row = _row_from_result("r7c_diff_loss", "C", diff_config, diff_result, args.alpha)
    rows.append(diff_row)

    rows.sort(key=lambda row: (row["score"], row["val_rmse"], row["val_rmse_t+10"]))
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
        row["delta_vs_anchor_test_rmse"] = float(row["test_rmse"] - anchor["test_rmse"])
        row["delta_vs_anchor_test_t10"] = float(row["test_rmse_t+10"] - anchor["test_rmse_t+10"])

    best_row = rows[0]
    should_expand = bool(
        best_row["val_rmse"] < anchor["val_rmse"] and best_row["val_rmse_t+10"] < anchor["val_rmse_t+10"]
    )

    payload = {
        "alpha": args.alpha,
        "anchor": anchor,
        "results": rows,
        "best_run": best_row,
        "should_expand_multiseed": should_expand,
    }
    write_json(sweep_root / "round7_summary.json", payload)
    write_csv(sweep_root / "round7_summary.csv", rows)
    _write_markdown(sweep_root / "round7_summary.md", anchor, rows, args.alpha)

    if should_expand:
        multiseed_rows: list[dict[str, Any]] = []
        for seed in (20260407, 20260417, 20260427):
            seed_root = Path(args.experiments_root).resolve() / f"seed_{seed}"
            seed_base = _build_base_config(Path(args.dataset_root).resolve(), seed_root, seed, args.device)
            multiseed_config = _apply_run_overrides(
                seed_base,
                "best_round7_multiseed",
                {
                    "ssm_state_dim": best_row["ssm_state_dim"],
                    "ssm_expand": best_row["ssm_expand"],
                    "use_tail_refinement": best_row["use_tail_refinement"],
                    "use_differential_loss": best_row["use_differential_loss"],
                    "diff_lambda_d1": best_row["diff_lambda_d1"],
                    "diff_lambda_d2": best_row["diff_lambda_d2"],
                    "stage1_loss_weight": 0.25,
                    "refinement_tail_weight": 0.5,
                    "tail_refine_hidden_dim": 32,
                },
                seed_root,
            )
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
        write_csv(Path(args.experiments_root).resolve() / "round7_multiseed_summary.csv", multiseed_rows)
        payload["multiseed_results"] = multiseed_rows
        write_json(sweep_root / "round7_summary.json", payload)

    print("Best Round 7 run:")
    print(best_row["run_id"])
    print(f"  val_rmse={best_row['val_rmse']:.6f}")
    print(f"  val_rmse_t+10={best_row['val_rmse_t+10']:.6f}")
    print(f"  test_rmse={best_row['test_rmse']:.6f}")
    print(f"  test_rmse_t+10={best_row['test_rmse_t+10']:.6f}")
    print(f"  should_expand_multiseed={should_expand}")


if __name__ == "__main__":
    main()
