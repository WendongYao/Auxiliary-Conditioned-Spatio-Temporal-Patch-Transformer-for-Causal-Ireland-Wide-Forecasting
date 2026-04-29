from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baseline_TASE.data import CausalDatasetBundle, load_causal_dataset
from baseline_TASE.metrics import compute_forecast_metrics
from training_scripts.build_causal_forecasting_dataset import (
    build_rasterizer,
    load_raw_csv as load_single_raw_csv,
    rasterize_many_values,
)
from training_scripts.build_ireland_multitile_causal_dataset import (
    align_tile_to_global_dates,
    discover_tiles,
    load_raw_csv as load_joint_raw_csv,
    resolve_config as resolve_joint_config,
)


@dataclass(frozen=True)
class ExperimentSpec:
    label: str
    experiment_dir: Path
    dataset_root_override: Path | None = None
    dataset_variant_override: str | None = None


DEFAULT_EXPERIMENTS: list[ExperimentSpec] = [
    ExperimentSpec(
        label="Single-tile best APT",
        experiment_dir=PROJECT_ROOT / "experiments_round5_screen" / "seed_20260407" / "apt_multiscale_decoder_p4_5ch",
    ),
    ExperimentSpec(
        label="AC-STGCN",
        experiment_dir=PROJECT_ROOT / "experiments_multitile_baselines" / "ac_stgcn_5ch",
    ),
    ExperimentSpec(
        label="APT anchor",
        experiment_dir=PROJECT_ROOT / "experiments_multitile_joint" / "apt_multiscale_decoder_p4_ireland_u_6ch",
    ),
    ExperimentSpec(
        label="No time_mask",
        experiment_dir=PROJECT_ROOT / "experiments_multitile_closure_ablation" / "apt_multiscale_decoder_p4_ireland_u_5ch_notimemask",
    ),
    ExperimentSpec(
        label="No tile embedding",
        experiment_dir=PROJECT_ROOT / "experiments_multitile_closure_ablation" / "apt_multiscale_decoder_p4_ireland_u_6ch_notileemb",
    ),
    ExperimentSpec(
        label="APT ensemble",
        experiment_dir=PROJECT_ROOT / "experiments_multitile_ensemble" / "nationwide_apt_pairwise_ensemble",
        dataset_root_override=PROJECT_ROOT / "data" / "processed" / "ireland_multitile_u_joint_e32n34",
        dataset_variant_override="joint_6ch_time_mask",
    ),
]


def _safe_r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = y_true.astype(np.float64)
    y_pred = y_pred.astype(np.float64)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    if ss_tot <= 1e-12:
        return 0.0
    return float(1.0 - (ss_res / ss_tot))


def compute_masked_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    support_mask: np.ndarray,
    inverse_transform,
) -> dict[str, float | list[float]]:
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Mismatched prediction and target shapes: {y_true.shape} vs {y_pred.shape}")
    if support_mask.shape != y_true.shape:
        raise ValueError(f"Mismatched support mask shape: {support_mask.shape} vs {y_true.shape}")

    y_true_phys = inverse_transform(y_true)
    y_pred_phys = inverse_transform(y_pred)
    support_mask = support_mask.astype(bool)
    errors = y_pred_phys - y_true_phys

    if not np.any(support_mask):
        raise ValueError("Support mask is empty; cannot compute masked metrics")

    rmse = float(np.sqrt(np.mean(np.square(errors[support_mask], dtype=np.float64))))
    mae = float(np.mean(np.abs(errors[support_mask]), dtype=np.float64))
    r2 = _safe_r2_score(y_true_phys[support_mask], y_pred_phys[support_mask])

    rmse_by_horizon: list[float] = []
    mae_by_horizon: list[float] = []
    r2_by_horizon: list[float] = []

    for horizon in range(y_true.shape[1]):
        mask_h = support_mask[:, horizon]
        if not np.any(mask_h):
            rmse_by_horizon.append(float("nan"))
            mae_by_horizon.append(float("nan"))
            r2_by_horizon.append(float("nan"))
            continue
        err_h = errors[:, horizon][mask_h]
        true_h = y_true_phys[:, horizon][mask_h]
        pred_h = y_pred_phys[:, horizon][mask_h]
        rmse_by_horizon.append(float(np.sqrt(np.mean(np.square(err_h), dtype=np.float64))))
        mae_by_horizon.append(float(np.mean(np.abs(err_h), dtype=np.float64)))
        r2_by_horizon.append(_safe_r2_score(true_h, pred_h))

    return {
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "rmse_by_horizon": rmse_by_horizon,
        "mae_by_horizon": mae_by_horizon,
        "r2_by_horizon": r2_by_horizon,
        "rmse_t+1": rmse_by_horizon[0],
        "rmse_t+10": rmse_by_horizon[-1],
    }


def load_experiment_bundle(spec: ExperimentSpec) -> tuple[CausalDatasetBundle, np.ndarray, dict[str, Any]]:
    config_path = spec.experiment_dir / "config.json"
    pred_path = spec.experiment_dir / "pred_test.npy"

    if pred_path.exists():
        predictions = np.load(pred_path).astype(np.float32)
    else:
        raise FileNotFoundError(f"Missing prediction file: {pred_path}")

    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as handle:
            config = json.load(handle)
        dataset_root = Path(config["dataset"]["root"])
        dataset_variant = str(config["dataset"]["variant"])
    else:
        if spec.dataset_root_override is None or spec.dataset_variant_override is None:
            raise FileNotFoundError(f"Missing config.json for {spec.experiment_dir} and no override was provided")
        config = {
            "dataset": {
                "root": str(spec.dataset_root_override),
                "variant": str(spec.dataset_variant_override),
            }
        }
        dataset_root = spec.dataset_root_override
        dataset_variant = spec.dataset_variant_override

    if spec.dataset_root_override is not None:
        dataset_root = spec.dataset_root_override
    if spec.dataset_variant_override is not None:
        dataset_variant = spec.dataset_variant_override

    bundle = load_causal_dataset(dataset_root, variant=dataset_variant, load_raw_disp_maps=False)
    return bundle, predictions, config


def infer_single_tile_id(dataset_root: Path) -> str:
    name = dataset_root.name
    prefix = "causal_forecasting_"
    if not name.startswith(prefix):
        raise ValueError(f"Cannot infer single-tile id from dataset root: {dataset_root}")
    return name[len(prefix):]


def resolve_single_tile_csv_path(tile_id: str) -> Path:
    raw_root = PROJECT_ROOT / "data" / "raw"
    candidates = [
        raw_root / f"EGMS_L3_{tile_id}_100km_U_2018_2022_1.csv",
        raw_root / "ireland_ortho_extracted" / f"EGMS_L3_{tile_id}_100km_U_2018_2022_1" / f"EGMS_L3_{tile_id}_100km_U_2018_2022_1.csv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(f"Could not resolve raw CSV for single-tile dataset {tile_id}")


def build_single_tile_support_maps(
    dataset_root: Path,
    dates: pd.DatetimeIndex,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    split_config: dict[str, Any],
) -> tuple[np.ndarray, str]:
    tile_id = infer_single_tile_id(dataset_root)
    csv_path = resolve_single_tile_csv_path(tile_id)
    raw = load_single_raw_csv(csv_path, int(split_config["config"].get("date_col_start", 11)))
    raw_dates = pd.DatetimeIndex(raw["dates"])
    obs_mask = np.isfinite(raw["all_disp_data"]).astype(np.float32)

    if len(raw_dates) == len(dates) and np.array_equal(raw_dates.values, dates.values):
        aligned_obs_mask = obs_mask
    else:
        date_to_idx = {pd.Timestamp(date): idx for idx, date in enumerate(raw_dates)}
        aligned_obs_mask = np.zeros((obs_mask.shape[0], len(dates)), dtype=np.float32)
        for g_idx, g_date in enumerate(dates):
            src_idx = date_to_idx.get(pd.Timestamp(g_date))
            if src_idx is not None:
                aligned_obs_mask[:, g_idx] = obs_mask[:, src_idx]

    rasterizer = build_rasterizer(
        raw["points"].astype(np.float32),
        grid_x.astype(np.float32),
        grid_y.astype(np.float32),
        method=str(split_config["config"]["interp_method"]).lower(),
        fill_value=float(split_config["config"]["fill_value"]),
    )
    support_maps = np.clip(rasterize_many_values(aligned_obs_mask, rasterizer), 0.0, 1.0).astype(np.float32)
    return support_maps, tile_id


def build_joint_target_support_maps(
    dataset_root: Path,
    dates: pd.DatetimeIndex,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    split_config: dict[str, Any],
) -> tuple[np.ndarray, str]:
    target_tile = str(split_config["config"]["target_tile"])
    config = resolve_joint_config(
        {
            "output_root": dataset_root,
            "target_tile": target_tile,
        }
    )
    tile_paths = discover_tiles(config)
    raw = load_joint_raw_csv(tile_paths[target_tile], int(config["date_col_start"]))
    aligned_disp, aligned_obs_mask = align_tile_to_global_dates(
        {
            "all_disp_data": np.nan_to_num(raw["all_disp_data"], nan=0.0).astype(np.float32),
            "obs_mask": np.isfinite(raw["all_disp_data"]).astype(np.float32),
            "dates": pd.DatetimeIndex(raw["dates"]),
        },
        dates,
    )
    _ = aligned_disp
    rasterizer = build_rasterizer(
        raw["points"].astype(np.float32),
        grid_x.astype(np.float32),
        grid_y.astype(np.float32),
        method=str(config["interp_method"]).lower(),
        fill_value=float(config["fill_value"]),
    )
    support_maps = np.clip(rasterize_many_values(aligned_obs_mask, rasterizer), 0.0, 1.0).astype(np.float32)
    return support_maps, target_tile


def build_support_maps_for_dataset(bundle: CausalDatasetBundle) -> tuple[np.ndarray, str]:
    if bundle.tile_labels is None:
        return build_single_tile_support_maps(
            dataset_root=bundle.root,
            dates=bundle.dates,
            grid_x=bundle.grid_x,
            grid_y=bundle.grid_y,
            split_config=bundle.split_config,
        )
    return build_joint_target_support_maps(
        dataset_root=bundle.root,
        dates=bundle.dates,
        grid_x=bundle.grid_x,
        grid_y=bundle.grid_y,
        split_config=bundle.split_config,
    )


def build_test_support_mask(bundle: CausalDatasetBundle, support_maps: np.ndarray) -> np.ndarray:
    future_idx = bundle.future_indices_for_origins(bundle.test.origins)
    support = support_maps[future_idx][:, :, None, :, :].astype(np.float32)
    return support


def summarize_experiment(spec: ExperimentSpec) -> dict[str, Any]:
    bundle, predictions, config = load_experiment_bundle(spec)
    if predictions.shape != bundle.test.Y.shape:
        raise ValueError(
            f"Prediction shape mismatch for {spec.label}: {predictions.shape} vs {bundle.test.Y.shape}"
        )

    support_maps, target_tile = build_support_maps_for_dataset(bundle)
    support_mask = build_test_support_mask(bundle, support_maps)

    full_metrics = compute_forecast_metrics(
        bundle.test.Y,
        predictions,
        inverse_transform=bundle.inverse_transform_disp,
    )
    masked_metrics = compute_masked_metrics(
        bundle.test.Y,
        predictions,
        support_mask=support_mask,
        inverse_transform=bundle.inverse_transform_disp,
    )

    total_target_cells = int(np.prod(bundle.test.Y.shape))
    supported_target_cells = int(support_mask.sum())
    unsupported_target_cells = total_target_cells - supported_target_cells

    return {
        "label": spec.label,
        "experiment_dir": str(spec.experiment_dir),
        "dataset_root": str(bundle.root),
        "dataset_variant": bundle.variant,
        "target_tile": target_tile,
        "test_samples": int(bundle.test.Y.shape[0]),
        "support_ratio": supported_target_cells / total_target_cells,
        "unsupported_ratio": unsupported_target_cells / total_target_cells,
        "supported_target_cells": supported_target_cells,
        "unsupported_target_cells": unsupported_target_cells,
        "total_target_cells": total_target_cells,
        "full_grid": full_metrics,
        "support_masked": masked_metrics,
        "config_source": config,
    }


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    fieldnames = [
        "model",
        "target_tile",
        "test_samples",
        "support_ratio",
        "unsupported_ratio",
        "full_rmse",
        "masked_rmse",
        "rmse_delta_masked_minus_full",
        "full_mae",
        "masked_mae",
        "mae_delta_masked_minus_full",
        "full_r2",
        "masked_r2",
        "full_rmse_t+10",
        "masked_rmse_t+10",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "model": row["label"],
                    "target_tile": row["target_tile"],
                    "test_samples": row["test_samples"],
                    "support_ratio": f"{row['support_ratio']:.9f}",
                    "unsupported_ratio": f"{row['unsupported_ratio']:.9f}",
                    "full_rmse": f"{row['full_grid']['rmse']:.6f}",
                    "masked_rmse": f"{row['support_masked']['rmse']:.6f}",
                    "rmse_delta_masked_minus_full": f"{row['support_masked']['rmse'] - row['full_grid']['rmse']:.6f}",
                    "full_mae": f"{row['full_grid']['mae']:.6f}",
                    "masked_mae": f"{row['support_masked']['mae']:.6f}",
                    "mae_delta_masked_minus_full": f"{row['support_masked']['mae'] - row['full_grid']['mae']:.6f}",
                    "full_r2": f"{row['full_grid']['r2']:.6f}",
                    "masked_r2": f"{row['support_masked']['r2']:.6f}",
                    "full_rmse_t+10": f"{row['full_grid']['rmse_t+10']:.6f}",
                    "masked_rmse_t+10": f"{row['support_masked']['rmse_t+10']:.6f}",
                }
            )


def write_markdown(rows: list[dict[str, Any]], path: Path) -> None:
    lines = [
        "# Support-Masked Sensitivity Check",
        "",
        "This report recomputes test metrics on the same saved predictions used by the archived experiments,",
        "but only over target cells with positive rasterized observation support (`time_mask > 0` in the",
        "reconstructed future support maps). Full-grid metrics are shown alongside support-masked metrics.",
        "",
        "| Model | Support ratio | Full RMSE | Masked RMSE | Full MAE | Masked MAE | Full R2 | Masked R2 | Full RMSE@t+10 | Masked RMSE@t+10 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| "
            f"{row['label']} | "
            f"{100.0 * row['support_ratio']:.2f}% | "
            f"{row['full_grid']['rmse']:.6f} | "
            f"{row['support_masked']['rmse']:.6f} | "
            f"{row['full_grid']['mae']:.6f} | "
            f"{row['support_masked']['mae']:.6f} | "
            f"{row['full_grid']['r2']:.6f} | "
            f"{row['support_masked']['r2']:.6f} | "
            f"{row['full_grid']['rmse_t+10']:.6f} | "
            f"{row['support_masked']['rmse_t+10']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Reading",
            "",
            "- `support_ratio` is the fraction of target cells retained by the reconstructed support mask.",
            "- `unsupported_ratio = 1 - support_ratio` are cells that enter the released benchmark only through zero fill.",
            "- The masked metrics use the exact same saved `pred_test.npy` files; only the evaluation mask changes.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute support-masked supplementary metrics from saved predictions.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "closure_package",
        help="Directory for the JSON/CSV/Markdown outputs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = [summarize_experiment(spec) for spec in DEFAULT_EXPERIMENTS]
    rows.sort(key=lambda item: item["support_masked"]["rmse"])

    json_path = output_dir / "support_masked_metrics.json"
    csv_path = output_dir / "support_masked_metrics.csv"
    md_path = output_dir / "support_masked_metrics.md"

    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)
    write_csv(rows, csv_path)
    write_markdown(rows, md_path)

    print(f"Wrote {json_path}")
    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
