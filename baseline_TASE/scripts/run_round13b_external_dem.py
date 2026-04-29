from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baseline_TASE.registry import build_default_experiment_config
from baseline_TASE.training import run_deep_experiment
from training_scripts.build_ireland_multitile_u_static_dataset import (
    build_dataset as build_static_dataset,
    discover_external_dem_files,
    resolve_config as resolve_static_config,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build and run Round 13B with true external DEM-derived elevation+slope."
    )
    parser.add_argument("--target-tile", type=str, default="E32N34")
    parser.add_argument(
        "--dem-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "static" / "cop_dem",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "ireland_multitile_u_externaldem_e32n34",
    )
    parser.add_argument(
        "--experiments-root",
        type=Path,
        default=PROJECT_ROOT / "experiments_multitile_round13b",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="apt_multiscale_decoder_p4_ireland_u_6ch",
    )
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=PROJECT_ROOT
        / "experiments_multitile_joint"
        / "apt_multiscale_decoder_p4_ireland_u_6ch"
        / "best_model.pth",
    )
    parser.add_argument("--resume-checkpoint", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=20260407)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    return parser


def ensure_true_external_dem_dataset(args: argparse.Namespace) -> dict[str, object]:
    static_config = resolve_static_config(
        {
            "target_tile": args.target_tile,
            "output_root": args.dataset_root,
            "external_dem_root": args.dem_root,
            "prefer_external_dem": True,
            "allow_proxy_fallback": False,
        }
    )

    dem_files = discover_external_dem_files(static_config["external_dem_root"])
    if not dem_files:
        raise RuntimeError(
            "No Copernicus DEM GeoTIFF files were found. Put the DEM files under "
            f"{static_config['external_dem_root']} and rerun this script."
        )

    print(f"Detected {len(dem_files)} external DEM file(s):")
    for dem_path in dem_files:
        print(f"  - {dem_path}")

    summary = build_static_dataset(static_config)

    metadata_dir = Path(static_config["output_root"]) / "metadata"
    external_summary = json.loads((metadata_dir / "external_dem_summary.json").read_text(encoding="utf-8"))
    bad_tiles = [
        tile_id
        for tile_id, meta in external_summary.items()
        if meta.get("static_source") != "external_dem_geotiff"
    ]
    if bad_tiles:
        raise RuntimeError(
            "Round 13B requires full external DEM coverage, but these tiles are not using pure external DEM: "
            + ", ".join(sorted(bad_tiles))
        )

    return summary


def run_training(args: argparse.Namespace) -> dict[str, object]:
    config = build_default_experiment_config(args.model)
    config.dataset.root = args.dataset_root
    config.dataset.variant = "joint_8ch_static_terrain"
    config.experiments_root = args.experiments_root
    config.training.seed = args.seed
    config.training.init_checkpoint_path = args.init_checkpoint
    config.training.init_strict = False
    if args.resume_checkpoint is not None:
        config.training.resume_checkpoint_path = args.resume_checkpoint
    if args.batch_size is not None:
        config.training.batch_size = args.batch_size
    if args.max_epochs is not None:
        config.training.max_epochs = args.max_epochs
    if args.learning_rate is not None:
        config.training.learning_rate = args.learning_rate
    if args.weight_decay is not None:
        config.training.weight_decay = args.weight_decay
    if args.device is not None:
        config.training.device = args.device
    return run_deep_experiment(config)


def main() -> None:
    args = build_parser().parse_args()
    if args.build_only and args.train_only:
        raise SystemExit("--build-only and --train-only cannot be used together.")

    dataset_summary = None
    if not args.train_only:
        dataset_summary = ensure_true_external_dem_dataset(args)
        print("Round 13B dataset built successfully.")
        print(json.dumps(dataset_summary, ensure_ascii=False, indent=2))

    if not args.build_only:
        result = run_training(args)
        print(f"Saved outputs to: {result['experiment_dir']}")
        print(f"Best checkpoint: {result['best_checkpoint_path']}")
        print(f"Latest checkpoint: {result['last_checkpoint_path']}")
        print(f"Validation RMSE: {result['metrics_val']['rmse']:.6f}")
        print(f"Test RMSE: {result['metrics_test']['rmse']:.6f}")


if __name__ == "__main__":
    main()
