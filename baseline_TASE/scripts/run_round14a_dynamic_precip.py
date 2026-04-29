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
from training_scripts.build_ireland_multitile_u_precip_dataset import (
    build_dataset as build_precip_dataset,
    resolve_config as resolve_precip_config,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build and run Round 14A with ERA5-Land precipitation as a 7th dynamic channel."
    )
    parser.add_argument("--target-tile", type=str, default="E32N34")
    parser.add_argument(
        "--precip-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "dynamic" / "era5land_precip",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "ireland_multitile_u_precip_e32n34",
    )
    parser.add_argument(
        "--experiments-root",
        type=Path,
        default=PROJECT_ROOT / "experiments_multitile_round14a",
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


def ensure_round14a_dataset(args: argparse.Namespace) -> dict[str, object]:
    config = resolve_precip_config(
        {
            "target_tile": args.target_tile,
            "output_root": args.dataset_root,
            "precip_root": args.precip_root,
        }
    )
    summary = build_precip_dataset(config)
    return summary


def run_training(args: argparse.Namespace) -> dict[str, object]:
    config = build_default_experiment_config(args.model)
    config.dataset.root = args.dataset_root
    config.dataset.variant = "joint_7ch_dynamic_precip"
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
        dataset_summary = ensure_round14a_dataset(args)
        print("Round 14A dataset built successfully.")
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
