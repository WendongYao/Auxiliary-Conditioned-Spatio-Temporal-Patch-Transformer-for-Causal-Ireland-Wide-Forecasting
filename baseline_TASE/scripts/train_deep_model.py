from __future__ import annotations

import argparse
from pathlib import Path

from baseline_TASE.constants import DEFAULT_DATASET_ROOT, DEFAULT_EXPERIMENTS_ROOT, DEEP_MODEL_NAMES
from baseline_TASE.registry import build_default_experiment_config
from baseline_TASE.training import run_deep_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a deep baseline on the causal main_5ch dataset.")
    parser.add_argument("--model", required=True, choices=DEEP_MODEL_NAMES)
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--dataset-variant", type=str, default=None)
    parser.add_argument("--experiments-root", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--resume-checkpoint", type=Path, default=None)
    parser.add_argument("--output-dir-name", type=str, default=None)
    parser.add_argument("--non-strict-init", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = build_default_experiment_config(args.model)
    if args.dataset_root is not None:
        config.dataset.root = args.dataset_root
    if args.dataset_variant is not None:
        config.dataset.variant = args.dataset_variant
    if args.experiments_root is not None:
        config.experiments_root = args.experiments_root
    if args.output_dir_name is not None:
        config.output_dir_name = args.output_dir_name

    if args.batch_size is not None:
        config.training.batch_size = args.batch_size
    if args.max_epochs is not None:
        config.training.max_epochs = args.max_epochs
    if args.learning_rate is not None:
        config.training.learning_rate = args.learning_rate
    if args.weight_decay is not None:
        config.training.weight_decay = args.weight_decay
    if args.seed is not None:
        config.training.seed = args.seed
    if args.device is not None:
        config.training.device = args.device
    if args.init_checkpoint is not None:
        config.training.init_checkpoint_path = args.init_checkpoint
    if args.resume_checkpoint is not None:
        config.training.resume_checkpoint_path = args.resume_checkpoint
    if args.non_strict_init:
        config.training.init_strict = False

    result = run_deep_experiment(config)
    print(f"Saved outputs to: {result['experiment_dir']}")
    print(f"Best checkpoint: {result['best_checkpoint_path']}")
    print(f"Latest checkpoint: {result['last_checkpoint_path']}")
    print(f"Validation RMSE: {result['metrics_val']['rmse']:.6f}")
    print(f"Test RMSE: {result['metrics_test']['rmse']:.6f}")


if __name__ == "__main__":
    main()
