from __future__ import annotations

import argparse
from pathlib import Path

from baseline_TASE.config import ExperimentConfig
from baseline_TASE.constants import DEFAULT_DATASET_ROOT, DEFAULT_EXPERIMENTS_ROOT, RULE_BASED_MODEL_NAMES
from baseline_TASE.registry import build_default_experiment_config
from baseline_TASE.training import run_rule_based_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a rule-based baseline on the causal main_5ch dataset.")
    parser.add_argument("--model", required=True, choices=RULE_BASED_MODEL_NAMES)
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--dataset-variant", type=str, default=None)
    parser.add_argument("--experiments-root", type=Path, default=None)
    parser.add_argument("--output-dir-name", type=str, default=None)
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

    result = run_rule_based_experiment(config)
    print(f"Saved outputs to: {result['experiment_dir']}")
    print(f"Validation RMSE: {result['metrics_val']['rmse']:.6f}")
    print(f"Test RMSE: {result['metrics_test']['rmse']:.6f}")


if __name__ == "__main__":
    main()
