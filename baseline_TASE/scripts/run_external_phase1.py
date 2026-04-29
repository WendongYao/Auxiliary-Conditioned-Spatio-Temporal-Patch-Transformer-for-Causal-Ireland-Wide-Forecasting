from __future__ import annotations

import argparse
from pathlib import Path

from baseline_TASE.registry import build_default_experiment_config
from baseline_TASE.training import run_deep_experiment


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a fixed external Phase I experiment.")
    parser.add_argument("--region", required=True, choices=("Ireland", "UK"))
    parser.add_argument("--target-tile", required=True)
    parser.add_argument("--mode", required=True, choices=("single_tile_apt", "regional_multitile_apt", "regional_multitile_acstgcn"))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--resume-checkpoint", type=Path, default=None)
    return parser


def resolve_paths(region: str, target_tile: str, mode: str) -> tuple[str, Path, str, Path]:
    data_root = PROJECT_ROOT / "data" / "processed" / "external_phase1" / target_tile
    experiments_root = PROJECT_ROOT / "experiments_external_phase1" / ("ireland_targets" if region == "Ireland" else "uk_targets") / target_tile

    if mode == "single_tile_apt":
        return (
            "apt_multiscale_decoder_p4_ireland_u_6ch",
            data_root / "single_tile_u_6ch",
            f"apt_singletile_{target_tile}_u_6ch",
            experiments_root,
        )
    if mode == "regional_multitile_apt":
        return (
            "apt_multiscale_decoder_p4_ireland_u_6ch",
            data_root / "regional_multitile_u_6ch",
            f"apt_multitile_{target_tile}_u_6ch",
            experiments_root,
        )
    return (
        "ac_stgcn_5ch",
        data_root / "regional_multitile_u_6ch",
        f"acstgcn_multitile_{target_tile}_u_6ch",
        experiments_root,
    )


def main() -> None:
    args = build_parser().parse_args()
    model_name, dataset_root, output_dir_name, experiments_root = resolve_paths(args.region, args.target_tile, args.mode)
    config = build_default_experiment_config(model_name)
    config.dataset.root = dataset_root
    config.dataset.variant = "joint_6ch_time_mask"
    config.experiments_root = experiments_root
    config.output_dir_name = output_dir_name
    config.notes = (
        f"Phase I external validation run: mode={args.mode}, region={args.region}, target_tile={args.target_tile}, "
        "protocol matched to the Ireland-wide 6ch U-only anchor."
    )
    if args.seed is not None:
        config.training.seed = args.seed
    if args.device is not None:
        config.training.device = args.device
    if args.resume_checkpoint is not None:
        config.training.resume_checkpoint_path = args.resume_checkpoint

    result = run_deep_experiment(config)
    print(f"Saved outputs to: {result['experiment_dir']}")
    print(f"Best checkpoint: {result['best_checkpoint_path']}")
    print(f"Latest checkpoint: {result['last_checkpoint_path']}")
    print(f"Validation RMSE: {result['metrics_val']['rmse']:.6f}")
    print(f"Test RMSE: {result['metrics_test']['rmse']:.6f}")


if __name__ == "__main__":
    main()
