from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import pandas as pd
import torch

from baseline_TASE.registry import build_default_experiment_config
from baseline_TASE.training import run_deep_experiment


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS_ROOT = PROJECT_ROOT / "experiments_seed_completion"
RESULTS_ROOT = PROJECT_ROOT / "results" / "closure_package"
EXPERIMENTS_REPORT_ROOT = PROJECT_ROOT / "experiments"

SEEDS = (20260407, 20260417, 20260427)
TARGET_MODELS = (
    "apt_multiscale_decoder_p4_ireland_u_6ch",
    "ac_stgcn_5ch",
    "apt_multiscale_decoder_p4_ireland_u_5ch_notimemask",
    "apt_multiscale_decoder_p4_ireland_u_6ch_notileemb",
)

MODEL_LABELS = {
    "apt_multiscale_decoder_p4_ireland_u_6ch": "APT anchor",
    "ac_stgcn_5ch": "AC-STGCN",
    "apt_multiscale_decoder_p4_ireland_u_5ch_notimemask": "No time_mask",
    "apt_multiscale_decoder_p4_ireland_u_6ch_notileemb": "No tile embedding",
    "single_tile_best_apt": "single-tile best APT",
}


def _seed_dir(seed: int) -> Path:
    return EXPERIMENTS_ROOT / f"seed_{seed}"


def _new_run_dir(model_name: str, seed: int) -> Path:
    return _seed_dir(seed) / model_name


def _official_run_dir(model_name: str, seed: int) -> Path:
    if model_name == "apt_multiscale_decoder_p4_ireland_u_6ch" and seed == 20260407:
        return PROJECT_ROOT / "experiments_multitile_joint" / model_name
    if model_name == "ac_stgcn_5ch" and seed == 20260407:
        return PROJECT_ROOT / "experiments_multitile_baselines" / model_name
    if model_name == "apt_multiscale_decoder_p4_ireland_u_5ch_notimemask" and seed == 20260407:
        return PROJECT_ROOT / "experiments_multitile_closure_ablation" / model_name
    if model_name == "apt_multiscale_decoder_p4_ireland_u_6ch_notileemb" and seed == 20260407:
        return PROJECT_ROOT / "experiments_multitile_closure_ablation" / model_name
    raise KeyError(f"No official seed-{seed} directory is registered for {model_name}")


def _single_tile_seed_dir(seed: int) -> Path:
    if seed == 20260407:
        return PROJECT_ROOT / "experiments_round5_screen" / "seed_20260407" / "apt_multiscale_decoder_p4_5ch"
    if seed == 20260417:
        return PROJECT_ROOT / "experiments_round5_multiscale" / "seed_20260417" / "apt_multiscale_decoder_p4_5ch"
    if seed == 20260427:
        return PROJECT_ROOT / "experiments_round5_multiscale" / "seed_20260427" / "apt_multiscale_decoder_p4_5ch"
    raise KeyError(f"No single-tile seed directory registered for seed={seed}")


def _anchor_checkpoint_for_seed(seed: int) -> Path:
    if seed == 20260407:
        return _official_run_dir("apt_multiscale_decoder_p4_ireland_u_6ch", seed) / "best_model.pth"
    return _new_run_dir("apt_multiscale_decoder_p4_ireland_u_6ch", seed) / "best_model.pth"


def _is_readable_torch_checkpoint(path: Path) -> bool:
    try:
        torch.load(path, map_location="cpu")
        return True
    except Exception:
        return False


def _select_resume_checkpoint(experiment_dir: Path) -> Path | None:
    latest_checkpoint_path = experiment_dir / "last_checkpoint.pth"
    best_checkpoint_path = experiment_dir / "best_model.pth"

    if latest_checkpoint_path.exists():
        if _is_readable_torch_checkpoint(latest_checkpoint_path):
            return latest_checkpoint_path
        print(
            f"[resume-warning] Corrupted last checkpoint ignored: {latest_checkpoint_path}",
            flush=True,
        )

    if best_checkpoint_path.exists():
        if _is_readable_torch_checkpoint(best_checkpoint_path):
            print(
                f"[resume-fallback] Falling back to best checkpoint: {best_checkpoint_path}",
                flush=True,
            )
            return best_checkpoint_path
        print(
            f"[resume-warning] Corrupted best checkpoint ignored: {best_checkpoint_path}",
            flush=True,
        )

    return None


def _metrics_path_for_seed(model_name: str, seed: int) -> Path:
    if seed == 20260407:
        return _official_run_dir(model_name, seed) / "metrics_test.json"
    return _new_run_dir(model_name, seed) / "metrics_test.json"


def _run_one(model_name: str, seed: int) -> Path:
    if seed == 20260407:
        metrics_path = _metrics_path_for_seed(model_name, seed)
        if not metrics_path.exists():
            raise FileNotFoundError(f"Expected official seed-{seed} result at {metrics_path}")
        print(f"[skip] Reusing official seed-{seed} result for {model_name}: {metrics_path}", flush=True)
        return metrics_path

    experiment_dir = _new_run_dir(model_name, seed)
    metrics_path = experiment_dir / "metrics_test.json"
    if metrics_path.exists():
        print(f"[skip] Existing result found for seed-{seed} {model_name}: {metrics_path}", flush=True)
        return metrics_path

    config = build_default_experiment_config(model_name)
    config.training.seed = seed
    config.experiments_root = EXPERIMENTS_ROOT
    config.output_dir_name = f"seed_{seed}/{model_name}"
    config.training.resume_checkpoint_path = None

    if model_name in {
        "apt_multiscale_decoder_p4_ireland_u_5ch_notimemask",
        "apt_multiscale_decoder_p4_ireland_u_6ch_notileemb",
    }:
        anchor_checkpoint = _anchor_checkpoint_for_seed(seed)
        if not anchor_checkpoint.exists():
            raise FileNotFoundError(
                f"Seed-matched anchor checkpoint is missing for seed={seed}: {anchor_checkpoint}"
        )
        config.training.init_checkpoint_path = anchor_checkpoint
        config.training.init_strict = False

    resume_checkpoint_path = _select_resume_checkpoint(experiment_dir)
    if resume_checkpoint_path is not None:
        config.training.resume_checkpoint_path = resume_checkpoint_path
        print(
            f"[resume] seed={seed} model={model_name} from {resume_checkpoint_path}",
            flush=True,
        )

    print(f"[run] seed={seed} model={model_name} -> {config.experiment_dir}", flush=True)
    result = run_deep_experiment(config)
    print(
        f"[done] seed={seed} model={model_name} rmse={result['metrics_test']['rmse']:.6f} "
        f"rmse_t+10={result['metrics_test']['rmse_t+10']:.6f}",
        flush=True,
    )
    return Path(result["experiment_dir"]) / "metrics_test.json"


def _series_stats(values: list[float]) -> tuple[float, float | None]:
    if len(values) == 1:
        return float(values[0]), None
    series = pd.Series(values, dtype="float64")
    return float(series.mean()), float(series.std(ddof=1))


def _t_critical_95(n: int) -> float | None:
    if n <= 1:
        return None
    table = {
        2: 12.7062047364,
        3: 4.30265272991,
        4: 3.18244630528,
        5: 2.7764451052,
    }
    return table.get(n, 1.96)


def _format_mean_std(mean: float, std: float | None) -> str:
    if std is None:
        return f"{mean:.6f} (single seed)"
    return f"{mean:.6f} ± {std:.6f}"


def _load_metrics(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _build_summary_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    model_to_paths: dict[str, list[Path]] = {
        MODEL_LABELS["apt_multiscale_decoder_p4_ireland_u_6ch"]: [
            _metrics_path_for_seed("apt_multiscale_decoder_p4_ireland_u_6ch", seed) for seed in SEEDS
        ],
        MODEL_LABELS["ac_stgcn_5ch"]: [
            _metrics_path_for_seed("ac_stgcn_5ch", seed) for seed in SEEDS
        ],
        MODEL_LABELS["single_tile_best_apt"]: [
            _single_tile_seed_dir(seed) / "metrics_test.json" for seed in SEEDS
        ],
        MODEL_LABELS["apt_multiscale_decoder_p4_ireland_u_5ch_notimemask"]: [
            _metrics_path_for_seed("apt_multiscale_decoder_p4_ireland_u_5ch_notimemask", seed) for seed in SEEDS
        ],
        MODEL_LABELS["apt_multiscale_decoder_p4_ireland_u_6ch_notileemb"]: [
            _metrics_path_for_seed("apt_multiscale_decoder_p4_ireland_u_6ch_notileemb", seed) for seed in SEEDS
        ],
    }

    for label, paths in model_to_paths.items():
        metrics = [_load_metrics(path) for path in paths]
        row: dict[str, object] = {"Model": label, "Seeds": len(paths)}
        for key, prefix in (
            ("rmse", "RMSE"),
            ("mae", "MAE"),
            ("r2", "R2"),
            ("rmse_t+10", "RMSE_t+10"),
        ):
            mean, std = _series_stats([float(item[key]) for item in metrics])
            row[f"{prefix}_mean"] = mean
            row[f"{prefix}_std"] = std
            row[prefix] = _format_mean_std(mean, std)

        n = len(paths)
        tcrit = _t_critical_95(n)
        if tcrit is None:
            row["95% CI"] = "n/a (single seed)"
        else:
            half = tcrit * float(row["RMSE_std"]) / math.sqrt(n)
            row["95% CI"] = f"[{float(row['RMSE_mean']) - half:.6f}, {float(row['RMSE_mean']) + half:.6f}]"
        rows.append(row)
    return rows


def summarize() -> None:
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    rows = _build_summary_rows()
    df = pd.DataFrame(rows)

    csv_path = RESULTS_ROOT / "model_seed_summary_table.csv"
    df.to_csv(csv_path, index=False)

    markdown_path = EXPERIMENTS_REPORT_ROOT / "closure_seed_completion_report.md"
    with markdown_path.open("w", encoding="utf-8") as handle:
        handle.write("# Closure Seed Completion Report\n\n")
        handle.write("This report supplements the 3-seed table for the mainline, fairness baseline, and two key design ablations.\n\n")
        handle.write("| Model | Seeds | RMSE (mean ± std) | 95% CI | MAE (mean ± std) | R² (mean ± std) | RMSE@t+10 (mean ± std) |\n")
        handle.write("|---|---:|---|---|---|---|---|\n")
        for row in rows:
            handle.write(
                f"| {row['Model']} | {row['Seeds']} | {row['RMSE']} | {row['95% CI']} | "
                f"{row['MAE']} | {row['R2']} | {row['RMSE_t+10']} |\n"
            )

    order = [
        "APT anchor",
        "AC-STGCN",
        "single-tile best APT",
        "No time_mask",
        "No tile embedding",
    ]
    plot_df = df.set_index("Model").loc[order].reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=180)
    for ax, mean_key, std_key, title in (
        (axes[0], "RMSE_mean", "RMSE_std", "RMSE"),
        (axes[1], "RMSE_t+10_mean", "RMSE_t+10_std", "RMSE@t+10"),
    ):
        for idx, row in plot_df.iterrows():
            std = row[std_key]
            if pd.notna(std):
                ax.errorbar(
                    idx,
                    row[mean_key],
                    yerr=std,
                    fmt="o",
                    color="#1f77b4",
                    capsize=4,
                    elinewidth=1.5,
                    markersize=5,
                )
            else:
                ax.plot(idx, row[mean_key], "o", color="#1f77b4", markersize=5)
            ax.text(idx, row[mean_key] + 0.01, f"n={int(row['Seeds'])}", ha="center", va="bottom", fontsize=8, color="#444444")
        ax.set_xticks(range(len(plot_df)))
        ax.set_xticklabels(plot_df["Model"], rotation=25, ha="right")
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Error (lower is better)")
    fig.suptitle("Seed-aware summary for mainline and key ablations", y=0.98, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(RESULTS_ROOT / "model_seed_summary_errorbars.png", bbox_inches="tight")
    plt.close(fig)

    print(f"[summary] wrote {csv_path}", flush=True)
    print(f"[summary] wrote {markdown_path}", flush=True)


def run(models: Iterable[str], seeds: Iterable[int]) -> None:
    for model_name in models:
        for seed in seeds:
            _run_one(model_name, seed)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Complete 3-seed closure runs and summarize them.")
    parser.add_argument("--mode", choices=("run", "summarize", "run-and-summarize"), default="run-and-summarize")
    parser.add_argument("--models", nargs="*", default=list(TARGET_MODELS))
    parser.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.mode in {"run", "run-and-summarize"}:
        run(args.models, args.seeds)
    if args.mode in {"summarize", "run-and-summarize"}:
        summarize()


if __name__ == "__main__":
    main()
