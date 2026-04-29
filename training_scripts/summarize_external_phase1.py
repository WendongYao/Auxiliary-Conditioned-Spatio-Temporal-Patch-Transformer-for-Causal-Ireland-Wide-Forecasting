from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_ROOT = PROJECT_ROOT / "experiments_external_phase1"
SUMMARY_ROOT = EXPERIMENTS_ROOT / "summary"
MODEL_ORDER = {
    "Local single-tile APT": 0,
    "Regional multi-tile APT": 1,
    "AC-STGCN": 2,
}


@dataclass(frozen=True)
class RunSpec:
    region: str
    target_tile: str
    label: str
    training_pool: str
    rel_dir: str


RUN_SPECS: list[RunSpec] = [
    RunSpec("Ireland", "E30N34", "Local single-tile APT", "target tile only", r"ireland_targets\E30N34\apt_singletile_E30N34_u_6ch"),
    RunSpec("Ireland", "E30N34", "Regional multi-tile APT", "local regional pool", r"ireland_targets\E30N34\apt_multitile_E30N34_u_6ch"),
    RunSpec("Ireland", "E30N34", "AC-STGCN", "local regional pool", r"ireland_targets\E30N34\acstgcn_multitile_E30N34_u_6ch"),
    RunSpec("Ireland", "E33N36", "Local single-tile APT", "target tile only", r"ireland_targets\E33N36\apt_singletile_E33N36_u_6ch"),
    RunSpec("Ireland", "E33N36", "Regional multi-tile APT", "local regional pool", r"ireland_targets\E33N36\apt_multitile_E33N36_u_6ch"),
    RunSpec("Ireland", "E33N36", "AC-STGCN", "local regional pool", r"ireland_targets\E33N36\acstgcn_multitile_E33N36_u_6ch"),
    RunSpec("UK", "E35N33", "Local single-tile APT", "target tile only", r"uk_targets\E35N33\apt_singletile_E35N33_u_6ch"),
    RunSpec("UK", "E35N33", "Regional multi-tile APT", "local regional pool", r"uk_targets\E35N33\apt_multitile_E35N33_u_6ch"),
    RunSpec("UK", "E35N33", "AC-STGCN", "local regional pool", r"uk_targets\E35N33\acstgcn_multitile_E35N33_u_6ch"),
    RunSpec("UK", "E34N38", "Local single-tile APT", "target tile only", r"uk_targets\E34N38\apt_singletile_E34N38_u_6ch"),
    RunSpec("UK", "E34N38", "Regional multi-tile APT", "local regional pool", r"uk_targets\E34N38\apt_multitile_E34N38_u_6ch"),
    RunSpec("UK", "E34N38", "AC-STGCN", "local regional pool", r"uk_targets\E34N38\acstgcn_multitile_E34N38_u_6ch"),
]


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def infer_best_epoch(train_log_path: Path) -> tuple[int | None, float | None]:
    if not train_log_path.exists():
        return None, None
    best_epoch = None
    best_val = None
    with train_log_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            epoch = int(row["epoch"])
            val_loss = float(row["val_loss"])
            if best_val is None or val_loss < best_val:
                best_val = val_loss
                best_epoch = epoch
    return best_epoch, best_val


def read_run(spec: RunSpec) -> dict[str, Any]:
    run_dir = EXPERIMENTS_ROOT / spec.rel_dir
    metrics_test = load_json(run_dir / "metrics_test.json")
    metrics_val = load_json(run_dir / "metrics_val.json")
    best_epoch, best_val_loss = infer_best_epoch(run_dir / "train_log.csv")
    return {
        "region": spec.region,
        "target_tile": spec.target_tile,
        "model": spec.label,
        "training_pool": spec.training_pool,
        "run_dir": str(run_dir),
        "rmse": float(metrics_test["rmse"]),
        "mae": float(metrics_test["mae"]),
        "r2": float(metrics_test["r2"]),
        "rmse_t+10": float(metrics_test["rmse_t+10"]),
        "val_rmse": float(metrics_val["rmse"]),
        "val_mae": float(metrics_val["mae"]),
        "val_r2": float(metrics_val["r2"]),
        "val_rmse_t+10": float(metrics_val["rmse_t+10"]),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "notes": "",
    }


def main_reading(delta_vs_single: float, delta_vs_baseline: float) -> str:
    better_single = delta_vs_single < 0.0
    better_baseline = delta_vs_baseline < 0.0
    if better_single and better_baseline:
        return "multi-tile APT best"
    if better_single and not better_baseline:
        return "helps vs local, but AC-STGCN slightly better"
    if (not better_single) and better_baseline:
        return "beats AC-STGCN, but no local gain"
    return "no clear gain"


def format_float(value: float, digits: int = 6) -> str:
    return f"{value:.{digits}f}"


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_markdown(
    results_rows: list[dict[str, Any]],
    delta_rows: list[dict[str, Any]],
    compact_rows: list[dict[str, Any]],
    counts: dict[str, int],
    selected_targets: dict[str, Any],
) -> str:
    lines: list[str] = []
    lines.append("# External Phase I Summary")
    lines.append("")
    lines.append("## Scope")
    lines.append("")
    lines.append(
        "Phase I was executed as a protocol-matched external target validation package: for each selected target tile, we ran (1) local single-tile APT, "
        "(2) regional multi-tile APT, and (3) regional AC-STGCN under the same 6-channel causal U-only setup. "
        "This is not a frozen zero-shot transfer test; it is a matched external retraining comparison designed to test whether the multi-tile APT line remains beneficial away from E32N34."
    )
    lines.append("")
    lines.append("## Overall Reading")
    lines.append("")
    lines.append(
        f"Regional multi-tile APT outperformed local single-tile APT on {counts['better_than_single']}/4 target tiles and outperformed regional AC-STGCN on {counts['better_than_baseline']}/4 target tiles."
    )
    lines.append("")
    lines.append("## Selected Target Tiles")
    lines.append("")
    for region in ("Ireland", "UK"):
        for row in selected_targets[region]:
            pool = ", ".join(row["regional_pool_tiles"])
            lines.append(f"- `{row['tile']}` ({region}): pool = `{pool}`. {row['notes']}")
    lines.append("")
    if counts["better_than_single"] >= 3 or counts["better_than_baseline"] >= 3:
        verdict = "Go: the external validation is directionally strong enough to support inclusion as a supplementary external validation package."
    else:
        verdict = "No-go: the external validation remains too mixed for inclusion beyond an internal note."
    lines.append(f"**Phase I verdict:** {verdict}")
    lines.append("")
    lines.append("## Table A. Complete Main Summary")
    lines.append("")
    lines.append("| Region | Target tile | Model | Training pool | RMSE | MAE | R2 | RMSE@t+10 | Best epoch | Notes |")
    lines.append("| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |")
    for row in results_rows:
        best_epoch = "" if row["best_epoch"] is None else str(row["best_epoch"])
        lines.append(
            f"| {row['region']} | {row['target_tile']} | {row['model']} | {row['training_pool']} | "
            f"{format_float(row['rmse'])} | {format_float(row['mae'])} | {format_float(row['r2'])} | "
            f"{format_float(row['rmse_t+10'])} | {best_epoch} | {row['notes']} |"
        )
    lines.append("")
    lines.append("## Table B. Delta Summary")
    lines.append("")
    lines.append("> Lower is better; negative deltas indicate improvement.")
    lines.append("")
    lines.append("| Region | Target tile | Delta RMSE (multi-tile APT - single-tile APT) | Delta RMSE@t+10 | Delta RMSE (multi-tile APT - AC-STGCN) | Delta RMSE@t+10 | Main reading |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | --- |")
    for row in delta_rows:
        lines.append(
            f"| {row['region']} | {row['target_tile']} | {format_float(row['delta_rmse_vs_single'])} | "
            f"{format_float(row['delta_rmse_t10_vs_single'])} | {format_float(row['delta_rmse_vs_baseline'])} | "
            f"{format_float(row['delta_rmse_t10_vs_baseline'])} | {row['main_reading']} |"
        )
    lines.append("")
    lines.append("## Table C. Paper-Ready Compact RMSE Table")
    lines.append("")
    lines.append("| Region | Target tile | Single-tile APT | Multi-tile APT | AC-STGCN | Main reading |")
    lines.append("| --- | --- | ---: | ---: | ---: | --- |")
    for row in compact_rows:
        lines.append(
            f"| {row['region']} | {row['target_tile']} | {format_float(row['single_tile_apt_rmse'])} | "
            f"{format_float(row['multi_tile_apt_rmse'])} | {format_float(row['ac_stgcn_rmse'])} | {row['main_reading']} |"
        )
    mean_single = sum(row["single_tile_apt_rmse"] for row in compact_rows) / len(compact_rows)
    mean_multi = sum(row["multi_tile_apt_rmse"] for row in compact_rows) / len(compact_rows)
    mean_baseline = sum(row["ac_stgcn_rmse"] for row in compact_rows) / len(compact_rows)
    lines.append(
        f"| Mean | -- | {format_float(mean_single)} | {format_float(mean_multi)} | {format_float(mean_baseline)} | -- |"
    )
    lines.append("")
    lines.append("## Tile-wise Reading")
    lines.append("")
    for row in delta_rows:
        lines.append(
            f"- `{row['target_tile']}` ({row['region']}): {row['main_reading']}; "
            f"multi-tile APT changed RMSE by {format_float(row['delta_rmse_vs_single'])} vs local single-tile APT "
            f"and by {format_float(row['delta_rmse_vs_baseline'])} vs AC-STGCN."
        )
    lines.append("")
    lines.append("## Go / No-Go Decision")
    lines.append("")
    lines.append(
        "The predefined Phase I go criteria were: at least 3/4 tiles where multi-tile APT beats local single-tile APT, "
        "or at least 3/4 tiles where multi-tile APT beats AC-STGCN."
    )
    lines.append("")
    lines.append(
        f"Observed counts: `{counts['better_than_single']}/4` vs local single-tile APT and `{counts['better_than_baseline']}/4` vs AC-STGCN."
    )
    lines.append("")
    lines.append(f"**Decision:** {verdict}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    SUMMARY_ROOT.mkdir(parents=True, exist_ok=True)
    selected_targets = load_json(SUMMARY_ROOT / "target_selection.json")
    results_rows = [read_run(spec) for spec in RUN_SPECS]
    results_rows.sort(key=lambda row: (row["region"], row["target_tile"], MODEL_ORDER[row["model"]]))

    by_tile: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for row in results_rows:
        by_tile.setdefault((row["region"], row["target_tile"]), {})[row["model"]] = row

    delta_rows: list[dict[str, Any]] = []
    compact_rows: list[dict[str, Any]] = []
    better_than_single = 0
    better_than_baseline = 0
    for (region, target_tile), group in sorted(by_tile.items()):
        single = group["Local single-tile APT"]
        multi = group["Regional multi-tile APT"]
        baseline = group["AC-STGCN"]
        delta_rmse_vs_single = multi["rmse"] - single["rmse"]
        delta_rmse_t10_vs_single = multi["rmse_t+10"] - single["rmse_t+10"]
        delta_rmse_vs_baseline = multi["rmse"] - baseline["rmse"]
        delta_rmse_t10_vs_baseline = multi["rmse_t+10"] - baseline["rmse_t+10"]
        if delta_rmse_vs_single < 0.0:
            better_than_single += 1
        if delta_rmse_vs_baseline < 0.0:
            better_than_baseline += 1
        reading = main_reading(delta_rmse_vs_single, delta_rmse_vs_baseline)
        delta_rows.append(
            {
                "region": region,
                "target_tile": target_tile,
                "delta_rmse_vs_single": delta_rmse_vs_single,
                "delta_rmse_t10_vs_single": delta_rmse_t10_vs_single,
                "delta_rmse_vs_baseline": delta_rmse_vs_baseline,
                "delta_rmse_t10_vs_baseline": delta_rmse_t10_vs_baseline,
                "main_reading": reading,
            }
        )
        compact_rows.append(
            {
                "region": region,
                "target_tile": target_tile,
                "single_tile_apt_rmse": single["rmse"],
                "multi_tile_apt_rmse": multi["rmse"],
                "ac_stgcn_rmse": baseline["rmse"],
                "main_reading": reading,
            }
        )

    counts = {
        "better_than_single": better_than_single,
        "better_than_baseline": better_than_baseline,
    }

    write_json(SUMMARY_ROOT / "phase1_results_full.json", results_rows)
    write_json(SUMMARY_ROOT / "phase1_deltas.json", delta_rows)
    write_json(SUMMARY_ROOT / "phase1_compact_table.json", compact_rows)
    write_json(SUMMARY_ROOT / "phase1_go_no_go.json", counts)

    write_csv(
        SUMMARY_ROOT / "phase1_results_full.csv",
        results_rows,
        [
            "region",
            "target_tile",
            "model",
            "training_pool",
            "rmse",
            "mae",
            "r2",
            "rmse_t+10",
            "val_rmse",
            "val_mae",
            "val_r2",
            "val_rmse_t+10",
            "best_epoch",
            "best_val_loss",
            "run_dir",
            "notes",
        ],
    )
    write_csv(
        SUMMARY_ROOT / "phase1_deltas.csv",
        delta_rows,
        [
            "region",
            "target_tile",
            "delta_rmse_vs_single",
            "delta_rmse_t10_vs_single",
            "delta_rmse_vs_baseline",
            "delta_rmse_t10_vs_baseline",
            "main_reading",
        ],
    )
    write_csv(
        SUMMARY_ROOT / "phase1_compact_table.csv",
        compact_rows,
        [
            "region",
            "target_tile",
            "single_tile_apt_rmse",
            "multi_tile_apt_rmse",
            "ac_stgcn_rmse",
            "main_reading",
        ],
    )

    markdown = build_markdown(results_rows, delta_rows, compact_rows, counts, selected_targets)
    (SUMMARY_ROOT / "phase1_results.md").write_text(markdown, encoding="utf-8")


if __name__ == "__main__":
    main()
