from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training_scripts.build_causal_forecasting_dataset import (
    build_rasterizer,
    build_regular_grid,
    build_time_features,
    build_time_splits,
    collect_train_descriptor_maps,
    load_raw_csv,
    rasterize_all_displacement,
    rasterize_many_values,
    save_json,
)
from training_scripts.build_ireland_multitile_causal_dataset import (
    CHANNELS_JOINT_6CH,
    build_samples_for_origins_with_time_mask,
    finalize_running_stats,
    initialize_variant_memmaps,
    save_variant_split_artifacts,
    update_running_stats,
)


TILE_PATTERN = re.compile(r"^EGMS_L3_(E\d+N\d+)_100km_U_\d{4}_\d{4}_\d+\.csv$")
DEFAULT_TARGETS = {"Ireland": ["E30N34", "E33N36"], "UK": ["E35N33", "E34N38"]}


def default_config(project_root: Path) -> dict[str, Any]:
    return {
        "extracted_root": project_root / "data" / "raw" / "uk_ireland_ortho_extracted",
        "reference_root": project_root / "data" / "processed" / "ireland_multitile_u_joint_e32n34",
        "output_root": project_root / "data" / "processed" / "external_phase1",
        "experiments_root": project_root / "experiments_external_phase1",
        "target_size": (64, 64),
        "T_in": 10,
        "T_out": 10,
        "train_ratio": 0.8,
        "val_ratio": 0.1,
        "test_ratio": 0.1,
        "interp_method": "linear",
        "fill_value": 0.0,
        "norm_eps": 1e-6,
        "ridge_eps": 1e-6,
        "date_col_start": 11,
        "joint_variant": "joint_6ch_time_mask",
        "min_neighbor_tiles": 3,
        "max_neighbor_tiles": 5,
    }


def resolve_config(config: dict[str, Any] | None = None) -> dict[str, Any]:
    resolved = default_config(PROJECT_ROOT)
    if config:
        resolved.update(config)
    for key in ("extracted_root", "reference_root", "output_root", "experiments_root"):
        resolved[key] = Path(resolved[key]).resolve()
    resolved["target_size"] = tuple(int(x) for x in resolved["target_size"])
    for key in ("T_in", "T_out", "date_col_start", "min_neighbor_tiles", "max_neighbor_tiles"):
        resolved[key] = int(resolved[key])
    for key in ("train_ratio", "val_ratio", "test_ratio", "fill_value", "norm_eps", "ridge_eps"):
        resolved[key] = float(resolved[key])
    return resolved


def load_reference_context(config: dict[str, Any]) -> tuple[pd.DatetimeIndex, set[str]]:
    dates = pd.DatetimeIndex(np.load(config["reference_root"] / "metadata" / "dates.npy"))
    split_cfg = json.loads((config["reference_root"] / "metadata" / "split_config.json").read_text(encoding="utf-8"))
    return dates, set(split_cfg["tiles"].keys())


def tile_coord(tile_id: str) -> tuple[int, int]:
    match = re.fullmatch(r"E(\d+)N(\d+)", tile_id)
    if match is None:
        raise ValueError(f"Unsupported tile id format: {tile_id}")
    return int(match.group(1)), int(match.group(2))


def discover_canonical_csvs(config: dict[str, Any]) -> dict[str, Path]:
    tile_map: dict[str, Path] = {}
    for csv_path in sorted(config["extracted_root"].rglob("*.csv")):
        if "(" in csv_path.name or ")" in csv_path.name:
            continue
        match = TILE_PATTERN.match(csv_path.name)
        if match is not None:
            tile_map.setdefault(match.group(1), csv_path.resolve())
    if not tile_map:
        raise FileNotFoundError("No canonical EGMS Ortho U CSV files were found")
    return dict(sorted(tile_map.items()))


def compute_screening_rows(config: dict[str, Any]) -> list[dict[str, Any]]:
    csv_paths = discover_canonical_csvs(config)
    reference_dates, ireland_tiles = load_reference_context(config)
    split = build_time_splits(
        T=len(reference_dates),
        T_in=config["T_in"],
        T_out=config["T_out"],
        train_ratio=config["train_ratio"],
        val_ratio=config["val_ratio"],
        test_ratio=config["test_ratio"],
    )
    reference_date_set = set(reference_dates)
    rows: list[dict[str, Any]] = []
    for tile_id, csv_path in csv_paths.items():
        raw = load_raw_csv(csv_path, config["date_col_start"])
        dates = pd.DatetimeIndex(raw["dates"])
        obs_mask = np.isfinite(raw["all_disp_data"]).astype(np.float32)
        date_to_idx = {pd.Timestamp(date): idx for idx, date in enumerate(dates)}
        aligned_obs = np.zeros((obs_mask.shape[0], len(reference_dates)), dtype=np.float32)
        for g_idx, g_date in enumerate(reference_dates):
            src_idx = date_to_idx.get(pd.Timestamp(g_date))
            if src_idx is not None:
                aligned_obs[:, g_idx] = obs_mask[:, src_idx]
        points = raw["points"].astype(np.float32)
        grid_x, grid_y = build_regular_grid(points, config["target_size"])
        rasterizer = build_rasterizer(points, grid_x, grid_y, method=config["interp_method"], fill_value=config["fill_value"])
        time_mask_maps = np.clip(rasterize_many_values(aligned_obs, rasterizer), 0.0, 1.0).astype(np.float32)
        x_coord, y_coord = tile_coord(tile_id)
        rows.append(
            {
                "region": "Ireland" if tile_id in ireland_tiles else "UK",
                "tile": tile_id,
                "x": x_coord,
                "y": y_coord,
                "csv_path": str(csv_path),
                "total_steps": int(len(dates)),
                "steps_on_reference_calendar": int(sum(pd.Timestamp(date) in reference_date_set for date in dates)),
                "num_points": int(points.shape[0]),
                "train_windows": int(len(split["origins_train"])),
                "val_windows": int(len(split["origins_val"])),
                "test_windows": int(len(split["origins_test"])),
                "train_coverage_ratio": float(time_mask_maps[split["I_tr"]].mean()),
                "all_coverage_ratio": float(time_mask_maps.mean()),
            }
        )
    for region in ("Ireland", "UK"):
        region_rows = [row for row in rows if row["region"] == region]
        coords = {row["tile"]: (row["x"], row["y"]) for row in region_rows}
        for row in region_rows:
            x_coord, y_coord = row["x"], row["y"]
            n1 = [tile for tile, (tx, ty) in coords.items() if tile != row["tile"] and max(abs(tx - x_coord), abs(ty - y_coord)) <= 1]
            n2 = [tile for tile, (tx, ty) in coords.items() if tile != row["tile"] and max(abs(tx - x_coord), abs(ty - y_coord)) <= 2]
            row["neighbors_r1"] = len(n1)
            row["neighbors_r2"] = len(n2)
            row["neighbor_tiles_r1"] = sorted(n1)
            row["neighbor_tiles_r2"] = sorted(n2)
    return sorted(rows, key=lambda row: (row["region"], row["tile"]))


def screening_row_map(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {row["tile"]: row for row in rows}


def assert_target_rules(row: dict[str, Any], config: dict[str, Any]) -> None:
    if row["tile"] == "E32N34":
        raise ValueError("Phase I targets must not reuse E32N34")
    if min(row["train_windows"], row["val_windows"], row["test_windows"]) <= 0:
        raise ValueError(f"Target {row['tile']} has empty train/val/test windows")
    if row["train_coverage_ratio"] < 0.75:
        raise ValueError(f"Target {row['tile']} failed the minimum coverage rule")
    if row["neighbors_r2"] < config["min_neighbor_tiles"]:
        raise ValueError(f"Target {row['tile']} does not have enough nearby tiles")


def choose_neighbor_pool(target_tile: str, rows_by_tile: dict[str, dict[str, Any]], config: dict[str, Any]) -> list[str]:
    target_row = rows_by_tile[target_tile]
    target_x, target_y = target_row["x"], target_row["y"]
    region = target_row["region"]
    candidates = [row for row in rows_by_tile.values() if row["tile"] != target_tile and row["region"] == region]

    def key(row: dict[str, Any]) -> tuple[int, int, float, int, str]:
        chebyshev = max(abs(row["x"] - target_x), abs(row["y"] - target_y))
        manhattan = abs(row["x"] - target_x) + abs(row["y"] - target_y)
        return (chebyshev, manhattan, -row["train_coverage_ratio"], -row["num_points"], row["tile"])

    within_r1 = [row for row in candidates if max(abs(row["x"] - target_x), abs(row["y"] - target_y)) <= 1]
    within_r2 = [row for row in candidates if max(abs(row["x"] - target_x), abs(row["y"] - target_y)) <= 2]
    chosen = sorted(within_r1, key=key)[: config["max_neighbor_tiles"]]
    if len(chosen) < config["min_neighbor_tiles"]:
        already = {row["tile"] for row in chosen}
        spillover = [row for row in sorted(within_r2, key=key) if row["tile"] not in already]
        chosen.extend(spillover[: config["max_neighbor_tiles"] - len(chosen)])
    if len(chosen) < config["min_neighbor_tiles"]:
        raise ValueError(f"Unable to form a regional pool for {target_tile}")
    return [target_tile] + [row["tile"] for row in chosen]


def select_targets(rows: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    rows_by_tile = screening_row_map(rows)
    notes = {
        "E30N34": "Ireland lowland / coastal-leaning candidate with strong coverage and a dense nearby pool.",
        "E33N36": "Ireland more northeasterly / less E32N34-like candidate with high coverage and an adequate pool.",
        "E35N33": "UK lower-latitude candidate with excellent coverage and a dense local pool.",
        "E34N38": "UK higher-latitude / more complex cluster candidate with excellent coverage and many nearby tiles.",
    }
    selection: dict[str, list[dict[str, Any]]] = {"Ireland": [], "UK": []}
    for region, targets in DEFAULT_TARGETS.items():
        for tile in targets:
            row = dict(rows_by_tile[tile])
            assert_target_rules(row, config)
            row["regional_pool_tiles"] = choose_neighbor_pool(tile, rows_by_tile, config)
            row["notes"] = notes[tile]
            selection[region].append(row)
    return selection


def write_reports(rows: list[dict[str, Any]], selection: dict[str, list[dict[str, Any]]], summary_dir: Path) -> None:
    summary_dir.mkdir(parents=True, exist_ok=True)
    (summary_dir / "target_screening.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with (summary_dir / "target_screening.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["region", "tile", "total_steps", "steps_on_reference_calendar", "num_points", "train_windows", "val_windows", "test_windows", "train_coverage_ratio", "all_coverage_ratio", "neighbors_r1", "neighbors_r2"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in writer.fieldnames})
    md_lines = [
        "# Phase I target screening",
        "",
        "| Region | Candidate tile | Total steps | Train windows | Val windows | Test windows | Coverage ratio | Neighbor tiles available (r1/r2) | Keep? | Notes |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    keep_set = {row["tile"] for region_rows in selection.values() for row in region_rows}
    for row in rows:
        keep = "Y" if row["tile"] in keep_set else "N"
        notes = next((sel["notes"] for region_rows in selection.values() for sel in region_rows if sel["tile"] == row["tile"]), "")
        md_lines.append(f"| {row['region']} | {row['tile']} | {row['total_steps']} | {row['train_windows']} | {row['val_windows']} | {row['test_windows']} | {row['train_coverage_ratio']:.3f} | {row['neighbors_r1']}/{row['neighbors_r2']} | {keep} | {notes} |")
    (summary_dir / "target_screening.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    selection_payload = {region: [{"tile": row["tile"], "regional_pool_tiles": row["regional_pool_tiles"], "notes": row["notes"]} for row in region_rows] for region, region_rows in selection.items()}
    (summary_dir / "target_selection.json").write_text(json.dumps(selection_payload, indent=2), encoding="utf-8")
    selection_lines = [
        "# Phase I target selection",
        "",
        "| Region | Target tile | Coverage ratio | Points | Regional pool tiles | Notes |",
        "| --- | --- | ---: | ---: | --- | --- |",
    ]
    for region, region_rows in selection.items():
        for row in region_rows:
            selection_lines.append(f"| {region} | {row['tile']} | {row['train_coverage_ratio']:.3f} | {row['num_points']} | {', '.join(row['regional_pool_tiles'])} | {row['notes']} |")
    (summary_dir / "target_selection.md").write_text("\n".join(selection_lines) + "\n", encoding="utf-8")

    template_lines = [
        "# Phase I result table templates",
        "",
        "## Table 1: Complete main summary",
        "",
        "| Region | Target tile | Model | Training pool | RMSE | MAE | R² | RMSE@t+10 | Best epoch | Notes |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    target_rows = [(region, row["tile"]) for region, region_rows in selection.items() for row in region_rows]
    for region, tile in target_rows:
        template_lines.extend([f"| {region} | {tile} | Local single-tile APT | target tile only |  |  |  |  |  |  |", f"| {region} | {tile} | Regional multi-tile APT | local regional pool |  |  |  |  |  |  |", f"| {region} | {tile} | AC-STGCN | local regional pool |  |  |  |  |  |  |"])
    template_lines.extend(["", "## Table 2: Delta summary", "", "| Region | Target tile | ΔRMSE (multi-tile APT - single-tile APT) | ΔRMSE@t+10 | ΔRMSE (multi-tile APT - AC-STGCN) | ΔRMSE@t+10 | Main reading |", "| --- | --- | ---: | ---: | ---: | ---: | --- |"])
    for region, tile in target_rows:
        template_lines.append(f"| {region} | {tile} |  |  |  |  |  |")
    template_lines.extend(["", "## Table 3: Paper-ready compact table", "", "| Region | Target tile | Single-tile APT | Multi-tile APT | AC-STGCN | Main reading |", "| --- | --- | ---: | ---: | ---: | --- |"])
    for region, tile in target_rows:
        template_lines.append(f"| {region} | {tile} |  |  |  |  |")
    template_lines.append("| Mean | -- |  |  |  | -- |")
    (summary_dir / "phase1_result_tables_template.md").write_text("\n".join(template_lines) + "\n", encoding="utf-8")


def load_tile_payloads(tile_ids: list[str], csv_paths: dict[str, Path], reference_dates: pd.DatetimeIndex, config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    payloads: dict[str, dict[str, Any]] = {}
    for tile_id in tile_ids:
        raw = load_raw_csv(csv_paths[tile_id], config["date_col_start"])
        dates = pd.DatetimeIndex(raw["dates"])
        disp = np.nan_to_num(raw["all_disp_data"], nan=0.0).astype(np.float32)
        obs_mask = np.isfinite(raw["all_disp_data"]).astype(np.float32)
        date_to_idx = {pd.Timestamp(date): idx for idx, date in enumerate(dates)}
        aligned_disp = np.zeros((disp.shape[0], len(reference_dates)), dtype=np.float32)
        aligned_obs = np.zeros((obs_mask.shape[0], len(reference_dates)), dtype=np.float32)
        for g_idx, g_date in enumerate(reference_dates):
            src_idx = date_to_idx.get(pd.Timestamp(g_date))
            if src_idx is not None:
                aligned_disp[:, g_idx] = disp[:, src_idx]
                aligned_obs[:, g_idx] = obs_mask[:, src_idx]
        payloads[tile_id] = {"csv_path": csv_paths[tile_id], "points": raw["points"].astype(np.float32), "all_disp_data": aligned_disp, "obs_mask": aligned_obs}
    return payloads


def build_dataset_for_pool(target_tile: str, tile_ids: list[str], csv_paths: dict[str, Path], reference_dates: pd.DatetimeIndex, output_root: Path, region: str, dataset_mode: str, config: dict[str, Any]) -> dict[str, Any]:
    split = build_time_splits(T=len(reference_dates), T_in=config["T_in"], T_out=config["T_out"], train_ratio=config["train_ratio"], val_ratio=config["val_ratio"], test_ratio=config["test_ratio"])
    payloads = load_tile_payloads(tile_ids, csv_paths, reference_dates, config)
    tile_index_map = {tile_id: idx for idx, tile_id in enumerate(tile_ids)}
    disp_acc = {"sum": 0.0, "sq_sum": 0.0, "count": 0}
    desc_acc = {"velocity": {"sum": 0.0, "sq_sum": 0.0, "count": 0}, "acceleration": {"sum": 0.0, "sq_sum": 0.0, "count": 0}}
    per_tile_cache: dict[str, dict[str, Any]] = {}
    target_grid_x = target_grid_y = target_disp_maps = target_time_mask_maps = None

    for tile_id in tile_ids:
        payload = payloads[tile_id]
        grid_x, grid_y = build_regular_grid(payload["points"], config["target_size"])
        rasterizer = build_rasterizer(payload["points"], grid_x, grid_y, method=config["interp_method"], fill_value=config["fill_value"])
        maps_disp = rasterize_all_displacement(payload["all_disp_data"], rasterizer)
        time_mask_maps = np.clip(rasterize_many_values(payload["obs_mask"], rasterizer), 0.0, 1.0).astype(np.float32)
        update_running_stats(disp_acc, maps_disp[split["I_tr"]])
        descriptor_cache: dict[int, dict[str, np.ndarray]] = {}
        train_desc_main, _ = collect_train_descriptor_maps(origins=split["origins_train"], all_disp_data=payload["all_disp_data"], dates=reference_dates, T_in=config["T_in"], use_seasonality=False, descriptor_cache=descriptor_cache, rasterizer=rasterizer, ridge_eps=config["ridge_eps"])
        for key, arr in train_desc_main.items():
            update_running_stats(desc_acc[key], arr)
        per_tile_cache[tile_id] = {"rasterizer": rasterizer, "maps_disp": maps_disp, "time_mask_maps": time_mask_maps, "descriptor_cache": descriptor_cache}
        if tile_id == target_tile:
            target_grid_x, target_grid_y = grid_x.astype(np.float32), grid_y.astype(np.float32)
            target_disp_maps, target_time_mask_maps = maps_disp.astype(np.float32), time_mask_maps.astype(np.float32)

    mu_disp, std_disp = finalize_running_stats(disp_acc, config["norm_eps"])
    desc_stats = {key: {"mu": finalize_running_stats(desc_acc[key], config["norm_eps"])[0], "std": finalize_running_stats(desc_acc[key], config["norm_eps"])[1]} for key in desc_acc}
    if target_grid_x is None or target_grid_y is None or target_disp_maps is None or target_time_mask_maps is None:
        raise RuntimeError(f"Target artifacts were not prepared for {target_tile}")

    T_in, T_out = config["T_in"], config["T_out"]
    height, width = config["target_size"]
    variant = config["joint_variant"]
    train_count, val_count, test_count = len(split["origins_train"]) * len(tile_ids), len(split["origins_val"]), len(split["origins_test"])
    output_root.mkdir(parents=True, exist_ok=True)
    metadata_dir, grids_dir = output_root / "metadata", output_root / "grids"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    grids_dir.mkdir(parents=True, exist_ok=True)
    memmaps_X = initialize_variant_memmaps(output_root, variant, {"train": (train_count, T_in, len(CHANNELS_JOINT_6CH), height, width), "val": (val_count, T_in, len(CHANNELS_JOINT_6CH), height, width), "test": (test_count, T_in, len(CHANNELS_JOINT_6CH), height, width)}, prefix="X")
    memmaps_Y = initialize_variant_memmaps(output_root, variant, {"train": (train_count, T_out, 1, height, width), "val": (val_count, T_out, 1, height, width), "test": (test_count, T_out, 1, height, width)}, prefix="Y")
    meta = {split_name: {"origins": np.empty((count,), dtype=np.int64), "tile_index": np.empty((count,), dtype=np.int64)} for split_name, count in (("train", train_count), ("val", val_count), ("test", test_count))}
    time_features = build_time_features(reference_dates)
    tile_summaries: dict[str, dict[str, Any]] = {}
    train_offset = 0

    for tile_id in tile_ids:
        payload = payloads[tile_id]
        cache = per_tile_cache[tile_id]
        maps_disp_norm = ((cache["maps_disp"] - mu_disp) / max(std_disp, config["norm_eps"])).astype(np.float32)
        train_X, train_Y = build_samples_for_origins_with_time_mask(origins=split["origins_train"], all_disp_data=payload["all_disp_data"], maps_disp_norm=maps_disp_norm, time_mask_maps=cache["time_mask_maps"], dates=reference_dates, time_features=time_features, T_in=T_in, T_out=T_out, desc_stats=desc_stats, descriptor_cache=cache["descriptor_cache"], rasterizer=cache["rasterizer"], norm_eps=config["norm_eps"], ridge_eps=config["ridge_eps"])
        end = train_offset + train_X.shape[0]
        memmaps_X["X_train"][train_offset:end] = train_X
        memmaps_Y["Y_train"][train_offset:end] = train_Y
        meta["train"]["origins"][train_offset:end] = split["origins_train"]
        meta["train"]["tile_index"][train_offset:end] = tile_index_map[tile_id]
        train_offset = end
        tile_summaries[tile_id] = {"csv_path": str(payload["csv_path"]), "num_points": int(payload["points"].shape[0]), "train_samples": int(len(split["origins_train"])), "val_samples": int(len(split["origins_val"])), "test_samples": int(len(split["origins_test"])), "centroid": payload["points"].mean(axis=0).astype(np.float64).tolist()}

    target_payload, target_cache = payloads[target_tile], per_tile_cache[target_tile]
    target_maps_disp_norm = ((target_cache["maps_disp"] - mu_disp) / max(std_disp, config["norm_eps"])).astype(np.float32)
    for split_name in ("val", "test"):
        split_X, split_Y = build_samples_for_origins_with_time_mask(origins=split[f"origins_{split_name}"], all_disp_data=target_payload["all_disp_data"], maps_disp_norm=target_maps_disp_norm, time_mask_maps=target_cache["time_mask_maps"], dates=reference_dates, time_features=time_features, T_in=T_in, T_out=T_out, desc_stats=desc_stats, descriptor_cache=target_cache["descriptor_cache"], rasterizer=target_cache["rasterizer"], norm_eps=config["norm_eps"], ridge_eps=config["ridge_eps"])
        memmaps_X[f"X_{split_name}"][:] = split_X
        memmaps_Y[f"Y_{split_name}"][:] = split_Y
        meta[split_name]["origins"][:] = split[f"origins_{split_name}"]
        meta[split_name]["tile_index"][:] = tile_index_map[target_tile]

    for split_name in ("train", "val", "test"):
        save_variant_split_artifacts(output_root, variant, split_name, meta[split_name]["origins"], meta[split_name]["tile_index"])
    np.save(metadata_dir / "dates.npy", np.array(reference_dates, dtype="datetime64[ns]"))
    np.save(metadata_dir / "grid_x.npy", target_grid_x.astype(np.float32))
    np.save(metadata_dir / "grid_y.npy", target_grid_y.astype(np.float32))
    np.save(grids_dir / "disp_maps.npy", target_disp_maps.astype(np.float32))
    np.save(grids_dir / "time_mask_maps.npy", target_time_mask_maps.astype(np.float32))
    save_json(metadata_dir / "channels.json", {variant: CHANNELS_JOINT_6CH})
    save_json(metadata_dir / "normalization_stats.json", {"mu_disp": float(mu_disp), "std_disp": float(std_disp)})
    save_json(metadata_dir / "descriptor_stats.json", {k: {"mu": float(v["mu"]), "std": float(v["std"])} for k, v in desc_stats.items()})
    save_json(metadata_dir / "tile_labels.json", tile_ids)
    save_json(metadata_dir / "split_config.json", {"config": {"target_size": list(config["target_size"]), "T_in": T_in, "T_out": T_out, "train_ratio": config["train_ratio"], "val_ratio": config["val_ratio"], "test_ratio": config["test_ratio"], "interp_method": config["interp_method"], "fill_value": config["fill_value"], "norm_eps": config["norm_eps"], "ridge_eps": config["ridge_eps"], "target_tile": target_tile, "component": "U", "dataset_mode": dataset_mode, "region": region}, "joint_variant": variant, "global_dates_length": int(len(reference_dates)), "tiles": tile_summaries, "regional_pool_tiles": tile_ids})
    save_json(metadata_dir / "sanity_checks.json", {"global_calendar_regular_6day": bool(np.all(np.diff(reference_dates.values).astype("timedelta64[D]") == np.timedelta64(6, "D"))), "target_tile_present": True, "joint_train_nonempty": bool(train_count > 0), "target_val_nonempty": bool(val_count > 0), "target_test_nonempty": bool(test_count > 0), "disp_normalization_train_only": True, "descriptor_normalization_train_only": True, "time_mask_channel_included": True, "tile_embedding_metadata_included": True, "causal_windows_enforced": True})
    return {"output_root": str(output_root), "target_tile": target_tile, "dataset_mode": dataset_mode, "region": region, "num_tiles": len(tile_ids), "train_samples": int(train_count), "val_samples": int(val_count), "test_samples": int(test_count), "tile_labels": tile_ids}


def scaffold_experiment_dirs(selection: dict[str, list[dict[str, Any]]], experiments_root: Path) -> None:
    for region, region_rows in selection.items():
        region_dir = experiments_root / ("ireland_targets" if region == "Ireland" else "uk_targets")
        for row in region_rows:
            target_dir = region_dir / row["tile"]
            target_dir.mkdir(parents=True, exist_ok=True)
            for dirname in (f"apt_singletile_{row['tile']}_u_6ch", f"apt_multitile_{row['tile']}_u_6ch", f"acstgcn_multitile_{row['tile']}_u_6ch"):
                (target_dir / dirname).mkdir(parents=True, exist_ok=True)


def build_phase1(config: dict[str, Any], refresh_screening: bool = False) -> dict[str, Any]:
    summary_dir = config["experiments_root"] / "summary"
    screening_path = summary_dir / "target_screening.json"
    rows = compute_screening_rows(config) if refresh_screening or not screening_path.exists() else json.loads(screening_path.read_text(encoding="utf-8"))
    selection = select_targets(rows, config)
    write_reports(rows, selection, summary_dir)
    scaffold_experiment_dirs(selection, config["experiments_root"])
    csv_paths = discover_canonical_csvs(config)
    reference_dates, _ = load_reference_context(config)
    build_summaries: list[dict[str, Any]] = []
    for region, region_rows in selection.items():
        for row in region_rows:
            target_root = config["output_root"] / row["tile"]
            build_summaries.append(build_dataset_for_pool(row["tile"], [row["tile"]], csv_paths, reference_dates, target_root / "single_tile_u_6ch", region, "single_tile", config))
            build_summaries.append(build_dataset_for_pool(row["tile"], row["regional_pool_tiles"], csv_paths, reference_dates, target_root / "regional_multitile_u_6ch", region, "regional_multitile", config))
    (summary_dir / "dataset_build_summary.json").write_text(json.dumps(build_summaries, indent=2), encoding="utf-8")
    return {"screening": str(summary_dir / "target_screening.json"), "selection": str(summary_dir / "target_selection.json"), "dataset_build_summary": str(summary_dir / "dataset_build_summary.json")}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build external Phase I screening reports and datasets.")
    parser.add_argument("--refresh-screening", action="store_true")
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--experiments-root", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overrides: dict[str, Any] = {}
    if args.output_root is not None:
        overrides["output_root"] = args.output_root
    if args.experiments_root is not None:
        overrides["experiments_root"] = args.experiments_root
    config = resolve_config(overrides)
    summary = build_phase1(config, refresh_screening=args.refresh_screening)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
