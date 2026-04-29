from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training_scripts.build_causal_forecasting_dataset import (
    build_rasterizer,
    build_regular_grid,
    build_time_features,
    build_time_splits,
    collect_train_descriptor_maps,
    fit_descriptor_normalization,
    fit_disp_normalization,
    get_or_compute_descriptor_grid,
    load_raw_csv,
    normalize_array,
    normalize_descriptor_map,
    rasterize_all_displacement,
    rasterize_many_values,
    save_json,
)


CHANNELS_JOINT_6CH = [
    "disp",
    "velocity",
    "acceleration",
    "day_sin",
    "day_cos",
    "time_mask",
]


TILE_PATTERN = re.compile(r"EGMS_L3_(E\d+N\d+)_100km_U_\d{4}_\d{4}_\d+\.csv$")


def default_config(project_root: Path) -> dict[str, Any]:
    return {
        "raw_root": project_root / "data" / "raw",
        "extracted_root": project_root / "data" / "raw" / "ireland_ortho_extracted",
        "output_root": project_root / "data" / "processed" / "ireland_multitile_u_joint_e32n34",
        "component": "U",
        "target_tile": "E32N34",
        "joint_variant": "joint_6ch_time_mask",
        "target_variant": "target_6ch_time_mask",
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
    }


def resolve_config(config: dict[str, Any] | None = None) -> dict[str, Any]:
    project_root = Path(__file__).resolve().parents[1]
    resolved = default_config(project_root)
    if config:
        resolved.update(config)
    resolved["raw_root"] = Path(resolved["raw_root"]).resolve()
    resolved["extracted_root"] = Path(resolved["extracted_root"]).resolve()
    resolved["output_root"] = Path(resolved["output_root"]).resolve()
    resolved["target_size"] = tuple(int(x) for x in resolved["target_size"])
    resolved["T_in"] = int(resolved["T_in"])
    resolved["T_out"] = int(resolved["T_out"])
    resolved["train_ratio"] = float(resolved["train_ratio"])
    resolved["val_ratio"] = float(resolved["val_ratio"])
    resolved["test_ratio"] = float(resolved["test_ratio"])
    resolved["fill_value"] = float(resolved["fill_value"])
    resolved["norm_eps"] = float(resolved["norm_eps"])
    resolved["ridge_eps"] = float(resolved["ridge_eps"])
    resolved["date_col_start"] = int(resolved["date_col_start"])
    return resolved


def ensure_extracted_csvs(config: dict[str, Any]) -> None:
    extracted_root = config["extracted_root"]
    extracted_root.mkdir(parents=True, exist_ok=True)
    raw_root = config["raw_root"]
    zip_files = sorted(raw_root.glob("*.zip"))
    for zip_path in zip_files:
        if f"_100km_{config['component']}_" not in zip_path.name:
            continue
        tile_dir = extracted_root / zip_path.stem
        expected_csv = tile_dir / f"{zip_path.stem}.csv"
        if expected_csv.exists():
            continue
        from zipfile import ZipFile

        tile_dir.mkdir(parents=True, exist_ok=True)
        with ZipFile(zip_path, "r") as handle:
            handle.extractall(tile_dir)


def discover_tiles(config: dict[str, Any]) -> dict[str, Path]:
    ensure_extracted_csvs(config)
    tile_map: dict[str, Path] = {}

    for csv_path in sorted(config["extracted_root"].rglob("*.csv")):
        match = TILE_PATTERN.match(csv_path.name)
        if match:
            tile_map[match.group(1)] = csv_path.resolve()

    for csv_path in sorted(config["raw_root"].glob("*.csv")):
        match = TILE_PATTERN.match(csv_path.name)
        if match:
            tile_map.setdefault(match.group(1), csv_path.resolve())

    if not tile_map:
        raise FileNotFoundError("No U-component EGMS CSV files were found for Ireland-wide dataset building")
    if config["target_tile"] not in tile_map:
        raise KeyError(f"Target tile {config['target_tile']} was not found among discovered tiles")
    return dict(sorted(tile_map.items()))


def align_tile_to_global_dates(tile_obj: dict[str, Any], global_dates: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    date_to_idx = {pd.Timestamp(date): idx for idx, date in enumerate(tile_obj["dates"])}
    num_points = tile_obj["all_disp_data"].shape[0]
    T = len(global_dates)
    disp = np.zeros((num_points, T), dtype=np.float32)
    obs_mask = np.zeros((num_points, T), dtype=np.float32)

    for g_idx, g_date in enumerate(global_dates):
        src_idx = date_to_idx.get(pd.Timestamp(g_date))
        if src_idx is None:
            continue
        disp[:, g_idx] = tile_obj["all_disp_data"][:, src_idx]
        obs_mask[:, g_idx] = tile_obj["obs_mask"][:, src_idx]
    return disp, obs_mask


def build_global_calendar(tile_payloads: dict[str, dict[str, Any]]) -> pd.DatetimeIndex:
    all_dates: set[pd.Timestamp] = set()
    for payload in tile_payloads.values():
        all_dates.update(pd.Timestamp(date) for date in payload["dates"])
    return pd.DatetimeIndex(sorted(all_dates))


def update_running_stats(acc: dict[str, float], array: np.ndarray) -> None:
    arr64 = np.asarray(array, dtype=np.float64)
    acc["sum"] += float(arr64.sum())
    acc["sq_sum"] += float(np.square(arr64).sum())
    acc["count"] += int(arr64.size)


def finalize_running_stats(acc: dict[str, float], eps: float) -> tuple[float, float]:
    mean = acc["sum"] / max(acc["count"], 1)
    var = max(acc["sq_sum"] / max(acc["count"], 1) - mean * mean, 0.0)
    return np.float32(mean).item(), np.float32(max(var ** 0.5, eps)).item()


def build_samples_for_origins_with_time_mask(
    origins: np.ndarray,
    all_disp_data: np.ndarray,
    maps_disp_norm: np.ndarray,
    time_mask_maps: np.ndarray,
    dates: pd.DatetimeIndex,
    time_features: np.ndarray,
    T_in: int,
    T_out: int,
    desc_stats: dict[str, dict[str, float]],
    descriptor_cache: dict[int, dict[str, np.ndarray]],
    rasterizer: dict[str, Any],
    norm_eps: float,
    ridge_eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = maps_disp_norm.shape[1:]
    if len(origins) == 0:
        return (
            np.empty((0, T_in, len(CHANNELS_JOINT_6CH), height, width), dtype=np.float32),
            np.empty((0, T_out, 1, height, width), dtype=np.float32),
        )

    X = np.empty((len(origins), T_in, len(CHANNELS_JOINT_6CH), height, width), dtype=np.float32)
    Y = np.empty((len(origins), T_out, 1, height, width), dtype=np.float32)

    for sample_idx, origin in enumerate(origins):
        hist_idx = np.arange(origin - T_in + 1, origin + 1, dtype=np.int64)
        fut_idx = np.arange(origin + 1, origin + T_out + 1, dtype=np.int64)

        desc_grid = get_or_compute_descriptor_grid(
            origin=int(origin),
            all_disp_data=all_disp_data,
            dates=dates,
            T_in=T_in,
            use_seasonality=False,
            descriptor_cache=descriptor_cache,
            rasterizer=rasterizer,
            ridge_eps=ridge_eps,
        )

        velocity_rep = np.broadcast_to(
            normalize_descriptor_map(
                desc_grid["velocity"],
                desc_stats["velocity"]["mu"],
                desc_stats["velocity"]["std"],
                norm_eps=norm_eps,
            )[None, :, :],
            (T_in, height, width),
        ).astype(np.float32)
        acceleration_rep = np.broadcast_to(
            normalize_descriptor_map(
                desc_grid["acceleration"],
                desc_stats["acceleration"]["mu"],
                desc_stats["acceleration"]["std"],
                norm_eps=norm_eps,
            )[None, :, :],
            (T_in, height, width),
        ).astype(np.float32)
        day_sin = np.broadcast_to(time_features[hist_idx, 0][:, None, None], (T_in, height, width)).astype(np.float32)
        day_cos = np.broadcast_to(time_features[hist_idx, 1][:, None, None], (T_in, height, width)).astype(np.float32)
        hist_mask = np.clip(time_mask_maps[hist_idx], 0.0, 1.0).astype(np.float32)

        X[sample_idx] = np.stack(
            [
                maps_disp_norm[hist_idx],
                velocity_rep,
                acceleration_rep,
                day_sin,
                day_cos,
                hist_mask,
            ],
            axis=1,
        ).astype(np.float32)
        Y[sample_idx] = maps_disp_norm[fut_idx][:, None, :, :].astype(np.float32)
    return X, Y


def initialize_variant_memmaps(
    output_root: Path,
    variant: str,
    split_shapes: dict[str, tuple[int, ...]],
    prefix: str,
) -> dict[str, np.memmap]:
    variant_dir = output_root / variant
    variant_dir.mkdir(parents=True, exist_ok=True)
    memmaps: dict[str, np.memmap] = {}
    for split_name, shape in split_shapes.items():
        memmaps[f"{prefix}_{split_name}"] = open_memmap(
            variant_dir / f"{prefix}_{split_name}.npy",
            mode="w+",
            dtype=np.float32,
            shape=shape,
        )
    return memmaps


def save_variant_split_artifacts(
    output_root: Path,
    variant: str,
    split_name: str,
    origins: np.ndarray,
    tile_indices: np.ndarray,
) -> None:
    variant_dir = output_root / variant
    np.save(variant_dir / f"origins_{split_name}.npy", origins.astype(np.int64))
    np.savez_compressed(variant_dir / f"meta_{split_name}.npz", tile_index=tile_indices.astype(np.int64))


def build_dataset(config: dict[str, Any]) -> dict[str, Any]:
    tile_paths = discover_tiles(config)
    tile_ids = list(tile_paths.keys())
    tile_index_map = {tile_id: idx for idx, tile_id in enumerate(tile_ids)}

    tile_payloads: dict[str, dict[str, Any]] = {}
    for tile_id, csv_path in tile_paths.items():
        raw = load_raw_csv(csv_path, config["date_col_start"])
        dates = pd.DatetimeIndex(raw["dates"])
        disp = np.nan_to_num(raw["all_disp_data"], nan=0.0).astype(np.float32)
        obs_mask = np.isfinite(raw["all_disp_data"]).astype(np.float32)
        tile_payloads[tile_id] = {
            "csv_path": csv_path,
            "points": raw["points"].astype(np.float32),
            "all_disp_data": disp,
            "obs_mask": obs_mask,
            "dates": dates,
        }

    global_dates = build_global_calendar(tile_payloads)
    time_features = build_time_features(global_dates)
    global_is_regular_6day = bool(np.all(np.diff(global_dates.values).astype("timedelta64[D]") == np.timedelta64(6, "D")))

    split_info: dict[str, dict[str, Any]] = {}
    tile_summaries: dict[str, dict[str, Any]] = {}
    disp_acc = {"sum": 0.0, "sq_sum": 0.0, "count": 0}
    desc_acc = {
        "velocity": {"sum": 0.0, "sq_sum": 0.0, "count": 0},
        "acceleration": {"sum": 0.0, "sq_sum": 0.0, "count": 0},
    }
    target_grid_x: np.ndarray | None = None
    target_grid_y: np.ndarray | None = None

    for tile_id, payload in tile_payloads.items():
        aligned_disp, aligned_obs_mask = align_tile_to_global_dates(payload, global_dates)
        grid_x, grid_y = build_regular_grid(payload["points"], config["target_size"])
        rasterizer = build_rasterizer(
            payload["points"],
            grid_x,
            grid_y,
            method=config["interp_method"],
            fill_value=config["fill_value"],
        )
        maps_disp = rasterize_all_displacement(aligned_disp, rasterizer)
        time_mask_maps = np.clip(rasterize_many_values(aligned_obs_mask, rasterizer), 0.0, 1.0).astype(np.float32)
        tile_split = build_time_splits(
            T=len(global_dates),
            T_in=config["T_in"],
            T_out=config["T_out"],
            train_ratio=config["train_ratio"],
            val_ratio=config["val_ratio"],
            test_ratio=config["test_ratio"],
        )
        split_info[tile_id] = tile_split
        update_running_stats(disp_acc, maps_disp[tile_split["I_tr"]])

        descriptor_cache: dict[int, dict[str, np.ndarray]] = {}
        train_desc_main, _ = collect_train_descriptor_maps(
            origins=tile_split["origins_train"],
            all_disp_data=aligned_disp,
            dates=global_dates,
            T_in=config["T_in"],
            use_seasonality=False,
            descriptor_cache=descriptor_cache,
            rasterizer=rasterizer,
            ridge_eps=config["ridge_eps"],
        )
        for key, arr in train_desc_main.items():
            update_running_stats(desc_acc[key], arr)

        tile_summaries[tile_id] = {
            "csv_path": str(payload["csv_path"]),
            "num_points": int(payload["points"].shape[0]),
            "train_samples": int(len(tile_split["origins_train"])),
            "val_samples": int(len(tile_split["origins_val"])),
            "test_samples": int(len(tile_split["origins_test"])),
            "centroid": payload["points"].mean(axis=0).astype(np.float64).tolist(),
        }
        if tile_id == config["target_tile"]:
            target_grid_x = grid_x.astype(np.float32)
            target_grid_y = grid_y.astype(np.float32)

    mu_disp, std_disp = finalize_running_stats(disp_acc, config["norm_eps"])
    desc_stats = {
        key: {
            "mu": finalize_running_stats(desc_acc[key], config["norm_eps"])[0],
            "std": finalize_running_stats(desc_acc[key], config["norm_eps"])[1],
        }
        for key in desc_acc
    }

    if target_grid_x is None or target_grid_y is None:
        raise RuntimeError(f"Target tile {config['target_tile']} grid could not be determined")

    joint_train_count = sum(len(split_info[tile_id]["origins_train"]) for tile_id in tile_ids)
    target_split = split_info[config["target_tile"]]
    joint_val_count = len(target_split["origins_val"])
    joint_test_count = len(target_split["origins_test"])

    H, W = config["target_size"]
    T_in = config["T_in"]
    T_out = config["T_out"]
    C = len(CHANNELS_JOINT_6CH)

    output_root = config["output_root"]
    metadata_dir = output_root / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)

    joint_memmaps_X = initialize_variant_memmaps(
        output_root,
        config["joint_variant"],
        {
            "train": (joint_train_count, T_in, C, H, W),
            "val": (joint_val_count, T_in, C, H, W),
            "test": (joint_test_count, T_in, C, H, W),
        },
        prefix="X",
    )
    joint_memmaps_Y = initialize_variant_memmaps(
        output_root,
        config["joint_variant"],
        {
            "train": (joint_train_count, T_out, 1, H, W),
            "val": (joint_val_count, T_out, 1, H, W),
            "test": (joint_test_count, T_out, 1, H, W),
        },
        prefix="Y",
    )
    target_memmaps_X = initialize_variant_memmaps(
        output_root,
        config["target_variant"],
        {
            "train": (len(target_split["origins_train"]), T_in, C, H, W),
            "val": (joint_val_count, T_in, C, H, W),
            "test": (joint_test_count, T_in, C, H, W),
        },
        prefix="X",
    )
    target_memmaps_Y = initialize_variant_memmaps(
        output_root,
        config["target_variant"],
        {
            "train": (len(target_split["origins_train"]), T_out, 1, H, W),
            "val": (joint_val_count, T_out, 1, H, W),
            "test": (joint_test_count, T_out, 1, H, W),
        },
        prefix="Y",
    )

    joint_offsets = {"train": 0, "val": 0, "test": 0}
    target_offsets = {"train": 0, "val": 0, "test": 0}
    joint_meta = {
        "train": {
            "origins": np.empty((joint_train_count,), dtype=np.int64),
            "tile_index": np.empty((joint_train_count,), dtype=np.int64),
        },
        "val": {
            "origins": np.empty((joint_val_count,), dtype=np.int64),
            "tile_index": np.empty((joint_val_count,), dtype=np.int64),
        },
        "test": {
            "origins": np.empty((joint_test_count,), dtype=np.int64),
            "tile_index": np.empty((joint_test_count,), dtype=np.int64),
        },
    }
    target_meta = {
        "train": {
            "origins": np.empty((len(target_split["origins_train"]),), dtype=np.int64),
            "tile_index": np.empty((len(target_split["origins_train"]),), dtype=np.int64),
        },
        "val": {
            "origins": np.empty((joint_val_count,), dtype=np.int64),
            "tile_index": np.empty((joint_val_count,), dtype=np.int64),
        },
        "test": {
            "origins": np.empty((joint_test_count,), dtype=np.int64),
            "tile_index": np.empty((joint_test_count,), dtype=np.int64),
        },
    }

    for tile_id, payload in tile_payloads.items():
        aligned_disp, aligned_obs_mask = align_tile_to_global_dates(payload, global_dates)
        grid_x, grid_y = build_regular_grid(payload["points"], config["target_size"])
        rasterizer = build_rasterizer(
            payload["points"],
            grid_x,
            grid_y,
            method=config["interp_method"],
            fill_value=config["fill_value"],
        )
        maps_disp = rasterize_all_displacement(aligned_disp, rasterizer)
        maps_disp_norm = normalize_array(maps_disp, mu_disp, std_disp, config["norm_eps"])
        time_mask_maps = np.clip(rasterize_many_values(aligned_obs_mask, rasterizer), 0.0, 1.0).astype(np.float32)
        descriptor_cache: dict[int, dict[str, np.ndarray]] = {}
        tile_split = split_info[tile_id]
        tile_index = tile_index_map[tile_id]

        train_X, train_Y = build_samples_for_origins_with_time_mask(
            origins=tile_split["origins_train"],
            all_disp_data=aligned_disp,
            maps_disp_norm=maps_disp_norm,
            time_mask_maps=time_mask_maps,
            dates=global_dates,
            time_features=time_features,
            T_in=T_in,
            T_out=T_out,
            desc_stats=desc_stats,
            descriptor_cache=descriptor_cache,
            rasterizer=rasterizer,
            norm_eps=config["norm_eps"],
            ridge_eps=config["ridge_eps"],
        )
        train_n = train_X.shape[0]
        start = joint_offsets["train"]
        end = start + train_n
        joint_memmaps_X["X_train"][start:end] = train_X
        joint_memmaps_Y["Y_train"][start:end] = train_Y
        joint_meta["train"]["origins"][start:end] = tile_split["origins_train"]
        joint_meta["train"]["tile_index"][start:end] = tile_index
        joint_offsets["train"] = end

        if tile_id == config["target_tile"]:
            grids_dir = output_root / "grids"
            grids_dir.mkdir(parents=True, exist_ok=True)
            np.save(grids_dir / "disp_maps.npy", maps_disp.astype(np.float32))
            np.save(grids_dir / "time_mask_maps.npy", time_mask_maps.astype(np.float32))

            target_train_n = train_X.shape[0]
            target_memmaps_X["X_train"][:] = train_X
            target_memmaps_Y["Y_train"][:] = train_Y
            target_meta["train"]["origins"][:] = tile_split["origins_train"]
            target_meta["train"]["tile_index"][:] = tile_index
            target_offsets["train"] = target_train_n

            for split_name in ("val", "test"):
                split_X, split_Y = build_samples_for_origins_with_time_mask(
                    origins=tile_split[f"origins_{split_name}"],
                    all_disp_data=aligned_disp,
                    maps_disp_norm=maps_disp_norm,
                    time_mask_maps=time_mask_maps,
                    dates=global_dates,
                    time_features=time_features,
                    T_in=T_in,
                    T_out=T_out,
                    desc_stats=desc_stats,
                    descriptor_cache=descriptor_cache,
                    rasterizer=rasterizer,
                    norm_eps=config["norm_eps"],
                    ridge_eps=config["ridge_eps"],
                )
                joint_memmaps_X[f"X_{split_name}"][:] = split_X
                joint_memmaps_Y[f"Y_{split_name}"][:] = split_Y
                joint_meta[split_name]["origins"][:] = tile_split[f"origins_{split_name}"]
                joint_meta[split_name]["tile_index"][:] = tile_index
                joint_offsets[split_name] = split_X.shape[0]

                target_memmaps_X[f"X_{split_name}"][:] = split_X
                target_memmaps_Y[f"Y_{split_name}"][:] = split_Y
                target_meta[split_name]["origins"][:] = tile_split[f"origins_{split_name}"]
                target_meta[split_name]["tile_index"][:] = tile_index
                target_offsets[split_name] = split_X.shape[0]

    save_variant_split_artifacts(
        output_root,
        config["joint_variant"],
        "train",
        joint_meta["train"]["origins"],
        joint_meta["train"]["tile_index"],
    )
    save_variant_split_artifacts(
        output_root,
        config["joint_variant"],
        "val",
        joint_meta["val"]["origins"],
        joint_meta["val"]["tile_index"],
    )
    save_variant_split_artifacts(
        output_root,
        config["joint_variant"],
        "test",
        joint_meta["test"]["origins"],
        joint_meta["test"]["tile_index"],
    )
    save_variant_split_artifacts(
        output_root,
        config["target_variant"],
        "train",
        target_meta["train"]["origins"],
        target_meta["train"]["tile_index"],
    )
    save_variant_split_artifacts(
        output_root,
        config["target_variant"],
        "val",
        target_meta["val"]["origins"],
        target_meta["val"]["tile_index"],
    )
    save_variant_split_artifacts(
        output_root,
        config["target_variant"],
        "test",
        target_meta["test"]["origins"],
        target_meta["test"]["tile_index"],
    )

    np.save(metadata_dir / "dates.npy", np.array(global_dates, dtype="datetime64[ns]"))
    np.save(metadata_dir / "grid_x.npy", target_grid_x.astype(np.float32))
    np.save(metadata_dir / "grid_y.npy", target_grid_y.astype(np.float32))
    save_json(
        metadata_dir / "channels.json",
        {
            config["joint_variant"]: CHANNELS_JOINT_6CH,
            config["target_variant"]: CHANNELS_JOINT_6CH,
        },
    )
    save_json(metadata_dir / "normalization_stats.json", {"mu_disp": float(mu_disp), "std_disp": float(std_disp)})
    save_json(metadata_dir / "descriptor_stats.json", {k: {"mu": float(v["mu"]), "std": float(v["std"])} for k, v in desc_stats.items()})
    save_json(metadata_dir / "tile_labels.json", tile_ids)
    save_json(
        metadata_dir / "split_config.json",
        {
            "config": {
                "target_size": list(config["target_size"]),
                "T_in": T_in,
                "T_out": T_out,
                "train_ratio": config["train_ratio"],
                "val_ratio": config["val_ratio"],
                "test_ratio": config["test_ratio"],
                "interp_method": config["interp_method"],
                "fill_value": config["fill_value"],
                "norm_eps": config["norm_eps"],
                "ridge_eps": config["ridge_eps"],
                "target_tile": config["target_tile"],
                "component": config["component"],
            },
            "joint_variant": config["joint_variant"],
            "target_variant": config["target_variant"],
            "global_dates_length": int(len(global_dates)),
            "tiles": tile_summaries,
        },
    )
    save_json(
        metadata_dir / "sanity_checks.json",
        {
            "global_calendar_regular_6day": global_is_regular_6day,
            "target_tile_present": config["target_tile"] in tile_ids,
            "joint_train_nonempty": bool(joint_train_count > 0),
            "target_val_nonempty": bool(joint_val_count > 0),
            "target_test_nonempty": bool(joint_test_count > 0),
            "disp_normalization_train_only": True,
            "descriptor_normalization_train_only": True,
            "time_mask_channel_included": True,
            "tile_embedding_metadata_included": True,
        },
    )

    return {
        "output_root": str(output_root),
        "num_tiles": len(tile_ids),
        "target_tile": config["target_tile"],
        "joint_train_samples": int(joint_train_count),
        "target_train_samples": int(len(target_split["origins_train"])),
        "target_val_samples": int(joint_val_count),
        "target_test_samples": int(joint_test_count),
        "channels": CHANNELS_JOINT_6CH,
        "tile_labels": tile_ids,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build an Ireland-wide multi-tile causal forecasting dataset.")
    parser.add_argument("--target-tile", type=str, default="E32N34")
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--raw-root", type=Path, default=None)
    parser.add_argument("--extracted-root", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overrides: dict[str, Any] = {"target_tile": args.target_tile}
    if args.output_root is not None:
        overrides["output_root"] = args.output_root
    if args.raw_root is not None:
        overrides["raw_root"] = args.raw_root
    if args.extracted_root is not None:
        overrides["extracted_root"] = args.extracted_root

    config = resolve_config(overrides)
    summary = build_dataset(config)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
