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
    get_or_compute_descriptor_grid,
    load_raw_csv,
    normalize_array,
    normalize_descriptor_map,
    rasterize_all_displacement,
    rasterize_many_values,
    save_json,
)


CHANNELS_JOINT_UE_7CH = [
    "disp_u",
    "velocity_u",
    "acceleration_u",
    "disp_e",
    "day_sin",
    "day_cos",
    "time_mask",
]

CHANNELS_JOINT_UE_9CH = [
    "disp_u",
    "velocity_u",
    "acceleration_u",
    "disp_e",
    "velocity_e",
    "acceleration_e",
    "day_sin",
    "day_cos",
    "time_mask",
]


TILE_PATTERN = re.compile(r"EGMS_L3_(E\d+N\d+)_100km_([UE])_\d{4}_\d{4}_\d+\.csv$")


def default_output_root(project_root: Path, feature_mode: str) -> Path:
    return (
        project_root / "data" / "processed" / "ireland_multitile_ue9_joint_e32n34"
        if feature_mode == "9ch"
        else project_root / "data" / "processed" / "ireland_multitile_ue_joint_e32n34"
    )


def default_joint_variant(feature_mode: str) -> str:
    return "joint_9ch_ue" if feature_mode == "9ch" else "joint_7ch_ue"


def default_target_variant(feature_mode: str) -> str:
    return "target_9ch_ue" if feature_mode == "9ch" else "target_7ch_ue"


def channels_for_mode(feature_mode: str) -> list[str]:
    if feature_mode == "9ch":
        return CHANNELS_JOINT_UE_9CH
    if feature_mode == "7ch":
        return CHANNELS_JOINT_UE_7CH
    raise ValueError(f"Unsupported feature_mode: {feature_mode}")


def default_config(project_root: Path) -> dict[str, Any]:
    return {
        "raw_root": project_root / "data" / "raw",
        "extracted_root": project_root / "data" / "raw" / "ireland_ortho_extracted_ue",
        "feature_mode": "7ch",
        "output_root": default_output_root(project_root, "7ch"),
        "target_tile": "E32N34",
        "joint_variant": default_joint_variant("7ch"),
        "target_variant": default_target_variant("7ch"),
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
    resolved = default_config(PROJECT_ROOT)
    overrides = config or {}
    feature_mode = str(overrides.get("feature_mode", resolved["feature_mode"]))
    if "output_root" not in overrides:
        resolved["output_root"] = default_output_root(PROJECT_ROOT, feature_mode)
    if "joint_variant" not in overrides:
        resolved["joint_variant"] = default_joint_variant(feature_mode)
    if "target_variant" not in overrides:
        resolved["target_variant"] = default_target_variant(feature_mode)
    if config:
        resolved.update(config)
    resolved["feature_mode"] = str(resolved["feature_mode"])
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


def _clean_stem(path: Path) -> str:
    return re.sub(r" \(\d+\)$", "", path.stem)


def ensure_extracted_csvs(config: dict[str, Any], component: str) -> None:
    extracted_root = config["extracted_root"]
    extracted_root.mkdir(parents=True, exist_ok=True)
    for zip_path in sorted(config["raw_root"].glob(f"*_100km_{component}_*.zip")):
        clean_stem = _clean_stem(zip_path)
        tile_dir = extracted_root / clean_stem
        if tile_dir.exists() and any(tile_dir.glob("*.csv")):
            continue
        from zipfile import ZipFile

        tile_dir.mkdir(parents=True, exist_ok=True)
        with ZipFile(zip_path, "r") as handle:
            handle.extractall(tile_dir)


def discover_component_tiles(config: dict[str, Any], component: str) -> dict[str, Path]:
    ensure_extracted_csvs(config, component)
    tile_map: dict[str, Path] = {}
    for csv_path in sorted(config["extracted_root"].rglob("*.csv")):
        match = TILE_PATTERN.match(csv_path.name)
        if match and match.group(2) == component:
            tile_map[match.group(1)] = csv_path.resolve()
    for csv_path in sorted(config["raw_root"].glob("*.csv")):
        match = TILE_PATTERN.match(csv_path.name)
        if match and match.group(2) == component:
            tile_map.setdefault(match.group(1), csv_path.resolve())
    return dict(sorted(tile_map.items()))


def discover_paired_tiles(config: dict[str, Any]) -> dict[str, dict[str, Path]]:
    u_tiles = discover_component_tiles(config, "U")
    e_tiles = discover_component_tiles(config, "E")
    common_tiles = sorted(set(u_tiles) & set(e_tiles))
    if not common_tiles:
        raise FileNotFoundError("No paired U/E EGMS Ortho tiles were found.")
    if config["target_tile"] not in common_tiles:
        raise KeyError(f"Target tile {config['target_tile']} is missing from the paired U/E tile set.")
    return {tile_id: {"u": u_tiles[tile_id], "e": e_tiles[tile_id]} for tile_id in common_tiles}


def build_global_calendar(tile_payloads: dict[str, dict[str, Any]]) -> pd.DatetimeIndex:
    all_dates: set[pd.Timestamp] = set()
    for payload in tile_payloads.values():
        all_dates.update(pd.Timestamp(date) for date in payload["u_dates"])
        all_dates.update(pd.Timestamp(date) for date in payload["e_dates"])
    return pd.DatetimeIndex(sorted(all_dates))


def align_component_to_global_dates(
    disp: np.ndarray,
    obs_mask: np.ndarray,
    dates: pd.DatetimeIndex,
    global_dates: pd.DatetimeIndex,
) -> tuple[np.ndarray, np.ndarray]:
    date_to_idx = {pd.Timestamp(date): idx for idx, date in enumerate(dates)}
    num_points = disp.shape[0]
    T = len(global_dates)
    aligned_disp = np.zeros((num_points, T), dtype=np.float32)
    aligned_mask = np.zeros((num_points, T), dtype=np.float32)
    for g_idx, g_date in enumerate(global_dates):
        src_idx = date_to_idx.get(pd.Timestamp(g_date))
        if src_idx is None:
            continue
        aligned_disp[:, g_idx] = disp[:, src_idx]
        aligned_mask[:, g_idx] = obs_mask[:, src_idx]
    return aligned_disp, aligned_mask


def update_running_stats(acc: dict[str, float], array: np.ndarray) -> None:
    arr64 = np.asarray(array, dtype=np.float64)
    acc["sum"] += float(arr64.sum())
    acc["sq_sum"] += float(np.square(arr64).sum())
    acc["count"] += int(arr64.size)


def finalize_running_stats(acc: dict[str, float], eps: float) -> tuple[float, float]:
    mean = acc["sum"] / max(acc["count"], 1)
    var = max(acc["sq_sum"] / max(acc["count"], 1) - mean * mean, 0.0)
    return np.float32(mean).item(), np.float32(max(var ** 0.5, eps)).item()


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


def build_samples_for_origins_ue(
    origins: np.ndarray,
    all_disp_u: np.ndarray,
    all_disp_e: np.ndarray,
    maps_disp_u_norm: np.ndarray,
    maps_disp_e_norm: np.ndarray,
    time_mask_maps: np.ndarray,
    dates: pd.DatetimeIndex,
    time_features: np.ndarray,
    T_in: int,
    T_out: int,
    feature_mode: str,
    desc_stats_u: dict[str, dict[str, float]],
    desc_stats_e: dict[str, dict[str, float]],
    descriptor_cache_u: dict[int, dict[str, np.ndarray]],
    descriptor_cache_e: dict[int, dict[str, np.ndarray]],
    rasterizer_u: dict[str, Any],
    rasterizer_e: dict[str, Any],
    norm_eps: float,
    ridge_eps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    channels = channels_for_mode(feature_mode)
    height, width = maps_disp_u_norm.shape[1:]
    if len(origins) == 0:
        return (
            np.empty((0, T_in, len(channels), height, width), dtype=np.float32),
            np.empty((0, T_out, 1, height, width), dtype=np.float32),
            np.empty((0, T_out, 1, height, width), dtype=np.float32),
        )

    X = np.empty((len(origins), T_in, len(channels), height, width), dtype=np.float32)
    Y_u = np.empty((len(origins), T_out, 1, height, width), dtype=np.float32)
    Y_e = np.empty((len(origins), T_out, 1, height, width), dtype=np.float32)

    for sample_idx, origin in enumerate(origins):
        hist_idx = np.arange(origin - T_in + 1, origin + 1, dtype=np.int64)
        fut_idx = np.arange(origin + 1, origin + T_out + 1, dtype=np.int64)

        desc_grid_u = get_or_compute_descriptor_grid(
            origin=int(origin),
            all_disp_data=all_disp_u,
            dates=dates,
            T_in=T_in,
            use_seasonality=False,
            descriptor_cache=descriptor_cache_u,
            rasterizer=rasterizer_u,
            ridge_eps=ridge_eps,
        )
        desc_grid_e = None
        if feature_mode == "9ch":
            desc_grid_e = get_or_compute_descriptor_grid(
                origin=int(origin),
                all_disp_data=all_disp_e,
                dates=dates,
                T_in=T_in,
                use_seasonality=False,
                descriptor_cache=descriptor_cache_e,
                rasterizer=rasterizer_e,
                ridge_eps=ridge_eps,
            )

        velocity_rep_u = np.broadcast_to(
            normalize_descriptor_map(
                desc_grid_u["velocity"],
                desc_stats_u["velocity"]["mu"],
                desc_stats_u["velocity"]["std"],
                norm_eps=norm_eps,
            )[None, :, :],
            (T_in, height, width),
        ).astype(np.float32)
        acceleration_rep_u = np.broadcast_to(
            normalize_descriptor_map(
                desc_grid_u["acceleration"],
                desc_stats_u["acceleration"]["mu"],
                desc_stats_u["acceleration"]["std"],
                norm_eps=norm_eps,
            )[None, :, :],
            (T_in, height, width),
        ).astype(np.float32)
        day_sin = np.broadcast_to(time_features[hist_idx, 0][:, None, None], (T_in, height, width)).astype(np.float32)
        day_cos = np.broadcast_to(time_features[hist_idx, 1][:, None, None], (T_in, height, width)).astype(np.float32)
        hist_mask = np.clip(time_mask_maps[hist_idx], 0.0, 1.0).astype(np.float32)

        channels_sample = [
            maps_disp_u_norm[hist_idx],
            velocity_rep_u,
            acceleration_rep_u,
            maps_disp_e_norm[hist_idx],
        ]
        if feature_mode == "9ch" and desc_grid_e is not None:
            velocity_rep_e = np.broadcast_to(
                normalize_descriptor_map(
                    desc_grid_e["velocity"],
                    desc_stats_e["velocity"]["mu"],
                    desc_stats_e["velocity"]["std"],
                    norm_eps=norm_eps,
                )[None, :, :],
                (T_in, height, width),
            ).astype(np.float32)
            acceleration_rep_e = np.broadcast_to(
                normalize_descriptor_map(
                    desc_grid_e["acceleration"],
                    desc_stats_e["acceleration"]["mu"],
                    desc_stats_e["acceleration"]["std"],
                    norm_eps=norm_eps,
                )[None, :, :],
                (T_in, height, width),
            ).astype(np.float32)
            channels_sample.extend([velocity_rep_e, acceleration_rep_e])
        channels_sample.extend([day_sin, day_cos, hist_mask])

        X[sample_idx] = np.stack(channels_sample, axis=1).astype(np.float32)
        Y_u[sample_idx] = maps_disp_u_norm[fut_idx][:, None, :, :].astype(np.float32)
        Y_e[sample_idx] = maps_disp_e_norm[fut_idx][:, None, :, :].astype(np.float32)

    return X, Y_u, Y_e


def build_dataset(config: dict[str, Any]) -> dict[str, Any]:
    channels = channels_for_mode(config["feature_mode"])
    paired_paths = discover_paired_tiles(config)
    tile_ids = list(paired_paths.keys())
    tile_index_map = {tile_id: idx for idx, tile_id in enumerate(tile_ids)}

    tile_payloads: dict[str, dict[str, Any]] = {}
    for tile_id, component_paths in paired_paths.items():
        raw_u = load_raw_csv(component_paths["u"], config["date_col_start"])
        raw_e = load_raw_csv(component_paths["e"], config["date_col_start"])
        tile_payloads[tile_id] = {
            "u_path": component_paths["u"],
            "e_path": component_paths["e"],
            "points_u": raw_u["points"].astype(np.float32),
            "points_e": raw_e["points"].astype(np.float32),
            "disp_u": np.nan_to_num(raw_u["all_disp_data"], nan=0.0).astype(np.float32),
            "disp_e": np.nan_to_num(raw_e["all_disp_data"], nan=0.0).astype(np.float32),
            "obs_mask_u": np.isfinite(raw_u["all_disp_data"]).astype(np.float32),
            "obs_mask_e": np.isfinite(raw_e["all_disp_data"]).astype(np.float32),
            "u_dates": pd.DatetimeIndex(raw_u["dates"]),
            "e_dates": pd.DatetimeIndex(raw_e["dates"]),
        }

    global_dates = build_global_calendar(tile_payloads)
    time_features = build_time_features(global_dates)
    global_is_regular_6day = bool(np.all(np.diff(global_dates.values).astype("timedelta64[D]") == np.timedelta64(6, "D")))

    split_info: dict[str, dict[str, Any]] = {}
    tile_summaries: dict[str, dict[str, Any]] = {}
    disp_u_acc = {"sum": 0.0, "sq_sum": 0.0, "count": 0}
    disp_e_acc = {"sum": 0.0, "sq_sum": 0.0, "count": 0}
    desc_u_acc = {
        "velocity": {"sum": 0.0, "sq_sum": 0.0, "count": 0},
        "acceleration": {"sum": 0.0, "sq_sum": 0.0, "count": 0},
    }
    desc_e_acc = {
        "velocity": {"sum": 0.0, "sq_sum": 0.0, "count": 0},
        "acceleration": {"sum": 0.0, "sq_sum": 0.0, "count": 0},
    }
    target_grid_x: np.ndarray | None = None
    target_grid_y: np.ndarray | None = None

    for tile_id, payload in tile_payloads.items():
        aligned_disp_u, aligned_obs_u = align_component_to_global_dates(
            payload["disp_u"], payload["obs_mask_u"], payload["u_dates"], global_dates
        )
        aligned_disp_e, aligned_obs_e = align_component_to_global_dates(
            payload["disp_e"], payload["obs_mask_e"], payload["e_dates"], global_dates
        )

        grid_x, grid_y = build_regular_grid(payload["points_u"], config["target_size"])
        rasterizer_u = build_rasterizer(
            payload["points_u"],
            grid_x,
            grid_y,
            method=config["interp_method"],
            fill_value=config["fill_value"],
        )
        rasterizer_e = build_rasterizer(
            payload["points_e"],
            grid_x,
            grid_y,
            method=config["interp_method"],
            fill_value=config["fill_value"],
        )
        maps_disp_u = rasterize_all_displacement(aligned_disp_u, rasterizer_u)
        maps_disp_e = rasterize_all_displacement(aligned_disp_e, rasterizer_e)
        time_mask_u = np.clip(rasterize_many_values(aligned_obs_u, rasterizer_u), 0.0, 1.0).astype(np.float32)
        time_mask_e = np.clip(rasterize_many_values(aligned_obs_e, rasterizer_e), 0.0, 1.0).astype(np.float32)
        time_mask_joint = np.minimum(time_mask_u, time_mask_e).astype(np.float32)

        tile_split = build_time_splits(
            T=len(global_dates),
            T_in=config["T_in"],
            T_out=config["T_out"],
            train_ratio=config["train_ratio"],
            val_ratio=config["val_ratio"],
            test_ratio=config["test_ratio"],
        )
        split_info[tile_id] = tile_split
        update_running_stats(disp_u_acc, maps_disp_u[tile_split["I_tr"]])
        update_running_stats(disp_e_acc, maps_disp_e[tile_split["I_tr"]])

        descriptor_cache_u: dict[int, dict[str, np.ndarray]] = {}
        train_desc_u, _ = collect_train_descriptor_maps(
            origins=tile_split["origins_train"],
            all_disp_data=aligned_disp_u,
            dates=global_dates,
            T_in=config["T_in"],
            use_seasonality=False,
            descriptor_cache=descriptor_cache_u,
            rasterizer=rasterizer_u,
            ridge_eps=config["ridge_eps"],
        )
        for key, arr in train_desc_u.items():
            update_running_stats(desc_u_acc[key], arr)
        if config["feature_mode"] == "9ch":
            train_desc_e, _ = collect_train_descriptor_maps(
                origins=tile_split["origins_train"],
                all_disp_data=aligned_disp_e,
                dates=global_dates,
                T_in=config["T_in"],
                use_seasonality=False,
                descriptor_cache={},
                rasterizer=rasterizer_e,
                ridge_eps=config["ridge_eps"],
            )
            for key, arr in train_desc_e.items():
                update_running_stats(desc_e_acc[key], arr)

        tile_summaries[tile_id] = {
            "u_path": str(payload["u_path"]),
            "e_path": str(payload["e_path"]),
            "num_points_u": int(payload["points_u"].shape[0]),
            "num_points_e": int(payload["points_e"].shape[0]),
            "train_samples": int(len(tile_split["origins_train"])),
            "val_samples": int(len(tile_split["origins_val"])),
            "test_samples": int(len(tile_split["origins_test"])),
            "centroid": payload["points_u"].mean(axis=0).astype(np.float64).tolist(),
        }

        if tile_id == config["target_tile"]:
            target_grid_x = grid_x.astype(np.float32)
            target_grid_y = grid_y.astype(np.float32)

    mu_disp_u, std_disp_u = finalize_running_stats(disp_u_acc, config["norm_eps"])
    mu_disp_e, std_disp_e = finalize_running_stats(disp_e_acc, config["norm_eps"])
    desc_stats_u = {
        key: {
            "mu": finalize_running_stats(desc_u_acc[key], config["norm_eps"])[0],
            "std": finalize_running_stats(desc_u_acc[key], config["norm_eps"])[1],
        }
        for key in desc_u_acc
    }
    desc_stats_e = {
        key: {
            "mu": finalize_running_stats(desc_e_acc[key], config["norm_eps"])[0],
            "std": finalize_running_stats(desc_e_acc[key], config["norm_eps"])[1],
        }
        for key in desc_e_acc
    }

    if target_grid_x is None or target_grid_y is None:
        raise RuntimeError(f"Target tile {config['target_tile']} grid could not be determined")

    target_split = split_info[config["target_tile"]]
    joint_train_count = sum(len(split_info[tile_id]["origins_train"]) for tile_id in tile_ids)
    joint_val_count = len(target_split["origins_val"])
    joint_test_count = len(target_split["origins_test"])

    H, W = config["target_size"]
    T_in = config["T_in"]
    T_out = config["T_out"]
    C = len(channels)

    output_root = config["output_root"]
    metadata_dir = output_root / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)

    split_shapes_joint_x = {
        "train": (joint_train_count, T_in, C, H, W),
        "val": (joint_val_count, T_in, C, H, W),
        "test": (joint_test_count, T_in, C, H, W),
    }
    split_shapes_joint_y = {
        "train": (joint_train_count, T_out, 1, H, W),
        "val": (joint_val_count, T_out, 1, H, W),
        "test": (joint_test_count, T_out, 1, H, W),
    }
    split_shapes_target_x = {
        "train": (len(target_split["origins_train"]), T_in, C, H, W),
        "val": (joint_val_count, T_in, C, H, W),
        "test": (joint_test_count, T_in, C, H, W),
    }
    split_shapes_target_y = {
        "train": (len(target_split["origins_train"]), T_out, 1, H, W),
        "val": (joint_val_count, T_out, 1, H, W),
        "test": (joint_test_count, T_out, 1, H, W),
    }

    joint_memmaps_X = initialize_variant_memmaps(output_root, config["joint_variant"], split_shapes_joint_x, "X")
    joint_memmaps_Y = initialize_variant_memmaps(output_root, config["joint_variant"], split_shapes_joint_y, "Y")
    joint_memmaps_Yaux = initialize_variant_memmaps(output_root, config["joint_variant"], split_shapes_joint_y, "Yaux")
    target_memmaps_X = initialize_variant_memmaps(output_root, config["target_variant"], split_shapes_target_x, "X")
    target_memmaps_Y = initialize_variant_memmaps(output_root, config["target_variant"], split_shapes_target_y, "Y")
    target_memmaps_Yaux = initialize_variant_memmaps(output_root, config["target_variant"], split_shapes_target_y, "Yaux")

    joint_offsets = {"train": 0, "val": 0, "test": 0}
    target_offsets = {"train": 0, "val": 0, "test": 0}
    joint_meta = {
        "train": {"origins": np.empty((joint_train_count,), dtype=np.int64), "tile_index": np.empty((joint_train_count,), dtype=np.int64)},
        "val": {"origins": np.empty((joint_val_count,), dtype=np.int64), "tile_index": np.empty((joint_val_count,), dtype=np.int64)},
        "test": {"origins": np.empty((joint_test_count,), dtype=np.int64), "tile_index": np.empty((joint_test_count,), dtype=np.int64)},
    }
    target_meta = {
        "train": {"origins": np.empty((len(target_split["origins_train"]),), dtype=np.int64), "tile_index": np.empty((len(target_split["origins_train"]),), dtype=np.int64)},
        "val": {"origins": np.empty((joint_val_count,), dtype=np.int64), "tile_index": np.empty((joint_val_count,), dtype=np.int64)},
        "test": {"origins": np.empty((joint_test_count,), dtype=np.int64), "tile_index": np.empty((joint_test_count,), dtype=np.int64)},
    }

    for tile_id, payload in tile_payloads.items():
        aligned_disp_u, aligned_obs_u = align_component_to_global_dates(
            payload["disp_u"], payload["obs_mask_u"], payload["u_dates"], global_dates
        )
        aligned_disp_e, aligned_obs_e = align_component_to_global_dates(
            payload["disp_e"], payload["obs_mask_e"], payload["e_dates"], global_dates
        )

        grid_x, grid_y = build_regular_grid(payload["points_u"], config["target_size"])
        rasterizer_u = build_rasterizer(
            payload["points_u"],
            grid_x,
            grid_y,
            method=config["interp_method"],
            fill_value=config["fill_value"],
        )
        rasterizer_e = build_rasterizer(
            payload["points_e"],
            grid_x,
            grid_y,
            method=config["interp_method"],
            fill_value=config["fill_value"],
        )
        maps_disp_u = rasterize_all_displacement(aligned_disp_u, rasterizer_u)
        maps_disp_e = rasterize_all_displacement(aligned_disp_e, rasterizer_e)
        maps_disp_u_norm = normalize_array(maps_disp_u, mu_disp_u, std_disp_u, config["norm_eps"])
        maps_disp_e_norm = normalize_array(maps_disp_e, mu_disp_e, std_disp_e, config["norm_eps"])
        time_mask_u = np.clip(rasterize_many_values(aligned_obs_u, rasterizer_u), 0.0, 1.0).astype(np.float32)
        time_mask_e = np.clip(rasterize_many_values(aligned_obs_e, rasterizer_e), 0.0, 1.0).astype(np.float32)
        time_mask_joint = np.minimum(time_mask_u, time_mask_e).astype(np.float32)
        descriptor_cache_u: dict[int, dict[str, np.ndarray]] = {}
        descriptor_cache_e: dict[int, dict[str, np.ndarray]] = {}
        tile_split = split_info[tile_id]
        tile_index = tile_index_map[tile_id]

        split_arrays: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for split_name in ("train", "val", "test"):
            split_arrays[split_name] = build_samples_for_origins_ue(
                origins=tile_split[f"origins_{split_name}"],
                all_disp_u=aligned_disp_u,
                all_disp_e=aligned_disp_e,
                maps_disp_u_norm=maps_disp_u_norm,
                maps_disp_e_norm=maps_disp_e_norm,
                time_mask_maps=time_mask_joint,
                dates=global_dates,
                time_features=time_features,
                T_in=T_in,
                T_out=T_out,
                feature_mode=config["feature_mode"],
                desc_stats_u=desc_stats_u,
                desc_stats_e=desc_stats_e,
                descriptor_cache_u=descriptor_cache_u,
                descriptor_cache_e=descriptor_cache_e,
                rasterizer_u=rasterizer_u,
                rasterizer_e=rasterizer_e,
                norm_eps=config["norm_eps"],
                ridge_eps=config["ridge_eps"],
            )

        train_X, train_Y_u, train_Y_e = split_arrays["train"]
        train_n = train_X.shape[0]
        start = joint_offsets["train"]
        end = start + train_n
        joint_memmaps_X["X_train"][start:end] = train_X
        joint_memmaps_Y["Y_train"][start:end] = train_Y_u
        joint_memmaps_Yaux["Yaux_train"][start:end] = train_Y_e
        joint_meta["train"]["origins"][start:end] = tile_split["origins_train"]
        joint_meta["train"]["tile_index"][start:end] = tile_index
        joint_offsets["train"] = end

        if tile_id == config["target_tile"]:
            grids_dir = output_root / "grids"
            grids_dir.mkdir(parents=True, exist_ok=True)
            np.save(grids_dir / "disp_u_maps.npy", maps_disp_u.astype(np.float32))
            np.save(grids_dir / "disp_e_maps.npy", maps_disp_e.astype(np.float32))
            np.save(grids_dir / "time_mask_maps.npy", time_mask_joint.astype(np.float32))

            target_memmaps_X["X_train"][:] = train_X
            target_memmaps_Y["Y_train"][:] = train_Y_u
            target_memmaps_Yaux["Yaux_train"][:] = train_Y_e
            target_meta["train"]["origins"][:] = tile_split["origins_train"]
            target_meta["train"]["tile_index"][:] = tile_index
            target_offsets["train"] = train_n

            for split_name in ("val", "test"):
                split_X, split_Y_u, split_Y_e = split_arrays[split_name]
                joint_memmaps_X[f"X_{split_name}"][:] = split_X
                joint_memmaps_Y[f"Y_{split_name}"][:] = split_Y_u
                joint_memmaps_Yaux[f"Yaux_{split_name}"][:] = split_Y_e
                joint_meta[split_name]["origins"][:] = tile_split[f"origins_{split_name}"]
                joint_meta[split_name]["tile_index"][:] = tile_index
                joint_offsets[split_name] = split_X.shape[0]

                target_memmaps_X[f"X_{split_name}"][:] = split_X
                target_memmaps_Y[f"Y_{split_name}"][:] = split_Y_u
                target_memmaps_Yaux[f"Yaux_{split_name}"][:] = split_Y_e
                target_meta[split_name]["origins"][:] = tile_split[f"origins_{split_name}"]
                target_meta[split_name]["tile_index"][:] = tile_index
                target_offsets[split_name] = split_X.shape[0]

    for variant, meta in ((config["joint_variant"], joint_meta), (config["target_variant"], target_meta)):
        for split_name in ("train", "val", "test"):
            save_variant_split_artifacts(output_root, variant, split_name, meta[split_name]["origins"], meta[split_name]["tile_index"])

    np.save(metadata_dir / "dates.npy", np.array(global_dates, dtype="datetime64[ns]"))
    np.save(metadata_dir / "grid_x.npy", target_grid_x.astype(np.float32))
    np.save(metadata_dir / "grid_y.npy", target_grid_y.astype(np.float32))
    save_json(
        metadata_dir / "channels.json",
        {
            config["joint_variant"]: channels,
            config["target_variant"]: channels,
        },
    )
    save_json(
        metadata_dir / "normalization_stats.json",
        {
            "mu_disp": float(mu_disp_u),
            "std_disp": float(std_disp_u),
            "mu_disp_e": float(mu_disp_e),
            "std_disp_e": float(std_disp_e),
        },
    )
    save_json(
        metadata_dir / "descriptor_stats.json",
        {
            "u": {k: {"mu": float(v["mu"]), "std": float(v["std"])} for k, v in desc_stats_u.items()},
            "e": {k: {"mu": float(v["mu"]), "std": float(v["std"])} for k, v in desc_stats_e.items()},
        },
    )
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
                "components": ["U", "E"],
                "feature_mode": config["feature_mode"],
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
            "disp_u_normalization_train_only": True,
            "disp_e_normalization_train_only": True,
            "descriptor_u_normalization_train_only": True,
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
        "channels": channels,
        "tile_labels": tile_ids,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build an Ireland-wide paired U+E causal forecasting dataset.")
    parser.add_argument("--target-tile", type=str, default="E32N34")
    parser.add_argument("--feature-mode", type=str, choices=("7ch", "9ch"), default="7ch")
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--raw-root", type=Path, default=None)
    parser.add_argument("--extracted-root", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overrides: dict[str, Any] = {"target_tile": args.target_tile, "feature_mode": args.feature_mode}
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
