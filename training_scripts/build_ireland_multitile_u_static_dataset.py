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

try:
    import rasterio
    from pyproj import Transformer
except Exception:  # pragma: no cover - external optional dependency
    rasterio = None
    Transformer = None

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
    normalize_array,
    normalize_descriptor_map,
    rasterize_all_displacement,
    rasterize_many_values,
    save_json,
)


CHANNELS_JOINT_8CH_STATIC = [
    "disp",
    "velocity",
    "acceleration",
    "day_sin",
    "day_cos",
    "time_mask",
    "elevation",
    "slope",
]

CHANNELS_JOINT_9CH_STATIC = [
    *CHANNELS_JOINT_8CH_STATIC,
    "imperviousness",
]


TILE_PATTERN = re.compile(r"EGMS_L3_(E\d+N\d+)_100km_U_\d{4}_\d{4}_\d+\.csv$")


def default_config(project_root: Path) -> dict[str, Any]:
    return {
        "raw_root": project_root / "data" / "raw",
        "extracted_root": project_root / "data" / "raw" / "ireland_ortho_extracted",
        "output_root": project_root / "data" / "processed" / "ireland_multitile_u_staticterrain_e32n34",
        "reference_dataset_root": project_root / "data" / "processed" / "ireland_multitile_u_joint_e32n34",
        "external_dem_root": project_root / "data" / "raw" / "static" / "cop_dem",
        "impervious_root": project_root / "data" / "raw" / "static" / "imperviousness",
        "egms_crs": "EPSG:3035",
        "prefer_external_dem": True,
        "allow_proxy_fallback": True,
        "include_imperviousness": False,
        "component": "U",
        "target_tile": "E32N34",
        "joint_variant": "joint_8ch_static_terrain",
        "target_variant": "target_8ch_static_terrain",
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
    resolved["reference_dataset_root"] = Path(resolved["reference_dataset_root"]).resolve()
    resolved["external_dem_root"] = Path(resolved["external_dem_root"]).resolve()
    resolved["impervious_root"] = Path(resolved["impervious_root"]).resolve()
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
    resolved["egms_crs"] = str(resolved["egms_crs"])
    resolved["prefer_external_dem"] = bool(resolved["prefer_external_dem"])
    resolved["allow_proxy_fallback"] = bool(resolved["allow_proxy_fallback"])
    resolved["include_imperviousness"] = bool(resolved["include_imperviousness"])
    return resolved


def get_channel_names(config: dict[str, Any]) -> list[str]:
    return CHANNELS_JOINT_9CH_STATIC if config["include_imperviousness"] else CHANNELS_JOINT_8CH_STATIC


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

    reference_tile_labels_path = config["reference_dataset_root"] / "metadata" / "tile_labels.json"
    if reference_tile_labels_path.exists():
        reference_tile_labels = set(json.loads(reference_tile_labels_path.read_text(encoding="utf-8")))
        tile_map = {
            tile_id: csv_path
            for tile_id, csv_path in sorted(tile_map.items())
            if tile_id in reference_tile_labels
        }

    if not tile_map:
        raise FileNotFoundError("No U-component EGMS CSV files were found for Ireland static dataset building")
    if config["target_tile"] not in tile_map:
        raise KeyError(f"Target tile {config['target_tile']} was not found among discovered tiles")
    return dict(sorted(tile_map.items()))


def load_raw_csv_with_height(csv_path: Path, date_col_start: int) -> dict[str, Any]:
    header = pd.read_csv(csv_path, nrows=0)
    columns = list(header.columns)
    required_columns = ["easting", "northing", "height"]
    for name in required_columns:
        if name not in columns:
            raise KeyError(f"Missing required column: {name}")

    disp_cols = columns[date_col_start:]
    if not disp_cols:
        raise ValueError("No displacement columns found from date_col_start onward")

    parsed_dates = pd.DatetimeIndex(pd.to_datetime(disp_cols, errors="raise"))
    sort_idx = np.argsort(parsed_dates.view("int64"))
    disp_cols_sorted = [disp_cols[i] for i in sort_idx]
    dates_sorted = parsed_dates[sort_idx]

    usecols = required_columns + disp_cols_sorted
    data = pd.read_csv(csv_path, usecols=usecols)
    easting = data["easting"].to_numpy(dtype=np.float32)
    northing = data["northing"].to_numpy(dtype=np.float32)
    height = data["height"].to_numpy(dtype=np.float32)
    all_disp_data = data[disp_cols_sorted].to_numpy(dtype=np.float32)

    return {
        "points": np.stack([easting, northing], axis=1),
        "height": height,
        "all_disp_data": all_disp_data,
        "dates": dates_sorted,
        "disp_cols": disp_cols_sorted,
    }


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


def rasterize_static_values(values: np.ndarray, rasterizer: dict[str, Any]) -> np.ndarray:
    return rasterize_many_values(np.asarray(values, dtype=np.float32)[:, None], rasterizer)[0]


def discover_external_dem_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    candidates = sorted([
        *root.rglob("*.tif"),
        *root.rglob("*.tiff"),
    ])
    canonical: dict[str, Path] = {}
    for path in candidates:
        normalized_stem = re.sub(r"\s+\(\d+\)$", "", path.stem)
        canonical.setdefault(normalized_stem.lower(), path.resolve())
    return list(canonical.values())


def discover_imperviousness_files(root: Path) -> list[Path]:
    return discover_external_dem_files(root)


def sample_external_dem_to_tile_grid(
    dem_paths: list[Path],
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    egms_crs: str,
    proxy_map: np.ndarray | None = None,
    allow_proxy_fallback: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    if rasterio is None or Transformer is None or not dem_paths:
        if proxy_map is None:
            raise RuntimeError("External DEM sampling requested but rasterio/pyproj are unavailable and no proxy map was provided.")
        return proxy_map.astype(np.float32), {
            "static_source": "egms_raw_height_proxy",
            "external_dem_used": False,
            "external_dem_paths": [str(path) for path in dem_paths],
            "external_coverage_ratio": 0.0,
        }

    points = np.column_stack([grid_x.ravel(), grid_y.ravel()]).astype(np.float64)
    merged = np.full(points.shape[0], np.nan, dtype=np.float32)
    sampled_any = np.zeros(points.shape[0], dtype=bool)

    for dem_path in dem_paths:
        with rasterio.open(dem_path) as dataset:
            dataset_crs = dataset.crs.to_string() if dataset.crs is not None else egms_crs
            if dataset_crs != egms_crs:
                transformer = Transformer.from_crs(egms_crs, dataset_crs, always_xy=True)
                sample_x, sample_y = transformer.transform(points[:, 0], points[:, 1])
            else:
                sample_x, sample_y = points[:, 0], points[:, 1]

            inside = (
                (sample_x >= dataset.bounds.left)
                & (sample_x <= dataset.bounds.right)
                & (sample_y >= dataset.bounds.bottom)
                & (sample_y <= dataset.bounds.top)
            )
            if not np.any(inside):
                continue

            coords = list(zip(sample_x[inside], sample_y[inside]))
            sampled = np.asarray([row[0] for row in dataset.sample(coords)], dtype=np.float32)
            sampled[np.isclose(sampled, -9999.0)] = np.nan

            fill_mask = inside.copy()
            fill_mask[inside] = np.isfinite(sampled) & np.isnan(merged[inside])
            if np.any(fill_mask):
                merged[fill_mask] = sampled[np.isfinite(sampled) & np.isnan(merged[inside])]
                sampled_any[fill_mask] = True

            if np.all(np.isfinite(merged)):
                break

    coverage_ratio = float(np.mean(sampled_any))
    if np.isnan(merged).any():
        if proxy_map is not None and allow_proxy_fallback:
            merged = np.where(np.isfinite(merged), merged, proxy_map.reshape(-1)).astype(np.float32)
            static_source = "external_dem_geotiff_with_proxy_fill"
        elif proxy_map is not None:
            raise RuntimeError("External DEM does not fully cover the tile grid and proxy fallback is disabled.")
        else:
            raise RuntimeError("External DEM does not fully cover the tile grid.")
    else:
        static_source = "external_dem_geotiff"

    return merged.reshape(grid_x.shape).astype(np.float32), {
        "static_source": static_source,
        "external_dem_used": coverage_ratio > 0.0,
        "external_dem_paths": [str(path) for path in dem_paths],
        "external_coverage_ratio": coverage_ratio,
    }


def sample_external_imperviousness_to_tile_grid(
    impervious_paths: list[Path],
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    egms_crs: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    if rasterio is None or Transformer is None or not impervious_paths:
        raise RuntimeError(
            "External imperviousness sampling requested but rasterio/pyproj are unavailable or no imperviousness rasters were found."
        )

    points = np.column_stack([grid_x.ravel(), grid_y.ravel()]).astype(np.float64)
    merged = np.full(points.shape[0], np.nan, dtype=np.float32)
    sampled_any = np.zeros(points.shape[0], dtype=bool)

    for raster_path in impervious_paths:
        with rasterio.open(raster_path) as dataset:
            dataset_crs = dataset.crs.to_string() if dataset.crs is not None else egms_crs
            if dataset_crs != egms_crs:
                transformer = Transformer.from_crs(egms_crs, dataset_crs, always_xy=True)
                sample_x, sample_y = transformer.transform(points[:, 0], points[:, 1])
            else:
                sample_x, sample_y = points[:, 0], points[:, 1]

            inside = (
                (sample_x >= dataset.bounds.left)
                & (sample_x <= dataset.bounds.right)
                & (sample_y >= dataset.bounds.bottom)
                & (sample_y <= dataset.bounds.top)
            )
            if not np.any(inside):
                continue

            coords = list(zip(sample_x[inside], sample_y[inside]))
            sampled = np.asarray([row[0] for row in dataset.sample(coords)], dtype=np.float32)
            sampled[np.isclose(sampled, -9999.0)] = np.nan
            sampled[sampled > 100.0] = 0.0

            fill_mask = inside.copy()
            fill_mask[inside] = np.isfinite(sampled) & np.isnan(merged[inside])
            if np.any(fill_mask):
                merged[fill_mask] = sampled[np.isfinite(sampled) & np.isnan(merged[inside])]
                sampled_any[fill_mask] = True

            if np.all(np.isfinite(merged)):
                break

    coverage_ratio = float(np.mean(sampled_any))
    if np.isnan(merged).any():
        raise RuntimeError("External imperviousness raster does not fully cover the tile grid.")

    return merged.reshape(grid_x.shape).astype(np.float32), {
        "static_source": "clms_imperviousness_wms_geotiff",
        "external_impervious_used": coverage_ratio > 0.0,
        "external_impervious_paths": [str(path) for path in impervious_paths],
        "external_coverage_ratio": coverage_ratio,
    }


def compute_slope_from_elevation(elevation_map: np.ndarray, grid_x: np.ndarray, grid_y: np.ndarray) -> np.ndarray:
    dx = float(np.mean(np.abs(np.diff(grid_x[:, 0])))) if grid_x.shape[0] > 1 else 1.0
    dy = float(np.mean(np.abs(np.diff(grid_y[0, :])))) if grid_y.shape[1] > 1 else 1.0
    dx = dx if dx > 1e-6 else 1.0
    dy = dy if dy > 1e-6 else 1.0
    grad_x, grad_y = np.gradient(np.asarray(elevation_map, dtype=np.float32), dx, dy)
    return np.sqrt(grad_x ** 2 + grad_y ** 2).astype(np.float32)


def build_samples_for_origins_with_static_time_mask(
    origins: np.ndarray,
    all_disp_data: np.ndarray,
    maps_disp_norm: np.ndarray,
    time_mask_maps: np.ndarray,
    elevation_map_norm: np.ndarray,
    slope_map_norm: np.ndarray,
    impervious_map_norm: np.ndarray | None,
    channel_names: list[str],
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
            np.empty((0, T_in, len(channel_names), height, width), dtype=np.float32),
            np.empty((0, T_out, 1, height, width), dtype=np.float32),
        )

    X = np.empty((len(origins), T_in, len(channel_names), height, width), dtype=np.float32)
    Y = np.empty((len(origins), T_out, 1, height, width), dtype=np.float32)

    elevation_rep = np.broadcast_to(elevation_map_norm[None, :, :], (T_in, height, width)).astype(np.float32)
    slope_rep = np.broadcast_to(slope_map_norm[None, :, :], (T_in, height, width)).astype(np.float32)
    impervious_rep = None
    if impervious_map_norm is not None:
        impervious_rep = np.broadcast_to(impervious_map_norm[None, :, :], (T_in, height, width)).astype(np.float32)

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

        channel_stack = [
            maps_disp_norm[hist_idx],
            velocity_rep,
            acceleration_rep,
            day_sin,
            day_cos,
            hist_mask,
            elevation_rep,
            slope_rep,
        ]
        if impervious_rep is not None:
            channel_stack.append(impervious_rep)
        X[sample_idx] = np.stack(channel_stack, axis=1).astype(np.float32)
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
    np.savez_compressed(
        variant_dir / f"meta_{split_name}.npz",
        tile_index=tile_indices.astype(np.int64),
    )


def build_dataset(config: dict[str, Any]) -> dict[str, Any]:
    tile_paths = discover_tiles(config)
    tile_ids = list(tile_paths.keys())
    tile_index_map = {tile_id: idx for idx, tile_id in enumerate(tile_ids)}

    tile_payloads: dict[str, dict[str, Any]] = {}
    for tile_id, csv_path in tile_paths.items():
        raw = load_raw_csv_with_height(csv_path, config["date_col_start"])
        dates = pd.DatetimeIndex(raw["dates"])
        disp = np.nan_to_num(raw["all_disp_data"], nan=0.0).astype(np.float32)
        obs_mask = np.isfinite(raw["all_disp_data"]).astype(np.float32)
        height = np.asarray(raw["height"], dtype=np.float32)
        if np.isnan(height).any():
            fill_value = float(np.nanmedian(height)) if np.isfinite(np.nanmedian(height)) else 0.0
            height = np.nan_to_num(height, nan=fill_value).astype(np.float32)
        tile_payloads[tile_id] = {
            "csv_path": csv_path,
            "points": raw["points"].astype(np.float32),
            "height": height,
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
    static_acc = {
        "elevation": {"sum": 0.0, "sq_sum": 0.0, "count": 0},
        "slope": {"sum": 0.0, "sq_sum": 0.0, "count": 0},
    }
    if config["include_imperviousness"]:
        static_acc["imperviousness"] = {"sum": 0.0, "sq_sum": 0.0, "count": 0}
    static_maps_by_tile: dict[str, dict[str, np.ndarray]] = {}
    external_dem_files = discover_external_dem_files(config["external_dem_root"])
    impervious_files = discover_imperviousness_files(config["impervious_root"]) if config["include_imperviousness"] else []
    if config["prefer_external_dem"] and not external_dem_files and not config["allow_proxy_fallback"]:
        raise RuntimeError(
            "No external DEM GeoTIFF files were found under "
            f"{config['external_dem_root']}. Round 13B requires true external DEM coverage, "
            "so proxy fallback has been disabled."
        )
    if config["include_imperviousness"] and not impervious_files:
        raise RuntimeError(
            "Imperviousness channels were requested but no imperviousness GeoTIFF files were found under "
            f"{config['impervious_root']}."
        )
    external_dem_summary: dict[str, dict[str, Any]] = {}
    external_impervious_summary: dict[str, dict[str, Any]] = {}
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
        proxy_elevation_map = rasterize_static_values(payload["height"], rasterizer)
        if config["prefer_external_dem"] and external_dem_files:
            elevation_map, dem_meta = sample_external_dem_to_tile_grid(
                dem_paths=external_dem_files,
                grid_x=grid_x,
                grid_y=grid_y,
                egms_crs=config["egms_crs"],
                proxy_map=proxy_elevation_map,
                allow_proxy_fallback=config["allow_proxy_fallback"],
            )
        else:
            elevation_map = proxy_elevation_map.astype(np.float32)
            dem_meta = {
                "static_source": "egms_raw_height_proxy",
                "external_dem_used": False,
                "external_dem_paths": [str(path) for path in external_dem_files],
                "external_coverage_ratio": 0.0,
            }
        slope_map = compute_slope_from_elevation(elevation_map, grid_x, grid_y)
        static_maps_by_tile[tile_id] = {
            "elevation": elevation_map.astype(np.float32),
            "slope": slope_map.astype(np.float32),
        }
        impervious_meta: dict[str, Any] | None = None
        if config["include_imperviousness"]:
            impervious_map, impervious_meta = sample_external_imperviousness_to_tile_grid(
                impervious_paths=impervious_files,
                grid_x=grid_x,
                grid_y=grid_y,
                egms_crs=config["egms_crs"],
            )
            static_maps_by_tile[tile_id]["imperviousness"] = impervious_map.astype(np.float32)
            update_running_stats(static_acc["imperviousness"], impervious_map)
            external_impervious_summary[tile_id] = impervious_meta
        external_dem_summary[tile_id] = dem_meta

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
        update_running_stats(static_acc["elevation"], elevation_map)
        update_running_stats(static_acc["slope"], slope_map)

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
            "height_source": "raw_csv_height",
            "static_source": dem_meta["static_source"],
            "external_dem_used": bool(dem_meta["external_dem_used"]),
            "external_coverage_ratio": float(dem_meta["external_coverage_ratio"]),
        }
        if impervious_meta is not None:
            tile_summaries[tile_id].update(
                {
                    "impervious_source": impervious_meta["static_source"],
                    "external_impervious_used": bool(impervious_meta["external_impervious_used"]),
                    "impervious_coverage_ratio": float(impervious_meta["external_coverage_ratio"]),
                }
            )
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
    static_stats = {
        key: {
            "mu": finalize_running_stats(static_acc[key], config["norm_eps"])[0],
            "std": finalize_running_stats(static_acc[key], config["norm_eps"])[1],
        }
        for key in static_acc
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
    channel_names = get_channel_names(config)
    C = len(channel_names)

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
        elevation_map_norm = normalize_array(
            static_maps_by_tile[tile_id]["elevation"],
            static_stats["elevation"]["mu"],
            static_stats["elevation"]["std"],
            config["norm_eps"],
        )
        slope_map_norm = normalize_array(
            static_maps_by_tile[tile_id]["slope"],
            static_stats["slope"]["mu"],
            static_stats["slope"]["std"],
            config["norm_eps"],
        )
        impervious_map_norm = None
        if config["include_imperviousness"]:
            impervious_map_norm = normalize_array(
                static_maps_by_tile[tile_id]["imperviousness"],
                static_stats["imperviousness"]["mu"],
                static_stats["imperviousness"]["std"],
                config["norm_eps"],
            )

        train_X, train_Y = build_samples_for_origins_with_static_time_mask(
            origins=tile_split["origins_train"],
            all_disp_data=aligned_disp,
            maps_disp_norm=maps_disp_norm,
            time_mask_maps=time_mask_maps,
            elevation_map_norm=elevation_map_norm,
            slope_map_norm=slope_map_norm,
            impervious_map_norm=impervious_map_norm,
            channel_names=channel_names,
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
            np.save(grids_dir / "elevation_map.npy", static_maps_by_tile[tile_id]["elevation"].astype(np.float32))
            np.save(grids_dir / "slope_map.npy", static_maps_by_tile[tile_id]["slope"].astype(np.float32))
            if config["include_imperviousness"]:
                np.save(grids_dir / "imperviousness_map.npy", static_maps_by_tile[tile_id]["imperviousness"].astype(np.float32))

            target_memmaps_X["X_train"][:] = train_X
            target_memmaps_Y["Y_train"][:] = train_Y
            target_meta["train"]["origins"][:] = tile_split["origins_train"]
            target_meta["train"]["tile_index"][:] = tile_index

            for split_name in ("val", "test"):
                split_X, split_Y = build_samples_for_origins_with_static_time_mask(
                    origins=tile_split[f"origins_{split_name}"],
                    all_disp_data=aligned_disp,
                    maps_disp_norm=maps_disp_norm,
                    time_mask_maps=time_mask_maps,
                    elevation_map_norm=elevation_map_norm,
                    slope_map_norm=slope_map_norm,
                    impervious_map_norm=impervious_map_norm,
                    channel_names=channel_names,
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

    for split_name in ("train", "val", "test"):
        save_variant_split_artifacts(
            output_root,
            config["joint_variant"],
            split_name,
            joint_meta[split_name]["origins"],
            joint_meta[split_name]["tile_index"],
        )
        save_variant_split_artifacts(
            output_root,
            config["target_variant"],
            split_name,
            target_meta[split_name]["origins"],
            target_meta[split_name]["tile_index"],
        )

    np.save(metadata_dir / "dates.npy", np.array(global_dates, dtype="datetime64[ns]"))
    np.save(metadata_dir / "grid_x.npy", target_grid_x.astype(np.float32))
    np.save(metadata_dir / "grid_y.npy", target_grid_y.astype(np.float32))
    save_json(
        metadata_dir / "channels.json",
        {
            config["joint_variant"]: channel_names,
            config["target_variant"]: channel_names,
        },
    )
    save_json(metadata_dir / "normalization_stats.json", {"mu_disp": float(mu_disp), "std_disp": float(std_disp)})
    save_json(metadata_dir / "descriptor_stats.json", {k: {"mu": float(v["mu"]), "std": float(v["std"])} for k, v in desc_stats.items()})
    save_json(metadata_dir / "static_stats.json", {k: {"mu": float(v["mu"]), "std": float(v["std"])} for k, v in static_stats.items()})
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
                "static_source": "external_dem_geotiff" if external_dem_files else "egms_raw_height_proxy",
                "external_dem_root": str(config["external_dem_root"]),
                "external_dem_files_detected": len(external_dem_files),
                "include_imperviousness": config["include_imperviousness"],
                "impervious_root": str(config["impervious_root"]),
                "impervious_files_detected": len(impervious_files),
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
            "static_normalization_training_tiles_only": True,
            "time_mask_channel_included": True,
            "static_channels_included": [name for name in channel_names if name not in {"disp", "velocity", "acceleration", "day_sin", "day_cos", "time_mask"}],
            "static_source_is_proxy_height": not bool(external_dem_files),
            "external_dem_detected": bool(external_dem_files),
            "external_dem_root": str(config["external_dem_root"]),
            "imperviousness_enabled": bool(config["include_imperviousness"]),
            "external_impervious_detected": bool(impervious_files),
            "impervious_root": str(config["impervious_root"]),
        },
    )
    save_json(metadata_dir / "external_dem_summary.json", external_dem_summary)
    if config["include_imperviousness"]:
        save_json(metadata_dir / "external_impervious_summary.json", external_impervious_summary)

    return {
        "output_root": str(output_root),
        "num_tiles": len(tile_ids),
        "target_tile": config["target_tile"],
        "joint_train_samples": int(joint_train_count),
        "target_train_samples": int(len(target_split["origins_train"])),
        "target_val_samples": int(joint_val_count),
        "target_test_samples": int(joint_test_count),
        "channels": channel_names,
        "tile_labels": tile_ids,
        "static_source": "external_dem_geotiff" if external_dem_files else "egms_raw_height_proxy",
        "external_dem_files_detected": len(external_dem_files),
        "impervious_files_detected": len(impervious_files),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build an Ireland-wide multi-tile causal forecasting dataset with static terrain channels.")
    parser.add_argument("--target-tile", type=str, default="E32N34")
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--raw-root", type=Path, default=None)
    parser.add_argument("--extracted-root", type=Path, default=None)
    parser.add_argument("--external-dem-root", type=Path, default=None)
    parser.add_argument("--impervious-root", type=Path, default=None)
    parser.add_argument("--no-external-dem", action="store_true")
    parser.add_argument("--no-proxy-fallback", action="store_true")
    parser.add_argument("--include-imperviousness", action="store_true")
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
    if args.external_dem_root is not None:
        overrides["external_dem_root"] = args.external_dem_root
    if args.impervious_root is not None:
        overrides["impervious_root"] = args.impervious_root
    if args.no_external_dem:
        overrides["prefer_external_dem"] = False
    if args.no_proxy_fallback:
        overrides["allow_proxy_fallback"] = False
    if args.include_imperviousness:
        overrides["include_imperviousness"] = True

    config = resolve_config(overrides)
    summary = build_dataset(config)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
