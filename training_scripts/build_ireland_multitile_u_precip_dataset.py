from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap

try:
    import rasterio
    from pyproj import Transformer
except Exception:  # pragma: no cover
    rasterio = None
    Transformer = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training_scripts.build_causal_forecasting_dataset import build_regular_grid, build_time_splits, save_json
from training_scripts.build_ireland_multitile_u_static_dataset import discover_tiles, load_raw_csv_with_height, resolve_config as resolve_static_config


CHANNELS_JOINT_7CH_DYNAMIC = [
    "disp",
    "velocity",
    "acceleration",
    "day_sin",
    "day_cos",
    "time_mask",
    "precip_sum",
]


def default_config(project_root: Path) -> dict[str, Any]:
    return {
        "raw_root": project_root / "data" / "raw",
        "extracted_root": project_root / "data" / "raw" / "ireland_ortho_extracted",
        "reference_dataset_root": project_root / "data" / "processed" / "ireland_multitile_u_joint_e32n34",
        "precip_root": project_root / "data" / "raw" / "dynamic" / "era5land_precip",
        "output_root": project_root / "data" / "processed" / "ireland_multitile_u_precip_e32n34",
        "target_tile": "E32N34",
        "egms_crs": "EPSG:3035",
        "joint_variant": "joint_7ch_dynamic_precip",
        "target_variant": "target_7ch_dynamic_precip",
        "target_size": (64, 64),
        "T_in": 10,
        "T_out": 10,
        "train_ratio": 0.8,
        "val_ratio": 0.1,
        "test_ratio": 0.1,
        "date_col_start": 11,
        "norm_eps": 1e-6,
        "chunk_size": 64,
    }


def resolve_config(config: dict[str, Any] | None = None) -> dict[str, Any]:
    resolved = default_config(PROJECT_ROOT)
    if config:
        resolved.update(config)
    resolved["raw_root"] = Path(resolved["raw_root"]).resolve()
    resolved["extracted_root"] = Path(resolved["extracted_root"]).resolve()
    resolved["reference_dataset_root"] = Path(resolved["reference_dataset_root"]).resolve()
    resolved["precip_root"] = Path(resolved["precip_root"]).resolve()
    resolved["output_root"] = Path(resolved["output_root"]).resolve()
    resolved["target_size"] = tuple(int(v) for v in resolved["target_size"])
    resolved["T_in"] = int(resolved["T_in"])
    resolved["T_out"] = int(resolved["T_out"])
    resolved["train_ratio"] = float(resolved["train_ratio"])
    resolved["val_ratio"] = float(resolved["val_ratio"])
    resolved["test_ratio"] = float(resolved["test_ratio"])
    resolved["date_col_start"] = int(resolved["date_col_start"])
    resolved["norm_eps"] = float(resolved["norm_eps"])
    resolved["chunk_size"] = int(resolved["chunk_size"])
    return resolved


def discover_precip_files(root: Path) -> dict[str, dict[str, Any]]:
    if not root.exists():
        return {}

    manifest_path = root / "gee_precip_manifest.json"
    if manifest_path.exists():
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        steps = payload.get("steps", [])
        mapping: dict[str, dict[str, Any]] = {}
        for step in steps:
            date_tag = str(step.get("date", ""))
            path_value = step.get("path")
            if len(date_tag) == 8 and date_tag.isdigit() and path_value:
                mapping[date_tag] = {
                    "path": Path(path_value).resolve(),
                    "band_index": int(step.get("band_index", 1)),
                }
        if mapping:
            return mapping

    candidates = sorted(root.rglob("precip_sum_*.tif"))
    mapping = {}
    for path in candidates:
        parts = path.stem.split("_")
        if not parts:
            continue
        date_tag = parts[-1]
        if len(date_tag) == 8 and date_tag.isdigit():
            mapping[date_tag] = {"path": path.resolve(), "band_index": 1}
    return mapping


def sample_precip_stack_to_tile_grid(
    precip_paths_by_date: dict[str, dict[str, Any]],
    dates: pd.DatetimeIndex,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    egms_crs: str,
) -> np.ndarray:
    if rasterio is None or Transformer is None:
        raise RuntimeError("rasterio and pyproj are required for Round 14A precipitation sampling.")

    points = np.column_stack([grid_x.ravel(), grid_y.ravel()]).astype(np.float64)
    stack = np.empty((len(dates), *grid_x.shape), dtype=np.float32)

    for t, date in enumerate(dates):
        date_tag = pd.Timestamp(date).strftime("%Y%m%d")
        raster_record = precip_paths_by_date.get(date_tag)
        if raster_record is None:
            raise FileNotFoundError(f"Missing precipitation raster for date {date_tag}")
        raster_path = Path(raster_record["path"])
        band_index = int(raster_record.get("band_index", 1))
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
            if not np.all(inside):
                raise RuntimeError(f"Precipitation raster {raster_path} does not fully cover the tile grid for {date_tag}.")

            coords = list(zip(sample_x, sample_y))
            sampled = np.asarray([row[0] for row in dataset.sample(coords, indexes=band_index)], dtype=np.float32)
            sampled[np.isclose(sampled, -9999.0)] = np.nan
            if np.isnan(sampled).any():
                raise RuntimeError(f"Precipitation raster {raster_path} contains NaNs over the tile grid for {date_tag}.")
            stack[t] = sampled.reshape(grid_x.shape).astype(np.float32)
    return stack


def update_running_stats(acc: dict[str, float], array: np.ndarray) -> None:
    arr64 = np.asarray(array, dtype=np.float64)
    acc["sum"] += float(arr64.sum())
    acc["sq_sum"] += float(np.square(arr64).sum())
    acc["count"] += int(arr64.size)


def finalize_running_stats(acc: dict[str, float], eps: float) -> tuple[float, float]:
    mean = acc["sum"] / max(acc["count"], 1)
    var = max(acc["sq_sum"] / max(acc["count"], 1) - mean * mean, 0.0)
    return np.float32(mean).item(), np.float32(max(var ** 0.5, eps)).item()


def normalize_array(arr: np.ndarray, mean: float, std: float, eps: float) -> np.ndarray:
    return ((arr - mean) / max(std, eps)).astype(np.float32)


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def copy_passthrough_files(src_variant_dir: Path, dst_variant_dir: Path) -> None:
    dst_variant_dir.mkdir(parents=True, exist_ok=True)
    for name in [
        "Y_train.npy",
        "Y_val.npy",
        "Y_test.npy",
        "origins_train.npy",
        "origins_val.npy",
        "origins_test.npy",
        "meta_train.npz",
        "meta_val.npz",
        "meta_test.npz",
    ]:
        shutil.copy2(src_variant_dir / name, dst_variant_dir / name)


def write_augmented_X(
    src_x_path: Path,
    dst_x_path: Path,
    origins: np.ndarray,
    tile_index: np.ndarray,
    tile_labels: list[str],
    precip_maps_norm_by_tile: dict[str, np.ndarray],
    T_in: int,
    chunk_size: int,
) -> None:
    src_x = np.load(src_x_path, mmap_mode="r")
    num_samples, _, base_channels, height, width = src_x.shape
    dst_x = open_memmap(
        dst_x_path,
        mode="w+",
        dtype=np.float32,
        shape=(num_samples, T_in, base_channels + 1, height, width),
    )

    for start in range(0, num_samples, chunk_size):
        end = min(start + chunk_size, num_samples)
        base_chunk = np.asarray(src_x[start:end], dtype=np.float32)
        out_chunk = np.empty((end - start, T_in, base_channels + 1, height, width), dtype=np.float32)
        out_chunk[:, :, :base_channels] = base_chunk
        for local_idx, (origin, t_idx) in enumerate(zip(origins[start:end], tile_index[start:end], strict=False)):
            hist_idx = np.arange(int(origin) - T_in + 1, int(origin) + 1, dtype=np.int64)
            tile_id = tile_labels[int(t_idx)]
            out_chunk[local_idx, :, base_channels] = precip_maps_norm_by_tile[tile_id][hist_idx]
        dst_x[start:end] = out_chunk
        dst_x.flush()


def build_dataset(config: dict[str, Any]) -> dict[str, Any]:
    source_root = config["reference_dataset_root"]
    if not source_root.exists():
        raise FileNotFoundError(f"Reference dataset root does not exist: {source_root}")

    tile_labels = json.loads((source_root / "metadata" / "tile_labels.json").read_text(encoding="utf-8"))
    global_dates = pd.DatetimeIndex(np.load(source_root / "metadata" / "dates.npy"))
    source_split_cfg = json.loads((source_root / "metadata" / "split_config.json").read_text(encoding="utf-8"))
    tile_paths = discover_tiles(
        resolve_static_config(
            {
                "raw_root": config["raw_root"],
                "extracted_root": config["extracted_root"],
                "reference_dataset_root": source_root,
                "target_tile": config["target_tile"],
                "prefer_external_dem": False,
            }
        )
    )
    precip_paths_by_date = discover_precip_files(config["precip_root"])
    if len(precip_paths_by_date) < len(global_dates):
        missing = [
            pd.Timestamp(date).strftime("%Y%m%d")
            for date in global_dates
            if pd.Timestamp(date).strftime("%Y%m%d") not in precip_paths_by_date
        ]
        raise FileNotFoundError(f"Missing precipitation rasters for {len(missing)} dates; first few: {missing[:5]}")

    precip_stats_acc = {"sum": 0.0, "sq_sum": 0.0, "count": 0}
    precip_maps_by_tile: dict[str, np.ndarray] = {}
    target_precip_maps: np.ndarray | None = None

    for tile_id in tile_labels:
        raw = load_raw_csv_with_height(tile_paths[tile_id], config["date_col_start"])
        grid_x, grid_y = build_regular_grid(raw["points"], config["target_size"])
        precip_maps = sample_precip_stack_to_tile_grid(
            precip_paths_by_date=precip_paths_by_date,
            dates=global_dates,
            grid_x=grid_x,
            grid_y=grid_y,
            egms_crs=config["egms_crs"],
        )
        tile_split = build_time_splits(
            T=len(global_dates),
            T_in=config["T_in"],
            T_out=config["T_out"],
            train_ratio=config["train_ratio"],
            val_ratio=config["val_ratio"],
            test_ratio=config["test_ratio"],
        )
        update_running_stats(precip_stats_acc, precip_maps[tile_split["I_tr"]])
        precip_maps_by_tile[tile_id] = precip_maps
        if tile_id == config["target_tile"]:
            target_precip_maps = precip_maps

    mu_precip, std_precip = finalize_running_stats(precip_stats_acc, config["norm_eps"])
    precip_maps_norm_by_tile = {
        tile_id: normalize_array(precip_maps, mu_precip, std_precip, config["norm_eps"])
        for tile_id, precip_maps in precip_maps_by_tile.items()
    }

    output_root = config["output_root"]
    output_root.mkdir(parents=True, exist_ok=True)
    metadata_dir = output_root / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    grids_dir = output_root / "grids"
    grids_dir.mkdir(parents=True, exist_ok=True)

    # Copy shared metadata/grids first.
    for name in ["dates.npy", "grid_x.npy", "grid_y.npy", "normalization_stats.json", "descriptor_stats.json", "tile_labels.json"]:
        shutil.copy2(source_root / "metadata" / name, metadata_dir / name)
    for grid_file in (source_root / "grids").glob("*"):
        if grid_file.is_file():
            shutil.copy2(grid_file, grids_dir / grid_file.name)
    if target_precip_maps is not None:
        np.save(grids_dir / "precip_sum_maps.npy", target_precip_maps.astype(np.float32))

    variant_map = {
        config["joint_variant"]: "joint_6ch_time_mask",
        config["target_variant"]: "target_6ch_time_mask",
    }
    for dst_variant, src_variant in variant_map.items():
        src_variant_dir = source_root / src_variant
        dst_variant_dir = output_root / dst_variant
        copy_passthrough_files(src_variant_dir, dst_variant_dir)

        for split_name in ["train", "val", "test"]:
            origins = np.load(src_variant_dir / f"origins_{split_name}.npy")
            tile_index = np.load(src_variant_dir / f"meta_{split_name}.npz")["tile_index"].astype(np.int64)
            write_augmented_X(
                src_x_path=src_variant_dir / f"X_{split_name}.npy",
                dst_x_path=dst_variant_dir / f"X_{split_name}.npy",
                origins=origins,
                tile_index=tile_index,
                tile_labels=tile_labels,
                precip_maps_norm_by_tile=precip_maps_norm_by_tile,
                T_in=config["T_in"],
                chunk_size=config["chunk_size"],
            )

    source_channels = json.loads((source_root / "metadata" / "channels.json").read_text(encoding="utf-8"))
    save_json(
        metadata_dir / "channels.json",
        {
            config["joint_variant"]: CHANNELS_JOINT_7CH_DYNAMIC,
            config["target_variant"]: CHANNELS_JOINT_7CH_DYNAMIC,
            "source_reference": source_channels,
        },
    )
    save_json(metadata_dir / "dynamic_stats.json", {"precip_sum": {"mu": float(mu_precip), "std": float(std_precip)}})

    split_config_payload = source_split_cfg
    split_config_payload["config"]["dynamic_source"] = "earth_engine_era5land_hourly_precip_sum"
    split_config_payload["config"]["precip_root"] = str(config["precip_root"])
    split_config_payload["config"]["dynamic_channels"] = ["precip_sum"]
    split_config_payload["config"]["precip_stats_train_only"] = True
    split_config_payload["joint_variant"] = config["joint_variant"]
    split_config_payload["target_variant"] = config["target_variant"]
    save_json(metadata_dir / "split_config.json", split_config_payload)

    sanity_checks = json.loads((source_root / "metadata" / "sanity_checks.json").read_text(encoding="utf-8"))
    sanity_checks["dynamic_channel_included"] = True
    sanity_checks["dynamic_channels_included"] = ["precip_sum"]
    sanity_checks["dynamic_normalization_training_tiles_only"] = True
    sanity_checks["dynamic_uses_historical_intervals_only"] = True
    save_json(metadata_dir / "sanity_checks.json", sanity_checks)

    dynamic_summary = {
        "source": "earth_engine_era5land_hourly_precip_sum",
        "num_precip_files": len(precip_paths_by_date),
        "num_dates": int(len(global_dates)),
        "coverage_tiles": int(len(precip_maps_by_tile)),
        "target_tile": config["target_tile"],
    }
    save_json(metadata_dir / "dynamic_summary.json", dynamic_summary)

    return {
        "output_root": str(output_root),
        "target_tile": config["target_tile"],
        "channels": CHANNELS_JOINT_7CH_DYNAMIC,
        "num_dates": int(len(global_dates)),
        "num_tiles": int(len(tile_labels)),
        "precip_stats": {"mu": float(mu_precip), "std": float(std_precip)},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Append ERA5-Land precipitation to the Ireland-wide 6ch dataset.")
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--reference-dataset-root", type=Path, default=None)
    parser.add_argument("--precip-root", type=Path, default=None)
    parser.add_argument("--raw-root", type=Path, default=None)
    parser.add_argument("--extracted-root", type=Path, default=None)
    parser.add_argument("--target-tile", type=str, default="E32N34")
    parser.add_argument("--chunk-size", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overrides: dict[str, Any] = {"target_tile": args.target_tile}
    if args.output_root is not None:
        overrides["output_root"] = args.output_root
    if args.reference_dataset_root is not None:
        overrides["reference_dataset_root"] = args.reference_dataset_root
    if args.precip_root is not None:
        overrides["precip_root"] = args.precip_root
    if args.raw_root is not None:
        overrides["raw_root"] = args.raw_root
    if args.extracted_root is not None:
        overrides["extracted_root"] = args.extracted_root
    if args.chunk_size is not None:
        overrides["chunk_size"] = args.chunk_size
    config = resolve_config(overrides)
    summary = build_dataset(config)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
