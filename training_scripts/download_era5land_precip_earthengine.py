from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training_scripts.build_ireland_multitile_u_static_dataset import (
    discover_tiles,
    load_raw_csv_with_height,
    resolve_config,
)

try:
    import ee
except Exception:  # pragma: no cover
    ee = None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download Ireland-wide ERA5-Land hourly total precipitation aggregated to EGMS Ortho dates."
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "dynamic" / "era5land_precip",
    )
    parser.add_argument("--raw-root", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument(
        "--extracted-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "ireland_ortho_extracted",
    )
    parser.add_argument(
        "--reference-dataset-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "ireland_multitile_u_joint_e32n34",
    )
    parser.add_argument("--target-tile", type=str, default="E32N34")
    parser.add_argument("--project", type=str, default=None)
    parser.add_argument("--dataset-id", type=str, default="ECMWF/ERA5_LAND/HOURLY")
    parser.add_argument("--band", type=str, default="total_precipitation_hourly")
    parser.add_argument("--scale", type=float, default=9000.0)
    parser.add_argument("--pad-meters", type=float, default=1000.0)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--band-chunk-size", type=int, default=64)
    return parser


def detect_gcloud_project() -> str | None:
    env_candidates = [
        os.getenv("EE_CLOUD_PROJECT"),
        os.getenv("GOOGLE_CLOUD_PROJECT"),
        os.getenv("GCLOUD_PROJECT"),
    ]
    for candidate in env_candidates:
        if candidate:
            return candidate.strip()
    try:
        proc = subprocess.run(
            ["cmd", "/c", "gcloud config get-value project"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except Exception:
        return None
    value = (proc.stdout or "").strip()
    if value and value != "(unset)":
        return value
    return None


def resolve_project_id(args: argparse.Namespace) -> str:
    project = args.project or detect_gcloud_project()
    if not project:
        raise RuntimeError(
            "No Google Cloud project was provided. Set --project or define EE_CLOUD_PROJECT / GOOGLE_CLOUD_PROJECT."
        )
    return project


def initialize_earth_engine(project: str) -> None:
    if ee is None:
        raise RuntimeError("earthengine-api is not installed. Install it with `pip install earthengine-api`.")
    try:
        ee.Initialize(project=project)
    except Exception as exc:
        raise RuntimeError(
            "Earth Engine initialization failed. Make sure the project is registered for Earth Engine access "
            f"and the API is enabled.\nProject: {project}\nOriginal error: {exc}"
        ) from exc


def load_anchor_bounds_and_dates(args: argparse.Namespace) -> tuple[dict[str, dict[str, float]], pd.DatetimeIndex]:
    config = resolve_config(
        {
            "raw_root": args.raw_root,
            "extracted_root": args.extracted_root,
            "reference_dataset_root": args.reference_dataset_root,
            "target_tile": args.target_tile,
            "prefer_external_dem": False,
        }
    )
    tile_map = discover_tiles(config)
    bounds_by_tile: dict[str, dict[str, float]] = {}
    for tile_id, csv_path in tile_map.items():
        raw = load_raw_csv_with_height(csv_path, config["date_col_start"])
        points = raw["points"]
        bounds_by_tile[tile_id] = {
            "min_x": float(points[:, 0].min()),
            "max_x": float(points[:, 0].max()),
            "min_y": float(points[:, 1].min()),
            "max_y": float(points[:, 1].max()),
        }
    dates = pd.DatetimeIndex(np.load(config["reference_dataset_root"] / "metadata" / "dates.npy"))
    return bounds_by_tile, dates


def build_union_region(bounds_by_tile: dict[str, dict[str, float]], pad_meters: float):
    min_x = min(item["min_x"] for item in bounds_by_tile.values()) - pad_meters
    max_x = max(item["max_x"] for item in bounds_by_tile.values()) + pad_meters
    min_y = min(item["min_y"] for item in bounds_by_tile.values()) - pad_meters
    max_y = max(item["max_y"] for item in bounds_by_tile.values()) + pad_meters
    return {
        "min_x": float(min_x),
        "max_x": float(max_x),
        "min_y": float(min_y),
        "max_y": float(max_y),
    }, ee.Geometry.Rectangle([min_x, min_y, max_x, max_y], proj="EPSG:3035", geodesic=False)


def build_interval_records(dates: pd.DatetimeIndex) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    previous = pd.Timestamp(dates[0]) - pd.Timedelta(days=6)
    for index, current in enumerate(dates):
        record = {
            "index": int(index),
            "date": pd.Timestamp(current),
            "start": pd.Timestamp(previous),
            "end": pd.Timestamp(current),
        }
        records.append(record)
        previous = pd.Timestamp(current)
    return records


def build_precip_image(dataset_id: str, band: str, start: pd.Timestamp, end: pd.Timestamp):
    # Leakage-safe convention: accumulate only over the historical interval [start, end).
    collection = ee.ImageCollection(dataset_id).filterDate(start.isoformat(), end.isoformat()).select(band)
    return collection.sum().rename("precip_sum")


def build_precip_multiband_image(dataset_id: str, band: str, chunk_records: list[dict[str, Any]]):
    image = None
    for record in chunk_records:
        date_tag = pd.Timestamp(record["date"]).strftime("%Y%m%d")
        band_name = f"p_{int(record['index']):03d}_{date_tag}"
        band_image = build_precip_image(dataset_id, band, record["start"], record["end"]).rename(band_name)
        image = band_image if image is None else image.addBands(band_image)
    if image is None:
        raise ValueError("chunk_records must not be empty")
    return image


def download_chunk(
    image,
    chunk_records: list[dict[str, Any]],
    region,
    union_bounds: dict[str, float],
    output_root: Path,
    scale: float,
    timeout: int,
    retries: int,
    skip_existing: bool,
) -> list[dict[str, Any]]:
    downloads_dir = output_root / "gee_precip_steps"
    downloads_dir.mkdir(parents=True, exist_ok=True)
    start_idx = int(chunk_records[0]["index"])
    end_idx = int(chunk_records[-1]["index"])
    out_path = downloads_dir / f"precip_sum_stack_{start_idx:03d}_{end_idx:03d}.tif"

    if skip_existing and out_path.exists():
        return [
            {
                "index": int(record["index"]),
                "date": pd.Timestamp(record["date"]).strftime("%Y%m%d"),
                "status": "skipped_existing",
                "path": str(out_path),
                "band_index": idx + 1,
                "start": str(record["start"]),
                "end": str(record["end"]),
            }
            for idx, record in enumerate(chunk_records)
        ]

    url = image.getDownloadURL(
        {
            "name": f"precip_sum_stack_{start_idx:03d}_{end_idx:03d}",
            "region": region,
            "scale": scale,
            "crs": "EPSG:3035",
            "format": "GEO_TIFF",
        }
    )

    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            out_path.write_bytes(response.content)
            last_error = None
            break
        except Exception as exc:  # pragma: no cover
            last_error = exc
            if attempt >= retries:
                raise
            time.sleep(2.0 * attempt)
    if last_error is not None:
        raise last_error

    return [
        {
            "index": int(record["index"]),
            "date": pd.Timestamp(record["date"]).strftime("%Y%m%d"),
            "status": "downloaded",
            "path": str(out_path),
            "band_index": idx + 1,
            "start": str(record["start"]),
            "end": str(record["end"]),
            "scale": float(scale),
            "bounds_epsg3035": union_bounds,
        }
        for idx, record in enumerate(chunk_records)
    ]


def main() -> None:
    args = build_parser().parse_args()
    args.output_root = args.output_root.resolve()
    args.output_root.mkdir(parents=True, exist_ok=True)

    project = resolve_project_id(args)
    bounds_by_tile, dates = load_anchor_bounds_and_dates(args)
    interval_records = build_interval_records(dates)
    if args.max_steps is not None:
        interval_records = interval_records[: int(args.max_steps)]

    manifest = {
        "project": project,
        "dataset_id": args.dataset_id,
        "band": args.band,
        "scale": float(args.scale),
        "pad_meters": float(args.pad_meters),
        "num_steps": len(interval_records),
        "band_chunk_size": int(args.band_chunk_size),
        "date_start": str(pd.Timestamp(dates[0])),
        "date_end": str(pd.Timestamp(dates[-1])),
        "steps": [],
    }

    if args.dry_run:
        union_bounds = {
            "min_x": min(item["min_x"] for item in bounds_by_tile.values()) - args.pad_meters,
            "max_x": max(item["max_x"] for item in bounds_by_tile.values()) + args.pad_meters,
            "min_y": min(item["min_y"] for item in bounds_by_tile.values()) - args.pad_meters,
            "max_y": max(item["max_y"] for item in bounds_by_tile.values()) + args.pad_meters,
        }
        manifest["union_bounds_epsg3035"] = union_bounds
        for record in interval_records:
            manifest["steps"].append(
                {
                    "index": int(record["index"]),
                    "date": pd.Timestamp(record["date"]).strftime("%Y%m%d"),
                    "start": str(record["start"]),
                    "end": str(record["end"]),
                }
            )
        manifest_path = args.output_root / "gee_precip_manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Dry run manifest saved to: {manifest_path}")
        return

    initialize_earth_engine(project)
    union_bounds, region = build_union_region(bounds_by_tile, float(args.pad_meters))
    manifest["union_bounds_epsg3035"] = union_bounds

    chunk_size = max(1, int(args.band_chunk_size))
    for chunk_start in range(0, len(interval_records), chunk_size):
        chunk_records = interval_records[chunk_start: chunk_start + chunk_size]
        print(
            f"Downloading ERA5-Land precip chunk {int(chunk_records[0]['index']):03d}-{int(chunk_records[-1]['index']):03d} ...",
            flush=True,
        )
        image = build_precip_multiband_image(
            dataset_id=args.dataset_id,
            band=args.band,
            chunk_records=chunk_records,
        )
        manifest["steps"].extend(
            download_chunk(
                image=image,
                chunk_records=chunk_records,
                region=region,
                union_bounds=union_bounds,
                output_root=args.output_root,
                scale=float(args.scale),
                timeout=int(args.timeout),
                retries=int(args.retries),
                skip_existing=bool(args.skip_existing),
            )
        )

    manifest_path = args.output_root / "gee_precip_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Downloaded {len(manifest['steps'])} precipitation step file(s).")
    print(f"Manifest saved to: {manifest_path}")


if __name__ == "__main__":
    main()
