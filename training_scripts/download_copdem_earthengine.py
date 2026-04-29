from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training_scripts.build_ireland_multitile_u_static_dataset import discover_tiles, resolve_config

try:
    import ee
except Exception:  # pragma: no cover - dependency bootstrap handled at runtime
    ee = None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download Copernicus DEM GLO30 from Google Earth Engine for the current Ireland anchor tiles."
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "static" / "cop_dem",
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
    parser.add_argument("--dataset-id", type=str, default="COPERNICUS/DEM/GLO30")
    parser.add_argument("--band", type=str, default="DEM")
    parser.add_argument("--scale", type=float, default=100.0)
    parser.add_argument("--pad-meters", type=float, default=100.0)
    parser.add_argument("--max-tiles", type=int, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--timeout", type=int, default=300)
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


def load_anchor_tile_bounds(args: argparse.Namespace) -> dict[str, dict[str, float]]:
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
        df = pd.read_csv(csv_path, usecols=["easting", "northing"])
        bounds_by_tile[tile_id] = {
            "min_x": float(df["easting"].min()),
            "max_x": float(df["easting"].max()),
            "min_y": float(df["northing"].min()),
            "max_y": float(df["northing"].max()),
        }
    return bounds_by_tile


def build_dem_image(dataset_id: str, band: str):
    return ee.ImageCollection(dataset_id).select(band).mosaic()


def build_region(bounds: dict[str, float], pad_meters: float):
    return ee.Geometry.Rectangle(
        [
            bounds["min_x"] - pad_meters,
            bounds["min_y"] - pad_meters,
            bounds["max_x"] + pad_meters,
            bounds["max_y"] + pad_meters,
        ],
        proj="EPSG:3035",
        geodesic=False,
    )


def download_one_tile(
    image,
    tile_id: str,
    bounds: dict[str, float],
    output_root: Path,
    scale: float,
    pad_meters: float,
    timeout: int,
    skip_existing: bool,
) -> dict[str, Any]:
    downloads_dir = output_root / "gee_dem_tiles"
    downloads_dir.mkdir(parents=True, exist_ok=True)
    out_path = downloads_dir / f"{tile_id}_copdem_dem_100m.tif"

    if skip_existing and out_path.exists():
        return {
            "tile_id": tile_id,
            "status": "skipped_existing",
            "path": str(out_path),
            "bounds_epsg3035": bounds,
        }

    region = build_region(bounds, pad_meters)
    url = image.getDownloadURL(
        {
            "name": f"{tile_id}_copdem_dem",
            "region": region,
            "scale": scale,
            "crs": "EPSG:3035",
            "format": "GEO_TIFF",
        }
    )
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    out_path.write_bytes(response.content)
    return {
        "tile_id": tile_id,
        "status": "downloaded",
        "path": str(out_path),
        "bounds_epsg3035": bounds,
    }


def main() -> None:
    args = build_parser().parse_args()
    args.output_root = args.output_root.resolve()
    args.output_root.mkdir(parents=True, exist_ok=True)

    project = resolve_project_id(args)

    bounds_by_tile = load_anchor_tile_bounds(args)
    tile_ids = sorted(bounds_by_tile.keys())
    if args.max_tiles is not None:
        tile_ids = tile_ids[: args.max_tiles]

    manifest = {
        "project": project,
        "dataset_id": args.dataset_id,
        "band": args.band,
        "scale": args.scale,
        "pad_meters": args.pad_meters,
        "tile_count": len(tile_ids),
        "tiles": [],
    }

    if args.dry_run:
        for tile_id in tile_ids:
            manifest["tiles"].append(
                {
                    "tile_id": tile_id,
                    "bounds_epsg3035": bounds_by_tile[tile_id],
                }
            )
        manifest_path = args.output_root / "gee_download_manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Dry run manifest saved to: {manifest_path}")
        return

    initialize_earth_engine(project)
    image = build_dem_image(args.dataset_id, args.band)
    for tile_id in tile_ids:
        print(f"Downloading EE DEM for {tile_id} ...")
        manifest["tiles"].append(
            download_one_tile(
                image=image,
                tile_id=tile_id,
                bounds=bounds_by_tile[tile_id],
                output_root=args.output_root,
                scale=args.scale,
                pad_meters=args.pad_meters,
                timeout=args.timeout,
                skip_existing=args.skip_existing,
            )
        )

    manifest_path = args.output_root / "gee_download_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Downloaded {len(manifest['tiles'])} tile DEM file(s).")
    print(f"Manifest saved to: {manifest_path}")


if __name__ == "__main__":
    main()
