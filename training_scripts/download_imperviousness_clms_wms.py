from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training_scripts.build_ireland_multitile_u_static_dataset import (
    discover_tiles,
    load_raw_csv_with_height,
    resolve_config,
)

WMS_ENDPOINT = "https://geoserver.geoville.com/geoserver/nvlcc/ows"
WMS_LAYER = "HRL_NVLCC_IMD_10m"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download CLMS imperviousness GeoTIFF tiles via WMS for Round 13C.")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "static" / "imperviousness",
    )
    parser.add_argument("--target-resolution", type=float, default=100.0)
    parser.add_argument("--max-tiles", type=int, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--retries", type=int, default=3)
    return parser


def compute_tile_bbox(csv_path: Path, date_col_start: int) -> dict[str, Any]:
    raw = load_raw_csv_with_height(csv_path, date_col_start=date_col_start)
    points = raw["points"]
    min_x = float(points[:, 0].min())
    max_x = float(points[:, 0].max())
    min_y = float(points[:, 1].min())
    max_y = float(points[:, 1].max())
    return {
        "min_x": min_x,
        "min_y": min_y,
        "max_x": max_x,
        "max_y": max_y,
        "width_m": max_x - min_x,
        "height_m": max_y - min_y,
    }


def main() -> None:
    args = build_parser().parse_args()
    output_root = args.output_root.resolve()
    tiles_root = output_root / "imd_tiles"
    tiles_root.mkdir(parents=True, exist_ok=True)

    config = resolve_config({})
    tile_paths = discover_tiles(config)
    tile_items = list(tile_paths.items())
    if args.max_tiles is not None:
        tile_items = tile_items[: int(args.max_tiles)]

    manifest: dict[str, Any] = {
        "endpoint": WMS_ENDPOINT,
        "layer": WMS_LAYER,
        "output_root": str(output_root),
        "target_resolution_m": float(args.target_resolution),
        "tiles": {},
    }

    session = requests.Session()
    session.headers.update({"User-Agent": "TAES2026-Round13C-Imperviousness/1.0"})

    for tile_id, csv_path in tile_items:
        bbox = compute_tile_bbox(csv_path, config["date_col_start"])
        width = max(64, int(math.ceil(bbox["width_m"] / float(args.target_resolution))))
        height = max(64, int(math.ceil(bbox["height_m"] / float(args.target_resolution))))
        out_path = tiles_root / f"{tile_id}_imd_{int(args.target_resolution)}m.tif"
        params = {
            "service": "WMS",
            "version": "1.1.1",
            "request": "GetMap",
            "layers": WMS_LAYER,
            "styles": "",
            "srs": "EPSG:3035",
            "bbox": f"{bbox['min_x']},{bbox['min_y']},{bbox['max_x']},{bbox['max_y']}",
            "width": width,
            "height": height,
            "format": "image/geotiff",
        }
        tile_record = {
            "csv_path": str(csv_path),
            "output_path": str(out_path),
            "bbox": bbox,
            "width": width,
            "height": height,
            "params": params,
        }

        if args.skip_existing and out_path.exists():
            tile_record["status"] = "skipped_existing"
            manifest["tiles"][tile_id] = tile_record
            continue

        if args.dry_run:
            tile_record["status"] = "dry_run"
            manifest["tiles"][tile_id] = tile_record
            continue

        last_error: Exception | None = None
        for attempt in range(1, int(args.retries) + 1):
            try:
                response = session.get(WMS_ENDPOINT, params=params, timeout=int(args.timeout))
                response.raise_for_status()
                out_path.write_bytes(response.content)
                last_error = None
                break
            except Exception as exc:  # pragma: no cover - transient remote errors
                last_error = exc
                if attempt >= int(args.retries):
                    raise
                time.sleep(2.0 * attempt)
        if last_error is not None:
            raise last_error
        tile_record["status"] = "downloaded"
        tile_record["bytes"] = int(out_path.stat().st_size)
        manifest["tiles"][tile_id] = tile_record
        print(f"Downloaded imperviousness GeoTIFF for {tile_id} -> {out_path}", flush=True)

    manifest_path = output_root / "imd_download_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
