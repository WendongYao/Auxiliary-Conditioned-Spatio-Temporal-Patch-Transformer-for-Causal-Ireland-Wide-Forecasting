from __future__ import annotations

import argparse
import getpass
import json
import os
import shutil
import sys
import tarfile
import zipfile
from email.message import Message
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from pyproj import Transformer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training_scripts.build_ireland_multitile_u_static_dataset import discover_tiles, resolve_config

TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
CATALOGUE_URL = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
DOWNLOAD_URL = "https://download.dataspace.copernicus.eu/odata/v1/Products"
DEFAULT_DATASET = "COP-DEM_GLO-30-DGED"
DEFAULT_PRODUCT_TYPE = "SAR_DGE_30_A4AD"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Search and download Copernicus DEM products from CDSE for the current Ireland anchor AOI."
    )
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "data" / "raw" / "static" / "cop_dem")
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
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET)
    parser.add_argument("--product-type", type=str, default=DEFAULT_PRODUCT_TYPE)
    parser.add_argument("--max-products", type=int, default=None)
    parser.add_argument("--username-env", type=str, default="CDSE_USERNAME")
    parser.add_argument("--password-env", type=str, default="CDSE_PASSWORD")
    parser.add_argument("--totp-env", type=str, default="CDSE_TOTP")
    parser.add_argument("--refresh-token-env", type=str, default="CDSE_REFRESH_TOKEN")
    parser.add_argument("--save-refresh-token", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--timeout", type=int, default=120)
    return parser


def load_reference_tile_points(args: argparse.Namespace) -> pd.DataFrame:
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
    frames: list[pd.DataFrame] = []
    for tile_id, csv_path in tile_map.items():
        df = pd.read_csv(csv_path, usecols=["easting", "northing"])
        df["tile_id"] = tile_id
        frames.append(df)
    if not frames:
        raise RuntimeError("No Ireland reference tile points were found for AOI generation.")
    return pd.concat(frames, ignore_index=True)


def build_anchor_polygon_wkt(points_df: pd.DataFrame, source_crs: str = "EPSG:3035") -> tuple[str, dict[str, float]]:
    min_x = float(points_df["easting"].min())
    max_x = float(points_df["easting"].max())
    min_y = float(points_df["northing"].min())
    max_y = float(points_df["northing"].max())

    transformer = Transformer.from_crs(source_crs, "EPSG:4326", always_xy=True)
    lon_min, lat_min = transformer.transform(min_x, min_y)
    lon_max, lat_max = transformer.transform(max_x, max_y)

    polygon = (
        f"{lon_min:.8f} {lat_min:.8f},"
        f"{lon_max:.8f} {lat_min:.8f},"
        f"{lon_max:.8f} {lat_max:.8f},"
        f"{lon_min:.8f} {lat_max:.8f},"
        f"{lon_min:.8f} {lat_min:.8f}"
    )
    bbox = {
        "min_lon": lon_min,
        "min_lat": lat_min,
        "max_lon": lon_max,
        "max_lat": lat_max,
    }
    return polygon, bbox


def build_filter(dataset: str, product_type: str, polygon_wkt: str) -> str:
    return (
        "Collection/Name eq 'CCM' "
        f"and Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'productType' and att/OData.CSC.StringAttribute/Value eq '{product_type}') "
        f"and OData.CSC.Intersects(area=geography'SRID=4326;POLYGON(({polygon_wkt}))')"
    )


def collect_all_results(url: str, timeout: int, params: dict[str, str] | None = None) -> list[dict[str, Any]]:
    session = requests.Session()
    products: list[dict[str, Any]] = []
    next_url = url
    next_params = params
    while next_url:
        response = session.get(next_url, params=next_params, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
        products.extend(payload.get("value", []))
        next_url = payload.get("@odata.nextLink")
        next_params = None
    return products


def attributes_to_dict(product: dict[str, Any]) -> dict[str, str]:
    attrs = {}
    for item in product.get("Attributes", []):
        name = item.get("Name")
        value = item.get("Value")
        if name is not None and value is not None:
            attrs[str(name)] = str(value)
    return attrs


def filter_dem_products(products: list[dict[str, Any]], dataset_prefix: str, max_products: int | None) -> list[dict[str, Any]]:
    filtered: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for product in products:
        attrs = attributes_to_dict(product)
        dataset_name = attrs.get("dataset", "")
        if dataset_name and not dataset_name.startswith(dataset_prefix):
            continue
        name = str(product.get("Name", ""))
        if not name or name.lower() in seen_names:
            continue
        seen_names.add(name.lower())
        filtered.append(
            {
                "id": str(product["Id"]),
                "name": name,
                "online": bool(product.get("Online", True)),
                "content_date_start": product.get("ContentDate", {}).get("Start"),
                "attributes": attrs,
            }
        )
        if max_products is not None and len(filtered) >= max_products:
            break
    return filtered


def request_access_token(args: argparse.Namespace) -> dict[str, Any]:
    refresh_token = os.getenv(args.refresh_token_env)
    payload: dict[str, str]
    if refresh_token:
        payload = {
            "grant_type": "refresh_token",
            "refresh_token": refresh_token,
            "client_id": "cdse-public",
        }
    else:
        username = os.getenv(args.username_env) or input(f"CDSE username ({args.username_env}): ").strip()
        password = os.getenv(args.password_env) or getpass.getpass(f"CDSE password ({args.password_env}): ")
        totp = os.getenv(args.totp_env)
        payload = {
            "grant_type": "password",
            "username": username,
            "password": password,
            "client_id": "cdse-public",
        }
        if totp:
            payload["totp"] = totp

    response = requests.post(
        TOKEN_URL,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        data=payload,
        timeout=args.timeout,
    )
    response.raise_for_status()
    token_payload = response.json()
    refresh_value = token_payload.get("refresh_token")
    if refresh_value and args.save_refresh_token is not None:
        args.save_refresh_token.parent.mkdir(parents=True, exist_ok=True)
        args.save_refresh_token.write_text(str(refresh_value), encoding="utf-8")
    return token_payload


def safe_archive_name(product_name: str, content_disposition: str | None = None) -> str:
    if content_disposition:
        msg = Message()
        msg["Content-Disposition"] = content_disposition
        candidate = msg.get_param("filename", header="Content-Disposition")
        if candidate:
            return candidate
    suffix = Path(product_name).suffix.lower()
    if suffix in {".zip", ".tar", ".gz", ".tgz", ".tif", ".tiff"}:
        return product_name
    return f"{product_name}.zip"


def extract_archive(archive_path: Path, extract_dir: Path) -> list[Path]:
    extract_dir.mkdir(parents=True, exist_ok=True)
    if archive_path.suffix.lower() in {".tif", ".tiff"}:
        target = extract_dir / archive_path.name
        if not target.exists():
            shutil.copy2(archive_path, target)
        return [target]

    if zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path) as handle:
            handle.extractall(extract_dir)
    elif tarfile.is_tarfile(archive_path):
        with tarfile.open(archive_path) as handle:
            handle.extractall(extract_dir)
    else:
        raise RuntimeError(f"Unsupported archive format for {archive_path}")

    return sorted([
        *extract_dir.rglob("*.tif"),
        *extract_dir.rglob("*.tiff"),
    ])


def load_manifest(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"products": []}
    return json.loads(path.read_text(encoding="utf-8"))


def save_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def download_product(
    product: dict[str, Any],
    access_token: str,
    output_root: Path,
    timeout: int,
    skip_existing: bool,
) -> dict[str, Any]:
    downloads_dir = output_root / "downloads"
    extracted_dir = output_root / "extracted" / product["name"]
    downloads_dir.mkdir(parents=True, exist_ok=True)

    product_url = f"{DOWNLOAD_URL}({product['id']})/$value"
    head_archive_name = safe_archive_name(product["name"])
    archive_path = downloads_dir / head_archive_name

    if skip_existing and archive_path.exists():
        tif_paths = sorted([*extracted_dir.rglob("*.tif"), *extracted_dir.rglob("*.tiff")]) if extracted_dir.exists() else []
        return {
            "product_id": product["id"],
            "name": product["name"],
            "archive_path": str(archive_path),
            "extracted_dir": str(extracted_dir),
            "tif_paths": [str(path) for path in tif_paths],
            "status": "skipped_existing",
        }

    with requests.get(
        product_url,
        headers={"Authorization": f"Bearer {access_token}"},
        stream=True,
        allow_redirects=True,
        timeout=timeout,
    ) as response:
        response.raise_for_status()
        archive_name = safe_archive_name(product["name"], response.headers.get("Content-Disposition"))
        archive_path = downloads_dir / archive_name
        temp_path = archive_path.with_suffix(archive_path.suffix + ".part")
        with temp_path.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
        temp_path.replace(archive_path)

    tif_paths = extract_archive(archive_path, extracted_dir)
    return {
        "product_id": product["id"],
        "name": product["name"],
        "archive_path": str(archive_path),
        "extracted_dir": str(extracted_dir),
        "tif_paths": [str(path) for path in tif_paths],
        "status": "downloaded",
    }


def main() -> None:
    args = build_parser().parse_args()
    args.output_root = args.output_root.resolve()
    args.output_root.mkdir(parents=True, exist_ok=True)

    points_df = load_reference_tile_points(args)
    polygon_wkt, bbox = build_anchor_polygon_wkt(points_df)
    filter_expr = build_filter(args.dataset, args.product_type, polygon_wkt)

    print("AOI bbox (EPSG:4326):")
    print(json.dumps(bbox, ensure_ascii=False, indent=2))
    print(f"Dataset: {args.dataset}")
    print(f"Product type: {args.product_type}")

    products_raw = collect_all_results(
        CATALOGUE_URL,
        timeout=args.timeout,
        params={
            "$filter": filter_expr,
            "$expand": "Attributes",
        },
    )
    products = filter_dem_products(products_raw, args.dataset, args.max_products)

    print(f"Found {len(products)} matching Copernicus DEM product(s).")
    preview = [
        {
            "id": product["id"],
            "name": product["name"],
            "dataset": product["attributes"].get("dataset"),
            "gridId": product["attributes"].get("gridId"),
            "online": product["online"],
        }
        for product in products
    ]
    print(json.dumps(preview, ensure_ascii=False, indent=2))

    manifest_path = args.output_root / "download_manifest.json"
    manifest = load_manifest(manifest_path)
    manifest["search"] = {
        "dataset": args.dataset,
        "product_type": args.product_type,
        "bbox": bbox,
        "product_count": len(products),
    }

    if args.dry_run:
        save_manifest(manifest_path, manifest)
        return

    token_payload = request_access_token(args)
    access_token = token_payload["access_token"]
    manifest["token_meta"] = {
        "token_type": token_payload.get("token_type"),
        "expires_in": token_payload.get("expires_in"),
    }

    results: list[dict[str, Any]] = []
    for product in products:
        if not product["online"]:
            results.append(
                {
                    "product_id": product["id"],
                    "name": product["name"],
                    "status": "skipped_offline",
                }
            )
            continue
        print(f"Downloading {product['name']} ...")
        results.append(
            download_product(
                product=product,
                access_token=access_token,
                output_root=args.output_root,
                timeout=args.timeout,
                skip_existing=args.skip_existing,
            )
        )

    manifest["products"] = results
    save_manifest(manifest_path, manifest)
    print(f"Saved manifest to: {manifest_path}")


if __name__ == "__main__":
    main()
